"""F63: optional NVENC encoder for clip renders, never failing a render."""
from __future__ import annotations

import subprocess

import pytest

from clipforge import doctor
from clipforge.reframe.detect import CropPath
from clipforge.render import encoder
from clipforge.render import render as rr
from clipforge.render.render import RenderError, render_clip

# The video encoder arguments render_clip used on main before F63 (captured
# from git show main:clipforge/render/render.py): the default must not change.
MAIN_VIDEO_ARGS = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                   "-pix_fmt", "yuv420p"]


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.delenv("CLIPFORGE_ENCODER", raising=False)
    encoder._reset_for_tests()
    yield
    encoder._reset_for_tests()


def _render(monkeypatch, tmp_path, fail_nvenc=False):
    cmds = []

    def fake_run(cmd, timeout=0):
        cmds.append(cmd)
        if fail_nvenc and "h264_nvenc" in cmd:
            raise RenderError("ffmpeg failed: no NVENC capable devices")
    monkeypatch.setattr(rr, "_run", fake_run)
    render_clip(tmp_path / "n.mp4", tmp_path / "o.mp4", 1.0, 5.0,
                CropPath(clip_id=1, mode="center"), 1920, 1080, 30)
    return cmds


def _sub(cmd, seq):
    return any(cmd[i:i + len(seq)] == seq for i in range(len(cmd)))


def test_default_render_args_are_unchanged(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(encoder, "probe_nvenc",
                        lambda: called.append(1) or True)
    (cmd,) = _render(monkeypatch, tmp_path)
    assert _sub(cmd, MAIN_VIDEO_ARGS)
    assert called == []            # x264 never even probes the GPU


@pytest.mark.parametrize("raw", ["", "  ", "gpu", "NVENC2", "x265"])
def test_junk_setting_counts_as_unset(monkeypatch, raw):
    monkeypatch.setenv("CLIPFORGE_ENCODER", raw)
    assert encoder.choice_from_env() == "x264"


def test_nvenc_used_when_it_works(monkeypatch, tmp_path):
    monkeypatch.setenv("CLIPFORGE_ENCODER", " NVENC ")
    monkeypatch.setattr(encoder, "probe_nvenc", lambda: True)
    (cmd,) = _render(monkeypatch, tmp_path)
    assert _sub(cmd, ["-c:v", "h264_nvenc"]) and "libx264" not in cmd
    assert _sub(cmd, ["-pix_fmt", "yuv420p"])


@pytest.mark.parametrize("choice", ["nvenc", "auto"])
def test_no_working_nvenc_falls_back_to_x264(monkeypatch, tmp_path, choice):
    monkeypatch.setenv("CLIPFORGE_ENCODER", choice)
    monkeypatch.setattr(encoder, "probe_nvenc", lambda: False)
    (cmd,) = _render(monkeypatch, tmp_path)
    assert _sub(cmd, MAIN_VIDEO_ARGS)


def test_failed_nvenc_render_is_redone_with_x264(monkeypatch, tmp_path,
                                                 capsys):
    monkeypatch.setenv("CLIPFORGE_ENCODER", "auto")
    monkeypatch.setattr(encoder, "probe_nvenc", lambda: True)
    first, second = _render(monkeypatch, tmp_path, fail_nvenc=True)
    assert "h264_nvenc" in first and _sub(second, MAIN_VIDEO_ARGS)
    # switched off for the rest of the run, logged once
    (cmd,) = _render(monkeypatch, tmp_path, fail_nvenc=True)
    assert _sub(cmd, MAIN_VIDEO_ARGS)
    assert capsys.readouterr().out.count("NVENC render failed") == 1


def test_x264_failure_still_raises(monkeypatch, tmp_path):
    def fake_run(cmd, timeout=0):
        raise RenderError("ffmpeg failed: x")
    monkeypatch.setattr(rr, "_run", fake_run)
    with pytest.raises(RenderError):
        render_clip(tmp_path / "n.mp4", tmp_path / "o.mp4", 1.0, 5.0,
                    CropPath(clip_id=1, mode="center"), 1920, 1080, 30)


def test_probe_is_cached(monkeypatch):
    calls = []
    monkeypatch.setenv("CLIPFORGE_ENCODER", "auto")
    monkeypatch.setattr(encoder, "probe_nvenc",
                        lambda: calls.append(1) or True)
    assert [encoder.active() for _ in range(3)] == ["nvenc"] * 3
    assert calls == [1]


@pytest.mark.parametrize("exc", [OSError("no ffmpeg"),
                                 subprocess.TimeoutExpired("ffmpeg", 30)])
def test_probe_never_raises(monkeypatch, exc):
    def boom(*a, **k):
        raise exc
    monkeypatch.setattr(encoder.subprocess, "run", boom)
    assert encoder.probe_nvenc() is False


def test_probe_uses_utf8_text(monkeypatch):
    seen = {}

    def spy(cmd, **kw):
        seen.update(kw)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(encoder.subprocess, "run", spy)
    assert encoder.probe_nvenc() is True
    assert seen["encoding"] == "utf-8" and seen["timeout"] <= 60


@pytest.mark.parametrize("choice,works,status,word", [
    ("x264", False, "OK", "x264"), ("x264", True, "OK", "auto"),
    ("auto", True, "OK", "NVENC"), ("nvenc", False, "WARN", "x264"),
    ("auto", False, "WARN", "x264"),
])
def test_doctor_encoder_line(monkeypatch, choice, works, status, word):
    monkeypatch.setenv("CLIPFORGE_ENCODER", choice)
    monkeypatch.setattr(encoder, "probe_nvenc", lambda: works)
    r = doctor.check_encoder()
    assert r.status == status and word in r.detail
