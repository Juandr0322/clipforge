"""
F60 fast ingest: copy (remux) a source that already is the working format
instead of re-encoding it, with a checked fallback, and a lighter proxy.
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

import clipforge.ingest.ingest as ing
from clipforge.ingest.ingest import (
    ProbeResult, ingest, ingest_mode, parse_probe, probe, remux_reason,
)

REPO = Path(__file__).resolve().parents[1]


def _pr(**kw):
    base = dict(duration=60.0, width=1920, height=1080, fps=60.0,
                video_codec="h264", audio_codec="aac",
                audio_sample_rate=48000, audio_channels=2, pix_fmt="yuv420p")
    return ProbeResult(**{**base, **kw})


@pytest.mark.parametrize("change, word", [
    ({}, None),
    ({"fps": 30000 / 1001}, None),
    ({"width": 1280, "height": 720, "fps": 30.0}, None),
    ({"video_codec": "hevc"}, "H.264"),
    ({"pix_fmt": "yuv420p10le"}, "pixel format"),
    ({"pix_fmt": None}, "pixel format"),
    ({"height": 1440, "width": 2560}, "taller"),
    ({"width": 1921}, "odd"),
    ({"fps": 47.3}, "frame rate"),
    ({"audio_sample_rate": 44100}, "audio"),
    ({"audio_channels": 1}, "audio"),
    ({"audio_codec": "opus"}, "audio"),
    ({"audio_codec": None}, "audio"),
])
def test_remux_reason(change, word):
    r = remux_reason(_pr(**change))
    assert (r is None) if word is None else (word in r)


@pytest.mark.parametrize("raw, want", [
    ("", "auto"), ("  ", "auto"), ("junk", "auto"), ("REENCODE", "reencode"),
    ("auto", "auto"),
])
def test_ingest_mode_env(monkeypatch, raw, want):
    monkeypatch.setenv("CLIPFORGE_INGEST", raw)
    assert ingest_mode() == want


def _video(path: Path, rate=60, ar=48000, ac=2, dur=6):
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate={rate}:d={dur}",
        "-f", "lavfi", "-i", f"sine=frequency=300:duration={dur}:"
                             f"sample_rate={ar}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-g", str(rate), "-c:a", "aac", "-ac", str(ac), "-ar", str(ar),
        "-shortest", str(path)], check=True)
    return path


def _spy(monkeypatch):
    calls = []
    real = ing._run

    def spy(cmd, *a, **k):
        calls.append(list(cmd))
        return real(cmd, *a, **k)
    monkeypatch.setattr(ing, "_run", spy)
    return calls


def _normalize_calls(calls):
    return [c for c in calls if c[0] == "ffmpeg" and (
        "normalized" in c[-1] or c[-1].endswith(".remux.mp4"))]


def test_matching_source_is_copied(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPFORGE_INGEST", raising=False)
    calls = _spy(monkeypatch)
    m = ingest(_video(tmp_path / "s.mp4"), tmp_path, job_id="cp")
    norm = _normalize_calls(calls)
    assert len(norm) == 1 and "copy" in norm[0]
    assert "libx264" not in norm[0]
    jd = tmp_path / "cp"
    out = parse_probe(probe(jd / m.ingest.normalized_video))
    assert (out.width, out.height, round(out.fps)) == (640, 360, 60)
    assert m.ingest.normalized_fps == 60.0
    assert not list(jd.glob("*.remux.mp4"))


@pytest.mark.parametrize("kw, env", [
    ({"ar": 44100}, None),          # audio not 48 kHz: re-encode
    ({}, "reencode"),               # forced
])
def test_other_sources_are_reencoded(tmp_path, monkeypatch, kw, env):
    if env:
        monkeypatch.setenv("CLIPFORGE_INGEST", env)
    else:
        monkeypatch.delenv("CLIPFORGE_INGEST", raising=False)
    calls = _spy(monkeypatch)
    ingest(_video(tmp_path / "s.mp4", **kw), tmp_path, job_id="re")
    norm = _normalize_calls(calls)
    assert len(norm) == 1 and "libx264" in norm[0]


def test_bad_copy_falls_back_to_reencode(tmp_path, monkeypatch):
    """A copy whose duration does not match is thrown away."""
    monkeypatch.delenv("CLIPFORGE_INGEST", raising=False)
    real = ing.parse_probe

    def lying(raw):
        pr = real(raw)
        fmt = raw.get("format", {}).get("filename", "")
        if fmt.endswith(".remux.mp4"):
            pr.duration += 30
        return pr
    monkeypatch.setattr(ing, "parse_probe", lying)
    calls = _spy(monkeypatch)
    m = ingest(_video(tmp_path / "s.mp4"), tmp_path, job_id="fb")
    norm = _normalize_calls(calls)
    assert [("copy" in c, "libx264" in c) for c in norm] == \
        [(True, False), (False, True)]
    jd = tmp_path / "fb"
    assert (jd / m.ingest.normalized_video).exists()
    assert not list(jd.glob("*.remux.mp4"))


def test_proxy_capped_at_30fps_with_1s_keyframes(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPFORGE_INGEST", raising=False)
    m = ingest(_video(tmp_path / "s.mp4"), tmp_path, job_id="px")
    pr = parse_probe(probe(tmp_path / "px" / m.ingest.proxy_video))
    assert round(pr.fps) == 30 and pr.height == 480


def test_proxy_keeps_lower_frame_rates(tmp_path, monkeypatch):
    m = ingest(_video(tmp_path / "s.mp4", rate=24), tmp_path, job_id="p24")
    pr = parse_probe(probe(tmp_path / "p24" / m.ingest.proxy_video))
    assert round(pr.fps) == 24


def test_reencode_command_same_as_main(tmp_path, monkeypatch):
    """For a source that does not fit, normalize builds main's command."""
    src = subprocess.run(
        ["git", "show", "origin/main:clipforge/ingest/ingest.py"], cwd=REPO,
        capture_output=True, text=True, encoding="utf-8")
    if src.returncode != 0:
        pytest.skip("origin/main not available in this checkout")
    mod = importlib.util.module_from_spec(
        importlib.util.spec_from_loader("ingest_main", loader=None))
    sys.modules["ingest_main"] = mod
    exec(compile(src.stdout, "ingest_main.py", "exec"), mod.__dict__)
    seen = {}
    monkeypatch.setattr(ing, "_run", lambda c, *a, **k: seen.setdefault(
        "new", c))
    monkeypatch.setattr(mod, "_run", lambda c, *a, **k: seen.setdefault(
        "old", c))
    pr_new = _pr(audio_sample_rate=44100)
    pr_old = mod.ProbeResult(**{k: v for k, v in vars(pr_new).items()
                                if k != "pix_fmt"})
    out = tmp_path / "n.mp4"
    assert ing.normalize(Path("in.mp4"), out, pr_new) == \
        mod.normalize(Path("in.mp4"), out, pr_old)
    assert seen["new"] == seen["old"]
