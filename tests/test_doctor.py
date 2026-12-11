"""`clipforge doctor` and finding tools next to the running Python."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from clipforge import doctor
from clipforge.capture import RealFetcher, find_tool

REPO = Path(__file__).resolve().parents[1]
CAMP = {"id": "c1", "platform": "twitch", "channels": ["ron"],
        "brief_url": "https://whop.com/x", "rate_per_1k": 1, "cap_per_clip": 200,
        "min_payout": 2, "budget_left": 900, "post_platforms": ["tiktok"],
        "disclosure_text": "#ad", "min_sec": 10, "max_sec": 60,
        "expires": "2099-12-31", "recipe": "gaming"}


def test_find_tool_looks_next_to_python(tmp_path, monkeypatch):
    """With an empty PATH, a tool in the venv's bin folder is still found."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    tool = bindir / ("faketool.exe" if sys.platform == "win32" else "faketool")
    tool.write_text("#!/bin/sh\n", encoding="utf-8")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(sys, "executable", str(bindir / "python"))
    found = find_tool("faketool")
    # Windows paths are case-insensitive and shutil.which may return ".EXE".
    if sys.platform == "win32":
        assert found is not None and found.lower() == str(tool).lower()
    else:
        assert found == str(tool)
    assert find_tool("nothere") is None


def test_real_fetcher_runs_the_resolved_tool(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr("clipforge.capture.find_tool",
                        lambda name: f"/venv/bin/{name}")

    class P:
        returncode, stdout = 0, "ron\n"

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return P()
    monkeypatch.setattr("subprocess.run", fake_run)
    assert RealFetcher().video_owner("https://www.twitch.tv/videos/1") == "ron"
    assert seen["cmd"][0] == "/venv/bin/yt-dlp"


def _ws(tmp_path, camps=(CAMP,), layout=True):
    (tmp_path / "campaigns.json").write_text(
        json.dumps({"campaigns": list(camps)}), encoding="utf-8")
    if layout:
        d = tmp_path / "creators" / "ron"
        d.mkdir(parents=True)
        (d / "layout.json").write_text(json.dumps({
            "name": "stacked", "frame": {"w": 1920, "h": 1080},
            "facecam": {"x": 1440, "y": 0, "w": 480, "h": 360},
            "game": {"x": 0, "y": 0, "w": 1920, "h": 1080}}),
            encoding="utf-8")
    return tmp_path


def _by_name(results):
    return {r.name: r for r in results}


@pytest.fixture
def ready_env(monkeypatch):
    monkeypatch.setenv("CLIPFORGE_HL", doctor.RECOMMENDED_HL)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-printed")
    monkeypatch.delenv("CLIPFORGE_GATE", raising=False)
    monkeypatch.setattr(doctor, "check_streamlink",
                        lambda: doctor.Result(doctor.OK, "streamlink", "x"))
    monkeypatch.setattr(doctor, "check_ytdlp",
                        lambda: doctor.Result(doctor.OK, "yt-dlp", "x"))


def test_all_ok(tmp_path, ready_env):
    res = doctor.run_doctor(_ws(tmp_path), "c1", "Ron")
    assert all(r.status == doctor.OK for r in res), [r.line() for r in res]
    assert "sk-test" not in "".join(r.line() for r in res)


@pytest.mark.parametrize("setup, name, status", [
    ({"env": {"CLIPFORGE_HL": "mock"}}, "highlights", "FAIL"),
    ({"env": {"CLIPFORGE_HL": ""}}, "highlights", "WARN"),
    ({"env": {"ANTHROPIC_API_KEY": " "}}, "api key", "FAIL"),
    ({"env": {"CLIPFORGE_GATE": "enforce"}}, "gate", "WARN"),
    ({"channel": "someone"}, "channel", "FAIL"),
    ({"campaign": "nope"}, "campaign", "FAIL"),
    ({"camps": ({**CAMP, "budget_left": 0},)}, "campaign", "FAIL"),
    ({"layout": False}, "layout", "WARN"),
])
def test_problems(tmp_path, ready_env, monkeypatch, setup, name, status):
    for k, v in setup.get("env", {}).items():
        monkeypatch.setenv(k, v)
    ws = _ws(tmp_path, setup.get("camps", (CAMP,)),
             setup.get("layout", True))
    res = _by_name(doctor.run_doctor(ws, setup.get("campaign", "c1"),
                                     setup.get("channel", "ron")))
    assert res[name].status == status


def test_no_campaigns_file(tmp_path, ready_env):
    res = _by_name(doctor.run_doctor(tmp_path))
    assert res["campaigns"].status == doctor.FAIL
    assert "campaigns init" in res["campaigns"].detail


def test_bad_layout_fails(tmp_path, ready_env):
    ws = _ws(tmp_path)
    (ws / "creators" / "ron" / "layout.json").write_text(
        '{"name": "stacked"}', encoding="utf-8")
    assert _by_name(doctor.run_doctor(ws, "c1", "ron"))["layout"].status \
        == doctor.FAIL


def test_low_disk(tmp_path, ready_env, monkeypatch):
    class U:
        free = 2e9
    monkeypatch.setattr("shutil.disk_usage", lambda p: U())
    assert _by_name(doctor.run_doctor(_ws(tmp_path)))["disk"].status == \
        doctor.FAIL


def test_cli_exit_codes(tmp_path):
    import os
    env = {**os.environ, "CLIPFORGE_HL": "mock"}
    env.pop("ANTHROPIC_API_KEY", None)
    p = subprocess.run([sys.executable, "-m", "clipforge.cli", "doctor",
                        "--workspace", str(tmp_path)], cwd=tmp_path,
                       capture_output=True, text=True, encoding="utf-8",
                       env={**env, "PYTHONPATH": str(REPO)})
    assert p.returncode == 1 and "problem(s) to fix" in p.stdout
