"""
F58 live record + VOD fetch: allowlist refusals, segment cutting with
overlap, restarts and gaps, piece cleanup, the pipeline worker, the real
fetcher's command lines (never run), and the CLI. No test touches the
network, streamlink or yt-dlp.
"""
import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

from clipforge.campaigns import (
    CampaignRefused, load_campaigns, read_job_campaign,
)
from clipforge.capture import (
    FORBIDDEN_OPTIONS, CaptureError, CaptureSession, MockFetcher,
    PipelineWorker, RealFetcher, channel_url, fetch_vod, parse_time,
    url_platform,
)

REPO = Path(__file__).resolve().parents[1]
TODAY = date(2026, 11, 18)
CAMP = {"id": "ron-launch", "platform": "twitch", "channels": ["ron"],
        "brief_url": "https://whop.com/ron", "rate_per_1k": 1.0,
        "cap_per_clip": 200, "min_payout": 2, "budget_left": 1500,
        "post_platforms": ["tiktok"], "disclosure_text": "#ad",
        "min_sec": 10, "max_sec": 60, "expires": "2026-12-01"}


def _campaign(tmp_path, **change):
    (tmp_path / "campaigns.json").write_text(
        json.dumps({"campaigns": [{**CAMP, **change}]}), encoding="utf-8")
    return load_campaigns(tmp_path)[0]


def _session(tmp_path, fetcher, **kw):
    kw.setdefault("segment_sec", 6)
    kw.setdefault("overlap_sec", 2)
    kw.setdefault("piece_sec", 2)
    kw.setdefault("restart_wait", 0)
    return CaptureSession(tmp_path, _campaign(tmp_path), kw.pop("channel",
                          "ron"), fetcher, log=lambda s: None,
                          sleep=lambda s: None, today=TODAY, **kw)


# ---------------------------------------------------------------- helpers
@pytest.mark.parametrize("text, want", [
    ("1:10:00", 4200), ("70:00", 4200), ("4200", 4200), ("4200.5", 4200.5),
    ("", None), ("1:2:3:4", None), ("-5", None), ("nan", None), ("ab", None),
    (None, None),
])
def test_parse_time(text, want):
    assert parse_time(text) == want


@pytest.mark.parametrize("url, want", [
    ("https://www.twitch.tv/videos/123", "twitch"),
    ("https://twitch.tv/ron", "twitch"), ("https://kick.com/ron", "kick"),
    ("https://kick.com.evil.io/x", None), ("http://www.twitch.tv/x", None),
    ("https://youtube.com/x", None), ("twitch.tv/x", None), (5, None),
])
def test_url_platform(url, want):
    assert url_platform(url) == want


def test_channel_url():
    assert channel_url("twitch", "ron") == "https://www.twitch.tv/ron"
    assert channel_url("kick", "ron") == "https://kick.com/ron"


# ---------------------------------------------------------------- refusals
@pytest.mark.parametrize("change, channel, word", [
    ({}, "someone", "not listed"),
    ({"expires": "2026-11-01"}, "ron", "expired"),
    ({"budget_left": 0}, "ron", "no budget"),
])
def test_record_refused_before_anything_is_written(tmp_path, change, channel,
                                                   word):
    c = _campaign(tmp_path, **change)
    f = MockFetcher()
    with pytest.raises(CampaignRefused, match=word):
        CaptureSession(tmp_path, c, channel, f, today=TODAY,
                       log=lambda s: None)
    assert f.started == 0
    assert not (tmp_path / "captures").exists()


# ---------------------------------------------------------------- sessions
def test_segments_with_overlap_become_jobs(tmp_path):
    jobs = []
    f = MockFetcher(pieces=7, runs=1)          # 7 x 2 s, then the stream ends
    s = _session(tmp_path, f, max_restarts=0, on_job=jobs.append)
    s.run(poll_every=0)
    segs = s.segments
    # 14 s recorded, 6 s segments with 2 s overlap: [0,3) [2,6); the 2 s
    # tail is under MIN_FINAL_SEC, so no job
    assert [x["pieces"] for x in segs] == [[0, 3], [2, 6]]
    assert all(x["status"] == "ingested" for x in segs)
    assert [j.name for j in jobs] == [x["job_id"] for x in segs]
    for j in jobs:
        assert read_job_campaign(j).id == "ron-launch"
        assert (j / "manifest.json").exists()
    assert not list(s.dir.glob("segment_*.mp4"))       # jobs keep copies
    state = json.loads((s.dir / "capture.json").read_text(encoding="utf-8"))
    assert state["status"] == "finished" and state["pieces"] == 7
    assert state["campaign"] == "ron-launch"


def test_short_tail_is_not_a_job(tmp_path):
    f = MockFetcher(pieces=4, runs=1)          # 8 s: one 6 s segment + 2 s
    s = _session(tmp_path, f, max_restarts=0)
    s.run(poll_every=0)
    assert len(s.segments) == 1


def test_pieces_are_deleted_once_no_segment_needs_them(tmp_path):
    f = MockFetcher(pieces=7, runs=1)
    s = _session(tmp_path, f, max_restarts=0)
    s.run(poll_every=0)
    left = sorted(p.name for p in s.pieces_dir.glob("piece_*.ts"))
    # pieces 0..4 are before the next segment's overlap
    assert "piece_000000.ts" not in left and "piece_000006.ts" in left
    assert "piece_000004.ts" not in left


def test_drop_restarts_and_logs_gap(tmp_path):
    f = MockFetcher(pieces=2, runs=3)          # three 4 s runs
    s = _session(tmp_path, f, max_restarts=5)
    s.run(poll_every=0)
    assert f.started == 6                      # 3 runs, then 3 failed retries
    assert len(s.gaps) == 2                    # failed retries add no gaps
    assert {g["after_piece"] for g in s.gaps} == {2, 4}
    assert sum(x["seconds"] for x in s.segments) >= 12 - 0.5


def test_ctrl_c_cuts_last_segment(tmp_path):
    class Stop(MockFetcher):
        def start_recording(self, *a):
            h = super().start_recording(*a)
            outer = self

            class H:
                def poll(self_inner):
                    if outer._n >= 9:
                        raise KeyboardInterrupt
                    return h.poll()

                def stop(self_inner):
                    h.stop()
            return H()
    s = _session(tmp_path, Stop(pieces=50), segment_sec=60)
    s.run(poll_every=0)
    assert s.status == "finished"
    assert len(s.segments) == 1 and s.segments[0]["seconds"] >= 15


def test_newest_piece_waits_while_recording(tmp_path):
    f = MockFetcher(pieces=5, runs=1)
    s = _session(tmp_path, f)
    s.step()
    s.step()
    assert len(s.pieces) == 1                  # second file still "open"


def test_bad_segment_is_logged_not_fatal(tmp_path, monkeypatch):
    import clipforge.capture as cap
    monkeypatch.setattr(cap, "concat_pieces", lambda pieces, out: (_ for _ in
                        ()).throw(CaptureError("join failed")))
    s = _session(tmp_path, MockFetcher(pieces=4), max_restarts=0)
    s.run(poll_every=0)
    assert s.segments[0]["status"] == "failed"
    assert s.segments[0]["error"] == "join failed"


# ---------------------------------------------------------------- worker
def test_worker_runs_in_order_and_survives_failures():
    ran = []

    def run(jd):
        ran.append(jd.name)
        if jd.name == "b":
            raise RuntimeError("boom")
    w = PipelineWorker(run, log=lambda s: None)
    for n in "abc":
        w.add(Path(n))
    w.close()
    assert ran == ["a", "b", "c"]
    assert w.done == [("a", True), ("b", False), ("c", True)]


# ---------------------------------------------------------------- fetch
def test_fetch_vod_ingests_with_campaign(tmp_path):
    c = _campaign(tmp_path)
    f = MockFetcher(owner="Ron")
    jd = fetch_vod(tmp_path, c, "https://www.twitch.tv/videos/1", f,
                   start=60, end=90, today=TODAY)
    assert read_job_campaign(jd).id == "ron-launch"
    assert jd.name.startswith("ron-vod-")
    assert f.downloads == [("https://www.twitch.tv/videos/1", 60, 90)]
    assert not list((tmp_path / "captures" / "downloads").glob("*.mp4"))


@pytest.mark.parametrize("url, owner, start, end, err, word", [
    ("https://kick.com/video/1", "ron", None, None, CampaignRefused,
     "platform"),
    ("https://www.twitch.tv/videos/1", "someone", None, None,
     CampaignRefused, "not listed"),
    ("https://www.twitch.tv/videos/1", None, None, None, CampaignRefused,
     "could not tell"),
    ("https://www.twitch.tv/videos/1", "ron", 90, 60, CaptureError,
     "--from must be before"),
])
def test_fetch_refusals(tmp_path, url, owner, start, end, err, word):
    c = _campaign(tmp_path)
    f = MockFetcher(owner=owner)
    with pytest.raises(err, match=word):
        fetch_vod(tmp_path, c, url, f, start, end, today=TODAY)
    assert f.downloads == []


# ---------------------------------------------------------------- real cmds
def test_real_commands_have_no_login_or_ad_options(tmp_path):
    rf = RealFetcher()
    sl, ff = rf.record_commands("https://www.twitch.tv/ron", tmp_path, 10)
    cmds = [sl, ff, rf.owner_command("https://www.twitch.tv/videos/1"),
            rf.download_command("https://www.twitch.tv/videos/1",
                                tmp_path / "o.mp4", 60, 90),
            rf.download_command("https://kick.com/video/1",
                                tmp_path / "o.mp4", None, None)]
    for cmd in cmds:
        for arg in cmd:
            assert not any(arg.startswith(o) for o in FORBIDDEN_OPTIONS), arg
    assert sl[0] == "streamlink" and "-c" in ff and "copy" in ff
    assert "-segment_time" in ff
    assert "*00:01:00-00:01:30" in cmds[3]
    assert "--download-sections" not in cmds[4]


def test_real_fetcher_says_how_to_install(monkeypatch, tmp_path):
    monkeypatch.setattr("shutil.which", lambda t, *a, **k: None)
    with pytest.raises(CaptureError, match="pip install streamlink"):
        RealFetcher().start_recording("https://www.twitch.tv/ron", tmp_path,
                                      10)
    with pytest.raises(CaptureError, match="pip install yt-dlp"):
        RealFetcher().video_owner("https://www.twitch.tv/videos/1")


# ---------------------------------------------------------------- CLI
def _cli(*args, ws, env=None):
    import os
    e = {**os.environ, "CLIPFORGE_FETCHER": "mock", **(env or {})}
    e.pop("ANTHROPIC_API_KEY", None)
    return subprocess.run(
        [sys.executable, "-m", "clipforge.cli", *args, "--workspace", str(ws)],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8", env=e,
        timeout=600)


def test_cli_record_refuses_unlisted_channel(tmp_path):
    _campaign(tmp_path)
    p = _cli("record", "someone", "--campaign", "ron-launch", ws=tmp_path)
    assert p.returncode == 2 and "not listed" in p.stderr
    assert not (tmp_path / "captures").exists()


@pytest.mark.parametrize("args, word", [
    (["record", "ron", "--campaign", "Bad Id"], "campaign ids"),
    (["record", "ron", "--campaign", "nope"], "not in campaigns.json"),
    (["record", "ron", "--campaign", "ron-launch", "--segment", "5s"],
     "--segment"),
    (["record", "ron", "--campaign", "ron-launch", "--overlap", "400"],
     "--overlap"),
    (["fetch", "https://www.twitch.tv/videos/1", "--campaign", "ron-launch",
      "--from", "abc"], "times look like"),
])
def test_cli_argument_errors(tmp_path, args, word):
    _campaign(tmp_path)
    p = _cli(*args, ws=tmp_path)
    assert p.returncode == 2 and word in p.stderr


def test_cli_fetch_and_pipeline(tmp_path):
    """Mock fetch, then the worker runs the mock pipeline on the job."""
    # The CLI uses the real clock, so the campaign must be open today.
    _campaign(tmp_path,
              expires=(date.today() + timedelta(days=365)).isoformat())
    p = _cli("fetch", "https://www.twitch.tv/videos/1", "--campaign",
             "ron-launch", ws=tmp_path,
             env={"CLIPFORGE_ASR": "mock", "CLIPFORGE_HL": "mock",
                  "CLIPFORGE_DETECTOR": "haar"})
    assert p.returncode == 0, p.stderr[-800:]
    (jd,) = [d for d in tmp_path.iterdir() if d.name.startswith("ron-vod-")]
    m = json.loads((jd / "manifest.json").read_text(encoding="utf-8"))
    assert m["stage"] == "rendered"
    assert read_job_campaign(jd).id == "ron-launch"


def test_segment_records_place_jobs_in_the_recording(tmp_path):
    from clipforge.capture import read_segment_record
    jobs = []
    s = _session(tmp_path, MockFetcher(pieces=7, runs=1), max_restarts=0,
                 on_job=jobs.append)
    s.run(poll_every=0)
    recs = [read_segment_record(j) for j in jobs]
    assert [r["index"] for r in recs] == [0, 1]
    assert {r["session"] for r in recs} == {s.name}
    assert recs[0]["offset_sec"] == 0
    # job 1 starts at piece 2 (its overlap): two 2 s pieces in
    assert abs(recs[1]["offset_sec"] - sum(
        p.seconds for p in s.pieces[:2])) < 1e-3   # rounded to ms


@pytest.mark.parametrize("junk", ["", "{", "[]", '{"session": "a"}',
                                  '{"session": "a", "index": true, '
                                  '"offset_sec": 0}',
                                  '{"session": "a", "index": 1, '
                                  '"offset_sec": "0"}'])
def test_damaged_segment_record_is_none(tmp_path, junk):
    from clipforge.capture import SEGMENT_FILE, read_segment_record
    (tmp_path / SEGMENT_FILE).write_text(junk, encoding="utf-8")
    assert read_segment_record(tmp_path) is None
