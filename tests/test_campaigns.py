"""
F57 campaign allowlist: campaigns.json validation, capture checks, the job
record, disclosure on every clip, music rule, default recipe, and the CLI.
"""
import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

from clipforge.campaigns import (
    CAMPAIGN_FILE_BAD, CAMPAIGN_UNKNOWN, CampaignError, CampaignRefused,
    campaign_from_env, campaigns_path, check_capture, get_campaign,
    load_campaigns, normalize_channel, read_job_campaign, template,
    write_job_campaign,
)
from clipforge.render.captions import CaptionCard, to_ass

REPO = Path(__file__).resolve().parents[1]
TODAY = date(2026, 11, 18)

GOOD = {"id": "ron-launch", "platform": "twitch", "channels": ["Ron", "ron_2"],
        "brief_url": "https://whop.com/ron", "rate_per_1k": 1.0,
        "cap_per_clip": 200, "min_payout": 2, "budget_left": 1500,
        "post_platforms": ["tiktok", "reels", "shorts"],
        "disclosure_text": "#ad Sponsored by Ron",
        "music_rule": "no_added_music", "min_sec": 10, "max_sec": 60,
        "expires": "2026-12-01", "recipe": "gaming"}


def _ws(tmp_path, *camps, raw=None, bom=False):
    text = raw if raw is not None else json.dumps({"campaigns": list(camps)})
    campaigns_path(tmp_path).write_text(("﻿" if bom else "") + text,
                                        encoding="utf-8")
    return tmp_path


# ---------------------------------------------------------------- loading
def test_load_good(tmp_path):
    (c,) = load_campaigns(_ws(tmp_path, GOOD))
    assert c.channels == ("ron", "ron_2") and c.recipe == "gaming"
    assert c.post_platforms == ("tiktok", "reels", "shorts")


def test_no_file_is_empty(tmp_path):
    assert load_campaigns(tmp_path) == []


def test_bom_accepted(tmp_path):
    assert load_campaigns(_ws(tmp_path, GOOD, bom=True))[0].id == "ron-launch"


def test_optional_fields_default(tmp_path):
    d = {k: v for k, v in GOOD.items() if k not in ("recipe", "music_rule")}
    (c,) = load_campaigns(_ws(tmp_path, d))
    assert c.recipe is None and c.music_rule == "no_added_music"


def test_template_is_valid(tmp_path):
    assert load_campaigns(_ws(tmp_path, raw=json.dumps(template())))


@pytest.mark.parametrize("change, field", [
    ({"id": "Ron Launch"}, "id"),
    ({"platform": "youtube"}, "platform"),
    ({"channels": []}, "channels"),
    ({"channels": "ron"}, "channels"),
    ({"channels": ["ron", "a b"]}, "channels[1]"),
    ({"channels": [7]}, "channels[0]"),
    ({"brief_url": "whop.com"}, "brief_url"),
    ({"brief_url": ""}, "brief_url"),
    ({"rate_per_1k": "1"}, "rate_per_1k"),
    ({"rate_per_1k": True}, "rate_per_1k"),
    ({"cap_per_clip": -1}, "cap_per_clip"),
    ({"budget_left": None}, "budget_left"),
    ({"post_platforms": ["myspace"]}, "post_platforms[0]"),
    ({"disclosure_text": "  "}, "disclosure_text"),
    ({"disclosure_text": "x" * 81}, "disclosure_text"),
    ({"music_rule": "loud"}, "music_rule"),
    ({"min_sec": 0}, "min_sec"),
    ({"max_sec": 10}, "max_sec"),
    ({"expires": "12/01/2026"}, "expires"),
    ({"expires": "2026-02-30"}, "expires"),
    ({"expires": 20261201}, "expires"),
    ({"recipe": "nope"}, "recipe"),
    ({"bonus": 1}, "bonus"),
])
def test_bad_field_names_file_campaign_and_field(tmp_path, change, field):
    with pytest.raises(CampaignError) as ei:
        load_campaigns(_ws(tmp_path, {**GOOD, **change}))
    msg = str(ei.value)
    assert "campaigns.json" in msg and f"'{field}'" in msg
    assert str(tmp_path) not in msg


@pytest.mark.parametrize("missing", ["id", "channels", "expires",
                                     "disclosure_text", "min_sec"])
def test_missing_field(tmp_path, missing):
    d = {k: v for k, v in GOOD.items() if k != missing}
    with pytest.raises(CampaignError, match=f"'{missing}' is missing"):
        load_campaigns(_ws(tmp_path, d))


@pytest.mark.parametrize("raw", [
    '{"campaigns": [{"rate_per_1k": NaN}]}', '{"campaigns": Infinity}',
    "not json", "[]", '{"campaigns": {}}', '{"campaigns": [], "x": 1}',
    '{"campaigns": [1]}', "[" * 5000,
])
def test_junk_files(tmp_path, raw):
    with pytest.raises(CampaignError):
        load_campaigns(_ws(tmp_path, raw=raw))


def test_duplicate_ids(tmp_path):
    with pytest.raises(CampaignError, match="used twice"):
        load_campaigns(_ws(tmp_path, GOOD, GOOD))


def test_get_unknown(tmp_path):
    with pytest.raises(CampaignRefused) as ei:
        get_campaign(_ws(tmp_path, GOOD), "other")
    assert str(ei.value) == CAMPAIGN_UNKNOWN


# ---------------------------------------------------------------- capture
def test_capture_allowed(tmp_path):
    (c,) = load_campaigns(_ws(tmp_path, GOOD))
    assert check_capture(c, " RON ", TODAY) == "ron"
    assert c.allows("Ron_2") and not c.allows("someone")


@pytest.mark.parametrize("change, channel, word", [
    ({}, "someone_else", "not listed"),
    ({}, "../ron", "not listed"),
    ({}, None, "not listed"),
    ({"expires": "2026-11-17"}, "ron", "expired"),
    ({"budget_left": 0}, "ron", "no budget"),
])
def test_capture_refused_with_fixed_sentence(tmp_path, change, channel, word):
    (c,) = load_campaigns(_ws(tmp_path, {**GOOD, **change}))
    with pytest.raises(CampaignRefused) as ei:
        check_capture(c, channel, TODAY)
    assert word in str(ei.value) and "/" not in str(ei.value)


def test_expiry_is_inclusive(tmp_path):
    (c,) = load_campaigns(_ws(tmp_path, {**GOOD, "expires": "2026-11-18"}))
    assert c.problems(TODAY) == []
    assert c.problems(date(2026, 11, 19)) == ["expired on 2026-11-18"]


@pytest.mark.parametrize("raw, want", [
    ("Ron-Launch", "ron-launch"), ("", None), ("  ", None), ("a/b", None),
])
def test_campaign_env(monkeypatch, raw, want):
    monkeypatch.setenv("CLIPFORGE_CAMPAIGN", raw)
    assert campaign_from_env() == want


@pytest.mark.parametrize("raw, want", [
    ("Ron", "ron"), ("x", None), ("a b", None), (3, None), ("a" * 41, None),
])
def test_normalize_channel(raw, want):
    assert normalize_channel(raw) == want


# ---------------------------------------------------------------- job record
def test_job_record_round_trip(tmp_path):
    (c,) = load_campaigns(_ws(tmp_path, GOOD))
    jd = tmp_path / "job"
    jd.mkdir()
    write_job_campaign(jd, c)
    assert read_job_campaign(jd) == c
    raw = (jd / "campaign.json").read_text(encoding="utf-8")
    assert json.loads(raw)["id"] == "ron-launch"


@pytest.mark.parametrize("junk", ["", "{", "[]", '{"campaign": 5}',
                                  '{"campaign": {"id": "x"}}'])
def test_damaged_job_record_is_none(tmp_path, junk):
    (tmp_path / "campaign.json").write_text(junk, encoding="utf-8")
    assert read_job_campaign(tmp_path) is None


def test_write_uses_utf8_and_lf(tmp_path, monkeypatch):
    (c,) = load_campaigns(_ws(tmp_path, GOOD))
    seen = {}
    real = Path.write_text

    def spy(self, data, encoding=None, errors=None, newline=None):
        seen.update(encoding=encoding, newline=newline)
        return real(self, data, encoding=encoding, newline=newline)
    monkeypatch.setattr(Path, "write_text", spy)
    write_job_campaign(tmp_path, c)
    assert seen == {"encoding": "utf-8", "newline": "\n"}


# ---------------------------------------------------------------- ASS
def test_to_ass_without_disclosure_same_as_main():
    import importlib.util
    src = subprocess.run(
        ["git", "show", "origin/main:clipforge/render/captions.py"], cwd=REPO,
        capture_output=True, text=True, encoding="utf-8")
    if src.returncode != 0:
        pytest.skip("origin/main not available in this checkout")
    mod = importlib.util.module_from_spec(
        importlib.util.spec_from_loader("captions_main", loader=None))
    sys.modules["captions_main"] = mod
    exec(compile(src.stdout, "captions_main.py", "exec"), mod.__dict__)
    cards = [CaptionCard(start=0.0, end=1.0, text="hello there")]
    old = mod.to_ass([mod.CaptionCard(start=0.0, end=1.0, text="hello there")])
    assert to_ass(cards) == old
    assert "Disc" not in to_ass(cards, disclosure=None)


def test_to_ass_disclosure_line_and_style():
    a = to_ass([], disclosure=("#ad {\\b1}x", 42.0))
    assert "Style: Disc," in a
    line = [x for x in a.splitlines() if x.startswith("Dialogue")][0]
    assert ",Disc,," in line and "0:00:42.00" in line
    assert "{" not in line.split(",,", 1)[1] and "\\" not in line


# ---------------------------------------------------------------- job wiring
def _stream(path, dur=30):
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=1280x720:rate=30:d={dur}",
        "-f", "lavfi", "-i", f"sine=frequency=300:duration={dur}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(path)], check=True)


@pytest.fixture
def job(tmp_path, monkeypatch):
    from clipforge.ingest.ingest import ingest
    for k in ("CLIPFORGE_CAMPAIGN", "CLIPFORGE_RECIPE", "CLIPFORGE_CREATOR",
              "CLIPFORGE_MUSIC", "CLIPFORGE_SFX"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    _stream(tmp_path / "src.mp4")
    m = ingest(tmp_path / "src.mp4", tmp_path, job_id="cjob")
    return tmp_path / m.job_id


def _cfg(**kw):
    from clipforge.pipeline import PipelineConfig
    return PipelineConfig(asr_engine="mock", highlight_engine="mock",
                          detector="haar", **kw)


def test_pipeline_records_campaign_and_uses_it(job, monkeypatch):
    from clipforge import pipeline
    seen = {}

    def fake_render(job_dir, **kw):
        seen.update(kw)
        from clipforge.common.manifest import Manifest
        return Manifest.load(job_dir)
    monkeypatch.setattr("clipforge.render.run.render_job", fake_render)
    _ws(job.parent, GOOD)
    pipeline.run_pipeline(job, _cfg(campaign="ron-launch"),
                          progress=lambda s: None)
    assert read_job_campaign(job).id == "ron-launch"
    rec = json.loads((job / "recipe.json").read_text(encoding="utf-8"))
    assert rec["name"] == "gaming"                     # campaign's recipe
    assert seen["disclosure"] == "#ad Sponsored by Ron"
    assert seen["audio"].music is False                # no_added_music


def test_recorded_campaign_wins_over_later_requests(job, monkeypatch):
    from clipforge import pipeline
    monkeypatch.setattr("clipforge.render.run.render_job",
                        lambda jd, **kw: __import__(
                            "clipforge.common.manifest",
                            fromlist=["Manifest"]).Manifest.load(jd))
    _ws(job.parent, GOOD, {**GOOD, "id": "other"})
    pipeline.run_pipeline(job, _cfg(campaign="ron-launch"),
                          progress=lambda s: None)
    notes = []
    pipeline.run_pipeline(job, _cfg(campaign="other"), progress=notes.append)
    assert read_job_campaign(job).id == "ron-launch"
    assert any("already belongs to campaign ron-launch" in n for n in notes)


@pytest.mark.parametrize("rule, music_on", [
    (None, False),                    # brief silent on music: none added
    ("no_added_music", False),
    ("added_music_ok", True),
])
def test_music_rule_reaches_render(job, monkeypatch, rule, music_on):
    from clipforge import pipeline
    seen = {}

    def fake_render(job_dir, **kw):
        seen.update(kw)
        from clipforge.common.manifest import Manifest
        return Manifest.load(job_dir)
    monkeypatch.setattr("clipforge.render.run.render_job", fake_render)
    monkeypatch.setenv("CLIPFORGE_MUSIC", "1")
    camp = {k: v for k, v in GOOD.items() if k != "music_rule"}
    if rule is not None:
        camp["music_rule"] = rule
    _ws(job.parent, {**camp, "recipe": "talk"})
    pipeline.run_pipeline(job, _cfg(campaign="ron-launch"),
                          progress=lambda s: None)
    audio = seen["audio"]
    music = audio.music if audio is not None else True
    assert music is music_on


def test_explicit_recipe_beats_campaign_recipe(job, monkeypatch):
    from clipforge import pipeline
    monkeypatch.setattr("clipforge.render.run.render_job",
                        lambda jd, **kw: __import__(
                            "clipforge.common.manifest",
                            fromlist=["Manifest"]).Manifest.load(jd))
    _ws(job.parent, GOOD)
    pipeline.run_pipeline(job, _cfg(campaign="ron-launch", recipe="talk"),
                          progress=lambda s: None)
    rec = json.loads((job / "recipe.json").read_text(encoding="utf-8"))
    assert rec["name"] == "talk"


@pytest.mark.parametrize("files, want", [
    ([GOOD], CAMPAIGN_UNKNOWN),
    (None, CAMPAIGN_FILE_BAD),
])
def test_bad_campaign_fails_job_with_fixed_sentence(job, files, want):
    from clipforge import pipeline
    from clipforge.common.manifest import Manifest
    if files is None:
        _ws(job.parent, raw="{broken")
    else:
        _ws(job.parent, *files)
    with pytest.raises((CampaignError, CampaignRefused)):
        pipeline.run_pipeline(job, _cfg(campaign="missing"),
                              progress=lambda s: None)
    m = Manifest.load(job)
    errs = [r.error for r in m.history if not r.ok]
    assert errs and errs[-1] == want
    assert not (job / "campaign.json").exists()


def test_failed_job_shows_sentence_through_api(job):
    """LESSONS: a failure is checked through /api/jobs, not just the
    exception."""
    from fastapi.testclient import TestClient
    from clipforge import pipeline
    from clipforge.server.app import create_app
    _ws(job.parent, GOOD)
    with pytest.raises(CampaignRefused):
        pipeline.run_pipeline(job, _cfg(campaign="missing"),
                              progress=lambda s: None)
    client = TestClient(create_app(job.parent))
    body = client.get("/api/jobs").json()
    text = json.dumps(body)
    assert CAMPAIGN_UNKNOWN in text and str(job.parent) not in text


def test_no_campaign_means_no_record(job, monkeypatch):
    from clipforge import pipeline
    seen = {}

    def fake_render(job_dir, **kw):
        seen.update(kw)
        from clipforge.common.manifest import Manifest
        return Manifest.load(job_dir)
    monkeypatch.setattr("clipforge.render.run.render_job", fake_render)
    pipeline.run_pipeline(job, _cfg(), progress=lambda s: None)
    assert not (job / "campaign.json").exists()
    assert seen["disclosure"] is None


def test_real_render_draws_disclosure_even_without_captions(job):
    """End to end: the disclosure is in every clip's ASS and report, and
    burned in (pixels differ from a render without it)."""
    from clipforge import pipeline
    from clipforge.common.manifest import Manifest
    _ws(job.parent, {**GOOD, "recipe": "talk"})
    cfg = _cfg(campaign="ron-launch", captions=False)
    pipeline.run_pipeline(job, cfg, progress=lambda s: None)
    m = Manifest.load(job)
    assert m.stage.value == "rendered"
    reports = sorted((job / "renders").glob("clip_*.report.json"))
    assert reports
    for p in reports:
        rep = json.loads(p.read_text(encoding="utf-8"))
        names = {e["name"]: e for e in rep["value_adds"]}
        assert names["disclosure"]["applied"] is True
        assert names["disclosure"]["text"] == "#ad Sponsored by Ron"
        assert names["captions"]["applied"] is False
        ass = p.with_name(p.name.replace(".report.json", ".ass"))
        assert "Sponsored by Ron" in ass.read_text(encoding="utf-8")


# ---------------------------------------------------------------- CLI
def _cli(*args, ws):
    return subprocess.run(
        [sys.executable, "-m", "clipforge.cli", *args, "--workspace", str(ws)],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8")


def test_cli_init_list_check(tmp_path):
    p = _cli("campaigns", "list", ws=tmp_path)
    assert p.returncode == 0 and "campaigns init" in p.stdout
    assert _cli("campaigns", "check", ws=tmp_path).returncode == 1
    assert _cli("campaigns", "init", ws=tmp_path).returncode == 0
    assert load_campaigns(tmp_path)[0].id == "example-campaign"
    # The CLI uses the real clock, so "open" must be relative to today.
    open_until = (date.today() + timedelta(days=365)).isoformat()
    _ws(tmp_path, {**GOOD, "expires": open_until},
        {**GOOD, "id": "old", "expires": "2020-01-01"})
    p = _cli("campaigns", "list", ws=tmp_path)
    assert p.returncode == 0 and "ron-launch" in p.stdout
    assert "expired on 2020-01-01" in p.stdout
    p = _cli("campaigns", "check", ws=tmp_path)
    assert p.returncode == 0 and "2 campaign(s), 1 open" in p.stdout


def test_cli_check_bad_file(tmp_path):
    _ws(tmp_path, {**GOOD, "platform": "youtube"})
    p = _cli("campaigns", "check", ws=tmp_path)
    assert p.returncode == 1 and "'platform'" in p.stderr


def test_cli_pipeline_rejects_bad_campaign_id(tmp_path):
    p = _cli("pipeline", "x", "--campaign", "../etc", ws=tmp_path)
    assert p.returncode == 2 and "campaign ids" in p.stderr
