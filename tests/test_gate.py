"""
F59 gate v0: strike counting (0, 1 and max strikes), each hard fail,
required and ignored checks, missing input, shadow changes nothing but the
log and the gate section, enforce removes the video, the log and report.
"""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from clipforge.quality.gate import (
    DEFAULT_MAX_STRIKES, LOG_FILE, Check, GateSettings, check_campaign_rules,
    check_duration, check_hook, check_media, check_speech_start,
    check_stranger, check_words_per_sec, decide, gate_job, gate_report,
    loudness_peak_db, mode_from_env,
)
from clipforge.quality.report import ClipReport

REPO = Path(__file__).resolve().parents[1]


def _soft(*results):
    names = ["speech_first_3s", "words_per_sec", "stranger_check",
             "loudness_peak", "hook_score"]
    calls = []

    def fn(name, res):
        def run():
            calls.append(name)
            return Check(name, "soft", res, 1, 1)
        return run
    return [(n, fn(n, r)) for n, r in zip(names, results)], calls


HARD_OK = [Check(n, "hard", "pass") for n in
           ("media_readable", "duration_limits", "campaign_rules",
            "duplicate")]


# ---------------------------------------------------------------- decide
@pytest.mark.parametrize("results, decision, strikes", [
    (["pass"] * 5, "keep", 0),
    (["fail", "pass", "pass", "pass", "pass"], "keep", 1),
    (["fail", "fail", "pass", "pass", "pass"], "remove", 2),
    (["skipped"] * 5, "keep", 0),
])
def test_strikes(results, decision, strikes):
    soft, _ = _soft(*results)
    checks, dec, n, why = decide(list(HARD_OK), soft, GateSettings())
    assert (dec, n) == (decision, strikes)
    if dec == "remove":
        assert "2 strikes" in why


def test_one_weak_signal_never_removes():
    for i in range(5):
        res = ["pass"] * 5
        res[i] = "fail"
        soft, _ = _soft(*res)
        assert decide(list(HARD_OK), soft, GateSettings())[1] == "keep"


def test_stops_at_max_strikes_cheapest_first():
    soft, calls = _soft("fail", "fail", "pass", "pass", "pass")
    checks, *_ = decide(list(HARD_OK), soft, GateSettings())
    assert calls == ["speech_first_3s", "words_per_sec"]
    assert [c.result for c in checks[4:]] == ["fail", "fail", "not_run",
                                              "not_run", "not_run"]


def test_max_strikes_per_recipe():
    soft, _ = _soft("fail", "fail", "pass", "pass", "pass")
    assert decide(list(HARD_OK), soft,
                  GateSettings(max_strikes=3))[1] == "keep"


@pytest.mark.parametrize("bad", ["media_readable", "duration_limits",
                                 "campaign_rules", "duplicate"])
def test_each_hard_fail_removes(bad):
    hard = [Check(c.name, "hard", "fail" if c.name == bad else "pass")
            for c in HARD_OK]
    soft, calls = _soft(*["pass"] * 5)
    checks, dec, n, why = decide(hard, soft, GateSettings())
    assert dec == "remove" and why == f"hard fail: {bad}"
    assert calls == []                     # no soft check runs


def test_required_check_removes_alone():
    soft, _ = _soft("pass", "pass", "fail", "pass", "pass")
    s = GateSettings(required=("stranger_check",))
    _, dec, _, why = decide(list(HARD_OK), soft, s)
    assert dec == "remove" and "required check failed" in why


def test_ignored_checks():
    soft, calls = _soft("fail", "fail", "pass", "pass", "pass")
    s = GateSettings(ignored=("words_per_sec",))
    checks, dec, n, _ = decide(list(HARD_OK), soft, s)
    assert dec == "keep" and n == 1 and "words_per_sec" not in calls
    hard = [Check("duplicate", "hard", "fail")] + HARD_OK[:3]
    s = GateSettings(ignored=("duplicate",))
    assert decide(hard, _soft(*["pass"] * 5)[0], s)[1] == "keep"


@pytest.mark.parametrize("raw, want", [
    ("", "shadow"), ("  ", "shadow"), ("junk", "shadow"), ("OFF", "off"),
    ("enforce", "enforce"),
])
def test_mode_env(monkeypatch, raw, want):
    monkeypatch.setenv("CLIPFORGE_GATE", raw)
    assert mode_from_env() == want


# ---------------------------------------------------------------- checks
class W:
    def __init__(self, start):
        self.start = start


def test_speech_and_wps():
    words = [W(10.5), W(11), W(12), W(20)]
    assert check_speech_start(words, 10, 1).result == "pass"
    assert check_speech_start(words, 13, 1).result == "fail"
    assert check_speech_start(None, 10, 1).result == "skipped"
    c = check_words_per_sec(words, 10, 20, 1.2)
    assert c.result == "fail" and c.value == 0.3
    assert check_words_per_sec(words, 10, 12, 1.0).result == "pass"
    assert check_words_per_sec(None, 0, 1, 1).result == "skipped"


def test_stranger_and_hook():
    from clipforge.highlight.schema import StrangerCheck

    class C:
        stranger_check = StrangerCheck(passed=False, reason="inside joke")
    assert check_stranger(C()).result == "fail"
    assert check_stranger(None).result == "skipped"
    assert check_hook(ClipReport(clip_id=1, hook_score={"total": 70}),
                      50).result == "pass"
    assert check_hook(ClipReport(clip_id=1, hook_score={"total": 20}),
                      50).result == "fail"
    for junk in (None, {}, {"total": "x"}, {"total": True}):
        assert check_hook(ClipReport(clip_id=1, hook_score=junk),
                          50).result == "skipped"


def test_duration_and_rules():
    class Camp:
        min_sec, max_sec, music_rule = 10.0, 60.0, "no_added_music"
    assert check_duration(30, Camp).result == "pass"
    assert check_duration(70, Camp).result == "fail"
    assert check_duration(70, None).result == "skipped"
    ok = ClipReport(clip_id=1, value_adds=[{"name": "disclosure",
                                            "applied": True}])
    assert check_campaign_rules(ok, Camp).result == "pass"
    no_disc = ClipReport(clip_id=1, value_adds=[])
    assert "disclosure" in check_campaign_rules(no_disc, Camp).reason
    music = ClipReport(clip_id=1, value_adds=ok.value_adds,
                       audio_layer={"applied": True,
                                    "music": {"applied": True}})
    assert check_campaign_rules(music, Camp).result == "fail"
    assert check_campaign_rules(no_disc, None).result == "skipped"


def test_media(tmp_path):
    assert check_media(tmp_path / "none.mp4").result == "fail"
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")
    assert check_media(junk).result == "fail"


def test_loudness_peak():
    from clipforge.audio.layer import SR
    t = np.zeros((SR * 4, 2), dtype=np.float32)
    t[:] = 0.01
    t[SR * 2:SR * 2 + SR // 2] = 0.5           # one loud moment
    assert loudness_peak_db(t) > 20
    flat = np.full((SR * 4, 2), 0.05, dtype=np.float32)
    assert loudness_peak_db(flat) < 1
    assert loudness_peak_db(np.zeros((SR * 4, 2))) is None
    assert loudness_peak_db(None) is None


# ---------------------------------------------------------------- recipe
def test_recipe_gate_section(tmp_path):
    from clipforge.recipes import RecipeError, load_recipe, load_recipe_file
    g = GateSettings.from_recipe(load_recipe("gaming"))
    assert g.max_strikes == 2 and g.thresholds["words_per_sec"] == 0.6
    assert GateSettings.from_recipe(None).max_strikes == DEFAULT_MAX_STRIKES
    base = json.loads((REPO / "clipforge/recipes/files/talk.json")
                      .read_text(encoding="utf-8"))
    p = tmp_path / "talk.json"
    for bad, field in [({"max_strikes": 0}, "gate.max_strikes"),
                       ({"max_strikes": True}, "gate.max_strikes"),
                       ({"required": ["nope"]}, "gate.required"),
                       ({"required": ["duplicate"]}, "gate.required"),
                       ({"required": ["hook_score"],
                         "ignored": ["hook_score"]}, "gate.ignored"),
                       ({"thresholds": {"hook_score": -1}},
                        "gate.thresholds.hook_score"),
                       ({"thresholds": {"stranger_check": 1}},
                        "gate.thresholds.stranger_check"),
                       ({"extra": 1}, "gate.extra"), ("x", "gate")]:
        p.write_text(json.dumps({**base, "gate": bad}), encoding="utf-8")
        with pytest.raises(RecipeError, match=f"'{field}'"):
            load_recipe_file(p)


# ---------------------------------------------------------------- job level
def _stream(path, dur=30):
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=1280x720:rate=30:d={dur}",
        "-f", "lavfi", "-i", f"sine=frequency=300:duration={dur}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(path)], check=True)


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    """A rendered mock job with the gate off; copied per test."""
    import os
    from clipforge.ingest.ingest import ingest
    from clipforge.pipeline import PipelineConfig, run_pipeline
    old = {k: os.environ.pop(k, None) for k in
           ("CLIPFORGE_GATE", "CLIPFORGE_CAMPAIGN", "CLIPFORGE_RECIPE",
            "ANTHROPIC_API_KEY")}
    os.environ["CLIPFORGE_GATE"] = "off"
    try:
        ws = tmp_path_factory.mktemp("gws")
        _stream(ws / "src.mp4")
        m = ingest(ws / "src.mp4", ws, job_id="gjob")
        run_pipeline(ws / m.job_id, PipelineConfig(
            asr_engine="mock", highlight_engine="mock", detector="haar"),
            progress=lambda s: None)
    finally:
        for k, v in old.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
    return ws / "gjob"


@pytest.fixture
def job(rendered, tmp_path):
    import shutil
    dst = tmp_path / "gjob"
    shutil.copytree(rendered, dst)
    return dst


def _hashes(job_dir):
    out = {}
    for p in sorted(job_dir.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(job_dir))] = hashlib.sha256(
                p.read_bytes()).hexdigest()
    return out


def _reports(job_dir):
    return {p.name: json.loads(p.read_text(encoding="utf-8"))
            for p in (job_dir / "renders").glob("clip_*.report.json")}


def test_shadow_changes_only_the_log_and_gate_section(job):
    before_files = _hashes(job)
    before_reports = _reports(job)
    out = gate_job(job, mode="shadow")
    assert out
    after_files = _hashes(job)
    changed = {k for k in after_files if after_files[k] != before_files[k]}
    assert changed and all(k.endswith(".report.json") for k in changed)
    assert set(after_files) == set(before_files)     # nothing removed
    for name, rep in _reports(job).items():
        gate = rep.pop("gate")
        assert gate["mode"] == "shadow" and gate["removed"] is False
        assert gate["decision"] in ("keep", "remove")
        old = dict(before_reports[name])
        old.pop("gate", None)
        assert rep == old
    assert (job.parent / LOG_FILE).exists()


def test_gate_rows_and_report(job):
    gate_job(job, mode="shadow")
    with open(job.parent / LOG_FILE, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    clips = {r["clip"] for r in rows}
    assert len(rows) == 9 * len(clips)               # one row per check
    assert {r["mode"] for r in rows} == {"shadow"}
    assert {r["check"] for r in rows} >= {"media_readable", "hook_score"}
    # no campaign: the campaign checks are skipped, never failed
    assert {r["result"] for r in rows if r["check"] in
            ("duration_limits", "campaign_rules")} == {"skipped"}
    text = gate_report(job.parent)
    assert "media_readable" in text and "decisions:" in text


def test_rerun_is_idempotent(job):
    gate_job(job, mode="shadow")
    n = len((job.parent / LOG_FILE).read_text(encoding="utf-8").splitlines())
    gate_job(job, mode="shadow")
    assert len((job.parent / LOG_FILE).read_text(
        encoding="utf-8").splitlines()) == n


def test_enforce_removes_video_keeps_report(job, monkeypatch):
    import clipforge.quality.gate as g
    real = g.check_speech_start
    monkeypatch.setattr(g, "check_speech_start", lambda *a: Check(
        "speech_first_3s", "soft", "fail", 0, 1))
    monkeypatch.setattr(g, "check_words_per_sec", lambda *a: Check(
        "words_per_sec", "soft", "fail", 0, 1))
    out = gate_job(job, mode="enforce")
    assert set(out.values()) == {"remove"}
    for cid in out:
        assert not (job / "renders" / f"clip_{cid:03d}.mp4").exists()
        rep = json.loads((job / "renders" /
                          f"clip_{cid:03d}.report.json").read_text(
                              encoding="utf-8"))
        assert rep["gate"]["removed"] is True
        assert rep["gate"]["strikes"] == 2
    assert (job / "candidates.json").exists() or any(job.glob("cand*"))
    assert real is not None


def test_duplicate_loses_to_better_clip(job):
    from clipforge.common.manifest import Manifest
    from clipforge.refine.refine import RefinedSet
    m = Manifest.load(job)
    rs = RefinedSet.load(job / m.refined_path)
    if len(rs.clips) < 2:
        pytest.skip("mock produced one clip")
    a, b = rs.clips[0], rs.clips[1]
    rs.clips[1] = a.model_copy(update={"id": b.id,      # same moment twice
                                       "candidate_id": b.candidate_id})
    rs.save(job / m.refined_path)
    gate_job(job, mode="shadow")
    reps = _reports(job)
    dups = [r for r in reps.values() if r["gate"]["why"] ==
            "hard fail: duplicate"]
    assert len(dups) == 1


def test_missing_inputs_are_skipped_never_crash(job):
    from clipforge.common.manifest import Manifest
    m = Manifest.load(job)
    (job / m.transcript_path).unlink()
    if m.candidates_path:
        (job / m.candidates_path).write_text("{junk", encoding="utf-8")
    out = gate_job(job, mode="shadow")
    assert out
    reached = 0
    for rep in _reports(job).values():
        if rep["gate"]["why"].startswith("hard fail"):
            continue                # e.g. a duplicate: soft checks not run
        reached += 1
        res = {c["name"]: c["result"] for c in rep["gate"]["checks"]}
        assert res["speech_first_3s"] == "skipped"
        assert res["words_per_sec"] == "skipped"
        assert res["stranger_check"] == "skipped"
    assert reached


def test_off_does_nothing(job):
    before = _hashes(job)
    assert gate_job(job, mode="off") == {}
    assert _hashes(job) == before and not (job.parent / LOG_FILE).exists()


def test_pipeline_runs_gate_in_shadow_by_default(job, monkeypatch):
    from clipforge.pipeline import PipelineConfig, run_pipeline
    monkeypatch.delenv("CLIPFORGE_GATE", raising=False)
    notes = []
    run_pipeline(job, PipelineConfig(asr_engine="mock",
                                     highlight_engine="mock",
                                     detector="haar"), progress=notes.append)
    assert any(n.startswith("gate (shadow): would remove") for n in notes)
    assert all("gate" in r for r in _reports(job).values())


def test_pipeline_survives_a_broken_gate(job, monkeypatch):
    from clipforge.pipeline import PipelineConfig, run_pipeline
    monkeypatch.setenv("CLIPFORGE_GATE", "shadow")
    monkeypatch.setattr("clipforge.quality.gate.gate_job",
                        lambda *a, **k: 1 / 0)
    m = run_pipeline(job, PipelineConfig(asr_engine="mock",
                                         highlight_engine="mock",
                                         detector="haar"),
                     progress=lambda s: None)
    assert m.stage.value == "rendered"


def test_cli_gate_report(job):
    p = subprocess.run([sys.executable, "-m", "clipforge.cli", "gate",
                        "report", "--workspace", str(job.parent)], cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8")
    assert p.returncode == 0 and "No gate log yet" in p.stdout
    gate_job(job, mode="shadow")
    p = subprocess.run([sys.executable, "-m", "clipforge.cli", "gate",
                        "report", "--workspace", str(job.parent)], cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8")
    assert "clips by strikes" in p.stdout


def test_log_written_with_utf8_and_csv_newline(job, monkeypatch):
    import builtins
    seen = []
    real = builtins.open

    def spy(file, mode="r", *a, **k):
        if str(file).endswith(LOG_FILE) and "a" in mode:
            seen.append((k.get("encoding"), k.get("newline")))
        return real(file, mode, *a, **k)
    monkeypatch.setattr(builtins, "open", spy)
    gate_job(job, mode="shadow")
    assert seen == [("utf-8", "")]


# ------------------------------------------- duplicates across segments
def _sibling(rendered, ws, name, session, index, offset):
    import shutil
    from clipforge.capture import write_segment_record
    dst = ws / name
    shutil.copytree(rendered, dst)
    write_segment_record(dst, session, index, offset, 30.0)
    return dst


def _decisions(job):
    return {r["clip_id"]: r["gate"] for r in _reports(job).values()}


def test_same_moment_in_next_segment_is_a_duplicate(rendered, tmp_path):
    a = _sibling(rendered, tmp_path, "rec-s000", "rec", 0, 0.0)
    b = _sibling(rendered, tmp_path, "rec-s001", "rec", 1, 0.0)
    gate_job(a, mode="shadow")
    kept_a = [cid for cid, g in _decisions(a).items()
              if g["decision"] == "keep"]
    assert kept_a
    gate_job(b, mode="shadow")
    dups = [g for g in _decisions(b).values()
            if "of job rec-s000" in (g["checks"][3]["value"] or "")]
    assert len(dups) >= len(kept_a)
    assert all(g["decision"] == "remove" for g in dups)


@pytest.mark.parametrize("session, index, offset", [
    ("other", 1, 0.0),          # another recording
    ("rec", 1, 10_000.0),       # same recording, far later
    ("rec", 0, 0.0),            # not later than the kept job
])
def test_no_cross_segment_duplicate(rendered, tmp_path, session, index,
                                    offset):
    a = _sibling(rendered, tmp_path, "rec-s000", "rec", 0, 0.0)
    gate_job(a, mode="shadow")
    b = _sibling(rendered, tmp_path, "x-s001", session, index, offset)
    gate_job(b, mode="shadow")
    for g in _decisions(b).values():
        assert "of job" not in (g["checks"][3]["value"] or "")


def test_unreadable_sibling_is_skipped(rendered, tmp_path):
    a = _sibling(rendered, tmp_path, "rec-s000", "rec", 0, 0.0)
    (a / "manifest.json").write_text("{junk", encoding="utf-8")
    b = _sibling(rendered, tmp_path, "rec-s001", "rec", 1, 0.0)
    assert gate_job(b, mode="shadow")
