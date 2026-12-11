"""
F72: gate v0 + compliance. Soft compliance checks under the F59 strikes,
profile gate settings, routing per account, and the report sections
compliance, routing, provenance and hook_strength.

The "same as before" tests run the base commit's gate.py (git show, the
togi-campaign head before F72) next to this one on identical copies of a
rendered mock job and compare reports and gate_log.csv rows.
"""
import contextlib
import csv
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from clipforge.campaigns.profile import parse_profile
from clipforge.campaigns.routing import route
from clipforge.compliance.engines import (
    Frame, MockClassifier, MockOCR, NoOCR,
)
from clipforge.compliance.run import (
    FLAG_CASINO_UNVERIFIED, R_CASINO_UNVERIFIED, compliance_job,
    compliance_path,
)
from clipforge.quality import gate as G
from clipforge.quality.gate import (
    COMPLIANCE_CHECKS, LOG_FILE, PAGE_LABELS, R_UNVERIFIED, Check,
    GateSettings, check_compliance, gate_job,
)
from clipforge.quality.report import SECTIONS, ClipReport

REPO = Path(__file__).resolve().parents[1]
BASE = "c7f45e6"       # togi-campaign head with F66-F71, before F72

# captured from BASE's gate.py (the F59 log layout and check order)
BASE_COLUMNS = ("time", "job", "clip", "campaign", "check", "kind", "value",
                "threshold", "result", "strikes_so_far", "decision", "mode")
BASE_CHECK_ORDER = ["media_readable", "duration_limits", "campaign_rules",
                    "duplicate", "speech_first_3s", "words_per_sec",
                    "stranger_check", "loudness_peak", "hook_score"]
NEW = list(COMPLIANCE_CHECKS)        # blocklist_hit, brand_present, ...

# Captured by running BASE's gate.py (shadow, no campaign) on the fixture
# job below: per clip, (gate section without checks, checks as (name, kind,
# result, value, threshold, reason)). gate_log rows follow from them.
_NC = "no campaign on this job"
_DB = "decided before this check"
BASE_GATES = {
    0: ({"decision": "keep", "max_strikes": 2, "mode": "shadow",
         "removed": False, "strikes": 1, "why": "kept"}, [
        ("media_readable", "hard", "pass", True, True, ""),
        ("duration_limits", "hard", "skipped", None, None, _NC),
        ("campaign_rules", "hard", "skipped", None, None, _NC),
        ("duplicate", "hard", "pass", None, 0.5, ""),
        ("speech_first_3s", "soft", "pass", 7, 1, ""),
        ("words_per_sec", "soft", "pass", 2.17, 1.2, ""),
        ("stranger_check", "soft", "skipped", None, None,
         "the highlight model gave no stranger check"),
        ("loudness_peak", "soft", "fail", 0.03, 6.0, "no loud moment"),
        ("hook_score", "soft", "pass", 70, 50, "")]),
    1: ({"decision": "remove", "max_strikes": 2, "mode": "shadow",
         "removed": False, "strikes": 0, "why": "hard fail: duplicate"}, [
        ("media_readable", "hard", "pass", True, True, ""),
        ("duration_limits", "hard", "skipped", None, None, _NC),
        ("campaign_rules", "hard", "skipped", None, None, _NC),
        ("duplicate", "hard", "fail", "clip 0", 0.5, "overlaps clip 0"),
        ("speech_first_3s", "soft", "not_run", None, None, _DB),
        ("words_per_sec", "soft", "not_run", None, None, _DB),
        ("stranger_check", "soft", "not_run", None, None, _DB),
        ("loudness_peak", "soft", "not_run", None, None, _DB),
        ("hook_score", "soft", "not_run", None, None, _DB)]),
}
# gate_log.csv rows of the same run, time column left out:
# (clip, check, kind, value, threshold, result, strikes_so_far, decision)
BASE_ROWS = [
    ("0", "media_readable", "hard", "True", "True", "pass", "0", "keep"),
    ("0", "duration_limits", "hard", "", "", "skipped", "0", "keep"),
    ("0", "campaign_rules", "hard", "", "", "skipped", "0", "keep"),
    ("0", "duplicate", "hard", "", "0.5", "pass", "0", "keep"),
    ("0", "speech_first_3s", "soft", "7", "1", "pass", "0", "keep"),
    ("0", "words_per_sec", "soft", "2.17", "1.2", "pass", "0", "keep"),
    ("0", "stranger_check", "soft", "", "", "skipped", "0", "keep"),
    ("0", "loudness_peak", "soft", "0.03", "6.0", "fail", "1", "keep"),
    ("0", "hook_score", "soft", "70", "50", "pass", "1", "keep"),
    ("1", "media_readable", "hard", "True", "True", "pass", "0", "remove"),
    ("1", "duration_limits", "hard", "", "", "skipped", "0", "remove"),
    ("1", "campaign_rules", "hard", "", "", "skipped", "0", "remove"),
    ("1", "duplicate", "hard", "clip 0", "0.5", "fail", "0", "remove"),
] + [("1", n, "soft", "", "", "not_run", "0", "remove")
     for n in BASE_CHECK_ORDER[4:]]
# routing of the test profile below for an unverified main clip
UNVERIFIED_ROUTING = {
    "ig": (True, "ok"), "tt": (False, "casino check skipped"),
    "yt": (True, "ok"),
    "story": (False, "clip is main; account posts ai_storytime clips only"),
    "meme": (False, "clip is main; account posts text_meme clips only")}


def _base_gate_section(cid):
    head, checks = BASE_GATES[cid]
    return {**head, "checks": [
        dict(zip(("name", "kind", "result", "value", "threshold",
                  "reason"), c)) for c in checks]}


def _log_tuples(job_dir):
    for r in _rows(job_dir):
        assert (r["job"], r["campaign"], r["mode"]) == ("gjob", "",
                                                        "shadow")
    return [(r["clip"], r["check"], r["kind"], r["value"], r["threshold"],
             r["result"], r["strikes_so_far"], r["decision"])
            for r in _rows(job_dir)]


# ------------------------------------------------------------- profiles
def profile_dict(**over):
    d = {
        "name": "acme", "version": 1,
        "accounts": [
            {"id": "ig", "platform": "reels", "handle": "@a_ig",
             "kind": "main", "rpm": 0.15},
            {"id": "tt", "platform": "tiktok", "handle": "@a_tt",
             "kind": "main", "rpm": 0.12},
            {"id": "yt", "platform": "shorts", "handle": "@a_yt",
             "kind": "main", "rpm": 0.108},
            {"id": "story", "platform": "reels", "handle": "@a_st",
             "kind": "ai_storytime", "rpm": 0.15},
            {"id": "meme", "platform": "reels", "handle": "@a_mm",
             "kind": "text_meme", "rpm": 0.05}],
        "required_overlay": {"text": "ACME", "within_sec": 3,
                             "spoken_aliases": ["ackme"]},
        "caption_blocklist": ["free money", "sure bet"],
        "hashtags": {"niche": ["#acme", "#acmeclips", "#bigwin"],
                     "broad": ["#fyp", "#viral", "#foryou", "#clips",
                               "#trending"],
                     "min_total": 8, "max_total": 12},
        "routing": [{"if_flag": "casino_footage",
                     "exclude_platforms": ["tiktok"]},
                    {"if_flag": "text_meme", "only_accounts": ["meme"]},
                    {"if_flag": "ai_storytime",
                     "only_kinds": ["ai_storytime"]}],
        "highlight": {"cue_terms": ["no way"], "prefer_sec": [25, 45],
                      "max_sec": 60},
        "casino_terms": {"names": ["spinbet"], "url_pattern": True,
                         "promo_code_pattern": True},
        "gate": {"max_strikes": 2},
    }
    d.update(over)
    return {k: v for k, v in d.items() if v is not None}


def make_profile(**over):
    return parse_profile(profile_dict(**over), "acme.yaml")


class FakeFrames:
    """extract_frames stand-in (no ffmpeg)."""

    @contextlib.contextmanager
    def __call__(self, video, start, end, fps, job_dir):
        n = max(1, math.ceil((end - start) * fps - 1e-9))
        yield [Frame(t=round(start + i / fps, 3), path=Path("f.png"))
               for i in range(n)]


# ------------------------------------------------------------- job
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
            "ANTHROPIC_API_KEY", "CLIPFORGE_OCR", "CLIPFORGE_CLASSIFIER")}
    os.environ["CLIPFORGE_GATE"] = "off"
    try:
        ws = tmp_path_factory.mktemp("gcws")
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


def _copy(rendered, root, name="gjob"):
    dst = Path(root) / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(rendered, dst)
    return dst


@pytest.fixture
def job(rendered, tmp_path):
    return _copy(rendered, tmp_path / "ws")


def _reports(job_dir):
    return {p.name: json.loads(p.read_text(encoding="utf-8"))
            for p in (job_dir / "renders").glob("clip_*.report.json")}


def _videos(job_dir):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (job_dir / "renders").glob("*.mp4")}


def _rows(job_dir):
    with open(job_dir.parent / LOG_FILE, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _no_time(rows):
    return [{k: v for k, v in r.items() if k != "time"} for r in rows]


def _clip_ids(job_dir):
    return sorted(r["clip_id"] for r in _reports(job_dir).values())


def _soft_reports(job_dir):
    """Reports of clips the soft checks reached (the mock job has
    overlapping clips, which are removed as duplicates first)."""
    reps = [r for r in _reports(job_dir).values()
            if not r["gate"]["why"].startswith("hard fail")]
    assert reps
    return reps


def _comply(job_dir, profile, ocr=None):
    return compliance_job(job_dir, profile,
                          ocr if ocr is not None else MockOCR(),
                          MockClassifier(), frames=FakeFrames())


def _edit_compliance(job_dir, fn):
    p = compliance_path(job_dir)
    data = json.loads(p.read_text(encoding="utf-8"))
    for e in data["clips"]:
        fn(e)
    p.write_text(json.dumps(data), encoding="utf-8")


def _set(entry, name, result, **extra):
    for c in entry["checks"]:
        if c["name"] == name:
            c["result"] = result
            c.update(extra)


def _quiet_f59(monkeypatch):
    """The F59 soft checks all pass, so only compliance strikes count."""
    for fn, name in (("check_speech_start", "speech_first_3s"),
                     ("check_words_per_sec", "words_per_sec"),
                     ("check_stranger", "stranger_check"),
                     ("check_loudness", "loudness_peak"),
                     ("check_hook", "hook_score")):
        monkeypatch.setattr(G, fn, lambda *a, _n=name: Check(
            _n, "soft", "pass", 1, 1))


# ------------------------------------------------------------- base gate
@pytest.fixture(scope="module")
def base_gate(tmp_path_factory):
    """BASE's gate.py as a module (git show), or skip without git."""
    try:
        src = subprocess.run(
            ["git", "show", f"{BASE}:clipforge/quality/gate.py"], cwd=REPO,
            capture_output=True, text=True, encoding="utf-8", check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("base commit not available")
    p = tmp_path_factory.mktemp("base") / "base_gate.py"
    p.write_text(src, encoding="utf-8", newline="\n")
    spec = importlib.util.spec_from_file_location("base_gate", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["base_gate"] = mod          # dataclasses look it up
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("base_gate", None)
    assert mod.LOG_COLUMNS == BASE_COLUMNS
    return mod


def _base_and_new(rendered, tmp_path, base_gate, prepare=lambda j: None,
                  **kw):
    a = _copy(rendered, tmp_path / "base")
    b = _copy(rendered, tmp_path / "new")
    prepare(b)
    base_gate.gate_job(a, mode="shadow")
    gate_job(b, mode="shadow", **kw)
    return a, b


def _assert_base_capture(job_dir):
    reps = {r["clip_id"]: r for r in _reports(job_dir).values()}
    assert set(reps) == set(BASE_GATES)
    for cid, rep in reps.items():
        assert rep["gate"] == _base_gate_section(cid)
    with open(job_dir.parent / LOG_FILE, encoding="utf-8") as fh:
        assert fh.readline().rstrip("\n") == ",".join(BASE_COLUMNS)
    assert _log_tuples(job_dir) == BASE_ROWS


def test_no_profile_matches_hard_coded_base_capture(job):
    """No git needed: values captured from BASE (see BASE_GATES)."""
    gate_job(job, mode="shadow")
    _assert_base_capture(job)
    for rep in _reports(job).values():
        assert not {"compliance", "routing", "provenance",
                    "hook_strength"} & set(rep)


@pytest.mark.parametrize("state", ["missing", "junk", "stale_profile"])
def test_unverified_matches_hard_coded_base_capture(job, state):
    prof = make_profile()
    if state == "junk":
        compliance_path(job).write_text("{junk", encoding="utf-8")
    elif state == "stale_profile":
        _comply(job, make_profile(caption_blocklist=["other"]))
    gate_job(job, mode="shadow", profile=prof)
    _assert_base_capture(job)
    for rep in _reports(job).values():
        assert rep["compliance"] == {
            "status": "unverified", "reason": R_UNVERIFIED,
            "profile": "acme", "kind": "main",
            "flags": [FLAG_CASINO_UNVERIFIED]}
        assert rep["routing"]["kind"] == "main"
        got = {d["account"]: (d["allowed"], d["reason"])
               for d in rep["routing"]["accounts"]}
        assert got == UNVERIFIED_ROUTING


def test_no_profile_is_byte_identical_to_base(rendered, tmp_path,
                                              base_gate):
    a, b = _base_and_new(rendered, tmp_path, base_gate)
    for name in _reports(a):
        assert (a / "renders" / name).read_bytes() == \
            (b / "renders" / name).read_bytes()
    assert G.LOG_COLUMNS == BASE_COLUMNS
    assert (a.parent / LOG_FILE).read_text(encoding="utf-8").splitlines()[0] \
        == (b.parent / LOG_FILE).read_text(encoding="utf-8").splitlines()[0]
    assert _no_time(_rows(a)) == _no_time(_rows(b))
    checks = [r["check"] for r in _rows(b)]
    n = len(_clip_ids(b))
    assert checks == BASE_CHECK_ORDER * n


@pytest.mark.parametrize("state", ["missing", "junk", "stale_profile",
                                   "stale_times", "junk_routing"])
def test_unverified_compliance_gates_as_base(rendered, tmp_path, base_gate,
                                             state):
    prof = make_profile()

    def prepare(j):
        if state == "missing":
            return
        if state == "junk":
            compliance_path(j).write_text("{junk", encoding="utf-8")
            return
        if state == "stale_profile":      # made for another profile
            _comply(j, make_profile(caption_blocklist=["other"]))
            return
        _comply(j, prof)
        if state == "stale_times":        # refined.json changed since
            _edit_compliance(j, lambda e: e.update(end=e["end"] + 5))
        else:
            _edit_compliance(j, lambda e: e.update(routing=e["routing"][1:]))
    a, b = _base_and_new(rendered, tmp_path, base_gate, prepare,
                         profile=prof)
    assert _no_time(_rows(a)) == _no_time(_rows(b))
    ra, rb = _reports(a), _reports(b)
    for name, rep in rb.items():
        assert rep["gate"] == ra[name]["gate"]
        assert rep["compliance"]["status"] == "unverified"
        assert rep["compliance"]["reason"] == R_UNVERIFIED
        assert rep["compliance"]["flags"] == [FLAG_CASINO_UNVERIFIED]
        acc = {d["account"]: d for d in rep["routing"]["accounts"]}
        assert acc["tt"]["allowed"] is False
        assert acc["tt"]["reason"] == R_CASINO_UNVERIFIED
        assert acc["ig"]["allowed"] and acc["yt"]["allowed"]
        assert 8 <= len(acc["ig"]["hashtags"]) <= 12
        assert {k for k in rep if k not in ("clip_id",)} - set(ra[name]) \
            <= {"compliance", "routing", "provenance", "hook_strength"}
    assert _videos(a) == _videos(b)


def test_unverified_without_casino_terms_keeps_tiktok(job):
    prof = make_profile(casino_terms=None)
    gate_job(job, mode="shadow", profile=prof)
    for rep in _reports(job).values():
        assert rep["compliance"]["flags"] == []
        acc = {d["account"]: d for d in rep["routing"]["accounts"]}
        assert acc["tt"]["allowed"] is True


def test_profile_read_from_campaign_json(job):
    (job / "campaign.json").write_text(json.dumps(
        {"id": "c", "profile": make_profile().to_json()}), encoding="utf-8")
    gate_job(job, mode="shadow")
    for rep in _reports(job).values():
        assert rep["routing"]["status"] == "unverified"


# ------------------------------------------------------------- verified
def test_verified_rows_include_new_checks_and_routing_is_reused(job):
    prof = make_profile()
    data = _comply(job, prof)
    gate_job(job, mode="shadow", profile=prof)
    rows = _rows(job)
    ids = _clip_ids(job)
    by_clip = {}
    for r in rows:
        by_clip.setdefault(int(r["clip"]), []).append(r["check"])
    for cid in ids:
        assert by_clip[cid][4:7] == NEW
        assert len(by_clip[cid]) == 12
    entries = {e["id"]: e for e in data["clips"]}
    for rep in _reports(job).values():
        assert rep["compliance"]["status"] == "verified"
        assert rep["routing"]["accounts"] == entries[rep["clip_id"]]["routing"]
        acc = {d["account"]: d for d in rep["routing"]["accounts"]}
        for d in acc.values():
            assert set(d) >= {"allowed", "reason", "caption", "hashtags",
                              "rpm"}
        assert acc["tt"]["allowed"] is True       # casino check ran clean
        assert acc["ig"]["rpm"] == 0.15
        assert 8 <= len(acc["ig"]["hashtags"]) <= 12


def test_casino_unverified_blocks_only_tiktok(job):
    """compliance.json made with OCR off: casino_unverified. The gate reuses
    its routing: not route() with the raw flag (every account blocked) and
    not route() with the flag filtered out (tiktok open)."""
    prof = make_profile()
    data = _comply(job, prof, ocr=NoOCR())
    assert all(FLAG_CASINO_UNVERIFIED in e["flags"] for e in data["clips"])
    gate_job(job, mode="shadow", profile=prof)
    raw = route(prof, [FLAG_CASINO_UNVERIFIED], "main", "x")
    assert not any(d.allowed for d in raw)                 # case 1
    filtered = route(prof, [], "main", "x")
    assert any(d.allowed and d.platform == "tiktok" for d in filtered)
    for rep in _reports(job).values():
        acc = {d["account"]: d for d in rep["routing"]["accounts"]}
        assert acc["tt"]["allowed"] is False               # not case 2
        assert acc["tt"]["reason"] == R_CASINO_UNVERIFIED
        assert acc["ig"]["allowed"] and acc["yt"]["allowed"]  # not case 1
        assert rep["compliance"]["flags"] == [FLAG_CASINO_UNVERIFIED]
        # casino is routing only: never a gate check, never a strike
        assert "casino_terms" not in {c["name"]
                                      for c in rep["gate"]["checks"]}


@pytest.mark.parametrize("fails, decision", [
    ([], "keep"),
    (["blocklist"], "keep"),                      # one never removes
    (["blocklist", "brand_present"], "remove"),   # max strikes does
    (["blocklist", "storytime_tail"], "remove"),
])
def test_strikes_from_compliance(job, monkeypatch, fails, decision):
    _quiet_f59(monkeypatch)
    prof = make_profile()
    _comply(job, prof)

    def edit(e):
        for name in ("blocklist", "brand_present", "storytime_tail"):
            _set(e, name, "fail" if name in fails else "pass")
    _edit_compliance(job, edit)
    before = _videos(job)
    gate_job(job, mode="shadow", profile=prof)
    for rep in _soft_reports(job):
        assert rep["gate"]["decision"] == decision
        assert rep["gate"]["strikes"] == min(len(fails), 2)
    for rep in _reports(job).values():
        assert rep["gate"]["removed"] is False
    assert _videos(job) == before                  # shadow: no video change


def test_casino_and_text_meme_add_no_strike(job, monkeypatch):
    _quiet_f59(monkeypatch)
    prof = make_profile()
    _comply(job, prof)

    def edit(e):
        _set(e, "casino_terms", "fail")
        _set(e, "text_meme", "fail")
        e["flags"] = ["casino_footage", "text_meme"]
        for name in ("blocklist", "brand_present", "storytime_tail"):
            _set(e, name, "pass")
    _edit_compliance(job, edit)
    gate_job(job, mode="enforce", profile=prof)
    for rep in _soft_reports(job):
        assert rep["gate"]["decision"] == "keep"
        assert rep["gate"]["strikes"] == 0
        assert (job / "renders" / f"clip_{rep['clip_id']:03d}.mp4").exists()
    for rep in _reports(job).values():
        assert rep["compliance"]["flags"] == ["casino_footage", "text_meme"]


def test_brand_present_overlay_drawn_passes(job, monkeypatch):
    from clipforge.quality.report import update_section
    _quiet_f59(monkeypatch)
    prof = make_profile()
    _comply(job, prof)
    _edit_compliance(job, lambda e: _set(e, "brand_present", "fail"))
    gate_job(job, mode="shadow", profile=prof)          # find soft clips
    reached = [r["clip_id"] for r in _soft_reports(job)]
    for p in (job / "renders").glob("clip_*.report.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        data.pop("gate")
        p.write_text(json.dumps(data), encoding="utf-8")
    drawn = reached[0]
    rep = _reports(job)[f"clip_{drawn:03d}.report.json"]
    update_section(job, drawn, "value_adds", (rep.get("value_adds") or []) + [
        {"name": "brand_overlay", "applied": True, "text": "ACME"}])
    gate_job(job, mode="shadow", profile=prof)
    for rep in _soft_reports(job):
        c = next(c for c in rep["gate"]["checks"]
                 if c["name"] == "brand_present")
        if rep["clip_id"] == drawn:
            assert (c["result"], c["value"]) == ("pass", "overlay")
        else:
            assert c["result"] == "fail"       # a soft strike, not hard
            assert rep["gate"]["decision"] == "keep"


def test_profile_required_and_enforce(job, monkeypatch):
    _quiet_f59(monkeypatch)
    prof = make_profile(gate={"max_strikes": 2,
                              "required": ["brand_present"]})
    _comply(job, prof)
    ids = _clip_ids(job)
    doomed = ids[0]

    def edit(e):
        _set(e, "brand_present", "fail" if e["id"] == doomed else "pass")
    _edit_compliance(job, edit)
    out = gate_job(job, mode="enforce", profile=prof)
    assert out[doomed] == "remove"
    assert not (job / "renders" / f"clip_{doomed:03d}.mp4").exists()
    for cid in ids:          # enforce removes exactly what decide removes
        assert (job / "renders" / f"clip_{cid:03d}.mp4").exists() == \
            (out[cid] == "keep")
    rep = _reports(job)[f"clip_{doomed:03d}.report.json"]
    assert rep["gate"]["why"] == "required check failed: brand_present"


def test_profile_gate_settings_merge_over_recipe():
    class R:
        gate = {"max_strikes": 3, "required": ["hook_score"],
                "ignored": ["loudness_peak"],
                "thresholds": {"hook_score": 40, "words_per_sec": 0.6}}

    class P:
        gate = {"max_strikes": 2, "required": ["brand_present"],
                "ignored": ["hook_score"], "thresholds": {"hook_score": 60}}
    s = GateSettings.from_recipe(R, P)
    assert s.max_strikes == 2
    assert s.required == ("brand_present",)
    assert s.ignored == ("loudness_peak", "hook_score")
    assert s.thresholds["hook_score"] == 60
    assert s.thresholds["words_per_sec"] == 0.6
    assert GateSettings.from_recipe(R, None) == GateSettings.from_recipe(R)
    assert GateSettings.from_recipe(None, make_profile(gate=None)) == \
        GateSettings()


def test_profile_may_name_new_checks():
    p = make_profile(gate={"required": ["brand_present"],
                           "ignored": ["blocklist_hit", "storytime_tail"]})
    assert p.gate["required"] == ["brand_present"]


@pytest.mark.parametrize("entry", [
    None, [], "x", {}, {"checks": "x"}, {"checks": [None, 3]},
    {"checks": [{"name": "blocklist", "result": ["fail"]}]},
    {"checks": [{"name": "blocklist", "result": "maybe"}]},
    {"checks": [{"name": "blocklist", "result": "fail", "value": "x",
                 "reason": {"a": 1}}]},
])
def test_check_compliance_never_raises(entry):
    for name in COMPLIANCE_CHECKS:
        c = check_compliance(name, entry, None)
        assert c.result in ("skipped", "fail", "pass")
        assert isinstance(c.reason, str)


def test_unknown_reason_text_is_not_copied():
    e = {"checks": [{"name": "blocklist", "result": "fail",
                     "reason": "C:/secret/path", "value": {"terms": ["a"]}}]}
    c = check_compliance("blocklist_hit", e, None)
    assert c.result == "fail" and c.reason == "" and c.value == 1


BLUR_ACTION = {"type": "blur_boxes", "boxes": [
    {"t0": 1.0, "t1": 2.0, "box": [0.1, 0.1, 0.2, 0.1]}]}


def _blur_row(required, applied):
    return {"name": "logo_blur", "required": required, "applied": applied,
            "boxes": 1, "flagged": 1}


@pytest.mark.parametrize("blur, action, blocked", [
    (_blur_row(True, False), True, True),          # required, not applied
    (_blur_row(True, "no"), True, True),           # junk applied: closed
    (_blur_row(True, True), True, False),          # blurred
    (_blur_row(False, False), True, False),        # not required
    (None, True, True),                            # asked, no row at all
    (None, False, False),                          # nothing asked
])
def test_logo_blur_missing_blocks_every_account(job, monkeypatch, blur,
                                                action, blocked):
    from clipforge.quality.report import update_section
    _quiet_f59(monkeypatch)
    prof = make_profile()
    _comply(job, prof)

    def clean(e):
        for name in ("blocklist", "brand_present", "storytime_tail"):
            _set(e, name, "pass")
        if action:
            e["actions"] = e["actions"] + [BLUR_ACTION]
    _edit_compliance(job, clean)
    if blur is not None:
        for name, rep in _reports(job).items():
            update_section(job, rep["clip_id"], "value_adds",
                           (rep.get("value_adds") or []) + [blur])
    before = _videos(job)
    gate_job(job, mode="shadow", profile=prof)
    assert _videos(job) == before                # shadow drops nothing
    for rep in _reports(job).values():
        acc = rep["routing"]["accounts"]
        assert len(acc) == 5
        if blocked:
            assert all(d["allowed"] is False and d["reason"] == G.R_BLUR_MISSING
                       and d["hashtags"] == [] for d in acc)
            assert rep["routing"]["blocked"] == G.R_BLUR_MISSING
            assert all(c["name"] != "logo_blur"
                       for c in rep["gate"]["checks"])  # not a strike
        else:
            assert "blocked" not in rep["routing"]
            ok = {d["account"] for d in acc if d["allowed"]}
            assert ok == {"ig", "tt", "yt"}       # main clip, casino clean
    for rep in _soft_reports(job):
        assert rep["gate"]["strikes"] == 0
        assert rep["gate"]["decision"] == "keep"


def test_blur_missing_reads_value_adds_defensively():
    class Rep:
        value_adds = None
    assert G.blur_missing(None) is False and G.blur_missing(Rep) is False
    Rep.value_adds = [None, 3, "x", {"name": "logo_blur"}]
    assert G.blur_missing(Rep) is False
    assert G.blur_missing(Rep, {"actions": [BLUR_ACTION]}) is False  # a row
    Rep.value_adds = "junk"
    assert G.blur_missing(Rep, {"actions": "junk"}) is False
    assert G.blur_missing(Rep, {"actions": [BLUR_ACTION]}) is True


# --------------------------------------------- round 1: re-runs, guards
def _route_of(rep):
    return {d["account"]: d for d in rep["routing"]["accounts"]}


def test_rerun_refreshes_routing_after_compliance_rerun(job):
    """Gate, then compliance re-runs with OCR off (casino_unverified): the
    next gate run reuses the decision but refreshes routing."""
    prof = make_profile()
    _comply(job, prof)
    gate_job(job, mode="shadow", profile=prof)
    assert all(_route_of(r)["tt"]["allowed"] for r in _reports(job).values())
    n = len(_rows(job))
    gates = {k: r["gate"] for k, r in _reports(job).items()}
    _comply(job, prof, ocr=NoOCR())
    gate_job(job, mode="shadow", profile=prof)
    assert len(_rows(job)) == n                       # decision reused
    for k, rep in _reports(job).items():
        assert rep["gate"] == gates[k]
        assert _route_of(rep)["tt"]["allowed"] is False
        assert _route_of(rep)["tt"]["reason"] == R_CASINO_UNVERIFIED


def test_rerun_refreshes_routing_after_logo_blur_row(job):
    from clipforge.quality.report import update_section
    prof = make_profile()
    _comply(job, prof)
    gate_job(job, mode="shadow", profile=prof)
    for rep in _reports(job).values():
        update_section(job, rep["clip_id"], "value_adds",
                       (rep.get("value_adds") or []) + [_blur_row(True,
                                                                  False)])
    gate_job(job, mode="shadow", profile=prof)
    for rep in _reports(job).values():
        assert not any(d["allowed"] for d in rep["routing"]["accounts"])
        assert rep["routing"]["blocked"] == G.R_BLUR_MISSING


def test_profile_added_after_a_profileless_gate(job):
    gate_job(job, mode="shadow")
    assert all("routing" not in r for r in _reports(job).values())
    gate_job(job, mode="shadow", profile=make_profile())
    for rep in _reports(job).values():
        assert rep["routing"]["status"] == "unverified"
        assert _route_of(rep)["tt"]["allowed"] is False


@pytest.mark.parametrize("flag, reason", [
    ("casino_footage", "casino_footage: never on tiktok"),
    (FLAG_CASINO_UNVERIFIED, R_CASINO_UNVERIFIED)])
def test_hand_edited_casino_routing_is_guarded(job, flag, reason):
    prof = make_profile()
    _comply(job, prof)

    def edit(e):
        e["flags"] = [flag]
        for d in e["routing"]:
            if d["account"] in ("ig", "tt", "yt"):
                d.update(allowed=True, reason="ok")
    _edit_compliance(job, edit)
    gate_job(job, mode="shadow", profile=prof)
    for rep in _reports(job).values():
        acc = _route_of(rep)
        assert rep["routing"]["status"] == "verified"
        assert acc["tt"]["allowed"] is False and acc["tt"]["reason"] == reason
        assert acc["tt"]["hashtags"] == [] and acc["tt"]["caption"] == ""
        assert acc["ig"]["allowed"] and acc["yt"]["allowed"]


def test_hook_strength_error_keeps_routing(job, monkeypatch):
    def boom(*a):
        raise RuntimeError("x")
    monkeypatch.setattr(G._CampaignExtras, "hook_strength", boom)
    monkeypatch.setattr(G._CampaignExtras, "provenance", boom)
    gate_job(job, mode="shadow", profile=make_profile())
    for rep in _reports(job).values():
        assert rep["routing"]["accounts"] and rep["compliance"]
        assert "gate" in rep


def test_routing_written_before_gate_section(job, monkeypatch):
    """compliance + routing are written before the gate decision: a gate
    that fails on the decision still leaves them in the report."""
    def boom(*a, **k):
        raise RuntimeError("x")
    monkeypatch.setattr(G, "decide", boom)
    with pytest.raises(RuntimeError):
        gate_job(job, mode="shadow", profile=make_profile())
    reps = list(_reports(job).values())
    assert any("routing" in r and "gate" not in r for r in reps)


# ------------------------------------------------------------- sections
def test_report_sections_and_labels():
    for s in ("compliance", "routing", "provenance", "hook_strength"):
        assert s in SECTIONS and s in ClipReport.model_fields
    assert ClipReport.model_validate({"clip_id": 1}).compliance is None
    for name in NEW:
        assert name in G.SOFT_CHECKS
        label = PAGE_LABELS[name]
        assert label and "/" not in label and "\\" not in label


def test_page_summary_lists_new_failed_check():
    s = G.page_summary({"decision": "keep", "mode": "shadow", "strikes": 1,
                        "max_strikes": 2, "removed": False,
                        "checks": [{"name": "brand_present", "kind": "soft",
                                    "result": "fail"}]})
    assert s["failed"] == [{"name": "brand_present", "kind": "soft",
                            "label": PAGE_LABELS["brand_present"]}]


def test_provenance_and_hook_strength_sections(job):
    from clipforge.common.manifest import Manifest
    from clipforge.highlight.schema import CandidateSet
    (job / "provenance.json").write_text(json.dumps({
        "kind": "dropbox", "url": "redacted-id", "source_id": "redacted-id",
        "channel": None, "item": "a.mp4", "sha256": "ab" * 32,
        "fetched_at": "2026-12-10T00:00:00+00:00", "campaign": "c"}),
        encoding="utf-8")
    m = Manifest.load(job)
    cp = job / m.candidates_path
    data = json.loads(cp.read_text(encoding="utf-8"))
    data["schema_version"] = 3
    for c in data["candidates"]:
        c.update(hook_strength=40, length_fit=100, base_score=70)
    cp.write_text(json.dumps(data), encoding="utf-8")
    CandidateSet.load(cp)
    gate_job(job, mode="shadow", profile=make_profile())
    for rep in _reports(job).values():
        prov = rep["provenance"]
        assert prov["source"] == "intake" and prov["kind"] == "dropbox"
        assert "url" not in prov              # a dropbox link never
        hs = rep["hook_strength"]
        assert hs["total"] == 40 and hs["length_fit"] == 100
        assert set(hs["sub_scores"]) == {"money", "cue", "question",
                                         "speech", "audio"}


def test_recording_provenance(job):
    from clipforge.capture import write_segment_record
    write_segment_record(job, "rec", 0, 0.0, 30.0)
    gate_job(job, mode="shadow", profile=make_profile())
    for rep in _reports(job).values():
        assert rep["provenance"] == {"source": "recording", "session": "rec",
                                     "index": 0, "offset_sec": 0.0}
        assert "hook_strength" not in rep     # candidate has no score


# ------------------------------------- follow-up: routing never stays stale
def _all_blocked(rep, reason):
    r = rep["routing"]
    assert r["status"] == "blocked" and r["blocked"] == reason
    assert [d["account"] for d in r["accounts"]] == [
        "ig", "tt", "yt", "story", "meme"]
    assert all(d["allowed"] is False and d["reason"] == reason
               and d["hashtags"] == [] and d["caption"] == ""
               for d in r["accounts"])


@pytest.mark.parametrize("junk", ["{junk", json.dumps({"profile": {"x": 1}})])
def test_unreadable_profile_after_gate_blocks_routing(job, junk):
    (job / "campaign.json").write_text(json.dumps(
        {"id": "c", "profile": make_profile().to_json()}), encoding="utf-8")
    gate_job(job, mode="shadow")
    assert all(_route_of(r)["ig"]["allowed"] for r in _reports(job).values())
    (job / "campaign.json").write_text(junk, encoding="utf-8")
    gate_job(job, mode="shadow")
    for rep in _reports(job).values():
        _all_blocked(rep, G.R_PROFILE_UNREADABLE)


def test_unreadable_snapshot_without_old_routing_blocks(job):
    (job / "campaign.json").write_text(json.dumps({"profile": {"x": 1}}),
                                       encoding="utf-8")
    gate_job(job, mode="shadow")
    for rep in _reports(job).values():
        assert rep["routing"] == {"status": "blocked", "accounts": [],
                                  "blocked": G.R_PROFILE_UNREADABLE}


def test_routing_step_raising_blocks_routing(job, monkeypatch):
    prof = make_profile()
    gate_job(job, mode="shadow", profile=prof)
    assert all(_route_of(r)["ig"]["allowed"] for r in _reports(job).values())

    def boom(*a):
        raise RuntimeError("x")
    monkeypatch.setattr(G._CampaignExtras, "compliance_routing", boom)
    gate_job(job, mode="shadow", profile=prof)
    for rep in _reports(job).values():
        _all_blocked(rep, G.R_ROUTING_FAILED)


def test_no_profile_writes_no_new_sections(job):
    gate_job(job, mode="shadow")
    for rep in _reports(job).values():
        assert not {"compliance", "routing", "provenance",
                    "hook_strength"} & set(rep)
