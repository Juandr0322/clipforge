"""F71 compliance pre-pass: one test per check and per routing outcome,
mock OCR / classifier only (plus one real-ffmpeg perceptual-hash test)."""
from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

from clipforge.campaigns.profile import Overlay, parse_profile
from clipforge.compliance import checks as C
from clipforge.compliance.engines import (
    OCR_OFF, SAMPLE_FAILED, Frame, MockClassifier, MockOCR, NoOCR,
    OCRUnavailable,
)
from clipforge.compliance.run import (
    NO_CLIPS, ComplianceError, compliance_job, compliance_path, is_valid,
    load_compliance,
)

ZW = "\N{ZERO WIDTH SPACE}"


# ------------------------------------------------------------- fixtures

def profile_dict(**over):
    d = {
        "name": "acme", "version": 1,
        "accounts": [
            {"id": "ig", "platform": "reels", "handle": "@a_ig",
             "kind": "main", "rpm": 0.15},
            {"id": "tt", "platform": "tiktok", "handle": "@a_tt",
             "kind": "main", "rpm": 0.12},
            {"id": "story", "platform": "reels", "handle": "@a_st",
             "kind": "ai_storytime", "rpm": 0.15},
            {"id": "meme", "platform": "reels", "handle": "@a_mm",
             "kind": "text_meme", "rpm": 0.05}],
        "required_overlay": {"text": "ACME", "within_sec": 3,
                             "spoken_aliases": ["ackme", "ak me"]},
        "caption_blocklist": ["free money", "can't lose", "sure bet"],
        "hashtags": {"niche": ["#acme", "#acmeclips", "#bigwin"],
                     "broad": ["#fyp", "#viral", "#foryou", "#clips",
                               "#trending"],
                     "min_total": 8, "max_total": 12},
        "routing": [{"if_flag": "casino_footage",
                     "exclude_platforms": ["tiktok"]},
                    {"if_flag": "text_meme", "only_accounts": ["meme"]},
                    {"if_flag": "ai_storytime",
                     "only_kinds": ["ai_storytime"]}],
        "caption_preset": {"base": "headline_bar", "label": "acme_head",
                           "brand_text": "ACME", "accent_color": "#FFD400",
                           "headline_template": "{brand} | {figure}"},
        "casino_terms": {"names": ["spinbet", "lucky stars"],
                         "url_pattern": True, "promo_code_pattern": True},
        "gate": {"max_strikes": 2},
    }
    d.update(over)
    return {k: v for k, v in d.items() if v is not None}


def make_profile(**over):
    return parse_profile(profile_dict(**over), "acme.yaml")


def W(w, start, end=None):
    return {"w": w, "start": start, "end": start + 0.3 if end is None else end}


def make_job(tmp_path, clips=None, words=None, transcript=True, proxy=True,
             manifest=True):
    job = tmp_path / "job"
    job.mkdir(parents=True)
    clips = clips or [{"id": 1, "start": 0.0, "end": 10.0, "hook": "the hook"}]
    words = words if words is not None else [W("hello", 0.5), W("there", 5.0)]
    if manifest:
        m = {"job_id": "job", "stage": "refined",
             "refined_path": "refined.json",
             "transcript_path": "transcript.json",
             "ingest": {"normalized_video": "norm.mp4",
                        "audio_wav": "audio.wav",
                        "proxy_video": "proxy.mp4", "normalized_fps": 30,
                        "normalized_width": 1920,
                        "normalized_height": 1080}}
        (job / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    if proxy:
        (job / "proxy.mp4").write_bytes(b"not read by the fake sampler")
    rclips = []
    for c in clips:
        rclips.append({
            "id": c["id"], "candidate_id": c["id"], "start": c["start"],
            "end": c["end"], "speech_start": c["start"] + 0.1,
            "speech_end": c["end"] - 0.1, "score": 80,
            "hook": c.get("hook", ""), "type": "funny", "n_words": 2,
            "segment_ids": [0]})
    (job / "refined.json").write_text(json.dumps(
        {"source_duration_sec": 100.0, "clips": rclips}), encoding="utf-8")
    if transcript:
        (job / "transcript.json").write_text(json.dumps(
            {"engine": "mock", "audio_duration_sec": 100.0, "words": words,
             "segments": []}), encoding="utf-8")
    return job


class FakeFrames:
    """extract_frames stand-in (no ffmpeg): frames on the fps grid."""

    def __init__(self, log=None, fail=False):
        self.calls, self.log, self.fail = [], log, fail

    @contextlib.contextmanager
    def __call__(self, video, start, end, fps, job_dir):
        self.calls.append((Path(video).name, start, end, fps))
        if self.log is not None:
            self.log.append(("frames", start, end))
        if self.fail:
            raise RuntimeError(SAMPLE_FAILED)
        n = max(1, math.ceil((end - start) * fps - 1e-9))
        yield [Frame(t=round(start + i / fps, 3), path=Path("f.png"))
               for i in range(n)]


class LoggedOCR(MockOCR):
    def __init__(self, items=(), log=None):
        super().__init__(items)
        self.log = log

    def read(self, frames):
        if self.log is not None:
            self.log.append(("ocr", frames[0].t if frames else None))
        return super().read(frames)


class LoggedClassifier(MockClassifier):
    def __init__(self, fixture=None, log=None):
        super().__init__(fixture)
        self.log = log

    def related(self, caption, transcript, brand=()):
        if self.log is not None:
            self.log.append(("classify", caption))
        return super().related(caption, transcript, brand)


def run(job, profile=None, ocr=None, classifier=None, frames=None, **kw):
    return compliance_job(
        job, profile if profile is not None else make_profile(),
        ocr if ocr is not None else MockOCR(),
        classifier if classifier is not None else MockClassifier(),
        frames=frames or FakeFrames(), **kw)


def chk(entry, name):
    return next(c for c in entry["checks"] if c["name"] == name)


def action(entry, typ):
    return next((a for a in entry["actions"] if a["type"] == typ), None)


def allowed(entry):
    return [r["account"] for r in entry["routing"] if r["allowed"]]


# --------------------------------------------------- stage-level behaviour

def test_no_profile_writes_nothing(tmp_path):
    job = make_job(tmp_path)
    assert compliance_job(job, None, MockOCR(), MockClassifier()) is None
    assert not compliance_path(job).exists()


def test_missing_refined_is_a_fixed_error(tmp_path):
    job = make_job(tmp_path)
    (job / "refined.json").unlink()
    with pytest.raises(ComplianceError) as e:
        run(job)
    assert str(e.value) == NO_CLIPS
    assert not compliance_path(job).exists()


def test_writes_schema_and_verifies(tmp_path):
    job = make_job(tmp_path, words=[W("acme", 1.0)])
    data = run(job)
    on_disk = json.loads(compliance_path(job).read_text(encoding="utf-8"))
    assert on_disk == data and is_valid(on_disk)
    assert load_compliance(job) == data
    assert data["schema_version"] == 1 and data["profile"] == "acme"
    assert data["engines"] == {"ocr": "mock", "classifier": "mock"}
    assert data["source_size"] == [1920, 1080]
    e = data["clips"][0]
    assert set(e) >= {"id", "start", "end", "kind", "flags", "strikes",
                      "checks", "actions", "routing", "profile_hash",
                      "at_max_strikes"}
    assert e["profile_hash"] == data["profile_hash"]
    assert [c["name"] for c in e["checks"]] == list(C.CHECK_ORDER)
    assert all(c["result"] in C.RESULTS for c in e["checks"])
    assert b"\r\n" not in compliance_path(job).read_bytes()
    assert not list(job.glob("*.tmp"))


def test_same_inputs_is_a_noop(tmp_path):
    job = make_job(tmp_path)
    ocr = MockOCR()
    run(job, ocr=ocr)
    calls, before = ocr.calls, compliance_path(job).stat().st_mtime_ns
    cls = MockClassifier()
    run(job, ocr=ocr, classifier=cls)
    assert ocr.calls == calls and cls.calls == []
    assert compliance_path(job).stat().st_mtime_ns == before


@pytest.mark.parametrize("junk", ["", "{", "[]", '{"schema_version": 1}',
                                  '{"schema_version": 1, "clips": [{}]}'])
def test_junk_file_is_recomputed(tmp_path, junk):
    job = make_job(tmp_path)
    compliance_path(job).write_text(junk, encoding="utf-8")
    data = run(job)
    assert is_valid(json.loads(compliance_path(job).read_text("utf-8")))
    assert data["clips"][0]["id"] == 1


def test_changed_inputs_recompute(tmp_path):
    job = make_job(tmp_path)
    h1 = run(job)["inputs_hash"]
    h2 = run(job, profile=make_profile(caption_blocklist=["other"]))[
        "inputs_hash"]
    assert h2 != h1
    r = json.loads((job / "refined.json").read_text(encoding="utf-8"))
    r["clips"][0]["end"] = 9.0
    r["clips"][0]["speech_end"] = 8.9
    (job / "refined.json").write_text(json.dumps(r), encoding="utf-8")
    d3 = run(job, profile=make_profile(caption_blocklist=["other"]))
    assert d3["inputs_hash"] != h2 and d3["clips"][0]["end"] == 9.0
    t = json.loads((job / "transcript.json").read_text(encoding="utf-8"))
    t["words"].append(W("acme", 2.0))
    t["words"].sort(key=lambda w: w["start"])
    (job / "transcript.json").write_text(json.dumps(t), encoding="utf-8")
    d4 = run(job, profile=make_profile(caption_blocklist=["other"]))
    assert chk(d4["clips"][0], "brand_spoken")["result"] == "pass"
    # a different engine name is a different input too
    d5 = run(job, profile=make_profile(caption_blocklist=["other"]),
             ocr=NoOCR())
    assert d5["inputs_hash"] != d4["inputs_hash"]


def test_never_deletes_or_changes_other_files(tmp_path):
    job = make_job(tmp_path, words=[W("free", 1), W("money", 1.4)])
    (job / "renders").mkdir()
    (job / "renders" / "clip_001.mp4").write_bytes(b"x")
    before = {p: p.read_bytes() for p in job.rglob("*") if p.is_file()}
    run(job, profile=make_profile(gate={"max_strikes": 1}))
    after = {p: p.read_bytes() for p in job.rglob("*") if p.is_file()}
    assert set(after) - set(before) == {compliance_path(job)}
    assert all(after[p] == b for p, b in before.items())


# ------------------------------------------------------------ brand checks

def test_brand_spoken_exact(tmp_path):
    job = make_job(tmp_path, words=[W("hey", 0.2), W("ACME!", 2.0)])
    ocr = MockOCR([{"t": 0, "end": 10, "text": "ACME"}])
    e = run(job, ocr=ocr, profile=make_profile(casino_terms=None))["clips"][0]
    assert chk(e, "brand_spoken")["result"] == "pass"
    assert chk(e, "brand_spoken")["value"] == {"t": 2.0}
    assert chk(e, "brand_onscreen")["reason"] == C.R_ALREADY_SPOKEN
    assert chk(e, "brand_present")["result"] == "pass"
    assert action(e, "add_brand_overlay") is None
    assert ocr.calls == 0          # spoken brand: no OCR for it


def test_brand_spoken_multiword_alias(tmp_path):
    job = make_job(tmp_path, words=[W("Ak", 1.0), W("me", 1.3)])
    e = run(job)["clips"][0]
    assert chk(e, "brand_spoken")["result"] == "pass"
    assert chk(e, "brand_spoken")["value"] == {"t": 1.3}


def test_brand_spoken_outside_window_is_not_counted(tmp_path):
    job = make_job(tmp_path, clips=[{"id": 1, "start": 10.0, "end": 30.0}],
                   words=[W("acme", 5.0), W("acmes", 11), W("acme", 13.5)])
    e = run(job)["clips"][0]
    assert chk(e, "brand_spoken")["result"] == "fail"


def test_brand_on_screen(tmp_path):
    job = make_job(tmp_path, words=[W("hi", 1.0)])
    ocr = MockOCR([{"t": 1.0, "text": "acme", "box": [0.1, 0.1, 0.2, 0.1]}])
    frames = FakeFrames()
    e = run(job, ocr=ocr, frames=frames,
            profile=make_profile(casino_terms=None))["clips"][0]
    assert chk(e, "brand_spoken")["result"] == "fail"
    assert chk(e, "brand_onscreen")["result"] == "pass"
    assert chk(e, "brand_present")["result"] == "pass"
    assert action(e, "add_brand_overlay") is None
    assert frames.calls == [("proxy.mp4", 0.0, 3.0, 2.0)]   # brand window


def test_brand_missing_adds_overlay_not_strike(tmp_path):
    job = make_job(tmp_path)
    e = run(job)["clips"][0]
    p = chk(e, "brand_present")
    assert p["result"] == "fail" and p["strike"] is False
    assert p["reason"] == C.R_BRAND_OVERLAY
    assert action(e, "add_brand_overlay") == {
        "type": "add_brand_overlay", "text": "ACME", "within_sec": 3,
        "applicable": True}
    assert e["strikes"] == 0


def test_brand_overlay_not_applicable_is_a_soft_strike(tmp_path):
    job = make_job(tmp_path)
    prof = dataclasses.replace(make_profile(),
                               required_overlay=Overlay("{}", 3.0, ()))
    e = run(job, profile=prof)["clips"][0]
    p = chk(e, "brand_present")
    assert p["result"] == "fail" and p["strike"] is True
    assert p["reason"] == C.R_BRAND_NO_OVERLAY
    assert action(e, "add_brand_overlay")["applicable"] is False
    assert e["strikes"] == 1


def test_no_required_overlay_skips_brand_checks(tmp_path):
    job = make_job(tmp_path)
    e = run(job, profile=make_profile(required_overlay=None))["clips"][0]
    for n in ("brand_spoken", "brand_onscreen", "brand_present"):
        assert chk(e, n)["result"] == "skipped"
        assert chk(e, n)["reason"] == C.R_NO_OVERLAY
    assert action(e, "add_brand_overlay") is None


# --------------------------------------------------------------- blocklist

@pytest.mark.parametrize("text", [
    "FREE MONEY", "free   money", "Free-Money!", f"fr{ZW}ee money",
    "\N{FULLWIDTH LATIN SMALL LETTER F}ree money", "cant lose",
    "can\N{RIGHT SINGLE QUOTATION MARK}t LOSE", "SURE\tBET", "fr\N{SOFT HYPHEN}ee money",
    "fre\N{COMBINING ACUTE ACCENT}e money"])
def test_blocklist_hits_with_evasion(text):
    assert C.blocklist_hits([text], ["free money", "can't lose",
                                     "sure bet"])


@pytest.mark.parametrize("text", ["carefree money", "freemoney?",
                                  "free moneyball", "sure betting", ""])
def test_blocklist_is_whole_word(text):
    assert C.blocklist_hits([text], ["free money", "sure bet"]) == []


def test_blocklist_check_on_words_headline_and_edit_captions(tmp_path):
    job = make_job(tmp_path, words=[W("acme", 0.5), W("free", 2.0),
                                    W("money", 2.4)])
    e = run(job)["clips"][0]
    b = chk(e, "blocklist")
    assert b["result"] == "fail" and b["strike"] is True
    assert b["value"] == {"terms": ["free money"]} and e["strikes"] == 1

    job2 = make_job(tmp_path / "b", clips=[{"id": 1, "start": 0, "end": 10,
                                            "hook": "A sure bet"}])
    assert chk(run(job2)["clips"][0], "blocklist")["result"] == "fail"

    job3 = make_job(tmp_path / "c")
    (job3 / "renders").mkdir()
    (job3 / "renders" / "clip_001.edit.json").write_text(json.dumps(
        {"captions": [{"start": 1, "end": 2, "text": "CAN'T LOSE"}]}),
        encoding="utf-8")
    assert chk(run(job3)["clips"][0], "blocklist")["result"] == "fail"


def test_blocklist_clean_and_empty_profile(tmp_path):
    job = make_job(tmp_path)
    assert chk(run(job)["clips"][0], "blocklist")["result"] == "pass"
    job2 = make_job(tmp_path / "b")
    e = run(job2, profile=make_profile(caption_blocklist=[]))["clips"][0]
    assert chk(e, "blocklist")["reason"] == C.R_NO_BLOCKLIST


def test_planned_headline_is_checked(tmp_path):
    # the headline is "<brand> | <figure>": a blocklisted brand text trips it
    job = make_job(tmp_path, words=[W("won", 1.0), W("$500", 1.5)])
    prof = make_profile(caption_blocklist=["acme"])
    b = chk(run(job, profile=prof)["clips"][0], "blocklist")
    assert b["result"] == "fail"


# ---------------------------------------------------------- text meme

def test_text_meme_flag_and_route(tmp_path):
    job = make_job(tmp_path, clips=[{"id": 1, "start": 0, "end": 10,
                                     "hook": "me when the wifi dies"}])
    cls = MockClassifier({"captions": {"me when the wifi dies": {
        "related": False, "reason": "meme"}}})
    e = run(job, classifier=cls)["clips"][0]
    m = chk(e, "text_meme")
    assert m["result"] == "fail" and m["strike"] is False
    assert e["flags"] == ["text_meme"] and e["kind"] == "text_meme"
    assert allowed(e) == ["meme"]
    assert cls.calls[0][0] == "me when the wifi dies"
    assert "acme" in [b.lower() for b in cls.calls[0][2]]


def test_related_caption_routes_to_main_accounts(tmp_path):
    job = make_job(tmp_path)
    e = run(job)["clips"][0]
    assert chk(e, "text_meme")["result"] == "pass"
    assert e["flags"] == [] and e["kind"] == "main"
    assert allowed(e) == ["ig", "tt"]


def test_classifier_error_is_skipped(tmp_path):
    class Boom(MockClassifier):
        def related(self, *a, **k):
            raise RuntimeError("api down")
    job = make_job(tmp_path)
    e = run(job, classifier=Boom())["clips"][0]
    assert chk(e, "text_meme")["result"] == "skipped"
    assert chk(e, "text_meme")["reason"] == C.R_CLASSIFIER_FAILED


def test_no_caption_skips_text_meme(tmp_path):
    job = make_job(tmp_path, clips=[{"id": 1, "start": 0, "end": 10,
                                     "hook": ""}])
    e = run(job, profile=make_profile(caption_preset=None))["clips"][0]
    assert chk(e, "text_meme")["reason"] == C.R_NO_CAPTION


# ----------------------------------------------------------------- casino

@pytest.mark.parametrize("items,kind", [
    ([{"t": 4, "text": "SPINBET", "box": [0.5, 0.5, 0.1, 0.05]}], "name"),
    ([{"t": 4, "text": "Lucky", "box": [0.5, 0.5, 0.1, 0.05]},
      {"t": 4, "text": "Stars", "box": [0.61, 0.5, 0.1, 0.05]}], "name"),
    ([{"t": 4, "text": "play at wildcasino.gg", "box": [0.5, 0.5, 0.2, 0.05]}],
     "url"),
    ([{"t": 4, "text": "https://roulette-king.org/x", "box": [.5, .5, .2,
                                                              .05]}],
     "url"),
    ([{"t": 4, "text": "USE CODE:", "box": [0.5, 0.5, 0.1, 0.05]},
      {"t": 4, "text": "SLOTS500", "box": [0.61, 0.5, 0.1, 0.05]}],
     "promo_code"),
    ([{"t": 4, "text": "promo code JACKPOT", "box": [0.5, 0.5, 0.2, 0.05]}],
     "promo_code"),
])
def test_casino_hits_flag_blur_and_route(tmp_path, items, kind):
    job = make_job(tmp_path, words=[W("acme", 0.5)])
    e = run(job, ocr=MockOCR(items))["clips"][0]
    c = chk(e, "casino_terms")
    assert c["result"] == "fail" and c["strike"] is False
    assert kind in c["value"]["kinds"]
    assert "casino_footage" in e["flags"]
    boxes = action(e, "blur_boxes")["boxes"]
    assert len(boxes) == 1                 # neighbours merged into one
    b = boxes[0]
    assert b["box"][0] < 0.5 and b["box"][1] < 0.5     # padded
    assert b["t0"] <= 4 <= b["t1"]
    assert len(b["box_px"]) == 4 and b["box_px"][0] < 960
    assert "tt" not in allowed(e) and allowed(e) == ["ig"]
    tt = next(r for r in e["routing"] if r["account"] == "tt")
    assert "casino_footage" in tt["reason"]


@pytest.mark.parametrize("text", [
    "break the code now", "code red", "great stream", "3.5 seconds",
    "e.g. this", "I'm in. Me too", "it. Live now", "gg. Win next",
    "ok. fun", "go. Us", "error code 404", "zip code 90210",
    "use code for free", "USE CODE FOR FREE", "use code ACME",
    "kick.com/streamer", "twitch.tv/name", "discord.gg/abc", "youtube.com",
    "x.com", "instagram.com/name", "tiktok.com/@name", "use code GAMER",
    "https://alphabet.com", "www.better.com"])
def test_casino_no_false_hits(tmp_path, text):
    job = make_job(tmp_path)
    e = run(job, ocr=MockOCR([{"t": 3, "text": text}]))["clips"][0]
    assert chk(e, "casino_terms")["result"] == "pass"
    assert "casino_footage" not in e["flags"]
    assert action(e, "blur_boxes") is None


def test_casino_patterns_off_in_profile(tmp_path):
    job = make_job(tmp_path)
    prof = make_profile(casino_terms={"names": ["spinbet"]})
    e = run(job, profile=prof, ocr=MockOCR([{"t": 3, "text": "x.com"}]))
    assert chk(e["clips"][0], "casino_terms")["result"] == "pass"
    job2 = make_job(tmp_path / "b")
    e2 = run(job2, profile=make_profile(casino_terms=None))["clips"][0]
    assert chk(e2, "casino_terms")["reason"] == C.R_NO_CASINO_TERMS


def test_blur_boxes_pad_merge_and_separate():
    def hit(t, box):
        return {"t": t, "kind": "name", "items": [{"box": box}]}
    hits = [hit(1, [0.1, 0.1, 0.1, 0.1]), hit(2, [0.15, 0.12, 0.1, 0.1]),
            hit(1, [0.7, 0.7, 0.1, 0.1]), hit(9, [0.1, 0.1, 0.1, 0.1]),
            hit(1, [0.0, 0.95, 0.1, 0.1])]
    out = C.blur_boxes(hits, 1.0, (1000, 500))
    assert len(out) == 4
    first = out[0]
    assert first["box"] == [0.08, 0.08, 0.19, 0.16]
    assert (first["t0"], first["t1"]) == (0.5, 2.5)
    assert first["box_px"] == [80, 40, 190, 80]
    clamped = next(b for b in out if b["box"][0] == 0.0)
    assert clamped["box"][1] + clamped["box"][3] <= 1.0
    assert C.blur_boxes(hits, 1.0)[0].get("box_px") is None


# --------------------------------------------------------- storytime tail

def _story(job, entry, cid=1):
    (job / "storytime.json").write_text(json.dumps(
        {"version": 1, "clips": {str(cid): entry}}), encoding="utf-8")


def test_storytime_tail_segments_pass(tmp_path):
    job = make_job(tmp_path)
    _story(job, {"segments": [{"start": 0, "end": 7, "real": False},
                              {"start": 7, "end": 10, "real": True}]})
    e = run(job)["clips"][0]
    t = chk(e, "storytime_tail")
    assert t["result"] == "pass" and t["value"]["method"] == "segments"
    assert e["kind"] == "ai_storytime" and "ai_storytime" in e["flags"]
    assert allowed(e) == ["story"]


@pytest.mark.parametrize("segs", [
    [{"start": 0, "end": 8, "real": False},
     {"start": 8, "end": 10, "real": True}],           # only 2 s real
    [{"start": 0, "end": 7, "real": True},
     {"start": 7, "end": 10, "real": False}],          # synthetic ending
    [{"start": 0, "end": 2, "real": True}],            # real start only
    # real at the end of the segment list but not of the 10 s clip
    [{"start": 0, "end": 2, "real": False},
     {"start": 2, "end": 6, "real": True}],
])
def test_storytime_tail_segments_fail(tmp_path, segs):
    job = make_job(tmp_path)
    _story(job, {"segments": segs})
    t = chk(run(job)["clips"][0], "storytime_tail")
    assert t["result"] == "fail" and t["strike"] is True


def test_storytime_segments_from_edit_json(tmp_path):
    job = make_job(tmp_path)
    _story(job, {})
    (job / "renders").mkdir()
    (job / "renders" / "clip_001.edit.json").write_text(json.dumps(
        {"segments": [{"start": 0, "end": 7, "real": False},
                      {"start": 7, "end": 10, "real": True}]}),
        encoding="utf-8")
    assert chk(run(job)["clips"][0], "storytime_tail")["result"] == "pass"


def test_storytime_clipforge_render_is_skipped(tmp_path):
    job = make_job(tmp_path)
    e = run(job, clip_kinds={1: "ai_storytime"})["clips"][0]
    t = chk(e, "storytime_tail")
    assert t["result"] == "skipped" and t["reason"] == C.R_NO_SYNTHETIC
    assert e["kind"] == "ai_storytime" and allowed(e) == ["story"]


def test_storytime_not_a_storytime_clip(tmp_path):
    job = make_job(tmp_path)
    t = chk(run(job)["clips"][0], "storytime_tail")
    assert t["reason"] == C.R_NOT_STORYTIME


def test_storytime_missing_video_or_proxy_is_skipped(tmp_path):
    job = make_job(tmp_path)
    _story(job, {"video": "../outside.mp4"})
    assert chk(run(job)["clips"][0], "storytime_tail")["reason"] == \
        C.R_NO_CLIP_VIDEO
    job2 = make_job(tmp_path / "b", proxy=False)
    (job2 / "st.mp4").write_bytes(b"x")
    _story(job2, {"video": "st.mp4"})
    assert chk(run(job2)["clips"][0], "storytime_tail")["reason"] == \
        C.R_NO_PROXY


def test_tail_is_real_unit():
    S = C.Segment
    assert C.tail_is_real([S(0, 5, False), S(5, 8, True)], 8)
    assert C.tail_is_real([S(4, 6, True), S(6, 8, True)], 8)
    assert not C.tail_is_real([S(5, 6, True), S(6.2, 8, True)], 8)
    assert not C.tail_is_real([S(0, 8, False)], 8)
    assert C.parse_segments([{"start": 0, "end": 1, "real": "yes"}]) is None
    assert C.parse_segments([{"start": True, "end": 1, "real": True}]) is None
    assert C.parse_segments([{"start": 2, "end": 1, "real": True}]) is None
    assert C.parse_segments([]) is None


def test_hash_matches_unit():
    assert C.hash_matches([0b1010], [0b1011, 0xFFFF])
    assert not C.hash_matches([0b1010, None], [0b1010])
    assert not C.hash_matches([0xFFFFFFFF], [0])
    assert not C.hash_matches([], [1])


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None,
                                  reason="ffmpeg not installed")


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


@needs_ffmpeg
def test_storytime_tail_perceptual_hash(tmp_path):
    """Real ffmpeg: a clip whose last 3 s are cut from the proxy passes; a
    clip that ends on footage not in the proxy fails."""
    job = make_job(tmp_path)
    proxy = job / "proxy.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=8",
            "-pix_fmt", "yuv420p", str(proxy))
    synth = tmp_path / "synth.mp4"
    _ffmpeg("-f", "lavfi", "-i",
            "smptebars=size=320x240:rate=10:duration=4",
            "-pix_fmt", "yuv420p", str(synth))
    tail = tmp_path / "tail.mp4"
    _ffmpeg("-ss", "4", "-t", "3", "-i", str(proxy), "-pix_fmt", "yuv420p",
            str(tail))
    lst = tmp_path / "list.txt"
    lst.write_text(f"file '{synth.as_posix()}'\nfile '{tail.as_posix()}'\n",
                   encoding="utf-8", newline="\n")
    _ffmpeg("-f", "concat", "-safe", "0", "-i", str(lst), "-pix_fmt",
            "yuv420p", str(job / "good.mp4"))
    _ffmpeg("-f", "concat", "-safe", "0", "-i", str(lst), "-t", "3.5",
            "-pix_fmt", "yuv420p", str(job / "bad.mp4"))
    (job / "refined.json").write_text(json.dumps({
        "source_duration_sec": 8.0, "clips": [
            {"id": i, "candidate_id": i, "start": 0.0, "end": 7.0,
             "speech_start": 0.1, "speech_end": 6.9, "score": 80,
             "hook": "", "type": "funny", "n_words": 1, "segment_ids": [0]}
            for i in (1, 2)]}), encoding="utf-8")
    (job / "storytime.json").write_text(json.dumps({"clips": {
        "1": {"video": "good.mp4"}, "2": {"video": "bad.mp4"}}}),
        encoding="utf-8")
    from clipforge.compliance.engines import extract_frames
    data = compliance_job(job, make_profile(casino_terms=None), NoOCR(),
                          MockClassifier(), frames=extract_frames)
    good, bad = (chk(c, "storytime_tail") for c in data["clips"])
    assert good["result"] == "pass", good
    assert good["value"]["method"] == "perceptual_hash"
    # no match is not proof of synthetic footage: skipped, never a strike
    assert bad["result"] == "skipped" and bad["strike"] is False
    assert bad["reason"] == C.R_TAIL_UNCONFIRMED
    assert not list(job.glob(".frames_*"))


# ------------------------------------------- missing inputs: never a crash

def test_no_transcript_skips_brand_spoken(tmp_path):
    job = make_job(tmp_path, transcript=False)
    e = run(job)["clips"][0]
    assert chk(e, "brand_spoken")["result"] == "skipped"
    assert chk(e, "brand_spoken")["reason"] == C.R_NO_TRANSCRIPT
    assert action(e, "add_brand_overlay") is not None


def test_ocr_off_skips_ocr_checks(tmp_path):
    job = make_job(tmp_path)
    e = run(job, ocr=NoOCR())["clips"][0]
    for n in ("brand_onscreen", "casino_terms"):
        assert chk(e, n)["result"] == "skipped"
        assert chk(e, n)["reason"] == OCR_OFF
    assert action(e, "add_brand_overlay") is not None


def test_ocr_unavailable_raised_is_skipped(tmp_path):
    class Gone(MockOCR):
        def read(self, frames):
            raise OCRUnavailable(OCR_OFF)

    class Broken(MockOCR):
        def read(self, frames):
            raise ValueError("C:\\secret\\path")
    for eng, why in ((Gone(), OCR_OFF), (Broken(), C.R_OCR_FAILED)):
        job = make_job(tmp_path / eng.__class__.__name__)
        e = run(job, ocr=eng)["clips"][0]
        assert chk(e, "casino_terms")["reason"] == why
        assert chk(e, "brand_onscreen")["reason"] == why


def test_frame_sampling_failure_is_skipped(tmp_path):
    job = make_job(tmp_path)
    e = run(job, frames=FakeFrames(fail=True))["clips"][0]
    assert chk(e, "casino_terms")["reason"] == SAMPLE_FAILED


def test_no_proxy_skips_ocr(tmp_path):
    job = make_job(tmp_path, proxy=False)
    e = run(job)["clips"][0]
    assert chk(e, "casino_terms")["reason"] == C.R_NO_PROXY


def test_no_manifest_still_runs(tmp_path):
    job = make_job(tmp_path, manifest=False)
    data = run(job)
    assert data["source_size"] is None
    assert chk(data["clips"][0], "casino_terms")["reason"] == C.R_NO_PROXY


# --------------------------------------------------- order and fail-fast

def test_light_checks_run_before_deep_checks(tmp_path):
    log: list = []
    job = make_job(tmp_path, clips=[
        {"id": 1, "start": 0, "end": 10, "hook": "one"},
        {"id": 2, "start": 20, "end": 30, "hook": "two"}], words=[])
    run(job, ocr=LoggedOCR([], log), classifier=LoggedClassifier(None, log),
        frames=FakeFrames())
    kinds = [x[0] for x in log]
    # per clip: classifier (light) first, then OCR on brand window + clip
    assert kinds == ["classify", "ocr", "ocr", "classify", "ocr", "ocr"]


def test_deep_checks_not_run_for_clip_at_max_strikes(tmp_path):
    log: list = []
    job = make_job(tmp_path, clips=[
        {"id": 1, "start": 0, "end": 10, "hook": "free money now"},
        {"id": 2, "start": 20, "end": 30, "hook": "fine"}], words=[])
    ocr = LoggedOCR([{"t": 25, "text": "spinbet"}], log)
    cls = LoggedClassifier(None, log)
    frames = FakeFrames()
    data = run(job, profile=make_profile(gate={"max_strikes": 1}), ocr=ocr,
               classifier=cls, frames=frames)
    doomed, ok = data["clips"]
    assert doomed["at_max_strikes"] is True and doomed["strikes"] == 1
    for n in ("brand_onscreen", "storytime_tail"):
        assert chk(doomed, n)["reason"] == C.R_DOOMED
    assert ok["at_max_strikes"] is False
    # clip 1: casino only (routing safety); clip 2: brand window + casino
    assert ocr.calls == 3 and len(cls.calls) == 2
    assert [c[1:] for c in frames.calls] == [
        (0.0, 10.0, 1.0), (20.0, 23.0, 2.0), (20.0, 30.0, 1.0)]
    assert chk(doomed, "casino_terms")["result"] == "pass"
    assert "casino_footage" in ok["flags"]


def test_doomed_clip_with_casino_still_flagged(tmp_path):
    job = make_job(tmp_path, clips=[
        {"id": 1, "start": 0, "end": 10, "hook": "free money now"}])
    e = run(job, profile=make_profile(gate={"max_strikes": 1}),
            ocr=MockOCR([{"t": 5, "text": "spinbet"}]))["clips"][0]
    assert e["at_max_strikes"] is True
    assert chk(e, "casino_terms")["result"] == "fail"
    assert "casino_footage" in e["flags"] and "tt" not in allowed(e)


def test_one_strike_under_default_max_still_runs_deep(tmp_path):
    job = make_job(tmp_path, clips=[{"id": 1, "start": 0, "end": 10,
                                     "hook": "free money"}])
    ocr = MockOCR()
    e = run(job, ocr=ocr)["clips"][0]
    assert e["strikes"] == 1 and e["at_max_strikes"] is False
    assert ocr.calls == 2


# ------------------------------------------------------- routing outcomes

def test_routing_combined_casino_and_text_meme(tmp_path):
    job = make_job(tmp_path, clips=[{"id": 1, "start": 0, "end": 10,
                                     "hook": "meme"}])
    cls = MockClassifier({"captions": {"meme": {"related": False}}})
    e = run(job, classifier=cls,
            ocr=MockOCR([{"t": 2, "text": "spinbet"}]))["clips"][0]
    assert e["flags"] == ["casino_footage", "text_meme"]
    assert allowed(e) == ["meme"]


def test_routing_casino_storytime(tmp_path):
    job = make_job(tmp_path)
    e = run(job, clip_kinds={1: "ai_storytime"},
            ocr=MockOCR([{"t": 2, "text": "spinbet"}]))["clips"][0]
    assert e["flags"] == ["casino_footage", "ai_storytime"]
    assert allowed(e) == ["story"]


def test_routing_main_clean(tmp_path):
    job = make_job(tmp_path)
    e = run(job)["clips"][0]
    assert allowed(e) == ["ig", "tt"]
    ig = e["routing"][0]
    assert ig["caption"] == "the hook" and 8 <= len(ig["hashtags"]) <= 12


# -------------------------------------------------------- normalize_text

def test_normalize_text():
    assert C.normalize_text("  " + chr(0xFF26) + "ree" + ZW + "-MONEY!! ") == "free money"
    assert C.normalize_text("Can\N{RIGHT SINGLE QUOTATION MARK}t") == "cant"
    assert C.normalize_text("Caf\N{LATIN SMALL LETTER E WITH ACUTE}") == "cafe"
    assert C.normalize_text(None) == "" and C.normalize_text(5) == ""


# ------------------------------------------------- review round 1 (F71)

def _acct(e, account):
    return next(r for r in e["routing"] if r["account"] == account)


def test_casino_unverified_blocks_tiktok_when_ocr_off(tmp_path):
    job = make_job(tmp_path)
    e = run(job, ocr=NoOCR())["clips"][0]
    assert chk(e, "casino_terms")["result"] == "skipped"
    assert "casino_unverified" in e["flags"]
    tt = _acct(e, "tt")
    assert tt["allowed"] is False and tt["reason"] == "casino check skipped"
    assert tt["hashtags"] == [] and tt["caption"] == ""
    assert allowed(e) == ["ig"]


@pytest.mark.parametrize("why", ["no_proxy", "sample_failed"])
def test_casino_unverified_on_other_skips(tmp_path, why):
    job = make_job(tmp_path, proxy=why != "no_proxy")
    frames = FakeFrames(fail=why == "sample_failed")
    e = run(job, frames=frames)["clips"][0]
    assert "casino_unverified" in e["flags"]
    assert _acct(e, "tt")["allowed"] is False


def test_no_casino_terms_means_no_unverified_flag(tmp_path):
    job = make_job(tmp_path)
    e = run(job, ocr=NoOCR(),
            profile=make_profile(casino_terms=None))["clips"][0]
    assert "casino_unverified" not in e["flags"]
    assert allowed(e) == ["ig", "tt"]


def test_casino_unverified_with_text_meme_keeps_meme_routing(tmp_path):
    job = make_job(tmp_path, clips=[{"id": 1, "start": 0, "end": 10,
                                     "hook": "meme"}])
    cls = MockClassifier({"captions": {"meme": {"related": False}}})
    e = run(job, ocr=NoOCR(), classifier=cls)["clips"][0]
    assert e["flags"] == ["casino_unverified", "text_meme"]
    assert allowed(e) == ["meme"]


def test_casino_unverified_on_doomed_clip_with_ocr_off(tmp_path):
    job = make_job(tmp_path, clips=[{"id": 1, "start": 0, "end": 10,
                                     "hook": "free money"}])
    e = run(job, ocr=NoOCR(),
            profile=make_profile(gate={"max_strikes": 1}))["clips"][0]
    assert e["at_max_strikes"] is True
    assert _acct(e, "tt")["allowed"] is False


@pytest.mark.parametrize("text,flagged", [
    ("what's at stake", False), ("shuffle playlist", False),
    ("high stakes", False), ("Stake.com", True), ("STAKE CASINO", True),
    ("play on shuffle.com", True), ("ROOBET", True)])
def test_profile_casino_names_are_brand_forms(text, flagged):
    from clipforge.campaigns.profile import load_profile
    prof = load_profile(
        "togi", Path(__file__).resolve().parents[1] / "campaigns")
    ct = {"names": prof.casino_terms["names"], "url_pattern": False,
          "promo_code_pattern": False}
    hits = C.find_casino([{"t": 1.0, "text": text, "box": [0, 0, .1, .1]}],
                         ct)
    assert bool(hits) is flagged


def test_promo_code_needs_promo_word_and_a_real_code():
    ct = {"names": ["stake.com", "roobet"], "url_pattern": False,
          "promo_code_pattern": True}

    def hit(text):
        return bool(C.find_casino([{"t": 1, "text": text,
                                    "box": [0, 0, .1, .1]}], ct, ["ACME"]))
    assert hit("USE CODE STAKE") and hit("use code roobet50")
    assert hit("Bonus code SPIN") and hit("promo code: slots7")
    for t in ("error code 404", "zip code 90210", "use code for free",
              "USE CODE FOR FREE", "use code ACME", "code RED50",
              "use code GAMER", "use code WIN500"):
        assert not hit(t), t


@pytest.mark.parametrize("text", [
    "stake.com", "roobet.com/r/xyz", "luckyslots.bet",
    "www dot bigcasino dot com", "https://example.bet", "www . spin . bet",
    "spinzone dot com", "visit Lucky-Spin.GG/promo", "bet365.com",
    "https://www.stake.com/casino"])
def test_url_pattern_hits(text):
    # names hold no bare words here, so only the link rule can match
    ct = {"names": ["stake.com", "roobet.io"], "url_pattern": True,
          "promo_code_pattern": False}
    assert C.find_casino([{"t": 1, "text": text, "box": [0, 0, .1, .1]}], ct)


def test_spaced_letters_and_lookalikes_in_blocklist():
    cyr_e = chr(0x0435)
    assert C.blocklist_hits(["total s c a m!"], ["scam"])
    assert C.blocklist_hits(["fr" + cyr_e + cyr_e + " money"], ["free money"])
    assert C.blocklist_hits(["a s s"], ["ass"])
    for t in ("first class", "a big bass", "Class A, S, S tier",
              "a s s e t"):
        assert not C.blocklist_hits([t], ["ass"]), t
    # a spelled-out run must be the whole term on its own
    assert not C.blocklist_hits(["f r e e money"], ["free money"])
    russian = chr(0x0441) + chr(0x0442) + chr(0x0430) + chr(0x0432)
    assert C.normalize_text(russian) == russian      # real Cyrillic kept


def test_classifier_junk_verdict_is_skipped(tmp_path):
    class Junk(MockClassifier):
        def related(self, *a, **k):
            return None, "?"
    job = make_job(tmp_path)
    e = run(job, classifier=Junk())["clips"][0]
    assert chk(e, "text_meme")["result"] == "skipped"
    assert chk(e, "text_meme")["reason"] == C.R_CLASSIFIER_FAILED
    assert "text_meme" not in e["flags"]


@pytest.mark.parametrize("segs", [[], "x", [{"start": 0, "end": 1}],
                                  [{"start": 5, "end": 1, "real": True}]])
def test_junk_segments_are_skipped(tmp_path, segs):
    job = make_job(tmp_path)
    _story(job, {"segments": segs})
    t = chk(run(job)["clips"][0], "storytime_tail")
    assert t["result"] == "skipped" and t["reason"] == C.R_SEGMENTS_INVALID
    assert t["strike"] is False


def test_inputs_hash_tracks_ocr_state_proxy_and_story_video(tmp_path):
    import os

    class Off(MockOCR):
        @property
        def available(self):
            return False

        @property
        def unavailable_reason(self):
            return OCR_OFF
    job = make_job(tmp_path)
    (job / "st.mp4").write_bytes(b"v1")
    _story(job, {"video": "st.mp4"})
    h = [run(job, frames=FakeFrames(fail=True))["inputs_hash"]]
    h.append(run(job, ocr=Off(), frames=FakeFrames(fail=True))["inputs_hash"])
    (job / "proxy.mp4").write_bytes(b"a different proxy")
    st = (job / "proxy.mp4").stat()
    os.utime(job / "proxy.mp4", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    h.append(run(job, ocr=Off(), frames=FakeFrames(fail=True))["inputs_hash"])
    (job / "st.mp4").write_bytes(b"v2")
    h.append(run(job, ocr=Off(), frames=FakeFrames(fail=True))["inputs_hash"])
    assert len(set(h)) == 4


def test_content_area_and_aspect_crops():
    import numpy as np
    img = np.zeros((100, 200, 3), np.uint8)
    img[10:90, 50:150] = 200
    assert C.content_area(img).shape[:2] == (80, 100)
    assert C.content_area(np.zeros((50, 50), np.uint8)) is None
    wide = np.zeros((90, 160), np.uint8)
    crops = C.aspect_crops(wide, 9 / 16)
    assert len(crops) == 5 and all(c.shape == (90, 51) for c in crops)
    assert len(C.aspect_crops(wide, 16 / 9)) == 1
    tall = np.zeros((160, 90), np.uint8)
    assert all(c.shape == (51, 90) for c in C.aspect_crops(tall, 16 / 9))


@needs_ffmpeg
def test_storytime_tail_vertical_crop_matches_wide_proxy(tmp_path):
    """A 9:16 clip whose ending is a centre crop of the 16:9 proxy passes;
    a full-frame comparison could never match it."""
    job = make_job(tmp_path)
    proxy = job / "proxy.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=640x360:rate=10:duration=8",
            "-pix_fmt", "yuv420p", str(proxy))
    synth = tmp_path / "synth.mp4"
    _ffmpeg("-f", "lavfi", "-i", "smptebars=size=180x320:rate=10:duration=4",
            "-pix_fmt", "yuv420p", str(synth))
    tail = tmp_path / "tail.mp4"
    _ffmpeg("-ss", "4", "-t", "3", "-i", str(proxy), "-vf",
            "crop=202:360:219:0,scale=180:320,setsar=1", "-pix_fmt",
            "yuv420p", str(tail))
    lst = tmp_path / "list.txt"
    lst.write_text(f"file '{synth.as_posix()}'\nfile '{tail.as_posix()}'\n",
                   encoding="utf-8", newline="\n")
    _ffmpeg("-f", "concat", "-safe", "0", "-i", str(lst), "-pix_fmt",
            "yuv420p", str(job / "vert.mp4"))
    (job / "refined.json").write_text(json.dumps({
        "source_duration_sec": 8.0, "clips": [
            {"id": 1, "candidate_id": 1, "start": 0.0, "end": 7.0,
             "speech_start": 0.1, "speech_end": 6.9, "score": 80,
             "hook": "", "type": "funny", "n_words": 1,
             "segment_ids": [0]}]}), encoding="utf-8")
    _story(job, {"video": "vert.mp4"})
    from clipforge.compliance.engines import extract_frames
    data = compliance_job(job, make_profile(casino_terms=None), NoOCR(),
                          MockClassifier(), frames=extract_frames)
    t = chk(data["clips"][0], "storytime_tail")
    assert t["result"] == "pass", t
