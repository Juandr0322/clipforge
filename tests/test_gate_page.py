"""F62: the review page shows the gate's decision per clip, and which
recording segment and campaign a job belongs to."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from clipforge.capture import write_segment_record
from clipforge.common.manifest import Manifest, Stage
from clipforge.pipeline import PipelineConfig
from clipforge.quality.gate import PAGE_LABELS, page_summary
from clipforge.quality.report import report_path, update_section
from clipforge.refine.refine import RefinedClip, RefinedSet
from clipforge.server.app import create_app

MOCK_CFG = PipelineConfig(asr_engine="mock", highlight_engine="mock",
                          detector="haar")


def _gate(decision="remove", mode="shadow", strikes=2, removed=False,
          failed=("speech_first_3s", "hook_score")):
    checks = [{"name": n, "kind": "hard" if n == "duplicate" else "soft",
               "result": "fail", "value": 0, "threshold": 1, "reason": ""}
              for n in failed]
    checks.append({"name": "words_per_sec", "kind": "soft", "result": "pass"})
    return {"mode": mode, "decision": decision, "why": "x", "strikes": strikes,
            "max_strikes": 2, "removed": removed, "checks": checks}


def _job(ws, jid, n_clips=2):
    d = ws / jid
    Manifest(job_id=jid, stage=Stage.RENDERED,
             refined_path="refined.json").save(d)
    clips = [RefinedClip(id=i, candidate_id=i, start=10.0 * i,
                         end=10.0 * i + 8, speech_start=10.0 * i + 1,
                         speech_end=10.0 * i + 7, score=50, hook="h",
                         type="insight", n_words=5, segment_ids=[i])
             for i in range(1, n_clips + 1)]
    RefinedSet(source_duration_sec=60.0, clips=clips).save(d / "refined.json")
    (d / "renders").mkdir()
    return d


@pytest.fixture
def ws_client(tmp_path):
    ws = tmp_path / "ws"
    return ws, TestClient(create_app(ws, config=MOCK_CFG, sync_pipeline=True))


# ---------------------------------------------------------------- summary
def test_summary_lists_failed_checks_with_fixed_labels():
    s = page_summary(_gate())
    assert s == {"decision": "remove", "mode": "shadow", "strikes": 2,
                 "max_strikes": 2, "removed": False,
                 "failed": [{"name": "speech_first_3s", "kind": "soft",
                             "label": PAGE_LABELS["speech_first_3s"]},
                            {"name": "hook_score", "kind": "soft",
                             "label": PAGE_LABELS["hook_score"]}]}


def test_every_gate_check_has_a_page_label():
    from clipforge.quality.gate import HARD_CHECKS, SOFT_CHECKS
    assert set(PAGE_LABELS) == set(HARD_CHECKS) | set(SOFT_CHECKS)
    for label in PAGE_LABELS.values():
        assert "/" not in label and "\\" not in label


@pytest.mark.parametrize("junk", [
    None, [], "remove", 3, {}, {"decision": "drop", "mode": "shadow"},
    {"decision": "keep", "mode": "loud"}, {"decision": ["keep"], "mode": "off"},
    {"decision": "keep", "mode": {"x": 1}},
])
def test_junk_sections_give_none(junk):
    assert page_summary(junk) is None


@pytest.mark.parametrize("field,value", [
    ("strikes", "2"), ("strikes", True), ("strikes", 1.5), ("strikes", None),
    ("max_strikes", [2]), ("removed", "yes"), ("checks", "all"),
    ("checks", [None, 3, "x", {"name": ["hook_score"], "result": "fail"},
                {"name": "/etc/passwd", "result": "fail"},
                {"name": "hook_score", "result": "fail", "kind": {"a": 1}}]),
])
def test_junk_fields_never_raise(field, value):
    g = _gate()
    g[field] = value
    s = page_summary(g)
    assert s["decision"] == "remove"
    assert isinstance(s["strikes"], int) and isinstance(s["removed"], bool)
    for f in s["failed"]:
        assert f["name"] in PAGE_LABELS and f["kind"] in ("hard", "soft")


# ---------------------------------------------------------------- server
def test_job_detail_carries_each_clips_gate(ws_client):
    ws, client = ws_client
    d = _job(ws, "job-gate")
    update_section(d, 1, "gate", _gate())
    update_section(d, 2, "gate", _gate(decision="keep", strikes=1,
                                       failed=("hook_score",)))
    clips = {c["id"]: c for c in client.get("/api/jobs/job-gate").json()["clips"]}
    assert clips[1]["gate"]["decision"] == "remove"
    assert [f["name"] for f in clips[1]["gate"]["failed"]] == \
        ["speech_first_3s", "hook_score"]
    assert clips[2]["gate"]["decision"] == "keep"
    # shadow mode removes nothing: both videos are still offered
    assert clips[1]["video_ready"] and clips[2]["video_ready"]


def test_clip_without_report_or_with_a_damaged_one_has_no_gate(ws_client):
    ws, client = ws_client
    d = _job(ws, "job-nogate")
    p = report_path(d, 2)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{not json", encoding="utf-8")
    r = client.get("/api/jobs/job-nogate")
    assert r.status_code == 200
    assert [c["gate"] for c in r.json()["clips"]] == [None, None]


def test_enforce_removed_clip_offers_no_video(ws_client):
    ws, client = ws_client
    d = _job(ws, "job-enf")
    update_section(d, 1, "gate", _gate(mode="enforce", removed=True))
    clips = {c["id"]: c for c in client.get("/api/jobs/job-enf").json()["clips"]}
    assert clips[1]["video_ready"] is False
    assert clips[1]["gate"]["removed"] is True
    assert clips[2]["video_ready"] is True


def test_recorded_job_shows_segment_and_campaign(ws_client):
    ws, client = ws_client
    d = _job(ws, "job-seg")
    write_segment_record(d, "streamer-20261119-2000", 3, 1120.0, 300.0)
    from clipforge.campaigns import _parse_one, template, write_job_campaign
    write_job_campaign(d, _parse_one(template()["campaigns"][0], 0))
    _job(ws, "job-plain")
    jobs = {j["job_id"]: j for j in client.get("/api/jobs").json()}
    assert jobs["job-seg"]["segment"] == {"session": "streamer-20261119-2000",
                                          "index": 3}
    assert jobs["job-plain"]["segment"] is None
    assert jobs["job-plain"]["campaign"] is None
    assert jobs["job-seg"]["campaign"] == "example-campaign"
    detail = client.get("/api/jobs/job-seg").json()
    assert detail["segment"]["index"] == 3
    assert detail["campaign"] == "example-campaign"


def test_damaged_segment_record_is_not_shown(ws_client):
    ws, client = ws_client
    d = _job(ws, "job-badseg")
    (d / "capture_segment.json").write_text('{"session": 5, "index": "x"}',
                                            encoding="utf-8")
    (listed,) = client.get("/api/jobs").json()
    assert listed["segment"] is None
