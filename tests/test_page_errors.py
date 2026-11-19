"""Failed jobs show fixed sentences on the page, never raw exception text."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from clipforge.common import errors as pe
from clipforge.common.manifest import Manifest, Stage
from clipforge.pipeline import PipelineConfig
from clipforge.server.app import create_app

# what the user saw on Nov 19 (anthropic SDK AuthenticationError str)
REAL_401 = ("Error code: 401 - {'type': 'error', 'error': {'type': "
            "'authentication_error', 'message': 'invalid x-api-key'}, "
            "'request_id': 'req_011ChCstMnFweryrXEssf9T5'}")


@pytest.mark.parametrize("raw,expected", [
    (REAL_401, pe.KEY_REJECTED),
    ("Error code: 400 - {'error': {'message': 'Your credit balance is too low'}}", pe.NO_CREDIT),
    ("Error code: 429 - {'type': 'rate_limit_error'}", pe.RATE_LIMITED),
    ("Error code: 529 - {'type': 'overloaded_error'}", pe.API_BUSY),
    ("APIConnectionError: Connection error.", pe.NO_NETWORK),
])
def test_api_failures_get_a_clear_instruction(raw, expected):
    assert pe.page_error(raw, Stage.CANDIDATES_READY) == expected


@pytest.mark.parametrize("raw", [
    "ffmpeg failed: C:\\Users\\diego\\clipforge-workspace\\job\\x.mp4",
    "[Errno 2] No such file or directory: '/home/x/job/a.json'",
    "Traceback (most recent call last): boom",
    "x" * 500, "", None, 42, ["list"],
    "failed for job-abc123 badly",
])
def test_raw_text_is_replaced_with_the_step_sentence(raw):
    out = pe.page_error(raw, Stage.RENDERED, "job-abc123")
    assert out.startswith("The rendering step failed.")
    for bad in ("/", "\\", "job-abc123", "Errno", "Traceback"):
        assert bad not in out


def test_page_safe_sentences_pass_through():
    from clipforge.pipeline import RECIPE_FAILED
    assert pe.page_error(RECIPE_FAILED, Stage.INGESTED) == RECIPE_FAILED


def test_unknown_stage_still_gives_a_sentence():
    assert pe.page_error("x/y", "weird").startswith("The processing step")


def test_api_shows_the_key_sentence_not_the_raw_error(tmp_path):
    ws = tmp_path / "ws"
    m = Manifest(job_id="job-key", stage=Stage.TRANSCRIBED)
    m.record(Stage.CANDIDATES_READY, datetime.now(timezone.utc), ok=False,
             error=REAL_401)
    m.save(ws / "job-key")
    c = TestClient(create_app(ws, config=PipelineConfig(
        asr_engine="mock", highlight_engine="mock", detector="haar"),
        sync_pipeline=True))
    listed = c.get("/api/jobs").json()[0]
    detail = c.get("/api/jobs/job-key").json()
    for e in (listed["error"], detail["error"]):
        assert e == pe.KEY_REJECTED
        assert "req_" not in e and "{" not in e
    # the raw text is kept for debugging
    assert "invalid x-api-key" in Manifest.load(ws / "job-key").error
