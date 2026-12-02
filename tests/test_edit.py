"""F64: hand edits of one clip (edit.json + editor routes)."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from clipforge import edit as he
from clipforge.edit import EditError, parse_edit
from clipforge.pipeline import PipelineConfig
from clipforge.reframe.detect import CropKeyframe, CropPath
from clipforge.render.render import parse_probe, probe
from clipforge.server.app import create_app

FIX = Path(__file__).parent / "fixtures"
MOCK_CFG = PipelineConfig(asr_engine="mock", highlight_engine="mock",
                          detector="haar")


def _good(**over):
    e = {"version": 1, "clip_id": 1, "ranges": [[10.0, 14.0], [16.0, 20.5]],
         "captions_on": True,
         "captions": [{"start": 9.0, "end": 11.0, "text": "hello there"}]}
    e.update(over)
    return e


# ---------------------------------------------------------------- parser
def test_parse_good_edit():
    e = parse_edit(_good(), 1, 60.0)
    assert e.ranges == [(10.0, 14.0), (16.0, 20.5)]
    assert e.total == pytest.approx(8.5)
    assert e.captions[0].text == "hello there"
    assert parse_edit(e.to_json(), 1, 60.0).to_json() == e.to_json()


def test_touching_pieces_are_allowed():          # what "split" produces
    e = parse_edit(_good(ranges=[[10, 12], [12, 15]]), 1, 60.0)
    assert len(e.ranges) == 2


@pytest.mark.parametrize("ranges", [
    [], [[5, 4]], [[1, 1.1]], [[-1, 3]], [[1, 61]], [[1, 5], [4, 8]],
    [[5, 9], [1, 3]], [[1, "5"]], [[True, 5]], [[1, 5, 6]], "1-5", [5],
    [[float("nan"), 5]], [[1, float("inf")]], [[1, 10 ** 400]],
    [[i, i + 0.5] for i in range(0, 61)],
])
def test_bad_ranges_give_the_fixed_sentence(ranges):
    with pytest.raises(EditError) as ei:
        parse_edit(_good(ranges=ranges), 1, 60.0)
    assert str(ei.value) in (he.BAD_RANGES, he.TOO_LONG)


def test_too_long_edit():
    with pytest.raises(EditError, match="180 seconds"):
        parse_edit(_good(ranges=[[0, 100], [100, 190]]), 1, 300.0)


@pytest.mark.parametrize("junk", [
    None, [], "x", 3, {"captions_on": "yes", "ranges": [[1, 2]]},
    {"ranges": [[1, 2]], "captions": "all"},
    {"ranges": [[1, 2]], "captions": [None]},
    {"ranges": [[1, 2]], "captions": [{"start": 2, "end": 1, "text": "x"}]},
    {"ranges": [[1, 2]], "captions": [{"start": "1", "end": 2, "text": "x"}]},
])
def test_junk_edits_never_raise_anything_else(junk):
    with pytest.raises(EditError):
        parse_edit(junk, 1, 60.0)


def test_caption_text_is_sanitised_and_empty_cards_dropped():
    e = parse_edit(_good(captions=[
        {"start": 10, "end": 11, "text": "{\\b1}bold‮ x\n y"},
        {"start": 11, "end": 12, "text": "   "},
        {"start": 12, "end": 13, "text": ["not", "text"]},
        {"start": 13, "end": 14, "text": "a" * 500}]), 1, 60.0)
    assert [c.text for c in e.captions][:1] == ["b1bold x y"]
    assert len(e.captions) == 2 and len(e.captions[1].text) <= he.MAX_CARD_CHARS


def test_load_edit_ignores_damaged_files(tmp_path):
    (tmp_path / "renders").mkdir()
    assert he.load_edit(tmp_path, 1, 60.0) is None
    he.edit_path(tmp_path, 1).write_text("{oops", encoding="utf-8")
    assert he.load_edit(tmp_path, 1, 60.0) is None
    he.edit_path(tmp_path, 1).write_text(json.dumps(_good(ranges=[[5, 4]])),
                                         encoding="utf-8")
    assert he.load_edit(tmp_path, 1, 60.0) is None


def test_save_edit_writes_lf_utf8(tmp_path, monkeypatch):
    (tmp_path / "renders").mkdir()
    seen = {}
    real = Path.write_text

    def spy(self, data, **kw):
        seen.update(kw)
        return real(self, data, **kw)
    monkeypatch.setattr(Path, "write_text", spy)
    he.save_edit(tmp_path, parse_edit(_good(), 1, 60.0))
    assert seen == {"encoding": "utf-8", "newline": "\n"}


# ---------------------------------------------------------------- timing
def test_piece_cards_are_clipped_and_relative():
    cards = [he.Card(9.0, 11.0, "a"), he.Card(11.0, 13.0, "b"),
             he.Card(13.98, 16.0, "c"), he.Card(20.0, 21.0, "d")]
    out = he.piece_cards(cards, 10.0, 14.0)
    assert [(c.text, c.start, c.end) for c in out] == [
        ("a", 0.0, 1.0), ("b", 1.0, 3.0)]        # "c" is under 0.05 s here


def test_piece_crop_follows_the_clip_path():
    crop = CropPath(clip_id=1, mode="tracked", keyframes=[
        CropKeyframe(t=0, cx=0.2), CropKeyframe(t=10, cx=0.8)])
    pc = he.piece_crop(crop, 100.0, 105.0, 107.0)   # clip starts at 100
    assert pc.keyframes[0].t == 0
    assert pc.keyframes[0].cx == pytest.approx(0.5)
    assert pc.keyframes[-1].t == pytest.approx(2.0)
    assert pc.keyframes[-1].cx == pytest.approx(0.62)
    centre = CropPath(clip_id=1, mode="center")
    assert he.piece_crop(centre, 0, 1, 2) is centre


def test_default_edit_uses_the_reviewers_trim():
    from clipforge.review.store import Review
    from clipforge.transcribe.schema import Word

    class C:
        id, start, end = 2, 30.0, 45.0
    words = [Word(w="hi", start=31.0, end=31.4), Word(w="you.", start=31.5,
                                                    end=32.0)]
    e = he.default_edit(C, words, 100.0)
    assert e.ranges == [(30.0, 45.0)] and e.captions[0].start == 31.0
    r = Review(clip_id=2, decision="approved", adjusted_start=29.0,
               adjusted_end=40.0)
    assert he.default_edit(C, words, 100.0, r).ranges == [(29.0, 40.0)]
    assert he.window(5.0, 50.0, 60.0) == (0.0, 60.0)


# ---------------------------------------------------------------- server
@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    """One real mock-pipeline job, rendered once; tests copy it."""
    ws = tmp_path_factory.mktemp("edit_ws")
    client = TestClient(create_app(ws, config=MOCK_CFG, sync_pipeline=True))
    with open(FIX / "speech_30s.mp4", "rb") as f:
        jid = client.post("/api/jobs", files={"file": ("a.mp4", f,
                                                        "video/mp4")}).json()["job_id"]
    return ws, jid


@pytest.fixture
def job(rendered, tmp_path):
    src, jid = rendered
    ws = tmp_path / "ws"
    shutil.copytree(src, ws)
    return ws, jid, TestClient(create_app(ws, config=MOCK_CFG,
                                          sync_pipeline=True))


def _dur(p):
    return parse_probe(probe(p)).duration


def _no_leak(detail, ws, jid):
    assert "/" not in detail and "\\" not in detail
    assert str(ws) not in detail and jid not in detail


def test_get_edit_starts_from_the_automatic_cut(job):
    ws, jid, c = job
    clips = c.get(f"/api/jobs/{jid}").json()["clips"]
    cl = clips[-1]
    g = c.get(f"/api/jobs/{jid}/clips/{cl['id']}/edit").json()
    assert g["saved"] is False and g["state"] is None
    assert g["edit"]["ranges"] == [[cl["start"], cl["end"]]]
    w0, w1 = g["window"]
    assert w0 <= cl["start"] and w1 >= cl["end"] and g["edit"]["captions"]


def test_save_renders_the_edit_and_reset_brings_back_the_cut(job):
    ws, jid, c = job
    cl = c.get(f"/api/jobs/{jid}").json()["clips"][-1]
    cid, a, b = cl["id"], cl["start"], cl["end"]
    video = ws / jid / "renders" / f"clip_{cid:03d}.mp4"
    before = _dur(video)
    e = c.get(f"/api/jobs/{jid}/clips/{cid}/edit").json()["edit"]
    e["ranges"] = [[a, a + 3.0], [a + 6.0, b]]
    r = c.post(f"/api/jobs/{jid}/clips/{cid}/edit", json=e)
    assert r.status_code == 202
    expected = 3.0 + (b - a - 6.0)
    assert abs(_dur(video) - expected) <= max(0.5, expected * 0.03)
    assert he.auto_path(ws / jid, cid).exists()
    saved = json.loads(he.edit_path(ws / jid, cid).read_text(encoding="utf-8"))
    assert saved["ranges"] == [[round(a, 3), round(a + 3.0, 3)],
                               [round(a + 6.0, 3), round(b, 3)]]
    detail = {x["id"]: x for x in c.get(f"/api/jobs/{jid}").json()["clips"]}
    assert detail[cid]["edit_state"] == "edited"
    rep = json.loads((ws / jid / "renders" / f"clip_{cid:03d}.report.json")
                     .read_text(encoding="utf-8"))
    assert rep["edit"]["applied"] is True and rep["edit"]["pieces"] == 2
    g = c.get(f"/api/jobs/{jid}/clips/{cid}/edit").json()
    assert g["saved"] is True and g["can_reset"] is True

    assert c.post(f"/api/jobs/{jid}/clips/{cid}/edit/reset").status_code == 200
    assert _dur(video) == pytest.approx(before, abs=0.05)
    assert not he.edit_path(ws / jid, cid).exists()
    assert c.get(f"/api/jobs/{jid}").json()["clips"][-1]["edit_state"] is None


def test_bad_edit_is_a_fixed_400(job):
    ws, jid, c = job
    r = c.post(f"/api/jobs/{jid}/clips/0/edit", json={"ranges": [[5, 4]]})
    assert r.status_code == 400 and r.json()["detail"] == he.BAD_RANGES
    _no_leak(r.json()["detail"], ws, jid)


def test_failed_render_keeps_the_previous_video(job, monkeypatch):
    ws, jid, c = job
    from clipforge.render import render as rr
    video = ws / jid / "renders" / "clip_000.mp4"
    data = video.read_bytes()

    def boom(cmd, timeout=0):
        raise rr.RenderError(f"ffmpeg failed: {ws}/secret path")
    monkeypatch.setattr(rr, "_run", boom)
    e = c.get(f"/api/jobs/{jid}/clips/0/edit").json()["edit"]
    assert c.post(f"/api/jobs/{jid}/clips/0/edit", json=e).status_code == 202
    assert video.read_bytes() == data
    assert not he.edit_path(ws / jid, 0).exists()
    assert not list((ws / jid / "renders").glob(".edit_*"))     # cleaned up
    assert c.get(f"/api/jobs/{jid}").json()["clips"][0]["edit_state"] == "failed"


def test_reset_without_an_edit_is_a_fixed_400(job):
    ws, jid, c = job
    r = c.post(f"/api/jobs/{jid}/clips/0/edit/reset")
    assert r.status_code == 400 and r.json()["detail"] == he.NOTHING_TO_RESET


def test_unknown_or_unsafe_ids(job):
    ws, jid, c = job
    assert c.get(f"/api/jobs/{jid}/clips/99/edit").status_code == 404
    assert c.get("/api/jobs/%2e%2e/clips/0/edit").status_code == 404
    assert c.get("/api/jobs/%2e%2e/source").status_code == 404
    assert c.get("/api/jobs/%2e%2e/waveform?start=0&end=1").status_code == 404


def test_edit_before_render_is_409(tmp_path):
    from clipforge.common.manifest import Manifest, Stage
    ws = tmp_path / "ws"
    Manifest(job_id="job-x", stage=Stage.INGESTED).save(ws / "job-x")
    c = TestClient(create_app(ws, config=MOCK_CFG, sync_pipeline=True))
    assert c.get("/api/jobs/job-x/clips/0/edit").status_code == 409


def test_source_supports_range_requests(job):
    ws, jid, c = job
    r = c.get(f"/api/jobs/{jid}/source", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100


def test_waveform(job):
    ws, jid, c = job
    w = c.get(f"/api/jobs/{jid}/waveform", params={"start": 2, "end": 6}).json()
    assert w["rate"] == he.WAVE_RATE and w["start"] == 2
    assert abs(len(w["peaks"]) - 4 * he.WAVE_RATE) <= 2
    assert all(0 <= p <= 1 and math.isfinite(p) for p in w["peaks"])
    for q in ({"start": 5, "end": 4}, {"start": -1, "end": 2},
              {"start": 0, "end": 10_000}, {"start": "nan", "end": 2}):
        r = c.get(f"/api/jobs/{jid}/waveform", params=q)
        assert r.status_code in (400, 422)


def test_job_list_flags_rendering_edits(job, monkeypatch):
    """`editing` keeps the page polling while an edit renders."""
    ws, jid, c = job
    assert c.get("/api/jobs").json()[0]["editing"] is False
