"""F65: style library: reference analysis, weighted profiles, the video-type
question on upload, and style guidance in the pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from clipforge import styles as sl
from clipforge.pipeline import PipelineConfig
from clipforge.reframe.detect import get_detector
from clipforge.server.app import create_app
from clipforge.transcribe.backends import get_transcriber

FIX = Path(__file__).parent / "fixtures" / "speech_30s.mp4"
MOCK_CFG = PipelineConfig(asr_engine="mock", highlight_engine="mock",
                          detector="haar")


def _ref(views=None, **feats):
    base = {"duration_sec": 30, "cuts_per_min": 10, "first_speech_sec": 0.5,
            "words_per_sec": 3.0, "speech_ratio": 70, "loudness_lufs": -14,
            "face_y": 0.5, "aspect": "vertical"}
    base.update(feats)
    return {"views": views, "features": base}


def _store(ws, cat, refs):
    d = sl.styles_root(ws) / cat / "refs"
    d.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(refs):
        (d / f"{i:012x}.json").write_text(json.dumps(r), encoding="utf-8")


# ---------------------------------------------------------------- library
def test_categories_built_in_and_hand_added(tmp_path):
    assert not sl.library_started(tmp_path)
    ids = [c["id"] for c in sl.categories(tmp_path)]
    assert ids[:2] == ["irl", "gaming"] and "podcast" in ids
    for name in ("asmr", "Bad Name", ".hidden", "x" * 40):
        (sl.styles_root(tmp_path) / name).mkdir(parents=True)
    ids = [c["id"] for c in sl.categories(tmp_path)]
    assert "asmr" in ids
    assert not {"Bad Name", ".hidden", "x" * 40} & set(ids)
    assert sl.library_started(tmp_path)


def test_every_built_in_recipe_exists():
    from clipforge.recipes import load_recipe
    for _label, recipe in sl.BUILT_IN.values():
        if recipe:
            assert load_recipe(recipe).name == recipe


def test_views_pull_the_profile_toward_top_performers():
    refs = [_ref(views=5_000_000, duration_sec=20),
            _ref(views=100, duration_sec=50), _ref(views=50, duration_sec=55)]
    p = sl.build_profile("gaming", refs)
    assert p["features"]["duration_sec"]["median"] == 20     # unweighted: 50
    assert p["weighted_by_views"] and p["refs"] == 3
    flat = sl.build_profile("gaming", [_ref(duration_sec=x) for x in (20, 50, 55)])
    assert flat["features"]["duration_sec"]["median"] == 50
    assert not flat["weighted_by_views"]


def test_profile_skips_missing_and_junk_features():
    refs = [_ref(first_speech_sec=None, face_y="top"),
            _ref(first_speech_sec=True, face_y=float("nan"))]
    p = sl.build_profile("irl", refs)
    assert "first_speech_sec" not in p["features"]
    assert "face_y" not in p["features"]


def test_list_refs_skips_unreadable_files(tmp_path, capsys):
    _store(tmp_path, "irl", [_ref()])
    d = sl.styles_root(tmp_path) / "irl" / "refs"
    (d / "bad.json").write_text("{nope", encoding="utf-8")
    (d / "list.json").write_text("[1, 2]", encoding="utf-8")
    (d / "nofeat.json").write_text('{"features": 3}', encoding="utf-8")
    assert len(sl.list_refs(tmp_path, "irl")) == 1
    assert "bad.json" in capsys.readouterr().out


@pytest.mark.parametrize("junk", [
    "{nope", "[]", '{"features": 1, "refs": 2}', '{"features": {}, "refs": true}',
    '{"features": {}, "refs": "3"}',
])
def test_damaged_profile_reads_as_none(tmp_path, junk):
    d = sl.styles_root(tmp_path) / "irl"
    d.mkdir(parents=True)
    (d / "profile.json").write_text(junk, encoding="utf-8")
    assert sl.load_profile(tmp_path, "irl") is None


def test_profile_drops_junk_feature_entries(tmp_path):
    d = sl.styles_root(tmp_path) / "irl"
    d.mkdir(parents=True)
    (d / "profile.json").write_text(json.dumps({"refs": 2, "features": {
        "duration_sec": {"median": 20, "low": 15, "high": 30},
        "cuts_per_min": {"median": "fast", "low": 1, "high": 2},
        "words_per_sec": {"median": True, "low": 1, "high": 2},
        "unknown": {"median": 1, "low": 1, "high": 1}}}), encoding="utf-8")
    p = sl.load_profile(tmp_path, "irl")
    assert list(p["features"]) == ["duration_sec"]
    assert sl.load_profile(tmp_path, "../irl") is None


def test_style_text_reads_like_guidance():
    fast = sl.build_profile("gaming", [_ref(words_per_sec=3.4, face_y=0.2,
                                            cuts_per_min=14)])
    t = sl.style_text(fast, "Gaming")
    assert "1 well-performing short." in t
    assert "fast talking" in t and "cuts per minute" in t
    assert "facecam over the main view" in t
    slow = sl.build_profile("talk", [_ref(words_per_sec=1.8, cuts_per_min=0.2,
                                          speech_ratio=40)])
    t = sl.style_text(slow, "Talk")
    assert "relaxed pace" in t and "one continuous shot" in t
    assert "reactions" in t
    assert sl.style_text(sl.build_profile("x", []), "X") == ""


def test_delete_ref_checks_ids(tmp_path):
    _store(tmp_path, "irl", [_ref(), _ref()])
    sl.rebuild_profile(tmp_path, "irl")
    for bad in ("../../x", "000000000000/..", "zz", ""):
        assert sl.delete_ref(tmp_path, "irl", bad) is False
    assert sl.delete_ref(tmp_path, "../irl", "000000000000") is False
    assert sl.delete_ref(tmp_path, "irl", "000000000000") is True
    assert sl.load_profile(tmp_path, "irl")["refs"] == 1


def test_written_files_are_utf8_lf(tmp_path, monkeypatch):
    seen = []
    real = Path.write_text

    def spy(self, data, **kw):
        seen.append(kw)
        return real(self, data, **kw)
    monkeypatch.setattr(Path, "write_text", spy)
    _store(tmp_path, "irl", [])
    sl.rebuild_profile(tmp_path, "irl")
    sl.write_job_style(tmp_path / "job", "irl")
    assert seen and all(k.get("encoding") == "utf-8" and k.get("newline") == "\n"
                        for k in seen[-3:])


# ---------------------------------------------------------------- analysis
def _tools():
    return dict(transcriber=get_transcriber("mock"), detector=get_detector("haar"))


def test_analyze_and_add_reference_keeps_numbers_not_video(tmp_path):
    rec = sl.add_reference(tmp_path, "gaming", FIX, views="12000", likes=True,
                           title="{\\b1}best clip", **_tools())
    f = rec["features"]
    assert f["duration_sec"] == pytest.approx(30, abs=0.5)
    assert f["aspect"] == "horizontal" and f["words_per_sec"] > 0
    assert f["first_speech_sec"] is not None and f["loudness_lufs"] < 0
    assert rec["views"] is None            # a string is not a count
    assert rec["likes"] is None and rec["title"] == "b1best clip"
    files = [p for p in sl.styles_root(tmp_path).rglob("*") if p.is_file()]
    assert all(p.suffix in (".json", ".md") for p in files)
    assert FIX.exists()                     # the caller's file is untouched
    assert sl.load_profile(tmp_path, "gaming")["refs"] == 1


def test_unreadable_reference_is_a_fixed_error(tmp_path):
    junk = tmp_path / "x.mp4"
    junk.write_bytes(b"not a video")
    with pytest.raises(sl.StyleError) as ei:
        sl.add_reference(tmp_path / "ws", "irl", junk, **_tools())
    assert str(ei.value) == sl.BAD_REFERENCE
    assert not list((tmp_path / "ws").rglob(".work_*"))
    with pytest.raises(sl.StyleError):
        sl.add_reference(tmp_path / "ws", "../x", FIX, **_tools())


# ---------------------------------------------------------------- pipeline
def test_style_hint_reaches_the_highlight_model():
    from tests.test_highlight import GOOD, FakeClient, _chunk
    from clipforge.highlight.backends import AnthropicHighlighter
    c = FakeClient([GOOD])
    hl = AnthropicHighlighter(client=c)
    hl.analyze_chunk(_chunk(), 100.0)
    plain = c.calls[0]["messages"][0]["content"]
    hl.style_hint = "Style references: Gaming, 3 well-performing shorts."
    hl.analyze_chunk(_chunk(), 100.0)
    styled = c.calls[1]["messages"][0]["content"]
    assert "Style references: Gaming" in styled and "Style" not in plain
    assert styled.replace(hl.style_hint + "\n\n", "") == plain


def test_job_style_picks_the_recipe_and_records_what_it_used(tmp_path):
    ws = tmp_path
    _store(ws, "gaming", [_ref(views=1000)])
    sl.rebuild_profile(ws, "gaming")
    job = ws / "job-1"
    sl.write_job_style(job, "gaming")
    st = sl.job_style(ws, job)
    assert st.recipe == "gaming" and st.refs == 1 and "Gaming" in st.text
    rec = json.loads((job / sl.JOB_FILE).read_text(encoding="utf-8"))
    assert rec["refs_used"] == 1 and rec["guidance"] == st.text
    (job / sl.JOB_FILE).write_text('{"category": "../etc"}', encoding="utf-8")
    assert sl.job_style(ws, job) is None


def _upload(c, category=None):
    data = {"category": category} if category is not None else {}
    with open(FIX, "rb") as f:
        return c.post("/api/jobs", files={"file": ("a.mp4", f, "video/mp4")},
                      data=data)


@pytest.fixture
def client(tmp_path):
    ws = tmp_path / "ws"
    return ws, TestClient(create_app(ws, config=MOCK_CFG, sync_pipeline=True))


def test_upload_with_a_type_uses_its_recipe(client, monkeypatch):
    monkeypatch.delenv("CLIPFORGE_RECIPE", raising=False)
    ws, c = client
    jid = _upload(c, "podcast").json()["job_id"]
    assert json.loads((ws / jid / "recipe.json").read_text(encoding="utf-8"))["name"] == "talk"
    assert json.loads((ws / jid / "style.json").read_text(encoding="utf-8"))["category"] == "podcast"


def test_env_recipe_beats_the_type(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFORGE_RECIPE", "cinematic")
    ws = tmp_path / "ws"
    c = TestClient(create_app(ws, config=PipelineConfig(
        asr_engine="mock", highlight_engine="mock", detector="haar"),
        sync_pipeline=True))
    jid = _upload(c, "gaming").json()["job_id"]
    assert json.loads((ws / jid / "recipe.json").read_text(encoding="utf-8"))["name"] == "cinematic"


def test_upload_without_a_type_is_unchanged(client, monkeypatch):
    monkeypatch.delenv("CLIPFORGE_RECIPE", raising=False)
    ws, c = client
    jid = _upload(c).json()["job_id"]
    assert not (ws / jid / "style.json").exists()
    jid2 = _upload(c, "  ").json()["job_id"]
    assert not (ws / jid2 / "style.json").exists()


def test_unknown_type_is_refused_before_anything_is_stored(client):
    ws, c = client
    r = _upload(c, "../../x")
    assert r.status_code == 400 and r.json()["detail"] == sl.BAD_CATEGORY
    assert not [p for p in ws.iterdir() if (p / "manifest.json").exists()] \
        if ws.exists() else True


def test_style_routes(client):
    ws, c = client
    assert c.get("/api/styles").json()["started"] is False
    assert c.post("/api/styles/start").json() == {"ok": True}
    assert c.get("/api/styles").json()["started"] is True
    assert c.get("/api/styles/nope").status_code == 404
    with open(FIX, "rb") as f:
        r = c.post("/api/styles/irl/refs", files={"file": ("r.mp4", f, "video/mp4")},
                   data={"views": "1,200,000", "title": "a"})
    assert r.status_code == 202
    g = c.get("/api/styles/irl").json()
    assert g["refs"] == 1 and g["failed"] == 0 and g["analyzing"] == 0
    assert g["references"][0]["views"] == 1_200_000 and g["text"]
    assert not list((ws / ".uploads").rglob("*.mp4"))
    ref_id = g["references"][0]["id"]
    assert c.delete(f"/api/styles/irl/refs/{ref_id}").status_code == 200
    assert c.delete(f"/api/styles/irl/refs/{ref_id}").status_code == 404


@pytest.mark.parametrize("views", ["lots", "-5", "1.5", "9" * 20])
def test_bad_view_counts_are_refused(client, views):
    ws, c = client
    with open(FIX, "rb") as f:
        r = c.post("/api/styles/irl/refs", files={"file": ("r.mp4", f, "video/mp4")},
                   data={"views": views})
    assert r.status_code == 400 and "/" not in r.json()["detail"]


def test_failed_reference_is_counted_and_not_kept(client):
    ws, c = client
    r = c.post("/api/styles/irl/refs",
               files={"file": ("r.mp4", b"not a video", "video/mp4")})
    assert r.status_code == 202
    g = c.get("/api/styles/irl").json()
    assert g["failed"] == 1 and g["refs"] == 0
    assert not list((ws / ".uploads").rglob("*.mp4"))
    r = c.post("/api/styles/irl/refs", files={"file": ("r.txt", b"x", "text/plain")})
    assert r.status_code == 400
