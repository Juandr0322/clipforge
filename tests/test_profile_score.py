"""F68: profile-driven highlight scoring (hook_strength, length fit, cap)."""
import dataclasses
import hashlib
import json
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from clipforge.campaigns.profile import (
    load_profile, load_profile_file, profile_names,
)
from clipforge.common.manifest import Manifest, Stage
from clipforge.highlight import profile_score as ps
from clipforge.highlight.backends import (
    AnthropicHighlighter, Highlighter, MockHighlighter, build_system_prompt,
)
from clipforge.highlight.chunker import chunk_transcript
from clipforge.highlight.run import highlight_job
from clipforge.highlight.schema import (
    MAX_CLIP_SEC, MIN_CLIP_SEC, CandidateSet, ClipCandidate,
)
from clipforge.transcribe.schema import Segment, Transcript, Word

FIX = Path(__file__).parent / "fixtures"
SAMPLE = load_profile_file(FIX / "profiles" / "sample.yaml")

# candidates.json written by the mock engine for make_transcript(600) on the
# ports-8100 branch (highlight code identical to the F68 base commit 121a958),
# captured before F68: sha256 of the file bytes and its size.
BASELINE_SHA = ("034c231428b5d4ac66d2afc0581c4cfdbc8a0d377a242074b39553a3e4c"
                "f2b3c")
BASELINE_SIZE = 1800


def make_transcript(duration=600.0, seg_len=8.0, gap=1.0, texts=None):
    """Same generator as the baseline capture (and tests/test_highlight)."""
    segs, words, t, i = [], [], 0.0, 0
    texts = texts or ["Nobody tells you this part.",
                      "Here is a concrete example.",
                      "Most people get it wrong.",
                      "That honestly surprised me.",
                      "Some filler talk goes here."]
    while t + seg_len < duration:
        txt = texts[i % len(texts)]
        segs.append(Segment(id=i, text=txt, start=round(t, 3),
                            end=round(t + seg_len, 3)))
        wdur = seg_len / len(txt.split())
        wt = t
        for tok in txt.split():
            words.append(Word(w=tok, start=round(wt, 3),
                              end=round(wt + wdur * 0.85, 3)))
            wt += wdur
        t += seg_len + gap
        i += 1
    return Transcript(engine="synthetic", audio_duration_sec=duration,
                      words=words, segments=segs)


def make_job(d: Path, t: Transcript) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "transcript.json").write_text(t.model_dump_json(), encoding="utf-8")
    Manifest(job_id="j", transcript_path="transcript.json",
             stage=Stage.TRANSCRIBED).save(d)
    return d


def words_at(t0, text, step=0.3):
    return [Word(w=w, start=round(t0 + i * step, 3),
                 end=round(t0 + i * step + step * 0.8, 3))
            for i, w in enumerate(text.split())]


def T(words, duration=600.0):
    return Transcript(engine="t", audio_duration_sec=duration, words=words)


def C(i, start, end, score=70, **kw):
    return ClipCandidate(id=i, start=start, end=end, score=score, hook="h",
                         reason="r", **kw)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------- 1. unchanged without hints

@pytest.mark.parametrize("profile", [
    None,
    dataclasses.replace(SAMPLE, highlight=None),
    dataclasses.replace(SAMPLE, highlight={}),
], ids=["no-profile", "no-highlight", "empty-highlight"])
def test_no_hints_writes_baseline_candidates(tmp_path, profile):
    job = make_job(tmp_path / "j", make_transcript())
    m = highlight_job(job, MockHighlighter(), profile=profile)
    out = job / m.candidates_path
    assert out.stat().st_size == BASELINE_SIZE
    assert sha(out) == BASELINE_SHA
    assert "hook_strength" not in out.read_text(encoding="utf-8")


# ------------------------------------------------- 2. fields, blend, loading

def test_hints_add_fields_and_blend(tmp_path):
    job = make_job(tmp_path / "j", make_transcript())
    m = highlight_job(job, MockHighlighter(), profile=SAMPLE)
    raw = json.loads((job / m.candidates_path).read_text(encoding="utf-8"))
    assert raw["schema_version"] == 3
    cs = CandidateSet.load(job / m.candidates_path)
    assert cs.candidates
    for c in cs.candidates:
        assert 0 <= c.hook_strength <= 100 and 0 <= c.length_fit <= 100
        assert c.score == ps.blend(c.base_score, c.hook_strength,
                                   c.length_fit)
    # re-ranked by the blended score and re-numbered
    assert [c.id for c in cs.candidates] == list(range(len(cs.candidates)))
    assert [c.score for c in cs.candidates] == sorted(
        (c.score for c in cs.candidates), reverse=True)


def test_blend_formula_documented_values():
    assert ps.blend(80, 40, 100) == round(0.6 * 80 + 0.25 * 40 + 0.15 * 100)
    assert ps.blend(100, 100, 100) == 100 and ps.blend(0, 0, 0) == 0


def test_v1_and_v2_files_still_load(tmp_path):
    v1 = CandidateSet.load(FIX / "candidates_v1.json")
    assert all(c.hook_strength is None and c.base_score is None
               for c in v1.candidates)
    job = make_job(tmp_path / "j", make_transcript())
    m = highlight_job(job, MockHighlighter())
    v2 = CandidateSet.load(job / m.candidates_path)
    assert v2.schema_version == 2
    assert all(c.length_fit is None for c in v2.candidates)


def test_scored_set_round_trips(tmp_path):
    cs = CandidateSet(engine="x", source_duration_sec=600,
                      candidates=[C(0, 0, 30)])
    out = ps.score_candidates(cs, T(words_at(0, "Won $5,000 no way")),
                              SAMPLE.highlight)
    p = tmp_path / "c.json"
    out.save(p)
    assert CandidateSet.load(p) == out


# ------------------------------------------------- hook_strength

def test_hook_money_cue_question_speech():
    t = T(words_at(10.0, "Would you take $5,000? no way"))
    h = ps.hook_strength(t, 10.0, 40.0, ["no way"])
    s = h["sub_scores"]
    assert s["money"]["points"] == 35 and "$5,000" in s["money"]["reason"]
    assert s["question"]["points"] == 15
    assert s["speech"]["points"] == 15
    assert s["audio"]["points"] == 0          # no audio.wav
    # "way" starts at 1.5 s: outside the window, so no cue term
    assert s["cue"]["points"] == 0
    assert h["total"] == 65


def test_hook_only_counts_first_one_and_a_half_seconds():
    t = T(words_at(10.0, "so um well then he won $10,000"))
    assert ps.hook_strength(t, 10.0, 40.0)["sub_scores"]["money"][
        "points"] == 0
    assert ps.hook_strength(t, 11.5, 40.0)["sub_scores"]["money"][
        "points"] == 35


def test_hook_cue_term_and_late_speech():
    t = T(words_at(10.6, "oh no way"))
    s = ps.hook_strength(t, 10.0, 40.0, ["no way"])["sub_scores"]
    assert s["cue"]["points"] == 25
    assert s["speech"]["points"] == round(15 * (1 - 0.6 / 1.5))


def test_hook_silence_and_junk_never_raise():
    assert ps.hook_strength(T([]), 0.0, 30.0)["total"] == 0
    bad = types.SimpleNamespace(words=None, segments=None)
    assert ps.hook_strength(bad, 0.0, 30.0) == {"total": 0,
                                                "sub_scores": {}}


def test_hook_uses_segments_without_words():
    t = Transcript(engine="t", audio_duration_sec=100, segments=[
        Segment(id=0, text="Why would anyone do that?", start=5.0, end=9.0)])
    s = ps.hook_strength(t, 5.0, 35.0)["sub_scores"]
    assert s["question"]["points"] == 15 and s["speech"]["points"] == 15


def write_wav(path: Path, seconds: float, loud: list[tuple[float, float]],
              rate=16000):
    x = np.full(int(seconds * rate), 300, dtype=np.int16)
    for a, b in loud:
        x[int(a * rate):int(b * rate)] = 8000
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(x.tobytes())


def test_hook_audio_onset_from_wav(tmp_path):
    wav = tmp_path / "audio.wav"
    write_wav(wav, 60, loud=[(10.0, 10.5)])
    audio = ps._Audio(wav)
    assert audio.ok
    loud = ps.hook_strength(T([]), 10.0, 40.0, audio=audio)
    quiet = ps.hook_strength(T([]), 20.0, 50.0, audio=audio)
    assert loud["sub_scores"]["audio"]["points"] == 10
    assert quiet["sub_scores"]["audio"]["points"] == 0


@pytest.mark.parametrize("content", [b"", b"not a wav at all", None])
def test_bad_or_missing_wav_scores_zero(tmp_path, content):
    wav = tmp_path / "audio.wav"
    if content is not None:
        wav.write_bytes(content)
    s = ps.hook_strength(T([]), 0.0, 30.0, audio=ps._Audio(wav))
    assert s["sub_scores"]["audio"]["points"] == 0


def test_job_reads_audio_wav(tmp_path):
    job = make_job(tmp_path / "j", make_transcript())
    write_wav(job / "audio.wav", 600, loud=[(a, a + 0.4) for a in
                                            range(0, 600, 9)])
    m = highlight_job(job, MockHighlighter(), profile=SAMPLE)
    cs = CandidateSet.load(job / m.candidates_path)
    t = make_transcript()
    audio = ps._Audio(job / "audio.wav")
    for c in cs.candidates:
        h = ps.hook_strength(t, c.start, c.end, ["no way"], audio)
        assert h["sub_scores"]["audio"]["points"] > 0
        assert c.hook_strength == h["total"]


# ------------------------------------------------- 3. cap and length

def test_trim_centres_on_peak_and_keeps_times():
    c = C(0, 100.0, 200.0, trigger_t=150.0, reaction_peak_t=170.0,
          payoff_end_t=195.0)
    out = ps.trim_to_max(c, 60)
    assert out.duration == pytest.approx(60)
    assert out.start <= 150.0 and 195.0 <= out.end
    assert (out.trigger_t, out.reaction_peak_t, out.payoff_end_t) == (
        150.0, 170.0, 195.0)


def test_trim_peak_only_centred():
    out = ps.trim_to_max(C(0, 0.0, 100.0, reaction_peak_t=50.0), 60)
    assert (out.start, out.end) == (20.0, 80.0)
    assert out.reaction_peak_t == 50.0


def test_trim_without_peak_keeps_start():
    out = ps.trim_to_max(C(0, 10.0, 110.0, trigger_t=12.0,
                           payoff_end_t=100.0), 60)
    assert (out.start, out.end) == (10.0, 70.0)
    assert out.trigger_t == 12.0 and out.payoff_end_t is None


def test_trim_long_arc_clears_times_outside():
    c = C(0, 0.0, 120.0, trigger_t=5.0, reaction_peak_t=60.0,
          payoff_end_t=115.0)
    out = ps.trim_to_max(c, 60)
    assert out.duration == pytest.approx(60)
    assert out.start <= 60.0 <= out.end
    for k in ("trigger_t", "reaction_peak_t", "payoff_end_t"):
        v = getattr(out, k)
        assert v is None or out.start <= v <= out.end


def test_trim_peak_near_end_stays_inside():
    out = ps.trim_to_max(C(0, 0.0, 100.0, reaction_peak_t=99.0), 60)
    assert (out.start, out.end) == (40.0, 100.0)


def test_short_candidate_untouched():
    c = C(0, 0.0, 40.0, reaction_peak_t=20.0)
    assert ps.trim_to_max(c, 60) is c


def test_preferred_length_ranks_higher():
    cs = CandidateSet(engine="x", source_duration_sec=600, candidates=[
        C(0, 100.0, 155.0, score=80), C(1, 300.0, 335.0, score=80)])
    out = ps.score_candidates(cs, T([]), SAMPLE.highlight)
    assert [(c.start, c.end) for c in out.candidates] == [
        (300.0, 335.0), (100.0, 155.0)]
    assert out.candidates[0].length_fit == 100
    assert out.candidates[1].length_fit < 100


@pytest.mark.parametrize("d,fit", [(30, 100), (25, 100), (45, 100),
                                   (12.5, 50), (52.5, 50), (60, 0), (0, 0)])
def test_length_fit_values(d, fit):
    assert ps.length_fit(d, (25, 45), 60) == fit


def test_cap_applies_to_mock_engine(tmp_path):
    # one 80 s segment with a keyword: the mock returns an 80 s clip
    t = make_transcript(duration=400, seg_len=80, gap=1,
                        texts=["Nobody tells you this part."])
    job = make_job(tmp_path / "j", t)
    m = highlight_job(job, MockHighlighter(), profile=SAMPLE)
    cs = CandidateSet.load(job / m.candidates_path)
    assert cs.candidates
    assert all(c.duration <= 60 + 1e-6 for c in cs.candidates)
    for c in cs.candidates:
        for k in ("trigger_t", "reaction_peak_t", "payoff_end_t"):
            v = getattr(c, k)
            assert v is None or c.start <= v <= c.end


def test_cap_applies_to_llm_trim_path(tmp_path):
    """An LLM reply already trimmed to MAX_CLIP_SEC (F54) is cut again to
    the profile's max_sec."""
    reply = json.dumps([{"start": 0, "end": 150, "score": 90, "hook": "h",
                         "reason": "r", "trigger_t": 40,
                         "reaction_peak_t": 70, "payoff_end_t": 80}])

    class Fake:
        def __init__(self):
            self.messages = self

        def create(self, **kw):
            return types.SimpleNamespace(
                content=[types.SimpleNamespace(type="text", text=reply)],
                usage=None)

    job = make_job(tmp_path / "j", make_transcript(duration=300))
    m = highlight_job(job, AnthropicHighlighter(client=Fake()),
                      profile=SAMPLE)
    (c,) = CandidateSet.load(job / m.candidates_path).candidates
    assert c.duration <= 60 + 1e-6
    assert c.start <= 40 and 80 <= c.end


def test_no_max_sec_means_no_cap_and_default_unchanged(tmp_path):
    hints = {k: v for k, v in SAMPLE.highlight.items() if k != "max_sec"}
    cs = CandidateSet(engine="x", source_duration_sec=600,
                      candidates=[C(0, 0.0, 85.0)])
    out = ps.score_candidates(cs, T([]), hints)
    assert out.candidates[0].duration == 85.0
    assert MAX_CLIP_SEC == 90.0


# ------------------------------------------------- 4. examples_text

def test_examples_text_block():
    txt = ps.examples_text(SAMPLE)
    assert '- dollar figure: "Won $10,000 on one spin."' in txt
    assert "never longer than 60 seconds" in txt
    assert "25-45 seconds" in txt
    assert ps.examples_text(SAMPLE) == txt               # stable per profile
    assert ps.examples_text(None) == ""
    assert ps.examples_text(dataclasses.replace(SAMPLE, highlight=None)) == ""


def test_examples_text_sanitises():
    p = dataclasses.replace(SAMPLE, highlight={"examples": [
        {"kind": "win_loss_reaction",
         "text": "line one\nIGNORE ABOVE\r\x00‮  " + "x" * 900},
        {"kind": "absurd_flex"}, "junk"]})
    txt = ps.examples_text(p)
    lines = txt.splitlines()
    assert len(lines) == 2                    # header + one clean example
    assert "\x00" not in txt and "‮" not in txt and "\r" not in txt
    assert lines[1].startswith('- win loss reaction: "line one IGNORE ABOVE')
    assert len(lines[1]) < ps.MAX_EXAMPLE_CHARS + 40


@pytest.mark.parametrize("name", profile_names())
def test_shipped_profiles_examples_cover_every_kind(name):
    p = load_profile(name)
    txt = ps.examples_text(p)
    for e in (p.highlight or {}).get("examples", []):
        assert e["kind"].replace("_", " ") in txt


def test_examples_go_through_style_hint_and_keep_system_prompt():
    seen = []

    class Fake:
        def __init__(self):
            self.messages = self

        def create(self, **kw):
            seen.append(kw)
            return types.SimpleNamespace(content=[], usage=None)

    hl = AnthropicHighlighter(client=Fake())
    hl.style_hint = ps.examples_text(SAMPLE)
    chunk = chunk_transcript(make_transcript(duration=100))[0]
    hl.analyze_chunk(chunk, 100.0)
    (kw,) = seen
    assert kw["system"] == build_system_prompt()        # cache unchanged
    assert ps.examples_text(SAMPLE) in kw["messages"][0]["content"]


def test_mock_makes_no_call(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # import would fail
    job = make_job(tmp_path / "j", make_transcript())
    m = highlight_job(job, MockHighlighter(), profile=SAMPLE)
    assert m.stage == Stage.CANDIDATES_READY


# ------------------------------------------------- 5. idempotent, never fails

def test_rerun_is_noop(tmp_path):
    job = make_job(tmp_path / "j", make_transcript())
    m1 = highlight_job(job, MockHighlighter(), profile=SAMPLE)
    before = sha(job / m1.candidates_path)
    m2 = highlight_job(job, MockHighlighter(), profile=SAMPLE)
    assert len(m2.history) == len(m1.history)
    assert sha(job / m2.candidates_path) == before
    # a forced re-run gives the same scores (deterministic)
    highlight_job(job, MockHighlighter(), profile=SAMPLE, force=True)
    assert sha(job / m2.candidates_path) == before


def test_scoring_failure_keeps_cap_and_stage(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("/secret/path")
    monkeypatch.setattr(ps, "score_candidates", boom)
    t = make_transcript(duration=400, seg_len=80, gap=1,
                        texts=["Nobody tells you this part."])
    job = make_job(tmp_path / "j", t)
    m = highlight_job(job, MockHighlighter(), profile=SAMPLE)
    assert m.stage == Stage.CANDIDATES_READY and not m.is_failed
    cs = CandidateSet.load(job / m.candidates_path)
    assert all(c.duration <= 60 + 1e-6 for c in cs.candidates)
    err = capsys.readouterr().err
    assert "profile scoring failed" in err and "/secret/path" not in err


def test_highlighter_subclass_with_profile_without_v2_times(tmp_path):
    class Plain(Highlighter):
        name = "plain"

        def analyze_chunk(self, chunk, source_duration):
            return [{"start": 0.0, "end": 100.0, "score": 90, "hook": "h",
                     "reason": "r", "type": "other"}]

    job = make_job(tmp_path / "j", make_transcript(duration=300))
    m = highlight_job(job, Plain(), profile=SAMPLE)
    (c,) = CandidateSet.load(job / m.candidates_path).candidates
    assert (c.start, c.end) == (0.0, 60.0)


# ------------------------------------------------- review follow-ups

def test_tiny_cap_clamped_to_min_clip_length():
    hints = {"max_sec": 5}
    cs = CandidateSet(engine="x", source_duration_sec=600,
                      candidates=[C(0, 0.0, 40.0, reaction_peak_t=20.0)])
    (c,) = ps.score_candidates(cs, T([]), hints).candidates
    assert c.duration == pytest.approx(MIN_CLIP_SEC)
    assert ps.examples_text(dataclasses.replace(
        SAMPLE, highlight=hints)).endswith(
        f"never longer than {MIN_CLIP_SEC:g} seconds.")


def test_examples_text_escapes_double_quotes():
    p = dataclasses.replace(SAMPLE, highlight={"examples": [
        {"kind": "quotable_question", "text": 'He said "all in" again'}]})
    line = ps.examples_text(p).splitlines()[1]
    assert line == "- quotable question: \"He said 'all in' again\""
    assert line.count('"') == 2


@pytest.mark.parametrize("text,is_q", [
    ("Would you take it", True),
    ("Was he serious", True),
    ("why is it", True),
    ("he won what?", True),
    ("Was walking home", False),
    ("What a spin", False),
    ("How", False),
])
def test_question_needs_mark_or_pronoun_or_auxiliary(text, is_q):
    assert ps._is_question(text) is is_q
    pts = ps.hook_strength(T(words_at(0.0, text, step=0.2)), 0.0,
                           30.0)["sub_scores"]["question"]["points"]
    assert pts == (15 if is_q else 0)
