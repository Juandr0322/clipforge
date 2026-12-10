"""
Profile-driven highlight scoring (F68).

A campaign profile's `highlight` section (clipforge/campaigns/profile.py)
holds hints: few-shot `examples`, hook `cue_terms`, a preferred length
`prefer_sec` [low, high] and a hard cap `max_sec`. Without hints nothing
here runs and candidates.json is exactly what it was before F68.

With hints, after the engine has found its candidates:

1. Cap. Only when the profile sets max_sec: a longer candidate is cut to
   max_sec (never below MIN_CLIP_SEC), centred on reaction_peak_t (or
   kept from its start when there is no peak). When trigger_t..payoff_end_t fits in max_sec the window
   keeps all three; otherwise any of them left outside is cleared (never
   invented), as in the F54 trim.

2. hook_strength, 0-100, from the first HOOK_WINDOW_SEC (1.5 s) of the clip:
     money   35  a money figure is spoken (common.textmatch.find_money)
     cue     25  a profile cue term is spoken (common.textmatch.contains_term)
     question 15 the opening is a question: a "?", or a question word
                 followed by a pronoun or auxiliary ("would you", "is it")
     speech  15  first word at the clip start; linear to 0 at 1.5 s
     audio   10  loudness jump: peak RMS of the window over the clip's
                 median RMS, 1x -> 0, 2x or more -> 10. Read from the job's
                 16 kHz mono audio.wav; 0 when it is missing or unreadable.
   Text is the transcript words whose midpoint falls in the window (whole
   overlapping segments when the transcript has no words). Deterministic;
   a signal that cannot be measured scores 0, never an error.

3. length_fit, 0-100: 100 inside prefer_sec (default 25-45 s); below low it
   falls linearly to 0 at 0 s; above high it falls linearly to 0 at max_sec
   (2 x high when no max_sec is set).

4. score = round(0.60 * base_score + 0.25 * hook_strength
                 + 0.15 * length_fit), where base_score is the engine's own
   score. Candidates are re-ranked by the new score (ties: earlier start)
   and re-numbered from 0. No candidate is dropped here: the min_score
   filter already ran on the engine's score.

examples_text(profile) turns the examples (and the length preference) into
one guidance block for the highlighter's existing style_hint, which goes in
the user message, so the cached system prompt stays the same per profile.
"""
from __future__ import annotations

import bisect
import math
import re
import sys
import unicodedata
import wave
from pathlib import Path

from clipforge.common.textmatch import contains_term, find_money
from clipforge.highlight.schema import (
    MIN_CLIP_SEC, CandidateSet, ClipCandidate,
)
from clipforge.transcribe.schema import Transcript

HOOK_WINDOW_SEC = 1.5
HOOK_POINTS = {"money": 35, "cue": 25, "question": 15, "speech": 15,
               "audio": 10}
BLEND = {"base": 0.60, "hook": 0.25, "length": 0.15}
DEFAULT_PREFER_SEC = (25.0, 45.0)
AUDIO_FULL_RATIO = 2.0         # window peak / clip median that scores full
MAX_EXAMPLES = 20
MAX_EXAMPLE_CHARS = 300
QUESTION_WORDS = frozenset(
    "who what when where why how would will can could should do does did "
    "is are was were which".split())
QUESTION_FOLLOWERS = frozenset(
    "i you he she it we they this that there anyone someone anybody "
    "somebody everyone people is are was were do does did can could will "
    "would should have has had am be".split())
_TIMES = ("trigger_t", "reaction_peak_t", "payoff_end_t")


# ------------------------------------------------------------------ hints

def hints_of(profile) -> dict | None:
    """The profile's highlight hints, or None when there are none (no
    profile, no highlight section, or an empty one)."""
    hints = getattr(profile, "highlight", None)
    return hints if isinstance(hints, dict) and hints else None


def _prefer(hints: dict) -> tuple[float, float]:
    p = hints.get("prefer_sec")
    if isinstance(p, (list, tuple)) and len(p) == 2:
        return float(p[0]), float(p[1])
    return DEFAULT_PREFER_SEC


def _max_sec(hints: dict) -> float | None:
    m = hints.get("max_sec")
    if isinstance(m, bool) or not isinstance(m, (int, float)):
        return None
    m = float(m)
    if not math.isfinite(m) or m <= 0:
        return None
    # never cut below a usable clip length (a 5 s cap gave 5 s clips)
    return max(m, MIN_CLIP_SEC)


def _clean(text, limit: int) -> str:
    """One line of printable text: control, format and line-break
    characters become spaces, whitespace is collapsed, length is capped."""
    if not isinstance(text, str):
        return ""
    s = "".join(" " if unicodedata.category(ch)[0] in "CZ" else ch
                for ch in text[:limit * 4])
    # double quotes would end the quoted example in the prompt block
    s = " ".join(s.replace('"', "'").split())
    return s[:limit].rstrip()


def examples_text(profile) -> str:
    """Guidance block for the highlighter's style_hint ('' without hints).
    Same profile in, same text out (profile order is kept)."""
    hints = hints_of(profile)
    if hints is None:
        return ""
    lines = []
    examples = hints.get("examples")
    if isinstance(examples, list):
        for e in examples[:MAX_EXAMPLES]:
            if not isinstance(e, dict):
                continue
            kind = _clean(str(e.get("kind", "")).replace("_", " "), 40)
            text = _clean(e.get("text"), MAX_EXAMPLE_CHARS)
            if kind and text:
                lines.append(f'- {kind}: "{text}"')
    out = []
    if lines:
        out.append("Campaign examples of moments that perform well. Find "
                   "moments of the same kinds; never copy their words:")
        out.extend(lines)
    lo, hi = _prefer(hints)
    cap = _max_sec(hints)
    if "prefer_sec" in hints or cap is not None:
        length = f"Prefer clips of {lo:g}-{hi:g} seconds"
        if cap is not None:
            length += f"; never longer than {cap:g} seconds"
        out.append(length + ".")
    return "\n".join(out)


# ------------------------------------------------------------------ length

def trim_to_max(c: ClipCandidate, max_sec: float) -> ClipCandidate:
    """`c` cut to at most max_sec around its reaction peak (see module doc).
    A candidate that already fits is returned unchanged."""
    if c.duration <= max_sec + 1e-9:
        return c
    t0, tp, te = c.trigger_t, c.reaction_peak_t, c.payoff_end_t
    if tp is not None and c.start <= tp <= c.end:
        lo, hi = c.start, c.end - max_sec
        if (t0 is not None and te is not None
                and c.start <= t0 <= tp <= te <= c.end
                and te - t0 <= max_sec):
            lo, hi = max(lo, te - max_sec), min(hi, t0)
        w_start = min(max(tp - max_sec / 2, lo), hi)
    else:
        w_start = c.start
    w_start = round(w_start, 3)
    w_end = round(min(w_start + max_sec, c.end), 3)
    upd: dict = {"start": w_start, "end": w_end}
    for k in _TIMES:
        t = getattr(c, k)
        if t is not None and not w_start <= t <= w_end:
            upd[k] = None
    return c.model_copy(update=upd)


def length_fit(duration: float, prefer: tuple[float, float],
               max_sec: float | None = None) -> int:
    lo, hi = prefer
    if lo <= duration <= hi:
        return 100
    if duration < lo:
        return int(round(100 * max(0.0, duration / lo)))
    top = max_sec if max_sec is not None and max_sec > hi else 2 * hi
    return int(round(100 * max(0.0, 1 - (duration - hi) / (top - hi))))


def blend(base: int, hook: int, fit: int) -> int:
    s = BLEND["base"] * base + BLEND["hook"] * hook + BLEND["length"] * fit
    return int(round(max(0.0, min(100.0, s))))


# ------------------------------------------------------------------ hook

def _sub(points: float, reason: str) -> dict:
    return {"points": int(round(points)), "reason": reason}


def _window(t: Transcript, starts: list[float], a: float,
            b: float) -> tuple[str, float | None]:
    """(text spoken in [a, b), offset of the first word from a or None)."""
    if t.words:
        i = bisect.bisect_left(starts, a - 30.0)  # words are time-ordered
        picked = []
        for w in t.words[i:]:
            if w.start >= b:
                break
            if a <= (w.start + w.end) / 2 < b:
                picked.append(w)
        if not picked:
            return "", None
        return (" ".join(w.w for w in picked),
                max(0.0, picked[0].start - a))
    segs = [s for s in t.segments if s.start < b and s.end > a]
    if not segs:
        return "", None
    return " ".join(s.text for s in segs), max(0.0, segs[0].start - a)


def _is_question(text: str) -> bool:
    if "?" in text:
        return True
    # a question word only counts when a pronoun or auxiliary follows:
    # "Was he there" is a question, "Was walking home" is not
    m = re.match(r"\W*(\w+)\W+(\w+)", text)
    return (bool(m) and m.group(1).casefold() in QUESTION_WORDS
            and m.group(2).casefold() in QUESTION_FOLLOWERS)


class _Audio:
    """RMS of 20 ms frames of a 16-bit mono WAV, read per clip with seeks.
    Any problem makes `ok` False; it never raises."""
    FRAME_SEC = 0.02

    def __init__(self, path: Path | None):
        self.ok = False
        if path is None or not path.is_file():
            return
        try:
            with wave.open(str(path), "rb") as f:
                if f.getsampwidth() == 2 and f.getnchannels() == 1:
                    self.rate, self.n = f.getframerate(), f.getnframes()
                    self.path, self.ok = path, self.rate > 0
        except (OSError, EOFError, wave.Error):
            self.ok = False

    def rms(self, a: float, b: float):
        import numpy as np
        i0 = max(0, int(a * self.rate))
        i1 = min(self.n, int(b * self.rate))
        if i1 <= i0:
            return None
        with wave.open(str(self.path), "rb") as f:
            f.setpos(i0)
            x = np.frombuffer(f.readframes(i1 - i0), dtype=np.int16)
        hop = max(1, int(self.rate * self.FRAME_SEC))
        n = len(x) // hop
        if n == 0:
            return None
        fr = x[: n * hop].astype(np.float64).reshape(n, hop)
        return np.sqrt((fr ** 2).mean(axis=1))


def _audio_sub(audio: _Audio | None, start: float, end: float) -> dict:
    import numpy as np
    if audio is None or not audio.ok:
        return _sub(0, "no audio to measure")
    try:
        r = audio.rms(start, end)
    except Exception:  # noqa: BLE001 - best effort, never fails the stage
        return _sub(0, "audio could not be measured")
    k = int(HOOK_WINDOW_SEC / _Audio.FRAME_SEC)
    if r is None or len(r) == 0:
        return _sub(0, "no audio to measure")
    peak, med = float(np.max(r[:k])), float(np.median(r))
    if peak <= 0:
        return _sub(0, "silent opening")
    ratio = peak / med if med > 0 else AUDIO_FULL_RATIO
    frac = min(1.0, max(0.0, (ratio - 1) / (AUDIO_FULL_RATIO - 1)))
    return _sub(HOOK_POINTS["audio"] * frac,
                f"opening peak {ratio:.1f}x the clip's median loudness")


def hook_strength(t: Transcript, start: float, end: float,
                  cue_terms=(), audio: _Audio | None = None,
                  _starts: list[float] | None = None) -> dict:
    """{"total": 0-100, "sub_scores": {name: {"points", "reason"}}} for the
    first HOOK_WINDOW_SEC of [start, end]. Never raises."""
    try:
        starts = _starts if _starts is not None else [w.start for w in t.words]
        b = min(end, start + HOOK_WINDOW_SEC)
        text, first = _window(t, starts, start, b)
        subs = {}
        money = find_money(text)
        subs["money"] = (_sub(HOOK_POINTS["money"],
                              f"says {money[0].display}") if money
                         else _sub(0, "no money figure"))
        cue = next((c for c in cue_terms if contains_term(text, c)), None)
        subs["cue"] = (_sub(HOOK_POINTS["cue"], "says a profile cue term")
                       if cue else _sub(0, "no cue term"))
        subs["question"] = (_sub(HOOK_POINTS["question"], "opens on a "
                                 "question") if text and _is_question(text)
                            else _sub(0, "no question"))
        if first is None:
            subs["speech"] = _sub(0, "no speech in the first 1.5 s")
        else:
            subs["speech"] = _sub(
                HOOK_POINTS["speech"] * max(0.0, 1 - first / HOOK_WINDOW_SEC),
                f"first word at {first:.1f} s")
        subs["audio"] = _audio_sub(audio, start, end)
        total = sum(s["points"] for s in subs.values())
        return {"total": int(max(0, min(100, total))), "sub_scores": subs}
    except Exception:  # noqa: BLE001 - a bad signal never fails the stage
        return {"total": 0, "sub_scores": {}}


# ------------------------------------------------------------------ stage

def cap_candidates(cset: CandidateSet, hints: dict) -> CandidateSet:
    """Only the max_sec cap (the fallback when scoring itself fails)."""
    cap = _max_sec(hints)
    if cap is None:
        return cset
    return cset.model_copy(update={
        "candidates": [trim_to_max(c, cap) for c in cset.candidates]})


def score_candidates(cset: CandidateSet, t: Transcript, hints: dict,
                     audio_path: Path | None = None) -> CandidateSet:
    """Apply the cap, hook_strength, length_fit and the blended score; see
    the module docstring. Returns a schema_version 3 set."""
    cap = _max_sec(hints)
    prefer = _prefer(hints)
    cues = [c for c in hints.get("cue_terms") or [] if isinstance(c, str)]
    audio = _Audio(audio_path)
    starts = [w.start for w in t.words]
    scored = []
    for c in cset.candidates:
        if cap is not None:
            c = trim_to_max(c, cap)
        base = c.base_score if c.base_score is not None else c.score
        hook = hook_strength(t, c.start, c.end, cues, audio, starts)["total"]
        fit = length_fit(c.duration, prefer, cap)
        scored.append(c.model_copy(update={
            "base_score": base, "hook_strength": hook, "length_fit": fit,
            "score": blend(base, hook, fit)}))
    scored.sort(key=lambda c: (-c.score, c.start))
    scored = [c.model_copy(update={"id": i}) for i, c in enumerate(scored)]
    return CandidateSet.model_validate({
        **cset.model_dump(), "schema_version": 3,
        "candidates": [c.model_dump() for c in scored]})


def apply_profile(cset: CandidateSet, t: Transcript, hints: dict,
                  audio_path: Path | None = None) -> CandidateSet:
    """score_candidates, falling back to the cap alone (with a warning on
    stderr) if scoring fails: profile scoring never fails the stage."""
    try:
        return score_candidates(cset, t, hints, audio_path)
    except Exception:  # noqa: BLE001
        print("[highlight] WARNING: profile scoring failed; kept the "
              "engine's scores", file=sys.stderr)
    try:
        return cap_candidates(cset, hints)
    except Exception:  # noqa: BLE001
        print("[highlight] WARNING: could not apply the profile's length "
              "cap", file=sys.stderr)
        return cset
