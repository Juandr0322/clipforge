"""
Highlighter backends for Module 3.

The LLM is the least trustworthy component in the pipeline: it can return
malformed JSON, hallucinated timestamps, or clips of absurd length. So the
rule here is: parse defensively, clamp/repair what's salvageable, drop what
isn't, and NEVER let a bad LLM response corrupt the candidate file.
"""
from __future__ import annotations

import abc
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import get_args

from clipforge.highlight.chunker import Chunk, chunk_transcript
from clipforge.highlight.schema import (
    HOOK_TYPES, MAX_CLIP_SEC, MIN_CLIP_SEC, CandidateSet, ClipCandidate,
    HookType, RejectedCandidate, dedup,
)
from clipforge.transcribe.schema import Transcript

# Debug file written to the job dir when a chunk's reply yields no clips.
RAW_REPLY_NAME = "highlight_raw_chunk_{index:03d}.txt"
RAW_REPLY_GLOB = "highlight_raw_chunk_*.txt"

# Token usage summed over every model call in one highlight run (F25).
USAGE_NAME = "highlight_usage.json"
# Field names of the SDK's Usage object (anthropic.types.Usage).
USAGE_FIELDS = ("input_tokens", "output_tokens",
                "cache_creation_input_tokens", "cache_read_input_tokens")

SYSTEM_PROMPT = """You are an expert short-form video editor. You find the \
moments in long-form video transcripts that would perform as standalone \
TikTok/Reels/Shorts clips.

What makes a great clip:
- HOOK: the first line grabs attention (contrarian take, bold claim, \
question, "nobody tells you...", specific number/result)
- SELF-CONTAINED: makes complete sense without the rest of the video
- ONE idea, fully paid off within the clip — no dangling references
- Emotional peak, strong opinion, surprising insight, concrete story, or \
practical how-to
- Ideal length {min_len:.0f}-{max_len:.0f} seconds

You will receive a transcript chunk where each line is:
[start_sec-end_sec] SPEAKER: text

Respond with ONLY a JSON array (no markdown fences, no commentary). Each \
element:
{{"start": <sec>, "end": <sec>, "score": <0-100>, "hook": "<the opening \
line, verbatim or lightly trimmed>", "reason": "<why this works, one \
sentence>", "type": "<opinion|story|insight|howto|funny|emotional|other>", \
"trigger_t": <sec the setup/trigger of the moment begins>, \
"reaction_peak_t": <sec of the peak reaction or punchline>, \
"payoff_end_t": <sec the payoff finishes>, \
"context_setup": "<ONE line: what a viewer must know first>", \
"hook_type": "<{hook_types}>", \
"stranger_check": {{"pass": <true|false>, "reason": "<one sentence>"}}}}

hook_type describes the OPENING hook (the first seconds), while type \
describes the clip as a whole; they are separate fields and may differ. \
hook_type "reaction" = a big live reaction (yelling, shock, celebration); \
"funny" = a fail, joke or chaotic moment.

trigger_t <= reaction_peak_t <= payoff_end_t, all inside [start, end].
Stranger check: imagine a viewer who has never seen this channel or the rest \
of the video. Can they follow and enjoy the clip? If it needs backstory, \
inside jokes or earlier context, set pass to false with the reason. Moments \
that need backstory must be rejected.

Rules:
- start/end MUST align to segment boundaries from the transcript
- Find SEVERAL moments per chunk: aim for roughly one per 3-5 minutes of \
the chunk (the message states the target for this chunk). One long arc is \
not one moment: pick the strongest part of it, and look for other moments \
elsewhere in the chunk. Return fewer, or [], only if nothing is genuinely \
strong. Do NOT invent weak candidates to fill space.
- LENGTH CAP: every moment must be at most {max_len:.0f} seconds \
(end - start <= {max_len:.0f}). If a story runs longer, return only its best \
{max_len:.0f} seconds: from the trigger through the peak, plus as much payoff \
as fits.
- score 80+ means you'd bet on it; 60-79 solid; below 60 don't include it
{examples}"""


def moment_target(chunk_sec: float) -> tuple[int, int]:
    """(low, high) number of moments to ask for in a chunk: one per 3-5 min."""
    minutes = max(chunk_sec, 0.0) / 60
    lo = max(1, round(minutes / 5))
    return lo, max(lo, round(minutes / 3))


def build_system_prompt(examples_text: str = "") -> str:
    ex = ""
    if examples_text.strip():
        ex = ("\nHere are examples of clips that performed well, for "
              "calibration:\n" + examples_text.strip())
    return SYSTEM_PROMPT.format(min_len=MIN_CLIP_SEC, max_len=MAX_CLIP_SEC,
                                hook_types="|".join(get_args(HookType)),
                                examples=ex)


def load_examples(examples_dir: Path | None) -> str:
    """Few-shot library: every .txt file in the dir is one example block."""
    if not examples_dir or not examples_dir.exists():
        return ""
    blocks = []
    for f in sorted(examples_dir.glob("*.txt")):
        text = f.read_text(encoding="utf-8").strip()
        blocks.append(f"--- example: {f.stem} ---\n{text}")
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# defensive parsing of LLM output
# ---------------------------------------------------------------------------

def _new_stats() -> dict:
    return {"parsed": 0, "kept": 0, "trimmed": 0,
            "dropped_length": 0, "dropped_junk": 0}


def _trim_window(start: float, end: float, item: dict) -> tuple[float, float]:
    """Max-length window inside [start, end] for a too-long candidate.

    Starts no earlier than trigger_t, keeps reaction_peak_t and as much of
    the payoff (up to payoff_end_t) as fits. Without usable trigger/peak/
    payoff times the window is the first MAX_CLIP_SEC of the candidate."""
    t0, tp, te = (_num(item.get(k)) for k in
                  ("trigger_t", "reaction_peak_t", "payoff_end_t"))

    def inside(t) -> bool:
        return t is not None and start <= t <= end

    if inside(t0) and inside(tp) and inside(te) and t0 <= tp <= te:
        if tp - t0 <= MAX_CLIP_SEC * 0.7:
            # the whole setup fits: begin at the trigger, fill with payoff
            w_start, w_end = t0, min(t0 + MAX_CLIP_SEC, end)
            if w_end - w_start < MIN_CLIP_SEC:
                # trigger too close to the end: anchor at the end instead
                w_start, w_end = max(start, end - MAX_CLIP_SEC), end
            return w_start, w_end
        # the peak is far from the trigger: end a little after the peak
        new_end = min(te, tp + MAX_CLIP_SEC * 0.3, end)
        return max(t0, new_end - MAX_CLIP_SEC), new_end
    if inside(tp):
        # only the peak is usable: centre the window on it
        w_start = max(start, min(tp - MAX_CLIP_SEC / 2, end - MAX_CLIP_SEC))
        return w_start, w_start + MAX_CLIP_SEC
    return start, start + MAX_CLIP_SEC


def parse_llm_response(text: str, chunk: Chunk,
                       source_duration: float,
                       stats: dict | None = None) -> list[dict]:
    """
    Extract a JSON array from possibly-messy LLM text and sanitize each
    entry. Returns plain dicts (ids assigned later). Unsalvageable entries
    are dropped; a candidate longer than MAX_CLIP_SEC is trimmed around its
    trigger/peak/payoff instead of dropped (F54). `stats`, when given, is
    filled with fixed-word counts: parsed/kept/trimmed/dropped_length/
    dropped_junk. A partial harvest beats a crashed stage.
    """
    st = stats if stats is not None else _new_stats()
    st.update(_new_stats())
    # strip markdown fences and find the outermost array
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    m = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    if not m:
        return []
    try:
        raw = json.loads(m.group(0))
    except (ValueError, RecursionError):  # JSONDecodeError is a ValueError;
        return []  # >4300-digit ints raise ValueError, deep nesting RecursionError
    if not isinstance(raw, list):
        return []

    out = []
    valid_types = {"opinion", "story", "insight", "howto", "funny",
                   "emotional", "other"}
    st["parsed"] = len(raw)
    for item in raw:
        if not isinstance(item, dict):
            st["dropped_junk"] += 1
            continue
        try:
            if isinstance(item["start"], bool) or isinstance(item["end"], bool):
                st["dropped_junk"] += 1
                continue
            start = float(item["start"])
            end = float(item["end"])
            score = int(item["score"])
        except (KeyError, TypeError, ValueError, OverflowError):
            st["dropped_junk"] += 1
            continue
        if not (math.isfinite(start) and math.isfinite(end)):
            st["dropped_junk"] += 1
            continue
        # clamp into chunk and source bounds
        start = max(start, 0.0)
        end = min(end, source_duration)
        if end <= start:
            st["dropped_junk"] += 1
            continue
        dur = end - start
        if dur < MIN_CLIP_SEC * 0.6:
            st["dropped_length"] += 1
            continue  # too short to be a clip
        full = (start, end)
        trimmed = dur > MAX_CLIP_SEC
        if trimmed:
            start, end = _trim_window(start, end, item)
            start = round(start, 3)
            end = min(round(end, 3), start + MAX_CLIP_SEC)  # no 90.001 s
            if end - start < MIN_CLIP_SEC:
                st["dropped_length"] += 1
                continue
            st["trimmed"] += 1
        score = max(0, min(100, score))
        ctype = item.get("type", "other")
        extra = _parse_v2(item, *full)   # times are checked against the reply
        for k in ("trigger_t", "reaction_peak_t", "payoff_end_t"):
            if trimmed and k in extra and not start <= extra[k] <= end:
                del extra[k]             # cut off by the trim: not invented
        out.append({
            "start": round(start, 3), "end": round(end, 3), "score": score,
            "hook": str(item.get("hook", ""))[:300],
            "reason": str(item.get("reason", ""))[:300],
            "type": (ctype if isinstance(ctype, str) and ctype in valid_types
                     else "other"),
            **extra,
        })
    st["kept"] = len(out)
    return out


def _num(v):
    """Finite real number or None (bool, NaN, Infinity, huge ints, junk)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        v = float(v)
    except OverflowError:
        return None
    return v if math.isfinite(v) else None


def _first_line(v, limit: int) -> str:
    """First non-empty line of a string, whitespace-collapsed, truncated."""
    if not isinstance(v, str):
        return ""
    for line in v.splitlines():
        line = " ".join(line.split())
        if line:
            return line[:limit]
    return ""


_FAIL_WORDS = {"false", "no", "fail"}
_PASS_WORDS = {"true", "yes", "pass"}


def _scalar_verdict(v) -> bool | None:
    """True/False for a recognisable pass/fail value, else None."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0 if _num(v) is not None else None
    if isinstance(v, str):
        w = v.strip().lower()
        if w in _FAIL_WORDS:
            return False
        if w in _PASS_WORDS:
            return True
    return None


def _stranger(sc) -> tuple[bool, str] | None:
    """
    Stranger check verdict as (passed, reason), or None when the check is
    missing or unrecognisable. FAIL means: pass is False, 0, or one of the
    strings "false"/"no"/"fail" (case-insensitive), as a bare value or as
    {"pass": ...} / {"passed": ...}. Missing or unrecognisable shapes keep
    the candidate: a sloppy reply must not silently discard a good clip.
    """
    reason = ""
    if isinstance(sc, dict):
        reason = _first_line(sc.get("reason"), 300)
        # "pass" wins when recognisable, else fall back to "passed"
        verdict = _scalar_verdict(sc.get("pass"))
        if verdict is None:
            verdict = _scalar_verdict(sc.get("passed"))
    else:
        verdict = _scalar_verdict(sc)
    return None if verdict is None else (verdict, reason)


def _parse_v2(item: dict, start: float, end: float) -> dict:
    """Optional v2 fields. Bad values are dropped, never the candidate."""
    out: dict = {}
    times = [_num(item.get(k)) for k in
             ("trigger_t", "reaction_peak_t", "payoff_end_t")]
    ok = (all(t is not None and start <= t <= end for t in times)
          and times[0] <= times[1] <= times[2])
    if ok:
        out.update(trigger_t=round(times[0], 3),
                   reaction_peak_t=round(times[1], 3),
                   payoff_end_t=round(times[2], 3))
    ctx = _first_line(item.get("context_setup"), 200)
    if ctx:
        out["context_setup"] = ctx
    ht = item.get("hook_type")
    if ht is not None:  # explicit null leaves the field absent
        out["hook_type"] = ht if isinstance(ht, str) and ht in HOOK_TYPES \
            else "other"
    verdict = _stranger(item.get("stranger_check"))
    if verdict is not None:
        passed, reason = verdict
        out["stranger_check"] = {"pass": passed, "reason": reason}
        if not passed:
            out["stranger_fail_reason"] = reason or "failed stranger check"
    return out


# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------

def chunk_log_line(chunk: Chunk, c: dict) -> str:
    """One stderr line per chunk: counts and fixed reason words only."""
    return (f"[highlight] chunk {chunk.index} "
            f"({chunk.start:.0f}s-{chunk.end:.0f}s): kept {c['kept']} "
            f"(trimmed {c['trimmed']} to the max length), dropped "
            f"{c['dropped_length']} too short, {c['dropped_junk']} junk, "
            f"{c['dropped_low_score']} below min score; rejected "
            f"{c['rejected_stranger']} by stranger check")


class Highlighter(abc.ABC):
    name: str = "base"
    # Set by the stage runner to the job dir; backends may drop debug files
    # there (e.g. raw LLM replies that yielded nothing).
    debug_dir: Path | None = None
    # Model id for cost lookups; None for engines that call no paid model.
    model: str | None = None
    # Summed per run by find_highlights; see usage_record().
    usage: dict | None = None
    # Parse counts for the chunk analyze_chunk just handled (None: not kept).
    last_parse: dict | None = None

    @abc.abstractmethod
    def analyze_chunk(self, chunk: Chunk, source_duration: float) -> list[dict]:
        """One transcript chunk -> sanitized candidate dicts."""

    def reset_usage(self) -> None:
        self.usage = {"calls": 0, **{f: 0 for f in USAGE_FIELDS},
                      # the 1-hour share of cache_creation_input_tokens
                      "cache_write_1h_tokens": 0,
                      # every inference_geo the API reported (it can change
                      # the price)
                      "inference_geo": [],
                      # per-chunk kept/trimmed/dropped counts (F54)
                      "chunks": []}

    def add_usage(self, usage) -> None:
        """Add one reply's token counts. Missing or None fields count as 0."""
        if self.usage is None:
            self.reset_usage()
        for f in USAGE_FIELDS:
            self.usage[f] += int(getattr(usage, f, None) or 0)
        split = getattr(usage, "cache_creation", None)
        self.usage["cache_write_1h_tokens"] += int(
            getattr(split, "ephemeral_1h_input_tokens", None) or 0)
        geo = getattr(usage, "inference_geo", None)
        if geo and geo not in self.usage["inference_geo"]:
            self.usage["inference_geo"] = sorted(
                [*self.usage["inference_geo"], geo])

    def usage_record(self) -> dict:
        """What the stage writes to highlight_usage.json."""
        if self.usage is None:
            self.reset_usage()
        return {"engine": self.name, "model": self.model, **self.usage}

    def find_highlights(self, t: Transcript, min_score: int = 55,
                        max_candidates: int = 12) -> CandidateSet:
        """Full pipeline: chunk -> analyze -> merge -> dedup -> rank."""
        self.reset_usage()
        all_raw: list[dict] = []
        rejected: list[RejectedCandidate] = []
        for chunk in chunk_transcript(t):
            self.usage["calls"] += 1     # one analyze_chunk = one model call
            self.last_parse = None
            found = self.analyze_chunk(chunk, t.audio_duration_sec)
            counts = {"index": chunk.index, "kept": 0, "trimmed": 0,
                      "dropped_length": 0, "dropped_junk": 0,
                      "dropped_low_score": 0, "rejected_stranger": 0}
            if self.last_parse:
                counts.update({k: self.last_parse[k] for k in
                               ("trimmed", "dropped_length", "dropped_junk")})
            for d in found:
                why = d.pop("stranger_fail_reason", None)
                if why is None and d["score"] < min_score:
                    counts["dropped_low_score"] += 1
                elif why is None:
                    counts["kept"] += 1
                else:
                    counts["rejected_stranger"] += 1
                if why is None:
                    all_raw.append(d)
                else:
                    rejected.append(RejectedCandidate(
                        start=d["start"], end=d["end"], hook=d["hook"],
                        reason=why))
            self.usage["chunks"].append(counts)
            print(chunk_log_line(chunk, counts), file=sys.stderr)

        # chunks overlap, so the same rejected moment can be reported twice;
        # reuse dedup() (rejects carry no score, so no min_score filter)
        as_cands = [ClipCandidate(id=i, start=r.start, end=r.end, score=0,
                                  hook=r.hook, reason=r.reason)
                    for i, r in enumerate(rejected)]
        by_key = {}
        for r in rejected:
            by_key.setdefault((r.start, r.end, r.hook), r)
        rejected = [by_key[(c.start, c.end, c.hook)] for c in sorted(
            dedup(as_cands), key=lambda c: c.start)]

        cands = [ClipCandidate(id=i, **d) for i, d in enumerate(all_raw)]
        cands = [c for c in cands if c.score >= min_score]
        cands = dedup(cands)[:max_candidates]
        return CandidateSet(
            engine=self.name,
            source_duration_sec=t.audio_duration_sec,
            candidates=cands,
            rejected=rejected,
        )


class AnthropicHighlighter(Highlighter):
    """
    Real backend. Needs ANTHROPIC_API_KEY in the environment.
    Cost note: a 2h podcast ≈ 25k words ≈ ~35k input tokens across chunks —
    well under $0.50/video with Sonnet.
    """

    def __init__(self, model: str = "claude-sonnet-4-6",
                 examples_dir: Path | None = None, client=None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self._client = client
        # optional; sent as the SDK's native workspace_id argument, never logged
        self._workspace_id = os.environ.get("ANTHROPIC_WORKSPACE_ID") or None
        self.model = model
        self.name = f"anthropic/{model}"
        self._system = build_system_prompt(load_examples(examples_dir))
        self.style_hint = ""    # F65: the job's style guidance, if any

    def analyze_chunk(self, chunk: Chunk, source_duration: float) -> list[dict]:
        lo, hi = moment_target(chunk.end - chunk.start)
        extra = ({"workspace_id": self._workspace_id}
                 if self._workspace_id else {})
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=4000,
            system=self._system,
            messages=[{
                "role": "user",
                "content": (
                    f"Transcript chunk {chunk.index} "
                    f"(covers {chunk.start:.0f}s-{chunk.end:.0f}s of a "
                    f"{source_duration:.0f}s video). Target: about "
                    f"{lo}-{hi} moments in this chunk, each at most "
                    f"{MAX_CLIP_SEC:.0f} seconds long:\n\n"
                    + (f"{self.style_hint}\n\n" if self.style_hint else "")
                    + chunk.render()
                ),
            }],
            **extra,
        )
        self.add_usage(getattr(resp, "usage", None))
        text = "".join(b.text for b in resp.content if b.type == "text")
        stats = _new_stats()
        found = parse_llm_response(text, chunk, source_duration, stats)
        self.last_parse = stats
        if not found:
            self._report_empty(chunk, text)
        return found

    def _report_empty(self, chunk: Chunk, text: str) -> None:
        """Zero clips can be an honest [] or an unparsable reply; keep the
        raw text so the two can be told apart. stderr only, never HTTP."""
        where = "raw reply not saved"
        if self.debug_dir is not None:
            name = RAW_REPLY_NAME.format(index=chunk.index)
            try:
                (self.debug_dir / name).write_text(text, encoding="utf-8")
                where = f"raw reply saved as {name}"
            except OSError:
                where = f"could not save {name}"
        print(f"[highlight] WARNING: chunk {chunk.index} "
              f"({chunk.start:.0f}s-{chunk.end:.0f}s) parsed to 0 clips; "
              f"{where}", file=sys.stderr)


class MockHighlighter(Highlighter):
    """
    Deterministic heuristic backend for tests/offline dev: scores segments
    by hook-ish keywords, grows a window around high-scoring segments to a
    valid clip length. Crude on purpose — it exercises the exact same
    downstream path as the real backend.
    """
    name = "mock"

    KEYWORDS = {"nobody": 30, "wrong": 25, "surprised": 25, "changed": 20,
                "example": 15, "lesson": 15, "honestly": 10, "thing": 5}

    def analyze_chunk(self, chunk: Chunk, source_duration: float) -> list[dict]:
        out = []
        segs = chunk.segments
        for i, seg in enumerate(segs):
            score = 50 + sum(v for k, v in self.KEYWORDS.items()
                             if k in seg.text.lower())
            if score < 65:
                continue
            # grow window forward until >= MIN_CLIP_SEC
            j = i
            while (segs[j].end - seg.start) < MIN_CLIP_SEC and j + 1 < len(segs):
                j += 1
            start, end = seg.start, segs[j].end
            if end - start < MIN_CLIP_SEC * 0.6:
                continue
            end = min(end, start + MAX_CLIP_SEC)
            span = end - start
            out.append({
                "start": round(start, 3),
                "end": round(end, 3),
                "trigger_t": round(start + span * 0.1, 3),
                "reaction_peak_t": round(start + span * 0.6, 3),
                "payoff_end_t": round(start + span * 0.9, 3),
                "context_setup": "Standalone moment (mock heuristic).",
                "hook_type": "bold_claim",
                "score": min(score, 100),
                "hook": seg.text[:80],
                "reason": "keyword-matched hook (mock heuristic)",
                "type": "insight",
            })
        return out[:4]


def get_highlighter(engine: str, examples_dir: Path | None = None) -> Highlighter:
    """Factory: --engine mock | anthropic[:model]"""
    if engine == "mock":
        return MockHighlighter()
    if engine.startswith("anthropic"):
        _, _, model = engine.partition(":")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ValueError(
                "ANTHROPIC_API_KEY is not set. Export it or use --engine mock.")
        return AnthropicHighlighter(model=model or "claude-sonnet-4-6",
                                    examples_dir=examples_dir)
    raise ValueError(f"Unknown highlight engine: {engine}")
