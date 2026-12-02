"""
Gate v0 (F59): hard fails plus strike-based soft checks, after render.

A clip is removed only on a hard fail, a failed check the recipe marks as
required, or when soft fails add up to max_strikes (default 2). One weak
signal never removes a clip (Diego, 2026-11-16).

  hard, any one removes the clip (cheap, run first):
    media_readable    the render has video and audio
    duration_limits   inside the campaign's min_sec..max_sec
    campaign_rules    disclosure drawn; no added music when the brief says so
    duplicate         overlaps a better kept clip by > 50%: in the same job,
                      or in an earlier job of the same recording (segments
                      overlap by design, so one moment can land in two)
  soft, one strike each, cheapest first; evaluation stops at max_strikes:
    speech_first_3s   a word starts in the first 3 s
    words_per_sec     enough talking for a clip people follow
    stranger_check    the highlight model's own "would a stranger get it"
    loudness_peak     a loud moment: peak minus median loudness, in dB
    hook_score        F11 hook score of the rendered first 3 s

A check whose input is missing is "skipped": never a strike, never a crash.
Modes (CLIPFORGE_GATE): off, shadow (default: decide and log, change
nothing else) and enforce (a removed clip loses its video, keeps its report
and candidate). Every check result is one row in the workspace's
gate_log.csv, which `clipforge gate report` summarises and C3 tunes from.
"""
from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from clipforge.quality.report import load_report, update_section

MODES = ("off", "shadow", "enforce")
DEFAULT_MODE = "shadow"
LOG_FILE = "gate_log.csv"
LOG_COLUMNS = ("time", "job", "clip", "campaign", "check", "kind", "value",
               "threshold", "result", "strikes_so_far", "decision", "mode")
HARD_CHECKS = ("media_readable", "duration_limits", "campaign_rules",
               "duplicate")
SOFT_CHECKS = ("speech_first_3s", "words_per_sec", "stranger_check",
               "loudness_peak", "hook_score")
DEFAULT_THRESHOLDS = {"speech_first_3s": 1, "words_per_sec": 1.2,
                      "loudness_peak": 6.0, "hook_score": 50}
DEFAULT_MAX_STRIKES = 2
DUPLICATE_OVERLAP = 0.5


def mode_from_env() -> str:
    """CLIPFORGE_GATE; empty, whitespace or junk counts as unset."""
    raw = (os.environ.get("CLIPFORGE_GATE") or "").strip().lower()
    return raw if raw in MODES else DEFAULT_MODE


@dataclass(frozen=True)
class GateSettings:
    max_strikes: int = DEFAULT_MAX_STRIKES
    required: tuple[str, ...] = ()
    ignored: tuple[str, ...] = ()
    thresholds: dict = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))

    @classmethod
    def from_recipe(cls, recipe) -> "GateSettings":
        g = getattr(recipe, "gate", None) or {}
        return cls(max_strikes=g.get("max_strikes", DEFAULT_MAX_STRIKES),
                   required=tuple(g.get("required", ())),
                   ignored=tuple(g.get("ignored", ())),
                   thresholds={**DEFAULT_THRESHOLDS,
                               **g.get("thresholds", {})})


@dataclass
class Check:
    name: str
    kind: str                 # hard | soft
    result: str               # pass | fail | skipped | ignored | not_run
    value: object = None
    threshold: object = None
    reason: str = ""

    def row(self) -> dict:
        return {"name": self.name, "kind": self.kind, "result": self.result,
                "value": self.value, "threshold": self.threshold,
                "reason": self.reason}


# ---------------------------------------------------------------- checks
def _probe_streams(video: Path):
    from clipforge.ingest.ingest import probe
    raw = probe(video)
    kinds = {s.get("codec_type") for s in raw.get("streams", [])}
    dur = float(raw.get("format", {}).get("duration", 0) or 0)
    return kinds, dur


def check_media(video: Path) -> Check:
    if not video.exists():
        return Check("media_readable", "hard", "fail", False, True,
                     "no rendered video")
    try:
        kinds, dur = _probe_streams(video)
    except Exception:  # noqa: BLE001 - unreadable is the finding
        return Check("media_readable", "hard", "fail", False, True,
                     "the video could not be read")
    ok = "video" in kinds and "audio" in kinds and dur > 0
    return Check("media_readable", "hard", "pass" if ok else "fail", ok,
                 True, "" if ok else "video or audio stream missing")


def check_duration(seconds: float, campaign) -> Check:
    if campaign is None:
        return Check("duration_limits", "hard", "skipped",
                     reason="no campaign on this job")
    lo, hi = campaign.min_sec, campaign.max_sec
    ok = lo <= seconds <= hi
    return Check("duration_limits", "hard", "pass" if ok else "fail",
                 round(seconds, 2), [lo, hi],
                 "" if ok else f"outside the campaign's {lo:g}-{hi:g} s")


def check_campaign_rules(report, campaign) -> Check:
    if campaign is None:
        return Check("campaign_rules", "hard", "skipped",
                     reason="no campaign on this job")
    adds = {e.get("name"): e for e in (report.value_adds or [])
            if isinstance(e, dict)}
    broken = []
    if not adds.get("disclosure", {}).get("applied"):
        broken.append("disclosure not drawn")
    audio = report.audio_layer if isinstance(report.audio_layer, dict) else {}
    music = audio.get("music")
    music_on = (isinstance(music, dict) and music.get("applied")) or \
        music is True
    if campaign.music_rule == "no_added_music" and audio.get("applied") \
            and music_on:
        broken.append("added music although the brief forbids it")
    return Check("campaign_rules", "hard", "fail" if broken else "pass",
                 broken or None, None, "; ".join(broken))


def check_speech_start(words, start: float, threshold) -> Check:
    if words is None:
        return Check("speech_first_3s", "soft", "skipped",
                     reason="no transcript")
    n = sum(1 for w in words if start <= w.start < start + 3.0)
    ok = n >= threshold
    return Check("speech_first_3s", "soft", "pass" if ok else "fail", n,
                 threshold, "" if ok else "nobody speaks in the first 3 s")


def check_words_per_sec(words, start: float, end: float,
                        threshold) -> Check:
    if words is None or end <= start:
        return Check("words_per_sec", "soft", "skipped",
                     reason="no transcript")
    n = sum(1 for w in words if start <= w.start < end)
    wps = round(n / (end - start), 2)
    ok = wps >= threshold
    return Check("words_per_sec", "soft", "pass" if ok else "fail", wps,
                 threshold, "" if ok else "very little talking")


def check_stranger(candidate) -> Check:
    sc = getattr(candidate, "stranger_check", None)
    if sc is None:
        return Check("stranger_check", "soft", "skipped",
                     reason="the highlight model gave no stranger check")
    ok = bool(sc.passed)
    return Check("stranger_check", "soft", "pass" if ok else "fail", ok,
                 True, "" if ok else (sc.reason or "needs outside context"))


def loudness_peak_db(samples) -> float | None:
    """Peak minus median of 0.4 s RMS loudness, in dB (None when silent
    or too short to measure)."""
    import numpy as np
    from clipforge.audio.layer import SR
    if samples is None or len(samples) < SR:
        return None
    mono = np.asarray(samples, dtype=np.float64)
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    win = int(0.4 * SR)
    n = len(mono) // win
    rms = np.sqrt((mono[:n * win].reshape(n, win) ** 2).mean(axis=1))
    rms = rms[rms > 1e-5]
    if len(rms) < 3:
        return None
    db = 20 * np.log10(rms)
    return round(float(db.max() - np.median(db)), 2)


def check_loudness(norm: Path, start: float, end: float,
                   threshold) -> Check:
    try:
        from clipforge.audio.layer import decode_audio
        peak = loudness_peak_db(decode_audio(norm, start, end - start))
    except Exception:  # noqa: BLE001 - unmeasurable means skipped
        peak = None
    if peak is None or not math.isfinite(peak):
        return Check("loudness_peak", "soft", "skipped",
                     reason="loudness could not be measured")
    ok = peak >= threshold
    return Check("loudness_peak", "soft", "pass" if ok else "fail", peak,
                 threshold, "" if ok else "no loud moment")


def check_hook(report, threshold) -> Check:
    hs = report.hook_score if isinstance(report.hook_score, dict) else None
    total = hs.get("total") if hs else None
    if isinstance(total, bool) or not isinstance(total, (int, float)):
        return Check("hook_score", "soft", "skipped",
                     reason="no hook score yet")
    ok = total >= threshold
    return Check("hook_score", "soft", "pass" if ok else "fail", total,
                 threshold, "" if ok else "weak first 3 s")


# ---------------------------------------------------------------- decide
def decide(hard: list[Check], soft_fns: list, settings: GateSettings):
    """Run the hard checks' results, then soft checks lazily, cheapest
    first, stopping at max_strikes. Returns (checks, decision, strikes,
    why)."""
    checks = list(hard)
    for c in checks:
        if c.name in settings.ignored and c.result == "fail":
            c.result = "ignored"
    hard_fail = next((c for c in checks if c.result == "fail"), None)
    strikes = 0
    why = f"hard fail: {hard_fail.name}" if hard_fail else ""
    for name, fn in soft_fns:
        if hard_fail is not None or strikes >= settings.max_strikes:
            checks.append(Check(name, "soft", "not_run",
                                reason="decided before this check"))
            continue
        if name in settings.ignored:
            checks.append(Check(name, "soft", "ignored",
                                reason="the recipe ignores this check"))
            continue
        c = fn()
        checks.append(c)
        if c.result == "fail":
            strikes += 1
            if name in settings.required:
                hard_fail = c
                why = f"required check failed: {name}"
    if hard_fail is None and strikes >= settings.max_strikes:
        why = f"{strikes} strikes (limit {settings.max_strikes})"
    decision = "remove" if why else "keep"
    return checks, decision, strikes, why or "kept"


# ---------------------------------------------------------------- job
def _log_rows(workspace: Path, rows: list[dict]) -> None:
    from clipforge.review.store import job_lock
    path = Path(workspace) / LOG_FILE
    with job_lock(Path(workspace)):
        new = not path.exists()
        with open(path, "a", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=LOG_COLUMNS,
                               lineterminator="\n")
            if new:
                w.writeheader()
            w.writerows(rows)


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, (list, dict)):
        return json.dumps(v)
    return v


def gate_job(job_dir: Path, recipe=None, campaign=None,
             mode: str | None = None, force: bool = False) -> dict:
    """Gate every rendered clip of a job. Returns {clip_id: decision}.
    Idempotent: clips already gated in the same mode are skipped."""
    from clipforge.common.manifest import Manifest
    from clipforge.highlight.schema import CandidateSet
    from clipforge.refine.refine import RefinedSet
    from clipforge.transcribe.schema import Transcript
    mode = mode or mode_from_env()
    if mode == "off":
        return {}
    job_dir = Path(job_dir)
    m = Manifest.load(job_dir)
    rs = RefinedSet.load(job_dir / m.refined_path)
    settings = GateSettings.from_recipe(recipe)
    try:
        words = Transcript.load(job_dir / m.transcript_path).words
    except Exception:  # noqa: BLE001 - missing input means skipped checks
        words = None
    cands = {}
    try:
        cs = CandidateSet.load(job_dir / m.candidates_path)
        cands = {c.id: c for c in cs.candidates}
    except Exception:  # noqa: BLE001
        cands = {}
    norm = job_dir / m.ingest.normalized_video
    renders = job_dir / "renders"
    # best candidates first, so a duplicate loses to the better clip
    order = sorted(rs.clips, key=lambda c: -getattr(
        cands.get(c.candidate_id), "score", 0))
    kept, out, rows = [], {}, []
    seg = _segment(job_dir)
    offset = seg["offset_sec"] if seg else 0.0
    earlier = _earlier_kept(job_dir, seg) if seg else []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    th = settings.thresholds
    for clip in order:
        report = load_report(job_dir, clip.id)
        prev = report.gate if isinstance(getattr(report, "gate", None),
                                         dict) else None
        if prev and prev.get("mode") == mode and not force:
            out[clip.id] = prev.get("decision")
            if prev.get("decision") == "keep":
                kept.append(clip)
            continue
        video = renders / f"clip_{clip.id:03d}.mp4"
        dup = next((k for k in kept if _overlap(k, clip) > DUPLICATE_OVERLAP),
                   None)
        dup_label = f"clip {dup.id}" if dup else None
        if dup is None:
            here = _Span(offset + clip.start, offset + clip.end)
            prev = next((e for e in earlier
                         if _overlap(e[0], here) > DUPLICATE_OVERLAP), None)
            if prev is not None:
                dup_label = f"clip {prev[2]} of job {prev[1]}"
        hard = [check_media(video),
                check_duration(clip.end - clip.start, campaign),
                check_campaign_rules(report, campaign),
                Check("duplicate", "hard", "fail" if dup_label else "pass",
                      dup_label, DUPLICATE_OVERLAP,
                      f"overlaps {dup_label}" if dup_label else "")]
        cand = cands.get(clip.candidate_id)
        soft = [
            ("speech_first_3s", lambda c=clip: check_speech_start(
                words, c.start, th["speech_first_3s"])),
            ("words_per_sec", lambda c=clip: check_words_per_sec(
                words, c.start, c.end, th["words_per_sec"])),
            ("stranger_check", lambda c=cand: check_stranger(c)),
            ("loudness_peak", lambda c=clip: check_loudness(
                norm, c.start, c.end, th["loudness_peak"])),
            ("hook_score", lambda r=report: check_hook(
                r, th["hook_score"])),
        ]
        checks, decision, strikes, why = decide(hard, soft, settings)
        removed = False
        if decision == "remove" and mode == "enforce":
            for p in (video, renders / f"clip_{clip.id:03d}_qa.png"):
                p.unlink(missing_ok=True)
            removed = True
        if decision == "keep":
            kept.append(clip)
        update_section(job_dir, clip.id, "gate", {
            "mode": mode, "decision": decision, "why": why,
            "strikes": strikes, "max_strikes": settings.max_strikes,
            "removed": removed, "checks": [c.row() for c in checks]})
        running = 0
        for c in checks:
            if c.kind == "soft" and c.result == "fail":
                running += 1
            rows.append({
                "time": now, "job": job_dir.name, "clip": clip.id,
                "campaign": campaign.id if campaign else "",
                "check": c.name, "kind": c.kind, "value": _fmt(c.value),
                "threshold": _fmt(c.threshold), "result": c.result,
                "strikes_so_far": running, "decision": decision,
                "mode": mode})
        out[clip.id] = decision
    if rows:
        try:
            _log_rows(job_dir.parent, rows)
        except OSError:
            print(f"[gate] could not append to {LOG_FILE}")
    return out


@dataclass(frozen=True)
class _Span:
    start: float
    end: float


def _segment(job_dir: Path) -> dict | None:
    from clipforge.capture import read_segment_record
    return read_segment_record(job_dir)


def _earlier_kept(job_dir: Path, seg: dict) -> list:
    """Kept clips of earlier jobs of the same recording, in recording time:
    [(_Span, job id, clip id)]. Unreadable siblings are skipped."""
    from clipforge.common.manifest import Manifest
    from clipforge.refine.refine import RefinedSet
    out = []
    for other in Path(job_dir).parent.iterdir():
        if other == Path(job_dir) or not other.is_dir():
            continue
        s = _segment(other)
        if not s or s["session"] != seg["session"] or \
                s["index"] >= seg["index"]:
            continue
        try:
            m = Manifest.load(other)
            rs = RefinedSet.load(other / m.refined_path)
        except Exception:  # noqa: BLE001 - a sibling still being made
            continue
        for c in rs.clips:
            g = getattr(load_report(other, c.id), "gate", None)
            if isinstance(g, dict) and g.get("decision") == "keep":
                out.append((_Span(s["offset_sec"] + c.start,
                                  s["offset_sec"] + c.end), other.name, c.id))
    return out


def _overlap(a, b) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start)
    if inter <= 0:
        return 0.0
    return inter / min(a.end - a.start, b.end - b.start)


# ---------------------------------------------------------------- page
PAGE_LABELS = {
    "media_readable": "render unreadable", "duration_limits": "wrong length",
    "campaign_rules": "breaks campaign rules", "duplicate": "duplicate moment",
    "speech_first_3s": "no speech in first 3 s",
    "words_per_sec": "too little talking", "stranger_check": "needs backstory",
    "loudness_peak": "no loud moment", "hook_score": "weak hook",
}


def page_summary(gate) -> dict | None:
    """The clip report's gate section as the review page shows it: decision,
    mode, strikes and the failed checks as fixed labels. A missing or junk
    section gives None, never an error (the report is hand-readable JSON)."""
    if not isinstance(gate, dict):
        return None
    decision, mode = gate.get("decision"), gate.get("mode")
    if not (isinstance(decision, str) and isinstance(mode, str)) \
            or decision not in ("keep", "remove") or mode not in MODES:
        return None

    def count(v):
        return v if isinstance(v, int) and not isinstance(v, bool) else 0
    failed = []
    checks = gate.get("checks")
    for c in checks if isinstance(checks, list) else []:
        if (isinstance(c, dict) and c.get("result") == "fail"
                and isinstance(c.get("name"), str)
                and c["name"] in PAGE_LABELS):
            kind = c.get("kind")
            failed.append({"name": c["name"], "kind": kind
                           if kind in ("hard", "soft") else "soft",
                           "label": PAGE_LABELS[c["name"]]})
    return {"decision": decision, "mode": mode,
            "strikes": count(gate.get("strikes")),
            "max_strikes": count(gate.get("max_strikes")),
            "removed": gate.get("removed") is True, "failed": failed}


# ---------------------------------------------------------------- report
def gate_report(workspace: Path) -> str:
    """Counts per check and result, per strike total, per decision."""
    path = Path(workspace) / LOG_FILE
    if not path.exists():
        return "No gate log yet (run a job with CLIPFORGE_GATE=shadow)."
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return "The gate log is empty."
    per_check: dict[str, dict[str, int]] = {}
    clips: dict[tuple, dict] = {}
    for r in rows:
        per_check.setdefault(r["check"], {}).setdefault(r["result"], 0)
        per_check[r["check"]][r["result"]] += 1
        key = (r["job"], r["clip"], r["mode"], r["time"])
        cur = clips.setdefault(key, {"strikes": 0, "decision": r["decision"]})
        try:
            cur["strikes"] = max(cur["strikes"], int(r["strikes_so_far"]))
        except ValueError:
            pass
    results = ("pass", "fail", "skipped", "ignored", "not_run")
    lines = [f"{'check':<18}" + "".join(f"{x:>9}" for x in results)]
    for name in HARD_CHECKS + SOFT_CHECKS:
        if name in per_check:
            c = per_check[name]
            lines.append(f"{name:<18}" + "".join(f"{c.get(x, 0):>9}"
                                                 for x in results))
    by_strikes: dict[int, int] = {}
    by_dec: dict[str, int] = {}
    for v in clips.values():
        by_strikes[v["strikes"]] = by_strikes.get(v["strikes"], 0) + 1
        by_dec[v["decision"]] = by_dec.get(v["decision"], 0) + 1
    lines.append("")
    lines.append("clips by strikes: " + ", ".join(
        f"{k}: {by_strikes[k]}" for k in sorted(by_strikes)))
    lines.append("decisions: " + ", ".join(
        f"{k}: {v}" for k, v in sorted(by_dec.items())))
    return "\n".join(lines)
