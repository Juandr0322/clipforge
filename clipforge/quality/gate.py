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

  soft, from compliance.json (F72), only for a job with a campaign profile
  and a compliance.json that matches it (F71); cheapest, so run first:
    blocklist_hit     a blocklisted word in the captions or overlays
    brand_present     brand spoken, on screen, or a brand overlay drawn
                      (value_adds brand_overlay applied); else a strike,
                      never a hard fail (Diego's O3)
    storytime_tail    an AI storytime clip ends on real source footage
  casino_footage and text_meme are routing flags, never strikes.

A check whose input is missing is "skipped": never a strike, never a crash.

Campaign profile (F72): the profile's gate settings merge over the
recipe's. The gate then also writes the report sections compliance,
routing (every profile account: allowed or blocked with reason, caption,
hashtags, rpm, exactly as compliance.json routed it with F66's route()),
provenance (where the source came from) and hook_strength (F68). A
missing, junk or stale compliance.json is "compliance unverified": the
three checks are left out (so the gate section and log rows are exactly
as without a profile), and routing keeps every casino-blocked platform
(tiktok) closed when the profile has casino terms (kind: ai_storytime when
storytime.json lists the clip, else main). A clip flagged casino_footage
or casino_unverified is never routed to a casino-blocked platform, even
if a hand-edited compliance.json says so. When value_adds has a logo_blur
row that is required but not applied, or compliance asked for blur_boxes
and value_adds has no logo_blur row (F73), every account is blocked with
"logo blur missing" (routing only, never a strike, so shadow mode drops
nothing). These sections are recomputed on every gate run, also when the
clip's gate decision is reused. A job without a profile
gates exactly as before F72 and gets none of these sections.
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
# F72: from compliance.json; name in the gate -> name in compliance.json
COMPLIANCE_CHECKS = {"blocklist_hit": "blocklist",
                     "brand_present": "brand_present",
                     "storytime_tail": "storytime_tail"}
SOFT_CHECKS += tuple(COMPLIANCE_CHECKS)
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
    def from_recipe(cls, recipe, profile=None) -> "GateSettings":
        """The recipe's gate section with the campaign profile's (F72)
        merged over it: the profile's max_strikes and thresholds win, its
        required/ignored lists add to the recipe's, and a check the profile
        names in one list leaves the recipe's other list."""
        g = getattr(recipe, "gate", None) or {}
        p = getattr(profile, "gate", None) or {}
        if not isinstance(p, dict):
            p = {}
        p_req = tuple(p.get("required", ()))
        p_ign = tuple(p.get("ignored", ()))
        required = [x for x in g.get("required", ()) if x not in p_ign]
        ignored = [x for x in g.get("ignored", ()) if x not in p_req]
        required += [x for x in p_req if x not in required]
        ignored += [x for x in p_ign if x not in ignored]
        return cls(max_strikes=p.get("max_strikes", g.get(
                       "max_strikes", DEFAULT_MAX_STRIKES)),
                   required=tuple(required),
                   ignored=tuple(ignored),
                   thresholds={**DEFAULT_THRESHOLDS,
                               **g.get("thresholds", {}),
                               **p.get("thresholds", {})})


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


# ---------------------------------------------------- compliance (F72)
R_UNVERIFIED = ("Compliance was not checked for this clip, so it is "
                "unverified.")
R_OVERLAY_DRAWN = "The brand overlay was drawn on the clip."
R_BRAND_NOT_DRAWN = "The brand is missing and no brand overlay was drawn."


def _known_reasons() -> frozenset:
    """The fixed sentences compliance.json may carry; any other reason text
    in the file is not copied."""
    from clipforge.compliance import checks as C
    from clipforge.compliance import engines as E
    names = ("OCR_OFF", "OCR_NOT_INSTALLED", "OCR_FAILED", "SAMPLE_FAILED")
    return frozenset(v for mod in (C, E) for k, v in vars(mod).items()
                     if isinstance(v, str)
                     and (k.startswith("R_") or k in names))


def overlay_drawn(report) -> bool:
    """value_adds says render drew the brand overlay."""
    adds = getattr(report, "value_adds", None)
    return any(isinstance(e, dict) and e.get("name") == "brand_overlay"
               and e.get("applied") is True
               for e in (adds if isinstance(adds, list) else []))


R_BLUR_MISSING = "logo blur missing"


def _has_blur_action(entry) -> bool:
    acts = entry.get("actions") if isinstance(entry, dict) else None
    return any(isinstance(a, dict) and a.get("type") == "blur_boxes"
               for a in (acts if isinstance(acts, list) else []))


def blur_missing(report, entry=None) -> bool:
    """The clip must go to no account (fail closed; routing only, never a
    strike): a logo_blur row in value_adds (F73) is required but not
    applied, or the clip's compliance entry asks for blur_boxes and
    value_adds has no logo_blur row at all. A row with required false
    routes normally. Junk value_adds are read as no rows."""
    adds = getattr(report, "value_adds", None)
    rows = [e for e in (adds if isinstance(adds, list) else [])
            if isinstance(e, dict) and e.get("name") == "logo_blur"]
    if any(r.get("required") is True and r.get("applied") is not True
           for r in rows):
        return True
    return not rows and _has_blur_action(entry)


R_PROFILE_UNREADABLE = "campaign profile unreadable"
R_ROUTING_FAILED = "routing could not be computed"
_ACCOUNT_KEYS = ("account", "platform", "handle", "kind", "rpm")


def blocked_routing(accounts, reason: str) -> dict:
    """A routing section with every account blocked (fail closed).
    accounts: dicts (old routing rows) or profile Account objects."""
    rows = []
    for a in accounts if isinstance(accounts, list) else []:
        if isinstance(a, dict):
            base = {k: a[k] for k in _ACCOUNT_KEYS if k in a}
        else:
            base = {"account": a.id, "platform": a.platform,
                    "handle": a.handle, "kind": a.kind, "rpm": a.rpm}
        rows.append({**base, "allowed": False, "reason": reason,
                     "caption": "", "hashtags": []})
    return {"status": "blocked", "blocked": reason, "accounts": rows}


def _had_profile(job_dir: Path) -> bool:
    """campaign.json carries a profile snapshot (readable or not)."""
    try:
        data = json.loads((Path(job_dir) / "campaign.json").read_text(
            encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return False
    return isinstance(data, dict) and data.get("profile") is not None


def _casino_guard(profile, flags: list, accounts: list) -> list:
    """Whatever compliance.json says, a clip flagged casino_footage or
    casino_unverified never goes to an account on a casino-blocked platform
    (F66's list; the platform is taken from the profile, not the file)."""
    from clipforge.campaigns.routing import CASINO_BLOCKED_PLATFORMS
    from clipforge.compliance.run import (FLAG_CASINO,
                                          FLAG_CASINO_UNVERIFIED,
                                          R_CASINO_UNVERIFIED)
    if FLAG_CASINO in flags:
        why = None
    elif FLAG_CASINO_UNVERIFIED in flags:
        why = R_CASINO_UNVERIFIED
    else:
        return accounts
    platform = {a.id: a.platform for a in profile.accounts}
    out = []
    for d in accounts:
        p = platform.get(d.get("account"))
        if p in CASINO_BLOCKED_PLATFORMS and d.get("allowed") is not False:
            d = {**d, "allowed": False, "caption": "", "hashtags": [],
                 "reason": why or f"{FLAG_CASINO}: never on {p}"}
        out.append(d)
    return out


def check_compliance(name: str, entry, report,
                     known: frozenset = frozenset()) -> Check:
    """One gate check from a clip's compliance.json entry. A missing or
    junk result is skipped (never a strike, never an error).

    brand_present: pass when compliance found the brand spoken or on
    screen, or value_adds shows the brand_overlay drawn; otherwise a soft
    strike (never a hard fail, Diego's O3). Render draws the overlay
    whenever it can (F74), so "not drawn" means it could not be applied."""
    src = COMPLIANCE_CHECKS[name]
    rows = entry.get("checks") if isinstance(entry, dict) else None
    c = next((k for k in (rows if isinstance(rows, list) else [])
              if isinstance(k, dict) and k.get("name") == src), None)
    result = c.get("result") if c else None
    if not isinstance(result, str) or result not in ("pass", "fail",
                                                     "skipped"):
        return Check(name, "soft", "skipped", reason=R_UNVERIFIED)
    why = c.get("reason")
    reason = why if isinstance(why, str) and why in known else ""
    if result == "skipped":
        return Check(name, "soft", "skipped", reason=reason)
    if name == "brand_present":
        if result == "pass":
            return Check(name, "soft", "pass", True, True, reason)
        if overlay_drawn(report):
            return Check(name, "soft", "pass", "overlay", True,
                         R_OVERLAY_DRAWN)
        return Check(name, "soft", "fail", False, True, R_BRAND_NOT_DRAWN)
    if name == "blocklist_hit":
        value = c.get("value")
        terms = value.get("terms") if isinstance(value, dict) else None
        n = len(terms) if isinstance(terms, list) else 0
        if result == "fail":
            return Check(name, "soft", "fail", max(n, 1), 0, reason)
        return Check(name, "soft", "pass", 0, 0, reason)
    ok = result == "pass"
    return Check(name, "soft", "pass" if ok else "fail", ok, True, reason)


def _casino_on(profile) -> bool:
    """Same test as compliance.run: the profile asks for a casino check."""
    ct = getattr(profile, "casino_terms", None)
    return bool(isinstance(ct, dict) and (ct.get("names")
                                          or ct.get("url_pattern")
                                          or ct.get("promo_code_pattern")))


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


class _CampaignExtras:
    """What the gate adds for a job with a campaign profile (F72): the
    clips' compliance.json entries (only when the file is valid and for
    this profile) and the report sections."""

    def __init__(self, job_dir: Path, profile, transcript, manifest):
        self.job_dir, self.profile = job_dir, profile
        self.transcript, self.manifest = transcript, manifest
        self.entries = self._load()
        self.known = _known_reasons() if self.entries else frozenset()
        self._audio = None

    def _load(self) -> dict:
        from clipforge.compliance.run import load_compliance, profile_hash
        try:
            data = load_compliance(self.job_dir)
            ph = profile_hash(self.profile)
        except Exception:  # noqa: BLE001 - unverified, never a crash
            return {}
        if data is None or data.get("profile_hash") != ph:
            return {}         # missing, junk, or made for another profile
        return {e["id"]: e for e in data["clips"]
                if isinstance(e, dict) and isinstance(e.get("id"), int)
                and e.get("profile_hash") == ph}

    def entry(self, clip) -> dict | None:
        """The clip's entry when it is for this cut and its routing lists
        every profile account in order; else None (stale or junk)."""
        e = self.entries.get(clip.id)
        if e is None:
            return None
        try:
            routing, flags = e["routing"], e["flags"]
            ok = (all(_num(e[k]) and math.isclose(e[k], getattr(clip, k),
                                                  abs_tol=1e-6)
                      for k in ("start", "end"))
                  and isinstance(e["kind"], str)
                  and isinstance(flags, list)
                  and all(isinstance(f, str) for f in flags)
                  and isinstance(routing, list)
                  and all(isinstance(r, dict)
                          and isinstance(r.get("allowed"), bool)
                          for r in routing)
                  and [r.get("account") for r in routing]
                  == [a.id for a in self.profile.accounts])
        except (KeyError, TypeError, AttributeError):
            return None
        return e if ok else None

    def soft_fns(self, clip, report) -> list:
        e = self.entry(clip)
        if e is None:
            return []          # unverified: the gate runs as before F72
        return [(n, lambda n=n: check_compliance(n, e, report, self.known))
                for n in COMPLIANCE_CHECKS]

    def compliance_routing(self, clip, report) -> tuple[dict, dict]:
        """The compliance and routing sections for one clip.

        Unverified (no valid compliance.json entry for this profile and
        cut): the clip's kind is "ai_storytime" when storytime.json lists
        it, else "main" (the text_meme classifier result is unknown, so a
        text meme is routed as main until compliance runs)."""
        # private F71 helpers (compliance.run _kind/_storytime/_route),
        # reused so the gate routes exactly as compliance.json does
        from clipforge.compliance import run as R
        e = self.entry(clip)
        if e is not None:
            # compliance.json's routing as-is (it already applied the
            # casino_unverified block after route()), then the casino guard
            comp = {"status": "verified", "profile": self.profile.name,
                    "kind": e["kind"], "flags": e["flags"],
                    "strikes": e.get("strikes"), "checks": e.get("checks"),
                    "actions": e.get("actions")}
            routing = {"status": "verified", "kind": e["kind"],
                       "flags": e["flags"],
                       "accounts": _casino_guard(self.profile, e["flags"],
                                                 e["routing"])}
        else:
            # fail closed: no casino check, so tiktok stays blocked. The
            # flag goes through compliance.run's _route, which re-applies
            # the block (route() alone would block every account on the
            # unknown flag, or none with the flag filtered out)
            flags = ([R.FLAG_CASINO_UNVERIFIED] if _casino_on(self.profile)
                     else [])
            kind = R._kind(clip.id, None, R._storytime(self.job_dir))
            comp = {"status": "unverified", "reason": R_UNVERIFIED,
                    "profile": self.profile.name, "kind": kind,
                    "flags": flags}
            routing = {"status": "unverified", "kind": kind, "flags": flags,
                       "accounts": _casino_guard(
                           self.profile, flags,
                           R._route(self.profile, flags, kind, clip.hook))}
        if blur_missing(report, e):
            # F73 did not blur what compliance flagged: post nowhere
            routing["accounts"] = [
                {**d, "allowed": False, "reason": R_BLUR_MISSING,
                 "caption": "", "hashtags": []} for d in routing["accounts"]]
            routing["blocked"] = R_BLUR_MISSING
        return comp, routing

    def write_sections(self, clip, cand, report) -> None:
        """Recompute and write the campaign sections on every gate run
        (even when the gate decision is reused): compliance + routing in
        one step, provenance and hook_strength each on their own, so one
        failing never loses another. Never raises."""
        def put(name, value):
            if value is not None and getattr(report, name, None) != value:
                update_section(self.job_dir, clip.id, name, value)
        steps = (("compliance and routing", lambda: [
                    put(n, v) for n, v in zip(
                        ("compliance", "routing"),
                        self.compliance_routing(clip, report))]),
                 ("provenance", lambda: put("provenance",
                                            self.provenance())),
                 ("hook_strength", lambda: put("hook_strength",
                                               self.hook_strength(cand))))
        for label, step in steps:
            try:
                step()
            except Exception:  # noqa: BLE001 - report extras never fail it
                print(f"[gate] could not write the {label} section of "
                      f"clip {clip.id}")
                if label == "compliance and routing":
                    # never leave an old routing in place: block it all
                    try:
                        put("routing", blocked_routing(
                            list(self.profile.accounts), R_ROUTING_FAILED))
                    except Exception:  # noqa: BLE001
                        print(f"[gate] could not block the routing of "
                              f"clip {clip.id}")

    def provenance(self) -> dict | None:
        """Where the job's source came from: intake (F67 provenance.json)
        or a recording (capture_segment.json); None when neither."""
        from clipforge.intake import read_provenance
        rec = read_provenance(self.job_dir)
        if rec is not None:
            keys = ["kind", "channel", "source_id", "item", "sha256",
                    "fetched_at", "campaign"]
            if rec.get("kind") == "youtube":
                keys.append("url")       # public; a Dropbox link never is
            return {"source": "intake", **{k: rec[k] for k in keys
                                           if isinstance(rec.get(k), str)}}
        seg = _segment(self.job_dir)
        if seg is not None:
            return {"source": "recording", "session": seg["session"],
                    "index": seg["index"], "offset_sec": seg["offset_sec"]}
        return None

    def hook_strength(self, cand) -> dict | None:
        """F68's hook_strength of the clip's candidate: the stored total and
        the sub-scores, recomputed the same way (candidates.json keeps only
        the total)."""
        total = getattr(cand, "hook_strength", None)
        if isinstance(total, bool) or not isinstance(total, int):
            return None
        subs = {}
        if self.transcript is not None:
            # private F68 helper (profile_score._Audio), so the sub-scores
            # are computed exactly as highlight computed the total
            from clipforge.highlight import profile_score as P
            if self._audio is None:
                ing = self.manifest.ingest
                self._audio = P._Audio(self.job_dir / (
                    ing.audio_wav if ing is not None else "audio.wav"))
            hints = P.hints_of(self.profile) or {}
            cues = [c for c in hints.get("cue_terms") or []
                    if isinstance(c, str)]
            subs = P.hook_strength(self.transcript, cand.start, cand.end,
                                   cues, self._audio)["sub_scores"]
        return {"total": total, "sub_scores": subs,
                "length_fit": cand.length_fit,
                "base_score": cand.base_score}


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
             mode: str | None = None, force: bool = False,
             profile=None) -> dict:
    """Gate every rendered clip of a job. Returns {clip_id: decision}.
    Idempotent: clips already gated in the same mode are skipped.
    profile: the campaign profile (F72); None reads the job's campaign.json
    snapshot. A job without one gates exactly as before F72."""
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
    if profile is None:
        from clipforge.campaigns.profile import read_job_profile
        profile = read_job_profile(job_dir)
    settings = GateSettings.from_recipe(recipe, profile)
    try:
        transcript = Transcript.load(job_dir / m.transcript_path)
        words = transcript.words
    except Exception:  # noqa: BLE001 - missing input means skipped checks
        transcript, words = None, None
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
    extras = (_CampaignExtras(job_dir, profile, transcript, m)
              if profile is not None else None)
    # a profile job whose profile can no longer be read: its old routing
    # must not stay in place (checked per clip below; a job that never had
    # a profile is untouched)
    snapshot_lost = extras is None and _had_profile(job_dir)
    for clip in order:
        report = load_report(job_dir, clip.id)
        cand = cands.get(clip.candidate_id)
        if extras is not None:
            # every run, before the gate section: compliance.json, the
            # profile or value_adds may have changed since the last gate
            extras.write_sections(clip, cand, report)
        else:
            old = getattr(report, "routing", None)
            if snapshot_lost or old is not None:
                accounts = (old.get("accounts") if isinstance(old, dict)
                            else None)
                blocked = blocked_routing(accounts, R_PROFILE_UNREADABLE)
                if old != blocked:
                    try:
                        update_section(job_dir, clip.id, "routing", blocked)
                    except Exception:  # noqa: BLE001 - never fails the gate
                        print(f"[gate] could not block the routing of "
                              f"clip {clip.id}")
        prev =report.gate if isinstance(getattr(report, "gate", None),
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
        if extras is not None:
            soft = extras.soft_fns(clip, report) + soft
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
    "blocklist_hit": "blocked word in captions",
    "brand_present": "brand missing", "storytime_tail": "no real ending",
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
