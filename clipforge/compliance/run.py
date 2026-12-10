"""
Compliance pre-pass (F71): one compliance.json per job, before render.

    compliance_job(job_dir, profile, ocr=None, classifier=None, *,
                   clip_kinds=None, tail_sec=2.5, frames=extract_frames,
                   force=False) -> dict | None

Runs only when the job has a campaign profile (profile None: nothing is
written, None is returned). Reads refined.json (required), transcript.json,
the proxy video, renders/clip_NNN.edit.json and storytime.json (optional).
It never deletes or changes anything else: F72 (gate), F73 (blur in
render) and F74 (pipeline wiring) act on what it writes.

Order per clip is fail-fast:
  light (text only, cheap): brand_spoken, blocklist, text_meme
  deep (frames + OCR), only for a clip the light checks have not already
  put at max_strikes (profile gate.max_strikes, default 2):
      brand_onscreen   OCR on the brand window (2 fps), only when the brand
                       was not spoken
      storytime_tail   ai_storytime clips only
  always (routing safety, even at max strikes), when OCR is available:
      casino_terms     OCR on the whole clip (1 fps): profile casino names,
                       plus links and promo codes when the profile enables
                       those patterns (never the campaign's own brand)
  summary: brand_present (spoken or on screen)

compliance.json, schema_version 1 (stable; F72/F73/F74 read it):

  {"schema_version": 1,
   "inputs_hash":  sha256 of refined.json, transcript.json, storytime.json,
                   edit.json captions (and segments of storytime clips),
                   the profile snapshot, the engine names and OCR
                   availability, the proxy's size + mtime, storytime
                   videos' sha256, clip kinds, tail_sec and source size,
   "profile": "<name>", "profile_hash": sha256 of the profile snapshot,
   "engines": {"ocr": "<name>", "classifier": "<name>"},
   "max_strikes": int, "tail_sec": float,
   "source_size": [w, h] | null,          # normalized video pixels
   "clips": [{
      "id": int, "start": s, "end": s,    # refined clip, absolute seconds
      "kind": "main" | "ai_storytime" | "text_meme",
      "flags": [casino_footage | text_meme | ai_storytime ...],
      "strikes": int,                     # checks with strike: true
      "at_max_strikes": bool,             # true: deep checks were skipped
      "profile_hash": str,
      "checks": [{"name", "stage": light|deep, "result": pass|fail|skipped,
                  "reason": fixed sentence, "value": obj|null,
                  "strike": bool}, ...],  # always all 7, in CHECK_ORDER
      "actions": [
        {"type": "add_brand_overlay", "text": str, "within_sec": s,
         "applicable": bool},             # not applicable -> strike
        {"type": "blur_boxes", "boxes": [{"t0": s, "t1": s,
         "box": [x, y, w, h] (0..1 of the frame),
         "box_px": [x, y, w, h] (source pixels, when source_size known)}]}],
      "routing": [RouteDecision.to_json() per profile account]}]}

Strikes: blocklist fail, storytime_tail fail, and brand_present fail only
when the overlay cannot be drawn (Diego's O3: a soft strike, never a hard
fail). casino_terms and text_meme results are flags, never strikes.
casino_unverified: the profile has casino_terms but the casino check was
skipped (OCR off, no proxy, engine failure). It fails closed: every account
on a casino-blocked platform (tiktok) is blocked with the reason "casino
check skipped"; other accounts route as usual.

Skipped is never a strike: missing transcript, no proxy, OCR off or not
installed (F70 OCRUnavailable) or a failing engine all give "skipped" with
a fixed reason, never an exception.

Kind: clip_kinds[id] when given, else "ai_storytime" when storytime.json
lists the clip, else "main"; a main clip whose caption is a text meme
becomes "text_meme". Routing is F66's route(), never reimplemented.

Real footage in AI storytime clips. ClipForge never makes synthetic
footage, so a storytime clip that is a plain ClipForge cut is skipped with
"no synthetic footage". An externally made clip is marked in the job's
storytime.json:

  {"version": 1, "clips": {"<id>": {
      "video": "<path relative to the job dir>",      # optional
      "segments": [{"start": s, "end": s, "real": bool}]}}}  # optional

segments are clip-relative seconds (they may also sit under "segments" in
renders/clip_NNN.edit.json; junk ones give "skipped"); the tail passes when
real segments cover the last tail_sec of the clip's real length (its video,
else the refined cut). Without segments, the last tail_sec of `video` is
sampled, bars cropped off, and every frame must match a proxy frame from
a window around the clip's source times, cut to the clip's aspect at a few
positions (perceptual hash; flat frames never match). A match passes; no
match is "skipped" (not confirmed), never a fail or a strike.

Idempotent: a valid compliance.json with the same inputs_hash is returned
unchanged; a junk or stale one is recomputed. Written atomically under the
job lock, then read back and verified.
"""
from __future__ import annotations

import hashlib
import json
import logging
import uuid
from pathlib import Path

from clipforge.campaigns.profile import ACCOUNT_KINDS, FLAGS, Profile
from clipforge.campaigns.routing import CASINO_BLOCKED_PLATFORMS, route
from clipforge.common.manifest import Manifest
from clipforge.compliance import checks as C
from clipforge.compliance.engines import (
    OCR_FAILED, OCR_NOT_INSTALLED, OCR_OFF, SAMPLE_FAILED, OCRUnavailable,
    _ocr_item, extract_frames, get_classifier, get_ocr,
)
from clipforge.refine.refine import RefinedSet
from clipforge.review.store import job_lock, replace_with_retry
from clipforge.transcribe.schema import Transcript

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
FILE_NAME = "compliance.json"
STORYTIME_FILE = "storytime.json"
BRAND_FPS = 2.0
CASINO_FPS = 1.0
TAIL_FPS = 2.0
PROXY_HASH_FPS = 2.0
WINDOW_PAD_SEC = 60.0   # proxy searched this far around the clip's times
ACTION_OVERLAY = "add_brand_overlay"
ACTION_BLUR = "blur_boxes"
FLAG_CASINO, FLAG_MEME, FLAG_STORY = ("casino_footage", "text_meme",
                                      "ai_storytime")
FLAG_CASINO_UNVERIFIED = "casino_unverified"
R_CASINO_UNVERIFIED = "casino check skipped"

NO_CLIPS = ("Compliance needs the refined clips, and refined.json could "
            "not be read.")
WRITE_FAILED = "compliance.json could not be written."
_ENGINE_REASONS = (OCR_OFF, OCR_NOT_INSTALLED, OCR_FAILED, SAMPLE_FAILED)


class ComplianceError(Exception):
    """A fixed, page-safe sentence."""


# ------------------------------------------------------------------ inputs

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha(p: Path | None) -> str | None:
    """sha256 of a file, read in chunks (videos too); None if missing."""
    if p is None:
        return None
    h = hashlib.sha256()
    try:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode("ascii")


def profile_hash(profile: Profile) -> str:
    return _sha(_canon(profile.to_json()))


def _read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None


def _storytime(job_dir: Path) -> dict[int, dict]:
    data = _read_json(job_dir / STORYTIME_FILE)
    clips = data.get("clips") if isinstance(data, dict) else None
    out = {}
    if isinstance(clips, dict):
        for k, v in clips.items():
            if isinstance(k, str) and k.isdigit() and isinstance(v, dict):
                out[int(k)] = v
    return out


def _edit_raw(job_dir: Path, clip_id: int):
    data = _read_json(job_dir / "renders" / f"clip_{clip_id:03d}.edit.json")
    return data if isinstance(data, dict) else {}


def _inside(job_dir: Path, rel) -> Path | None:
    """A relative path that stays inside the job dir, else None."""
    if not isinstance(rel, str) or not rel.strip():
        return None
    try:
        root = job_dir.resolve()
        p = (job_dir / rel).resolve()
        p.relative_to(root)
    except (OSError, ValueError):
        return None
    return p


def _kind(clip_id: int, clip_kinds, story: dict) -> str:
    if isinstance(clip_kinds, dict):
        k = clip_kinds.get(clip_id)
        if isinstance(k, str) and k.strip().lower() in ACCOUNT_KINDS:
            return k.strip().lower()
    return FLAG_STORY if clip_id in story else "main"


def _preset(profile: Profile):
    cp = profile.caption_preset
    if not cp:
        return None
    from clipforge.render.headline import make_preset
    brand = cp.get("brand_text") or (profile.required_overlay.text
                                     if profile.required_overlay else "")
    try:
        return make_preset(cp["base"], label=cp["label"], brand_text=brand,
                           accent_color=cp.get("accent_color", "#FFFFFF"),
                           headline_template=cp.get("headline_template"))
    except (ValueError, KeyError):
        return None


def _planned_headline(preset, words, clip) -> str:
    if preset is None:
        return ""
    from clipforge.render.headline import headline_text
    try:
        return headline_text(preset, words or [], clip.start, clip.end,
                             clip.hook)
    except Exception:  # noqa: BLE001 - a headline problem is not ours
        return ""


# ----------------------------------------------------------------- OCR run

class _Deep:
    """Frames + OCR for one job; caches the proxy hashes."""

    def __init__(self, job_dir: Path, proxy: Path | None, ocr, frames,
                 source_duration: float):
        self.job_dir, self.proxy, self.ocr = job_dir, proxy, ocr
        self.frames, self.source_duration = frames, source_duration

    def read(self, start: float, end: float, fps: float):
        """(items, None) or (None, fixed skip reason)."""
        if not self.ocr.available:
            return None, (self.ocr.unavailable_reason
                          if self.ocr.unavailable_reason in _ENGINE_REASONS
                          else C.R_OCR_FAILED)
        if self.proxy is None or not self.proxy.exists():
            return None, C.R_NO_PROXY
        if end <= start:
            return [], None
        try:
            with self.frames(self.proxy, start, end, fps, self.job_dir) as fr:
                raw = self.ocr.read(fr)
        except OCRUnavailable as exc:
            msg = str(exc)
            return None, msg if msg in _ENGINE_REASONS else C.R_OCR_FAILED
        except RuntimeError as exc:
            return None, (SAMPLE_FAILED if str(exc) == SAMPLE_FAILED
                          else C.R_OCR_FAILED)
        except Exception as exc:  # noqa: BLE001 - never crash the job
            log.warning("compliance: OCR failed (%s)", type(exc).__name__)
            return None, C.R_OCR_FAILED
        items = [it for it in (_ocr_item(r) for r in (raw or [])) if it]
        return items, None

    def _frames(self, video: Path, start: float, end: float, fps: float):
        import cv2
        with self.frames(video, start, end, fps, self.job_dir) as fr:
            return [img for f in fr
                    if (img := cv2.imread(str(f.path))) is not None]

    def tail_matches(self, video: Path, dur: float, tail: float,
                     clip) -> bool:
        """Every tail frame of `video` (cropped to its content area, so
        letterbox bars go) matches a proxy frame near the clip's source
        times, cut to the same aspect at a few horizontal positions (a
        vertical clip is a crop of the wide source)."""
        tails = [C.content_area(img) for img in
                 self._frames(video, dur - tail, dur, TAIL_FPS)]
        tails = [t for t in tails if t is not None]
        if not tails:
            return False
        h, w = tails[0].shape[:2]
        aspect = w / h
        lo = max(0.0, clip.start - WINDOW_PAD_SEC)
        hi = min(self.source_duration, clip.end + WINDOW_PAD_SEC)
        if hi <= lo:
            return False
        source = [C.dhash(crop) for img in
                  self._frames(self.proxy, lo, hi, PROXY_HASH_FPS)
                  for crop in C.aspect_crops(img, aspect)]
        return C.hash_matches([C.dhash(t) for t in tails], source)


def _video_duration(p: Path) -> float | None:
    from clipforge.ingest.ingest import probe
    try:
        d = float(probe(p).get("format", {}).get("duration"))
    except Exception:  # noqa: BLE001 - unreadable is "skipped"
        return None
    return d if d > 0 else None


def _storytime_tail(job_dir: Path, clip, kind: str, story: dict,
                    deep: _Deep, tail: float) -> C.Check:
    name, stage = C.STORYTIME_TAIL, C.DEEP
    if kind != FLAG_STORY:
        return C.skipped(name, stage, C.R_NOT_STORYTIME)
    entry = story.get(clip.id, {})
    edit = _edit_raw(job_dir, clip.id)
    raw_segs = entry["segments"] if "segments" in entry \
        else edit.get("segments")
    video = _inside(job_dir, entry.get("video")) if "video" in entry \
        else None
    if raw_segs is not None:
        segs = C.parse_segments(raw_segs)
        if segs is None:
            return C.skipped(name, stage, C.R_SEGMENTS_INVALID)
        # the clip's real length: its own video, else the refined cut
        dur = (_video_duration(video) if video is not None
               and video.is_file() else None) or (clip.end - clip.start)
        return C.check_tail_segments(segs, dur, tail)
    if "video" not in entry:
        return C.skipped(name, stage, C.R_NO_SYNTHETIC)
    if video is None or not video.is_file():
        return C.skipped(name, stage, C.R_NO_CLIP_VIDEO)
    if deep.proxy is None or not deep.proxy.exists():
        return C.skipped(name, stage, C.R_NO_PROXY)
    dur = _video_duration(video)
    if dur is None:
        return C.skipped(name, stage, SAMPLE_FAILED)
    value = {"tail_sec": tail, "method": "perceptual_hash"}
    if dur < tail:
        return C.Check(name, stage, "fail", C.R_TAIL_TOO_SHORT, value, True)
    try:
        ok = deep.tail_matches(video, dur, tail, clip)
    except Exception as exc:  # noqa: BLE001 - ffmpeg/cv2 problems: skipped
        log.warning("compliance: tail frames failed (%s)", type(exc).__name__)
        return C.skipped(name, stage, SAMPLE_FAILED)
    if ok:
        return C.Check(name, stage, "pass", C.R_TAIL_REAL, value)
    # a hash miss proves nothing (re-encode, overlay, zoom): never a fail
    return C.Check(name, stage, "skipped", C.R_TAIL_UNCONFIRMED, value)


# -------------------------------------------------------------- one clip

def _clip_entry(job_dir, clip, profile, ocr_deep, classifier, words_all,
                story, kind, max_strikes, tail, phash, preset, source_size):
    overlay = profile.required_overlay
    words = None
    if words_all is not None:
        words = [w for w in words_all
                 if clip.start <= (w.start + w.end) / 2 < clip.end]
    spoken = " ".join(w.w for w in words or [] if isinstance(w.w, str))
    headline = _planned_headline(preset, words_all, clip)
    edit_caps = _edit_raw(job_dir, clip.id).get("captions")
    texts = [spoken, clip.hook, headline] + [
        c.get("text") for c in (edit_caps if isinstance(edit_caps, list)
                                else []) if isinstance(c, dict)]
    brand = C.brand_names(overlay, (profile.caption_preset or {})
                          .get("brand_text"))

    # light: text only
    spoken_c = C.check_brand_spoken(words_all, clip.start, overlay,
                                     clip.end)
    block_c = C.check_blocklist(texts, profile.caption_blocklist)
    meme_c = C.check_text_meme(classifier, clip.hook or headline,
                               spoken, brand)
    light = [spoken_c, block_c, meme_c]
    at_max = sum(c.strike for c in light) >= max_strikes

    # deep: frames + OCR, only for a clip that can still be kept
    hits: list[dict] = []
    brand_items: list[dict] = []
    if at_max:
        onscreen_c = C.skipped(C.BRAND_ONSCREEN, C.DEEP, C.R_DOOMED)
        tail_c = C.skipped(C.STORYTIME_TAIL, C.DEEP, C.R_DOOMED)
    else:
        if overlay is None:
            onscreen_c = C.skipped(C.BRAND_ONSCREEN, C.DEEP, C.R_NO_OVERLAY)
        elif spoken_c.result == "pass":
            onscreen_c = C.skipped(C.BRAND_ONSCREEN, C.DEEP,
                                   C.R_ALREADY_SPOKEN)
        else:
            items, why = ocr_deep.read(
                clip.start, min(clip.end, clip.start + overlay.within_sec),
                BRAND_FPS)
            if items is None:
                onscreen_c = C.skipped(C.BRAND_ONSCREEN, C.DEEP, why)
            else:
                brand_items = items
                onscreen_c = C.check_brand_onscreen(items, overlay)
        tail_c = _storytime_tail(job_dir, clip, kind, story, ocr_deep, tail)
    # casino runs even at max strikes: it decides routing, not deletion,
    # and a clip the gate keeps in shadow mode must still be routed safely
    ct = profile.casino_terms
    casino_on = bool(ct and (ct.get("names") or ct.get("url_pattern")
                             or ct.get("promo_code_pattern")))
    if not casino_on:
        casino_c = C.skipped(C.CASINO_TERMS, C.DEEP, C.R_NO_CASINO_TERMS)
    else:
        items, why = ocr_deep.read(clip.start, clip.end, CASINO_FPS)
        if items is None:
            casino_c = C.skipped(C.CASINO_TERMS, C.DEEP, why)
        else:
            casino_c, hits = C.check_casino(items + brand_items, ct, brand)

    # summary: brand present, else the overlay action
    actions: list[dict] = []
    if overlay is None:
        present_c = C.skipped(C.BRAND_PRESENT, C.DEEP, C.R_NO_OVERLAY)
    elif "pass" in (spoken_c.result, onscreen_c.result):
        present_c = C.Check(C.BRAND_PRESENT, C.DEEP, "pass",
                            C.R_BRAND_PRESENT)
    else:
        ok = C.overlay_applicable(overlay)
        present_c = C.Check(C.BRAND_PRESENT, C.DEEP, "fail",
                            C.R_BRAND_OVERLAY if ok else C.R_BRAND_NO_OVERLAY,
                            strike=not ok)
        actions.append({"type": ACTION_OVERLAY, "text": overlay.text,
                        "within_sec": overlay.within_sec, "applicable": ok})
    if hits:
        actions.append({"type": ACTION_BLUR, "boxes": C.blur_boxes(
            hits, 1.0 / CASINO_FPS, source_size)})

    flags = []
    if casino_c.result == "fail":
        flags.append(FLAG_CASINO)
    elif casino_on and casino_c.result == "skipped":
        flags.append(FLAG_CASINO_UNVERIFIED)
    if meme_c.result == "fail":
        flags.append(FLAG_MEME)
        if kind == "main":
            kind = FLAG_MEME
    if kind == FLAG_STORY:
        flags.append(FLAG_STORY)
    all_checks = [spoken_c, block_c, meme_c, onscreen_c, casino_c, tail_c,
                  present_c]
    return {
        "id": clip.id, "start": clip.start, "end": clip.end, "kind": kind,
        "flags": flags, "strikes": sum(c.strike for c in all_checks),
        "at_max_strikes": at_max, "profile_hash": phash,
        "checks": [c.to_json() for c in all_checks],
        "actions": actions,
        "routing": _route(profile, flags, kind, clip.hook),
    }


def _route(profile: Profile, flags: list[str], kind: str,
           caption: str) -> list[dict]:
    """F66 route(). casino_unverified (the casino check could not run) fails
    closed: route() applies it when its vocabulary knows the flag; until
    then every account on a casino-blocked platform (F66's list) is
    blocked here with the fixed reason, the rest routed as usual."""
    if FLAG_CASINO_UNVERIFIED in FLAGS or FLAG_CASINO_UNVERIFIED not in flags:
        return [d.to_json() for d in route(profile, flags, kind, caption)]
    known = [f for f in flags if f != FLAG_CASINO_UNVERIFIED]
    out = []
    for d in route(profile, known, kind, caption):
        j = d.to_json()
        if d.platform in CASINO_BLOCKED_PLATFORMS:
            j.update(allowed=False, reason=R_CASINO_UNVERIFIED, caption="",
                     hashtags=[])
        out.append(j)
    return out


# ------------------------------------------------------------- the stage

def compliance_path(job_dir: Path) -> Path:
    return Path(job_dir) / FILE_NAME


def is_valid(data, inputs_hash: str | None = None,
             clip_ids: list[int] | None = None) -> bool:
    """A compliance.json this version wrote (and, when given, for these
    inputs and clips). Never raises."""
    try:
        if not isinstance(data, dict) \
                or data.get("schema_version") != SCHEMA_VERSION \
                or not isinstance(data.get("clips"), list):
            return False
        if inputs_hash is not None and data.get("inputs_hash") != inputs_hash:
            return False
        ids = [c["id"] for c in data["clips"]]
        if clip_ids is not None and ids != clip_ids:
            return False
        for c in data["clips"]:
            names = [k["name"] for k in c["checks"]]
            if names != list(C.CHECK_ORDER) or any(
                    k["result"] not in C.RESULTS for k in c["checks"]):
                return False
            if not isinstance(c["flags"], list) \
                    or not isinstance(c["actions"], list):
                return False
        return True
    except (KeyError, TypeError):
        return False


def load_compliance(job_dir: Path) -> dict | None:
    """The job's compliance.json when valid, else None (never raises)."""
    data = _read_json(compliance_path(job_dir))
    return data if is_valid(data) else None


def _write(job_dir: Path, data: dict) -> None:
    dest = compliance_path(job_dir)
    tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    text = json.dumps(data, indent=2, ensure_ascii=False)
    try:
        with job_lock(job_dir):
            tmp.write_text(text, encoding="utf-8", newline="\n")
            replace_with_retry(tmp, dest)
    except OSError:
        tmp.unlink(missing_ok=True)
        log.error("compliance: %s could not be written", FILE_NAME)
        raise ComplianceError(WRITE_FAILED) from None
    back = _read_json(dest)
    if back != json.loads(text) or not is_valid(
            back, data["inputs_hash"], [c["id"] for c in data["clips"]]):
        raise ComplianceError(WRITE_FAILED)


def compliance_job(job_dir, profile: Profile | None, ocr=None,
                   classifier=None, *, clip_kinds: dict | None = None,
                   tail_sec: float = C.STORYTIME_TAIL_SEC,
                   frames=extract_frames, force: bool = False
                   ) -> dict | None:
    """Write (or reuse) compliance.json; see the module docstring.
    ocr/classifier None use the F70 factories (CLIPFORGE_OCR,
    CLIPFORGE_CLASSIFIER). Raises ComplianceError (fixed sentence) only
    when refined.json is unreadable or the file cannot be written."""
    if profile is None:
        return None
    job_dir = Path(job_dir)
    ocr = get_ocr() if ocr is None else ocr
    classifier = get_classifier() if classifier is None else classifier
    try:
        m = Manifest.load(job_dir)
    except Exception:  # noqa: BLE001 - defaults below
        m = None
    refined_p = job_dir / ((m and m.refined_path) or "refined.json")
    try:
        rs = RefinedSet.load(refined_p)
    except Exception:  # noqa: BLE001 - pydantic/OS errors
        raise ComplianceError(NO_CLIPS) from None
    transcript_p = job_dir / ((m and m.transcript_path) or "transcript.json")
    try:
        transcript = Transcript.load(transcript_p)
    except Exception:  # noqa: BLE001 - missing transcript: checks skipped
        transcript = None
    proxy = (job_dir / m.ingest.proxy_video) if m and m.ingest else None
    try:
        st = proxy.stat() if proxy is not None else None
        proxy_id = [st.st_size, st.st_mtime_ns] if st else None
    except OSError:
        proxy_id = None
    source_size = ([m.ingest.normalized_width, m.ingest.normalized_height]
                   if m and m.ingest else None)
    story = _storytime(job_dir)
    kinds = {c.id: _kind(c.id, clip_kinds, story) for c in rs.clips}
    max_strikes = int((profile.gate or {}).get("max_strikes", 2))
    phash = profile_hash(profile)
    engines = {"ocr": getattr(ocr, "name", type(ocr).__name__),
               "classifier": getattr(classifier, "name",
                                     type(classifier).__name__)}
    inputs_hash = _sha(_canon({
        "schema_version": SCHEMA_VERSION,
        "refined": _file_sha(refined_p),
        "transcript": _file_sha(transcript_p) if transcript else None,
        "storytime": _file_sha(job_dir / STORYTIME_FILE),
        "edit_segments": {str(i): _edit_raw(job_dir, i).get("segments")
                          for i, k in kinds.items() if k == FLAG_STORY},
        "edit_captions": {str(c.id): _edit_raw(job_dir, c.id).get("captions")
                          for c in rs.clips},
        "profile": phash, "engines": engines,
        "ocr_state": [bool(ocr.available), ocr.unavailable_reason or ""],
        "proxy": proxy_id,
        "storytime_videos": {
            str(i): _file_sha(_inside(job_dir, e.get("video")))
            for i, e in story.items() if "video" in e},
        "kinds": {str(i): k for i, k in kinds.items()},
        "tail_sec": tail_sec, "source_size": source_size,
    }))
    ids = [c.id for c in rs.clips]
    if not force:
        existing = _read_json(compliance_path(job_dir))
        if is_valid(existing, inputs_hash, ids):
            return existing

    deep = _Deep(job_dir, proxy, ocr, frames, rs.source_duration_sec)
    preset = _preset(profile)
    words_all = transcript.words if transcript is not None else None
    clips = [_clip_entry(job_dir, c, profile, deep, classifier, words_all,
                         story, kinds[c.id], max_strikes, tail_sec, phash,
                         preset, source_size) for c in rs.clips]
    data = {"schema_version": SCHEMA_VERSION, "inputs_hash": inputs_hash,
            "profile": profile.name, "profile_hash": phash,
            "engines": engines, "max_strikes": max_strikes,
            "tail_sec": tail_sec, "source_size": source_size, "clips": clips}
    _write(job_dir, data)
    return data


__all__ = ["ComplianceError", "compliance_job", "compliance_path",
           "is_valid", "load_compliance", "profile_hash"]
