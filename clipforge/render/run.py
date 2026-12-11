"""
Module 6 — Captioning & rendering stage runner.

Requires REFRAMED. For each refined clip: build captions from the
transcript, load its crop path, render renders/clip_<id>.mp4, verify it,
and write a QA contact sheet. Advances manifest to RENDERED.
"""
from __future__ import annotations

import dataclasses
import sys
from datetime import datetime, timezone
from pathlib import Path

from clipforge.common.manifest import Manifest, Stage
from clipforge.refine.refine import RefinedSet
from clipforge.reframe.detect import CropPath
from clipforge.render.captions import CaptionStyle, group_words, to_ass
from clipforge.render.headline import (
    BRAND_MAX_CHARS, HeadlinePreset, build_headline_ass,
)
from clipforge.campaigns import DISCLOSURE_MAX_CHARS
from clipforge.render.overlays import (
    END_CARD_MAX_SEC, OverlayConfig, ZoomSpec, build_overlay_ass,
    context_event, sanitize_text, valid_rel_time,
)
from clipforge.render.render import (
    RenderError, blur_filter, finite_number, make_contact_sheet,
    plan_blur_boxes, render_clip, verify_render,
)
from clipforge.audio.layer import AudioLayerConfig
from clipforge.transcribe.schema import Transcript


_TIMES = ("trigger_t", "reaction_peak_t", "payoff_end_t")


def _num(v) -> bool:
    """Finite real number; a huge int (hand-edited profile) is not one."""
    return finite_number(v)


def _pick_time(own, cand, start: float, end: float):
    """(value, seen). The refined clip's own value wins when it is a finite
    number inside the clip. When it is None/absent/out of range, the
    candidate's value is used only if finite and strictly inside the clip.
    `seen` says some source had a value, i.e. a miss means 'outside'."""
    if _num(own) and start <= own <= end:
        return float(own), True
    if _num(cand) and start < cand < end:
        return float(cand), True
    return None, own is not None or cand is not None


def _v2_fields(job_dir: Path, m: Manifest, rs: RefinedSet) -> dict[int, dict]:
    """Per refined clip: the optional highlight v2 fields (absolute times),
    resolved as in _pick_time. Unreadable or v1 files give no fields."""
    cands = {}
    try:
        if m.candidates_path:
            from clipforge.highlight.schema import CandidateSet
            cs = CandidateSet.load(job_dir / m.candidates_path)
            cands = {c.id: c for c in cs.candidates}
    except Exception:  # noqa: BLE001 - extras are best-effort
        cands = {}
    out = {}
    for clip in rs.clips:
        src = cands.get(clip.candidate_id)
        f = {}
        for name in _TIMES:
            f[name], f[name + "_seen"] = _pick_time(
                getattr(clip, name, None), getattr(src, name, None),
                clip.start, clip.end)
        own = getattr(clip, "context_setup", None)
        f["context_setup"] = (own if own is not None
                              else getattr(src, "context_setup", None))
        out[clip.id] = f
    return out


def _plan_extras(clip, fields: dict, cfg: OverlayConfig, renders: Path,
                 headline: bool = False):
    """Decide the value-adds for one clip. Returns (zoom, overlay_ass_path,
    end_card_sec, entries) where entries are the report value_adds rows
    (without captions); overlay_ass_path is None when nothing is drawn.
    `headline` (F69): the headline bar owns the top of the frame, so the
    context overlay is skipped."""
    dur = clip.end - clip.start
    entries, events, zoom = [], [], None

    ev = None
    if headline:
        reason = "the headline bar uses the top of the frame"
    elif not cfg.context_overlay:
        reason = "disabled by CLIPFORGE_CONTEXT_OVERLAY"
    else:
        ev = context_event(fields.get("context_setup"), dur)
        reason = "" if ev else "no context_setup from highlight"
    if ev:
        events.append((ev[0], ev[1], "Ctx", ev[2]))
        entries.append({"name": "context_overlay", "applied": True,
                        "reason": "context_setup shown at the top",
                        "start": ev[0], "end": ev[1], "text": ev[2]})
    else:
        entries.append({"name": "context_overlay", "applied": False,
                        "reason": reason})

    peak = None
    if not cfg.punch_in:
        reason = "disabled by CLIPFORGE_PUNCH_IN"
    else:
        raw = fields.get("reaction_peak_t")
        peak = valid_rel_time(None if raw is None else raw - clip.start, dur)
        reason = ("" if peak is not None else
                  "reaction_peak_t outside the clip"
                  if fields.get("reaction_peak_t_seen")
                  else "no reaction_peak_t from highlight")
    if peak is not None:
        zoom = ZoomSpec(peak_t=peak)
        entries.append({"name": "punch_in", "applied": True,
                        "reason": "zoom on the reaction peak, follows the "
                                  "tracked crop", "peak_t": round(peak, 3)})
    else:
        entries.append({"name": "punch_in", "applied": False,
                        "reason": reason})

    card = 0.0
    if cfg.end_card:
        card = cfg.end_card_sec
        events.append((dur, dur + card, "Card", cfg.end_card_text))
        entries.append({"name": "end_card", "applied": True,
                        "reason": "end card appended",
                        "start": round(dur, 3), "end": round(dur + card, 3)})
    else:
        entries.append({"name": "end_card", "applied": False,
                        "reason": "disabled (set CLIPFORGE_END_CARD=1)"})

    ass = renders / f"clip_{clip.id:03d}.overlay.ass"
    if not events:
        ass.unlink(missing_ok=True)      # stale file from an earlier render
        ass = None
    else:
        ass.write_text(build_overlay_ass(events), encoding="utf-8",
                       newline="\n")
    return zoom, ass, card, entries


def _brand_overlay(value) -> tuple[str, float] | None:
    """(sanitised text, seconds) from a brand_overlay argument, or None
    when it is not a non-empty text and a finite number of seconds > 0."""
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        return None
    text, sec = value
    text = sanitize_text(text, BRAND_MAX_CHARS)
    if not text or not _num(sec) or sec <= 0:
        return None
    return text, float(sec)


def _record_value_adds(job_dir: Path, clip_id: int, entries: list) -> None:
    _record(job_dir, clip_id, "value_adds", entries)


def _record(job_dir: Path, clip_id: int, section: str, value) -> None:
    try:
        from clipforge.quality.report import update_section
        update_section(job_dir, clip_id, section, value)
    except Exception:  # noqa: BLE001 - a report must not fail a render
        print(f"clip {clip_id}: {section} report could not be written",
              file=sys.stderr)


_CUT_TOLERANCE = 0.05     # s: compliance clip vs refined clip times
COMPLIANCE_MISSING = "compliance missing"


def _blur_entry(required: bool, applied: bool, reason: str, **kw) -> dict:
    """A logo_blur value_adds row. `required`: compliance flagged boxes
    for this clip, or could not say (junk, stale or missing file, rejected
    boxes, a fallback render). F72's gate blocks on required and not
    applied."""
    return {"name": "logo_blur", "required": required, "applied": applied,
            "reason": reason, **kw}


def _casino_profile(job_dir: Path) -> bool:
    """The job's campaign profile snapshot checks casino terms."""
    from clipforge.campaigns.profile import read_job_profile
    profile = read_job_profile(job_dir)
    return bool(profile is not None and profile.casino_terms)


def plan_blur(job_dir: Path, clip, src_w: int, src_h: int,
              window: tuple[float, float] | None = None):
    """F73: (blur_vf or None, logo_blur row or None) for one refined clip,
    from the job's compliance.json (F71). `window` (F64 hand edits) is the
    (start, end) of one kept piece in absolute source seconds; default the
    clip. No file and no casino-checking campaign profile: (None, None),
    the render is unchanged. Never raises."""
    job_dir = Path(job_dir)
    a, b = window if window is not None else (clip.start, clip.end)
    try:
        from clipforge.compliance.run import FILE_NAME, load_compliance
        if not (job_dir / FILE_NAME).exists():
            if _casino_profile(job_dir):
                return None, _blur_entry(True, False, COMPLIANCE_MISSING)
            return None, None
        data = load_compliance(job_dir)
        if data is None:
            return None, _blur_entry(True, False, "compliance.json is "
                                     "unreadable or invalid; nothing blurred")
        entry = next((c for c in data["clips"] if isinstance(c, dict)
                      and not isinstance(c.get("id"), bool)
                      and c.get("id") == clip.id), None)
        if entry is None:
            return None, _blur_entry(True, False, "no compliance entry for "
                                     "this clip; nothing blurred")
        s, e = entry.get("start"), entry.get("end")
        if not (_num(s) and _num(e)
                and abs(s - clip.start) <= _CUT_TOLERANCE
                and abs(e - clip.end) <= _CUT_TOLERANCE):
            return None, _blur_entry(True, False, "compliance.json is for "
                                     "another cut of this clip; nothing "
                                     "blurred")
        outside = (a < s - _CUT_TOLERANCE or b > e + _CUT_TOLERANCE)
        raw, skipped = [], 0
        for act in entry.get("actions") or []:
            if isinstance(act, dict) and act.get("type") == "blur_boxes":
                if isinstance(act.get("boxes"), list):
                    raw.extend(act["boxes"])
                else:
                    skipped += 1
        boxes, junk = plan_blur_boxes(raw, src_w, src_h, a, b - a)
        skipped += junk
        vf = blur_filter(boxes)
        extra = {"boxes": len(boxes), "flagged": len(raw),
                 "skipped": skipped}
        if outside:
            return vf, _blur_entry(True, False, "the edit reaches outside "
                                   "the clip compliance checked", **extra)
        if skipped:
            return vf, _blur_entry(True, False, "some flagged boxes could "
                                   "not be read; the rest are blurred",
                                   **extra)
        if not boxes:
            return None, _blur_entry(False, False, "no boxes flagged for "
                                     "this clip", **extra)
        return vf, _blur_entry(True, True, "compliance boxes blurred on the "
                               "source frame", **extra)
    except Exception:  # noqa: BLE001 - a bad file must not fail a render
        return None, _blur_entry(True, False, "blur could not be planned; "
                                 "nothing blurred")


def blur_fallback_row(row: dict) -> dict:
    """The logo_blur row after a render that had to drop the blur."""
    return {**row, "required": True, "applied": False, "boxes": 0,
            "reason": "the blurred render failed; rendered without blur"}


def _plan_audio(clip, fields: dict, entries: list, card: float,
                cfg: AudioLayerConfig, lib, norm: Path, words, key: str,
                renders: Path):
    """Build the F48 audio layer for one clip. Returns (layer_path or None,
    report section). The beats come from the value-adds actually planned,
    so a sound never marks something that isn't on screen."""
    from clipforge.audio.layer import (
        Beats, build_layer, decode_audio, speech_spans, write_layer,
    )
    dur = clip.end - clip.start
    va = {e["name"]: e for e in entries}
    raw = fields.get("reaction_peak_t")
    peak = valid_rel_time(None if raw is None else raw - clip.start, dur)
    ov = va.get("context_overlay", {})
    beats = Beats(
        duration=dur, total=dur + card, reaction_peak_t=peak,
        zoom_applied=bool(va.get("punch_in", {}).get("applied")),
        overlay_t=ov.get("start") if ov.get("applied") else None,
        end_card_t=dur if card > 0 else None)
    original = decode_audio(norm, clip.start, dur)
    spans = speech_spans(words, clip.start, clip.end)
    layer, rep = build_layer(original, dur + card, beats, spans, cfg, lib,
                             key)
    if layer is None:
        return None, rep
    path = renders / f"clip_{clip.id:03d}.layer.f32"
    write_layer(path, layer)
    return path, rep


def render_job(job_dir: str | Path, force: bool = False,
               captions: bool = True,
               style: CaptionStyle | None = None,
               contact_sheets: bool = True,
               overlays: OverlayConfig | None = None,
               audio: AudioLayerConfig | None = None,
               layout=None, disclosure: str | None = None,
               caption_preset: HeadlinePreset | None = None,
               brand_overlay: tuple[str, float] | None = None) -> Manifest:
    """`layout` (F56) is a clipforge.layout.LayoutChoice: with a layout the
    clips are stacked (facecam over gameplay) and captions sit on the seam;
    without one (or None) they use the face-tracked crop as before.
    `disclosure` (F57) is the campaign's ad disclosure, drawn on every clip
    (even with captions off) and listed in the report's value_adds.
    `caption_preset` (F69) is a render.headline.HeadlinePreset: with
    captions on, the clip gets the headline bar and word-by-word captions.
    `brand_overlay` (F69) is (text, seconds): the text is drawn from 0 s for
    that long (capped at the clip), via the captions file like the
    disclosure. Both None = the render is unchanged."""
    job_dir = Path(job_dir)
    m = Manifest.load(job_dir)

    if not m.is_at_least(Stage.REFRAMED):
        raise RenderError(
            f"Job is at stage '{m.stage.value}' — run reframe first.")
    if m.is_at_least(Stage.RENDERED) and not force:
        return m

    started = datetime.now(timezone.utc)
    try:
        t = Transcript.load(job_dir / m.transcript_path)
        rs = RefinedSet.load(job_dir / m.refined_path)
        crops_dir = job_dir / m.crop_paths_dir
        renders = job_dir / "renders"
        renders.mkdir(exist_ok=True)
        norm = job_dir / m.ingest.normalized_video
        cfg = overlays or OverlayConfig.from_env()
        acfg = audio or AudioLayerConfig.from_env()
        v2 = _v2_fields(job_dir, m, rs)
        lay = getattr(layout, "layout", None)
        stack_vf = None
        if lay is not None:
            stack_vf = lay.filter(m.ingest.normalized_width,
                                  m.ingest.normalized_height)
            base = style or CaptionStyle()
            style = dataclasses.replace(
                base, margin_v=lay.caption_margin_v(base.font_size))
        lib = None
        if acfg.sfx or acfg.music:
            from clipforge.audio.library import load_library
            lib = load_library(acfg.library_dir)

        disc = sanitize_text(disclosure, DISCLOSURE_MAX_CHARS) or None
        brand = _brand_overlay(brand_overlay)
        preset = caption_preset if captions else None
        for clip in rs.clips:
            out = renders / f"clip_{clip.id:03d}.mp4"
            ass_path = None
            cards = []
            head = None
            if captions:
                cards = group_words(t.words, clip.start, clip.end)
            # the disclosure and headline cover the clip plus the longest
            # end card; the brand overlay at most the clip
            cover = clip.end - clip.start + END_CARD_MAX_SEC
            b = (brand[0], min(brand[1], clip.end - clip.start)) \
                if brand else None
            if captions or disc or b:
                d = (disc, cover) if disc else None
                ass_path = renders / f"clip_{clip.id:03d}.ass"
                if preset is not None:
                    text, head = build_headline_ass(
                        t.words, clip.start, clip.end, preset, clip.hook,
                        style=style, total=cover, disclosure=d,
                        brand_overlay=b)
                elif b:
                    text = to_ass(cards, style, disclosure=d,
                                  brand_overlay=b)
                else:
                    text = to_ass(cards, style, disclosure=d)
                ass_path.write_text(text, encoding="utf-8", newline="\n")
            crop = CropPath.load(crops_dir / f"clip_{clip.id:03d}.json")
            kw = dict(src_w=m.ingest.normalized_width,
                      src_h=m.ingest.normalized_height,
                      fps=m.ingest.normalized_fps, ass_path=ass_path)
            if stack_vf is not None:
                kw["stack_vf"] = stack_vf
            blur_vf, blur_row = plan_blur(job_dir, clip, kw["src_w"],
                                          kw["src_h"])
            if blur_vf is not None:
                kw["blur_vf"] = blur_vf
            try:
                zoom, ov_ass, card, entries = _plan_extras(
                    clip, v2.get(clip.id, {}), cfg, renders,
                    **({"headline": True} if head else {}))
            except Exception:  # noqa: BLE001 - extras are best-effort
                zoom, ov_ass, card = None, None, 0.0
                entries = [{"name": n, "applied": False,
                            "reason": "could not be planned"}
                           for n in ("context_overlay", "punch_in",
                                     "end_card")]
            if stack_vf is not None and zoom is not None:
                # the punch-in zooms the frame centre, which is the seam of
                # the stack: off until it can zoom one band
                zoom = None
                entries = [{"name": "punch_in", "applied": False,
                            "reason": "not used with the stacked layout yet"}
                           if e["name"] == "punch_in" else e for e in entries]
            expected = clip.end - clip.start + card
            plain = zoom is None and ov_ass is None and not card

            layer, arep = None, None
            if lib is not None:
                try:
                    layer, arep = _plan_audio(
                        clip, v2.get(clip.id, {}), entries, card, acfg, lib,
                        norm, t.words, f"{job_dir.name}:{clip.id}", renders)
                except Exception:  # noqa: BLE001 - the layer is best-effort
                    layer, arep = None, {"applied": False,
                                         "reason": "could not be built"}
            else:
                arep = {"applied": False, "reason": "disabled by "
                        "CLIPFORGE_SFX and CLIPFORGE_MUSIC"}

            # Attempts, best first: everything; then without the added
            # audio; then the plain cut (which never gets the layer, since
            # its sounds mark extras that would be missing).
            attempts = []
            if layer is not None:
                attempts.append(("extras" if not plain else "plain", layer))
            attempts.append(("extras" if not plain else "plain", None))
            if not plain:
                attempts.append(("plain", None))
            if stack_vf is not None:
                # last resort: the face-tracked crop, so a bad layout never
                # fails the stage
                attempts.append(("face", None))
            if blur_vf is not None:
                # last resort: no blur, so the blur never fails the stage
                # (the report says it was not applied)
                attempts.append(("noblur", None))
            clip_layout = layout.report() if layout is not None else None
            try:
                for i, (kind, lay) in enumerate(attempts):
                    try:
                        if kind in ("face", "noblur"):
                            drop = ("stack_vf",) if kind == "face" \
                                else ("stack_vf", "blur_vf")
                            face_kw = {k: v for k, v in kw.items()
                                       if k not in drop}
                            render_clip(norm, out, clip.start, clip.end,
                                        crop, **face_kw)
                            verify_render(out, clip.end - clip.start)
                        elif kind == "plain":
                            render_clip(norm, out, clip.start, clip.end,
                                        crop, audio_layer=lay, **kw)
                            verify_render(out, clip.end - clip.start)
                        else:
                            render_clip(norm, out, clip.start, clip.end,
                                        crop, zoom=zoom, overlay_ass=ov_ass,
                                        end_card_sec=card, audio_layer=lay,
                                        **kw)
                            verify_render(out, expected if not plain
                                          else clip.end - clip.start)
                    except RenderError:
                        if i == len(attempts) - 1:
                            raise
                        continue
                    if layer is not None and lay is None:
                        # its sounds mark on-screen extras: never play
                        # them over a cut that lost those extras
                        arep = {**arep, "applied": False, "reason":
                                "mixing failed, rendered without added audio"
                                if kind != "plain" or plain else
                                "the render with extras failed; plain cut "
                                "used without added audio"}
                    if kind == "noblur":
                        blur_row = blur_fallback_row(blur_row)
                    if kind in ("face", "noblur") \
                            and clip_layout is not None:
                        clip_layout = {**clip_layout, "applied": False,
                                       "name": "face_crop",
                                       "reason": "the stacked render failed; "
                                                 "face-tracked crop used"}
                    if kind == "face":
                        arep = {**(arep or {}), "applied": False, "reason":
                                "the stacked render failed; plain cut used "
                                "without added audio"}
                    elif kind == "noblur":
                        arep = {**(arep or {}), "applied": False, "reason":
                                "the blurred render failed; plain cut used "
                                "without added audio"}
                    if kind in ("plain", "face", "noblur") and not plain:
                        # extras must never fail the stage: plain cut used
                        entries = [{"name": e["name"], "applied": False,
                                    "reason": "extras failed, rendered "
                                              "without them"}
                                   if e["applied"] else e for e in entries]
                        if ov_ass is not None:
                            ov_ass.unlink(missing_ok=True)
                    break
            finally:
                if layer is not None:
                    layer.unlink(missing_ok=True)
            entries.append({
                "name": "captions", "applied": bool(cards),
                "reason": ("burned in from the transcript" if cards else
                           "captions disabled" if not captions
                           else "no words in this clip")})
            if preset is not None:
                entries.append({
                    "name": "caption_preset", "applied": True,
                    "preset": preset.label, "base": preset.base,
                    "reason": "headline bar and word-by-word captions",
                    "headline": head or ""})
            if b:
                entries.append({"name": "brand_overlay", "applied": True,
                                "reason": "brand text from the start of "
                                          "the clip", "text": b[0],
                                "start": 0.0, "end": round(b[1], 3)})
            elif brand_overlay is not None:
                entries.append({"name": "brand_overlay", "applied": False,
                                "reason": "brand overlay text or seconds "
                                          "not usable"})
            if disc:
                entries.append({"name": "disclosure", "applied": True,
                                "reason": "campaign ad disclosure, top left, "
                                          "whole clip", "text": disc})
            if blur_row is not None:
                entries.append(blur_row)
            _record_value_adds(job_dir, clip.id, entries)
            _record(job_dir, clip.id, "audio_layer", arep)
            if clip_layout is not None:
                _record(job_dir, clip.id, "layout", clip_layout)
            if contact_sheets:
                make_contact_sheet(out, renders / f"clip_{clip.id:03d}_qa.png")

        m.renders_dir = renders.name
        m.record(Stage.RENDERED, started, ok=True)
    except Exception as e:  # noqa: BLE001
        m.record(Stage.RENDERED, started, ok=False, error=str(e))
        m.save(job_dir)
        raise
    m.save(job_dir)
    return m
