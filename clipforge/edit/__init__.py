"""
Hand edits of one clip (F64, first slice of F49 edit.json + F53 Edit tab).

`renders/clip_NNN.edit.json` holds what Diego set by hand in the editor:

    {"version": 1, "clip_id": 3,
     "ranges":   [[812.4, 819.0], [821.3, 840.2]],   # kept source seconds
     "captions_on": true,
     "captions": [{"start": 812.5, "end": 814.0, "text": "NO WAY"}, ...]}

Ranges are absolute source seconds, in order, not overlapping; together
they are the clip. Captions are absolute too and cover the editor window,
so lengthening a piece shows the words already there; the render keeps the
part of each card that falls inside a kept range.

`render_edit` re-renders only that clip: one render per piece (same crop,
layout, disclosure and loudness as the pipeline's plain cut), joined with
the concat demuxer, checked, then swapped in for clip_NNN.mp4. The pipeline
render is kept once as clip_NNN.auto.mp4 so `reset_edit` can bring it back.
This slice drops the extras (punch-in, context overlay, end card, added
sound) on an edited clip; the report's `edit` section says so.

Errors that reach the page are the fixed sentences below (EditError).
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from clipforge.render.overlays import sanitize_text

VERSION = 1
MIN_PIECE_SEC = 0.3
MAX_TOTAL_SEC = 180.0
MAX_PIECES = 60
MAX_CARDS = 600
MAX_CARD_CHARS = 120
WINDOW_PAD_SEC = 20.0
CROP_STEP_SEC = 0.25

BAD_EDIT = ("The edit could not be read. Reload the editor and try again.")
BAD_RANGES = ("Each kept piece must be at least 0.3 s long, inside the "
              "video and in order without overlaps.")
TOO_LONG = "An edited clip can be at most 180 seconds long."
RENDER_FAILED = ("The edited clip could not be rendered. The previous "
                 "version is still there.")
NOTHING_TO_RESET = "This clip has no hand edit to undo."


class EditError(Exception):
    """A fixed, page-safe sentence."""


@dataclass
class Card:
    start: float
    end: float
    text: str


@dataclass
class Edit:
    clip_id: int
    ranges: list[tuple[float, float]]
    captions_on: bool = True
    captions: list[Card] = field(default_factory=list)

    @property
    def total(self) -> float:
        return sum(b - a for a, b in self.ranges)

    def to_json(self) -> dict:
        return {"version": VERSION, "clip_id": self.clip_id,
                "ranges": [[round(a, 3), round(b, 3)] for a, b in self.ranges],
                "captions_on": self.captions_on,
                "captions": [{"start": round(c.start, 3),
                              "end": round(c.end, 3), "text": c.text}
                             for c in self.captions]}


# ---------------------------------------------------------------- parsing
def _num(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (OverflowError, ValueError):
        return None
    return f if math.isfinite(f) else None


def parse_edit(raw, clip_id: int, source_duration: float) -> Edit:
    """Validate an edit from the page or from disk. Never raises anything
    but EditError (with a fixed sentence)."""
    if not isinstance(raw, dict):
        raise EditError(BAD_EDIT)
    ranges_raw = raw.get("ranges")
    if not isinstance(ranges_raw, list) or not ranges_raw \
            or len(ranges_raw) > MAX_PIECES:
        raise EditError(BAD_RANGES)
    ranges: list[tuple[float, float]] = []
    for r in ranges_raw:
        if not isinstance(r, list) or len(r) != 2:
            raise EditError(BAD_RANGES)
        a, b = _num(r[0]), _num(r[1])
        if a is None or b is None or a < 0 or b > source_duration + 1e-3 \
                or b - a < MIN_PIECE_SEC - 1e-9:
            raise EditError(BAD_RANGES)
        if ranges and a < ranges[-1][1] - 1e-6:
            raise EditError(BAD_RANGES)
        ranges.append((a, min(b, source_duration)))
    if sum(b - a for a, b in ranges) > MAX_TOTAL_SEC + 1e-6:
        raise EditError(TOO_LONG)
    on = raw.get("captions_on", True)
    if not isinstance(on, bool):
        raise EditError(BAD_EDIT)
    cards_raw = raw.get("captions", [])
    if not isinstance(cards_raw, list) or len(cards_raw) > MAX_CARDS:
        raise EditError(BAD_EDIT)
    cards = []
    for c in cards_raw:
        if not isinstance(c, dict):
            raise EditError(BAD_EDIT)
        a, b = _num(c.get("start")), _num(c.get("end"))
        if a is None or b is None or b <= a or a < 0:
            raise EditError(BAD_EDIT)
        text = sanitize_text(c.get("text"), MAX_CARD_CHARS)
        if text:                     # an emptied card means "no caption"
            cards.append(Card(a, b, text))
    cards.sort(key=lambda c: c.start)
    return Edit(clip_id=clip_id, ranges=ranges, captions_on=on,
                captions=cards)


# ---------------------------------------------------------------- files
def edit_path(job_dir: Path, clip_id: int) -> Path:
    return Path(job_dir) / "renders" / f"clip_{clip_id:03d}.edit.json"


def auto_path(job_dir: Path, clip_id: int) -> Path:
    return Path(job_dir) / "renders" / f"clip_{clip_id:03d}.auto.mp4"


def video_path(job_dir: Path, clip_id: int) -> Path:
    return Path(job_dir) / "renders" / f"clip_{clip_id:03d}.mp4"


def load_edit(job_dir: Path, clip_id: int,
              source_duration: float) -> Edit | None:
    """The saved hand edit, or None (none saved, or damaged: the editor
    then starts from the automatic cut)."""
    try:
        raw = json.loads(edit_path(job_dir, clip_id).read_text(
            encoding="utf-8"))
        return parse_edit(raw, clip_id, source_duration)
    except (OSError, ValueError, RecursionError, EditError):
        return None


def save_edit(job_dir: Path, edit: Edit) -> None:
    from clipforge.review.store import replace_with_retry
    p = edit_path(job_dir, edit.clip_id)
    tmp = p.with_name(f"{p.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(edit.to_json(), indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    replace_with_retry(tmp, p)


def window(start: float, end: float, source_duration: float):
    """The part of the source the editor shows around a clip."""
    return (max(0.0, start - WINDOW_PAD_SEC),
            min(source_duration, end + WINDOW_PAD_SEC))


def auto_captions(words, w_start: float, w_end: float) -> list[Card]:
    """Caption cards over the editor window, absolute seconds, grouped the
    same way the pipeline groups them."""
    from clipforge.render.captions import group_words
    return [Card(round(c.start + w_start, 3), round(c.end + w_start, 3),
                 c.text) for c in group_words(words, w_start, w_end)]


def default_edit(clip, words, source_duration: float,
                 review=None) -> Edit:
    """The automatic cut as an edit: one piece (the reviewer's trim when
    one was set), captions over the window."""
    a, b = clip.start, clip.end
    if review is not None:
        ra, rb = review.adjusted_start, review.adjusted_end
        if ra is not None and rb is not None and rb - ra >= MIN_PIECE_SEC:
            a, b = ra, rb
    w0, w1 = window(min(a, clip.start), max(b, clip.end), source_duration)
    return Edit(clip_id=clip.id, ranges=[(a, b)],
                captions=auto_captions(words, w0, w1))


# ---------------------------------------------------------------- render
def piece_cards(cards: list[Card], a: float, b: float):
    """Cards inside [a, b], clip-relative to a, clipped to the piece."""
    from clipforge.render.captions import CaptionCard
    out = []
    for c in cards:
        s, e = max(c.start, a), min(c.end, b)
        if e - s >= 0.05:
            out.append(CaptionCard(text=c.text, start=round(s - a, 3),
                                   end=round(e - a, 3)))
    return out


def piece_crop(crop, clip_start: float, a: float, b: float):
    """The clip's crop path re-timed for a piece starting at source time a:
    sampled every 0.25 s from the clip's path (which holds its first and
    last position outside the clip)."""
    from clipforge.reframe.detect import CropKeyframe
    if crop.mode != "tracked" or not crop.keyframes:
        return crop
    dur = b - a
    n = max(2, int(math.ceil(dur / CROP_STEP_SEC)) + 1)
    kfs = [CropKeyframe(t=round(i * dur / (n - 1), 4),
                        cx=crop.cx_at(a - clip_start + i * dur / (n - 1)))
           for i in range(n)]
    return crop.model_copy(update={"keyframes": kfs})


def _concat(pieces: list[Path], out: Path, workdir: Path) -> None:
    from clipforge.render.render import RenderError
    lst = workdir / "pieces.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in pieces),
                   encoding="utf-8", newline="\n")
    p = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-c", "copy", "-movflags", "+faststart", str(out)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=600)
    if p.returncode != 0:
        raise RenderError(f"concat failed: {p.stderr.strip()[-400:]}")


def render_edit(job_dir: Path, edit: Edit, layout=None,
                disclosure: str | None = None) -> dict:
    """Render the hand edit and swap it in for clip_NNN.mp4. Returns the
    report's `edit` section. Raises EditError(RENDER_FAILED) on failure,
    leaving the previous video in place; details go to the server log."""
    import dataclasses

    from clipforge.common.manifest import Manifest
    from clipforge.quality.report import update_section
    from clipforge.refine.refine import RefinedSet
    from clipforge.reframe.detect import CropPath
    from clipforge.render.captions import CaptionStyle, to_ass
    from clipforge.campaigns import DISCLOSURE_MAX_CHARS
    from clipforge.render.render import (RenderError, make_contact_sheet,
                                         render_clip, verify_render)
    from clipforge.render.run import blur_fallback_row, plan_blur
    from clipforge.review.store import replace_with_retry

    job_dir = Path(job_dir)
    m = Manifest.load(job_dir)
    clip = next(c for c in RefinedSet.load(job_dir / m.refined_path).clips
                if c.id == edit.clip_id)
    renders = job_dir / "renders"
    norm = job_dir / m.ingest.normalized_video
    crop = CropPath.load(job_dir / m.crop_paths_dir
                         / f"clip_{clip.id:03d}.json")
    lay = getattr(layout, "layout", None)
    stack_vf, style = None, CaptionStyle()
    if lay is not None:
        stack_vf = lay.filter(m.ingest.normalized_width,
                              m.ingest.normalized_height)
        style = dataclasses.replace(
            style, margin_v=lay.caption_margin_v(style.font_size))
    disc = sanitize_text(disclosure, DISCLOSURE_MAX_CHARS) or None

    work = renders / f".edit_{clip.id:03d}_{uuid.uuid4().hex[:8]}"
    work.mkdir()
    used_face = False
    blur_rows: list = []
    pending, before = False, None
    try:
        pieces = []
        for i, (a, b) in enumerate(edit.ranges):
            cards = piece_cards(edit.captions, a, b) if edit.captions_on \
                else []
            ass = None
            if cards or disc:
                ass = work / f"p{i:03d}.ass"
                ass.write_text(to_ass(cards, style,
                                      disclosure=(disc, b - a) if disc
                                      else None),
                               encoding="utf-8", newline="\n")
            out = work / f"p{i:03d}.mp4"
            kw = dict(src_w=m.ingest.normalized_width,
                      src_h=m.ingest.normalized_height,
                      fps=m.ingest.normalized_fps, ass_path=ass,
                      workdir=work)
            pc = piece_crop(crop, clip.start, a, b)
            # F73: the compliance boxes of this piece's source window
            blur_vf, row = plan_blur(job_dir, clip, kw["src_w"],
                                     kw["src_h"], window=(a, b))
            # same fallbacks as the pipeline: stacked, face crop, no blur
            tries = [(stack_vf, blur_vf)]
            if stack_vf is not None:
                tries.append((None, blur_vf))
            if blur_vf is not None:
                tries.append((None, None))
            for j, (svf, bvf) in enumerate(tries):
                try:
                    render_clip(norm, out, a, b, pc, stack_vf=svf,
                                blur_vf=bvf, **kw)
                    verify_render(out, b - a)
                except RenderError:
                    if j == len(tries) - 1:
                        raise
                    continue
                used_face = used_face or (stack_vf is not None
                                          and svf is None)
                if row is not None and blur_vf is not None and bvf is None:
                    row = blur_fallback_row(row)
                break
            blur_rows.append(row)
            pieces.append(out)
        joined = work / "joined.mp4"
        if len(pieces) == 1:
            pieces[0].replace(joined)
        else:
            _concat(pieces, joined, work)
        verify_render(joined, edit.total)

        video = video_path(job_dir, clip.id)
        backup = auto_path(job_dir, clip.id)
        if video.exists() and not backup.exists():
            shutil.copy2(video, backup)
        # fail closed before the swap: if the final row below cannot be
        # written, the report says "edit in progress", never applied:true
        pending, before = _record_edit_blur(job_dir, clip.id, blur_rows,
                                            pending=True)
        save_edit(job_dir, edit)
        replace_with_retry(joined, video)
    except (RenderError, OSError, subprocess.SubprocessError,
            ValueError) as exc:
        print(f"[edit] clip {clip.id} render failed: "
              f"{type(exc).__name__}")
        if pending:
            _put_back_blur(job_dir, clip.id, before)
        raise EditError(RENDER_FAILED) from exc
    finally:
        shutil.rmtree(work, ignore_errors=True)

    section = {"applied": True, "pieces": len(edit.ranges),
               "seconds": round(edit.total, 3),
               "captions": edit.captions_on,
               "layout": "face_crop" if used_face or lay is None
               else "stacked",
               "dropped_extras": ["punch_in", "context_overlay", "end_card",
                                  "added_audio"],
               "reason": "hand edit; extras are not re-applied yet"}
    try:
        update_section(job_dir, clip.id, "edit", section)
    except (OSError, ValueError):
        print(f"[edit] clip {clip.id}: report not updated")
    try:
        _record_edit_blur(job_dir, clip.id, blur_rows)
    except (OSError, ValueError):
        print(f"[edit] clip {clip.id}: logo_blur row left as in progress")
    try:
        make_contact_sheet(video_path(job_dir, clip.id),
                           renders / f"clip_{clip.id:03d}_qa.png")
    except (RenderError, OSError, subprocess.SubprocessError):
        print(f"[edit] clip {clip.id}: QA sheet not updated")
    return section


def edit_blur_row(rows: list, previous: dict | None) -> dict | None:
    """One logo_blur row for an edited clip from its pieces' rows (F73).
    None when no piece has one (no compliance.json and no casino profile).
    Applied only when every piece that needs a blur got it; `auto` keeps
    the pipeline render's row so reset_edit can bring it back."""
    rows = [r for r in rows if r is not None]
    if not rows:
        return None
    required = any(r["required"] for r in rows)
    bad = [r for r in rows if r["required"] and not r["applied"]]
    applied = required and not bad
    row = {"name": "logo_blur", "required": required, "applied": applied,
           "reason": bad[0]["reason"] if bad else
           "compliance boxes blurred on each kept piece" if applied
           else rows[0]["reason"],
           "boxes": sum(r.get("boxes", 0) for r in rows),
           "skipped": sum(r.get("skipped", 0) for r in rows),
           "pieces": len(rows), "edit": True}
    auto = previous
    if isinstance(previous, dict) and previous.get("edit"):
        auto = previous.get("auto")     # an earlier edit: keep its auto row
    if isinstance(auto, dict):
        row["auto"] = auto
    return row


def _value_adds(job_dir: Path, clip_id: int) -> list:
    from clipforge.quality.report import load_report
    rep = load_report(job_dir, clip_id)
    va = rep.value_adds if rep is not None else None
    return list(va) if isinstance(va, list) else []


def _blur_of(entries: list) -> dict | None:
    return next((e for e in entries if isinstance(e, dict)
                 and e.get("name") == "logo_blur"), None)


EDIT_IN_PROGRESS = "edit in progress"


def _record_edit_blur(job_dir: Path, clip_id: int, rows: list,
                      pending: bool = False) -> tuple[bool, dict | None]:
    """Replace the clip's logo_blur value_adds row with the edit's.
    `pending`: write the fail-closed row (required, not applied, "edit in
    progress") that stands until the final row replaces it, so a failed
    final write never leaves applied:true next to the edited video.
    Returns (written, the row that was there before)."""
    from clipforge.quality.report import update_section
    from clipforge.review.store import job_lock
    with job_lock(job_dir):
        entries = _value_adds(job_dir, clip_id)
        old = _blur_of(entries)
        if pending:
            needed = old is not None or any(r is not None for r in rows)
            rows = [{"required": True, "applied": False,
                     "reason": EDIT_IN_PROGRESS}] if needed else []
        row = edit_blur_row(rows, old)
        if row is None:
            if old is None:
                return False, None
            # the cut had a row but its compliance.json is gone now
            row = edit_blur_row([{"required": True, "applied": False,
                                  "reason": "compliance missing"}], old)
        entries = [e for e in entries if e is not old]
        entries.append(row)
        update_section(job_dir, clip_id, "value_adds", entries)
        return True, old


def _put_back_blur(job_dir: Path, clip_id: int, row: dict | None) -> None:
    """Best effort: the edit failed before the swap, so the row from
    before the edit comes back (the previous video is still in place)."""
    from clipforge.quality.report import update_section
    from clipforge.review.store import job_lock
    try:
        with job_lock(job_dir):
            entries = [e for e in _value_adds(job_dir, clip_id)
                       if _blur_of([e]) is None]
            if row is not None:
                entries.append(row)
            update_section(job_dir, clip_id, "value_adds", entries)
    except (OSError, ValueError):
        print(f"[edit] clip {clip_id}: logo_blur row left as in progress")


def _restore_auto_blur(job_dir: Path, clip_id: int) -> None:
    """After a reset: the pipeline render's logo_blur row comes back."""
    from clipforge.quality.report import update_section
    from clipforge.review.store import job_lock
    with job_lock(job_dir):
        entries = _value_adds(job_dir, clip_id)
        old = _blur_of(entries)
        if old is None or not old.get("edit"):
            return
        entries = [e for e in entries if e is not old]
        if isinstance(old.get("auto"), dict):
            entries.append(old["auto"])
        update_section(job_dir, clip_id, "value_adds", entries)


def reset_edit(job_dir: Path, clip_id: int) -> None:
    """Bring back the pipeline's render and forget the hand edit."""
    from clipforge.quality.report import update_section
    from clipforge.review.store import replace_with_retry
    backup = auto_path(job_dir, clip_id)
    if not backup.exists():
        raise EditError(NOTHING_TO_RESET)
    tmp = backup.with_name(f".reset_{uuid.uuid4().hex[:8]}.mp4")
    try:
        shutil.copy2(backup, tmp)
        replace_with_retry(tmp, video_path(job_dir, clip_id))
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        print(f"[edit] clip {clip_id} reset failed: {type(exc).__name__}")
        raise EditError(RENDER_FAILED) from exc
    edit_path(job_dir, clip_id).unlink(missing_ok=True)
    try:
        update_section(job_dir, clip_id, "edit",
                       {"applied": False, "reason": "reset to the automatic "
                        "cut"})
        _restore_auto_blur(job_dir, clip_id)
    except (OSError, ValueError):
        print(f"[edit] clip {clip_id}: report not updated")


# ---------------------------------------------------------------- waveform
WAVE_RATE = 50          # peaks per second sent to the page
MAX_WAVE_SEC = 900.0


def waveform(norm: Path, start: float, end: float) -> list[float]:
    """Peak level (0..1) per 1/50 s of the source between start and end."""
    import numpy as np
    sr = 4000
    try:
        p = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}",
             "-t", f"{end - start:.3f}", "-i", str(norm), "-vn", "-ac", "1",
             "-ar", str(sr), "-f", "s16le", "-"],
            capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise EditError("The waveform could not be read.") from exc
    if p.returncode != 0:
        raise EditError("The waveform could not be read.")
    a = np.frombuffer(p.stdout, dtype="<i2").astype(np.float32) / 32768.0
    hop = sr // WAVE_RATE
    n = len(a) // hop
    if n == 0:
        return []
    peaks = np.abs(a[: n * hop]).reshape(n, hop).max(axis=1)
    return [round(float(x), 3) for x in peaks]
