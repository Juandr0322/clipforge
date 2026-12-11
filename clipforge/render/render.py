"""
Module 6b — Renderer.

For each refined clip:
  1. Trim normalized.mp4 to [start, end] (frame-accurate re-encode).
  1b. Blur the compliance boxes (F73) on the source frame, so they line
     up whatever the crop, stack or zoom that follows.
  2. Apply the 9:16 crop. Static/center paths use a fixed crop; tracked
     paths are upsampled to per-frame positions and driven through
     ffmpeg's sendcmd filter (frame-accurate camera motion, no giant
     filter expressions).
  3. Scale to 1080x1920. Sources narrower than 9:16 get letterboxed.
  4. Burn ASS captions (libass).
  5. Normalize loudness to -14 LUFS (platform standard), encode H.264+AAC.

Then verify_render() re-probes the output: correct resolution, audio
present, duration within tolerance — same trust-nothing policy as
every other module.
"""
from __future__ import annotations

import json
import logging
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePath

from clipforge.render import encoder
from clipforge.ingest.ingest import parse_probe, probe
from clipforge.reframe.detect import CropPath

OUT_W, OUT_H = 1080, 1920
TARGET_LUFS = -14.0

# F73 logo blur: at most this many boxes reach the graph (more are merged),
# at most BLUR_MAX_INPUT are read, and a box smaller than BLUR_MIN_PX on a
# side grows to it (boxblur needs a radius >= 1 on the half-size chroma).
BLUR_MAX_BOXES = 8
BLUR_MAX_INPUT = 256
BLUR_MIN_PX = 8
BLUR_MAX_RADIUS = 20

log = logging.getLogger(__name__)


class RenderError(Exception):
    pass


def _run(cmd: list[str], timeout: int = 1800) -> None:
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    if p.returncode != 0:
        raise RenderError(f"ffmpeg failed: {p.stderr.strip()[-800:]}")


def ffmpeg_filter_path(path) -> str:
    """A file path as a filter-option value, quoted for ffmpeg's two parsing
    levels (filtergraph, then the filter's own ``key=value:key=value``).

    Forward slashes; ``\\``, ``:`` and ``'`` are escaped for the option level
    (a drive-letter colon like ``C:/Users`` would otherwise split the options,
    even inside quotes, because the graph parser strips the quotes first);
    then the whole value is single-quoted for the graph level, where only
    ``'`` is special (written ``'\\''``).  Returns the quoted token, so use it
    as ``ass={ffmpeg_filter_path(p)}``.
    """
    # (PurePath(PureWindowsPath) re-parses as a posix path on Python < 3.12)
    s = (path if isinstance(path, PurePath) else PurePath(path)).as_posix()
    s = s.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")
    return "'" + s.replace("'", "'\\''") + "'"


def _even(n: int) -> int:
    return int(n) - (int(n) % 2)


@dataclass
class CropGeometry:
    mode: str            # "crop" or "letterbox"
    crop_w: int = 0      # source-pixel crop window (full height)
    crop_h: int = 0

    @classmethod
    def for_source(cls, src_w: int, src_h: int) -> "CropGeometry":
        target = 9 / 16
        if src_w / src_h > target + 1e-6:
            cw = _even(round(src_h * target))
            return cls(mode="crop", crop_w=cw, crop_h=_even(src_h))
        return cls(mode="letterbox")


def crop_x_px(cx: float, src_w: int, crop_w: int) -> int:
    """Normalized crop-center -> clamped integer left-edge in source px."""
    x = cx * src_w - crop_w / 2
    return int(max(0, min(round(x), src_w - crop_w)))


def write_sendcmd(path: Path, crop: CropPath, geom: CropGeometry,
                  src_w: int, fps: float, duration: float) -> None:
    """Per-frame crop-x commands for ffmpeg's sendcmd filter."""
    lines = []
    n = int(duration * fps) + 1
    for i in range(n):
        t = i / fps
        x = crop_x_px(crop.cx_at(t), src_w, geom.crop_w)
        lines.append(f"{t:.4f} crop@dyn x {x};")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class BlurBox:
    """A region to blur, in source pixels (even), shown from t0 to t1
    seconds of the clip (clip-relative)."""
    x: int
    y: int
    w: int
    h: int
    t0: float
    t1: float

    @property
    def area(self) -> int:
        return self.w * self.h

    def union(self, o: "BlurBox") -> "BlurBox":
        x0, y0 = min(self.x, o.x), min(self.y, o.y)
        x1 = max(self.x + self.w, o.x + o.w)
        y1 = max(self.y + self.h, o.y + o.h)
        return BlurBox(x0, y0, x1 - x0, y1 - y0, min(self.t0, o.t0),
                       max(self.t1, o.t1))

    def touches(self, o: "BlurBox") -> bool:
        """Overlapping (or edge-touching) in space and in time."""
        return (self.x <= o.x + o.w and o.x <= self.x + self.w
                and self.y <= o.y + o.h and o.y <= self.y + self.h
                and self.t0 <= o.t1 and o.t0 <= self.t1)


def finite_number(v) -> bool:
    """A real number that fits a float (a huge int overflows isfinite)."""
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def _quad(v) -> list[float] | None:
    if isinstance(v, (list, tuple)) and len(v) == 4 \
            and all(finite_number(n) for n in v):
        return [float(n) for n in v]
    return None


def _span(a: float, b: float, size: int) -> tuple[int, int] | None:
    """[a, b) in pixels clamped to [0, size] with even edges; a span under
    BLUR_MIN_PX grows to it, centred and kept inside the frame. None when
    nothing of it is on the frame."""
    top = _even(size)
    lo = max(0.0, min(a, float(top)))
    hi = max(0.0, min(b, float(top)))
    if hi <= lo:
        return None
    lo_i = _even(math.floor(lo))
    hi_i = min(top, math.ceil(hi) + (math.ceil(hi) % 2))
    if hi_i - lo_i < BLUR_MIN_PX:
        mid = (lo_i + hi_i) // 2
        lo_i = max(0, min(_even(mid - BLUR_MIN_PX // 2), top - BLUR_MIN_PX))
        hi_i = lo_i + BLUR_MIN_PX
    return lo_i, hi_i


def plan_blur_boxes(raw, src_w: int, src_h: int, clip_start: float,
                    duration: float) -> tuple[list[BlurBox], int]:
    """compliance.json blur_boxes entries -> (validated BlurBoxes for one
    clip or piece, skipped). Each entry is {"t0", "t1" (absolute source
    seconds), "box" (0..1 of the frame) and/or "box_px" (source pixels)};
    `box` wins. An entry whose times fall outside [clip_start, clip_start +
    duration] is dropped as not needed; any other entry that cannot be
    used (wrong types, NaN/inf, bools, empty or off-frame boxes, past
    BLUR_MAX_INPUT) counts in `skipped`. Never raises. Touching boxes are
    merged, then the closest pairs until at most BLUR_MAX_BOXES remain."""
    if not isinstance(raw, list):
        return [], 1
    if not finite_number(clip_start) \
            or not finite_number(duration) or duration <= 0 \
            or not (isinstance(src_w, int) and isinstance(src_h, int)) \
            or src_w < BLUR_MIN_PX or src_h < BLUR_MIN_PX:
        return [], len(raw)
    boxes: list[BlurBox] = []
    skipped = max(0, len(raw) - BLUR_MAX_INPUT)
    for item in raw[:BLUR_MAX_INPUT]:
        if not isinstance(item, dict):
            skipped += 1
            continue
        t0, t1 = item.get("t0"), item.get("t1")
        if not (finite_number(t0) and finite_number(t1)) or t1 < t0:
            skipped += 1
            continue
        r0 = max(0.0, float(t0) - clip_start)
        r1 = min(float(duration), float(t1) - clip_start)
        if r1 <= r0:
            continue                    # outside this clip: not needed
        q = _quad(item.get("box"))
        if q is not None:
            x0, y0 = q[0] * src_w, q[1] * src_h
            x1, y1 = (q[0] + q[2]) * src_w, (q[1] + q[3]) * src_h
        else:
            q = _quad(item.get("box_px"))
            if q is None:
                skipped += 1
                continue
            x0, y0, x1, y1 = q[0], q[1], q[0] + q[2], q[1] + q[3]
        sx = _span(x0, x1, src_w) if x1 > x0 else None
        sy = _span(y0, y1, src_h) if y1 > y0 else None
        if sx is None or sy is None:
            skipped += 1
            continue
        boxes.append(BlurBox(sx[0], sy[0], sx[1] - sx[0], sy[1] - sy[0],
                             round(r0, 3), round(r1, 3)))
    merged = True
    while merged:
        merged = False
        out: list[BlurBox] = []
        for b in boxes:
            for i, o in enumerate(out):
                if b.touches(o):
                    out[i] = o.union(b)
                    merged = True
                    break
            else:
                out.append(b)
        boxes = out
    if len(boxes) > BLUR_MAX_BOXES:
        log.info("logo blur: %d boxes over the cap, merged to %d",
                 len(boxes), BLUR_MAX_BOXES)
        while len(boxes) > BLUR_MAX_BOXES:
            best = None
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    u = boxes[i].union(boxes[j])
                    grow = u.area - boxes[i].area - boxes[j].area
                    if best is None or grow < best[0]:
                        best = (grow, i, j, u)
            _, i, j, u = best
            boxes = [b for k, b in enumerate(boxes) if k not in (i, j)]
            boxes.append(u)
    boxes.sort(key=lambda b: (b.t0, b.y, b.x))
    return boxes, skipped


def blur_boxes_for_clip(raw, src_w: int, src_h: int, clip_start: float,
                        duration: float) -> list[BlurBox]:
    """plan_blur_boxes without the skipped count."""
    return plan_blur_boxes(raw, src_w, src_h, clip_start, duration)[0]


def _cells(side: int, block: int) -> int:
    n = max(2, math.ceil(side / block))
    return n + n % 2


def blur_filter(boxes: list[BlurBox]) -> str | None:
    """A -vf chain (one input, one output; labels stay inside) that hides
    each box on the source frame between its t0 and t1: pixelized to
    blocks of at least BLUR_MIN_PX // 2 px (at most about 4 blocks across
    the short side, so even a small box is unreadable), then box-blurred.
    None without boxes."""
    if not boxes:
        return None
    parts = []
    for i, b in enumerate(boxes):
        on = f"enable='between(t,{b.t0:.3f},{b.t1:.3f})'"
        block = max(BLUR_MIN_PX // 2, min(b.w, b.h) // 4)
        # strictly under a quarter of the side: the half-size chroma plane
        # needs radius < its side / 2
        r = max(1, min(BLUR_MAX_RADIUS, (min(b.w, b.h) - 1) // 4))
        parts.append(
            f"split=2[bz{i}m][bz{i}s];"
            f"[bz{i}s]crop={b.w}:{b.h}:{b.x}:{b.y},"
            f"scale={_cells(b.w, block)}:{_cells(b.h, block)}:flags=area,"
            f"scale={b.w}:{b.h}:flags=neighbor,"
            f"boxblur={r}:2:{on}[bz{i}b];"
            f"[bz{i}m][bz{i}b]overlay={b.x}:{b.y}:{on}")
    return ",".join(parts)


def build_filtergraph(geom: CropGeometry, crop: CropPath, src_w: int,
                      ass_path: Path | None, sendcmd_path: Path | None,
                      zoom=None, overlay_ass: Path | None = None,
                      end_card_sec: float = 0.0,
                      stack_vf: str | None = None,
                      blur_vf: str | None = None) -> str:
    """`stack_vf` (F56) replaces the crop with a ready-made 1080x1920 layout
    graph (clipforge.layout.Layout.filter); captions and extras still follow.
    `blur_vf` (F73, from blur_filter) runs first, on the source frame."""
    parts = []
    if blur_vf is not None:
        parts.append(blur_vf)
    if stack_vf is not None:
        parts.append(stack_vf)
    elif geom.mode == "crop":
        if crop.mode in ("static", "center") or sendcmd_path is None:
            cx = crop.keyframes[0].cx if crop.keyframes else 0.5
            x0 = crop_x_px(cx, src_w, geom.crop_w)
            parts.append(f"crop=w={geom.crop_w}:h={geom.crop_h}:x={x0}:y=0")
        else:
            x0 = crop_x_px(crop.keyframes[0].cx, src_w, geom.crop_w)
            parts.append(f"sendcmd=f={ffmpeg_filter_path(sendcmd_path)}")
            parts.append(f"crop@dyn=w={geom.crop_w}:h={geom.crop_h}:x={x0}:y=0")
        parts.append(f"scale={OUT_W}:{OUT_H}")
    else:  # letterbox narrow sources
        parts.append(f"scale={OUT_W}:-2")
        parts.append(f"pad={OUT_W}:{OUT_H}:(ow-iw)/2:(oh-ih)/2:color=black")
    if zoom is not None:        # about the frame centre = the tracked crop
        parts.append(zoom.filter(OUT_W, OUT_H))
    if end_card_sec > 0:        # black frames after the clip for the end card
        parts.append(f"tpad=stop_mode=add:stop_duration={end_card_sec:.3f}"
                     ":color=black")
    if ass_path is not None:
        parts.append(f"ass={ffmpeg_filter_path(ass_path)}")
    if overlay_ass is not None:
        parts.append(f"ass={ffmpeg_filter_path(overlay_ass)}")
    return ",".join(parts)


def render_clip(normalized_video: Path, out_path: Path, start: float,
                end: float, crop: CropPath, src_w: int, src_h: int,
                fps: float, ass_path: Path | None = None,
                workdir: Path | None = None, zoom=None,
                overlay_ass: Path | None = None,
                end_card_sec: float = 0.0,
                audio_layer: Path | None = None,
                stack_vf: str | None = None,
                blur_vf: str | None = None) -> None:
    """`blur_vf` (F73) is a blur_filter() chain applied to the source
    before the crop or stack; the same graph goes to NVENC and x264.
    `audio_layer` (F48) is a raw float32 stereo 48 kHz track, clip-
    relative, covering the clip plus any end card. It is mixed on top of the
    original audio at the levels it was built with, then the mix is
    normalised as usual."""
    duration = end - start
    geom = CropGeometry.for_source(src_w, src_h)

    sendcmd_path = None
    if stack_vf is None and geom.mode == "crop" and crop.mode == "tracked":
        sendcmd_path = (workdir or out_path.parent) / (out_path.stem + ".cmds")
        write_sendcmd(sendcmd_path, crop, geom, src_w, fps, duration)

    vf = build_filtergraph(geom, crop, src_w, ass_path, sendcmd_path,
                           zoom=zoom, overlay_ass=overlay_ass,
                           end_card_sec=end_card_sec, stack_vf=stack_vf,
                           blur_vf=blur_vf)
    af = f"loudnorm=I={TARGET_LUFS}:TP=-1.5:LRA=11"
    total = duration
    if end_card_sec > 0:
        af += f",apad=pad_dur={end_card_sec:.3f}"
        total = duration + end_card_sec
    if audio_layer is None:
        audio_args = ["-vf", vf, "-af", af]
        extra_in = []
    else:
        # original (padded under an end card) + layer, summed without
        # amix's 1/n scaling so the layer keeps the level it was built at
        pad = (f",apad=pad_dur={end_card_sec:.3f}" if end_card_sec > 0
               else "")
        fmt = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
        graph = (f"[0:a]aresample=48000,{fmt}{pad}[orig];"
                 f"[1:a]{fmt}[layer];"
                 "[orig][layer]amix=inputs=2:duration=first:"
                 "dropout_transition=0:normalize=0,"
                 f"loudnorm=I={TARGET_LUFS}:TP=-1.5:LRA=11[aout]")
        extra_in = ["-f", "f32le", "-ar", "48000", "-ac", "2",
                    "-i", str(audio_layer)]
        audio_args = ["-filter_complex", graph, "-map", "0:v:0",
                      "-vf", vf, "-map", "[aout]"]
    def cmd(enc: str) -> list[str]:
        return [
            "ffmpeg", "-y",
            "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
            "-i", str(normalized_video),
            *extra_in,
            *audio_args,
            *encoder.video_args(enc),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
            "-movflags", "+faststart",
            *(["-t", f"{total:.3f}"] if end_card_sec > 0 else []),
            str(out_path),
        ]
    enc = encoder.active()
    try:
        _run(cmd(enc))
    except RenderError:
        if enc != "nvenc":
            raise
        # F63: NVENC never fails a render; x264 redoes it
        encoder.mark_broken()
        _run(cmd("x264"))
    if sendcmd_path and sendcmd_path.exists():
        sendcmd_path.unlink()


def verify_render(out_path: Path, expected_duration: float) -> None:
    pr = parse_probe(probe(out_path))
    if (pr.width, pr.height) != (OUT_W, OUT_H):
        raise RenderError(
            f"{out_path.name}: wrong resolution {pr.width}x{pr.height}")
    if pr.audio_codec is None:
        raise RenderError(f"{out_path.name}: no audio track")
    if abs(pr.duration - expected_duration) > max(0.5, expected_duration * 0.03):
        raise RenderError(
            f"{out_path.name}: duration {pr.duration:.2f}s != "
            f"expected {expected_duration:.2f}s")


def measure_loudness(path: Path) -> float:
    """Integrated LUFS via ffmpeg loudnorm analysis pass (for QA/tests)."""
    p = subprocess.run([
        "ffmpeg", "-i", str(path), "-af",
        "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
        "-f", "null", "-",
    ], capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=600)
    tail = p.stderr[p.stderr.rfind("{"):p.stderr.rfind("}") + 1]
    return float(json.loads(tail)["input_i"])


def make_contact_sheet(clip_path: Path, out_png: Path,
                       cols: int = 6, rows: int = 4) -> None:
    """1 frame/sec QA grid — review framing of a whole clip at a glance."""
    _run([
        "ffmpeg", "-y", "-i", str(clip_path),
        "-vf", f"fps=1,scale=180:-1,tile={cols}x{rows}",
        "-frames:v", "1", str(out_png),
    ])
