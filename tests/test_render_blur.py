"""
F73 logo blur: the compliance pre-pass boxes (compliance.json, F71) are
blurred on the source frame before crop/stack.

  - no boxes: the filter graph is byte-identical to ports-8100's
    build_filtergraph (face, tracked, letterbox and stacked layouts)
  - box validation: clamp to the frame, even edges, skip empty boxes,
    clip-relative times, merge touching boxes, cap the count; junk fuzzed
  - real ffmpeg render on a geq checkerboard: the box's pixel variance
    drops by more than half while it is shown; a control region and the
    box outside its time window stay within 5%
  - render_job: value_adds gains logo_blur; missing or junk compliance.json
    never fails the render; NVENC and x264 get the same graph
"""
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest

from clipforge.layout import load_layout_file
from clipforge.reframe.detect import CropKeyframe, CropPath
from clipforge.render import encoder
from clipforge.render import render as R
from clipforge.render.overlays import ZoomSpec
from clipforge.render.render import (
    BLUR_MAX_BOXES, BLUR_MIN_PX, BlurBox, CropGeometry, RenderError,
    blur_boxes_for_clip, blur_filter, build_filtergraph, plan_blur_boxes,
    render_clip, verify_render,
)

REPO = Path(__file__).resolve().parents[1]
STACK = {"name": "stacked", "frame": {"w": 1920, "h": 1080},
         "facecam": {"x": 1440, "y": 0, "w": 480, "h": 360},
         "game": {"x": 0, "y": 360, "w": 1440, "h": 720},
         "cam_share": 0.35}
ASS = PurePosixPath("renders/clip_001.ass")
OV = PurePosixPath("renders/clip_001.overlay.ass")
CMDS = PurePosixPath("renders/clip_001.cmds")


def _stack_vf(tmp_path):
    p = tmp_path / "layout.json"
    p.write_text(json.dumps(STACK), encoding="utf-8")
    return load_layout_file(p).filter(1920, 1080)


def _cases(stack):
    return {
        "face_static": (1920, 1080, "static", {}),
        "face_tracked": (1920, 1080, "tracked", {}),
        "face_tracked_extras": (1920, 1080, "tracked", {
            "zoom": ZoomSpec(peak_t=2.0), "overlay_ass": OV,
            "end_card_sec": 2.0}),
        "letterbox": (720, 1280, "center", {}),
        "stacked": (1920, 1080, "tracked", {"stack_vf": stack}),
        "stacked_card": (1920, 1080, "tracked", {
            "stack_vf": stack, "end_card_sec": 2.0, "overlay_ass": OV}),
    }


def _graph(mod, w, h, mode, kw):
    crop = CropPath(clip_id=1, mode=mode,
                    keyframes=[CropKeyframe(t=0, cx=0.3)])
    return mod.build_filtergraph(mod.CropGeometry.for_source(w, h), crop, w,
                                 ASS, CMDS, **kw)


# Captured from ports-8100's build_filtergraph (git show
# ports-8100:clipforge/render/render.py), the same arguments as _cases.
_ZOOM = (
    "scale=w='trunc(1080*(1+0.2500*clip(min((t-1.6000)/0.4000,(3.6000-t"
    ")/0.4000),0,1))/2)*2':h='trunc(1920*(1+0.2500*clip(min((t-1.6000)/"
    "0.4000,(3.6000-t)/0.4000),0,1))/2)*2':eval=frame,crop=w=1080:h=192"
    "0:x='(trunc(1080*(1+0.2500*clip(min((t-1.6000)/0.4000,(3.6000-t)/0"
    ".4000),0,1))/2)*2-1080)/2':y='(trunc(1920*(1+0.2500*clip(min((t-1."
    "6000)/0.4000,(3.6000-t)/0.4000),0,1))/2)*2-1920)/2'")
_SPLIT = ("split=2[lc][lg];[lc]crop=480:360:1440:0,scale=1080:672:"
          "force_original_aspect_ratio=increase,crop=1080:672,setsar=1[top];"
          "[lg]crop=1440:720:0:360,scale=1080:1248:"
          "force_original_aspect_ratio=increase,crop=1080:1248,setsar=1[bot];"
          "[top][bot]vstack=inputs=2")
PORTS_8100 = {
    "face_static": "crop=w=608:h=1080:x=272:y=0,scale=1080:1920,"
                   "ass='renders/clip_001.ass'",
    "face_tracked": "sendcmd=f='renders/clip_001.cmds',"
                    "crop@dyn=w=608:h=1080:x=272:y=0,scale=1080:1920,"
                    "ass='renders/clip_001.ass'",
    "face_tracked_extras": "sendcmd=f='renders/clip_001.cmds',"
                           "crop@dyn=w=608:h=1080:x=272:y=0,scale=1080:1920,"
                           + _ZOOM +
                           ",tpad=stop_mode=add:stop_duration=2.000"
                           ":color=black,ass='renders/clip_001.ass',"
                           "ass='renders/clip_001.overlay.ass'",
    "letterbox": "scale=1080:-2,pad=1080:1920:(ow-iw)/2:(oh-ih)/2:"
                 "color=black,ass='renders/clip_001.ass'",
    "stacked": _SPLIT + ",ass='renders/clip_001.ass'",
    "stacked_card": _SPLIT + ",tpad=stop_mode=add:stop_duration=2.000"
                    ":color=black,ass='renders/clip_001.ass',"
                    "ass='renders/clip_001.overlay.ass'",
}


def _ports_module():
    src = subprocess.run(
        ["git", "show", "ports-8100:clipforge/render/render.py"], cwd=REPO,
        capture_output=True, text=True, encoding="utf-8")
    if src.returncode != 0:
        return None
    spec = importlib.util.spec_from_loader("render_ports", loader=None)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["render_ports"] = mod
    exec(compile(src.stdout, "render_ports.py", "exec"), mod.__dict__)
    return mod


@pytest.mark.parametrize("name", sorted(PORTS_8100))
def test_no_boxes_graph_same_as_ports_8100(tmp_path, name):
    stack = _stack_vf(tmp_path)
    w, h, mode, kw = _cases(stack)[name]
    new = _graph(R, w, h, mode, kw)
    assert new == PORTS_8100[name]
    assert _graph(R, w, h, mode, {**kw, "blur_vf": None}) == new
    old = _ports_module()
    if old is not None:      # the branch itself, when the checkout has it
        assert _graph(old, w, h, mode, kw) == new


# ---------------------------------------------------------------- boxes
def _box(x, y, w, h, t0=10.0, t1=12.0):
    return {"t0": t0, "t1": t1, "box": [x, y, w, h]}


def test_box_maps_normalized_to_source_pixels_even():
    b = blur_boxes_for_clip([_box(0.1, 0.2, 0.25, 0.3)], 1920, 1080,
                            9.0, 5.0)
    assert b == [BlurBox(192, 216, 480, 324, 1.0, 3.0)]
    odd = blur_boxes_for_clip([_box(0.10001, 0.2001, 0.1, 0.1)], 1921,
                              1081, 9.0, 5.0)[0]
    assert all(v % 2 == 0 for v in (odd.x, odd.y, odd.w, odd.h))
    assert odd.x + odd.w <= 1920 and odd.y + odd.h <= 1080


def test_box_px_used_when_no_normalized_box():
    raw = [{"t0": 10.0, "t1": 11.0, "box_px": [101, 51, 200, 99]}]
    assert blur_boxes_for_clip(raw, 1920, 1080, 10.0, 5.0) == [
        BlurBox(100, 50, 202, 100, 0.0, 1.0)]


def test_boxes_clamped_to_frame_and_clip_time():
    b = blur_boxes_for_clip([_box(-0.5, 0.9, 2.0, 0.5, t0=0.0, t1=99.0)],
                            1920, 1080, 10.0, 5.0)
    assert b == [BlurBox(0, 972, 1920, 108, 0.0, 5.0)]


@pytest.mark.parametrize("raw", [
    _box(0.1, 0.1, 0.0, 0.2),             # zero width
    _box(0.1, 0.1, -0.1, 0.2),            # negative width
    _box(1.5, 0.1, 0.2, 0.2),             # off the frame
    _box(0.1, 0.1, 0.2, 0.2, t0=12, t1=11),   # t1 < t0
    {"t0": 10.0, "t1": 11.0},             # no box at all
    {"t0": "10", "t1": 11.0, "box": [0.1, 0.1, 0.2, 0.2]},
    "junk",
])
def test_junk_in_clip_boxes_are_counted_as_skipped(raw):
    assert plan_blur_boxes([raw], 1920, 1080, 10.0, 5.0) == ([], 1)


@pytest.mark.parametrize("raw", [
    _box(0.1, 0.1, 0.2, 0.2, t0=1, t1=5),     # before the clip
    _box(0.1, 0.1, 0.2, 0.2, t0=20, t1=30),   # after the clip
])
def test_boxes_outside_the_clip_time_are_not_needed(raw):
    assert plan_blur_boxes([raw], 1920, 1080, 10.0, 5.0) == ([], 0)


def test_thin_boxes_grow_to_the_minimum_centred():
    # 2 px wide at x=100: grows to 8 px around its centre
    b = plan_blur_boxes([{"t0": 10, "t1": 11, "box_px": [100, 50, 2, 30]}],
                        1920, 1080, 10.0, 5.0)
    assert b == ([BlurBox(96, 50, BLUR_MIN_PX, 30, 0.0, 1.0)], 0)
    # at the frame edge it grows inwards, never off the frame
    b = plan_blur_boxes([{"t0": 10, "t1": 11, "box_px": [1919, 1079, 1, 1]}],
                        1920, 1080, 10.0, 5.0)[0]
    assert b == [BlurBox(1912, 1072, 8, 8, 0.0, 1.0)]
    b = plan_blur_boxes([_box(0.0, 0.0, 0.0005, 0.0005)], 1920, 1080, 10.0,
                        5.0)[0]
    assert b == [BlurBox(0, 0, 8, 8, 0.0, 2.0)]


def test_touching_boxes_merged_and_far_ones_kept():
    raw = [_box(0.1, 0.1, 0.1, 0.1), _box(0.15, 0.15, 0.1, 0.1),
           _box(0.7, 0.7, 0.1, 0.1),
           _box(0.1, 0.1, 0.1, 0.1, t0=13.5, t1=14.0)]   # same place, later
    b = blur_boxes_for_clip(raw, 1000, 1000, 10.0, 5.0)
    assert len(b) == 3
    assert BlurBox(100, 100, 150, 150, 0.0, 2.0) in b


def test_box_count_capped_with_fixed_log_line(caplog):
    raw = [_box(0.05 + 0.09 * (i % 10), 0.05 + 0.3 * (i // 10), 0.04, 0.04)
           for i in range(30)]
    with caplog.at_level("INFO", logger="clipforge.render.render"):
        b = blur_boxes_for_clip(raw, 1920, 1080, 10.0, 5.0)
    assert len(b) == BLUR_MAX_BOXES
    assert "logo blur: 30 boxes over the cap, merged to 8" in caplog.text
    # every original box is still covered by some merged box
    for r in raw:
        x0, y0 = r["box"][0] * 1920, r["box"][1] * 1080
        assert any(m.x <= x0 <= m.x + m.w and m.y <= y0 <= m.y + m.h
                   for m in b)


_JUNK = [None, True, False, 0, -1, 1e308, -1e308, float("nan"),
         float("inf"), float("-inf"), "0.1", "", [], {}, [0.1], [0.1] * 5,
         [True, 0, 0.5, 0.5], [0.1, 0.1, "0.2", 0.2],
         [0.1, 0.1, float("nan"), 0.2], [0.1, float("inf"), 0.2, 0.2],
         10 ** 400, [10 ** 400, 0, 1, 1]]


def _junk(rng):
    return rng.choice(_JUNK + [rng.uniform(-2, 2) for _ in range(4)]
                      + [[rng.uniform(-1, 2) for _ in range(4)]])


def test_fuzz_never_raises_and_graph_is_sane():
    rng = random.Random(73)
    for _ in range(1500):
        raw = []
        for _ in range(rng.randint(0, 12)):
            item = rng.choice([
                {k: _junk(rng) for k in ("t0", "t1", "box", "box_px")
                 if rng.random() < 0.8},
                _box(*[rng.uniform(-0.3, 1.2) for _ in range(4)],
                     t0=rng.uniform(0, 20), t1=rng.uniform(0, 20)),
                _junk(rng)])
            raw.append(item)
        w, h = rng.choice([(1920, 1080), (1921, 1081), (640, 360)])
        if rng.random() < 0.1:
            raw = _junk(rng)
        boxes, skipped = plan_blur_boxes(raw, w, h, 10.0, 5.0)
        assert isinstance(skipped, int) and skipped >= 0
        assert len(boxes) <= BLUR_MAX_BOXES
        for b in boxes:
            assert all(isinstance(v, int) and v % 2 == 0
                       for v in (b.x, b.y, b.w, b.h))
            assert b.w >= BLUR_MIN_PX and b.h >= BLUR_MIN_PX
            assert b.x >= 0 and b.y >= 0
            assert b.x + b.w <= w and b.y + b.h <= h
            assert 0.0 <= b.t0 < b.t1 <= 5.0
        g = blur_filter(boxes)
        assert (g is None) == (not boxes)
        if g:
            assert "nan" not in g and "inf" not in g


@pytest.mark.parametrize("args", [
    ("x", 1920, 1080, 0.0, 5.0), ([], 1920, 1080, 0.0, 5.0),
    ([_box(0.1, 0.1, 0.2, 0.2, 0, 1)], 1920, 1080, float("nan"), 5.0),
    ([_box(0.1, 0.1, 0.2, 0.2, 0, 1)], 1920, 1080, 0.0, 0.0),
    ([_box(0.1, 0.1, 0.2, 0.2, 0, 1)], 1920.0, 1080, 0.0, 5.0),
    ([_box(0.1, 0.1, 0.2, 0.2, 0, 1)], 0, 0, 0.0, 5.0),
])
def test_bad_arguments_give_no_boxes(args):
    assert blur_boxes_for_clip(*args) == []


def test_more_entries_than_read_are_skipped():
    raw = [_box(0.1, 0.1, 0.1, 0.1)] * 300
    boxes, skipped = plan_blur_boxes(raw, 1920, 1080, 10.0, 5.0)
    assert len(boxes) == 1 and skipped == 300 - 256


def test_blur_runs_before_crop_and_stack(tmp_path):
    bv = blur_filter([BlurBox(100, 50, 200, 100, 1.0, 2.5)])
    on = "enable='between(t,1.000,2.500)'"
    assert bv == ("split=2[bz0m][bz0s];[bz0s]crop=200:100:100:50,"
                  "scale=8:4:flags=area,scale=200:100:flags=neighbor,"
                  f"boxblur=20:2:{on}[bz0b];[bz0m][bz0b]overlay=100:50:{on}")
    stack = _stack_vf(tmp_path)
    for name, (w, h, mode, kw) in _cases(stack).items():
        g = _graph(R, w, h, mode, {**kw, "blur_vf": bv})
        assert g == bv + "," + PORTS_8100[name], name


def test_small_box_is_still_pixelized_hard():
    """Minimum strength: even an 8 px box is cut to 2 blocks across, and
    boxblur keeps under the chroma limit."""
    g = blur_filter([BlurBox(0, 0, 8, 40, 0.0, 1.0)])
    assert "scale=2:10:flags=area,scale=8:40:flags=neighbor" in g
    assert "boxblur=1:2:enable=" in g


def _ffmpeg_null(src_args, vf):
    return subprocess.run(["ffmpeg", "-v", "error", *src_args, "-vf", vf,
                           "-f", "null", "-"], capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def test_stacked_graph_with_blur_parses_in_ffmpeg(tmp_path):
    """The stacked layout graph keeps working with a blur chain ahead of
    it (labels stay unique, one input and one output)."""
    bv = blur_filter(blur_boxes_for_clip(
        [_box(0.8, 0.05, 0.1, 0.1, 0, 1), _box(0.1, 0.6, 0.2, 0.1, 0, 1)],
        1920, 1080, 0.0, 1.0))
    crop = CropPath(clip_id=1, mode="static",
                    keyframes=[CropKeyframe(t=0, cx=0.5)])
    g = build_filtergraph(CropGeometry.for_source(1920, 1080), crop, 1920,
                          None, None, stack_vf=_stack_vf(tmp_path),
                          blur_vf=bv)
    p = _ffmpeg_null(["-f", "lavfi", "-i",
                      "testsrc=duration=0.3:size=1920x1080:rate=10"], g)
    assert p.returncode == 0, p.stderr[-400:]


# ------------------------------------------------- real render, pixels
SRC_W, SRC_H = 640, 360


@pytest.fixture(scope="module")
def checker(tmp_path_factory):
    """6 s 640x360 sharp 4 px checkerboard (geq: deterministic) + tone."""
    d = tmp_path_factory.mktemp("blur")
    png = d / "checker.png"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
        "-i", f"color=c=black:s={SRC_W}x{SRC_H}:r=30,format=gray,"
              "geq=lum='255*mod(floor(X/4)+floor(Y/4),2)'",
        "-frames:v", "1", str(png)], check=True)
    src = d / "checker.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-loop", "1", "-framerate", "30",
        "-t", "6", "-i", str(png),
        "-f", "lavfi", "-i", "sine=frequency=300:duration=6",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src)],
        check=True)
    crop = CropPath(clip_id=0, mode="static",
                    keyframes=[CropKeyframe(t=0, cx=0.5)])
    plain = d / "plain.mp4"
    render_clip(src, plain, 1.0, 5.0, crop, SRC_W, SRC_H, 30.0)
    # box: source x 240..320, y 80..200, shown at source 2..4 s
    boxes = blur_boxes_for_clip(
        [_box(240 / SRC_W, 80 / SRC_H, 80 / SRC_W, 120 / SRC_H,
              t0=2.0, t1=4.0)], SRC_W, SRC_H, 1.0, 4.0)
    assert boxes == [BlurBox(240, 80, 80, 120, 1.0, 3.0)]
    blurred = d / "blurred.mp4"
    render_clip(src, blurred, 1.0, 5.0, crop, SRC_W, SRC_H, 30.0,
                blur_vf=blur_filter(boxes))
    verify_render(blurred, 4.0)
    return plain, blurred


def _region_var(video: Path, t: float, x: int, y: int, w: int, h: int):
    raw = subprocess.run([
        "ffmpeg", "-v", "error", "-ss", f"{t}", "-i", str(video),
        "-frames:v", "1", "-vf", f"crop={w}:{h}:{x}:{y}",
        "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True).stdout
    assert len(raw) == w * h
    mean = sum(raw) / len(raw)
    return sum((v - mean) ** 2 for v in raw) / len(raw)


# Source crop: 202 px wide at x=219, scaled x5.35 to 1080x1920. The box
# (source 240..320 x 80..200) lands at output ~112..540 x 427..1067; the
# control (source y 240..340) at ~1283..1817. Regions keep a margin.
BOX = (160, 480, 320, 520)
CONTROL = (160, 1340, 320, 420)


def test_blur_drops_box_variance_and_keeps_control(checker):
    plain, blurred = checker
    ref_box = _region_var(plain, 2.0, *BOX)
    ref_ctl = _region_var(plain, 2.0, *CONTROL)
    assert ref_box > 1000 and ref_ctl > 1000      # the checker is sharp
    assert _region_var(blurred, 2.0, *BOX) < ref_box / 2
    ctl = _region_var(blurred, 2.0, *CONTROL)
    assert abs(ctl - ref_ctl) <= 0.05 * ref_ctl


def test_blur_only_inside_its_time_window(checker):
    """t0/t1 are absolute source seconds; the clip starts at 1.0 s, so the
    box is blurred from clip time 1.0 to 3.0, not at 0.5 or 3.5."""
    plain, blurred = checker
    for t in (0.5, 3.5):
        ref = _region_var(plain, t, *BOX)
        assert abs(_region_var(blurred, t, *BOX) - ref) <= 0.05 * ref, t


# ---------------------------------------------- NVENC and x264, one graph
def test_nvenc_and_x264_get_the_same_graph(tmp_path, monkeypatch):
    cmds = []

    def fake_run(cmd, timeout=1800):
        cmds.append(cmd)
        if "h264_nvenc" in cmd:
            raise RenderError("no nvenc")

    monkeypatch.setattr(R, "_run", fake_run)
    monkeypatch.setattr(encoder, "active", lambda: "nvenc")
    monkeypatch.setattr(encoder, "mark_broken", lambda: None)
    bv = blur_filter([BlurBox(100, 50, 200, 100, 1.0, 2.5)])
    crop = CropPath(clip_id=0, mode="static",
                    keyframes=[CropKeyframe(t=0, cx=0.5)])
    render_clip(tmp_path / "in.mp4", tmp_path / "out.mp4", 0.0, 3.0, crop,
                1920, 1080, 30.0, blur_vf=bv)
    assert len(cmds) == 2
    assert "h264_nvenc" in cmds[0] and "libx264" in cmds[1]
    vfs = [c[c.index("-vf") + 1] for c in cmds]
    assert vfs[0] == vfs[1] and vfs[0].startswith(bv + ",crop=")


# ------------------------------------------------------- render_job wiring
@pytest.fixture(scope="module")
def job(tmp_path_factory):
    from clipforge.highlight.backends import MockHighlighter
    from clipforge.highlight.run import highlight_job
    from clipforge.ingest.ingest import ingest
    from clipforge.refine.run import refine_job
    from clipforge.reframe.detect import HaarDetector
    from clipforge.reframe.run import reframe_job
    from clipforge.transcribe.backends import MockTranscriber
    from clipforge.transcribe.run import transcribe_job
    ws = tmp_path_factory.mktemp("ws")
    src = ws / "src.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc=duration=30:size=640x360:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=300:duration=30",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(src)], check=True)
    m = ingest(src, ws, job_id="blurjob")
    jd = ws / m.job_id
    transcribe_job(jd, MockTranscriber())
    highlight_job(jd, MockHighlighter())
    refine_job(jd)
    reframe_job(jd, HaarDetector())
    return jd


def _clips(jd):
    from clipforge.refine.refine import RefinedSet
    return RefinedSet.load(jd / "refined.json").clips


def _compliance(jd, boxes_for=None, shift=0.0):
    """A minimal valid compliance.json (F71 schema 1) for the job."""
    from clipforge.compliance import checks as C
    clips = []
    for c in _clips(jd):
        actions = []
        if boxes_for is not None:
            actions.append({"type": "blur_boxes", "boxes": boxes_for(c)})
        clips.append({
            "id": c.id, "start": c.start + shift, "end": c.end + shift,
            "kind": "main", "flags": [], "strikes": 0,
            "at_max_strikes": False, "profile_hash": "x",
            "checks": [{"name": n, "stage": "light", "result": "pass",
                        "reason": "", "value": None, "strike": False}
                       for n in C.CHECK_ORDER],
            "actions": actions, "routing": []})
    return {"schema_version": 1, "inputs_hash": "x", "profile": "p",
            "profile_hash": "x", "engines": {}, "max_strikes": 2,
            "tail_sec": 2.5, "source_size": [640, 360], "clips": clips}


def _write_compliance(jd, data):
    p = jd / "compliance.json"
    p.write_text(data if isinstance(data, str) else json.dumps(data),
                 encoding="utf-8", newline="\n")


@pytest.fixture
def fake_render(job, monkeypatch):
    """render_job with the ffmpeg work stubbed: records render_clip kwargs."""
    import clipforge.render.run as run
    calls = []
    monkeypatch.setattr(run, "render_clip",
                        lambda *a, **kw: calls.append(kw))
    monkeypatch.setattr(run, "verify_render", lambda *a, **kw: None)
    (job / "compliance.json").unlink(missing_ok=True)
    for p in (job / "renders").glob("clip_*.report.json") \
            if (job / "renders").exists() else []:
        p.unlink()
    return calls


def _render(job):
    from clipforge.audio.layer import AudioLayerConfig
    from clipforge.render.overlays import OverlayConfig
    from clipforge.render.run import render_job
    return render_job(job, force=True, contact_sheets=False,
                      overlays=OverlayConfig(context_overlay=False,
                                             punch_in=False, end_card=False),
                      audio=AudioLayerConfig(sfx=False, music=False))


def _blur_rows(job):
    rows = []
    for c in _clips(job):
        rep = json.loads((job / "renders" / f"clip_{c.id:03d}.report.json")
                         .read_text(encoding="utf-8"))
        rows.append([e for e in rep["value_adds"]
                     if e["name"] == "logo_blur"])
    return rows


def test_no_compliance_file_render_unchanged(job, fake_render):
    _render(job)
    assert fake_render and all("blur_vf" not in kw for kw in fake_render)
    assert all(r == [] for r in _blur_rows(job))


@pytest.mark.parametrize("junk", [
    "", "{", "[]", "null", '{"schema_version": 1}', "1" * 5000,
    "[" * 5000, json.dumps({"schema_version": 1, "clips": "x"})])
def test_junk_compliance_file_never_fails_render(job, fake_render, junk):
    _write_compliance(job, junk)
    m = _render(job)
    assert m.stage.value == "rendered"
    assert all("blur_vf" not in kw for kw in fake_render)
    for rows in _blur_rows(job):
        assert rows == [{"name": "logo_blur", "required": True,
                         "applied": False,
                         "reason": "compliance.json is unreadable or "
                                   "invalid; nothing blurred"}]


@pytest.mark.parametrize("boxes", [
    lambda c: "x", lambda c: [None, "x", {"t0": float("nan")}],
    lambda c: [{"t0": c.start, "t1": c.end, "box": ["a", 0, 1, 1]}],
    lambda c: [{"t0": c.start, "t1": c.end, "box": [0.1, 0.1, 0, 0]}],
])
def test_junk_boxes_no_blur_with_note(job, fake_render, boxes):
    data = _compliance(job, boxes)
    _write_compliance(job, data)
    _render(job)
    assert all("blur_vf" not in kw for kw in fake_render)
    for rows in _blur_rows(job):
        assert len(rows) == 1 and rows[0]["applied"] is False
        assert rows[0]["required"] is True and rows[0]["skipped"] >= 1


def test_compliance_for_another_cut_is_ignored(job, fake_render):
    data = _compliance(job, lambda c: [_box(0.1, 0.1, 0.2, 0.2,
                                            c.start, c.end)], shift=1.0)
    _write_compliance(job, data)
    _render(job)
    assert all("blur_vf" not in kw for kw in fake_render)
    for rows in _blur_rows(job):
        assert "another cut" in rows[0]["reason"]


def test_boxes_reach_render_clip_and_report(job, fake_render):
    def boxes(c):
        mid = (c.start + c.end) / 2
        return [_box(0.1, 0.1, 0.2, 0.2, c.start - 5, mid),
                _box(0.15, 0.15, 0.2, 0.2, c.start, mid),     # merges
                _box(0.7, 0.6, 0.2, 0.2, mid, c.end + 5)]
    _write_compliance(job, _compliance(job, boxes))
    _render(job)
    clips = _clips(job)
    assert len(fake_render) == len(clips)
    for c, kw in zip(clips, fake_render):
        want = blur_filter(blur_boxes_for_clip(boxes(c), 640, 360, c.start,
                                               c.end - c.start))
        assert kw["blur_vf"] == want and want.count("overlay=") == 2
        assert "between(t,0.000," in want
    for rows in _blur_rows(job):
        assert rows == [{"name": "logo_blur", "required": True,
                         "applied": True,
                         "reason": "compliance boxes blurred on the source "
                                   "frame", "boxes": 2, "flagged": 3,
                         "skipped": 0}]


def test_blur_failure_falls_back_without_blur(job, monkeypatch):
    import clipforge.render.run as run
    calls = []

    def flaky(*a, **kw):
        calls.append(kw)
        if "blur_vf" in kw:
            raise RenderError("boom")

    monkeypatch.setattr(run, "render_clip", flaky)
    monkeypatch.setattr(run, "verify_render", lambda *a, **kw: None)
    _write_compliance(job, _compliance(job, lambda c: [
        _box(0.1, 0.1, 0.2, 0.2, c.start, c.end)]))
    m = _render(job)
    assert m.stage.value == "rendered"
    assert "blur_vf" not in calls[-1]
    for rows in _blur_rows(job):
        assert rows[0]["applied"] is False
        assert rows[0]["reason"] == ("the blurred render failed; rendered "
                                     "without blur")
        assert rows[0]["required"] is True
    for c in _clips(job):
        rep = json.loads((job / "renders" / f"clip_{c.id:03d}.report.json")
                         .read_text(encoding="utf-8"))
        assert rep["audio_layer"]["reason"] == (
            "the blurred render failed; plain cut used without added audio")


def test_real_render_job_with_blur(job):
    """One real render_job: the clip renders, verifies and is recorded."""
    _write_compliance(job, _compliance(job, lambda c: [
        _box(0.3, 0.2, 0.3, 0.4, c.start, c.end)]))
    _render(job)
    for c in _clips(job):
        out = job / "renders" / f"clip_{c.id:03d}.mp4"
        verify_render(out, c.end - c.start)
    for rows in _blur_rows(job):
        assert rows[0]["applied"] is True and rows[0]["boxes"] == 1


@pytest.mark.parametrize("w, h", [(8, 8), (8, 200), (200, 10), (82, 82),
                                  (640, 360)])
def test_every_box_size_is_valid_for_ffmpeg(w, h):
    """boxblur's radius must stay under the half-size chroma plane's
    limit for every box the validator lets through."""
    g = blur_filter([BlurBox(0, 0, w, h, 0.0, 1.0)])
    p = _ffmpeg_null(["-f", "lavfi", "-i",
                      "testsrc=duration=0.2:size=640x360:rate=10,"
                      "format=yuv420p"], g)
    assert p.returncode == 0, p.stderr[-400:]


# ------------------------------------------------ required vs applied (F72)
def test_nothing_flagged_is_not_required(job, fake_render):
    _write_compliance(job, _compliance(job))          # no blur action
    _render(job)
    assert all("blur_vf" not in kw for kw in fake_render)
    for rows in _blur_rows(job):
        assert rows[0]["required"] is False and rows[0]["applied"] is False
        assert rows[0]["reason"] == "no boxes flagged for this clip"


def test_partly_junk_boxes_blur_the_rest_but_not_applied(job, fake_render):
    _write_compliance(job, _compliance(job, lambda c: [
        _box(0.1, 0.1, 0.2, 0.2, c.start, c.end),
        {"t0": c.start, "t1": c.end, "box": [0.5, 0.5, float("nan"), 1]}]))
    _render(job)
    assert all(kw["blur_vf"].count("overlay=") == 1 for kw in fake_render)
    for rows in _blur_rows(job):
        r = rows[0]
        assert (r["required"], r["applied"], r["boxes"], r["skipped"]) \
            == (True, False, 1, 1)


def _profile(monkeypatch, casino_terms):
    import types
    import clipforge.campaigns.profile as prof
    monkeypatch.setattr(prof, "read_job_profile", lambda jd: types
                        .SimpleNamespace(casino_terms=casino_terms))


def test_missing_compliance_with_casino_profile_is_required(
        job, fake_render, monkeypatch):
    _profile(monkeypatch, {"names": ["stake"]})
    _render(job)
    assert all("blur_vf" not in kw for kw in fake_render)
    for rows in _blur_rows(job):
        assert rows == [{"name": "logo_blur", "required": True,
                         "applied": False, "reason": "compliance missing"}]


def test_missing_compliance_with_profile_without_casino_terms(
        job, fake_render, monkeypatch):
    _profile(monkeypatch, None)
    _render(job)
    assert all(r == [] for r in _blur_rows(job))


def test_num_survives_huge_ints():
    from clipforge.render.run import _brand_overlay, _num, _pick_time
    assert _num(10 ** 400) is False and _num(-10 ** 400) is False
    assert _brand_overlay(("BRAND", 10 ** 400)) is None
    assert _pick_time(10 ** 400, 10 ** 400, 0.0, 5.0) == (None, True)


# ------------------------------------------------------ F64 hand edits
@pytest.fixture
def edit_env(job, monkeypatch):
    """render_edit with ffmpeg stubbed: each piece writes a stand-in file
    and records its render_clip kwargs."""
    import clipforge.edit as he
    import clipforge.render.render as rr
    import types
    env = types.SimpleNamespace(calls=[], fail_blur=False)

    def fake_render_clip(norm, out, a, b, crop, **kw):
        env.calls.append((a, b, kw))
        if kw.get("blur_vf") and env.fail_blur:
            raise RenderError("boom")
        Path(out).write_bytes(b"x")

    def fake_concat(pieces, out, workdir):
        Path(out).write_bytes(b"x")

    monkeypatch.setattr(rr, "render_clip", fake_render_clip)
    monkeypatch.setattr(rr, "verify_render", lambda *a, **kw: None)
    monkeypatch.setattr(he, "_concat", fake_concat)
    for c in _clips(job):
        v = job / "renders" / f"clip_{c.id:03d}.mp4"
        if not v.exists():
            v.write_bytes(b"auto")
        he.auto_path(job, c.id).unlink(missing_ok=True)
        he.edit_path(job, c.id).unlink(missing_ok=True)
    (job / "compliance.json").unlink(missing_ok=True)
    return env


def _edit_ranges(job, ranges):
    import clipforge.edit as he
    c = _clips(job)[0]
    return c, he.Edit(clip_id=c.id, ranges=ranges(c), captions_on=False)


def _row(job, cid):
    rep = json.loads((job / "renders" / f"clip_{cid:03d}.report.json")
                     .read_text(encoding="utf-8"))
    rows = [e for e in rep["value_adds"] if e["name"] == "logo_blur"]
    assert len(rows) <= 1
    return rows[0] if rows else None


def test_edit_pieces_get_their_own_blur(job, edit_env, fake_render):
    import clipforge.edit as he
    def boxes(c):
        return [_box(0.1, 0.1, 0.2, 0.2, c.start, c.start + 1.0),
                _box(0.6, 0.6, 0.2, 0.2, c.end - 1.0, c.end)]
    _write_compliance(job, _compliance(job, boxes))
    _render(job)                                  # pipeline row: applied
    c, e = _edit_ranges(job, lambda c: [(c.start, c.start + 2.0),
                                        (c.end - 2.0, c.end)])
    auto = _row(job, c.id)
    assert auto["applied"] is True
    he.render_edit(job, e)
    (a0, b0, k0), (a1, b1, k1) = edit_env.calls
    # each piece blurs only its own box, at piece-relative times
    assert k0["blur_vf"] == blur_filter(blur_boxes_for_clip(
        boxes(c), 640, 360, a0, b0 - a0))
    assert k1["blur_vf"] == blur_filter(blur_boxes_for_clip(
        boxes(c), 640, 360, a1, b1 - a1))
    assert "between(t,0.000,1.000)" in k0["blur_vf"]
    assert "between(t,1.000,2.000)" in k1["blur_vf"]
    row = _row(job, c.id)
    assert (row["required"], row["applied"], row["boxes"], row["pieces"],
            row["edit"]) == (True, True, 2, 2, True)
    assert row["auto"] == auto
    he.reset_edit(job, c.id)
    assert _row(job, c.id) == auto


def test_edit_blur_failure_falls_back_and_is_not_applied(job, edit_env,
                                                         fake_render):
    import clipforge.edit as he
    _write_compliance(job, _compliance(job, lambda c: [
        _box(0.1, 0.1, 0.2, 0.2, c.start, c.end)]))
    _render(job)
    edit_env.fail_blur = True
    c, e = _edit_ranges(job, lambda c: [(c.start, c.end)])
    he.render_edit(job, e)
    assert edit_env.calls[-1][2]["blur_vf"] is None
    row = _row(job, c.id)
    assert row["required"] is True and row["applied"] is False
    assert row["reason"] == "the blurred render failed; rendered without blur"


def test_edit_outside_the_checked_window_is_not_applied(job, edit_env,
                                                        fake_render):
    import clipforge.edit as he
    _write_compliance(job, _compliance(job, lambda c: [
        _box(0.1, 0.1, 0.2, 0.2, c.start, c.end)]))
    _render(job)
    c, e = _edit_ranges(job, lambda c: [(max(0.0, c.start - 2.0), c.end)])
    if e.ranges[0][0] >= c.start - 0.05:
        pytest.skip("clip starts at 0: no room before it")
    he.render_edit(job, e)
    row = _row(job, c.id)
    assert row["required"] is True and row["applied"] is False
    assert row["reason"] == "the edit reaches outside the clip compliance " \
                            "checked"


def test_edit_without_compliance_or_profile_writes_no_row(job, edit_env,
                                                          fake_render):
    import clipforge.edit as he
    _render(job)
    c, e = _edit_ranges(job, lambda c: [(c.start, c.end)])
    he.render_edit(job, e)
    assert _row(job, c.id) is None
    assert all(kw.get("blur_vf") is None for _, _, kw in edit_env.calls)


def test_edit_final_row_write_failure_stays_fail_closed(job, edit_env,
                                                        fake_render,
                                                        monkeypatch):
    import clipforge.edit as he
    _write_compliance(job, _compliance(job, lambda c: [
        _box(0.1, 0.1, 0.2, 0.2, c.start, c.end)]))
    _render(job)
    c, e = _edit_ranges(job, lambda c: [(c.start, c.end)])
    auto = _row(job, c.id)
    assert auto["applied"] is True
    real = he._record_edit_blur

    def final_fails(job_dir, clip_id, rows, pending=False):
        if not pending:
            raise OSError("disk full")
        return real(job_dir, clip_id, rows, pending=True)

    monkeypatch.setattr(he, "_record_edit_blur", final_fails)
    he.render_edit(job, e)
    assert (job / "renders" / f"clip_{c.id:03d}.mp4").read_bytes() == b"x"
    row = _row(job, c.id)
    assert (row["required"], row["applied"], row["reason"]) == (
        True, False, "edit in progress")
    assert row["auto"] == auto
    he.reset_edit(job, c.id)
    assert _row(job, c.id) == auto


def test_edit_swap_failure_puts_the_old_row_back(job, edit_env, fake_render,
                                                 monkeypatch):
    import clipforge.edit as he
    import clipforge.review.store as store
    _write_compliance(job, _compliance(job, lambda c: [
        _box(0.1, 0.1, 0.2, 0.2, c.start, c.end)]))
    _render(job)
    c, e = _edit_ranges(job, lambda c: [(c.start, c.end)])
    auto = _row(job, c.id)

    def no_swap(tmp, dest):
        raise OSError("locked")

    monkeypatch.setattr(store, "replace_with_retry", no_swap)
    with pytest.raises(he.EditError):
        he.render_edit(job, e)
    assert _row(job, c.id) == auto
