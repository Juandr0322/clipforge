"""
Style library (F65): learn how good short-form videos in each category are
edited, and steer new edits toward that.

    workspace/styles/<category>/refs/<ref_id>.json   one analyzed reference
    workspace/styles/<category>/profile.json         weighted summary
    workspace/styles/<category>/style.md             the "skill": the
                                                     summary as guidance

A reference is a finished short Diego uploads with its category and, if he
knows them, its views and likes. ClipForge measures it (length, cuts per
minute, how fast speech starts, words per second, loudness, where the face
sits) and then deletes the video: only the numbers are kept, never the
footage. Better-performing references weigh more (log of views).

When a job is uploaded with a category (job_dir/style.json), the pipeline:
  * uses the category's recipe when no recipe or campaign recipe is set,
  * sends the category's style text to the highlight model,
  * records the profile it used in style.json.

Hand-edited files (profile.json, refs) are read defensively: junk is
skipped, never a failed job.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

STYLES_DIR = "styles"
JOB_FILE = "style.json"

# id -> (label, recipe used for the job when nothing else picks one)
BUILT_IN = {
    "irl": ("IRL / live stream", "day_in_life"),
    "gaming": ("Gaming", "gaming"),
    "podcast": ("Podcast / talk", "talk"),
    "talking_head": ("Talking head", "talking_head"),
    "storytime": ("Storytime", "storytime"),
    "cinematic": ("Cinematic", "cinematic"),
    "sports": ("Sports", None),
    "other": ("Other", None),
}
_SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")

FEATURES = {   # name -> (label, unit, decimals)
    "duration_sec": ("length", "s", 0),
    "cuts_per_min": ("cuts per minute", "", 1),
    "first_speech_sec": ("first words at", "s", 1),
    "words_per_sec": ("words per second", "", 1),
    "speech_ratio": ("talking time", "%", 0),
    "loudness_lufs": ("loudness", "LUFS", 0),
    "face_y": ("face height in frame (0 top, 1 bottom)", "", 2),
}
MAX_REF_SEC = 600.0
BAD_CATEGORY = "Pick one of the listed video types."
BAD_REFERENCE = ("That video could not be analyzed. Use a finished short "
                 "(under 10 minutes) in a common format.")


class StyleError(Exception):
    """A fixed, page-safe sentence."""


def valid_category(cat) -> bool:
    return isinstance(cat, str) and bool(_SLUG.match(cat))


def styles_root(workspace: Path) -> Path:
    return Path(workspace) / STYLES_DIR


def categories(workspace: Path) -> list[dict]:
    """Built-in categories plus any folder Diego added by hand."""
    out = {k: {"id": k, "label": v[0], "recipe": v[1]}
           for k, v in BUILT_IN.items()}
    root = styles_root(workspace)
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if d.is_dir() and valid_category(d.name) and d.name not in out:
                out[d.name] = {"id": d.name,
                               "label": d.name.replace("_", " ").title(),
                               "recipe": None}
    for c in out.values():
        c["refs"] = len(list_refs(workspace, c["id"]))
    return list(out.values())


def library_started(workspace: Path) -> bool:
    """The page asks for a video type on upload once the library exists."""
    return styles_root(workspace).is_dir()


# ---------------------------------------------------------------- refs
def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (OverflowError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _write_json(path: Path, data) -> None:
    from clipforge.review.store import replace_with_retry
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8", newline="\n")
    replace_with_retry(tmp, path)


def list_refs(workspace: Path, category: str) -> list[dict]:
    d = styles_root(workspace) / category / "refs"
    out = []
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.json")):
        try:
            r = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, RecursionError):
            print(f"[styles] skipped unreadable reference {p.name}")
            continue
        if isinstance(r, dict) and isinstance(r.get("features"), dict):
            r["id"] = p.stem
            out.append(r)
    return out


def delete_ref(workspace: Path, category: str, ref_id: str) -> bool:
    if not (valid_category(category) and isinstance(ref_id, str)
            and re.fullmatch(r"[a-f0-9]{12}", ref_id)):
        return False
    p = styles_root(workspace) / category / "refs" / f"{ref_id}.json"
    if not p.exists():
        return False
    p.unlink()
    rebuild_profile(workspace, category)
    return True


# ---------------------------------------------------------------- analysis
def _run(cmd, timeout=600):
    return subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def scene_cuts(video: Path) -> list[float]:
    """Hard-cut times (s) from ffmpeg's scene score."""
    p = _run(["ffmpeg", "-hide_banner", "-i", str(video), "-an", "-vf",
              "scale=320:-2,select='gt(scene,0.32)',showinfo",
              "-f", "null", "-"])
    return [float(m) for m in re.findall(r"pts_time:([0-9.]+)", p.stderr)]


def loudness(video: Path) -> float | None:
    p = _run(["ffmpeg", "-hide_banner", "-i", str(video), "-vn",
              "-af", "ebur128", "-f", "null", "-"])
    m = re.findall(r"I:\s+(-?[0-9.]+) LUFS", p.stderr)
    return float(m[-1]) if m else None


def face_height(video: Path, duration: float, detector,
                samples: int = 12) -> float | None:
    """Median vertical position of the biggest face, 0 = top."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    ys = []
    try:
        for i in range(samples):
            cap.set(cv2.CAP_PROP_POS_MSEC, (i + 0.5) * duration / samples * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            faces = detector.detect(frame)
            if faces:
                ys.append(max(faces, key=lambda f: f.area).cy)
    finally:
        cap.release()
    return round(sorted(ys)[len(ys) // 2], 3) if ys else None


def analyze(video: Path, transcriber, detector, workdir: Path) -> dict:
    """Measure one reference video. Raises StyleError(BAD_REFERENCE)."""
    from clipforge.ingest.ingest import extract_audio
    from clipforge.render.render import parse_probe, probe
    try:
        pr = parse_probe(probe(video))
        dur = float(pr.duration)
        if not (1.0 <= dur <= MAX_REF_SEC) or not pr.width or not pr.height:
            raise StyleError(BAD_REFERENCE)
        wav = workdir / "ref.wav"
        extract_audio(video, wav)
        t = transcriber.transcribe(wav)
        cuts = scene_cuts(video)
        lufs = loudness(video)
        face_y = face_height(video, dur, detector)
    except StyleError:
        raise
    except Exception as exc:  # noqa: BLE001 - any tool failure: fixed text
        print(f"[styles] analysis failed: {type(exc).__name__}")
        raise StyleError(BAD_REFERENCE) from exc
    words = t.words
    talk = sum(w.end - w.start for w in words)
    w, h = int(pr.width), int(pr.height)
    return {
        "duration_sec": round(dur, 2),
        "width": w, "height": h,
        "aspect": "vertical" if h > w * 1.2 else
                  "horizontal" if w > h * 1.2 else "square",
        "cuts_per_min": round(len(cuts) / dur * 60, 2),
        "first_speech_sec": round(words[0].start, 2) if words else None,
        "words_per_sec": round(len(words) / dur, 2),
        "speech_ratio": round(min(1.0, talk / dur) * 100, 1),
        "loudness_lufs": round(lufs, 1) if lufs is not None else None,
        "face_y": face_y,
    }


def add_reference(workspace: Path, category: str, video: Path, *,
                  transcriber, detector, views=None, likes=None,
                  title: str | None = None) -> dict:
    """Analyze, store the numbers, delete the video, rebuild the profile."""
    from clipforge.render.overlays import sanitize_text
    if not valid_category(category):
        raise StyleError(BAD_CATEGORY)
    views, likes = _num(views), _num(likes)
    ref_id = uuid.uuid4().hex[:12]
    work = styles_root(workspace) / category / f".work_{ref_id}"
    work.mkdir(parents=True, exist_ok=True)
    try:
        feats = analyze(Path(video), transcriber, detector, work)
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    rec = {"version": 1, "category": category,
           "title": sanitize_text(title, 80) or None,
           "views": int(views) if views is not None and views >= 0 else None,
           "likes": int(likes) if likes is not None and likes >= 0 else None,
           "added": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "features": feats}
    _write_json(styles_root(workspace) / category / "refs" / f"{ref_id}.json",
                rec)
    rebuild_profile(workspace, category)
    rec["id"] = ref_id
    return rec


# ---------------------------------------------------------------- profile
def _weight(ref: dict) -> float:
    v = _num(ref.get("views"))
    return math.log10(v + 10) if v is not None and v >= 0 else 1.0


def _wquant(pairs: list[tuple[float, float]], q: float) -> float:
    pairs = sorted(pairs)
    total = sum(w for _, w in pairs)
    acc = 0.0
    for x, w in pairs:
        acc += w
        if acc >= q * total - 1e-9:
            return x
    return pairs[-1][0]


def build_profile(category: str, refs: list[dict]) -> dict:
    feats = {}
    for name in FEATURES:
        pairs = []
        for r in refs:
            x = _num(r["features"].get(name)) if isinstance(
                r.get("features"), dict) else None
            if x is not None:
                pairs.append((x, _weight(r)))
        if pairs:
            feats[name] = {"median": round(_wquant(pairs, 0.5), 3),
                           "low": round(_wquant(pairs, 0.25), 3),
                           "high": round(_wquant(pairs, 0.75), 3),
                           "n": len(pairs)}
    vertical = [r for r in refs if r.get("features", {}).get("aspect")
                == "vertical"]
    return {"version": 1, "category": category, "refs": len(refs),
            "weighted_by_views": any(_num(r.get("views")) is not None
                                     for r in refs),
            "vertical_share": round(len(vertical) / len(refs), 2)
            if refs else None,
            "features": feats,
            "updated": datetime.now(timezone.utc).isoformat(
                timespec="seconds")}


def style_text(profile: dict, label: str) -> str:
    """The category's "skill": the profile as plain guidance."""
    f = profile.get("features") or {}
    n = profile.get("refs") or 0
    if not n:
        return ""

    def rng(k, fmt="{:.0f}"):
        x = f.get(k)
        if not x:
            return None
        lo, hi = fmt.format(x["low"]), fmt.format(x["high"])
        return (lo if lo == hi else f"{lo}-{hi}", fmt.format(x["median"]))
    lines = [f"Style references: {label}, {n} well-performing short"
             f"{'s' if n != 1 else ''}"
             + (" (weighted by views)" if profile.get("weighted_by_views")
                else "") + "."]
    d = rng("duration_sec")
    if d:
        lines.append(f"- They run {d[0]} s (typical {d[1]} s): pick moments "
                     "that fit that length.")
    fs = rng("first_speech_sec", "{:.1f}")
    if fs:
        lines.append(f"- Speech starts by {fs[1]} s: start clips on a line "
                     "that grabs attention, not on silence.")
    wps = rng("words_per_sec", "{:.1f}")
    if wps:
        fast = f["words_per_sec"]["median"] >= 2.8
        lines.append(f"- About {wps[1]} words per second: " +
                     ("favour dense, fast talking over slow stretches."
                      if fast else "a relaxed pace is fine; keep it "
                      "moving, but don't force rapid talking."))
    sr = f.get("speech_ratio")
    if sr:
        lines.append(f"- Talking fills about {sr['median']:.0f}% of the "
                     "time" + (": reactions and action without words work "
                               "too." if sr["median"] < 55 else "."))
    c = rng("cuts_per_min", "{:.0f}")
    if c and f["cuts_per_min"]["median"] >= 1:
        lines.append(f"- About {c[1]} cuts per minute ({c[0]}): pick "
                     "moments with something new every few seconds.")
    elif c:
        lines.append("- Mostly one continuous shot: the moment itself "
                     "has to carry the clip.")
    fy = f.get("face_y")
    if fy and fy["median"] < 0.38:
        lines.append("- The face sits in the top part of the frame "
                     "(facecam over the main view).")
    return "\n".join(lines)


def rebuild_profile(workspace: Path, category: str) -> dict:
    refs = list_refs(workspace, category)
    prof = build_profile(category, refs)
    label = next((c["label"] for c in categories(workspace)
                  if c["id"] == category), category)
    d = styles_root(workspace) / category
    _write_json(d / "profile.json", prof)
    try:
        (d / "style.md").write_text(
            f"# {label} style\n\n" + (style_text(prof, label) or
                                      "No references yet.") + "\n",
            encoding="utf-8", newline="\n")
    except OSError:
        print("[styles] style.md not written")
    return prof


def load_profile(workspace: Path, category: str) -> dict | None:
    if not valid_category(category):
        return None
    try:
        p = json.loads((styles_root(workspace) / category / "profile.json")
                       .read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(p, dict) or not isinstance(p.get("features"), dict) \
            or not isinstance(p.get("refs"), int) \
            or isinstance(p.get("refs"), bool):
        return None
    clean = {}
    for k, v in p["features"].items():
        if k in FEATURES and isinstance(v, dict) and all(
                _num(v.get(x)) is not None for x in ("median", "low", "high")):
            clean[k] = {x: _num(v[x]) for x in ("median", "low", "high")}
    p["features"] = clean
    return p


# ---------------------------------------------------------------- jobs
def write_job_style(job_dir: Path, category: str) -> None:
    _write_json(Path(job_dir) / JOB_FILE, {"category": category})


def read_job_style(job_dir: Path) -> str | None:
    try:
        d = json.loads((Path(job_dir) / JOB_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    cat = d.get("category") if isinstance(d, dict) else None
    return cat if valid_category(cat) else None


@dataclass
class JobStyle:
    category: str
    label: str
    recipe: str | None
    text: str          # guidance for the highlight model ("" = none yet)
    refs: int


def job_style(workspace: Path, job_dir: Path) -> JobStyle | None:
    """What the pipeline applies for this job; records it in style.json."""
    cat = read_job_style(job_dir)
    if cat is None:
        return None
    meta = next((c for c in categories(workspace) if c["id"] == cat), None)
    label = meta["label"] if meta else cat
    prof = load_profile(workspace, cat)
    text = style_text(prof, label) if prof else ""
    st = JobStyle(cat, label, meta["recipe"] if meta else None, text,
                  prof["refs"] if prof else 0)
    try:
        _write_json(Path(job_dir) / JOB_FILE,
                    {"category": cat, "label": label, "refs_used": st.refs,
                     "profile_updated": prof.get("updated") if prof else None,
                     "guidance": text or None})
    except OSError:
        print("[styles] style.json not updated")
    return st
