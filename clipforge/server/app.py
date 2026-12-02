"""
Module 7b — ClipForge web server.

Single-user prototype server. Run with:
    python -m clipforge.cli serve
Then open http://localhost:8100 (or the CLIPFORGE_PORT set in .env)

Design notes for later scaling (deliberately NOT built yet):
  - jobs run in a background thread pool (fine for one user; swap for a
    real queue like Celery/Redis when multi-user)
  - no auth (add before exposing beyond localhost)
"""
from __future__ import annotations

import math
import shutil
import sys
import threading
import traceback
import uuid
from pathlib import Path

from fastapi import Body, FastAPI, Form, HTTPException, Query, UploadFile
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from clipforge.common.manifest import (
    Manifest, Stage, is_safe_job_id, new_job_id,
)
from clipforge.highlight.schema import ZERO_CLIPS_WARNING, CandidateSet
from clipforge.ingest.ingest import SUPPORTED_EXTENSIONS, IngestError, ingest
from clipforge.pipeline import PipelineConfig, run_pipeline
from clipforge.refine.refine import RefinedSet
from clipforge.quality.gate import page_summary
from clipforge.quality.report import load_report
from clipforge.campaigns import job_campaign_id, read_job_campaign
from clipforge.capture import read_segment_record
from clipforge import edit as hand_edit
from clipforge.common.errors import page_error
from clipforge import styles as style_lib
from clipforge.review.store import (
    Review, export_examples, job_metrics, load_reviews, upsert_review,
    workspace_metrics,
)

STATIC = Path(__file__).parent / "static"

MAX_STEM_CHARS = 100
UNREADABLE_VIDEO = ("Could not read this file as a video. Check that it is a "
                    "complete video with an audio track.")


def _clean_filename(raw: str | None) -> str:
    """Last path component of an uploaded filename ('' if there is none).

    The stem is truncated so a very long name can't exceed filesystem limits;
    the extension is kept."""
    name = Path((raw or "").replace("\\", "/")).name
    if name in (".", ".."):
        return ""
    p = Path(name)
    return p.stem[:MAX_STEM_CHARS] + p.suffix[:16]


class ReviewIn(BaseModel):
    decision: str
    adjusted_start: float | None = None
    adjusted_end: float | None = None
    note: str = ""


def create_app(workspace: Path, config: PipelineConfig | None = None,
               sync_pipeline: bool = False) -> FastAPI:
    """sync_pipeline=True runs stages inline (used by tests)."""
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    cfg = config or PipelineConfig()
    app = FastAPI(title="ClipForge")
    progress: dict[str, str] = {}       # job_id -> live status line
    running: set[str] = set()           # job_ids whose pipeline is executing
    running_lock = threading.Lock()
    editing: dict[tuple[str, int], str] = {}   # (job, clip) -> rendering|failed

    # ------------------------------------------------------------- helpers

    def job_dir(job_id: str) -> Path:
        d = workspace / job_id
        if not is_safe_job_id(job_id) or not (d / "manifest.json").exists():
            raise HTTPException(404, "unknown job")
        return d

    def run_bg(jid: str) -> None:
        # caller has already added jid to `running`
        try:
            progress[jid] = "starting…"
            run_pipeline(workspace / jid, cfg,
                         progress=lambda s: progress.__setitem__(jid, s))
        except Exception:  # noqa: BLE001 — error already in manifest
            progress[jid] = "failed"
            traceback.print_exc()
        finally:
            with running_lock:
                running.discard(jid)

    def start_run(jid: str) -> bool:
        """Start the pipeline for jid unless it is already running."""
        with running_lock:
            if jid in running or any(k[0] == jid and v == "rendering"
                                     for k, v in editing.items()):
                return False
            running.add(jid)
        if sync_pipeline:
            run_bg(jid)
        else:
            threading.Thread(target=run_bg, args=(jid,), daemon=True).start()
        return True

    def _check_clip_exists(d: Path, cid: int) -> None:
        """404 for a clip id the job does not have (once clips exist)."""
        m = Manifest.load(d)
        if m.refined_path and (d / m.refined_path).exists() and \
                all(c.id != cid for c in RefinedSet.load(d / m.refined_path).clips):
            raise HTTPException(404, "unknown clip")

    def _check_trim(d: Path, cid: int, body: ReviewIn) -> None:
        """400 unless the trim lies inside the source and start < end."""
        a, b = body.adjusted_start, body.adjusted_end
        if a is None and b is None:
            return
        m = Manifest.load(d)
        dur = m.source.duration_sec if m.source else None
        for name, v in (("start", a), ("end", b)):
            if v is None:
                continue
            # written so that NaN fails too
            if not (math.isfinite(v) and v >= 0 and (dur is None or v <= dur)):
                lim = f"0 and {dur:g} s" if dur is not None else "0 and the source length"
                raise HTTPException(
                    400, f"trim {name} must be between {lim}")
        # a one-sided trim is compared with the clip's own other boundary
        start, end = a, b
        if (a is None or b is None) and m.refined_path \
                and (d / m.refined_path).exists():
            clip = next((c for c in RefinedSet.load(d / m.refined_path).clips
                         if c.id == cid), None)
            if clip is not None:
                start = clip.start if a is None else a
                end = clip.end if b is None else b
        if start is not None and end is not None and start >= end:
            raise HTTPException(400, "trim start must be before trim end")

    # -------------------------------------------------------------- routes

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    # A plain `def` on purpose: FastAPI runs it in a worker thread, so the
    # blocking copy + ffmpeg ingest never stalls the event loop (and with it
    # every other request).
    @app.post("/api/jobs")
    def create_job(file: UploadFile, category: str | None = Form(None)):
        name = _clean_filename(file.filename)
        category = (category or "").strip() or None
        if category is not None and category not in {
                c["id"] for c in style_lib.categories(workspace)}:
            raise HTTPException(400, style_lib.BAD_CATEGORY)
        ext = Path(name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                400, f"Unsupported file type '{ext}'. Accepted video types: "
                     f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        # stage under the ORIGINAL filename so the manifest records it
        stage_dir = workspace / ".uploads" / uuid.uuid4().hex[:8]
        stage_dir.mkdir(parents=True, exist_ok=True)
        jid = new_job_id()
        try:
            tmp = stage_dir / name
            try:
                with tmp.open("wb") as f:
                    shutil.copyfileobj(file.file, f)
            except OSError:
                raise HTTPException(400, "Could not store the uploaded file")
            if tmp.stat().st_size == 0:
                raise HTTPException(400, "Uploaded file is empty")
            try:
                m = ingest(tmp, workspace, job_id=jid)
            except IngestError as e:
                shutil.rmtree(workspace / jid, ignore_errors=True)
                # the full text can hold paths and raw ffprobe output: log it
                # here, tell the user only the fixed sentence
                print(f"ingest rejected {name!r}: {e}", file=sys.stderr)
                raise HTTPException(400, UNREADABLE_VIDEO)
            except Exception:  # noqa: BLE001 — don't leak internals
                shutil.rmtree(workspace / jid, ignore_errors=True)
                traceback.print_exc()
                raise HTTPException(500, "Could not process the upload")
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
        if category is not None:
            try:
                style_lib.write_job_style(workspace / m.job_id, category)
            except OSError:
                print("[styles] style.json not written; editing without a style")
        start_run(m.job_id)
        return {"job_id": m.job_id}

    # ------------------------------------------------------ F65 style library
    analyzing: dict[str, int] = {}          # category -> references in progress
    ref_failed: dict[str, int] = {}         # category -> rejected this server run

    def _cat(cat: str) -> dict:
        meta = next((c for c in style_lib.categories(workspace)
                     if c["id"] == cat), None)
        if meta is None:
            raise HTTPException(404, "unknown video type")
        return meta

    def _summary(meta: dict) -> dict:
        prof = style_lib.load_profile(workspace, meta["id"])
        return {"id": meta["id"], "label": meta["label"],
                "recipe": meta["recipe"], "refs": meta["refs"],
                "analyzing": analyzing.get(meta["id"], 0),
                "failed": ref_failed.get(meta["id"], 0),
                "profile": prof,
                "text": style_lib.style_text(prof, meta["label"]) if prof
                else ""}

    @app.get("/api/styles")
    def list_styles():
        return {"started": style_lib.library_started(workspace),
                "categories": [_summary(c)
                               for c in style_lib.categories(workspace)]}

    @app.post("/api/styles/start")
    def start_styles():
        style_lib.styles_root(workspace).mkdir(parents=True, exist_ok=True)
        return {"ok": True}

    @app.get("/api/styles/{cat}")
    def get_style(cat: str):
        meta = _cat(cat)
        out = _summary(meta)
        out["references"] = [
            {k: r.get(k) for k in ("id", "title", "views", "likes", "added",
                                   "features")}
            for r in style_lib.list_refs(workspace, cat)]
        return out

    def _analyze_bg(cat: str, path: Path, stage_dir: Path, meta: dict):
        try:
            from clipforge.reframe.detect import get_detector
            from clipforge.transcribe.backends import get_transcriber
            c = cfg.resolve()
            style_lib.add_reference(
                workspace, cat, path, transcriber=get_transcriber(c.asr_engine),
                detector=get_detector(c.detector), **meta)
        except style_lib.StyleError as exc:
            print(f"[styles] reference rejected: {exc}")
            with running_lock:
                ref_failed[cat] = ref_failed.get(cat, 0) + 1
        except Exception:  # noqa: BLE001 - logged, the count drops
            traceback.print_exc()
            with running_lock:
                ref_failed[cat] = ref_failed.get(cat, 0) + 1
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)   # never keep the video
            with running_lock:
                analyzing[cat] = max(0, analyzing.get(cat, 1) - 1)

    @app.post("/api/styles/{cat}/refs", status_code=202)
    def add_style_ref(cat: str, file: UploadFile,
                      views: str | None = Form(None),
                      likes: str | None = Form(None),
                      title: str | None = Form(None)):
        _cat(cat)
        name = _clean_filename(file.filename)
        if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(400, style_lib.BAD_REFERENCE)

        def count(v):
            v = (v or "").replace(",", "").strip()
            if not v:
                return None
            if not v.isdigit() or len(v) > 15:
                raise HTTPException(400, "Views and likes must be whole numbers.")
            return int(v)
        meta = {"views": count(views), "likes": count(likes), "title": title}
        stage_dir = workspace / ".uploads" / ("ref_" + uuid.uuid4().hex[:8])
        stage_dir.mkdir(parents=True, exist_ok=True)
        tmp = stage_dir / name
        try:
            with tmp.open("wb") as f:
                shutil.copyfileobj(file.file, f)
        except OSError:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise HTTPException(400, "Could not store the uploaded file")
        with running_lock:
            analyzing[cat] = analyzing.get(cat, 0) + 1
        if sync_pipeline:
            _analyze_bg(cat, tmp, stage_dir, meta)
        else:
            threading.Thread(target=_analyze_bg,
                             args=(cat, tmp, stage_dir, meta),
                             daemon=True).start()
        return {"ok": True}

    @app.delete("/api/styles/{cat}/refs/{ref_id}")
    def delete_style_ref(cat: str, ref_id: str):
        _cat(cat)
        if not style_lib.delete_ref(workspace, cat, ref_id):
            raise HTTPException(404, "unknown reference")
        return {"ok": True}

    @app.post("/api/jobs/{jid}/rerun")
    def rerun(jid: str):
        job_dir(jid)
        if not start_run(jid):
            raise HTTPException(409, "job is already running")
        return {"ok": True}

    def segment_info(d: Path) -> dict | None:
        """Which recording and segment a recorded job is (F58), else None."""
        seg = read_segment_record(d)
        return {"session": seg["session"], "index": seg["index"]} if seg else None

    def clip_gate(d: Path, clip_id: int) -> dict | None:
        """The gate's decision for one clip as the page shows it (F62). A
        missing or damaged report only hides the gate line."""
        try:
            report = load_report(d, clip_id)
        except (OSError, ValueError, RecursionError):
            return None
        return page_summary(getattr(report, "gate", None)) if report else None

    def public_error(m: Manifest) -> str | None:
        """The failure sentence the page shows. Stages save the raw
        exception text in the manifest (kept there and in the server log
        for debugging); only fixed sentences reach the page."""
        return page_error(m.error, m.failed_stage, m.job_id) \
            if m.is_failed else None

    def edit_state(d: Path, jid: str, cid: int) -> str | None:
        """rendering | failed (this server run) | edited | None (F64)."""
        st = editing.get((jid, cid))
        if st:
            return st
        return "edited" if hand_edit.edit_path(d, cid).exists() else None

    def video_version(d: Path, cid: int) -> int:
        """Changes whenever the clip's video is replaced, so the page can
        load the new render instead of a cached one."""
        try:
            return hand_edit.video_path(d, cid).stat().st_mtime_ns // 1000
        except OSError:
            return 0

    def zero_clip_warning(d: Path, m: Manifest) -> str | None:
        """The fixed sentence for a finished job that has no clips."""
        if m.is_failed or m.job_id in running or \
                not m.is_at_least(Stage.RENDERED):
            return None      # cheap checks first: refined.json only for done jobs
        try:
            if m.refined_path and \
                    RefinedSet.load(d / m.refined_path).clips:
                return None
        except (OSError, ValueError):
            return None            # unreadable: not a proven "no clips"
        return ZERO_CLIPS_WARNING

    @app.get("/api/jobs")
    def list_jobs():
        out = []
        for d in sorted(workspace.iterdir(), reverse=True):
            if not is_safe_job_id(d.name) or \
                    not (d / "manifest.json").exists():
                continue
            m = Manifest.load(d)
            out.append({
                "job_id": m.job_id,
                "stage": m.stage.value,
                "failed": m.is_failed,
                "error": public_error(m),
                "progress": progress.get(m.job_id, ""),
                "running": m.job_id in running,
                "editing": any(k[0] == m.job_id and v == "rendering"
                               for k, v in list(editing.items())),
                "filename": m.source.original_filename if m.source else "?",
                "duration": m.source.duration_sec if m.source else 0,
                "warning": zero_clip_warning(d, m),
                "campaign": job_campaign_id(d),
                "segment": segment_info(d),
            })
        return out

    @app.get("/api/jobs/{jid}")
    def job_detail(jid: str):
        d = job_dir(jid)
        m = Manifest.load(d)
        detail = {
            "job_id": m.job_id, "stage": m.stage.value,
            "failed": m.is_failed, "error": public_error(m),
            "progress": progress.get(jid, ""),
            "running": jid in running,
            "source": m.source.model_dump() if m.source else None,
            "history": [h.model_dump() for h in m.history],
            "clips": [], "metrics": None,
            "warning": zero_clip_warning(d, m),
            "campaign": job_campaign_id(d),
            "segment": segment_info(d),
        }
        if m.candidates_path and (d / m.candidates_path).exists():
            cands = {c.id: c for c in
                     CandidateSet.load(d / m.candidates_path).candidates}
        else:
            cands = {}
        if m.refined_path and (d / m.refined_path).exists():
            reviews = load_reviews(d)
            rendered = m.is_at_least(Stage.RENDERED)
            for c in RefinedSet.load(d / m.refined_path).clips:
                r = reviews.get(c.id)
                cand = cands.get(c.candidate_id)
                gate = clip_gate(d, c.id)
                detail["clips"].append({
                    "id": c.id, "start": c.start, "end": c.end,
                    "duration": round(c.duration, 1),
                    "score": c.score, "hook": c.hook, "type": c.type,
                    "reason": cand.reason if cand else "",
                    # enforce mode deletes a removed clip's video
                    "video_ready": rendered and not (gate and gate["removed"]),
                    "review": r.model_dump() if r else None,
                    "gate": gate,
                    "edit_state": edit_state(d, jid, c.id),
                    "video_v": video_version(d, c.id),
                })
            detail["metrics"] = job_metrics(d)
        return detail

    @app.get("/api/jobs/{jid}/clips/{cid}/video")
    def clip_video(jid: str, cid: int = PathParam(ge=0)):
        p = job_dir(jid) / "renders" / f"clip_{cid:03d}.mp4"
        if not p.exists():
            raise HTTPException(404, "clip not rendered yet")
        return FileResponse(p, media_type="video/mp4")

    @app.get("/api/jobs/{jid}/clips/{cid}/qa")
    def clip_qa(jid: str, cid: int = PathParam(ge=0)):
        p = job_dir(jid) / "renders" / f"clip_{cid:03d}_qa.png"
        if not p.exists():
            raise HTTPException(404, "no QA sheet")
        return FileResponse(p, media_type="image/png")

    @app.post("/api/jobs/{jid}/clips/{cid}/review")
    def review_clip(jid: str, cid: int = PathParam(ge=0), *, body: ReviewIn):
        if body.decision not in ("approved", "rejected"):
            raise HTTPException(400, "decision must be approved|rejected")
        d = job_dir(jid)
        _check_clip_exists(d, cid)
        _check_trim(d, cid, body)
        upsert_review(d, Review(clip_id=cid, decision=body.decision,
                                adjusted_start=body.adjusted_start,
                                adjusted_end=body.adjusted_end, note=body.note))
        return {"ok": True, "metrics": job_metrics(d)}

    # ------------------------------------------------------ F64 hand edit
    def _edit_context(jid: str, cid: int):
        d = job_dir(jid)
        m = Manifest.load(d)
        if not m.is_at_least(Stage.RENDERED) or not m.refined_path:
            raise HTTPException(409, "the clip is not rendered yet")
        clip = next((c for c in RefinedSet.load(d / m.refined_path).clips
                     if c.id == cid), None)
        if clip is None:
            raise HTTPException(404, "unknown clip")
        dur = (m.source.duration_sec if m.source else None) or clip.end
        return d, m, clip, float(dur)

    def _edit_layout(d: Path, m: Manifest):
        """The layout the pipeline rendered this job with (recipe + creator),
        or None for the face-tracked crop. Best-effort: any problem means
        the face crop, never a failed edit."""
        try:
            from clipforge.recipes import load_recipe, read_record
            rec = read_record(d)
            if rec is None:
                return None
            recipe = load_recipe(rec["name"])
            if recipe.layout == "face":
                return None
            from clipforge.layout import choose_layout
            return choose_layout(recipe.layout, workspace, cfg.creator,
                                 m.ingest.normalized_width,
                                 m.ingest.normalized_height)
        except Exception:  # noqa: BLE001 - layout is best-effort
            print("[edit] layout unavailable, using the face crop")
            return None

    @app.get("/api/jobs/{jid}/clips/{cid}/edit")
    def get_edit(jid: str, cid: int = PathParam(ge=0)):
        d, m, clip, dur = _edit_context(jid, cid)
        saved = hand_edit.load_edit(d, cid, dur)
        e = saved
        if e is None:
            from clipforge.transcribe.schema import Transcript
            words = Transcript.load(d / m.transcript_path).words \
                if m.transcript_path else []
            e = hand_edit.default_edit(clip, words, dur,
                                       load_reviews(d).get(cid))
        w0, w1 = hand_edit.window(min(clip.start, e.ranges[0][0]),
                                  max(clip.end, e.ranges[-1][1]), dur)
        return {"edit": e.to_json(), "saved": saved is not None,
                "window": [round(w0, 3), round(w1, 3)],
                "clip": [clip.start, clip.end],
                "source_duration": dur,
                "state": edit_state(d, jid, cid),
                "can_reset": hand_edit.auto_path(d, cid).exists(),
                "limits": {"min_piece": hand_edit.MIN_PIECE_SEC,
                           "max_total": hand_edit.MAX_TOTAL_SEC}}

    def _render_edit_bg(jid: str, d: Path, e) -> None:
        try:
            m = Manifest.load(d)
            camp = read_job_campaign(d)
            hand_edit.render_edit(
                d, e, layout=_edit_layout(d, m),
                disclosure=camp.disclosure_text if camp else None)
            with running_lock:
                editing.pop((jid, e.clip_id), None)
        except Exception:  # noqa: BLE001 - logged; the page shows "failed"
            traceback.print_exc()
            with running_lock:
                editing[(jid, e.clip_id)] = "failed"

    @app.post("/api/jobs/{jid}/clips/{cid}/edit", status_code=202)
    def save_edit(jid: str, cid: int = PathParam(ge=0),
                  body: dict = Body(...)):
        d, m, clip, dur = _edit_context(jid, cid)
        try:
            e = hand_edit.parse_edit(body, cid, dur)
        except hand_edit.EditError as exc:
            raise HTTPException(400, str(exc))
        with running_lock:
            if jid in running:
                raise HTTPException(409, "job is already running")
            if editing.get((jid, cid)) == "rendering":
                raise HTTPException(409, "this clip is already rendering")
            editing[(jid, cid)] = "rendering"
        if sync_pipeline:
            _render_edit_bg(jid, d, e)
        else:
            threading.Thread(target=_render_edit_bg, args=(jid, d, e),
                             daemon=True).start()
        return {"ok": True}

    @app.post("/api/jobs/{jid}/clips/{cid}/edit/reset")
    def reset_edit(jid: str, cid: int = PathParam(ge=0)):
        d, _m, _clip, _dur = _edit_context(jid, cid)
        with running_lock:
            if editing.get((jid, cid)) == "rendering":
                raise HTTPException(409, "this clip is already rendering")
        try:
            hand_edit.reset_edit(d, cid)
        except hand_edit.EditError as exc:
            raise HTTPException(400, str(exc))
        with running_lock:
            editing.pop((jid, cid), None)
        return {"ok": True}

    @app.get("/api/jobs/{jid}/source")
    def source_video(jid: str):
        """The job's working copy, for the editor's monitor (F64)."""
        d = job_dir(jid)
        m = Manifest.load(d)
        p = d / m.ingest.normalized_video if m.ingest else None
        if p is None or not p.exists():
            raise HTTPException(404, "source not ready")
        return FileResponse(p, media_type="video/mp4")

    @app.get("/api/jobs/{jid}/waveform")
    def source_waveform(jid: str, start: float = Query(...),
                        end: float = Query(...)):
        d = job_dir(jid)
        m = Manifest.load(d)
        dur = m.source.duration_sec if m.source else None
        if m.ingest is None or dur is None:
            raise HTTPException(404, "source not ready")
        if not (math.isfinite(start) and math.isfinite(end)
                and 0 <= start < end <= dur + 1e-3
                and end - start <= hand_edit.MAX_WAVE_SEC):
            raise HTTPException(400, "waveform range is out of bounds")
        try:
            peaks = hand_edit.waveform(d / m.ingest.normalized_video,
                                       start, min(end, dur))
        except (hand_edit.EditError, OSError) as exc:
            print(f"[edit] waveform failed: {type(exc).__name__}")
            raise HTTPException(500, "The waveform could not be read.")
        return {"rate": hand_edit.WAVE_RATE, "start": start, "peaks": peaks}

    @app.post("/api/jobs/{jid}/export-examples")
    def export_feedback(jid: str):
        d = job_dir(jid)
        ex_dir = Path(cfg.examples_dir) if cfg.examples_dir \
            else workspace.parent / "examples"
        written = export_examples(d, ex_dir)
        return {"written": [p.name for p in written],
                "examples_dir": str(ex_dir)}

    @app.get("/api/metrics")
    def metrics():
        return workspace_metrics(workspace)

    @app.exception_handler(Exception)
    async def unhandled(request, exc):
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"detail": "Internal error"})

    return app
