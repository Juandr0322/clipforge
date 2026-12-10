"""
Intake from a joined campaign's sources (F67).

    intake_source(workspace, campaign, url, adapter) -> IntakeResult

pulls a Dropbox shared folder (or file) or one YouTube video that the
campaign lists in its `sources` (campaigns.json, F66), and turns every new
video file into a normal ingested job with the campaign snapshot
(campaign.json, with the profile) and a provenance.json saying where it
came from. The CLI command (`clipforge intake`) is added in F74.

Rules:
- Only a joined, unexpired campaign with budget left and a loadable profile
  (check_capture), only a link listed in its sources, and for YouTube only a
  video whose owner (from metadata) is a listed channel. Everything else is
  refused with a fixed sentence (CampaignRefused) before anything is
  downloaded or written.
- A Dropbox shared link works like a password. It is never logged, put in an
  error, or written into a job, the index or provenance: they carry the
  redacted source_id (a hash of the link) instead.
- Zip members are never extracted by name: each one is copied to a numbered
  temp file inside workspace/captures/intake-*/, so '..', absolute paths and
  symlinks cannot write anywhere else (they are skipped and counted anyway,
  as are non-video files and members over the size cap). The temp dir is
  removed afterwards.
- Zip bombs: members that expand more than MAX_COMPRESSION_RATIO times are
  skipped, and at most max_bytes are extracted from one zip in all.
- SHA-256 dedupe per campaign across the workspace (dedupe.py): the same
  bytes from two sources of one campaign make one job, and re-running an
  intake creates nothing new.
- campaign.json and provenance.json are written into the job dir before
  ingest writes manifest.json (the state machine), so a crash can never
  leave an ingested job without them. A file that fails to ingest leaves no
  job dir behind and is reported with a fixed sentence.
- The index lock is in-process only (review.store.job_lock): the CLI and the
  server must not run intake on the same workspace at the same time.
"""
from __future__ import annotations

import json
import re
import shutil
import stat
import uuid
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Callable, Optional

from clipforge.campaigns import (
    Campaign, CampaignRefused, check_capture, write_job_campaign,
)
from clipforge.capture import CAPTURES_DIR, UNKNOWN_OWNER
from clipforge.common.manifest import Manifest
from clipforge.intake.adapters import (
    DOWNLOAD_FAILED, MAX_DOWNLOAD_BYTES, TOO_LARGE, WRONG_ADAPTER,
    IntakeError, MockAdapter, SourceAdapter, dropbox_download_url,
    dropbox_key, get_adapter, source_id, youtube_canonical, youtube_video_id,
)
from clipforge.intake.dedupe import (
    existing_job, index_lock, load_index, save_index, sha256_file, sha_key,
    youtube_key,
)
from clipforge.review.store import replace_with_retry

PROVENANCE_FILE = "provenance.json"
VIDEO_EXTENSIONS = (".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi")
MAX_ZIP_MEMBERS = 5000
# video barely compresses; a member that expands more than this is a bomb
MAX_COMPRESSION_RATIO = 100
ITEM_MAX_CHARS = 300

# fixed sentences (no link, path or job id)
NOT_LISTED = ("That link is not one of the campaign's intake sources, so "
              "ClipForge will not fetch it.")
NOT_OWNER = ("That video is not from a channel listed in the campaign's "
             "sources, so ClipForge will not fetch it.")
LIVE_VIDEO = ("That video is live or has not aired yet, so intake will not "
              "fetch it. Use `clipforge record` for live streams.")
INGEST_FAILED = "That file could not be ingested, so no job was made for it."
DUPLICATE = "Already ingested (same SHA-256)."
DUPLICATE_ITEM = "Already ingested (same video)."

_DRIVE_RE = re.compile(r"[A-Za-z]:")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


@dataclass
class IntakeResult:
    kind: str                     # dropbox | youtube
    source: str                   # redacted source id or the video link
    campaign: str
    jobs: list = field(default_factory=list)          # new job ids
    duplicates: list = field(default_factory=list)    # {item, job_id, reason}
    skipped: dict = field(default_factory=dict)       # reason -> count
    failed: list = field(default_factory=list)        # {item, error}

    def skip(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1

    def to_json(self) -> dict:
        return asdict(self)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean_item(name: str) -> str:
    """A member path or file name made safe to store and show."""
    name = _CTRL_RE.sub("", name.replace("\\", "/"))
    return name[-ITEM_MAX_CHARS:] or "file"


def _is_video(name: str) -> bool:
    return PurePosixPath(name.replace("\\", "/")).suffix.lower() \
        in VIDEO_EXTENSIONS


# ------------------------------------------------------------- zip members
def member_problem(info: zipfile.ZipInfo, max_bytes: int) -> Optional[str]:
    """Why a zip member is skipped (None = take it). Directories are not
    members we skip, the caller ignores them."""
    name = info.filename
    norm = name.replace("\\", "/")
    parts = norm.split("/")
    if (not norm.strip() or norm.startswith("/") or _DRIVE_RE.match(norm)
            or ".." in parts or "\x00" in name):
        return "unsafe_path"
    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode):
        return "symlink"
    if not _is_video(norm):
        return "not_video"
    if info.file_size > max_bytes:
        return "too_large"
    if info.file_size > 0 and (info.compress_size <= 0 or
                               info.file_size / info.compress_size
                               > MAX_COMPRESSION_RATIO):
        return "compression_ratio"      # a zip bomb, not a video
    return None


def _copy_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, out: Path,
                 max_bytes: int) -> Optional[int]:
    """Copy one member to `out`, stopping past max_bytes (the size in the
    zip header can lie). The bytes copied, or None when it was too large.
    Any error removes the partial file before it propagates."""
    got = 0
    try:
        with zf.open(info) as src, open(out, "wb") as dst:
            while True:
                block = src.read(1 << 20)
                if not block:
                    return got
                got += len(block)
                if got > max_bytes:
                    break
                dst.write(block)
    except BaseException:
        out.unlink(missing_ok=True)
        raise
    out.unlink(missing_ok=True)
    return None


# ------------------------------------------------------------- job writing
def write_provenance(job_dir: Path, record: dict) -> None:
    path = Path(job_dir) / PROVENANCE_FILE
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8",
                       newline="\n")
        replace_with_retry(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_provenance(job_dir: Path) -> dict | None:
    """The job's provenance record, or None (missing or junk; never
    raises)."""
    try:
        d = json.loads((Path(job_dir) / PROVENANCE_FILE).read_text(
            encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return d if isinstance(d, dict) else None


def job_id_for(campaign: Campaign, sha: str) -> str:
    return f"{campaign.id}-in-{sha[:12]}"


class _Run:
    def __init__(self, workspace: Path, campaign: Campaign,
                 result: IntakeResult, ingest_fn: Callable):
        self.ws, self.campaign, self.result = workspace, campaign, result
        self.ingest_fn = ingest_fn

    def take(self, path: Path, item: str, prov: dict,
             item_key: Optional[str] = None) -> None:
        """Dedupe, ingest and record one file, all under the index lock (a
        second intake of the same file or video waits, then finds it)."""
        sha = sha256_file(path)
        key = sha_key(self.campaign.id, sha)
        with index_lock(self.ws):
            index = load_index(self.ws)
            hit = existing_job(self.ws, index, "sha256", key)
            reason = DUPLICATE
            if not hit and item_key:
                hit = existing_job(self.ws, index, "items", item_key)
                reason = DUPLICATE_ITEM
            if hit:
                self.result.duplicates.append(
                    {"item": item, "job_id": hit, "reason": reason})
                if item_key and index["items"].get(item_key) != hit:
                    index["items"][item_key] = hit
                    save_index(self.ws, index)
                return
            job_id = job_id_for(self.campaign, sha)
            job_dir = self.ws / job_id
            was_job = Manifest.path_for(job_dir).exists()
            try:
                # the records first: manifest.json, written last by ingest,
                # is what makes the dir a job
                job_dir.mkdir(parents=True, exist_ok=True)
                write_job_campaign(job_dir, self.campaign)
                write_provenance(job_dir, {
                    **prov, "item": item, "sha256": sha,
                    "fetched_at": _now(), "campaign": self.campaign.id})
                self.ingest_fn(path, self.ws, job_id=job_id)
            except Exception:  # noqa: BLE001 - any failure: no half job
                if not was_job:
                    shutil.rmtree(job_dir, ignore_errors=True)
                self.result.failed.append({"item": item,
                                           "error": INGEST_FAILED})
                return
            index["sha256"][key] = job_id
            if item_key:
                index["items"][item_key] = job_id
            save_index(self.ws, index)
            self.result.jobs.append(job_id)


# ------------------------------------------------------------- sources
def _classify(campaign: Campaign, url) -> tuple[str, str]:
    """('dropbox', key) or ('youtube', video id) for a link the campaign
    lists; CampaignRefused(NOT_LISTED) otherwise."""
    key = dropbox_key(url)
    if key is not None:
        listed = {dropbox_key(v) for k, v in campaign.sources
                  if k == "dropbox"}
        if key in listed:
            return "dropbox", key
        raise CampaignRefused(NOT_LISTED)
    vid = youtube_video_id(url)
    if vid is not None and any(k == "youtube" for k, _ in campaign.sources):
        return "youtube", vid
    raise CampaignRefused(NOT_LISTED)


def _owner_channel(campaign: Campaign, owner) -> str:
    if owner is None or not (owner.channel_id or owner.handle):
        raise CampaignRefused(UNKNOWN_OWNER)
    for k, ch in campaign.sources:
        if k != "youtube":
            continue
        if ch.startswith("@"):
            if isinstance(owner.handle, str) and \
                    owner.handle.lower() == ch.lower():
                return ch
        elif owner.channel_id == ch:
            return ch
    raise CampaignRefused(NOT_OWNER)


def _youtube(run: _Run, adapter, vid: str, tmp: Path, max_bytes: int):
    url = youtube_canonical(vid)
    owner = adapter.owner(url)
    channel = _owner_channel(run.campaign, owner)
    if owner.live_status in ("is_live", "is_upcoming"):
        raise CampaignRefused(LIVE_VIDEO)
    item_key = youtube_key(run.campaign.id, vid)
    with index_lock(run.ws):
        hit = existing_job(run.ws, load_index(run.ws), "items", item_key)
    if hit:
        run.result.duplicates.append(
            {"item": vid, "job_id": hit, "reason": DUPLICATE_ITEM})
        return
    d = adapter.download(url, tmp, max_bytes)
    if not d.path.is_file():
        raise IntakeError(DOWNLOAD_FAILED)
    if d.path.stat().st_size > max_bytes:
        raise IntakeError(TOO_LARGE)
    run.take(d.path, vid, {"kind": "youtube", "url": url, "channel": channel},
             item_key)


def _dropbox(run: _Run, adapter, url: str, tmp: Path, max_bytes: int,
             file_cap: int):
    sid = source_id(url)
    prov = {"kind": "dropbox", "url": sid, "source_id": sid, "channel": None}
    d = adapter.download(dropbox_download_url(url), tmp, max_bytes)
    if not d.path.is_file():
        raise IntakeError(DOWNLOAD_FAILED)
    if d.path.stat().st_size > max_bytes:
        raise IntakeError(TOO_LARGE)
    if not zipfile.is_zipfile(d.path):
        # a shared file link: the file itself
        name = _clean_item(PurePosixPath(
            (d.name or "").replace("\\", "/")).name)
        if not _is_video(name):
            run.result.skip("not_video")
            return
        target = tmp / f"item-000000{PurePosixPath(name).suffix.lower()}"
        d.path.replace(target)
        run.take(target, name, prov)
        return
    _take_zip(run, d.path, tmp, prov, max_bytes, file_cap)


def _take_zip(run: _Run, zip_path: Path, tmp: Path, prov: dict,
              max_bytes: int, file_cap: int) -> None:
    """Every acceptable member, one at a time: copied to a numbered temp
    file (never extracted by name), taken, deleted. At most max_bytes are
    extracted in all; a member whose declared size would pass that is
    skipped as too_large, and the copy itself stops at the real size."""
    total = 0
    failed = False
    try:
        with zipfile.ZipFile(zip_path) as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            for n, info in enumerate(infos):
                if n >= MAX_ZIP_MEMBERS:
                    run.result.skip("too_many")
                    continue
                why = member_problem(info, file_cap)
                if why:
                    run.result.skip(why)
                    continue
                cap = min(file_cap, max_bytes - total)
                if info.file_size > cap:
                    run.result.skip("too_large")
                    continue
                ext = PurePosixPath(info.filename.replace("\\", "/")) \
                    .suffix.lower()
                out = tmp / f"item-{n:06d}{ext}"
                try:
                    got = _copy_member(zf, info, out, cap)
                except (zipfile.BadZipFile, NotImplementedError,
                        RuntimeError, EOFError, ValueError):
                    # damaged, encrypted or lying about its size
                    out.unlink(missing_ok=True)
                    run.result.skip("corrupt")
                    continue
                if got is None:
                    run.result.skip("too_large")
                    continue
                total += got
                try:
                    run.take(out, _clean_item(info.filename), prov)
                finally:
                    out.unlink(missing_ok=True)
    except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError,
            RuntimeError, EOFError, OSError):
        # a disk error while copying: the message would name a temp path
        failed = True
    if failed:
        raise IntakeError(DOWNLOAD_FAILED)


def intake_source(workspace, campaign: Campaign, url: str,
                  adapter: Optional[SourceAdapter] = None, *,
                  today: Optional[date] = None,
                  max_bytes: int = MAX_DOWNLOAD_BYTES,
                  max_file_bytes: Optional[int] = None,
                  ingest_fn: Optional[Callable] = None) -> IntakeResult:
    """Fetch one listed source of `campaign` and ingest every new video in
    it. Raises CampaignRefused (not allowed) or IntakeError (download
    failed), both with fixed sentences; per-file outcomes are in the
    result. max_bytes caps the download, max_file_bytes (default: the
    same) each file in a zip. `adapter` defaults to get_adapter() for the source's kind;
    `ingest_fn` defaults to ingest.ingest (tests pass a fake)."""
    workspace = Path(workspace)
    # campaign-level rules of record/fetch: expired, no budget, bad profile
    # (channels[0] is always listed, so only those checks can refuse here)
    check_capture(campaign, campaign.channels[0], today)
    kind, key = _classify(campaign, url)
    if adapter is None:
        adapter = get_adapter(None, kind)
    if getattr(adapter, "kind", None) not in (kind, MockAdapter.kind):
        raise IntakeError(WRONG_ADAPTER)
    if ingest_fn is None:
        from clipforge.ingest.ingest import ingest as ingest_fn
    result = IntakeResult(
        kind=kind, campaign=campaign.id,
        source=(source_id(url) if kind == "dropbox"
                else youtube_canonical(key)))
    run = _Run(workspace, campaign, result, ingest_fn)
    tmp = workspace / CAPTURES_DIR / f"intake-{uuid.uuid4().hex[:12]}"
    tmp.mkdir(parents=True)
    try:
        if kind == "youtube":
            _youtube(run, adapter, key, tmp, max_bytes)
        else:
            file_cap = min(max_file_bytes or max_bytes, max_bytes)
            _dropbox(run, adapter, url, tmp, max_bytes, file_cap)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return result


__all__ = [
    "DUPLICATE", "DUPLICATE_ITEM", "INGEST_FAILED", "IntakeError",
    "IntakeResult", "LIVE_VIDEO", "NOT_LISTED", "NOT_OWNER", "PROVENANCE_FILE",
    "intake_source", "job_id_for", "member_problem", "read_provenance",
    "write_provenance",
]
