"""
SHA-256 dedupe index for intake (F67).

workspace/intake_index.json maps "<campaign id>:<sha256>" of every ingested
source file to its job id (and, for YouTube, "<campaign id>:youtube:<video
id>", so a re-run does not even download again). Dedupe is per campaign: a
file already taken for campaign A still makes a job for campaign B, with B's
campaign.json, because the two campaigns pay and route differently.

The index is read and written under review.store.job_lock (keyed on the
index file), through a unique temp file and os.replace, so two intakes in
one process never lose an entry. That lock is in-process only, like every
other job_lock user: the CLI and the server must not run intake on the same
workspace at the same time.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from contextlib import contextmanager
from pathlib import Path

from clipforge.common.manifest import is_safe_job_id
from clipforge.intake.adapters import IntakeError
from clipforge.review.store import job_lock, replace_with_retry

INDEX_FILE = "intake_index.json"
INDEX_BAD = ("intake_index.json could not be read. Fix or remove it, then "
             "run intake again.")
_CAMPAIGN = r"[a-z0-9][a-z0-9_-]{0,63}"
_SHA_RE = re.compile(_CAMPAIGN + r":[0-9a-f]{64}")
_ITEM_RE = re.compile(_CAMPAIGN + r":youtube:[A-Za-z0-9_-]{11}")


def sha_key(campaign_id: str, sha: str) -> str:
    return f"{campaign_id}:{sha}"


def youtube_key(campaign_id: str, video_id: str) -> str:
    return f"{campaign_id}:youtube:{video_id}"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def index_path(workspace: Path) -> Path:
    return Path(workspace) / INDEX_FILE


@contextmanager
def index_lock(workspace: Path):
    with job_lock(index_path(workspace)):
        yield


def _empty() -> dict:
    return {"sha256": {}, "items": {}}


def load_index(workspace: Path) -> dict:
    """{"sha256": {hash: job_id}, "items": {key: job_id}}; {} parts when
    there is no file. A damaged file is refused (IntakeError, INDEX_BAD):
    starting over from empty would ingest everything a second time."""
    path = index_path(workspace)
    with job_lock(path):
        if not path.exists():
            return _empty()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            raise IntakeError(INDEX_BAD) from None
    if not isinstance(data, dict):
        raise IntakeError(INDEX_BAD)
    out = _empty()
    for part, key_re in (("sha256", _SHA_RE), ("items", _ITEM_RE)):
        raw = data.get(part, {})
        if not isinstance(raw, dict):
            raise IntakeError(INDEX_BAD)
        for k, v in raw.items():
            if not (isinstance(k, str) and key_re.fullmatch(k)
                    and isinstance(v, str) and is_safe_job_id(v)):
                raise IntakeError(INDEX_BAD)
            out[part][k] = v
    return out


def save_index(workspace: Path, index: dict) -> None:
    path = index_path(workspace)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    with job_lock(path):
        try:
            tmp.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8", newline="\n")
            replace_with_retry(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


def existing_job(workspace: Path, index: dict, part: str,
                 key: str) -> str | None:
    """The job id recorded for `key`, if that job still exists (a job Diego
    deleted can be ingested again)."""
    job_id = index.get(part, {}).get(key)
    if job_id and (Path(workspace) / job_id).is_dir():
        return job_id
    return None


__all__ = ["INDEX_BAD", "INDEX_FILE", "existing_job", "index_lock",
           "index_path", "load_index", "save_index", "sha256_file",
           "sha_key", "youtube_key"]
