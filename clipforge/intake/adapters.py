"""
Intake source adapters (F67).

Every network or subprocess call of intake sits behind a SourceAdapter, so
tests swap in MockAdapter and never touch the network or run yt-dlp:

- DropboxSharedFolder: the public shared-link download (dl=1), which is a zip
  for a folder or the file itself for a file link. httpx, streamed, with a
  size cap. No API token, no login, no cookies, no auth header: redirects
  are followed by hand, only to Dropbox hosts, with the cookie jar cleared
  before every request.
- YouTube: yt-dlp, found with capture.find_tool. Its command lines never
  contain capture.FORBIDDEN_OPTIONS and ignore any yt-dlp config file (one
  could add cookies). The owner (channel id and @handle) comes from the
  video's metadata.
- MockAdapter: canned bytes and a canned owner; records what it was asked.

A Dropbox shared link works like a password: nothing here logs it, puts it
in an error, or writes it anywhere. source_id() gives the stable redacted id
that provenance records instead.
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import subprocess
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Protocol
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from clipforge.capture import FORBIDDEN_OPTIONS, NOT_INSTALLED, find_tool

# httpx and httpcore log every request URL at INFO/DEBUG; a Dropbox shared
# link is a credential, so they only ever log warnings and errors
for _name in ("httpx", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)

# 8 GiB: about four hours of 1080p60 stream footage
MAX_DOWNLOAD_BYTES = 8 * 1024 ** 3
MAX_REDIRECTS = 5
CHUNK = 1 << 20
YOUTUBE_TIMEOUT_SEC = 6 * 3600

DROPBOX_PREFIX = "https://www.dropbox.com/"
_DROPBOX_HOST_RE = re.compile(
    r"(www\.)?dropbox\.com|([a-z0-9-]+\.)*dropboxusercontent\.com")
YOUTUBE_HOSTS = ("www.youtube.com", "youtube.com", "m.youtube.com",
                 "youtu.be")
_VIDEO_ID_RE = re.compile(r"[A-Za-z0-9_-]{11}")

# fixed sentences: shown to Diego and recorded in results, never with a
# link, a path or tool output
DOWNLOAD_FAILED = ("The source could not be downloaded. Check that the link "
                   "still works, or try again later.")
TOO_LARGE = ("The download is larger than the intake size cap, so ClipForge "
             "stopped it.")
WRONG_ADAPTER = "That intake adapter cannot fetch this kind of source."


class IntakeError(Exception):
    """An intake step failed (fixed sentence, never a link or a path)."""


@dataclass(frozen=True)
class VideoOwner:
    video_id: Optional[str]
    channel_id: Optional[str]     # UC + 22 characters
    handle: Optional[str]         # @handle
    live_status: Optional[str] = None   # yt-dlp: is_live, is_upcoming, ...


@dataclass(frozen=True)
class Download:
    path: Path
    name: Optional[str] = None    # the server's file name (direct file link)


class SourceAdapter(Protocol):
    kind: str                     # "dropbox", "youtube" or "mock" (both)

    def owner(self, url: str) -> Optional[VideoOwner]: ...

    def download(self, url: str, dest: Path, max_bytes: int) -> Download: ...


# ------------------------------------------------------------------ links
def dropbox_key(url) -> Optional[str]:
    """The shared link without its dl= parameter and fragment, or None when
    it is not a https://www.dropbox.com/ link. Two spellings of one link
    (dl=0, dl=1, none) give the same key."""
    if not isinstance(url, str):
        return None
    url = url.strip()
    if (not url.startswith(DROPBOX_PREFIX) or len(url) > 500
            or any(ch.isspace() or ord(ch) < 32 for ch in url)):
        return None
    p = urlsplit(url)
    q = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
         if k != "dl"]
    return urlunsplit((p.scheme, p.netloc, p.path, urlencode(q), ""))


def dropbox_download_url(url: str) -> str:
    """The shared link with dl=1 (the direct download)."""
    key = dropbox_key(url)
    if key is None:
        raise IntakeError(DOWNLOAD_FAILED)
    p = urlsplit(key)
    q = parse_qsl(p.query, keep_blank_values=True) + [("dl", "1")]
    return urlunsplit((p.scheme, p.netloc, p.path, urlencode(q), ""))


def source_id(url: str) -> str:
    """Stable redacted id of a Dropbox shared link: safe to log and store."""
    key = dropbox_key(url) or ""
    return "dropbox-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def youtube_video_id(url) -> Optional[str]:
    """The video id of a single-video YouTube link (watch?v=, youtu.be/,
    /shorts/, /live/), or None."""
    if not isinstance(url, str) or len(url) > 500:
        return None
    try:
        p = urlsplit(url.strip())
    except ValueError:
        return None
    if p.scheme != "https" or (p.hostname or "") not in YOUTUBE_HOSTS:
        return None
    if p.port is not None or p.username or p.password:
        return None
    parts = [s for s in p.path.split("/") if s]
    vid = None
    if p.hostname == "youtu.be" and len(parts) == 1:
        vid = parts[0]
    elif parts == ["watch"]:
        vid = dict(parse_qsl(p.query)).get("v")
    elif len(parts) == 2 and parts[0] in ("shorts", "live"):
        vid = parts[1]
    return vid if vid and _VIDEO_ID_RE.fullmatch(vid) else None


def youtube_canonical(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def _disposition_name(header: Optional[str]) -> Optional[str]:
    """File name from a Content-Disposition header (filename*= first)."""
    if not header:
        return None
    m = re.search(r"filename\*\s*=\s*[^']*'[^']*'([^;]+)", header)
    if m:
        from urllib.parse import unquote
        return unquote(m.group(1).strip().strip('"'))
    m = re.search(r'filename\s*=\s*"([^"]*)"', header) or \
        re.search(r"filename\s*=\s*([^;]+)", header)
    return m.group(1).strip() if m else None


def _check_command(cmd: list[str]) -> list[str]:
    bad = [a for a in cmd if a.split("=", 1)[0] in FORBIDDEN_OPTIONS]
    if bad:     # never reached: the commands below are fixed
        raise IntakeError(DOWNLOAD_FAILED)
    return cmd


# ------------------------------------------------------------------ Dropbox
class DropboxSharedFolder:
    """The public shared-link download. `transport` is for tests
    (httpx.MockTransport); the default opens real connections."""

    kind = "dropbox"

    def __init__(self, transport=None, timeout: float = 60.0):
        self.transport = transport
        self.timeout = timeout

    def owner(self, url):
        return None

    def download(self, url, dest, max_bytes):
        import httpx
        out = Path(dest) / "dropbox.download"
        target = dropbox_download_url(url)
        # Errors are raised outside the except blocks: an httpx error's
        # text carries the link, and raising inside the block would keep
        # it on the new exception's __context__.
        failed: Optional[str] = None
        try:
            with httpx.Client(transport=self.transport, timeout=self.timeout,
                              follow_redirects=False, trust_env=False) as cl:
                for _ in range(MAX_REDIRECTS + 1):
                    host = urlsplit(target).hostname or ""
                    if (urlsplit(target).scheme != "https"
                            or not _DROPBOX_HOST_RE.fullmatch(host)):
                        raise IntakeError(DOWNLOAD_FAILED)
                    cl.cookies.clear()           # never send a cookie
                    req = cl.build_request(
                        "GET", target, headers={"User-Agent": "clipforge"})
                    resp = cl.send(req, stream=True)
                    try:
                        if resp.is_redirect:
                            loc = resp.headers.get("location", "")
                            target = str(resp.url.join(loc))
                            continue
                        if resp.status_code != 200:
                            raise IntakeError(DOWNLOAD_FAILED)
                        name = _disposition_name(
                            resp.headers.get("content-disposition"))
                        self._save(resp, out, max_bytes)
                        return Download(out, name)
                    finally:
                        resp.close()
                raise IntakeError(DOWNLOAD_FAILED)     # too many redirects
        except IntakeError as exc:
            failed = str(exc)                    # one of our fixed sentences
        except (httpx.HTTPError, OSError, ValueError):
            failed = DOWNLOAD_FAILED
        out.unlink(missing_ok=True)
        raise IntakeError(failed or DOWNLOAD_FAILED)

    @staticmethod
    def _save(resp, out: Path, max_bytes: int) -> None:
        length = resp.headers.get("content-length", "")
        if length.isdigit() and int(length) > max_bytes:
            raise IntakeError(TOO_LARGE)
        got = 0
        with open(out, "wb") as f:
            for chunk in resp.iter_bytes(CHUNK):
                got += len(chunk)
                if got > max_bytes:
                    raise IntakeError(TOO_LARGE)
                f.write(chunk)


# ------------------------------------------------------------------ YouTube
class YouTube:
    """yt-dlp as a subprocess. `runner` and `finder` are for tests."""

    kind = "youtube"

    def __init__(self, runner: Callable = subprocess.run,
                 finder: Callable = find_tool):
        self.runner, self.finder = runner, finder

    def _exe(self) -> str:
        path = self.finder("yt-dlp")
        if not path:
            raise IntakeError(NOT_INSTALLED.format(tool="yt-dlp",
                                                   pkg="yt-dlp"))
        return path

    @staticmethod
    def owner_command(url: str) -> list[str]:
        return _check_command([
            "yt-dlp", "--ignore-config", "--no-warnings", "--no-playlist",
            "--skip-download", "--print", "id", "--print", "channel_id",
            "--print", "uploader_id", "--print", "live_status", "--", url])

    @staticmethod
    def download_command(url: str, out: Path, max_bytes: int) -> list[str]:
        return _check_command([
            "yt-dlp", "--ignore-config", "--no-warnings", "--no-playlist",
            "--match-filter", "!is_live", "-f", "bv*+ba/b",
            "--remux-video", "mp4",
            "--max-filesize", str(int(max_bytes)), "-o", str(out),
            "--", url])

    def _run(self, cmd: list[str], timeout: float):
        cmd = [self._exe(), *cmd[1:]]
        try:
            return self.runner(cmd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace",
                               timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            pass       # raised below, so the command is not on __context__
        raise IntakeError(DOWNLOAD_FAILED)

    def owner(self, url):
        p = self._run(self.owner_command(url), 120)
        lines = [s.strip() for s in (p.stdout or "").splitlines()]
        if p.returncode != 0 or len(lines) < 4:
            return None

        def val(s):
            return None if not s or s in ("NA", "None") else s
        return VideoOwner(val(lines[0]), val(lines[1]), val(lines[2]),
                          val(lines[3]))

    def download(self, url, dest, max_bytes):
        out = Path(dest) / "youtube.mp4"
        p = self._run(self.download_command(url, out, max_bytes),
                      YOUTUBE_TIMEOUT_SEC)
        if p.returncode != 0 or not out.is_file():
            out.unlink(missing_ok=True)
            raise IntakeError(DOWNLOAD_FAILED)
        return Download(out, None)


# ------------------------------------------------------------------ mock
def _zip_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


@dataclass
class MockAdapter:
    """No network: Dropbox links get `dropbox_payload` (a zip by default),
    YouTube links get `youtube_payload` and `owner_of`."""

    kind: str = "mock"
    dropbox_payload: bytes = field(default_factory=lambda: _zip_bytes(
        {"folder/clip.mp4": b"mock dropbox video"}))
    dropbox_name: Optional[str] = None
    youtube_payload: bytes = b"mock youtube video"
    channel_id: Optional[str] = None
    handle: Optional[str] = "@mockchannel"
    live_status: Optional[str] = "not_live"
    calls: list = field(default_factory=list)

    def owner(self, url):
        self.calls.append(("owner", url))
        if self.channel_id is None and self.handle is None:
            return None
        return VideoOwner(youtube_video_id(url), self.channel_id,
                          self.handle, self.live_status)

    def download(self, url, dest, max_bytes):
        self.calls.append(("download", url))
        dropbox = url.startswith(DROPBOX_PREFIX)
        data = self.dropbox_payload if dropbox else self.youtube_payload
        if len(data) > max_bytes:
            raise IntakeError(TOO_LARGE)
        out = Path(dest) / ("dropbox.download" if dropbox else "youtube.mp4")
        out.write_bytes(data)
        return Download(out, self.dropbox_name if dropbox else None)


def get_adapter(name: Optional[str] = None,
                kind: Optional[str] = None) -> SourceAdapter:
    """'mock' (tests), else the real adapter for `kind` (dropbox|youtube).
    The name defaults to CLIPFORGE_INTAKE; empty or junk means real."""
    name = (name or os.environ.get("CLIPFORGE_INTAKE") or "real").strip()
    if name == "mock":
        return MockAdapter()
    if kind == "dropbox":
        return DropboxSharedFolder()
    if kind == "youtube":
        return YouTube()
    raise IntakeError(WRONG_ADAPTER)


__all__ = [
    "DOWNLOAD_FAILED", "Download", "DropboxSharedFolder", "IntakeError",
    "MAX_DOWNLOAD_BYTES", "MockAdapter", "SourceAdapter", "TOO_LARGE",
    "VideoOwner", "WRONG_ADAPTER", "YouTube", "dropbox_download_url",
    "dropbox_key", "get_adapter", "source_id", "youtube_canonical",
    "youtube_video_id",
]
