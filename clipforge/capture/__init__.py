"""
Live record first, VOD fetch as fallback (F58).

`clipforge record <channel> --campaign <id>` records a live stream of an
allowlisted campaign channel and turns it into normal jobs while it is still
recording:

  recorder (stream copy, no re-encode) -> 10 s pieces on disk
  -> every --segment (default 5 min) of finished pieces, plus the last
     --overlap seconds (default 20 s) of the previous segment so a moment on
     a boundary is not lost -> segment_NNN.mp4 (stream-copy concat)
  -> ingest as job <channel>-<YYYYMMDD-HHMM>-sNNN with the campaign recorded
  -> optional pipeline run in a background worker, one job at a time

A recorder that drops is restarted (up to --max-restarts) and the gap is
logged in capture.json. Ad breaks: Twitch marks embedded ad segments, and
streamlink (8.x) leaves those marked segments out of its output, so a
recording jumps over an ad break instead of containing it. Nothing here
blocks or bypasses ads: Twitch still serves them, and no cookies, tokens or
unofficial endpoints are used.

`clipforge fetch <url> --campaign <id> [--from --to]` pulls a VOD (or a
range of it) for late starts and gaps, after checking whose channel it is.

Both sit behind a Fetcher engine. The real one runs streamlink and yt-dlp as
subprocesses; tests use the mock, which never touches the network.
"""
from __future__ import annotations

import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Protocol

from clipforge.campaigns import (
    Campaign, CampaignRefused, check_capture, write_job_campaign,
)

CAPTURES_DIR = "captures"
STATE_FILE = "capture.json"
SEGMENT_FILE = "capture_segment.json"   # in each job made from a recording
DEFAULT_PIECE_SEC = 10
DEFAULT_SEGMENT_SEC = 300
DEFAULT_OVERLAP_SEC = 20
MIN_FINAL_SEC = 15        # a shorter tail at the end is not worth a job

# command-line options that would log in, send tokens or cookies, or skip ads;
# the real fetcher never builds them and a test enforces it
FORBIDDEN_OPTIONS = (
    "--http-cookie", "--http-header", "--twitch-api-header",
    "--twitch-access-token-param", "--twitch-disable-ads", "--cookies",
    "--cookies-from-browser", "--username", "--password", "--add-header",
    "--netrc", "--twitch-oauth",
)

PLATFORM_HOSTS = {"twitch": ("twitch.tv", "www.twitch.tv", "m.twitch.tv"),
                  "kick": ("kick.com", "www.kick.com")}

# fixed sentences
NOT_INSTALLED = "{tool} is not installed. Run: pip install {pkg}"
WRONG_PLATFORM = ("That link is not on the campaign's platform, so ClipForge "
                  "will not fetch it.")
UNKNOWN_OWNER = ("ClipForge could not tell whose video that is, so it will "
                 "not fetch it.")
BAD_RANGE = "--from must be before --to (times like 1:10:00 or 4200)."


class CaptureError(Exception):
    """A capture step failed (fixed sentence)."""


def find_tool(name: str) -> str | None:
    """A command-line tool on PATH, or next to the running Python (the venv's
    bin/ or Scripts/ folder): `.venv/bin/python -m clipforge.cli record`
    works without activating the venv."""
    return shutil.which(name) or shutil.which(
        name, path=str(Path(sys.executable).parent))


def _with_tool(cmd: list[str], path: str) -> list[str]:
    return [path, *cmd[1:]]


def channel_url(platform: str, channel: str) -> str:
    return (f"https://www.twitch.tv/{channel}" if platform == "twitch"
            else f"https://kick.com/{channel}")


def url_platform(url: str) -> str | None:
    m = re.fullmatch(r"https://([^/]+)/.+", url.strip()) \
        if isinstance(url, str) else None
    if not m:
        return None
    host = m.group(1).lower()
    for platform, hosts in PLATFORM_HOSTS.items():
        if host in hosts:
            return platform
    return None


def parse_time(text) -> float | None:
    """'1:10:00', '70:00', '4200' or '4200.5' -> seconds; None when junk."""
    if not isinstance(text, str) or not text.strip():
        return None
    parts = text.strip().split(":")
    if len(parts) > 3:
        return None
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if any(not math.isfinite(n) or n < 0 for n in nums):
        return None
    total = 0.0
    for n in nums:
        total = total * 60 + n
    return total


def _hms(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


# ---------------------------------------------------------------- engines
class RecorderHandle(Protocol):
    def poll(self) -> Optional[int]: ...
    def stop(self) -> None: ...


class Fetcher(Protocol):
    def start_recording(self, url: str, pieces_dir: Path,
                        piece_sec: int) -> RecorderHandle: ...
    def video_owner(self, url: str) -> Optional[str]: ...
    def download(self, url: str, out: Path, start: Optional[float],
                 end: Optional[float]) -> None: ...


def piece_pattern(pieces_dir: Path) -> Path:
    return Path(pieces_dir) / "piece_%06d.ts"


class _PipeHandle:
    """streamlink | ffmpeg segmenter, as one handle."""

    def __init__(self, sl: subprocess.Popen, ff: subprocess.Popen):
        self.sl, self.ff = sl, ff

    def poll(self):
        code = self.ff.poll()
        if code is None and self.sl.poll() is not None:
            # streamlink ended: ffmpeg finishes the last piece on EOF
            try:
                code = self.ff.wait(timeout=30)
            except subprocess.TimeoutExpired:
                return None
        return code

    def stop(self):
        for p in (self.sl, self.ff):
            if p.poll() is None:
                p.terminate()
        for p in (self.sl, self.ff):
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()


class RealFetcher:
    """streamlink (live) and yt-dlp (VODs), run as subprocesses."""

    def __init__(self, quality: str = "best"):
        self.quality = quality

    @staticmethod
    def _need(tool: str, pkg: str) -> str:
        path = find_tool(tool)
        if not path:
            raise CaptureError(NOT_INSTALLED.format(tool=tool, pkg=pkg))
        return path

    def record_commands(self, url: str, pieces_dir: Path,
                        piece_sec: int) -> tuple[list[str], list[str]]:
        sl = ["streamlink", "--stdout", "--retry-open", "3", url, self.quality]
        ff = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
              "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
              "-f", "segment", "-segment_time", str(piece_sec),
              "-reset_timestamps", "1", str(piece_pattern(pieces_dir))]
        return sl, ff

    def start_recording(self, url, pieces_dir, piece_sec):
        exe = self._need("streamlink", "streamlink")
        sl_cmd, ff_cmd = self.record_commands(url, pieces_dir, piece_sec)
        sl_cmd = _with_tool(sl_cmd, exe)
        sl = subprocess.Popen(sl_cmd, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL)
        ff = subprocess.Popen(ff_cmd, stdin=sl.stdout,
                              stderr=subprocess.DEVNULL)
        sl.stdout.close()     # ffmpeg owns the pipe now
        return _PipeHandle(sl, ff)

    def owner_command(self, url: str) -> list[str]:
        return ["yt-dlp", "--skip-download", "--no-warnings", "--print",
                "%(uploader_id)s", url]

    def video_owner(self, url):
        exe = self._need("yt-dlp", "yt-dlp")
        p = subprocess.run(_with_tool(self.owner_command(url), exe),
                           capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           timeout=120)
        out = p.stdout.strip().splitlines()
        return out[0].strip() if p.returncode == 0 and out else None

    def download_command(self, url, out, start, end) -> list[str]:
        cmd = ["yt-dlp", "--no-warnings", "--no-playlist",
               "-f", "bv*+ba/b", "--remux-video", "mp4", "-o", str(out)]
        if start is not None or end is not None:
            a = _hms(start or 0)
            b = _hms(end) if end is not None else "inf"
            cmd += ["--download-sections", f"*{a}-{b}"]
        return cmd + [url]

    def download(self, url, out, start, end):
        exe = self._need("yt-dlp", "yt-dlp")
        p = subprocess.run(_with_tool(self.download_command(url, out, start,
                                                            end), exe),
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        if p.returncode != 0 or not Path(out).exists():
            raise CaptureError("The video could not be downloaded. Check the "
                               "link, or try again later.")


class MockFetcher:
    """Writes real test pieces with ffmpeg (no network). Tests drive it:
    `pieces` pieces per recording run, then the 'stream' drops."""

    def __init__(self, pieces: int = 3, runs: int = 1, owner: str = "ron",
                 piece_sec: float = 2.0):
        self.pieces, self.runs, self.owner = pieces, runs, owner
        self.piece_sec = piece_sec
        self.started = 0
        self.downloads: list[tuple] = []
        self._n = 0

    def _piece(self, path: Path, seconds: float):
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=640x360:rate=30:d={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-g", "30", "-c:a", "aac", "-shortest", "-f", "mpegts",
            str(path)], check=True)

    def start_recording(self, url, pieces_dir, piece_sec):
        self.started += 1
        fetcher = self
        if self.started > self.runs:
            class Offline:
                def poll(self):
                    return 1

                def stop(self):
                    pass
            return Offline()

        class Handle:
            def __init__(self):
                self.left = fetcher.pieces
                self.stopped = False

            def poll(self):
                # one new piece per poll, like a live stream filling up
                if self.stopped:
                    return 0
                if self.left == 0:
                    return 1           # the stream dropped
                fetcher._piece(Path(pieces_dir) / f"piece_{fetcher._n:06d}.ts",
                               fetcher.piece_sec)
                fetcher._n += 1
                self.left -= 1
                return None

            def stop(self):
                self.stopped = True
        return Handle()

    def video_owner(self, url):
        return self.owner

    def download(self, url, out, start, end):
        self.downloads.append((url, start, end))
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:d=12",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=12",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(out)], check=True)


def get_fetcher(name: str | None = None):
    name = (name or os.environ.get("CLIPFORGE_FETCHER") or "real").strip()
    return MockFetcher() if name == "mock" else RealFetcher()


# ---------------------------------------------------------------- media
def _duration(path: Path) -> float:
    from clipforge.ingest.ingest import parse_probe, probe
    try:
        return parse_probe(probe(path)).duration
    except Exception:  # noqa: BLE001 - unreadable piece counts as empty
        return 0.0


def concat_pieces(pieces: list[Path], out: Path) -> None:
    """Stream-copy concat of .ts pieces into one mp4."""
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n"
                           for p in pieces), encoding="utf-8", newline="\n")
    try:
        p = subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
            "-bsf:a", "aac_adtstoasc", "-movflags", "+faststart", str(out)],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace")
        if p.returncode != 0 or not out.exists():
            raise CaptureError("The recorded pieces could not be joined "
                               "into a segment.")
    finally:
        lst.unlink(missing_ok=True)


# ---------------------------------------------------------------- job record
def write_segment_record(job_dir: Path, session: str, index: int,
                         offset_sec: float, seconds: float) -> None:
    path = Path(job_dir) / SEGMENT_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"session": session, "index": index,
                               "offset_sec": offset_sec,
                               "seconds": seconds}, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def read_segment_record(job_dir: Path) -> dict | None:
    """The recording a job was cut from, or None (not a recording, or a
    damaged record: the gate then just checks inside the job)."""
    try:
        d = json.loads((Path(job_dir) / SEGMENT_FILE).read_text(
            encoding="utf-8"))
        ok = (isinstance(d, dict) and isinstance(d.get("session"), str)
              and isinstance(d.get("index"), int)
              and not isinstance(d.get("index"), bool)
              and isinstance(d.get("offset_sec"), (int, float))
              and not isinstance(d.get("offset_sec"), bool)
              and math.isfinite(d["offset_sec"]))
        return d if ok else None
    except (OSError, ValueError, RecursionError):
        return None


# ---------------------------------------------------------------- session
@dataclass
class Piece:
    path: Path
    seconds: float
    deleted: bool = False


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class CaptureSession:
    workspace: Path
    campaign: Campaign
    channel: str
    fetcher: object
    segment_sec: float = DEFAULT_SEGMENT_SEC
    overlap_sec: float = DEFAULT_OVERLAP_SEC
    piece_sec: int = DEFAULT_PIECE_SEC
    max_restarts: int = 20
    restart_wait: float = 10.0
    on_job: Optional[Callable[[Path], None]] = None
    log: Callable[[str], None] = print
    sleep: Callable[[float], None] = time.sleep
    today: Optional[date] = None
    pieces: list = field(default_factory=list)
    segments: list = field(default_factory=list)
    gaps: list = field(default_factory=list)
    status: str = "starting"

    def __post_init__(self):
        # refuse first: nothing is written for a channel we may not record
        self.channel = check_capture(self.campaign, self.channel, self.today)
        stamp = datetime.now().strftime("%Y%m%d-%H%M")
        self.name = f"{self.channel}-{stamp}"
        self.dir = Path(self.workspace) / CAPTURES_DIR / self.name
        self.pieces_dir = self.dir / "pieces"
        self.pieces_dir.mkdir(parents=True, exist_ok=True)
        self.url = channel_url(self.campaign.platform, self.channel)
        self._next_new = 0        # first piece not yet in a segment
        self._handle = None
        self._restarts = 0
        self._dropped_at: Optional[float] = None
        self._drop_piece = 0
        self._save()

    # ---- state file
    def _save(self) -> None:
        state = {
            "channel": self.channel, "campaign": self.campaign.id,
            "url": self.url, "status": self.status,
            "segment_sec": self.segment_sec, "overlap_sec": self.overlap_sec,
            "pieces": len(self.pieces),
            "recorded_sec": round(sum(p.seconds for p in self.pieces), 1),
            "segments": self.segments, "gaps": self.gaps,
            "restarts": self._restarts,
            "updated": _now()}
        path = self.dir / STATE_FILE
        tmp = path.with_name(path.name + ".tmp")
        try:
            tmp.write_text(json.dumps(state, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
            os.replace(tmp, path)
        except OSError:
            self.log(f"[record] could not update {STATE_FILE}")

    # ---- pieces
    def _scan(self, running: bool) -> None:
        """Add finished pieces. While recording, the newest file is still
        being written, so it is left for the next scan."""
        files = sorted(self.pieces_dir.glob("piece_*.ts"))
        known = {p.path.name for p in self.pieces}
        new = [f for f in files if f.name not in known]
        if running and new:
            new = new[:-1]
        for f in new:
            secs = _duration(f)
            if secs > 0:
                self.pieces.append(Piece(f, secs))

    def _overlap_start(self, idx: int) -> int:
        """First piece index so pieces[start:idx] cover overlap_sec."""
        start, total = idx, 0.0
        while start > 0 and total < self.overlap_sec:
            start -= 1
            total += self.pieces[start].seconds
        return start

    def _cut(self, final: bool = False) -> None:
        while True:
            new = self.pieces[self._next_new:]
            total = sum(p.seconds for p in new)
            if not new or (not final and total < self.segment_sec):
                return
            if final and total < MIN_FINAL_SEC:
                return
            end, acc = self._next_new, 0.0
            while end < len(self.pieces) and acc < self.segment_sec:
                acc += self.pieces[end].seconds
                end += 1
            self._make_segment(self._overlap_start(self._next_new), end)
            self._next_new = end
            self._cleanup()

    def _make_segment(self, start: int, end: int) -> None:
        from clipforge.ingest.ingest import IngestError, ingest
        n = len(self.segments)
        job_id = f"{self.name}-s{n:03d}"
        seg = self.dir / f"segment_{n:03d}.mp4"
        secs = round(sum(p.seconds for p in self.pieces[start:end]), 2)
        entry = {"index": n, "job_id": job_id, "pieces": [start, end],
                 "seconds": secs, "made": _now()}
        try:
            concat_pieces([p.path for p in self.pieces[start:end]], seg)
            m = ingest(seg, self.workspace, job_id=job_id)
            job_dir = Path(self.workspace) / m.job_id
            write_job_campaign(job_dir, self.campaign)
            # where this job sits in the recording, so the gate can spot a
            # moment that the overlap put into two neighbouring jobs
            offset = round(sum(p.seconds for p in self.pieces[:start]), 3)
            write_segment_record(job_dir, self.name, n, offset, secs)
            entry["offset_sec"] = offset
            entry["status"] = "ingested"
            self.log(f"[record] segment {n}: {secs:.0f} s -> job {job_id}")
        except (CaptureError, IngestError, OSError) as exc:
            entry["status"] = "failed"
            entry["error"] = (str(exc) if isinstance(exc, CaptureError)
                              else "ingest failed")
            self.log(f"[record] segment {n} failed: {entry['error']}")
            job_dir = None
        finally:
            seg.unlink(missing_ok=True)      # the job keeps its own copy
        self.segments.append(entry)
        self._save()
        if job_dir is not None and self.on_job is not None:
            self.on_job(job_dir)

    def _cleanup(self) -> None:
        """Delete pieces no future segment needs (before its overlap)."""
        keep_from = self._overlap_start(self._next_new)
        for p in self.pieces[:keep_from]:
            if not p.deleted:
                p.path.unlink(missing_ok=True)
                p.deleted = True

    # ---- recorder
    def _start(self) -> None:
        self._handle = self.fetcher.start_recording(
            self.url, self.pieces_dir, self.piece_sec)
        self.status = "recording"
        self._save()

    def _note_gap(self) -> None:
        """Log the gap once pieces arrive again after a drop (failed
        reconnects in between are not gaps of their own)."""
        if self._dropped_at is None or len(self.pieces) <= self._drop_piece:
            return
        gap = round(time.monotonic() - self._dropped_at, 1)
        self.gaps.append({"after_piece": self._drop_piece, "seconds": gap,
                          "at": _now()})
        self.log(f"[record] recording again after a {gap:.0f} s gap; use "
                 "`clipforge fetch` on the VOD to fill it")
        self._dropped_at = None
        self._save()

    def step(self) -> bool:
        """One poll. Returns False when the session has ended."""
        if self._handle is None:
            self._start()
        code = self._handle.poll()
        running = code is None
        self._scan(running)
        self._note_gap()
        self._cut()
        if running:
            return True
        # the recorder ended: the stream dropped or went offline
        self._scan(False)
        if self._restarts >= self.max_restarts:
            self.log("[record] the stream did not come back; stopping")
            return False
        self._restarts += 1
        if self._dropped_at is None:
            self._dropped_at = time.monotonic()
            self._drop_piece = len(self.pieces)
        self.status = "reconnecting"
        self._save()
        self.log(f"[record] recorder stopped (restart {self._restarts} of "
                 f"{self.max_restarts})")
        self.sleep(self.restart_wait)
        self._handle = None
        return True

    def finish(self) -> None:
        if self._handle is not None:
            self._handle.stop()
        self._scan(False)
        self._cut(final=True)
        self.status = "finished"
        self._save()

    def run(self, poll_every: float = 2.0) -> None:
        try:
            while self.step():
                self.sleep(poll_every)
        except KeyboardInterrupt:
            self.log("[record] stopping (Ctrl+C); cutting the last segment")
        finally:
            self.finish()


# ---------------------------------------------------------------- worker
class PipelineWorker:
    """Runs the pipeline on new jobs one at a time, in a background thread,
    so recording never waits for processing. A failed job is logged and
    never stops the recording."""

    def __init__(self, run: Callable[[Path], None],
                 log: Callable[[str], None] = print):
        self._run, self.log = run, log
        self._q: "queue.Queue[Optional[Path]]" = queue.Queue()
        self.done: list[tuple[str, bool]] = []
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def add(self, job_dir: Path) -> None:
        self._q.put(job_dir)

    def _loop(self):
        while True:
            jd = self._q.get()
            if jd is None:
                return
            try:
                self._run(jd)
                self.done.append((jd.name, True))
            except Exception as exc:  # noqa: BLE001 - never stop recording
                self.done.append((jd.name, False))
                self.log(f"[record] pipeline failed on {jd.name} "
                         f"({exc.__class__.__name__}); the job page shows why")

    def close(self) -> None:
        self._q.put(None)
        self._t.join()


# ---------------------------------------------------------------- fetch
def fetch_vod(workspace: Path, campaign: Campaign, url: str, fetcher,
              start: Optional[float] = None, end: Optional[float] = None,
              job_id: Optional[str] = None,
              today: Optional[date] = None) -> Path:
    """Download a VOD (or a range) of an allowlisted channel and ingest it
    as a job with the campaign recorded. Returns the job dir."""
    from clipforge.ingest.ingest import IngestError, ingest
    if url_platform(url) != campaign.platform:
        raise CampaignRefused(WRONG_PLATFORM)
    if start is not None and end is not None and end <= start:
        raise CaptureError(BAD_RANGE)
    owner = fetcher.video_owner(url)
    if not owner:
        raise CampaignRefused(UNKNOWN_OWNER)
    channel = check_capture(campaign, owner, today)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    job_id = job_id or f"{channel}-vod-{stamp}"
    tmp_dir = Path(workspace) / CAPTURES_DIR / "downloads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out = tmp_dir / f"{job_id}.mp4"
    try:
        fetcher.download(url, out, start, end)
        try:
            m = ingest(out, workspace, job_id=job_id)
        except IngestError:
            raise CaptureError("The downloaded video could not be "
                               "ingested.") from None
    finally:
        out.unlink(missing_ok=True)
    job_dir = Path(workspace) / m.job_id
    write_job_campaign(job_dir, campaign)
    return job_dir


__all__ = [
    "CaptureError", "CaptureSession", "FORBIDDEN_OPTIONS", "MockFetcher",
    "PipelineWorker", "RealFetcher", "channel_url", "concat_pieces",
    "fetch_vod", "get_fetcher", "parse_time", "url_platform",
]
