"""
Video encoder choice for clip renders (F63).

CLIPFORGE_ENCODER:
  x264   (default) libx264 veryfast CRF 21, exactly as before
  nvenc  NVIDIA's hardware encoder (h264_nvenc), several times faster on
         an RTX GPU, which matters when live segments arrive every 5 min
  auto   nvenc when a one-time test encode works, else x264

Empty, whitespace or junk counts as unset. NVENC never fails a render: if
the test encode or a real render fails, that render is redone with x264 and
NVENC is switched off for the rest of the process, logged once.
"""
from __future__ import annotations

import os
import subprocess
import threading

CHOICES = ("x264", "nvenc", "auto")
DEFAULT = "x264"

X264_ARGS = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21"]
# p5 + hq + constant quality 23 looks close to x264 CRF 21 at short-form
# bitrates; -b:v 0 lets -cq decide the rate.
NVENC_ARGS = ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq",
              "-rc", "vbr", "-cq", "23", "-b:v", "0"]

_lock = threading.Lock()
_state: dict = {"probed": None, "broken": False}


def choice_from_env() -> str:
    raw = (os.environ.get("CLIPFORGE_ENCODER") or "").strip().lower()
    return raw if raw in CHOICES else DEFAULT


def probe_nvenc() -> bool:
    """One tiny test encode: is h264_nvenc usable on this machine (driver,
    GPU and an ffmpeg built with it)? Never raises."""
    try:
        p = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error",
             "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2",
             "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=30)
        return p.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def nvenc_ok() -> bool:
    """Cached probe result; False once a real NVENC render has failed."""
    with _lock:
        if _state["broken"]:
            return False
        if _state["probed"] is None:
            _state["probed"] = probe_nvenc()
        return _state["probed"]


def mark_broken() -> None:
    with _lock:
        if not _state["broken"]:
            print("[render] NVENC render failed; using x264 for the rest "
                  "of this run")
        _state["broken"] = True


def active() -> str:
    """The encoder the next render should use: 'nvenc' or 'x264'."""
    c = choice_from_env()
    if c == "x264":
        return "x264"
    if nvenc_ok():
        return "nvenc"
    if c == "nvenc":
        with _lock:
            if not _state.get("warned"):
                print("[render] CLIPFORGE_ENCODER=nvenc but NVENC does not "
                      "work here; using x264")
                _state["warned"] = True
    return "x264"


def video_args(encoder: str) -> list[str]:
    return list(NVENC_ARGS if encoder == "nvenc" else X264_ARGS)


def _reset_for_tests() -> None:
    with _lock:
        _state.clear()
        _state.update({"probed": None, "broken": False})
