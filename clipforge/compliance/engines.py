"""
Compliance engines (F70): on-screen text (OCR), a caption-vs-action text
classifier, and a frame sampler.

Both engines are swappable like the face detector (reframe/detect.py):
an abstract base, a scripted Mock for tests, real backends and a
`get_*` factory that reads the environment.

- CLIPFORGE_OCR = none | mock | tesseract (default none: OCR checks are
  reported as skipped). Tesseract is an optional install (pytesseract and
  the tesseract program); nothing here downloads a model.
- CLIPFORGE_CLASSIFIER = heuristic | mock | anthropic[:model] (default
  heuristic: word overlap, no API call).
- CLIPFORGE_OCR_MOCK / CLIPFORGE_CLASSIFIER_MOCK: fixture JSON files that
  drive the mock engines when they are picked through the environment.

Empty, whitespace or junk values count as unset (like quality/gate.py
`mode_from_env`).

OCR result item: {"text": str, "box": [x, y, w, h], "conf": 0..1, "t": s}
with the box normalized to [0, 1] of the frame, as in reframe/detect.py.
"""
from __future__ import annotations

import abc
import contextlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

log = logging.getLogger(__name__)

OCR_ENGINES = ("none", "mock", "tesseract")
DEFAULT_OCR = "none"
CLASSIFIER_ENGINES = ("heuristic", "mock", "anthropic")
DEFAULT_CLASSIFIER = "heuristic"
DEFAULT_CLASSIFIER_MODEL = "claude-haiku-4-5"
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")

# fixed sentences: these reach reports and the review page
OCR_OFF = "OCR is off (CLIPFORGE_OCR=none), so on-screen text checks are skipped."
OCR_NOT_INSTALLED = ("Tesseract OCR is not installed, so on-screen text "
                     "checks are skipped.")
OCR_FAILED = "OCR failed on every frame, so on-screen text checks are skipped."
SAMPLE_FAILED = "Frames could not be sampled from the video."
OCR_FRAME_TIMEOUT_SEC = 20       # per frame, passed to pytesseract
_SEEK_MARGIN = 2.0      # seconds decoded before `start` (keeps the frame on screen)
_FRAMES_PREFIX = ".frames_"
STALE_FRAMES_SEC = 3600  # a temp frame dir this old is left over from a killed run


# ------------------------------------------------------------ env parsing

def ocr_engine_from_env() -> str:
    """CLIPFORGE_OCR; empty, whitespace or junk counts as unset."""
    raw = (os.environ.get("CLIPFORGE_OCR") or "").strip().lower()
    return raw if raw in OCR_ENGINES else DEFAULT_OCR


def classifier_engine_from_env() -> str:
    """CLIPFORGE_CLASSIFIER; empty, whitespace or junk counts as unset.
    `anthropic:<model>` keeps the model when it looks like a model id."""
    raw = (os.environ.get("CLIPFORGE_CLASSIFIER") or "").strip()
    name, _, model = raw.partition(":")
    name = name.strip().lower()
    if name not in CLASSIFIER_ENGINES:
        return DEFAULT_CLASSIFIER
    model = model.strip()
    if name == "anthropic" and _MODEL_RE.match(model):
        return f"anthropic:{model}"
    return name


def _env_path(var: str) -> Path | None:
    raw = (os.environ.get(var) or "").strip()
    return Path(raw) if raw else None


def _num(v) -> float | None:
    """A finite real number, never a bool."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (OverflowError, ValueError):
        return None
    return f if math.isfinite(f) else None


# ---------------------------------------------------------- frame sampler

@dataclass(frozen=True)
class Frame:
    t: float        # seconds, absolute in the source video
    path: Path      # PNG on disk (only valid inside extract_frames)


@contextlib.contextmanager
def extract_frames(video, start: float, end: float, fps: float,
                   job_dir) -> Iterator[list[Frame]]:
    """Extract frames at `fps` from [start, end) of `video` with ffmpeg
    into a temp dir under `job_dir`; yields the frames and deletes the
    dir on exit (also on error). Frame i is the frame on screen at
    t = start + i / fps, for every t < end the video reaches. Temp dirs
    left by a killed run (older than STALE_FRAMES_SEC) are swept first."""
    start, end, fps = _num(start), _num(end), _num(fps)
    if start is None or end is None or fps is None \
            or start < 0 or end <= start or fps <= 0:
        raise ValueError("frame sampling needs 0 <= start < end and fps > 0")
    count = max(1, math.ceil((end - start) * fps - 1e-9))
    # Seek a little early, shift so `start` is t=0, then take the frame on
    # screen at each grid point (fps round=up: last frame at or before it;
    # start_time=0 keeps the grid anchored even if the first one is late).
    seek = max(0.0, start - _SEEK_MARGIN)
    _sweep_stale_frames(Path(job_dir))
    try:
        tmp = Path(tempfile.mkdtemp(prefix=_FRAMES_PREFIX, dir=str(job_dir)))
    except OSError as exc:
        log.error("frame sampling: no temp dir (%s)", type(exc).__name__)
        raise RuntimeError(SAMPLE_FAILED) from None
    try:
        cmd = ["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
               "-ss", f"{seek:.6f}", "-i", str(video), "-an", "-sn",
               "-vf", (f"setpts=PTS-{start - seek:.6f}/TB,"
                       f"fps=fps={fps:.6f}:start_time=0:round=up"),
               "-frames:v", str(count), "-threads", "1",
               str(tmp / "f_%06d.png")]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace")
        except OSError as exc:
            log.error("frame sampling: ffmpeg did not start (%s)",
                      type(exc).__name__)
            raise RuntimeError(SAMPLE_FAILED) from None
        if proc.returncode != 0:
            log.error("frame sampling: ffmpeg failed: %s",
                      (proc.stderr or "")[-2000:])
            raise RuntimeError(SAMPLE_FAILED)
        frames = [Frame(t=round(start + i / fps, 3), path=p)
                  for i, p in enumerate(sorted(tmp.glob("f_*.png"))[:count])]
        yield frames
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _sweep_stale_frames(job_dir: Path) -> None:
    """Best effort: delete `.frames_*` dirs a killed run left behind.
    Recent ones are kept, since another extraction may be using them."""
    now = time.time()
    try:
        old = [d for d in job_dir.glob(_FRAMES_PREFIX + "*")
               if d.is_dir() and now - d.stat().st_mtime > STALE_FRAMES_SEC]
    except OSError:
        return
    for d in old:
        shutil.rmtree(d, ignore_errors=True)


# -------------------------------------------------------------------- OCR

class OCRUnavailable(RuntimeError):
    """read() on an engine that is not available; the message is a fixed
    sentence the caller can put in a report as the skip reason."""


class OCREngine(abc.ABC):
    name: str = "base"

    @property
    def available(self) -> bool:
        return True

    @property
    def unavailable_reason(self) -> str:
        """Fixed sentence for a 'skipped' check; '' when available."""
        return ""

    @abc.abstractmethod
    def read(self, frames: Sequence[Frame]) -> list[dict]:
        """[{text, box, conf, t}] for every text item found in `frames`."""


class NoOCR(OCREngine):
    """The default: OCR checks are skipped."""
    name = "none"

    @property
    def available(self) -> bool:
        return False

    @property
    def unavailable_reason(self) -> str:
        return OCR_OFF

    def read(self, frames: Sequence[Frame]) -> list[dict]:
        raise OCRUnavailable(OCR_OFF)


def _ocr_item(raw) -> dict | None:
    """One validated fixture/engine item, or None."""
    if not isinstance(raw, dict):
        return None
    t, text = _num(raw.get("t")), raw.get("text")
    if t is None or not isinstance(text, str) or not text.strip():
        return None
    box = raw.get("box", [0.0, 0.0, 1.0, 1.0])
    if not isinstance(box, list) or len(box) != 4 \
            or any(_num(b) is None for b in box):
        return None
    conf = _num(raw.get("conf", 1.0))
    if conf is None or not 0.0 <= conf <= 1.0:
        return None
    end = raw.get("end")
    end = t if end is None else _num(end)
    if end is None or end < t:
        return None
    return {"text": text, "box": [float(b) for b in box], "conf": conf,
            "t": t, "end": end}


class MockOCR(OCREngine):
    """Scripted OCR for tests, driven by fixture JSON: a list of
    {"t": s, "text": str, "box": [x, y, w, h], "conf": 0..1, "end": s}
    (box, conf and end optional). An item is reported for every frame
    with item.t - tol <= frame.t <= item.end + tol. `calls` counts read()
    calls so tests can check that OCR was not run."""
    name = "mock"

    def __init__(self, items: Sequence[dict] = (), tolerance: float = 0.25):
        self.items = []
        for raw in items:
            it = _ocr_item(raw)
            if it is None:
                raise ValueError("mock OCR fixture has an invalid item")
            self.items.append(it)
        self.tolerance = tolerance
        self.calls = 0

    @classmethod
    def from_file(cls, path) -> "MockOCR":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, RecursionError):
            raise ValueError("mock OCR fixture could not be read") from None
        if isinstance(data, dict):
            data = data.get("items")
        if not isinstance(data, list):
            raise ValueError("mock OCR fixture must be a list of items")
        return cls(data)

    def read(self, frames: Sequence[Frame]) -> list[dict]:
        self.calls += 1
        out = []
        for fr in frames:
            for it in self.items:
                if it["t"] - self.tolerance <= fr.t <= it["end"] + self.tolerance:
                    out.append({"text": it["text"], "box": list(it["box"]),
                                "conf": it["conf"], "t": fr.t})
        return out


class TesseractOCR(OCREngine):
    """Local Tesseract through pytesseract (optional install). Never
    downloads anything; reports unavailable when either is missing."""
    name = "tesseract"

    def __init__(self, min_conf: float = 0.5):
        self.min_conf = min_conf
        self.frame_errors: list[str] = []
        self._pt = None
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            self._pt = pytesseract
        except Exception:  # noqa: BLE001 - ImportError or no tesseract binary
            self._pt = None

    @property
    def available(self) -> bool:
        return self._pt is not None

    @property
    def unavailable_reason(self) -> str:
        return "" if self.available else OCR_NOT_INSTALLED

    def read(self, frames: Sequence[Frame]) -> list[dict]:
        """A frame that fails (unreadable image, Tesseract error or
        timeout) is skipped and its error type kept in `frame_errors`;
        if every frame fails, OCRUnavailable with a fixed sentence."""
        if self._pt is None:
            raise OCRUnavailable(OCR_NOT_INSTALLED)
        import cv2
        out: list[dict] = []
        self.frame_errors: list[str] = []
        for fr in frames:
            try:
                img = cv2.imread(str(fr.path))
                if img is None:
                    raise OSError("unreadable frame")
                out.extend(self._read_one(cv2, img, fr.t))
            except Exception as exc:  # noqa: BLE001 - pytesseract/OS errors
                self.frame_errors.append(type(exc).__name__)
        if frames and len(self.frame_errors) == len(frames):
            log.warning("tesseract: every frame failed (%s)",
                        ", ".join(sorted(set(self.frame_errors))))
            raise OCRUnavailable(OCR_FAILED)
        return out

    def _read_one(self, cv2, img, t: float) -> list[dict]:
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        d = self._pt.image_to_data(rgb, output_type=self._pt.Output.DICT,
                                   timeout=OCR_FRAME_TIMEOUT_SEC)
        out = []
        for i, text in enumerate(d.get("text", [])):
            conf = _num(_float_or_none(d["conf"][i]))
            if not isinstance(text, str) or not text.strip() \
                    or conf is None or conf / 100.0 < self.min_conf:
                continue
            out.append({
                "text": text.strip(),
                "box": [d["left"][i] / w, d["top"][i] / h,
                        d["width"][i] / w, d["height"][i] / h],
                "conf": round(min(conf / 100.0, 1.0), 3),
                "t": t,
            })
        return out


def _float_or_none(v):
    try:
        return float(v)
    except (TypeError, ValueError, OverflowError):
        return None


def get_ocr(engine: str | None = None) -> OCREngine:
    """Factory: none | mock | tesseract; None reads CLIPFORGE_OCR."""
    if engine is None:
        engine = ocr_engine_from_env()
    if engine == "none":
        return NoOCR()
    if engine == "mock":
        p = _env_path("CLIPFORGE_OCR_MOCK")
        return MockOCR.from_file(p) if p else MockOCR()
    if engine == "tesseract":
        return TesseractOCR()
    raise ValueError(f"Unknown OCR engine: {engine}")


# ------------------------------------------------------------- classifier

class Classifier(abc.ABC):
    """Is a caption/headline about what happens in the clip?"""
    name: str = "base"

    @abc.abstractmethod
    def related(self, caption: str, transcript: str,
                brand: str | Sequence[str] = ()) -> tuple[bool, str]:
        """(related, fixed reason sentence)."""


_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = frozenset("""
a an and are as at be but by for from has have he her his i if in is it its
me my no not of on or our she so than that the their them then there they
this to too us was we were what when who why will with you your just like
get got do did does im its dont cant
""".split())

MIN_SHARED = 2          # content words shared with the transcript ...
MIN_RATIO = 0.34        # ... or this share of the caption's content words


def _tokens(text) -> set[str]:
    if not isinstance(text, str):
        return set()
    out = set()
    for w in _WORD_RE.findall(text.lower()):
        if w in _STOP or (len(w) < 3 and not w.isdigit()):
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.add(w)
    return out


def _aliases(brand) -> list[str]:
    if isinstance(brand, str):
        brand = [brand]
    if not isinstance(brand, (list, tuple)):
        return []
    return [" ".join(_WORD_RE.findall(a.lower())) for a in brand
            if isinstance(a, str) and _WORD_RE.search(a)]


class HeuristicClassifier(Classifier):
    """Deterministic word overlap, no API call. Related when the caption
    names a brand alias, or shares >= MIN_SHARED content words with the
    transcript, or >= MIN_RATIO of its content words. An empty caption
    cannot mislead, so it counts as related."""
    name = "heuristic"

    def related(self, caption: str, transcript: str,
                brand: str | Sequence[str] = ()) -> tuple[bool, str]:
        cap_words = " ".join(_WORD_RE.findall(caption.lower())) \
            if isinstance(caption, str) else ""
        padded = f" {cap_words} "
        if any(f" {a} " in padded for a in _aliases(brand)):
            return True, "caption names the brand"
        cap = _tokens(caption)
        if not cap:
            return True, "caption has no words to compare"
        shared = cap & _tokens(transcript)
        ratio = len(shared) / len(cap)
        if len(shared) >= MIN_SHARED or ratio >= MIN_RATIO:
            return True, (f"caption shares {len(shared)} of {len(cap)} "
                          "words with the transcript")
        return False, (f"caption shares only {len(shared)} of {len(cap)} "
                       "words with the transcript")


class MockClassifier(Classifier):
    """Scripted classifier for tests, driven by fixture JSON:
    {"default": {"related": bool, "reason": str},
     "captions": {"<caption>": {"related": bool, "reason": str}}}
    Captions match case-insensitively after stripping. `calls` records
    every (caption, transcript, brand)."""
    name = "mock"

    def __init__(self, fixture: dict | None = None):
        if fixture is None:
            fixture = {}
        if not isinstance(fixture, dict):
            raise ValueError("mock classifier fixture must be an object")
        self.default = self._verdict(
            fixture.get("default", {"related": True,
                                    "reason": "mock default"}))
        caps = fixture.get("captions", {})
        if not isinstance(caps, dict):
            raise ValueError("mock classifier captions must be an object")
        self.captions = {k.strip().lower(): self._verdict(v)
                         for k, v in caps.items()}
        self.calls: list[tuple] = []

    @staticmethod
    def _verdict(v) -> tuple[bool, str]:
        if not isinstance(v, dict) or not isinstance(v.get("related"), bool) \
                or not isinstance(v.get("reason", ""), str):
            raise ValueError("mock classifier fixture has an invalid verdict")
        return v["related"], v.get("reason", "")

    @classmethod
    def from_file(cls, path) -> "MockClassifier":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, RecursionError):
            raise ValueError("mock classifier fixture could not be read") \
                from None
        return cls(data)

    def related(self, caption: str, transcript: str,
                brand: str | Sequence[str] = ()) -> tuple[bool, str]:
        self.calls.append((caption, transcript, brand))
        key = caption.strip().lower() if isinstance(caption, str) else ""
        return self.captions.get(key, self.default)


CLASSIFIER_SYSTEM = (
    "You check short-video captions. Given the on-screen caption or "
    "headline, the clip's transcript and the brand names, decide whether "
    "the caption describes what actually happens or is said in the clip. "
    "A caption that is a generic text meme unrelated to the clip is NOT "
    "related. Reply with JSON only: "
    '{"related": true|false, "reason": "<one short sentence>"}'
)
_REASON_MAX = 160


def parse_classifier_reply(text) -> tuple[bool, str] | None:
    """(related, reason) from a model reply, or None. Never raises."""
    if not isinstance(text, str):
        return None
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[4:] if s.lower().startswith("json") else s
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        data = json.loads(s[i:j + 1])
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("related"), bool):
        return None
    reason = data.get("reason")
    if not isinstance(reason, str):
        reason = ""
    reason = " ".join(reason.split())
    reason = "".join(ch for ch in reason if ch.isprintable())[:_REASON_MAX]
    return data["related"], reason or "model gave no reason"


CLIENT_TIMEOUT_SEC = 30
CLIENT_MAX_RETRIES = 1
_warned: set[str] = set()
_warned_lock = threading.Lock()


def _warn_once(msg: str) -> None:
    """Log `msg` the first time this process sees it."""
    with _warned_lock:
        if msg in _warned:
            return
        _warned.add(msg)
    log.warning(msg)


class AnthropicClassifier(Classifier):
    """Claude decides. The client is created on first use (reads
    ANTHROPIC_API_KEY); any API error or unreadable reply falls back to
    the heuristic, so a classifier problem never fails a job."""

    def __init__(self, model: str = DEFAULT_CLASSIFIER_MODEL, client=None):
        self._client = client
        self._workspace_id = os.environ.get("ANTHROPIC_WORKSPACE_ID") or None
        self.model = model
        self.name = f"anthropic/{model}"
        self._fallback = HeuristicClassifier()
        self._cache: dict[tuple, tuple[bool, str]] = {}

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(
                timeout=CLIENT_TIMEOUT_SEC, max_retries=CLIENT_MAX_RETRIES)
        return self._client

    def related(self, caption: str, transcript: str,
                brand: str | Sequence[str] = ()) -> tuple[bool, str]:
        caption = caption if isinstance(caption, str) else ""
        transcript = transcript if isinstance(transcript, str) else ""
        key = (caption, transcript, tuple(_aliases(brand)))
        if key not in self._cache:
            self._cache[key] = self._ask(caption, transcript, brand)
        return self._cache[key]

    def _ask(self, caption: str, transcript: str,
             brand) -> tuple[bool, str]:
        names = ", ".join(_aliases(brand)) or "(none)"
        extra = ({"workspace_id": self._workspace_id}
                 if self._workspace_id else {})
        try:
            resp = self._get_client().messages.create(
                model=self.model,
                max_tokens=200,
                system=CLASSIFIER_SYSTEM,
                messages=[{"role": "user", "content": (
                    f"Brand names: {names}\n\n"
                    f"Caption: {caption}\n\nTranscript:\n{transcript}")}],
                **extra,
            )
            text = "".join(getattr(b, "text", "") for b in resp.content
                           if getattr(b, "type", None) == "text")
        except Exception as exc:  # noqa: BLE001 - never fail the job
            # e.g. no API key: warned once per process, not once per clip
            _warn_once(f"classifier: model call failed "
                       f"({type(exc).__name__}); using the heuristic")
            text = None
        parsed = parse_classifier_reply(text)
        if parsed is not None:
            return parsed
        if text is not None:
            log.warning("classifier: unreadable reply: %r", text[:500])
        ok, why = self._fallback.related(caption, transcript, brand)
        return ok, f"model reply unusable; heuristic: {why}"


def get_classifier(engine: str | None = None) -> Classifier:
    """Factory: heuristic | mock | anthropic[:model]; None reads
    CLIPFORGE_CLASSIFIER."""
    if engine is None:
        engine = classifier_engine_from_env()
    if engine == "heuristic":
        return HeuristicClassifier()
    if engine == "mock":
        p = _env_path("CLIPFORGE_CLASSIFIER_MOCK")
        return MockClassifier.from_file(p) if p else MockClassifier()
    if engine == "anthropic" or engine.startswith("anthropic:"):
        model = engine.partition(":")[2] or DEFAULT_CLASSIFIER_MODEL
        return AnthropicClassifier(model=model)
    raise ValueError(f"Unknown classifier: {engine}")
