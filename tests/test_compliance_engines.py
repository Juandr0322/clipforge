"""F70: compliance engines (OCR, caption classifier) and the frame sampler.
Offline: no model downloads, no API calls; the real Tesseract is never
required (a fake pytesseract module stands in where needed)."""
import hashlib
import inspect
import json
import subprocess
import sys
import types
from pathlib import Path

import anthropic
import pytest

from clipforge.compliance import engines as E
from clipforge.compliance.engines import (
    AnthropicClassifier, Classifier, Frame, HeuristicClassifier,
    MockClassifier, MockOCR, NoOCR, OCREngine, OCRUnavailable, TesseractOCR,
    classifier_engine_from_env, get_classifier, get_ocr, ocr_engine_from_env,
    parse_classifier_reply, extract_frames)

ROOT = Path(__file__).resolve().parent.parent
REAL_ANTHROPIC = anthropic.Anthropic   # captured before any patching


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("CLIPFORGE_OCR", "CLIPFORGE_CLASSIFIER", "CLIPFORGE_OCR_MOCK",
                "CLIPFORGE_CLASSIFIER_MOCK", "ANTHROPIC_WORKSPACE_ID"):
        monkeypatch.delenv(var, raising=False)


class _RealClientForbidden:
    def __init__(self, *a, **kw):
        raise AssertionError("a test tried to build a real anthropic client")


@pytest.fixture(autouse=True)
def _no_real_anthropic_client(monkeypatch):
    """Any real client construction fails; stub_sdk overrides this."""
    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", _RealClientForbidden)


def test_real_client_construction_is_blocked():
    import anthropic
    sdk_client = getattr(anthropic, "Anthropic")
    with pytest.raises(AssertionError, match="real anthropic client"):
        sdk_client(api_key="x")


# ------------------------------------------------------- abstract classes

def test_engines_are_abstract():
    with pytest.raises(TypeError):
        OCREngine()
    with pytest.raises(TypeError):
        Classifier()
    assert inspect.isabstract(OCREngine) and inspect.isabstract(Classifier)
    assert list(inspect.signature(OCREngine.read).parameters) == \
        ["self", "frames"]
    assert list(inspect.signature(Classifier.related).parameters) == \
        ["self", "caption", "transcript", "brand"]
    for cls in (NoOCR, MockOCR, TesseractOCR):
        assert issubclass(cls, OCREngine)
    for cls in (HeuristicClassifier, MockClassifier, AnthropicClassifier):
        assert issubclass(cls, Classifier)


# ---------------------------------------------------------- env parsing

@pytest.mark.parametrize("raw,want", [
    (None, "none"), ("", "none"), ("   ", "none"), ("junk", "none"),
    ("mock", "mock"), (" Tesseract ", "tesseract"), ("none", "none"),
    ("easyocr", "none"),
])
def test_ocr_env(monkeypatch, raw, want):
    if raw is not None:
        monkeypatch.setenv("CLIPFORGE_OCR", raw)
    assert ocr_engine_from_env() == want
    assert get_ocr().name == want


@pytest.mark.parametrize("raw,want", [
    (None, "heuristic"), ("", "heuristic"), ("  ", "heuristic"),
    ("junk", "heuristic"), ("MOCK", "mock"), ("anthropic", "anthropic"),
    ("anthropic:claude-x-1", "anthropic:claude-x-1"),
    ("anthropic:", "anthropic"), ("anthropic: bad model!", "anthropic"),
    (":mock", "heuristic"),
])
def test_classifier_env(monkeypatch, raw, want):
    if raw is not None:
        monkeypatch.setenv("CLIPFORGE_CLASSIFIER", raw)
    assert classifier_engine_from_env() == want


def test_get_classifier_from_env_builds_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert get_classifier().name == "heuristic"
    monkeypatch.setenv("CLIPFORGE_CLASSIFIER", "anthropic:claude-x-1")
    c = get_classifier()
    assert isinstance(c, AnthropicClassifier) and c.model == "claude-x-1"
    monkeypatch.setenv("CLIPFORGE_CLASSIFIER", "anthropic")
    assert get_classifier().model == E.DEFAULT_CLASSIFIER_MODEL
    monkeypatch.setenv("CLIPFORGE_CLASSIFIER", "mock")
    assert isinstance(get_classifier(), MockClassifier)


def test_explicit_unknown_engine_raises():
    with pytest.raises(ValueError):
        get_ocr("easyocr")
    with pytest.raises(ValueError):
        get_classifier("gpt")


# ------------------------------------------------------------- mock OCR

FIXTURE = [
    {"t": 1.0, "text": "spinwin.example", "box": [0.1, 0.8, 0.3, 0.05],
     "conf": 0.9},
    {"t": 2.0, "end": 3.0, "text": "CODE BIG50"},
]


def _frames(*ts):
    return [Frame(t=t, path=Path(f"f{t}.png")) for t in ts]


def test_mock_ocr_keyed_by_timestamp():
    ocr = MockOCR(FIXTURE)
    out = ocr.read(_frames(0.0, 0.5, 1.0, 1.5, 2.5, 3.0, 3.5))
    assert out == [
        {"text": "spinwin.example", "box": [0.1, 0.8, 0.3, 0.05],
         "conf": 0.9, "t": 1.0},
        {"text": "CODE BIG50", "box": [0.0, 0.0, 1.0, 1.0], "conf": 1.0,
         "t": 2.5},
        {"text": "CODE BIG50", "box": [0.0, 0.0, 1.0, 1.0], "conf": 1.0,
         "t": 3.0},
    ]
    assert ocr.read([]) == [] and ocr.calls == 2
    assert ocr.available and ocr.unavailable_reason == ""


def test_mock_ocr_from_env_fixture_file(monkeypatch, tmp_path):
    p = tmp_path / "ocr.json"
    # BOM, as PowerShell 5 writes it
    p.write_text("﻿" + json.dumps({"items": FIXTURE}),
                 encoding="utf-8", newline="\n")
    monkeypatch.setenv("CLIPFORGE_OCR", "mock")
    monkeypatch.setenv("CLIPFORGE_OCR_MOCK", str(p))
    ocr = get_ocr()
    assert [r["text"] for r in ocr.read(_frames(1.1))] == ["spinwin.example"]
    monkeypatch.setenv("CLIPFORGE_OCR_MOCK", "  ")
    assert get_ocr().read(_frames(1.0)) == []


@pytest.mark.parametrize("bad", [
    {"t": True, "text": "x"}, {"t": 1, "text": ""}, {"t": 1, "text": 5},
    {"t": float("nan"), "text": "x"}, {"t": 1, "text": "x", "box": [1, 2]},
    {"t": 1, "text": "x", "conf": 2}, {"t": 2, "end": 1, "text": "x"},
    "string", None,
])
def test_mock_ocr_rejects_bad_items(bad):
    with pytest.raises(ValueError):
        MockOCR([bad])


def test_mock_ocr_bad_file(tmp_path):
    p = tmp_path / "ocr.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="could not be read"):
        MockOCR.from_file(p)
    with pytest.raises(ValueError):
        MockOCR.from_file(tmp_path / "missing.json")


# --------------------------------------------- unavailable OCR, no downloads

def test_none_ocr_is_unavailable_and_skips():
    ocr = get_ocr("none")
    assert not ocr.available
    assert ocr.unavailable_reason == E.OCR_OFF
    with pytest.raises(OCRUnavailable) as ei:
        ocr.read(_frames(1.0))
    assert str(ei.value) == E.OCR_OFF


def test_tesseract_missing_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "pytesseract", None)  # import fails
    monkeypatch.setenv("CLIPFORGE_OCR", "tesseract")
    ocr = get_ocr()
    assert isinstance(ocr, TesseractOCR) and not ocr.available
    assert ocr.unavailable_reason == E.OCR_NOT_INSTALLED
    with pytest.raises(OCRUnavailable):
        ocr.read(_frames(1.0))
    for s in (E.OCR_OFF, E.OCR_NOT_INSTALLED):
        assert "/" not in s and "\\" not in s


def test_tesseract_without_program_is_unavailable(monkeypatch):
    fake = types.ModuleType("pytesseract")

    def no_binary():
        raise OSError("tesseract is not installed or it's not in your PATH")
    fake.get_tesseract_version = no_binary
    monkeypatch.setitem(sys.modules, "pytesseract", fake)
    assert not TesseractOCR().available


TESS_DATA = {"text": ["", "BIG50", "lowconf", "x"],
             "conf": ["-1", "91.5", "20", "bad"],
             "left": [0, 20, 0, 0], "top": [0, 50, 0, 0],
             "width": [0, 100, 0, 0], "height": [0, 10, 0, 0]}


def _fake_tesseract(monkeypatch, behave):
    """Install a fake pytesseract; `behave(call_no)` returns data or raises.
    image_to_data mirrors pytesseract 0.3's signature."""
    fake = types.ModuleType("pytesseract")
    fake.get_tesseract_version = lambda: "5.3"
    fake.Output = types.SimpleNamespace(DICT="dict")
    seen = []

    def image_to_data(image, lang=None, config="", nice=0,
                      output_type="string", timeout=0, pandas_config=None):
        seen.append((image.shape, output_type, timeout))
        return behave(len(seen))
    fake.image_to_data = image_to_data
    monkeypatch.setitem(sys.modules, "pytesseract", fake)
    return seen


@pytest.fixture
def black_png(tmp_path):
    import cv2
    import numpy as np
    img = tmp_path / "f.png"
    cv2.imwrite(str(img), np.zeros((100, 200, 3), np.uint8))
    return img


def test_tesseract_reads_with_fake_module(monkeypatch, black_png):
    seen = _fake_tesseract(monkeypatch, lambda n: TESS_DATA)
    ocr = TesseractOCR()
    assert ocr.available
    out = ocr.read([Frame(t=2.0, path=black_png)])
    assert out == [{"text": "BIG50", "box": [0.1, 0.5, 0.5, 0.1],
                    "conf": 0.915, "t": 2.0}]
    assert seen == [((100, 200, 3), "dict", E.OCR_FRAME_TIMEOUT_SEC)]
    assert ocr.frame_errors == []


def test_tesseract_skips_failing_frames(monkeypatch, black_png, tmp_path):
    def behave(n):
        if n == 1:
            raise RuntimeError("Tesseract process timeout")
        return TESS_DATA
    _fake_tesseract(monkeypatch, behave)
    ocr = TesseractOCR()
    frames = [Frame(t=1.0, path=black_png),
              Frame(t=2.0, path=tmp_path / "missing.png"),
              Frame(t=3.0, path=black_png)]
    out = ocr.read(frames)
    assert [r["t"] for r in out] == [3.0]
    assert ocr.frame_errors == ["RuntimeError", "OSError"]


def test_tesseract_every_frame_failing_is_unavailable(monkeypatch, black_png):
    def behave(n):
        raise OSError(f"tesseract crashed reading C:\\tmp\\{n}.png")
    _fake_tesseract(monkeypatch, behave)
    ocr = TesseractOCR()
    with pytest.raises(OCRUnavailable) as ei:
        ocr.read([Frame(t=1.0, path=black_png)] * 2)
    assert str(ei.value) == E.OCR_FAILED
    assert "\\" not in E.OCR_FAILED and "/" not in E.OCR_FAILED
    assert ocr.read([]) == []


def test_requirements_tesseract_is_commented_optional():
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    tess = [ln for ln in lines if "pytesseract" in ln]
    assert len(tess) == 1 and tess[0].lstrip().startswith("#")
    active = [ln.split("#")[0].strip().lower() for ln in lines]
    assert not any(a.startswith(("pytesseract", "easyocr", "paddleocr"))
                   for a in active)


# --------------------------------------------------- heuristic classifier

TRANSCRIPT = ("he hits the bonus and wins ten thousand dollars on the "
              "last spin, the chat goes crazy")


@pytest.mark.parametrize("caption,brand,want,reason_start", [
    ("He wins $10,000 on the last spin!", (), True, "caption shares"),
    ("bonus hit", (), True, "caption shares"),           # ratio 1.0
    ("When your mom calls during ranked", (), False, "caption shares only"),
    ("POV: Monday morning at the office", (), False, "caption shares only"),
    ("Best moment on Spin Win tonight", ["Spin Win", "SW"], True,
     "caption names the brand"),
    ("spinwin", "SpinWin", True, "caption names the brand"),
    ("Spinwinner energy", "SpinWin", False, "caption shares only"),
    ("", (), True, "caption has no words"),
    ("!!! ??", (), True, "caption has no words"),
    ("the and of it", (), True, "caption has no words"),
])
def test_heuristic_classifier(caption, brand, want, reason_start):
    ok, reason = HeuristicClassifier().related(caption, TRANSCRIPT, brand)
    assert ok is want
    assert reason.startswith(reason_start)
    assert caption not in reason or not caption


def test_heuristic_thresholds_are_deterministic():
    c = HeuristicClassifier()
    # 1 shared of 3 content words: 0.33 < MIN_RATIO and < MIN_SHARED
    assert c.related("bonus cat dog", TRANSCRIPT)[0] is False
    # 1 shared of 2: 0.5 >= MIN_RATIO
    assert c.related("bonus cat", TRANSCRIPT)[0] is True
    # 2 shared of 8: MIN_SHARED
    assert c.related("bonus spin cat dog fox owl elk yak",
                     TRANSCRIPT)[0] is True
    assert E.MIN_SHARED == 2 and E.MIN_RATIO == 0.34
    results = {c.related("Wins on spin", TRANSCRIPT, ["X"]) for _ in range(5)}
    assert len(results) == 1


@pytest.mark.parametrize("junk", [None, 5, 3.2, [], {}, b"x", True])
def test_heuristic_never_raises_on_junk(junk):
    ok, reason = HeuristicClassifier().related(junk, junk, junk)
    assert isinstance(ok, bool) and isinstance(reason, str)


# ------------------------------------------------------- mock classifier

def test_mock_classifier_fixture(tmp_path, monkeypatch):
    fx = {"default": {"related": True, "reason": "fits"},
          "captions": {"When your mom calls": {"related": False,
                                               "reason": "text meme"}}}
    p = tmp_path / "cls.json"
    p.write_text(json.dumps(fx), encoding="utf-8")
    monkeypatch.setenv("CLIPFORGE_CLASSIFIER", "mock")
    monkeypatch.setenv("CLIPFORGE_CLASSIFIER_MOCK", str(p))
    c = get_classifier()
    assert c.related("  when your MOM calls ", "t", "b") == \
        (False, "text meme")
    assert c.related("other", "t", ()) == (True, "fits")
    assert len(c.calls) == 2
    assert MockClassifier().related("x", "y") == (True, "mock default")


@pytest.mark.parametrize("bad", [
    [], {"default": {"related": "yes"}}, {"captions": []},
    {"captions": {"a": {"related": 1}}},
])
def test_mock_classifier_rejects_bad_fixture(bad):
    with pytest.raises(ValueError):
        MockClassifier(bad)


# -------------------------------------------------- anthropic classifier

class FakeClient:
    """Records messages.create kwargs; replies from a list (last repeats).
    A reply that is an Exception instance is raised instead."""
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            raise r
        return types.SimpleNamespace(
            content=[types.SimpleNamespace(type="text", text=r)])


def test_anthropic_classifier_parses_reply():
    fc = FakeClient(['{"related": false, "reason": "generic meme"}'])
    c = AnthropicClassifier(model="m", client=fc)
    assert c.related("POV: Monday", TRANSCRIPT, ["Spin Win"]) == \
        (False, "generic meme")
    (kw,) = fc.calls
    assert kw["model"] == "m" and "temperature" not in kw
    assert "spin win" in kw["messages"][0]["content"]


@pytest.mark.parametrize("ws", ["ws-1", None])
def test_classifier_kwargs_exist_in_real_sdk_signature(monkeypatch, ws):
    import anthropic  # real package: fails loudly if missing
    from anthropic.resources.messages import Messages
    if ws:
        monkeypatch.setenv("ANTHROPIC_WORKSPACE_ID", ws)
    fc = FakeClient(['{"related": true, "reason": "ok"}'])
    AnthropicClassifier(client=fc).related("a", "b", "c")
    params = inspect.signature(Messages.create).parameters
    (kw,) = fc.calls
    assert ("workspace_id" in kw) is bool(ws)
    missing = set(kw) - set(params)
    assert not missing, f"anthropic {anthropic.__version__} rejects: {missing}"


def test_fake_client_create_is_keyword_only_like_sdk():
    from anthropic.resources.messages import Messages
    sdk = inspect.signature(Messages.create).parameters
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY
               for n, p in sdk.items() if n != "self")


FUZZ = [
    "", "no json here", "{", "}{", "[]", "null", "true", "123",
    '{"related": "yes"}', '{"related": 1, "reason": "x"}',
    '{"reason": "missing"}', "{" * 5000 + "}" * 5000,
    '{"related": true, "reason": ' + "9" * 5000 + "}",
    '{"related": NaN}', '{"related": true, "reason": {"a": 1}}',
    "```json\n{\"related\": true}\n```", None, 5, b"bytes", ["x"],
    "\x00\x01{\"related\": false, \"reason\": \"a\\u0000b\"}",
]


@pytest.mark.parametrize("reply", FUZZ)
def test_parse_classifier_reply_never_raises(reply):
    out = parse_classifier_reply(reply)
    assert out is None or (isinstance(out[0], bool)
                           and isinstance(out[1], str) and out[1])


def test_parse_classifier_reply_cleans_reason():
    assert parse_classifier_reply("```json\n{\"related\": true}\n```") == \
        (True, "model gave no reason")
    ok, why = parse_classifier_reply(
        'Sure! {"related": false, "reason": "a\\nb\\u0000c' + "x" * 500 + '"}')
    assert ok is False and "\n" not in why and "\x00" not in why
    assert len(why) <= 160
    # a >4300-digit int makes json.loads raise: dropped, not a crash
    assert parse_classifier_reply(
        '{"related": true, "reason": ' + "9" * 5000 + "}") is None


@pytest.mark.parametrize("reply", [r for r in FUZZ if isinstance(r, str)])
def test_anthropic_classifier_never_raises_on_bad_reply(reply):
    ok, reason = AnthropicClassifier(client=FakeClient([reply])).related(
        "He wins on the last spin", TRANSCRIPT, "X")
    assert isinstance(ok, bool) and isinstance(reason, str) and reason


def test_anthropic_classifier_falls_back_on_api_error():
    c = AnthropicClassifier(client=FakeClient([RuntimeError("boom /x/y")]))
    ok, reason = c.related("When your mom calls during ranked", TRANSCRIPT)
    assert ok is False
    assert reason.startswith("model reply unusable; heuristic:")
    assert "boom" not in reason and "/" not in reason


class NoKeyAnthropic:
    """Stands in for anthropic.Anthropic: records constructor kwargs and
    fails every call the way a missing key does. Never touches the network."""
    made: list = []

    def __init__(self, **kw):
        NoKeyAnthropic.made.append(kw)
        self.messages = self

    def create(self, **kw):
        raise TypeError("Could not resolve authentication method")


@pytest.fixture
def stub_sdk(monkeypatch):
    import anthropic
    NoKeyAnthropic.made = []
    monkeypatch.setattr(anthropic, "Anthropic", NoKeyAnthropic)
    monkeypatch.setattr(E, "_warned", set())
    return NoKeyAnthropic


def test_anthropic_classifier_falls_back_without_key(stub_sdk):
    ok, reason = AnthropicClassifier().related("bonus spin", TRANSCRIPT)
    assert ok is True and reason.startswith("model reply unusable")
    assert stub_sdk.made == [{"timeout": 30, "max_retries": 1}]


def test_lazy_client_kwargs_exist_in_real_sdk_signature():
    params = inspect.signature(REAL_ANTHROPIC.__init__).parameters
    assert {"timeout", "max_retries"} <= set(params)


def test_missing_key_warns_once_per_process(stub_sdk, caplog):
    caplog.set_level("WARNING", logger=E.__name__)
    for i in range(3):
        AnthropicClassifier().related(f"caption {i}", TRANSCRIPT)
    warns = [r for r in caplog.records if "model call failed" in r.message]
    assert len(warns) == 1
    assert "/" not in warns[0].message and "\\" not in warns[0].message


def test_anthropic_classifier_caches_per_instance():
    fc = FakeClient(['{"related": true, "reason": "ok"}'])
    c = AnthropicClassifier(client=fc)
    for _ in range(3):
        assert c.related("a", "b", ["Brand", "B"]) == (True, "ok")
    c.related("a", "b", ("Brand", "B"))   # same aliases, tuple form
    assert len(fc.calls) == 1
    c.related("a", "other", ["Brand", "B"])
    assert len(fc.calls) == 2
    assert AnthropicClassifier(client=fc).related("a", "b", "x")
    assert len(fc.calls) == 3


def test_no_test_builds_a_real_client():
    src = Path(__file__).read_text(encoding="utf-8")
    assert "anthropic." + "Anthropic(" not in src
    assert src.count("AnthropicClassifier(" + ")") == 2  # both use stub_sdk


# -------------------------------------------------------- frame sampler

FPS_SRC = 10
LUM_STEP = 5     # frame N of the source has luma 16 + N * LUM_STEP


@pytest.fixture(scope="module")
def ramp_video(tmp_path_factory):
    """4 s, 10 fps, lossless; each frame's brightness encodes its number."""
    d = tmp_path_factory.mktemp("ramp")
    out = d / "ramp.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
        f"testsrc=duration=4:size=64x36:rate={FPS_SRC}",
        "-vf", f"geq=lum='16+N*{LUM_STEP}':cb=128:cr=128",
        "-c:v", "libx264", "-qp", "0", "-preset", "ultrafast",
        "-pix_fmt", "yuv444p", str(out)], check=True, capture_output=True)
    return out


def _digest(frames):
    return [(f.t, hashlib.sha256(f.path.read_bytes()).hexdigest())
            for f in frames]


def _frame_no(path) -> int:
    """Source frame number from a sampled PNG (gray is limited-range Y
    expanded: gray = (Y - 16) * 255 / 219)."""
    import cv2
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).mean()
    return round(gray * 219 / 255 / LUM_STEP)


@pytest.mark.parametrize("start,end,fps,want", [
    (1.0, 3.0, 2, [10, 15, 20, 25]),
    (0.95, 2.0, 3, [9, 12, 16, 19]),     # frame on screen at each time
    (0.0, 0.5, 10, [0, 1, 2, 3, 4]),
    (3.5, 9.0, 2, [35]),                 # video ends at 4 s
])
def test_extract_frames_pick_frame_on_screen(ramp_video, tmp_path,
                                            start, end, fps, want):
    with extract_frames(ramp_video, start, end, fps, tmp_path) as frames:
        got = [_frame_no(f.path) for f in frames]
        ts = [f.t for f in frames]
    assert got == want
    assert ts == [round(start + i / fps, 3) for i in range(len(want))]


def test_extract_frames_deterministic_and_cleaned(ramp_video, tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    with extract_frames(ramp_video, 1.0, 3.0, 2, job) as frames:
        ts = [f.t for f in frames]
        assert ts == [1.0, 1.5, 2.0, 2.5]
        tmp_dir = frames[0].path.parent
        assert tmp_dir.parent == job and tmp_dir.is_dir()
        first = _digest(frames)
        assert [_frame_no(f.path) for f in frames] == \
            [round(t * FPS_SRC) for t in ts]
    assert not tmp_dir.exists()
    assert list(job.iterdir()) == []
    with extract_frames(ramp_video, 1.0, 3.0, 2, job) as frames:
        assert _digest(frames) == first
    assert list(job.iterdir()) == []


def test_extract_frames_cleans_up_on_error(ramp_video, tmp_path):
    with pytest.raises(KeyError):
        with extract_frames(ramp_video, 0.0, 1.0, 4, tmp_path) as frames:
            assert len(frames) == 4
            raise KeyError("caller failed")
    assert list(tmp_path.iterdir()) == []


def test_extract_frames_bad_video_fixed_message(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    job = tmp_path / "job"
    job.mkdir()
    with pytest.raises(RuntimeError) as ei:
        with extract_frames(bad, 0.0, 1.0, 1, job):
            pass
    assert str(ei.value) == E.SAMPLE_FAILED
    assert list(job.iterdir()) == []


@pytest.mark.parametrize("start,end,fps", [
    (2, 1, 1), (-1, 1, 1), (0, 1, 0), (0, float("nan"), 1), (True, 2, 1),
    (0, 1, "2"),
])
def test_extract_frames_rejects_bad_args(tmp_path, start, end, fps):
    with pytest.raises(ValueError):
        with extract_frames(tmp_path / "x.mp4", start, end, fps, tmp_path):
            pass
    assert list(tmp_path.iterdir()) == []


def test_extract_frames_utf8_subprocess(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(kw)
        return types.SimpleNamespace(returncode=1, stderr="Ã©rror")
    monkeypatch.setattr(E.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError):
        with extract_frames(tmp_path / "v.mp4", 0, 1, 1, tmp_path):
            pass
    assert seen["encoding"] == "utf-8" and seen["text"] is True


def test_mock_ocr_on_sampled_frames(ramp_video, tmp_path):
    ocr = MockOCR([{"t": 1.0, "text": "spinwin.example"}])
    with extract_frames(ramp_video, 0.0, 2.0, 2, tmp_path) as frames:
        hits = ocr.read(frames)
    assert [h["t"] for h in hits] == [1.0]


def test_extract_frames_temp_dir_error_is_fixed_message(monkeypatch, tmp_path):
    def denied(**kw):
        raise PermissionError(13, "Access is denied", str(tmp_path))
    monkeypatch.setattr(E.tempfile, "mkdtemp", denied)
    with pytest.raises(RuntimeError) as ei:
        with extract_frames(tmp_path / "v.mp4", 0, 1, 1, tmp_path):
            pass
    assert str(ei.value) == E.SAMPLE_FAILED
    assert ei.value.__cause__ is None


def test_extract_frames_sweeps_stale_temp_dirs(ramp_video, tmp_path):
    import os
    import time
    stale = tmp_path / ".frames_killedrun"
    (stale / "sub").mkdir(parents=True)
    (stale / "f_000001.png").write_bytes(b"x")
    old = time.time() - E.STALE_FRAMES_SEC - 60
    os.utime(stale, (old, old))
    fresh = tmp_path / ".frames_otherrun"      # may be in use: kept
    fresh.mkdir()
    keep = tmp_path / "clip_001.mp4"           # not ours: kept
    keep.write_bytes(b"x")
    os.utime(keep, (old, old))
    with extract_frames(ramp_video, 0.0, 1.0, 1, tmp_path) as frames:
        assert len(frames) == 1
    assert not stale.exists()
    assert fresh.is_dir() and keep.is_file()
