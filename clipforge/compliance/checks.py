"""
Compliance checks (F71): the pure, per-clip pieces of the pre-pass.

Every check returns a Check with a result from RESULTS and a reason that is
one of the fixed sentences below (never an exception text, path or
user-supplied string). `value` carries machine-readable details (matched
blocklist terms, a count, a time). `strike` says whether the result counts
as one soft strike for the gate (F72); flags and actions never do.

All campaign values (brand text, aliases, blocklist, casino names) come
from the profile; this module knows only the generic vocabulary.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass

from clipforge.common.textmatch import contains_term
from clipforge.render.overlays import sanitize_text

RESULTS = ("pass", "fail", "skipped")
LIGHT, DEEP = "light", "deep"

# check names (stable: F72 maps them to gate soft checks)
BRAND_SPOKEN = "brand_spoken"
BLOCKLIST = "blocklist"
TEXT_MEME = "text_meme"
BRAND_ONSCREEN = "brand_onscreen"
CASINO_TERMS = "casino_terms"
STORYTIME_TAIL = "storytime_tail"
BRAND_PRESENT = "brand_present"
CHECK_ORDER = (BRAND_SPOKEN, BLOCKLIST, TEXT_MEME,          # light
               BRAND_ONSCREEN, CASINO_TERMS, STORYTIME_TAIL,  # deep
               BRAND_PRESENT)                               # summary

# fixed reasons
R_NO_OVERLAY = "The profile has no required brand overlay."
R_NO_TRANSCRIPT = "There is no transcript for this clip."
R_SPOKEN = "The brand is spoken in the brand window."
R_NOT_SPOKEN = "The brand is not spoken in the brand window."
R_NO_BLOCKLIST = "The profile has no caption blocklist."
R_NO_TEXT = "The clip has no caption or overlay text."
R_BLOCK_CLEAN = "No blocklisted word is in the captions or overlays."
R_BLOCK_HIT = "A blocklisted word is in the captions or overlays."
R_NO_CAPTION = "The clip has no caption to classify."
R_RELATED = "The caption is about the brand or what happens in the clip."
R_UNRELATED = "The caption is unrelated to the clip, so it is a text meme."
R_CLASSIFIER_FAILED = "The caption classifier failed."
R_ALREADY_SPOKEN = "The brand is already spoken, so OCR was not needed."
R_ONSCREEN = "The brand is on screen in the brand window."
R_NOT_ONSCREEN = "The brand is not on screen in the brand window."
R_NO_PROXY = "The job has no proxy video to read frames from."
R_OCR_FAILED = "OCR failed, so on-screen text checks are skipped."
R_NO_CASINO_TERMS = "The profile has no casino terms."
R_CASINO_CLEAN = "No casino name, link or promo code is on screen."
R_CASINO_HIT = "A casino name, link or promo code is on screen."
R_DOOMED = "The clip already has the most strikes allowed."
R_NOT_STORYTIME = "The clip is not an AI storytime clip."
R_NO_SYNTHETIC = "No synthetic footage: the clip is cut from the source."
R_TAIL_REAL = "The clip ends with enough real source footage."
R_TAIL_SYNTHETIC = "The clip does not end with enough real source footage."
R_TAIL_TOO_SHORT = "The clip is shorter than the required real ending."
R_NO_CLIP_VIDEO = "The storytime clip's video file is missing."
R_SEGMENTS_INVALID = "The storytime segments are invalid."
R_TAIL_UNCONFIRMED = ("The real ending could not be matched to the source "
                      "video, so it is not confirmed.")
R_BRAND_PRESENT = "The brand is spoken or on screen in the brand window."
R_BRAND_OVERLAY = "The brand is missing, so a brand overlay will be added."
R_BRAND_NO_OVERLAY = "The brand is missing and no overlay can be added."


@dataclass
class Check:
    name: str
    stage: str                 # light | deep
    result: str                # pass | fail | skipped
    reason: str                # one of the fixed R_* sentences
    value: object = None
    strike: bool = False

    def to_json(self) -> dict:
        return {"name": self.name, "stage": self.stage, "result": self.result,
                "reason": self.reason, "value": self.value,
                "strike": self.strike}


def skipped(name: str, stage: str, reason: str) -> Check:
    return Check(name, stage, "skipped", reason)


# ------------------------------------------------------- text normalizing

_ZERO_WIDTH = re.compile("[\u00ad\u034f\u180e\u200b-\u200f\u202a-\u202e"
                         "\u2060-\u2064\ufeff]")
_NON_WORD = re.compile(r"[^\w]+|_", re.UNICODE)
_APOSTROPHE = re.compile("['\u2018\u2019\u02bc`\u00b4]")
MAX_TEXT_CHARS = 200_000


def normalize_text(text) -> str:
    """NFKC, zero-width/format characters removed, casefolded, accents
    stripped, every run of non-word characters (spaces, punctuation,
    hyphens) turned into one space; apostrophes are dropped, so "can't"
    and "cant" read the same. '' for junk."""
    s = _fold(text)
    return " ".join(_unconfuse(w) for w in _NON_WORD.sub(" ", s).split())


def _fold(text) -> str:
    """NFKC, zero-width/format characters removed, casefolded, accents
    stripped, apostrophes dropped; punctuation and spacing kept."""
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFKC", text[:MAX_TEXT_CHARS])
    s = _ZERO_WIDTH.sub("", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Cf")
    s = unicodedata.normalize("NFKD", s.casefold())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return _APOSTROPHE.sub("", unicodedata.normalize("NFKC", s))


def spaced_runs(text) -> set[str]:
    """Words spelled out as 3 or more single letters split only by spaces
    ("s c a m" -> "scam"). "A, S, S" is not a run: the commas make it a
    list, not a spelled-out word."""
    out, run = set(), []
    for tok in _fold(text).split() + [""]:
        if len(tok) == 1 and tok.isalpha():
            run.append(_unconfuse(tok))
            continue
        end = tok.rstrip(".!?")
        if run and len(end) == 1 and end.isalpha() and end != tok:
            run.append(_unconfuse(end))      # "s c a m!" ends the run
        if len(run) >= 3:
            out.add("".join(run))
        run = []
    return out


# Cyrillic/Greek letters that look like Latin ones (lower case, after
# casefold). Applied only to a word that also has a Latin letter or is
# made only of look-alikes, so real Cyrillic text is left alone.
_CONFUSABLES = {0x0430: "a", 0x0435: "e", 0x043e: "o", 0x0440: "p",
                0x0441: "c", 0x0443: "y", 0x0445: "x", 0x0456: "i",
                0x0455: "s", 0x0458: "j", 0x0501: "d", 0x04cf: "l",
                0x03bf: "o", 0x03b1: "a", 0x03bd: "v"}


def _unconfuse(word: str) -> str:
    if not any(ord(c) in _CONFUSABLES for c in word):
        return word
    latin = any("a" <= c <= "z" for c in word)
    if latin or all(ord(c) in _CONFUSABLES or c.isdigit() for c in word):
        return word.translate(_CONFUSABLES)
    return word


def blocklist_hits(texts, blocklist) -> list[str]:
    """Profile blocklist terms found in any of `texts` as whole words or
    phrases (after normalize_text on both sides), or spelled out letter by
    letter as the whole one-word term ("s c a m"), in blocklist order."""
    texts = [t for t in texts if isinstance(t, str)]
    hay = [f" {normalize_text(t)} " for t in texts]
    runs = set().union(*(spaced_runs(t) for t in texts)) if texts else set()
    out = []
    for term in blocklist:
        needle = normalize_text(term)
        if needle and (any(f" {needle} " in h for h in hay)
                       or (" " not in needle and needle in runs)):
            out.append(term)
    return out


def brand_names(overlay, preset_brand: str | None = None) -> list[str]:
    """The brand text plus its spoken aliases (profile data)."""
    names = []
    if overlay is not None:
        names = [overlay.text, *overlay.spoken_aliases]
    elif isinstance(preset_brand, str) and preset_brand.strip():
        names = [preset_brand]
    return [n for n in names if isinstance(n, str) and n.strip()]


def overlay_applicable(overlay) -> bool:
    """A brand overlay can be drawn: its text survives ASS sanitizing."""
    return overlay is not None and bool(sanitize_text(overlay.text, 40))


# ------------------------------------------------------------ light checks

def _word_mid(w) -> float:
    return (w.start + w.end) / 2


def check_brand_spoken(words, clip_start: float, overlay,
                       clip_end: float | None = None) -> Check:
    """ASR words whose midpoint is in [start, start + within_sec] (and
    inside the clip) name the brand or one of its aliases (whole words,
    case/accent folded)."""
    if overlay is None:
        return skipped(BRAND_SPOKEN, LIGHT, R_NO_OVERLAY)
    if words is None:
        return skipped(BRAND_SPOKEN, LIGHT, R_NO_TRANSCRIPT)
    end = clip_start + overlay.within_sec
    if clip_end is not None:
        end = min(end, clip_end)
    window = [w for w in words if clip_start <= _word_mid(w) <= end]
    text = " ".join(w.w for w in window if isinstance(w.w, str))
    aliases = list(overlay.spoken_aliases)
    if contains_term(text, overlay.text, aliases):
        # the time of the word that completes the first mention
        for i, w in enumerate(window):
            upto = " ".join(x.w for x in window[:i + 1] if isinstance(x.w, str))
            if contains_term(upto, overlay.text, aliases):
                return Check(BRAND_SPOKEN, LIGHT, "pass", R_SPOKEN,
                             value={"t": round(w.start, 3)})
    return Check(BRAND_SPOKEN, LIGHT, "fail", R_NOT_SPOKEN)


def check_blocklist(texts, blocklist) -> Check:
    """One strike when any caption/overlay text uses a blocklisted term."""
    if not blocklist:
        return skipped(BLOCKLIST, LIGHT, R_NO_BLOCKLIST)
    texts = [t for t in texts if isinstance(t, str) and t.strip()]
    if not texts:
        return skipped(BLOCKLIST, LIGHT, R_NO_TEXT)
    hits = blocklist_hits(texts, blocklist)
    if hits:
        return Check(BLOCKLIST, LIGHT, "fail", R_BLOCK_HIT,
                     value={"terms": hits}, strike=True)
    return Check(BLOCKLIST, LIGHT, "pass", R_BLOCK_CLEAN)


def check_text_meme(classifier, caption, transcript_text, brand) -> Check:
    """'fail' means the caption is unrelated: the clip gets the text_meme
    flag (routing only, never a strike)."""
    if not isinstance(caption, str) or not caption.strip():
        return skipped(TEXT_MEME, LIGHT, R_NO_CAPTION)
    try:
        related, _why = classifier.related(caption, transcript_text or "",
                                           list(brand))
    except Exception:  # noqa: BLE001 - a classifier never fails the job
        return skipped(TEXT_MEME, LIGHT, R_CLASSIFIER_FAILED)
    if related is True:
        return Check(TEXT_MEME, LIGHT, "pass", R_RELATED)
    if related is False:
        return Check(TEXT_MEME, LIGHT, "fail", R_UNRELATED)
    return skipped(TEXT_MEME, LIGHT, R_CLASSIFIER_FAILED)


# -------------------------------------------------------------- OCR helpers

def frames_text(items) -> dict[float, list[dict]]:
    """OCR items grouped by frame time, each group in reading order."""
    groups: dict[float, list[dict]] = {}
    for it in items:
        groups.setdefault(round(float(it["t"]), 3), []).append(it)
    for g in groups.values():
        g.sort(key=lambda i: (round(i["box"][1], 2), i["box"][0]))
    return dict(sorted(groups.items()))


def check_brand_onscreen(items, overlay) -> Check:
    """Some sampled frame's OCR text names the brand or an alias."""
    names = brand_names(overlay)
    for t, group in frames_text(items).items():
        line = " ".join(i["text"] for i in group)
        if contains_term(line, names[0], names[1:]):
            return Check(BRAND_ONSCREEN, DEEP, "pass", R_ONSCREEN,
                         value={"t": t})
    return Check(BRAND_ONSCREEN, DEEP, "fail", R_NOT_ONSCREEN)


# generic patterns: links and promo codes (the names come from the profile)
_TLDS = ("com|net|org|io|gg|bet|casino|co|us|uk|xyz|vip|win|game|games|app|"
         "tv|live|club|fun|me|cc|ag|eu")
# Spaces around the dot only after a scheme or www, or as "<name> dot com";
# a bare link must be label.tld with no spaces, so sentences ("it. Live
# now", "gg. Win next") never match.
URL_RE = re.compile(
    r"(?:https? ?: ?/ ?/ ?(?:www ?\. ?)?|www ?\. ?)"
    r"[a-z0-9-]+(?: ?\. ?[a-z0-9-]+)*(?:/[\w\-./@]*)?"
    rf"|(?<![\w@])[a-z0-9][a-z0-9-]{{0,61}} dot (?:{_TLDS})(?!\w)"
    rf"|(?<![\w@.])[a-z0-9](?:[a-z0-9-]{{0,61}}[a-z0-9])?\.(?:{_TLDS})"
    r"(?:/[\w\-./@]*)?(?![\w])", re.IGNORECASE)
# A link is a casino link only when its registrable label is a profile
# casino name, its TLD is a gambling one, or the label has a gambling
# keyword: a streamer's own kick.com / twitch.tv / discord.gg is not.
GAMBLING_TLDS = ("bet", "casino", "poker", "bingo")
GAMBLING_WORDS = ("casino", "slots", "poker", "roulette", "gamble",
                  "jackpot", "spin")          # anywhere in the label
GAMBLING_SHORT = ("bet",)                     # a whole label part, or a
                                              # prefix before digits
_LABEL_PARTS = re.compile(r"[a-z]+")


def _casino_labels(names) -> set[str]:
    """Registrable labels for the profile's casino names: 'stake.com' ->
    'stake', 'lucky stars' -> 'luckystars'."""
    out = set()
    for n in names:
        f = _fold(n).strip()
        if not f:
            continue
        out.add(f.split(".")[0].replace(" ", "") if "." in f
                else "".join(_NON_WORD.sub(" ", f).split()))
    return out - {""}


def gambling_word(text: str) -> bool:
    """A label or code that names gambling: one of GAMBLING_WORDS in it,
    or "bet" as a whole part or before digits (bet365), never inside
    another word (alphabet, better)."""
    t = _fold(text)
    if any(w in t for w in GAMBLING_WORDS):
        return True
    parts = _LABEL_PARTS.findall(t)
    return any(p in GAMBLING_SHORT for p in parts) or bool(
        re.match(rf"(?:{'|'.join(GAMBLING_SHORT)})\d", t))


def _url_host(match: str) -> tuple[str, str] | None:
    """(registrable label, tld) of a matched link."""
    s = _fold(match).replace(" dot ", ".").replace(" ", "")
    s = re.sub(r"^https?:/*", "", s)
    s = re.sub(r"^www\.", "", s)
    host = re.split(r"[/?#@]", s, maxsplit=1)[0].strip(".")
    labels = [x for x in host.split(".") if x]
    if len(labels) < 2:
        return None
    return labels[-2], labels[-1]


def casino_url(match: str, labels: set[str]) -> bool:
    """A matched link that points at gambling (see above)."""
    host = _url_host(match)
    if host is None:
        return False
    label, tld = host
    return (label in labels or tld in GAMBLING_TLDS
            or gambling_word(label))


# a promo word, then "code", then the code itself
PROMO_RE = re.compile(
    r"(?<!\w)(promo|bonus|use|ref|referral|affiliate) ?code ?[:\-]? ?"
    r"([A-Za-z0-9]{3,20})(?!\w)", re.IGNORECASE)


def _norm_ocr(text: str) -> str:
    """NFKC, zero-width removed, whitespace collapsed; case and the
    . : / - that links need are kept."""
    s = unicodedata.normalize("NFKC", text)
    s = _ZERO_WIDTH.sub("", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Cf")
    return " ".join(s.split())


def _promo_ok(m: re.Match, brand: set[str], labels: set[str]) -> bool:
    """A casino promo code: the code is a profile casino name (any case,
    "USE CODE STAKE") or names gambling ("SPIN50"); never the campaign's
    own brand. A sponsor code ("use code GAMER") is not a casino hit."""
    code = normalize_text(m.group(2))
    if code in brand:
        return False
    bare = re.sub(r"\d+$", "", code)
    return code in labels or bare in labels or gambling_word(code)


def find_casino(items, casino_terms, brand=()) -> list[dict]:
    """[{t, kind: name|url|promo_code, items: [ocr item, ...]}] for every
    casino name, link or promo code in a frame. Items of one frame are
    joined in reading order, so a match may span several OCR words.
    `brand` names (the campaign's own) are never a promo code."""
    if not casino_terms:
        return []
    names = [normalize_text(n) for n in casino_terms.get("names", ())]
    names = [n for n in names if n]
    own = {normalize_text(b) for b in brand} - {""}
    labels = _casino_labels(casino_terms.get("names", ()))
    hits = []
    for t, group in frames_text(items).items():
        parts, spans, pos = [], [], 0
        for it in group:
            s = _norm_ocr(it["text"])
            parts.append(s)
            spans.append((pos, pos + len(s), it))
            pos += len(s) + 1
        line = " ".join(parts)

        def covered(a: int, b: int) -> list[dict]:
            return [it for (x, y, it) in spans if x < b and y > a]

        word_line = normalize_text(line)
        for n in names:
            if f" {n} " in f" {word_line} ":
                # boxes: the items whose own words overlap the name
                toks = set(n.split())
                its = [it for (_, _, it) in spans
                       if toks & set(normalize_text(it["text"]).split())]
                hits.append({"t": t, "kind": "name", "items": its})
        if casino_terms.get("url_pattern"):
            for m in URL_RE.finditer(line):
                if casino_url(m.group(0), labels):
                    hits.append({"t": t, "kind": "url",
                                 "items": covered(m.start(), m.end())})
        if casino_terms.get("promo_code_pattern"):
            for m in PROMO_RE.finditer(line):
                if _promo_ok(m, own, labels):
                    hits.append({"t": t, "kind": "promo_code",
                                 "items": covered(m.start(), m.end())})
    return [h for h in hits if h["items"]]


BOX_PAD = 0.02           # normalized padding added on every side
MERGE_GAP_SEC = 1.0      # boxes this close in time (and touching) merge


@dataclass
class _Box:
    x0: float
    y0: float
    x1: float
    y1: float
    t0: float
    t1: float

    def touches(self, o: "_Box") -> bool:
        return (self.x0 <= o.x1 and o.x0 <= self.x1 and self.y0 <= o.y1
                and o.y0 <= self.y1 and self.t0 <= o.t1 + MERGE_GAP_SEC
                and o.t0 <= self.t1 + MERGE_GAP_SEC)

    def union(self, o: "_Box") -> "_Box":
        return _Box(min(self.x0, o.x0), min(self.y0, o.y0),
                    max(self.x1, o.x1), max(self.y1, o.y1),
                    min(self.t0, o.t0), max(self.t1, o.t1))


def _clamp(v: float) -> float:
    return min(1.0, max(0.0, v))


def blur_boxes(hits, frame_step: float, source_size=None,
               pad: float = BOX_PAD) -> list[dict]:
    """Padded, merged boxes for every casino hit. Each box is shown from
    t0 to t1 (absolute source seconds, widened by half a sample step) at
    `box` = [x, y, w, h] normalized to the frame, plus `box_px` in source
    pixels when `source_size` = (width, height) is known. OCR runs on the
    proxy; the normalized box maps to the source because both are the
    same picture at different sizes."""
    half = max(0.0, frame_step) / 2
    boxes = []
    for h in hits:
        for it in h["items"]:
            x, y, w, hh = it["box"]
            boxes.append(_Box(_clamp(x - pad), _clamp(y - pad),
                              _clamp(x + w + pad), _clamp(y + hh + pad),
                              max(0.0, h["t"] - half), h["t"] + half))
    merged = True
    while merged:
        merged = False
        out: list[_Box] = []
        for b in boxes:
            for i, o in enumerate(out):
                if b.touches(o):
                    out[i] = o.union(b)
                    merged = True
                    break
            else:
                out.append(b)
        boxes = out
    boxes.sort(key=lambda b: (b.t0, b.y0, b.x0))
    res = []
    for b in boxes:
        d = {"t0": round(b.t0, 3), "t1": round(b.t1, 3),
             "box": [round(b.x0, 4), round(b.y0, 4),
                     round(b.x1 - b.x0, 4), round(b.y1 - b.y0, 4)]}
        if source_size:
            sw, sh = source_size
            px0, py0 = math.floor(b.x0 * sw), math.floor(b.y0 * sh)
            px1, py1 = math.ceil(b.x1 * sw), math.ceil(b.y1 * sh)
            d["box_px"] = [px0, py0, px1 - px0, py1 - py0]
        res.append(d)
    return res


def check_casino(items, casino_terms, brand=()) -> tuple[Check, list[dict]]:
    """(check, hits). 'fail' sets the casino_footage flag (routing and
    blur only, never a strike)."""
    hits = find_casino(items, casino_terms, brand)
    if hits:
        kinds = sorted({h["kind"] for h in hits})
        return Check(CASINO_TERMS, DEEP, "fail", R_CASINO_HIT,
                     value={"kinds": kinds,
                            "times": sorted({h["t"] for h in hits})}), hits
    return Check(CASINO_TERMS, DEEP, "pass", R_CASINO_CLEAN), hits


# ---------------------------------------------------------- storytime tail

STORYTIME_TAIL_SEC = 2.5      # the brief's minimum real ending


@dataclass
class Segment:
    start: float              # clip-relative seconds
    end: float
    real: bool


def parse_segments(raw) -> list[Segment] | None:
    """[{start, end, real}] in clip-relative seconds; None when junk."""
    if not isinstance(raw, list) or not raw:
        return None
    out = []
    for s in raw:
        if not isinstance(s, dict) or not isinstance(s.get("real"), bool):
            return None
        a, b = s.get("start"), s.get("end")
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) for v in (a, b)) or not 0 <= a < b:
            return None
        out.append(Segment(float(a), float(b), s["real"]))
    return sorted(out, key=lambda s: s.start)


def tail_is_real(segments: list[Segment], duration: float,
                 tail: float = STORYTIME_TAIL_SEC) -> bool:
    """The real segments cover [duration - tail, duration] without gaps."""
    need = duration - tail
    reach = need
    for s in sorted((s for s in segments if s.real), key=lambda s: s.start):
        if s.start <= reach + 1e-6 and s.end > reach:
            reach = s.end
    return reach >= duration - 1e-6


def check_tail_segments(segments, duration: float,
                        tail: float = STORYTIME_TAIL_SEC) -> Check:
    if duration < tail:
        return Check(STORYTIME_TAIL, DEEP, "fail", R_TAIL_TOO_SHORT,
                     value={"tail_sec": tail, "method": "segments"},
                     strike=True)
    ok = tail_is_real(segments, duration, tail)
    return Check(STORYTIME_TAIL, DEEP, "pass" if ok else "fail",
                 R_TAIL_REAL if ok else R_TAIL_SYNTHETIC,
                 value={"tail_sec": tail, "method": "segments"},
                 strike=not ok)


CONTENT_LEVEL = 24            # brighter than this is picture, not a bar
ASPECT_POSITIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def content_area(img):
    """The image without letterbox/pillarbox bars (rows and columns that
    are all near black); None when nothing is left."""
    gray = img if img.ndim == 2 else img.max(axis=2)
    rows = (gray > CONTENT_LEVEL).any(axis=1).nonzero()[0]
    cols = (gray > CONTENT_LEVEL).any(axis=0).nonzero()[0]
    if len(rows) < 8 or len(cols) < 8:
        return None
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def aspect_crops(img, aspect: float) -> list:
    """Crops of `img` at width/height `aspect`, slid across the long side
    (a vertical clip is a crop of a wide source, not always centred)."""
    h, w = img.shape[:2]
    if aspect <= 0 or h < 2 or w < 2:
        return []
    if abs(w / h - aspect) < 0.02:
        return [img]
    if w / h > aspect:                       # source wider: slide across x
        cw = max(2, round(h * aspect))
        return [img[:, round((w - cw) * p):round((w - cw) * p) + cw]
                for p in ASPECT_POSITIONS]
    ch = max(2, round(w / aspect))
    return [img[round((h - ch) * p):round((h - ch) * p) + ch, :]
            for p in ASPECT_POSITIONS]


HASH_MAX_DISTANCE = 10        # of 64 bits
FLAT_STD = 3.0                # a frame this flat proves nothing


def dhash(img) -> int | None:
    """64-bit difference hash of a BGR or gray image; None for a flat
    frame (black or one colour), which cannot prove it is real footage."""
    import cv2
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < FLAT_STD:
        return None
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = small[:, 1:] > small[:, :-1]
    v = 0
    for b in bits.flatten():
        v = (v << 1) | int(b)
    return v


def hash_matches(tail_hashes, source_hashes,
                 max_distance: int = HASH_MAX_DISTANCE) -> bool:
    """Every tail frame is a near-copy of some source frame."""
    if not tail_hashes or not source_hashes:
        return False
    for h in tail_hashes:
        if h is None or not any(
                s is not None and bin(h ^ s).count("1") <= max_distance
                for s in source_hashes):
            return False
    return True

