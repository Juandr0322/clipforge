"""
Module 6a — Captions.

Turns word-level transcript timestamps into short-form style caption
"cards" (1-4 words each), rendered as an ASS subtitle file that ffmpeg
burns in via libass.

Units rule: input times are absolute seconds; card times are converted to
CLIP-RELATIVE seconds here (single conversion point, to keep the
seconds-vs-anything-else bug class impossible to reintroduce).
"""
from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from clipforge.transcribe.schema import Word

MAX_WORDS_PER_CARD = 4
CARD_GAP_BREAK = 0.6         # a pause longer than this starts a new card
PUNCT_BREAK = ".!?,;:"


class CaptionCard(BaseModel):
    text: str
    start: float               # clip-relative seconds
    end: float


@dataclass
class CaptionStyle:
    font: str = "Poppins"
    font_size: int = 72                  # for 1080x1920 canvas
    primary_color: str = "&H00FFFFFF"    # white (ASS BGR order)
    outline_color: str = "&H00000000"    # black
    outline: int = 4
    shadow: int = 1
    bold: bool = True
    margin_v: int = 640                  # px from bottom: lower-center,
    #                                      clear of platform UI overlays
    play_res_x: int = 1080
    play_res_y: int = 1920


def group_words(words: list[Word], clip_start: float,
                clip_end: float) -> list[CaptionCard]:
    """Group words inside [clip_start, clip_end] into caption cards.
    Break on: max card size, long pauses, or trailing punctuation."""
    return [card for card, _ in group_word_cards(words, clip_start, clip_end)]


def group_word_cards(words: list[Word], clip_start: float, clip_end: float
                     ) -> list[tuple[CaptionCard, list[Word]]]:
    """group_words, with the transcript words of each card (F69 needs them
    for word-by-word captions)."""
    inside = [w for w in words
              if clip_start <= (w.start + w.end) / 2 < clip_end]
    cards: list[tuple[CaptionCard, list[Word]]] = []
    cur: list[Word] = []

    def flush():
        if not cur:
            return
        cards.append((CaptionCard(
            text=" ".join(w.w for w in cur),
            start=round(cur[0].start - clip_start, 3),
            end=round(cur[-1].end - clip_start, 3),
        ), list(cur)))
        cur.clear()

    for w in inside:
        if cur:
            gap = w.start - cur[-1].end
            if len(cur) >= MAX_WORDS_PER_CARD or gap > CARD_GAP_BREAK:
                flush()
        cur.append(w)
        if w.w and w.w[-1] in PUNCT_BREAK and len(cur) >= 2:
            flush()
    flush()

    # extend each card's end to the next card's start (no dead air between
    # captions), capped at +0.8s hold on the final card
    only = [c for c, _ in cards]
    for a, b in zip(only, only[1:]):
        a.end = round(min(b.start, a.end + 0.8), 3)
    if only:
        only[-1].end = round(min(only[-1].end + 0.8,
                                 clip_end - clip_start), 3)
    # clamp starts to clip
    for c in only:
        c.start = max(0.0, c.start)
        c.end = max(c.start + 0.05, c.end)
    return cards


def _ass_time(t: float) -> str:
    t = max(0.0, t)
    h = int(t // 3600)
    m = int(t % 3600 // 60)
    s = int(t % 60)
    cs = int(round((t - int(t)) * 100))
    if cs == 100:
        s, cs = s + 1, 0
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


# F57: campaign ad disclosure, small boxed label below the platforms' top bar
DISCLOSURE_MARGIN_V = 140
DISCLOSURE_FONT_SIZE = 40


def ass_escape(text: str) -> str:
    """Strip ASS override syntax from text placed in a Dialogue line. A CR
    or LF becomes a space, so text can never start a new line of the file
    (a forged Dialogue or Style line)."""
    return (text.replace("\\", "").replace("{", "(").replace("}", ")")
            .replace("\r", " ").replace("\n", " "))


def ass_document(st: CaptionStyle, extra_styles: str,
                 lines: list[str]) -> str:
    """The captions ASS file: header, the Cap style plus `extra_styles`
    (complete Style lines, each ending in a newline), then the events."""
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {st.play_res_x}
PlayResY: {st.play_res_y}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{st.font},{st.font_size},{st.primary_color},&H000000FF,{st.outline_color},&H80000000,{-1 if st.bold else 0},0,0,0,100,100,0,0,1,{st.outline},{st.shadow},2,60,60,{st.margin_v},1
{extra_styles}
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    return header + "\n".join(lines) + "\n"


# F69: required on-screen brand, boxed, just above the caption line
BRAND_FONT_SIZE = 56
BRAND_PAD = 12               # opaque box padding of the Brand style
BRAND_MIN_FONT_SIZE = 36
BRAND_MAX_WIDTH = 900        # px, the width of the platforms' shared safe zone
BRAND_CHAR_WIDTH = 0.7       # widest-case glyph width / font size (bold caps)


def fit_brand(text: str) -> tuple[str, int]:
    """(text, font size) so the boxed brand is at most BRAND_MAX_WIDTH wide
    by estimate: shrink the font down to BRAND_MIN_FONT_SIZE, then cut the
    text with an ellipsis."""
    room = BRAND_MAX_WIDTH - 2 * BRAND_PAD
    n = max(1, len(text))
    size = min(BRAND_FONT_SIZE, int(room / (n * BRAND_CHAR_WIDTH)))
    if size >= BRAND_MIN_FONT_SIZE:
        return text, size
    keep = int(room / (BRAND_MIN_FONT_SIZE * BRAND_CHAR_WIDTH))
    return text[:max(1, keep - 1)].rstrip() + "…", BRAND_MIN_FONT_SIZE


def brand_margin_v(st: CaptionStyle) -> int:
    """Bottom margin of the brand label: one caption line plus a gap above
    the captions, so it follows the captions (stacked layouts move them)."""
    return st.margin_v + st.font_size + 2 * st.outline + 40


def fixed_overlays(st: CaptionStyle, disclosure: tuple[str, float] | None,
                   brand_overlay: tuple[str, float] | None,
                   brand_top: int | None = None
                   ) -> tuple[str, list[str]]:
    """(style lines, events) for the disclosure (F57) and brand overlay
    (F69). Both live in the captions file so every fallback render keeps
    them. Texts are expected sanitised; they are escaped again here.
    `brand_top` puts the brand top-centre at that margin (used under the
    headline bar) instead of just above the captions."""
    styles, lines = "", []
    if disclosure:
        styles += _DISC_STYLE.format(font=st.font)
    if brand_overlay:
        brand_text, brand_size = fit_brand(ass_escape(brand_overlay[0]))
        styles += (f"Style: Brand,{st.font},{brand_size},&H00FFFFFF,"
                   "&H000000FF,&H00000000,&HA0000000,-1,0,0,0,100,100,0,0,"
                   f"3,{BRAND_PAD},0,"
                   + (f"2,60,60,{brand_margin_v(st)}" if brand_top is None
                      else f"8,60,60,{brand_top}") + ",1\n")
    if disclosure:
        text, dur = disclosure
        lines.append(f"Dialogue: 1,{_ass_time(0)},{_ass_time(dur)},"
                     f"Disc,,0,0,0,,{ass_escape(text)}")
    if brand_overlay:
        lines.append(f"Dialogue: 1,{_ass_time(0)},"
                     f"{_ass_time(brand_overlay[1])},Brand,,0,0,0,,"
                     f"{brand_text}")
    return styles, lines


def to_ass(cards: list[CaptionCard], style: CaptionStyle | None = None,
           disclosure: tuple[str, float] | None = None,
           brand_overlay: tuple[str, float] | None = None) -> str:
    """ASS captions. `disclosure` (F57) is (sanitised text, seconds): drawn
    top-left for the whole clip. It lives in this file, not the overlay
    file, because every render attempt (plain and fallback cuts included)
    burns this file in, so a campaign clip never loses its ad label.
    `brand_overlay` (F69) is (sanitised text, seconds), drawn the same way
    from 0 s, just above the captions."""
    st = style or CaptionStyle()
    lines = []
    for c in cards:
        lines.append(f"Dialogue: 0,{_ass_time(c.start)},{_ass_time(c.end)},"
                     f"Cap,,0,0,0,,{ass_escape(c.text).upper()}")
    styles, extra = fixed_overlays(st, disclosure, brand_overlay)
    return ass_document(st, styles, lines + extra)


_DISC_STYLE = ("Style: Disc,{font}," + str(DISCLOSURE_FONT_SIZE) +
               ",&H00FFFFFF,&H000000FF,&H00000000,&HA0000000,-1,0,0,0,100,"
               "100,0,0,3,10,0,7,50,50," + str(DISCLOSURE_MARGIN_V) + ",1\n")


def parse_ass_times(ass_text: str) -> list[tuple[float, float, str]]:
    """Parse Dialogue times back out (used by tests to verify sync)."""
    out = []
    for line in ass_text.splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(",", 9)
        def sec(ts):
            h, m, s = ts.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
        out.append((sec(parts[1]), sec(parts[2]), parts[9]))
    return out
