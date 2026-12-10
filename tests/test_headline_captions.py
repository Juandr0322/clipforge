"""F69: caption preset headline_bar, brand overlay, unchanged default ASS.

The brand used here is a neutral placeholder: campaign brand text only ever
comes from a profile, never from code.
"""
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from clipforge.common.manifest import Manifest, Stage
from clipforge.platforms import shared_safe_zone
from clipforge.refine.refine import RefinedClip, RefinedSet
from clipforge.reframe.detect import CropKeyframe, CropPath
from clipforge.render import headline as hl
from clipforge.render.captions import (
    CaptionStyle, group_words, parse_ass_times, to_ass,
)
from clipforge.render.overlays import OverlayConfig
from clipforge.transcribe.schema import Segment, Transcript, Word

REPO = Path(__file__).resolve().parents[1]
ACCENT = "#FFD700"                 # gold -> &H00D7FF&
ACCENT_ASS = "&H00D7FF&"
CLIP_LEN = 11.5

WORDS = [("We", 0.30, 0.50), ("won", 0.55, 0.80), ("$10,000", 0.85, 1.60),
         ("on", 1.70, 1.85), ("{one}", 1.90, 2.20), ("spin!", 2.25, 2.70),
         ("Then", 3.60, 3.80), ("1.2", 3.85, 4.10), ("million", 4.15, 4.50),
         ("dollars.", 4.55, 5.00), ("Crazy", 6.10, 6.40), ("night", 6.45,
                                                             6.90),
         ("with", 7.00, 7.20), ("the", 7.25, 7.40), ("crew", 7.45, 7.90)]
MONEY_WORDS = {"$10,000", "1.2", "MILLION", "DOLLARS."}

# Captured from ports-8100 (git show ports-8100:clipforge/render/captions.py)
# for WORDS[:10] in a 0-12 s clip: to_ass(group_words(...)).
OLD_ASS = (
    "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\n"
    "WrapStyle: 2\nScaledBorderAndShadow: yes\n\n[V4+ Styles]\nFormat: Name, "
    "Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
    "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, "
    "Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
    "MarginR, MarginV, Encoding\nStyle: Cap,Poppins,72,&H00FFFFFF,&H000000FF"
    ",&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,1,2,60,60,640,1\n\n"
    "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, "
    "MarginV, Effect, Text\n"
    "Dialogue: 0,0:00:00.30,0:00:01.90,Cap,,0,0,0,,WE WON $10,000 ON\n"
    "Dialogue: 0,0:00:01.90,0:00:03.50,Cap,,0,0,0,,(ONE) SPIN!\n"
    "Dialogue: 0,0:00:03.60,0:00:05.80,Cap,,0,0,0,,THEN 1.2 MILLION "
    "DOLLARS.\n")


def _words(items=WORDS, offset=0.0):
    return [Word(w=w, start=a + offset, end=b + offset) for w, a, b in items]


def _preset(**kw):
    args = dict(label="brand_headline", brand_text="ACME",
                accent_color=ACCENT)
    args.update(kw)
    return hl.make_preset("headline_bar", **args)


def _style_events(ass, style):
    out = []
    for line in ass.splitlines():
        if line.startswith("Dialogue:") and line.split(",")[3] == style:
            out.append(parse_ass_times(line)[0])
    return out


_TAG = re.compile(r"\{[^}]*\}")


def _plain(text):
    return _TAG.sub("", text).replace("\\N", " ")


# --------------------------------------------------------------- default
def test_default_to_ass_same_as_captured():
    cards = group_words(_words(WORDS[:10]), 0.0, 12.0)
    assert to_ass(cards) == OLD_ASS
    assert to_ass(cards, brand_overlay=None) == OLD_ASS


def _old_captions():
    src = subprocess.run(
        ["git", "show", "ports-8100:clipforge/render/captions.py"], cwd=REPO,
        capture_output=True, text=True, encoding="utf-8")
    if src.returncode != 0:
        pytest.skip("ports-8100 not available in this checkout")
    mod = importlib.util.module_from_spec(
        importlib.util.spec_from_loader("captions_p8100", loader=None))
    sys.modules["captions_p8100"] = mod
    exec(compile(src.stdout, "captions_p8100.py", "exec"), mod.__dict__)
    return mod


def test_default_to_ass_same_as_ports_8100_fuzz():
    import random
    old = _old_captions()
    rnd = random.Random(8100)
    for _ in range(200):
        t, ws = 0.0, []
        for _ in range(rnd.randint(0, 30)):
            t += rnd.random() * 1.2
            d = rnd.random() * 0.6 + 0.01
            ws.append(Word(w=rnd.choice(["hi", "x.", "{a}\\b", "$10k", "é,"]),
                           start=round(t, 3), end=round(t + d, 3)))
            t += d
        a, b = rnd.random() * 5, rnd.random() * 30 + 5
        st = CaptionStyle(margin_v=rnd.choice([640, 900]))
        disc = rnd.choice([None, ("#ad {x}\\", 9.5)])
        new = to_ass(group_words(ws, a, b), st, disclosure=disc)
        was = old.to_ass(old.group_words(ws, a, b),
                         old.CaptionStyle(margin_v=st.margin_v),
                         disclosure=disc)
        assert new == was


# --------------------------------------------------------------- preset
@pytest.mark.parametrize("color,want", [
    ("#FFD700", "&H00D7FF&"), ("#ff0000", "&H0000FF&"),
    ("#0000FF", "&HFF0000&"), ("#123456", "&H563412&")])
def test_accent_colour_converted(color, want):
    assert hl.ass_color(color) == want
    assert _preset(accent_color=color).accent == want


@pytest.mark.parametrize("color", [
    "FFD700", "#FFF", "#GGGGGG", "#FFD7000", " #FFD700", "#FFD700\n", None,
    0xFFD700, True, ["#FFD700"], "&H00D7FF&"])
def test_bad_accent_colour_rejected(color):
    with pytest.raises(ValueError, match="accent_color"):
        _preset(accent_color=color)


@pytest.mark.parametrize("kw,field", [
    ({"label": ""}, "label"), ({"label": None}, "label"),
    ({"brand_text": 5}, "brand_text"),
    ({"headline_template": "{brand} only"}, "headline_template"),
    ({"headline_template": "x" * 81 + "{figure}"}, "headline_template"),
    ({"headline_template": 3}, "headline_template")])
def test_bad_preset_fields_rejected(kw, field):
    with pytest.raises(ValueError, match=field):
        _preset(**kw)


def test_unknown_base_rejected():
    with pytest.raises(ValueError, match="base"):
        hl.make_preset("karaoke", label="x", brand_text="ACME",
                       accent_color=ACCENT)


def test_headline_brand_plus_first_money():
    p = _preset()
    assert hl.headline_text(p, _words(), 0.0, CLIP_LEN, "hook") == \
        "ACME $10,000"
    # spoken form is shown compact; a figure outside the clip is ignored
    late = _words(WORDS[6:10])
    assert hl.headline_text(p, late, 0.0, CLIP_LEN, "hook") == \
        "ACME $1.2 million"
    assert hl.headline_text(p, _words(WORDS[:3]), 1.5, 9.0, "the hook") == \
        "ACME the hook"


def test_headline_template_and_sanitising():
    p = _preset(brand_text="{\\b1}AC\\NME‮\n",
                headline_template="{brand} WON {figure}!")
    # same rules as overlays.sanitize_text: syntax characters removed
    assert p.brand_text == "b1ACNME"
    text = hl.headline_text(p, [], 0.0, 5.0, "a {\\fs200}big hook")
    assert text == "b1ACNME WON a fs200big hook!"
    assert not re.search(r"[{}\\\n‮]", text)


def test_headline_length_capped():
    p = _preset()
    text = hl.headline_text(p, [], 0.0, 5.0, "word " * 50)
    assert len(text) <= hl.HEADLINE_MAX_CHARS and text.endswith("…")


def _build(words=None, **kw):
    words = _words() if words is None else words
    return hl.build_headline_ass(words, 0.0, CLIP_LEN, _preset(),
                                 kw.pop("hook", "the hook"), **kw)


def test_one_headline_event_for_whole_clip():
    ass, head = _build(total=CLIP_LEN + 10)
    ev = _style_events(ass, "Head")
    assert len(ev) == 1
    a, b, text = ev[0]
    assert a == 0.0 and b == pytest.approx(CLIP_LEN + 10)
    assert head == "ACME $10,000"
    assert text == f"ACME {{\\c{ACCENT_ASS}}}$10,000{{\\r}}"


def test_headline_inside_safe_zone_and_below_disclosure():
    zone = shared_safe_zone()
    ass, _ = _build(disclosure=("#ad " + "x" * 76, 20.0))
    style = next(x for x in ass.splitlines() if x.startswith("Style: Head,"))
    f = style.split(",")
    align, ml, mr, mv = int(f[18]), int(f[19]), int(f[20]), int(f[21])
    assert align == 8                                  # top centre
    assert ml >= zone.x and 1080 - mr <= zone.x + zone.width
    # worst case: the longest headline, widest glyphs, both lines
    for text in ("W" * 60, "WWWWW " * 10, "ACME $1,000,000 dollars " * 3):
        _, lines, longest = hl.wrap_headline(text, ACCENT_ASS,
                                             hl.chars_per_line(zone))
        assert lines <= hl.HEADLINE_MAX_LINES
        box = hl.headline_box(lines, longest, zone)
        assert box.x >= zone.x and box.y >= zone.y
        assert box.x + box.width <= zone.x + zone.width
        assert box.y + box.height <= zone.y + zone.height
        assert box.y >= hl.disclosure_bottom()        # no overlap
    assert mv - hl.HEADLINE_PAD == hl.headline_box(1, 5, zone).y


def test_wrap_never_splits_money():
    out, lines, _ = hl.wrap_headline("ACME WON 1.2 million dollars",
                                     ACCENT_ASS, 20)
    assert out == f"ACME WON\\N{{\\c{ACCENT_ASS}}}1.2 million dollars{{\\r}}"
    assert lines == 2
    # too long for one line: wraps between its words, still coloured
    out, lines, longest = hl.wrap_headline("A 1.2 million dollars", ACCENT_ASS,
                                           10)
    assert lines == 2 and longest <= 10
    assert _plain(out) == "A 1.2 million…"
    assert "A " not in re.findall(r"\}(.*?)\{", out)


def test_word_by_word_events():
    ass, _ = _build()
    caps = _style_events(ass, "Cap")
    inside = [w for w in _words() if (w.start + w.end) / 2 < CLIP_LEN]
    pops = []
    for a, b, text in caps:
        assert 0.0 <= a < b <= CLIP_LEN + 1e-9
        m = re.search(r"\{\\fscx115\\fscy115\}(.*?)\{\\fscx100\\fscy100\}",
                      text)
        assert m, text
        pops.append((a, _plain(m.group(1))))
    # one highlight event per word, in spoken order
    assert [w for _, w in pops] == [hl.sanitize_text(w.w, 40).upper()
                                    for w in inside]
    starts = {w.w.upper().strip("{}"): w.start for w in inside}
    for a, b, text in caps:
        shown = _plain(text).split()
        for word in shown:
            # no word is on screen before it is spoken
            assert starts[word] <= a + 1e-9, (word, a)


def test_word_events_never_start_early_with_odd_times():
    ws = [Word(w="a", start=1.234, end=1.3), Word(w="b", start=1.301,
                                                    end=1.9)]
    ev = hl.word_events(ws, 0.0, 5.0, ACCENT_ASS)
    assert [round(a, 2) for a, _, _ in ev] == [1.24, 1.31]
    ass, _ = hl.build_headline_ass(ws, 0.0, 5.0, _preset())
    for a, _, text in _style_events(ass, "Cap"):
        first = ws[0] if "B" not in _plain(text) else ws[1]
        assert a >= first.start


def test_money_words_only_get_accent():
    ass, _ = _build()
    for line in ass.splitlines():
        if not line.startswith("Dialogue:"):
            continue
        text = line.split(",", 9)[9]
        coloured = re.findall(r"\{\\c&H[0-9A-F]{6}&\}(.*?)\{\\r\}", text)
        for c in coloured:
            assert re.search(r"\{\\c(&H[0-9A-F]{6}&)\}", text).group(1) == \
                ACCENT_ASS
            assert all(w in MONEY_WORDS | {"$10,000"} for w in
                       _plain(c).split()), c
        stripped = re.sub(r"\{\\c&H[0-9A-F]{6}&\}.*?\{\\r\}", "", text)
        assert "\\c" not in stripped
        assert not any(w in MONEY_WORDS for w in _plain(stripped).split())
    assert ass.count(f"\\c{ACCENT_ASS}") >= 4


def test_no_injection_from_words_hook_or_brand():
    bad = [Word(w="{\\fs200\\c&H0000FF&}x", start=0.2, end=0.4),
           Word(w="a\\Nb", start=0.5, end=0.7)]
    p = hl.make_preset("headline_bar", label="l", brand_text="{\\an5}B",
                       accent_color=ACCENT)
    ass, _ = hl.build_headline_ass(bad, 0.0, 3.0, p, "{\\p1}m 0 0")
    for line in ass.splitlines():
        if line.startswith("Dialogue:"):
            text = line.split(",", 9)[9]
            rest = re.sub(r"\{\\(fscx\d+\\fscy\d+|c&H[0-9A-F]{6}&|r)\}", "",
                          text).replace("\\N", "")
            assert "{" not in rest and "}" not in rest and "\\" not in rest


def test_brand_overlay_in_captions_ass():
    cards = group_words(_words(WORDS[:10]), 0.0, 12.0)
    ass = to_ass(cards, brand_overlay=("ACME {\\b1}", 3.0))
    assert "Style: Brand," in ass
    ev = _style_events(ass, "Brand")
    assert ev == [(0.0, 3.0, "ACME (b1)")]
    ass2, _ = _build(brand_overlay=("ACME", 3.0))
    assert _style_events(ass2, "Brand") == [(0.0, 3.0, "ACME")]


def test_brand_overlay_clear_of_captions():
    st = CaptionStyle()
    from clipforge.render.captions import brand_margin_v
    cap_top = st.margin_v + st.font_size + 2 * st.outline
    assert brand_margin_v(st) > cap_top
    zone = shared_safe_zone()
    assert 1920 - brand_margin_v(st) - 80 >= zone.y


# ------------------------------------------------- review round 1 fixes
def _style_fields(ass, name):
    line = next(x for x in ass.splitlines()
                if x.startswith(f"Style: {name},"))
    return line.split(",")


@pytest.mark.parametrize("ws", [
    # duplicate starts and zero-length words (Whisper)
    [("a", 1.0, 1.0), ("b", 1.0, 1.0), ("c", 1.0, 1.4), ("d", 1.5, 1.9)],
    # out of order: "b" is stamped before "a"
    [("a", 1.0, 1.2), ("b", 0.8, 1.3), ("c", 1.4, 1.6), ("d", 1.7, 2.0)],
    [("a", 2.0, 2.2), ("b", 1.0, 1.1), ("c", 0.5, 0.6), ("d", 2.3, 2.6)],
])
def test_word_events_monotonic_without_zero_length(ws):
    words = [Word.model_construct(w=w, start=a, end=b) for w, a, b in ws]
    ev = hl.word_events(words, 0.0, 5.0, ACCENT_ASS)
    assert ev
    for (a, b, _), (c, _, _) in zip(ev, ev[1:]):
        assert b - a >= 0.01 and b <= c + 1e-9      # no overlap, no flicker
    assert ev[-1][1] - ev[-1][0] >= 0.01
    seen = set()
    for a, _, text in ev:
        shown = _plain(text).split()
        for word in shown:
            spoken = next(s for w, s, _ in ws if w.upper() == word)
            assert spoken <= a + 1e-9, (word, a)    # never shown early
        seen |= set(shown)
    assert seen == {w.upper() for w, _, _ in ws}    # every word appears


def test_stacked_layouts_keep_captions_and_brand_below_headline():
    import dataclasses
    from clipforge.layout import CAM_SHARE_MAX, CAM_SHARE_MIN, Box, Layout
    p = _preset(brand_text="ACME CASINO STREAMS LIVE")   # two-line headline
    share = CAM_SHARE_MIN
    while share <= CAM_SHARE_MAX + 1e-9:
        lay = Layout(name="s", frame_w=1920, frame_h=1080,
                     facecam=Box(0, 0, 10, 10), game=Box(0, 0, 10, 10),
                     cam_share=share)
        base = CaptionStyle()
        st = dataclasses.replace(
            base, margin_v=lay.caption_margin_v(base.font_size))
        ass, head = hl.build_headline_ass(
            _words(), 0.0, CLIP_LEN, p, style=st,
            disclosure=("#ad Sponsored", 20.0), brand_overlay=("ACME", 3.0))
        text = _style_events(ass, "Head")[0][2]
        n = text.count("\\N") + 1
        assert n == 2, head
        head_mv = int(_style_fields(ass, "Head")[21])
        head_bottom = (head_mv - hl.HEADLINE_PAD + 2 * hl.HEADLINE_PAD
                       + -(-n * hl.HEADLINE_FONT_SIZE * hl.LINE_HEIGHT // 1))
        b = _style_fields(ass, "Brand")
        assert b[18] == "8"
        brand_top = int(b[21])
        assert brand_top - hl.BRAND_PAD >= head_bottom, share
        cap_mv = int(_style_fields(ass, "Cap")[21])
        cap = dataclasses.replace(st, margin_v=cap_mv)
        assert hl.caption_top(cap) >= hl.brand_box_bottom(brand_top), share
        assert cap_mv <= st.margin_v              # only ever moved down
        share += 0.01


def test_default_caption_position_kept_under_headline():
    ass, _ = _build(brand_overlay=("ACME", 3.0))
    assert _style_fields(ass, "Cap")[21] == "640"


@pytest.mark.parametrize("brand,tpl", [
    ("ACME SUPER LONG BRAND NAME XX", None),
    ("ACME", "{brand} JUST WON A HUGE AMOUNT TONIGHT {figure}"),
    ("ACME SUPER LONG BRAND NAME XX", "{figure} WIN {brand}"),
])
def test_truncation_never_cuts_the_figure(brand, tpl):
    p = _preset(brand_text=brand, headline_template=tpl)
    ws = [Word(w="$1,000,000", start=0.5, end=1.0),
          Word(w="dollars", start=1.0, end=1.4)]
    text = hl.headline_text(p, ws, 0.0, 5.0, "hook")
    assert "$1,000,000" in text and len(text) <= hl.HEADLINE_MAX_CHARS
    _, n, _ = hl.wrap_headline(text, ACCENT_ASS, hl.chars_per_line(
        shared_safe_zone()))
    assert n <= hl.HEADLINE_MAX_LINES


def test_long_hook_trimmed_not_the_brand():
    text = hl.headline_text(_preset(), [], 0.0, 5.0, "word " * 50)
    assert text.startswith("ACME word") and text.endswith("…")
    assert len(text) <= hl.HEADLINE_MAX_CHARS


def test_no_space_before_punctuation_after_money():
    out, _, _ = hl.wrap_headline("ACME won $10,000!", ACCENT_ASS, 20)
    assert _plain(out) == "ACME won $10,000!"
    assert out.endswith(f"{{\\c{ACCENT_ASS}}}$10,000{{\\r}}!")
    out, _, _ = hl.wrap_headline("(10,000 dollars).", ACCENT_ASS, 20)
    assert _plain(out) == "(10,000 dollars)."


def test_negative_money_keeps_sign_and_colour():
    ws = [Word(w="lost", start=0.2, end=0.4), Word(w="-$500", start=0.5,
                                                    end=0.9)]
    ass, head = hl.build_headline_ass(ws, 0.0, 3.0, _preset())
    assert head == "ACME -$500"
    assert f"{{\\c{ACCENT_ASS}}}-$500{{\\r}}" in ass
    cap = _style_events(ass, "Cap")[-1][2]
    assert f"{{\\c{ACCENT_ASS}}}-$500{{\\r}}" in cap


def test_newline_in_word_cannot_start_a_new_line():
    ws = [Word(w="hi\nDialogue: 0,0:00:00.00,0:00:09.00,Cap,,0,0,0,,X",
               start=0.2, end=0.5),
          Word(w="there\r\nStyle: Evil", start=0.6, end=0.9)]
    for ass in (to_ass(group_words(ws, 0.0, 3.0)),
                to_ass(group_words(ws, 0.0, 3.0), disclosure=("a\nb", 2.0),
                       brand_overlay=("c\rd", 1.0)),
                hl.build_headline_ass(ws, 0.0, 3.0, _preset())[0]):
        lines = ass.splitlines()
        events = lines[lines.index("[Events]") + 1:]
        assert all(x.startswith(("Format:", "Dialogue:")) for x in events)
        assert not any(x.lower().startswith("style: evil") for x in lines)
        assert "\r" not in ass


# ------------------------------------------------- review round 2 fixes
def _assert_clean(ev, words, clip_start, dur):
    for a, b, _ in ev:
        assert 0.0 <= a and b <= dur + 1e-9 and b - a >= 0.01 - 1e-9
    for (a, b, _), (c, _, _) in zip(ev, ev[1:]):
        assert b <= c + 1e-9, (a, b, c)                 # no overlap
    # ASS stores centiseconds: check the times as written, too
    ass_ev = [(float(_ass_time_str(a)), float(_ass_time_str(b)))
              for a, b, _ in ev]
    for (_, b), (c, _) in zip(ass_ev, ass_ev[1:]):
        assert b <= c + 1e-9
    starts = {}
    for w in words:
        key = hl.sanitize_text(w.w, 40).upper()
        starts[key] = min(starts.get(key, 1e9), w.start - clip_start)
    for a, _, text in ev:
        for word in _plain(text).split():
            assert starts[word] <= a + 1e-9, (word, a)  # never early


def _ass_time_str(t):
    s = hl._ass_time(t)
    h, m, sec = s.split(":")
    return str(int(h) * 3600 + int(m) * 60 + float(sec))


def test_cards_that_meet_do_not_overlap():
    # punctuation breaks cards with no gap; card 2 starts 5 ms after card 1
    # ends, and card 3 is stamped before card 2's last word (backstep)
    ws = [Word.model_construct(w=w, start=a, end=b) for w, a, b in [
        ("one", 0.100, 0.300), ("two.", 0.300, 0.495),
        ("three", 0.500, 0.700), ("four.", 0.700, 1.000),
        ("five", 0.900, 1.100), ("six", 1.100, 1.300)]]
    ev = hl.word_events(ws, 0.0, 5.0, ACCENT_ASS)
    _assert_clean(ev, ws, 0.0, 5.0)
    assert len(ev) >= 5
    # found by the fuzz below: a zero-length word ends a full (4-word) card
    # at the very time the next card's first word starts
    ws = [Word.model_construct(w=w, start=a, end=b) for w, a, b in [
        ("w0", 0.1, 0.1), ("w1", 0.11, 0.31), ("w2", 0.61, 0.66),
        ("w3", 0.91, 0.91), ("w4", 0.91, 1.11)]]
    _assert_clean(hl.word_events(ws, 0.0, 5.0, ACCENT_ASS), ws, 0.0, 5.0)


def test_events_clamped_to_clip():
    ws = [Word(w="a", start=0.2, end=0.4), Word(w="b", start=2.95, end=3.0)]
    ev = hl.word_events(ws, 0.0, 3.0, ACCENT_ASS)
    assert ev and all(b <= 3.0 for _, b, _ in ev)
    ev = hl.word_events(ws, 10.0, 13.0, ACCENT_ASS)
    assert ev == []
    # a clip that starts mid-word: nothing before 0
    ws = [Word(w="a", start=9.9, end=10.3), Word(w="b", start=10.4,
                                                  end=10.8)]
    ev = hl.word_events(ws, 10.0, 13.0, ACCENT_ASS)
    assert ev and ev[0][0] >= 0.0


def test_word_events_fuzz_whisper_like():
    import random
    rnd = random.Random(69)
    vocab = ["we", "won", "$10,000", "on", "spin!", "then", "1.2", "million",
             "dollars.", "crazy", "x", "ok,", "go"]
    for _ in range(2000):
        t, ws = rnd.uniform(0, 2), []
        for i in range(rnd.randint(1, 25)):
            r = rnd.random()
            if r < 0.15:
                d = 0.0                               # zero-length word
            else:
                d = rnd.choice([0.001, 0.05, 0.2, 0.4])
            if r > 0.9 and ws:
                t = max(0.0, t - rnd.choice([0.05, 0.3, 1.0]))   # backstep
            ws.append(Word.model_construct(w=f"{rnd.choice(vocab)}{i}",
                                           start=round(t, 3),
                                           end=round(t + d, 3)))
            t += d + rnd.choice([0.0, 0.001, 0.01, 0.3, 0.8])
        cs = rnd.uniform(0, 2)
        ce = cs + rnd.uniform(0.5, 12)
        ev = hl.word_events(ws, cs, ce, ACCENT_ASS)
        _assert_clean(ev, ws, cs, ce - cs)


@pytest.mark.parametrize("brand", ["ACME", "A" * 30, "W" * 60, "x" * 200])
def test_brand_box_fits_safe_zone(brand):
    from clipforge.render.captions import (
        BRAND_CHAR_WIDTH, BRAND_MIN_FONT_SIZE, BRAND_PAD,
    )
    ass = to_ass([], brand_overlay=(brand, 3.0))
    size = int(_style_fields(ass, "Brand")[2])
    text = _style_events(ass, "Brand")[0][2]
    assert BRAND_MIN_FONT_SIZE <= size <= 56
    width = len(text) * size * BRAND_CHAR_WIDTH + 2 * BRAND_PAD
    assert width <= shared_safe_zone().width
    if len(brand) <= 30:
        assert text == brand                      # shrunk, not cut
    else:
        assert text.endswith("…") and size == BRAND_MIN_FONT_SIZE
    if brand == "ACME":
        assert size == 56


# --------------------------------------------------------------- render_job
def _make_video(path: Path, dur=12):
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc=duration={dur}:size=640x360:rate=30",
        "-f", "lavfi", "-i", f"sine=frequency=300:duration={dur}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(path)], check=True)


@pytest.fixture(scope="module")
def base_job(tmp_path_factory):
    """A 12 s synthetic job at REFRAMED with a hand-written transcript."""
    from clipforge.ingest.ingest import ingest
    root = tmp_path_factory.mktemp("hl")
    _make_video(root / "src.mp4")
    m = ingest(root / "src.mp4", root, job_id="hljob")
    jd = root / m.job_id
    words = _words()
    Transcript(engine="mock", audio_duration_sec=12.0, words=words,
               segments=[Segment(id=0, text="x", start=0.3, end=7.9)]
               ).save(jd / "transcript.json")
    clip = RefinedClip(id=0, candidate_id=0, start=0.0, end=CLIP_LEN,
                       speech_start=0.3, speech_end=7.9, score=80,
                       hook="the hook", type="other", n_words=len(words),
                       segment_ids=[0])
    RefinedSet(source_duration_sec=12.0, clips=[clip]).save(
        jd / "refined.json")
    (jd / "crops").mkdir(exist_ok=True)
    CropPath(clip_id=0, mode="center",
             keyframes=[CropKeyframe(t=0.0, cx=0.5)]).save(
        jd / "crops" / "clip_000.json")
    m = Manifest.load(jd)
    m.transcript_path = "transcript.json"
    m.refined_path = "refined.json"
    m.crop_paths_dir = "crops"
    m.stage = Stage.REFRAMED
    m.save(jd)
    return jd


@pytest.fixture
def job(base_job, tmp_path):
    jd = tmp_path / base_job.name
    shutil.copytree(base_job, jd)
    return jd


@pytest.fixture
def fake_render(monkeypatch):
    """Skip the encode: record every render_clip call."""
    import clipforge.render.run as run
    calls = []

    def render_clip(src, out, start, end, crop, **kw):
        calls.append(kw)
        if kw.get("overlay_ass") is not None and calls[0].get("fail"):
            raise run.RenderError("boom")
        Path(out).write_bytes(b"x")
    monkeypatch.setattr(run, "render_clip", render_clip)
    monkeypatch.setattr(run, "verify_render", lambda *a, **k: None)
    monkeypatch.setattr(run, "make_contact_sheet", lambda *a, **k: None)
    return calls


def _quiet():
    from clipforge.audio.layer import AudioLayerConfig
    return dict(audio=AudioLayerConfig(sfx=False, music=False),
                contact_sheets=False)


def _value_adds(jd):
    rep = json.loads((jd / "renders" / "clip_000.report.json").read_text(
        encoding="utf-8"))
    return {e["name"]: e for e in rep["value_adds"]}


def test_render_job_default_ass_unchanged(job, fake_render):
    from clipforge.render.run import render_job
    old = _old_captions()
    render_job(job, caption_preset=None, brand_overlay=None, **_quiet())
    got = (job / "renders" / "clip_000.ass").read_bytes()
    want = old.to_ass(old.group_words(_words(), 0.0, CLIP_LEN))
    assert got == want.encode("utf-8")
    assert "caption_preset" not in _value_adds(job)
    assert "brand_overlay" not in _value_adds(job)


def test_render_job_preset_and_brand(job, fake_render):
    from clipforge.render.run import render_job
    render_job(job, caption_preset=_preset(), brand_overlay=("ACME", 3.0),
               **_quiet())
    ass = (job / "renders" / "clip_000.ass").read_text(encoding="utf-8")
    assert len(_style_events(ass, "Head")) == 1
    assert _style_events(ass, "Brand") == [(0.0, 3.0, "ACME")]
    va = _value_adds(job)
    assert va["brand_overlay"]["applied"] is True
    assert va["brand_overlay"]["end"] == 3.0
    assert va["caption_preset"]["preset"] == "brand_headline"
    assert va["caption_preset"]["headline"] == "ACME $10,000"
    assert va["context_overlay"]["applied"] is False
    assert all(c["ass_path"].name == "clip_000.ass" for c in fake_render)


def test_brand_overlay_capped_at_clip_and_without_captions(job, fake_render):
    from clipforge.render.run import render_job
    render_job(job, captions=False, caption_preset=_preset(),
               brand_overlay=("ACME", 99.0), **_quiet())
    ass = (job / "renders" / "clip_000.ass").read_text(encoding="utf-8")
    assert _style_events(ass, "Brand") == [(0.0, CLIP_LEN, "ACME")]
    assert not _style_events(ass, "Cap") and not _style_events(ass, "Head")
    assert _value_adds(job)["brand_overlay"]["applied"] is True


@pytest.mark.parametrize("junk", [("", 3.0), ("ACME", 0), ("ACME", True),
                                  ("ACME", float("nan")), "ACME", (1, 2)])
def test_bad_brand_overlay_is_reported_not_drawn(job, fake_render, junk):
    from clipforge.render.run import render_job
    render_job(job, brand_overlay=junk, **_quiet())
    ass = (job / "renders" / "clip_000.ass").read_text(encoding="utf-8")
    assert "Brand" not in ass
    assert _value_adds(job)["brand_overlay"]["applied"] is False


def test_fallback_render_keeps_brand_and_headline(job, fake_render):
    """When the render with extras fails, the plain cut still burns the
    captions file, which holds the headline and the brand overlay."""
    from clipforge.render.run import render_job
    fake_render.append({"fail": True})       # marker read by the fake
    fake_render.reverse()
    render_job(job, caption_preset=_preset(), brand_overlay=("ACME", 3.0),
               overlays=OverlayConfig(end_card=True), **_quiet())
    real = [c for c in fake_render if "fail" not in c]
    assert len(real) == 2 and real[0].get("overlay_ass") is not None
    assert real[1].get("overlay_ass") is None           # the plain cut
    ass = real[1]["ass_path"].read_text(encoding="utf-8")
    assert _style_events(ass, "Brand") and _style_events(ass, "Head")
    assert _value_adds(job)["brand_overlay"]["applied"] is True


# --------------------------------------------------------------- real render
@pytest.fixture(scope="module")
def real_render(base_job):
    from clipforge.render.run import render_job
    render_job(base_job, caption_preset=_preset(),
               brand_overlay=("ACME", 3.0), disclosure="#ad Sponsored",
               **_quiet())
    return base_job / "renders" / "clip_000.mp4"


def test_real_render_with_preset_and_overlay_plays(real_render):
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type:format=duration", "-of", "json",
         str(real_render)], capture_output=True, text=True,
        encoding="utf-8", check=True)
    info = json.loads(p.stdout)
    kinds = sorted(s["codec_type"] for s in info["streams"])
    assert kinds == ["audio", "video"]
    assert float(info["format"]["duration"]) == pytest.approx(CLIP_LEN,
                                                              abs=0.3)
    va = _value_adds(real_render.parent.parent)
    assert va["brand_overlay"]["applied"] is True
    assert va["caption_preset"]["applied"] is True
