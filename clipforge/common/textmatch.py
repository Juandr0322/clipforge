"""Shared text matchers: money figures and campaign terms (F69).

Used by the headline caption preset (accent colour, headline figure) and,
later, by the compliance checks and highlight scoring. Both functions take
whatever they are given (transcripts and model output can hold junk) and
never raise: anything that is not a string simply has no matches.

Money forms recognised (case-insensitive):
  $10,000   $10k   $1.2M   $5 million   $50 grand   -$500   US$5
  10,000 dollars   1.2 million dollars   10k bucks   50 grand   (spoken)
Not money: other dollars (S$5, A$5, C$5, HK$5), times ("10:30 dollars"),
zero or leading-zero numbers, and a bare "grand" after a
year or before a name ("the 2024 grand prize", "1990 grand", "50 grand
slam"); after "$" grand is always money ("$50 grand on the slot").
Spelled-out numbers ("fifty grand") are not recognised: ASR engines write
spoken amounts as digits.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass

MAX_TEXT_CHARS = 200_000          # longer input is cut, never scanned whole

_SCALES = {"k": 1e3, "thousand": 1e3, "grand": 1e3, "m": 1e6, "mil": 1e6,
           "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}
_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_SCALE = r"thousand|million|billion|grand|mil|bn|k|m|b"
# a bare "N grand" followed by one of these words is a name, not money
# ("the 2024 grand prize", "grand prix", "grand slam", "grand total")
GRAND_DENY = ("prize", "prizes", "prix", "opening", "finale", "slam",
              "theft", "total", "jury", "canyon", "piano", "central",
              "scheme", "tour", "master", "masters")
_UNIT = r"dollars?|bucks|usd"
_YEAR = re.compile(r"(?:19|20)\d\d")
_LEADING_ZERO = re.compile(r"0\d")
_DENY_AFTER = re.compile(rf"\s+(?:{'|'.join(GRAND_DENY)})\b", re.IGNORECASE)
_RANGE_GAP = re.compile(r"\s*(?:-|–|to)\s*", re.IGNORECASE)

# $10,000 / $10k / $1.2M / $5 million / $50 grand / -$500 / US$5. A sign
# counts only when nothing word-like is right before it ("$1,000-$2,000" is
# a range of two positives). Another letter before "$" is a different
# currency (S$, A$, C$, HK$): no match.
_DOLLAR = re.compile(
    r"(?:(?<![\w$.,])(?P<sign>[-−]))?(?<![A-Za-z$])(?:US)?\$\s?"
    rf"(?P<num>{_NUM})(?:\s?(?P<scale>{_SCALE})\b)?"
    rf"(?:\s(?:{_UNIT})\b)?(?![\d.,:]*\d)", re.IGNORECASE)
# 10,000 dollars / 1.2 million dollars / 10k bucks / 50 grand. Never part of
# a time ("10:30"), a decimal or a dollar amount.
_SPOKEN = re.compile(
    rf"(?<![\w$.,:])(?P<num>{_NUM})(?![\d.,:]*\d)"
    rf"(?:\s?(?P<scale>{_SCALE})\b)?"
    rf"(?:\s(?P<unit>{_UNIT})\b)?", re.IGNORECASE)


@dataclass(frozen=True)
class MoneyMatch:
    start: int        # character offsets into the (possibly cut) text
    end: int
    text: str         # the matched text as written
    value: float      # in dollars (negative for "-$500")
    display: str      # compact form for a headline: "$10K", "-$500"


def _display(num: str, scale: str | None, sign: str) -> str:
    if not scale:
        return f"{sign}${num}"
    s = scale.lower()
    if s in ("k", "m", "b"):
        return f"{sign}${num}{s.upper()}"
    if s in ("grand", "thousand"):
        return f"{sign}${num}K"
    if s in ("mil", "million"):
        return f"{sign}${num} million"
    return f"{sign}${num} billion"


def _match(m: re.Match, scale_from: re.Match | None = None
           ) -> MoneyMatch | None:
    """MoneyMatch for a regex match. `scale_from` gives the scale for the
    first number of a range ("1-2 million dollars")."""
    num = m.group("num")
    scale = (scale_from or m).group("scale")
    sign = "-" if "sign" in m.groupdict() and m.group("sign") else ""
    if _LEADING_ZERO.match(num):
        return None
    try:
        value = float(num.replace(",", "")) * (
            _SCALES[scale.lower()] if scale else 1.0)
    except (ValueError, KeyError, OverflowError):
        return None
    if value == 0 or not math.isfinite(value):
        return None
    return MoneyMatch(m.start(), m.end(), m.group(0),
                      -value if sign else value, _display(num, scale, sign))


def _spoken_ok(m: re.Match, text: str) -> bool:
    """A bare number is money with a unit ("dollars"), or with "grand"
    unless it is a year or a name ("grand prize") follows."""
    if m.group("unit"):
        return True
    if (m.group("scale") or "").lower() != "grand":
        return False
    return not (_YEAR.fullmatch(m.group("num"))
                or _DENY_AFTER.match(text, m.end()))


def find_money(text) -> list[MoneyMatch]:
    """Money figures in `text`, in order. Junk input gives []."""
    if not isinstance(text, str) or not text:
        return []
    text = text[:MAX_TEXT_CHARS]
    try:
        found = [x for x in map(_match, _DOLLAR.finditer(text)) if x]
        taken = [(x.start, x.end) for x in found]
        spoken = [m for m in _SPOKEN.finditer(text)
                  if not any(a < m.end() and m.start() < b for a, b in taken)]
        for i, m in enumerate(spoken):
            x = None
            if _spoken_ok(m, text):
                x = _match(m)
            elif (not m.group("scale") and i + 1 < len(spoken)
                  and spoken[i + 1].group("unit")
                  and _RANGE_GAP.fullmatch(text, m.end(),
                                           spoken[i + 1].start())):
                # the first number of a range: "1,000-2,000 dollars"
                x = _match(m, scale_from=spoken[i + 1])
            if x:
                found.append(x)
    except (RecursionError, MemoryError):
        return []
    return sorted(found, key=lambda x: x.start)




def fold(text) -> str:
    """Case- and accent-folded text with collapsed whitespace ('' for junk)."""
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFKD", text[:MAX_TEXT_CHARS])
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return " ".join(s.casefold().split())


def contains_term(text, term, aliases=()) -> bool:
    """True when `term` or one of `aliases` appears in `text` as whole words
    (so "acme" does not match "acmes"), ignoring case and accents.
    Junk text, terms or aliases count as no match; never raises."""
    hay = fold(text)
    if not hay:
        return False
    names = [term]
    if isinstance(aliases, (list, tuple, set, frozenset)):
        names.extend(aliases)
    for name in names:
        needle = fold(name)
        if not needle:
            continue
        if re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", hay):
            return True
    return False
