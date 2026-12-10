"""Shared text matchers: money figures and campaign terms (F69).

Used by the headline caption preset (accent colour, headline figure) and,
later, by the compliance checks and highlight scoring. Both functions take
whatever they are given (transcripts and model output can hold junk) and
never raise: anything that is not a string simply has no matches.

Money forms recognised (case-insensitive):
  $10,000   $10k   $1.2M   $5 million   $50 grand   -$500   US$5
  10,000 dollars   1.2 million dollars   10k bucks   50 grand   (spoken)
Not money: other dollars (S$5, A$5, C$5, HK$5), times ("10:30 dollars"),
zero or leading-zero numbers, and "grand" followed by a word or after a
year ("the 2024 grand prize", "1990 grand").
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
# "grand" only when no word follows it: "50 grand!" is money, "the 2024
# grand prize" is not
_SCALE = r"thousand|million|billion|grand(?!\s*[^\W_])|mil|bn|k|m|b"
_UNIT = r"dollars?|bucks|usd"
_YEAR = re.compile(r"(?:19|20)\d\d")
_LEADING_ZERO = re.compile(r"0\d")

# $10,000 / $10k / $1.2M / $5 million / $50 grand / -$500 / US$5. Another
# letter before "$" is a different currency (S$, A$, C$, HK$): no match.
_DOLLAR = re.compile(
    rf"(?<![A-Za-z$])(?P<sign>[-−])?(?:US)?\$\s?(?P<num>{_NUM})"
    rf"(?:\s?(?P<scale>{_SCALE})\b)?"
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


def _match(m: re.Match) -> MoneyMatch | None:
    num, scale = m.group("num"), m.group("scale")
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


def find_money(text) -> list[MoneyMatch]:
    """Money figures in `text`, in order. Junk input gives []."""
    if not isinstance(text, str) or not text:
        return []
    text = text[:MAX_TEXT_CHARS]
    try:
        found = [x for x in map(_match, _DOLLAR.finditer(text)) if x]
        taken = [(x.start, x.end) for x in found]
        for m in _SPOKEN.finditer(text):
            # a bare number is money only with a unit ("dollars") or "grand"
            sc = (m.group("scale") or "").lower()
            if not m.group("unit") and (
                    sc != "grand" or _YEAR.fullmatch(m.group("num"))):
                continue
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            x = _match(m)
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
