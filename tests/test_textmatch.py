"""F69: shared money / term matcher (clipforge/common/textmatch.py)."""
import math

import pytest

from clipforge.common.textmatch import contains_term, find_money, fold


def _texts(s):
    return [m.text for m in find_money(s)]


@pytest.mark.parametrize("text,want,value", [
    ("we won $10,000 tonight", "$10,000", 10_000),
    ("$10k on one spin", "$10k", 10_000),
    ("$10K", "$10K", 10_000),
    ("that's $1.2M right there", "$1.2M", 1_200_000),
    ("$1.2 million", "$1.2 million", 1_200_000),
    ("$5 million dollars", "$5 million dollars", 5_000_000),
    ("$500", "$500", 500),
    ("$2.50 a spin", "$2.50", 2.5),
    ("$ 300 bet", "$ 300", 300),
    ("$50 grand", "$50 grand", 50_000),
    ("10,000 dollars", "10,000 dollars", 10_000),
    ("1,000,000 dollars", "1,000,000 dollars", 1_000_000),
    ("1.2 million dollars", "1.2 million dollars", 1_200_000),
    ("10k bucks", "10k bucks", 10_000),
    ("fifty? no, 50 grand", "50 grand", 50_000),
    ("3 billion USD", "3 billion USD", 3e9),
    ("one dollar? 1 dollar", "1 dollar", 1),
    ("WON 10,000 DOLLARS!", "10,000 DOLLARS", 10_000),
])
def test_find_money_forms(text, want, value):
    found = find_money(text)
    assert [m.text for m in found] == [want]
    m = found[0]
    assert text[m.start:m.end] == want
    assert math.isclose(m.value, value)
    assert m.display.startswith("$")


@pytest.mark.parametrize("text,display", [
    ("$10,000", "$10,000"), ("10,000 dollars", "$10,000"),
    ("$10k", "$10K"), ("$1.2M", "$1.2M"), ("50 grand", "$50K"),
    ("1.2 million dollars", "$1.2 million"), ("3 billion bucks", "$3 billion"),
])
def test_display(text, display):
    assert find_money(text)[0].display == display


@pytest.mark.parametrize("text", [
    "", "no money here", "10,000 people watched", "a million views",
    "100", "$", "$$", "$abc", "dollars", "1.2 million", "10k followers",
    "USD", "the 1990s", "$,", "$.5", "10 dollarsign", "grand prize",
    "page 10,000", "1,0000 dollars",
])
def test_find_money_negatives(text):
    assert find_money(text) == []


@pytest.mark.parametrize("text", [
    # "grand" followed by a word, or after a year (review round 1)
    "the 1990 grand prix", "win the 2024 grand prize", "50 grand prize",
    "100 grand slam", "2024 grand", "in 1999 grand.", "the 5 grand total",
    "a 10 grand piano", "3 grand canyon tours", "1 grand central",
    # times
    "10:30 dollars", "12:00 grand", "at 10:30 dollars", "$10:30",
    # zero and leading zeros
    "0 dollars", "$0", "00 grand", "05 dollars", "$007", "0.0 dollars",
    # other dollars
    "S$5", "A$5", "C$5", "HK$5", "NZ$10k", "AUD$5",
])
def test_find_money_review_negatives(text):
    assert find_money(text) == [], text


# (line, [values]) as heard on casino / slot streams (review round 2)
CASINO = [
    ("I won 50 grand today", [50_000]),
    ("lost 20 grand last night", [20_000]),
    ("from 2 grand to 5 grand", [2_000, 5_000]),
    ("$50 grand on the slot", [50_000]),
    ("$50 grand prize", [50_000]),
    ("bonus buy was $1,000-$2,000", [1_000, 2_000]),
    ("bets between 1,000-2,000 dollars", [1_000, 2_000]),
    ("bets between 1-2 million dollars", [1e6, 2e6]),
    ("I'm down -$500 already", [-500]),
    ("-$500", [-500]),
    ("100x on a $20 spin pays $2,000", [20, 2_000]),
    ("max win 5,000x, that's $100k!", [100_000]),
    ("he dropped $250k on blackjack", [250_000]),
    ("balance is 12,450 dollars", [12_450]),
    ("$1.5M wager race this month", [1.5e6]),
    ("deposit 200 bucks, get 100 free spins", [200]),
    ("the grand prize is $10,000", [10_000]),
    ("cashed out 75 grand.", [75_000]),
    ("session ends at 11:30, up 3 grand", [3_000]),
    ("2024 grand prix was crazy, won $500 on it", [500]),
    ("bought the bonus for $400 and hit 40 grand", [400, 40_000]),
    ("buy in 1k dollars", [1_000]),
    ("code GRAND100 for 100% bonus", []),
    ("1000x multiplier on the 10 spin", []),
]


@pytest.mark.parametrize("line,values", CASINO, ids=range(len(CASINO)))
def test_casino_stream_lines(line, values):
    got = [m.value for m in find_money(line)]
    assert len(got) == len(values), (line, got)
    assert all(math.isclose(g, v) for g, v in zip(got, values)), (line, got)


@pytest.mark.parametrize("text,want,value,display", [
    ("we won 50 grand!", "50 grand", 50_000, "$50K"),
    ("50 grand, nice", "50 grand", 50_000, "$50K"),
    ("2024 dollars", "2024 dollars", 2024, "$2024"),
    ("lost -$500 there", "-$500", -500, "-$500"),
    ("down −$1.2M", "−$1.2M", -1.2e6, "-$1.2M"),
    ("US$5 tip", "US$5", 5, "$5"),
    ("$0.50 spin", "$0.50", 0.5, "$0.50"),
])
def test_find_money_review_positives(text, want, value, display):
    found = find_money(text)
    assert [m.text for m in found] == [want]
    assert math.isclose(found[0].value, value)
    assert found[0].display == display


def test_several_in_order_without_overlap():
    s = "from $500 to 10,000 dollars then $1.2M and 50 grand"
    assert _texts(s) == ["$500", "10,000 dollars", "$1.2M", "50 grand"]
    spans = [(m.start, m.end) for m in find_money(s)]
    assert spans == sorted(spans)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def test_dollar_amount_not_double_counted_with_unit():
    assert _texts("$10,000 dollars") == ["$10,000 dollars"]


def test_trailing_punctuation():
    assert _texts("we won $10,000.") == ["$10,000"]
    assert _texts("$10k, nice") == ["$10k"]


# ------------------------------------------------------------ terms
@pytest.mark.parametrize("text,term,aliases,want", [
    ("shout out to ACME tonight", "acme", (), True),
    ("acmes are great", "acme", (), False),
    ("superacme", "acme", (), False),
    ("ACME!", "acme", (), True),
    ("Café Olé is here", "cafe ole", (), True),
    ("cafe   OLE", "Café Olé", (), True),
    ("say ackmee loud", "acme", ("ackmee", "ak me"), True),
    ("say ak me loud", "acme", ("ackmee", "ak me"), True),
    ("nothing", "acme", ("ackmee",), False),
    ("x", "", (), False),
    ("", "acme", (), False),
    ("$10k bonus", "$10k", (), True),
    ("İSTANBUL", "istanbul", (), True),
])
def test_contains_term(text, term, aliases, want):
    assert contains_term(text, term, aliases) is want


def test_fold():
    assert fold("  Ça  VA\tBien ") == "ca va bien"
    assert fold(None) == ""


# ------------------------------------------------------------ fuzz
JUNK = [None, 0, 1.5, float("nan"), float("inf"), True, b"$10k", ["$10k"],
        {"a": "$10k"}, ("$10k",), object(), "\x00\ud800$1‮0k",
        "$" * 10_000, "9" * 5000 + " dollars", "1," * 5000 + "000 dollars",
        "{\\b1}$10k", "x" * 300_000 + " $10k"]


@pytest.mark.parametrize("junk", JUNK, ids=range(len(JUNK)))
def test_never_raises(junk):
    for m in find_money(junk):
        assert isinstance(m.text, str) and isinstance(m.value, float)
    assert isinstance(contains_term(junk, "acme"), bool)
    assert isinstance(contains_term("acme", junk), bool)
    assert contains_term("acme", "zzz", junk) in (True, False)
    assert isinstance(fold(junk), str)


def test_random_fuzz_never_raises():
    import random
    rnd = random.Random(69)
    alphabet = "$0123456789,. kKmMbgrandollarsbucksUSD\n\t{}\\é"
    for _ in range(2000):
        s = "".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 40)))
        for m in find_money(s):
            assert s[m.start:m.end] == m.text
            assert m.value != 0
        contains_term(s, s[:5], [s[-3:], None, 7])
