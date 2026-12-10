"""
F66 routing: route(profile, flags, kind, caption) is pure and deterministic,
with one test per rule.
"""
import copy
from pathlib import Path

import pytest
import yaml

from clipforge.campaigns.profile import ProfileError, load_profile, parse_profile
from clipforge.campaigns.routing import (
    active_flags, allowed_accounts, normalize, route,
)

FIX = Path(__file__).resolve().parent / "fixtures" / "profiles"
P = load_profile("sample", FIX)
SAMPLE = yaml.safe_load((FIX / "sample.yaml").read_text(encoding="utf-8"))


def _allowed(flags=(), kind="main", profile=P):
    return allowed_accounts(profile, flags, kind)


def _profile(**changes):
    d = copy.deepcopy(SAMPLE)
    d.update(changes)
    return parse_profile(d, "sample.yaml")


def test_main_clip_goes_to_main_accounts_only():
    assert _allowed() == ["main_ig", "main_tt", "main_yt"]
    blocked = {d.account: d.reason for d in route(P) if not d.allowed}
    assert blocked == {
        "story": "clip is main; account posts ai_storytime clips only",
        "memes": "clip is main; account posts text_meme clips only"}


def test_casino_footage_never_tiktok():
    assert _allowed(["casino_footage"]) == ["main_ig", "main_yt"]
    tt = next(d for d in route(P, ["casino_footage"]) if d.account == "main_tt")
    assert not tt.allowed and tt.reason == "casino_footage: never on tiktok"
    assert tt.hashtags == () and tt.caption == ""


@pytest.mark.parametrize("routing", [
    [],                                                        # no rule
    [{"if_flag": "casino_footage", "only_platforms": ["tiktok"]}],
    [{"if_flag": "casino_footage", "only_accounts": ["main_tt"]}],
    [{"if_flag": "text_meme", "exclude_accounts": ["memes"]}],
])
def test_casino_never_tiktok_is_enforced_in_code(routing):
    p = _profile(routing=routing)
    for kind in ("main", "ai_storytime", "text_meme"):
        for d in route(p, ["casino_footage"], kind):
            assert not (d.allowed and d.platform == "tiktok")
    assert "main_tt" not in _allowed(["casino_footage"], profile=p)


def test_special_kinds_default_to_their_own_accounts_without_rules():
    p = _profile(routing=[])
    assert _allowed(profile=p) == ["main_ig", "main_tt", "main_yt"]
    assert _allowed(kind="text_meme", profile=p) == ["memes"]
    assert _allowed(["text_meme"], profile=p) == ["memes"]
    assert _allowed(kind="ai_storytime", profile=p) == ["story"]
    (ig,) = [d for d in route(p, (), "text_meme") if d.account == "main_ig"]
    assert ig.reason == "clip is text_meme; account posts main clips only"


def test_only_rule_overrides_the_kind_default():
    p = _profile(routing=[{"if_flag": "text_meme",
                           "only_kinds": ["text_meme", "main"]}])
    assert _allowed(["text_meme"], profile=p) == ["main_ig", "main_tt",
                                                  "main_yt", "memes"]


def test_only_platforms_rule_does_not_lift_the_kind_default():
    # reels holds main_ig and the ai_storytime account; the rule must not
    # send a main casino clip to the storytime or meme accounts
    p = _profile(routing=[{"if_flag": "casino_footage",
                           "only_platforms": ["reels", "shorts", "x"]}])
    assert _allowed(["casino_footage"], profile=p) == ["main_ig", "main_yt"]
    togi = load_profile("togi")
    d = togi.to_json()
    d["routing"] = [{"if_flag": "casino_footage",
                     "only_platforms": ["reels", "shorts"]}]
    p2 = parse_profile(d, "togi.yaml")
    assert _allowed(["casino_footage"], profile=p2) == ["instagram", "shorts"]


def test_only_accounts_naming_another_kind_widens():
    p = _profile(routing=[{"if_flag": "casino_footage",
                           "only_accounts": ["main_yt", "story"]}])
    assert _allowed(["casino_footage"], profile=p) == ["main_yt", "story"]


def test_bare_string_flag_is_one_flag():
    assert _allowed("casino_footage") == ["main_ig", "main_yt"]
    assert _allowed("text_meme") == ["memes"]


@pytest.mark.parametrize("flags", [["Casino_Footage"], [" CASINO_FOOTAGE "],
                                   "Casino_Footage"])
def test_flag_case_and_spaces_ignored(flags):
    assert _allowed(flags) == ["main_ig", "main_yt"]


@pytest.mark.parametrize("flags,kind,reason", [
    (["casino"], "main", "unknown flag"),
    (["casino_footage", "nope"], "main", "unknown flag"),
    ([1], "main", "unknown flag"),
    ([None], "main", "unknown flag"),
    ([["casino_footage"]], "main", "unknown flag"),
    (5, "main", "unknown flag"),
    ((), "weird_kind", "unknown kind"),
    ((), 5, "unknown kind"),
    ((), [], "unknown kind"),
])
def test_unknown_or_junk_fails_closed(flags, kind, reason):
    out = route(P, flags, kind, "caption")
    assert len(out) == len(P.accounts)
    assert all(not d.allowed and d.reason == reason and d.caption == ""
               and d.hashtags == () for d in out)


def test_text_meme_only_text_meme_account():
    assert _allowed(["text_meme"]) == ["memes"]
    assert _allowed(kind="text_meme") == ["memes"]


def test_ai_storytime_kind_only_storytime_accounts():
    assert _allowed(kind="ai_storytime") == ["story"]
    assert _allowed(["ai_storytime"]) == ["story"]


def test_combined_flags_apply_all_rules():
    # text_meme narrows to the memes account; casino_footage then removes it
    # when that account is on tiktok
    d = copy.deepcopy(SAMPLE)
    d["accounts"][4]["platform"] = "tiktok"
    p = parse_profile(d, "sample.yaml")
    assert _allowed(["text_meme"], profile=p) == ["memes"]
    assert _allowed(["text_meme", "casino_footage"], profile=p) == []
    assert _allowed(["casino_footage", "text_meme"]) == ["memes"]
    assert _allowed(["casino_footage"], kind="ai_storytime") == ["story"]
    # an extra exclude rule stacks on top of the text_meme rule
    p2 = _profile(routing=SAMPLE["routing"] + [
        {"if_flag": "casino_footage", "exclude_accounts": ["memes"]}])
    assert _allowed(["text_meme", "casino_footage"], profile=p2) == []
    assert _allowed(["text_meme"], profile=p2) == ["memes"]


@pytest.mark.parametrize("action,values,expected", [
    ("exclude_platforms", ["shorts"], ["main_ig"]),
    ("exclude_accounts", ["main_ig"], ["main_yt"]),
    ("only_platforms", ["shorts"], ["main_yt"]),
    ("only_accounts", ["main_tt", "main_yt"], ["main_yt"]),
    ("only_kinds", ["main", "text_meme"], ["main_ig", "main_yt", "memes"]),
])
def test_each_rule_action(action, values, expected):
    # main_tt is always out: casino_footage never goes to tiktok
    p = _profile(routing=[{"if_flag": "casino_footage", action: values}])
    assert _allowed(["casino_footage"], profile=p) == expected
    assert _allowed(profile=p) == ["main_ig", "main_tt", "main_yt"]


def test_hashtags_unique_niche_first_within_limits():
    for d in route(P, (), "main", "a caption"):
        if not d.allowed:
            continue
        tags = list(d.hashtags)
        assert P.hashtags.min_total <= len(tags) <= P.hashtags.max_total
        assert 8 <= len(tags) <= 12
        assert len({t.lower() for t in tags}) == len(tags)
        assert tags[:3] == ["#brand", "#brandclips", "#niche3"]
        assert tags == ["#brand", "#brandclips", "#niche3", "#fyp", "#viral",
                        "#foryou", "#clips", "#trending", "#reels", "#shorts"]


def test_togi_profile_hashtags_and_casino_route():
    p = load_profile("togi")
    allowed = route(p, ["casino_footage"], "main", "Big win")
    assert all(d.platform != "tiktok" for d in allowed if d.allowed)
    assert [d.account for d in allowed if d.allowed] == ["instagram", "shorts"]
    for d in allowed:
        if d.allowed:
            assert 8 <= len(d.hashtags) <= 12
            assert len(set(d.hashtags)) == len(d.hashtags)


def test_decision_fields_and_caption():
    (ig,) = [d for d in route(P, (), "main", "  Big \n win  ")
             if d.account == "main_ig"]
    assert ig.to_json() == {
        "account": "main_ig", "platform": "reels", "handle": "@sample_ig",
        "kind": "main", "rpm": 0.2, "allowed": True, "reason": "ok",
        "caption": "Big win", "hashtags": list(P.hashtags.pick())}


def test_pure_and_deterministic():
    before = P.to_json()
    flags = ["text_meme", "casino_footage"]
    a = route(P, flags, "main", "x")
    b = route(P, list(reversed(flags)), "main", "x")
    assert a == b == route(P, tuple(flags), "main", "x")
    assert flags == ["text_meme", "casino_footage"]
    assert P.to_json() == before
    assert [d.account for d in a] == [acc.id for acc in P.accounts]


@pytest.mark.parametrize("flags,kind,caption", [
    (None, None, None), ("casino_footage", 5, 7), ([1, None, ["x"]], [], {}),
    (["unknown_flag"], "weird_kind", b"bytes"), ((), "main", ""),
])
def test_junk_inputs_never_raise(flags, kind, caption):
    out = route(P, flags, kind, caption)
    assert len(out) == len(P.accounts)
    assert all(d.caption == "" for d in out)


def test_active_flags_and_normalize():
    assert active_flags(["Text_Meme"], "ai_storytime") == (
        "text_meme", "ai_storytime")
    assert active_flags(None, None) == ()
    assert normalize(["text_meme", "nope"], "main") == ((), "unknown flag")
    assert normalize("casino_footage", None) == (("casino_footage",), None)


def test_unknown_flag_rejected_at_load():
    d = copy.deepcopy(SAMPLE)
    d["routing"][0]["if_flag"] = "explicit_content"
    with pytest.raises(ProfileError, match=r"routing\[0\]\.if_flag"):
        parse_profile(d, "sample.yaml")
