"""
F66 routing: route(profile, flags, kind, caption) is pure and deterministic,
with one test per rule.
"""
import copy
from pathlib import Path

import pytest
import yaml

from clipforge.campaigns.profile import ProfileError, load_profile, parse_profile
from clipforge.campaigns.routing import active_flags, allowed_accounts, route

FIX = Path(__file__).resolve().parent / "fixtures" / "profiles"
P = load_profile("sample", FIX)
SAMPLE = yaml.safe_load((FIX / "sample.yaml").read_text(encoding="utf-8"))


def _allowed(flags=(), kind="main", profile=P):
    return allowed_accounts(profile, flags, kind)


def test_main_clip_goes_to_main_accounts_only():
    assert _allowed() == ["main_ig", "main_tt", "main_yt"]
    blocked = {d.account: d.reason for d in route(P) if not d.allowed}
    assert blocked == {"story": "account posts ai_storytime clips only",
                       "memes": "account posts text_meme clips only"}


def test_casino_footage_never_tiktok():
    assert _allowed(["casino_footage"]) == ["main_ig", "main_yt"]
    tt = next(d for d in route(P, ["casino_footage"]) if d.account == "main_tt")
    assert not tt.allowed and tt.reason == "casino_footage: exclude_platforms"
    assert tt.hashtags == () and tt.caption == ""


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


@pytest.mark.parametrize("action,values,expected", [
    ("exclude_platforms", ["tiktok"], ["main_ig", "main_yt"]),
    ("exclude_accounts", ["main_ig"], ["main_tt", "main_yt"]),
    ("only_platforms", ["shorts"], ["main_yt"]),
    ("only_accounts", ["main_tt", "main_yt"], ["main_tt", "main_yt"]),
    ("only_kinds", ["main"], ["main_ig", "main_tt", "main_yt"]),
])
def test_each_rule_action(action, values, expected):
    d = copy.deepcopy(SAMPLE)
    d["routing"] = [{"if_flag": "casino_footage", action: values}]
    p = parse_profile(d, "sample.yaml")
    assert _allowed(["casino_footage"], profile=p) == expected
    assert _allowed(profile=p) == ["main_ig", "main_tt", "main_yt"]


def test_no_rules_means_main_default_only():
    d = copy.deepcopy(SAMPLE)
    d["routing"] = []
    p = parse_profile(d, "sample.yaml")
    assert _allowed(["casino_footage"], profile=p) == ["main_ig", "main_tt",
                                                       "main_yt"]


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


def test_active_flags_ignores_unknown():
    assert active_flags(["text_meme", "nope", 3], "ai_storytime") == (
        "text_meme", "ai_storytime")
    assert active_flags(None, None) == ()


def test_unknown_flag_rejected_at_load():
    d = copy.deepcopy(SAMPLE)
    d["routing"][0]["if_flag"] = "explicit_content"
    with pytest.raises(ProfileError, match=r"routing\[0\]\.if_flag"):
        parse_profile(d, "sample.yaml")
