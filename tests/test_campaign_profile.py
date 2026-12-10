"""
F66 campaign profiles: campaigns.json 'profile'/'sources' fields, the strict
YAML profile loader, the TOGI profile data, the job snapshot, and the rule
that no campaign-specific name appears in code.
"""
import copy
import json
import random
import re
import shutil
from pathlib import Path

import pytest
import yaml

from clipforge.campaigns import (
    CAMPAIGN_PROFILE_BAD, CampaignError, CampaignRefused, campaigns_path,
    check_capture, get_campaign, load_campaigns, read_job_campaign,
    write_job_campaign,
)
from clipforge.campaigns import profile as profile_mod
from clipforge.campaigns.profile import (
    ProfileError, load_profile, load_profile_file, parse_profile,
    read_job_profile,
)

REPO = Path(__file__).resolve().parents[1]
FIX = REPO / "tests" / "fixtures" / "profiles"
SAMPLE = yaml.safe_load((FIX / "sample.yaml").read_text(encoding="utf-8"))

GOOD = {"id": "ron-launch", "platform": "twitch", "channels": ["Ron", "ron_2"],
        "brief_url": "https://whop.com/ron", "rate_per_1k": 1.0,
        "cap_per_clip": 200, "min_payout": 2, "budget_left": 1500,
        "post_platforms": ["tiktok", "reels", "shorts"],
        "disclosure_text": "#ad Sponsored by Ron",
        "music_rule": "no_added_music", "min_sec": 10, "max_sec": 60,
        "expires": "2026-12-01", "recipe": "gaming"}
# Campaign.to_json() for GOOD, captured from f0df3af (before F66)
GOOD_JSON_BEFORE = {
    "id": "ron-launch", "platform": "twitch", "channels": ["ron", "ron_2"],
    "brief_url": "https://whop.com/ron", "rate_per_1k": 1.0,
    "cap_per_clip": 200.0, "min_payout": 2.0, "budget_left": 1500.0,
    "post_platforms": ["tiktok", "reels", "shorts"],
    "disclosure_text": "#ad Sponsored by Ron", "music_rule": "no_added_music",
    "min_sec": 10.0, "max_sec": 60.0, "expires": "2026-12-01",
    "recipe": "gaming"}
DROPBOX = "https://www.dropbox.com/scl/fo/abc123/xyz?rlkey=secretish&dl=0"


def _ws(tmp_path, *camps):
    campaigns_path(tmp_path).write_text(
        json.dumps({"campaigns": list(camps)}), encoding="utf-8")
    return tmp_path


def _write_profile(directory: Path, data, name="sample", raw=None, bom=False):
    directory.mkdir(parents=True, exist_ok=True)
    text = raw if raw is not None else yaml.safe_dump(data, sort_keys=False)
    (directory / f"{name}.yaml").write_text(("﻿" if bom else "") + text,
                                            encoding="utf-8")
    return directory


# ---------------------------------------------------- campaigns.json fields
def test_entry_without_profile_loads_as_before(tmp_path):
    (c,) = load_campaigns(_ws(tmp_path, GOOD))
    assert c.profile is None and c.sources == ()
    assert c.to_json() == GOOD_JSON_BEFORE


def test_entry_with_profile_and_sources(tmp_path):
    d = dict(GOOD, profile="sample", sources=[
        {"kind": "youtube", "channel": "@SomeChannel"},
        {"kind": "dropbox", "url": DROPBOX},
        {"kind": "youtube", "channel": "@SomeChannel"}])
    (c,) = load_campaigns(_ws(tmp_path, d), profiles_dir=FIX)
    assert c.profile == "sample"
    assert c.sources == (("youtube", "@SomeChannel"), ("dropbox", DROPBOX))
    assert get_campaign(tmp_path, "ron-launch", FIX) == c
    assert c.to_json()["sources"][1] == {"kind": "dropbox", "url": DROPBOX}


def test_repo_profile_dir_is_default(tmp_path):
    (c,) = load_campaigns(_ws(tmp_path, dict(GOOD, profile="togi")))
    assert c.profile == "togi"


@pytest.mark.parametrize("field,value,needle", [
    ("profile", "../evil", "field 'profile'"),
    ("profile", True, "field 'profile'"),
    ("sources", "nope", "field 'sources'"),
    ("sources", [{"kind": "ftp", "url": "x"}], "field 'sources[0]'"),
    ("sources", [{"kind": "youtube", "channel": "no spaces"}],
     "field 'sources[0].channel'"),
    ("sources", [{"kind": "youtube", "channel": "@ok_handle", "url": "x"}],
     "field 'sources[0].url'"),
    ("sources", [{"kind": "dropbox", "url": "https://evil.com/" + "a"}],
     "field 'sources[0].url'"),
    ("sources", [{"kind": "dropbox", "url": DROPBOX + " x"}],
     "field 'sources[0].url'"),
    ("sources", [{"kind": "dropbox"}], "field 'sources[0].url'"),
])
def test_bad_profile_or_sources(tmp_path, field, value, needle):
    with pytest.raises(CampaignError) as e:
        load_campaigns(_ws(tmp_path, dict(GOOD, **{field: value})),
                       profiles_dir=FIX)
    msg = str(e.value)
    assert "campaigns.json" in msg and needle in msg
    assert "rlkey" not in msg and "evil.com" not in msg


@pytest.mark.parametrize("profile,problem", [
    ("sample", "sample.yaml: field 'version'"),
    ("missing", "profile 'missing' is not a file in campaigns/"),
])
def test_broken_profile_refuses_only_its_campaign(tmp_path, profile, problem):
    pdir = _write_profile(tmp_path / "p", dict(SAMPLE, version="x"))
    other = dict(GOOD, id="other", expires="2099-01-01")
    _ws(tmp_path, dict(GOOD, profile=profile, expires="2099-01-01"), other)
    bad, ok = load_campaigns(tmp_path, profiles_dir=pdir)
    assert problem in bad.profile_problem
    assert any(problem in p for p in bad.problems())
    assert ok.profile_problem is None and ok.problems() == []
    with pytest.raises(CampaignRefused) as e:
        get_campaign(tmp_path, "ron-launch", pdir)
    assert str(e.value) == CAMPAIGN_PROFILE_BAD
    with pytest.raises(CampaignRefused) as e:
        check_capture(bad, "ron")
    assert str(e.value) == CAMPAIGN_PROFILE_BAD
    assert check_capture(get_campaign(tmp_path, "other", pdir), "ron") == "ron"
    with pytest.raises(CampaignRefused):
        write_job_campaign(tmp_path / "p", bad)
    assert not (tmp_path / "p" / "campaign.json").exists()


# ---------------------------------------------------- profile loader
def test_fixture_loads_and_normalizes():
    p = load_profile("sample", FIX)
    assert p.name == "sample" and p.version == 1
    assert [a.id for a in p.accounts] == ["main_ig", "main_tt", "main_yt",
                                          "story", "memes"]
    assert p.account("main_yt").rpm == 0.0
    assert p.required_overlay.within_sec == 2.5
    assert p.hashtags.niche[1] == "#brandclips"
    assert p.caption_preset["accent_color"] == "#FFD400"
    assert p.casino_terms == {"names": ["somecasino"], "url_pattern": True,
                              "promo_code_pattern": False}
    assert p.gate == {"max_strikes": 2}
    assert p.milestones == ({"views": 1000000, "label": "1M"},
                            {"views": 5000000})
    assert parse_profile(p.to_json(), "x.yaml") == p


def test_caption_preset_label_is_a_display_name(tmp_path):
    d = copy.deepcopy(SAMPLE)
    d["caption_preset"]["label"] = "Sample Headline"
    d["caption_preset"]["headline_template"] = "{figure}!"
    p = load_profile("sample", _write_profile(tmp_path, d))
    assert p.caption_preset["label"] == "Sample Headline"
    assert p.caption_preset["headline_template"] == "{figure}!"


def test_minimal_profile(tmp_path):
    d = {k: SAMPLE[k] for k in ("name", "version", "accounts", "hashtags")}
    p = load_profile("sample", _write_profile(tmp_path, d))
    assert p.routing == () and p.required_overlay is None
    assert p.highlight is None and p.milestones == ()


def test_bom_accepted(tmp_path):
    raw = (FIX / "sample.yaml").read_text(encoding="utf-8")
    assert load_profile("sample", _write_profile(tmp_path, None, raw=raw,
                                                 bom=True)).name == "sample"


def test_reads_utf8_sig(tmp_path, monkeypatch):
    seen = []
    real = Path.read_text

    def spy(self, *a, **k):
        seen.append(k.get("encoding"))
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "read_text", spy)
    load_profile_file(FIX / "sample.yaml")
    assert seen == ["utf-8-sig"]


def test_uses_safe_load_only():
    src = (REPO / "clipforge" / "campaigns" / "profile.py").read_text(
        encoding="utf-8")
    assert "yaml.safe_load(" in src
    assert not re.search(r"yaml\.(load|unsafe_load|full_load|load_all)\(",
                         src)
    # yaml.SafeLoader is used only by the anchor pre-scan (yaml.parse)
    assert not re.search(r"yaml\.(Full|Unsafe)?Loader\b", src)
    assert re.findall(r"Loader\s*=\s*([\w.]+)", src) == ["yaml.SafeLoader"]
    assert "yaml.parse(" in src


@pytest.mark.parametrize("raw", [
    "base: &b {text: x}\nother: *b\n",
    "name: &n sample\n",
    "a: &a [1]\nb: [*a, *a, *a]\n",
])
def test_yaml_anchors_and_aliases_rejected(tmp_path, raw):
    with pytest.raises(ProfileError) as e:
        load_profile("sample", _write_profile(tmp_path, None, raw=raw))
    assert str(e.value).startswith("sample.yaml: uses a YAML anchor or alias")


def test_alias_bomb_rejected_before_expansion(tmp_path, monkeypatch):
    lines = ["a0: &a0 [x, x, x, x, x, x, x, x, x, x]"]
    for i in range(1, 9):
        lines.append(f"a{i}: &a{i} [" + ", ".join([f"*a{i-1}"] * 10) + "]")
    calls = []
    monkeypatch.setattr(profile_mod.yaml, "safe_load",
                        lambda *a, **k: calls.append(1))
    with pytest.raises(ProfileError, match="anchor or alias"):
        load_profile("sample", _write_profile(tmp_path, None,
                                              raw="\n".join(lines) + "\n"))
    assert calls == []


def test_deep_nesting_is_a_profile_error():
    deep = node = {}
    for _ in range(5000):
        node["x"] = {}
        node = node["x"]
    with pytest.raises(ProfileError, match="nested too deeply"):
        parse_profile(dict(SAMPLE, highlight=deep), "sample.yaml")


def test_python_tag_not_executed(tmp_path):
    raw = "name: !!python/object/apply:os.system ['echo hi']\n"
    with pytest.raises(ProfileError) as e:
        load_profile("sample", _write_profile(tmp_path, None, raw=raw))
    assert str(e.value).startswith("sample.yaml: ")


def test_name_must_match_file(tmp_path):
    with pytest.raises(ProfileError, match=r"other\.yaml: field 'name'"):
        load_profile("other", _write_profile(tmp_path, SAMPLE, name="other"))


@pytest.mark.parametrize("name", ["missing", "../x", "", None, 5, "A" * 200])
def test_unknown_profile_name(name):
    with pytest.raises(ProfileError) as e:
        load_profile(name, FIX)
    assert "/" not in str(e.value).replace("campaigns/", "")


def _set(d, path, value):
    cur = d
    for k in path[:-1]:
        cur = cur[k]
    if value is _DEL:
        del cur[path[-1]]
    else:
        cur[path[-1]] = value


_DEL = object()
NAN, INF = float("nan"), float("inf")

# (path into the profile, bad value, field named in the error)
BAD = [
    (("version",), True, "version"),
    (("version",), 1.5, "version"),
    (("version",), 0, "version"),
    (("version",), 2, "version"),
    (("version",), "1", "version"),
    (("version",), _DEL, "version"),
    (("name",), True, "name"),
    (("accounts",), [], "accounts"),
    (("accounts",), "x", "accounts"),
    (("accounts", 0), "x", "accounts[0]"),
    (("accounts", 0, "id"), "Bad Id", "accounts[0].id"),
    (("accounts", 1, "id"), "main_ig", "accounts[1].id"),
    (("accounts", 0, "platform"), "myspace", "accounts[0].platform"),
    (("accounts", 0, "handle"), True, "accounts[0].handle"),
    (("accounts", 0, "handle"), 12345, "accounts[0].handle"),
    (("accounts", 0, "kind"), "promo", "accounts[0].kind"),
    (("accounts", 0, "rpm"), NAN, "accounts[0].rpm"),
    (("accounts", 0, "rpm"), INF, "accounts[0].rpm"),
    (("accounts", 0, "rpm"), True, "accounts[0].rpm"),
    (("accounts", 0, "rpm"), -0.1, "accounts[0].rpm"),
    (("accounts", 0, "rpm"), "0.15", "accounts[0].rpm"),
    (("accounts", 0, "rpm"), _DEL, "accounts[0].rpm"),
    (("accounts", 0, "extra"), 1, "accounts[0].extra"),
    (("required_overlay", "text"), False, "required_overlay.text"),
    (("required_overlay", "within_sec"), 0, "required_overlay.within_sec"),
    (("required_overlay", "within_sec"), 10.5, "required_overlay.within_sec"),
    (("required_overlay", "within_sec"), NAN, "required_overlay.within_sec"),
    (("required_overlay", "within_sec"), True, "required_overlay.within_sec"),
    (("required_overlay", "spoken_aliases"), "brand",
     "required_overlay.spoken_aliases"),
    (("required_overlay", "spoken_aliases"), [None],
     "required_overlay.spoken_aliases[0]"),
    (("required_overlay", "color"), "red", "required_overlay.color"),
    (("caption_blocklist",), "free money", "caption_blocklist"),
    (("caption_blocklist",), [True], "caption_blocklist[0]"),
    (("hashtags", "niche"), ["#ok", "not a tag"], "hashtags.niche[1]"),
    (("hashtags", "broad"), [1], "hashtags.broad[0]"),
    (("hashtags", "min_total"), 7, "hashtags.min_total"),
    (("hashtags", "max_total"), 13, "hashtags.max_total"),
    (("hashtags", "min_total"), 8.0, "hashtags.min_total"),
    (("hashtags", "min_total"), True, "hashtags.min_total"),
    (("hashtags", "min_total"), 11, "hashtags.max_total"),
    (("hashtags", "broad"), ["#fyp"], "hashtags'"),
    (("hashtags", "extra"), [], "hashtags.extra"),
    (("routing",), {"if_flag": "casino_footage"}, "routing"),
    (("routing", 0, "if_flag"), "explicit", "routing[0].if_flag"),
    (("routing", 0, "exclude_platforms"), ["myspace"],
     "routing[0].exclude_platforms"),
    (("routing", 0, "exclude_platforms"), [], "routing[0].exclude_platforms"),
    (("routing", 1, "only_accounts"), ["nobody"], "routing[1].only_accounts"),
    (("routing", 2, "only_kinds"), ["promo"], "routing[2].only_kinds"),
    (("routing", 0, "boost"), ["x"], "routing[0].boost"),
    (("routing", 0, "exclude_platforms"), _DEL, "routing[0]'"),
    (("highlight", "examples", 0, "kind"), "Bad Kind",
     "highlight.examples[0].kind"),
    (("highlight", "examples", 0, "text"), 5, "highlight.examples[0].text"),
    (("highlight", "examples", 0, "why"), "x", "highlight.examples[0].why"),
    (("highlight", "cue_terms"), [False], "highlight.cue_terms[0]"),
    (("highlight", "prefer_sec"), [45, 25], "highlight.prefer_sec"),
    (("highlight", "prefer_sec"), [25], "highlight.prefer_sec"),
    (("highlight", "prefer_sec"), [25, NAN], "highlight.prefer_sec[1]"),
    (("highlight", "max_sec"), 30, "highlight.max_sec"),
    (("highlight", "max_sec"), True, "highlight.max_sec"),
    (("caption_preset", "base"), "karaoke", "caption_preset.base"),
    (("caption_preset", "label"), True, "caption_preset.label"),
    (("caption_preset", "label"), 12, "caption_preset.label"),
    (("caption_preset", "label"), " ", "caption_preset.label"),
    (("caption_preset", "headline_template"), "{brand} {figure} {views}",
     "caption_preset.headline_template"),
    (("caption_preset", "headline_template"), "{money} {figure}",
     "caption_preset.headline_template"),
    (("caption_preset", "headline_template"), "{hook} {figure}",
     "caption_preset.headline_template"),
    (("caption_preset", "headline_template"), "{brand}",
     "caption_preset.headline_template"),
    (("caption_preset", "headline_template"), "no fields",
     "caption_preset.headline_template"),
    (("caption_preset", "headline_template"), "{figure.__class__}",
     "caption_preset.headline_template"),
    (("caption_preset", "headline_template"), "{0}",
     "caption_preset.headline_template"),
    (("caption_preset", "headline_template"), "{}",
     "caption_preset.headline_template"),
    (("caption_preset", "headline_template"), "{figure:>10}",
     "caption_preset.headline_template"),
    (("caption_preset", "headline_template"), "{figure!r}",
     "caption_preset.headline_template"),
    (("caption_preset", "headline_template"), "{brand} {figure",
     "caption_preset.headline_template"),
    (("caption_preset", "headline_template"), True,
     "caption_preset.headline_template"),
    (("caption_preset", "label"), _DEL, "caption_preset.label"),
    (("caption_preset", "accent_color"), "yellow",
     "caption_preset.accent_color"),
    (("caption_preset", "font"), "Arial", "caption_preset.font"),
    (("casino_terms", "names"), [3], "casino_terms.names[0]"),
    (("casino_terms", "url_pattern"), "yes", "casino_terms.url_pattern"),
    (("casino_terms", "url_pattern"), 1, "casino_terms.url_pattern"),
    (("gate", "max_strikes"), 0, "gate.max_strikes"),
    (("gate", "required"), ["nope"], "gate.required"),
    (("gate", "mode"), "x", "gate.mode"),
    (("milestones",), {"views": 1}, "milestones"),
    (("milestones", 0, "views"), 0, "milestones[0].views"),
    (("milestones", 0, "views"), 1.5, "milestones[0].views"),
    (("milestones", 1, "views"), 10, "milestones[1].views"),
    (("milestones", 0, "payout"), 5, "milestones[0].payout"),
    (("surprise",), 1, "surprise"),
    # secret-like keys, anywhere
    (("api_key",), "abc", "api_key"),
    (("accounts", 0, "token"), "abc", "accounts[0].token"),
    (("accounts", 0, "password"), "abc", "accounts[0].password"),
    (("highlight", "session_cookie"), "abc", "highlight.session_cookie"),
    (("caption_preset", "Client-Secret"), "abc",
     "caption_preset.Client-Secret"),
]


@pytest.mark.parametrize("path,value,fld", BAD,
                         ids=[".".join(map(str, b[0])) + f"={b[1]!r}"[:30]
                              for b in BAD])
def test_bad_field_names_file_and_field(tmp_path, path, value, fld):
    d = copy.deepcopy(SAMPLE)
    _set(d, path, value)
    with pytest.raises(ProfileError) as e:
        load_profile("sample", _write_profile(tmp_path, d))
    msg = str(e.value)
    assert msg.startswith("sample.yaml: field '"), msg
    assert f"'{fld}" in msg, msg
    assert str(tmp_path) not in msg
    if path[-1] in ("api_key", "token", "password"):
        assert "abc" not in msg


@pytest.mark.parametrize("raw,fld", [
    ("version: .nan\n", "version"),
    ("version: .inf\n", "version"),
    ("version: yes\n", "version"),
])
def test_yaml_specials_rejected(tmp_path, raw, fld):
    text = yaml.safe_dump({k: v for k, v in SAMPLE.items() if k != "version"})
    with pytest.raises(ProfileError, match=f"sample.yaml: field '{fld}'"):
        load_profile("sample", _write_profile(tmp_path, None, raw=text + raw))


@pytest.mark.parametrize("snippet,fld", [
    ('text: no\n', "required_overlay.text"),        # YAML reads `no` as false
    ('text: 2026-12-01\n', "required_overlay.text"),  # ... and a date
    ('text: 0.10\n', "required_overlay.text"),       # ... and a float
])
def test_yaml_implicit_typing_is_a_fixed_sentence(tmp_path, snippet, fld):
    d = copy.deepcopy(SAMPLE)
    del d["required_overlay"]
    text = (yaml.safe_dump(d, sort_keys=False) +
            "required_overlay:\n  within_sec: 3\n  " + snippet)
    with pytest.raises(ProfileError) as e:
        load_profile("sample", _write_profile(tmp_path, None, raw=text))
    assert str(e.value) == (
        f"sample.yaml: field '{fld}' must be non-empty text (quote it if "
        "YAML read it as a number, date or true/false)")


@pytest.mark.parametrize("raw", [
    "", "[]", "just text", "- 1\n- 2\n", "a: [unclosed\n", ": :\n",
    "\x00\x01", "{" * 2000, "name: sample\n", "null\n",
])
def test_junk_files(tmp_path, raw):
    with pytest.raises(ProfileError) as e:
        load_profile("sample", _write_profile(tmp_path, None, raw=raw))
    assert str(e.value).startswith("sample.yaml: ")
    assert str(tmp_path) not in str(e.value)


_JUNK = [None, True, False, 0, -1, 1.5, NAN, INF, "", " ", "x", [], {}, [1],
         {"a": 1}, [None], "#", 10 ** 30]


def _mutate(rng, node, depth=0):
    if isinstance(node, dict) and node and depth < 4:
        k = rng.choice(list(node))
        if rng.random() < 0.3:
            node[k] = rng.choice(_JUNK)
        else:
            _mutate(rng, node[k], depth + 1)
    elif isinstance(node, list) and node and depth < 4:
        i = rng.randrange(len(node))
        if rng.random() < 0.3:
            node[i] = rng.choice(_JUNK)
        else:
            _mutate(rng, node[i], depth + 1)


def test_fuzz_never_raises_anything_but_profile_error():
    rng = random.Random(66)
    for _ in range(1500):
        d = copy.deepcopy(SAMPLE)
        for _ in range(rng.randint(1, 3)):
            _mutate(rng, d)
        try:
            p = parse_profile(d, "sample.yaml")
        except ProfileError as e:
            assert str(e).startswith("sample.yaml: ")
        else:
            assert parse_profile(p.to_json(), "sample.yaml") == p


# ---------------------------------------------------- the TOGI profile
def test_togi_profile_values():
    p = load_profile("togi")
    acc = {a.id: a for a in p.accounts}
    assert set(acc) == {"instagram", "tiktok", "shorts", "ai_storytime_ig",
                        "text_meme"}
    assert {k: a.rpm for k, a in acc.items()} == {
        "instagram": 0.15, "tiktok": 0.12, "shorts": 0.108,
        "ai_storytime_ig": 0.15, "text_meme": 0.05}
    assert acc["instagram"].platform == "reels"
    assert acc["tiktok"].platform == "tiktok"
    assert acc["shorts"].platform == "shorts"
    assert acc["ai_storytime_ig"].kind == "ai_storytime"
    assert acc["text_meme"].kind == "text_meme"
    assert p.required_overlay.text == "TOGI"
    assert p.required_overlay.within_sec == 3
    assert any(r.if_flag == "casino_footage"
               and ("exclude_platforms", ("tiktok",)) in r.actions
               for r in p.routing)
    assert 8 <= p.hashtags.min_total <= p.hashtags.max_total <= 12
    assert p.hashtags.min_total <= len(p.hashtags.pick()) <= 12
    assert p.caption_preset["label"] == "togi_headline"
    assert p.caption_preset["base"] == "headline_bar"
    assert p.caption_preset["headline_template"] == "{brand} | {figure}"
    assert p.version == 1
    assert p.caption_blocklist


def test_togi_profile_has_no_secret_values():
    text = (REPO / "campaigns" / "togi.yaml").read_text(encoding="utf-8")
    assert not re.search(r"(?i)(token|secret|password|cookie|api_key)\s*:",
                         text)


# ---------------------------------------------------- job snapshot
def _campaign(tmp_path, **extra):
    (c,) = load_campaigns(_ws(tmp_path, dict(GOOD, **extra)),
                          profiles_dir=FIX)
    return c


def test_snapshot_has_validated_profile(tmp_path):
    c = _campaign(tmp_path, profile="sample")
    job = tmp_path / "job"
    job.mkdir()
    write_job_campaign(job, c)
    data = json.loads((job / "campaign.json").read_text(encoding="utf-8"))
    assert data["profile"] == load_profile("sample", FIX).to_json()
    assert read_job_profile(job) == load_profile("sample", FIX)
    back = read_job_campaign(job)
    assert back == c and back.profile_data == c.profile_data


def test_snapshot_twice_gives_identical_bytes(tmp_path):
    c = _campaign(tmp_path, profile="sample")
    write_job_campaign(tmp_path, c)
    first = (tmp_path / "campaign.json").read_bytes()
    write_job_campaign(tmp_path, c)
    assert (tmp_path / "campaign.json").read_bytes() == first
    assert b"\r\n" not in first


def test_profile_edit_after_resolution_keeps_segment_snapshots(tmp_path,
                                                               monkeypatch):
    # a recording resolves the campaign once, then writes one job per
    # segment; editing or breaking the profile mid-recording must neither
    # crash later segments nor give them a different snapshot
    pdir = shutil.copytree(FIX, tmp_path / "p")
    (c,) = load_campaigns(_ws(tmp_path, dict(GOOD, profile="sample")),
                          profiles_dir=pdir)
    jobs = [tmp_path / f"s{i:03d}" for i in range(3)]
    for j in jobs:
        j.mkdir()
    write_job_campaign(jobs[0], c)
    d = copy.deepcopy(SAMPLE)
    d["accounts"][0]["rpm"] = 9.0
    _write_profile(pdir, d)
    write_job_campaign(jobs[1], c)
    (pdir / "sample.yaml").write_text("version: [broken\n", encoding="utf-8")

    def boom(*a, **k):
        raise AssertionError("write_job_campaign read the profile file")
    monkeypatch.setattr(profile_mod, "load_profile", boom)
    monkeypatch.setattr(profile_mod, "load_profile_file", boom)
    write_job_campaign(jobs[2], c)
    snaps = [(j / "campaign.json").read_bytes() for j in jobs]
    assert snaps[0] == snaps[1] == snaps[2]
    assert read_job_profile(jobs[2]).account("main_ig").rpm == 0.2
    (pdir / "sample.yaml").unlink()
    assert read_job_campaign(jobs[2]).profile == "sample"


def test_snapshot_leaves_out_sources(tmp_path):
    c = _campaign(tmp_path, sources=[{"kind": "dropbox", "url": DROPBOX}])
    job = tmp_path / "job"
    job.mkdir()
    write_job_campaign(job, c)
    text = (job / "campaign.json").read_text(encoding="utf-8")
    assert "dropbox" not in text and "sources" not in text
    assert read_job_campaign(job).sources == ()


def test_snapshot_without_profile_is_unchanged(tmp_path):
    c = _campaign(tmp_path)
    write_job_campaign(tmp_path, c)
    data = json.loads((tmp_path / "campaign.json").read_text(encoding="utf-8"))
    assert data == {"id": "ron-launch", "campaign": GOOD_JSON_BEFORE}
    assert read_job_profile(tmp_path) is None


def test_old_campaign_json_reads_as_before(tmp_path):
    # campaign.json as written by f0df3af (before F66)
    (tmp_path / "campaign.json").write_text(json.dumps(
        {"id": "ron-launch", "campaign": GOOD_JSON_BEFORE}, indent=2) + "\n",
        encoding="utf-8")
    c = read_job_campaign(tmp_path)
    assert c.to_json() == GOOD_JSON_BEFORE
    assert read_job_profile(tmp_path) is None


@pytest.mark.parametrize("raw", [
    None, "", "not json", "[]", "{}", '{"profile": null}',
    '{"profile": 5}', '{"profile": {"name": "x"}}', '{"profile": []}',
    "[" * 5000, '{"profile": {"version": 1e999}}',
])
def test_read_job_profile_never_raises(tmp_path, raw):
    if raw is not None:
        (tmp_path / "campaign.json").write_text(raw, encoding="utf-8")
    assert read_job_profile(tmp_path) is None


def test_write_job_campaign_refuses_unloaded_profile(tmp_path):
    from dataclasses import replace
    c = replace(_campaign(tmp_path, profile="sample"), profile_data=None)
    with pytest.raises(CampaignRefused) as e:
        write_job_campaign(tmp_path, c)
    assert str(e.value) == CAMPAIGN_PROFILE_BAD
    assert not (tmp_path / "campaign.json").exists()


def test_profile_error_is_a_campaign_error():
    assert issubclass(ProfileError, CampaignError)
    assert profile_mod.PROFILES_DIR == REPO / "campaigns"


# ---------------------------------------------------- no TOGI in code
def test_no_campaign_name_in_code():
    hits = [str(p.relative_to(REPO))
            for p in (REPO / "clipforge").rglob("*.py")
            if "togi" in p.read_text(encoding="utf-8").lower()]
    assert hits == []
