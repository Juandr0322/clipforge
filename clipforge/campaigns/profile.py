"""
Campaign profiles (F66).

A campaigns.json entry may name a profile: "profile": "<name>" loads
campaigns/<name>.yaml from the repo. The profile never grants permission
(campaigns.json stays the only allowlist); it says how a campaign's clips are
made and routed: the posting accounts and their rpm, an on-screen brand the
brief requires, words captions must not use, hashtag sets, routing rules,
highlight hints, a caption preset and gate settings.

Profiles are YAML so Diego can comment them. They are read with
yaml.safe_load only and go through a strict validator: YAML's implicit typing
(`no` -> false, unquoted dates, `0.10` as a float) is rejected with a fixed
sentence wherever the field wants another type. Every error names the file
and the field, never a path or a value.

Every campaign-specific value lives in the YAML file; this module only knows
the generic vocabulary (account kinds, routing flags, caption preset bases).
"""
from __future__ import annotations

import json
import math
import re
import string
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from clipforge.campaigns import (
    POST_PLATFORMS, RECORD_NAME, CampaignError, is_safe_id,
)

PROFILES_DIR = Path(__file__).resolve().parents[2] / "campaigns"
SUFFIX = ".yaml"
MAX_FILE_BYTES = 256 * 1024

ACCOUNT_KINDS = ("main", "ai_storytime", "text_meme")
FLAGS = ("casino_footage", "text_meme", "ai_storytime")
CAPTION_BASES = ("headline_bar",)
# {name} fields a caption preset's headline_template may use (F69 renders
# it); {figure} is required
HEADLINE_FIELDS = ("brand", "figure")
HEADLINE_REQUIRED = "figure"
SUPPORTED_VERSIONS = (1,)
RULE_ACTIONS = ("exclude_platforms", "exclude_accounts", "only_platforms",
                "only_accounts", "only_kinds")
HASHTAG_MIN, HASHTAG_MAX = 8, 12
SECRET_WORDS = ("token", "secret", "password", "cookie", "api_key", "apikey")

_TOP = ("name", "version", "accounts", "required_overlay", "caption_blocklist",
        "hashtags", "routing", "highlight", "caption_preset", "casino_terms",
        "gate", "milestones")
_REQUIRED = ("name", "version", "accounts", "hashtags")
_TAG_RE = re.compile(r"#?[A-Za-z0-9_]{1,50}")
_COLOR_RE = re.compile(r"#[0-9A-Fa-f]{6}")


class ProfileError(CampaignError):
    """A profile file is missing, unreadable or has a bad field."""


# ------------------------------------------------------------ data classes
@dataclass(frozen=True)
class Account:
    id: str
    platform: str
    handle: str
    kind: str
    rpm: float


@dataclass(frozen=True)
class Overlay:
    text: str
    within_sec: float
    spoken_aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Hashtags:
    niche: tuple[str, ...]
    broad: tuple[str, ...]
    min_total: int
    max_total: int

    def pick(self) -> list[str]:
        """Niche tags first, then broad, unique (case-insensitive), capped
        at max_total. The validator guarantees at least min_total."""
        out, seen = [], set()
        for tag in self.niche + self.broad:
            if tag.lower() not in seen:
                seen.add(tag.lower())
                out.append(tag)
        return out[:self.max_total]


@dataclass(frozen=True)
class Rule:
    if_flag: str
    actions: tuple[tuple[str, tuple[str, ...]], ...]   # (action, values)

    def to_json(self) -> dict:
        d: dict = {"if_flag": self.if_flag}
        for k, v in self.actions:
            d[k] = list(v)
        return d


@dataclass(frozen=True)
class Profile:
    name: str
    version: int
    accounts: tuple[Account, ...]
    hashtags: Hashtags
    required_overlay: Overlay | None = None
    caption_blocklist: tuple[str, ...] = ()
    routing: tuple[Rule, ...] = ()
    highlight: dict | None = None
    caption_preset: dict | None = None
    casino_terms: dict | None = None
    gate: dict | None = None
    milestones: tuple[dict, ...] = field(default=())

    def account(self, account_id: str) -> Account | None:
        return next((a for a in self.accounts if a.id == account_id), None)

    def to_json(self) -> dict:
        """Plain dict that parse_profile reads back to an equal Profile."""
        d: dict = {
            "name": self.name, "version": self.version,
            "accounts": [{"id": a.id, "platform": a.platform,
                          "handle": a.handle, "kind": a.kind, "rpm": a.rpm}
                         for a in self.accounts],
            "hashtags": {"niche": list(self.hashtags.niche),
                         "broad": list(self.hashtags.broad),
                         "min_total": self.hashtags.min_total,
                         "max_total": self.hashtags.max_total},
            "caption_blocklist": list(self.caption_blocklist),
            "routing": [r.to_json() for r in self.routing],
            "milestones": [dict(m) for m in self.milestones],
        }
        if self.required_overlay is not None:
            o = self.required_overlay
            d["required_overlay"] = {"text": o.text,
                                     "within_sec": o.within_sec,
                                     "spoken_aliases": list(o.spoken_aliases)}
        for k in ("highlight", "caption_preset", "casino_terms", "gate"):
            v = getattr(self, k)
            if v is not None:
                d[k] = json.loads(json.dumps(v))
        return d


# ------------------------------------------------------------ validation
class _V:
    """Validator bound to one source label (the file name), so every error
    names file + field."""

    def __init__(self, source: str):
        self.source = source

    def fail(self, fld: str, msg: str):
        raise ProfileError(f"{self.source}: field '{fld}' {msg}")

    def obj(self, fld, v, allowed, required=()):
        if not isinstance(v, dict):
            self.fail(fld, "must be a mapping")
        for k in v:
            if k not in allowed:
                self.fail(f"{fld}.{k}" if fld else str(k),
                          "is not a known setting")
        for k in required:
            if k not in v:
                self.fail(f"{fld}.{k}" if fld else k, "is missing")
        return v

    def num(self, fld, v, lo=None, hi=None, lo_open=False, whole=False):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            self.fail(fld, "must be a number")
        if not math.isfinite(v):
            self.fail(fld, "must be a finite number")
        if whole and not isinstance(v, int):
            self.fail(fld, "must be a whole number")
        if lo is not None and (v <= lo if lo_open else v < lo):
            self.fail(fld, f"must be {'more than' if lo_open else 'at least'} "
                      f"{lo:g}")
        if hi is not None and v > hi:
            self.fail(fld, f"must be at most {hi:g}")
        return v if whole else float(v)

    def text(self, fld, v, max_len=200):
        if not isinstance(v, str) or not v.strip():
            self.fail(fld, "must be non-empty text (quote it if YAML read it "
                      "as a number, date or true/false)")
        v = " ".join(v.split())
        if len(v) > max_len:
            self.fail(fld, f"must be at most {max_len} characters")
        return v

    def ident(self, fld, v):
        if not is_safe_id(v):
            self.fail(fld, "must be lowercase letters, digits, '-' or '_'")
        return v

    def flag(self, fld, v):
        if not isinstance(v, bool):
            self.fail(fld, "must be true or false")
        return v

    def text_list(self, fld, v, max_len=200, allow_empty=True, check=None):
        if not isinstance(v, list) or (not v and not allow_empty):
            self.fail(fld, "must be a list" if allow_empty
                      else "must be a non-empty list")
        out = []
        for i, item in enumerate(v):
            item = check(f"{fld}[{i}]", item) if check else \
                self.text(f"{fld}[{i}]", item, max_len)
            if item not in out:
                out.append(item)
        return tuple(out)


def _secret_keys(v, where=""):
    """Dotted names of keys that look like credentials, anywhere in v."""
    out = []
    if isinstance(v, dict):
        for k, item in v.items():
            name = f"{where}.{k}" if where else str(k)
            if any(w in str(k).lower().replace("-", "_") for w in SECRET_WORDS):
                out.append(name)
            out += _secret_keys(item, name)
    elif isinstance(v, list):
        for i, item in enumerate(v):
            out += _secret_keys(item, f"{where}[{i}]")
    return out


def _accounts(v: _V, raw) -> tuple[Account, ...]:
    if not isinstance(raw, list) or not raw:
        v.fail("accounts", "must be a non-empty list")
    out, ids = [], set()
    for i, a in enumerate(raw):
        f = f"accounts[{i}]"
        v.obj(f, a, ("id", "platform", "handle", "kind", "rpm"),
              ("id", "platform", "handle", "kind", "rpm"))
        aid = v.ident(f"{f}.id", a["id"])
        if aid in ids:
            v.fail(f"{f}.id", "is used twice")
        ids.add(aid)
        if a["platform"] not in POST_PLATFORMS:
            v.fail(f"{f}.platform", f"must be one of: {', '.join(POST_PLATFORMS)}")
        if a["kind"] not in ACCOUNT_KINDS:
            v.fail(f"{f}.kind", f"must be one of: {', '.join(ACCOUNT_KINDS)}")
        out.append(Account(id=aid, platform=a["platform"],
                           handle=v.text(f"{f}.handle", a["handle"], 64),
                           kind=a["kind"],
                           rpm=v.num(f"{f}.rpm", a["rpm"], lo=0)))
    return tuple(out)


def _overlay(v: _V, raw) -> Overlay:
    f = "required_overlay"
    v.obj(f, raw, ("text", "within_sec", "spoken_aliases"),
          ("text", "within_sec"))
    return Overlay(
        text=v.text(f"{f}.text", raw["text"], 40),
        within_sec=v.num(f"{f}.within_sec", raw["within_sec"], lo=0, hi=10,
                         lo_open=True),
        spoken_aliases=v.text_list(f"{f}.spoken_aliases",
                                   raw.get("spoken_aliases", []), 40))


def _tag(v: _V):
    def check(fld, t):
        if not isinstance(t, str) or _TAG_RE.fullmatch(t.strip()) is None:
            v.fail(fld, "must be a hashtag of letters, digits or '_'")
        return "#" + t.strip().lstrip("#")
    return check


def _hashtags(v: _V, raw) -> Hashtags:
    f = "hashtags"
    v.obj(f, raw, ("niche", "broad", "min_total", "max_total"),
          ("niche", "broad", "min_total", "max_total"))
    niche = v.text_list(f"{f}.niche", raw["niche"], check=_tag(v))
    broad = v.text_list(f"{f}.broad", raw["broad"], check=_tag(v))
    lo = v.num(f"{f}.min_total", raw["min_total"], HASHTAG_MIN, HASHTAG_MAX,
               whole=True)
    hi = v.num(f"{f}.max_total", raw["max_total"], HASHTAG_MIN, HASHTAG_MAX,
               whole=True)
    if hi < lo:
        v.fail(f"{f}.max_total", "must be at least min_total")
    h = Hashtags(niche=niche, broad=broad, min_total=lo, max_total=hi)
    if len(h.pick()) < lo:
        v.fail(f, f"must list at least min_total ({lo}) different tags")
    return h


def _routing(v: _V, raw, accounts) -> tuple[Rule, ...]:
    if not isinstance(raw, list):
        v.fail("routing", "must be a list")
    ids = {a.id for a in accounts}
    out = []
    for i, r in enumerate(raw):
        f = f"routing[{i}]"
        v.obj(f, r, ("if_flag",) + RULE_ACTIONS, ("if_flag",))
        if r["if_flag"] not in FLAGS:
            v.fail(f"{f}.if_flag", f"must be one of: {', '.join(FLAGS)}")
        actions = []
        for key in RULE_ACTIONS:
            if key not in r:
                continue
            known = (POST_PLATFORMS if key.endswith("platforms") else
                     ACCOUNT_KINDS if key == "only_kinds" else ids)
            vals = r[key]
            if not isinstance(vals, list) or not vals or \
                    any(not isinstance(x, str) or x not in known
                        for x in vals):
                what = ("platforms" if key.endswith("platforms") else
                        "account kinds" if key == "only_kinds" else
                        "account ids from accounts")
                v.fail(f"{f}.{key}", f"must be a non-empty list of {what}")
            actions.append((key, tuple(dict.fromkeys(vals))))
        if not actions:
            v.fail(f, f"needs one of: {', '.join(RULE_ACTIONS)}")
        out.append(Rule(if_flag=r["if_flag"], actions=tuple(actions)))
    return tuple(out)


def _highlight(v: _V, raw) -> dict:
    f = "highlight"
    v.obj(f, raw, ("examples", "cue_terms", "prefer_sec", "max_sec"))
    out: dict = {}
    if "examples" in raw:
        ex = raw["examples"]
        if not isinstance(ex, list):
            v.fail(f"{f}.examples", "must be a list")
        out["examples"] = []
        for i, e in enumerate(ex):
            fe = f"{f}.examples[{i}]"
            v.obj(fe, e, ("kind", "text"), ("kind", "text"))
            out["examples"].append({"kind": v.ident(f"{fe}.kind", e["kind"]),
                                    "text": v.text(f"{fe}.text", e["text"],
                                                   500)})
    if "cue_terms" in raw:
        out["cue_terms"] = list(v.text_list(f"{f}.cue_terms",
                                            raw["cue_terms"], 60))
    if "prefer_sec" in raw:
        p = raw["prefer_sec"]
        if not isinstance(p, list) or len(p) != 2:
            v.fail(f"{f}.prefer_sec", "must be a list [low, high]")
        lo = v.num(f"{f}.prefer_sec[0]", p[0], lo=0, lo_open=True)
        hi = v.num(f"{f}.prefer_sec[1]", p[1], lo=0, lo_open=True)
        if hi <= lo:
            v.fail(f"{f}.prefer_sec", "high must be more than low")
        out["prefer_sec"] = [lo, hi]
    if "max_sec" in raw:
        m = v.num(f"{f}.max_sec", raw["max_sec"], lo=0, hi=180, lo_open=True)
        if "prefer_sec" in out and m < out["prefer_sec"][1]:
            v.fail(f"{f}.max_sec", "must be at least prefer_sec high")
        out["max_sec"] = m
    return out


def _caption_preset(v: _V, raw) -> dict:
    f = "caption_preset"
    v.obj(f, raw, ("base", "label", "brand_text", "accent_color",
                   "headline_template"), ("base", "label"))
    if raw["base"] not in CAPTION_BASES:
        v.fail(f"{f}.base", f"must be one of: {', '.join(CAPTION_BASES)}")
    # label is a display name (shown in reports), not an identifier
    out = {"base": raw["base"], "label": v.text(f"{f}.label", raw["label"],
                                                 60)}
    if "brand_text" in raw:
        out["brand_text"] = v.text(f"{f}.brand_text", raw["brand_text"], 40)
    if "accent_color" in raw:
        c = raw["accent_color"]
        if not isinstance(c, str) or _COLOR_RE.fullmatch(c) is None:
            v.fail(f"{f}.accent_color", "must be a colour like '#FFD400' "
                   "(quoted, or YAML reads it as a comment)")
        out["accent_color"] = c.upper()
    if "headline_template" in raw:
        t = v.text(f"{f}.headline_template", raw["headline_template"], 120)
        try:
            parts = list(string.Formatter().parse(t))
        except ValueError:
            parts = None
        if parts is None or any(
                fld is not None and (fld not in HEADLINE_FIELDS or spec
                                     or conv)
                for _lit, fld, spec, conv in parts):
            v.fail(f"{f}.headline_template", "may only use the fields "
                   + ", ".join("{" + x + "}" for x in HEADLINE_FIELDS))
        if HEADLINE_REQUIRED not in {fld for _l, fld, _s, _c in parts}:
            v.fail(f"{f}.headline_template",
                   "must contain {" + HEADLINE_REQUIRED + "}")
        out["headline_template"] = t
    return out


def _casino_terms(v: _V, raw) -> dict:
    f = "casino_terms"
    v.obj(f, raw, ("names", "url_pattern", "promo_code_pattern"))
    out: dict = {"names": list(v.text_list(f"{f}.names",
                                           raw.get("names", []), 60))}
    for k in ("url_pattern", "promo_code_pattern"):
        out[k] = v.flag(f"{f}.{k}", raw[k]) if k in raw else False
    return out


def _gate(v: _V, raw) -> dict:
    from clipforge.recipes import RecipeError, _gate as recipe_gate
    try:
        return recipe_gate(Path(v.source), raw)
    except RecipeError as exc:
        raise ProfileError(str(exc)) from None


def _milestones(v: _V, raw) -> tuple[dict, ...]:
    if not isinstance(raw, list):
        v.fail("milestones", "must be a list")
    out, last = [], 0
    for i, m in enumerate(raw):
        f = f"milestones[{i}]"
        v.obj(f, m, ("views", "label"), ("views",))
        views = v.num(f"{f}.views", m["views"], lo=1, whole=True)
        if views <= last:
            v.fail(f"{f}.views", "must be more than the milestone before it")
        last = views
        d = {"views": views}
        if "label" in m:
            d["label"] = v.text(f"{f}.label", m["label"], 60)
        out.append(d)
    return tuple(out)


def parse_profile(data, source: str) -> Profile:
    """Validate a profile mapping. `source` names the file in errors."""
    try:
        return _parse_profile(data, source)
    except RecursionError:
        raise ProfileError(f"{source}: is nested too deeply") from None


def _parse_profile(data, source: str) -> Profile:
    v = _V(source)
    if not isinstance(data, dict):
        raise ProfileError(f"{source}: top level must be a mapping")
    secrets = _secret_keys(data)
    if secrets:
        v.fail(secrets[0], "looks like a secret; keep tokens and passwords "
               "in .env, never in a profile")
    v.obj("", data, _TOP, _REQUIRED)
    name = v.ident("name", data["name"])
    version = v.num("version", data["version"], whole=True)
    if version not in SUPPORTED_VERSIONS:
        v.fail("version", "must be "
               + " or ".join(str(x) for x in SUPPORTED_VERSIONS)
               + " (the profile format this ClipForge reads)")
    accounts = _accounts(v, data["accounts"])
    return Profile(
        name=name, version=version, accounts=accounts,
        hashtags=_hashtags(v, data["hashtags"]),
        required_overlay=(_overlay(v, data["required_overlay"])
                          if "required_overlay" in data else None),
        caption_blocklist=v.text_list("caption_blocklist",
                                      data.get("caption_blocklist", []), 60),
        routing=_routing(v, data.get("routing", []), accounts),
        highlight=(_highlight(v, data["highlight"])
                   if "highlight" in data else None),
        caption_preset=(_caption_preset(v, data["caption_preset"])
                        if "caption_preset" in data else None),
        casino_terms=(_casino_terms(v, data["casino_terms"])
                      if "casino_terms" in data else None),
        gate=_gate(v, data["gate"]) if "gate" in data else None,
        milestones=_milestones(v, data.get("milestones", [])))


# ------------------------------------------------------------ loading
def _reject_anchors(text: str, name: str) -> None:
    """Refuse YAML anchors and aliases (&x / *x): they hide where a value
    comes from and an alias bomb can expand to gigabytes. Only the parser
    runs here (events, no objects are built); safe_load comes after."""
    for event in yaml.parse(text, Loader=yaml.SafeLoader):
        if isinstance(event, yaml.AliasEvent) or \
                getattr(event, "anchor", None) is not None:
            mark = event.start_mark
            raise ProfileError(f"{name}: uses a YAML anchor or alias (line "
                               f"{mark.line + 1}); write the value out "
                               "instead")


def load_profile_file(path: Path) -> Profile:
    path = Path(path)
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ProfileError(f"{path.name}: file is too large")
        # utf-8-sig: PowerShell 5 adds a BOM to files Diego edits by hand
        text = path.read_text(encoding="utf-8-sig")
        _reject_anchors(text, path.name)
        data = yaml.safe_load(text)
    except ProfileError:
        raise
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" (line {mark.line + 1})" if mark is not None else ""
        raise ProfileError(f"{path.name}: is not valid YAML{where}") from None
    except (OSError, ValueError, RecursionError) as exc:
        raise ProfileError(f"{path.name}: cannot read profile "
                           f"({exc.__class__.__name__})") from None
    profile = parse_profile(data, path.name)
    if profile.name != path.stem:
        raise ProfileError(f"{path.name}: field 'name' must match the file "
                           f"name '{path.stem}'")
    return profile


def profile_names(directory: Path | None = None) -> list[str]:
    d = Path(directory) if directory else PROFILES_DIR
    return sorted(p.stem for p in d.glob(f"*{SUFFIX}"))


def load_profile(name: str, directory: Path | None = None) -> Profile:
    d = Path(directory) if directory else PROFILES_DIR
    if not is_safe_id(name):
        raise ProfileError("profile name is not valid")
    if name not in profile_names(d):
        raise ProfileError(f"profile '{name}' is not a file in campaigns/")
    return load_profile_file(d / f"{name}{SUFFIX}")


def profile_from_record(record) -> Profile | None:
    """The Profile in a parsed campaign.json record, or None when there is
    none or it is junk (never raises)."""
    try:
        raw = record["profile"]
        return parse_profile(raw, RECORD_NAME) if raw is not None else None
    except (KeyError, TypeError, IndexError, ValueError, RecursionError,
            CampaignError):
        return None


def read_job_profile(job_dir: Path) -> Profile | None:
    """The profile snapshot in a job's campaign.json, or None when there is
    none or it is junk (never raises: a damaged record never fails a stage)."""
    try:
        data = json.loads((Path(job_dir) / RECORD_NAME)
                          .read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return profile_from_record(data)


__all__ = [
    "ACCOUNT_KINDS", "Account", "FLAGS", "Hashtags", "Overlay", "Profile",
    "ProfileError", "PROFILES_DIR", "Rule", "load_profile",
    "load_profile_file", "parse_profile", "profile_from_record",
    "profile_names", "read_job_profile",
]
