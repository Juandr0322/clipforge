"""
Campaign allowlist (F57).

campaigns.json in the workspace is a list Diego keeps by hand of the paid
clipping campaigns he joined (Whop Content Rewards and similar). A campaign
brief is the permission to use that streamer's footage, so this file is also
the allowlist: recording or fetching (F58) is refused for any channel that
is not in a joined, unexpired campaign with budget left.

    {"campaigns": [
      {"id": "ron-launch", "platform": "twitch", "channels": ["ron"],
       "brief_url": "https://whop.com/...", "rate_per_1k": 1.0,
       "cap_per_clip": 200, "min_payout": 2, "budget_left": 1500,
       "post_platforms": ["tiktok", "reels", "shorts"],
       "disclosure_text": "#ad Sponsored by Ron", "music_rule": "no_added_music",
       "min_sec": 10, "max_sec": 60, "expires": "2026-12-01", "recipe": "gaming"}
    ]}

A job records the campaign it was made for in campaign.json (a snapshot, so
later edits to campaigns.json never change a finished job). Its disclosure
text is drawn on every clip, its music rule switches off the added music bed
(F48) unless the brief allows music ("added_music_ok"; leaving music_rule out
means no added music), and its recipe is the job's default recipe.

Two optional fields (F66): "profile" names a campaign profile file
(campaigns/<name>.yaml in the repo, see profile.py) that says how clips are
made and routed, and "sources" lists extra allowlisted intake sources:
[{"kind": "youtube", "channel": "@handle"},
 {"kind": "dropbox", "url": "https://www.dropbox.com/scl/fo/..."}].
Sources stay in the workspace file because a Dropbox shared link works like
a password; they are never copied into a job's campaign.json.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from pathlib import Path

CAMPAIGNS_FILE = "campaigns.json"
RECORD_NAME = "campaign.json"
PLATFORMS = ("twitch", "kick")
POST_PLATFORMS = ("tiktok", "reels", "shorts", "x", "facebook")
MUSIC_RULES = ("added_music_ok", "no_added_music")
DISCLOSURE_MAX_CHARS = 80

_ID_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
# Twitch logins: 4-25 of [a-z0-9_]; Kick slugs also allow '-'
_CHANNEL_RE = re.compile(r"[a-z0-9_][a-z0-9_-]{1,39}")
_FIELDS = ("id", "platform", "channels", "brief_url", "rate_per_1k",
           "cap_per_clip", "min_payout", "budget_left", "post_platforms",
           "disclosure_text", "music_rule", "min_sec", "max_sec", "expires",
           "recipe", "profile", "sources")
# A brief that says nothing about music gets none added: campaign clips are
# commercial use, platform libraries are not cleared for them, and the
# clipper carries the music risk (Content Rewards Creator Terms).
_OPTIONAL = {"recipe": None, "music_rule": "no_added_music",
             "profile": None, "sources": ()}
SOURCE_KINDS = ("youtube", "dropbox")
# @handle, or a channel id (UC + 22 characters)
_YT_CHANNEL_RE = re.compile(r"@[A-Za-z0-9._-]{3,30}|UC[A-Za-z0-9_-]{22}")
_DROPBOX_PREFIX = "https://www.dropbox.com/"

# Fixed sentences: shown to Diego and recorded in manifests, never with paths
CAMPAIGN_UNKNOWN = ("That campaign is not in campaigns.json. Add it, then "
                    "run the job again.")
CAMPAIGN_FILE_BAD = ("campaigns.json could not be read. Run `clipforge "
                     "campaigns check` to see what is wrong.")
CAMPAIGN_PROFILE_BAD = ("That campaign's profile could not be loaded. Run "
                        "`clipforge campaigns check` to see what is wrong.")


class CampaignError(ValueError):
    """campaigns.json is missing, unreadable or has a bad field."""


class CampaignRefused(Exception):
    """A capture or job is not allowed by the campaign (fixed sentence)."""


def is_safe_id(value) -> bool:
    return isinstance(value, str) and _ID_RE.fullmatch(value) is not None


def normalize_channel(value) -> str | None:
    """Lowercase channel login, or None when it is not a plausible one."""
    if not isinstance(value, str):
        return None
    v = value.strip().lower()
    return v if _CHANNEL_RE.fullmatch(v) else None


def campaign_from_env() -> str | None:
    """CLIPFORGE_CAMPAIGN, or None when empty, whitespace or not a valid id."""
    raw = (os.environ.get("CLIPFORGE_CAMPAIGN") or "").strip().lower()
    return raw if is_safe_id(raw) else None


@dataclass(frozen=True)
class Campaign:
    id: str
    platform: str
    channels: tuple[str, ...]
    brief_url: str
    rate_per_1k: float
    cap_per_clip: float
    min_payout: float
    budget_left: float
    post_platforms: tuple[str, ...]
    disclosure_text: str
    music_rule: str
    min_sec: float
    max_sec: float
    expires: str               # YYYY-MM-DD, last day the campaign is open
    recipe: str | None = None
    profile: str | None = None
    # ((kind, channel-or-url), ...); see _sources
    sources: tuple[tuple[str, str], ...] = ()
    # The validated Profile, loaded once when the campaign is resolved, so
    # every job snapshot of this Campaign is the same and writing one never
    # reads the profile file. profile_problem is set instead when the file
    # did not load: only this campaign is refused (CAMPAIGN_PROFILE_BAD).
    profile_data: object = field(default=None, compare=False, repr=False)
    profile_problem: str | None = field(default=None, compare=False,
                                        repr=False)

    def expired(self, today: date | None = None) -> bool:
        return (today or date.today()) > date.fromisoformat(self.expires)

    def allows(self, channel) -> bool:
        return normalize_channel(channel) in self.channels

    def problems(self, today: date | None = None) -> list[str]:
        """Reasons capture is refused right now (empty = open)."""
        out = []
        if self.expired(today):
            out.append(f"expired on {self.expires}")
        if self.budget_left <= 0:
            out.append("no budget left")
        if self.profile_problem:
            out.append(f"profile could not be loaded: {self.profile_problem}")
        return out

    def to_json(self) -> dict:
        d = asdict(self)
        del d["profile_data"], d["profile_problem"]
        d["channels"] = list(self.channels)
        d["post_platforms"] = list(self.post_platforms)
        # entries without the F66 fields serialize exactly as before
        if self.profile is None:
            del d["profile"]
        del d["sources"]
        if self.sources:
            d["sources"] = [{"kind": k, ("channel" if k == "youtube"
                                         else "url"): v}
                            for k, v in self.sources]
        return d


def _fail(where: str, field: str, msg: str):
    raise CampaignError(f"{CAMPAIGNS_FILE}: {where} field '{field}' {msg}")


def _num(where, d, key, minimum=0.0, whole=False):
    if key not in d:
        _fail(where, key, "is missing")
    v = d[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or \
            not math.isfinite(v):
        _fail(where, key, "must be a number")
    if whole and not isinstance(v, int):
        _fail(where, key, "must be a whole number")
    if v < minimum:
        _fail(where, key, f"must be {minimum:g} or more")
    return float(v)


def _str(where, d, key, max_len=500, required=True):
    v = d.get(key)
    if v is None and not required:
        return None
    if not isinstance(v, str) or not v.strip():
        _fail(where, key, "must be non-empty text")
    v = " ".join(v.split())
    if len(v) > max_len:
        _fail(where, key, f"must be at most {max_len} characters")
    return v


def _str_list(where, d, key, check, what):
    v = d.get(key)
    if not isinstance(v, list) or not v:
        _fail(where, key, f"must be a non-empty list of {what}")
    out = []
    for i, item in enumerate(v):
        norm = check(item)
        if norm is None:
            _fail(where, f"{key}[{i}]", f"is not a valid {what[:-1]}")
        if norm not in out:
            out.append(norm)
    return tuple(out)


def _sources(where, raw) -> tuple[tuple[str, str], ...]:
    """Validated intake sources. Errors never echo the value: a Dropbox
    shared link is a credential."""
    if not isinstance(raw, list):
        _fail(where, "sources", "must be a list")
    out = []
    for i, s in enumerate(raw):
        f = f"sources[{i}]"
        if not isinstance(s, dict) or s.get("kind") not in SOURCE_KINDS:
            _fail(where, f, 'must be {"kind": "youtube", "channel": ...} '
                  'or {"kind": "dropbox", "url": ...}')
        key = "channel" if s["kind"] == "youtube" else "url"
        for k in s:
            if k not in ("kind", key):
                _fail(where, f"{f}.{k}", f"is not a {s['kind']} source field")
        v = s.get(key)
        if not isinstance(v, str):
            _fail(where, f"{f}.{key}", "is missing")
        v = v.strip()
        if key == "channel":
            if _YT_CHANNEL_RE.fullmatch(v) is None:
                _fail(where, f"{f}.channel",
                      "must be a YouTube @handle or channel id")
        elif (not v.startswith(_DROPBOX_PREFIX) or len(v) > 500
              or any(ch.isspace() or ord(ch) < 32 for ch in v)):
            _fail(where, f"{f}.url",
                  f"must be a link starting with {_DROPBOX_PREFIX}")
        if (s["kind"], v) not in out:
            out.append((s["kind"], v))
    return tuple(out)


def _parse_one(raw, index: int, profiles_dir: Path | None = None,
               check_profile: bool = True) -> Campaign:
    where = f"campaign #{index + 1}"
    if not isinstance(raw, dict):
        raise CampaignError(f"{CAMPAIGNS_FILE}: {where} must be an object")
    if is_safe_id(raw.get("id")):
        where = f"campaign '{raw['id']}'"
    for k in raw:
        if k not in _FIELDS:
            _fail(where, k, "is not a campaign field")
    for k in _FIELDS:
        if k not in raw and k not in _OPTIONAL:
            _fail(where, k, "is missing")
    if not is_safe_id(raw["id"]):
        _fail(where, "id", "must be lowercase letters, digits, '-' or '_' "
              "(at most 64 characters)")
    if raw["platform"] not in PLATFORMS:
        _fail(where, "platform", f"must be one of: {', '.join(PLATFORMS)}")
    channels = _str_list(where, raw, "channels", normalize_channel,
                         "channel names")
    url = _str(where, raw, "brief_url", 500)
    if not url.startswith(("https://", "http://")):
        _fail(where, "brief_url", "must start with https://")
    posts = _str_list(where, raw, "post_platforms",
                      lambda p: p if p in POST_PLATFORMS else None,
                      "post platforms")
    music = raw.get("music_rule", _OPTIONAL["music_rule"])
    if music not in MUSIC_RULES:
        _fail(where, "music_rule", f"must be one of: {', '.join(MUSIC_RULES)}")
    min_sec = _num(where, raw, "min_sec", 1)
    max_sec = _num(where, raw, "max_sec", 1)
    if max_sec <= min_sec:
        _fail(where, "max_sec", "must be more than min_sec")
    exp = raw.get("expires")
    try:
        if not isinstance(exp, str) or len(exp) != 10:
            raise ValueError
        date.fromisoformat(exp)
    except ValueError:
        _fail(where, "expires", "must be a date like 2026-12-01")
    recipe = _str(where, raw, "recipe", 64, required=False)
    if recipe is not None:
        from clipforge.recipes import RecipeError, load_recipe
        try:
            load_recipe(recipe)
        except RecipeError:
            _fail(where, "recipe", "is not a recipe in clipforge/recipes/files")
    profile = raw.get("profile")
    profile_data = profile_problem = None
    if profile is not None:
        if not is_safe_id(profile):
            _fail(where, "profile", "must be a profile name (lowercase "
                  "letters, digits, '-' or '_')")
        if check_profile:
            # a broken profile refuses only this campaign (profile_problem),
            # never the whole campaigns.json
            from clipforge.campaigns.profile import ProfileError, load_profile
            try:
                profile_data = load_profile(profile, profiles_dir)
            except ProfileError as exc:
                profile_problem = str(exc)
    sources = _sources(where, raw["sources"]) if "sources" in raw else ()
    return Campaign(
        id=raw["id"], platform=raw["platform"], channels=channels,
        brief_url=url, rate_per_1k=_num(where, raw, "rate_per_1k"),
        cap_per_clip=_num(where, raw, "cap_per_clip"),
        min_payout=_num(where, raw, "min_payout"),
        budget_left=_num(where, raw, "budget_left"),
        post_platforms=posts,
        disclosure_text=_str(where, raw, "disclosure_text",
                             DISCLOSURE_MAX_CHARS),
        music_rule=music, min_sec=min_sec, max_sec=max_sec, expires=exp,
        recipe=recipe, profile=profile, sources=sources,
        profile_data=profile_data, profile_problem=profile_problem)


def campaigns_path(workspace: Path) -> Path:
    return Path(workspace) / CAMPAIGNS_FILE


def load_campaigns(workspace: Path,
                   profiles_dir: Path | None = None) -> list[Campaign]:
    """Every campaign in the workspace file ([] when there is no file).
    A named profile is loaded once here from profiles_dir (default: repo
    campaigns/); one that does not load marks only its own campaign."""
    path = campaigns_path(workspace)
    if not path.exists():
        return []
    try:
        # utf-8-sig: PowerShell 5 adds a BOM to files Diego edits by hand
        data = json.loads(path.read_text(encoding="utf-8-sig"),
                          parse_constant=_reject_constant)
    except CampaignError:
        raise
    except (OSError, ValueError, RecursionError) as exc:
        raise CampaignError(f"{CAMPAIGNS_FILE}: cannot read "
                            f"({exc.__class__.__name__})") from None
    if not isinstance(data, dict) or not isinstance(data.get("campaigns"),
                                                    list):
        raise CampaignError(f"{CAMPAIGNS_FILE}: top level must be "
                            '{"campaigns": [...]}')
    for k in data:
        if k != "campaigns":
            raise CampaignError(f"{CAMPAIGNS_FILE}: field '{k}' is not "
                                "allowed at the top level")
    out, seen = [], set()
    for i, raw in enumerate(data["campaigns"]):
        c = _parse_one(raw, i, profiles_dir)
        if c.id in seen:
            raise CampaignError(f"{CAMPAIGNS_FILE}: campaign id '{c.id}' "
                                "is used twice")
        seen.add(c.id)
        out.append(c)
    return out


def _reject_constant(name):
    raise CampaignError(f"{CAMPAIGNS_FILE}: contains {name}, which is not a "
                        "number")


def get_campaign(workspace: Path, campaign_id: str,
                 profiles_dir: Path | None = None) -> Campaign:
    for c in load_campaigns(workspace, profiles_dir):
        if c.id == campaign_id:
            if c.profile_problem:
                raise CampaignRefused(CAMPAIGN_PROFILE_BAD)
            return c
    raise CampaignRefused(CAMPAIGN_UNKNOWN)


def check_capture(c: Campaign, channel, today: date | None = None) -> str:
    """The normalized channel when campaign `c` allows capturing it now;
    otherwise CampaignRefused with a fixed sentence (F58 uses this)."""
    ch = normalize_channel(channel)
    if ch is None or ch not in c.channels:
        raise CampaignRefused("That channel is not listed in the campaign, "
                              "so ClipForge will not record it.")
    if c.expired(today):
        raise CampaignRefused("That campaign has expired, so ClipForge will "
                              "not record for it.")
    if c.budget_left <= 0:
        raise CampaignRefused("That campaign has no budget left, so "
                              "ClipForge will not record for it.")
    if c.profile_problem or (c.profile is not None
                             and c.profile_data is None):
        raise CampaignRefused(CAMPAIGN_PROFILE_BAD)
    return ch


def template() -> dict:
    return {"campaigns": [{
        "id": "example-campaign", "platform": "twitch",
        "channels": ["streamer_login"],
        "brief_url": "https://whop.com/",
        "rate_per_1k": 1.0, "cap_per_clip": 200, "min_payout": 2,
        "budget_left": 1000, "post_platforms": ["tiktok", "reels", "shorts"],
        "disclosure_text": "#ad", "music_rule": "no_added_music",
        "min_sec": 10, "max_sec": 60, "expires": "2026-12-31",
        "recipe": "gaming"}]}


# ------------------------------------------------------------ job record
def write_job_campaign(job_dir: Path, c: Campaign) -> None:
    """Snapshot the campaign (and, F66, the Profile loaded with it) on a
    job, so later edits to campaigns.json or the profile file never change
    a finished job. Never reads the profile file: every job made from one
    resolved Campaign gets the same snapshot. Intake sources are left out
    (a Dropbox link is a credential). A campaign whose profile did not load
    is refused (CAMPAIGN_PROFILE_BAD) before anything is written."""
    record: dict = {"id": c.id, "campaign": c.to_json()}
    record["campaign"].pop("sources", None)
    if c.profile is not None:
        if c.profile_data is None or c.profile_problem:
            raise CampaignRefused(CAMPAIGN_PROFILE_BAD)
        record["profile"] = c.profile_data.to_json()
    path = Path(job_dir) / RECORD_NAME
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8",
                   newline="\n")
    os.replace(tmp, path)


def read_job_campaign(job_dir: Path) -> Campaign | None:
    """The campaign snapshot recorded on a job, or None (missing or junk:
    a damaged record never fails a stage, the clip just has no disclosure)."""
    path = Path(job_dir) / RECORD_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        # the profile itself is snapshotted next to the campaign, so a
        # profile file edited or removed later does not matter here
        c = _parse_one(data["campaign"], 0, check_profile=False)
    except (OSError, ValueError, RecursionError, KeyError, TypeError,
            CampaignError):
        return None
    if c.profile is not None:
        from clipforge.campaigns.profile import profile_from_record
        c = replace(c, profile_data=profile_from_record(data))
    return c


def job_campaign_id(job_dir: Path) -> str | None:
    c = read_job_campaign(job_dir)
    return c.id if c else None


__all__ = [
    "Campaign", "CampaignError", "CampaignRefused", "CAMPAIGN_FILE_BAD",
    "CAMPAIGN_PROFILE_BAD",
    "CAMPAIGN_UNKNOWN", "campaign_from_env", "campaigns_path", "check_capture",
    "get_campaign", "is_safe_id", "SOURCE_KINDS", "load_campaigns",
    "normalize_channel", "read_job_campaign", "template", "write_job_campaign",
]
