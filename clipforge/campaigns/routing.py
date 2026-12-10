"""
Account routing for campaign clips (F66).

route() decides, for every account in a profile, whether a clip may be
posted there, and why. It is pure and deterministic: the same profile, flags,
kind and caption always give the same answer, and nothing is read or written.

Inputs are normalized first: a bare string is one flag, case and spaces are
ignored. Anything else fails closed: an unknown or non-text flag or kind
blocks every account ("unknown flag" / "unknown kind").

Rules, in this order:
1. Built in: a casino_footage clip never goes to a tiktok account, whatever
   the profile says (TikTok refuses gambling content).
2. Default: a clip goes only to accounts of its own kind. A main clip goes to
   "main" accounts; an ai_storytime or text_meme clip (by kind or flag) to
   accounts of that kind. Rules only narrow this; a matching rule widens
   it only by naming the account (only_accounts) or its kind (only_kinds).
3. Each profile rule whose if_flag is set (the clip's kind counts as a flag
   when it is one) narrows the allowed accounts: exclude_platforms,
   exclude_accounts, only_platforms, only_accounts, only_kinds. Every
   matching rule applies.
Allowed accounts get the caption (whitespace-normalized) and the profile's
hashtags, niche first.
"""
from __future__ import annotations

from dataclasses import dataclass

from clipforge.campaigns.profile import ACCOUNT_KINDS, FLAGS, Account, Profile

SPECIAL_KINDS = ("ai_storytime", "text_meme")
CASINO_FLAG = "casino_footage"
CASINO_BLOCKED_PLATFORMS = ("tiktok",)
UNKNOWN_FLAG = "unknown flag"
UNKNOWN_KIND = "unknown kind"


@dataclass(frozen=True)
class RouteDecision:
    account: str
    platform: str
    handle: str
    kind: str
    rpm: float
    allowed: bool
    reason: str                  # "ok" or why it is blocked
    caption: str = ""
    hashtags: tuple[str, ...] = ()

    def to_json(self) -> dict:
        return {"account": self.account, "platform": self.platform,
                "handle": self.handle, "kind": self.kind, "rpm": self.rpm,
                "allowed": self.allowed, "reason": self.reason,
                "caption": self.caption, "hashtags": list(self.hashtags)}


def _blocked_by(action: str, values: tuple[str, ...], a: Account) -> bool:
    if action == "exclude_platforms":
        return a.platform in values
    if action == "exclude_accounts":
        return a.id in values
    if action == "only_platforms":
        return a.platform not in values
    if action == "only_accounts":
        return a.id not in values
    if action == "only_kinds":
        return a.kind not in values
    return True                  # unknown action: fail closed


def _norm(value) -> str | None:
    return value.strip().lower() if isinstance(value, str) else None


def normalize(flags, kind) -> tuple[tuple[str, ...], str | None]:
    """(active flags in FLAGS order, problem). problem is UNKNOWN_FLAG or
    UNKNOWN_KIND when any input is not in the vocabulary; then the clip must
    go nowhere. None flags = no flags; None kind = "main"."""
    if flags is None:
        items = ()
    elif isinstance(flags, str):
        items = (flags,)
    else:
        try:
            items = tuple(flags)
        except TypeError:
            return (), UNKNOWN_FLAG
    given = set()
    for f in items:
        n = _norm(f)
        if n not in FLAGS:
            return (), UNKNOWN_FLAG
        given.add(n)
    k = "main" if kind is None else _norm(kind)
    if k not in ACCOUNT_KINDS:
        return (), UNKNOWN_KIND
    if k in FLAGS:
        given.add(k)
    return tuple(f for f in FLAGS if f in given), None


def active_flags(flags, kind) -> tuple[str, ...]:
    """Known flags set on the clip, in FLAGS order (() when any is unknown)."""
    return normalize(flags, kind)[0]


def _reason(profile: Profile, active: tuple[str, ...], a: Account) -> str:
    if CASINO_FLAG in active and a.platform in CASINO_BLOCKED_PLATFORMS:
        return f"{CASINO_FLAG}: never on {a.platform}"
    rules = [r for r in profile.routing if r.if_flag in active]
    # rules only narrow; the kind default is lifted for this account only
    # when a matching rule names it (only_accounts) or its kind (only_kinds)
    named = any((act == "only_kinds" and a.kind in vals)
                or (act == "only_accounts" and a.id in vals)
                for r in rules for act, vals in r.actions)
    clip_kinds = [f for f in active if f in SPECIAL_KINDS] or ["main"]
    if not named and a.kind not in clip_kinds:
        return (f"clip is {' + '.join(clip_kinds)}; account posts "
                f"{a.kind} clips only")
    for rule in rules:
        hit = next((act for act, vals in rule.actions
                    if _blocked_by(act, vals, a)), None)
        if hit:
            return f"{rule.if_flag}: {hit}"
    return "ok"


def route(profile: Profile, flags=(), kind: str = "main",
          caption: str = "") -> list[RouteDecision]:
    """One decision per profile account, in the profile's account order."""
    active, problem = normalize(flags, kind)
    text = " ".join(caption.split()) if isinstance(caption, str) else ""
    tags = tuple(profile.hashtags.pick())
    out = []
    for a in profile.accounts:
        reason = problem or _reason(profile, active, a)
        ok = reason == "ok"
        out.append(RouteDecision(
            account=a.id, platform=a.platform, handle=a.handle, kind=a.kind,
            rpm=a.rpm, allowed=ok, reason=reason,
            caption=text if ok else "", hashtags=tags if ok else ()))
    return out


def allowed_accounts(profile: Profile, flags=(), kind: str = "main") -> list[str]:
    return [d.account for d in route(profile, flags, kind) if d.allowed]


__all__ = ["RouteDecision", "active_flags", "allowed_accounts", "normalize",
           "route"]
