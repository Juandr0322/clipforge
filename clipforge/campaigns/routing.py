"""
Account routing for campaign clips (F66).

route() decides, for every account in a profile, whether a clip may be
posted there, and why. It is pure and deterministic: the same profile, flags,
kind and caption always give the same answer, and nothing is read or written.

Rules, applied in this order:
1. Default: a clip whose kind and flags are neither ai_storytime nor
   text_meme goes to "main" accounts only (special accounts post only their
   own kind of content).
2. Each profile rule whose if_flag is set (the clip's kind counts as a flag
   when it is one) narrows the allowed accounts: exclude_platforms,
   exclude_accounts, only_platforms, only_accounts, only_kinds. Rules combine:
   every matching rule applies.
Allowed accounts get the caption (whitespace-normalized) and the profile's
hashtags, niche first.
"""
from __future__ import annotations

from dataclasses import dataclass

from clipforge.campaigns.profile import FLAGS, Account, Profile

SPECIAL_KINDS = ("ai_storytime", "text_meme")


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
    return False


def active_flags(flags, kind) -> tuple[str, ...]:
    """Known flags set on the clip, in FLAGS order (junk is ignored)."""
    given = set()
    for f in (flags or ()):
        if isinstance(f, str):
            given.add(f)
    if isinstance(kind, str):
        given.add(kind)
    return tuple(f for f in FLAGS if f in given)


def route(profile: Profile, flags=(), kind: str = "main",
          caption: str = "") -> list[RouteDecision]:
    """One decision per profile account, in the profile's account order."""
    active = active_flags(flags, kind)
    special = [f for f in active if f in SPECIAL_KINDS]
    text = " ".join(caption.split()) if isinstance(caption, str) else ""
    tags = tuple(profile.hashtags.pick())
    out = []
    for a in profile.accounts:
        reason = "ok"
        if not special and a.kind != "main":
            reason = f"account posts {a.kind} clips only"
        else:
            for rule in profile.routing:
                if rule.if_flag not in active:
                    continue
                hit = next((act for act, vals in rule.actions
                            if _blocked_by(act, vals, a)), None)
                if hit:
                    reason = f"{rule.if_flag}: {hit}"
                    break
        ok = reason == "ok"
        out.append(RouteDecision(
            account=a.id, platform=a.platform, handle=a.handle, kind=a.kind,
            rpm=a.rpm, allowed=ok, reason=reason,
            caption=text if ok else "", hashtags=tags if ok else ()))
    return out


def allowed_accounts(profile: Profile, flags=(), kind: str = "main") -> list[str]:
    return [d.account for d in route(profile, flags, kind) if d.allowed]


__all__ = ["RouteDecision", "active_flags", "allowed_accounts", "route"]
