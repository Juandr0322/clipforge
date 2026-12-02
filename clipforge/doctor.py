"""
`clipforge doctor`: a pre-flight check for a recording night.

Each check prints OK, WARN or FAIL with one line saying what to do. It
reads no secrets: for the API key it only says whether one is set. Exit
code 1 when anything FAILs, so it can gate a script.

    python -m clipforge.cli doctor --campaign ron-launch --channel ron
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

OK, WARN, FAIL = "OK", "WARN", "FAIL"
MIN_STREAMLINK = (8, 6)
RECOMMENDED_HL = "anthropic:claude-sonnet-5-5"
DISK_WARN_GB = 20
DISK_FAIL_GB = 5


@dataclass
class Result:
    status: str
    name: str
    detail: str

    def line(self) -> str:
        return f"{self.status:<5}{self.name:<14}{self.detail}"


def _version(cmd: list[str]) -> str | None:
    from clipforge.capture import find_tool
    exe = find_tool(cmd[0])
    if exe is None:
        return None
    cmd = [exe, *cmd[1:]]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return (p.stdout or p.stderr).strip() if p.returncode == 0 else None


def check_ffmpeg() -> Result:
    from clipforge.cli import ffmpeg_problem
    problem = ffmpeg_problem()
    return Result(FAIL if problem else OK, "ffmpeg", problem or "found")


def check_streamlink() -> Result:
    from clipforge.capture import find_tool
    if not find_tool("streamlink"):
        return Result(FAIL, "streamlink", "not installed: run "
                      ".venv/bin/pip install -r requirements.txt")
    text = _version(["streamlink", "--version"]) or ""
    m = re.search(r"(\d+)\.(\d+)", text)
    if not m:
        return Result(WARN, "streamlink", "found, version unknown")
    ver = (int(m.group(1)), int(m.group(2)))
    if ver < MIN_STREAMLINK:
        return Result(WARN, "streamlink", f"{m.group(0)} is older than 8.6, "
                      "which may keep Twitch ad breaks in recordings: run "
                      ".venv/bin/pip install -U streamlink")
    plugins = _version(["streamlink", "--plugins"]) or ""
    missing = [p for p in ("twitch", "kick")
               if not re.search(rf"\b{p}\b", plugins)]
    if missing:
        return Result(WARN, "streamlink", f"{m.group(0)}, but no "
                      f"{' or '.join(missing)} plugin")
    return Result(OK, "streamlink", f"{m.group(0)} with twitch and kick")


def check_ytdlp() -> Result:
    from clipforge.capture import find_tool
    if not find_tool("yt-dlp"):
        return Result(WARN, "yt-dlp", "not installed, so `fetch` (VOD gaps) "
                      "won't work: run .venv/bin/pip install -r "
                      "requirements.txt")
    return Result(OK, "yt-dlp", _version(["yt-dlp", "--version"]) or "found")


def check_model() -> list[Result]:
    hl = (os.environ.get("CLIPFORGE_HL") or "").strip()
    out = []
    if hl == "mock":
        out.append(Result(FAIL, "highlights", "CLIPFORGE_HL=mock picks fake "
                          f"moments: export CLIPFORGE_HL={RECOMMENDED_HL}"))
        return out
    if hl != RECOMMENDED_HL:
        shown = hl or "not set (the repo default is an older model)"
        out.append(Result(WARN, "highlights", f"CLIPFORGE_HL is {shown}: "
                          f"export CLIPFORGE_HL={RECOMMENDED_HL}"))
    else:
        out.append(Result(OK, "highlights", hl))
    key = bool((os.environ.get("ANTHROPIC_API_KEY") or "").strip())
    out.append(Result(OK if key else FAIL, "api key",
                      "set" if key else "ANTHROPIC_API_KEY is not set: put "
                      "it in .env"))
    return out


def check_gate() -> Result:
    from clipforge.quality.gate import mode_from_env
    mode = mode_from_env()
    if mode == "enforce":
        return Result(WARN, "gate", "enforce removes clip videos and the "
                      "review page can't play them yet: use "
                      "CLIPFORGE_GATE=shadow until thresholds are tuned")
    return Result(OK, "gate", mode)


def check_campaign(workspace: Path, campaign_id: str | None,
                   channel: str | None) -> list[Result]:
    from clipforge.campaigns import (
        CampaignError, CampaignRefused, campaigns_path, check_capture,
        load_campaigns,
    )
    path = campaigns_path(workspace)
    if not path.exists():
        return [Result(FAIL, "campaigns", "no campaigns.json: run "
                       "`clipforge campaigns init` and fill it in")]
    try:
        camps = load_campaigns(workspace)
    except CampaignError as exc:
        return [Result(FAIL, "campaigns", str(exc))]
    open_ = [c for c in camps if not c.problems()]
    out = [Result(OK if open_ else FAIL, "campaigns",
                  f"{len(camps)} listed, {len(open_)} open")]
    if not campaign_id:
        return out
    c = next((x for x in camps if x.id == campaign_id), None)
    if c is None:
        out.append(Result(FAIL, "campaign", f"'{campaign_id}' is not in "
                          "campaigns.json"))
        return out
    problems = c.problems()
    out.append(Result(FAIL if problems else OK, "campaign",
                      f"{c.id}: " + ("; ".join(problems) if problems else
                                     f"open, {c.platform}, "
                                     f"{c.min_sec:g}-{c.max_sec:g} s, "
                                     f"music {c.music_rule}")))
    if channel:
        try:
            ch = check_capture(c, channel)
            out.append(Result(OK, "channel", f"{ch} is in {c.id}"))
        except CampaignRefused as exc:
            out.append(Result(FAIL, "channel", str(exc)))
    return out


def check_layout(workspace: Path, creator: str | None,
                 recipe: str | None) -> Result | None:
    if not creator:
        return None
    from clipforge.layout import (
        LayoutError, is_safe_slug, layout_path, load_layout_file,
    )
    if recipe and recipe != "gaming":
        return Result(OK, "layout", f"recipe {recipe} uses the face crop")
    if not is_safe_slug(creator):
        return Result(WARN, "layout", "creator name is not a valid slug")
    p = layout_path(workspace, creator)
    if not p.is_file():
        return Result(WARN, "layout", f"no layout for {creator}: gaming "
                      "clips fall back to the face crop. Run `clipforge "
                      "layout init` and `layout preview`")
    try:
        lay = load_layout_file(p)
    except LayoutError as exc:
        return Result(FAIL, "layout", str(exc))
    return Result(OK, "layout", f"{creator}: facecam {lay.cam_share:.0%}, "
                  f"measured on {lay.frame_w}x{lay.frame_h}")


def check_disk(workspace: Path) -> Result:
    target = workspace if workspace.exists() else workspace.parent
    try:
        free_gb = shutil.disk_usage(target).free / 1e9
    except OSError:
        return Result(WARN, "disk", "could not read free space")
    status = FAIL if free_gb < DISK_FAIL_GB else (
        WARN if free_gb < DISK_WARN_GB else OK)
    return Result(status, "disk", f"{free_gb:.0f} GB free (a 1080p60 "
                  "stream records about 3 GB an hour)")


def check_workspace(workspace: Path) -> Result:
    try:
        workspace.mkdir(parents=True, exist_ok=True)
        probe = workspace / ".doctor_write_test"
        probe.write_text("ok", encoding="utf-8", newline="\n")
        probe.unlink()
    except OSError:
        return Result(FAIL, "workspace", "the workspace folder is not "
                      "writable")
    return Result(OK, "workspace", str(workspace))


def check_encoder() -> Result:
    """F63: which encoder renders will use, and whether NVENC works here."""
    from clipforge.render import encoder
    choice = encoder.choice_from_env()
    works = encoder.probe_nvenc()
    if choice == "x264":
        if works:
            return Result(OK, "encoder", "x264 (NVENC works here: "
                          "CLIPFORGE_ENCODER=auto renders faster)")
        return Result(OK, "encoder", "x264")
    if works:
        return Result(OK, "encoder", f"NVENC ({choice})")
    return Result(WARN, "encoder", f"CLIPFORGE_ENCODER={choice} but NVENC "
                  "does not work here (driver or ffmpeg build): renders "
                  "use x264")


def run_doctor(workspace: Path, campaign_id: str | None = None,
               channel: str | None = None) -> list[Result]:
    workspace = Path(workspace)
    results = [check_workspace(workspace), check_disk(workspace),
               check_ffmpeg(), check_streamlink(), check_ytdlp(),
               *check_model(), check_gate(), check_encoder(),
               *check_campaign(workspace, campaign_id, channel)]
    recipe = None
    if campaign_id:
        try:
            from clipforge.campaigns import get_campaign
            recipe = get_campaign(workspace, campaign_id).recipe
        except Exception:  # noqa: BLE001 - already reported above
            recipe = None
    lay = check_layout(workspace, (channel or "").strip().lower() or None,
                       recipe)
    if lay is not None:
        results.append(lay)
    return results
