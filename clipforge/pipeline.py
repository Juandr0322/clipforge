"""
Pipeline orchestrator — runs all stages on a job, in order, resumably.

Engine selection comes from PipelineConfig (env-driven by default), with
graceful fallbacks so the prototype always runs:
  ASR:       whisper:small  (mock if CLIPFORGE_ASR=mock)
  Highlight: anthropic      (auto-falls back to mock if no API key)
  Detector:  mediapipe      (auto-falls back to haar if not installed)

Because every stage is idempotent, run_pipeline() is safely re-runnable:
completed stages no-op, the failed/remaining ones execute.
"""
from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from clipforge.common.manifest import STAGE_ORDER, Manifest, Stage
from clipforge.recipes import (DEFAULT_RECIPE, Recipe, RecipeError, load_recipe,
                               read_record, write_record)


@dataclass
class PipelineConfig:
    asr_engine: str = field(
        default_factory=lambda: os.environ.get("CLIPFORGE_ASR", "whisper:small"))
    highlight_engine: str = field(
        default_factory=lambda: os.environ.get("CLIPFORGE_HL", "anthropic"))
    detector: str = field(
        default_factory=lambda: os.environ.get("CLIPFORGE_DETECTOR", "mediapipe"))
    examples_dir: Optional[str] = field(
        default_factory=lambda: os.environ.get("CLIPFORGE_EXAMPLES") or None)
    # None = take the value from the recipe (clipforge/recipes/files/<name>.json)
    recipe: Optional[str] = field(
        default_factory=lambda: os.environ.get("CLIPFORGE_RECIPE") or None)
    # F56: whose layout file to use (creators/<slug>/layout.json)
    creator: Optional[str] = field(default_factory=lambda: _creator_env())
    # F57: the campaign (campaigns.json id) a job is made for
    campaign: Optional[str] = field(default_factory=lambda: _campaign_env())
    min_score: Optional[int] = None
    max_candidates: Optional[int] = None
    captions: Optional[bool] = None

    def resolve(self) -> "PipelineConfig":
        """Apply graceful fallbacks; log what changed."""
        cfg = PipelineConfig(**self.__dict__)
        if cfg.highlight_engine.startswith("anthropic") and \
                not os.environ.get("ANTHROPIC_API_KEY"):
            print("[pipeline] no ANTHROPIC_API_KEY -> highlight engine: mock")
            cfg.highlight_engine = "mock"
        if cfg.detector == "mediapipe":
            try:
                importlib.import_module("mediapipe")
            except Exception:  # missing OR installed-but-broken
                print("[pipeline] mediapipe unavailable -> detector: haar")
                cfg.detector = "haar"
        return cfg


ProgressFn = Callable[[str], None]


def _campaign_env() -> Optional[str]:
    from clipforge.campaigns import campaign_from_env
    return campaign_from_env()


def _creator_env() -> Optional[str]:
    from clipforge.layout import creator_from_env
    return creator_from_env()


RECIPE_FAILED = ("The recipe could not be loaded. Check CLIPFORGE_RECIPE and the "
                 "recipe files, then run the job again.")


def _job_recipe(job_dir: Path, m: Manifest, cfg: PipelineConfig,
                progress: ProgressFn) -> Optional[Recipe]:
    """The recipe a job runs with: the one recorded on the job, else the requested one.

    The first run that has a stage to run records name and version in recipe.json;
    later runs keep the recorded recipe so a re-run never mixes settings. If the
    recipe file was edited to a new version since, the record is updated and a
    warning is shown. A finished job is never given a record it did not run with
    (returns None when it has none), and a broken file cannot fail its no-op re-run.
    """
    recorded = read_record(job_dir)
    if m.is_at_least(Stage.RENDERED):
        if recorded is None:
            return None
        try:
            return load_recipe(recorded["name"])
        except RecipeError as exc:
            print(f"[pipeline] recipe unreadable on a finished job: {exc}",
                  file=sys.stderr)
            return None
    if recorded is not None:
        if cfg.recipe and cfg.recipe != recorded["name"]:
            progress(f"job already uses recipe {recorded['name']}; "
                     f"ignoring {cfg.recipe}")
        recipe = load_recipe(recorded["name"])
        if recipe.version != recorded["version"]:
            progress(f"recipe {recipe.name} changed from version "
                     f"{recorded['version']} to {recipe.version}; "
                     "using the new version")
            write_record(job_dir, recipe)
        return recipe
    recipe = load_recipe(cfg.recipe or DEFAULT_RECIPE)
    write_record(job_dir, recipe)
    return recipe


def _job_campaign(job_dir: Path, m: Manifest, cfg: PipelineConfig,
                  progress: ProgressFn):
    """The campaign a job is made for: the one recorded on the job, else the
    requested one (recorded on the first run). None for non-campaign jobs.
    Raises CampaignError / CampaignRefused for an unknown or unreadable one."""
    from clipforge.campaigns import (
        get_campaign, read_job_campaign, write_job_campaign,
    )
    recorded = read_job_campaign(job_dir)
    if recorded is not None:
        if cfg.campaign and cfg.campaign != recorded.id:
            progress(f"job already belongs to campaign {recorded.id}; "
                     f"ignoring {cfg.campaign}")
        return recorded
    if not cfg.campaign:
        return None
    c = get_campaign(job_dir.parent, cfg.campaign)
    for problem in c.problems():
        progress(f"warning: campaign {c.id} {problem}")
    write_job_campaign(job_dir, c)
    return c


def _stage_failed(job_dir: Path, m: Manifest, sentence: str) -> None:
    i = STAGE_ORDER.index(m.stage) if m.stage in STAGE_ORDER else 0
    stage = STAGE_ORDER[min(i + 1, len(STAGE_ORDER) - 1)]
    m.record(stage, datetime.now(timezone.utc), ok=False, error=sentence)
    m.save(job_dir)


def _recipe_failed(job_dir: Path, m: Manifest, exc: RecipeError) -> None:
    """Put a fixed sentence in the manifest (the page shows it); details go to stderr."""
    print(f"[pipeline] recipe error: {exc}", file=sys.stderr)
    _stage_failed(job_dir, m, RECIPE_FAILED)


def _has_recipe_record(job_dir: Path) -> bool:
    """A job keeps the recipe it first ran with (F31); a style recipe only
    fills in for a job that has none yet."""
    from clipforge.recipes import read_record
    try:
        return read_record(job_dir) is not None
    except Exception:  # noqa: BLE001 - unreadable record: let F31 decide
        return True


def run_pipeline(job_dir: Path, cfg: PipelineConfig,
                 progress: ProgressFn = print) -> Manifest:
    """Run every remaining stage on an already-ingested job."""
    cfg = cfg.resolve()
    job_dir = Path(job_dir)
    m = Manifest.load(job_dir)
    from clipforge.campaigns import (
        CAMPAIGN_FILE_BAD, CampaignError, CampaignRefused,
    )
    try:
        campaign = _job_campaign(job_dir, m, cfg, progress)
    except CampaignError as exc:
        print(f"[pipeline] campaign error: {exc}", file=sys.stderr)
        _stage_failed(job_dir, m, CAMPAIGN_FILE_BAD)
        raise
    except CampaignRefused as exc:
        _stage_failed(job_dir, m, str(exc))
        raise
    if campaign is not None and campaign.recipe and not cfg.recipe:
        cfg.recipe = campaign.recipe
    # F65: the video type picked at upload (style library)
    from clipforge.styles import job_style
    style = job_style(job_dir.parent, job_dir)
    if style is not None:
        progress(f"style: {style.label} ({style.refs} reference"
                 f"{'s' if style.refs != 1 else ''})")
        if style.recipe and not cfg.recipe and not _has_recipe_record(job_dir):
            cfg.recipe = style.recipe
    try:
        recipe = _job_recipe(job_dir, m, cfg, progress)
    except RecipeError as exc:
        _recipe_failed(job_dir, m, exc)
        raise
    min_score = cfg.min_score if cfg.min_score is not None else (
        recipe.min_score if recipe else 55)
    max_candidates = cfg.max_candidates if cfg.max_candidates is not None else (
        recipe.max_candidates if recipe else 12)
    captions = cfg.captions if cfg.captions is not None else (
        recipe.captions if recipe else True)

    if not m.is_at_least(Stage.TRANSCRIBED):
        progress("transcribing…")
        from clipforge.transcribe.backends import get_transcriber
        from clipforge.transcribe.run import transcribe_job
        m = transcribe_job(job_dir, get_transcriber(cfg.asr_engine))

    if not m.is_at_least(Stage.CANDIDATES_READY):
        progress("finding highlights…")
        from clipforge.highlight.backends import get_highlighter
        from clipforge.highlight.run import highlight_job
        hl = get_highlighter(
            cfg.highlight_engine,
            examples_dir=Path(cfg.examples_dir) if cfg.examples_dir else None)
        if style is not None and style.text:
            hl.style_hint = style.text
        m = highlight_job(job_dir, hl, min_score=min_score,
                          max_candidates=max_candidates)

    if not m.is_at_least(Stage.REFINED):
        progress("refining boundaries…")
        from clipforge.refine.run import refine_job
        m = refine_job(job_dir)

    if not m.is_at_least(Stage.REFRAMED):
        progress("computing crop paths…")
        from clipforge.reframe.detect import get_detector
        from clipforge.reframe.run import reframe_job
        m = reframe_job(job_dir, get_detector(cfg.detector))

    if not m.is_at_least(Stage.RENDERED):
        progress("rendering clips…")
        from clipforge.render.run import render_job
        layout = None
        if recipe is not None and recipe.layout != "face":
            from clipforge.layout import choose_layout
            layout = choose_layout(recipe.layout, job_dir.parent, cfg.creator,
                                   m.ingest.normalized_width,
                                   m.ingest.normalized_height)
            progress(f"layout: {layout.reason}")
        audio = recipe.audio_config() if recipe else None
        disclosure = None
        if campaign is not None:
            disclosure = campaign.disclosure_text
            if campaign.music_rule == "no_added_music":
                from clipforge.audio.layer import AudioLayerConfig
                audio = audio or AudioLayerConfig.from_env()
                if audio.music:
                    progress(f"campaign {campaign.id}: no added music")
                audio.music = False
        m = render_job(job_dir, captions=captions, audio=audio,
                       layout=layout, disclosure=disclosure)

    from clipforge.quality.report import quality_job
    try:
        quality_job(job_dir)  # idempotent: only creates missing reports
    except Exception:  # noqa: BLE001 - reports must not fail a rendered job
        print("quality reports could not be written; "
              "re-run the pipeline to retry", file=sys.stderr)
    try:
        from clipforge.quality.run import hook_scores_job
        from clipforge.reframe.detect import get_detector
        hook_scores_job(job_dir, get_detector(cfg.detector),
                        captions=captions)
    except Exception:  # noqa: BLE001 - best effort, like the reports
        print("hook scores could not be computed; "
              "re-run the pipeline to retry", file=sys.stderr)
    try:
        from clipforge.quality.gate import gate_job, mode_from_env
        mode = mode_from_env()
        if mode != "off":
            decisions = gate_job(job_dir, recipe, campaign, mode)
            removed = sum(1 for d in decisions.values() if d == "remove")
            if decisions:
                verb = "removed" if mode == "enforce" else "would remove"
                progress(f"gate ({mode}): {verb} {removed} of "
                         f"{len(decisions)} clips")
    except Exception:  # noqa: BLE001 - the gate never fails a rendered job
        print("the gate could not run; re-run the pipeline to retry",
              file=sys.stderr)

    progress("done")
    return m
