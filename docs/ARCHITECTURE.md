# ClipForge architecture

ClipForge turns long streams into captioned 9:16 clips. Each stage is a module under `clipforge/`. Stages never import each other's results; they talk only through files in the job dir (`<workspace>/<job_id>/`). `manifest.json` (`clipforge/common/manifest.py`, `Manifest`) is the state machine:
- `stage` is the last stage that completed successfully.
- A failure sets `failed_stage` and `error` but keeps `stage`, so the job resumes where it stopped.
- Every stage is idempotent: a finished stage returns early unless `force=True`.
- Every stage checks its own outputs before recording success.

`clipforge/pipeline.py` (`run_pipeline`) runs the stages after ingest in order and skips the ones that are done. The CLI (`clipforge/cli.py`) and the server (`clipforge/server/app.py`) both call it.

## Feeding jobs (before stage 1)
- `capture/`: records several live Twitch/Kick channels at once (streamlink), with a VOD fallback through yt-dlp. It cuts the recording into 5-minute segment jobs with 20 s overlap, named `<channel>-<YYYYMMDD-HHMM>-sNNN`. Only channels on the allowlist in the workspace's `campaigns.json` can be recorded.
- `intake/`: Dropbox and YouTube intake. Duplicates are caught through `workspace/intake_index.json`.

## Stages
| # | Module | Reads | Writes (job dir) | Manifest `stage` |
|---|--------|-------|------------------|------------------|
| 1 | `ingest/` | source video | `source.<ext>`, `normalized.mp4`, `audio.wav` (16 kHz mono), `proxy.mp4` (480p), `manifest.json` | `ingested` |
| 2 | `transcribe/` | `audio.wav` | `transcript.json` | `transcribed` |
| 3 | `highlight/` | `transcript.json`, few-shot examples, campaign hints | `candidates.json`, `highlight_usage.json` | `candidates_ready` |
| 4 | `refine/` | `transcript.json`, `candidates.json`, `audio.wav` | `refined.json` | `refined` |
| 5 | `reframe/` | `refined.json`, `proxy.mp4` | `crops/clip_NNN.json` | `reframed` |
| 6 | `render/` | transcript, refined, `crops/`, `normalized.mp4`; optional `compliance.json`, `renders/clip_NNN.edit.json` | `renders/clip_NNN.mp4`, `.ass`, `.report.json` | `rendered` |
| 7 | `quality/` | renders, reports, `compliance.json` | `renders/clip_NNN.report.json` sections, workspace `gate_log.csv` | none |
| 8 | `review/`, `server/` | manifest, transcript, refined, candidates | `reviews.json`, few-shot examples | none (`reviewed` is never set) |

Render uses `layout/` (stacked layouts), `styles/` and `recipes/` (style presets per category), `audio/` (sound effects and a music bed mixed over the original audio) and `edit/` (hand edits).

## Data contracts (`schemas/`)
Each contract file is formalized as a JSON Schema (draft 2020-12). The Pydantic model named in each schema's `description` is the source of truth. Ordering and range invariants are enforced in code.

| File | Schema | `schema_version` | Writer | Readers |
|------|--------|------------------|--------|---------|
| `manifest.json` | `manifest.schema.json` | not written; absent means 1 | every stage | every stage, server |
| `transcript.json` | `transcript.schema.json` | 1 | transcribe | highlight, refine, render, review |
| `candidates.json` | `candidates.schema.json` | 1 (legacy), 2, 3 | highlight | refine, render, server |
| `refined.json` | `refined.schema.json` | 1 | refine | reframe, render, review |

Rules for these formats:
- All times are float seconds.
- Fields added in a newer schema version are optional, so older files still load.
- Candidates v2 adds moment times, `hook_type`, `stranger_check` (`{"pass", "reason"}`) and `rejected`.
- Candidates v3 adds `hook_strength`, `length_fit` and `base_score`. They are written only when a campaign profile provides highlight hints.
- `scripts/validate_schemas.py` checks every schema, the fixtures, and a fresh mock-engine run. CI runs it on every PR.

Other job files are internal to a single lane and have no schema yet: `crops/*.json`, `*.report.json` (a Pydantic `ClipReport` with `extra="forbid"`), `compliance.json`, `reviews.json` and `recipe.json`.

## Quality-gate cascade (`quality/gate.py`)
The gate is fail-fast and runs the cheapest checks first:
- **Hard checks** remove a clip on any single failure: `media_readable`, `duration_limits`, `campaign_rules`, `duplicate`.
- **Soft checks** each add one strike: `speech_first_3s`, `words_per_sec`, `stranger_check`, `loudness_peak`, `hook_score`, plus `blocklist_hit`, `brand_present` and `storytime_tail` from `compliance.json`. Evaluation stops when a clip reaches `max_strikes` (default 2), so one weak signal never removes a clip.
- A check whose input is missing is skipped. It is never a strike.

`CLIPFORGE_GATE` sets the mode:
- `off`: the gate does not run.
- `shadow` (default): the gate decides and logs, and changes nothing else.
- `enforce`: a removed clip loses its video but keeps its report.

## Campaigns
- `campaigns/` holds the allowlist (`campaigns.json`), YAML campaign profiles (repo `campaigns/<name>.yaml`) and per-account routing.
- `compliance/` writes `compliance.json`: OCR, a content classifier, blocklists and brand checks. The gate and routing read it.
- `platforms/profiles/*.json` holds the export limits for each platform.

## Mock and real backends
Every engine sits behind a small abstract class, so a mock drops in with no other change. Tests and CI always use the mocks.

| Env var | Real | Mock | Selected in |
|---------|------|------|-------------|
| `CLIPFORGE_ASR` | `whisper[:size]` (default `whisper:small`) | `mock` | `transcribe/backends.py` `get_transcriber` |
| `CLIPFORGE_HL` | `anthropic[:model]` (default) | `mock` (also the fallback when `ANTHROPIC_API_KEY` is unset) | `highlight/backends.py` `get_highlighter` |
| `CLIPFORGE_DETECTOR` | `mediapipe` (default) | `haar` (also the fallback when mediapipe is missing); `MockDetector` is used only in tests | `reframe/detect.py` `get_detector` |
| `CLIPFORGE_FETCHER` | `real` | `mock` | `capture/__init__.py` `get_fetcher` |
| `CLIPFORGE_INTAKE` | `real` | `mock` | `intake/adapters.py` `get_adapter` |
| `CLIPFORGE_OCR` / `CLIPFORGE_CLASSIFIER` | `tesseract` / `heuristic`, `anthropic[:model]` | `mock`, reading fixtures from `*_MOCK` | `compliance/engines.py` |

`PipelineConfig.resolve` (`pipeline.py`) applies these fallbacks. The CLI loads a repo-root `.env` once at start-up and never overrides real environment variables. Library imports never read `.env`.
