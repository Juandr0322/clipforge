# Plan: campaign profiles (first profile: TOGI)

Branch `togi-campaign` (from `ports-8100`). Planner output, 2026-12-10. Features F66–F79 in `docs/features.json`.
P0 = F66–F74 (build now). P1/P2 = F75–F79 (plan only).

## 1. What exists today (checked with `git ls-files`)

- `clipforge/campaigns/__init__.py` (339 lines, the only file in the package): F57 allowlist. `campaigns.json` lives in the
  **workspace** (git-ignored), strict loader (unknown fields rejected, utf-8-sig, NaN rejected, file+field in errors),
  `check_capture()`, job snapshot `campaign.json`, disclosure. `Campaign.platform` is `twitch|kick`.
- `clipforge/capture/__init__.py` (662 lines, only file): F58 `CaptureSession` record + `fetch_vod`, `Fetcher` protocol
  with `RealFetcher` (streamlink/yt-dlp subprocesses, `FORBIDDEN_OPTIONS`) and `MockFetcher`; owner check before fetch.
- `clipforge/quality/gate.py` (507 lines): F59 post-render gate, `decide()` = hard checks + lazy soft checks with strikes,
  `GateSettings.from_recipe`, modes off/shadow(default)/enforce, `gate_log.csv`, `PAGE_LABELS`. Called at the end of
  `run_pipeline`; it is not a `Stage` enum value. `quality/report.py`: `ClipReport` is `extra="forbid"`, so every new
  report section must be added there.
- `clipforge/highlight/` (backends, chunker, run, schema): `Highlighter.style_hint` (F65) is the existing way to add
  guidance text to the request. `clipforge/styles/__init__.py` (only file): F65 style library.
- `clipforge/render/captions.py` builds the ASS (cards of 1–4 words, disclosure drawn here so fallbacks keep it).
  There is no caption "preset" concept yet. `render/overlays.py` has `sanitize_text`.
- `clipforge/recipes/` and `clipforge/platforms/profiles/*.json`: hand-edited JSON data files with strict loaders.
- `clipforge/cli.py` (870 lines): `pipeline --campaign`, `record/fetch --campaign`, `campaigns init|list|check`, `doctor`.
- Not built: F14 (variants), F15 (per-platform exports + caption/hashtag text), F18/F19 (SQLite clip DB, CSV analytics).
- **PyYAML is not a dependency** (not in requirements.txt, no `yaml` import anywhere).
- **No internship bot on disk.** Searched `C:\Users\diego` (excluding AppData/anaconda/flutter) for "internship" and
  Discord bot code: nothing. The only Discord code is an outgoing *webhook* integration in another project
  (`C:\Users\diego\odysseus\src\integrations.py`). It can serve as a reference for the webhook call, nothing to import.

## 2. Design decisions

**One campaign system.** `campaigns.json` stays the single allowlist and source of permission. Each entry gains two
optional fields:
- `profile`: the name of a profile file, for example `"profile": "togi"` → `campaigns/togi.json`.
- `sources`: extra allowlisted intake sources, `[{"kind": "youtube", "channel": "@handle"}, {"kind": "dropbox",
  "url": "https://www.dropbox.com/scl/fo/..."}]`. They stay in the workspace file because a Dropbox shared link works
  like a password and must never be committed.

A profile describes how clips are made and routed. It never grants permission. A campaign without `profile` behaves
exactly as it does today.

**Profile file location and format.** Profiles go in a repo-root `campaigns/` folder, committed and loaded by name
like recipes (`load_profile(name, directory=None)`, where tests pass `directory`). Recommendation: **JSON, not YAML**
(`campaigns/togi.json`):
- every other hand-edited file (recipes, platform profiles, campaigns.json, layout.json) is already JSON with a strict
  loader and BOM handling;
- PyYAML would add a dependency, and YAML's implicit typing (`no`/`on` become bools, unquoted dates become date
  objects, `0.10` vs `"0.10"`) is the class of bug LESSONS says to reject.

If Diego wants comments in the file, use PyYAML `safe_load` behind the same validator (decision O1). Either way, the
validator rejects any key that looks like a secret (`token`, `secret`, `password`, `cookie`, `api_key`). Handles are
allowed; tokens live only in `.env`.

**Snapshot.** `write_job_campaign` also writes the validated profile into the job's `campaign.json` (`"profile": {...}`),
so editing a profile never changes a finished job. Old snapshots without the key still read the same.

**Profile shape (generic; every TOGI value is data):**
- `name`, `version`
- `accounts[]`: `{id, platform (tiktok|reels|shorts|x|facebook), handle, kind (main|ai_storytime|text_meme), rpm}`
- `required_overlay`: `{text, within_sec, spoken_aliases[]}`
- `caption_blocklist[]`
- `hashtags`: `{niche[], broad[], min_total: 8, max_total: 12}`
- `routing[]`: rules like `{"if_flag": "casino_footage", "exclude_platforms": ["tiktok"]}` or
  `{"if_flag": "text_meme", "only_accounts": ["text_meme"]}`. Flags come from a fixed code vocabulary:
  `casino_footage`, `text_meme`, `ai_storytime`.
- `highlight`: `{examples[{kind, text}], cue_terms[], prefer_sec: [25, 45], max_sec: 60}`
- `caption_preset`: `{base: "headline_bar", label: "togi_headline", brand_text, accent_color, headline_template}`
- `casino_terms`: `{names[], url_pattern: true, promo_code_pattern: true}`
- `gate`: same keys as a recipe's gate (required/ignored/thresholds), merged over the recipe's
- `milestones[]` (P2)

The code knows only "brand", "headline_bar" and the flag names. A test greps `clipforge/**/*.py` for "togi" and fails if
it finds it.

**Compliance = a pre-render step + gate checks** (same pattern as F59: JSON in the job dir, idempotent, verified):
1. `compliance_job` (new package `clipforge/compliance/`) runs after reframe and before render, only when the job has a
   profile. It writes `compliance.json`, one entry per clip with checks, flags and actions (`add_brand_overlay`,
   `blur_boxes`), keyed by a hash of the profile and refined.json. Same hash means no-op; a junk file is recomputed.
   Order is **fail-fast**: text-only light checks first (ASR brand in the first 3 s, blocklist, text-meme classifier),
   then the deep checks (OCR frames: brand on screen, casino names/URLs/promo codes; storytime tail), and only for clips
   the light checks have not already doomed.
2. Render reads the actions. It draws the brand overlay through the captions ASS (as the disclosure is, so every
   fallback keeps it) and blurs the casino boxes before crop.
3. The gate gets new **soft** checks (`brand_present`, `blocklist_hit`, `storytime_tail`). Each one counts as a strike
   under F59 rules, and nothing is removed for a single failure. A profile can mark a check required or ignored, the
   same way a recipe does. `casino_footage` and `text_meme` **never add strikes**: they only change routing. The gate
   writes report sections `compliance`, `routing` (per account: allowed/blocked + reason, caption, 8–12 hashtags, rpm)
   and `provenance`.
- New engines with mocks: `OCREngine` (`CLIPFORGE_OCR=none|mock|tesseract`; the default `none` means OCR checks are
  "skipped") and `Classifier` (`CLIPFORGE_CLASSIFIER=heuristic|mock|anthropic`; the default `heuristic` makes no API
  call). Tests never touch the network or any model.

**Intake** (new package `clipforge/intake/`): a `SourceAdapter` protocol with three adapters:
- `DropboxSharedFolder`: shared link with `dl=1`, which returns a zip; uses httpx with no token and no cookies.
- `YouTube`: yt-dlp through `capture.find_tool`, with `FORBIDDEN_OPTIONS` enforced and an owner check against
  `sources`.
- `Mock`.

Intake also handles zip-slip-safe extraction, SHA-256 dedupe in `workspace/intake_index.json` (job_lock + os.replace)
and a per-job `provenance.json`. Every intake runs `check_capture` semantics: campaign joined, not expired, budget left.

**Highlight**: `highlight/profile_score.py` is a pure post-processing step inside `highlight_job`. It computes
`hook_strength` (0–100) from the first 1.5 s: a money figure, a question, reaction or cue terms and the audio onset.
It also computes a `length_fit` bonus for 25–45 s, trims anything over 60 s to 60 s around `reaction_peak_t` and keeps
`base_score`. These are optional schema fields, so v1/v2 files still load. The profile's few-shot examples reach the
model through the existing `style_hint` path.

**Caption preset `headline_bar`** (`render/headline.py`) draws three things:
- a top bar with brand text plus the clip's first dollar figure (falling back to the hook text);
- word-by-word ASS captions (one highlight event per spoken word);
- money tokens in the accent colour.

The shared money and term matcher lives in `clipforge/common/textmatch.py`, which never raises and is fuzz-tested.
The profile names this preset `togi_headline`.

## 3. Dependency order

```
F57,F58,F59 (done)
  F66 profile+routing ──┬─> F67 intake
  F69 preset+textmatch ─┼─> F68 highlight scoring (needs F66, F69)
  F70 OCR/classifier ───┴─> F71 compliance pre-pass (F66, F69, F70)
                              ├─> F72 gate checks + routing report (F59, F66, F71)
                              └─> F73 logo blur in render (F69, F71)
  F74 integration: pipeline.py, cli.py, doctor.py, e2e (all of F66–F73)
  P1: F75 variants, F76 Kick live, F77 Discord, F78 Evoir   P2: F79 view tracker   (all after F74)
```

## 4. P0 build waves (≤ 3 builders, no shared files within a wave)

| Wave | Feature | Files (exclusive within the wave) |
|---|---|---|
| 1 | F66 profile + routing | campaigns/__init__.py, campaigns/profile.py, campaigns/routing.py, `campaigns/togi.json`, tests/test_campaign_profile.py, tests/test_routing.py, tests/fixtures/profiles/ |
| 1 | F69 headline preset | render/headline.py, render/captions.py, render/run.py, common/textmatch.py, tests/test_headline_captions.py, tests/test_textmatch.py |
| 1 | F70 OCR + classifier engines | compliance/__init__.py, compliance/engines.py, requirements.txt (comment only), tests/test_compliance_engines.py |
| 2 | F67 intake | intake/__init__.py, intake/adapters.py, intake/dedupe.py, tests/test_intake.py |
| 2 | F68 highlight scoring | highlight/profile_score.py, highlight/schema.py, highlight/run.py, tests/test_profile_score.py |
| 2 | F71 compliance pre-pass | compliance/checks.py, compliance/run.py, tests/test_compliance.py |
| 3 | F72 gate + routing report | quality/gate.py, quality/report.py, tests/test_gate_compliance.py |
| 3 | F73 logo blur | render/render.py, render/run.py, tests/test_render_blur.py |
| 4 | F74 integration (one builder) | pipeline.py, cli.py, doctor.py, docs/ARCHITECTURE.md, tests/test_campaign_profile_e2e.py, tests/test_cli_intake.py |

Notes:
- `render/run.py` belongs to F69 in wave 1 and F73 in wave 3, never both at once.
- `cli.py`, `pipeline.py` and `doctor.py` are touched only in wave 4.
- Wave-2/3 features call library functions only. Wiring them into the pipeline happens in F74.
- The lead merges each wave and runs the full suite before starting the next one.

## 5. Test plan

- **Every feature:** the full suite (about 1180 tests) passes offline and pyflakes stays clean. Every changed default
  path gets a "no profile = same as before" test, compared against values captured from `ports-8100` (`git show`),
  not against the new code with old arguments.
- **Loader (F66):** for each field, a valid value, the wrong type, a bool, NaN/Infinity, an unknown key, a secret-like
  key, a name that differs from the filename and a file with a BOM. Each error names file + field. There is a fuzz test
  with junk JSON, and `campaigns/togi.json` loads.
- **Routing (F66), one test per rule:**
  - casino flag → no tiktok account;
  - text_meme → only the text_meme account;
  - ai_storytime kind → only the ai_storytime account;
  - two flags combined;
  - hashtags 8–12, deterministic, niche first, no duplicates;
  - an unknown flag in a profile is rejected at load.
- **Gate (F71, F72), one test per check, with the mock OCR and mock classifier driven by fixture JSON:**
  - brand spoken / alias / on screen / missing → overlay action;
  - blocklist hit in words and in the headline;
  - casino name, URL and promo code → flag + boxes;
  - text-meme related / unrelated;
  - storytime tail pass / fail / skipped;
  - fail-fast: OCR is not called for a clip the light checks already removed (call counter);
  - strikes: one failure keeps the clip, two remove it; shadow mode changes no file;
  - missing input → skipped.
- **Intake (F67):** mock adapter; a socket guard (monkeypatched `socket.socket.connect` raises); refused source /
  owner / expired campaign; zip-slip and symlink entries skipped; the same bytes twice → one job; re-run is a no-op;
  provenance fields present.
- **Render (F69, F73):** ASS event tests (no word before it is spoken, accent colour only on money, headline inside the
  safe zone). One module-scoped render of the 12 s fixture with preset + overlay + blur; a pixel-variance check on a
  `geq` box that gets blurred.
- **End-to-end (F74):** synthetic ≤ 12 s video (testsrc + sine) and a hand-written transcript.json containing the brand
  alias and "$10,000". The mock OCR reports a casino URL at 1 s. Run `pipeline --campaign` with the mock engines and a
  tmp workspace holding campaigns.json and the profile directory. Assert:
  - the headline has brand + $10,000;
  - value_adds include brand_overlay and logo_blur;
  - routing excludes tiktok;
  - the gate keeps the clip in shadow mode;
  - provenance is present;
  - a second run is a no-op.

## 6. Proposed SPEC amendments (Diego approves; SPEC.md is not edited)

- **A1 Group E, campaign profiles.** Add: "A campaign in campaigns.json may name a profile file (repo `campaigns/`) that
  sets accounts, per-account rate, required on-screen brand, caption blocklist, hashtag sets, routing rules, highlight
  hints and a caption preset. The profile never grants permission; campaigns.json stays the only allowlist. Profiles
  hold handles, never tokens."
- **A2 Intake.** Add to the capture rules:
  - "Besides live record and VOD fetch, ClipForge may download (a) a Dropbox shared folder the campaign gave Diego and
    (b) YouTube videos of channels listed in the campaign's `sources`, via yt-dlp. The same rules apply: allowlisted,
    unexpired, budget left, no login cookies or tokens."
  - Keep "YouTube … API connections" in Out of scope: yt-dlp is a download, not an API integration.
- **A3 Discord (optional).** "A Discord module may (a) send alerts to Diego through an incoming webhook and (b) read
  campaign announcements only through an approved bot application installed in a server (for example Diego's own
  server, following the campaign's announcement channels). Never a user-account self-bot. It may start record or
  intake for allowlisted channels and alert on rules changes; it never posts clips."
- **A4 New engines.** "Two new swappable engines, both with mocks: OCR (local Tesseract only, no downloads in tests)
  and a classifier (heuristic by default, Claude optional)."
- **A5 AI storytime.** Out of scope still says "AI voiceover". Clarify: "ClipForge never generates AI voice or footage.
  It may *check* externally made storytime clips against campaign rules (for example, the ending must be real footage)."
- **A6 Kick chat.** "Chat velocity uses only Kick's official public API." **Conflict to resolve:** as far as the
  planner knows, the official API delivers chat as webhook events to a public HTTPS URL (verify on docs.kick.com).
  That clashes with "never exposed beyond localhost". Diego must pick one: allow one narrow webhook receiver through a
  tunnel, or use loudness-only triggers on Kick.
- **A7 Data model.** The job gains `provenance.json` and `compliance.json`. `campaign.json` gains an optional `profile`
  snapshot. The report gains `compliance`, `routing` and `provenance` sections. The workspace gains
  `intake_index.json`, and `clipforge.db` gains `account_views` (P2).
- **A8 Edits to footage.** "Blurring third-party logos or promo text that a profile flags is an allowed edit."

## 7. Risks

- **OCR quality and cost.** Tesseract misses stylised casino logos, and OCR on every frame is slow. Mitigations:
  sample 2 fps only in the brand window and every 1 s elsewhere; the default is `none`, so the checks are skipped,
  never guessed; a casino flag is only routing plus blur, never a deletion. Logo *images* without text are not
  detected (stated in the report).
- **ASR misses the brand word** ("TOGI" heard as "toggy"). Mitigation: `spoken_aliases` in the profile; a miss just
  adds the overlay, which is safe.
- **Blur coordinates.** Boxes are found on the proxy but applied to the normalized source. The scale must be mapped,
  and a stacked layout crops two regions, so the blur happens on the source before crop/stack (F73 test covers it).
- **Render regressions.** The preset and blur touch `render/run.py` and `captions.py`. Byte-equal "no preset" tests
  guard the default path; NVENC and x264 share the filter graph.
- **Dropbox.** Zipped shared folders have size and count limits, and links expire. Treat failures as a fixed-sentence
  refusal, use a streaming download with a size cap, and dedupe by hash so a re-download is harmless.
- **Rules.** YouTube download terms and campaign briefs differ. Intake runs only on sources Diego lists per campaign
  (A2), and he confirms each brief allows it.
- **Kick chat API** (A6) may be unavailable without a public endpoint. F76 has a fallback: buffer + loudness trigger.
- **Scope creep into F14/F15/F18/F19.**
  - F75 (variants) covers the hook-variant part of F14.
  - The routing section is a precursor to F15 exports, not a replacement.
  - F79 must reuse the F18 `clipforge.db` file and the F19 CSV import code if they land first.

## 8. Open questions for Diego

- O1: JSON profile (recommended) or YAML (adds PyYAML)?
- O2: The rpm for `ai_storytime_ig` (not given: 0.15 like instagram?), and which platform the `text_meme` account
  posts to.
- O3: Should `brand_present` be required (one failure removes the clip) for TOGI, or stay a soft strike? The plan uses
  a soft strike, per the "delete only on multiple failures" rule.
- O4: Kick chat delivery (A6): tunnel exception or loudness-only?
- O5: Discord: does Diego have a server where an approved bot can read followed announcement channels, or will he only
  use outgoing webhook alerts plus manual triggers?
- O6: Who makes AI-storytime clips? The plan assumes outside ClipForge, with ClipForge only checking the tail.

## 9. Decisions (Diego, 2026-12-10)
- O1: profiles are **YAML** (`campaigns/<name>.yaml`), `yaml.safe_load` only, behind the strict validator; PyYAML>=6.0 added to requirements.txt in the plan commit.
- O2: `ai_storytime_ig` rpm = 0.15 (same as instagram).
- O3: `brand_present` is a soft strike, not a hard fail.
- O4–O6 are P1 questions, still open.

## 10. Extension points (Explore map, 2026-12-10)
- F66: add optional `profile` to campaigns `_FIELDS`/`_OPTIONAL` (campaigns/__init__.py L45/L52); copy the recipes loader pattern (recipes/__init__.py `load_recipe_file` L198, validators L94–L156); snapshot next to `write_job_campaign` L308.
- F67: adapters next to `RealFetcher`/`MockFetcher`/`get_fetcher` (capture/__init__.py L180–L317); reuse `fetch_vod` L624, `check_capture` (campaigns L279); provenance record like `write_segment_record` L347.
- F68: `build_system_prompt` (highlight/backends.py L98), `load_examples` L108 (switch to utf-8-sig), per-job cap instead of MAX_CLIP_SEC (schema.py L15, `_trim_window` L128, mock L537); hook_strength next to quality/hook.py `combine` L102.
- F69: preset registry over `CaptionStyle` (render/captions.py L32), new layer/style in `to_ass` L105 like `_DISC_STYLE`; thread through `render_job(style=...)` (render/run.py L185).
- F70: abc + Mock + factory like `get_detector` (reframe/detect.py L155); frames via quality/hook.py `read_gray_frames` L109.
- F71: new stage between REFRAMED and RENDERED in `run_pipeline` (pipeline.py L224–L233), failures via `_stage_failed` L141.
- F72: SOFT_CHECKS/DEFAULT_THRESHOLDS (quality/gate.py L47/L49), soft_fns in `gate_job` L281; report.py `SECTIONS` L20 + `ClipReport` fields; `PAGE_LABELS` L431.
- F73: render/render.py `build_filtergraph` L98 or `stack_vf` (render/run.py L217), before crop/stack.
- F74: `run_pipeline` L164, `PipelineConfig` L29, cli.py campaign flag ~L230, doctor.py L89–L114; e2e modelled on test_capture.py `test_cli_fetch_and_pipeline` L285.
- O7 (2026-12-10): when the casino check can't run (OCR off or unavailable), the clip is blocked from TikTok only. Other accounts still get it, and Diego checks the logos by eye on the review page. casino_unverified does not make logo_blur required.
