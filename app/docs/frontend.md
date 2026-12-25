# Studio frontend (`app/web/`)

Vite + React 19 + TypeScript + Tailwind v4, bun toolchain. Build:

    cd app/web && bun install && bun run build

The backend serves `dist/` same-origin in production; the Vite dev server
proxies `/api` to `127.0.0.1:10200`.

The frozen backend API, data and CLI contracts are in
[../../docs/contracts.md](../../docs/contracts.md); the user-facing limits
are in [../../docs/known-limitations.md](../../docs/known-limitations.md).

## Pages

- **Datasets** (`pages/Datasets.tsx`) - card grid polling every 3s via
  `lib/usePolling` (paused while the tab is hidden). First-load failures show
  a retry box; later poll failures stay a transient banner. Validation state
  uses the shared `ValidationChip`. Cards show the image/caption/.tags
  counts, the validation chip and last activity: `last_activity` is
  rendered through `formatRelativeTime` (`lib/time.ts`) inside a `<time>`
  whose `dateTime` is the ISO timestamp and whose `title` is the full local
  datetime. Empty state links to Download.
- **Dataset detail** (`pages/DatasetDetail.tsx`) - header chips (images,
  captions, .tags, validation chip), validation batch-size input and Validate,
  a "Train now" button (disabled with a validate-first title until the
  dataset is validated) that opens the Train page with this dataset
  preselected, Open folder, validation report (including marker
  max_steps/batch_size),
  trained-LoRA section (`components/LorasSection.tsx`), prep panel
  (`components/PrepPanel.tsx` - fetches `GET /api/capabilities`; the enhance
  stage is disabled with a notice when the resizer sidecar is absent, while
  loading or a failed capabilities request leaves it selectable and the
  backend answers 503), storage and lifecycle panel
  (`components/StoragePanel.tsx`: per-area disk usage + drive free space,
  cleanup actions, Restore originals, typed-name Delete dataset), folder
  and caption-status filters (counts
  scoped to the selected folder), image grid (`components/ImageGrid.tsx`) and
  lightbox (`components/Lightbox.tsx`). The grid renders incremental pages
  (first 120 tiles, "Show more images (N remaining)") and resets to the
  first page when the dataset, folder or caption filter changes; the
  lightbox still navigates the full filtered list. An unchanged poll keeps
  the previous image array (`sameImageList` in `lib/grid.ts`) and the
  memoized grid does not re-render. While polling, a 404 `dataset not
  found` (the folder was moved or deleted outside the app) replaces the stale
  content with a warning panel (`lib/validation.ts` `isDatasetMissingError`)
  saying the dataset is no longer at `datasets/<name>`, with a Back to
  datasets button; polling keeps running and clears the notice if the folder
  returns.
- **Download** (`pages/Download.tsx`) - client-side dataset-name validation,
  persisted draft, and explicit disclosure that the automatic post-download
  dedupe stage deletes duplicates. Fetches `GET /api/capabilities` once on
  mount; when the download sidecar is absent it shows an unavailable notice
  (dataset prep from existing downloads/, validation and training still work)
  and disables the Download action. Loading or a failed capabilities request
  leaves the page usable and the action enabled.
  It fetches settings to show whether rule34 API credentials are configured:
  when `rule34_api_key` or `rule34_user_id` is missing it explains how to
  get them at rule34.xxx Account > Options > API Access Credentials, offers
  Open Settings and Open rule34 account options buttons, and disables Start.
  A visible "Search syntax (rule34.xxx tags)" panel documents `+`-joined
  tags, `-tag`, `(a~b)`, `*` wildcards, `user:name`, comma-separated
  searches and the optional `tags=` prefix. The helpers live in
  `lib/rule34.ts` (`hasRule34Credentials`, `RULE34_KEY_STEPS`,
  `RULE34_SEARCH_SYNTAX`, the account options URL).
  Setup (`components/SetupChecklist.tsx`) shows the backend `rule34` check
  with action `rule34-credentials`; `lib/setup.ts` expands it into the
  account-page steps, the Settings > Download defaults location, the
  60-requests-per-60-seconds / one-key-per-account limits and the safe
  default rate.
- **Train** (`pages/Train.tsx`) - guided sequential stage editor split into
  `components/TrainStages.tsx`, `TrainAdvanced.tsx`, `TrainPresets.tsx`,
  `TrainPlanFields.tsx`, `TrainRunControls.tsx`, `BatchSizeField.tsx` and the
  visible `TrainHelp.tsx` guide (an open `<details>` styled with the shared
  `.notice-info` class covering optimizers, steps, LR limits, the batch size
  table and multi-stage behavior). Fresh
  pages start from `defaultStages()`: an AdamW cosine base stage plus an
  Automagic5 finishing pass; saved drafts and presets still win.
  `initialDataset` (set by the dataset detail "Train now" button and cleared
  by nav or on start) wins over the saved draft's dataset; when it names a
  different dataset the draft's type is ignored in favor of the dataset's
  training type and the draft's LoRA name is cleared.
  The plan resolves client-side (`lib/train.ts` `resolveStagePlan` with a
  `PlanContext` built from the single `/api/defaults` preview, clamped to
  600 to 2000 steps): blank stage steps follow the recommended allocation
  (the final Automagic5 stage at index > 0 gets the remainder after the base
  stages share 80% of the total; a single stage gets the full budget) and
  blank learning rates use `lib/trainGuidance.ts` `recommendedLearningRate`
  (0.000075 x batch size, clamped to 0.00001 to 0.001, multiplied by 1.5 for
  Automagic5). Stage cards show resolved step/LR placeholders, a
  "planned: N steps at LR ..." line with optimizer and scheduler, a Total
  step line and a reset-recommended action. Optimizers are `automagic3`,
  `automagic5` (finishing pass), `adamw` and `adamw8bit`; AutoLithium is
  removed from the UI (old presets and drafts containing it fall back to
  Automagic3 without throwing). The base stage select hides Automagic5,
  later stages show all four, AdamW stages show the scheduler with its
  parameters, and self-adaptive stages ignore the scheduler (switching to
  Automagic3/Automagic5 forces constant; switching back to AdamW from a
  self-adaptive stage uses cosine when the stored scheduler was constant).
  Adding the finishing pass is the primary action; remove is offered only
  for index > 0. A first/only or non-final Automagic5 stage, an explicit LR
  outside 0.00001 to 0.001, or a base share below 80% of the resolved total
  is a validation error; resolved totals outside 600 to 2000 steps and a
  finishing LR below 1.5x the previous stage LR show `.notice-warn` guidance
  without blocking Start. Batch size moved out of the collapsed advanced
  parameters to the main panel: `batchSizeAdvice` recommends a batch size
  from the dataset image count (15-25: 1, 26-50: 2, 51-200: 4, 201-600: 8,
  601+: 8) with a "Use N" button, shown in warning tone when the current
  value is outside the suggested options. Requests always send explicit
  numeric `max_steps` and `learning_rate` for every stage. Named presets
  persisted by the backend (`GET/PUT /api/presets`, 0.13 - a localStorage
  stash from earlier versions migrates once, then the key is cleared);
  working draft persisted under `anima-studio:train-draft`; Start is disabled
  until the selected dataset is validated, with an inline link to open it;
  the not-validated warning explains a moved folder, changed content, or an
  invalid/legacy marker via `staleReasonText`. Errors render as a list.
- **Jobs** (`pages/Jobs.tsx`) - status dot + status chip, elapsed time,
  stage label (`jobStageLabel`: prep-chain stage position, base model
  download, dataset download, the active training stage or `training`), an
  inline failure reason for failed/cancelled jobs (`jobFailureReason`: first
  non-empty line of `chain.error` or `error`, truncated; full text in the
  title), collapsed progress (`jobProgress`), and an expandable detail with
  per-manifest progress, loss/LR sparklines (live train jobs only), error panel and
  log pane. A running model download with a numeric `progress.percent` shows
  that percent and its detail line (label, done/total, speed); a running
  train job uses its active stage step/total; other running jobs
  (prep/download/enhance/models without a line yet) show an indeterminate
  bar (`.progress-indeterminate` in `index.css`, disabled under
  `prefers-reduced-motion`); terminal jobs show no bar. The expanded header
  repeats the model progress detail when present. The list renders the first 50 rows with a "Show more jobs (N
  remaining)" button and extends the window to include the open job even
  when it sits beyond the current page (`jobIndex`/`jobWindowSize` in
  `lib/jobs.ts`). `api.jobs()` polls `GET /api/jobs?include_curves=false`,
  so the header and Jobs list skip curves; live curves arrive through the
  expanded job's SSE replay (`mergeJobView` keeps them). Expanding a job opens its SSE stream at cursor 0 (server replays
  the ring, then live); event ids dedupe replays (`classifyEventId`). If the
  stream drops while the job is still active, the page closes that
  EventSource and reconnects with `?after=<last seq>` on a bounded backoff
  (`streamReconnectDelay`: 500ms, 1s, 2s, 5s max; reset on open and on
  message), so the server replays only missed events; retries stop on done,
  on a terminal status and on unmount, and while disconnected the 2s list
  poll keeps the detail current without letting stale snapshots overwrite
  fresher state. Log lines are buffered in a ref and flushed every 50ms
  through `appendLogLines` (2000-line cap) instead of re-rendering per line;
  the buffer is flushed on done/terminal and cleared on job change and
  unmount. `lib/jobStream.ts` holds the reconnect client and
  `lib/useJobStream.ts` the React hook. Disk-rebuilt
  jobs (history from a previous backend lifetime, 0.13) seed their log pane
  from `GET /api/jobs/<id>/log` instead. The error panel shows one short
  actionable hint above the raw tail (`errorHint` in `lib/jobs.ts`: CUDA OOM,
  disk full, missing base models, download failures). When the OOM hint
  applies to a failed train job whose saved request allows lowering
  (`lowerBatchSize`), the panel also shows a "Retry with batch size N"
  button: it calls `POST /api/jobs/<id>/retry-lower` (disabled while in
  flight), surfaces a readable error on failure, and opens the new job
  through the `onOpenJob` callback on success. The log pane
  (`components/JobLog.tsx`) shows the newest line at the top in a flexible
  viewport (it stretches with the job detail and gets the wider right column);
  following stays at the top until the user scrolls down ("Jump to newest"
  restores it). Copy log copies the chronological lines; cancel is available.
  Clicking Cancel opens the shared
  `ConfirmDialog` (danger confirm, focus trap, Escape) with kind-specific
  copy from `cancelConfirmTitle` / `cancelJobCopy` in `lib/jobs.ts`: a model
  download removes the partial file being downloaded, prep stops the stage
  and chain and cleans temp/partial outputs while keeping completed work,
  training restarts an incomplete run from scratch next time. Confirming
  calls `api.cancelJob` and shows "cancel requested - waiting for the
  process to stop"; the Cancel button stays disabled while the dialog is
  open or the request is in flight. If the stream drops,
  the detail falls back to the 2s list poll without letting stale snapshots
  overwrite fresher state.
  The disk-full hint matches the cross-platform shapes
  (`No space left on device`, `disk full`, `not enough space`, `ENOSPC`,
  `ERROR_DISK_FULL`, `Disk quota exceeded`, including the Windows
  `There is not enough space on the disk` wording) and says to free space
  and retry.
- **Settings** (`pages/Settings.tsx`) - the setup checklist (shared
  `components/SetupChecklist.tsx`), dataset/models folder settings with
  resolved paths and the restart notice, the base model manager (per-file
  state + expected sizes, download-missing, re-check), download defaults
  including the rule34 API key/user ID fields and key-setup steps (the key
  is a password field) with an Open rule34 account options button, training
  defaults (default type, batch size and per-mode step budgets at bs=4),
  and the About panel with the diagnostics export
  button (0.13: `POST /api/diagnostics/export`, the bundle path shown as
  selectable text) and the manual update notice (0.14, docs/adr/0005): one
  auto-check when the About section loads plus a Check for updates / Check
  again button, current and latest versions, a muted error/dev-build line,
  and, when an update is available, an Open release page button
  (`POST /api/open-url`) with the release URL as selectable text (the
  webview has no external-link permission). No auto-updater. The notice
  lives in `components/UpdateNotice.tsx` and `lib/update.ts`. Saving PUTs
  only the changed top-level keys and surfaces `restart_required`.

## Shared behavior

- `components/ValidationChip.tsx` + `lib/validation.ts` (`validationStatus`,
  `staleReasonText`, `isDatasetMissingError`) are the single source of
  validation wording/tone. Stale reasons from the backend
  (`validation_stale_reason`: moved / changed / invalid / unreadable) pick
  the copy: moved says the dataset folder moved since validation, changed
  says the dataset changed, invalid/legacy says the marker is unusable or
  predates fingerprinting. The chip stays `chip-warn` with a moved/changed
  label and its title carries the same copy. `ValidationReport` and the
  Train warning reuse `staleReasonText`.
- `lib/naming.ts` mirrors `scripts/naming.py` (`isValidLoraName`,
  `isValidRunLabel`, `isValidDatasetName`, `freeLabel`, `deriveLoraName`).
- `lib/train.ts` holds draft validation, request building, `resolveStagePlan`,
  `trainWarnings`, `defaultStages`/`makeFinishStage`, `defaultAdvanced` and
  `planSummary`; `lib/trainGuidance.ts` holds the shared guidance facts
  (`recommendedLearningRate`, `batchSizeAdvice`, `defaultTotalSteps`, the
  batch size table and finishing-pass copy).
- `lib/jobs.ts` holds status classifiers, `mergeJobView`, `appendLogLine`,
  `appendLogLines`, `classifyEventId`, `streamReconnectDelay`,
  `detectFinishedJobs`, `formatDuration`, `errorHint`
  (0.13), the list pagination helpers `JOB_PAGE_SIZE`, `jobIndex` and
  `jobWindowSize` (0.15), and the 0.15 OOM helpers `isOomError` and
  `lowerBatchSize` (mirrors `app/backend/job_errors.py` and the
  retry-lower route), the 0.15 row helpers `jobStageLabel`,
  `jobFailureReason` and `jobProgress` (with the `JobProgress` type
  re-exported by `api.ts`), plus the
  cancel confirmation copy `cancelJobCopy` and `cancelConfirmTitle`.
  `lib/grid.ts` holds the image grid window helpers `GRID_PAGE_SIZE`,
  `gridWindowSize` and `sameImageList` (`lib/grid.test.ts`).
  `lib/time.ts` holds `formatRelativeTime` / `formatAbsoluteDate` for
  dataset last activity (`lib/time.test.ts`).
  `lib/jobStream.ts` is the cursor-based SSE reconnect client (tested with a
  fake EventSource in `lib/jobStream.test.ts`) and `lib/useJobStream.ts`
  wires it and the log batching into the Jobs page.
- `lib/errors.ts` turns API/body errors into readable text; `lib/storage.ts`
  provides safe localStorage JSON helpers; `lib/latest.ts` provides the
  monotonic `LatestGate` used to discard stale async results.
- `lib/usePolling.ts` runs immediately and every interval, paused while
  `document.hidden`.
- `lib/setup.ts` holds the 0.11 pure helpers (`checkTone`, `formatBytes`,
  `isFirstRun`, `missingModelKeys`, `queryHint`, `setupInstructions`);
  `components/SetupChecklist.tsx` renders the preflight checks with their
  status chips and copyable install instructions (the webview has no
  external-link permission, so fixes are selectable text, never links).
- `lib/lifecycle.ts` holds the 0.12 pure helpers (`needsPrepConfirmation`,
  `deleteNameMatches`, `cleanupSummary`, `freedBytesMessage`, the area and
  cleanup labels); `components/ConfirmDialog.tsx` is the shared destructive-
  action dialog (focus trap + Escape, the Lightbox contract) - every
  destructive action in the app (cleanup, dataset delete, restore, prep
  confirms) shows counts/bytes and what happens to the files before it
  runs (0.12 data safety, docs/adr/0004).
- `lib/capabilities.ts` holds the 0.14 optional-sidecar helpers
  (`sidecarAvailable`, `downloadUnavailableNotice`,
  `enhanceUnavailableNotice`): only an explicit `false` from
  `GET /api/capabilities` disables a feature; null (loading or failed request)
  leaves it enabled so the backend's 503 copy is the fallback.
- `lib/update.ts` holds the 0.14 update helpers (`updateSummary`,
  `isDevBuild`): update-available, up-to-date, dev-build and error text for
  the About panel, without em/en dashes.
- First run: while the backend owns no config file and the models are
  missing, the Datasets page shows the setup checklist above the grid -
  dismissible (sticky `anima-studio:setup-dismissed`), resumable (state
  always comes from `/api/preflight`), never blocking manual navigation.
- The Train page gates Start on `/api/preflight` `train_ready` (the same
  gate POST /api/train enforces) with an Open Settings action, and seeds
  type/batch-size/default-preset from `/api/settings` on a fresh draft;
  the Download page fills rate/max-files and the query hint from
  settings. A saved draft always wins over the settings defaults.
- The App header polls `/api/jobs` and shows a running-job indicator (label,
  extra count, elapsed) linking to Jobs; transitions from active to terminal
  produce dismissible completion toasts. Nav buttons expose `aria-current`.
- The lightbox caption editor keeps only the latest caption fetch
  (`LatestGate` + abort), confirms before discarding unsaved edits, traps
  focus, restores focus on close, and updates the grid's caption state
  immediately after save (the empty string deletes the `.txt`; this makes
  validation stale).
- Design tokens are CSS custom properties in `index.css`; component classes
  (`btn`, `input`, `chip`, `chip-ok/warn/danger/accent`, `panel`) are the
  shared source of truth. `.progress-indeterminate` is the shared
  indeterminate progress-bar animation (reduced-motion safe). Inline color
  styles should be avoided in new UI.
- Shared feedback states live in `components/Feedback.tsx`: `LoadingState`
  (`role="status"`, default copy "Loading…") replaces ad-hoc loading text
  across pages and panels; `EmptyState`, `ErrorBox` and `ErrorBanner` stay
  the shared empty/error blocks. Contextual inline form errors keep their
  inline `role="alert"` placement. `.notice-warn` is the shared warning
  notice class used by the Download sidecar notice, the Train plan warnings
  and the Train readiness gate; `.notice-info` is the shared info notice
  class used by the Train help box.
- Accessibility (0.15): `components/fields.tsx` (`TextField`, `NumField`,
  `SelectField`) and the page forms associate labels via `useId` + `htmlFor`;
  other controls carry `aria-label`, and grouped radios use
  `role="radiogroup"` with an accessible name. `ConfirmDialog` focuses the
  least destructive action (Cancel), traps Tab/Shift+Tab, cancels on Escape
  or a backdrop click, restores focus on unmount and is the only
  confirmation path (no native confirm prompts): cleanup, dataset delete, restore,
  prep stages, job cancel, Lightbox caption discard and Train preset
  replace/delete. The Lightbox disables its view shortcuts while the discard
  confirmation is open. Dialogs are `role="dialog"` with `aria-modal` and a
  title label. `index.css` gives bare links/buttons a base focus-visible
  outline (shared `.btn`/`.input` keep their rings), and its reduced-motion
  block disables animations, transitions and smooth scrolling globally while
  the indeterminate progress bar stays a static full-width bar.
  `lib/contrast.test.ts` parses the design tokens from `index.css` and
  enforces WCAG 4.5:1 for all text tokens (fg, muted, accent, ok, warn,
  danger, including chip tones) on `bg`, `panel` and `panel2`; the structural
  `border`/`track` tokens are not used as text and are excluded from that
  rule. `lib/styles.test.ts` guards the reduced-motion, focus-visible and
  notice rules.

## Tests and checks

- `bunx tsc --noEmit`
- `bun run build`
- `bun test ./src` - pure helper tests in `lib/*.test.ts` (including
  `lib/capabilities.test.ts`, `lib/update.test.ts`,
  `lib/jobStream.test.ts`, `lib/contrast.test.ts` and `lib/styles.test.ts`),
  `api.test.ts`, and component/page DOM tests (`components/*.test.tsx`,
  `pages/*.test.tsx`). `bunfig.toml` preloads `src/test/setup.ts`, which
  registers happy-dom globals before Testing Library loads and calls
  `cleanup` after each test. `src/test/fakeApi.ts` holds the fixtures and
  fake `api`; each test file mocks `../api` with `mock.module` so no request
  reaches the network. The DOM tests cover the ConfirmDialog focus contract,
  Lightbox focus/shortcuts/discard flow and caption load/save, Settings form
  labels and tab order, Train preset confirmation dialogs, Download and
  PrepPanel labels, the shared field components and the Feedback states.
  Dev dependencies: `happy-dom`, `@happy-dom/global-registrator`,
  `@testing-library/react`, `@testing-library/dom`,
  `@testing-library/user-event`.

`tests/test_naming_parity.py` couples the frontend naming module to the Python
source of truth, so change both together.
