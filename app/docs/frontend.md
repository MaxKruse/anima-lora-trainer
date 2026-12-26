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
  a retry box; later poll failures stay a transient banner. Cards are
  minimal: dataset name, image count and the shared `ValidationChip`. The
  **New dataset** button opens an inline name form; Create validates the name
  with `lib/naming.ts`, calls `POST /api/datasets`, opens the new `img/`
  folder so the user can add files, and reloads the grid. Empty state links
  to Download.
- **Dataset detail** (`pages/DatasetDetail.tsx`) - back button, dataset
  name, image count, `ValidationChip`, Validate, Train now, Open folder and
  the image grid + `Lightbox`. Validate derives the batch size from the
  dataset image count (`batchSizeAdvice`) and the type from
  `training_type`, then calls `POST /api/datasets/<name>/validate`. Train now
  is disabled until the dataset is validated and opens the Train page with
  the dataset preselected. Open folder opens the dataset root. The grid polls
  with the dataset status and resets its window when the dataset changes; an
  unchanged poll keeps the previous image array (`sameImageList` in
  `lib/grid.ts`). While polling, a 404 `dataset not found` replaces the
  content with a warning panel (`isDatasetMissingError`) and a Back to
  datasets button. The prep panel, storage/cleanup panel, LoRA list and
  validation report are intentionally not part of this page: the user
  manages files in the folder.
- **Download** (`pages/Download.tsx`) - only three inputs: dataset (an
  `<input list>` dropdown of existing datasets; typing a new name creates a
  new dataset), query and max files. The max-files default comes from
  settings unless a saved draft overrides it. Credentials and sidecar notices
  match the old behaviour: a missing rule34 key/user ID disables Start and
  links to Settings / the account options page; a missing download sidecar
  disables Start. The search-syntax panel documents `+` tags, `-tag`,
  `(a~b)`, wildcards, `user:uploader`, and rule34 meta tags such as
  `score:>500`, `sort:score`, `width:>=1024` and `id:>5000000`
  (`lib/rule34.ts`). Rate, parallel downloads, max pages, blocked tags,
  caption files and dry run are no longer user-facing; the request sends only
  `{dataset, query, max_files}` and the backend fills rate/max files from
  settings. A note explains that the post-download prep pipeline runs
  automatically. The draft persists in `anima-studio:download-draft`.
- **Train** (`pages/Train.tsx`) - dataset select (eligible datasets with
  images), type buttons (character / style / concept), optional LoRA name,
  and a read-only recommended plan. Batch size is chosen automatically:
  `batchSizeAdvice(images).preferred`, falling back to the settings
  `default_batch_size` for tiny datasets. The step budget comes from
  `GET /api/defaults` (clamped to 600 to 2000 steps) and `lib/train.ts`
  `buildTrainPlan` splits it into an AdamW cosine base stage (total minus 50
  steps, recommended LR, `lr_warmup_steps = round(2% of base steps)`) and an
  Automagic5 finishing pass of exactly 50 steps at the 1.5x recommended LR.
  Start sends both stages with explicit steps, LRs and warmup. Only the name
  is validated client-side; Start is disabled until the dataset is validated
  and the readiness gate (`/api/preflight` `train_ready`) passes. Presets, the
  stage editor, scheduler/optimizer selects and advanced parameters are gone:
  the page has no hyperparameter controls and only shows the plan that will
  run (dataset, type and name are the only inputs). The draft persists only
  `{dataset, type, name}` in
  `anima-studio:train-draft`.
- **Jobs** (`pages/Jobs.tsx`) - polls `GET /api/jobs?include_curves=false`
  every 2s and renders one panel per job with status, elapsed time, stage
  label, progress bar/percent, a short failure reason plus `errorHint`, and
  actions: Open folder (for dataset jobs; `out/` for training, dataset root
  otherwise), Cancel (through `ConfirmDialog` with kind-specific copy from
  `lib/jobs.ts`) and Retry with a lower batch size for failed OOM training
  jobs (`isOomError` / `lowerBatchSize`). There is no log pane, curve
  sparkline, expandable detail or SSE stream in the page; the backend SSE/log
  routes remain part of the frozen API. The list renders 50-row pages with
  Show more (`lib/jobs.ts` `JOB_PAGE_SIZE` / `jobWindowSize`).
- **Settings** (`pages/Settings.tsx`) - the setup checklist (shared
  `components/SetupChecklist.tsx`), dataset/models folder settings with
  resolved paths and the restart notice, the base model manager (per-file
  state + expected sizes, download-missing, re-check), Download defaults
  (rule34 API key/user ID fields with key-setup steps and the account
  options button; rate limit, max files and query mode are not user-editable
  here), training defaults (default type and per-mode step budgets at bs=4;
  batch size is picked automatically), and the About panel with the
  diagnostics export button, update notice and licenses. Saving PUTs only
  the changed top-level keys and surfaces `restart_required`. The existing
  backend settings keys for download rate/max files/query mode and
  `default_batch_size` remain in `config.json` and are preserved even though
  the form no longer edits them.

## Shared behavior

- `components/ValidationChip.tsx` + `lib/validation.ts` (`validationStatus`,
  `staleReasonText`, `isDatasetMissingError`) are the single source of
  validation wording/tone. Stale reasons from the backend
  (`validation_stale_reason`: moved / changed / invalid / unreadable) pick
  the copy: moved says the dataset folder moved since validation, changed
  says the dataset changed, invalid/legacy says the marker is unusable or
  predates fingerprinting. The chip stays `chip-warn` with a moved/changed
  label and its title carries the same copy.
- `lib/naming.ts` mirrors `scripts/naming.py` (`isValidLoraName`,
  `isValidRunLabel`, `isValidDatasetName`, `freeLabel`, `deriveLoraName`).
- `lib/train.ts` holds `clampTotalSteps`, `buildTrainPlan` (AdamW base +
  fixed 50-step Automagic5 finish, 2% warmup, recommended LRs),
  `validateTrainInput` and `buildTrainRequest`; `lib/trainGuidance.ts` holds
  `recommendedLearningRate`, `batchSizeAdvice`, `defaultTotalSteps`, the
  batch size rules and the LR/step constants.
- `lib/jobs.ts` holds `jobWindowSize`, `JOB_PAGE_SIZE`, status classifiers,
  `detectFinishedJobs`, `formatDuration`, `errorHint`, `jobStageLabel`,
  `jobFailureReason`, `jobProgress` (with the `JobProgress` type re-exported
  by `api.ts`), `cancelJobCopy`, `cancelConfirmTitle`, `isOomError` and
  `lowerBatchSize`. `lib/grid.ts` holds `GRID_PAGE_SIZE`, `gridWindowSize`
  and `sameImageList`.
- `lib/errors.ts` turns API/body errors into readable text; `lib/storage.ts`
  provides safe localStorage JSON helpers; `lib/latest.ts` provides the
  monotonic `LatestGate` used to discard stale async results;
  `lib/usePolling.ts` runs immediately and every interval, paused while
  `document.hidden`.
- `lib/setup.ts` holds `checkTone`, `formatBytes`, `isFirstRun`,
  `missingModelKeys`, `queryHint` and `setupInstructions`;
  `components/SetupChecklist.tsx` renders preflight checks with status chips
  and copyable fix instructions (no external links in the webview).
- `lib/capabilities.ts` holds `sidecarAvailable`, `downloadUnavailableNotice`
  and `enhanceUnavailableNotice`: only an explicit `false` from
  `GET /api/capabilities` disables a feature; loading/failure leaves it
  enabled.
- `lib/update.ts` holds `updateSummary` and `isDevBuild` for the About panel.
- First run: while the backend owns no config file and the models are
  missing, the Datasets page shows the setup checklist above the grid -
  dismissible (sticky `anima-studio:setup-dismissed`), resumable (state
  always comes from `/api/preflight`), never blocking manual navigation.
  The App header polls `/api/jobs` and shows a running-job indicator linking
  to Jobs; active-to-terminal transitions produce dismissible completion
  toasts. Nav buttons expose `aria-current`.
- The lightbox caption editor keeps only the latest caption fetch
  (`LatestGate` + abort), confirms before discarding unsaved edits, traps
  focus, restores focus on close, and updates the grid's caption state
  immediately after save (the empty string deletes the `.txt`; this makes
  validation stale).
- Design tokens are CSS custom properties in `index.css`; component classes
  (`btn`, `input`, `chip`, `chip-ok/warn/danger/accent`, `panel`, notices)
  are the shared source of truth. `.progress-indeterminate` is the shared
  indeterminate progress-bar animation (reduced-motion safe). Inline color
  styles are avoided in UI code.
- Shared feedback states live in `components/Feedback.tsx`: `LoadingState`
  (`role="status"`), `EmptyState`, `ErrorBox` and `ErrorBanner`.
  `.notice-warn` and `.notice-info` are the shared notice classes.
- Accessibility: `components/fields.tsx` (`TextField`, `NumField`,
  `SelectField`) associates labels via `useId` + `htmlFor`; other controls
  carry `aria-label`, and grouped type buttons use `aria-pressed`.
  `ConfirmDialog` focuses the least destructive action (Cancel), traps
  Tab/Shift+Tab, cancels on Escape or a backdrop click, restores focus on
  unmount and is the only confirmation path (job cancel and Lightbox caption
  discard). Dialogs are `role="dialog"` with `aria-modal` and
  a title label. `index.css` gives bare links/buttons a base focus-visible
  outline and its reduced-motion block disables animations, transitions and
  smooth scrolling globally while the indeterminate progress bar stays a
  static full-width bar. `lib/contrast.test.ts` and `lib/styles.test.ts`
  guard the design tokens and stylesheet rules.

## Tests and checks

- `bunx tsc --noEmit`
- `bun run build`
- `bun test ./src` - pure helper tests in `lib/*.test.ts`, `api.test.ts`,
  and component/page DOM tests (`components/*.test.tsx`,
  `pages/*.test.tsx`). `bunfig.toml` preloads `src/test/setup.ts`, which
  registers happy-dom globals before Testing Library loads and calls
  `cleanup` after each test. `src/test/fakeApi.ts` holds the fixtures and
  fake `api`; each test file mocks `../api` with `mock.module` so no request
  reaches the network. DOM tests cover the ConfirmDialog focus contract,
  Lightbox focus/shortcuts/discard flow and caption load/save, shared field
  components and feedback states, Dataset creation and detail actions,
  Download request shape/guidance, Train plan and Start payload, Jobs
  progress/cancel/retry actions, and Settings form labels and save patch.
  Dev dependencies: `happy-dom`, `@happy-dom/global-registrator`,
  `@testing-library/react`, `@testing-library/dom`,
  `@testing-library/user-event`.

`tests/test_naming_parity.py` couples the frontend naming module to the Python
source of truth, so change both together.
