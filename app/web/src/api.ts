import { ApiError } from "./lib/errors";
import type { JobProgress } from "./lib/jobs";
import type { TrainPreset } from "./lib/train";
import type { UpdateCheckView } from "./lib/update";
export type { JobProgress };
export type { UpdateCheckView };

export interface Lora {
  name: string;
  file: string;
  path: string;
  chart: string | null;
  config: string | null;
  training_type: string | null;
  is_checkpoint: boolean;
  size_mb: number;
  modified: number;
}

export interface ImageEntry {
  path: string; // relative to the dataset root, e.g. img/0001.jpg
  name: string;
  subfolder: string;
  width: number | null;
  height: number | null;
  size_bytes: number;
  has_caption: boolean;
  has_tags: boolean;
}

export interface ValidationMarker {
  dataset: string;
  validated_at: string;
  /** Absent on markers written before dataset fingerprinting landed. */
  fingerprint?: string;
  total_images: number;
  total_captions: number;
  tags_count: number;
  tags_covered: boolean;
  num_subsets: number;
  subsets: { folder: string; images: number; captions: number }[];
  params: { max_steps: number; batch_size: number };
  warnings: string[];
}

/** Why an existing validation marker no longer matches its dataset. */
export type ValidationStaleReason = "moved" | "changed" | "invalid" | "unreadable";

export interface Dataset {
  name: string;
  path: string;
  images: number;
  captions: number;
  tags: number;
  validated: boolean;
  validation_stale: boolean;
  /** Present only while stale; null when validated or never validated. */
  validation_stale_reason?: ValidationStaleReason | null;
  validation: ValidationMarker | null;
  training_type: string | null;
  loras: Lora[];
  has_downloads: boolean;
  scratch: { frames: boolean; clustered: boolean };
  scratch_index: boolean;
  /** Crop-sweep originals in .scratch/fullres (the restore path). */
  originals_available: boolean;
  /** Newest meaningful change in the dataset (epoch seconds). */
  last_activity?: number | null;
}

// Same-origin in production (backend serves dist/); the Vite dev server
// proxies /api to the backend, so no base prefix is needed in either mode.
async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(`/api${path}`, signal ? { signal } : undefined);
  if (!res.ok) throw new ApiError(res.status, await res.text());
  return res.json() as Promise<T>;
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`/api${path}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new ApiError(res.status, await res.text());
  return res.json() as Promise<T>;
}

async function put<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`/api${path}`, {
    method: "PUT",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new ApiError(res.status, await res.text());
  return res.json() as Promise<T>;
}

async function del<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`/api${path}`, {
    method: "DELETE",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new ApiError(res.status, await res.text());
  return res.json() as Promise<T>;
}

export interface JobRun {
  name: string;
  status: string;
  phase: number;
  phase_count: number;
  step: number;
  total: number;
  avg_loss: number | null;
  updated: number;
  work_dir: string;
}

export interface JobChain {
  id: string;
  stages: string[];
  index: number;
  error: string | null;
}

export type JobRequest = Partial<TrainRequest>;

export interface JobView {
  id: string;
  kind: string;
  label: string;
  dataset: string;
  training_type: string;
  status: string; // starting|running|completed|failed|cancelled
  started_at: number;
  finished_at: number | null;
  runs: JobRun[];
  loss: [number, number][];
  lr: [number, number][];
  exit_code: number | null;
  error: string | null;
  disk_job: boolean;
  event_count: number;
  chain?: JobChain | null;
  /** Saved training request (train jobs only; absent on old records). */
  request?: JobRequest | null;
  /** Latest parsed base-model download progress (models jobs only). */
  progress?: JobProgress | null;
}

export interface RetryLowerResult {
  job_id: string;
  batch_size: number;
  previous_batch_size: number;
}

export interface TrainDefaults {
  network_dim: number;
  alpha: number;
  learning_rate: number;
  optimizer: string;
  scheduler: string | null;
  max_steps: number | null;
  repeats: number | null;
  phases: {
    steps: number;
    learning_rate: number;
    scheduler: string;
  }[];
}

/** One continuation stage of a staged training plan. */
export type OptimizerName =
  | "automagic3"
  | "automagic5"
  | "autolithium"
  | "adamw"
  | "adamw8bit";
export type SchedulerName =
  | "constant"
  | "constant_with_warmup"
  | "linear"
  | "cosine"
  | "cosine_with_restarts"
  | "polynomial"
  | "inverse_sqrt"
  | "cosine_with_min_lr"
  | "warmup_stable_decay";

export interface StageSpec {
  max_steps?: number | null;
  learning_rate?: number | null;
  optimizer?: OptimizerName;
  scheduler?: SchedulerName;
  lr_warmup_steps?: number | null;
  lr_decay_steps?: number | null;
  lr_scheduler_num_cycles?: number | null;
  lr_scheduler_power?: number | null;
  lr_scheduler_timescale?: number | null;
  lr_scheduler_min_lr_ratio?: number | null;
}

export interface TrainRequest {
  dataset: string;
  type: "character" | "style" | "concept";
  name?: string | null;
  network_dim?: number | null;
  alpha?: number | null;
  batch_size?: number | null;
  repeats?: number | null;
  rebalance?: boolean | null;
  vae_2d?: boolean | null;
  compile?: boolean | null;
  no_gradient_checkpointing?: boolean;
  no_cache_latents?: boolean;
  /** Plan-level legacy optimizer; stages carry their own optimizer. */
  optimizer?: OptimizerName | null;
  /** Sequential continuation stages; only sent when there are 2+ stages. */
  stages: StageSpec[];
  // Flat single-stage fields; used when `stages` is empty.
  lr?: number | null;
  max_steps?: number | null;
}

export interface DownloadRequest {
  dataset: string;
  query: string;
  per_minute?: number;
  parallel?: number;
  max_pages?: number;
  max_files?: number;
  blocked_tags?: string[];
  caption_file?: boolean;
  dryrun?: boolean;
}

export interface PrepRequest {
  dataset: string;
  stages: string[];
  dedupe_target?: "downloads" | "img";
  dedupe_apply?: boolean;
  cluster_target?: number;
  seed?: number;
}

// Optional sidecar capabilities (0.14): the backend is the source of truth
// for whether this build includes the download/enhance sidecars.
export type SidecarComponent = "download" | "enhance";

export interface Capabilities {
  sidecars: Record<SidecarComponent, boolean>;
  missing: SidecarComponent[];
  sidecars_dir: string;
}

// ── Settings / setup / models / about (0.11) ────────────────────────────

export type QueryMode = "auto" | "user" | "query" | "file";
export type TrainTypeSetting = "character" | "style" | "concept";

export interface SettingsEffective {
  dataset_dir: string | null;
  models_dir: string | null;
  download: {
    rate_limit: number;
    max_files: number;
    default_query_mode: QueryMode;
    rule34_api_key: string | null;
    rule34_user_id: string | null;
  };
  training: {
    default_type: TrainTypeSetting;
    default_batch_size: number;
    default_preset: string | null;
    default_steps_character: number;
    default_steps_style: number;
    default_steps_concept: number;
  };
  ui: { last_dataset: string | null; last_page: string | null };
}

export interface SettingsView {
  schema_version: number;
  settings: SettingsEffective;
  /** What the backend actually uses right now (absolute paths). */
  resolved: { dataset_dir: string; models_dir: string };
  config_path: string | null;
  config_exists: boolean;
  config_error: string | null;
}

export type CheckStatus = "ok" | "warning" | "blocking";

export interface PreflightCheck {
  id: string;
  label: string;
  status: CheckStatus;
  detail: string;
  action: string | null;
  action_label: string | null;
}

export interface PreflightView {
  checks: PreflightCheck[];
  ready: boolean;
  train_ready: boolean;
  train_blockers: {
    id: string;
    label: string;
    detail: string;
    action: string | null;
  }[];
}

export interface ModelFile {
  key: string;
  label: string;
  path: string;
  exists: boolean;
  size_bytes: number;
  state: "present" | "incomplete" | "missing";
}

export interface ModelsView {
  models_dir: string;
  files: ModelFile[];
  downloading: boolean;
}

export interface ModelsHubView {
  repo: string;
  reachable: boolean;
  error: string | null;
  files: { key: string; label: string; size: number | null; sha256: string | null }[];
}

export interface AboutLicenses {
  app: string;
  engine: string;
  sidecars: string;
  dir: string;
  files: string[];
}

export interface AboutView {
  app_version: string;
  engine_commit: string | null;
  python: string;
  torch: {
    version: string;
    cuda: string | null;
    available: boolean;
    device?: string;
  } | null;
  uv_lock: string | null;
  licenses: AboutLicenses;
}

// ── Storage, cleanup and dataset lifecycle (0.12) ────────────────────────

export interface AreaStats {
  bytes: number;
  files: number;
}

export interface StorageAreas {
  img: AreaStats | null;
  downloads: AreaStats | null;
  out_results: AreaStats | null;
  out_work: AreaStats | null;
  scratch: AreaStats | null;
  trash: AreaStats | null;
}

export interface StorageView {
  areas: StorageAreas;
  /** The crop-sweep originals in .scratch/fullres (the restore path). */
  originals: AreaStats | null;
  total_bytes: number;
  disk_free_bytes: number;
}

export type CleanupTarget =
  | "downloads"
  | "scratch"
  | "checkpoints"
  | "work"
  | "all-work";

export interface CleanupRun {
  dir: string;
  status: string | null;
  finished: boolean;
  bytes: number;
  files: number;
}

export interface CleanupPlan {
  target: CleanupTarget;
  exists: boolean;
  files: number;
  bytes: number;
  warnings: string[];
  blocked: string | null;
  /** Per-run work dirs (work / all-work targets only). */
  runs: CleanupRun[] | null;
}

export interface CleanupResult {
  target: CleanupTarget;
  freed_bytes: number;
  files_removed: number;
}

export interface DeletePlan {
  name: string;
  bytes: number;
  areas: StorageAreas;
  disk_free_bytes: number;
  /** Job records referencing the dataset; they are dropped with it. */
  jobs: number;
  blocked: string | null;
  trash_dir: string;
}

export interface DeleteResult {
  deleted: string;
  trash_dir: string;
  bytes: number;
  jobs_removed: number;
}

export interface DedupePlan {
  drops: number;
  bytes: number;
  trash_dir: string;
}

export interface RestoreResult {
  restored: number;
  trashed: number;
}

export const api = {
  datasets: () => get<Dataset[]>("/datasets"),
  dataset: (name: string) => get<Dataset>(`/datasets/${encodeURIComponent(name)}`),
  datasetImages: (name: string) =>
    get<{ images: ImageEntry[] }>(`/datasets/${encodeURIComponent(name)}/images`),
  datasetCaption: (name: string, p: string, signal?: AbortSignal) =>
    get<{ caption: string | null }>(
      `/datasets/${encodeURIComponent(name)}/caption?p=${encodeURIComponent(p)}`,
      signal,
    ),
  saveCaption: (name: string, p: string, caption: string) =>
    post<{ caption: string | null }>(
      `/datasets/${encodeURIComponent(name)}/caption?p=${encodeURIComponent(p)}`,
      { caption },
    ),
  validate: (
    name: string,
    body: { training_type: string; batch_size?: number },
  ) =>
    post<{ valid: boolean; warnings: string[]; validation: ValidationMarker | null }>(
      `/datasets/${encodeURIComponent(name)}/validate`,
      body,
    ),
  startTrain: (body: TrainRequest) => post<{ job_id: string }>("/train", body),
  trainDefaults: (params: {
    type: string;
    dataset?: string;
    batch_size?: number;
    max_steps?: number | null;
    learning_rate?: number | null;
  }) => {
    const qs = new URLSearchParams();
    qs.set("type", params.type);
    if (params.dataset) qs.set("dataset", params.dataset);
    if (params.batch_size !== undefined && params.batch_size !== null)
      qs.set("batch_size", String(params.batch_size));
    if (params.max_steps !== undefined && params.max_steps !== null)
      qs.set("max_steps", String(params.max_steps));
    if (params.learning_rate !== undefined && params.learning_rate !== null)
      qs.set("learning_rate", String(params.learning_rate));
    return get<TrainDefaults>(`/defaults?${qs.toString()}`);
  },
  startDownload: (body: DownloadRequest) => post<{ job_id: string }>("/download", body),
  openFolder: (name: string, p?: string) =>
    post<{ opened: string }>(
      `/datasets/${encodeURIComponent(name)}/open${p ? `?p=${encodeURIComponent(p)}` : ""}`,
      {},
    ),
  startPrep: (body: PrepRequest) =>
    post<{ job_id: string; stages: string[] }>("/prep", body),
  datasetStorage: (name: string) =>
    get<StorageView>(`/datasets/${encodeURIComponent(name)}/storage`),
  cleanupPlan: (name: string, target: CleanupTarget) =>
    get<CleanupPlan>(
      `/datasets/${encodeURIComponent(name)}/cleanup-plan?target=${encodeURIComponent(target)}`,
    ),
  runCleanup: (name: string, target: CleanupTarget) =>
    post<CleanupResult>(`/datasets/${encodeURIComponent(name)}/cleanup`, { target }),
  deletePlan: (name: string) =>
    get<DeletePlan>(`/datasets/${encodeURIComponent(name)}/delete-plan`),
  deleteDataset: (name: string, confirmName: string) =>
    del<DeleteResult>(`/datasets/${encodeURIComponent(name)}`, {
      confirm_name: confirmName,
    }),
  restoreOriginals: (name: string) =>
    post<RestoreResult>(`/datasets/${encodeURIComponent(name)}/restore-originals`, {}),
  dedupePlan: (name: string, target: "downloads" | "img") =>
    get<DedupePlan>(
      `/datasets/${encodeURIComponent(name)}/dedupe-plan?target=${encodeURIComponent(target)}`,
    ),
  jobs: () => get<JobView[]>("/jobs?include_curves=false"),
  cancelJob: (id: string) => post<{ cancelled: boolean }>(`/jobs/${encodeURIComponent(id)}/cancel`, {}),
  retryLowerBatch: (id: string) =>
    post<RetryLowerResult>(`/jobs/${encodeURIComponent(id)}/retry-lower`, {}),
  jobLog: (id: string, tail?: number) =>
    get<{ lines: string[]; source: string; missing?: boolean }>(
      `/jobs/${encodeURIComponent(id)}/log${tail !== undefined ? `?tail=${tail}` : ""}`,
    ),
  settings: () => get<SettingsView>("/settings"),
  saveSettings: (body: Partial<SettingsEffective>) =>
    put<SettingsView & { restart_required: string[] }>("/settings", body),
  // Training presets live on the backend since 0.13 (localStorage was
  // lost with the WebView profile); PUT replaces the whole list.
  presets: () => get<{ presets: TrainPreset[] }>("/presets"),
  savePresets: (presets: TrainPreset[]) =>
    put<{ presets: TrainPreset[] }>("/presets", { presets }),
  preflight: () => get<PreflightView>("/preflight"),
  capabilities: () => get<Capabilities>("/capabilities"),
  exportDiagnostics: () =>
    post<{ path: string; bytes: number }>("/diagnostics/export", {}),
  models: () => get<ModelsView>("/models"),
  modelsHub: () => get<ModelsHubView>("/models/hub"),
  startModelDownload: (keys: string[] | null) =>
    post<{ job_id: string }>("/models/download", { keys }),
  about: () => get<AboutView>("/about"),
  updateCheck: () => get<UpdateCheckView>("/update-check"),
  openUrl: (url: string) => post<{ opened: string }>("/open-url", { url }),
  jobStreamUrl: (id: string, after?: number) =>
    after !== undefined
      ? `/api/jobs/${encodeURIComponent(id)}/stream?after=${after}`
      : `/api/jobs/${encodeURIComponent(id)}/stream`,
  // File URLs are assembled, not fetched: <img src> / <a href> consume them.
  fileUrl: (name: string, p: string) =>
    `/api/datasets/${encodeURIComponent(name)}/file?p=${encodeURIComponent(p)}`,
};
