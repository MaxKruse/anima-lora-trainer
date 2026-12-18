import { ApiError } from "./lib/errors";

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

export interface Dataset {
  name: string;
  path: string;
  images: number;
  captions: number;
  tags: number;
  validated: boolean;
  validation_stale: boolean;
  validation: ValidationMarker | null;
  training_type: string | null;
  loras: Lora[];
  chart: string | null;
  has_downloads: boolean;
  scratch: { frames: boolean; clustered: boolean };
  scratch_index: boolean;
}

// Same-origin in production (backend serves dist/); the Vite dev server
// proxies /api to the backend, so no base prefix is needed in either mode.
async function get<T>(path: string): Promise<T> {
  const res = await fetch(`/api${path}`);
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
  log_tail: string[];
  event_count: number;
  chain?: JobChain | null;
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
    min_lr_ratio?: number;
    num_cycles?: number;
    init_from_previous?: boolean;
  }[];
  concept_budgets?: Record<string, number>;
}

export type StrategyId = "constant" | "cosine-floor" | "cosine-restarts";

/** One A/B/C... run of a training plan. The backend resolves these into a
 *  one-element phase list (an A/B comparison run is single-phase). */
export interface RunSpec {
  label?: string | null;
  optimizer?: string | null;
  scheduler?: string | null;
  max_steps?: number | null;
  learning_rate?: number | null;
  strategy?: StrategyId | null;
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
  /** A/B/C... comparison runs; only sent when there are 2+ runs. */
  runs: RunSpec[];
  // Flat single-run fields; used when `runs` is empty (a single run).
  lr?: number | null;
  max_steps?: number | null;
  optimizer?: string | null;
  scheduler?: string | null;
  strategy?: StrategyId | null;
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

export const api = {
  datasets: () => get<Dataset[]>("/datasets"),
  dataset: (name: string) => get<Dataset>(`/datasets/${encodeURIComponent(name)}`),
  datasetImages: (name: string) =>
    get<{ images: ImageEntry[] }>(`/datasets/${encodeURIComponent(name)}/images`),
  datasetCaption: (name: string, p: string) =>
    get<{ caption: string | null }>(
      `/datasets/${encodeURIComponent(name)}/caption?p=${encodeURIComponent(p)}`,
    ),
  saveCaption: (name: string, p: string, caption: string) =>
    post<{ caption: string | null }>(
      `/datasets/${encodeURIComponent(name)}/caption?p=${encodeURIComponent(p)}`,
      { caption },
    ),
  validate: (
    name: string,
    body: { training_type: string; batch_size?: number; strategy?: string | null },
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
    strategy?: string | null;
    optimizer?: string | null;
    max_steps?: number | null;
    learning_rate?: number | null;
    scheduler?: string | null;
    single_phase?: boolean;
  }) => {
    const qs = new URLSearchParams();
    qs.set("type", params.type);
    if (params.dataset) qs.set("dataset", params.dataset);
    if (params.batch_size !== undefined && params.batch_size !== null)
      qs.set("batch_size", String(params.batch_size));
    if (params.strategy) qs.set("strategy", params.strategy);
    if (params.optimizer) qs.set("optimizer", params.optimizer);
    if (params.max_steps !== undefined && params.max_steps !== null)
      qs.set("max_steps", String(params.max_steps));
    if (params.learning_rate !== undefined && params.learning_rate !== null)
      qs.set("learning_rate", String(params.learning_rate));
    if (params.scheduler) qs.set("scheduler", params.scheduler);
    if (params.single_phase) qs.set("single_phase", "true");
    return get<TrainDefaults>(`/defaults?${qs.toString()}`);
  },
  startDownload: (body: DownloadRequest) => post<{ job_id: string }>("/download", body),
  openFolder: (name: string) =>
    post<{ opened: string }>(`/datasets/${encodeURIComponent(name)}/open`, {}),
  startPrep: (body: PrepRequest) =>
    post<{ job_id: string; stages: string[] }>("/prep", body),
  jobs: () => get<JobView[]>("/jobs"),
  cancelJob: (id: string) => post<{ cancelled: boolean }>(`/jobs/${encodeURIComponent(id)}/cancel`, {}),
  jobStreamUrl: (id: string, after?: number) =>
    after !== undefined
      ? `/api/jobs/${encodeURIComponent(id)}/stream?after=${after}`
      : `/api/jobs/${encodeURIComponent(id)}/stream`,
  // File URLs are assembled, not fetched: <img src> / <a href> consume them.
  fileUrl: (name: string, p: string) =>
    `/api/datasets/${encodeURIComponent(name)}/file?p=${encodeURIComponent(p)}`,
};
