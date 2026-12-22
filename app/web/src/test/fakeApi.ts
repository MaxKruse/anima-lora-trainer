import { mock } from "bun:test";
import type {
  AboutView,
  Capabilities,
  Dataset,
  ImageEntry,
  ModelsHubView,
  ModelsView,
  PreflightView,
  SettingsEffective,
  SettingsView,
  StorageView,
  TrainDefaults,
  UpdateCheckView,
} from "../api";
import type { TrainPreset } from "../lib/train";

/** Fixtures for rendering pages without a backend. */
export function sampleSettings(): SettingsView {
  return {
    schema_version: 1,
    settings: {
      dataset_dir: null,
      models_dir: null,
      download: {
        rate_limit: 60,
        max_files: 1000,
        default_query_mode: "auto",
        rule34_api_key: "0123456789abcdef0123456789abcdef",
        rule34_user_id: "12345",
      },
      training: {
        default_type: "character",
        default_batch_size: 4,
        default_preset: null,
        default_steps_character: 1000,
        default_steps_style: 1600,
        default_steps_concept: 1000,
      },
      ui: { last_dataset: null, last_page: null },
    },
    resolved: {
      dataset_dir: "C:/Anima Studio/datasets",
      models_dir: "C:/Anima Studio/models",
    },
    config_path: "C:/Anima Studio/config.json",
    config_exists: true,
    config_error: null,
  };
}

export function samplePreflight(): PreflightView {
  return { checks: [], ready: true, train_ready: true, train_blockers: [] };
}

export function sampleModels(): ModelsView {
  return { models_dir: "C:/Anima Studio/models", files: [], downloading: false };
}

export function sampleHub(): ModelsHubView {
  return {
    repo: "circlestone-labs/Anima",
    reachable: true,
    error: null,
    files: [],
  };
}

export function sampleAbout(): AboutView {
  return {
    app_version: "1.0.0",
    engine_commit: "abc1234",
    python: "3.12.0",
    torch: {
      version: "2.5.0",
      cuda: "13.0",
      available: true,
      device: "cuda:0",
    },
    uv_lock: "0123456789abcdef0123456789abcdef",
    licenses: {
      app: "MIT",
      engine: "Apache-2.0",
      sidecars: "MIT",
      dir: "C:/Anima Studio/licenses",
      files: ["APP_LICENSE.txt"],
    },
  };
}

export function sampleUpdate(): UpdateCheckView {
  return {
    current_version: "1.0.0",
    latest_version: "1.0.0",
    update_available: false,
    url: "https://github.com/MaxKruse/anima-lora-trainer/releases/tag/v1.0.0",
    published_at: "2026-12-19T10:00:00Z",
    notes: null,
    checked_at: 1700000000,
    error: null,
  };
}

export function sampleDataset(patch: Partial<Dataset> = {}): Dataset {
  return {
    name: "demo",
    path: "C:/Anima Studio/datasets/demo",
    images: 2,
    captions: 2,
    tags: 0,
    validated: true,
    validation_stale: false,
    validation_stale_reason: null,
    validation: null,
    training_type: "character",
    loras: [],
    has_downloads: false,
    scratch: { frames: false, clustered: false },
    scratch_index: false,
    originals_available: false,
    last_activity: 1700000000,
    ...patch,
  };
}

export function sampleImage(patch: Partial<ImageEntry> = {}): ImageEntry {
  return {
    path: "img/0001.jpg",
    name: "0001.jpg",
    subfolder: "",
    width: 640,
    height: 480,
    size_bytes: 2048,
    has_caption: true,
    has_tags: false,
    ...patch,
  };
}

export function sampleDefaults(patch: Partial<TrainDefaults> = {}): TrainDefaults {
  return {
    network_dim: 8,
    alpha: 1,
    learning_rate: 0.0002,
    optimizer: "automagic3",
    scheduler: "constant",
    max_steps: 800,
    repeats: 10,
    phases: [{ steps: 800, learning_rate: 0.0002, scheduler: "constant" }],
    ...patch,
  };
}

export function sampleStorage(): StorageView {
  return {
    areas: {
      img: null,
      downloads: null,
      out_results: null,
      out_work: null,
      scratch: null,
      trash: null,
    },
    originals: null,
    total_bytes: 0,
    disk_free_bytes: 1000000,
  };
}

export function sampleCapabilities(): Capabilities {
  return {
    sidecars: { download: true, enhance: true },
    missing: [],
    sidecars_dir: "C:/app/bin",
  };
}

export function samplePreset(name: string): TrainPreset {
  return {
    name,
    type: "character",
    advanced: {
      network_dim: "",
      alpha: "",
      batch_size: "4",
      repeats: "",
      rebalance: true,
      vae_2d: true,
      compile: false,
      no_gradient_checkpointing: false,
      no_cache_latents: false,
    },
    stages: [
      {
        id: 1,
        max_steps: "",
        learning_rate: "",
        optimizer: "automagic3",
        scheduler: "constant",
        lr_warmup_steps: "",
        lr_decay_steps: "",
        lr_scheduler_num_cycles: "",
        lr_scheduler_power: "",
        lr_scheduler_timescale: "",
        lr_scheduler_min_lr_ratio: "",
      },
    ],
  };
}

interface TrainDefaultsParams {
  type: string;
  dataset?: string;
  batch_size?: number;
  max_steps?: number | null;
  learning_rate?: number | null;
}

/**
 * Fake `api` module shared by component tests. Tests override individual
 * mocks per case; nothing here touches the network.
 */
export const fakeApi = {
  settings: mock(async (): Promise<SettingsView> => sampleSettings()),
  saveSettings: mock(
    async (
      _patch: Partial<SettingsEffective>,
    ): Promise<SettingsView & { restart_required: string[] }> => ({
      ...sampleSettings(),
      restart_required: [],
    }),
  ),
  preflight: mock(async (): Promise<PreflightView> => samplePreflight()),
  models: mock(async (): Promise<ModelsView> => sampleModels()),
  modelsHub: mock(async (): Promise<ModelsHubView> => sampleHub()),
  about: mock(async (): Promise<AboutView> => sampleAbout()),
  updateCheck: mock(async (): Promise<UpdateCheckView> => sampleUpdate()),
  openUrl: mock(async (url: string) => ({ opened: url })),
  exportDiagnostics: mock(async () => ({
    path: "C:/Anima Studio/diagnostics.zip",
    bytes: 1234,
  })),
  startModelDownload: mock(async (_keys: string[] | null) => ({
    job_id: "job-model",
  })),
  datasets: mock(async (): Promise<Dataset[]> => [sampleDataset()]),
  dataset: mock(async (_name: string): Promise<Dataset> => sampleDataset()),
  datasetImages: mock(async (_name: string) => ({ images: [] as ImageEntry[] })),
  datasetStorage: mock(async (_name: string): Promise<StorageView> => sampleStorage()),
  datasetCaption: mock(
    async (
      _name: string,
      _path: string,
      _signal?: AbortSignal,
    ): Promise<{ caption: string | null }> => ({ caption: null }),
  ),
  saveCaption: mock(
    async (
      _name: string,
      _path: string,
      caption: string,
    ): Promise<{ caption: string | null }> => ({
      caption: caption.trim() === "" ? null : caption,
    }),
  ),
  fileUrl: (name: string, path: string) =>
    `/api/datasets/${encodeURIComponent(name)}/file?p=${encodeURIComponent(path)}`,
  presets: mock(async (): Promise<{ presets: TrainPreset[] }> => ({
    presets: [],
  })),
  savePresets: mock(
    async (presets: TrainPreset[]): Promise<{ presets: TrainPreset[] }> => ({
      presets,
    }),
  ),
  trainDefaults: mock(
    async (_params: TrainDefaultsParams): Promise<TrainDefaults> =>
      sampleDefaults(),
  ),
  capabilities: mock(async (): Promise<Capabilities> => sampleCapabilities()),
  startTrain: mock(async (_body: unknown) => ({ job_id: "job-train" })),
  startDownload: mock(async () => ({ job_id: "job-download" })),
  startPrep: mock(async () => ({ job_id: "job-prep", stages: [] })),
};
