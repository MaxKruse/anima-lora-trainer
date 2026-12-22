import type {
  OptimizerName,
  SchedulerName,
  StageSpec,
  TrainDefaults,
  TrainRequest,
} from "../api";
import { isValidLoraName } from "./naming";

export type TrainType = TrainRequest["type"];

export type TrainOptimizer = OptimizerName;

export type SchedulerField =
  | "lr_warmup_steps"
  | "lr_decay_steps"
  | "lr_scheduler_num_cycles"
  | "lr_scheduler_power"
  | "lr_scheduler_timescale"
  | "lr_scheduler_min_lr_ratio";

export const SCHEDULER_OPTIONS: { value: SchedulerName; label: string }[] = [
  { value: "constant", label: "constant" },
  { value: "constant_with_warmup", label: "constant_with_warmup" },
  { value: "linear", label: "linear" },
  { value: "cosine", label: "cosine" },
  { value: "cosine_with_restarts", label: "cosine_with_restarts" },
  { value: "polynomial", label: "polynomial" },
  { value: "inverse_sqrt", label: "inverse_sqrt" },
  { value: "cosine_with_min_lr", label: "cosine_with_min_lr" },
  { value: "warmup_stable_decay", label: "warmup_stable_decay" },
];

export const OPTIMIZER_OPTIONS: { value: TrainOptimizer; label: string }[] = [
  { value: "automagic3", label: "automagic3" },
  { value: "automagic5", label: "automagic5 (experimental)" },
  { value: "autolithium", label: "AutoLithium (auto 2-phase)" },
  { value: "adamw", label: "adamw" },
  { value: "adamw8bit", label: "adamw8bit" },
];

const SCHEDULER_PARAMS: Record<SchedulerName, SchedulerField[]> = {
  constant: [],
  constant_with_warmup: ["lr_warmup_steps"],
  linear: ["lr_warmup_steps"],
  cosine: ["lr_warmup_steps"],
  cosine_with_restarts: ["lr_warmup_steps", "lr_scheduler_num_cycles"],
  polynomial: ["lr_warmup_steps", "lr_scheduler_power"],
  inverse_sqrt: ["lr_warmup_steps", "lr_scheduler_timescale"],
  cosine_with_min_lr: [
    "lr_warmup_steps",
    "lr_scheduler_num_cycles",
    "lr_scheduler_min_lr_ratio",
  ],
  warmup_stable_decay: [
    "lr_warmup_steps",
    "lr_decay_steps",
    "lr_scheduler_num_cycles",
    "lr_scheduler_min_lr_ratio",
  ],
};

export const SCHEDULER_FIELD_LABELS: Record<SchedulerField, string> = {
  lr_warmup_steps: "warmup steps",
  lr_decay_steps: "decay steps",
  lr_scheduler_num_cycles: "cycles",
  lr_scheduler_power: "power",
  lr_scheduler_timescale: "timescale",
  lr_scheduler_min_lr_ratio: "min LR ratio",
};

export const schedulerFields = (scheduler: SchedulerName): SchedulerField[] =>
  SCHEDULER_PARAMS[scheduler] ?? [];

export const isSelfAdaptiveOptimizer = (optimizer: TrainOptimizer): boolean =>
  optimizer === "automagic3" ||
  optimizer === "automagic5" ||
  optimizer === "autolithium";

const OPTIMIZER_LABELS: Record<TrainOptimizer, string> = {
  automagic3: "Automagic3",
  automagic5: "Automagic5",
  autolithium: "AutoLithium",
  adamw: "AdamW",
  adamw8bit: "AdamW8bit",
};

export const isTrainOptimizer = (value: unknown): value is TrainOptimizer =>
  typeof value === "string" &&
  (OPTIMIZER_OPTIONS as { value: string }[]).some((o) => o.value === value);

export const isSchedulerName = (value: unknown): value is SchedulerName =>
  typeof value === "string" &&
  (SCHEDULER_OPTIONS as { value: string }[]).some((s) => s.value === value);

export interface StageDraft {
  id: number;
  max_steps: string;
  learning_rate: string;
  optimizer: TrainOptimizer;
  scheduler: SchedulerName;
  lr_warmup_steps: string;
  lr_decay_steps: string;
  lr_scheduler_num_cycles: string;
  lr_scheduler_power: string;
  lr_scheduler_timescale: string;
  lr_scheduler_min_lr_ratio: string;
}

export interface AdvancedDraft {
  network_dim: string;
  alpha: string;
  batch_size: string;
  repeats: string;
  rebalance: boolean;
  vae_2d: boolean;
  compile: boolean;
  no_gradient_checkpointing: boolean;
  no_cache_latents: boolean;
}

/** A saved stage setup: type + stages + plan-level advanced params. */
export interface TrainPreset {
  name: string;
  type: TrainType;
  advanced: AdvancedDraft;
  stages: StageDraft[];
}

let nextStageId = 1;

export const makeStage = (patch: Partial<StageDraft> = {}): StageDraft => ({
  id: nextStageId++,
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
  ...patch,
});

/** A copy with a fresh id - restored preset stages must not collide. */
export const cloneStage = (stage: StageDraft): StageDraft => ({
  ...stage,
  id: nextStageId++,
});

export interface LegacyStage {
  max_steps?: unknown;
  learning_rate?: unknown;
  optimizer?: unknown;
  scheduler?: unknown;
  lr_warmup_steps?: unknown;
  lr_decay_steps?: unknown;
  lr_scheduler_num_cycles?: unknown;
  lr_scheduler_power?: unknown;
  lr_scheduler_timescale?: unknown;
  lr_scheduler_min_lr_ratio?: unknown;
}

const draftField = (stage: Record<string, unknown>, field: string): string =>
  String(stage[field] ?? "");

/**
 * Convert stored stage/run entries (any age) into fresh stage drafts. The
 * legacy plan-level optimizer, when present, becomes the stage optimizer.
 */
export const draftStages = (
  raw: unknown,
  legacyOptimizer: TrainOptimizer = "automagic3",
): StageDraft[] => {
  if (!Array.isArray(raw)) return [];
  return raw.map((item) => {
    const stage = (item && typeof item === "object" ? item : {}) as Record<
      string,
      unknown
    >;
    const optimizer = isTrainOptimizer(stage.optimizer)
      ? stage.optimizer
      : legacyOptimizer;
    const scheduler = isSchedulerName(stage.scheduler)
      ? stage.scheduler
      : "constant";
    return makeStage({
      max_steps: draftField(stage, "max_steps"),
      learning_rate: draftField(stage, "learning_rate"),
      optimizer,
      scheduler: isSelfAdaptiveOptimizer(optimizer) ? "constant" : scheduler,
      lr_warmup_steps: draftField(stage, "lr_warmup_steps"),
      lr_decay_steps: draftField(stage, "lr_decay_steps"),
      lr_scheduler_num_cycles: draftField(stage, "lr_scheduler_num_cycles"),
      lr_scheduler_power: draftField(stage, "lr_scheduler_power"),
      lr_scheduler_timescale: draftField(stage, "lr_scheduler_timescale"),
      lr_scheduler_min_lr_ratio: draftField(stage, "lr_scheduler_min_lr_ratio"),
    });
  });
};

/**
 * Read a preset, tolerating the pre-stages shape (`runs` instead of
 * `stages`) and converting either into fresh stage drafts.
 */
export const normalizePreset = (
  preset: TrainPreset & {
    runs?: LegacyStage[];
    advanced?: Partial<AdvancedDraft> & { optimizer?: unknown };
  },
): TrainPreset => {
  const { optimizer: legacyOptimizerRaw, ...restAdvanced } = (preset.advanced ??
    {}) as Partial<AdvancedDraft> & { optimizer?: unknown };
  const legacyOptimizer = isTrainOptimizer(legacyOptimizerRaw)
    ? legacyOptimizerRaw
    : "automagic3";
  const raw: unknown = Array.isArray(preset.stages)
    ? preset.stages
    : Array.isArray(preset.runs)
      ? preset.runs
      : [];
  return {
    ...preset,
    advanced: { ...defaultAdvanced(), ...restAdvanced },
    stages: draftStages(raw, legacyOptimizer),
  };
};

export const defaultAdvanced = (): AdvancedDraft => ({
  network_dim: "",
  alpha: "",
  batch_size: "4",
  repeats: "",
  rebalance: true,
  vae_2d: true,
  compile: false,
  no_gradient_checkpointing: false,
  no_cache_latents: false,
});

function checkNumber(
  value: string,
  label: string,
  errors: string[],
  options: { integer?: boolean; minimum?: number } = {},
): void {
  if (value.trim() === "") return;
  const number = Number(value);
  const minimum = options.minimum ?? 0.000001;
  if (
    !Number.isFinite(number) ||
    (options.integer && !Number.isInteger(number)) ||
    number < minimum
  ) {
    const kind = options.integer ? "a whole number" : "a finite number";
    errors.push(
      `${label} must be ${kind}${options.minimum === 0 ? " (zero or more)" : " greater than zero"}.`,
    );
  }
}

/** Validate all user-editable values before constructing a train request. */
export function validateTrainDrafts(
  stages: StageDraft[],
  advanced: AdvancedDraft,
  name?: string,
): string[] {
  const errors: string[] = [];
  if (stages.length === 0) errors.push("Add at least one stage.");
  const trimmedName = (name ?? "").trim();
  if (trimmedName && !isValidLoraName(trimmedName)) {
    errors.push("LoRA name: letters, digits, _ and - only, up to 64 characters.");
  }
  stages.forEach((stage, index) => {
    const identity = `Stage ${index + 1}`;
    const selfAdaptive = isSelfAdaptiveOptimizer(stage.optimizer);
    const fields = selfAdaptive ? [] : schedulerFields(stage.scheduler);
    checkNumber(stage.max_steps, `${identity}: max steps`, errors, {
      integer: true,
      minimum: 1,
    });
    checkNumber(stage.learning_rate, `${identity}: learning rate`, errors);
    if (fields.includes("lr_warmup_steps")) {
      checkNumber(stage.lr_warmup_steps, `${identity}: warmup steps`, errors, {
        minimum: 0,
      });
    }
    if (fields.includes("lr_decay_steps")) {
      checkNumber(stage.lr_decay_steps, `${identity}: decay steps`, errors, {
        minimum: 0,
      });
    }
    if (fields.includes("lr_scheduler_num_cycles")) {
      checkNumber(
        stage.lr_scheduler_num_cycles,
        `${identity}: cycles`,
        errors,
        { integer: true, minimum: 1 },
      );
    }
    if (fields.includes("lr_scheduler_power")) {
      checkNumber(stage.lr_scheduler_power, `${identity}: power`, errors);
    }
    if (fields.includes("lr_scheduler_timescale")) {
      checkNumber(
        stage.lr_scheduler_timescale,
        `${identity}: timescale`,
        errors,
        { integer: true, minimum: 1 },
      );
    }
    if (fields.includes("lr_scheduler_min_lr_ratio")) {
      const ratio = stage.lr_scheduler_min_lr_ratio.trim();
      if (ratio !== "") {
        const number = Number(ratio);
        if (!Number.isFinite(number) || number < 0 || number > 1) {
          errors.push(
            `${identity}: min LR ratio must be a finite number between 0 and 1.`,
          );
        }
      }
    }
  });
  checkNumber(advanced.network_dim, "network dim", errors, { integer: true, minimum: 1 });
  checkNumber(advanced.alpha, "alpha", errors);
  checkNumber(advanced.batch_size, "batch size", errors, { integer: true, minimum: 1 });
  checkNumber(advanced.repeats, "repeats", errors, { integer: true, minimum: 0 });
  return errors;
}

/** Fraction of the default step budget recommended for Automagic5. */
export const AUTOMAGIC5_STEP_FACTOR = 0.6;

/**
 * Hint for Train > advanced parameters: same-settings 1000-step A/B runs
 * showed Automagic5 moving the LoRA weights about 3x further than
 * Automagic3 (delta squared energy 18.7 vs 5.7), which reads as washed-out
 * colors - so cut the step budget to 60%.
 */
export function automagic5StepHint(
  defaultSteps: number | null | undefined,
): string {
  const rule =
    "Automagic5 moves the LoRA weights about 3x further than Automagic3 at the same steps and can wash out colors. Use 60% of the default steps";
  if (
    defaultSteps != null &&
    Number.isFinite(defaultSteps) &&
    defaultSteps > 0
  ) {
    return `${rule}: ${Math.round(defaultSteps * AUTOMAGIC5_STEP_FACTOR)} instead of ${defaultSteps}.`;
  }
  return `${rule}.`;
}

const numberOrNull = (value: string): number | null =>
  value.trim() === "" ? null : Number(value);

/** Preview line shown under each stage. */
export function planSummary(
  defaults: TrainDefaults | null | undefined,
  optimizer: TrainOptimizer,
  scheduler: SchedulerName,
): string {
  if (!defaults || defaults.phases.length === 0) return "";
  const steps = `${defaults.max_steps ?? "?"} steps`;
  if (isSelfAdaptiveOptimizer(optimizer)) {
    return `${steps} · LR self-adapting (${OPTIMIZER_LABELS[optimizer]})`;
  }
  return `${steps} · ${OPTIMIZER_LABELS[optimizer]} + ${scheduler}`;
}

const stageSpec = (stage: StageDraft): StageSpec => {
  const spec: StageSpec = {
    optimizer: stage.optimizer,
    scheduler: isSelfAdaptiveOptimizer(stage.optimizer) ? "constant" : stage.scheduler,
  };
  const maxSteps = numberOrNull(stage.max_steps);
  if (maxSteps !== null) spec.max_steps = maxSteps;
  const learningRate = numberOrNull(stage.learning_rate);
  if (learningRate !== null) spec.learning_rate = learningRate;
  const schedulerValues: [SchedulerField, number | null][] = [
    ["lr_warmup_steps", numberOrNull(stage.lr_warmup_steps)],
    ["lr_decay_steps", numberOrNull(stage.lr_decay_steps)],
    ["lr_scheduler_num_cycles", numberOrNull(stage.lr_scheduler_num_cycles)],
    ["lr_scheduler_power", numberOrNull(stage.lr_scheduler_power)],
    ["lr_scheduler_timescale", numberOrNull(stage.lr_scheduler_timescale)],
    ["lr_scheduler_min_lr_ratio", numberOrNull(stage.lr_scheduler_min_lr_ratio)],
  ];
  const relevant = isSelfAdaptiveOptimizer(stage.optimizer)
    ? []
    : schedulerFields(stage.scheduler);
  for (const [field, value] of schedulerValues) {
    if (relevant.includes(field) && value !== null) spec[field] = value;
  }
  return spec;
};

/** Build the API payload from validated drafts. */
export function buildTrainRequest({
  dataset,
  type,
  name,
  advanced,
  stages,
}: {
  dataset: string;
  type: TrainType;
  name: string;
  advanced: AdvancedDraft;
  stages: StageDraft[];
}): TrainRequest {
  const shared = {
    dataset,
    type,
    name: name.trim() || null,
    network_dim: numberOrNull(advanced.network_dim),
    alpha: numberOrNull(advanced.alpha),
    batch_size: numberOrNull(advanced.batch_size),
    repeats: numberOrNull(advanced.repeats),
    rebalance: advanced.rebalance,
    vae_2d: advanced.vae_2d,
    compile: advanced.compile,
    no_gradient_checkpointing: advanced.no_gradient_checkpointing,
    no_cache_latents: advanced.no_cache_latents,
  };
  return {
    ...shared,
    stages: stages.map(stageSpec),
  };
}
