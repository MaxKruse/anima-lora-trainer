import type {
  OptimizerName,
  SchedulerName,
  StageSpec,
  TrainRequest,
} from "../api";
import { isValidLoraName } from "./naming";
import {
  BASE_STAGE_SHARE,
  FINISH_LR_MULTIPLIER,
  LR_MAX,
  LR_MIN,
  STEPS_MAX,
  STEPS_MIN,
  defaultTotalSteps,
  formatLearningRate,
  recommendedLearningRate,
} from "./trainGuidance";

export type TrainType = TrainRequest["type"];

export type TrainOptimizer = OptimizerName;

/** Plan-level context used to resolve blank step and LR fields. */
export interface PlanContext {
  totalSteps: number;
  batchSize: number;
}

/** One stage after blank fields were resolved to recommended values. */
export interface ResolvedStage {
  steps: number;
  learningRate: number;
  stepsAuto: boolean;
  learningRateAuto: boolean;
}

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
  { value: "automagic5", label: "automagic5 (finishing pass)" },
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
  optimizer === "automagic3" || optimizer === "automagic5";

const OPTIMIZER_LABELS: Record<TrainOptimizer, string> = {
  automagic3: "Automagic3",
  automagic5: "Automagic5",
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
  optimizer: "adamw",
  scheduler: "cosine",
  lr_warmup_steps: "",
  lr_decay_steps: "",
  lr_scheduler_num_cycles: "",
  lr_scheduler_power: "",
  lr_scheduler_timescale: "",
  lr_scheduler_min_lr_ratio: "",
  ...patch,
});

/** The Automagic5 finishing pass: a real second stage after a base stage. */
export const makeFinishStage = (patch: Partial<StageDraft> = {}): StageDraft =>
  makeStage({
    optimizer: "automagic5",
    scheduler: "constant",
    ...patch,
  });

/** Fresh page default: an AdamW cosine base plus the Automagic5 finish. */
export const defaultStages = (): StageDraft[] => [makeStage(), makeFinishStage()];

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
 * Unknown optimizers (for example one removed from an old preset) fall back
 * to the legacy/default Automagic3.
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

const numericOrNull = (value: string): number | null => {
  const trimmed = value.trim();
  if (trimmed === "") return null;
  const number = Number(trimmed);
  return Number.isFinite(number) && number > 0 ? number : null;
};

const splitPool = (pool: number, count: number): number[] => {
  if (count <= 0) return [];
  const base = Math.floor(pool / count);
  const remainder = pool - base * count;
  return Array.from(
    { length: count },
    (_, index) => base + (index < remainder ? 1 : 0),
  );
};

/** Split `pool` over the blank stages; explicit stage values win. */
const allocateSteps = (
  pool: number,
  indices: number[],
  explicit: (number | null)[],
): Map<number, number> => {
  const allocated = new Map<number, number>();
  const blanks: number[] = [];
  let explicitSum = 0;
  for (const index of indices) {
    const value = explicit[index];
    if (value === null) {
      blanks.push(index);
    } else {
      allocated.set(index, value);
      explicitSum += value;
    }
  }
  const remaining = Math.max(pool - explicitSum, blanks.length);
  splitPool(remaining, blanks.length).forEach((steps, position) => {
    allocated.set(blanks[position], steps);
  });
  return allocated;
};

/**
 * Resolve each stage's steps and learning rate. Blank steps follow the
 * recommended allocation (the base stages own 80% before an Automagic5
 * finishing pass); blank learning rates use the batch-size recommendation.
 * Explicit numbers win.
 */
export function resolveStagePlan(
  stages: StageDraft[],
  context: PlanContext,
): ResolvedStage[] {
  if (stages.length === 0) return [];
  const explicitSteps = stages.map((stage) => numericOrNull(stage.max_steps));
  const steps = new Array<number>(stages.length).fill(1);
  const lastIndex = stages.length - 1;
  const finishIndex =
    stages.length > 1 && stages[lastIndex].optimizer === "automagic5"
      ? lastIndex
      : -1;
  if (finishIndex === -1) {
    const allocated = allocateSteps(
      context.totalSteps,
      stages.map((_, index) => index),
      explicitSteps,
    );
    for (const [index, value] of allocated) steps[index] = value;
  } else {
    const baseIndices = stages.slice(0, lastIndex).map((_, index) => index);
    const basePool = Math.round(context.totalSteps * BASE_STAGE_SHARE);
    const allocated = allocateSteps(basePool, baseIndices, explicitSteps);
    let baseSum = 0;
    for (const [index, value] of allocated) {
      steps[index] = value;
      baseSum += value;
    }
    steps[lastIndex] =
      explicitSteps[lastIndex] ?? Math.max(1, context.totalSteps - baseSum);
  }
  return stages.map((stage, index) => {
    const explicitLr = numericOrNull(stage.learning_rate);
    return {
      steps: steps[index],
      learningRate:
        explicitLr ??
        recommendedLearningRate(context.batchSize, stage.optimizer),
      stepsAuto: explicitSteps[index] === null,
      learningRateAuto: explicitLr === null,
    };
  });
}

/** Validate all user-editable values before constructing a train request. */
export function validateTrainDrafts(
  stages: StageDraft[],
  advanced: AdvancedDraft,
  name?: string,
  context?: PlanContext,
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
    const lrText = stage.learning_rate.trim();
    if (lrText !== "") {
      const learningRate = Number(lrText);
      if (
        Number.isFinite(learningRate) &&
        learningRate > 0 &&
        (learningRate < LR_MIN || learningRate > LR_MAX)
      ) {
        errors.push(
          `${identity}: learning rate ${lrText} is outside the allowed range 0.00001 to 0.001.`,
        );
      }
    }
    if (stage.optimizer === "automagic5") {
      if (index === 0) {
        errors.push(
          `${identity}: Automagic5 is a finishing pass - start with AdamW or Automagic3, then finish with Automagic5.`,
        );
      }
      if (index < stages.length - 1) {
        errors.push(
          `${identity}: Automagic5 is a finishing pass and must be the final stage.`,
        );
      }
    }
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

  const batchSize = Math.max(1, Number(advanced.batch_size) || 4);
  const resolvedContext = context ?? {
    totalSteps: defaultTotalSteps("character", batchSize),
    batchSize,
  };
  const lastStage = stages[stages.length - 1];
  if (stages.length > 1 && lastStage?.optimizer === "automagic5") {
    const plan = resolveStagePlan(stages, resolvedContext);
    const total = plan.reduce((sum, stagePlan) => sum + stagePlan.steps, 0);
    const baseSteps = total - plan[plan.length - 1].steps;
    if (total > 0 && baseSteps / total < BASE_STAGE_SHARE - 1e-9) {
      errors.push(
        `Automagic5 finishing pass: base stages need at least 80% of the total steps (base ${baseSteps} of ${total}).`,
      );
    }
  }
  return errors;
}

const round8 = (value: number): number => Math.round(value * 1e8) / 1e8;

/** Soft guidance that should not block starting the run. */
export function trainWarnings(
  stages: StageDraft[],
  context?: PlanContext,
): string[] {
  if (stages.length === 0) return [];
  const resolvedContext = context ?? {
    totalSteps: defaultTotalSteps("character", 4),
    batchSize: 4,
  };
  const plan = resolveStagePlan(stages, resolvedContext);
  const warnings: string[] = [];
  const total = plan.reduce((sum, stagePlan) => sum + stagePlan.steps, 0);
  if (total < STEPS_MIN || total > STEPS_MAX) {
    warnings.push(`Total training is ${total} steps; aim for 600 to 2000 steps.`);
  }
  const lastIndex = stages.length - 1;
  const lastStage = stages[lastIndex];
  if (stages.length > 1 && lastStage?.optimizer === "automagic5") {
    const finish = plan[lastIndex];
    const previous = plan[lastIndex - 1];
    const recommended = round8(
      Math.min(
        LR_MAX,
        Math.max(LR_MIN, previous.learningRate * FINISH_LR_MULTIPLIER),
      ),
    );
    if (finish.learningRate < recommended) {
      warnings.push(
        `Automagic5 finishing pass: learning rate ${formatLearningRate(finish.learningRate)} is below the recommended ${formatLearningRate(recommended)} (1.5x the previous stage learning rate ${formatLearningRate(previous.learningRate)}).`,
      );
    }
  }
  return warnings;
}

/** Preview line shown under a stage, e.g. "800 steps at LR 0.0003". */
export function planSummary(
  stage: { optimizer: TrainOptimizer; scheduler: SchedulerName },
  resolved: ResolvedStage,
): string {
  const steps = `${resolved.steps} steps at LR ${formatLearningRate(resolved.learningRate)}`;
  if (isSelfAdaptiveOptimizer(stage.optimizer)) {
    return `${steps} · ${OPTIMIZER_LABELS[stage.optimizer]} (self-adaptive)`;
  }
  return `${steps} · ${OPTIMIZER_LABELS[stage.optimizer]} + ${stage.scheduler}`;
}

const stageSpec = (stage: StageDraft, resolved: ResolvedStage): StageSpec => {
  const spec: StageSpec = {
    max_steps: resolved.steps,
    learning_rate: resolved.learningRate,
    optimizer: stage.optimizer,
    scheduler: isSelfAdaptiveOptimizer(stage.optimizer) ? "constant" : stage.scheduler,
  };
  const schedulerValues: [SchedulerField, number | null][] = [
    ["lr_warmup_steps", numericOrNull(stage.lr_warmup_steps)],
    ["lr_decay_steps", numericOrNull(stage.lr_decay_steps)],
    ["lr_scheduler_num_cycles", numericOrNull(stage.lr_scheduler_num_cycles)],
    ["lr_scheduler_power", numericOrNull(stage.lr_scheduler_power)],
    ["lr_scheduler_timescale", numericOrNull(stage.lr_scheduler_timescale)],
    ["lr_scheduler_min_lr_ratio", numericOrNull(stage.lr_scheduler_min_lr_ratio)],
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
  context,
}: {
  dataset: string;
  type: TrainType;
  name: string;
  advanced: AdvancedDraft;
  stages: StageDraft[];
  context?: PlanContext;
}): TrainRequest {
  const shared = {
    dataset,
    type,
    name: name.trim() || null,
    network_dim: numericOrNull(advanced.network_dim),
    alpha: numericOrNull(advanced.alpha),
    batch_size: numericOrNull(advanced.batch_size),
    repeats: numericOrNull(advanced.repeats),
    rebalance: advanced.rebalance,
    vae_2d: advanced.vae_2d,
    compile: advanced.compile,
    no_gradient_checkpointing: advanced.no_gradient_checkpointing,
    no_cache_latents: advanced.no_cache_latents,
  };
  const batchSize = Math.max(1, Number(advanced.batch_size) || 4);
  const resolvedContext = context ?? {
    totalSteps: defaultTotalSteps(type, batchSize),
    batchSize,
  };
  const plan = resolveStagePlan(stages, resolvedContext);
  return {
    ...shared,
    stages: stages.map((stage, index) => stageSpec(stage, plan[index])),
  };
}
