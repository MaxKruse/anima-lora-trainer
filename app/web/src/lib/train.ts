import type { TrainDefaults, TrainRequest } from "../api";
import { isValidLoraName } from "./naming";

export type TrainType = TrainRequest["type"];

export type TrainOptimizer = NonNullable<TrainRequest["optimizer"]>;

export interface StageDraft {
  id: number;
  max_steps: string;
  learning_rate: string;
}

export interface AdvancedDraft {
  network_dim: string;
  alpha: string;
  batch_size: string;
  repeats: string;
  optimizer: TrainOptimizer;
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
}

/**
 * Read a preset, tolerating the pre-stages shape (`runs` instead of
 * `stages`) and converting either into fresh stage drafts.
 */
export const normalizePreset = (
  preset: TrainPreset & { runs?: LegacyStage[] },
): TrainPreset => {
  const raw: LegacyStage[] = Array.isArray(preset.stages)
    ? preset.stages
    : Array.isArray(preset.runs)
      ? preset.runs
      : [];
  return {
    ...preset,
    stages: raw.map((stage) =>
      makeStage({
        max_steps: String(stage?.max_steps ?? ""),
        learning_rate: String(stage?.learning_rate ?? ""),
      }),
    ),
  };
};

export const defaultAdvanced = (): AdvancedDraft => ({
  network_dim: "",
  alpha: "",
  batch_size: "4",
  repeats: "",
  optimizer: "automagic3",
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
    errors.push(`${label} must be ${kind}${options.minimum === 0 ? " (zero or more)" : " greater than zero"}.`);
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
    checkNumber(stage.max_steps, `${identity}: max steps`, errors, {
      integer: true,
      minimum: 1,
    });
    checkNumber(stage.learning_rate, `${identity}: learning rate`, errors);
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
): string {
  if (!defaults || defaults.phases.length === 0) return "";
  const label = optimizer === "automagic5" ? "Automagic5" : "Automagic3";
  return `${defaults.max_steps ?? "?"} steps · LR self-adapting (${label})`;
}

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
    // The backend treats null as "keep the trainer default" (automagic3).
    optimizer: advanced.optimizer === "automagic3" ? null : advanced.optimizer,
  };
  if (stages.length === 1) {
    const stage = stages[0];
    return {
      ...shared,
      lr: numberOrNull(stage.learning_rate),
      max_steps: numberOrNull(stage.max_steps),
      stages: [],
    };
  }
  return {
    ...shared,
    stages: stages.map((stage) => ({
      max_steps: numberOrNull(stage.max_steps),
      learning_rate: numberOrNull(stage.learning_rate),
    })),
  };
}
