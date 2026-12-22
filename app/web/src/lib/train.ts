import type { TrainDefaults, TrainRequest } from "../api";
import {
  freeLabel,
  isValidLoraName,
  isValidRunLabel,
} from "./naming";

export type TrainType = TrainRequest["type"];

export type TrainOptimizer = NonNullable<TrainRequest["optimizer"]>;

export { freeLabel };

export interface RunDraft {
  id: number;
  label: string;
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

/** A saved A/B/C... setup: type + runs + plan-level advanced params. */
export interface TrainPreset {
  name: string;
  type: TrainType;
  advanced: AdvancedDraft;
  runs: RunDraft[];
}

let nextRunId = 1;

export const makeRun = (patch: Partial<RunDraft> = {}): RunDraft => ({
  id: nextRunId++,
  label: "",
  max_steps: "",
  learning_rate: "",
  ...patch,
});

/** A copy with a fresh id - restored preset runs must not collide. */
export const cloneRun = (run: RunDraft): RunDraft => ({ ...run, id: nextRunId++ });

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
  runs: RunDraft[],
  advanced: AdvancedDraft,
  name?: string,
): string[] {
  const errors: string[] = [];
  if (runs.length === 0) errors.push("Add at least one run.");
  const trimmedName = (name ?? "").trim();
  if (trimmedName && !isValidLoraName(trimmedName)) {
    errors.push("LoRA name: letters, digits, _ and - only, up to 64 characters.");
  }
  const labels = new Set<string>();
  runs.forEach((run, index) => {
    const identity = run.label.trim() || `Run ${index + 1}`;
    const label = run.label.trim();
    if (runs.length > 1 && !label) errors.push(`${identity}: label is required.`);
    if (label && !isValidRunLabel(label)) {
      errors.push(`${identity}: labels may contain only letters, numbers, _ and - (up to 16 characters).`);
    }
    if (label && labels.has(label)) errors.push(`${identity}: duplicate run label.`);
    if (label) labels.add(label);
    checkNumber(run.max_steps, `${identity}: max steps`, errors, { integer: true, minimum: 1 });
    checkNumber(run.learning_rate, `${identity}: learning rate`, errors);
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

/** Preview line shown under each run; repeats may be overridden manually. */
export function planSummary(
  defaults: TrainDefaults | null | undefined,
  repeats: string,
  optimizer: TrainOptimizer,
): string {
  if (!defaults || defaults.phases.length === 0) return "";
  const manualRepeats = repeats.trim() !== "";
  const rep = manualRepeats
    ? ` · repeats ${repeats.trim()} (manual)`
    : defaults.repeats != null
      ? ` · repeats ${defaults.repeats}`
      : "";
  const label = optimizer === "automagic5" ? "Automagic5" : "Automagic3";
  return `${defaults.max_steps ?? "?"} steps${rep} · one run, LR self-adapting (${label})`;
}

/** Build the API payload from validated drafts. */
export function buildTrainRequest({
  dataset,
  type,
  name,
  advanced,
  runs,
}: {
  dataset: string;
  type: TrainType;
  name: string;
  advanced: AdvancedDraft;
  runs: RunDraft[];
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
  if (runs.length === 1) {
    const run = runs[0];
    return {
      ...shared,
      lr: numberOrNull(run.learning_rate),
      max_steps: numberOrNull(run.max_steps),
      runs: [],
    };
  }
  return {
    ...shared,
    runs: runs.map((run) => ({
      label: run.label.trim() || null,
      max_steps: numberOrNull(run.max_steps),
      learning_rate: numberOrNull(run.learning_rate),
    })),
  };
}
