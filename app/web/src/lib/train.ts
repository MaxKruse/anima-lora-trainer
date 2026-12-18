import type { StrategyId, TrainRequest } from "../api";

export type TrainType = TrainRequest["type"];

export const STRATEGY_IDS: StrategyId[] = ["constant", "cosine-floor", "cosine-restarts"];
const PLAN_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const LABEL_PATTERN = /^[A-Za-z0-9_-]{1,16}$/;
// Same charset the API enforces on the LoRA name (it becomes the output
// file stem and the cancel-file name).
const NAME_PATTERN = /^[A-Za-z0-9_-]{1,64}$/;

export interface RunDraft {
  id: number;
  label: string;
  optimizer: string;
  scheduler: string;
  max_steps: string;
  learning_rate: string;
  strategy: string;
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

let nextRunId = 1;

export const makeRun = (patch: Partial<RunDraft> = {}): RunDraft => ({
  id: nextRunId++,
  label: "",
  optimizer: "",
  scheduler: "",
  max_steps: "",
  learning_rate: "",
  strategy: "",
  ...patch,
});

/** A copy with a fresh id - restored preset runs must not collide. */
export const cloneRun = (run: RunDraft): RunDraft => ({ ...run, id: nextRunId++ });

export const conceptRuns = (): RunDraft[] =>
  STRATEGY_IDS.map((strategy, index) =>
    makeRun({ label: PLAN_LABELS[index], strategy, optimizer: "" }),
  );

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

export const freeLabel = (runs: RunDraft[]): string => {
  const used = new Set(runs.map((run) => run.label.trim()));
  for (const label of PLAN_LABELS) if (!used.has(label)) return label;
  return String(runs.length + 1);
};

const isStrategy = (value: string): value is StrategyId =>
  (STRATEGY_IDS as string[]).includes(value);

/** Keep the run list valid whenever the selected training type changes. */
export function transitionRunsForType(runs: RunDraft[], type: TrainType): RunDraft[] {
  if (type !== "concept") return runs.map((run) => ({ ...run, strategy: "" }));
  if (runs.length === 0) return conceptRuns();
  const hasStrategy = runs.some((run) => isStrategy(run.strategy));
  if (runs.length === 1 && !hasStrategy) return conceptRuns();
  // Concept schedules are owned by the strategy: a scheduler picked for
  // character/style and the Automagic3 default (unsupported for concept)
  // would otherwise ride along in hidden fields and get rejected by the
  // trainer.
  return runs.map((run, index) => ({
    ...run,
    strategy: isStrategy(run.strategy)
      ? run.strategy
      : STRATEGY_IDS[index % STRATEGY_IDS.length],
    scheduler: "",
    optimizer: run.optimizer === "Automagic3" ? "" : run.optimizer,
  }));
}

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
  type: TrainType,
  advanced: AdvancedDraft,
  name?: string,
): string[] {
  const errors: string[] = [];
  if (runs.length === 0) errors.push("Add at least one run.");
  const trimmedName = (name ?? "").trim();
  if (trimmedName && !NAME_PATTERN.test(trimmedName)) {
    errors.push("LoRA name: letters, digits, _ and - only, up to 64 characters.");
  }
  // A multi-run concept plan lets each strategy own its run's budget; the
  // backend drops per-run steps/LR for concept entries, so the form hides
  // those fields and validation must not police values that are never sent.
  const conceptPlan = type === "concept" && runs.length > 1;
  const labels = new Set<string>();
  runs.forEach((run, index) => {
    const identity = run.label.trim() || `Run ${index + 1}`;
    const label = run.label.trim();
    if (runs.length > 1 && !label) errors.push(`${identity}: label is required.`);
    if (label && !LABEL_PATTERN.test(label)) {
      errors.push(`${identity}: labels may contain only letters, numbers, _ and - (up to 16 characters).`);
    }
    if (label && labels.has(label)) errors.push(`${identity}: duplicate run label.`);
    if (label) labels.add(label);
    if (type === "concept" && !isStrategy(run.strategy)) {
      errors.push(`${identity}: choose a concept strategy.`);
    }
    if (!conceptPlan) {
      checkNumber(run.max_steps, `${identity}: max steps`, errors, { integer: true, minimum: 1 });
      checkNumber(run.learning_rate, `${identity}: learning rate`, errors);
    }
  });
  checkNumber(advanced.network_dim, "network dim", errors, { integer: true, minimum: 1 });
  checkNumber(advanced.alpha, "alpha", errors);
  checkNumber(advanced.batch_size, "batch size", errors, { integer: true, minimum: 1 });
  checkNumber(advanced.repeats, "repeats", errors, { integer: true, minimum: 0 });
  return errors;
}

const numberOrNull = (value: string): number | null =>
  value.trim() === "" ? null : Number(value);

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
  };
  if (runs.length === 1) {
    const run = runs[0];
    return {
      ...shared,
      lr: numberOrNull(run.learning_rate),
      max_steps: numberOrNull(run.max_steps),
      optimizer: run.optimizer || null,
      // Concept schedules are owned by the strategy; the trainer rejects
      // --scheduler for concept runs.
      scheduler: type === "concept" ? null : run.scheduler || null,
      strategy: type === "concept" && isStrategy(run.strategy) ? run.strategy : null,
      runs: [],
    };
  }
  return {
    ...shared,
    runs: runs.map((run) => ({
      label: run.label.trim() || null,
      optimizer: run.optimizer || null,
      // Concept entries: the strategy owns schedule and budget, and the
      // backend drops these fields for concept runs - never send them
      // (a silent drop is what made preview and reality diverge).
      scheduler: type === "concept" ? null : run.scheduler || null,
      max_steps: type === "concept" ? null : numberOrNull(run.max_steps),
      learning_rate: type === "concept" ? null : numberOrNull(run.learning_rate),
      strategy: type === "concept" && isStrategy(run.strategy) ? run.strategy : null,
    })),
  };
}
