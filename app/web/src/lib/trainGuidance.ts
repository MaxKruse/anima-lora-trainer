/**
 * Training guidance facts shared by the Train page, the stage editor and the
 * help box. These are UI recommendations only; the backend still validates
 * the final numbers.
 */

export const LR_MIN = 0.00001;
export const LR_MAX = 0.001;
/** Base learning rate per unit of batch size for the AdamW optimizers. */
export const LR_PER_BATCH = 0.000075;
/** Automagic5 starts at 50% above the base learning rate. */
export const FINISH_LR_MULTIPLIER = 1.5;
/** The base stages before an Automagic5 finishing pass own this share. */
export const BASE_STAGE_SHARE = 0.8;
export const STEPS_MIN = 600;
export const STEPS_MAX = 2000;

export interface BatchSizeRule {
  min: number;
  max: number | null;
  preferred: number;
  options: number[];
}

export const BATCH_SIZE_RULES: BatchSizeRule[] = [
  { min: 15, max: 25, preferred: 1, options: [1, 2] },
  { min: 26, max: 50, preferred: 2, options: [2, 3] },
  { min: 51, max: 200, preferred: 4, options: [3, 4] },
  { min: 201, max: 600, preferred: 8, options: [6, 8] },
  { min: 601, max: null, preferred: 8, options: [8, 16] },
];

/** Table rows shown in the help box, worded for humans. */
export const BATCH_SIZE_HELP_ROWS: { range: string; choice: string }[] = [
  { range: "15-25 images", choice: "1 or 2 (prefer 1)" },
  { range: "25-50 images", choice: "2 or 3 (prefer 2)" },
  { range: "50-200 images", choice: "3 or 4 (prefer 4)" },
  { range: "200-600 images", choice: "6 or 8 (prefer 8)" },
  { range: "600+ images", choice: "8 or 16 (either works)" },
];

export const FINISH_PASS_GUIDANCE =
  "Automagic5 is a finishing pass only: it really pushes detail but can wash out colors. Use it after Automagic3 or AdamW training, let the base stages use at least 80% of the total steps, and start its learning rate 50% higher (1.5x) than the base learning rate (for example 0.0003 becomes 0.00045). It is worth using on every run.";

export interface BatchSizeAdvice {
  preferred: number;
  options: number[];
  label: string;
}

const clamp = (value: number, min: number, max: number): number =>
  Math.min(max, Math.max(min, value));

const round8 = (value: number): number => Math.round(value * 1e8) / 1e8;

/** Recommended batch size for a dataset image count, or null below 15. */
export function batchSizeAdvice(
  images: number | null | undefined,
): BatchSizeAdvice | null {
  if (images == null || !Number.isFinite(images) || images < 15) return null;
  const rule = BATCH_SIZE_RULES.find(
    (r) => images >= r.min && (r.max === null || images <= r.max),
  );
  if (!rule) return null;
  return {
    preferred: rule.preferred,
    options: rule.options,
    label: `${images} images: ${rule.preferred} recommended (${rule.options.join(" or ")})`,
  };
}

/**
 * Learning rate for a stage: 0.000075 x batch size, clamped to the allowed
 * range, and 1.5x for an Automagic5 finishing pass (clamped again).
 */
export function recommendedLearningRate(
  batchSize: number,
  optimizer: string,
): number {
  const size = Number.isFinite(batchSize) && batchSize > 0 ? batchSize : 1;
  const base = clamp(LR_PER_BATCH * size, LR_MIN, LR_MAX);
  const scaled = optimizer === "automagic5" ? base * FINISH_LR_MULTIPLIER : base;
  return round8(clamp(scaled, LR_MIN, LR_MAX));
}

/** Plain decimal text for a learning rate, e.g. 0.0003 (no exponent form). */
export function formatLearningRate(value: number): string {
  return value
    .toFixed(8)
    .replace(/0+$/, "")
    .replace(/\.$/, "");
}

const BASE_STEPS: Record<string, number> = {
  character: 1000,
  style: 1600,
  concept: 1000,
};
const STEP_SCALE_FACTORS: Record<number, number> = {
  1: 4,
  2: 2,
  3: 1.35,
  4: 1,
};

/**
 * Fallback step budget mirroring the backend auto budget: the type's bs=4
 * budget scaled by batch size and clamped to the recommended range.
 */
export function defaultTotalSteps(type: string, batchSize: number): number {
  const base = BASE_STEPS[type] ?? BASE_STEPS.character;
  const size = Number.isFinite(batchSize) && batchSize > 0 ? batchSize : 4;
  const scaled = Math.round(base * (STEP_SCALE_FACTORS[size] ?? 1));
  return clamp(scaled, STEPS_MIN, STEPS_MAX);
}
