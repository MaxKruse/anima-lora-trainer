import type { StageSpec, TrainRequest } from "../api";
import { isValidLoraName } from "./naming";
import {
  STEPS_MAX,
  STEPS_MIN,
  recommendedLearningRate,
} from "./trainGuidance";

export type TrainType = TrainRequest["type"];

/** The Automagic5 finishing pass is always the final 50 steps. */
export const FINISH_STEPS = 50;
/** AdamW warmup recommendation: 2% of the AdamW base stage's steps. */
export const ADAMW_WARMUP_SHARE = 0.02;

export interface TrainPlan {
  totalSteps: number;
  batchSize: number;
  baseSteps: number;
  finishSteps: number;
  baseLearningRate: number;
  finishLearningRate: number;
  warmupSteps: number;
}

/** Clamp the type/batch step budget to the recommended training range. */
export function clampTotalSteps(steps: number): number {
  const value = Number.isFinite(steps) ? Math.round(steps) : STEPS_MIN;
  return Math.min(STEPS_MAX, Math.max(STEPS_MIN, value));
}

/**
 * The recommended two-stage plan: AdamW cosine with a 2% warmup for the base
 * stage, then a fixed 50-step Automagic5 finishing pass.
 */
export function buildTrainPlan(totalSteps: number, batchSize: number): TrainPlan {
  const total = clampTotalSteps(totalSteps);
  const size = Number.isFinite(batchSize) && batchSize > 0 ? Math.floor(batchSize) : 4;
  const finishSteps = FINISH_STEPS;
  const baseSteps = Math.max(1, total - finishSteps);
  return {
    totalSteps: baseSteps + finishSteps,
    batchSize: size,
    baseSteps,
    finishSteps,
    baseLearningRate: recommendedLearningRate(size, "adamw"),
    finishLearningRate: recommendedLearningRate(size, "automagic5"),
    warmupSteps: Math.max(0, Math.round(baseSteps * ADAMW_WARMUP_SHARE)),
  };
}

/** Client-side input errors before constructing a train request. */
export function validateTrainInput(name: string): string[] {
  const errors: string[] = [];
  const trimmed = name.trim();
  if (trimmed && !isValidLoraName(trimmed)) {
    errors.push("LoRA name: letters, digits, _ and - only, up to 64 characters.");
  }
  return errors;
}

/** Build the API payload from the recommended plan. */
export function buildTrainRequest({
  dataset,
  type,
  name,
  plan,
}: {
  dataset: string;
  type: TrainType;
  name: string;
  plan: TrainPlan;
}): TrainRequest {
  const stages: StageSpec[] = [
    {
      max_steps: plan.baseSteps,
      learning_rate: plan.baseLearningRate,
      optimizer: "adamw",
      scheduler: "cosine",
      lr_warmup_steps: plan.warmupSteps,
    },
    {
      max_steps: plan.finishSteps,
      learning_rate: plan.finishLearningRate,
      optimizer: "automagic5",
      scheduler: "constant",
    },
  ];
  return {
    dataset,
    type,
    name: name.trim() || null,
    batch_size: plan.batchSize,
    stages,
  };
}
