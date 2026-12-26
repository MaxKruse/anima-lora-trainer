import { describe, expect, test } from "bun:test";
import {
  ADAMW_WARMUP_SHARE,
  FINISH_STEPS,
  buildTrainPlan,
  buildTrainRequest,
  clampTotalSteps,
  validateTrainInput,
} from "./train";

describe("train plan", () => {
  test("pins the finisher and warmup recommendations", () => {
    expect(FINISH_STEPS).toBe(50);
    expect(ADAMW_WARMUP_SHARE).toBe(0.02);
  });

  test("builds AdamW base plus a 50 step Automagic5 finisher", () => {
    expect(buildTrainPlan(800, 4)).toEqual({
      totalSteps: 800,
      batchSize: 4,
      baseSteps: 750,
      finishSteps: 50,
      baseLearningRate: 0.0003,
      finishLearningRate: 0.00045,
      warmupSteps: 15,
    });
  });

  test("scales learning rates and warmup with batch size", () => {
    expect(buildTrainPlan(1000, 2)).toEqual({
      totalSteps: 1000,
      batchSize: 2,
      baseSteps: 950,
      finishSteps: 50,
      baseLearningRate: 0.00015,
      finishLearningRate: 0.000225,
      warmupSteps: 19,
    });
  });

  test("keeps the odd total while rounding warmup", () => {
    const plan = buildTrainPlan(605, 4);
    expect(plan.baseSteps).toBe(555);
    expect(plan.finishSteps).toBe(50);
    expect(plan.totalSteps).toBe(605);
    expect(plan.warmupSteps).toBe(11);
  });

  test("clamps the total step budget to the recommended range", () => {
    expect(clampTotalSteps(500)).toBe(600);
    expect(clampTotalSteps(2500)).toBe(2000);
    expect(clampTotalSteps(Number.NaN)).toBe(600);
    expect(clampTotalSteps(1000.4)).toBe(1000);
    expect(buildTrainPlan(100, 4).totalSteps).toBe(600);
  });
});

describe("train request", () => {
  test("sends the two explicit stages with warmup", () => {
    const plan = buildTrainPlan(800, 4);
    const body = buildTrainRequest({
      dataset: "data",
      type: "character",
      name: "  My-LoRA  ",
      plan,
    });
    expect(body.dataset).toBe("data");
    expect(body.type).toBe("character");
    expect(body.name).toBe("My-LoRA");
    expect(body.batch_size).toBe(4);
    expect(body.stages).toEqual([
      {
        max_steps: 750,
        learning_rate: 0.0003,
        optimizer: "adamw",
        scheduler: "cosine",
        lr_warmup_steps: 15,
      },
      {
        max_steps: 50,
        learning_rate: 0.00045,
        optimizer: "automagic5",
        scheduler: "constant",
      },
    ]);
  });

  test("an empty name becomes null", () => {
    const body = buildTrainRequest({
      dataset: "data",
      type: "style",
      name: "   ",
      plan: buildTrainPlan(800, 4),
    });
    expect(body.name).toBeNull();
  });
});

describe("input validation", () => {
  test("rejects an invalid LoRA name", () => {
    expect(validateTrainInput("../evil").some((e) => e.includes("LoRA name"))).toBe(
      true,
    );
    expect(validateTrainInput("My-LoRA_1")).toEqual([]);
    expect(validateTrainInput("")).toEqual([]);
  });
});
