import { describe, expect, test } from "bun:test";
import {
  BASE_STAGE_SHARE,
  BATCH_SIZE_RULES,
  FINISH_LR_MULTIPLIER,
  LR_MAX,
  LR_MIN,
  LR_PER_BATCH,
  STEPS_MAX,
  STEPS_MIN,
  batchSizeAdvice,
  defaultTotalSteps,
  formatLearningRate,
  recommendedLearningRate,
} from "./trainGuidance";

describe("guidance constants", () => {
  test("pin the learning rate, step and share limits", () => {
    expect(LR_MIN).toBe(0.00001);
    expect(LR_MAX).toBe(0.001);
    expect(LR_PER_BATCH).toBe(0.000075);
    expect(FINISH_LR_MULTIPLIER).toBe(1.5);
    expect(BASE_STAGE_SHARE).toBe(0.8);
    expect(STEPS_MIN).toBe(600);
    expect(STEPS_MAX).toBe(2000);
  });

  test("cover the dataset sizes with preferred and alternative batch sizes", () => {
    expect(BATCH_SIZE_RULES.map((r) => [r.preferred, r.options])).toEqual([
      [1, [1, 2]],
      [2, [2, 3]],
      [4, [3, 4]],
      [8, [6, 8]],
      [8, [8, 16]],
    ]);
  });
});

describe("batch size advice", () => {
  test("stays quiet below 15 images or without a count", () => {
    expect(batchSizeAdvice(null)).toBeNull();
    expect(batchSizeAdvice(undefined)).toBeNull();
    expect(batchSizeAdvice(0)).toBeNull();
    expect(batchSizeAdvice(14)).toBeNull();
  });

  test("maps each dataset size range to its recommended batch size", () => {
    expect(batchSizeAdvice(15)).toEqual({
      preferred: 1,
      options: [1, 2],
      label: "15 images: 1 recommended (1 or 2)",
    });
    expect(batchSizeAdvice(25)?.preferred).toBe(1);
    expect(batchSizeAdvice(26)?.preferred).toBe(2);
    expect(batchSizeAdvice(50)?.preferred).toBe(2);
    expect(batchSizeAdvice(51)?.preferred).toBe(4);
    expect(batchSizeAdvice(200)?.preferred).toBe(4);
    expect(batchSizeAdvice(201)?.preferred).toBe(8);
    expect(batchSizeAdvice(600)?.preferred).toBe(8);
    expect(batchSizeAdvice(601)).toEqual({
      preferred: 8,
      options: [8, 16],
      label: "601 images: 8 recommended (8 or 16)",
    });
  });

  test("formats a readable recommendation label", () => {
    expect(batchSizeAdvice(37)).toEqual({
      preferred: 2,
      options: [2, 3],
      label: "37 images: 2 recommended (2 or 3)",
    });
  });
});

describe("recommended learning rate", () => {
  test("scales with batch size for the AdamW base optimizers", () => {
    expect(recommendedLearningRate(1, "adamw")).toBe(0.000075);
    expect(recommendedLearningRate(4, "adamw")).toBe(0.0003);
    expect(recommendedLearningRate(4, "adamw8bit")).toBe(0.0003);
    expect(recommendedLearningRate(8, "adamw")).toBe(0.0006);
  });

  test("multiplies by 1.5 for the Automagic5 finishing pass", () => {
    expect(recommendedLearningRate(4, "automagic5")).toBe(0.00045);
    expect(recommendedLearningRate(8, "automagic5")).toBe(0.0009);
    expect(recommendedLearningRate(1, "automagic5")).toBe(0.0001125);
    expect(recommendedLearningRate(3, "automagic5")).toBe(0.0003375);
  });

  test("clamps to the allowed learning rate range after scaling", () => {
    expect(recommendedLearningRate(16, "adamw")).toBe(LR_MAX);
    expect(recommendedLearningRate(16, "automagic5")).toBe(LR_MAX);
    expect(recommendedLearningRate(0.1, "adamw")).toBe(LR_MIN);
  });
});

describe("formatLearningRate", () => {
  test("prints plain decimal text without trailing zeros", () => {
    expect(formatLearningRate(0.0003)).toBe("0.0003");
    expect(formatLearningRate(0.00045)).toBe("0.00045");
    expect(formatLearningRate(0.001)).toBe("0.001");
    expect(formatLearningRate(0.00001)).toBe("0.00001");
    expect(formatLearningRate(0.0001125)).toBe("0.0001125");
    expect(formatLearningRate(0.000075)).toBe("0.000075");
  });
});

describe("defaultTotalSteps", () => {
  test("mirrors the backend batched step budget", () => {
    expect(defaultTotalSteps("character", 4)).toBe(1000);
    expect(defaultTotalSteps("concept", 4)).toBe(1000);
    expect(defaultTotalSteps("style", 4)).toBe(1600);
    expect(defaultTotalSteps("character", 3)).toBe(1350);
    expect(defaultTotalSteps("character", 8)).toBe(1000);
  });

  test("clamps the scaled budget to the recommended step range", () => {
    expect(defaultTotalSteps("character", 1)).toBe(STEPS_MAX);
    expect(defaultTotalSteps("character", 2)).toBe(STEPS_MAX);
    expect(defaultTotalSteps("style", 2)).toBe(STEPS_MAX);
    expect(defaultTotalSteps("style", 3)).toBe(STEPS_MAX);
    expect(defaultTotalSteps("style", 8)).toBe(1600);
  });
});
