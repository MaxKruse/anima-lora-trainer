import { describe, expect, test } from "bun:test";
import {
  AUTOMAGIC5_STEP_FACTOR,
  automagic5StepHint,
  buildTrainRequest,
  cloneStage,
  defaultAdvanced,
  makeStage,
  normalizePreset,
  planSummary,
  validateTrainDrafts,
  type StageDraft,
} from "./train";

const stage = (patch: Partial<StageDraft> = {}): StageDraft =>
  makeStage({ id: 1, ...patch });

describe("training stages", () => {
  test("cloneStage assigns a fresh id", () => {
    const a = makeStage();
    const b = cloneStage(a);
    expect(b.id).not.toBe(a.id);
    expect(b.max_steps).toBe(a.max_steps);
  });
});

describe("planSummary", () => {
  const defaults = (steps: number, repeats: number | null) => ({
    network_dim: 8,
    alpha: 1,
    learning_rate: 0.0002,
    optimizer: "Automagic3",
    scheduler: "constant",
    max_steps: steps,
    repeats,
    phases: [{ steps, learning_rate: 0.0002, scheduler: "constant" }],
  });

  test("describes a stage preview", () => {
    expect(planSummary(defaults(800, 2), "automagic3", "constant")).toBe(
      "800 steps · LR self-adapting (Automagic3)",
    );
  });

  test("hides missing previews", () => {
    expect(planSummary(null, "automagic3", "constant")).toBe("");
  });

  test("names the selected optimizer", () => {
    expect(planSummary(defaults(800, 2), "automagic5", "constant")).toContain(
      "(Automagic5)",
    );
    expect(planSummary(defaults(800, 2), "autolithium", "constant")).toContain(
      "(AutoLithium)",
    );
  });

  test("names the AdamW scheduler", () => {
    expect(planSummary(defaults(800, 2), "adamw", "cosine")).toBe(
      "800 steps · AdamW + cosine",
    );
  });
});

describe("training submission validation", () => {
  test("accepts a valid stage plan", () => {
    const stages = [stage(), stage({ id: 2, max_steps: "400" })];
    expect(validateTrainDrafts(stages, defaultAdvanced())).toEqual([]);
  });

  test("rejects invalid numbers, including concept stages", () => {
    const errors = validateTrainDrafts(
      [stage(), stage({ id: 2, max_steps: "-2" })],
      { ...defaultAdvanced(), batch_size: "0" },
    );
    expect(errors.some((e) => e.includes("max steps"))).toBe(true);
    expect(errors.some((e) => e.includes("batch size"))).toBe(true);
  });

  test("requires at least one stage", () => {
    expect(validateTrainDrafts([], defaultAdvanced())).toEqual([
      "Add at least one stage.",
    ]);
  });

  test("validates the selected scheduler parameters", () => {
    const errors = validateTrainDrafts(
      [
        stage({
          optimizer: "adamw",
          scheduler: "cosine_with_min_lr",
          lr_scheduler_num_cycles: "0",
          lr_scheduler_min_lr_ratio: "2",
        }),
      ],
      defaultAdvanced(),
    );
    expect(errors.some((e) => e.includes("cycles"))).toBe(true);
    expect(errors.some((e) => e.includes("min LR ratio"))).toBe(true);
  });

  test("rejects an invalid LoRA name", () => {
    const errors = validateTrainDrafts(
      [stage()],
      defaultAdvanced(),
      "../evil",
    );
    expect(errors.some((e) => e.includes("LoRA name"))).toBe(true);
    expect(
      validateTrainDrafts([stage()], defaultAdvanced(), "My-LoRA_1"),
    ).toEqual([]);
  });

  test("builds a single-run request with step and LR overrides", () => {
    const body = buildTrainRequest({
      dataset: "data",
      type: "concept",
      name: "",
      advanced: defaultAdvanced(),
      stages: [stage({ max_steps: "500", learning_rate: "0.0002" })],
    });
    expect(body.max_steps).toBeUndefined();
    expect(body.lr).toBeUndefined();
    expect(body.stages).toEqual([
      {
        max_steps: 500,
        learning_rate: 0.0002,
        optimizer: "automagic3",
        scheduler: "constant",
      },
    ]);
  });

  test("builds stage-plan requests with per-stage overrides", () => {
    const body = buildTrainRequest({
      dataset: "data",
      type: "concept",
      name: "",
      advanced: defaultAdvanced(),
      stages: [
        stage({ max_steps: "400", learning_rate: "0.0002" }),
        stage({ id: 2, max_steps: "600", learning_rate: "0.0001" }),
      ],
    });
    expect(body.stages).toEqual([
      {
        max_steps: 400,
        learning_rate: 0.0002,
        optimizer: "automagic3",
        scheduler: "constant",
      },
      {
        max_steps: 600,
        learning_rate: 0.0001,
        optimizer: "automagic3",
        scheduler: "constant",
      },
    ]);
    expect(body.lr).toBeUndefined();
  });

  test("sends per-stage optimizer and scheduler settings", () => {
    const body = buildTrainRequest({
      dataset: "data",
      type: "character",
      name: "",
      advanced: defaultAdvanced(),
      stages: [
        stage({
          optimizer: "adamw",
          scheduler: "cosine",
          lr_warmup_steps: "0.1",
          lr_scheduler_power: "5",
        }),
        stage({ id: 2, optimizer: "automagic5", scheduler: "cosine" }),
      ],
    });
    expect(body.stages[0]).toEqual({
      optimizer: "adamw",
      scheduler: "cosine",
      lr_warmup_steps: 0.1,
    });
    expect(body.stages[1]).toEqual({
      optimizer: "automagic5",
      scheduler: "constant",
    });
  });

  test("legacy presets with runs and an advanced optimizer migrate to stages", () => {
    const legacy = {
      name: "old",
      type: "character",
      advanced: { ...defaultAdvanced(), optimizer: "automagic5" },
      runs: [{ max_steps: "500", learning_rate: "0.0001" }],
    };
    const preset = normalizePreset(
      legacy as unknown as Parameters<typeof normalizePreset>[0],
    );
    expect(preset.stages).toHaveLength(1);
    expect(preset.stages[0].optimizer).toBe("automagic5");
    expect(preset.stages[0].max_steps).toBe("500");
    expect(
      "optimizer" in (preset.advanced as unknown as Record<string, unknown>),
    ).toBe(false);
  });
});

describe("automagic5 step hint", () => {
  test("suggests 60% of the default steps", () => {
    expect(AUTOMAGIC5_STEP_FACTOR).toBe(0.6);
    expect(automagic5StepHint(800)).toContain("480 instead of 800");
    expect(automagic5StepHint(1000)).toContain("600 instead of 1000");
    expect(automagic5StepHint(1600)).toContain("960 instead of 1600");
  });

  test("falls back to the generic 60% rule without a preview", () => {
    const hint = automagic5StepHint(null);
    expect(hint).toContain("60% of the default steps");
    expect(hint).not.toContain("instead of");
  });
});

describe("optimizer selection", () => {
  test("defaults to automagic3", () => {
    expect(makeStage().optimizer).toBe("automagic3");
  });

  test("sends the selected per-stage optimizer", () => {
    const base = {
      dataset: "data",
      type: "character" as const,
      name: "",
      stages: [stage()],
    };
    const am5 = buildTrainRequest({
      ...base,
      advanced: defaultAdvanced(),
      stages: [stage({ optimizer: "automagic5" })],
    });
    expect(am5.stages[0].optimizer).toBe("automagic5");
    const am3 = buildTrainRequest({
      ...base,
      advanced: defaultAdvanced(),
    });
    expect(am3.stages[0].optimizer).toBe("automagic3");
  });

  test("sends autolithium with the own-schedule scheduler constant", () => {
    const body = buildTrainRequest({
      dataset: "data",
      type: "character",
      name: "",
      advanced: defaultAdvanced(),
      stages: [stage({ optimizer: "autolithium", scheduler: "cosine" })],
    });
    expect(body.stages[0]).toEqual({
      optimizer: "autolithium",
      scheduler: "constant",
    });
  });
});
