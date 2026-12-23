import { describe, expect, test } from "bun:test";
import {
  OPTIMIZER_OPTIONS,
  buildTrainRequest,
  cloneStage,
  defaultAdvanced,
  defaultStages,
  draftStages,
  isSelfAdaptiveOptimizer,
  isTrainOptimizer,
  makeFinishStage,
  makeStage,
  normalizePreset,
  planSummary,
  resolveStagePlan,
  trainWarnings,
  validateTrainDrafts,
  type PlanContext,
  type StageDraft,
} from "./train";

const stage = (patch: Partial<StageDraft> = {}): StageDraft =>
  makeStage({ id: 1, ...patch });

const context = (totalSteps = 800, batchSize = 4): PlanContext => ({
  totalSteps,
  batchSize,
});

describe("default stages", () => {
  test("defaultStages is an AdamW cosine base plus an Automagic5 finish", () => {
    const stages = defaultStages();
    expect(stages).toHaveLength(2);
    expect(stages[0].optimizer).toBe("adamw");
    expect(stages[0].scheduler).toBe("cosine");
    expect(stages[0].max_steps).toBe("");
    expect(stages[0].learning_rate).toBe("");
    expect(stages[1].optimizer).toBe("automagic5");
    expect(stages[1].scheduler).toBe("constant");
    expect(stages[1].max_steps).toBe("");
    expect(stages[1].learning_rate).toBe("");
  });

  test("makeStage defaults to AdamW with cosine", () => {
    expect(makeStage().optimizer).toBe("adamw");
    expect(makeStage().scheduler).toBe("cosine");
  });

  test("makeFinishStage is Automagic5 with a constant scheduler", () => {
    const finish = makeFinishStage();
    expect(finish.optimizer).toBe("automagic5");
    expect(finish.scheduler).toBe("constant");
  });

  test("cloneStage assigns a fresh id", () => {
    const a = makeStage();
    const b = cloneStage(a);
    expect(b.id).not.toBe(a.id);
    expect(b.max_steps).toBe(a.max_steps);
  });
});

describe("optimizer selection", () => {
  test("AutoLithium is gone from the optimizer options and labels", () => {
    expect(OPTIMIZER_OPTIONS.map((o) => o.value)).toEqual([
      "automagic3",
      "automagic5",
      "adamw",
      "adamw8bit",
    ]);
    for (const option of OPTIMIZER_OPTIONS) {
      expect(option.label.toLowerCase()).not.toContain("autolithium");
    }
    expect(isTrainOptimizer("autolithium")).toBe(false);
  });

  test("only Automagic3 and Automagic5 are self-adaptive", () => {
    expect(isSelfAdaptiveOptimizer("automagic3")).toBe(true);
    expect(isSelfAdaptiveOptimizer("automagic5")).toBe(true);
    expect(isSelfAdaptiveOptimizer("adamw")).toBe(false);
    expect(isSelfAdaptiveOptimizer("adamw8bit")).toBe(false);
  });

  test("old presets with AutoLithium fall back to Automagic3 without crashing", () => {
    const legacy = {
      name: "old",
      type: "character",
      advanced: { ...defaultAdvanced(), optimizer: "autolithium" },
      stages: [{ optimizer: "autolithium", scheduler: "cosine" }],
    };
    const preset = normalizePreset(
      legacy as unknown as Parameters<typeof normalizePreset>[0],
    );
    expect(preset.stages).toHaveLength(1);
    expect(preset.stages[0].optimizer).toBe("automagic3");
    expect(preset.stages[0].scheduler).toBe("constant");
  });

  test("old presets with runs and an advanced optimizer migrate to stages", () => {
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

  test("stored Automagic5-first stages keep their optimizer for validation", () => {
    const stages = draftStages([{ optimizer: "automagic5", scheduler: "cosine" }]);
    expect(stages).toHaveLength(1);
    expect(stages[0].optimizer).toBe("automagic5");
    expect(stages[0].scheduler).toBe("constant");
  });
});

describe("resolveStagePlan", () => {
  test("a single base stage gets the full total", () => {
    expect(resolveStagePlan([stage()], context())).toEqual([
      {
        steps: 800,
        learningRate: 0.0003,
        stepsAuto: true,
        learningRateAuto: true,
      },
    ]);
  });

  test("the default plan reserves 80% for the base and the rest for the finish", () => {
    expect(resolveStagePlan(defaultStages(), context())).toEqual([
      {
        steps: 640,
        learningRate: 0.0003,
        stepsAuto: true,
        learningRateAuto: true,
      },
      {
        steps: 160,
        learningRate: 0.00045,
        stepsAuto: true,
        learningRateAuto: true,
      },
    ]);
  });

  test("allocations sum to an odd total", () => {
    const plan = resolveStagePlan(defaultStages(), context(605));
    expect(plan.map((p) => p.steps)).toEqual([484, 121]);
    expect(plan.reduce((sum, p) => sum + p.steps, 0)).toBe(605);
  });

  test("multiple base stages split the base pool", () => {
    const plan = resolveStagePlan(
      [makeStage(), makeStage(), makeFinishStage()],
      context(),
    );
    expect(plan.map((p) => p.steps)).toEqual([320, 320, 160]);
  });

  test("multiple stages without an Automagic5 finish split the total", () => {
    const plan = resolveStagePlan([makeStage(), makeStage()], context(801));
    expect(plan.map((p) => p.steps)).toEqual([401, 400]);
    expect(plan.reduce((sum, p) => sum + p.steps, 0)).toBe(801);
  });

  test("explicit step and LR values win and the finish gets the remainder", () => {
    const plan = resolveStagePlan(
      [stage({ max_steps: "500", learning_rate: "0.0002" }), makeFinishStage()],
      context(),
    );
    expect(plan[0]).toEqual({
      steps: 500,
      learningRate: 0.0002,
      stepsAuto: false,
      learningRateAuto: false,
    });
    expect(plan[1]).toEqual({
      steps: 300,
      learningRate: 0.00045,
      stepsAuto: true,
      learningRateAuto: true,
    });
  });

  test("an explicit finish step count wins", () => {
    const plan = resolveStagePlan(
      [
        makeStage(),
        stage({ id: 2, optimizer: "automagic5", scheduler: "constant", max_steps: "100" }),
      ],
      context(),
    );
    expect(plan[0].steps).toBe(640);
    expect(plan[1].steps).toBe(100);
    expect(plan[1].stepsAuto).toBe(false);
  });
});

describe("training submission validation", () => {
  test("accepts the recommended default plan", () => {
    expect(
      validateTrainDrafts(defaultStages(), defaultAdvanced(), undefined, context()),
    ).toEqual([]);
  });

  test("accepts a legacy single Automagic3 stage", () => {
    const stages = [stage({ optimizer: "automagic3", scheduler: "constant" })];
    expect(validateTrainDrafts(stages, defaultAdvanced())).toEqual([]);
  });

  test("rejects invalid numbers and invalid batch size", () => {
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

  test("rejects a learning rate above the cap", () => {
    const errors = validateTrainDrafts(
      [stage({ learning_rate: "0.002" })],
      defaultAdvanced(),
      undefined,
      context(),
    );
    expect(
      errors.some(
        (e) => e.includes("outside the allowed range") && e.includes("0.001"),
      ),
    ).toBe(true);
  });

  test("rejects a learning rate below the floor", () => {
    const errors = validateTrainDrafts(
      [stage({ learning_rate: "0.000001" })],
      defaultAdvanced(),
      undefined,
      context(),
    );
    expect(
      errors.some(
        (e) => e.includes("outside the allowed range") && e.includes("0.00001"),
      ),
    ).toBe(true);
  });

  test("rejects Automagic5 as the first or only stage", () => {
    const only = validateTrainDrafts(
      [stage({ optimizer: "automagic5", scheduler: "constant" })],
      defaultAdvanced(),
      undefined,
      context(),
    );
    expect(only.some((e) => e.includes("finishing pass"))).toBe(true);
    expect(only.some((e) => e.includes("AdamW or Automagic3"))).toBe(true);

    const first = validateTrainDrafts(
      [
        stage({ optimizer: "automagic5", scheduler: "constant" }),
        stage({ id: 2 }),
      ],
      defaultAdvanced(),
      undefined,
      context(),
    );
    expect(first.some((e) => e.includes("AdamW or Automagic3"))).toBe(true);
  });

  test("rejects an Automagic5 stage that is not final", () => {
    const errors = validateTrainDrafts(
      [
        stage(),
        stage({ id: 2, optimizer: "automagic5", scheduler: "constant" }),
        stage({ id: 3 }),
      ],
      defaultAdvanced(),
      undefined,
      context(),
    );
    expect(errors.some((e) => e.includes("must be the final stage"))).toBe(true);
  });

  test("rejects a base plan below 80% of the total steps", () => {
    const stages = [stage({ max_steps: "400" }), makeFinishStage()];
    const errors = validateTrainDrafts(
      stages,
      defaultAdvanced(),
      undefined,
      context(),
    );
    const share = errors.find((e) => e.includes("80%"));
    expect(share).toBeDefined();
    expect(share).toContain("400");
    expect(share).toContain("800");
  });

  test("accepts a base plan at exactly 80% of the total steps", () => {
    const stages = [stage({ max_steps: "640" }), makeFinishStage()];
    expect(
      validateTrainDrafts(stages, defaultAdvanced(), undefined, context()),
    ).toEqual([]);
  });

  test("structural checks still work without a context", () => {
    const errors = validateTrainDrafts(
      [stage({ optimizer: "automagic5", scheduler: "constant" })],
      defaultAdvanced(),
    );
    expect(errors.some((e) => e.includes("finishing pass"))).toBe(true);
  });
});

describe("trainWarnings", () => {
  test("the recommended default plan has no warnings", () => {
    expect(trainWarnings(defaultStages(), context())).toEqual([]);
  });

  test("warns when the resolved total is outside the recommended range", () => {
    const high = trainWarnings([makeStage()], context(2500));
    expect(high.some((w) => w.includes("2500") && w.includes("600 to 2000"))).toBe(
      true,
    );
    const low = trainWarnings([makeStage()], context(500));
    expect(low.some((w) => w.includes("500") && w.includes("600 to 2000"))).toBe(
      true,
    );
  });

  test("warns when the finish LR is below 1.5x the base LR", () => {
    const stages = [
      makeStage(),
      stage({ id: 2, optimizer: "automagic5", scheduler: "constant", learning_rate: "0.0003" }),
    ];
    const warnings = trainWarnings(stages, context());
    const warning = warnings.find((w) => w.includes("0.00045"));
    expect(warning).toBeDefined();
    expect(warning).toContain("1.5x");
  });

  test("does not warn when the finish LR meets the recommendation", () => {
    const stages = [
      makeStage(),
      stage({ id: 2, optimizer: "automagic5", scheduler: "constant", learning_rate: "0.00045" }),
    ];
    expect(trainWarnings(stages, context())).toEqual([]);
  });

  test("compares against the previous stage LR clamped to the maximum", () => {
    const stages = [
      stage({ learning_rate: "0.0008" }),
      stage({
        id: 2,
        optimizer: "automagic5",
        scheduler: "constant",
        learning_rate: "0.0009",
      }),
    ];
    const warnings = trainWarnings(stages, context());
    const warning = warnings.find((w) => w.includes("0.001"));
    expect(warning).toBeDefined();
  });
});

describe("buildTrainRequest", () => {
  test("always sends explicit steps and LR resolved from the context", () => {
    const body = buildTrainRequest({
      dataset: "data",
      type: "character",
      name: "",
      advanced: defaultAdvanced(),
      stages: defaultStages(),
      context: context(),
    });
    expect(body.max_steps).toBeUndefined();
    expect(body.lr).toBeUndefined();
    expect(body.stages).toEqual([
      {
        max_steps: 640,
        learning_rate: 0.0003,
        optimizer: "adamw",
        scheduler: "cosine",
      },
      {
        max_steps: 160,
        learning_rate: 0.00045,
        optimizer: "automagic5",
        scheduler: "constant",
      },
    ]);
  });

  test("falls back to the type and batch size budget without a context", () => {
    const body = buildTrainRequest({
      dataset: "data",
      type: "style",
      name: "",
      advanced: { ...defaultAdvanced(), batch_size: "2" },
      stages: defaultStages(),
    });
    expect(body.stages).toEqual([
      {
        max_steps: 1600,
        learning_rate: 0.00015,
        optimizer: "adamw",
        scheduler: "cosine",
      },
      {
        max_steps: 400,
        learning_rate: 0.000225,
        optimizer: "automagic5",
        scheduler: "constant",
      },
    ]);
  });

  test("explicit step and LR overrides win", () => {
    const body = buildTrainRequest({
      dataset: "data",
      type: "concept",
      name: "",
      advanced: defaultAdvanced(),
      stages: [
        stage({
          max_steps: "500",
          learning_rate: "0.0002",
          optimizer: "automagic3",
          scheduler: "constant",
        }),
      ],
      context: context(),
    });
    expect(body.stages).toEqual([
      {
        max_steps: 500,
        learning_rate: 0.0002,
        optimizer: "automagic3",
        scheduler: "constant",
      },
    ]);
  });

  test("sends per-stage AdamW scheduler settings and constant for self-adaptive", () => {
    const body = buildTrainRequest({
      dataset: "data",
      type: "character",
      name: "",
      advanced: defaultAdvanced(),
      context: context(),
      stages: [
        stage({
          max_steps: "400",
          learning_rate: "0.0002",
          optimizer: "adamw",
          scheduler: "cosine",
          lr_warmup_steps: "0.1",
          lr_scheduler_power: "5",
        }),
        stage({
          id: 2,
          max_steps: "160",
          learning_rate: "0.00045",
          optimizer: "automagic5",
          scheduler: "cosine",
        }),
      ],
    });
    expect(body.stages[0]).toEqual({
      max_steps: 400,
      learning_rate: 0.0002,
      optimizer: "adamw",
      scheduler: "cosine",
      lr_warmup_steps: 0.1,
    });
    expect(body.stages[1]).toEqual({
      max_steps: 160,
      learning_rate: 0.00045,
      optimizer: "automagic5",
      scheduler: "constant",
    });
  });

  test("sends the selected base optimizer with the self-adaptive scheduler rule", () => {
    const body = buildTrainRequest({
      dataset: "data",
      type: "character",
      name: "",
      advanced: defaultAdvanced(),
      context: context(),
      stages: [stage({ optimizer: "automagic3", scheduler: "cosine" })],
    });
    expect(body.stages[0]).toEqual({
      max_steps: 800,
      learning_rate: 0.0003,
      optimizer: "automagic3",
      scheduler: "constant",
    });
  });
});

describe("planSummary", () => {
  const resolved = {
    steps: 800,
    learningRate: 0.0003,
    stepsAuto: true,
    learningRateAuto: true,
  };

  test("describes an AdamW stage with its scheduler", () => {
    expect(
      planSummary({ optimizer: "adamw", scheduler: "cosine" }, resolved),
    ).toBe("800 steps at LR 0.0003 · AdamW + cosine");
  });

  test("describes a self-adaptive stage", () => {
    expect(
      planSummary({ optimizer: "automagic5", scheduler: "constant" }, resolved),
    ).toBe("800 steps at LR 0.0003 · Automagic5 (self-adaptive)");
  });
});
