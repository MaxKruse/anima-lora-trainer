import { describe, expect, test } from "bun:test";
import {
  AUTOMAGIC5_STEP_FACTOR,
  automagic5StepHint,
  buildTrainRequest,
  cloneStage,
  defaultAdvanced,
  makeStage,
  planSummary,
  validateTrainDrafts,
  type StageDraft,
} from "./train";

const stage = (patch: Partial<StageDraft> = {}): StageDraft => ({
  id: 1,
  max_steps: "",
  learning_rate: "",
  ...patch,
});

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
    expect(planSummary(defaults(800, 2), "automagic3")).toBe(
      "800 steps · LR self-adapting (Automagic3)",
    );
  });

  test("hides missing previews", () => {
    expect(planSummary(null, "automagic3")).toBe("");
  });

  test("names the selected optimizer", () => {
    expect(planSummary(defaults(800, 2), "automagic5")).toContain(
      "(Automagic5)",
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
    expect(body.max_steps).toBe(500);
    expect(body.lr).toBe(0.0002);
    expect(body.stages).toEqual([]);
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
      { max_steps: 400, learning_rate: 0.0002 },
      { max_steps: 600, learning_rate: 0.0001 },
    ]);
    expect(body.lr).toBeUndefined();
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
    expect(defaultAdvanced().optimizer).toBe("automagic3");
  });

  test("sends the selected optimizer, null for the default", () => {
    const base = {
      dataset: "data",
      type: "character" as const,
      name: "",
      stages: [stage()],
    };
    const am5 = buildTrainRequest({
      ...base,
      advanced: { ...defaultAdvanced(), optimizer: "automagic5" },
    });
    expect(am5.optimizer).toBe("automagic5");
    const am3 = buildTrainRequest({
      ...base,
      advanced: defaultAdvanced(),
    });
    expect(am3.optimizer).toBeNull();
  });
});
