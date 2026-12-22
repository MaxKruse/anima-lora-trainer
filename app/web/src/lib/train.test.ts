import { describe, expect, test } from "bun:test";
import {
  AUTOMAGIC5_STEP_FACTOR,
  automagic5StepHint,
  buildTrainRequest,
  cloneRun,
  defaultAdvanced,
  makeRun,
  planSummary,
  validateTrainDrafts,
  type RunDraft,
} from "./train";

const run = (patch: Partial<RunDraft> = {}): RunDraft => ({
  id: 1,
  label: "A",
  max_steps: "",
  learning_rate: "",
  ...patch,
});

describe("training runs", () => {
  test("cloneRun assigns a fresh id", () => {
    const a = makeRun();
    const b = cloneRun(a);
    expect(b.id).not.toBe(a.id);
    expect(b.label).toBe(a.label);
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

  test("describes an automatic plan", () => {
    expect(planSummary(defaults(800, 2), "", "automagic3")).toBe(
      "800 steps · repeats 2 · one run, LR self-adapting (Automagic3)",
    );
  });

  test("marks manual repeats and hides missing previews", () => {
    expect(planSummary(defaults(500, 4), "3", "automagic3")).toContain(
      "repeats 3 (manual)",
    );
    expect(planSummary(null, "", "automagic3")).toBe("");
  });

  test("names the selected optimizer", () => {
    expect(planSummary(defaults(800, 2), "", "automagic5")).toContain(
      "(Automagic5)",
    );
  });
});

describe("training submission validation", () => {
  test("accepts a valid comparison plan", () => {
    const runs = [run({ label: "A" }), run({ id: 2, label: "B" })];
    expect(validateTrainDrafts(runs, defaultAdvanced())).toEqual([]);
  });

  test("rejects bad labels and invalid numbers, including concept runs", () => {
    const errors = validateTrainDrafts(
      [run({ label: "bad label" }), run({ id: 2, label: "bad label", max_steps: "-2" })],
      { ...defaultAdvanced(), batch_size: "0" },
    );
    expect(errors.some((e) => e.includes("label"))).toBe(true);
    expect(errors.some((e) => e.includes("max steps"))).toBe(true);
    expect(errors.some((e) => e.includes("batch size"))).toBe(true);
  });

  test("rejects an invalid LoRA name", () => {
    const errors = validateTrainDrafts(
      [run()],
      defaultAdvanced(),
      "../evil",
    );
    expect(errors.some((e) => e.includes("LoRA name"))).toBe(true);
    expect(
      validateTrainDrafts([run()], defaultAdvanced(), "My-LoRA_1"),
    ).toEqual([]);
  });

  test("builds a single-run request with step and LR overrides", () => {
    const body = buildTrainRequest({
      dataset: "data",
      type: "concept",
      name: "",
      advanced: defaultAdvanced(),
      runs: [run({ max_steps: "500", learning_rate: "0.0002" })],
    });
    expect(body.max_steps).toBe(500);
    expect(body.lr).toBe(0.0002);
    expect(body.runs).toEqual([]);
  });

  test("builds comparison requests with independent per-run overrides", () => {
    const body = buildTrainRequest({
      dataset: "data",
      type: "concept",
      name: "",
      advanced: defaultAdvanced(),
      runs: [
        run({ label: "A", max_steps: "400", learning_rate: "0.0002" }),
        run({ id: 2, label: "B", max_steps: "600", learning_rate: "0.0001" }),
      ],
    });
    expect(body.runs).toEqual([
      { label: "A", max_steps: 400, learning_rate: 0.0002 },
      { label: "B", max_steps: 600, learning_rate: 0.0001 },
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
      runs: [run()],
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
