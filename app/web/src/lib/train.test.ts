import { describe, expect, test } from "bun:test";
import {
  STRATEGY_IDS,
  buildTrainRequest,
  cloneRun,
  defaultAdvanced,
  makeRun,
  transitionRunsForType,
  validateTrainDrafts,
  type RunDraft,
} from "./train";

const run = (patch: Partial<RunDraft> = {}): RunDraft => ({
  id: 1,
  label: "A",
  optimizer: "",
  scheduler: "",
  max_steps: "",
  learning_rate: "",
  strategy: "",
  ...patch,
});

describe("training run transitions", () => {
  test("concept gets a strategy for every run", () => {
    const runs = transitionRunsForType([run()], "concept");
    expect(runs.map((r) => r.strategy)).toEqual(STRATEGY_IDS);
    expect(transitionRunsForType(runs, "character").every((r) => r.strategy === "")).toBe(true);
  });

  test("preserves valid concept strategies and fills missing ones", () => {
    const runs = transitionRunsForType(
      [run({ id: 2, strategy: "cosine-floor" }), run({ id: 3, label: "B" })],
      "concept",
    );
    expect(runs[0].strategy).toBe("cosine-floor");
    expect(STRATEGY_IDS as string[]).toContain(runs[1].strategy);
  });

  test("entering concept clears scheduler and Automagic3", () => {
    const runs = transitionRunsForType(
      [
        run({ id: 2, label: "A", strategy: "constant", scheduler: "cosine", optimizer: "Automagic3" }),
        run({ id: 3, label: "B", strategy: "cosine-floor", optimizer: "AdamW8Bit" }),
      ],
      "concept",
    );
    expect(runs[0].scheduler).toBe("");
    expect(runs[0].optimizer).toBe("");
    expect(runs[1].optimizer).toBe("AdamW8Bit");
  });

  test("cloneRun assigns a fresh id", () => {
    const a = makeRun();
    const b = cloneRun(a);
    expect(b.id).not.toBe(a.id);
    expect(b.label).toBe(a.label);
  });
});

describe("training submission validation", () => {
  test("accepts a valid comparison plan", () => {
    const runs = [
      run({ label: "A", strategy: "constant" }),
      run({ id: 2, label: "B", strategy: "cosine-floor" }),
    ];
    expect(validateTrainDrafts(runs, "concept", defaultAdvanced())).toEqual([]);
  });

  test("rejects bad labels, missing strategies, and invalid numbers", () => {
    const errors = validateTrainDrafts(
      [run({ label: "bad label", strategy: "" }), run({ id: 2, label: "bad label", max_steps: "-2" })],
      "concept",
      { ...defaultAdvanced(), batch_size: "0" },
    );
    expect(errors.some((e) => e.includes("label"))).toBe(true);
    expect(errors.some((e) => e.includes("strategy"))).toBe(true);
    expect(errors.some((e) => e.includes("batch size"))).toBe(true);
    // Per-run steps/LR are never sent for multi-run concept plans, so they
    // are not validated there; a character plan validates them.
    expect(errors.some((e) => e.includes("max steps"))).toBe(false);
    const characterErrors = validateTrainDrafts(
      [run({ max_steps: "-2" })],
      "character",
      defaultAdvanced(),
    );
    expect(characterErrors.some((e) => e.includes("max steps"))).toBe(true);
  });

  test("rejects an invalid LoRA name", () => {
    const errors = validateTrainDrafts(
      [run()],
      "character",
      defaultAdvanced(),
      "../evil",
    );
    expect(errors.some((e) => e.includes("LoRA name"))).toBe(true);
    expect(
      validateTrainDrafts([run()], "character", defaultAdvanced(), "My-LoRA_1"),
    ).toEqual([]);
  });

  test("concept plans never send per-run steps, lr, or scheduler", () => {
    const body = buildTrainRequest({
      dataset: "data",
      type: "concept",
      name: "",
      advanced: defaultAdvanced(),
      runs: [
        run({ label: "A", strategy: "constant", max_steps: "900", learning_rate: "0.5", scheduler: "cosine" }),
        run({ id: 2, label: "B", strategy: "cosine-floor" }),
      ],
    });
    expect(body.runs.every((r) => r.max_steps == null)).toBe(true);
    expect(body.runs.every((r) => r.learning_rate == null)).toBe(true);
    expect(body.runs.every((r) => r.scheduler == null)).toBe(true);
  });

  test("builds comparison requests with per-run strategies", () => {
    const body = buildTrainRequest({
      dataset: "data",
      type: "concept",
      name: "",
      advanced: defaultAdvanced(),
      runs: [run({ label: "A", strategy: "constant" }), run({ id: 2, label: "B", strategy: "cosine-floor" })],
    });
    expect(body.runs.map((r) => r.strategy)).toEqual(["constant", "cosine-floor"]);
    expect(body.lr).toBeUndefined();
  });
});
