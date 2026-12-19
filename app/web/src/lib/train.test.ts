import { describe, expect, test } from "bun:test";
import {
  buildTrainRequest,
  cloneRun,
  defaultAdvanced,
  makeRun,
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
