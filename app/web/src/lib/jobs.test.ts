import { describe, expect, test } from "bun:test";
import { phaseLabel, resumeSequence, shouldApplyStreamEvent } from "./jobs";

describe("job stream sequencing", () => {
  test("resumes after the newest snapshot or received event", () => {
    expect(resumeSequence(10, 4)).toBe(10);
    expect(resumeSequence(4, 10)).toBe(10);
  });

  test("drops duplicate replay events", () => {
    expect(shouldApplyStreamEvent(11, 10)).toBe(true);
    expect(shouldApplyStreamEvent(10, 10)).toBe(false);
    expect(shouldApplyStreamEvent(9, 10)).toBe(false);
  });

  test("does not turn a zero-based phase into a one-based label", () => {
    expect(phaseLabel(0, 2)).toContain("0");
    expect(phaseLabel(0, 2)).not.toContain("1/2");
  });
});
