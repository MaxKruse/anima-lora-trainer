import { describe, expect, test } from "bun:test";

import type { CleanupPlan, CleanupTarget } from "../api";
import {
  AREA_LABELS,
  AREA_ORDER,
  CLEANUP_LABELS,
  cleanupSummary,
  deleteNameMatches,
  freedBytesMessage,
  needsPrepConfirmation,
} from "./lifecycle";

describe("needsPrepConfirmation", () => {
  test("dedupe with apply needs confirmation", () => {
    expect(needsPrepConfirmation(["dedupe"], true)).toBe(true);
  });

  test("dedupe dry run does not", () => {
    expect(needsPrepConfirmation(["dedupe"], false)).toBe(false);
  });

  test("the crop sweep always needs confirmation", () => {
    expect(needsPrepConfirmation(["crop"], false)).toBe(true);
  });

  test("non-destructive stages do not", () => {
    expect(needsPrepConfirmation(["extract", "cluster", "materialize"], false)).toBe(
      false,
    );
    expect(needsPrepConfirmation([], true)).toBe(false);
  });
});

describe("deleteNameMatches", () => {
  test("requires an exact match", () => {
    expect(deleteNameMatches("sample", "sample")).toBe(true);
    expect(deleteNameMatches("Sample", "sample")).toBe(false);
    expect(deleteNameMatches("sample ", "sample")).toBe(false);
    expect(deleteNameMatches("", "sample")).toBe(false);
  });
});

describe("cleanup copy", () => {
  const plan: CleanupPlan = {
    target: "downloads" as CleanupTarget,
    exists: true,
    files: 12,
    bytes: 3 * 1024 * 1024,
    warnings: [],
    blocked: null,
    runs: null,
  };

  test("cleanupSummary states counts and bytes", () => {
    expect(cleanupSummary(plan)).toBe("12 file(s), 3.0 MB");
  });

  test("freedBytesMessage states the feedback after a run", () => {
    expect(
      freedBytesMessage({ freed_bytes: 1024 * 1024, files_removed: 3 }),
    ).toBe("Freed 1.0 MB (3 file(s))");
  });

  test("every area and cleanup target has a label", () => {
    for (const area of AREA_ORDER) {
      expect(AREA_LABELS[area]).toBeTruthy();
    }
    const targets: CleanupTarget[] = [
      "downloads",
      "scratch",
      "checkpoints",
      "work",
      "all-work",
    ];
    for (const target of targets) {
      expect(CLEANUP_LABELS[target]).toBeTruthy();
    }
  });
});