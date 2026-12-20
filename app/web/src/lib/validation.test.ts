import { describe, expect, test } from "bun:test";
import { ApiError } from "./errors";
import {
  isDatasetMissingError,
  staleReasonText,
  validationFolderLabel,
  validationStatus,
} from "./validation";

describe("validationFolderLabel", () => {
  test("labels root subsets without duplicating img", () => {
    expect(validationFolderLabel("")).toBe("img/");
    expect(validationFolderLabel(".")).toBe("img/");
    expect(validationFolderLabel("img")).toBe("img/");
    expect(validationFolderLabel("img/")).toBe("img/");
  });

  test("labels nested subsets relative to the dataset root", () => {
    expect(validationFolderLabel("characters")).toBe("img/characters/");
    expect(validationFolderLabel("img/characters")).toBe("img/characters/");
  });
});

describe("validationStatus", () => {
  const status = (validated: boolean, stale: boolean, validation: { fingerprint?: string } | null) =>
    validationStatus({ validated, validation_stale: stale, validation });

  test("validated datasets are ok", () => {
    expect(status(true, false, null)).toEqual({ label: "validated", tone: "ok" });
  });

  test("stale validations ask for a re-run", () => {
    expect(status(false, true, { fingerprint: "abc" }).label).toBe("changed - re-validate");
    expect(status(false, true, { fingerprint: "abc" }).title).toContain(
      "changed since validation",
    );
    expect(status(false, true, {}).title).toContain("before dataset fingerprinting");
  });

  test("never-validated datasets are not validated", () => {
    expect(status(false, false, null)).toEqual({ label: "not validated", tone: "warn" });
  });

  test("moved datasets get the moved chip copy", () => {
    const moved = validationStatus({
      validated: false,
      validation_stale: true,
      validation: { fingerprint: "abc" },
      validation_stale_reason: "moved",
    });
    expect(moved.tone).toBe("warn");
    expect(moved.label).toBe("moved - re-validate");
    expect(moved.title).toBe(
      "This dataset folder moved since it was validated - run Validate again.",
    );
  });

  test("changed datasets keep the changed chip label with reason copy", () => {
    const changed = validationStatus({
      validated: false,
      validation_stale: true,
      validation: { fingerprint: "abc" },
      validation_stale_reason: "changed",
    });
    expect(changed.label).toBe("changed - re-validate");
    expect(changed.title).toBe(
      "This dataset changed since it was validated - run Validate again.",
    );
  });
});

describe("staleReasonText", () => {
  test("explains a moved dataset folder", () => {
    expect(
      staleReasonText({ validation_stale_reason: "moved", validation: { fingerprint: "abc" } }),
    ).toBe("This dataset folder moved since it was validated - run Validate again.");
  });

  test("explains changed dataset content", () => {
    expect(
      staleReasonText({ validation_stale_reason: "changed", validation: { fingerprint: "abc" } }),
    ).toBe("This dataset changed since it was validated - run Validate again.");
  });

  test("explains invalid, legacy and unreadable markers", () => {
    expect(
      staleReasonText({ validation_stale_reason: "invalid", validation: { fingerprint: "abc" } }),
    ).toBe("This validation marker is invalid - run Validate again.");
    expect(
      staleReasonText({ validation_stale_reason: "invalid", validation: {} }),
    ).toBe("This validation predates dataset fingerprinting - run Validate again.");
    expect(
      staleReasonText({ validation_stale_reason: "unreadable", validation: null }),
    ).toBe("The validation marker could not be read - run Validate again.");
  });

  test("falls back to the generic copy when the backend has no reason", () => {
    expect(
      staleReasonText({ validation_stale_reason: null, validation: { fingerprint: "abc" } }),
    ).toBe("This dataset changed since it was validated - run Validate again.");
    expect(staleReasonText({ validation: {} })).toBe(
      "This validation predates dataset fingerprinting - run Validate again.",
    );
  });
});

describe("isDatasetMissingError", () => {
  test("classifies a 404 dataset-not-found response", () => {
    const missing = new ApiError(404, JSON.stringify({ detail: "dataset not found" }));
    expect(isDatasetMissingError(missing)).toBe(true);
  });

  test("ignores other failures and other 404s", () => {
    expect(isDatasetMissingError(new ApiError(404, JSON.stringify({ detail: "other" })))).toBe(
      false,
    );
    expect(
      isDatasetMissingError(new ApiError(500, JSON.stringify({ detail: "dataset not found" }))),
    ).toBe(false);
    expect(isDatasetMissingError(new Error("dataset not found"))).toBe(false);
  });
});
