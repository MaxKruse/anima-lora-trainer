import { describe, expect, test } from "bun:test";
import { validationFolderLabel, validationStatus } from "./validation";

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
});
