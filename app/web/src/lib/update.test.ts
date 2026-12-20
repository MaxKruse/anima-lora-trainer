import { describe, expect, test } from "bun:test";

import type { UpdateCheckView } from "../api";
import { isDevBuild, updateSummary } from "./update";

const base: UpdateCheckView = {
  current_version: "1.0.0",
  latest_version: "1.1.0",
  update_available: true,
  url: "https://github.com/MaxKruse/anima-lora-trainer/releases/tag/v1.1.0",
  published_at: "2026-12-19T10:00:00Z",
  notes: "notes",
  checked_at: 1700000000,
  error: null,
};

const DASHES = /[\u2013\u2014]/;

describe("updateSummary", () => {
  test("announces an available update with both versions", () => {
    const text = updateSummary(base);
    expect(text).toBe("Update 1.1.0 is available (you have 1.0.0).");
    expect(text).not.toMatch(DASHES);
  });

  test("confirms when the app is up to date", () => {
    const text = updateSummary({
      ...base,
      update_available: false,
      latest_version: "1.0.0",
    });
    expect(text).toBe("You are on the latest version (1.0.0).");
    expect(text).not.toMatch(DASHES);
  });

  test("says so for a dev build and names the latest release", () => {
    const view = {
      ...base,
      current_version: "dev",
      error: "current app version 'dev' is not a semver version",
    };
    const text = updateSummary(view);
    expect(text).toBe("Development build - latest release is 1.1.0.");
    expect(text).not.toMatch(DASHES);
  });

  test("dev build without a release reports the failure reason", () => {
    const view = {
      ...base,
      current_version: "dev",
      latest_version: null,
      update_available: false,
      error: "network error (offline)",
    };
    expect(updateSummary(view)).toBe(
      "Development build - update check failed: network error (offline)",
    );
  });

  test("shows the backend error in a muted-friendly sentence", () => {
    const view = {
      ...base,
      latest_version: null,
      update_available: false,
      error: "network error (dns failure)",
    };
    expect(updateSummary(view)).toBe(
      "Update check failed: network error (dns failure)",
    );
  });

  test("handles a missing release version", () => {
    const view = {
      ...base,
      latest_version: null,
      update_available: false,
      error: null,
    };
    expect(updateSummary(view)).toBe(
      "Update check failed: no release version reported.",
    );
  });
});

describe("isDevBuild", () => {
  test("is true only for the dev app version", () => {
    expect(isDevBuild({ ...base, current_version: "dev" })).toBe(true);
    expect(isDevBuild(base)).toBe(false);
  });
});
