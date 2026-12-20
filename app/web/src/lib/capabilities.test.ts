import { describe, expect, test } from "bun:test";

import type { Capabilities } from "../api";
import {
  downloadUnavailableNotice,
  enhanceUnavailableNotice,
  sidecarAvailable,
} from "./capabilities";

const bothPresent: Capabilities = {
  sidecars: { download: true, enhance: true },
  missing: [],
  sidecars_dir: "/app/bin",
};

const downloadMissing: Capabilities = {
  sidecars: { download: false, enhance: true },
  missing: ["download"],
  sidecars_dir: "/app/bin",
};

const enhanceMissing: Capabilities = {
  sidecars: { download: true, enhance: false },
  missing: ["enhance"],
  sidecars_dir: "/app/bin",
};

const allMissing: Capabilities = {
  sidecars: { download: false, enhance: false },
  missing: ["download", "enhance"],
  sidecars_dir: "/app/bin",
};

describe("sidecarAvailable", () => {
  test("both sidecars present makes both components available", () => {
    expect(sidecarAvailable(bothPresent, "download")).toBe(true);
    expect(sidecarAvailable(bothPresent, "enhance")).toBe(true);
  });

  test("an explicit false disables only that component", () => {
    expect(sidecarAvailable(downloadMissing, "download")).toBe(false);
    expect(sidecarAvailable(downloadMissing, "enhance")).toBe(true);
    expect(sidecarAvailable(enhanceMissing, "download")).toBe(true);
    expect(sidecarAvailable(enhanceMissing, "enhance")).toBe(false);
  });

  test("unknown, loading or failed capabilities never disable a feature", () => {
    expect(sidecarAvailable(null, "download")).toBe(true);
    expect(sidecarAvailable(null, "enhance")).toBe(true);
  });
});

describe("downloadUnavailableNotice", () => {
  test("is absent while download is available or capabilities are unknown", () => {
    expect(downloadUnavailableNotice(bothPresent)).toBeNull();
    expect(downloadUnavailableNotice(null)).toBeNull();
    expect(downloadUnavailableNotice(enhanceMissing)).toBeNull();
  });

  test("explains the download component is missing and what still works", () => {
    const text = downloadUnavailableNotice(downloadMissing);
    expect(text).toContain("unavailable in this build");
    expect(text).toContain("download");
    expect(text).toContain("prep");
    expect(text).toContain("validation");
    expect(text).toContain("training");
  });

  test("shows when every sidecar is missing", () => {
    expect(downloadUnavailableNotice(allMissing)).not.toBeNull();
  });
});

describe("enhanceUnavailableNotice", () => {
  test("is absent while enhance is available or capabilities are unknown", () => {
    expect(enhanceUnavailableNotice(bothPresent)).toBeNull();
    expect(enhanceUnavailableNotice(null)).toBeNull();
    expect(enhanceUnavailableNotice(downloadMissing)).toBeNull();
  });

  test("explains enhance is missing and the other prep stages still work", () => {
    const text = enhanceUnavailableNotice(enhanceMissing);
    expect(text).toContain("unavailable in this build");
    expect(text?.toLowerCase()).toContain("enhance");
    expect(text).toContain("other prep stages");
  });

  test("shows when every sidecar is missing", () => {
    expect(enhanceUnavailableNotice(allMissing)).not.toBeNull();
  });
});
