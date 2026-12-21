import { describe, expect, test } from "bun:test";
import {
  checkTone,
  formatBytes,
  isFirstRun,
  missingModelKeys,
  queryHint,
  setupInstructions,
} from "./setup";
import type { ModelFile, PreflightView, SettingsView } from "../api";

describe("checkTone", () => {
  test("maps each status to its shared chip class", () => {
    expect(checkTone("ok")).toBe("chip-ok");
    expect(checkTone("warning")).toBe("chip-warn");
    expect(checkTone("blocking")).toBe("chip-danger");
  });
});

describe("formatBytes", () => {
  test("uses GB, MB and KB like the backend copy", () => {
    expect(formatBytes(4182218328)).toBe("3.9 GB");
    expect(formatBytes(253806246)).toBe("242.0 MB");
    expect(formatBytes(2048)).toBe("2 KB");
    expect(formatBytes(0)).toBe("1 KB");
  });
});

describe("isFirstRun", () => {
  const settings = (configExists: boolean): SettingsView =>
    ({ config_exists: configExists }) as SettingsView;
  const preflight = (modelsBlocking: boolean): PreflightView =>
    ({
      checks: [
        {
          id: "models",
          label: "Base models",
          status: modelsBlocking ? "blocking" : "ok",
          detail: "",
          action: null,
          action_label: null,
        },
      ],
    }) as PreflightView;

  test("true when there is no config file and models are missing", () => {
    expect(isFirstRun(settings(false), preflight(true))).toBe(true);
  });
  test("false once the app owns a config file", () => {
    expect(isFirstRun(settings(true), preflight(true))).toBe(false);
  });
  test("false once the models are in place", () => {
    expect(isFirstRun(settings(false), preflight(false))).toBe(false);
  });
  test("false while the views are still loading", () => {
    expect(isFirstRun(null, null)).toBe(false);
  });
});

describe("missingModelKeys", () => {
  const file = (key: string, state: ModelFile["state"]): ModelFile =>
    ({ key, state }) as ModelFile;

  test("lists everything that is not present", () => {
    expect(
      missingModelKeys([
        file("diffusion_model", "present"),
        file("text_encoder", "missing"),
        file("vae", "incomplete"),
      ]),
    ).toEqual(["text_encoder", "vae"]);
  });
});

describe("queryHint", () => {
  test("guides the input per default query mode", () => {
    expect(queryHint("auto")).toContain("username");
    expect(queryHint("user")).toBe("username");
    expect(queryHint("query")).toBe("comma-separated queries");
    expect(queryHint("file")).toContain("text file");
  });
});

describe("setupInstructions", () => {
  test("install-uv carries the winget and script options", () => {
    const info = setupInstructions("install-uv");
    expect(info).not.toBeNull();
    expect(info!.lines.join("\n")).toContain("winget");
    expect(info!.lines.join("\n")).toContain("astral.sh");
  });
  test("install-webview2 carries the runtime download", () => {
    const info = setupInstructions("install-webview2");
    expect(info).not.toBeNull();
    expect(info!.lines.join("\n")).toContain("webview2");
  });
  test("in-app actions and unknown ones have no instructions", () => {
    expect(setupInstructions("download-models")).toBeNull();
    expect(setupInstructions(null)).toBeNull();
  });

  test("rule34-credentials carries the account page, settings location and API limit", () => {
    const info = setupInstructions("rule34-credentials");
    expect(info).not.toBeNull();
    const text = info!.lines.join("\n");
    expect(text).toContain(
      "https://rule34.xxx/index.php?page=account&s=options",
    );
    expect(text).toContain("Account > Options > API Access Credentials");
    expect(text).toContain("Settings > Download defaults");
    expect(text).toContain("60");
  });
});
