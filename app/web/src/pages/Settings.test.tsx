import { beforeEach, describe, expect, mock, test } from "bun:test";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import {
  fakeApi,
  sampleAbout,
  sampleHub,
  sampleModels,
  samplePreflight,
  sampleSettings,
  sampleUpdate,
} from "../test/fakeApi";

mock.module("../api", () => ({ api: fakeApi }));

import Settings from "./Settings";

const LABELS = [
  "Dataset folder",
  "Models folder",
  "rate (files/min)",
  "max files",
  "rule34 API key",
  "rule34 user ID",
  "default query mode",
  "default type",
  "default batch size",
  "character steps (bs 4)",
  "style steps (bs 4)",
  "concept steps (bs 4)",
];

beforeEach(() => {
  localStorage.clear();
  fakeApi.settings.mockReset();
  fakeApi.settings.mockResolvedValue(sampleSettings());
  fakeApi.saveSettings.mockReset();
  fakeApi.saveSettings.mockImplementation(async () => ({
    ...sampleSettings(),
    restart_required: [],
  }));
  fakeApi.preflight.mockReset();
  fakeApi.preflight.mockResolvedValue(samplePreflight());
  fakeApi.models.mockReset();
  fakeApi.models.mockResolvedValue(sampleModels());
  fakeApi.modelsHub.mockReset();
  fakeApi.modelsHub.mockResolvedValue(sampleHub());
  fakeApi.about.mockReset();
  fakeApi.about.mockResolvedValue(sampleAbout());
  fakeApi.updateCheck.mockReset();
  fakeApi.updateCheck.mockResolvedValue(sampleUpdate());
});

async function renderSettings() {
  const user = userEvent.setup();
  render(<Settings onStarted={mock(() => {})} />);
  await screen.findByLabelText("Dataset folder");
  await waitFor(() =>
    expect(screen.getByRole("button", { name: "Check again" })).toBeTruthy(),
  );
  return user;
}

describe("Settings form accessibility", () => {
  test("every form control has a real label association via htmlFor and id", async () => {
    await renderSettings();
    for (const labelText of LABELS) {
      const control = screen.getByLabelText(labelText) as HTMLInputElement;
      expect(control.id).toBeTruthy();
      expect(["INPUT", "SELECT"]).toContain(control.tagName);
      const label = document.querySelector(`label[for="${control.id}"]`);
      expect(label?.textContent).toBe(labelText);
    }
    const selects = LABELS.filter(
      (label) => (screen.getByLabelText(label) as HTMLElement).tagName === "SELECT",
    );
    expect(selects).toEqual(["default query mode", "default type"]);
  });

  test("tabbing reaches Save settings after all form fields in order", async () => {
    const user = await renderSettings();
    const save = screen.getByRole("button", { name: "Save settings" });
    const expected = LABELS.map((label) => screen.getByLabelText(label) as HTMLElement);
    expected.push(save);

    const seen: HTMLElement[] = [];
    await user.tab();
    for (let step = 0; step < 30; step++) {
      const active = document.activeElement as HTMLElement;
      seen.push(active);
      if (active === save) break;
      await user.tab();
    }
    const relevant = seen.filter((el) => expected.includes(el));
    expect(relevant).toEqual(expected);
  });

  test("saving sends only changed keys and reports the restart requirement", async () => {
    const user = await renderSettings();
    fakeApi.saveSettings.mockResolvedValue({
      ...sampleSettings(),
      settings: { ...sampleSettings().settings, dataset_dir: "D:/data" },
      restart_required: ["dataset_dir"],
    });
    const datasetFolder = screen.getByLabelText("Dataset folder");
    await user.type(datasetFolder, "D:/data");
    await user.click(screen.getByRole("button", { name: "Save settings" }));
    await waitFor(() =>
      expect(fakeApi.saveSettings).toHaveBeenCalledWith({ dataset_dir: "D:/data" }),
    );
    expect(await screen.findByText("Settings saved.")).toBeTruthy();
    expect(
      await screen.findByText("Restart the app to apply: dataset_dir."),
    ).toBeTruthy();
  });

  test("saving changed default steps sends the full training patch", async () => {
    const user = await renderSettings();
    const styleSteps = screen.getByLabelText("style steps (bs 4)");
    await user.clear(styleSteps);
    await user.type(styleSteps, "2000");
    await user.click(screen.getByRole("button", { name: "Save settings" }));
    await waitFor(() =>
      expect(fakeApi.saveSettings).toHaveBeenCalledWith({
        training: {
          default_type: "character",
          default_batch_size: 4,
          default_preset: null,
          default_steps_character: 1000,
          default_steps_style: 2000,
          default_steps_concept: 1000,
        },
      }),
    );
  });

  test("a settings load failure shows a shared ErrorBox with Retry", async () => {
    fakeApi.settings.mockRejectedValueOnce(new Error("backend down"));
    const user = userEvent.setup();
    render(<Settings onStarted={mock(() => {})} />);
    expect(await screen.findByText("backend down")).toBeTruthy();
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByLabelText("Dataset folder")).toBeTruthy();
  });

  test("shows the Rule34 API key setup check and its account-page instructions", async () => {
    fakeApi.preflight.mockResolvedValue({
      ...samplePreflight(),
      checks: [
        {
          id: "rule34",
          label: "Rule34 API key",
          status: "warning",
          detail:
            "Dataset downloads need your own rule34.xxx API key and user ID.",
          action: "rule34-credentials",
          action_label: "How to get an API key",
        },
      ],
    });
    const user = await renderSettings();
    expect(await screen.findByText("Rule34 API key")).toBeTruthy();
    expect(
      screen.getByText(/60 requests per 60 seconds/),
    ).toBeTruthy();
    await user.click(
      screen.getByRole("button", { name: "How to get an API key" }),
    );
    expect(
      (await screen.findAllByText(/page=account&s=options/)).length,
    ).toBeGreaterThan(0);
  });
});
