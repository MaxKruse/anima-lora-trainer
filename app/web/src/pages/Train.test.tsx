import { beforeEach, describe, expect, mock, test } from "bun:test";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import {
  fakeApi,
  sampleDataset,
  sampleDefaults,
  samplePreset,
  samplePreflight,
  sampleSettings,
} from "../test/fakeApi";

mock.module("../api", () => ({ api: fakeApi }));

import type { TrainPreset } from "../lib/train";
import Train from "./Train";

beforeEach(() => {
  localStorage.clear();
  fakeApi.datasets.mockReset();
  fakeApi.datasets.mockResolvedValue([sampleDataset()]);
  fakeApi.presets.mockReset();
  fakeApi.presets.mockResolvedValue({ presets: [samplePreset("alpha")] });
  fakeApi.savePresets.mockReset();
  fakeApi.savePresets.mockImplementation(
    async (presets: TrainPreset[]) => ({ presets }),
  );
  fakeApi.preflight.mockReset();
  fakeApi.preflight.mockResolvedValue(samplePreflight());
  fakeApi.settings.mockReset();
  fakeApi.settings.mockResolvedValue(sampleSettings());
  fakeApi.trainDefaults.mockReset();
  fakeApi.trainDefaults.mockResolvedValue(sampleDefaults());
  fakeApi.startTrain.mockReset();
  fakeApi.startTrain.mockResolvedValue({ job_id: "job-train" });
});

async function renderTrain() {
  const user = userEvent.setup();
  render(
    <Train
      onStarted={mock((_id: string) => {})}
      onOpenDataset={mock((_name: string) => {})}
      onGoDownload={mock(() => {})}
      onOpenSettings={mock(() => {})}
    />,
  );
  await screen.findByLabelText("Dataset");
  await waitFor(() =>
    expect(screen.getByRole("option", { name: /alpha/ })).toBeTruthy(),
  );
  return user;
}

describe("Train dataset preselection", () => {
  test("initialDataset selects that dataset and its training type", async () => {
    localStorage.setItem(
      "anima-studio:train-draft",
      JSON.stringify({ dataset: "demo", type: "concept" }),
    );
    fakeApi.datasets.mockResolvedValue([
      sampleDataset({ name: "demo", validated: true, training_type: "character" }),
      sampleDataset({ name: "beta", validated: true, training_type: "style" }),
    ]);
    render(
      <Train
        initialDataset="beta"
        onStarted={mock((_id: string) => {})}
        onOpenDataset={mock((_name: string) => {})}
        onGoDownload={mock(() => {})}
        onOpenSettings={mock(() => {})}
      />,
    );
    await screen.findByLabelText("Dataset");
    await waitFor(() =>
      expect(
        (screen.getByLabelText("Dataset") as HTMLSelectElement).value,
      ).toBe("beta"),
    );
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "style" }).getAttribute("aria-pressed"),
      ).toBe("true"),
    );
  });
});

describe("Train form accessibility", () => {
  test("labels the dataset, name, preset, stage and advanced controls", async () => {
    const user = await renderTrain();
    expect(screen.getByLabelText("Dataset").tagName).toBe("SELECT");
    expect(
      screen.getByLabelText("LoRA name (default: derived from dataset + type)")
        .tagName,
    ).toBe("INPUT");
    expect(screen.getByLabelText("Load preset").tagName).toBe("SELECT");
    expect(screen.getByLabelText("Preset name").tagName).toBe("INPUT");
    expect(screen.getByLabelText("max steps").tagName).toBe("INPUT");
    expect(screen.getByLabelText("learning rate").tagName).toBe("INPUT");
    expect(screen.getByLabelText("optimizer").tagName).toBe("SELECT");

    await user.click(
      screen.getByRole("button", { name: /advanced parameters/ }),
    );
    for (const label of [
      "network dim",
      "alpha",
      "batch size",
      "repeats (empty = auto)",
      "rebalance buckets",
      "2D Qwen VAE",
      "compile (triton)",
      "no gradient checkpointing",
      "no cache latents",
    ]) {
      expect(screen.getByLabelText(label)).toBeTruthy();
    }
  });

  test("selecting automagic5 updates the plan preview label", async () => {
    const user = await renderTrain();
    await user.selectOptions(screen.getByLabelText("optimizer"), "automagic5");
    await waitFor(() =>
      expect(screen.getByText(/LR self-adapting \(Automagic5\)/)).toBeTruthy(),
    );
  });

  test("selecting autolithium shows its automatic two-phase plan", async () => {
    const user = await renderTrain();
    await user.selectOptions(screen.getByLabelText("optimizer"), "autolithium");
    await waitFor(() =>
      expect(screen.getByText(/LR self-adapting \(AutoLithium\)/)).toBeTruthy(),
    );
    expect(screen.queryByLabelText("scheduler")).toBeNull();
    expect(screen.getByText(/AdamW warmup/i)).toBeTruthy();
  });

  test("shows the 60% step hint only while automagic5 is selected", async () => {
    const user = await renderTrain();
    expect(screen.queryByText(/60% of the default steps/)).toBeNull();

    await user.selectOptions(screen.getByLabelText("optimizer"), "automagic5");
    await waitFor(() =>
      expect(screen.getByText(/480 instead of 800/)).toBeTruthy(),
    );

    await user.selectOptions(screen.getByLabelText("optimizer"), "automagic3");
    expect(screen.queryByText(/60% of the default steps/)).toBeNull();
  });

  test("selecting adamw shows the scheduler controls", async () => {
    const user = await renderTrain();
    expect(screen.queryByLabelText("scheduler")).toBeNull();
    await user.selectOptions(screen.getByLabelText("optimizer"), "adamw");
    await waitFor(() =>
      expect(screen.getByLabelText("scheduler").tagName).toBe("SELECT"),
    );
    await user.selectOptions(screen.getByLabelText("scheduler"), "cosine");
    expect(screen.getByLabelText("warmup steps")).toBeTruthy();
  });

  test("replacing an existing preset confirms through ConfirmDialog", async () => {
    const user = await renderTrain();
    await user.type(screen.getByLabelText("Preset name"), "alpha");
    await user.click(screen.getByRole("button", { name: "Save" }));

    expect(
      await screen.findByRole("dialog", { name: 'Replace preset "alpha"?' }),
    ).toBeTruthy();
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Cancel" }),
    );
    expect(fakeApi.savePresets).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(fakeApi.savePresets).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: "Save" }));
    await user.click(
      await screen.findByRole("button", { name: "Replace preset" }),
    );
    await waitFor(() => expect(fakeApi.savePresets).toHaveBeenCalledTimes(1));
    const saved = fakeApi.savePresets.mock.calls[0][0] as TrainPreset[];
    expect(saved.map((p) => p.name)).toEqual(["alpha"]);
  });

  test("deleting a preset confirms through ConfirmDialog", async () => {
    const user = await renderTrain();
    await user.selectOptions(screen.getByLabelText("Load preset"), "alpha");
    await user.click(screen.getByRole("button", { name: "Delete" }));

    expect(
      await screen.findByRole("dialog", { name: 'Delete preset "alpha"?' }),
    ).toBeTruthy();
    expect(fakeApi.savePresets).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: "Delete preset" }));
    await waitFor(() => expect(fakeApi.savePresets).toHaveBeenCalledTimes(1));
    expect(fakeApi.savePresets.mock.calls[0][0]).toEqual([]);
  });
});

describe("Train stages", () => {
  test("builds a stage plan request from multiple stages", async () => {
    const user = await renderTrain();
    await user.click(screen.getByRole("button", { name: "+ add stage" }));
    const steps = screen.getAllByLabelText("max steps");
    expect(steps).toHaveLength(2);
    await user.type(steps[0], "400");
    await user.type(steps[1], "600");
    await user.click(
      screen.getByRole("button", { name: "Start training (2 stages)" }),
    );
    await waitFor(() => expect(fakeApi.startTrain).toHaveBeenCalled());
    const body = fakeApi.startTrain.mock.calls[0][0] as {
      stages: {
        max_steps?: number;
        learning_rate?: number;
        optimizer?: string;
        scheduler?: string;
      }[];
    };
    expect(body.stages).toEqual([
      { max_steps: 400, optimizer: "automagic3", scheduler: "constant" },
      { max_steps: 600, optimizer: "automagic3", scheduler: "constant" },
    ]);
  });
});
