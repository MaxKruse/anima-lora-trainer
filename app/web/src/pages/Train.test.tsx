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
    expect(screen.getAllByLabelText("max steps")[0].tagName).toBe("INPUT");
    expect(screen.getAllByLabelText("learning rate")[0].tagName).toBe("INPUT");
    expect(screen.getAllByLabelText("optimizer")[0].tagName).toBe("SELECT");
    expect(screen.getByLabelText("batch size").tagName).toBe("INPUT");

    await user.click(
      screen.getByRole("button", { name: /advanced parameters/ }),
    );
    for (const label of [
      "network dim",
      "alpha",
      "repeats (empty = auto)",
      "rebalance buckets",
      "2D Qwen VAE",
      "compile (triton)",
      "no gradient checkpointing",
      "no cache latents",
    ]) {
      expect(screen.getByLabelText(label)).toBeTruthy();
    }
    expect(screen.getAllByLabelText("batch size")).toHaveLength(1);
    const advanced = screen.getByLabelText("network dim").closest("div.grid");
    expect(advanced?.textContent).not.toContain("batch size");
  });

  test("preset confirmation dialogs still work", async () => {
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

describe("Train guided plan", () => {
  test("default plan is an AdamW cosine base plus an Automagic5 finish", async () => {
    await renderTrain();
    await waitFor(() =>
      expect(screen.getByText("Total: 800 steps")).toBeTruthy(),
    );
    expect(screen.getByText("Base training")).toBeTruthy();
    expect(screen.getByText("Automagic5 finishing pass")).toBeTruthy();

    const steps = screen.getAllByLabelText("max steps");
    const rates = screen.getAllByLabelText("learning rate");
    expect(steps[0].getAttribute("placeholder")).toBe("640");
    expect(steps[1].getAttribute("placeholder")).toBe("160");
    expect(rates[0].getAttribute("placeholder")).toBe("0.0003");
    expect(rates[1].getAttribute("placeholder")).toBe("0.00045");

    expect(
      screen.getByText(/planned: 640 steps at LR 0.0003 · AdamW \+ cosine/),
    ).toBeTruthy();
    expect(
      screen.getByText(
        /planned: 160 steps at LR 0.00045 · Automagic5 \(self-adaptive\)/,
      ),
    ).toBeTruthy();
    expect(
      screen.getByText(/leave steps or learning rate blank to use the recommended values/i),
    ).toBeTruthy();

    const optimizers = screen.getAllByLabelText("optimizer") as HTMLSelectElement[];
    expect(optimizers[0].value).toBe("adamw");
    expect(optimizers[1].value).toBe("automagic5");
    const schedulers = screen.getAllByLabelText(
      "scheduler",
    ) as HTMLSelectElement[];
    expect(schedulers).toHaveLength(1);
    expect(schedulers[0].value).toBe("cosine");
  });

  test("Start sends explicit numeric steps and LR for every stage", async () => {
    const user = await renderTrain();
    await waitFor(() =>
      expect(screen.getByText("Total: 800 steps")).toBeTruthy(),
    );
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
      {
        max_steps: 640,
        learning_rate: 0.0003,
        optimizer: "adamw",
        scheduler: "cosine",
      },
      {
        max_steps: 160,
        learning_rate: 0.00045,
        optimizer: "automagic5",
        scheduler: "constant",
      },
    ]);
  });

  test("no AutoLithium option or label remains", async () => {
    await renderTrain();
    for (const select of screen.getAllByLabelText("optimizer")) {
      for (const option of Array.from((select as HTMLSelectElement).options)) {
        expect(option.textContent?.toLowerCase()).not.toContain("autolithium");
      }
    }
    expect(screen.queryByText(/autolithium/i)).toBeNull();
  });

  test("the visible help box carries the key guidance", async () => {
    await renderTrain();
    expect(
      screen.getByText(/Start with AdamW or Automagic3, then finish with Automagic5/),
    ).toBeTruthy();
    const summary = screen.getByText(
      "Training guide - how to pick steps, learning rate and stages",
    );
    const details = summary.closest("details");
    expect(details?.hasAttribute("open")).toBe(true);
    const text = details?.textContent ?? "";
    expect(text).toContain("0.000075 x batch size");
    expect(text).toContain("at least 80% of the total steps");
    expect(text).toContain("600+ images");
  });

  test("the base stage optimizer select hides Automagic5", async () => {
    await renderTrain();
    const base = screen.getAllByLabelText("optimizer")[0] as HTMLSelectElement;
    expect(Array.from(base.options).map((o) => o.value)).toEqual([
      "automagic3",
      "adamw",
      "adamw8bit",
    ]);
  });

  test("a legacy Automagic5 base stage is shown and validated", async () => {
    localStorage.setItem(
      "anima-studio:train-draft",
      JSON.stringify({
        dataset: "demo",
        type: "character",
        advanced: { batch_size: "4" },
        stages: [{ optimizer: "automagic5", scheduler: "constant" }],
      }),
    );
    const user = await renderTrain();
    const base = screen.getAllByLabelText("optimizer")[0] as HTMLSelectElement;
    expect(base.value).toBe("automagic5");
    expect(Array.from(base.options).some((o) => o.value === "automagic5")).toBe(
      true,
    );
    await user.click(screen.getByRole("button", { name: "Start training" }));
    expect(
      await screen.findByText(/start with AdamW or Automagic3/),
    ).toBeTruthy();
  });

  test("removing the finish and adding it back works", async () => {
    const user = await renderTrain();
    expect(
      screen.queryByRole("button", { name: "Add Automagic5 finishing pass" }),
    ).toBeNull();
    const removes = screen.getAllByRole("button", { name: "remove stage" });
    expect(removes).toHaveLength(1);
    await user.click(removes[0]);
    expect(screen.queryByText("Automagic5 finishing pass")).toBeNull();
    expect(
      screen.queryAllByRole("button", { name: "remove stage" }),
    ).toHaveLength(0);
    await user.click(
      screen.getByRole("button", { name: "Add Automagic5 finishing pass" }),
    );
    expect(screen.getByText("Automagic5 finishing pass")).toBeTruthy();
  });

  test("shows the finishing-pass explanation on the finishing stage", async () => {
    await renderTrain();
    expect(
      screen.getAllByText(/let the base stages use at least 80% of the total steps/)
        .length,
    ).toBeGreaterThanOrEqual(2);
  });

  test("switching to a self-adaptive base leaves AdamW with cosine again", async () => {
    const user = await renderTrain();
    expect(screen.getAllByLabelText("scheduler")).toHaveLength(1);
    await user.selectOptions(screen.getAllByLabelText("optimizer")[0], "automagic3");
    expect(screen.queryByLabelText("scheduler")).toBeNull();
    await user.selectOptions(screen.getAllByLabelText("optimizer")[0], "adamw");
    const scheduler = screen.getByLabelText("scheduler") as HTMLSelectElement;
    expect(scheduler.value).toBe("cosine");
  });
});

describe("Train validation and warnings", () => {
  test("a base plan below 80% of the total steps is rejected on Start", async () => {
    localStorage.setItem(
      "anima-studio:train-draft",
      JSON.stringify({
        dataset: "demo",
        type: "character",
        advanced: { batch_size: "4" },
        stages: [
          { optimizer: "adamw", scheduler: "cosine", max_steps: "400" },
          { optimizer: "automagic5", scheduler: "constant" },
        ],
      }),
    );
    const user = await renderTrain();
    await waitFor(() =>
      expect(screen.getByText("Total: 800 steps")).toBeTruthy(),
    );
    await user.click(
      screen.getByRole("button", { name: "Start training (2 stages)" }),
    );
    expect(
      await screen.findByText(/base stages need at least 80% of the total steps/),
    ).toBeTruthy();
    expect(fakeApi.startTrain).not.toHaveBeenCalled();
  });

  test("an explicit learning rate above the cap is rejected", async () => {
    localStorage.setItem(
      "anima-studio:train-draft",
      JSON.stringify({
        dataset: "demo",
        type: "character",
        advanced: { batch_size: "4" },
        stages: [
          { optimizer: "adamw", scheduler: "cosine", learning_rate: "0.002" },
          { optimizer: "automagic5", scheduler: "constant" },
        ],
      }),
    );
    const user = await renderTrain();
    await user.click(
      screen.getByRole("button", { name: "Start training (2 stages)" }),
    );
    expect(
      await screen.findByText(/outside the allowed range 0.00001 to 0.001/),
    ).toBeTruthy();
    expect(fakeApi.startTrain).not.toHaveBeenCalled();
  });

  test("a low finish LR shows a warning without blocking Start", async () => {
    localStorage.setItem(
      "anima-studio:train-draft",
      JSON.stringify({
        dataset: "demo",
        type: "character",
        advanced: { batch_size: "4" },
        stages: [
          { optimizer: "adamw", scheduler: "cosine" },
          {
            optimizer: "automagic5",
            scheduler: "constant",
            learning_rate: "0.0003",
          },
        ],
      }),
    );
    await renderTrain();
    const warning = await screen.findByText(
      /below the recommended 0.00045 \(1\.5x/,
    );
    expect(warning.closest('[role="status"]')).toBeTruthy();
    const start = screen.getByRole("button", {
      name: "Start training (2 stages)",
    }) as HTMLButtonElement;
    expect(start.disabled).toBe(false);
  });

  test("reset recommended clears step and LR overrides", async () => {
    localStorage.setItem(
      "anima-studio:train-draft",
      JSON.stringify({
        dataset: "demo",
        type: "character",
        advanced: { batch_size: "4" },
        stages: [
          {
            optimizer: "adamw",
            scheduler: "cosine",
            max_steps: "500",
            learning_rate: "0.0002",
          },
          { optimizer: "automagic5", scheduler: "constant" },
        ],
      }),
    );
    const user = await renderTrain();
    expect(
      (screen.getAllByLabelText("max steps")[0] as HTMLInputElement).value,
    ).toBe("500");
    await user.click(
      screen.getByRole("button", { name: "reset steps and LR to recommended" }),
    );
    await waitFor(() => {
      expect(
        (screen.getAllByLabelText("max steps")[0] as HTMLInputElement).value,
      ).toBe("");
      expect(
        (screen.getAllByLabelText("learning rate")[0] as HTMLInputElement).value,
      ).toBe("");
    });
    await waitFor(() =>
      expect(screen.getByText("Total: 800 steps")).toBeTruthy(),
    );
  });

  test("Start stays disabled for an unvalidated dataset", async () => {
    fakeApi.datasets.mockResolvedValue([
      sampleDataset({ validated: false, images: 37 }),
    ]);
    await renderTrain();
    const start = screen.getByRole("button", {
      name: /Start training/,
    }) as HTMLButtonElement;
    expect(start.disabled).toBe(true);
    expect(screen.getByText(/has not been validated/)).toBeTruthy();
  });
});

describe("Train batch size advice", () => {
  test("shows the recommended batch size and Use N applies it", async () => {
    fakeApi.datasets.mockResolvedValue([sampleDataset({ images: 37 })]);
    fakeApi.trainDefaults.mockImplementation(async (params) =>
      sampleDefaults({ max_steps: params.batch_size === 2 ? 1600 : 800 }),
    );
    const user = await renderTrain();
    await waitFor(() =>
      expect(screen.getByText("Total: 800 steps")).toBeTruthy(),
    );
    const advice = screen.getByText(/37 images: 2 recommended \(2 or 3\)/);
    expect(advice.closest("p")?.className).toContain("text-warn");
    await user.click(screen.getByRole("button", { name: "Use 2" }));
    expect((screen.getByLabelText("batch size") as HTMLInputElement).value).toBe(
      "2",
    );
    await waitFor(() =>
      expect(fakeApi.trainDefaults).toHaveBeenCalledWith(
        expect.objectContaining({ batch_size: 2 }),
      ),
    );
    await waitFor(() =>
      expect(
        screen.getByText(/planned: 1280 steps at LR 0.00015 · AdamW \+ cosine/),
      ).toBeTruthy(),
    );
    expect(screen.getByText("Total: 1600 steps")).toBeTruthy();
  });

  test("an in-range batch size shows a muted suggestion", async () => {
    fakeApi.datasets.mockResolvedValue([sampleDataset({ images: 37 })]);
    const user = await renderTrain();
    const batch = screen.getByLabelText("batch size");
    await user.clear(batch);
    await user.type(batch, "3");
    const advice = await screen.findByText(
      /37 images: 2 recommended \(2 or 3\)/,
    );
    expect(advice.closest("p")?.className).toContain("text-muted");
    expect(screen.getByRole("button", { name: "Use 2" })).toBeTruthy();
  });
});
