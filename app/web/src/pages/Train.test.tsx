import { beforeEach, describe, expect, mock, test } from "bun:test";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import {
  fakeApi,
  sampleDataset,
  sampleDefaults,
  samplePreflight,
  sampleSettings,
} from "../test/fakeApi";

mock.module("../api", () => ({ api: fakeApi }));

import Train from "./Train";

beforeEach(() => {
  localStorage.clear();
  fakeApi.datasets.mockReset();
  fakeApi.datasets.mockResolvedValue([sampleDataset({ name: "demo" })]);
  fakeApi.preflight.mockReset();
  fakeApi.preflight.mockResolvedValue(samplePreflight());
  fakeApi.settings.mockReset();
  fakeApi.settings.mockResolvedValue(sampleSettings());
  fakeApi.trainDefaults.mockReset();
  fakeApi.trainDefaults.mockResolvedValue(sampleDefaults());
  fakeApi.startTrain.mockReset();
  fakeApi.startTrain.mockResolvedValue({ job_id: "job-train" });
});

async function renderTrain(initialDataset?: string) {
  const user = userEvent.setup();
  render(
    <Train
      initialDataset={initialDataset}
      onStarted={mock(() => {})}
      onOpenDataset={mock((_name: string) => {})}
      onGoDownload={mock(() => {})}
      onOpenSettings={mock(() => {})}
    />,
  );
  await screen.findByLabelText("Dataset");
  await waitFor(() =>
    expect(screen.getByRole("option", { name: /demo/ })).toBeTruthy(),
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
        onStarted={mock(() => {})}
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

  test("a saved draft's type wins for the same dataset", async () => {
    localStorage.setItem(
      "anima-studio:train-draft",
      JSON.stringify({ dataset: "demo", type: "concept" }),
    );
    fakeApi.datasets.mockResolvedValue([
      sampleDataset({ name: "demo", training_type: "character" }),
    ]);
    await renderTrain();
    expect(
      screen.getByRole("button", { name: "concept" }).getAttribute("aria-pressed"),
    ).toBe("true");
  });
});

describe("Train form", () => {
  test("only exposes dataset, type, name and the recommended plan", async () => {
    await renderTrain();
    expect(screen.getByLabelText("Dataset").tagName).toBe("SELECT");
    expect(screen.getByLabelText("LoRA name (optional)").tagName).toBe("INPUT");
    for (const type of ["character", "style", "concept"]) {
      expect(screen.getByRole("button", { name: type })).toBeTruthy();
    }
    expect(screen.queryByLabelText("Load preset")).toBeNull();
    expect(screen.queryByLabelText("Preset name")).toBeNull();
    expect(screen.queryByLabelText("optimizer")).toBeNull();
    expect(screen.queryByLabelText("max steps")).toBeNull();
    expect(screen.queryByLabelText("learning rate")).toBeNull();
    expect(screen.queryByLabelText("batch size")).toBeNull();
    expect(screen.queryByText(/advanced parameters/)).toBeNull();
  });

  test("shows the recommended AdamW warmup and 50 step Automagic5 plan", async () => {
    await renderTrain();
    await waitFor(() =>
      expect(
        screen.getByText(/750 steps at LR 0\.0003/),
      ).toBeTruthy(),
    );
    expect(screen.getByText(/cosine schedule with 15 warmup steps \(2%\)/)).toBeTruthy();
    expect(screen.getByText(/50 steps at LR 0\.00045/)).toBeTruthy();
    expect(screen.getByText(/Total: 800 steps\./)).toBeTruthy();
  });

  test("Start sends the explicit two-stage request", async () => {
    const user = await renderTrain();
    await waitFor(() =>
      expect(screen.getByText(/Total: 800 steps\./)).toBeTruthy(),
    );
    await user.click(screen.getByRole("button", { name: "Start training" }));
    await waitFor(() => expect(fakeApi.startTrain).toHaveBeenCalledTimes(1));
    expect(fakeApi.startTrain.mock.calls[0][0]).toEqual({
      dataset: "demo",
      type: "character",
      name: null,
      batch_size: 4,
      stages: [
        {
          max_steps: 750,
          learning_rate: 0.0003,
          optimizer: "adamw",
          scheduler: "cosine",
          lr_warmup_steps: 15,
        },
        {
          max_steps: 50,
          learning_rate: 0.00045,
          optimizer: "automagic5",
          scheduler: "constant",
        },
      ],
    });
  });

  test("an invalid LoRA name blocks Start", async () => {
    const user = await renderTrain();
    await user.type(screen.getByLabelText("LoRA name (optional)"), "../evil");
    await user.click(screen.getByRole("button", { name: "Start training" }));
    expect(
      await screen.findByText(/LoRA name: letters, digits, _ and - only/),
    ).toBeTruthy();
    expect(fakeApi.startTrain).not.toHaveBeenCalled();
  });

  test("Start stays disabled for an unvalidated dataset", async () => {
    fakeApi.datasets.mockResolvedValue([
      sampleDataset({ validated: false, images: 37 }),
    ]);
    await renderTrain();
    const start = screen.getByRole("button", {
      name: "Start training",
    }) as HTMLButtonElement;
    expect(start.disabled).toBe(true);
    expect(screen.getByText(/Validate this dataset before training/)).toBeTruthy();
  });

  test("the readiness gate blocks Start and offers Settings", async () => {
    fakeApi.preflight.mockResolvedValue({
      ...samplePreflight(),
      checks: [],
      ready: false,
      train_ready: false,
      train_blockers: [
        { id: "models", label: "Base models", detail: "missing", action: "models" },
      ],
    });
    const onOpenSettings = mock(() => {});
    render(
      <Train
        onStarted={mock(() => {})}
        onOpenDataset={mock(() => {})}
        onGoDownload={mock(() => {})}
        onOpenSettings={onOpenSettings}
      />,
    );
    await screen.findByLabelText("Dataset");
    expect(await screen.findByText(/Not ready to train:/)).toBeTruthy();
    expect(
      (screen.getByRole("button", { name: "Start training" }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
    await userEvent.click(screen.getByRole("button", { name: "Open Settings" }));
    expect(onOpenSettings).toHaveBeenCalledTimes(1);
  });
});

describe("Train batch size advice", () => {
  test("preselects the recommended batch size from the image count", async () => {
    fakeApi.datasets.mockResolvedValue([sampleDataset({ images: 37 })]);
    fakeApi.trainDefaults.mockImplementation(async (params) =>
      sampleDefaults({ max_steps: params.batch_size === 2 ? 1600 : 800 }),
    );
    await renderTrain();
    await waitFor(() =>
      expect(screen.getByText(/automatic for 37 images/)).toBeTruthy(),
    );
    expect(screen.getByText("2")).toBeTruthy();
    await waitFor(() =>
      expect(fakeApi.trainDefaults).toHaveBeenCalledWith(
        expect.objectContaining({ batch_size: 2 }),
      ),
    );
    await waitFor(() =>
      expect(screen.getByText(/Total: 1600 steps\./)).toBeTruthy(),
    );
    expect(screen.getByText(/1550 steps at LR 0\.00015/)).toBeTruthy();
    expect(screen.getByText(/50 steps at LR 0\.000225/)).toBeTruthy();
  });

  test("falls back to the settings batch size for tiny datasets", async () => {
    const settings = sampleSettings();
    settings.settings.training.default_batch_size = 3;
    fakeApi.settings.mockResolvedValue(settings);
    fakeApi.datasets.mockResolvedValue([sampleDataset({ images: 2 })]);
    await renderTrain();
    await waitFor(() =>
      expect(screen.getByText(/default for small datasets/)).toBeTruthy(),
    );
    expect(
      screen.getByText(/default for small datasets/).parentElement?.textContent,
    ).toContain("Batch size: 3");
  });
});
