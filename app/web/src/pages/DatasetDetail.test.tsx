import { beforeEach, describe, expect, mock, test } from "bun:test";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { fakeApi, sampleDataset } from "../test/fakeApi";

mock.module("../api", () => ({ api: fakeApi }));

import type { Dataset } from "../api";
import DatasetDetail from "./DatasetDetail";

beforeEach(() => {
  fakeApi.dataset.mockReset();
  fakeApi.dataset.mockResolvedValue(sampleDataset());
  fakeApi.datasetImages.mockReset();
  fakeApi.datasetImages.mockResolvedValue({ images: [] });
  fakeApi.validate.mockReset();
  fakeApi.validate.mockResolvedValue({
    valid: true,
    warnings: [],
    validation: null,
  });
  fakeApi.openFolder.mockReset();
  fakeApi.openFolder.mockResolvedValue({ opened: "demo" });
});

function renderDetail(patch: Partial<Dataset> = {}) {
  const onTrain = mock(() => {});
  fakeApi.dataset.mockResolvedValue(sampleDataset(patch));
  render(<DatasetDetail name="demo" onBack={() => {}} onTrain={onTrain} />);
  return onTrain;
}

describe("Dataset detail", () => {
  test("Train now is disabled until the dataset is validated", async () => {
    renderDetail({ validated: false });
    const button = await screen.findByRole("button", { name: "Train now" });
    expect(button.hasAttribute("disabled")).toBe(true);
    expect(button.getAttribute("title")).toMatch(/validate/i);
  });

  test("Train now opens training for a validated dataset", async () => {
    const onTrain = renderDetail({ validated: true });
    const user = userEvent.setup();
    const button = await screen.findByRole("button", { name: "Train now" });
    await waitFor(() => expect(button.hasAttribute("disabled")).toBe(false));
    await user.click(button);
    expect(onTrain).toHaveBeenCalledTimes(1);
  });

  test("Validate picks the automatic batch size and dataset type", async () => {
    renderDetail({ images: 37, training_type: "style" });
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Validate" }));
    await waitFor(() => expect(fakeApi.validate).toHaveBeenCalledTimes(1));
    expect(fakeApi.validate.mock.calls[0]).toEqual([
      "demo",
      { training_type: "style", batch_size: 2 },
    ]);
  });

  test("Open folder opens the dataset root", async () => {
    renderDetail();
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Open folder" }));
    expect(fakeApi.openFolder).toHaveBeenCalledWith("demo");
  });

  test("does not show the removed prep, storage or LoRA panels", async () => {
    renderDetail();
    await screen.findByRole("button", { name: "Open folder" });
    expect(screen.queryByText(/Prep pipeline/)).toBeNull();
    expect(screen.queryByText(/^Storage$/)).toBeNull();
    expect(screen.queryByText(/Trained LoRAs/)).toBeNull();
  });
});
