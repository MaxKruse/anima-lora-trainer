import { beforeEach, describe, expect, mock, test } from "bun:test";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import {
  fakeApi,
  sampleCapabilities,
  sampleDataset,
  sampleStorage,
} from "../test/fakeApi";

mock.module("../api", () => ({ api: fakeApi }));

import type { Dataset } from "../api";
import DatasetDetail from "./DatasetDetail";

beforeEach(() => {
  fakeApi.dataset.mockReset();
  fakeApi.dataset.mockResolvedValue(sampleDataset());
  fakeApi.datasetImages.mockReset();
  fakeApi.datasetImages.mockResolvedValue({ images: [] });
  fakeApi.datasetStorage.mockReset();
  fakeApi.datasetStorage.mockResolvedValue(sampleStorage());
  fakeApi.capabilities.mockReset();
  fakeApi.capabilities.mockResolvedValue(sampleCapabilities());
});

function renderDetail(patch: Partial<Dataset> = {}) {
  const onTrain = mock(() => {});
  fakeApi.dataset.mockResolvedValue(sampleDataset(patch));
  render(
    <DatasetDetail
      name="demo"
      onBack={() => {}}
      onStarted={() => {}}
      onTrain={onTrain}
    />,
  );
  return onTrain;
}

describe("Dataset detail training shortcut", () => {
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
});
