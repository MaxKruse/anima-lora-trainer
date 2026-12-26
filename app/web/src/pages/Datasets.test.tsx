import { beforeEach, describe, expect, mock, test } from "bun:test";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { fakeApi, sampleDataset } from "../test/fakeApi";

mock.module("../api", () => ({ api: fakeApi }));

import Datasets from "./Datasets";

beforeEach(() => {
  localStorage.clear();
  fakeApi.datasets.mockReset();
  fakeApi.datasets.mockResolvedValue([sampleDataset({ name: "demo", images: 4 })]);
  fakeApi.createDataset.mockReset();
  fakeApi.createDataset.mockImplementation(async (name: string) =>
    sampleDataset({ name, images: 0 }),
  );
  fakeApi.openFolder.mockReset();
  fakeApi.openFolder.mockImplementation(async (name: string) => ({ opened: name }));
});

describe("Datasets page", () => {
  test("shows minimal cards with a New dataset button", async () => {
    render(<Datasets onOpen={mock(() => {})} onGoDownload={mock(() => {})} />);
    expect(await screen.findByText("demo")).toBeTruthy();
    expect(screen.getByText("4 images")).toBeTruthy();
    expect(screen.getByRole("button", { name: "New dataset" })).toBeTruthy();
    expect(screen.queryByText(/captions/)).toBeNull();
    expect(screen.queryByText(/last activity/)).toBeNull();
  });

  test("creating a dataset opens its img folder", async () => {
    const user = userEvent.setup();
    render(<Datasets onOpen={mock(() => {})} onGoDownload={mock(() => {})} />);
    await screen.findByText("demo");

    await user.click(screen.getByRole("button", { name: "New dataset" }));
    await user.type(screen.getByLabelText("Dataset name"), "new set");
    await user.click(screen.getByRole("button", { name: "Create" }));

    await waitFor(() =>
      expect(fakeApi.createDataset).toHaveBeenCalledWith("new set"),
    );
    expect(fakeApi.openFolder).toHaveBeenCalledWith("new set", "img");
    await waitFor(() => expect(screen.queryByLabelText("Dataset name")).toBeNull());
  });

  test("invalid names are rejected before the API call", async () => {
    const user = userEvent.setup();
    render(<Datasets onOpen={mock(() => {})} onGoDownload={mock(() => {})} />);
    await screen.findByText("demo");

    await user.click(screen.getByRole("button", { name: "New dataset" }));
    await user.type(screen.getByLabelText("Dataset name"), "../evil");
    await user.click(screen.getByRole("button", { name: "Create" }));

    expect(
      await screen.findByText(/letters, digits, _ - and space only/),
    ).toBeTruthy();
    expect(fakeApi.createDataset).not.toHaveBeenCalled();
  });
});
