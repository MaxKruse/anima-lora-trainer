import { beforeEach, describe, expect, mock, test } from "bun:test";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { fakeApi, sampleCapabilities, sampleDataset } from "../test/fakeApi";

mock.module("../api", () => ({ api: fakeApi }));

import PrepPanel from "./PrepPanel";

beforeEach(() => {
  fakeApi.capabilities.mockReset();
  fakeApi.capabilities.mockResolvedValue(sampleCapabilities());
});

describe("PrepPanel accessibility", () => {
  test("names the stage checkboxes, cluster target and dedupe group", async () => {
    const user = userEvent.setup();
    const ds = sampleDataset({
      images: 3,
      has_downloads: true,
      scratch_index: true,
      scratch: { frames: true, clustered: true },
    });
    render(<PrepPanel ds={ds} onStarted={mock((_id: string) => {})} />);
    await waitFor(() => expect(fakeApi.capabilities).toHaveBeenCalledTimes(1));

    await user.click(
      screen.getByLabelText("cluster - drop duplicate and dark frames"),
    );
    expect(screen.getByLabelText("cluster target count").tagName).toBe("INPUT");

    await user.click(
      screen.getByLabelText("dedupe - drop duplicate variants"),
    );
    expect(
      screen.getByRole("radiogroup", { name: "Dedupe target" }),
    ).toBeTruthy();
    expect(screen.getByLabelText("dedupe downloads/")).toBeTruthy();
    expect(screen.getByLabelText("dedupe img/")).toBeTruthy();
    expect(
      screen.getByLabelText("apply (move duplicates to .trash/)"),
    ).toBeTruthy();
  });
});
