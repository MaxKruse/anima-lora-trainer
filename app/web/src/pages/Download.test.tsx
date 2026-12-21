import { beforeEach, describe, expect, mock, test } from "bun:test";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import {
  fakeApi,
  sampleCapabilities,
  sampleSettings,
} from "../test/fakeApi";

mock.module("../api", () => ({ api: fakeApi }));

import Download from "./Download";

beforeEach(() => {
  localStorage.clear();
  fakeApi.capabilities.mockReset();
  fakeApi.capabilities.mockResolvedValue(sampleCapabilities());
  fakeApi.settings.mockReset();
  fakeApi.settings.mockResolvedValue(sampleSettings());
  fakeApi.openUrl.mockReset();
  fakeApi.openUrl.mockImplementation(async (url: string) => ({ opened: url }));
});

describe("Download form accessibility", () => {
  test("labels every input and checkbox", async () => {
    render(<Download onStarted={mock(() => {})} onOpenSettings={() => {}} />);
    await waitFor(() => expect(fakeApi.settings).toHaveBeenCalledTimes(1));
    const labels = [
      "Dataset folder name",
      "Query",
      "rate (files/min)",
      "parallel downloads",
      "max pages",
      "max files",
      "blocked tags (comma-separated)",
      "write caption .txt files",
      "dry run (plan only)",
    ];
    for (const label of labels) {
      expect(screen.getByLabelText(label)).toBeTruthy();
    }
  });

  test("explains API key setup and tag search syntax", async () => {
    const settings = sampleSettings();
    settings.settings.download = {
      ...settings.settings.download,
      rule34_api_key: null,
      rule34_user_id: null,
    };
    fakeApi.settings.mockResolvedValue(settings);
    const onOpenSettings = mock(() => {});
    render(
      <Download onStarted={mock(() => {})} onOpenSettings={onOpenSettings} />,
    );

    expect(
      await screen.findByText(/Dataset downloads need your own rule34\.xxx API key/),
    ).toBeTruthy();
    expect(screen.getByText("Search syntax (rule34.xxx tags)")).toBeTruthy();
    expect(screen.getByText("1girl+blonde_hair")).toBeTruthy();
    expect(
      screen.getByText(/60 requests per 60 seconds/),
    ).toBeTruthy();
    expect(
      screen.getByText("https://rule34.xxx/index.php?page=account&s=options"),
    ).toBeTruthy();
    const start = screen.getByRole("button", { name: "Start download" });
    expect((start as HTMLButtonElement).disabled).toBe(true);
    await userEvent.click(
      screen.getByRole("button", { name: "Open rule34 account options" }),
    );
    expect(fakeApi.openUrl).toHaveBeenCalledWith(
      "https://rule34.xxx/index.php?page=account&s=options",
    );
    await userEvent.click(screen.getByRole("button", { name: "Open Settings" }));
    expect(onOpenSettings).toHaveBeenCalledTimes(1);
  });

  test("uses the rule34 safe rate default when settings fail to load", async () => {
    fakeApi.settings.mockRejectedValueOnce(new Error("offline"));
    render(<Download onStarted={mock(() => {})} onOpenSettings={() => {}} />);
    await waitFor(() => expect(fakeApi.settings).toHaveBeenCalled());
    const rate = screen.getByLabelText("rate (files/min)") as HTMLInputElement;
    expect(rate.value).toBe("60");
  });
});
