import { beforeEach, describe, expect, mock, test } from "bun:test";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import {
  fakeApi,
  sampleCapabilities,
  sampleDataset,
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
  fakeApi.datasets.mockReset();
  fakeApi.datasets.mockResolvedValue([
    sampleDataset({ name: "alpha" }),
    sampleDataset({ name: "existing" }),
  ]);
  fakeApi.startDownload.mockReset();
  fakeApi.startDownload.mockResolvedValue({ job_id: "job-download" });
  fakeApi.openUrl.mockReset();
  fakeApi.openUrl.mockImplementation(async (url: string) => ({ opened: url }));
});

describe("Download form", () => {
  test("only shows dataset, query and max files", async () => {
    render(<Download onStarted={mock(() => {})} onOpenSettings={() => {}} />);
    await waitFor(() => expect(fakeApi.settings).toHaveBeenCalledTimes(1));
    expect(screen.getByLabelText("Dataset").tagName).toBe("INPUT");
    expect(screen.getByLabelText("Query").tagName).toBe("INPUT");
    expect(screen.getByLabelText("max files").tagName).toBe("INPUT");
    for (const label of [
      "rate (files/min)",
      "parallel downloads",
      "max pages",
      "blocked tags (comma-separated)",
      "write caption .txt files",
      "dry run (plan only)",
    ]) {
      expect(screen.queryByLabelText(label)).toBeNull();
    }
  });

  test("offers existing datasets in the dropdown and sends only the simple request", async () => {
    const user = userEvent.setup();
    render(<Download onStarted={mock(() => {})} onOpenSettings={() => {}} />);
    await waitFor(() =>
      expect(fakeApi.datasets).toHaveBeenCalledTimes(1),
    );
    const input = screen.getByLabelText("Dataset") as HTMLInputElement;
    expect(input.getAttribute("list")).toBeTruthy();
    const options = Array.from(
      document.querySelectorAll("datalist option"),
    ).map((option) => (option as HTMLOptionElement).value);
    expect(options).toEqual(["alpha", "existing"]);

    await user.type(input, "existing");
    await user.type(screen.getByLabelText("Query"), "1girl+score:>500");
    const maxFiles = screen.getByLabelText("max files");
    await user.clear(maxFiles);
    await user.type(maxFiles, "250");
    await user.click(screen.getByRole("button", { name: "Start download" }));

    await waitFor(() => expect(fakeApi.startDownload).toHaveBeenCalledTimes(1));
    expect(fakeApi.startDownload.mock.calls[0][0]).toEqual({
      dataset: "existing",
      query: "1girl+score:>500",
      max_files: 250,
    });
  });

  test("explains API key setup, meta tags and search syntax", async () => {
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
    expect(screen.getByText("score:>500")).toBeTruthy();
    expect(screen.getByText("sort:score")).toBeTruthy();
    expect(
      screen.getByText(
        /Only posts with a score above 500\. Comparisons >, >=, < and <= work too/,
      ),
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

  test("uses the settings max-files default when settings fail to load", async () => {
    fakeApi.settings.mockRejectedValueOnce(new Error("offline"));
    render(<Download onStarted={mock(() => {})} onOpenSettings={() => {}} />);
    await waitFor(() => expect(fakeApi.settings).toHaveBeenCalled());
    const maxFiles = screen.getByLabelText("max files") as HTMLInputElement;
    expect(maxFiles.value).toBe("1000");
  });

  test("a saved draft overrides the settings max-files default", async () => {
    localStorage.setItem(
      "anima-studio:download-draft",
      JSON.stringify({ dataset: "existing", opts: { max_files: "42" } }),
    );
    render(<Download onStarted={mock(() => {})} onOpenSettings={() => {}} />);
    await waitFor(() => expect(fakeApi.settings).toHaveBeenCalled());
    expect((screen.getByLabelText("max files") as HTMLInputElement).value).toBe(
      "42",
    );
  });
});
