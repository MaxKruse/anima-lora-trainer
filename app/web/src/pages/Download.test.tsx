import { beforeEach, describe, expect, mock, test } from "bun:test";
import { render, screen, waitFor } from "@testing-library/react";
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
});

describe("Download form accessibility", () => {
  test("labels every input and checkbox", async () => {
    render(<Download onStarted={mock(() => {})} />);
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
});
