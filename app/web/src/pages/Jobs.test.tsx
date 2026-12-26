import { beforeEach, describe, expect, mock, test } from "bun:test";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { JobView } from "../api";
import { fakeApi } from "../test/fakeApi";

mock.module("../api", () => ({ api: fakeApi }));

import Jobs from "./Jobs";

const job = (patch: Partial<JobView> = {}): JobView => ({
  id: "job-1",
  kind: "train",
  label: "Demo",
  dataset: "demo",
  training_type: "character",
  status: "running",
  started_at: 100,
  finished_at: null,
  runs: [
    {
      name: "Demo",
      status: "running",
      phase: 0,
      phase_count: 2,
      step: 50,
      total: 100,
      avg_loss: null,
      updated: 0,
      work_dir: "",
    },
  ],
  loss: [],
  lr: [],
  exit_code: null,
  error: null,
  disk_job: false,
  event_count: 1,
  ...patch,
});

beforeEach(() => {
  fakeApi.jobs.mockReset();
  fakeApi.jobs.mockResolvedValue([job()]);
  fakeApi.cancelJob.mockReset();
  fakeApi.cancelJob.mockResolvedValue({ cancelled: true });
  fakeApi.openFolder.mockReset();
  fakeApi.openFolder.mockResolvedValue({ opened: "demo/out" });
  fakeApi.retryLowerBatch.mockReset();
  fakeApi.retryLowerBatch.mockResolvedValue({
    job_id: "train-new",
    batch_size: 2,
    previous_batch_size: 4,
  });
});

describe("Jobs page", () => {
  test("shows progress, Open folder and Cancel without logs", async () => {
    render(<Jobs />);
    expect(await screen.findByText("Demo")).toBeTruthy();
    expect(screen.getByText("50% · 50/100 steps")).toBeTruthy();
    expect(
      screen.getByRole("progressbar", { name: "Demo progress" }).getAttribute(
        "aria-valuenow",
      ),
    ).toBe("50");
    expect(screen.queryByText("Log")).toBeNull();
    expect(screen.queryByText(/Copy log/)).toBeNull();

    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Open folder" }));
    await waitFor(() =>
      expect(fakeApi.openFolder).toHaveBeenCalledWith("demo", "out"),
    );
  });

  test("Cancel confirms through the shared dialog", async () => {
    const user = userEvent.setup();
    render(<Jobs />);
    await screen.findByText("Demo");
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(
      await screen.findByRole("dialog", { name: "Cancel training?" }),
    ).toBeTruthy();
    await user.click(screen.getByRole("button", { name: "Cancel job" }));
    await waitFor(() => expect(fakeApi.cancelJob).toHaveBeenCalledWith("job-1"));
  });

  test("a failed OOM job offers the lower batch retry", async () => {
    fakeApi.jobs.mockResolvedValue([
      job({
        status: "failed",
        finished_at: 200,
        error: "torch.cuda.OutOfMemoryError: CUDA out of memory",
        request: { batch_size: 4 },
      }),
    ]);
    const user = userEvent.setup();
    render(<Jobs />);
    expect(
      await screen.findByText(/CUDA out of memory - lower the batch size and retry/),
    ).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Cancel" })).toBeNull();
    await user.click(
      screen.getByRole("button", { name: "Retry with batch size 2" }),
    );
    await waitFor(() =>
      expect(fakeApi.retryLowerBatch).toHaveBeenCalledWith("job-1"),
    );
  });
});
