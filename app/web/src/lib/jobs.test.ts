import { describe, expect, test } from "bun:test";
import type { JobRun, JobView } from "../api";
import {
  JOB_PAGE_SIZE,
  appendLogLine,
  appendLogLines,
  cancelConfirmTitle,
  cancelJobCopy,
  classifyEventId,
  detectFinishedJobs,
  errorHint,
  formatDuration,
  isActiveStatus,
  isOomError,
  isTerminalStatus,
  jobFailureReason,
  jobIndex,
  jobProgress,
  jobStageLabel,
  jobWindowSize,
  lowerBatchSize,
  mergeJobView,
  streamReconnectDelay,
  type JobProgress,
} from "./jobs";

const job = (patch: Partial<JobView> = {}): JobView => ({
  id: "job-1",
  kind: "train",
  label: "Demo",
  dataset: "demo",
  training_type: "character",
  status: "running",
  started_at: 100,
  finished_at: null,
  runs: [],
  loss: [],
  lr: [],
  exit_code: null,
  error: null,
  disk_job: false,
  event_count: 1,
  ...patch,
});

const run = (patch: Partial<JobRun> = {}): JobRun => ({
  name: "Sample-A",
  status: "running",
  phase: 0,
  phase_count: 1,
  step: 10,
  total: 100,
  avg_loss: null,
  updated: 0,
  work_dir: "",
  ...patch,
});

describe("job list window", () => {
  test("renders whole pages, at least one, clamped to the total", () => {
    expect(JOB_PAGE_SIZE).toBe(50);
    expect(jobWindowSize(200, 0)).toBe(50);
    expect(jobWindowSize(200, 50)).toBe(50);
    expect(jobWindowSize(200, 60)).toBe(100);
    expect(jobWindowSize(30, 50)).toBe(30);
    expect(jobWindowSize(0, 50)).toBe(0);
  });

  test("extends the window to include an open job beyond it", () => {
    expect(jobWindowSize(200, 50, -1)).toBe(50);
    expect(jobWindowSize(200, 50, 10)).toBe(50);
    expect(jobWindowSize(200, 50, 49)).toBe(50);
    expect(jobWindowSize(200, 50, 50)).toBe(100);
    expect(jobWindowSize(200, 50, 120)).toBe(150);
    expect(jobWindowSize(200, 50, 199)).toBe(200);
  });

  test("finds the open job by id in the newest-first list", () => {
    const jobs = [job({ id: "newest" }), job({ id: "older" })];
    expect(jobIndex(jobs, "newest")).toBe(0);
    expect(jobIndex(jobs, "older")).toBe(1);
    expect(jobIndex(jobs, "missing")).toBe(-1);
    expect(jobIndex(jobs, null)).toBe(-1);
  });

  test("a new job at the top moves the open job without hiding it", () => {
    const jobs = [
      job({ id: "newest" }),
      job({ id: "older" }),
      job({ id: "oldest" }),
    ];
    const withFinished = [job({ id: "just-finished" }), ...jobs];
    const index = jobIndex(withFinished, "oldest");
    expect(index).toBe(3);
    expect(jobWindowSize(withFinished.length, 50, index)).toBe(
      withFinished.length,
    );
  });
});

describe("job status helpers", () => {
  test("active and terminal status classification", () => {
    expect(isActiveStatus("starting")).toBe(true);
    expect(isActiveStatus("running")).toBe(true);
    expect(isActiveStatus("completed")).toBe(false);
    expect(isTerminalStatus("completed")).toBe(true);
    expect(isTerminalStatus("failed")).toBe(true);
    expect(isTerminalStatus("cancelled")).toBe(true);
    expect(isTerminalStatus("running")).toBe(false);
  });

  test("mergeJobView keeps the last curves when a snapshot omits them", () => {
    const prev = job({ loss: [[1, 0.9]], lr: [[1, 0.0001]] });
    const next = job({ loss: [], lr: [], event_count: 2 });
    const merged = mergeJobView(prev, next);
    expect(merged.loss).toEqual([[1, 0.9]]);
    expect(merged.lr).toEqual([[1, 0.0001]]);
    expect(merged.event_count).toBe(2);
  });
});

describe("SSE event ids", () => {
  test("accepts increasing ids and drops replayed ones", () => {
    expect(classifyEventId(0, "3")).toEqual({ accept: true, seq: 3 });
    expect(classifyEventId(3, "3")).toEqual({ accept: false, seq: 3 });
    expect(classifyEventId(3, "2")).toEqual({ accept: false, seq: 3 });
    expect(classifyEventId(3, "4")).toEqual({ accept: true, seq: 4 });
  });

  test("events without an id are accepted without moving the cursor", () => {
    expect(classifyEventId(3, "")).toEqual({ accept: true, seq: 3 });
  });
});

describe("log tail", () => {
  test("appends lines and keeps only the last cap", () => {
    expect(appendLogLine(["a"], "b")).toEqual(["a", "b"]);
    expect(appendLogLine(["a", "b"], "c", 2)).toEqual(["b", "c"]);
  });

  test("appends a batch in order and keeps only the last cap", () => {
    expect(appendLogLines(["a"], ["b", "c"])).toEqual(["a", "b", "c"]);
    expect(appendLogLines(["a", "b"], ["c", "d"], 3)).toEqual(["b", "c", "d"]);
    expect(appendLogLines([], ["1", "2", "3"], 2)).toEqual(["2", "3"]);
    expect(appendLogLines(["a"], [], 2)).toEqual(["a"]);
  });
});

describe("stream reconnect backoff", () => {
  test("grows from 500ms to a 5s cap", () => {
    expect(streamReconnectDelay(0)).toBe(500);
    expect(streamReconnectDelay(1)).toBe(1000);
    expect(streamReconnectDelay(2)).toBe(2000);
    expect(streamReconnectDelay(3)).toBe(5000);
    expect(streamReconnectDelay(4)).toBe(5000);
    expect(streamReconnectDelay(100)).toBe(5000);
  });

  test("clamps invalid attempts to the first delay", () => {
    expect(streamReconnectDelay(-1)).toBe(500);
    expect(streamReconnectDelay(Number.NaN)).toBe(500);
  });
});

describe("job notifications", () => {
  test("only active -> terminal transitions become toasts", () => {
    const first = detectFinishedJobs({}, [job({ status: "completed" })]);
    expect(first.toasts).toEqual([]);
    expect(first.next).toEqual({ "job-1": "completed" });

    const running = detectFinishedJobs({}, [
      job({ status: "running" }),
      job({ id: "job-2", status: "running" }),
    ]);
    expect(running.toasts).toEqual([]);
    const second = detectFinishedJobs(running.next, [
      job({ status: "completed" }),
      job({ id: "job-2", status: "failed" }),
    ]);
    expect(second.toasts.map((t) => t.id)).toEqual(["job-1", "job-2"]);
    expect(second.next).toEqual({ "job-1": "completed", "job-2": "failed" });
  });
});

describe("formatDuration", () => {
  test("formats seconds, minutes and hours", () => {
    expect(formatDuration(45)).toBe("45s");
    expect(formatDuration(125)).toBe("2m 05s");
    expect(formatDuration(7380)).toBe("2h 03m");
  });
});

describe("errorHint", () => {
  test("CUDA OOM hints a lower batch size", () => {
    expect(
      errorHint("train", "torch.cuda.OutOfMemoryError: CUDA out of memory"),
    ).toBe("CUDA out of memory - lower the batch size and retry.");
  });

  test("disk full hints freeing space", () => {
    expect(
      errorHint("prep", "OSError: [Errno 28] No space left on device"),
    ).toContain("full");
  });

  test("disk full hint matches Windows and cross-platform shapes", () => {
    const texts = [
      "OSError: [WinError 112] There is not enough space on the disk",
      "There is not enough space on the disk",
      "Disk quota exceeded",
      "ERROR_DISK_FULL",
    ];
    for (const text of texts) {
      expect(errorHint("train", text)).toBe(
        "The disk is full - free space and retry.",
      );
    }
  });

  test("missing base models point at Settings", () => {
    expect(
      errorHint("train", "ERROR: Base model files are missing:\n  C:\\models\\x"),
    ).toContain("Settings");
    expect(errorHint("train", "Missing or incomplete: 3 files")).toContain(
      "Settings",
    );
  });

  test("download failures hint a retry", () => {
    expect(
      errorHint("download", "error sending request for url (https://...)"),
    ).toContain("retry");
  });

  test("unknown errors and clean jobs get no hint", () => {
    expect(errorHint("train", "exit code 1")).toBeNull();
    expect(errorHint("train", null)).toBeNull();
    expect(errorHint("download", null)).toBeNull();
  });
});

describe("isOomError", () => {
  test("matches the common OOM shapes", () => {
    const oom = [
      "out of memory",
      "CUDA out of memory. Tried to allocate 2.00 GiB",
      "torch.cuda.OutOfMemoryError: CUDA out of memory",
      "torch.OutOfMemoryError: allocation failed",
      "RuntimeError: CUDA error: out of memory",
      "OutOfMemoryError",
      "CUDA OOM",
      "cuda oom",
      "OUT OF MEMORY",
    ];
    for (const text of oom) expect(isOomError(text)).toBe(true);
  });

  test("ignores other failures and empty input", () => {
    for (const text of [null, "", "stub: boom", "exit code 1", "disk full"]) {
      expect(isOomError(text)).toBe(false);
    }
  });
});

describe("lowerBatchSize", () => {
  const failed = (request: JobView["request"]) =>
    job({ status: "failed", request });

  test("halves the effective batch size, defaulting to 4", () => {
    expect(lowerBatchSize(failed({ batch_size: 4 }))).toBe(2);
    expect(lowerBatchSize(failed({ batch_size: 2 }))).toBe(1);
    expect(lowerBatchSize(failed({ batch_size: 3 }))).toBe(1);
    expect(lowerBatchSize(failed({ batch_size: null }))).toBe(2);
    expect(lowerBatchSize(failed({ batch_size: 0 }))).toBe(2);
    expect(lowerBatchSize(failed({}))).toBe(2);
  });

  test("returns null when no retry is possible", () => {
    expect(lowerBatchSize(failed({ batch_size: 1 }))).toBeNull();
    expect(lowerBatchSize(failed(undefined))).toBeNull();
    expect(lowerBatchSize(failed(null))).toBeNull();
    expect(
      lowerBatchSize(job({ status: "running", request: { batch_size: 4 } })),
    ).toBeNull();
    expect(
      lowerBatchSize(
        job({ kind: "prep", status: "failed", request: { batch_size: 4 } }),
      ),
    ).toBeNull();
    expect(
      lowerBatchSize(job({ status: "cancelled", request: { batch_size: 4 } })),
    ).toBeNull();
  });
});

describe("cancel confirmation copy", () => {
  test("model downloads say the partial file is removed", () => {
    const text = cancelJobCopy(job({ kind: "models" })).toLowerCase();
    expect(text).toContain("model download");
    expect(text).toContain("partial");
    expect(text).toContain("removed");
  });

  test("prep says the stage and chain stop and completed work is kept", () => {
    const text = cancelJobCopy(job({ kind: "prep" })).toLowerCase();
    expect(text).toContain("chain");
    expect(text).toContain("cleaned");
    expect(text).toContain("completed work is kept");
  });

  test("train says an incomplete run restarts from scratch", () => {
    expect(cancelJobCopy(job({ kind: "train" })).toLowerCase()).toContain(
      "restarts from scratch",
    );
  });

  test("dataset downloads keep the completed files", () => {
    const text = cancelJobCopy(job({ kind: "download" })).toLowerCase();
    expect(text).toContain("download");
    expect(text).toContain("stay");
  });

  test("titles name the kind of job", () => {
    expect(cancelConfirmTitle(job({ kind: "models" }))).toContain("model download");
    expect(cancelConfirmTitle(job({ kind: "prep" }))).toContain("prep");
    expect(cancelConfirmTitle(job({ kind: "train" }))).toContain("training");
    expect(cancelConfirmTitle(job({ kind: "download" }))).toContain("download");
  });

  test("copy has no em or en dashes", () => {
    for (const kind of ["models", "prep", "train", "download", "other"]) {
      const text =
        cancelConfirmTitle(job({ kind })) + " " + cancelJobCopy(job({ kind }));
      expect(/[\u2013\u2014]/.test(text)).toBe(false);
    }
  });
});

describe("jobStageLabel", () => {
  const prepJob = (chain: Partial<NonNullable<JobView["chain"]>>) =>
    job({
      kind: "prep",
      chain: { id: "chain-1", stages: [], index: 0, error: null, ...chain },
    });

  test("prep chains name the chain position and clamp the index", () => {
    const stages = ["extract", "cluster", "materialize"];
    expect(jobStageLabel(prepJob({ stages, index: 1 }))).toBe("stage 2/3: cluster");
    expect(jobStageLabel(prepJob({ stages: ["extract"], index: 5 }))).toBe("stage 1/1: extract");
    expect(jobStageLabel(job({ kind: "prep" }))).toBe("prep");
  });

  test("models and download jobs have fixed stage labels", () => {
    expect(jobStageLabel(job({ kind: "models" }))).toBe("base model download");
    expect(jobStageLabel(job({ kind: "download" }))).toBe("dataset download");
  });

  test("train jobs show the active stage or fall back to training", () => {
    const trainJob = (runs: JobRun[]) => job({ kind: "train", runs });
    expect(jobStageLabel(trainJob([]))).toBe("training");
    expect(jobStageLabel(trainJob([run()]))).toBe("stage 1/1: running");
    const plan = [
      run({ phase: 1, phase_count: 2, status: "running" }),
      run({ phase: 0, phase_count: 2, status: "completed" }),
    ];
    expect(jobStageLabel(trainJob(plan))).toBe("stage 2/2: running");
    expect(
      jobStageLabel(
        trainJob([run({ phase: 5, phase_count: 2, status: "completed" })]),
      ),
    ).toBe("stage 2/2: completed");
  });

  test("unknown kinds fall back to the kind", () => {
    expect(jobStageLabel(job({ kind: "custom" }))).toBe("custom");
  });
});

describe("jobFailureReason", () => {
  const prepChain = (error: string) =>
    job({
      kind: "prep",
      status: "failed",
      chain: { id: "chain-1", stages: ["extract", "cluster"], index: 1, error },
    });

  test("takes the first non-empty trimmed line for failed and cancelled jobs", () => {
    expect(jobFailureReason(job({ status: "failed", error: "\n  boom: bad  \nsecond line" }))).toBe("boom: bad");
    expect(jobFailureReason(job({ status: "cancelled", error: "cancelled by user" }))).toBe(
      "cancelled by user",
    );
  });

  test("prefers the chain error when present", () => {
    const failed = { ...prepChain("prep cluster failed: boom\nmore detail"), error: "raw tail" };
    expect(jobFailureReason(failed)).toBe("prep cluster failed: boom");
  });

  test("is null for active or completed jobs and empty errors", () => {
    for (const status of ["running", "starting", "completed"]) {
      expect(jobFailureReason(job({ status, error: "not yet" }))).toBeNull();
    }
    expect(jobFailureReason(job({ status: "failed", error: null }))).toBeNull();
    expect(jobFailureReason(job({ status: "failed", error: "  \n \n" }))).toBeNull();
    expect(
      jobFailureReason(
        job({
          kind: "prep",
          status: "cancelled",
          chain: { id: "chain-1", stages: ["extract"], index: 0, error: "prep extract cancelled" },
        }),
      ),
    ).toBe("prep extract cancelled");
  });

  test("truncates long reasons with an ellipsis", () => {
    const reason = jobFailureReason(job({ status: "failed", error: "x".repeat(500) }));
    expect(reason).not.toBeNull();
    expect(reason!.length).toBeLessThanOrEqual(160);
    expect(reason!.endsWith("…")).toBe(true);
  });
});

describe("jobProgress", () => {
  const progress = (patch: Partial<JobProgress> = {}): JobProgress => ({
    label: "VAE",
    done_bytes: 1024 ** 2,
    total_bytes: 10 * 1024 ** 2,
    speed_bytes_per_s: 512 * 1024,
    percent: 10,
    ...patch,
  });
  const models = (patch: Partial<JobProgress> = {}, status = "running") =>
    job({ kind: "models", status, progress: progress(patch) });

  test("models with numeric progress carry percent and detail", () => {
    expect(jobProgress(models())).toEqual({
      percent: 10,
      indeterminate: false,
      detail: "VAE: 1.0 MB/10.0 MB · 512 KB/s",
    });
  });

  test("models without a total or without a line stay indeterminate", () => {
    const noTotal = models({
      done_bytes: 2 * 1024 ** 2,
      total_bytes: null,
      speed_bytes_per_s: 1024 ** 2,
      percent: null,
    });
    expect(jobProgress(noTotal)).toEqual({ percent: null, indeterminate: true, detail: "VAE: 2.0 MB · 1.0 MB/s" });
    expect(jobProgress(job({ kind: "models", status: "starting" }))).toEqual({
      percent: null,
      indeterminate: true,
      detail: null,
    });
  });

  test("a finished file shows 100 percent without a speed", () => {
    const done = 1.5 * 1024 ** 3;
    const finished = models({ done_bytes: done, total_bytes: done, speed_bytes_per_s: null, percent: 100 });
    expect(jobProgress(finished)).toEqual({ percent: 100, indeterminate: false, detail: "VAE: 1.5 GB/1.5 GB" });
  });

  test("train progress comes from the active run step and total", () => {
    const train = (runs: JobRun[]) => job({ kind: "train", status: "running", runs });
    expect(jobProgress(train([run()]))).toEqual({ percent: 10, indeterminate: false, detail: null });
    const plan = [
      run({ name: "Sample-B", status: "completed", step: 100, total: 100 }),
      run({ step: 50, total: 200 }),
    ];
    expect(jobProgress(train(plan))).toEqual({ percent: 25, indeterminate: false, detail: null });
    const none = { percent: null, indeterminate: true, detail: null };
    expect(jobProgress(train([]))).toEqual(none);
    expect(jobProgress(train([run({ total: 0 })]))).toEqual(none);
  });

  test("other active jobs are indeterminate", () => {
    for (const kind of ["prep", "download", "enhance"]) {
      expect(jobProgress(job({ kind, status: "running" }))).toEqual({
        percent: null,
        indeterminate: true,
        detail: null,
      });
    }
  });

  test("terminal jobs report no progress", () => {
    for (const status of ["completed", "failed", "cancelled"]) {
      expect(jobProgress(models({ percent: 100 }, status))).toEqual({
        percent: null,
        indeterminate: false,
        detail: null,
      });
    }
  });

  test("clamps out-of-range percents", () => {
    expect(jobProgress(models({ percent: 150 })).percent).toBe(100);
    expect(jobProgress(models({ percent: -5 })).percent).toBe(0);
  });
});
