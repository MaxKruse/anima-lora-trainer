import { describe, expect, test } from "bun:test";
import type { JobView } from "../api";
import {
  appendLogLine,
  classifyEventId,
  detectFinishedJobs,
  formatDuration,
  isActiveStatus,
  isTerminalStatus,
  mergeJobView,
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
