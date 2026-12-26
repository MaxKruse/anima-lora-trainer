import type { JobView } from "../api";
import { formatBytes } from "./setup";

/** Parsed progress of a base model download (mirrors job_progress.py). */
export interface JobProgress {
  label: string;
  done_bytes: number;
  total_bytes: number | null;
  speed_bytes_per_s: number | null;
  percent: number | null;
}

/** Row progress summary: numeric percent or an indeterminate bar. */
export interface JobProgressInfo {
  percent: number | null;
  indeterminate: boolean;
  detail: string | null;
}

/** Job rows rendered per page; "Show more jobs" adds one page. */
export const JOB_PAGE_SIZE = 50;

/** Rows to render for `total` jobs: whole pages, at least one, clamped. */
export function jobWindowSize(
  total: number,
  shown: number,
  pageSize = JOB_PAGE_SIZE,
): number {
  const safeTotal = Math.max(0, Math.floor(total));
  const safePage = Math.max(1, Math.floor(pageSize));
  const safeShown = Math.max(0, Math.floor(shown));
  const count = Math.max(1, Math.ceil(safeShown / safePage)) * safePage;
  return Math.min(safeTotal, count);
}

export const isActiveStatus = (status: string): boolean =>
  status === "starting" || status === "running";

export const isTerminalStatus = (status: string): boolean =>
  status === "completed" || status === "failed" || status === "cancelled";

export interface FinishedJobToast {
  id: string;
  label: string;
  status: string;
}

/**
 * Compare the previous status map with the latest job list and report only
 * active -> terminal transitions (jobs that were already finished when the
 * app opened must not toast).
 */
export function detectFinishedJobs(
  previous: Record<string, string>,
  jobs: JobView[],
): { toasts: FinishedJobToast[]; next: Record<string, string> } {
  const next: Record<string, string> = {};
  const toasts: FinishedJobToast[] = [];
  for (const job of jobs) {
    next[job.id] = job.status;
    const before = previous[job.id];
    if (before && isActiveStatus(before) && isTerminalStatus(job.status)) {
      toasts.push({ id: job.id, label: job.label, status: job.status });
    }
  }
  return { toasts, next };
}

/** Human duration for a job: "45s", "2m 05s", "2h 03m". */
export function formatDuration(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  if (total < 60) return `${total}s`;
  if (total < 3600) {
    const minutes = Math.floor(total / 60);
    const rest = total % 60;
    return `${minutes}m ${String(rest).padStart(2, "0")}s`;
  }
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  return `${hours}h ${String(minutes).padStart(2, "0")}m`;
}

const DEFAULT_BATCH_SIZE = 4;

/** Mirrors app/backend/job_errors.py `is_oom_error`. */
export function isOomError(error: string | null): boolean {
  return error != null && /out of memory|OutOfMemoryError|CUDA OOM/i.test(error);
}

/**
 * The lowered batch size for a failed train job that can be retried, or
 * null when there is nothing to lower (mirrors the retry-lower route).
 */
export function lowerBatchSize(job: JobView): number | null {
  if (job.kind !== "train" || job.status !== "failed") return null;
  const request = job.request;
  if (!request || typeof request !== "object") return null;
  const raw = request.batch_size;
  const effective =
    typeof raw === "number" && Number.isFinite(raw) && raw > 0
      ? Math.floor(raw)
      : DEFAULT_BATCH_SIZE;
  if (effective <= 1) return null;
  return Math.max(1, Math.floor(effective / 2));
}

/**
 * A short, actionable hint for the common failure shapes. Order matters:
 * the most specific match wins; a download's own failures get the generic
 * retry hint last.
 */
export function errorHint(kind: string, error: string | null): string | null {
  if (!error) return null;
  if (isOomError(error)) {
    return "CUDA out of memory - lower the batch size and retry.";
  }
  if (
    /No space left|disk full|not enough space|ENOSPC|ERROR_DISK_FULL|Disk quota exceeded/i.test(
      error,
    )
  ) {
    return "The disk is full - free space and retry.";
  }
  if (/base model|Missing or incomplete/i.test(error)) {
    return "Base models missing or incomplete - open Settings to finish setup.";
  }
  if (kind === "download") {
    return "Download failed - check the network/proxy and retry.";
  }
  return null;
}

/**
 * Body copy for the cancel confirmation dialog: what stopping this kind of
 * job does to temporary output and to work already completed.
 */
export function cancelJobCopy(job: JobView): string {
  switch (job.kind) {
    case "models":
      return (
        "Stops the model download. The partial file being downloaded is " +
        "removed; files that already finished stay on disk."
      );
    case "prep":
      return (
        "Stops the current prep stage and the rest of the chain. Temp files " +
        "and partial outputs from the cancelled stage are cleaned up; " +
        "completed work is kept."
      );
    case "train":
      return (
        "Stops the training job (all stages). Incomplete training is not kept and " +
        "restarts from scratch next time."
      );
    case "download":
      return (
        "Stops the dataset download. Files already downloaded stay on disk; " +
        "the post-download prep chain does not start."
      );
    default:
      return "Stops the running job.";
  }
}

/** Title for the cancel confirmation dialog, named by job kind. */
export function cancelConfirmTitle(job: JobView): string {
  switch (job.kind) {
    case "models":
      return "Cancel model download?";
    case "prep":
      return "Cancel prep stage?";
    case "train":
      return "Cancel training?";
    case "download":
      return "Cancel download?";
    default:
      return "Cancel job?";
  }
}

/** Short stage label for the job row. */
export function jobStageLabel(job: JobView): string {
  if (job.kind === "prep" && job.chain && job.chain.stages.length > 0) {
    const last = job.chain.stages.length - 1;
    const index = Math.min(Math.max(Math.floor(job.chain.index), 0), last);
    return `stage ${index + 1}/${job.chain.stages.length}: ${job.chain.stages[index]}`;
  }
  switch (job.kind) {
    case "prep":
      return "prep";
    case "models":
      return "base model download";
    case "download":
      return "dataset download";
    case "train": {
      const active =
        job.runs.find((run) => run.status === "running") ?? job.runs[0];
      if (!active) return "training";
      const count = Math.max(1, active.phase_count || 1);
      const index = Math.min(
        Math.max(Math.floor(active.phase || 0), 0),
        count - 1,
      );
      return `stage ${index + 1}/${count}: ${active.status}`;
    }
    default:
      return job.kind || job.status;
  }
}

const FAILURE_REASON_MAX = 160;

/**
 * First non-empty error line for failed and cancelled jobs (the chain
 * summary wins over the raw tail); null for every other state.
 */
export function jobFailureReason(job: JobView): string | null {
  if (job.status !== "failed" && job.status !== "cancelled") return null;
  const raw = job.chain?.error || job.error;
  if (!raw) return null;
  const line = raw
    .split(/\r?\n/)
    .map((text) => text.trim())
    .find((text) => text.length > 0);
  if (!line) return null;
  if (line.length <= FAILURE_REASON_MAX) return line;
  return `${line.slice(0, FAILURE_REASON_MAX - 1).trimEnd()}…`;
}

const clampPercent = (value: number): number =>
  Math.min(100, Math.max(0, value));

function modelProgressDetail(progress: JobProgress): string {
  const done = formatBytes(progress.done_bytes);
  const amount =
    progress.total_bytes !== null
      ? `${done}/${formatBytes(progress.total_bytes)}`
      : done;
  const speed =
    progress.speed_bytes_per_s !== null
      ? ` · ${formatBytes(progress.speed_bytes_per_s)}/s`
      : "";
  return `${progress.label}: ${amount}${speed}`;
}

/**
 * Progress bar state for a job row: numeric percent when known, an
 * indeterminate bar for active jobs without a usable total, and nothing
 * once the job is terminal.
 */
export function jobProgress(job: JobView): JobProgressInfo {
  if (!isActiveStatus(job.status)) {
    return { percent: null, indeterminate: false, detail: null };
  }
  if (job.kind === "models") {
    const progress = job.progress;
    if (!progress) {
      return { percent: null, indeterminate: true, detail: null };
    }
    const detail = modelProgressDetail(progress);
    if (
      typeof progress.percent === "number" &&
      Number.isFinite(progress.percent)
    ) {
      return {
        percent: clampPercent(progress.percent),
        indeterminate: false,
        detail,
      };
    }
    return { percent: null, indeterminate: true, detail };
  }
  if (job.kind === "train") {
    const active =
      job.runs.find((run) => run.status === "running") ?? job.runs[0];
    if (active && active.total > 0) {
      return {
        percent: clampPercent(Math.round((active.step / active.total) * 100)),
        indeterminate: false,
        detail: null,
      };
    }
  }
  return { percent: null, indeterminate: true, detail: null };
}
