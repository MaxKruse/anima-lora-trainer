import type { JobView } from "../api";

export type JobStatusTone = "active" | "ok" | "warn" | "danger";

/** Job rows rendered per page; "Show more jobs" adds one page. */
export const JOB_PAGE_SIZE = 50;

/** Index of `id` in the newest-first job list, or -1. */
export function jobIndex(jobs: JobView[], id: string | null): number {
  if (id === null) return -1;
  return jobs.findIndex((job) => job.id === id);
}

/**
 * Rows to render for `total` jobs when `shown` was requested: whole pages,
 * at least one page, extended to cover `requiredIndex` (the open job) so an
 * expanded history row is never hidden by pagination, clamped to total.
 */
export function jobWindowSize(
  total: number,
  shown: number,
  requiredIndex = -1,
  pageSize = JOB_PAGE_SIZE,
): number {
  const safeTotal = Math.max(0, Math.floor(total));
  const safePage = Math.max(1, Math.floor(pageSize));
  const safeShown = Math.max(0, Math.floor(shown));
  let count = Math.max(1, Math.ceil(safeShown / safePage)) * safePage;
  if (requiredIndex >= count) {
    count = (Math.floor(requiredIndex / safePage) + 1) * safePage;
  }
  return Math.min(safeTotal, count);
}

export const isActiveStatus = (status: string): boolean =>
  status === "starting" || status === "running";

export const isTerminalStatus = (status: string): boolean =>
  status === "completed" || status === "failed" || status === "cancelled";

export function appendLogLines(
  prev: string[],
  lines: string[],
  cap = 600,
): string[] {
  if (lines.length === 0) return prev;
  const next = prev.concat(lines);
  return next.length > cap ? next.slice(-cap) : next;
}

export function appendLogLine(prev: string[], line: string, cap = 600): string[] {
  return appendLogLines(prev, [line], cap);
}

/** Status snapshot events may omit curves (sent every 4th tick); keep them. */
export function mergeJobView(prev: JobView, view: JobView): JobView {
  return {
    ...view,
    loss: view.loss.length > 0 ? view.loss : prev.loss,
    lr: view.lr.length > 0 ? view.lr : prev.lr,
  };
}

/**
 * SSE events carry their server seq as event id. A reconnect can replay
 * events the client already applied; those must not duplicate log lines.
 */
export function classifyEventId(
  lastSeq: number,
  eventId: string,
): { accept: boolean; seq: number } {
  if (!eventId) return { accept: true, seq: lastSeq };
  const seq = Number(eventId);
  if (!Number.isFinite(seq)) return { accept: true, seq: lastSeq };
  return { accept: seq > lastSeq, seq: Math.max(lastSeq, seq) };
}

const STREAM_RETRY_DELAYS = [500, 1000, 2000, 5000];

/** Bounded reconnect backoff for a dropped job SSE stream (milliseconds). */
export function streamReconnectDelay(attempt: number): number {
  if (!Number.isFinite(attempt) || attempt < 0) return STREAM_RETRY_DELAYS[0];
  const index = Math.min(Math.floor(attempt), STREAM_RETRY_DELAYS.length - 1);
  return STREAM_RETRY_DELAYS[index];
}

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
 * A short, actionable hint for the common failure shapes (0.13): the
 * raw error tail stays visible underneath. Order matters - the most
 * specific match wins; a download's own failures get the generic retry
 * hint last.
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
 * Body copy for the cancel confirmation dialog (0.15): what stopping this
 * kind of job does to temporary output and to work already completed.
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
        "Stops the training run. Incomplete training is not kept and " +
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
