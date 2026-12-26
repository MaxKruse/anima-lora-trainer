import { useCallback, useEffect, useState } from "react";
import { api, type JobView } from "../api";
import ConfirmDialog from "../components/ConfirmDialog";
import {
  EmptyState,
  ErrorBanner,
  ErrorBox,
  LoadingState,
} from "../components/Feedback";
import { readableError } from "../lib/errors";
import {
  JOB_PAGE_SIZE,
  cancelConfirmTitle,
  cancelJobCopy,
  errorHint,
  formatDuration,
  isActiveStatus,
  isOomError,
  isTerminalStatus,
  jobFailureReason,
  jobProgress,
  jobStageLabel,
  jobWindowSize,
  lowerBatchSize,
} from "../lib/jobs";
import { usePolling } from "../lib/usePolling";

export default function Jobs() {
  const [jobs, setJobs] = useState<JobView[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [shown, setShown] = useState(JOB_PAGE_SIZE);

  const load = useCallback(() => {
    api
      .jobs()
      .then((list) => {
        setJobs(list);
        setError(null);
      })
      .catch((e) => setError(readableError(e)));
  }, []);
  usePolling(load, 2000);

  if (!jobs && error) return <ErrorBox message={error} onRetry={load} />;
  if (!jobs) return <LoadingState />;
  if (jobs.length === 0)
    return (
      <EmptyState>
        No jobs yet. Downloads, prep, and training jobs appear here.
      </EmptyState>
    );

  const windowSize = jobWindowSize(jobs.length, shown);
  const visibleJobs = jobs.slice(0, windowSize);
  const remaining = jobs.length - windowSize;

  return (
    <div className="space-y-2">
      {error && <ErrorBanner message={error} />}
      {visibleJobs.map((job) => (
        <JobRow key={job.id} job={job} />
      ))}
      {remaining > 0 && (
        <button
          type="button"
          className="btn btn-sm w-full"
          onClick={() =>
            setShown((n) => Math.max(n, windowSize) + JOB_PAGE_SIZE)
          }
        >
          Show more jobs ({remaining} remaining)
        </button>
      )}
    </div>
  );
}

function statusTextClass(status: string): string {
  switch (status) {
    case "starting":
    case "running":
      return "text-accent";
    case "completed":
      return "text-ok";
    case "cancelled":
      return "text-warn";
    default:
      return "text-danger";
  }
}

function statusDotClass(status: string): string {
  switch (status) {
    case "starting":
    case "running":
      return "bg-accent";
    case "completed":
      return "bg-ok";
    case "cancelled":
      return "bg-warn";
    default:
      return "bg-danger";
  }
}

const folderTarget = (kind: string): string | undefined =>
  kind === "train" ? "out" : undefined;

function JobRow({ job }: { job: JobView }) {
  const [cancelMsg, setCancelMsg] = useState<string | null>(null);
  const [cancelling, setCancelling] = useState(false);
  const [confirmCancel, setConfirmCancel] = useState(false);
  const [retrying, setRetrying] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [now, setNow] = useState(() => Date.now());

  const running = isActiveStatus(job.status);
  const elapsed = formatDuration(
    ((job.finished_at ?? now / 1000) as number) - job.started_at,
  );
  const stage = jobStageLabel(job);
  const failure = jobFailureReason(job);
  const hint = errorHint(job.kind, job.error);
  const progress = jobProgress(job);
  const activeRun =
    job.runs.find((run) => run.status === "running") ?? job.runs[0] ?? null;
  const trainStep =
    job.kind === "train" && activeRun && activeRun.total > 0
      ? `${activeRun.step}/${activeRun.total} steps`
      : null;
  const progressText =
    progress.percent !== null && progress.detail
      ? `${progress.percent}% · ${progress.detail}`
      : progress.percent !== null && trainStep
        ? `${progress.percent}% · ${trainStep}`
        : trainStep ?? progress.detail;
  const retryBatch = isOomError(job.error) ? lowerBatchSize(job) : null;

  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [running]);

  useEffect(() => {
    if (isTerminalStatus(job.status)) {
      setCancelling(false);
      setConfirmCancel(false);
    }
  }, [job.status]);

  const cancel = async () => {
    if (cancelling) return;
    setConfirmCancel(false);
    setCancelling(true);
    setCancelMsg("cancel requested - waiting for the process to stop");
    try {
      await api.cancelJob(job.id);
    } catch (e) {
      setCancelling(false);
      setCancelMsg(readableError(e));
    }
  };

  const retryLower = async () => {
    if (retrying) return;
    setRetrying(true);
    setActionError(null);
    try {
      await api.retryLowerBatch(job.id);
    } catch (e) {
      setActionError(readableError(e));
    } finally {
      setRetrying(false);
    }
  };

  const openFolder = async () => {
    setActionError(null);
    try {
      await api.openFolder(job.dataset, folderTarget(job.kind));
    } catch (e) {
      setActionError(readableError(e));
    }
  };

  return (
    <div className="panel p-3">
      <div className="flex flex-wrap items-center gap-3">
        <span
          className={`h-2.5 w-2.5 shrink-0 rounded-full ${statusDotClass(job.status)}`}
        />
        <div className="min-w-0 flex-1">
          <div className="truncate text-sm">
            {job.label}
            {job.disk_job && (
              <span className="ml-2 text-xs text-muted">
                {job.kind === "train"
                  ? "(interrupted - start the same dataset + name on the Train tab to resume)"
                  : "(interrupted - cannot resume)"}
              </span>
            )}
          </div>
          <div className="block text-xs text-muted">
            {job.dataset && `${job.dataset} · `}
            {new Date(job.started_at * 1000).toLocaleTimeString()} · {elapsed}
            {stage ? ` · ${stage}` : ""}
          </div>
          {failure && (
            <div className="mt-0.5 text-xs text-danger" title={failure}>
              {failure}
            </div>
          )}
          {hint && <div className="mt-0.5 text-xs text-warn">{hint}</div>}
          {actionError && (
            <div className="mt-0.5 text-xs text-danger" role="alert">
              {actionError}
            </div>
          )}
          {cancelMsg && (
            <div className="mt-0.5 text-xs text-warn" role="status">
              {cancelMsg}
            </div>
          )}
        </div>
        <span className={"chip shrink-0 " + statusTextClass(job.status)}>
          {job.status}
        </span>
        <div className="flex shrink-0 flex-wrap items-center gap-2">
          {job.dataset && (
            <button className="btn btn-sm" onClick={() => void openFolder()}>
              Open folder
            </button>
          )}
          {retryBatch !== null && (
            <button
              className="btn btn-sm btn-primary"
              onClick={() => void retryLower()}
              disabled={retrying}
            >
              {retrying ? "Retrying…" : `Retry with batch size ${retryBatch}`}
            </button>
          )}
          {running && !job.disk_job && (
            <button
              className="btn btn-sm btn-danger"
              onClick={() => setConfirmCancel(true)}
              disabled={cancelling || confirmCancel}
            >
              {cancelling ? "Cancelling…" : "Cancel"}
            </button>
          )}
        </div>
      </div>
      {running && (
        <div className="mt-2">
          <div
            className="h-1.5 w-full overflow-hidden rounded bg-track"
            role="progressbar"
            aria-label={`${job.label} progress`}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={progress.percent ?? undefined}
            aria-valuetext={progressText ?? undefined}
          >
            {progress.indeterminate ? (
              <div className="progress-indeterminate h-full rounded bg-accent" />
            ) : (
              <div
                className="h-full bg-accent"
                style={{ width: `${progress.percent ?? 0}%` }}
              />
            )}
          </div>
          {progressText && (
            <div className="mt-1 truncate text-[11px] text-muted" title={progressText}>
              {progressText}
            </div>
          )}
        </div>
      )}
      {confirmCancel && (
        <ConfirmDialog
          title={cancelConfirmTitle(job)}
          confirmLabel="Cancel job"
          cancelLabel="Keep running"
          danger
          onConfirm={() => void cancel()}
          onCancel={() => setConfirmCancel(false)}
        >
          <p>{cancelJobCopy(job)}</p>
        </ConfirmDialog>
      )}
    </div>
  );
}
