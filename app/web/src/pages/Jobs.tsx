import { useCallback, useEffect, useRef, useState } from "react";
import { api, type JobView } from "../api";
import ConfirmDialog from "../components/ConfirmDialog";
import { EmptyState, ErrorBanner, ErrorBox } from "../components/Feedback";
import Sparkline from "../components/Sparkline";
import { readableError } from "../lib/errors";
import {
  appendLogLine,
  cancelConfirmTitle,
  cancelJobCopy,
  classifyEventId,
  errorHint,
  formatDuration,
  isActiveStatus,
  isOomError,
  isTerminalStatus,
  lowerBatchSize,
  mergeJobView,
} from "../lib/jobs";
import { usePolling } from "../lib/usePolling";

export default function Jobs({
  openJob,
  onOpenChange,
}: {
  openJob: string | null;
  onOpenChange: (id: string | null) => void;
}) {
  const [jobs, setJobs] = useState<JobView[] | null>(null);
  const [error, setError] = useState<string | null>(null);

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
  if (!jobs) return <div className="text-muted">Loading…</div>;
  if (jobs.length === 0)
    return (
      <EmptyState>
        No jobs yet. Downloads, prep, and training runs appear here.
      </EmptyState>
    );

  return (
    <div className="space-y-2">
      {error && <ErrorBanner message={error} />}
      {jobs.map((j) => (
        <JobRow
          key={j.id}
          job={j}
          open={openJob === j.id}
          onToggle={() => onOpenChange(openJob === j.id ? null : j.id)}
          onOpenJob={onOpenChange}
        />
      ))}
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

function JobRow({
  job,
  open,
  onToggle,
  onOpenJob,
}: {
  job: JobView;
  open: boolean;
  onToggle: () => void;
  onOpenJob: (id: string) => void;
}) {
  const active = job.runs[0] ?? null;
  const pct =
    active && active.total > 0 ? Math.min(100, (active.step / active.total) * 100) : 0;
  const running = isActiveStatus(job.status);
  const elapsed = formatDuration(
    (job.finished_at ?? Date.now() / 1000) - job.started_at,
  );

  return (
    <div className="panel overflow-hidden">
      <button
        className="flex w-full cursor-pointer items-center gap-3 p-3 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60"
        onClick={onToggle}
        aria-expanded={open}
      >
        <span
          className={`h-2.5 w-2.5 shrink-0 rounded-full ${statusDotClass(job.status)}`}
        />
        <span className="min-w-0 flex-1">
          <span className="block truncate text-sm">
            {job.label}
            {job.disk_job && (
              <span className="ml-2 text-xs text-muted">
                {job.kind === "train"
                  ? "(interrupted - start the same dataset + name on the Train tab to resume)"
                  : "(interrupted - cannot resume)"}
              </span>
            )}
          </span>
          <span className="block text-xs text-muted">
            {job.dataset} · {new Date(job.started_at * 1000).toLocaleTimeString()} ·{" "}
            {elapsed}
            {job.chain &&
              ` · stage ${job.chain.index + 1}/${job.chain.stages.length}: ${job.chain.stages[job.chain.index]}`}
            {active && running
              ? ` · ${active.step}/${active.total}${
                  active.phase_count > 1
                    ? ` (phase ${active.phase + 1}/${active.phase_count})`
                    : ""
                }`
              : ""}
            {job.runs.length > 1
              ? ` · ${job.runs.filter((r) => r.status === "completed").length}/${job.runs.length} runs done`
              : ""}
          </span>
          {job.chain?.error && (
            <span className="block truncate text-xs text-danger">
              {job.chain.error}
            </span>
          )}
        </span>
        {running && active && (
          <div className="w-40 shrink-0">
            <div className="h-1.5 w-full overflow-hidden rounded bg-track">
              <div className="h-full bg-accent" style={{ width: `${pct}%` }} />
            </div>
          </div>
        )}
        <span className={"chip shrink-0 " + statusTextClass(job.status)}>
          {job.status}
        </span>
        <span className="shrink-0 text-xs text-muted" aria-hidden="true">
          {open ? "▴" : "▾"}
        </span>
      </button>
      {open && <JobDetail job={job} onOpenJob={onOpenJob} />}
    </div>
  );
}

function JobDetail({
  job,
  onOpenJob,
}: {
  job: JobView;
  onOpenJob: (id: string) => void;
}) {
  const [live, setLive] = useState<JobView>(job);
  const [logs, setLogs] = useState<string[]>([]);
  const [streamClosed, setStreamClosed] = useState(false);
  const [cancelMsg, setCancelMsg] = useState<string | null>(null);
  const [cancelling, setCancelling] = useState(false);
  const [confirmCancel, setConfirmCancel] = useState(false);
  const [retrying, setRetrying] = useState(false);
  const [retryError, setRetryError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [autoScroll, setAutoScroll] = useState(true);
  const [now, setNow] = useState(() => Date.now());
  const logRef = useRef<HTMLPreElement>(null);

  // Open the stream at cursor 0: the server replays the retained ring
  // (logs + statuses), then continues live. Events carry `id: <seq>`, so a
  // dropped connection reconnects with Last-Event-ID and does not replay.
  useEffect(() => {
    setLive(job);
    setLogs([]);
    setStreamClosed(false);
    let lastSeq = 0;
    const es = new EventSource(api.jobStreamUrl(job.id));
    es.onmessage = (e) => {
      const gate = classifyEventId(lastSeq, e.lastEventId);
      lastSeq = gate.seq;
      if (!gate.accept) return;
      let ev: { type?: string; line?: string; view?: JobView };
      try {
        ev = JSON.parse(e.data);
      } catch {
        return;
      }
      if (ev.type === "log" && typeof ev.line === "string") {
        const line = ev.line;
        setLogs((prev) => appendLogLine(prev, line, 2000));
      } else if (ev.type === "status" && ev.view) {
        const view = ev.view;
        setLive((prev) => mergeJobView(prev, view));
      } else if (ev.type === "done") {
        es.close();
        setStreamClosed(true);
      }
    };
    es.onerror = () => {
      // Fall back to the 2s list poll instead of an EventSource retry loop
      // that would replay the same cursor forever against a dead backend.
      es.close();
      setStreamClosed(true);
    };
    return () => es.close();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job.id]);

  // Disk-rebuilt jobs (history from a previous backend lifetime) have no
  // live ring to replay: seed the log pane from the persisted log file.
  useEffect(() => {
    if (!job.disk_job) return;
    let stale = false;
    api
      .jobLog(job.id)
      .then((r) => {
        if (!stale && r.lines.length > 0) setLogs(r.lines);
      })
      .catch(() => {});
    return () => {
      stale = true;
    };
  }, [job.id, job.disk_job]);

  // While the stream is down the poll snapshot keeps the detail current,
  // but never let an older poll overwrite fresher SSE state.
  useEffect(() => {
    if (!streamClosed) return;
    setLive((prev) =>
      job.event_count >= prev.event_count ? mergeJobView(prev, job) : prev,
    );
  }, [job, streamClosed]);

  useEffect(() => {
    const el = logRef.current;
    if (el && autoScroll) el.scrollTop = el.scrollHeight;
  }, [logs, autoScroll]);

  const running = isActiveStatus(live.status);
  const hint = errorHint(live.kind, live.error);
  const retryBatch = isOomError(live.error) ? lowerBatchSize(live) : null;

  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [running]);

  useEffect(() => {
    if (isTerminalStatus(live.status)) {
      setCancelling(false);
      setConfirmCancel(false);
    }
  }, [live.status]);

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
    setRetryError(null);
    try {
      const result = await api.retryLowerBatch(live.id);
      onOpenJob(result.job_id);
    } catch (e) {
      setRetryError(readableError(e));
    } finally {
      setRetrying(false);
    }
  };

  const copyLog = async () => {
    try {
      await navigator.clipboard.writeText(logs.join("\n"));
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (e) {
      setCancelMsg(readableError(e));
    }
  };

  const elapsed = formatDuration(
    ((live.finished_at ?? now / 1000) as number) - live.started_at,
  );

  return (
    <div className="max-h-[80vh] overflow-y-auto border-t border-border p-3">
      <div className="flex flex-wrap items-center gap-3">
        <span className="text-xs text-muted">
          started {new Date(live.started_at * 1000).toLocaleString()} · elapsed {elapsed}
        </span>
        {live.runs.map((r) => {
          const p = r.total > 0 ? Math.min(100, (r.step / r.total) * 100) : 0;
          return (
            <div key={r.name} className="w-64">
              <div className="flex justify-between text-xs">
                <span className="truncate font-mono">{r.name}</span>
                <span className={statusTextClass(r.status)}>
                  {r.status}
                  {r.phase_count > 1 ? ` · p${r.phase + 1}/${r.phase_count}` : ""}
                </span>
              </div>
              <div className="mt-1 h-1.5 w-full overflow-hidden rounded bg-track">
                <div
                  className={`h-full ${statusDotClass(r.status)}`}
                  style={{ width: `${p}%` }}
                />
              </div>
              <div className="mt-0.5 text-[11px] text-muted">
                {r.step}/{r.total}
                {r.avg_loss != null ? ` · loss ${r.avg_loss.toFixed(5)}` : ""}
              </div>
            </div>
          );
        })}
        <div className="ml-auto flex items-center gap-2">
          {cancelMsg && (
            <span className="text-xs text-warn" role="status">
              {cancelMsg}
            </span>
          )}
          {running && !live.disk_job && (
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
      {confirmCancel && (
        <ConfirmDialog
          title={cancelConfirmTitle(live)}
          confirmLabel="Cancel job"
          cancelLabel="Keep running"
          danger
          onConfirm={() => void cancel()}
          onCancel={() => setConfirmCancel(false)}
        >
          <p>{cancelJobCopy(live)}</p>
        </ConfirmDialog>
      )}

      <div className="mt-3 grid grid-cols-1 gap-3 lg:grid-cols-2">
        <div className="flex flex-col gap-3">
          {/* Curves only exist for live training jobs; disk jobs and
              sidecars (download/prep) have no loss/LR stream. */}
          {live.kind === "train" && !live.disk_job && (
            <>
              <div className="panel p-3">
                <div className="label">Loss (current run)</div>
                <div className="mt-2">
                  <Sparkline points={live.loss} />
                </div>
              </div>
              <div className="panel p-3">
                <div className="label">LR (current run)</div>
                <div className="mt-2">
                  <Sparkline
                    points={live.lr}
                    stroke="var(--color-warn)"
                    format={(v) => v.toPrecision(3)}
                    emptyText="lr curve appears after the first steps"
                  />
                </div>
              </div>
            </>
          )}
          {live.error && (
            <div className="panel p-3">
              <div className="label">Error</div>
              {hint && (
                <p className="mt-1 text-xs text-warn">{hint}</p>
              )}
              {retryBatch !== null && (
                <div className="mt-2 flex flex-wrap items-center gap-2">
                  <button
                    className="btn btn-sm btn-primary"
                    onClick={() => void retryLower()}
                    disabled={retrying}
                  >
                    Retry with batch size {retryBatch}
                  </button>
                  {retryError && (
                    <span className="text-xs text-danger" role="alert">
                      {retryError}
                    </span>
                  )}
                </div>
              )}
              <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap font-mono text-xs text-danger">
                {live.error}
              </pre>
            </div>
          )}
        </div>
        <div className="panel flex flex-col p-3">
          <div className="flex items-center gap-2">
            <div className="label">Log</div>
            {!autoScroll && (
              <button
                className="btn btn-sm"
                onClick={() => {
                  setAutoScroll(true);
                  const el = logRef.current;
                  if (el) el.scrollTop = el.scrollHeight;
                }}
              >
                Follow output
              </button>
            )}
            <button
              className="btn btn-sm ml-auto"
              onClick={() => void copyLog()}
              disabled={logs.length === 0}
            >
              {copied ? "Copied" : "Copy log"}
            </button>
          </div>
          <pre
            ref={logRef}
            onScroll={() => {
              const el = logRef.current;
              if (!el) return;
              const atBottom =
                el.scrollHeight - el.scrollTop - el.clientHeight < 12;
              if (atBottom !== autoScroll) setAutoScroll(atBottom);
            }}
            className="mt-2 h-48 min-h-0 flex-1 overflow-auto whitespace-pre-wrap bg-bg p-2 font-mono text-[11px] leading-relaxed text-fg"
          >
            {logs.length
              ? logs.join("\n")
              : streamClosed
                ? "(no output)"
                : "(replaying output…)"}
          </pre>
          {streamClosed && !isTerminalStatus(live.status) && (
            <p className="mt-1 text-[11px] text-warn">
              live stream disconnected - refreshing from poll
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
