import { useEffect, useRef, useState } from "react";
import { api, type JobView } from "../api";
import Sparkline from "../components/Sparkline";
import { readableError } from "../lib/errors";

export default function Jobs({
  openJob,
  onOpenChange,
}: {
  openJob: string | null;
  onOpenChange: (id: string | null) => void;
}) {
  const [jobs, setJobs] = useState<JobView[] | null>(null);

  useEffect(() => {
    const load = () => api.jobs().then(setJobs).catch(() => {});
    load();
    const timer = setInterval(load, 2000);
    return () => clearInterval(timer);
  }, []);

  if (!jobs) return <div className="text-muted">Loading…</div>;
  if (jobs.length === 0)
    return (
      <div className="text-sm text-muted">
        No jobs yet. Downloads, prep, and training runs appear here.
      </div>
    );

  return (
    <div className="space-y-2">
      {jobs.map((j) => (
        <JobRow
          key={j.id}
          job={j}
          open={openJob === j.id}
          onToggle={() => onOpenChange(openJob === j.id ? null : j.id)}
        />
      ))}
    </div>
  );
}

function statusColor(status: string): string {
  switch (status) {
    case "running":
    case "starting":
      return "var(--color-accent)";
    case "completed":
      return "var(--color-ok)";
    case "cancelled":
      return "var(--color-warn)";
    default:
      return "var(--color-danger)";
  }
}

function JobRow({
  job,
  open,
  onToggle,
}: {
  job: JobView;
  open: boolean;
  onToggle: () => void;
}) {
  const active = job.runs[0] ?? null;
  const pct =
    active && active.total > 0 ? Math.min(100, (active.step / active.total) * 100) : 0;
  const running = job.status === "running" || job.status === "starting";

  return (
    <div className="panel overflow-hidden">
      <button className="flex w-full cursor-pointer items-center gap-3 p-3 text-left" onClick={onToggle}>
        <span
          className="h-2.5 w-2.5 shrink-0 rounded-full"
          style={{ background: statusColor(job.status) }}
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
            {job.dataset} · {new Date(job.started_at * 1000).toLocaleTimeString()}
            {job.chain &&
              ` · stage ${job.chain.index + 1}/${job.chain.stages.length}: ${job.chain.stages[job.chain.index]}`}
            {active && running ? ` · ${active.step}/${active.total} (phase ${active.phase + 1}/${active.phase_count})` : ""}
          </span>
          {job.chain?.error && (
            <span className="block truncate text-xs" style={{ color: "var(--color-danger)" }}>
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
        <span className="chip shrink-0" style={{ color: statusColor(job.status) }}>
          {job.status}
        </span>
        {open && <span className="shrink-0 text-xs text-muted">▴</span>}
        {!open && <span className="shrink-0 text-xs text-muted">▾</span>}
      </button>
      {open && <JobDetail job={job} />}
    </div>
  );
}

function JobDetail({ job }: { job: JobView }) {
  const [live, setLive] = useState<JobView>(job);
  const [logs, setLogs] = useState<string[]>(job.log_tail);
  const logRef = useRef<HTMLPreElement>(null);

  useEffect(() => {
    setLive(job);
    setLogs(job.log_tail);
    // Start the replay after the seeded tail so log lines are not
    // duplicated (the poll seed and the replay cover the same ring).
    const es = new EventSource(api.jobStreamUrl(job.id, job.event_count));
    es.onmessage = (e) => {
      const ev = JSON.parse(e.data) as { type: string; line?: string; view?: JobView };
      if (ev.type === "log" && ev.line !== undefined) {
        setLogs((prev) => {
          const next = [...prev, ev.line!];
          return next.length > 600 ? next.slice(-600) : next;
        });
      } else if (ev.type === "status" && ev.view) {
        // 1 Hz status events carry no curves (sent every 4th tick); keep
        // the last ones instead of blanking them.
        const view = ev.view;
        setLive((prev) => ({
          ...view,
          loss: view.loss.length > 0 ? view.loss : prev.loss,
          lr: view.lr.length > 0 ? view.lr : prev.lr,
        }));
      } else if (ev.type === "done") {
        es.close();
      }
    };
    return () => es.close();
  }, [job.id]);

  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [logs]);

  const running = live.status === "running" || live.status === "starting";
  const [cancelMsg, setCancelMsg] = useState<string | null>(null);
  const cancel = async () => {
    try {
      await api.cancelJob(job.id);
      setCancelMsg("cancel requested");
    } catch (e) {
      setCancelMsg(readableError(e));
    }
  };

  // Cap an expanded job at 80% of the viewport height and scroll inside
  // it, instead of letting long logs push the whole page down.
  return (
    <div className="max-h-[80vh] overflow-y-auto border-t border-border p-3">
      <div className="flex flex-wrap items-center gap-3">
        {live.runs.map((r) => {
          const p = r.total > 0 ? Math.min(100, (r.step / r.total) * 100) : 0;
          return (
            <div key={r.name} className="w-64">
              <div className="flex justify-between text-xs">
                <span className="font-mono truncate">{r.name}</span>
                <span className="text-muted">
                  {r.status}
                  {r.phase_count > 0 ? ` · p${r.phase + 1}/${r.phase_count}` : ""}
                </span>
              </div>
              <div className="mt-1 h-1.5 w-full overflow-hidden rounded bg-track">
                <div
                  className="h-full"
                  style={{
                    width: `${p}%`,
                    background: statusColor(r.status === "running" ? "running" : r.status),
                  }}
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
          {cancelMsg && <span className="text-xs text-warn">{cancelMsg}</span>}
          {running && !job.disk_job && (
            <button className="btn btn-sm btn-danger" onClick={cancel}>
              Cancel
            </button>
          )}
        </div>
      </div>

      <div className="mt-3 grid grid-cols-1 gap-3 lg:grid-cols-2">
        <div className="flex flex-col gap-3">
          {/* Curves only exist for live training jobs; disk jobs and
              sidecars (download/prep) have no loss/LR stream. */}
          {live.kind === "train" && !live.disk_job && (
            <>
              <div className="panel p-3">
                <div className="label">Loss (current phase)</div>
                <div className="mt-2">
                  <Sparkline points={live.loss} />
                </div>
              </div>
              <div className="panel p-3">
                <div className="label">LR (current phase)</div>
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
              <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap font-mono text-xs text-danger">
                {live.error}
              </pre>
            </div>
          )}
        </div>
        <div className="panel flex flex-col p-3">
          <div className="label">Log</div>
          <pre
            ref={logRef}
            className="mt-2 h-48 min-h-0 flex-1 overflow-auto whitespace-pre-wrap bg-bg p-2 font-mono text-[11px] leading-relaxed text-fg"
          >
            {logs.length ? logs.join("\n") : "(no output yet)"}
          </pre>
        </div>
      </div>
    </div>
  );
}
