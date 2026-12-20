import { useRef, useState } from "react";
import { api, type JobView } from "./api";
import {
  detectFinishedJobs,
  formatDuration,
  isActiveStatus,
  type FinishedJobToast,
} from "./lib/jobs";
import { usePolling } from "./lib/usePolling";
import DatasetDetail from "./pages/DatasetDetail";
import Datasets from "./pages/Datasets";
import Download from "./pages/Download";
import Jobs from "./pages/Jobs";
import Train from "./pages/Train";

type View = { name: "datasets" } | { name: "dataset"; dataset: string };

const TABS = ["Datasets", "Download", "Train", "Jobs"] as const;
type Tab = (typeof TABS)[number];

export default function App() {
  const [tab, setTab] = useState<Tab>("Datasets");
  const [view, setView] = useState<View>({ name: "datasets" });
  const [openJob, setOpenJob] = useState<string | null>(null);
  const [jobs, setJobs] = useState<JobView[]>([]);
  const [toasts, setToasts] = useState<FinishedJobToast[]>([]);
  const previousStatuses = useRef<Record<string, string>>({});

  // Header job indicator + completion toasts: a running job is visible from
  // every tab, not only the Jobs tab.
  usePolling(() => {
    api
      .jobs()
      .then((list) => {
        setJobs(list);
        const { toasts: finished, next } = detectFinishedJobs(
          previousStatuses.current,
          list,
        );
        previousStatuses.current = next;
        if (finished.length === 0) return;
        setToasts((current) => [...current, ...finished].slice(-4));
        for (const toast of finished) {
          window.setTimeout(
            () =>
              setToasts((current) => current.filter((item) => item.id !== toast.id)),
            8000,
          );
        }
      })
      .catch(() => {});
  }, 2000);

  const activeJobs = jobs.filter((job) => isActiveStatus(job.status));

  return (
    <div className="flex h-full flex-col bg-bg text-fg">
      <header className="flex items-center gap-4 border-b border-border px-4 py-2">
        <h1 className="text-sm font-semibold tracking-wide">Anima Studio</h1>
        <nav className="flex gap-1" aria-label="Main navigation">
          {TABS.map((t) => (
            <button
              key={t}
              onClick={() => {
                setTab(t);
                if (t === "Datasets") setView({ name: "datasets" });
              }}
              aria-current={tab === t ? "page" : undefined}
              className={
                "cursor-pointer rounded-md px-3 py-1 text-sm transition-colors " +
                (tab === t ? "bg-accent/15 text-accent" : "text-muted hover:text-fg")
              }
            >
              {t}
            </button>
          ))}
        </nav>
        {activeJobs.length > 0 && (
          <button
            className="btn btn-sm ml-auto"
            onClick={() => {
              setOpenJob(activeJobs[0].id);
              setTab("Jobs");
            }}
          >
            <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-accent" />
            <span className="max-w-64 truncate">
              {activeJobs[0].label}
              {activeJobs.length > 1 ? ` +${activeJobs.length - 1}` : ""}
            </span>
            <span className="text-muted">
              {formatDuration(Date.now() / 1000 - activeJobs[0].started_at)}
            </span>
          </button>
        )}
      </header>
      <main className="flex-1 overflow-auto p-4">
        {tab === "Download" ? (
          <Download
            onStarted={(jobId) => {
              setOpenJob(jobId);
              setTab("Jobs");
            }}
          />
        ) : tab === "Train" ? (
          <Train
            onStarted={(jobId) => {
              setOpenJob(jobId);
              setTab("Jobs");
            }}
            onOpenDataset={(name) => {
              setView({ name: "dataset", dataset: name });
              setTab("Datasets");
            }}
            onGoDownload={() => setTab("Download")}
          />
        ) : tab === "Jobs" ? (
          <Jobs openJob={openJob} onOpenChange={setOpenJob} />
        ) : view.name === "datasets" ? (
          <Datasets
            onOpen={(name) => setView({ name: "dataset", dataset: name })}
            onGoDownload={() => setTab("Download")}
          />
        ) : (
          <DatasetDetail
            name={view.dataset}
            onBack={() => setView({ name: "datasets" })}
            onStarted={(jobId) => {
              setOpenJob(jobId);
              setTab("Jobs");
            }}
          />
        )}
      </main>
      {toasts.length > 0 && (
        <div
          className="fixed bottom-4 right-4 z-40 flex w-80 flex-col gap-2"
          role="status"
          aria-live="polite"
        >
          {toasts.map((toast) => (
            <button
              key={toast.id}
              className="panel cursor-pointer p-3 text-left shadow-lg"
              onClick={() => {
                setOpenJob(toast.id);
                setTab("Jobs");
                setToasts((current) => current.filter((item) => item.id !== toast.id));
              }}
            >
              <div className="truncate text-sm">{toast.label}</div>
              <div
                className={
                  "text-xs " +
                  (toast.status === "completed"
                    ? "text-ok"
                    : toast.status === "cancelled"
                      ? "text-warn"
                      : "text-danger")
                }
              >
                {toast.status} - click to open
              </div>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
