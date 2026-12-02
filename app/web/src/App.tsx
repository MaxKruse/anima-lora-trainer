import { useState } from "react";
import Datasets from "./pages/Datasets";
import DatasetDetail from "./pages/DatasetDetail";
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

  return (
    <div className="flex h-full flex-col bg-bg text-fg">
      <header className="flex items-center gap-4 border-b border-border px-4 py-2">
        <h1 className="text-sm font-semibold tracking-wide">Anima Studio</h1>
        <nav className="flex gap-1">
          {TABS.map((t) => (
            <button
              key={t}
              onClick={() => {
                setTab(t);
                if (t === "Datasets") setView({ name: "datasets" });
              }}
              className={
                "cursor-pointer rounded-md px-3 py-1 text-sm transition-colors " +
                (tab === t ? "bg-accent/15 text-accent" : "text-muted hover:text-fg")
              }
            >
              {t}
            </button>
          ))}
        </nav>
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
          />
        ) : tab === "Jobs" ? (
          <Jobs openJob={openJob} onOpenChange={setOpenJob} />
        ) : view.name === "datasets" ? (
          <Datasets onOpen={(name) => setView({ name: "dataset", dataset: name })} />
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
    </div>
  );
}
