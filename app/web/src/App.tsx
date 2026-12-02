import { useState } from "react";
import Datasets from "./pages/Datasets";

type Tab = "datasets" | "download" | "train" | "jobs";

const TABS: { id: Tab; label: string }[] = [
  { id: "datasets", label: "Datasets" },
  { id: "download", label: "Download" },
  { id: "train", label: "Train" },
  { id: "jobs", label: "Jobs" },
];

export default function App() {
  const [tab, setTab] = useState<Tab>("datasets");
  return (
    <div className="flex h-full flex-col bg-bg text-fg">
      <header className="flex items-center gap-4 border-b border-border px-4 py-2">
        <h1 className="text-sm font-semibold tracking-wide">Anima Studio</h1>
        <nav className="flex gap-1">
          {TABS.map((t) => (
            <button
              key={t.id}
              onClick={() => setTab(t.id)}
              className={
                "cursor-pointer rounded-md px-3 py-1 text-sm transition-colors " +
                (tab === t.id ? "bg-accent/15 text-accent" : "text-muted hover:text-fg")
              }
            >
              {t.label}
            </button>
          ))}
        </nav>
      </header>
      <main className="flex-1 overflow-auto p-4">
        {tab === "datasets" ? <Datasets /> : <Placeholder name={tab} />}
      </main>
    </div>
  );
}

function Placeholder({ name }: { name: string }) {
  return <div className="text-sm text-muted">{name} - arrives in a later phase</div>;
}
