import { useEffect, useState } from "react";
import { api, type Dataset } from "../api";

export default function Datasets({ onOpen }: { onOpen: (name: string) => void }) {
  const [datasets, setDatasets] = useState<Dataset[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Poll: a dataset appears the moment its download/prep produces a
  // downloads/ or img/ folder, without navigating away and back.
  useEffect(() => {
    let alive = true;
    const load = () =>
      api.datasets().then((d) => alive && setDatasets(d)).catch((e) => alive && setError(String(e)));
    load();
    const timer = setInterval(load, 3000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, []);

  if (error) return <div className="text-danger">{error}</div>;
  if (!datasets) return <div className="text-muted">Loading…</div>;

  return (
    <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4">
      {datasets.map((d) => (
        <button
          key={d.name}
          onClick={() => onOpen(d.name)}
          className="panel cursor-pointer p-3 text-left transition-colors hover:border-accent/60"
        >
          <div className="flex items-center justify-between gap-2">
            <h2 className="truncate font-mono text-sm">{d.name}</h2>
            <span
              className="chip shrink-0"
              style={{ color: d.validated ? "var(--color-ok)" : "var(--color-warn)" }}
            >
              {d.validated ? "validated" : "not validated"}
            </span>
          </div>
          <p className="mt-1 text-xs text-muted">
            {d.images} images · {d.captions} captions · {d.tags} .tags
            {d.training_type ? ` · ${d.training_type}` : ""}
          </p>
          <div className="mt-2 flex flex-wrap gap-1">
            {d.loras
              .filter((l) => !l.is_checkpoint)
              .map((l) => (
                <span key={l.file} className="chip">
                  {l.name}
                </span>
              ))}
            {d.loras.filter((l) => !l.is_checkpoint).length === 0 && (
              <span className="chip">no LoRA yet</span>
            )}
            {d.has_downloads && <span className="chip">downloads/</span>}
          </div>
        </button>
      ))}
    </div>
  );
}
