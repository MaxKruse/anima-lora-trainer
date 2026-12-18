import { useEffect, useState } from "react";
import { api, type Dataset } from "../api";
import { readableError } from "../lib/errors";

export default function Datasets({ onOpen }: { onOpen: (name: string) => void }) {
  const [datasets, setDatasets] = useState<Dataset[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Poll: a dataset appears the moment its download/prep produces a
  // downloads/ or img/ folder, without navigating away and back.
  useEffect(() => {
    let alive = true;
    const load = () =>
      api
        .datasets()
        .then((d) => {
          if (!alive) return;
          setDatasets(d);
          setError(null); // a later successful poll clears an earlier failure
        })
        .catch((e) => alive && setError(readableError(e)));
    load();
    const timer = setInterval(load, 3000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, []);

  // Only a first-load failure replaces the page; once data exists a failed
  // poll (e.g. during a backend respawn window) stays a transient banner.
  if (error && datasets === null) return <div className="text-danger">{error}</div>;
  if (!datasets) return <div className="text-muted">Loading…</div>;

  return (
    <>
      {error && (
        <p className="mb-2 text-xs text-warn">last poll failed - retrying: {error}</p>
      )}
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
              title={
                d.validation_stale
                  ? d.validation && !d.validation.fingerprint
                    ? "Validated before dataset fingerprinting - run Validate again"
                    : "Images or captions changed since validation - run Validate again"
                  : undefined
              }
            >
              {d.validated
                ? "validated"
                : d.validation_stale
                  ? "changed - re-validate"
                  : "not validated"}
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
    </>
  );
}
