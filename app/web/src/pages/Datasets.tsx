import { useCallback, useState } from "react";
import { api, type Dataset } from "../api";
import { EmptyState, ErrorBanner, ErrorBox } from "../components/Feedback";
import ValidationChip from "../components/ValidationChip";
import { readableError } from "../lib/errors";
import { formatRelativeTime } from "../lib/time";
import { usePolling } from "../lib/usePolling";

export default function Datasets({
  onOpen,
  onGoDownload,
}: {
  onOpen: (name: string) => void;
  onGoDownload: () => void;
}) {
  const [datasets, setDatasets] = useState<Dataset[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Poll: a dataset appears the moment its download/prep produces a
  // downloads/ or img/ folder, without navigating away and back.
  const load = useCallback(() => {
    api
      .datasets()
      .then((d) => {
        setDatasets(d);
        setError(null); // a later successful poll clears an earlier failure
      })
      .catch((e) => setError(readableError(e)));
  }, []);
  usePolling(load, 3000);

  // Only a first-load failure replaces the page; once data exists a failed
  // poll (e.g. during a backend respawn window) stays a transient banner.
  if (error && datasets === null) return <ErrorBox message={error} onRetry={load} />;
  if (!datasets) return <div className="text-muted">Loading…</div>;

  return (
    <>
      {error && <ErrorBanner message={error} />}
      {datasets.length === 0 ? (
        <EmptyState>
          No datasets yet.{" "}
          <button className="underline" onClick={onGoDownload}>
            Download one
          </button>{" "}
          to get started.
        </EmptyState>
      ) : (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4">
          {datasets.map((d) => {
            const lastActivity =
              typeof d.last_activity === "number" ? d.last_activity : null;
            return (
              <button
                key={d.name}
                onClick={() => onOpen(d.name)}
                className="panel cursor-pointer p-3 text-left transition-colors hover:border-accent/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60"
              >
                <div className="flex items-center justify-between gap-2">
                  <h2 className="truncate font-mono text-sm">{d.name}</h2>
                  <ValidationChip dataset={d} />
                </div>
                <p className="mt-1 text-xs text-muted">
                  {d.images} images · {d.captions} captions · {d.tags} .tags
                  {d.training_type ? ` · ${d.training_type}` : ""}
                </p>
                {lastActivity !== null && (
                  <p className="mt-0.5 text-xs text-muted">
                    last activity{" "}
                    <time
                      dateTime={new Date(lastActivity * 1000).toISOString()}
                      title={new Date(lastActivity * 1000).toLocaleString()}
                    >
                      {formatRelativeTime(lastActivity, Date.now() / 1000)}
                    </time>
                  </p>
                )}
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
            );
          })}
        </div>
      )}
    </>
  );
}
