import { useCallback, useId, useState } from "react";
import { api, type Dataset } from "../api";
import {
  EmptyState,
  ErrorBanner,
  ErrorBox,
  LoadingState,
} from "../components/Feedback";
import ValidationChip from "../components/ValidationChip";
import { readableError } from "../lib/errors";
import { isValidDatasetName } from "../lib/naming";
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
  const [createOpen, setCreateOpen] = useState(false);
  const [newName, setNewName] = useState("");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);
  const nameId = useId();

  // Poll: a dataset appears the moment its files land, without navigating
  // away and back.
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

  const create = async () => {
    const name = newName.trim();
    if (!name || creating) return;
    if (!isValidDatasetName(name)) {
      setCreateError(
        "Dataset name: letters, digits, _ - and space only, up to 64 characters.",
      );
      return;
    }
    setCreating(true);
    setCreateError(null);
    try {
      await api.createDataset(name);
      try {
        await api.openFolder(name, "img");
      } catch {
        // The dataset exists either way; the detail page has Open folder.
      }
      setNewName("");
      setCreateOpen(false);
      load();
    } catch (e) {
      setCreateError(readableError(e));
    } finally {
      setCreating(false);
    }
  };

  // Only a first-load failure replaces the page; once data exists a failed
  // poll (e.g. during a backend respawn window) stays a transient banner.
  if (error && datasets === null) return <ErrorBox message={error} onRetry={load} />;
  if (!datasets) return <LoadingState />;

  return (
    <>
      {error && <ErrorBanner message={error} />}
      <div className="mb-3 flex items-center justify-between gap-3">
        <h2 className="text-sm font-semibold">Datasets</h2>
        <button
          className="btn btn-sm btn-primary"
          onClick={() => {
            setCreateOpen((open) => !open);
            setCreateError(null);
          }}
          aria-expanded={createOpen}
        >
          New dataset
        </button>
      </div>

      {createOpen && (
        <div className="panel mb-3 max-w-xl space-y-2 p-3">
          <label className="label block" htmlFor={nameId}>
            Dataset name
          </label>
          <div className="flex gap-2">
            <input
              id={nameId}
              className="input w-full"
              value={newName}
              maxLength={64}
              placeholder="e.g. trevobutevil"
              onChange={(e) => setNewName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") void create();
              }}
            />
            <button
              className="btn btn-primary shrink-0"
              onClick={() => void create()}
              disabled={creating || newName.trim() === ""}
            >
              {creating ? "Creating…" : "Create"}
            </button>
          </div>
          <p className="text-xs text-muted">
            Creates datasets/&lt;name&gt;/img and opens it so you can add your
            files.
          </p>
          {createError && (
            <p className="text-xs text-danger" role="alert">
              {createError}
            </p>
          )}
        </div>
      )}

      {datasets.length === 0 ? (
        <EmptyState>
          No datasets yet.{" "}
          <button className="underline" onClick={onGoDownload}>
            Download one
          </button>{" "}
          or create an empty dataset and add files yourself.
        </EmptyState>
      ) : (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4">
          {datasets.map((d) => (
            <button
              key={d.name}
              onClick={() => onOpen(d.name)}
              className="panel cursor-pointer p-3 text-left transition-colors hover:border-accent/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60"
            >
              <div className="flex items-center justify-between gap-2">
                <h3 className="truncate font-mono text-sm">{d.name}</h3>
                <ValidationChip dataset={d} />
              </div>
              <p className="mt-1 text-xs text-muted">{d.images} images</p>
            </button>
          ))}
        </div>
      )}
    </>
  );
}
