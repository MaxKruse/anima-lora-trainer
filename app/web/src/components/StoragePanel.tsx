import { useCallback, useEffect, useState } from "react";
import {
  api,
  type CleanupPlan,
  type CleanupTarget,
  type Dataset,
  type DeletePlan,
  type StorageView,
} from "../api";
import ConfirmDialog from "./ConfirmDialog";
import { LoadingState } from "./Feedback";
import { readableError } from "../lib/errors";
import {
  AREA_LABELS,
  AREA_ORDER,
  CLEANUP_LABELS,
  cleanupSummary,
  deleteNameMatches,
  freedBytesMessage,
} from "../lib/lifecycle";
import { formatBytes } from "../lib/setup";

type Dialog =
  | { kind: "cleanup"; target: CleanupTarget; plan: CleanupPlan }
  | { kind: "delete"; plan: DeletePlan }
  | { kind: "restore" }
  | null;

const CLEANUP_ORDER: CleanupTarget[] = [
  "downloads",
  "scratch",
  "checkpoints",
  "work",
  "all-work",
];

/**
 * Storage and lifecycle panel for one dataset (0.12): per-area disk
 * usage, the cleanup actions with confirmation data (counts + bytes),
 * the crop-sweep restore, and the typed-name dataset delete. Every
 * destructive action shows what it will do before it does it.
 */
export default function StoragePanel({
  ds,
  onChanged,
  onDeleted,
}: {
  ds: Dataset;
  onChanged: () => void;
  onDeleted: () => void;
}) {
  const [storage, setStorage] = useState<StorageView | null>(null);
  const [dialog, setDialog] = useState<Dialog>(null);
  const [typedName, setTypedName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  const load = useCallback(() => {
    api
      .datasetStorage(ds.name)
      .then(setStorage)
      .catch((e) => setError(readableError(e)));
  }, [ds.name]);

  useEffect(() => {
    void load();
  }, [load]);

  const openCleanup = async (target: CleanupTarget) => {
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const plan = await api.cleanupPlan(ds.name, target);
      setDialog({ kind: "cleanup", target, plan });
    } catch (e) {
      setError(readableError(e));
    } finally {
      setBusy(false);
    }
  };

  const openDelete = async () => {
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      const plan = await api.deletePlan(ds.name);
      setTypedName("");
      setDialog({ kind: "delete", plan });
    } catch (e) {
      setError(readableError(e));
    } finally {
      setBusy(false);
    }
  };

  const runConfirm = async () => {
    if (!dialog || busy) return;
    setBusy(true);
    setError(null);
    try {
      if (dialog.kind === "cleanup") {
        const result = await api.runCleanup(ds.name, dialog.target);
        setMessage(freedBytesMessage(result));
      } else if (dialog.kind === "restore") {
        const result = await api.restoreOriginals(ds.name);
        setMessage(
          `Restored ${result.restored} original(s)` +
            (result.trashed > 0
              ? ` - ${result.trashed} replaced crop(s) moved to .trash/`
              : ""),
        );
      } else if (
        dialog.kind === "delete" &&
        deleteNameMatches(typedName, dialog.plan.name)
      ) {
        await api.deleteDataset(ds.name, typedName);
        setDialog(null);
        onDeleted();
        return;
      }
      setDialog(null);
      load();
      onChanged();
    } catch (e) {
      setError(readableError(e));
    } finally {
      setBusy(false);
    }
  };

  const areas = storage?.areas;
  const presentAreas = AREA_ORDER.filter((key) => areas?.[key] !== null && areas?.[key] !== undefined);

  const cleanupEnabled = (target: CleanupTarget): boolean => {
    if (!areas || busy) return false;
    switch (target) {
      case "downloads":
        return areas.downloads !== null;
      case "scratch":
        return areas.scratch !== null;
      case "checkpoints":
      case "work":
      case "all-work":
        return areas.out_work !== null;
    }
  };

  const deleteBlocked =
    dialog?.kind === "delete" && dialog.plan.blocked !== null;
  const deleteReady =
    dialog?.kind === "delete" &&
    deleteNameMatches(typedName, dialog.plan.name) &&
    !deleteBlocked;

  return (
    <div className="panel mb-3 p-3">
      <div className="flex items-center justify-between gap-2">
        <span className="label">Storage</span>
        <button
          className="btn btn-sm"
          onClick={() => {
            setError(null);
            load();
          }}
          disabled={busy}
        >
          Refresh
        </button>
      </div>

      {storage === null ? (
        <div className="mt-2">
          <LoadingState label="Measuring disk usage…" />
        </div>
      ) : (
        <>
          <div className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
            {presentAreas.length === 0 && (
              <span className="text-muted">empty dataset</span>
            )}
            {presentAreas.map((key) => {
              const stats = areas?.[key];
              if (!stats) return null;
              return (
                <div key={key} className="flex justify-between gap-2">
                  <span className="truncate" title={AREA_LABELS[key]}>
                    {AREA_LABELS[key]}
                  </span>
                  <span className="shrink-0 font-mono text-muted">
                    {stats.files} files, {formatBytes(stats.bytes)}
                  </span>
                </div>
              );
            })}
          </div>
          <p className="mt-2 text-xs text-muted">
            Total {formatBytes(storage.total_bytes)} - free on the data
            drive: {formatBytes(storage.disk_free_bytes)}
          </p>
        </>
      )}

      <div className="mt-3 flex flex-wrap gap-2">
        {ds.originals_available && (
          <button
            className="btn btn-sm"
            onClick={() => {
              setError(null);
              setMessage(null);
              setDialog({ kind: "restore" });
            }}
            disabled={busy}
          >
            Restore originals
          </button>
        )}
        {CLEANUP_ORDER.map((target) => (
          <button
            key={target}
            className="btn btn-sm"
            onClick={() => void openCleanup(target)}
            disabled={!cleanupEnabled(target)}
          >
            {CLEANUP_LABELS[target]}
          </button>
        ))}
        <button
          className="btn btn-sm btn-danger"
          onClick={() => void openDelete()}
          disabled={busy}
        >
          Delete dataset…
        </button>
      </div>

      {message && (
        <p className="mt-2 text-xs text-ok" role="status">
          {message}
        </p>
      )}
      {error && (
        <p className="mt-2 text-xs text-danger" role="alert">
          {error}
        </p>
      )}

      {dialog?.kind === "cleanup" && (
        <ConfirmDialog
          title={CLEANUP_LABELS[dialog.plan.target]}
          confirmLabel="Delete"
          danger
          confirmDisabled={busy || !dialog.plan.exists || dialog.plan.blocked !== null}
          onConfirm={() => void runConfirm()}
          onCancel={() => setDialog(null)}
        >
          <p>
            This removes {cleanupSummary(dialog.plan)}.{" "}
            {dialog.plan.target === "downloads" || dialog.plan.target === "scratch"
              ? "The folders are deleted outright."
              : "The protected result files (final models, training configs, validation markers) are never touched."}
          </p>
          {dialog.plan.target === "all-work" && dialog.plan.runs && (
            <ul className="list-disc pl-4">
              {dialog.plan.runs.map((run) => (
                <li key={run.dir}>
                  {run.dir}: {run.finished ? "finished - removed" : `${run.status ?? "unknown"} - kept`}
                </li>
              ))}
            </ul>
          )}
          {dialog.plan.warnings.map((warning) => (
            <p key={warning} className="text-warn">
              {warning}
            </p>
          ))}
          {dialog.plan.blocked && (
            <p className="text-danger">{dialog.plan.blocked}</p>
          )}
          {!dialog.plan.exists && <p>Nothing here to clean.</p>}
        </ConfirmDialog>
      )}

      {dialog?.kind === "restore" && storage?.originals && (
        <ConfirmDialog
          title="Restore crop-sweep originals"
          confirmLabel="Restore"
          confirmDisabled={busy}
          onConfirm={() => void runConfirm()}
          onCancel={() => setDialog(null)}
        >
          <p>
            {storage.originals.files} original(s) (
            {formatBytes(storage.originals.bytes)}) move back into img/,
            replacing the cropped versions - which move to .trash/ and stay
            restorable.
          </p>
        </ConfirmDialog>
      )}

      {dialog?.kind === "delete" && (
        <ConfirmDialog
          title={`Delete ${dialog.plan.name}`}
          confirmLabel="Delete dataset"
          danger
          confirmDisabled={!deleteReady || busy}
          onConfirm={() => void runConfirm()}
          onCancel={() => setDialog(null)}
        >
          <p>
            The whole dataset folder ({formatBytes(dialog.plan.bytes)},{" "}
            {dialog.plan.jobs} job record(s) referencing it) moves to the
            trash at {dialog.plan.trash_dir} - restorable from there, not
            deleted outright.
          </p>
          {dialog.plan.blocked && (
            <p className="text-danger">{dialog.plan.blocked}</p>
          )}
          <label className="block">
            Type <span className="font-mono text-danger">{dialog.plan.name}</span> to
            confirm:
            <input
              className="input mt-1 w-full"
              value={typedName}
              onChange={(e) => setTypedName(e.target.value)}
              aria-label={`Type ${dialog.plan.name} to confirm deletion`}
              autoComplete="off"
            />
          </label>
        </ConfirmDialog>
      )}
    </div>
  );
}
