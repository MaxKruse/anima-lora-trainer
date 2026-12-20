import { useEffect, useId, useState } from "react";
import { api, type Capabilities, type Dataset } from "../api";
import ConfirmDialog from "./ConfirmDialog";
import {
  enhanceUnavailableNotice,
  sidecarAvailable,
} from "../lib/capabilities";
import { readableError } from "../lib/errors";
import { needsPrepConfirmation } from "../lib/lifecycle";
import { formatBytes } from "../lib/setup";

const PREP_STAGES = [
  { id: "extract", label: "extract - 1fps thumbnails + stills → .scratch/" },
  { id: "cluster", label: "cluster - drop duplicate and dark frames" },
  { id: "materialize", label: "materialize - full-res survivors → img/" },
  { id: "dedupe", label: "dedupe - drop duplicate variants" },
  {
    id: "crop",
    label:
      "crop sweep - mix aspect-ratio buckets (originals move to .scratch/fullres; refuses to re-run on a cropped img/)",
  },
  { id: "enhance", label: "enhance - resize oversized images → JPG" },
] as const;

type PrepStageId = (typeof PREP_STAGES)[number]["id"];

/** Confirmation state for destructive stages (0.12): the crop sweep and
 * an applied dedupe must show counts/bytes + what happens to the files
 * before anything runs. The dedupe numbers come from a plan scan. */
type PrepConfirm =
  | { phase: "loading" }
  | {
      phase: "ready";
      crop: { images: number; bytes: number } | null;
      dedupe: { drops: number; bytes: number } | null;
    };

export default function PrepPanel({
  ds,
  onStarted,
}: {
  ds: Dataset;
  onStarted: (jobId: string) => void;
}) {
  const [selected, setSelected] = useState<PrepStageId[]>([]);
  const [dedupeTarget, setDedupeTarget] = useState<"downloads" | "img">(
    ds.has_downloads ? "downloads" : "img",
  );
  // Destructive by default is wrong for a manual run: the dry run reports
  // what would be deleted; applying is an explicit opt-in. (The automatic
  // post-download chain keeps its own apply=True - that is its purpose.)
  const [dedupeApply, setDedupeApply] = useState(false);
  const [clusterTarget, setClusterTarget] = useState("500");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirm, setConfirm] = useState<PrepConfirm | null>(null);
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const clusterId = useId();

  // Optional sidecars (0.14): fetch once. While loading or after a failed
  // request capabilities stays null, so enhance stays selectable and the
  // backend answers with a clear 503.
  useEffect(() => {
    let alive = true;
    api
      .capabilities()
      .then((c) => {
        if (alive) setCapabilities(c);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);

  const available = (id: PrepStageId): boolean => {
    switch (id) {
      case "extract":
        return ds.has_downloads;
      case "cluster":
        // The backend preflight requires .scratch/index.csv (not just the
        // frames dir); gate on the same signal so the stage never 400s.
        return ds.scratch_index;
      case "materialize":
        return ds.scratch.clustered;
      case "dedupe":
        return ds.has_downloads || ds.images > 0;
      case "crop":
        return ds.images > 0;
      case "enhance":
        return ds.images > 0 && sidecarAvailable(capabilities, "enhance");
    }
  };

  // Stages become (un)available as the dataset changes shape or capabilities
  // arrive - keep the selection limited to what the backend would accept.
  useEffect(() => {
    setSelected((sel) => sel.filter((s) => available(s)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    ds.has_downloads,
    ds.scratch_index,
    ds.scratch.clustered,
    ds.images,
    capabilities,
  ]);

  const stages = PREP_STAGES.filter(
    (s) => selected.includes(s.id) && available(s.id),
  ).map((s) => s.id);
  const enhanceNoticeText = enhanceUnavailableNotice(capabilities);

  const start = async (stagesToRun: string[]) => {
    setRunning(true);
    setError(null);
    try {
      const r = await api.startPrep({
        dataset: ds.name,
        stages: stagesToRun,
        dedupe_target: dedupeTarget,
        dedupe_apply: dedupeApply,
        cluster_target: clusterTarget === "" ? undefined : Number(clusterTarget),
      });
      onStarted(r.job_id);
    } catch (e) {
      setError(readableError(e));
      setRunning(false);
    }
  };

  const run = async () => {
    if (stages.length === 0 || running || confirm !== null) return;
    const cropSelected = stages.includes("crop");
    const dedupeSelected = stages.includes("dedupe") && dedupeApply;
    if (!needsPrepConfirmation(stages, dedupeApply)) {
      void start(stages);
      return;
    }
    setConfirm({ phase: "loading" });
    setError(null);
    try {
      const [storage, dedupePlan] = await Promise.all([
        cropSelected ? api.datasetStorage(ds.name) : Promise.resolve(null),
        dedupeSelected ? api.dedupePlan(ds.name, dedupeTarget) : Promise.resolve(null),
      ]);
      const dedupeDestructive = dedupePlan !== null && dedupePlan.drops > 0;
      if (!cropSelected && !dedupeDestructive) {
        // The scan found no duplicates and no crop stage: nothing moves.
        setConfirm(null);
        void start(stages);
        return;
      }
      setConfirm({
        phase: "ready",
        crop:
          cropSelected && storage
            ? {
                images: storage.areas.img?.files ?? ds.images,
                bytes: storage.areas.img?.bytes ?? 0,
              }
            : null,
        dedupe: dedupePlan,
      });
    } catch (e) {
      setError(readableError(e));
      setConfirm(null);
    }
  };

  const anyAvailable = PREP_STAGES.some((s) => available(s.id));
  if (!anyAvailable) return null;

  return (
    <div className="panel mb-3 p-3">
      <div className="label">Prep pipeline (stages run in order, auto-chained)</div>
      <div className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1.5">
        {PREP_STAGES.map((s) => (
          <label
            key={s.id}
            className={
              "flex items-start gap-2 text-xs " +
              (available(s.id) ? "cursor-pointer" : "opacity-40")
            }
          >
            <input
              type="checkbox"
              disabled={!available(s.id)}
              checked={selected.includes(s.id)}
              onChange={(e) =>
                setSelected((sel) =>
                  e.target.checked ? [...sel, s.id] : sel.filter((x) => x !== s.id),
                )
              }
            />
            <span>{s.label}</span>
          </label>
        ))}
      </div>
      {enhanceNoticeText && (
        <p className="mt-2 text-xs text-warn" role="status">
          {enhanceNoticeText}
        </p>
      )}
      {selected.includes("cluster") && (
        <div className="mt-2 w-48">
          <label className="label block" htmlFor={clusterId}>
            cluster target count
          </label>
          <input
            id={clusterId}
            className="input mt-1 w-full"
            type="number"
            min={10}
            value={clusterTarget}
            onChange={(e) => setClusterTarget(e.target.value)}
          />
          <p className="mt-1 text-xs text-muted">
            how many unique frames to keep (e.g. 300-800)
          </p>
        </div>
      )}
      {selected.includes("dedupe") && (
        <div
          className="mt-2 flex flex-wrap items-center gap-4 text-xs"
          role="radiogroup"
          aria-label="Dedupe target"
        >
          <label className="flex items-center gap-1.5">
            <input
              type="radio"
              checked={dedupeTarget === "downloads"}
              disabled={!ds.has_downloads}
              onChange={() => setDedupeTarget("downloads")}
            />
            dedupe downloads/
          </label>
          <label className="flex items-center gap-1.5">
            <input
              type="radio"
              checked={dedupeTarget === "img"}
              disabled={ds.images === 0}
              onChange={() => setDedupeTarget("img")}
            />
            dedupe img/
          </label>
          <label className="flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={dedupeApply}
              onChange={(e) => setDedupeApply(e.target.checked)}
            />
            apply (move duplicates to .trash/)
          </label>
        </div>
      )}
      {error && (
        <p className="mt-2 text-xs text-danger" role="alert">
          {error}
        </p>
      )}
      <button
        className="btn btn-sm btn-primary mt-3"
        onClick={() => void run()}
        disabled={running || confirm !== null || stages.length === 0}
      >
        {running
          ? "Starting…"
          : stages.length === 0
            ? "Run selected stages"
            : `Run ${stages.length} stage(s)`}
      </button>
      {confirm && (
        <ConfirmDialog
          title="Run prep stages"
          confirmLabel={confirm.phase === "loading" ? "Scanning…" : "Run stages"}
          confirmDisabled={confirm.phase === "loading"}
          onConfirm={() => {
            setConfirm(null);
            void start(stages);
          }}
          onCancel={() => setConfirm(null)}
        >
          {confirm.phase === "loading" ? (
            <p>Scanning for duplicates…</p>
          ) : (
            <>
              {confirm.crop && (
                <p>
                  crop sweep replaces {confirm.crop.images} image(s) (
                  {formatBytes(confirm.crop.bytes)}) in img/ with
                  aspect-mixed crops. The originals move to .scratch/fullres/
                  and can be restored later from the dataset page.
                </p>
              )}
              {confirm.dedupe && confirm.dedupe.drops > 0 && (
                <p>
                  dedupe moves {confirm.dedupe.drops} duplicate(s) (
                  {formatBytes(confirm.dedupe.bytes)}) from {dedupeTarget}/ to
                  .trash/ - restorable from there.
                </p>
              )}
            </>
          )}
        </ConfirmDialog>
      )}
    </div>
  );
}
