import { useCallback, useEffect, useState } from "react";
import {
  api,
  type Dataset,
  type ImageEntry,
  type ValidationMarker,
} from "../api";
import { readableError } from "../lib/errors";

export default function DatasetDetail({
  name,
  onBack,
  onStarted,
}: {
  name: string;
  onBack: () => void;
  onStarted: (jobId: string) => void;
}) {
  const [ds, setDs] = useState<Dataset | null>(null);
  const [images, setImages] = useState<ImageEntry[] | null>(null);
  const [selected, setSelected] = useState<ImageEntry | null>(null);
  const [validating, setValidating] = useState(false);
  const [validateMsg, setValidateMsg] = useState<string | null>(null);

  const refresh = useCallback(() => {
    api.dataset(name).then(setDs).catch((e) => setValidateMsg(readableError(e)));
  }, [name]);

  // Poll status + image list: the grid must track prep stages landing and
  // the user's own file deletions / captioning outside the app.
  useEffect(() => {
    let alive = true;
    const load = () => {
      api
        .dataset(name)
        .then((d) => alive && setDs(d))
        .catch((e) => alive && setValidateMsg(readableError(e)));
      api
        .datasetImages(name)
        .then((r) => {
          if (!alive) return;
          setImages(r.images);
          // Drop the lightbox if its image was deleted outside the app.
          setSelected((sel) => (sel && r.images.some((i) => i.name === sel.name) ? sel : null));
        })
        .catch((e) => alive && setValidateMsg(readableError(e)));
    };
    load();
    const timer = setInterval(load, 3000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [name, refresh]);

  const runValidate = async () => {
    if (!ds || validating) return;
    setValidating(true);
    setValidateMsg(null);
    try {
      const r = await api.validate(name, {
        training_type: ds.training_type ?? "character",
      });
      setValidateMsg(
        r.valid
          ? `Validated - ${r.warnings.length} warning(s)`
          : `Invalid: ${r.warnings.join("; ")}`,
      );
      refresh();
    } catch (e) {
      setValidateMsg(readableError(e));
    } finally {
      setValidating(false);
    }
  };

  if (!ds && !images) return <div className="text-muted">Loading…</div>;

  const validation = ds?.validation ?? null;

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-3">
        <button className="btn btn-sm" onClick={onBack}>
          ← Datasets
        </button>
        <h2 className="font-mono text-base">{name}</h2>
        <span className="chip">{ds?.images ?? 0} images</span>
        <span className="chip">{ds?.captions ?? 0} captions</span>
        <span className="chip">{ds?.tags ?? 0} .tags</span>
        <span
          className="chip"
          style={{ color: ds?.validated ? "var(--color-ok)" : "var(--color-warn)" }}
        >
          {ds?.validated ? "validated" : "not validated"}
        </span>
        <button
          className="btn btn-sm btn-primary"
          onClick={runValidate}
          disabled={validating}
        >
          {validating ? "Validating…" : "Validate"}
        </button>
        <button className="btn btn-sm" onClick={() => api.openFolder(name).catch((e) => setValidateMsg(readableError(e)))}>
          Open folder
        </button>
        {validateMsg && (
          <span
            className="text-xs"
            style={{
              color: validateMsg.startsWith("Validated")
                ? "var(--color-ok)"
                : "var(--color-danger)",
            }}
          >
            {validateMsg}
          </span>
        )}
      </div>

      {validation && <ValidationReport marker={validation} />}
      {ds && <LorasSection ds={ds} />}
      {ds && <PrepPanel ds={ds} onStarted={onStarted} />}
      {ds?.training_type && (
        <p className="mb-2 text-xs text-muted">last training type: {ds.training_type}</p>
      )}

      {images && (
        <ImageGrid images={images} name={name} onSelect={setSelected} />
      )}

      {selected && (
        <Lightbox name={name} entry={selected} onClose={() => setSelected(null)} />
      )}
    </div>
  );
}

function LorasSection({ ds }: { ds: Dataset }) {
  const finals = ds.loras.filter((l) => !l.is_checkpoint);
  const checks = ds.loras.filter((l) => l.is_checkpoint);
  if (finals.length === 0 && checks.length === 0) return null;

  return (
    <div className="panel mb-3 p-3">
      <div className="label">Trained LoRAs</div>
      {finals.map((l) => (
        <div key={l.file} className="mt-2 flex items-start gap-3">
          {ds.chart && (
            <img
              src={api.fileUrl(ds.name, `out/${ds.chart}`)}
              alt={`${l.name} training chart`}
              className="h-24 shrink-0 rounded border border-border"
            />
          )}
          <div className="text-xs">
            <div className="font-mono text-sm text-fg">{l.name}</div>
            <div className="text-muted">
              {l.size_mb} MB · {new Date(l.modified * 1000).toLocaleDateString()}
            </div>
            {checks.length > 0 && (
              <div className="mt-1.5 flex flex-wrap gap-1">
                {checks.map((c) => (
                  <span key={c.file} className="chip">
                    {c.name.replace(/\.safetensors$/, "")}
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>
      ))}
    </div>
  );
}

const PREP_STAGES = [
  { id: "extract", label: "extract - 1fps thumbnails + stills → .scratch/" },
  { id: "cluster", label: "cluster - drop duplicate and dark frames" },
  { id: "materialize", label: "materialize - full-res survivors → img/" },
  { id: "dedupe", label: "dedupe - drop duplicate variants" },
  { id: "crop", label: "crop sweep - mix aspect-ratio buckets" },
  { id: "enhance", label: "enhance - resize oversized images → JPG" },
] as const;

type PrepStageId = (typeof PREP_STAGES)[number]["id"];

function PrepPanel({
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
  const [dedupeApply, setDedupeApply] = useState(true);
  const [clusterTarget, setClusterTarget] = useState("500");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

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
      case "enhance":
        return ds.images > 0;
    }
  };

  // Stages become (un)available as the dataset changes shape - keep the
  // selection limited to what the backend would accept.
  useEffect(() => {
    setSelected((sel) => sel.filter((s) => available(s)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ds.has_downloads, ds.scratch_index, ds.scratch.clustered, ds.images]);

  const run = async () => {
    if (selected.length === 0 || running) return;
    setRunning(true);
    setError(null);
    try {
      const stages = PREP_STAGES.filter((s) => selected.includes(s.id)).map((s) => s.id);
      const r = await api.startPrep({
        dataset: ds.name,
        stages,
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
      {selected.includes("cluster") && (
        <div className="mt-2 w-40">
          <div className="label">cluster target count</div>
          <input
            className="input mt-1 w-full"
            type="number"
            value={clusterTarget}
            onChange={(e) => setClusterTarget(e.target.value)}
          />
        </div>
      )}
      {selected.includes("dedupe") && (
        <div className="mt-2 flex flex-wrap items-center gap-4 text-xs">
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
            apply (delete lower-quality copies)
          </label>
        </div>
      )}
      {error && <p className="mt-2 text-xs text-danger">{error}</p>}
      <button
        className="btn btn-sm btn-primary mt-3"
        onClick={run}
        disabled={running || selected.length === 0}
      >
        {running ? "Starting…" : selected.length === 0 ? "Run selected stages" : `Run ${selected.length} stage(s)`}
      </button>
    </div>
  );
}

function ValidationReport({ marker }: { marker: ValidationMarker }) {
  return (
    <div className="panel mb-3 p-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className="label">Validation</span>
        <span className="text-xs text-muted">{marker.validated_at}</span>
        <span className="chip">
          {marker.tags_covered ? "clean metadata swap enabled" : "no clean .tags"}
        </span>
      </div>
      <table className="mt-2 w-full max-w-lg text-xs">
        <thead>
          <tr className="text-left text-muted">
            <th className="py-0.5 pr-3 font-medium">folder</th>
            <th className="py-0.5 pr-3 font-medium">images</th>
            <th className="py-0.5 font-medium">captions</th>
          </tr>
        </thead>
        <tbody className="font-mono">
          {marker.subsets.map((s) => (
            <tr key={s.folder}>
              <td className="py-0.5 pr-3">
                {s.folder === "" || s.folder === "." ? "img/" : `img/${s.folder}/`}
              </td>
              <td className="py-0.5 pr-3">{s.images}</td>
              <td className="py-0.5">{s.captions}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {marker.warnings.length > 0 && (
        <ul className="mt-2 list-inside list-disc text-xs" style={{ color: "var(--color-warn)" }}>
          {marker.warnings.map((w, i) => (
            <li key={i}>{w}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

function ImageGrid({
  images,
  name,
  onSelect,
}: {
  images: ImageEntry[];
  name: string;
  onSelect: (e: ImageEntry) => void;
}) {
  if (images.length === 0)
    return <div className="text-sm text-muted">No images in img/</div>;
  return (
    <div className="grid grid-cols-3 gap-2 md:grid-cols-5 xl:grid-cols-7">
      {images.map((img) => (
        <button
          key={img.path}
          onClick={() => onSelect(img)}
          className="group relative cursor-pointer overflow-hidden rounded-md border border-border bg-panel2"
          title={img.path}
        >
          <img
            src={api.fileUrl(name, img.path)}
            alt={img.name}
            loading="lazy"
            className="aspect-square w-full object-cover transition-opacity group-hover:opacity-80"
          />
          <span className="absolute bottom-0 left-0 right-0 truncate bg-bg/80 px-1 font-mono text-[10px] text-muted">
            {img.subfolder ? `${img.subfolder}/` : ""}
            {img.name}
            {img.has_caption ? "" : " (no caption)"}
          </span>
        </button>
      ))}
    </div>
  );
}

function Lightbox({
  name,
  entry,
  onClose,
}: {
  name: string;
  entry: ImageEntry;
  onClose: () => void;
}) {
  const [caption, setCaption] = useState<string | null | undefined>(undefined);

  useEffect(() => {
    setCaption(undefined);
    api
      .datasetCaption(name, entry.path)
      .then((r) => setCaption(r.caption))
      .catch(() => setCaption(null));
  }, [name, entry.path]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-50 flex bg-bg/90 p-6"
      onClick={onClose}
    >
      <div
        className="flex max-h-full w-full max-w-5xl gap-4"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex flex-1 items-start justify-center">
          <img
            src={api.fileUrl(name, entry.path)}
            alt={entry.name}
            className="max-h-[85vh] max-w-full rounded-md border border-border object-contain"
          />
        </div>
        <div className="panel flex w-80 shrink-0 flex-col p-3">
          <div className="flex items-center justify-between gap-2">
            <span className="truncate font-mono text-xs">{entry.path}</span>
            <button className="btn btn-sm" onClick={onClose}>
              ✕
            </button>
          </div>
          <div className="mt-1 flex flex-wrap gap-1 text-[11px] text-muted">
            {entry.width && entry.height && (
              <span className="chip">
                {entry.width}×{entry.height}
              </span>
            )}
            <span className="chip">{(entry.size_bytes / 1024).toFixed(0)} KB</span>
            {entry.has_tags && <span className="chip">.tags</span>}
          </div>
          <div className="label mt-3">Caption</div>
          <pre className="mt-1 flex-1 overflow-auto whitespace-pre-wrap font-mono text-xs leading-relaxed text-fg">
            {caption === undefined
              ? "loading…"
              : caption ?? "(no caption)"}
          </pre>
        </div>
      </div>
    </div>
  );
}
