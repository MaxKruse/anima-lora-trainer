import { useCallback, useEffect, useState } from "react";
import {
  api,
  type Dataset,
  type ImageEntry,
  type ValidationMarker,
} from "../api";
import { readableError } from "../lib/errors";
import { groupLoras } from "../lib/loras";
import { validationFolderLabel } from "../lib/validation";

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
  const [validateMsg, setValidateMsg] = useState<{
    text: string;
    kind: "ok" | "warn" | "bad";
  } | null>(null);
  const [captionFilter, setCaptionFilter] = useState<"all" | "missing" | "captioned">("all");
  const [folderFilter, setFolderFilter] = useState("");

  const refresh = useCallback(() => {
    api
      .dataset(name)
      .then(setDs)
      .catch((e) => setValidateMsg({ text: readableError(e), kind: "bad" }));
  }, [name]);

  // Poll status + image list: the grid must track prep stages landing and
  // the user's own file deletions / captioning outside the app.
  useEffect(() => {
    let alive = true;
    const load = () => {
      api
        .dataset(name)
        .then((d) => alive && setDs(d))
        .catch((e) => alive && setValidateMsg({ text: readableError(e), kind: "bad" }));
      api
        .datasetImages(name)
        .then((r) => {
          if (!alive) return;
          setImages(r.images);
          // Drop the lightbox if its image was deleted outside the app
          // (paths are unique; names can repeat across subset folders).
          setSelected((sel) => (sel && r.images.some((i) => i.path === sel.path) ? sel : null));
        })
        .catch((e) => alive && setValidateMsg({ text: readableError(e), kind: "bad" }));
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
        !r.valid
          ? { text: `Invalid: ${r.warnings.join("; ")}`, kind: "bad" }
          : r.warnings.length === 0
            ? { text: "Validated", kind: "ok" }
            : { text: `Validated with ${r.warnings.length} warning(s)`, kind: "warn" },
      );
      refresh();
    } catch (e) {
      setValidateMsg({ text: readableError(e), kind: "bad" });
    } finally {
      setValidating(false);
    }
  };

  if (!ds && !images) return <div className="text-muted">Loading…</div>;

  const validation = ds?.validation ?? null;

  // Grid filters: captioning status and subset folder.
  const missingCount = (images ?? []).filter((i) => !i.has_caption).length;
  const filteredImages = (images ?? []).filter(
    (i) =>
      (captionFilter === "all" ||
        (captionFilter === "missing" ? !i.has_caption : i.has_caption)) &&
      (folderFilter === "" || i.subfolder === folderFilter),
  );
  const selectedIndex = selected
    ? filteredImages.findIndex((i) => i.path === selected.path)
    : -1;
  const stepSelection = (delta: number) => {
    if (selectedIndex < 0) return;
    const next = filteredImages[selectedIndex + delta];
    if (next) setSelected(next);
  };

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
          title={
            ds?.validation_stale
              ? ds.validation && !ds.validation.fingerprint
                ? "Validated before dataset fingerprinting - run Validate again"
                : "Images or captions changed since validation - run Validate again"
              : undefined
          }
        >
          {ds?.validated
            ? "validated"
            : ds?.validation_stale
              ? "changed - re-validate"
              : "not validated"}
        </span>
        <button
          className="btn btn-sm btn-primary"
          onClick={runValidate}
          disabled={validating}
        >
          {validating ? "Validating…" : "Validate"}
        </button>
        <button
          className="btn btn-sm"
          onClick={() =>
            api.openFolder(name).catch((e) => setValidateMsg({ text: readableError(e), kind: "bad" }))
          }
        >
          Open folder
        </button>
        {validateMsg && (
          <span
            className="text-xs"
            style={{
              color:
                validateMsg.kind === "ok"
                  ? "var(--color-ok)"
                  : validateMsg.kind === "warn"
                    ? "var(--color-warn)"
                    : "var(--color-danger)",
            }}
          >
            {validateMsg.text}
          </span>
        )}
      </div>

      {validation && (
        <ValidationReport marker={validation} stale={ds?.validation_stale ?? false} />
      )}
      {ds && <LorasSection ds={ds} />}
      {ds && <PrepPanel ds={ds} onStarted={onStarted} />}
      {ds?.training_type && (
        <p className="mb-2 text-xs text-muted">last training type: {ds.training_type}</p>
      )}

      {images && images.length > 0 && (
        <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
          <select
            className="input w-auto"
            value={folderFilter}
            onChange={(e) => setFolderFilter(e.target.value)}
          >
            <option value="">all folders</option>
            {[...new Set(images.map((i) => i.subfolder).filter(Boolean))].map((f) => (
              <option key={f} value={f}>
                {f}/
              </option>
            ))}
          </select>
          {(
            [
              ["all", `all (${images.length})`],
              ["missing", `no caption (${missingCount})`],
              ["captioned", `captioned (${images.length - missingCount})`],
            ] as const
          ).map(([f, label]) => (
            <button
              key={f}
              className={"btn btn-sm" + (captionFilter === f ? " btn-primary" : "")}
              onClick={() => setCaptionFilter(f)}
            >
              {label}
            </button>
          ))}
        </div>
      )}

      {images &&
        (filteredImages.length > 0 ? (
          <ImageGrid images={filteredImages} name={name} onSelect={setSelected} />
        ) : (
          <div className="text-sm text-muted">
            {images.length === 0 ? "No images in img/" : "No images match the filter."}
          </div>
        ))}

      {selected && (
        <Lightbox
          name={name}
          entry={selected}
          onClose={() => setSelected(null)}
          onStep={stepSelection}
        />
      )}
    </div>
  );
}

function LorasSection({ ds }: { ds: Dataset }) {
  // groupLoras attaches each checkpoint to its final run (by <run>-stepNNNN
  // naming), so A/B/sweep outputs never duplicate or borrow a sibling's chart.
  const groups = groupLoras(ds.loras);
  if (groups.length === 0) return null;

  return (
    <div className="panel mb-3 p-3">
      <div className="label">Trained LoRAs</div>
      {groups.map((g) => (
        <div key={g.key} className="mt-2 flex items-start gap-3">
          {g.final?.chart && (
            <img
              src={api.fileUrl(ds.name, g.final.chart)}
              alt={`${g.final.name} training chart`}
              className="h-24 shrink-0 rounded border border-border"
            />
          )}
          <div className="text-xs">
            {g.final ? (
              <>
                <div className="font-mono text-sm text-fg">{g.final.name}</div>
                <div className="text-muted">
                  {g.final.size_mb} MB ·{" "}
                  {new Date(g.final.modified * 1000).toLocaleDateString()}
                  {g.final.training_type ? ` · ${g.final.training_type}` : ""}
                </div>
              </>
            ) : (
              <div className="text-muted">checkpoints only - no final model</div>
            )}
            {g.checkpoints.length > 0 && (
              <div className="mt-1.5 flex flex-wrap gap-1">
                {g.checkpoints.map((c) => (
                  <span key={c.file} className="chip" title={c.path}>
                    {c.name}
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
  {
    id: "crop",
    label:
      "crop sweep - mix aspect-ratio buckets (originals move to .scratch/fullres; refuses to re-run on a cropped img/)",
  },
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
  // Destructive by default is wrong for a manual run: the dry run reports
  // what would be deleted; applying is an explicit opt-in. (The automatic
  // post-download chain keeps its own apply=True - that is its purpose.)
  const [dedupeApply, setDedupeApply] = useState(false);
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
        <div className="mt-2 w-48">
          <div className="label">cluster target count</div>
          <input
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

function ValidationReport({
  marker,
  stale,
}: {
  marker: ValidationMarker;
  stale: boolean;
}) {
  return (
    <div className="panel mb-3 p-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className="label">Validation</span>
        <span className="text-xs text-muted">{marker.validated_at}</span>
        <span className="chip">
          {marker.tags_covered ? "clean metadata swap enabled" : "no clean .tags"}
        </span>
      </div>
      {stale && (
        <p className="mt-2 text-xs" style={{ color: "var(--color-warn)" }}>
          {marker.fingerprint
            ? "The dataset changed since this validation - run Validate again before training."
            : "This validation predates dataset fingerprinting - run Validate again to enable training."}
        </p>
      )}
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
              <td className="py-0.5 pr-3">{validationFolderLabel(s.folder)}</td>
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
  onStep,
}: {
  name: string;
  entry: ImageEntry;
  onClose: () => void;
  onStep: (delta: number) => void;
}) {
  const [caption, setCaption] = useState<string | null | undefined>(undefined);
  const [draft, setDraft] = useState("");
  const [saveState, setSaveState] = useState<"idle" | "saving" | "saved">("idle");
  const [saveError, setSaveError] = useState<string | null>(null);

  useEffect(() => {
    setCaption(undefined);
    setSaveState("idle");
    setSaveError(null);
    api
      .datasetCaption(name, entry.path)
      .then((r) => {
        setCaption(r.caption);
        setDraft(r.caption ?? "");
      })
      .catch(() => setCaption(null));
  }, [name, entry.path]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
        return;
      }
      // Arrow keys page through images, but not while typing a caption.
      if (
        e.target instanceof HTMLTextAreaElement ||
        e.target instanceof HTMLInputElement
      )
        return;
      if (e.key === "ArrowRight") onStep(1);
      else if (e.key === "ArrowLeft") onStep(-1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, onStep]);

  const dirty = caption !== undefined && draft !== (caption ?? "");
  const save = async () => {
    if (!dirty || saveState === "saving" || caption === undefined) return;
    setSaveState("saving");
    setSaveError(null);
    try {
      const trimmed = draft.trim();
      await api.saveCaption(name, entry.path, trimmed);
      // An empty caption deletes the .txt (backend contract).
      setCaption(trimmed || null);
      setSaveState("saved");
    } catch (e) {
      setSaveError(readableError(e));
      setSaveState("idle");
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex bg-bg/90 p-6"
      onClick={onClose}
    >
      <div
        className="flex max-h-full w-full max-w-5xl gap-4"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex flex-1 items-center justify-center gap-2">
          <button className="btn btn-sm" onClick={() => onStep(-1)} aria-label="Previous image">
            ←
          </button>
          <img
            src={api.fileUrl(name, entry.path)}
            alt={entry.name}
            className="max-h-[85vh] max-w-full rounded-md border border-border object-contain"
          />
          <button className="btn btn-sm" onClick={() => onStep(1)} aria-label="Next image">
            →
          </button>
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
          <textarea
            className="input mt-1 min-h-32 flex-1 resize-none overflow-auto font-mono text-xs leading-relaxed text-fg"
            value={draft}
            disabled={caption === undefined}
            placeholder={
              caption === undefined
                ? "loading…"
                : "comma-separated tags - empty saves delete the .txt"
            }
            onChange={(e) => {
              setDraft(e.target.value);
              if (saveState === "saved") setSaveState("idle");
            }}
          />
          <div className="mt-2 flex items-center gap-2">
            <button
              className="btn btn-sm btn-primary"
              onClick={save}
              disabled={!dirty || saveState === "saving" || caption === undefined}
            >
              {saveState === "saving" ? "Saving…" : "Save caption"}
            </button>
            {saveState === "saved" && (
              <span className="text-xs" style={{ color: "var(--color-ok)" }}>
                saved
              </span>
            )}
            {saveError && (
              <span className="text-xs" style={{ color: "var(--color-danger)" }}>
                {saveError}
              </span>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
