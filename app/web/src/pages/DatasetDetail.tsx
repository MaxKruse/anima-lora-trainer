import { useCallback, useMemo, useState } from "react";
import { api, type Dataset, type ImageEntry } from "../api";
import {
  EmptyState,
  ErrorBanner,
  ErrorBox,
  LoadingState,
} from "../components/Feedback";
import ImageGrid from "../components/ImageGrid";
import Lightbox from "../components/Lightbox";
import LorasSection from "../components/LorasSection";
import PrepPanel from "../components/PrepPanel";
import StoragePanel from "../components/StoragePanel";
import ValidationChip from "../components/ValidationChip";
import ValidationReport from "../components/ValidationReport";
import { readableError } from "../lib/errors";
import { sameImageList } from "../lib/grid";
import { usePolling } from "../lib/usePolling";
import { isDatasetMissingError } from "../lib/validation";

export default function DatasetDetail({
  name,
  onBack,
  onStarted,
  onTrain,
}: {
  name: string;
  onBack: () => void;
  onStarted: (jobId: string) => void;
  onTrain: () => void;
}) {
  const [ds, setDs] = useState<Dataset | null>(null);
  const [images, setImages] = useState<ImageEntry[] | null>(null);
  const [selected, setSelected] = useState<ImageEntry | null>(null);
  const [validating, setValidating] = useState(false);
  const [validateBatch, setValidateBatch] = useState("4");
  const [validateMsg, setValidateMsg] = useState<{
    text: string;
    kind: "ok" | "warn" | "bad";
  } | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [missing, setMissing] = useState(false);
  const [captionFilter, setCaptionFilter] = useState<"all" | "missing" | "captioned">("all");
  const [folderFilter, setFolderFilter] = useState("");

  // Grid filters: captioning status and subset folder. Memoized so an
  // unchanged poll keeps the same array identity for ImageGrid's memo.
  const folderImages = useMemo(
    () =>
      (images ?? []).filter(
        (i) => folderFilter === "" || i.subfolder === folderFilter,
      ),
    [images, folderFilter],
  );
  const filteredImages = useMemo(
    () =>
      folderImages.filter(
        (i) =>
          captionFilter === "all" ||
          (captionFilter === "missing" ? !i.has_caption : i.has_caption),
      ),
    [folderImages, captionFilter],
  );

  const refresh = useCallback(() => {
    api
      .dataset(name)
      .then((d) => {
        setDs(d);
        setMissing(false);
      })
      .catch((e) => {
        if (isDatasetMissingError(e)) setMissing(true);
        else setError(readableError(e));
      });
  }, [name]);

  // Poll status + image list: the grid must track prep stages landing and
  // the user's own file deletions / captioning outside the app.
  const load = useCallback(() => {
    Promise.all([api.dataset(name), api.datasetImages(name)])
      .then(([d, r]) => {
        setDs(d);
        setImages((prev) =>
          prev && sameImageList(prev, r.images) ? prev : r.images,
        );
        setError(null);
        setMissing(false);
        // Keep the lightbox's entry fresh, and drop it if its image was
        // deleted outside the app (paths are unique; names can repeat).
        setSelected((sel) =>
          sel ? (r.images.find((i) => i.path === sel.path) ?? null) : sel,
        );
      })
      .catch((e) => {
        if (isDatasetMissingError(e)) {
          setMissing(true);
          setError(null);
        } else {
          setError(readableError(e));
        }
      });
  }, [name]);
  usePolling(load, 3000);

  const runValidate = async () => {
    if (!ds || validating) return;
    const batch = Number(validateBatch);
    setValidating(true);
    setValidateMsg(null);
    setActionError(null);
    try {
      const r = await api.validate(name, {
        training_type: ds.training_type ?? "character",
        batch_size: Number.isInteger(batch) && batch > 0 ? batch : undefined,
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

  if (missing) {
    return (
      <ErrorBox
        tone="warn"
        message={`This dataset folder is no longer at datasets/${name} - it may have been moved or deleted outside the app. Return to Datasets to find it.`}
        action={{ label: "Back to datasets", onClick: onBack }}
      />
    );
  }
  if (error && !ds && !images) {
    return <ErrorBox message={error} onRetry={load} />;
  }
  if (!ds && !images) return <LoadingState />;

  const validation = ds?.validation ?? null;

  // Caption counts are scoped to the selected folder so the chips match
  // what the grid shows.
  const missingCount = folderImages.filter((i) => !i.has_caption).length;
  const selectedIndex = selected
    ? filteredImages.findIndex((i) => i.path === selected.path)
    : -1;
  const stepSelection = (delta: number) => {
    if (selectedIndex < 0) return;
    const next = filteredImages[selectedIndex + delta];
    if (next) setSelected(next);
  };

  const onCaptionSaved = (entry: ImageEntry, caption: string | null) => {
    const has_caption = caption !== null;
    setImages(
      (prev) =>
        prev?.map((i) => (i.path === entry.path ? { ...i, has_caption } : i)) ?? prev,
    );
    setSelected((sel) =>
      sel && sel.path === entry.path ? { ...sel, has_caption } : sel,
    );
    refresh();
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
        {ds && <ValidationChip dataset={ds} />}
        <label className="flex items-center gap-1 text-xs text-muted">
          batch
          <input
            className="input w-16 !py-0.5"
            type="number"
            min={1}
            value={validateBatch}
            aria-label="Validation batch size"
            onChange={(e) => setValidateBatch(e.target.value)}
          />
        </label>
        <button
          className="btn btn-sm"
          onClick={() => void runValidate()}
          disabled={validating}
        >
          {validating ? "Validating…" : "Validate"}
        </button>
        <button
          className="btn btn-sm btn-primary"
          onClick={onTrain}
          disabled={!ds?.validated}
          title={
            ds?.validated
              ? "Open the Train page with this dataset selected"
              : "Validate this dataset before training"
          }
        >
          Train now
        </button>
        <button
          className="btn btn-sm"
          onClick={() =>
            api.openFolder(name).catch((e) => setActionError(readableError(e)))
          }
        >
          Open folder
        </button>
        <button
          className="btn btn-sm"
          disabled={!ds || ds.images === 0}
          onClick={() =>
            api.openFolder(name, "img").catch((e) => setActionError(readableError(e)))
          }
        >
          Open img
        </button>
        {validateMsg && (
          <span
            className={
              "text-xs " +
              (validateMsg.kind === "ok"
                ? "text-ok"
                : validateMsg.kind === "warn"
                  ? "text-warn"
                  : "text-danger")
            }
            role="status"
          >
            {validateMsg.text}
          </span>
        )}
        {actionError && (
          <span className="text-xs text-danger" role="alert">
            {actionError}
          </span>
        )}
      </div>

      {error && (ds || images) && <ErrorBanner message={error} />}

      {validation && (
        <ValidationReport
          marker={validation}
          stale={ds?.validation_stale ?? false}
          reason={ds?.validation_stale_reason ?? null}
        />
      )}
      {ds && <LorasSection ds={ds} />}
      {ds && <PrepPanel ds={ds} onStarted={onStarted} />}
      {ds && (
        <StoragePanel ds={ds} onChanged={refresh} onDeleted={onBack} />
      )}
      {ds?.training_type && (
        <p className="mb-2 text-xs text-muted">last training type: {ds.training_type}</p>
      )}

      {images && images.length > 0 && (
        <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
          <select
            className="input w-auto"
            value={folderFilter}
            aria-label="Filter by folder"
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
              ["all", `all (${folderImages.length})`],
              ["missing", `no caption (${missingCount})`],
              ["captioned", `captioned (${folderImages.length - missingCount})`],
            ] as const
          ).map(([f, label]) => (
            <button
              key={f}
              className={"btn btn-sm" + (captionFilter === f ? " btn-primary" : "")}
              onClick={() => setCaptionFilter(f)}
              aria-pressed={captionFilter === f}
            >
              {label}
            </button>
          ))}
        </div>
      )}

      {images &&
        (filteredImages.length > 0 ? (
          <ImageGrid
            images={filteredImages}
            name={name}
            onSelect={setSelected}
            resetKey={`${name}|${folderFilter}|${captionFilter}`}
          />
        ) : (
          <EmptyState>
            {images.length === 0 ? "No images in img/" : "No images match the filter."}
          </EmptyState>
        ))}

      {selected && (
        <Lightbox
          name={name}
          entry={selected}
          canPrev={selectedIndex > 0}
          canNext={selectedIndex >= 0 && selectedIndex < filteredImages.length - 1}
          onClose={() => setSelected(null)}
          onStep={stepSelection}
          onSaved={onCaptionSaved}
        />
      )}
    </div>
  );
}
