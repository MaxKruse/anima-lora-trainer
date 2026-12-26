import { useCallback, useState } from "react";
import { api, type Dataset, type ImageEntry } from "../api";
import {
  EmptyState,
  ErrorBanner,
  ErrorBox,
  LoadingState,
} from "../components/Feedback";
import ImageGrid from "../components/ImageGrid";
import Lightbox from "../components/Lightbox";
import ValidationChip from "../components/ValidationChip";
import { readableError } from "../lib/errors";
import { sameImageList } from "../lib/grid";
import { batchSizeAdvice } from "../lib/trainGuidance";
import { usePolling } from "../lib/usePolling";
import { isDatasetMissingError } from "../lib/validation";

export default function DatasetDetail({
  name,
  onBack,
  onTrain,
}: {
  name: string;
  onBack: () => void;
  onTrain: () => void;
}) {
  const [ds, setDs] = useState<Dataset | null>(null);
  const [images, setImages] = useState<ImageEntry[] | null>(null);
  const [selected, setSelected] = useState<ImageEntry | null>(null);
  const [validating, setValidating] = useState(false);
  const [validateMsg, setValidateMsg] = useState<{
    text: string;
    kind: "ok" | "warn" | "bad";
  } | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [missing, setMissing] = useState(false);

  // Poll status + image list: the grid must track files the user adds or
  // removes in the folder while the page is open.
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
    setValidating(true);
    setValidateMsg(null);
    setActionError(null);
    try {
      const batch = batchSizeAdvice(ds.images)?.preferred ?? 4;
      const r = await api.validate(name, {
        training_type: ds.training_type ?? "character",
        batch_size: batch,
      });
      setValidateMsg(
        !r.valid
          ? { text: `Invalid: ${r.warnings.join("; ")}`, kind: "bad" }
          : r.warnings.length === 0
            ? { text: "Validated", kind: "ok" }
            : { text: `Validated with ${r.warnings.length} warning(s)`, kind: "warn" },
      );
      load();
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

  const selectedIndex = selected
    ? (images ?? []).findIndex((image) => image.path === selected.path)
    : -1;
  const stepSelection = (delta: number) => {
    if (selectedIndex < 0) return;
    const next = (images ?? [])[selectedIndex + delta];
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
    load();
  };

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-3">
        <button className="btn btn-sm" onClick={onBack}>
          ← Datasets
        </button>
        <h2 className="font-mono text-base">{name}</h2>
        <span className="chip">{ds?.images ?? 0} images</span>
        {ds && <ValidationChip dataset={ds} />}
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

      {images &&
        (images.length > 0 ? (
          <ImageGrid
            images={images}
            name={name}
            onSelect={setSelected}
            resetKey={name}
          />
        ) : (
          <EmptyState>No images in img/ yet. Use Open folder to add some.</EmptyState>
        ))}

      {selected && (
        <Lightbox
          name={name}
          entry={selected}
          canPrev={selectedIndex > 0}
          canNext={
            selectedIndex >= 0 && selectedIndex < (images?.length ?? 0) - 1
          }
          onClose={() => setSelected(null)}
          onStep={stepSelection}
          onSaved={onCaptionSaved}
        />
      )}
    </div>
  );
}
