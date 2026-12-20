import { useEffect, useRef, useState } from "react";
import { api, type ImageEntry } from "../api";
import { LatestGate } from "../lib/latest";
import { readableError } from "../lib/errors";
import ConfirmDialog from "./ConfirmDialog";

const FOCUSABLE =
  'button:not([disabled]), textarea:not([disabled]), input:not([disabled]), [href], [tabindex]:not([tabindex="-1"])';

type PendingAction = { kind: "close" } | { kind: "step"; delta: number };

export default function Lightbox({
  name,
  entry,
  canPrev,
  canNext,
  onClose,
  onStep,
  onSaved,
}: {
  name: string;
  entry: ImageEntry;
  canPrev: boolean;
  canNext: boolean;
  onClose: () => void;
  onStep: (delta: number) => void;
  onSaved: (entry: ImageEntry, caption: string | null) => void;
}) {
  const [caption, setCaption] = useState<string | null | undefined>(undefined);
  const [draft, setDraft] = useState("");
  const [saveState, setSaveState] = useState<"idle" | "saving" | "saved">("idle");
  const [saveError, setSaveError] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const [pending, setPending] = useState<PendingAction | null>(null);
  const gateRef = useRef<LatestGate | null>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const draftRef = useRef(draft);
  draftRef.current = draft;
  const pendingRef = useRef(pending);
  pendingRef.current = pending;

  // Only the newest caption response may land: paging quickly must never
  // pour the previous image's caption into the current draft.
  useEffect(() => {
    if (!gateRef.current) gateRef.current = new LatestGate();
    const gate = gateRef.current;
    const token = gate.next();
    const controller = new AbortController();
    setCaption(undefined);
    setSaveState("idle");
    setSaveError(null);
    setLoadError(null);
    api
      .datasetCaption(name, entry.path, controller.signal)
      .then((r) => {
        if (!gate.isCurrent(token)) return;
        setCaption(r.caption);
        setDraft(r.caption ?? "");
      })
      .catch((e) => {
        if (controller.signal.aborted || !gate.isCurrent(token)) return;
        setLoadError(readableError(e));
      });
    return () => controller.abort();
  }, [name, entry.path, reload]);

  const dirty = caption !== undefined && draft !== (caption ?? "");
  const locked = caption === undefined || loadError !== null;

  const requestClose = () => {
    if (pendingRef.current) return;
    if (dirty) {
      setPending({ kind: "close" });
      return;
    }
    onClose();
  };

  const step = (delta: number) => {
    if ((delta < 0 && !canPrev) || (delta > 0 && !canNext)) return;
    if (pendingRef.current) return;
    if (dirty) {
      setPending({ kind: "step", delta });
      return;
    }
    onStep(delta);
  };

  const confirmDiscard = () => {
    const action = pendingRef.current;
    setPending(null);
    if (!action) return;
    if (action.kind === "close") onClose();
    else onStep(action.delta);
  };

  const save = async () => {
    if (!dirty || saveState === "saving" || locked) return;
    setSaveState("saving");
    setSaveError(null);
    const submitted = draft.trim();
    try {
      const r = await api.saveCaption(name, entry.path, submitted);
      setCaption(r.caption);
      setSaveState("saved");
      if (draftRef.current.trim() === submitted) setDraft(r.caption ?? "");
      onSaved(entry, r.caption);
    } catch (e) {
      setSaveError(readableError(e));
      setSaveState("idle");
    }
  };

  // Focus handling: move focus into the dialog, trap Tab, restore on close.
  useEffect(() => {
    const previouslyFocused = document.activeElement as HTMLElement | null;
    closeRef.current?.focus();
    const onTab = (e: KeyboardEvent) => {
      if (pendingRef.current || e.key !== "Tab" || !dialogRef.current) return;
      const focusables = Array.from(
        dialogRef.current.querySelectorAll<HTMLElement>(FOCUSABLE),
      );
      if (focusables.length === 0) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onTab);
    return () => {
      document.removeEventListener("keydown", onTab);
      previouslyFocused?.focus();
    };
  }, []);

  // Keyboard shortcuts are re-bound every render so they always see the
  // current draft and dirty state. A confirmation dialog owns the keyboard
  // while it is open, so the viewer shortcuts stay inactive.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (pendingRef.current) return;
      if (e.key === "Escape") {
        e.preventDefault();
        requestClose();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        void save();
        return;
      }
      if (e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLInputElement) {
        return;
      }
      if (e.key === "ArrowRight") step(1);
      else if (e.key === "ArrowLeft") step(-1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <>
      <div className="fixed inset-0 z-50 flex bg-bg/90 p-6" onClick={requestClose}>
        <div
          ref={dialogRef}
          role="dialog"
          aria-modal="true"
          aria-label={`Image viewer: ${entry.name}`}
          className="flex max-h-full w-full max-w-5xl gap-4"
          onClick={(e) => e.stopPropagation()}
        >
          <div className="flex flex-1 items-center justify-center gap-2">
            <button
              className="btn btn-sm"
              onClick={() => step(-1)}
              disabled={!canPrev}
              aria-label="Previous image"
            >
              ←
            </button>
            <img
              src={api.fileUrl(name, entry.path)}
              alt={entry.name}
              className="max-h-[85vh] max-w-full rounded-md border border-border object-contain"
            />
            <button
              className="btn btn-sm"
              onClick={() => step(1)}
              disabled={!canNext}
              aria-label="Next image"
            >
              →
            </button>
          </div>
          <div className="panel flex w-80 shrink-0 flex-col p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="truncate font-mono text-xs" title={entry.path}>
                {entry.path}
              </span>
              <button
                ref={closeRef}
                className="btn btn-sm"
                onClick={requestClose}
                aria-label="Close image viewer"
              >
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
            <div className="mt-3 flex items-center gap-2">
              <div className="label">Caption</div>
              {dirty && <span className="text-[11px] text-warn">unsaved changes</span>}
            </div>
            <textarea
              className="input mt-1 min-h-32 flex-1 resize-none overflow-auto font-mono text-xs leading-relaxed text-fg"
              value={draft}
              disabled={locked}
              aria-label="Caption"
              placeholder={
                loadError
                  ? "caption unavailable"
                  : caption === undefined
                    ? "loading…"
                    : "comma-separated tags - empty saves delete the .txt"
              }
              onChange={(e) => {
                setDraft(e.target.value);
                if (saveState === "saved") setSaveState("idle");
              }}
            />
            {loadError && (
              <p className="mt-1 text-xs text-danger" role="alert">
                {loadError}{" "}
                <button className="underline" onClick={() => setReload((r) => r + 1)}>
                  Retry
                </button>
              </p>
            )}
            <div className="mt-2 flex items-center gap-2">
              <button
                className="btn btn-sm btn-primary"
                onClick={() => void save()}
                disabled={!dirty || saveState === "saving" || locked}
              >
                {saveState === "saving" ? "Saving…" : "Save caption"}
              </button>
              <span aria-live="polite" className="text-xs text-ok">
                {saveState === "saved" ? "saved" : ""}
              </span>
              {saveError && (
                <span className="text-xs text-danger" role="alert">
                  {saveError}
                </span>
              )}
            </div>
            <p className="mt-2 text-[11px] text-muted">
              Esc close · ←/→ page · Ctrl+Enter save
            </p>
          </div>
        </div>
      </div>
      {pending && (
        <ConfirmDialog
          title="Discard unsaved caption changes?"
          confirmLabel="Discard changes"
          danger
          onConfirm={confirmDiscard}
          onCancel={() => setPending(null)}
        >
          <p>
            The caption edits for this image have not been saved. Discarding
            them cannot be undone.
          </p>
        </ConfirmDialog>
      )}
    </>
  );
}
