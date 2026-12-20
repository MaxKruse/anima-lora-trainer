import { ReactNode, useEffect, useRef } from "react";

const FOCUSABLE =
  'button:not([disabled]), [href], input:not([disabled]), select, textarea, [tabindex]:not([tabindex="-1"])';

/**
 * Shared confirmation dialog for destructive actions (0.12 data safety):
 * the caller renders the counts/bytes/warnings as children; confirm is
 * opt-in via the button, Escape or backdrop cancels. Focus moves to the
 * least destructive action (Cancel), Tab is trapped, focus restores on
 * close - the Lightbox contract.
 */
export default function ConfirmDialog({
  title,
  children,
  confirmLabel,
  cancelLabel = "Cancel",
  danger = false,
  confirmDisabled = false,
  onConfirm,
  onCancel,
}: {
  title: string;
  children: ReactNode;
  confirmLabel: string;
  cancelLabel?: string;
  danger?: boolean;
  confirmDisabled?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const dialogRef = useRef<HTMLDivElement>(null);
  const cancelRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const previouslyFocused = document.activeElement as HTMLElement | null;
    cancelRef.current?.focus();
    const onTab = (e: KeyboardEvent) => {
      if (e.key !== "Tab" || !dialogRef.current) return;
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
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onCancel();
      }
    };
    document.addEventListener("keydown", onTab);
    window.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onTab);
      window.removeEventListener("keydown", onKey);
      previouslyFocused?.focus();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-bg/90 p-6"
      onClick={onCancel}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        className="panel w-full max-w-md p-4"
        onClick={(e) => e.stopPropagation()}
      >
        <h3 className="font-mono text-sm">{title}</h3>
        <div className="mt-2 space-y-2 text-xs text-muted">{children}</div>
        <div className="mt-4 flex justify-end gap-2">
          <button ref={cancelRef} className="btn btn-sm" onClick={onCancel}>
            {cancelLabel}
          </button>
          <button
            className={"btn btn-sm " + (danger ? "btn-danger" : "btn-primary")}
            onClick={onConfirm}
            disabled={confirmDisabled}
          >
            {confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}
