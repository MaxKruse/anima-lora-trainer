import type { ReactNode } from "react";

export function ErrorBox({
  message,
  onRetry,
  tone = "danger",
  action,
}: {
  message: string;
  onRetry?: () => void;
  tone?: "danger" | "warn";
  action?: { label: string; onClick: () => void };
}) {
  return (
    <div className="panel flex flex-wrap items-center gap-3 p-4 text-sm">
      <span className={tone === "warn" ? "text-warn" : "text-danger"}>{message}</span>
      {onRetry && (
        <button className="btn btn-sm" onClick={onRetry}>
          Retry
        </button>
      )}
      {action && (
        <button className="btn btn-sm" onClick={action.onClick}>
          {action.label}
        </button>
      )}
    </div>
  );
}

export function ErrorBanner({ message }: { message: string }) {
  return (
    <p className="mb-2 text-xs text-warn" role="status">
      last refresh failed - retrying: {message}
    </p>
  );
}

export function EmptyState({ children }: { children: ReactNode }) {
  return (
    <div className="panel p-6 text-center text-sm text-muted">{children}</div>
  );
}

/** Shared placeholder for pages and panels that are still loading. */
export function LoadingState({ label = "Loading…" }: { label?: string }) {
  return (
    <div className="text-sm text-muted" role="status">
      {label}
    </div>
  );
}
