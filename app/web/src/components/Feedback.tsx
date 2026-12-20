import type { ReactNode } from "react";

export function ErrorBox({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="panel flex flex-wrap items-center gap-3 p-4 text-sm">
      <span className="text-danger">{message}</span>
      {onRetry && (
        <button className="btn btn-sm" onClick={onRetry}>
          Retry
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
