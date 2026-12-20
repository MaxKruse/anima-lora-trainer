import { useCallback, useEffect, useRef, useState } from "react";
import { api, type UpdateCheckView } from "../api";
import { readableError } from "../lib/errors";
import { updateSummary } from "../lib/update";

/**
 * Manual update notice for the About panel (0.14, docs/adr/0005). One
 * non-blocking check when it mounts; failures stay muted. The release URL is
 * selectable text because the webview has no external-link permission.
 */
export default function UpdateNotice() {
  const [update, setUpdate] = useState<UpdateCheckView | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [opening, setOpening] = useState(false);
  const autoChecked = useRef(false);

  const check = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      setUpdate(await api.updateCheck());
    } catch (e) {
      setError(readableError(e));
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    if (autoChecked.current) return;
    autoChecked.current = true;
    void check();
  }, [check]);

  const openReleasePage = async () => {
    if (!update) return;
    setOpening(true);
    setError(null);
    try {
      await api.openUrl(update.url);
    } catch (e) {
      setError(readableError(e));
    } finally {
      setOpening(false);
    }
  };

  return (
    <div className="space-y-2 border-t border-border pt-2">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="text-xs font-semibold">Updates</h3>
        <button
          className="btn btn-sm ml-auto"
          onClick={() => void check()}
          disabled={busy}
        >
          {busy ? "Checking…" : update ? "Check again" : "Check for updates"}
        </button>
      </div>
      {update && (
        <>
          <p
            className={
              "text-xs " +
              (update.update_available ? "text-accent" : "text-muted")
            }
            role="status"
          >
            {updateSummary(update)}
          </p>
          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-xs">
            <dt className="text-muted">Current version</dt>
            <dd className="font-mono">{update.current_version}</dd>
            <dt className="text-muted">Latest release</dt>
            <dd className="font-mono">{update.latest_version ?? "unavailable"}</dd>
          </dl>
        </>
      )}
      {update?.update_available && (
        <div className="flex flex-wrap items-center gap-2">
          <button
            className="btn btn-sm btn-primary"
            onClick={() => void openReleasePage()}
            disabled={opening}
          >
            {opening ? "Opening…" : "Open release page"}
          </button>
          <span className="select-all break-all font-mono text-xs text-muted">
            {update.url}
          </span>
        </div>
      )}
      {error && (
        <p className="text-xs text-muted" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
