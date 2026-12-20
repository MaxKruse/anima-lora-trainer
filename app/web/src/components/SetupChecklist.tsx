import { useState } from "react";
import type { PreflightView } from "../api";
import { LoadingState } from "./Feedback";
import { checkTone, setupInstructions } from "../lib/setup";

/**
 * The preflight checklist, shared by the first-run panel and the Settings
 * page. Every check shows its status chip, detail and (when the app can
 * act) a button; fixes the app cannot perform show copyable instructions.
 */
export default function SetupChecklist({
  preflight,
  onDownloadModels,
  onRefresh,
}: {
  preflight: PreflightView | null;
  onDownloadModels?: () => void;
  onRefresh?: () => void;
}) {
  const [openAction, setOpenAction] = useState<string | null>(null);

  if (!preflight) {
    return <LoadingState label="Checking your system…" />;
  }

  const attention = preflight.checks.filter((c) => c.status !== "ok");

  return (
    <div className="space-y-2">
      <ul className="space-y-2">
        {preflight.checks.map((check) => {
          const instructions = setupInstructions(check.action);
          return (
            <li key={check.id} className="flex items-start gap-2 text-sm">
              <span
                className={
                  "chip mt-0.5 shrink-0 " + checkTone(check.status)
                }
              >
                {check.status}
              </span>
              <div className="min-w-0">
                <span className="font-medium text-fg">{check.label}</span>
                <span className="text-muted"> - {check.detail}</span>
                {check.action === "download-models" && onDownloadModels && (
                  <button
                    className="btn btn-sm ml-2"
                    onClick={onDownloadModels}
                  >
                    {check.action_label ?? "Fix"}
                  </button>
                )}
                {instructions && (
                  <>
                    <button
                      className="ml-2 text-xs text-accent underline"
                      aria-expanded={openAction === check.id}
                      onClick={() =>
                        setOpenAction(
                          openAction === check.id ? null : check.id,
                        )
                      }
                    >
                      {check.action_label ?? "How to fix"}
                    </button>
                    {openAction === check.id && (
                      <pre className="mt-1 select-text whitespace-pre-wrap rounded bg-panel2 p-2 font-mono text-xs text-fg">
                        {instructions.lines.join("\n")}
                      </pre>
                    )}
                  </>
                )}
              </div>
            </li>
          );
        })}
      </ul>
      <div className="flex items-center gap-3 border-t border-border pt-2">
        <span className="text-xs text-muted" role="status">
          {attention.length === 0
            ? "All checks passed."
            : `${attention.length} check${attention.length === 1 ? "" : "s"} need attention.`}
        </span>
        {onRefresh && (
          <button className="btn btn-sm ml-auto" onClick={onRefresh}>
            Re-check
          </button>
        )}
      </div>
    </div>
  );
}
