import type { PreflightView } from "../api";

/** Plan errors, guidance warnings, the readiness gate and the Start button. */
export default function TrainRunControls({
  validationErrors,
  warnings,
  error,
  gate,
  gateBlocked,
  starting,
  canStart,
  stageCount,
  onStart,
  onOpenSettings,
  onRefreshGate,
}: {
  validationErrors: string[];
  warnings: string[];
  error: string | null;
  gate: PreflightView | null;
  gateBlocked: boolean;
  starting: boolean;
  canStart: boolean;
  stageCount: number;
  onStart: () => void;
  onOpenSettings: () => void;
  onRefreshGate: () => void;
}) {
  return (
    <>
      {validationErrors.length > 0 && (
        <ul className="list-inside list-disc text-xs text-danger" role="alert">
          {validationErrors.map((e, i) => (
            <li key={i}>{e}</li>
          ))}
        </ul>
      )}
      {warnings.length > 0 && (
        <div className="notice-warn" role="status">
          <p className="font-medium">Plan guidance:</p>
          <ul className="mt-1 list-inside list-disc">
            {warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </div>
      )}
      {error && (
        <p className="text-xs text-danger" role="alert">
          {error}
        </p>
      )}
      {gateBlocked && gate && (
        <div className="notice-warn" role="alert">
          <p className="font-medium">Not ready to train:</p>
          <ul className="mt-1 list-inside list-disc">
            {gate.train_blockers.map((b) => (
              <li key={b.id}>
                {b.label}: {b.detail}
              </li>
            ))}
          </ul>
          <div className="mt-2 flex gap-2">
            <button className="btn btn-sm" onClick={onOpenSettings}>
              Open Settings
            </button>
            <button className="btn btn-sm" onClick={onRefreshGate}>
              Re-check
            </button>
          </div>
        </div>
      )}
      <button
        className="btn btn-primary w-full"
        onClick={onStart}
        disabled={starting || !canStart || gateBlocked}
      >
        {starting
          ? "Starting…"
          : stageCount > 1
            ? `Start training (${stageCount} stages)`
            : "Start training"}
      </button>
    </>
  );
}
