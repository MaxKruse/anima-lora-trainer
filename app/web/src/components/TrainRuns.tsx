import type { TrainDefaults } from "../api";
import { planSummary, type RunDraft, type TrainOptimizer } from "../lib/train";
import { NumField, TextField } from "./fields";

export default function TrainRuns({
  runs,
  runPlans,
  repeats,
  optimizer,
  onUpdate,
  onRemove,
  onAdd,
}: {
  runs: RunDraft[];
  runPlans: Record<number, TrainDefaults | null | undefined>;
  repeats: string;
  optimizer: TrainOptimizer;
  onUpdate: (id: number, patch: Partial<RunDraft>) => void;
  onRemove: (id: number) => void;
  onAdd: () => void;
}) {
  return (
    <div className="border-t border-border pt-3">
      <div className="label">
        Runs{runs.length > 1 ? " (trained sequentially, one LoRA each)" : ""}
      </div>
      <div className="mt-2 space-y-2">
        {runs.map((run) => (
          <div key={run.id} className="rounded border border-border p-2">
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
              {runs.length > 1 && (
                <TextField
                  label="label"
                  value={run.label}
                  onChange={(v) => onUpdate(run.id, { label: v })}
                />
              )}
              <NumField
                label="max steps"
                value={run.max_steps}
                placeholder="auto"
                onChange={(v) => onUpdate(run.id, { max_steps: v })}
              />
              <NumField
                label="learning rate"
                value={run.learning_rate}
                placeholder="default"
                onChange={(v) => onUpdate(run.id, { learning_rate: v })}
              />
            </div>
            {runPlans[run.id] === null && (
              <p className="mt-1 text-[11px] text-warn">plan preview unavailable</p>
            )}
            {runPlans[run.id] && (
              <p className="mt-1 text-[11px] text-muted">
                plan: {planSummary(runPlans[run.id], repeats, optimizer)}
              </p>
            )}
            {runs.length > 1 && (
              <button
                className="mt-1 text-xs text-danger"
                onClick={() => onRemove(run.id)}
              >
                remove run
              </button>
            )}
          </div>
        ))}
      </div>
      <button className="btn btn-sm mt-2" onClick={onAdd}>
        + add run
      </button>
      {runs.length > 1 && (
        <p className="mt-1 text-[11px] text-muted">
          Runs train one after another into out/&lt;Name&gt;-&lt;Label&gt;.safetensors -
          re-running the plan skips runs whose LoRA already exists.
        </p>
      )}
    </div>
  );
}
