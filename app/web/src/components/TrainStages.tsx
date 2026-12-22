import type { TrainDefaults } from "../api";
import { planSummary, type StageDraft, type TrainOptimizer } from "../lib/train";
import { NumField } from "./fields";

export default function TrainStages({
  stages,
  stagePlans,
  optimizer,
  onUpdate,
  onRemove,
  onAdd,
}: {
  stages: StageDraft[];
  stagePlans: Record<number, TrainDefaults | null | undefined>;
  optimizer: TrainOptimizer;
  onUpdate: (id: number, patch: Partial<StageDraft>) => void;
  onRemove: (id: number) => void;
  onAdd: () => void;
}) {
  return (
    <div className="border-t border-border pt-3">
      <div className="label">
        Stages{stages.length > 1 ? " (sequential, one LoRA)" : ""}
      </div>
      <div className="mt-2 space-y-2">
        {stages.map((stage, index) => (
          <div key={stage.id} className="rounded border border-border p-2">
            <div className="mb-1 text-xs text-muted">
              Stage {index + 1}
              {index > 0 ? " - continues from the previous stage" : ""}
            </div>
            <div className="grid grid-cols-2 gap-2">
              <NumField
                label="max steps"
                value={stage.max_steps}
                placeholder="auto"
                onChange={(v) => onUpdate(stage.id, { max_steps: v })}
              />
              <NumField
                label="learning rate"
                value={stage.learning_rate}
                placeholder={index === 0 ? "default" : "inherit"}
                onChange={(v) => onUpdate(stage.id, { learning_rate: v })}
              />
            </div>
            {stagePlans[stage.id] === null && (
              <p className="mt-1 text-[11px] text-warn">plan preview unavailable</p>
            )}
            {stagePlans[stage.id] && (
              <p className="mt-1 text-[11px] text-muted">
                plan: {planSummary(stagePlans[stage.id], optimizer)}
              </p>
            )}
            {stages.length > 1 && (
              <button
                className="mt-1 text-xs text-danger"
                onClick={() => onRemove(stage.id)}
              >
                remove stage
              </button>
            )}
          </div>
        ))}
      </div>
      <button className="btn btn-sm mt-2" onClick={onAdd}>
        + add stage
      </button>
      {stages.length > 1 && (
        <p className="mt-1 text-[11px] text-muted">
          Stages train the same LoRA one after another, carrying the weights and
          optimizer state across. Stage 1 saves out/&lt;Name&gt;.safetensors,
          stage N saves out/&lt;Name&gt;_stageN.safetensors.
        </p>
      )}
    </div>
  );
}
