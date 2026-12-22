import type { TrainDefaults } from "../api";
import {
  OPTIMIZER_OPTIONS,
  SCHEDULER_FIELD_LABELS,
  SCHEDULER_OPTIONS,
  automagic5StepHint,
  isSelfAdaptiveOptimizer,
  planSummary,
  schedulerFields,
  type SchedulerField,
  type StageDraft,
  type TrainOptimizer,
} from "../lib/train";
import { NumField, SelectField } from "./fields";

const fieldPlaceholder = (scheduler: string, field: SchedulerField): string => {
  switch (field) {
    case "lr_warmup_steps":
    case "lr_decay_steps":
      return "0";
    case "lr_scheduler_num_cycles":
      return "1";
    case "lr_scheduler_power":
      return "1";
    case "lr_scheduler_timescale":
      return "auto";
    case "lr_scheduler_min_lr_ratio":
      return scheduler === "cosine_with_min_lr" ? "0.1" : "0";
  }
};

export default function TrainStages({
  stages,
  stagePlans,
  onUpdate,
  onRemove,
  onAdd,
}: {
  stages: StageDraft[];
  stagePlans: Record<number, TrainDefaults | null | undefined>;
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
        {stages.map((stage, index) => {
          const selfAdaptive = isSelfAdaptiveOptimizer(stage.optimizer);
          const fields = selfAdaptive ? [] : schedulerFields(stage.scheduler);
          return (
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
                <SelectField<TrainOptimizer>
                  label="optimizer"
                  value={stage.optimizer}
                  options={OPTIMIZER_OPTIONS}
                  onChange={(v) =>
                    onUpdate(stage.id, {
                      optimizer: v,
                      ...(isSelfAdaptiveOptimizer(v) ? { scheduler: "constant" as const } : {}),
                    })
                  }
                />
                {!selfAdaptive && (
                  <SelectField
                    label="scheduler"
                    value={stage.scheduler}
                    options={SCHEDULER_OPTIONS}
                    onChange={(v) => onUpdate(stage.id, { scheduler: v })}
                  />
                )}
              </div>
              {selfAdaptive && (
                <p className="mt-1 text-[11px] text-muted">
                  scheduler ignored: {OPTIMIZER_OPTIONS.find((o) => o.value === stage.optimizer)?.label}{" "}
                  adapts the learning rate itself
                </p>
              )}
              {stage.optimizer === "autolithium" && (
                <p className="mt-1 text-[11px] text-muted">
                  Automatic two-phase run: AdamW warmup and cosine settle for
                  the first 60% of steps, then a fresh adaptive detail phase
                  for the last 40%. No stage split needed.
                </p>
              )}
              {stage.optimizer === "automagic5" && (
                <p className="notice-warn mt-1">
                  {automagic5StepHint(stagePlans[stage.id]?.max_steps)}
                </p>
              )}
              {fields.length > 0 && (
                <>
                  <div className="mt-2 grid grid-cols-2 gap-2">
                    {fields.map((field) => (
                      <NumField
                        key={field}
                        label={SCHEDULER_FIELD_LABELS[field]}
                        value={stage[field]}
                        placeholder={fieldPlaceholder(stage.scheduler, field)}
                        onChange={(v) => onUpdate(stage.id, { [field]: v })}
                      />
                    ))}
                  </div>
                  <p className="mt-1 text-[11px] text-muted">
                    warmup/decay: whole steps, or a fraction under 1 of the stage steps
                  </p>
                </>
              )}
              {stagePlans[stage.id] === null && (
                <p className="mt-1 text-[11px] text-warn">plan preview unavailable</p>
              )}
              {stagePlans[stage.id] && (
                <p className="mt-1 text-[11px] text-muted">
                  plan: {planSummary(stagePlans[stage.id], stage.optimizer, stage.scheduler)}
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
          );
        })}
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
