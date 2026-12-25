import {
  FINISH_PASS_GUIDANCE,
  formatLearningRate,
} from "../lib/trainGuidance";
import {
  OPTIMIZER_OPTIONS,
  SCHEDULER_FIELD_LABELS,
  SCHEDULER_OPTIONS,
  isSelfAdaptiveOptimizer,
  planSummary,
  resolveStagePlan,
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

const stageLabel = (stage: StageDraft, index: number, count: number): string => {
  if (index === 0) return "Base training";
  if (index === count - 1 && stage.optimizer === "automagic5") {
    return "Automagic5 finishing pass";
  }
  return `Stage ${index + 1}`;
};

export default function TrainStages({
  stages,
  batchSize,
  totalSteps,
  onUpdate,
  onRemove,
  onAddFinish,
  onAddStage,
  onResetRecommended,
}: {
  stages: StageDraft[];
  batchSize: number;
  totalSteps: number;
  onUpdate: (id: number, patch: Partial<StageDraft>) => void;
  onRemove: (id: number) => void;
  onAddFinish: () => void;
  onAddStage?: () => void;
  onResetRecommended: () => void;
}) {
  const plan = resolveStagePlan(stages, { totalSteps, batchSize });
  const total = plan.reduce((sum, resolved) => sum + resolved.steps, 0);
  const hasFinish =
    stages.length > 1 &&
    stages[stages.length - 1].optimizer === "automagic5";
  return (
    <div className="border-t border-border pt-3">
      <div className="label">
        Stages{stages.length > 1 ? " (sequential, one LoRA)" : ""}
      </div>
      <p className="mt-1 text-[11px] text-muted">
        Leave steps or learning rate blank to use the recommended values shown.
      </p>
      <div className="mt-2 space-y-2">
        {stages.map((stage, index) => {
          const selfAdaptive = isSelfAdaptiveOptimizer(stage.optimizer);
          const fields = selfAdaptive ? [] : schedulerFields(stage.scheduler);
          const resolved = plan[index];
          const optimizerOptions =
            index === 0
              ? OPTIMIZER_OPTIONS.filter(
                  (option) =>
                    option.value !== "automagic5" ||
                    stage.optimizer === "automagic5",
                )
              : OPTIMIZER_OPTIONS;
          return (
            <div key={stage.id} className="rounded border border-border p-2">
              <div className="mb-1 text-xs text-muted">
                {stageLabel(stage, index, stages.length)}
              </div>
              <div className="grid grid-cols-2 gap-2">
                <NumField
                  label="max steps"
                  value={stage.max_steps}
                  placeholder={String(resolved.steps)}
                  onChange={(v) => onUpdate(stage.id, { max_steps: v })}
                />
                <NumField
                  label="learning rate"
                  value={stage.learning_rate}
                  placeholder={formatLearningRate(resolved.learningRate)}
                  onChange={(v) => onUpdate(stage.id, { learning_rate: v })}
                />
                <SelectField<TrainOptimizer>
                  label="optimizer"
                  value={stage.optimizer}
                  options={optimizerOptions}
                  onChange={(v) => {
                    const nextScheduler = isSelfAdaptiveOptimizer(v)
                      ? "constant"
                      : isSelfAdaptiveOptimizer(stage.optimizer) &&
                          stage.scheduler === "constant"
                        ? "cosine"
                        : stage.scheduler;
                    onUpdate(stage.id, {
                      optimizer: v,
                      scheduler: nextScheduler,
                    });
                  }}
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
                  scheduler ignored:{" "}
                  {
                    OPTIMIZER_OPTIONS.find((o) => o.value === stage.optimizer)
                      ?.label
                  }{" "}
                  adapts the learning rate itself
                </p>
              )}
              {stage.optimizer === "automagic5" && (
                <p className="mt-1 text-[11px] text-muted">
                  {FINISH_PASS_GUIDANCE}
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
                    warmup/decay: whole steps, or a fraction under 1 of the stage
                    steps
                  </p>
                </>
              )}
              <p className="mt-1 text-[11px] text-muted">
                planned: {planSummary(stage, resolved)}
              </p>
              {index > 0 && (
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
      <div className="mt-2 flex flex-wrap items-center gap-2">
        {!hasFinish && (
          <button className="btn btn-primary btn-sm" onClick={onAddFinish}>
            Add Automagic5 finishing pass
          </button>
        )}
        {onAddStage && (
          <button className="btn btn-sm" onClick={onAddStage}>
            + add stage
          </button>
        )}
        <button className="btn btn-sm" onClick={onResetRecommended}>
          reset steps and LR to recommended
        </button>
      </div>
      <div className="mt-2 text-xs text-muted">Total: {total} steps</div>
      {stages.length > 1 && (
        <p className="mt-1 text-[11px] text-muted">
          Stages train the same LoRA one after another, carrying the weights and
          optimizer state across. Earlier stages save
          out/&lt;Name&gt;_stageN.safetensors (1-based N); the final stage saves
          out/&lt;Name&gt;.safetensors, which is the finished LoRA.
        </p>
      )}
    </div>
  );
}
