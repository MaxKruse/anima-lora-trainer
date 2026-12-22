import type { TrainDefaults } from "../api";
import {
  automagic5StepHint,
  type AdvancedDraft,
  type TrainOptimizer,
} from "../lib/train";
import { Check, NumField, SelectField } from "./fields";

export default function TrainAdvanced({
  advanced,
  defaults,
  onChange,
  onBatchSizeChange,
}: {
  advanced: AdvancedDraft;
  defaults: TrainDefaults | null;
  onChange: (patch: Partial<AdvancedDraft>) => void;
  onBatchSizeChange: (value: string) => void;
}) {
  return (
    <div className="grid grid-cols-2 gap-3 border-t border-border pt-3">
      <NumField
        label="network dim"
        value={advanced.network_dim}
        placeholder={defaults ? String(defaults.network_dim) : ""}
        onChange={(v) => onChange({ network_dim: v })}
      />
      <NumField
        label="alpha"
        value={advanced.alpha}
        placeholder={defaults ? String(defaults.alpha) : ""}
        onChange={(v) => onChange({ alpha: v })}
      />
      <NumField
        label="batch size"
        value={advanced.batch_size}
        onChange={onBatchSizeChange}
      />
      <NumField
        label="repeats (empty = auto)"
        value={advanced.repeats}
        onChange={(v) => onChange({ repeats: v })}
      />
      <SelectField<TrainOptimizer>
        label="optimizer"
        value={advanced.optimizer}
        options={[
          { value: "automagic3", label: "automagic3 (default)" },
          { value: "automagic5", label: "automagic5 (experimental)" },
        ]}
        onChange={(v) => onChange({ optimizer: v })}
      />
      {advanced.optimizer === "automagic5" && (
        <p className="notice-warn col-span-2">
          {automagic5StepHint(defaults?.max_steps)}
        </p>
      )}
      <Check
        label="rebalance buckets"
        checked={advanced.rebalance}
        onChange={(v) => onChange({ rebalance: v })}
      />
      <Check
        label="2D Qwen VAE"
        checked={advanced.vae_2d}
        onChange={(v) => onChange({ vae_2d: v })}
      />
      <Check
        label="compile (triton)"
        checked={advanced.compile}
        onChange={(v) => onChange({ compile: v })}
      />
      <Check
        label="no gradient checkpointing"
        checked={advanced.no_gradient_checkpointing}
        onChange={(v) => onChange({ no_gradient_checkpointing: v })}
      />
      <Check
        label="no cache latents"
        checked={advanced.no_cache_latents}
        onChange={(v) => onChange({ no_cache_latents: v })}
      />
    </div>
  );
}
