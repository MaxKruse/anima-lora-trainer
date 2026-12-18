import { useCallback, useEffect, useState } from "react";
import { Check, NumField, TextField } from "../components/fields";
import { api, type Dataset, type TrainDefaults } from "../api";
import { readableError } from "../lib/errors";
import {
  STRATEGY_IDS,
  buildTrainRequest,
  cloneRun,
  defaultAdvanced,
  freeLabel,
  makeRun,
  transitionRunsForType,
  validateTrainDrafts,
  type AdvancedDraft,
  type RunDraft,
  type TrainType,
} from "../lib/train";

const TYPES: TrainType[] = ["character", "style", "concept"];
const OPTIMIZERS = ["AdamW8Bit", "Automagic3"];
const SCHEDULERS = ["cosine", "constant", "cosine_with_min_lr", "cosine_with_restarts"];

/** A saved A/B/C... setup: type + runs + plan-level advanced params. */
interface TrainPreset {
  name: string;
  type: TrainType;
  advanced: AdvancedDraft;
  runs: RunDraft[];
}

const PRESETS_KEY = "anima-studio:train-presets";

const loadPresets = (): TrainPreset[] => {
  try {
    return JSON.parse(localStorage.getItem(PRESETS_KEY) ?? "[]");
  } catch {
    return [];
  }
};

export default function Train({ onStarted }: { onStarted: (jobId: string) => void }) {
  const [datasets, setDatasets] = useState<Dataset[] | null>(null);
  const [dataset, setDataset] = useState("");
  const [type, setType] = useState<TrainType>("character");
  const [name, setName] = useState("");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  const [advanced, setAdvanced] = useState<AdvancedDraft>(defaultAdvanced);
  const [runs, setRuns] = useState<RunDraft[]>(() => [makeRun({ label: "A" })]);
  const [defaults, setDefaults] = useState<TrainDefaults | null>(null);
  // Resolved plan preview per run id (null = fetch failed / not yet back).
  const [runPlans, setRunPlans] = useState<Record<number, TrainDefaults | null>>({});

  const [presets, setPresets] = useState<TrainPreset[]>(loadPresets);
  const [presetName, setPresetName] = useState("");
  const [selectedPreset, setSelectedPreset] = useState("");

  // Re-populate the plan-level fields with the effective values the Python
  // training logic would use for (type, dataset, batch size).
  const refreshDefaults = useCallback((t: string, d: string, bs: string) => {
    const bsNum = bs === "" ? undefined : Number(bs);
    api
      .trainDefaults({ type: t, dataset: d || undefined, batch_size: bsNum })
      .then((r) => {
        setDefaults(r);
        // network_dim/alpha are NOT re-populated here: they are type
        // defaults the user may have overridden by hand, and resetting
        // them on every dataset/type/batch change silently lost that
        // tuning. Empty fields fall back to the type default (the
        // placeholder shows it) and the request sends null.
        setAdvanced((a) => ({ ...a, batch_size: String(bsNum ?? 4) }));
      })
      .catch(() => setDefaults(null));
  }, []);

  useEffect(() => {
    api
      .datasets()
      .then((ds) => {
        setDatasets(ds);
        if (ds.length > 0) {
          const d0 = ds[0].name;
          const t0 =
            ds[0].training_type === "character" ||
            ds[0].training_type === "style" ||
            ds[0].training_type === "concept"
              ? ds[0].training_type
              : "character";
          setDataset(d0);
          setType(t0);
          refreshDefaults(t0, d0, "4");
        }
      })
      .catch((e) => setError(readableError(e)));
  }, [refreshDefaults]);

  // Per-run plan preview: one /api/defaults call per run with that run's
  // overrides, debounced so typing doesn't storm the backend.
  useEffect(() => {
    const timer = setTimeout(() => {
      // A multi-run concept plan lets each strategy own its budget; the
      // backend drops per-run steps/LR for those entries, so the preview
      // must not send them either (or it would promise a different plan).
      const conceptPlan = type === "concept" && runs.length > 1;
      for (const r of runs) {
        api
          .trainDefaults({
            type,
            dataset: dataset || undefined,
            batch_size: Number(advanced.batch_size) || 4,
            strategy: r.strategy || null,
            optimizer: r.optimizer || null,
            max_steps: conceptPlan || r.max_steps === "" ? null : Number(r.max_steps),
            learning_rate: conceptPlan || r.learning_rate === "" ? null : Number(r.learning_rate),
            scheduler: r.scheduler || null,
            // A/B mode (2+ runs): each entry is a single-phase run, so the
            // preview shows one phase; a lone run uses the type's plan.
            single_phase: runs.length > 1,
          })
          .then((d) => setRunPlans((p) => ({ ...p, [r.id]: d })))
          .catch(() => setRunPlans((p) => ({ ...p, [r.id]: null })));
      }
    }, 250);
    return () => clearTimeout(timer);
  }, [runs, type, dataset, advanced.batch_size]);

  const updateRun = (id: number, patch: Partial<RunDraft>) =>
    setRuns((rs) => rs.map((r) => (r.id === id ? { ...r, ...patch } : r)));

  const addRun = () =>
    setRuns((rs) => [
      ...rs,
      makeRun({
        label: freeLabel(rs),
        ...(type === "concept" ? { strategy: STRATEGY_IDS[0], optimizer: "" } : {}),
      }),
    ]);

  const switchType = (t: TrainType) => {
    setType(t);
    // Seeds the three strategy runs for concept, clears strategies when
    // leaving it, and clears the scheduler / Automagic3 that concept
    // rejects (hidden fields would otherwise ride along and fail the run).
    setRuns((rs) => transitionRunsForType(rs, t));
    refreshDefaults(t, dataset, advanced.batch_size);
  };

  const persistPresets = (next: TrainPreset[]) => {
    setPresets(next);
    localStorage.setItem(PRESETS_KEY, JSON.stringify(next));
  };

  const savePreset = () => {
    const nm = presetName.trim();
    if (!nm) {
      setError("Give the preset a name first.");
      return;
    }
    const preset: TrainPreset = {
      name: nm,
      type,
      advanced: { ...advanced },
      runs: runs.map((r) => ({ ...r })),
    };
    persistPresets([...presets.filter((p) => p.name !== nm), preset]);
    setSelectedPreset(nm);
    setError(null);
  };

  const applyPreset = (nm: string) => {
    const p = presets.find((x) => x.name === nm);
    if (!p) return;
    setType(p.type);
    setAdvanced({ ...defaultAdvanced(), ...p.advanced });
    setRuns(p.runs.map((r) => cloneRun(r)));
    refreshDefaults(p.type, dataset, p.advanced.batch_size);
  };

  const deletePreset = (nm: string) => {
    persistPresets(presets.filter((x) => x.name !== nm));
    if (selectedPreset === nm) setSelectedPreset("");
  };

  const start = async () => {
    if (!dataset || starting) return;
    // Client-side gate: bad numerics, duplicate/missing labels, concept
    // runs without a strategy, and illegal names fail here with a readable
    // message instead of mid-run or as an opaque API rejection.
    const errors = validateTrainDrafts(runs, type, advanced, name);
    if (errors.length > 0) {
      setError(errors.join(" "));
      return;
    }
    setStarting(true);
    setError(null);
    // One run trains through the flat legacy path (the type's standard
    // plan); an A/B/C run plan is only sent for 2+ runs.
    try {
      const r = await api.startTrain(
        buildTrainRequest({ dataset, type, name, advanced, runs }),
      );
      onStarted(r.job_id);
    } catch (e) {
      setError(readableError(e));
      setStarting(false);
    }
  };

  const sel = datasets?.find((d) => d.name === dataset);

  const planLine = (d: TrainDefaults | null | undefined): string => {
    if (!d || d.phases.length === 0) return "";
    const manualRepeats = advanced.repeats.trim() !== "";
    const rep = manualRepeats
      ? ` · repeats ${advanced.repeats.trim()} (manual)`
      : d.repeats != null
        ? ` · repeats ${d.repeats}`
        : "";
    if (d.optimizer === "Automagic3") {
      // Automagic3 adapts the LR itself and kohya's scheduler is disabled
      // for it: printing the phase schedules would promise a curve the
      // run never follows.
      const phaseNote = d.phases.length > 1 ? `${d.phases.length} phases` : "1 phase";
      return `${d.max_steps ?? "?"} steps${rep} · ${phaseNote}, LR self-adapting (Automagic3)`;
    }
    const phases = d.phases
      .map(
        (p) =>
          `${p.steps} @ ${p.learning_rate} (${p.scheduler}` +
          (p.min_lr_ratio ? `, floor ${p.min_lr_ratio}` : "") +
          (p.num_cycles ? `, ${p.num_cycles} cycles` : "") +
          ")",
      )
      .join(" → ");
    return `${d.max_steps ?? "?"} steps${rep} · ${phases}`;
  };

  return (
    <div className="mx-auto max-w-2xl">
      <div className="panel space-y-3 p-4">
        <div>
          <div className="label">Dataset</div>
          <select
            className="input mt-1 w-full"
            value={dataset}
            onChange={(e) => {
              const d = datasets?.find((x) => x.name === e.target.value);
              const d0 = e.target.value;
              const t = d?.training_type;
              const t0 =
                t === "character" || t === "style" || t === "concept" ? t : type;
              setDataset(d0);
              setType(t0);
              refreshDefaults(t0, d0, advanced.batch_size);
            }}
          >
            {(datasets ?? []).map((d) => (
              <option key={d.name} value={d.name}>
                {d.name} ({d.images} images{d.validated ? "" : " - NOT validated"})
              </option>
            ))}
          </select>
          {sel && !sel.validated && (
            <p className="mt-1 text-xs text-warn">
              {sel.validation_stale
                ? "This dataset changed since it was validated - open it in Datasets and run Validate again before training."
                : "This dataset has not been validated - open it in Datasets and run Validate first."}
            </p>
          )}
        </div>

        <div>
          <div className="label">Type</div>
          <div className="mt-1 flex gap-2">
            {TYPES.map((t) => (
              <button
                key={t}
                className={"btn btn-sm" + (type === t ? " btn-primary" : "")}
                onClick={() => switchType(t)}
              >
                {t}
              </button>
            ))}
          </div>
        </div>

        <div>
          <div className="label">LoRA name (default: derived from dataset + type)</div>
          <input
            className="input mt-1 w-full"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="derived from dataset + type"
          />
          <p className="mt-1 text-xs text-muted">
            if set: letters, digits, _ and - only, up to 64 characters
          </p>
        </div>

        <div className="border-t border-border pt-3">
          <div className="label">Presets</div>
          <div className="mt-1 flex gap-2">
            <select
              className="input flex-1"
              value={selectedPreset}
              onChange={(e) => {
                setSelectedPreset(e.target.value);
                if (e.target.value) applyPreset(e.target.value);
              }}
            >
              <option value="">load preset…</option>
              {presets.map((p) => (
                <option key={p.name} value={p.name}>
                  {p.name} ({p.runs.length} run{p.runs.length > 1 ? "s" : ""}, {p.type})
                </option>
              ))}
            </select>
            <button
              className="btn btn-sm"
              onClick={() => selectedPreset && deletePreset(selectedPreset)}
              disabled={!selectedPreset}
            >
              Delete
            </button>
          </div>
          <div className="mt-2 flex gap-2">
            <input
              className="input flex-1"
              value={presetName}
              onChange={(e) => setPresetName(e.target.value)}
              placeholder="preset name - saves type, runs and advanced params"
            />
            <button className="btn btn-sm" onClick={savePreset}>
              Save
            </button>
          </div>
        </div>

        <div className="border-t border-border pt-3">
          <div className="label">
            Runs{runs.length > 1 ? " (trained sequentially, one LoRA each)" : ""}
          </div>
          <div className="mt-2 space-y-2">
            {runs.map((r) => (
              <div key={r.id} className="rounded border border-border p-2">
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                  {runs.length > 1 && (
                    <TextField
                      label="label"
                      value={r.label}
                      onChange={(v) => updateRun(r.id, { label: v })}
                    />
                  )}
                  <div>
                    <div className="label">optimizer</div>
                    <select
                      className="input mt-1 w-full"
                      value={r.optimizer}
                      onChange={(e) => updateRun(r.id, { optimizer: e.target.value })}
                    >
                      <option value="">default</option>
                      {OPTIMIZERS.filter(
                        (o) => type !== "concept" || o !== "Automagic3",
                      ).map((o) => (
                        <option key={o} value={o}>
                          {o}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <div className="label">scheduler</div>
                    {type === "concept" ? (
                      <div className="input mt-1 w-full text-muted">
                        owned by strategy
                      </div>
                    ) : (
                      <select
                        className="input mt-1 w-full"
                        value={r.scheduler}
                        onChange={(e) => updateRun(r.id, { scheduler: e.target.value })}
                      >
                        <option value="">default</option>
                        {SCHEDULERS.map((s) => (
                          <option key={s} value={s}>
                            {s}
                          </option>
                        ))}
                      </select>
                    )}
                  </div>
                  {type === "concept" && runs.length > 1 ? (
                    <>
                      <div>
                        <div className="label">max steps</div>
                        <div className="input mt-1 w-full text-muted">strategy budget</div>
                      </div>
                      <div>
                        <div className="label">learning rate</div>
                        <div className="input mt-1 w-full text-muted">strategy default</div>
                      </div>
                    </>
                  ) : (
                    <>
                      <NumField
                        label="max steps"
                        value={r.max_steps}
                        placeholder={
                          type === "concept" && r.strategy
                            ? String(defaults?.concept_budgets?.[r.strategy] ?? "auto")
                            : "auto"
                        }
                        onChange={(v) => updateRun(r.id, { max_steps: v })}
                      />
                      <NumField
                        label="learning rate"
                        value={r.learning_rate}
                        placeholder="default"
                        onChange={(v) => updateRun(r.id, { learning_rate: v })}
                      />
                    </>
                  )}
                  {type === "concept" && (
                    <div>
                      <div className="label">strategy</div>
                      <select
                        className="input mt-1 w-full"
                        value={r.strategy}
                        onChange={(e) => updateRun(r.id, { strategy: e.target.value })}
                      >
                        <option value="">—</option>
                        {STRATEGY_IDS.map((s) => (
                          <option key={s} value={s}>
                            {s}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}
                </div>
                {runPlans[r.id] && (
                  <p className="mt-1 text-[11px] text-muted">
                    plan: {planLine(runPlans[r.id])}
                  </p>
                )}
                {runs.length > 1 && (
                  <button
                    className="mt-1 text-xs text-danger"
                    onClick={() => setRuns((rs) => rs.filter((x) => x.id !== r.id))}
                  >
                    remove run
                  </button>
                )}
              </div>
            ))}
          </div>
          <button className="btn btn-sm mt-2" onClick={addRun}>
            + add run
          </button>
          {runs.length > 1 && (
            <p className="mt-1 text-[11px] text-muted">
              Runs train one after another into out/&lt;Name&gt;-&lt;Label&gt;.safetensors -
              re-running the plan skips runs whose LoRA already exists.
            </p>
          )}
        </div>

        <button
          className="w-full text-xs text-muted"
          onClick={() => setShowAdvanced((s) => !s)}
        >
          {showAdvanced ? "▴ hide advanced" : "▾ advanced parameters"}
        </button>

        {showAdvanced && (
          <div className="grid grid-cols-2 gap-3 border-t border-border pt-3">
            <NumField label="network dim" value={advanced.network_dim} placeholder={defaults ? String(defaults.network_dim) : ""} onChange={(v) => setAdvanced((a) => ({ ...a, network_dim: v }))} />
            <NumField label="alpha" value={advanced.alpha} placeholder={defaults ? String(defaults.alpha) : ""} onChange={(v) => setAdvanced((a) => ({ ...a, alpha: v }))} />
            <NumField
              label="batch size"
              value={advanced.batch_size}
              onChange={(v) => {
                setAdvanced((a) => ({ ...a, batch_size: v }));
                refreshDefaults(type, dataset, v);
              }}
            />
            <NumField label="repeats (empty = auto)" value={advanced.repeats} onChange={(v) => setAdvanced((a) => ({ ...a, repeats: v }))} />
            <Check label="rebalance buckets" checked={advanced.rebalance} onChange={(v) => setAdvanced((a) => ({ ...a, rebalance: v }))} />
            <Check label="2D Qwen VAE" checked={advanced.vae_2d} onChange={(v) => setAdvanced((a) => ({ ...a, vae_2d: v }))} />
            <Check label="compile (triton)" checked={advanced.compile} onChange={(v) => setAdvanced((a) => ({ ...a, compile: v }))} />
            <Check label="no gradient checkpointing" checked={advanced.no_gradient_checkpointing} onChange={(v) => setAdvanced((a) => ({ ...a, no_gradient_checkpointing: v }))} />
            <Check label="no cache latents" checked={advanced.no_cache_latents} onChange={(v) => setAdvanced((a) => ({ ...a, no_cache_latents: v }))} />
          </div>
        )}

        {error && <p className="text-xs text-danger">{error}</p>}

        <button
          className="btn btn-primary w-full"
          onClick={start}
          disabled={starting || !dataset}
        >
          {starting
            ? "Starting…"
            : runs.length > 1
              ? `Start training (${runs.length} runs)`
              : "Start training"}
        </button>
      </div>
    </div>
  );
}