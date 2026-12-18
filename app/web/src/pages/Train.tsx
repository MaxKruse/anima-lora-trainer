import { useCallback, useEffect, useState } from "react";
import { Check, NumField, TextField } from "../components/fields";
import {
  api,
  type Dataset,
  type TrainDefaults,
  type TrainRequest,
} from "../api";

const TYPES: TrainRequest["type"][] = ["character", "style", "concept"];
const CONCEPT_STRATEGY_IDS = ["constant", "cosine-floor", "cosine-restarts"];
// Short smoke-run budget for the Automagic3 test button.
const TEST_STEPS = 150;

export default function Train({ onStarted }: { onStarted: (jobId: string) => void }) {
  const [datasets, setDatasets] = useState<Dataset[] | null>(null);
  const [dataset, setDataset] = useState("");
  const [type, setType] = useState<TrainRequest["type"]>("character");
  const [name, setName] = useState("");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  const [advanced, setAdvanced] = useState({
    network_dim: "",
    alpha: "",
    lr: "",
    batch_size: "4",
    max_steps: "",
    optimizer: "",
    scheduler: "",
    repeats: "",
    strategy: "",
    rebalance: true,
    vae_2d: true,
    compile: false,
    no_gradient_checkpointing: false,
    no_cache_latents: false,
  });
  const [defaults, setDefaults] = useState<TrainDefaults | null>(null);

  // Re-populate the advanced fields with the effective values the Python
  // training logic would use for (type, dataset, batch size, strategy).
  const refreshDefaults = useCallback(
    (t: string, d: string, bs: string, strat: string, opt?: string) => {
      const bsNum = bs === "" ? undefined : Number(bs);
      api
        .trainDefaults({
          type: t,
          dataset: d || undefined,
          batch_size: bsNum,
          strategy: strat || null,
          optimizer: opt || null,
        })
        .then((r) => {
          setDefaults(r);
          setAdvanced((a) => ({
            ...a,
            network_dim: String(r.network_dim),
            alpha: String(r.alpha),
            lr: String(r.learning_rate),
            batch_size: String(bsNum ?? 4),
            max_steps: r.max_steps == null ? "" : String(r.max_steps),
            repeats: r.repeats == null ? "" : String(r.repeats),
            optimizer: r.optimizer,
            scheduler: r.scheduler ?? "",
          }));
        })
        .catch(() => setDefaults(null));
    },
    [],
  );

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
          refreshDefaults(t0, d0, "4", "");
        }
      })
      .catch((e) => setError(String(e)));
  }, [refreshDefaults]);

  const start = async () => {
    if (!dataset || starting) return;
    setStarting(true);
    setError(null);
    const num = (v: string) => (v === "" ? null : Number(v));
    const body: TrainRequest = {
      dataset,
      type,
      name: name || null,
      network_dim: num(advanced.network_dim),
      alpha: num(advanced.alpha),
      lr: num(advanced.lr),
      batch_size: num(advanced.batch_size),
      max_steps: num(advanced.max_steps),
      optimizer: advanced.optimizer || null,
      scheduler: advanced.scheduler || null,
      repeats: num(advanced.repeats),
      strategy:
        advanced.strategy === ""
          ? null
          : (advanced.strategy as TrainRequest["strategy"]),
      rebalance: advanced.rebalance,
      vae_2d: advanced.vae_2d,
      compile: advanced.compile,
      no_gradient_checkpointing: advanced.no_gradient_checkpointing,
      no_cache_latents: advanced.no_cache_latents,
    };
    try {
      const r = await api.startTrain(body);
      onStarted(r.job_id);
    } catch (e) {
      setError(String(e));
      setStarting(false);
    }
  };

  // Automagic3 smoke test: the optimizer adapts the LR itself (single-phase
  // constant plan), so a short run is enough to see the controller work.
  const testAutomagic = async () => {
    if (!dataset || starting) return;
    setStarting(true);
    setError(null);
    // Unique name per click: the CLI refuses to overwrite an existing
    // output model, so each test run gets its own artifact.
    const suffix = Date.now().toString(36).slice(-5);
    try {
      const r = await api.startTrain({
        dataset,
        type,
        name: `${dataset}-automagic-${suffix}`,
        max_steps: TEST_STEPS,
        optimizer: "Automagic3",
        scheduler: "constant",
      });
      onStarted(r.job_id);
    } catch (e) {
      setError(String(e));
      setStarting(false);
    }
  };

  const sel = datasets?.find((d) => d.name === dataset);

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
                t === "character" || t === "style" || t === "concept"
                  ? t
                  : type;
              setDataset(d0);
              setType(t0);
              refreshDefaults(t0, d0, advanced.batch_size, type === "concept" ? advanced.strategy : "", advanced.optimizer);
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
              This dataset has not been validated - open it in Datasets and run Validate first.
            </p>
          )}
        </div>

        <div>
          <div className="label">Type</div>
          <div className="mt-1 flex gap-2">
            {TYPES.map((t) => (
              <button
                key={t}
                className={
                  "btn btn-sm" + (type === t ? " btn-primary" : "")
                }
                onClick={() => {
                  setType(t);
                  const strat = t === "concept" ? advanced.strategy : "";
                  if (t !== "concept") setAdvanced((a) => ({ ...a, strategy: "" }));
                  refreshDefaults(t, dataset, advanced.batch_size, strat, advanced.optimizer);
                }}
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
            placeholder={dataset ? `${dataset} …` : ""}
          />
        </div>

        <button
          className="w-full text-xs text-muted"
          onClick={() => setShowAdvanced((s) => !s)}
        >
          {showAdvanced ? "▴ hide advanced" : "▾ advanced parameters"}
        </button>

        {showAdvanced && (
          <div className="grid grid-cols-2 gap-3 border-t border-border pt-3">
            <NumField label="network dim" value={advanced.network_dim} onChange={(v) => setAdvanced((a) => ({ ...a, network_dim: v }))} />
            <NumField label="alpha" value={advanced.alpha} onChange={(v) => setAdvanced((a) => ({ ...a, alpha: v }))} />
            <NumField label="learning rate" value={advanced.lr} onChange={(v) => setAdvanced((a) => ({ ...a, lr: v }))} />
            <NumField
              label="batch size"
              value={advanced.batch_size}
              onChange={(v) => {
                setAdvanced((a) => ({ ...a, batch_size: v }));
                refreshDefaults(type, dataset, v, type === "concept" ? advanced.strategy : "", advanced.optimizer);
              }}
            />
            <NumField label="max steps (auto)" value={advanced.max_steps} onChange={(v) => setAdvanced((a) => ({ ...a, max_steps: v }))} />
            <NumField label="repeats (auto)" value={advanced.repeats} onChange={(v) => setAdvanced((a) => ({ ...a, repeats: v }))} />
            <TextField
              label="optimizer"
              value={advanced.optimizer}
              onChange={(v) => {
                setAdvanced((a) => ({ ...a, optimizer: v }));
                refreshDefaults(type, dataset, advanced.batch_size, type === "concept" ? advanced.strategy : "", v);
              }}
            />
            <TextField label="scheduler" value={advanced.scheduler} onChange={(v) => setAdvanced((a) => ({ ...a, scheduler: v }))} />
            {type === "concept" && (
              <div className="col-span-2">
                <div className="label">strategy (default: sweep all three)</div>
                <select
                  className="input mt-1 w-full"
                  value={advanced.strategy}
                  onChange={(e) => {
                    setAdvanced((a) => ({ ...a, strategy: e.target.value }));
                    refreshDefaults(type, dataset, advanced.batch_size, e.target.value, advanced.optimizer);
                  }}
                >
                  <option value="">sweep all</option>
                  {CONCEPT_STRATEGY_IDS.map((s) => (
                    <option key={s} value={s}>
                      {s} ({defaults?.concept_budgets?.[s] ?? "…"} steps)
                    </option>
                  ))}
                </select>
              </div>
            )}
            <Check label="rebalance buckets" checked={advanced.rebalance} onChange={(v) => setAdvanced((a) => ({ ...a, rebalance: v }))} />
            <Check label="2D Qwen VAE" checked={advanced.vae_2d} onChange={(v) => setAdvanced((a) => ({ ...a, vae_2d: v }))} />
            <Check label="compile (triton)" checked={advanced.compile} onChange={(v) => setAdvanced((a) => ({ ...a, compile: v }))} />
            <Check label="no gradient checkpointing" checked={advanced.no_gradient_checkpointing} onChange={(v) => setAdvanced((a) => ({ ...a, no_gradient_checkpointing: v }))} />
            <Check label="no cache latents" checked={advanced.no_cache_latents} onChange={(v) => setAdvanced((a) => ({ ...a, no_cache_latents: v }))} />
          </div>
        )}

        {showAdvanced && defaults && defaults.phases.length > 0 && (
          <p className="border-t border-border pt-2 text-xs text-muted">
            plan: {defaults.phases
              .map(
                (p) =>
                  `${p.steps} steps @ ${p.learning_rate} (${p.scheduler}` +
                  (p.min_lr_ratio ? `, floor ${p.min_lr_ratio}` : "") +
                  (p.num_cycles ? `, ${p.num_cycles} cycles` : "") +
                  ")",
              )
              .join(" → ")}
          </p>
        )}

        {error && <p className="text-xs text-danger">{error}</p>}

        <button className="btn btn-primary w-full" onClick={start} disabled={starting || !dataset}>
          {starting ? "Starting…" : "Start training"}
        </button>

        <div className="border-t border-border pt-3">
          <button
            className="btn w-full"
            onClick={testAutomagic}
            disabled={starting || !dataset || type === "concept"}
            title={
              type === "concept"
                ? "Automagic3 is not available for concept runs"
                : "Short smoke run with the self-adapting Automagic3 optimizer"
            }
          >
            ▶ Test Automagic3 ({TEST_STEPS} steps)
          </button>
          <p className="mt-1 text-[11px] text-muted">
            Single-phase smoke run: the optimizer adapts the LR itself - watch
            the LR curve live in Jobs. Each run writes its own test LoRA.
          </p>
        </div>
      </div>
    </div>
  );
}

