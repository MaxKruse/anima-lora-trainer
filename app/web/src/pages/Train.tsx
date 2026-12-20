import { useCallback, useEffect, useState } from "react";
import { EmptyState, ErrorBox } from "../components/Feedback";
import TrainAdvanced from "../components/TrainAdvanced";
import TrainPresets from "../components/TrainPresets";
import TrainRuns from "../components/TrainRuns";
import { api, type Dataset, type TrainDefaults } from "../api";
import { readableError } from "../lib/errors";
import { deriveLoraName, freeLabel } from "../lib/naming";
import { loadStored, saveStored } from "../lib/storage";
import {
  buildTrainRequest,
  cloneRun,
  defaultAdvanced,
  makeRun,
  validateTrainDrafts,
  type AdvancedDraft,
  type RunDraft,
  type TrainPreset,
  type TrainType,
} from "../lib/train";

const TYPES: TrainType[] = ["character", "style", "concept"];

const isTrainType = (value: unknown): value is TrainType =>
  value === "character" || value === "style" || value === "concept";

interface StoredDraft {
  dataset?: string;
  type?: string;
  name?: string;
  advanced?: Partial<AdvancedDraft>;
  runs?: { label?: string; max_steps?: string; learning_rate?: string }[];
}

const PRESETS_KEY = "anima-studio:train-presets";
const DRAFT_KEY = "anima-studio:train-draft";

const loadPresets = (): TrainPreset[] => {
  const stored = loadStored<TrainPreset[]>(PRESETS_KEY, []);
  return Array.isArray(stored) ? stored : [];
};

const loadDraft = (): StoredDraft | null => {
  const stored = loadStored<StoredDraft | null>(DRAFT_KEY, null);
  return stored && typeof stored === "object" ? stored : null;
};

export default function Train({
  onStarted,
  onOpenDataset,
  onGoDownload,
}: {
  onStarted: (jobId: string) => void;
  onOpenDataset: (name: string) => void;
  onGoDownload: () => void;
}) {
  const [initial] = useState(loadDraft);
  const [datasets, setDatasets] = useState<Dataset[] | null>(null);
  const [datasetsError, setDatasetsError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const [dataset, setDataset] = useState(initial?.dataset ?? "");
  const [type, setType] = useState<TrainType>(
    isTrainType(initial?.type) ? initial.type : "character",
  );
  const [name, setName] = useState(initial?.name ?? "");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [validationErrors, setValidationErrors] = useState<string[]>([]);
  const [starting, setStarting] = useState(false);

  const [advanced, setAdvanced] = useState<AdvancedDraft>(() => ({
    ...defaultAdvanced(),
    ...(initial?.advanced ?? {}),
  }));
  const storedRuns = Array.isArray(initial?.runs) ? initial.runs : [];
  const [runs, setRuns] = useState<RunDraft[]>(() =>
    storedRuns.length
      ? storedRuns.map((run) =>
          makeRun({
            label: String(run?.label ?? ""),
            max_steps: String(run?.max_steps ?? ""),
            learning_rate: String(run?.learning_rate ?? ""),
          }),
        )
      : [makeRun({ label: "A" })],
  );
  const [defaults, setDefaults] = useState<TrainDefaults | null>(null);
  // Resolved plan preview per run id (undefined = pending, null = failed).
  const [runPlans, setRunPlans] = useState<Record<number, TrainDefaults | null | undefined>>({});

  const [presets, setPresets] = useState<TrainPreset[]>(loadPresets);
  const [presetName, setPresetName] = useState("");
  const [selectedPreset, setSelectedPreset] = useState("");

  // Persist the working draft so switching tabs or reopening the app does
  // not silently throw away a half-configured plan.
  useEffect(() => {
    saveStored(DRAFT_KEY, {
      dataset,
      type,
      name,
      advanced,
      runs: runs.map(({ label, max_steps, learning_rate }) => ({
        label,
        max_steps,
        learning_rate,
      })),
    });
  }, [dataset, type, name, advanced, runs]);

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
      .then((all) => {
        setDatasetsError(null);
        const eligible = all.filter((d) => d.images > 0);
        setDatasets(eligible);
        if (eligible.length === 0) return;
        const chosen = eligible.find((d) => d.name === dataset) ?? eligible[0];
        const nextType =
          chosen.name === dataset
            ? type
            : isTrainType(chosen.training_type)
              ? chosen.training_type
              : type;
        if (chosen.name !== dataset) setDataset(chosen.name);
        if (nextType !== type) setType(nextType);
        refreshDefaults(nextType, chosen.name, advanced.batch_size || "4");
      })
      .catch((e) => setDatasetsError(readableError(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [refreshDefaults, reloadKey]);

  // Per-run plan preview: one /api/defaults call per run with that run's
  // overrides, debounced so typing doesn't storm the backend.
  useEffect(() => {
    const timer = setTimeout(() => {
      for (const r of runs) {
        api
          .trainDefaults({
            type,
            dataset: dataset || undefined,
            batch_size: Number(advanced.batch_size) || 4,
            max_steps: r.max_steps === "" ? null : Number(r.max_steps),
            learning_rate: r.learning_rate === "" ? null : Number(r.learning_rate),
          })
          .then((d) => setRunPlans((p) => ({ ...p, [r.id]: d })))
          .catch(() => setRunPlans((p) => ({ ...p, [r.id]: null })));
      }
    }, 250);
    return () => clearTimeout(timer);
  }, [runs, type, dataset, advanced.batch_size]);

  // Editing any input invalidates the previous validation messages.
  useEffect(() => {
    setValidationErrors([]);
  }, [runs, advanced, name, dataset, type]);

  const updateRun = (id: number, patch: Partial<RunDraft>) =>
    setRuns((rs) => rs.map((r) => (r.id === id ? { ...r, ...patch } : r)));

  const addRun = () => setRuns((rs) => [...rs, makeRun({ label: freeLabel(rs) })]);

  const switchType = (t: TrainType) => {
    setType(t);
    refreshDefaults(t, dataset, advanced.batch_size);
  };

  const persistPresets = (next: TrainPreset[]) => {
    setPresets(next);
    saveStored(PRESETS_KEY, next);
  };

  const savePreset = () => {
    const nm = presetName.trim();
    if (!nm) {
      setError("Give the preset a name first.");
      return;
    }
    if (
      presets.some((p) => p.name === nm) &&
      !window.confirm(`Replace existing preset "${nm}"?`)
    ) {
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
    if (!window.confirm(`Delete preset "${nm}"?`)) return;
    persistPresets(presets.filter((x) => x.name !== nm));
    if (selectedPreset === nm) setSelectedPreset("");
  };

  const start = async () => {
    if (!dataset || starting) return;
    // Client-side gate: bad numerics, duplicate/missing labels, and illegal
    // names fail here with readable messages instead of an opaque API rejection.
    const errors = validateTrainDrafts(runs, advanced, name);
    if (errors.length > 0) {
      setValidationErrors(errors);
      return;
    }
    setStarting(true);
    setError(null);
    // One run uses the flat path; an A/B/C plan is sent for 2+ runs.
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
  const effectiveName = name.trim() || (dataset ? deriveLoraName(dataset, type) : "");

  if (!datasets && datasetsError) {
    return (
      <ErrorBox
        message={datasetsError}
        onRetry={() => {
          setDatasetsError(null);
          setReloadKey((k) => k + 1);
        }}
      />
    );
  }
  if (!datasets) return <div className="text-muted">Loading…</div>;

  if (datasets.length === 0) {
    return (
      <EmptyState>
        No datasets with training images yet.{" "}
        <button className="underline" onClick={onGoDownload}>
          Download one
        </button>{" "}
        first.
      </EmptyState>
    );
  }

  return (
    <div className="mx-auto max-w-2xl">
      <div className="panel space-y-3 p-4">
        <div>
          <div className="label">Dataset</div>
          <select
            className="input mt-1 w-full"
            value={dataset}
            onChange={(e) => {
              const d = datasets.find((x) => x.name === e.target.value);
              const d0 = e.target.value;
              const t = d?.training_type;
              const t0 = isTrainType(t) ? t : type;
              setDataset(d0);
              setType(t0);
              refreshDefaults(t0, d0, advanced.batch_size);
            }}
          >
            {datasets.map((d) => (
              <option key={d.name} value={d.name}>
                {d.name} ({d.images} images{d.validated ? "" : " - NOT validated"})
              </option>
            ))}
          </select>
          {sel && !sel.validated && (
            <p className="mt-1 flex flex-wrap items-center gap-2 text-xs text-warn">
              <span>
                {sel.validation_stale
                  ? "This dataset changed since it was validated - run Validate again before training."
                  : "This dataset has not been validated - run Validate before training."}
              </span>
              <button className="btn btn-sm" onClick={() => onOpenDataset(dataset)}>
                Open dataset to validate
              </button>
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
                aria-pressed={type === t}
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
            maxLength={64}
          />
          <p className="mt-1 text-xs text-muted">
            if set: letters, digits, _ and - only, up to 64 characters
            {effectiveName && (
              <>
                {" "}
                · saves as{" "}
                <code className="font-mono">
                  out/{effectiveName}
                  {runs.length > 1 ? "-<label>" : ""}.safetensors
                </code>
              </>
            )}
          </p>
        </div>

        <TrainPresets
          presets={presets}
          selected={selectedPreset}
          name={presetName}
          onSelect={(value) => {
            setSelectedPreset(value);
            if (value) applyPreset(value);
          }}
          onNameChange={setPresetName}
          onSave={savePreset}
          onDelete={() => selectedPreset && deletePreset(selectedPreset)}
        />

        <TrainRuns
          runs={runs}
          runPlans={runPlans}
          repeats={advanced.repeats}
          onUpdate={updateRun}
          onRemove={(id) => setRuns((rs) => rs.filter((x) => x.id !== id))}
          onAdd={addRun}
        />

        <button
          className="w-full text-xs text-muted"
          onClick={() => setShowAdvanced((s) => !s)}
          aria-expanded={showAdvanced}
        >
          {showAdvanced ? "▴ hide advanced" : "▾ advanced parameters"}
        </button>

        {showAdvanced && (
          <TrainAdvanced
            advanced={advanced}
            defaults={defaults}
            onChange={(patch) => setAdvanced((a) => ({ ...a, ...patch }))}
            onBatchSizeChange={(v) => {
              setAdvanced((a) => ({ ...a, batch_size: v }));
              refreshDefaults(type, dataset, v);
            }}
          />
        )}

        {validationErrors.length > 0 && (
          <ul className="list-inside list-disc text-xs text-danger" role="alert">
            {validationErrors.map((e, i) => (
              <li key={i}>{e}</li>
            ))}
          </ul>
        )}
        {error && (
          <p className="text-xs text-danger" role="alert">
            {error}
          </p>
        )}

        <button
          className="btn btn-primary w-full"
          onClick={() => void start()}
          disabled={starting || !dataset || !sel?.validated}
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
