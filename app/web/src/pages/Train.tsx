import { useCallback, useEffect, useId, useState } from "react";
import { EmptyState, ErrorBox, LoadingState } from "../components/Feedback";
import { SelectField } from "../components/fields";
import { api, type Dataset, type PreflightView, type SettingsView, type TrainDefaults } from "../api";
import { readableError } from "../lib/errors";
import { deriveLoraName } from "../lib/naming";
import { loadStored, saveStored } from "../lib/storage";
import { buildTrainPlan, buildTrainRequest, clampTotalSteps, validateTrainInput, type TrainType } from "../lib/train";
import { batchSizeAdvice, defaultTotalSteps, formatLearningRate } from "../lib/trainGuidance";
import { staleReasonText } from "../lib/validation";

const isTrainType = (value: unknown): value is TrainType =>
  value === "character" || value === "style" || value === "concept";

const TRAIN_TYPES: TrainType[] = ["character", "style", "concept"];
const DRAFT_KEY = "anima-studio:train-draft";

interface StoredDraft {
  dataset?: string;
  type?: string;
  name?: string;
}

const loadDraft = (): StoredDraft | null => {
  const stored = loadStored<StoredDraft | null>(DRAFT_KEY, null);
  return stored && typeof stored === "object" ? stored : null;
};

export default function Train({
  onStarted,
  onOpenDataset,
  onGoDownload,
  onOpenSettings,
  initialDataset,
}: {
  onStarted: () => void;
  onOpenDataset: (name: string) => void;
  onGoDownload: () => void;
  onOpenSettings: () => void;
  /** Dataset picked from its detail page ("Train now"); wins over the saved draft. */
  initialDataset?: string | null;
}) {
  const [initial] = useState(loadDraft);
  const [datasets, setDatasets] = useState<Dataset[] | null>(null);
  const [datasetsError, setDatasetsError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  // Picking a different dataset discards the draft's name and type: they were
  // entered for the other dataset, so this dataset's training type applies.
  const pickedFresh = Boolean(initialDataset && initialDataset !== initial?.dataset);
  const [dataset, setDataset] = useState(initialDataset ?? initial?.dataset ?? "");
  const [type, setType] = useState<TrainType>(
    isTrainType(initial?.type) && !pickedFresh ? initial.type : "character",
  );
  const [name, setName] = useState(pickedFresh ? "" : (initial?.name ?? ""));
  const [error, setError] = useState<string | null>(null);
  const [validationErrors, setValidationErrors] = useState<string[]>([]);
  const [starting, setStarting] = useState(false);
  const [defaults, setDefaults] = useState<TrainDefaults | null>(null);
  const [trainSettings, setTrainSettings] =
    useState<SettingsView["settings"]["training"] | null>(null);
  const nameId = useId();

  // Readiness gate: missing base models / environment must be visible here
  // (with the setup action), not as a failure that only shows in the job list.
  const [gate, setGate] = useState<PreflightView | null>(null);
  const refreshGate = useCallback(() => {
    api.preflight().then(setGate).catch(() => setGate(null));
  }, []);
  useEffect(() => {
    refreshGate();
  }, [refreshGate]);

  useEffect(() => {
    api
      .settings()
      .then((s) => setTrainSettings(s.settings.training))
      .catch(() => {});
  }, []);

  // Load datasets once (and on retry). A saved draft's dataset wins when it
  // still exists; otherwise the first dataset with images is selected.
  useEffect(() => {
    api
      .datasets()
      .then((all) => {
        setDatasetsError(null);
        const eligible = all.filter((d) => d.images > 0);
        setDatasets(eligible);
        if (eligible.length === 0) return;
        const chosen = eligible.find((d) => d.name === dataset) ?? eligible[0];
        if (chosen.name !== dataset) setDataset(chosen.name);
        if (chosen.name !== initial?.dataset || pickedFresh) {
          if (isTrainType(chosen.training_type)) setType(chosen.training_type);
        }
      })
      .catch((e) => setDatasetsError(readableError(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reloadKey]);

  const selected = datasets?.find((d) => d.name === dataset);
  const advice = batchSizeAdvice(selected?.images);
  const batchSize = advice?.preferred ?? trainSettings?.default_batch_size ?? 4;

  // Apply the settings default type only when nothing else chose one.
  useEffect(() => {
    if (!trainSettings || !datasets) return;
    const chosen = datasets.find((d) => d.name === dataset);
    if (!chosen || isTrainType(chosen.training_type)) return;
    if (initial?.type && !pickedFresh) return;
    setType(trainSettings.default_type);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [trainSettings, datasets, dataset]);

  // The effective type/batch step budget comes from the same backend logic
  // the training run uses, so the plan preview matches what will start.
  useEffect(() => {
    if (!dataset) return;
    let stale = false;
    api
      .trainDefaults({ type, dataset, batch_size: batchSize })
      .then((result) => {
        if (!stale) setDefaults(result);
      })
      .catch(() => {
        if (!stale) setDefaults(null);
      });
    return () => {
      stale = true;
    };
  }, [type, dataset, batchSize]);

  // Persist the working draft so switching tabs or reopening the app does
  // not throw away the half-entered form.
  useEffect(() => {
    saveStored(DRAFT_KEY, { dataset, type, name });
  }, [dataset, type, name]);

  // Editing any input invalidates the previous validation messages.
  useEffect(() => {
    setValidationErrors([]);
  }, [name, dataset, type]);

  const totalSteps = clampTotalSteps(
    defaults?.max_steps ?? defaultTotalSteps(type, batchSize),
  );
  const plan = buildTrainPlan(totalSteps, batchSize);
  const effectiveName = name.trim() || (dataset ? deriveLoraName(dataset, type) : "");
  const gateBlocked = gate !== null && !gate.train_ready;

  const start = async () => {
    if (!dataset || starting) return;
    const errors = validateTrainInput(name);
    if (errors.length > 0) {
      setValidationErrors(errors);
      return;
    }
    setStarting(true);
    setError(null);
    try {
      await api.startTrain(buildTrainRequest({ dataset, type, name, plan }));
      onStarted();
    } catch (e) {
      setError(readableError(e));
      setStarting(false);
    }
  };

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
  if (!datasets) return <LoadingState />;

  if (datasets.length === 0) {
    return (
      <EmptyState>
        No datasets with training images yet.{" "}
        <button className="underline" onClick={onGoDownload}>
          Download one
        </button>{" "}
        or add images to a dataset folder first.
      </EmptyState>
    );
  }

  return (
    <div className="mx-auto max-w-xl">
      <div className="panel space-y-4 p-4">
        <div>
          <SelectField
            label="Dataset"
            value={dataset}
            options={datasets.map((d) => ({
              value: d.name,
              label: `${d.name} (${d.images} images${d.validated ? "" : " - NOT validated"})`,
            }))}
            onChange={(value) => {
              const chosen = datasets.find((d) => d.name === value);
              setDataset(value);
              if (isTrainType(chosen?.training_type)) setType(chosen.training_type);
            }}
          />
          {selected && !selected.validated && (
            <p className="mt-1 flex flex-wrap items-center gap-2 text-xs text-warn">
              <span>
                {selected.validation_stale
                  ? staleReasonText(selected)
                  : "Validate this dataset before training."}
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
            {TRAIN_TYPES.map((t) => (
              <button
                key={t}
                className={"btn btn-sm" + (type === t ? " btn-primary" : "")}
                onClick={() => setType(t)}
                aria-pressed={type === t}
              >
                {t}
              </button>
            ))}
          </div>
        </div>

        <div>
          <label className="label block" htmlFor={nameId}>
            LoRA name (optional)
          </label>
          <input
            id={nameId}
            className="input mt-1 w-full"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder={effectiveName || "derived from dataset + type"}
            maxLength={64}
          />
          <p className="mt-1 text-xs text-muted">
            Saves as <code className="font-mono">out/{effectiveName || "Name"}.safetensors</code>.
            Letters, digits, _ and - only.
          </p>
        </div>

        <p className="text-xs text-muted">
          Batch size: <span className="text-fg">{batchSize}</span>
          {advice
            ? ` (automatic for ${selected?.images} images)`
            : " (default for small datasets)"}
        </p>

        <div className="rounded-md border border-border bg-panel2 p-3 text-xs">
          <div className="label">Recommended plan</div>
          <p className="mt-2">
            <span className="text-fg">AdamW base</span>: {plan.baseSteps} steps at LR{" "}
            {formatLearningRate(plan.baseLearningRate)}, cosine schedule with{" "}
            {plan.warmupSteps} warmup steps (2%).
          </p>
          <p className="mt-1">
            <span className="text-fg">Automagic5 finisher</span>: {plan.finishSteps}{" "}
            steps at LR {formatLearningRate(plan.finishLearningRate)}.
          </p>
          <p className="mt-1 text-muted">Total: {plan.totalSteps} steps.</p>
        </div>

        {validationErrors.length > 0 && (
          <ul className="list-inside list-disc text-xs text-danger" role="alert">
            {validationErrors.map((message, index) => (
              <li key={index}>{message}</li>
            ))}
          </ul>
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
              {gate.train_blockers.map((blocker) => (
                <li key={blocker.id}>
                  {blocker.label}: {blocker.detail}
                </li>
              ))}
            </ul>
            <div className="mt-2 flex gap-2">
              <button className="btn btn-sm" onClick={onOpenSettings}>
                Open Settings
              </button>
              <button className="btn btn-sm" onClick={refreshGate}>
                Re-check
              </button>
            </div>
          </div>
        )}

        <button
          className="btn btn-primary w-full"
          onClick={() => void start()}
          disabled={starting || !dataset || !selected?.validated || gateBlocked}
        >
          {starting ? "Starting…" : "Start training"}
        </button>
      </div>
    </div>
  );
}
