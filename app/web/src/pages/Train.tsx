import { useCallback, useEffect, useId, useRef, useState } from "react";
import ConfirmDialog from "../components/ConfirmDialog";
import { EmptyState, ErrorBox, LoadingState } from "../components/Feedback";
import TrainAdvanced from "../components/TrainAdvanced";
import TrainPresets from "../components/TrainPresets";
import TrainStages from "../components/TrainStages";
import { SelectField } from "../components/fields";
import { api, type Dataset, type PreflightView, type SettingsView, type TrainDefaults } from "../api";
import { readableError } from "../lib/errors";
import { deriveLoraName } from "../lib/naming";
import { loadStored, saveStored } from "../lib/storage";
import { staleReasonText } from "../lib/validation";
import {
  buildTrainRequest,
  cloneStage,
  defaultAdvanced,
  draftStages,
  isTrainOptimizer,
  makeStage,
  normalizePreset,
  validateTrainDrafts,
  type AdvancedDraft,
  type LegacyStage,
  type StageDraft,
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
  advanced?: Partial<AdvancedDraft> & { optimizer?: unknown };
  stages?: LegacyStage[];
  runs?: LegacyStage[];
}

const PRESETS_KEY = "anima-studio:train-presets";
const DRAFT_KEY = "anima-studio:train-draft";

type PresetDialog = { kind: "replace" | "delete"; name: string };

const loadPresets = (): TrainPreset[] => {
  const stored = loadStored<TrainPreset[]>(PRESETS_KEY, []);
  return Array.isArray(stored)
    ? stored.map((preset) =>
        normalizePreset(preset as TrainPreset & { runs?: LegacyStage[] }),
      )
    : [];
};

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
  onStarted: (jobId: string) => void;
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
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [validationErrors, setValidationErrors] = useState<string[]>([]);
  const [starting, setStarting] = useState(false);

  const initialAdvanced = (initial?.advanced ?? {}) as Partial<AdvancedDraft> & {
    optimizer?: unknown;
  };
  const legacyOptimizer = isTrainOptimizer(initialAdvanced.optimizer)
    ? initialAdvanced.optimizer
    : "automagic3";
  const { optimizer: _legacyOptimizer, ...initialAdvancedRest } = initialAdvanced;
  const [advanced, setAdvanced] = useState<AdvancedDraft>(() => ({
    ...defaultAdvanced(),
    ...initialAdvancedRest,
  }));
  const [stages, setStages] = useState<StageDraft[]>(() => {
    const stored = Array.isArray(initial?.stages)
      ? initial.stages
      : Array.isArray(initial?.runs)
        ? initial.runs
        : [];
    return stored.length ? draftStages(stored, legacyOptimizer) : [makeStage()];
  });
  const [defaults, setDefaults] = useState<TrainDefaults | null>(null);
  // Resolved plan preview per stage id (undefined = pending, null = failed).
  const [stagePlans, setStagePlans] = useState<
    Record<number, TrainDefaults | null | undefined>
  >({});

  const [presets, setPresets] = useState<TrainPreset[]>([]);
  const [presetName, setPresetName] = useState("");
  const [selectedPreset, setSelectedPreset] = useState("");
  const [presetDialog, setPresetDialog] = useState<PresetDialog | null>(null);
  const nameId = useId();

  // Presets live on the backend since 0.13. A localStorage stash from
  // earlier versions migrates once (then the key is cleared); if the
  // backend is unreachable the local stash keeps the page working.
  useEffect(() => {
    let stale = false;
    api
      .presets()
      .then((r) => {
        if (stale) return;
        const normalized = r.presets.map((preset) =>
          normalizePreset(preset as TrainPreset & { runs?: LegacyStage[] }),
        );
        if (normalized.length > 0) {
          setPresets(normalized);
          return;
        }
        const local = loadPresets();
        if (local.length === 0) return;
        return api.savePresets(local).then((saved) => {
          if (stale) return;
          saveStored(PRESETS_KEY, []);
          setPresets(saved.presets);
        });
      })
      .catch(() => {
        if (!stale) setPresets(loadPresets());
      });
    return () => {
      stale = true;
    };
  }, []);

  // Readiness gate: missing base models / environment must be visible here
  // (with the setup action), not as a failure that only shows in the job
  // log. The backend enforces the same gate on POST /api/train.
  const [gate, setGate] = useState<PreflightView | null>(null);
  const refreshGate = useCallback(() => {
    api.preflight().then(setGate).catch(() => setGate(null));
  }, []);
  useEffect(() => {
    refreshGate();
  }, [refreshGate]);

  // Settings training defaults (0.11): fill the type/batch-size the saved
  // draft does not carry, and apply the configured default preset on a
  // fresh page. A saved draft always wins over the settings defaults.
  const [trainDefaults, setTrainDefaults] =
    useState<SettingsView["settings"]["training"] | null>(null);
  useEffect(() => {
    api
      .settings()
      .then((s) => setTrainDefaults(s.settings.training))
      .catch(() => {});
  }, []);
  const appliedSettingDefaults = useRef(false);
  useEffect(() => {
    if (!trainDefaults || appliedSettingDefaults.current) return;
    appliedSettingDefaults.current = true;
    if (initial?.type && !pickedFresh) return; // a saved draft wins
    const bs = String(trainDefaults.default_batch_size);
    if (!pickedFresh) setType(trainDefaults.default_type);
    if (!initial?.advanced?.batch_size) {
      setAdvanced((a) => ({ ...a, batch_size: bs }));
      if (!pickedFresh) refreshDefaults(trainDefaults.default_type, dataset, bs);
    }
  }, [trainDefaults]);

  // Persist the working draft so switching tabs or reopening the app does
  // not silently throw away a half-configured plan.
  useEffect(() => {
    saveStored(DRAFT_KEY, {
      dataset,
      type,
      name,
      advanced,
      stages: stages.map(({ id: _id, ...rest }) => rest),
    });
  }, [dataset, type, name, advanced, stages]);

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
          chosen.name === initial?.dataset && !pickedFresh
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

  // Per-stage plan preview: one /api/defaults call per stage with that
  // stage's
  // overrides, debounced so typing doesn't storm the backend.
  useEffect(() => {
    const timer = setTimeout(() => {
      for (const stage of stages) {
        api
          .trainDefaults({
            type,
            dataset: dataset || undefined,
            batch_size: Number(advanced.batch_size) || 4,
            max_steps: stage.max_steps === "" ? null : Number(stage.max_steps),
            learning_rate:
              stage.learning_rate === "" ? null : Number(stage.learning_rate),
          })
          .then((d) => setStagePlans((p) => ({ ...p, [stage.id]: d })))
          .catch(() => setStagePlans((p) => ({ ...p, [stage.id]: null })));
      }
    }, 250);
    return () => clearTimeout(timer);
  }, [stages, type, dataset, advanced.batch_size]);

  // Editing any input invalidates the previous validation messages.
  useEffect(() => {
    setValidationErrors([]);
  }, [stages, advanced, name, dataset, type]);

  const updateStage = (id: number, patch: Partial<StageDraft>) =>
    setStages((ss) => ss.map((s) => (s.id === id ? { ...s, ...patch } : s)));

  const addStage = () =>
    setStages((ss) => {
      const last = ss[ss.length - 1];
      if (!last) return [...ss, makeStage()];
      const { id: _id, ...rest } = last;
      return [...ss, makeStage(rest)];
    });

  const switchType = (t: TrainType) => {
    setType(t);
    refreshDefaults(t, dataset, advanced.batch_size);
  };

  const persistPresets = async (next: TrainPreset[]) => {
    const prev = presets;
    setPresets(next);
    try {
      const saved = await api.savePresets(next);
      setPresets(saved.presets);
    } catch (e) {
      setPresets(prev);
      setError(readableError(e));
    }
  };

  const persistPreset = (nm: string) => {
    const preset: TrainPreset = {
      name: nm,
      type,
      advanced: { ...advanced },
      stages: stages.map((stage) => ({ ...stage })),
    };
    void persistPresets([...presets.filter((p) => p.name !== nm), preset]);
    setSelectedPreset(nm);
    setError(null);
  };

  const savePreset = () => {
    const nm = presetName.trim();
    if (!nm) {
      setError("Give the preset a name first.");
      return;
    }
    if (presets.some((p) => p.name === nm)) {
      setPresetDialog({ kind: "replace", name: nm });
      return;
    }
    persistPreset(nm);
  };

  const applyPreset = (nm: string) => {
    const p = presets.find((x) => x.name === nm);
    if (!p) return;
    setType(p.type);
    setAdvanced({ ...defaultAdvanced(), ...p.advanced });
    setStages(p.stages.map((stage) => cloneStage(stage)));
    refreshDefaults(p.type, dataset, p.advanced.batch_size);
  };

  // Default preset from settings: applied once on a fresh page (no saved
  // draft) when the named preset exists in localStorage.
  const appliedPresetDefault = useRef(false);
  useEffect(() => {
    const wanted = trainDefaults?.default_preset;
    if (!wanted || appliedPresetDefault.current || initial || initialDataset) return;
    appliedPresetDefault.current = true;
    const match = presets.find((p) => p.name === wanted);
    if (match) applyPreset(match.name);
  }, [trainDefaults, presets]);

  const deletePreset = (nm: string) => {
    setPresetDialog({ kind: "delete", name: nm });
  };

  const confirmPresetDialog = () => {
    const pending = presetDialog;
    setPresetDialog(null);
    if (!pending) return;
    if (pending.kind === "replace") {
      persistPreset(pending.name);
      return;
    }
    void persistPresets(presets.filter((x) => x.name !== pending.name));
    if (selectedPreset === pending.name) setSelectedPreset("");
  };

  const start = async () => {
    if (!dataset || starting) return;
    // Client-side gate: bad numerics, duplicate/missing labels, and illegal
    // names fail here with readable messages instead of an opaque API rejection.
    const errors = validateTrainDrafts(stages, advanced, name);
    if (errors.length > 0) {
      setValidationErrors(errors);
      return;
    }
    setStarting(true);
    setError(null);
    // Every stage job carries the full per-stage optimizer/scheduler plan.
    try {
      const r = await api.startTrain(
        buildTrainRequest({ dataset, type, name, advanced, stages }),
      );
      onStarted(r.job_id);
    } catch (e) {
      setError(readableError(e));
      setStarting(false);
    }
  };

  const sel = datasets?.find((d) => d.name === dataset);
  const effectiveName = name.trim() || (dataset ? deriveLoraName(dataset, type) : "");
  const gateBlocked = gate !== null && !gate.train_ready;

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
        first.
      </EmptyState>
    );
  }

  return (
    <div className="mx-auto max-w-2xl">
      <div className="panel space-y-3 p-4">
        <div>
          <SelectField
            label="Dataset"
            value={dataset}
            options={datasets.map((d) => ({
              value: d.name,
              label: `${d.name} (${d.images} images${
                d.validated ? "" : " - NOT validated"
              })`,
            }))}
            onChange={(d0) => {
              const d = datasets.find((x) => x.name === d0);
              const t = d?.training_type;
              const t0 = isTrainType(t) ? t : type;
              setDataset(d0);
              setType(t0);
              refreshDefaults(t0, d0, advanced.batch_size);
            }}
          />
          {sel && !sel.validated && (
            <p className="mt-1 flex flex-wrap items-center gap-2 text-xs text-warn">
              <span>
                {sel.validation_stale
                  ? staleReasonText(sel)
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
          <label className="label block" htmlFor={nameId}>
            LoRA name (default: derived from dataset + type)
          </label>
          <input
            id={nameId}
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
                  out/{effectiveName}.safetensors
                  {stages.length > 1
                    ? `, then _stage2 ... _stage${stages.length}.safetensors`
                    : ""}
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

        <TrainStages
          stages={stages}
          stagePlans={stagePlans}
          onUpdate={updateStage}
          onRemove={(id) => setStages((ss) => ss.filter((x) => x.id !== id))}
          onAdd={addStage}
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
              <button className="btn btn-sm" onClick={refreshGate}>
                Re-check
              </button>
            </div>
          </div>
        )}

        <button
          className="btn btn-primary w-full"
          onClick={() => void start()}
          disabled={starting || !dataset || !sel?.validated || gateBlocked}
        >
          {starting
            ? "Starting…"
            : stages.length > 1
              ? `Start training (${stages.length} stages)`
              : "Start training"}
        </button>
      </div>
      {presetDialog && (
        <ConfirmDialog
          title={
            presetDialog.kind === "replace"
              ? `Replace preset "${presetDialog.name}"?`
              : `Delete preset "${presetDialog.name}"?`
          }
          confirmLabel={
            presetDialog.kind === "replace" ? "Replace preset" : "Delete preset"
          }
          danger={presetDialog.kind === "delete"}
          onConfirm={confirmPresetDialog}
          onCancel={() => setPresetDialog(null)}
        >
          <p>
            {presetDialog.kind === "replace"
              ? `The existing preset "${presetDialog.name}" will be overwritten with the current settings.`
              : `The preset "${presetDialog.name}" is removed from the preset list.`}
          </p>
        </ConfirmDialog>
      )}
    </div>
  );
}
