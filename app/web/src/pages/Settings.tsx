import { useCallback, useEffect, useState } from "react";
import {
  api,
  type AboutView,
  type ModelsHubView,
  type ModelsView,
  type PreflightView,
  type QueryMode,
  type SettingsEffective,
  type SettingsView,
  type TrainTypeSetting,
} from "../api";
import { ErrorBox, LoadingState } from "../components/Feedback";
import SetupChecklist from "../components/SetupChecklist";
import UpdateNotice from "../components/UpdateNotice";
import { NumField, SelectField, TextField } from "../components/fields";
import { readableError } from "../lib/errors";
import {
  RULE34_ACCOUNT_OPTIONS_URL,
  RULE34_KEY_STEPS,
} from "../lib/rule34";
import { checkTone, formatBytes, missingModelKeys } from "../lib/setup";

const QUERY_MODES: QueryMode[] = ["auto", "user", "query", "file"];
const TRAIN_TYPES: TrainTypeSetting[] = ["character", "style", "concept"];

interface FormState {
  dataset_dir: string;
  models_dir: string;
  rate_limit: string;
  max_files: string;
  query_mode: QueryMode;
  rule34_api_key: string;
  rule34_user_id: string;
  default_type: TrainTypeSetting;
  default_batch_size: string;
  default_steps_character: string;
  default_steps_style: string;
  default_steps_concept: string;
}

const formFrom = (s: SettingsView): FormState => ({
  dataset_dir: s.settings.dataset_dir ?? "",
  models_dir: s.settings.models_dir ?? "",
  rate_limit: String(s.settings.download.rate_limit),
  max_files: String(s.settings.download.max_files),
  query_mode: s.settings.download.default_query_mode,
  rule34_api_key: s.settings.download.rule34_api_key ?? "",
  rule34_user_id: s.settings.download.rule34_user_id ?? "",
  default_type: s.settings.training.default_type,
  default_batch_size: String(s.settings.training.default_batch_size),
  default_steps_character: String(s.settings.training.default_steps_character),
  default_steps_style: String(s.settings.training.default_steps_style),
  default_steps_concept: String(s.settings.training.default_steps_concept),
});

/** PUT only the top-level keys the user actually changed. */
function changedKeys(
  form: FormState,
  loaded: SettingsView,
): Partial<SettingsEffective> {
  const base = formFrom(loaded);
  const patch: Partial<SettingsEffective> = {};
  if (form.dataset_dir !== base.dataset_dir) {
    patch.dataset_dir = form.dataset_dir.trim() || null;
  }
  if (form.models_dir !== base.models_dir) {
    patch.models_dir = form.models_dir.trim() || null;
  }
  if (
    form.rate_limit !== base.rate_limit ||
    form.max_files !== base.max_files ||
    form.query_mode !== base.query_mode ||
    form.rule34_api_key !== base.rule34_api_key ||
    form.rule34_user_id !== base.rule34_user_id
  ) {
    patch.download = {
      rate_limit: Number(form.rate_limit),
      max_files: Number(form.max_files),
      default_query_mode: form.query_mode,
      rule34_api_key: form.rule34_api_key.trim() || null,
      rule34_user_id: form.rule34_user_id.trim() || null,
    };
  }
  if (
    form.default_type !== base.default_type ||
    form.default_batch_size !== base.default_batch_size ||
    form.default_steps_character !== base.default_steps_character ||
    form.default_steps_style !== base.default_steps_style ||
    form.default_steps_concept !== base.default_steps_concept
  ) {
    patch.training = {
      default_type: form.default_type,
      default_batch_size: Number(form.default_batch_size),
      default_steps_character: Number(form.default_steps_character),
      default_steps_style: Number(form.default_steps_style),
      default_steps_concept: Number(form.default_steps_concept),
      // The form does not edit the preset name; keep the stored value so
      // the nested merge rewrites nothing it does not own.
      default_preset: loaded.settings.training.default_preset,
    };
  }
  return patch;
}

export default function Settings({
  onStarted,
}: {
  onStarted: (jobId: string) => void;
}) {
  const [settings, setSettings] = useState<SettingsView | null>(null);
  const [form, setForm] = useState<FormState | null>(null);
  const [preflight, setPreflight] = useState<PreflightView | null>(null);
  const [models, setModels] = useState<ModelsView | null>(null);
  const [hub, setHub] = useState<ModelsHubView | null>(null);
  const [about, setAbout] = useState<AboutView | null>(null);
  // Diagnostics export (0.13): the bundle path stays selectable text -
  // the webview has no external-link permission.
  const [diag, setDiag] = useState<{ path: string; bytes: number } | null>(null);
  const [diagBusy, setDiagBusy] = useState(false);
  const [diagError, setDiagError] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const [restartRequired, setRestartRequired] = useState<string[]>([]);
  const [saving, setSaving] = useState(false);
  const [downloading, setDownloading] = useState(false);

  const refresh = useCallback(() => {
    setLoadError(null);
    api
      .settings()
      .then((s) => {
        setLoadError(null);
        setError(null);
        setSettings(s);
        setForm(formFrom(s));
      })
      .catch((e) => {
        const message = readableError(e);
        setLoadError(message);
        setError(message);
      });
    api.preflight().then(setPreflight).catch(() => setPreflight(null));
    api.models().then(setModels).catch(() => setModels(null));
    // Hub metadata may be slow or offline; never block the page on it.
    api.modelsHub().then(setHub).catch(() => setHub(null));
    api.about().then(setAbout).catch(() => setAbout(null));
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const exportDiagnostics = async () => {
    if (diagBusy) return;
    setDiagBusy(true);
    setDiagError(null);
    try {
      setDiag(await api.exportDiagnostics());
    } catch (e) {
      setDiagError(readableError(e));
    } finally {
      setDiagBusy(false);
    }
  };

  const save = async () => {
    if (!settings || !form) return;
    const patch = changedKeys(form, settings);
    if (Object.keys(patch).length === 0) {
      setSaved("Nothing to save.");
      return;
    }
    setSaving(true);
    setError(null);
    setSaved(null);
    try {
      const result = await api.saveSettings(patch);
      setSettings(result);
      setForm(formFrom(result));
      setRestartRequired(result.restart_required);
      setSaved("Settings saved.");
      refresh();
    } catch (e) {
      setError(readableError(e));
    } finally {
      setSaving(false);
    }
  };

  const startModelDownload = async (keys: string[] | null) => {
    setDownloading(true);
    setError(null);
    try {
      const r = await api.startModelDownload(keys);
      onStarted(r.job_id);
    } catch (e) {
      setError(readableError(e));
    } finally {
      setDownloading(false);
    }
  };

  const openAccountOptions = async () => {
    try {
      await api.openUrl(RULE34_ACCOUNT_OPTIONS_URL);
    } catch (e) {
      setError(readableError(e));
    }
  };

  if (!settings || !form) {
    if (loadError) return <ErrorBox message={loadError} onRetry={refresh} />;
    return <LoadingState />;
  }

  const missing = models ? missingModelKeys(models.files) : [];
  const hubFor = (key: string) => hub?.files.find((f) => f.key === key);

  return (
    <div className="mx-auto max-w-2xl space-y-4">
      {settings.config_error && (
        <p className="text-xs text-warn" role="alert">
          {settings.config_error} Saving any setting repairs the file.
        </p>
      )}

      <section className="panel space-y-3 p-4">
        <h2 className="text-sm font-semibold">Setup</h2>
        <SetupChecklist
          preflight={preflight}
          onDownloadModels={() => void startModelDownload(null)}
          onRefresh={refresh}
        />
      </section>

      <section className="panel space-y-3 p-4">
        <h2 className="text-sm font-semibold">Folders</h2>
        <TextField
          label="Dataset folder"
          value={form.dataset_dir}
          placeholder={settings.resolved.dataset_dir}
          onChange={(v) => setForm((f) => f && { ...f, dataset_dir: v })}
        />
        <p className="text-xs text-muted">
          Empty uses <code className="font-mono">{settings.resolved.dataset_dir}</code>.
          Changing this requires an app restart.
        </p>
        <TextField
          label="Models folder"
          value={form.models_dir}
          placeholder={settings.resolved.models_dir}
          onChange={(v) => setForm((f) => f && { ...f, models_dir: v })}
        />
        <p className="text-xs text-muted">
          Empty uses <code className="font-mono">{settings.resolved.models_dir}</code>.
          Applies to new downloads and training runs without a restart.
        </p>
      </section>

      <section className="panel space-y-3 p-4">
        <div className="flex items-center gap-3">
          <h2 className="text-sm font-semibold">Base models</h2>
          <span className="text-xs text-muted">
            {models ? models.files.filter((f) => f.state === "present").length : "…"}/3 in place
          </span>
          <button
            className="btn btn-sm ml-auto"
            onClick={refresh}
            aria-label="Re-check base models"
          >
            Re-check
          </button>
        </div>
        <p className="text-xs text-muted">
          Expected in <code className="font-mono">{settings.resolved.models_dir}</code>.
          {hub && !hub.reachable && (
            <span className="text-warn"> Hub metadata offline - sizes unverified.</span>
          )}
        </p>
        <ul className="space-y-2">
          {models?.files.map((file) => {
            const expected = hubFor(file.key);
            return (
              <li key={file.key} className="flex items-start gap-2 text-sm">
                <span className={"chip mt-0.5 shrink-0 " + checkTone(file.state === "present" ? "ok" : "blocking")}>
                  {file.state}
                </span>
                <div className="min-w-0">
                  <div className="text-fg">
                    {file.label}
                    <span className="text-muted">
                      {" "}
                      - {formatBytes(file.size_bytes)}
                      {expected?.size != null && expected.size !== file.size_bytes
                        ? ` (expected ${formatBytes(expected.size)})`
                        : ""}
                    </span>
                  </div>
                  <div className="truncate font-mono text-xs text-muted" title={file.path}>
                    {file.path}
                  </div>
                </div>
              </li>
            );
          })}
        </ul>
        {models?.downloading || downloading ? (
          <p className="text-xs text-accent" role="status">
            Download running - watch it on the Jobs page.
          </p>
        ) : (
          missing.length > 0 && (
            <button
              className="btn btn-primary"
              onClick={() => void startModelDownload(missing)}
            >
              Download missing ({missing.length})
            </button>
          )
        )}
        <p className="text-xs text-muted">
          Placing the files by hand works too - use Re-check afterwards.
        </p>
      </section>

      <section className="panel space-y-3 p-4">
        <h2 className="text-sm font-semibold">Download defaults</h2>
        <div className="grid grid-cols-2 gap-3">
          <NumField
            label="rate (files/min)"
            value={form.rate_limit}
            onChange={(v) => setForm((f) => f && { ...f, rate_limit: v })}
          />
          <NumField
            label="max files"
            value={form.max_files}
            onChange={(v) => setForm((f) => f && { ...f, max_files: v })}
          />
          <TextField
            label="rule34 API key"
            type="password"
            value={form.rule34_api_key}
            onChange={(v) => setForm((f) => f && { ...f, rule34_api_key: v })}
          />
          <TextField
            label="rule34 user ID"
            value={form.rule34_user_id}
            onChange={(v) => setForm((f) => f && { ...f, rule34_user_id: v })}
          />
        </div>
        <div className="space-y-1 rounded-md border border-border bg-panel2 p-3 text-xs text-muted">
          <p className="font-semibold text-fg">Rule34 API credentials</p>
          <p>
            Dataset downloads need your own rule34.xxx API key and user ID.
            The app does not ship a shared key; keep both private.
          </p>
          <ol className="list-decimal space-y-1 pl-4">
            {RULE34_KEY_STEPS.map((step) => (
              <li key={step}>{step}</li>
            ))}
          </ol>
          <p>
            Account options:{" "}
            <span className="select-all font-mono">
              {RULE34_ACCOUNT_OPTIONS_URL}
            </span>
          </p>
          <button
            className="btn btn-sm"
            onClick={() => void openAccountOptions()}
          >
            Open rule34 account options
          </button>
          <p>
            The key is stored in config.json on this PC and redacted from
            diagnostics exports.
          </p>
          <p>
            rule34.xxx allows one API key per account and 60 requests per 60
            seconds. Keep the download rate at or below 60; the default rate
            of 60/min leaves headroom under the limit.
          </p>
        </div>
        <div>
          <SelectField
            label="default query mode"
            value={form.query_mode}
            options={QUERY_MODES.map((mode) => ({ value: mode, label: mode }))}
            onChange={(mode) => setForm((f) => f && { ...f, query_mode: mode })}
          />
          <p className="mt-1 text-xs text-muted">
            Guides the query input on the Download page (the downloader still
            auto-detects usernames, queries and file lists).
          </p>
        </div>
      </section>

      <section className="panel space-y-3 p-4">
        <h2 className="text-sm font-semibold">Training defaults</h2>
        <div className="grid grid-cols-2 gap-3">
          <div>
            <SelectField
              label="default type"
              value={form.default_type}
              options={TRAIN_TYPES.map((t) => ({ value: t, label: t }))}
              onChange={(t) => setForm((f) => f && { ...f, default_type: t })}
            />
          </div>
          <NumField
            label="default batch size"
            value={form.default_batch_size}
            onChange={(v) => setForm((f) => f && { ...f, default_batch_size: v })}
          />
        </div>
        <div className="grid grid-cols-3 gap-3">
          <NumField
            label="character steps (bs 4)"
            value={form.default_steps_character}
            onChange={(v) =>
              setForm((f) => f && { ...f, default_steps_character: v })
            }
          />
          <NumField
            label="style steps (bs 4)"
            value={form.default_steps_style}
            onChange={(v) =>
              setForm((f) => f && { ...f, default_steps_style: v })
            }
          />
          <NumField
            label="concept steps (bs 4)"
            value={form.default_steps_concept}
            onChange={(v) =>
              setForm((f) => f && { ...f, default_steps_concept: v })
            }
          />
        </div>
        <p className="text-xs text-muted">
          Default step budgets at batch size 4; other batch sizes scale
          automatically. Stages that set their own steps still win.
        </p>
      </section>

      <div className="flex items-center gap-3">
        <button
          className="btn btn-primary"
          onClick={() => void save()}
          disabled={saving}
        >
          {saving ? "Saving…" : "Save settings"}
        </button>
        {saved && <span className="text-xs text-ok" role="status">{saved}</span>}
        {error && (
          <span className="text-xs text-danger" role="alert">
            {error}
          </span>
        )}
      </div>
      {restartRequired.length > 0 && (
        <p className="text-xs text-warn" role="status">
          Restart the app to apply: {restartRequired.join(", ")}.
        </p>
      )}

      <section className="panel space-y-2 p-4">
        <h2 className="text-sm font-semibold">About</h2>
        {about ? (
          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-xs">
            <dt className="text-muted">App version</dt>
            <dd className="font-mono">{about.app_version}</dd>
            <dt className="text-muted">Engine commit</dt>
            <dd className="font-mono">{about.engine_commit ?? "unknown (bundled build)"}</dd>
            <dt className="text-muted">Python</dt>
            <dd className="font-mono">{about.python}</dd>
            <dt className="text-muted">torch / CUDA</dt>
            <dd className="font-mono">
              {about.torch
                ? `${about.torch.version} / CUDA ${about.torch.cuda ?? "n/a"}${about.torch.available && about.torch.device ? ` - ${about.torch.device}` : ""}`
                : "not installed in this environment"}
            </dd>
            <dt className="text-muted">uv.lock</dt>
            <dd className="truncate font-mono" title={about.uv_lock ?? undefined}>
              {about.uv_lock ? about.uv_lock.slice(0, 16) + "…" : "unavailable"}
            </dd>
            <dt className="text-muted">Licenses</dt>
            <dd>
              {`${about.licenses.app} (Anima Studio) · ${about.licenses.engine} (sd-scripts) · ${about.licenses.sidecars} (sidecars)`}
            </dd>
            <dt className="text-muted">License folder</dt>
            <dd
              className="select-all truncate font-mono"
              title={about.licenses.dir}
            >
              {about.licenses.dir}
            </dd>
          </dl>
        ) : (
          <LoadingState />
        )}
        <UpdateNotice />
        <div className="flex flex-wrap items-center gap-2 border-t border-border pt-2">
          <button
            className="btn btn-sm"
            onClick={() => void exportDiagnostics()}
            disabled={diagBusy}
          >
            {diagBusy ? "Exporting…" : "Export diagnostics"}
          </button>
          {diag && (
            <span className="text-xs text-muted">
              Bundle written to{" "}
              <span className="select-all font-mono">{diag.path}</span> - send
              this file with the support request.
            </span>
          )}
          {diagError && (
            <span className="text-xs text-danger" role="alert">
              {diagError}
            </span>
          )}
        </div>
      </section>
    </div>
  );
}
