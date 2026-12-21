import { useEffect, useId, useRef, useState } from "react";
import { Check, NumField } from "../components/fields";
import {
  api,
  type Capabilities,
  type DownloadRequest,
  type SettingsEffective,
} from "../api";
import {
  downloadUnavailableNotice,
  sidecarAvailable,
} from "../lib/capabilities";
import { readableError } from "../lib/errors";
import { isValidDatasetName } from "../lib/naming";
import {
  RULE34_ACCOUNT_OPTIONS_URL,
  RULE34_SEARCH_SYNTAX,
  hasRule34Credentials,
} from "../lib/rule34";
import { queryHint } from "../lib/setup";
import { loadStored, saveStored } from "../lib/storage";

const DRAFT_KEY = "anima-studio:download-draft";

const DEFAULT_OPTS = {
  per_minute: "60",
  parallel: "8",
  max_pages: "300",
  max_files: "1000",
  blocked_tags: "vore,gore,scat",
  caption_file: false,
  dryrun: false,
};

interface DownloadDraft {
  dataset?: string;
  query?: string;
  opts?: Partial<typeof DEFAULT_OPTS>;
}

const loadDraft = (): DownloadDraft => {
  const stored = loadStored<DownloadDraft | null>(DRAFT_KEY, null);
  return stored && typeof stored === "object" ? stored : {};
};

export default function Download({
  onStarted,
  onOpenSettings,
}: {
  onStarted: (jobId: string) => void;
  onOpenSettings: () => void;
}) {
  const [initial] = useState(loadDraft);
  const [dataset, setDataset] = useState(initial.dataset ?? "");
  const [query, setQuery] = useState(initial.query ?? "");
  const [opts, setOpts] = useState({ ...DEFAULT_OPTS, ...(initial.opts ?? {}) });
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const datasetId = useId();
  const queryId = useId();
  const blockedTagsId = useId();

  useEffect(() => {
    saveStored(DRAFT_KEY, { dataset, query, opts });
  }, [dataset, query, opts]);

  // Optional sidecars (0.14): fetch once. A failed request leaves the page
  // usable (capabilities stays null, so nothing is falsely disabled).
  useEffect(() => {
    let alive = true;
    api
      .capabilities()
      .then((c) => {
        if (alive) setCapabilities(c);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);

  // Settings defaults (0.11): fill the rate/max-files fields the saved
  // draft does not override, and guide the query input by the configured
  // default query mode. Applied once, when the settings arrive.
  const [settingsDownload, setSettingsDownload] =
    useState<SettingsEffective["download"] | null>(null);
  const appliedDefaults = useRef(false);
  useEffect(() => {
    api
      .settings()
      .then((s) => setSettingsDownload(s.settings.download))
      .catch(() => {});
  }, []);
  useEffect(() => {
    if (!settingsDownload || appliedDefaults.current) return;
    appliedDefaults.current = true;
    setOpts((o) => ({
      ...o,
      per_minute: initial.opts?.per_minute ?? String(settingsDownload.rate_limit),
      max_files: initial.opts?.max_files ?? String(settingsDownload.max_files),
    }));
  }, [settingsDownload, initial]);

  const trimmedName = dataset.trim();
  const nameError =
    trimmedName && !isValidDatasetName(trimmedName)
      ? "Dataset name: letters, digits, _ - and space only, up to 64 characters."
      : null;
  const desktop =
    typeof window !== "undefined" &&
    ("__TAURI_INTERNALS__" in window || "__TAURI__" in window);
  const downloadAvailable = sidecarAvailable(capabilities, "download");
  const unavailableNotice = downloadUnavailableNotice(capabilities);
  const credentialsMissing =
    settingsDownload !== null && !hasRule34Credentials(settingsDownload);

  const openAccountOptions = async () => {
    try {
      await api.openUrl(RULE34_ACCOUNT_OPTIONS_URL);
    } catch (e) {
      setError(readableError(e));
    }
  };

  const start = async () => {
    if (
      !trimmedName ||
      !query.trim() ||
      starting ||
      nameError ||
      !downloadAvailable ||
      credentialsMissing
    )
      return;
    setStarting(true);
    setError(null);
    const num = (v: string) => (v === "" ? undefined : Number(v));
    const body: DownloadRequest = {
      dataset: trimmedName,
      query: query.trim(),
      per_minute: num(opts.per_minute),
      parallel: num(opts.parallel),
      max_pages: num(opts.max_pages),
      max_files: num(opts.max_files),
      blocked_tags: opts.blocked_tags
        .split(",")
        .map((t) => t.trim())
        .filter(Boolean),
      caption_file: opts.caption_file,
      dryrun: opts.dryrun,
    };
    try {
      const r = await api.startDownload(body);
      onStarted(r.job_id);
    } catch (e) {
      setError(readableError(e));
      setStarting(false);
    }
  };

  return (
    <div className="mx-auto max-w-2xl">
      {unavailableNotice && (
        <div className="notice-warn mb-3" role="status">
          {unavailableNotice}
        </div>
      )}
      {credentialsMissing && (
        <div className="notice-warn mb-3 space-y-2" role="status">
          <p>
            Dataset downloads need your own rule34.xxx API key and user ID.
            The app does not ship a shared key.
          </p>
          <p>
            Sign in at rule34.xxx, open Account &gt; Options &gt; API Access
            Credentials, check Generate New Key and click Save, then copy the
            api_key and user_id into Settings &gt; Download defaults.
          </p>
          <p>
            Account options:{" "}
            <span className="select-all font-mono">
              {RULE34_ACCOUNT_OPTIONS_URL}
            </span>
          </p>
          <div className="flex flex-wrap gap-2">
            <button className="btn btn-sm" onClick={onOpenSettings}>
              Open Settings
            </button>
            <button
              className="btn btn-sm"
              onClick={() => void openAccountOptions()}
            >
              Open rule34 account options
            </button>
          </div>
        </div>
      )}
      <div className="panel space-y-3 p-4">
        <div>
          <label className="label block" htmlFor={datasetId}>
            Dataset folder name
          </label>
          <input
            id={datasetId}
            className="input mt-1 w-full"
            value={dataset}
            placeholder="e.g. trevobutevil"
            maxLength={64}
            aria-invalid={nameError ? true : undefined}
            onChange={(e) => setDataset(e.target.value)}
          />
          <p className={`mt-1 text-xs ${nameError ? "text-danger" : "text-muted"}`}>
            {nameError ??
              `Files land in datasets/${trimmedName || "…"}/downloads/`}
          </p>
        </div>

        <div>
          <label className="label block" htmlFor={queryId}>
            Query
          </label>
          <input
            id={queryId}
            className="input mt-1 w-full"
            value={query}
            placeholder={queryHint(settingsDownload?.default_query_mode ?? "auto")}
            onChange={(e) => setQuery(e.target.value)}
          />
          <div className="mt-2 rounded-md border border-border bg-panel2 p-3 text-xs text-muted">
            <p className="font-semibold text-fg">
              Search syntax (rule34.xxx tags)
            </p>
            <ul className="mt-1 list-disc space-y-1 pl-4">
              {RULE34_SEARCH_SYNTAX.map((item) => (
                <li key={item.example}>
                  <code className="font-mono text-fg">{item.example}</code> -{" "}
                  {item.text}
                </li>
              ))}
            </ul>
            <p className="mt-1">
              Use tag names exactly as rule34.xxx shows them (usually
              underscores, e.g. blonde_hair).
            </p>
            <p className="mt-1">
              API limits: rule34.xxx allows one API key per account and 60
              requests per 60 seconds. Keep the rate at or below 60; the
              default rate of 60/min leaves headroom under the limit.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3 border-t border-border pt-3">
          <NumField
            label="rate (files/min)"
            value={opts.per_minute}
            onChange={(v) => setOpts((o) => ({ ...o, per_minute: v }))}
          />
          <NumField
            label="parallel downloads"
            value={opts.parallel}
            onChange={(v) => setOpts((o) => ({ ...o, parallel: v }))}
          />
          <NumField
            label="max pages"
            value={opts.max_pages}
            onChange={(v) => setOpts((o) => ({ ...o, max_pages: v }))}
          />
          <NumField
            label="max files"
            value={opts.max_files}
            onChange={(v) => setOpts((o) => ({ ...o, max_files: v }))}
          />
          <div className="col-span-2">
            <label className="label block" htmlFor={blockedTagsId}>
              blocked tags (comma-separated)
            </label>
            <input
              id={blockedTagsId}
              className="input mt-1 w-full"
              value={opts.blocked_tags}
              onChange={(e) => setOpts((o) => ({ ...o, blocked_tags: e.target.value }))}
            />
          </div>
          <Check
            label="write caption .txt files"
            checked={opts.caption_file}
            onChange={(v) => setOpts((o) => ({ ...o, caption_file: v }))}
          />
          <Check
            label="dry run (plan only)"
            checked={opts.dryrun}
            onChange={(v) => setOpts((o) => ({ ...o, dryrun: v }))}
          />
        </div>

        {error && (
          <p className="text-xs text-danger" role="alert">
            {error}
          </p>
        )}

        <button
          className="btn btn-primary w-full"
          onClick={() => void start()}
          disabled={
            starting ||
            !downloadAvailable ||
            credentialsMissing ||
            !trimmedName ||
            !query.trim() ||
            nameError !== null
          }
        >
          {starting ? "Starting…" : opts.dryrun ? "Plan download (dry run)" : "Start download"}
        </button>
        <p className="text-xs text-muted">
          When the download finishes, the prep pipeline runs automatically (extract -
          cluster - materialize - dedupe). That dedupe stage is applied and moves
          duplicate images from img/ to .trash/ (restorable); the result folder then
          opens.
          {desktop &&
            " Closing the window keeps the job running in the tray; quit it only via the tray menu."}
        </p>
      </div>
    </div>
  );
}
