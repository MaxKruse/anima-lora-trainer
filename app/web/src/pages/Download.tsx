import { useEffect, useId, useRef, useState } from "react";
import { NumField } from "../components/fields";
import {
  api,
  type Capabilities,
  type Dataset,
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

const DEFAULT_OPTS = { max_files: "1000" };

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
  onStarted: () => void;
  onOpenSettings: () => void;
}) {
  const [initial] = useState(loadDraft);
  const [dataset, setDataset] = useState(initial.dataset ?? "");
  const [query, setQuery] = useState(initial.query ?? "");
  const [opts, setOpts] = useState({ ...DEFAULT_OPTS, ...(initial.opts ?? {}) });
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const datasetId = useId();
  const datasetListId = useId();
  const queryId = useId();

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
    api
      .datasets()
      .then((list) => {
        if (alive) setDatasets(list);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);

  // Settings defaults (0.11): fill the max-files field the saved draft does
  // not override, and guide the query input by the default query mode.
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
    const maxFiles = opts.max_files === "" ? undefined : Number(opts.max_files);
    const body: DownloadRequest = {
      dataset: trimmedName,
      query: query.trim(),
      max_files: maxFiles,
    };
    try {
      await api.startDownload(body);
      onStarted();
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
            Dataset
          </label>
          <input
            id={datasetId}
            className="input mt-1 w-full"
            value={dataset}
            list={datasetListId}
            placeholder="pick an existing dataset or type a new name"
            maxLength={64}
            aria-invalid={nameError ? true : undefined}
            onChange={(e) => setDataset(e.target.value)}
          />
          <datalist id={datasetListId}>
            {datasets.map((d) => (
              <option key={d.name} value={d.name} />
            ))}
          </datalist>
          <p className={`mt-1 text-xs ${nameError ? "text-danger" : "text-muted"}`}>
            {nameError ??
              `Files go to datasets/${trimmedName || "…"}/downloads/ - pick an existing dataset to add more files.`}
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
        </div>

        <NumField
          label="max files"
          value={opts.max_files}
          onChange={(v) => setOpts((o) => ({ ...o, max_files: v }))}
        />

        <div className="rounded-md border border-border bg-panel2 p-3 text-xs text-muted">
          <p className="font-semibold text-fg">Search syntax (rule34.xxx tags)</p>
          <ul className="mt-1 list-disc space-y-1 pl-4">
            {RULE34_SEARCH_SYNTAX.map((item) => (
              <li key={item.example}>
                <code className="font-mono text-fg">{item.example}</code> -{" "}
                {item.text}
              </li>
            ))}
          </ul>
          <p className="mt-1">
            Use tag names as rule34.xxx shows them (usually underscores, e.g.
            blonde_hair). Meta tags combine with normal tags, e.g.{" "}
            <code className="font-mono text-fg">
              1girl+blonde_hair+score:&gt;500+sort:score
            </code>
            .
          </p>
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
          {starting ? "Starting…" : "Start download"}
        </button>
        <p className="text-xs text-muted">
          When the download finishes, the prep pipeline runs automatically
          (extract - cluster - materialize - dedupe) and the unique frames land
          in img/.
          {desktop &&
            " Closing the window keeps the job running in the tray; quit it only via the tray menu."}
        </p>
      </div>
    </div>
  );
}
