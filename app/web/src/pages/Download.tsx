import { useState } from "react";
import { Check, NumField } from "../components/fields";
import { api, type DownloadRequest } from "../api";
import { readableError } from "../lib/errors";

export default function Download({ onStarted }: { onStarted: (jobId: string) => void }) {
  const [dataset, setDataset] = useState("");
  const [query, setQuery] = useState("");
  const [opts, setOpts] = useState({
    per_minute: "2400",
    parallel: "8",
    max_pages: "300",
    max_files: "1000",
    blocked_tags: "vore,gore,scat",
    caption_file: false,
    dryrun: false,
  });
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  const start = async () => {
    if (!dataset.trim() || !query.trim() || starting) return;
    setStarting(true);
    setError(null);
    const num = (v: string) => (v === "" ? undefined : Number(v));
    const body: DownloadRequest = {
      dataset: dataset.trim(),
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
      <div className="panel space-y-3 p-4">
        <div>
          <div className="label">Dataset folder name</div>
          <input
            className="input mt-1 w-full"
            value={dataset}
            placeholder="e.g. trevobutevil"
            onChange={(e) => setDataset(e.target.value)}
          />
          <p className="mt-1 text-xs text-muted">
            Files land in datasets/{dataset.trim() || "…"}/downloads/
          </p>
        </div>

        <div>
          <div className="label">Query</div>
          <input
            className="input mt-1 w-full"
            value={query}
            placeholder="username, or comma-separated queries"
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>

        <div className="grid grid-cols-2 gap-3 border-t border-border pt-3">
          <NumField label="rate (files/min)" value={opts.per_minute} onChange={(v) => setOpts((o) => ({ ...o, per_minute: v }))} />
          <NumField label="parallel downloads" value={opts.parallel} onChange={(v) => setOpts((o) => ({ ...o, parallel: v }))} />
          <NumField label="max pages" value={opts.max_pages} onChange={(v) => setOpts((o) => ({ ...o, max_pages: v }))} />
          <NumField label="max files" value={opts.max_files} onChange={(v) => setOpts((o) => ({ ...o, max_files: v }))} />
          <div className="col-span-2">
            <div className="label">blocked tags (comma-separated)</div>
            <input
              className="input mt-1 w-full"
              value={opts.blocked_tags}
              onChange={(e) => setOpts((o) => ({ ...o, blocked_tags: e.target.value }))}
            />
          </div>
          <Check label="write caption .txt files" checked={opts.caption_file} onChange={(v) => setOpts((o) => ({ ...o, caption_file: v }))} />
          <Check label="dry run (plan only)" checked={opts.dryrun} onChange={(v) => setOpts((o) => ({ ...o, dryrun: v }))} />
        </div>

        {error && <p className="text-xs text-danger">{error}</p>}

        <button
          className="btn btn-primary w-full"
          onClick={start}
          disabled={starting || !dataset.trim() || !query.trim()}
        >
          {starting ? "Starting…" : opts.dryrun ? "Plan download (dry run)" : "Start download"}
        </button>
        <p className="text-xs text-muted">
          When the download finishes, the prep pipeline runs automatically (extract - cluster -
          materialize - dedupe) and the result folder opens. Closing the window keeps the
          job running in the tray; quit it only via the tray menu.
        </p>
      </div>
    </div>
  );
}
