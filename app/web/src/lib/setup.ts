import type { CheckStatus, ModelFile, QueryMode } from "../api";

/** Shared chip class per check status (the single source of check tone). */
export function checkTone(status: CheckStatus): string {
  if (status === "ok") return "chip-ok";
  if (status === "warning") return "chip-warn";
  return "chip-danger";
}

/** Human byte size, mirroring the backend's copy (human_bytes). */
export function formatBytes(value: number): string {
  const gb = 1024 ** 3;
  const mb = 1024 ** 2;
  if (value >= gb) return `${(value / gb).toFixed(1)} GB`;
  if (value >= mb) return `${(value / mb).toFixed(1)} MB`;
  return `${Math.max(Math.round(value / 1024), 1)} KB`;
}

/**
 * First start of the app: the backend does not own a config file yet AND
 * the base models are missing. Saving any setting (or placing the models)
 * ends the first-run state, so the panel never nags a returning user.
 */
export function isFirstRun(
  settings: { config_exists: boolean } | null,
  preflight: { checks: { id: string; status: string }[] } | null,
): boolean {
  if (!settings || !preflight) return false;
  if (settings.config_exists) return false;
  const models = preflight.checks.find((c) => c.id === "models");
  return models?.status === "blocking";
}

/** Registry keys that are not fully in place. */
export function missingModelKeys(files: ModelFile[]): string[] {
  return files.filter((f) => f.state !== "present").map((f) => f.key);
}

/** Query input guidance per settings default_query_mode. */
export function queryHint(mode: QueryMode): string {
  switch (mode) {
    case "user":
      return "username";
    case "query":
      return "comma-separated queries";
    case "file":
      return "path to a text file with one query per line";
    default:
      return "username, or comma-separated queries";
  }
}

export interface SetupInstructions {
  title: string;
  lines: string[];
}

/**
 * Copy for the checks the app cannot fix by itself. Shown as selectable
 * text (the webview has no external-link permission), never as a link.
 */
export function setupInstructions(action: string | null): SetupInstructions | null {
  if (action === "install-uv") {
    return {
      title: "Install uv",
      lines: [
        "winget install --id astral-sh.uv -e",
        "or in PowerShell: irm https://astral.sh/uv/install.ps1 | iex",
        "https://docs.astral.sh/uv/getting-started/installation/",
      ],
    };
  }
  if (action === "install-webview2") {
    return {
      title: "Install the WebView2 runtime",
      lines: [
        "https://developer.microsoft.com/en-us/microsoft-edge/webview2/",
        "Installing Microsoft Edge also installs WebView2.",
      ],
    };
  }
  if (action === "rule34-credentials") {
    return {
      title: "Get your rule34.xxx API key",
      lines: [
        "1. Sign in at https://rule34.xxx and open Account > Options > API Access Credentials:",
        "   https://rule34.xxx/index.php?page=account&s=options",
        "2. Under API Access Credentials, check Generate New Key and click Save.",
        "3. Copy api_key and user_id into Settings > Download defaults and save.",
        "rule34.xxx allows one API key per account and 60 requests per 60 seconds.",
        "Keep the key private; the default download rate of 60/min leaves headroom under the limit.",
      ],
    };
  }
  return null;
}
