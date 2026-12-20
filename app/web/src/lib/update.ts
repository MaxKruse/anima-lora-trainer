/** Manual update notice (0.14): latest GitHub release vs this app version. */
export interface UpdateCheckView {
  current_version: string;
  latest_version: string | null;
  update_available: boolean;
  url: string;
  published_at: string | null;
  notes: string | null;
  checked_at: number;
  error: string | null;
}

/** The backend reports the desktop shell's injected version, or "dev". */
export function isDevBuild(view: UpdateCheckView): boolean {
  return view.current_version === "dev";
}

/** One-line update status for the About panel (errors are shown muted). */
export function updateSummary(view: UpdateCheckView): string {
  if (isDevBuild(view)) {
    if (view.latest_version) {
      return `Development build - latest release is ${view.latest_version}.`;
    }
    return view.error
      ? `Development build - update check failed: ${view.error}`
      : "Development build - update checks are informational only.";
  }
  if (view.error) {
    return `Update check failed: ${view.error}`;
  }
  if (!view.latest_version) {
    return "Update check failed: no release version reported.";
  }
  if (view.update_available) {
    return `Update ${view.latest_version} is available (you have ${view.current_version}).`;
  }
  return `You are on the latest version (${view.current_version}).`;
}
