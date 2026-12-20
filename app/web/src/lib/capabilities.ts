import type { Capabilities, SidecarComponent } from "../api";

/**
 * Whether an optional sidecar component is usable in this build. While the
 * capabilities request is loading or after it failed, capabilities is null
 * and the feature stays enabled (the backend answers with a clear 503);
 * only an explicit false disables it.
 */
export function sidecarAvailable(
  capabilities: Capabilities | null,
  component: SidecarComponent,
): boolean {
  if (!capabilities) return true;
  return capabilities.sidecars[component] !== false;
}

/** Notice shown on the Download page when the downloader sidecar is absent. */
export function downloadUnavailableNotice(
  capabilities: Capabilities | null,
): string | null {
  if (sidecarAvailable(capabilities, "download")) return null;
  return (
    "Dataset download is unavailable in this build: the downloader sidecar " +
    "is not included. Dataset prep from existing downloads/, validation and " +
    "training still work."
  );
}

/** Explanation shown with the prep stages when the resizer sidecar is absent. */
export function enhanceUnavailableNotice(
  capabilities: Capabilities | null,
): string | null {
  if (sidecarAvailable(capabilities, "enhance")) return null;
  return (
    "Enhance is unavailable in this build: the image-resizer sidecar is not " +
    "included. The other prep stages still work."
  );
}
