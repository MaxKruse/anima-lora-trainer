import type { CleanupPlan, CleanupTarget, StorageAreas } from "../api";
import { formatBytes } from "./setup";

/** Storage panel area order (the display order of the usage breakdown). */
export const AREA_ORDER = [
  "img",
  "downloads",
  "out_results",
  "out_work",
  "scratch",
  "trash",
] as const satisfies readonly (keyof StorageAreas)[];

export const AREA_LABELS: Record<(typeof AREA_ORDER)[number], string> = {
  img: "img/ - training images",
  downloads: "downloads/ - source media",
  out_results: "out/ - models & configs",
  out_work: "out/.work/ - checkpoints & run dirs",
  scratch: ".scratch/ - prep scratch",
  trash: ".trash/ - trashed (restorable)",
};

export const CLEANUP_LABELS: Record<CleanupTarget, string> = {
  downloads: "Delete downloads/",
  scratch: "Delete .scratch/",
  checkpoints: "Delete checkpoints",
  work: "Delete out/.work/",
  "all-work": "Clean finished work dirs",
};

/**
 * A prep selection needs a confirmation dialog when it contains a stage
 * that deletes or moves files: dedupe with apply (drops move to .trash)
 * or the crop sweep (originals move to .scratch/fullres).
 */
export function needsPrepConfirmation(
  stages: string[],
  dedupeApply: boolean,
): boolean {
  return stages.includes("crop") || (stages.includes("dedupe") && dedupeApply);
}

/** Deletion confirmation: the typed name must match the dataset exactly. */
export function deleteNameMatches(typed: string, name: string): boolean {
  return typed === name;
}

/** Confirmation copy: what a cleanup plan would remove. */
export function cleanupSummary(plan: CleanupPlan): string {
  return `${plan.files} file(s), ${formatBytes(plan.bytes)}`;
}

/** Feedback copy after a cleanup run. */
export function freedBytesMessage(result: {
  freed_bytes: number;
  files_removed: number;
}): string {
  return `Freed ${formatBytes(result.freed_bytes)} (${result.files_removed} file(s))`;
}