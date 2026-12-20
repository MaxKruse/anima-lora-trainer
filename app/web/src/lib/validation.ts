import type { ValidationStaleReason } from "../api";
import { ApiError, readableError } from "./errors";

/** Format a validation subset folder relative to the dataset root. */
export function validationFolderLabel(folder: string): string {
  const clean = folder.trim().replace(/\\/g, "/").replace(/^\/+|\/+$/g, "");
  if (!clean || clean === "." || clean === "img") return "img/";
  const relative = clean.startsWith("img/") ? clean.slice(4) : clean;
  return `img/${relative.replace(/^\/+|\/+$/g, "")}/`;
}

export interface ValidationStatus {
  label: string;
  tone: "ok" | "warn";
  title?: string;
}

/** Copy explaining why an existing validation marker no longer applies. */
export function staleReasonText(dataset: {
  validation_stale_reason?: ValidationStaleReason | null;
  validation: { fingerprint?: string } | null;
}): string {
  switch (dataset.validation_stale_reason) {
    case "moved":
      return "This dataset folder moved since it was validated - run Validate again.";
    case "changed":
      return "This dataset changed since it was validated - run Validate again.";
    case "invalid":
      return dataset.validation && !dataset.validation.fingerprint
        ? "This validation predates dataset fingerprinting - run Validate again."
        : "This validation marker is invalid - run Validate again.";
    case "unreadable":
      return "The validation marker could not be read - run Validate again.";
    default:
      return dataset.validation && !dataset.validation.fingerprint
        ? "This validation predates dataset fingerprinting - run Validate again."
        : "This dataset changed since it was validated - run Validate again.";
  }
}

/** One source for the validation chip on the list, detail and Train pages. */
export function validationStatus(dataset: {
  validated: boolean;
  validation_stale: boolean;
  validation: { fingerprint?: string } | null;
  validation_stale_reason?: ValidationStaleReason | null;
}): ValidationStatus {
  if (dataset.validated) return { label: "validated", tone: "ok" };
  if (dataset.validation_stale) {
    const moved = dataset.validation_stale_reason === "moved";
    return {
      label: moved ? "moved - re-validate" : "changed - re-validate",
      tone: "warn",
      title: dataset.validation_stale_reason
        ? staleReasonText(dataset)
        : dataset.validation && !dataset.validation.fingerprint
          ? "Validated before dataset fingerprinting - run Validate again"
          : "Images or captions changed since validation - run Validate again",
    };
  }
  return { label: "not validated", tone: "warn" };
}

/** True when a dataset request failed because its folder is gone (404). */
export function isDatasetMissingError(error: unknown): boolean {
  return (
    error instanceof ApiError &&
    error.status === 404 &&
    readableError(error) === "dataset not found"
  );
}
