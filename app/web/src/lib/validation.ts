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

/** One source for the validation chip on the list, detail and Train pages. */
export function validationStatus(dataset: {
  validated: boolean;
  validation_stale: boolean;
  validation: { fingerprint?: string } | null;
}): ValidationStatus {
  if (dataset.validated) return { label: "validated", tone: "ok" };
  if (dataset.validation_stale) {
    return {
      label: "changed - re-validate",
      tone: "warn",
      title:
        dataset.validation && !dataset.validation.fingerprint
          ? "Validated before dataset fingerprinting - run Validate again"
          : "Images or captions changed since validation - run Validate again",
    };
  }
  return { label: "not validated", tone: "warn" };
}
