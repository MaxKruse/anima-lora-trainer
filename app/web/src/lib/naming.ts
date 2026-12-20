// Mirrors scripts/naming.py; tests/test_naming_parity.py keeps them in sync.

export const PLAN_RUN_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
export const LORA_NAME_PATTERN = "[A-Za-z0-9_-]{1,64}";
export const RUN_LABEL_PATTERN = "[A-Za-z0-9_-]{1,16}";
export const DATASET_NAME_PATTERN = "[A-Za-z0-9_ -]{1,64}";

const LORA_NAME_RE = new RegExp(`^${LORA_NAME_PATTERN}$`);
const RUN_LABEL_RE = new RegExp(`^${RUN_LABEL_PATTERN}$`);
const DATASET_NAME_RE = new RegExp(`^${DATASET_NAME_PATTERN}$`);

export const isValidLoraName = (value: string): boolean => LORA_NAME_RE.test(value);

export const isValidRunLabel = (value: string): boolean => RUN_LABEL_RE.test(value);

export const isValidDatasetName = (value: string): boolean =>
  DATASET_NAME_RE.test(value);

/** First unused A..Z label, else a numeric fallback (same rule as the CLI). */
export const freeLabel = (runs: { label: string }[]): string => {
  const used = new Set(runs.map((run) => run.label.trim()));
  for (const label of PLAN_RUN_LABELS) if (!used.has(label)) return label;
  return String(runs.length + 1);
};

/** Mirrors scripts.cli_args.derive_lora_name. */
export const deriveLoraName = (datasetName: string, trainingType: string): string => {
  const words = datasetName.split(/[^0-9A-Za-z]+/).filter(Boolean);
  let camel = words.map((word) => word.slice(0, 1).toUpperCase() + word.slice(1)).join("");
  if (!camel) camel = datasetName;
  const suffix =
    trainingType === "style"
      ? "-Style-Anima"
      : trainingType === "concept"
        ? "-Concept"
        : "-Anima";
  return `${camel}${suffix}`;
};
