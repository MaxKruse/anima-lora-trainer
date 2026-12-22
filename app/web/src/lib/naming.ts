// Mirrors scripts/naming.py; tests/test_naming_parity.py keeps them in sync.

export const LORA_NAME_PATTERN = "[A-Za-z0-9_-]{1,64}";
export const DATASET_NAME_PATTERN = "[A-Za-z0-9_ -]{1,64}";

const LORA_NAME_RE = new RegExp(`^${LORA_NAME_PATTERN}$`);
const DATASET_NAME_RE = new RegExp(`^${DATASET_NAME_PATTERN}$`);

export const isValidLoraName = (value: string): boolean => LORA_NAME_RE.test(value);

export const isValidDatasetName = (value: string): boolean =>
  DATASET_NAME_RE.test(value);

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
