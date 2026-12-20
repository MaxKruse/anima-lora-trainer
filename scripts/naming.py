"""Shared naming rules for datasets, LoRA names and run labels.

The Studio frontend mirrors these values in app/web/src/lib/naming.ts;
tests/test_naming_parity.py keeps the two sides in sync.
"""

# Default labels for independent --run-plan runs (A, B, C, ... Z, then 27, ...).
PLAN_RUN_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# A LoRA name becomes the output file stem and the cancel-file name.
LORA_NAME_PATTERN = r"[A-Za-z0-9_-]{1,64}"

# A run label becomes <Name>-<Label> (output dirs, cancel files).
RUN_LABEL_PATTERN = r"[A-Za-z0-9_-]{1,16}"

# New dataset folders created by the download flow.
DATASET_NAME_PATTERN = r"[A-Za-z0-9_ -]{1,64}"
