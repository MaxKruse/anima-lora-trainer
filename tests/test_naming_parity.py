"""The Studio frontend mirrors the Python naming rules; keep them in sync."""

import re
from pathlib import Path

from scripts import naming

_NAMING_TS = (
    Path(__file__).resolve().parent.parent / "app" / "web" / "src" / "lib" / "naming.ts"
)


def _ts_const(name: str) -> str:
    text = _NAMING_TS.read_text(encoding="utf-8")
    match = re.search(rf'export const {name} = "([^"]*)";', text)
    assert match, f"{name} missing from naming.ts"
    return match.group(1)


def test_naming_constants_match_frontend():
    assert _ts_const("PLAN_RUN_LABELS") == naming.PLAN_RUN_LABELS
    assert _ts_const("LORA_NAME_PATTERN") == naming.LORA_NAME_PATTERN
    assert _ts_const("RUN_LABEL_PATTERN") == naming.RUN_LABEL_PATTERN
    assert _ts_const("DATASET_NAME_PATTERN") == naming.DATASET_NAME_PATTERN
