"""Base-model preflight in scripts/train.py: a runtime without the model
files (e.g. a fresh desktop-app install) must report exactly which files
are missing instead of failing deep inside kohya."""

from scripts.constants import MODEL_PATHS
from scripts.train import missing_base_models


def test_all_present_is_empty(tmp_path):
    for rel in MODEL_PATHS.values():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
    assert missing_base_models(tmp_path) == []


def test_empty_root_reports_every_file(tmp_path):
    missing = set(missing_base_models(tmp_path))
    assert missing == {str(tmp_path / rel) for rel in MODEL_PATHS.values()}


def test_partial_root_reports_only_missing(tmp_path):
    keep = next(iter(MODEL_PATHS.values()))
    target = tmp_path / keep
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"")
    missing = set(missing_base_models(tmp_path))
    assert missing == {str(tmp_path / rel) for rel in MODEL_PATHS.values()} - {
        str(target)
    }