"""Tests for the shared scripts.util JSON writer.

write_json is the single atomic JSON writer: train.py and
validation.py must import it instead of keeping their own copies.
"""

import json

from pathlib import Path

from scripts.util import write_json


def test_write_json_writes_indented_json(tmp_path: Path):
    target = tmp_path / "config.json"
    write_json(target, {"a": 1, "b": [1, 2]})

    assert json.loads(target.read_text()) == {"a": 1, "b": [1, 2]}
    assert "\n  " in target.read_text(), "expected indented output"


def test_write_json_replaces_existing_file(tmp_path: Path):
    target = tmp_path / "config.json"
    target.write_text('{"old": true}')

    write_json(target, {"new": False})

    assert json.loads(target.read_text()) == {"new": False}


def test_write_json_leaves_no_tmp_file(tmp_path: Path):
    target = tmp_path / "data.json"
    write_json(target, {"x": 1})

    assert list(tmp_path.iterdir()) == [target]


def _module_has_private_copy(mod_name: str) -> bool:
    import importlib

    mod = importlib.import_module(mod_name)
    return hasattr(mod, "_write_json")


def test_train_and_validation_use_shared_writer():
    assert not _module_has_private_copy("scripts.train"), (
        "train.py must use scripts.util.write_json, not a private copy"
    )
    assert not _module_has_private_copy("scripts.validation"), (
        "validation.py must use scripts.util.write_json, not a private copy"
    )
