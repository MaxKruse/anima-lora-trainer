"""Tests for the shared scripts.util JSON writer.

write_json is the single atomic JSON writer: train.py and
validation.py must import it instead of keeping their own copies.
"""

import json
import os
from pathlib import Path

import pytest

from scripts.util import (
    atomic_open,
    atomic_temp,
    is_disk_full_error,
    report_disk_full,
    write_json,
)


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


def test_write_json_failure_removes_tmp_and_keeps_target(tmp_path, monkeypatch):
    target = tmp_path / "data.json"
    target.write_text('{"old": true}')

    def failing_write_text(self, data, *args, **kwargs):
        with self.open("w", encoding="utf-8") as handle:
            handle.write("partial")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_text", failing_write_text)

    with pytest.raises(OSError):
        write_json(target, {"new": False})

    assert target.read_text() == '{"old": true}'
    assert list(tmp_path.iterdir()) == [target]


def test_write_json_retries_transient_permission_error_on_replace(
    tmp_path, monkeypatch
):
    target = tmp_path / "data.json"
    target.write_text('{"old": true}')
    real_replace = os.replace
    calls = []

    def flaky_replace(src, dst):
        calls.append(dst)
        if len(calls) == 1:
            raise PermissionError(13, "Access is denied")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)

    write_json(target, {"x": 1})

    assert json.loads(target.read_text()) == {"x": 1}
    assert len(calls) == 2
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize(
    "exc",
    [
        OSError(28, "No space left on device"),
        OSError("There is not enough space on the disk"),
        OSError("Disk quota exceeded"),
        OSError("ERROR_DISK_FULL"),
    ],
)
def test_is_disk_full_error_matches_os_error_shapes(exc):
    assert is_disk_full_error(exc) is True


def test_is_disk_full_error_matches_winerror_112():
    exc = OSError("cannot write file")
    exc.winerror = 112
    assert is_disk_full_error(exc) is True


def test_is_disk_full_error_matches_message_shapes_on_any_exception():
    assert is_disk_full_error(ValueError("disk full")) is True


def test_is_disk_full_error_ignores_other_errors():
    assert is_disk_full_error(OSError(2, "No such file or directory")) is False
    assert is_disk_full_error(ValueError("connection reset")) is False


def test_report_disk_full_prints_concise_line(capsys):
    assert report_disk_full(OSError(28, "No space left on device")) is True
    err = capsys.readouterr().err
    assert "error: disk full - free space and retry" in err


def test_report_disk_full_ignores_other_errors(capsys):
    assert report_disk_full(OSError(2, "No such file or directory")) is False
    assert capsys.readouterr().err == ""


def test_atomic_temp_replaces_target_on_success(tmp_path):
    target = tmp_path / "out.json"
    target.write_text("old")

    with atomic_temp(target) as tmp:
        tmp.write_text("new")
        os.replace(tmp, target)

    assert target.read_text() == "new"
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_temp_cleans_up_when_the_block_fails(tmp_path):
    target = tmp_path / "out.json"
    target.write_text("old")

    with pytest.raises(OSError):
        with atomic_temp(target) as tmp:
            tmp.write_text("partial")
            raise OSError(28, "No space left on device")

    assert target.read_text() == "old"
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_open_replaces_target_on_success(tmp_path):
    target = tmp_path / "data.csv"
    target.write_text("old")

    with atomic_open(target, newline="") as handle:
        handle.write("new")

    assert target.read_text() == "new"
    assert list(tmp_path.iterdir()) == [target]


def test_atomic_open_cleans_up_on_failure(tmp_path):
    target = tmp_path / "data.csv"
    target.write_text("old")

    with pytest.raises(OSError):
        with atomic_open(target, newline="") as handle:
            handle.write("partial")
            raise OSError(28, "No space left on device")

    assert target.read_text() == "old"
    assert list(tmp_path.iterdir()) == [target]


def test_train_and_validation_use_shared_writer():
    assert not _module_has_private_copy("scripts.train"), (
        "train.py must use scripts.util.write_json, not a private copy"
    )
    assert not _module_has_private_copy("scripts.validation"), (
        "validation.py must use scripts.util.write_json, not a private copy"
    )
