"""Validation marker state: the single source for path + fingerprint staleness."""

import json
import os
from pathlib import Path

import pytest

from scripts.dataset_fingerprint import dataset_fingerprint
from scripts.validation_marker import validation_state


def _make_dataset(root: Path, name: str = "sample") -> Path:
    dataset = root / name
    img = dataset / "img"
    img.mkdir(parents=True)
    (img / "one.jpg").write_bytes(b"image")
    (img / "one.txt").write_text("1girl", encoding="utf-8")
    return dataset


def _img_path(dataset: Path) -> str:
    return (dataset / "img").resolve().as_posix()


def _marker(dataset: Path, **overrides) -> dict:
    marker = {
        "dataset": _img_path(dataset),
        "fingerprint": dataset_fingerprint(dataset / "img"),
    }
    marker.update(overrides)
    return marker


def _write_marker(dataset: Path, marker: dict) -> None:
    out = dataset / "out"
    out.mkdir(parents=True, exist_ok=True)
    (out / ".validation.json").write_text(json.dumps(marker), encoding="utf-8")


def test_valid_marker(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    _write_marker(dataset, _marker(dataset))

    state = validation_state(dataset)

    assert state.valid is True
    assert state.stale is False
    assert state.reason is None
    assert state.marker == _marker(dataset)


def test_missing_marker_is_not_validated(tmp_path: Path):
    dataset = _make_dataset(tmp_path)

    state = validation_state(dataset)

    assert state.valid is False
    assert state.stale is False
    assert state.reason == "missing"
    assert state.marker is None


def test_renamed_dataset_folder_is_stale_moved(tmp_path: Path):
    dataset = _make_dataset(tmp_path, "old")
    marker = _marker(dataset)
    _write_marker(dataset, marker)
    moved = dataset.rename(tmp_path / "new")

    state = validation_state(moved)

    assert state.valid is False
    assert state.stale is True
    assert state.reason == "moved"
    # The readable marker still carries the pre-move path.
    assert state.marker == marker


def test_caption_edit_is_stale_changed(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    _write_marker(dataset, _marker(dataset))
    (dataset / "img" / "one.txt").write_text("edited", encoding="utf-8")

    state = validation_state(dataset)

    assert state.valid is False
    assert state.stale is True
    assert state.reason == "changed"


@pytest.mark.parametrize(
    "build",
    [
        lambda ds: {},
        lambda ds: {"dataset": _img_path(ds)},
        lambda ds: {"fingerprint": dataset_fingerprint(ds / "img")},
        lambda ds: {"dataset": "", "fingerprint": "abc"},
        lambda ds: {"dataset": _img_path(ds), "fingerprint": 5},
    ],
    ids=["empty", "legacy-no-fingerprint", "no-dataset", "blank-dataset", "bad-fingerprint"],
)
def test_incomplete_or_legacy_marker_is_stale_invalid(tmp_path: Path, build):
    dataset = _make_dataset(tmp_path)
    marker = build(dataset)
    _write_marker(dataset, marker)

    state = validation_state(dataset)

    assert state.valid is False
    assert state.stale is True
    assert state.reason == "invalid"
    assert state.marker == marker


def test_corrupt_marker_json_is_stale_unreadable(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    out = dataset / "out"
    out.mkdir()
    (out / ".validation.json").write_text("{not json", encoding="utf-8")

    state = validation_state(dataset)

    assert state.valid is False
    assert state.stale is True
    assert state.reason == "unreadable"
    assert state.marker is None


def test_non_object_marker_json_is_stale_invalid(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    out = dataset / "out"
    out.mkdir()
    (out / ".validation.json").write_text("[]", encoding="utf-8")

    state = validation_state(dataset)

    assert state.valid is False
    assert state.stale is True
    assert state.reason == "invalid"
    assert state.marker is None


def test_precomputed_fingerprint_skips_the_rewalk(tmp_path: Path, monkeypatch):
    import scripts.validation_marker as marker_module

    dataset = _make_dataset(tmp_path)
    marker = _marker(dataset)
    _write_marker(dataset, marker)
    calls = []
    real = marker_module.dataset_fingerprint

    def counting(img_dir):
        calls.append(img_dir)
        return real(img_dir)

    monkeypatch.setattr(marker_module, "dataset_fingerprint", counting)

    state = validation_state(dataset, fingerprint=marker["fingerprint"])
    assert state.valid is True
    assert state.stale is False
    assert calls == []

    changed = validation_state(dataset, fingerprint="different")
    assert changed.valid is False
    assert changed.reason == "changed"
    assert calls == []


@pytest.mark.skipif(os.name != "nt", reason="case-insensitive folder names are Windows-only")
def test_windows_path_case_and_separators_normalize(tmp_path: Path):
    dataset = _make_dataset(tmp_path)
    stored = _img_path(dataset).replace("/", "\\").upper()
    marker = _marker(dataset)
    marker["dataset"] = stored
    _write_marker(dataset, marker)

    state = validation_state(dataset)

    assert state.valid is True
    assert state.reason is None
