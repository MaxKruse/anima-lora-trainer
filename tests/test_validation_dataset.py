"""Tests for validate_dataset per-folder image-count limits.

The base max (25) applies only to the img/ root folder; outfit
subdirectories use the outfit max (15) even when the root folder has
no images of its own.
"""

import json
from pathlib import Path

from scripts.validation import check_validation, validate_dataset


def _make_dataset(root: Path, base_images: int, outfits: dict[str, int]) -> None:
    img = root / "img"
    img.mkdir(parents=True)
    for i in range(base_images):
        (img / f"base{i:03d}.jpg").write_bytes(b"")
        (img / f"base{i:03d}.txt").write_text("1girl, solo")
    for name, count in outfits.items():
        d = img / name
        d.mkdir()
        for i in range(count):
            (d / f"{name}{i:03d}.jpg").write_bytes(b"")
            (d / f"{name}{i:03d}.txt").write_text("1girl, solo")


def test_rootless_dataset_outfit_uses_outfit_max(tmp_path: Path):
    """A subdir is an outfit (max 15), not the base folder, when img/ root is empty."""
    _make_dataset(tmp_path, base_images=0, outfits={"outfit1": 16})

    valid, warnings = validate_dataset(str(tmp_path))

    assert valid
    assert any("outfit1" in w and "recommended max: 15" in w for w in warnings)


def test_base_folder_uses_base_max(tmp_path: Path):
    """The img/ root folder allows up to 25 images before warning."""
    _make_dataset(tmp_path, base_images=26, outfits={})

    valid, warnings = validate_dataset(str(tmp_path))

    assert valid
    assert any("recommended max: 25" in w for w in warnings)


def test_outfit_within_limit_no_warning(tmp_path: Path):
    _make_dataset(tmp_path, base_images=12, outfits={"outfit1": 15})

    valid, warnings = validate_dataset(str(tmp_path))

    assert valid
    assert not any("recommended max" in w for w in warnings)


def test_caption_change_makes_validation_stale(tmp_path: Path):
    _make_dataset(tmp_path, base_images=1, outfits={})
    valid, _ = validate_dataset(str(tmp_path))
    assert valid
    assert check_validation(str(tmp_path))

    (tmp_path / "img" / "base000.txt").write_text("changed caption")

    assert not check_validation(str(tmp_path))


def test_failed_revalidation_removes_previous_marker(tmp_path: Path):
    _make_dataset(tmp_path, base_images=1, outfits={})
    valid, _ = validate_dataset(str(tmp_path))
    assert valid
    marker = tmp_path / "out" / ".validation.json"
    assert marker.exists()

    (tmp_path / "img" / "base000.txt").unlink()
    valid, warnings = validate_dataset(str(tmp_path))

    assert not valid
    assert any("No caption files" in warning for warning in warnings)
    assert not marker.exists()
    assert not check_validation(str(tmp_path))


def test_validation_marker_uses_relative_subset_folders(tmp_path: Path):
    _make_dataset(tmp_path, base_images=1, outfits={"outfit": 1})

    valid, _ = validate_dataset(str(tmp_path))

    assert valid
    marker = json.loads((tmp_path / "out" / ".validation.json").read_text())
    assert {subset["folder"] for subset in marker["subsets"]} == {".", "outfit"}
