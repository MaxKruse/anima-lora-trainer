"""Tests for validate_dataset per-folder image-count limits.

The base max (25) applies only to the img/ root folder; outfit
subdirectories use the outfit max (15) even when the root folder has
no images of its own.
"""

import json
import os
from pathlib import Path

from PIL import Image

from scripts import validation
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


def test_validate_checks_tags_coverage_once(tmp_path: Path, monkeypatch):
    _make_dataset(tmp_path, base_images=1, outfits={})
    calls = []
    real = validation.check_tags_coverage

    def counting(img_dir):
        calls.append(img_dir)
        return real(img_dir)

    monkeypatch.setattr(validation, "check_tags_coverage", counting)
    valid, _ = validate_dataset(str(tmp_path))

    assert valid
    assert len(calls) == 1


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


def _jpg(path: Path, size: tuple[int, int]) -> None:
    Image.new("RGB", size, (10, 20, 30)).save(path, format="JPEG")


def _dataset_with_images(tmp_path: Path, images: dict[str, tuple[int, int]]) -> Path:
    img = tmp_path / "img"
    img.mkdir(parents=True)
    for name, size in images.items():
        _jpg(img / name, size)
        (img / name).with_suffix(".txt").write_text("1girl, solo")
    return tmp_path


def test_extreme_aspect_ratio_fails_validation(tmp_path: Path):
    _dataset_with_images(
        tmp_path,
        {"normal.jpg": (768, 768), "banner.jpg": (5000, 100)},
    )

    valid, warnings = validate_dataset(str(tmp_path))

    assert not valid
    assert any(
        "banner.jpg" in warning
        and "extreme aspect ratio" in warning
        and "4096" in warning
        for warning in warnings
    )
    assert not (tmp_path / "out" / ".validation.json").exists()


def test_zero_sized_bucket_fails_validation(tmp_path: Path):
    _dataset_with_images(tmp_path, {"tiny.jpg": (10, 10)})

    valid, warnings = validate_dataset(str(tmp_path))

    assert not valid
    assert any(
        "tiny.jpg" in warning and "no valid bucket" in warning for warning in warnings
    )


def test_images_at_the_bucket_side_limit_pass_validation(tmp_path: Path):
    _dataset_with_images(
        tmp_path,
        {"wide.jpg": (4096, 16), "tall.jpg": (16, 4096), "normal.jpg": (768, 768)},
    )

    valid, warnings = validate_dataset(str(tmp_path))

    assert valid, warnings


def _png(path: Path) -> bytes:
    Image.new("RGB", (32, 32), (10, 20, 30)).save(path, format="PNG")
    return path.read_bytes()


def _fail_save_with_enospc(monkeypatch):
    def fail(self, fp, format=None, **params):
        Path(fp).write_bytes(b"partial")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Image.Image, "save", fail)


def test_convert_to_jpg_success_replaces_png(tmp_path: Path):
    png = tmp_path / "photo.png"
    _png(png)

    assert validation._convert_to_jpg(png) is True

    jpg = tmp_path / "photo.jpg"
    assert not png.exists()
    with Image.open(jpg) as im:
        assert im.size == (32, 32)
    assert list(tmp_path.iterdir()) == [jpg]


def test_convert_to_jpg_enospc_keeps_original_and_leaves_no_partial(
    tmp_path: Path, monkeypatch, capsys
):
    png = tmp_path / "photo.png"
    original = _png(png)
    _fail_save_with_enospc(monkeypatch)

    assert validation._convert_to_jpg(png) is False

    assert png.read_bytes() == original
    assert not (tmp_path / "photo.jpg").exists()
    assert list(tmp_path.iterdir()) == [png]
    assert "Failed to convert" in capsys.readouterr().err


def test_convert_to_jpg_replace_failure_keeps_existing_jpg(
    tmp_path: Path, monkeypatch, capsys
):
    png = tmp_path / "photo.png"
    original = _png(png)
    jpg = tmp_path / "photo.jpg"
    jpg.write_bytes(b"existing-jpg")

    def fail_replace(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", fail_replace)

    assert validation._convert_to_jpg(png) is False

    assert png.read_bytes() == original
    assert jpg.read_bytes() == b"existing-jpg"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "photo.jpg",
        "photo.png",
    ]
    assert "Failed to convert" in capsys.readouterr().err
