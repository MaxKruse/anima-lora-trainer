"""Crop-sweep original restore (0.12 data safety).

The crop stage moves originals to .scratch/fullres/; restore_originals
brings them back and parks the replaced crops in the dataset .trash so
the sweep stays reversible.
"""

import json
import os
from pathlib import Path

import pytest
from PIL import Image

import scripts.crop_sweep as crop_mod
from scripts.crop_sweep import restore_originals, sweep


@pytest.fixture()
def swept_dataset(tmp_path):
    """A dataset whose img/ went through one crop sweep."""
    ds = tmp_path / "sample"
    img = ds / "img"
    img.mkdir(parents=True)
    # Landscape, portrait and square sources: each orientation class has
    # a no-upscale cell in the 2x2 grid, so nothing gets dropped.
    originals = {
        "0001.jpg": ((1024, 768), (200, 30, 30)),
        "0002.jpg": ((768, 1024), (30, 200, 30)),
        "0003.jpg": ((900, 900), (30, 30, 200)),
    }
    before = {}
    for name, (size, color) in originals.items():
        p = img / name
        Image.new("RGB", size, color).save(p, quality=90)
        before[name] = p.read_bytes()
    sweep(img, seed=42, dims=[768, 1024])
    return ds, img, before


def test_sweep_moves_originals_to_fullres(swept_dataset):
    ds, img, before = swept_dataset
    fullres = ds / ".scratch" / "fullres"
    assert {p.name for p in fullres.iterdir()} == set(before)
    for name, data in before.items():
        assert (fullres / name).read_bytes() == data
    # At least one file was actually resized in place (seed 42 deals two
    # 768x768 cells); a full-frame crop can re-encode to identical bytes.
    assert any(
        Image.open(img / name).size != Image.open(fullres / name).size
        for name in before
    )


def test_restore_returns_byte_identical_originals(swept_dataset):
    ds, img, before = swept_dataset
    result = restore_originals(img)
    assert result == {"restored": 3, "trashed": 3}
    for name, data in before.items():
        assert (img / name).read_bytes() == data
    # The emptied fullres dir is removed; crops.csv metadata stays.
    assert not (ds / ".scratch" / "fullres").exists()
    assert (ds / ".scratch" / "crops.csv").is_file()


def test_replaced_crops_go_to_trash_not_overwrite(swept_dataset):
    ds, img, before = swept_dataset
    (img / "0001.jpg").write_bytes(b"edited-by-user")
    restore_originals(img)
    # The original is back; the user's edited crop is restorable.
    assert (img / "0001.jpg").read_bytes() == before["0001.jpg"]
    batches = list((ds / ".trash").glob("batch-*"))
    assert len(batches) == 1
    manifest = json.loads((batches[0] / "manifest.json").read_text(encoding="utf-8"))
    # Every replaced crop is parked, including the untouched ones.
    assert [e["rel"] for e in manifest["entries"]] == [
        "img/0001.jpg",
        "img/0002.jpg",
        "img/0003.jpg",
    ]
    assert (batches[0] / "img" / "0001.jpg").read_bytes() == b"edited-by-user"


def test_original_without_counterpart_moves_back_without_trash(tmp_path):
    ds = tmp_path / "sample"
    img = ds / "img"
    img.mkdir(parents=True)
    fullres = ds / ".scratch" / "fullres"
    fullres.mkdir(parents=True)
    (fullres / "0001.jpg").write_bytes(b"orig")
    (fullres / "0002.jpg").write_bytes(b"orig2")
    result = restore_originals(img)
    assert result == {"restored": 2, "trashed": 0}
    assert (img / "0001.jpg").read_bytes() == b"orig"
    assert (img / "0002.jpg").read_bytes() == b"orig2"
    assert not (ds / ".trash").exists()  # nothing replaced -> no batch
    assert not fullres.exists()


def test_restore_without_originals_raises(tmp_path):
    img = tmp_path / "sample" / "img"
    img.mkdir(parents=True)
    with pytest.raises(ValueError, match="no originals"):
        restore_originals(img)


def _dataset_with_one_image(tmp_path):
    img = tmp_path / "ds" / "img"
    img.mkdir(parents=True)
    image = img / "0001.jpg"
    Image.new("RGB", (900, 900), (10, 20, 30)).save(image, quality=90)
    return img, image.read_bytes()


def _fail_image_save(monkeypatch):
    def fail(self, fp, format=None, **params):
        Path(fp).write_bytes(b"partial")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Image.Image, "save", fail)


def test_sweep_save_enospc_keeps_original_and_no_temp(tmp_path, monkeypatch):
    img, original = _dataset_with_one_image(tmp_path)
    _fail_image_save(monkeypatch)

    with pytest.raises(OSError):
        sweep(img, seed=42, dims=[768, 1024])

    assert (img / "0001.jpg").read_bytes() == original
    assert list(img.iterdir()) == [img / "0001.jpg"]
    fullres = tmp_path / "ds" / ".scratch" / "fullres"
    assert not list(fullres.iterdir())


def test_sweep_final_replace_failure_restores_original(tmp_path, monkeypatch):
    img, original = _dataset_with_one_image(tmp_path)
    real_replace = os.replace
    calls = []

    def flaky_replace(src, dst):
        calls.append((src, dst))
        if len(calls) == 2:
            raise OSError(28, "No space left on device")
        return real_replace(src, dst)

    monkeypatch.setattr(crop_mod.os, "replace", flaky_replace)

    with pytest.raises(OSError):
        sweep(img, seed=42, dims=[768, 1024])

    assert (img / "0001.jpg").read_bytes() == original
    assert list(img.iterdir()) == [img / "0001.jpg"]
    fullres = tmp_path / "ds" / ".scratch" / "fullres"
    assert not (fullres / "0001.jpg").exists()


def test_sweep_failure_keeps_existing_crops_csv(tmp_path, monkeypatch):
    img, _original = _dataset_with_one_image(tmp_path)
    scratch = img.parent / ".scratch"
    scratch.mkdir()
    sentinel = b"old-csv"
    (scratch / "crops.csv").write_bytes(sentinel)
    _fail_image_save(monkeypatch)

    with pytest.raises(OSError):
        sweep(img, seed=42, dims=[768, 1024])

    assert (scratch / "crops.csv").read_bytes() == sentinel


def test_main_enospc_prints_clear_error_and_returns_nonzero(
    tmp_path, monkeypatch, capsys
):
    img, original = _dataset_with_one_image(tmp_path)
    _fail_image_save(monkeypatch)

    assert crop_mod.main([str(img)]) == 1

    assert "error: disk full - free space and retry" in capsys.readouterr().err
    assert (img / "0001.jpg").read_bytes() == original


# ── Cancellation (0.15) ────────────────────────────────────────────────────


def _arm_cancel(tmp_path, monkeypatch, touch: bool = False) -> Path:
    monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ANIMA_STUDIO_JOB_ID", "prep-cancel")
    jobs = tmp_path / "data" / "jobs"
    jobs.mkdir(parents=True)
    cancel_file = jobs / "prep-cancel.cancel"
    if touch:
        cancel_file.touch()
    return cancel_file


def _dataset_with_images(tmp_path, sizes):
    img = tmp_path / "ds" / "img"
    img.mkdir(parents=True)
    originals = {}
    for i, size in enumerate(sizes):
        path = img / f"{i + 1:04d}.jpg"
        Image.new("RGB", size, (10, 20, 30 + i)).save(path, quality=90)
        originals[path.name] = path.read_bytes()
    return img, originals


def test_sweep_cancel_before_start_changes_nothing(tmp_path, monkeypatch, capsys):
    img, original = _dataset_with_one_image(tmp_path)
    _arm_cancel(tmp_path, monkeypatch, touch=True)

    rc = crop_mod.main([str(img)])

    assert rc == 0
    assert (img / "0001.jpg").read_bytes() == original
    assert list(img.iterdir()) == [img / "0001.jpg"]
    assert not (img.parent / ".scratch").exists()
    assert "cancel requested" in capsys.readouterr().err


def test_sweep_mid_run_cancel_rolls_back_crops_and_drops(
    tmp_path, monkeypatch, capsys
):
    img, originals = _dataset_with_images(
        tmp_path, [(1024, 768), (300, 300), (1024, 768)]
    )
    scratch = img.parent / ".scratch"
    scratch.mkdir()
    sentinel = b"old-csv"
    (scratch / "crops.csv").write_bytes(sentinel)
    cancel_file = _arm_cancel(tmp_path, monkeypatch)
    real = crop_mod._process_image
    calls = []

    def after_second(*args, **kwargs):
        result = real(*args, **kwargs)
        calls.append(result)
        if len(calls) == 2:
            cancel_file.touch()
        return result

    monkeypatch.setattr(crop_mod, "_process_image", after_second)

    rc = crop_mod.main([str(img), "--dims", "768,1024"])

    assert rc == 0
    assert "cancel requested" in capsys.readouterr().err
    for name, data in originals.items():
        assert (img / name).read_bytes() == data
    assert sorted(p.name for p in img.iterdir()) == sorted(originals)
    assert (scratch / "crops.csv").read_bytes() == sentinel
    fullres = scratch / "fullres"
    dropped = scratch / "dropped"
    assert not fullres.exists() or not any(fullres.iterdir())
    assert not dropped.exists() or not any(dropped.iterdir())
    assert not list(scratch.glob(".*.tmp"))
    assert not list(img.glob(".*"))
    assert not (scratch / "contact_sheet.png").exists()


def test_sweep_cancel_rollback_failure_keeps_originals_safe(
    tmp_path, monkeypatch
):
    img, originals = _dataset_with_images(tmp_path, [(1024, 768), (1024, 768)])
    scratch = img.parent / ".scratch"
    backup = scratch / "fullres"
    cancel_file = _arm_cancel(tmp_path, monkeypatch)
    real_process = crop_mod._process_image

    def touch_after_first(*args, **kwargs):
        result = real_process(*args, **kwargs)
        cancel_file.touch()
        return result

    monkeypatch.setattr(crop_mod, "_process_image", touch_after_first)
    real_replace = os.replace

    def fail_from_backup(src, dst):
        if Path(src).parent == backup:
            raise OSError("file is locked")
        return real_replace(src, dst)

    monkeypatch.setattr(crop_mod.os, "replace", fail_from_backup)

    with pytest.raises(RuntimeError, match="fullres"):
        crop_mod.sweep(img, seed=42, dims=[768, 1024])

    assert (backup / "0001.jpg").read_bytes() == originals["0001.jpg"]
