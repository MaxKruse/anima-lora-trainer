"""Tests for near-duplicate image detection (dedupe_images)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from scripts.dedupe_images import (
    Options,
    compare_images,
    find_duplicate_groups,
    perceptual_hash,
    pick_keeper,
)


def _make_image(size=1024, square_xy=(200, 200)):
    """Deterministic structured image: diagonal gradient + white + black squares."""
    xx, yy = np.meshgrid(np.arange(size), np.arange(size))
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[..., 0] = (xx * 255 // size).astype(np.uint8)
    arr[..., 1] = (yy * 255 // size).astype(np.uint8)
    arr[..., 2] = 128
    x, y = square_xy
    arr[y : y + 200, x : x + 200] = (255, 255, 255)
    arr[600:800, 600:800] = (0, 0, 0)
    return Image.fromarray(arr, "RGB")


def _write(img, path, **kw):
    fmt = path.suffix.lstrip(".").upper()
    if fmt == "JPG":
        fmt = "JPEG"
    img.save(path, format=fmt, **kw)
    return path


class TestCompareImages:
    def test_resolution_variants_are_duplicates(self, tmp_path):
        """Same content at different resolutions is a duplicate."""
        a = _write(_make_image(1024), tmp_path / "a.png")
        b = _write(
            _make_image(1024).resize((512, 512), Image.LANCZOS), tmp_path / "b.png"
        )
        res = compare_images(a, b)
        assert res.duplicate is True

    def test_double_resized_variant_is_duplicate(self, tmp_path):
        """Down-then-up resampling round trip stays a duplicate."""
        base = _make_image(1024)
        a = _write(base, tmp_path / "a.png")
        b = _write(
            base.resize((512, 512), Image.BILINEAR).resize((1024, 1024), Image.BILINEAR),
            tmp_path / "b.png",
        )
        assert compare_images(a, b).duplicate is True

    def test_jpeg_preview_matches_png_full(self, tmp_path):
        """A downscaled JPEG preview of a PNG full is a duplicate."""
        full = _write(_make_image(1024), tmp_path / "full.png")
        prev = _write(
            _make_image(1024).resize((512, 512), Image.LANCZOS),
            tmp_path / "preview.jpeg",
            quality=85,
        )
        res = compare_images(full, prev)
        assert res.duplicate is True

    def test_global_brightening_within_tolerance_is_duplicate(self, tmp_path):
        """A uniform +5 brightness shift (recompression noise level) stays a duplicate."""
        a = _write(_make_image(1024), tmp_path / "a.png")
        arr = np.clip(np.array(_make_image(1024)).astype(np.int16) + 5, 0, 255)
        b = _write(Image.fromarray(arr.astype(np.uint8), "RGB"), tmp_path / "b.png")
        assert compare_images(a, b).duplicate is True

    def test_slight_block_composition_change_is_not_duplicate(self, tmp_path):
        """A small object shifted 40px within the frame: distinct image, rejected by block check."""
        a = _write(_make_image(1024), tmp_path / "a.png")
        b = _write(_make_image(1024, square_xy=(240, 240)), tmp_path / "b.png")
        ham = (perceptual_hash(a) ^ perceptual_hash(b)).bit_count()
        assert ham <= Options().hash_threshold
        res = compare_images(a, b)
        assert res.duplicate is False
        assert res.reason == "block"

    def test_text_overlay_variant_is_not_duplicate(self, tmp_path):
        """A multi-line caption added to one copy is a distinct image.

        Thin caption text keeps the global and per-block pixel difference
        within tolerance, so only the unmatched-edge check can reject it."""
        a = _write(_make_image(1024), tmp_path / "a.png")
        overlay = _make_image(1024)
        dr = ImageDraw.Draw(overlay)
        for k, text in enumerate(("COME TO", "MOMMY!", "FRESH MILK", "ONLY FOR", "YOU")):
            dr.text(
                (450, 440 + k * 52), text,
                font=ImageFont.load_default(size=46),
                fill=((255, 255, 255) if k % 2 == 0 else (0, 0, 200)),
            )
        b = _write(overlay, tmp_path / "b.png")
        res = compare_images(a, b)
        assert res.duplicate is False
        assert res.reason == "edges"

    def test_crop_with_different_aspect_is_not_duplicate(self, tmp_path):
        """Different crop (aspect change) is a distinct image."""
        a = _write(_make_image(1024), tmp_path / "a.png")
        b = _write(
            _make_image(1024).crop((0, 0, 1024, 800)), tmp_path / "b.png"
        )
        res = compare_images(a, b)
        assert res.duplicate is False
        assert res.reason == "aspect"

    def test_different_images_are_not_duplicates(self, tmp_path):
        """Genuinely different images are not duplicates."""
        a = _write(_make_image(1024), tmp_path / "a.png")
        base = _make_image(1024)
        arr = np.array(base)
        arr[200:800, 200:800] = 255 - arr[200:800, 200:800]  # inverted center
        b = _write(Image.fromarray(arr, "RGB"), tmp_path / "b.png")
        assert compare_images(a, b).duplicate is False


class TestFindDuplicateGroups:
    def test_exact_byte_files_grouped(self, tmp_path):
        a = _write(_make_image(256), tmp_path / "b.png")
        b = tmp_path / "a.png"
        b.write_bytes(a.read_bytes())
        groups = find_duplicate_groups([a, b])
        assert len(groups) == 1
        assert {p.name for p in groups[0].paths} == {"a.png", "b.png"}

    def test_resolution_variants_grouped(self, tmp_path):
        paths = [
            _write(_make_image(1024), tmp_path / "img_1024.png"),
            _write(
                _make_image(1024).resize((512, 512), Image.LANCZOS),
                tmp_path / "img_512.png",
            ),
            _write(
                _make_image(1024).resize((384, 384), Image.LANCZOS),
                tmp_path / "img_384.png",
            ),
        ]
        groups = find_duplicate_groups(paths)
        assert len(groups) == 1
        assert {p.name for p in groups[0].paths} == {
            "img_1024.png",
            "img_512.png",
            "img_384.png",
        }
        assert pick_keeper(groups[0].paths) == tmp_path / "img_1024.png"

    def test_shifted_block_image_not_grouped(self, tmp_path):
        a = _write(_make_image(1024), tmp_path / "a.png")
        b = _write(_make_image(1024, square_xy=(280, 280)), tmp_path / "b.png")
        assert find_duplicate_groups([a, b]) == []

    def test_different_images_not_grouped(self, tmp_path):
        a = _write(_make_image(1024), tmp_path / "a.png")
        base = _make_image(1024)
        arr = np.array(base)
        arr[200:800, 200:800] = 255 - arr[200:800, 200:800]
        b = _write(Image.fromarray(arr, "RGB"), tmp_path / "b.png")
        assert find_duplicate_groups([a, b]) == []

    def test_unique_images_produce_no_groups(self, tmp_path):
        a = _write(_make_image(1024), tmp_path / "a.png")
        b = _write(_make_image(1024, square_xy=(700, 100)), tmp_path / "b.png")
        assert find_duplicate_groups([a, b]) == []


class TestPickKeeper:
    def test_higher_resolution_wins(self, tmp_path):
        lo = _write(_make_image(1024).resize((512, 512), Image.LANCZOS), tmp_path / "lo.png")
        hi = _write(_make_image(1024), tmp_path / "hi.png")
        assert pick_keeper([lo, hi]) == hi

    def test_same_pixels_prefers_larger_file(self, tmp_path):
        """Same content at same resolution: lossless PNG (bigger) beats lossy JPEG."""
        base = np.array(_make_image(512), dtype=np.int16)
        noise = np.random.default_rng(42).integers(-6, 7, base.shape)
        img = Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8), "RGB")
        png = _write(img, tmp_path / "same.png")
        jpg = _write(img, tmp_path / "same.jpeg", quality=70)
        assert png.stat().st_size > jpg.stat().st_size
        assert pick_keeper([png, jpg]) == png

    def test_exact_tie_prefers_smaller_name(self, tmp_path):
        a = _write(_make_image(256), tmp_path / "b.png")
        b = tmp_path / "a.png"
        b.write_bytes(a.read_bytes())
        assert pick_keeper([a, b]) == b


class TestTrashMode:
    """`--apply --trash` moves duplicates to a .trash batch instead of
    unlinking them (the app's safe mode; plain --apply stays destructive)."""

    @staticmethod
    def _duplicate_pair(directory):
        """A full-size PNG plus a downscaled copy of the same content."""
        full = _write(_make_image(256), directory / "full.png")
        drop = _write(
            _make_image(256).resize((128, 128), Image.LANCZOS),
            directory / "drop.png",
        )
        return full, drop

    def test_apply_trash_moves_drops_into_a_restorable_batch(self, tmp_path):
        from scripts.dedupe_images import main
        from scripts.trash import TRASH_DIRNAME, read_manifest, restore_batch

        scan = tmp_path / "downloads"
        scan.mkdir()
        full, drop = self._duplicate_pair(scan)
        rc = main([str(scan), "--apply", "--trash"])
        assert rc == 0
        # The keeper stays, the drop left the tree...
        assert full.exists()
        assert not drop.exists()
        # ...and sits in a batch under the folder next to the scan root.
        trash_root = tmp_path / TRASH_DIRNAME
        batches = [p for p in trash_root.glob("batch-*") if p.is_dir()]
        assert len(batches) == 1
        manifest = read_manifest(batches[0])
        assert [e["rel"] for e in manifest["entries"]] == ["drop.png"]
        # Restoring puts the duplicate back next to the keeper.
        result = restore_batch(batches[0])
        assert result["restored"] == ["drop.png"]
        assert drop.exists()

    def test_apply_trash_dir_override(self, tmp_path):
        from scripts.dedupe_images import main

        scan = tmp_path / "img"
        scan.mkdir()
        self._duplicate_pair(scan)
        custom = tmp_path / "elsewhere" / "my-trash"
        rc = main([str(scan), "--apply", "--trash", "--trash-dir", str(custom)])
        assert rc == 0
        batches = [p for p in custom.glob("batch-*") if p.is_dir()]
        assert len(batches) == 1
        assert not (tmp_path / ".trash").exists()

    def test_apply_without_trash_still_unlinks(self, tmp_path):
        from scripts.dedupe_images import main

        scan = tmp_path / "downloads"
        scan.mkdir()
        full, drop = self._duplicate_pair(scan)
        rc = main([str(scan), "--apply"])
        assert rc == 0
        assert full.exists()
        assert not drop.exists()
        assert not (tmp_path / ".trash").exists()

    def test_dry_run_with_trash_reports_the_move_not_the_delete(self, tmp_path, capsys):
        from scripts.dedupe_images import main

        scan = tmp_path / "downloads"
        scan.mkdir()
        self._duplicate_pair(scan)
        rc = main([str(scan), "--trash"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "would be moved to trash" in out
        assert (tmp_path / ".trash").exists() is False  # dry run moves nothing

    def test_discover_images_skips_trash_folders(self, tmp_path):
        from scripts.dedupe_images import discover_images

        scan = tmp_path / "img"
        (scan / ".trash" / "batch-x").mkdir(parents=True)
        keep = _write(_make_image(256), scan / "a.png")
        buried = _write(_make_image(256), scan / ".trash" / "batch-x" / "b.png")
        assert discover_images(scan) == [keep]
        assert buried.exists()

    def test_apply_trash_move_failure_propagates_and_keeps_source(
        self, tmp_path, monkeypatch
    ):
        import scripts.trash as trash_mod
        from scripts.dedupe_images import main

        scan = tmp_path / "downloads"
        scan.mkdir()
        _full, drop = self._duplicate_pair(scan)

        def partial_move(src, dst):
            Path(dst).write_bytes(b"partial")
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(trash_mod.shutil, "move", partial_move)

        with pytest.raises(OSError):
            main([str(scan), "--apply", "--trash"])

        assert drop.exists()
        assert not list((tmp_path / ".trash").rglob("drop.png"))


# ── Cancellation (0.15) ────────────────────────────────────────────────────


def _arm_cancel(tmp_path, monkeypatch, touch: bool = False):
    monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ANIMA_STUDIO_JOB_ID", "prep-cancel")
    jobs = tmp_path / "data" / "jobs"
    jobs.mkdir(parents=True)
    cancel_file = jobs / "prep-cancel.cancel"
    if touch:
        cancel_file.touch()
    return cancel_file


def _write_pair(directory, prefix, image):
    full = directory / f"{prefix}_full.png"
    drop = directory / f"{prefix}_drop.png"
    image.save(full, format="PNG")
    image.resize((512, 512), Image.LANCZOS).save(drop, format="PNG")
    return full, drop


def test_dry_run_cancel_before_start_exits_cleanly(tmp_path, monkeypatch, capsys):
    from scripts.dedupe_images import main

    scan = tmp_path / "downloads"
    scan.mkdir()
    full, drop = _write_pair(scan, "a", _make_image(1024))
    _arm_cancel(tmp_path, monkeypatch, touch=True)

    rc = main([str(scan)])

    assert rc == 0
    assert "cancel requested" in capsys.readouterr().err
    assert full.exists() and drop.exists()


def test_dry_run_cancel_during_detection_moves_nothing(
    tmp_path, monkeypatch, capsys
):
    from scripts import dedupe_images as dimg

    scan = tmp_path / "downloads"
    scan.mkdir()
    files = [
        *_write_pair(scan, "a", _make_image(1024)),
        *_write_pair(scan, "b", _make_image(1024, square_xy=(700, 100))),
    ]
    cancel_file = _arm_cancel(tmp_path, monkeypatch)
    real = dimg.perceptual_hash
    calls = []

    def touch_after_first(path):
        digest = real(path)
        calls.append(path)
        if len(calls) == 1:
            cancel_file.touch()
        return digest

    monkeypatch.setattr(dimg, "perceptual_hash", touch_after_first)

    rc = dimg.main([str(scan)])

    assert rc == 0
    assert len(calls) == 1
    assert "cancel requested" in capsys.readouterr().err
    assert all(p.exists() for p in files)
    assert not (tmp_path / ".trash").exists()


def test_apply_trash_cancel_finishes_the_batch_and_stops(
    tmp_path, monkeypatch, capsys
):
    from scripts import dedupe_images as dimg
    from scripts.trash import read_manifest, restore_batch

    scan = tmp_path / "downloads"
    scan.mkdir()
    full_a, drop_a = _write_pair(scan, "a", _make_image(1024))
    full_b, drop_b = _write_pair(scan, "b", _make_image(1024, square_xy=(700, 100)))
    cancel_file = _arm_cancel(tmp_path, monkeypatch)
    real_add = dimg.TrashBatch.add
    moves = []

    def add_and_touch(self, src, base):
        entry = real_add(self, src, base)
        moves.append(src)
        if len(moves) == 1:
            cancel_file.touch()
        return entry

    monkeypatch.setattr(dimg.TrashBatch, "add", add_and_touch)

    rc = dimg.main([str(scan), "--apply", "--trash"])

    assert rc == 0
    assert "cancel requested" in capsys.readouterr().err
    assert len(moves) == 1
    first = moves[0]
    second = drop_b if first == drop_a else drop_a
    assert not first.exists()
    assert second.exists()
    assert full_a.exists() and full_b.exists()
    batches = [p for p in (tmp_path / ".trash").glob("batch-*") if p.is_dir()]
    assert len(batches) == 1
    manifest = read_manifest(batches[0])
    assert manifest is not None
    assert [e["rel"] for e in manifest["entries"]] == [first.name]
    result = restore_batch(batches[0])
    assert result["restored"] == [first.name]
    assert first.exists()
