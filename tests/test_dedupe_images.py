"""Tests for near-duplicate image detection (dedupe_images)."""

import numpy as np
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
