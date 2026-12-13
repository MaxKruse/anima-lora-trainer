"""Tests for the unique-frames dataset prep pipeline (unique_frames).

Regression cover for the sub-1s-clip bug: ffmpeg's fps filter yields
round(duration) frames on a 1fps timeline, so clips under ~0.5s produce no
frames at all; the zero-frame filter graph then initialises the mjpeg encoder
with default (non-full-range) params and dies with EINVAL, killing the whole
extract/materialize job. Short clips must contribute their frame 0 instead.
"""

import csv
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.unique_frames import cluster, extract, materialize

# Luminance-rule defaults, passed explicitly so the tests do not drift with
# the module constants.
LUMA = (30.0, 20.0, 60.0, 50.0)  # dark_mean, min_contrast, dim_p50, dim_contrast


def _make_gif(path: Path, duration_s: float, rate: int = 10, size: str = "800x800") -> None:
    """Synthetic animated clip via ffmpeg's lavfi input (testsrc2 animates)."""
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={rate}:duration={duration_s}",
         str(path)],
        check=True,
    )


def _bright_jpeg(path: Path, size: tuple[int, int] = (400, 400)) -> None:
    """Bright structured JPEG that passes the dark/flat/dim drop rules."""
    w, h = size
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[..., 0] = (128 + xx * 127 // w).astype(np.uint8)
    arr[..., 1] = 200
    arr[..., 2] = (60 + yy * 195 // h).astype(np.uint8)
    Image.fromarray(arr, "RGB").save(path, quality=90)


def _read_index(scratch: Path) -> list[dict]:
    with (scratch / "index.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_extract_short_clip_contributes_first_frame(tmp_path):
    """A sub-1s clip has no 1fps slot; it must still yield its frame-0 thumbnail."""
    src = tmp_path / "downloads"
    src.mkdir()
    _make_gif(src / "short.gif", 0.4)
    _bright_jpeg(src / "still.jpg", (800, 800))

    scratch = tmp_path / "scratch"
    extract(src, scratch, min_long_edge=768, thumb=384, workers=2)

    rows = {r["id"]: r for r in _read_index(scratch)}
    assert set(rows) == {"short_f001", "still_f0"}
    assert rows["short_f001"]["kind"] == "gif"
    assert rows["short_f001"]["t_s"] == "0.0"
    assert (scratch / "frames" / "short_f001.jpg").is_file()


def test_extract_long_clip_keeps_1fps_slots(tmp_path):
    """Clips of 1s+ keep the 1fps timeline: a 3s clip yields frames at t=0,1,2."""
    src = tmp_path / "downloads"
    src.mkdir()
    _make_gif(src / "long.gif", 3.0)

    scratch = tmp_path / "scratch"
    extract(src, scratch, min_long_edge=768, thumb=384, workers=2)

    rows = sorted(_read_index(scratch), key=lambda r: r["id"])
    assert [r["id"] for r in rows] == ["long_f001", "long_f002", "long_f003"]
    assert [r["t_s"] for r in rows] == ["0.0", "1.0", "2.0"]


def test_extract_writes_dataset_relative_src(tmp_path):
    """index.csv stores sources relative to the dataset root, so the scratch
    dir survives a dataset move (the config-driven dataset_dir makes moves
    a normal operation)."""
    root = tmp_path / "ds"
    src = root / "downloads" / "q"
    src.mkdir(parents=True)
    _bright_jpeg(src / "still.jpg", (800, 800))

    scratch = root / ".scratch"
    extract(src, scratch, min_long_edge=768, thumb=384, workers=2)

    rows = _read_index(scratch)
    assert Path(rows[0]["src"]) == Path("downloads") / "q" / "still.jpg"


def test_cluster_resolves_relative_src(tmp_path):
    """cluster finds still candidates through the dataset root, not the CWD."""
    root = tmp_path / "ds"
    scratch = root / ".scratch"
    (scratch / "frames").mkdir(parents=True)
    (root / "downloads").mkdir()
    _bright_jpeg(root / "downloads" / "a.jpg", (800, 800))
    with (scratch / "index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "src", "w", "h", "dur_s", "t_s"])
        w.writerow(["a_f0", "still", "downloads/a.jpg", 800, 800, 0.0, 0.0])

    cluster(scratch, 1, [8], *LUMA)

    assert (scratch / "survivors.csv").is_file()


def test_stale_absolute_src_fails_clearly(tmp_path):
    """A pre-move index.csv (absolute, now-missing paths) must fail with an
    actionable message, not a bare FileNotFoundError mid-hash."""
    scratch = tmp_path / ".scratch"
    scratch.mkdir()
    with (scratch / "index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "src", "w", "h", "dur_s", "t_s"])
        w.writerow(["x_f0", "still", str(tmp_path / "gone.jpg"), 800, 800, 0.0, 0.0])

    with pytest.raises(SystemExit, match="extract"):
        cluster(scratch, 1, [8], *LUMA)


def test_materialize_short_survivor_writes_full_res(tmp_path):
    """A sub-1s survivor materializes its frame 0 at full resolution."""
    src = tmp_path / "downloads"
    src.mkdir()
    gif = src / "short.gif"
    _make_gif(gif, 0.4)

    scratch = tmp_path / "scratch"
    frames = scratch / "frames"
    frames.mkdir(parents=True)
    # The thumbnail the cluster stage hashed (luma guard reads it).
    _bright_jpeg(frames / "short_f001.jpg", (800, 800))
    with (scratch / "index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "src", "w", "h", "dur_s", "t_s"])
        w.writerow(["short_f001", "gif", str(gif), 800, 800, 0.4, 0.0])
    with (scratch / "survivors.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id"])
        w.writerow(["short_f001"])

    out = tmp_path / "img"
    materialize(scratch, out, 2, 4, *LUMA)

    dest = out / "0001.jpg"
    assert dest.is_file()
    with Image.open(dest) as im:
        assert im.size == (800, 800)
    with (scratch / "manifest.csv").open(encoding="utf-8") as f:
        assert sum(1 for _ in csv.DictReader(f)) == 1