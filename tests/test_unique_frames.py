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

import scripts.unique_frames as uf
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


def _materialize_setup(tmp_path, kind):
    root = tmp_path / "ds"
    scratch = root / ".scratch"
    frames = scratch / "frames"
    frames.mkdir(parents=True)
    source = root / "downloads" / ("clip.gif" if kind != "still" else "clip.jpg")
    source.parent.mkdir()
    if kind == "still":
        _bright_jpeg(source, (800, 800))
    else:
        source.write_bytes(b"clip")
        _bright_jpeg(frames / "clip_f001.jpg", (800, 800))
    with (scratch / "index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "src", "w", "h", "dur_s", "t_s"])
        w.writerow(["clip_f001", kind, str(source), 800, 800, 2.0, 0.0])
    with (scratch / "survivors.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id"])
        w.writerow(["clip_f001"])
    return scratch, root / "img", source


def _fail_save_with_enospc(monkeypatch):
    def fail(self, fp, format=None, **params):
        Path(fp).write_bytes(b"partial")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Image.Image, "save", fail)


def test_materialize_still_save_enospc_leaves_no_output_or_temps(
    tmp_path, monkeypatch
):
    scratch, out, _source = _materialize_setup(tmp_path, "still")
    out.mkdir()
    old = out / "0001.jpg"
    old.write_bytes(b"old-output")
    _fail_save_with_enospc(monkeypatch)

    with pytest.raises(OSError):
        materialize(scratch, out, 2, 4, *LUMA)

    assert old.read_bytes() == b"old-output"
    assert list(out.iterdir()) == [old]
    assert not (scratch / "manifest.csv").exists()
    assert not (scratch / "contact_sheet.png").exists()


def test_materialize_ffmpeg_failure_leaves_no_output_or_temps(
    tmp_path, monkeypatch
):
    scratch, out, _source = _materialize_setup(tmp_path, "gif")
    out.mkdir()
    old = out / "0001.jpg"
    old.write_bytes(b"old-output")

    def fail_run(cmd, *args, **kwargs):
        Path(cmd[-1]).write_bytes(b"partial")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(uf.subprocess, "run", fail_run)

    with pytest.raises(OSError):
        materialize(scratch, out, 2, 4, *LUMA)

    assert old.read_bytes() == b"old-output"
    assert list(out.iterdir()) == [old]
    assert not (scratch / "manifest.csv").exists()


def test_extract_thumbs_ffmpeg_failure_removes_partial_frames(
    tmp_path, monkeypatch
):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    other = frames_dir / "other_f001.jpg"
    other.write_bytes(b"other")

    def fail_run(cmd, *args, **kwargs):
        Path(str(cmd[-1]).replace("%03d", "001")).write_bytes(b"partial")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(uf.subprocess, "run", fail_run)

    with pytest.raises(OSError):
        uf.extract_thumbs(tmp_path / "clip.mp4", frames_dir, 384, "clip", 2.0)

    assert not list(frames_dir.glob("clip_f*.jpg"))
    assert other.read_bytes() == b"other"


def test_write_index_failure_keeps_existing_index_and_removes_temp(
    tmp_path, monkeypatch
):
    target = tmp_path / "index.csv"
    target.write_text("old-index", encoding="utf-8")

    def fail_replace(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(uf.os, "replace", fail_replace)
    rows = [{
        "id": "a", "kind": "still", "src": tmp_path / "a.jpg",
        "w": 1, "h": 1, "dur": 0.0, "t": 0.0,
    }]

    with pytest.raises(OSError):
        uf._write_index(target, rows)

    assert target.read_text(encoding="utf-8") == "old-index"
    assert list(tmp_path.iterdir()) == [target]


def test_contact_sheet_failure_keeps_old_sheet_and_removes_temp(
    tmp_path, monkeypatch
):
    out = tmp_path / "img"
    out.mkdir()
    _bright_jpeg(out / "0001.jpg", (400, 400))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    old = scratch / "contact_sheet.png"
    old.write_bytes(b"old-sheet")
    _fail_save_with_enospc(monkeypatch)

    with pytest.raises(OSError):
        uf._contact_sheet(scratch, out, [0], 4, names=["0001.jpg"])

    assert old.read_bytes() == b"old-sheet"
    assert list(scratch.iterdir()) == [old]


def test_cluster_failure_keeps_existing_survivors_csv(tmp_path, monkeypatch):
    root = tmp_path / "ds"
    scratch = root / ".scratch"
    (scratch / "frames").mkdir(parents=True)
    (root / "downloads").mkdir()
    _bright_jpeg(root / "downloads" / "a.jpg", (800, 800))
    with (scratch / "index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "src", "w", "h", "dur_s", "t_s"])
        w.writerow(["a_f0", "still", "downloads/a.jpg", 800, 800, 0.0, 0.0])
    survivors = scratch / "survivors.csv"
    survivors.write_text("old-survivors", encoding="utf-8")

    def fail_replace(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(uf.os, "replace", fail_replace)

    with pytest.raises(OSError):
        cluster(scratch, 1, [8], *LUMA)

    assert survivors.read_text(encoding="utf-8") == "old-survivors"
    assert not list(scratch.glob("*.tmp"))


def test_main_materialize_enospc_prints_clear_error(tmp_path, monkeypatch, capsys):
    scratch, out, _source = _materialize_setup(tmp_path, "still")
    _fail_save_with_enospc(monkeypatch)

    rc = uf.main(["materialize", "--scratch", str(scratch), "--out", str(out)])

    assert rc == 1
    assert "error: disk full - free space and retry" in capsys.readouterr().err
    assert not out.exists() or list(out.iterdir()) == []


# ── Cancellation (0.15) ────────────────────────────────────────────────────


def _arm_cancel(tmp_path: Path, monkeypatch, touch: bool = False) -> Path:
    """Point the script at an isolated jobs dir and return its cancel file."""
    monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ANIMA_STUDIO_JOB_ID", "prep-cancel")
    jobs = tmp_path / "data" / "jobs"
    jobs.mkdir(parents=True)
    cancel_file = jobs / "prep-cancel.cancel"
    if touch:
        cancel_file.touch()
    return cancel_file


def test_extract_cancel_before_start_leaves_no_frames_or_index(
    tmp_path, monkeypatch, capsys
):
    src = tmp_path / "downloads"
    src.mkdir()
    _bright_jpeg(src / "still.jpg", (800, 800))
    scratch = tmp_path / ".scratch"
    scratch.mkdir()
    index = scratch / "index.csv"
    index.write_text("old-index", encoding="utf-8")
    _arm_cancel(tmp_path, monkeypatch, touch=True)

    rc = uf.main(["extract", "--src", str(src), "--scratch", str(scratch)])

    assert rc == 0
    assert index.read_text(encoding="utf-8") == "old-index"
    frames = scratch / "frames"
    assert not frames.exists() or not any(frames.iterdir())
    assert "cancel requested" in capsys.readouterr().err


def test_extract_cancel_mid_run_removes_this_runs_frames(
    tmp_path, monkeypatch, capsys
):
    src = tmp_path / "downloads"
    src.mkdir()
    _make_gif(src / "a.gif", 1.0)
    _make_gif(src / "b.gif", 1.0)
    scratch = tmp_path / ".scratch"
    cancel_file = _arm_cancel(tmp_path, monkeypatch)
    real = uf.extract_thumbs
    calls = []

    def after_first(path, frames_dir, thumb, base_id, dur):
        n = real(path, frames_dir, thumb, base_id, dur)
        calls.append(base_id)
        if len(calls) == 1:
            cancel_file.touch()
        return n

    monkeypatch.setattr(uf, "extract_thumbs", after_first)

    rc = uf.main(["extract", "--src", str(src), "--scratch", str(scratch)])

    assert rc == 0
    assert not (scratch / "index.csv").exists()
    frames = scratch / "frames"
    assert not frames.exists() or not any(frames.iterdir())
    assert calls == ["a"]
    assert "cancel requested" in capsys.readouterr().err


def _cluster_setup(tmp_path: Path) -> Path:
    root = tmp_path / "ds"
    scratch = root / ".scratch"
    (scratch / "frames").mkdir(parents=True)
    (root / "downloads").mkdir()
    with (scratch / "index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "src", "w", "h", "dur_s", "t_s"])
        for name in ("a", "b", "c"):
            _bright_jpeg(root / "downloads" / f"{name}.jpg", (800, 800))
            w.writerow(
                [f"{name}_f0", "still", f"downloads/{name}.jpg", 800, 800, 0.0, 0.0]
            )
    return scratch


def test_cluster_cancel_before_start_writes_no_survivors(tmp_path, monkeypatch, capsys):
    scratch = _cluster_setup(tmp_path)
    _arm_cancel(tmp_path, monkeypatch, touch=True)

    rc = uf.main(
        ["cluster", "--scratch", str(scratch), "--target", "1", "--thresholds", "8"]
    )

    assert rc == 0
    assert not (scratch / "survivors.csv").exists()
    assert "cancel requested" in capsys.readouterr().err


def test_cluster_cancel_during_hashing_keeps_old_survivors(
    tmp_path, monkeypatch, capsys
):
    scratch = _cluster_setup(tmp_path)
    survivors = scratch / "survivors.csv"
    survivors.write_text("old-survivors", encoding="utf-8")
    cancel_file = _arm_cancel(tmp_path, monkeypatch)
    real = uf.perceptual_hash
    calls = []

    def touch_after_first(path):
        digest = real(path)
        calls.append(path)
        if len(calls) == 1:
            cancel_file.touch()
        return digest

    monkeypatch.setattr(uf, "perceptual_hash", touch_after_first)

    rc = uf.main(
        ["cluster", "--scratch", str(scratch), "--target", "1", "--thresholds", "8"]
    )

    assert rc == 0
    assert len(calls) == 1
    assert survivors.read_text(encoding="utf-8") == "old-survivors"
    assert "cancel requested" in capsys.readouterr().err


def test_cluster_cancel_during_threshold_sweep_writes_no_survivors(
    tmp_path, monkeypatch, capsys
):
    scratch = _cluster_setup(tmp_path)
    cancel_file = _arm_cancel(tmp_path, monkeypatch)
    real = uf._union_find_clusters
    calls = []

    def touch_after_first(bits, threshold):
        groups = real(bits, threshold)
        calls.append(threshold)
        if len(calls) == 1:
            cancel_file.touch()
        return groups

    monkeypatch.setattr(uf, "_union_find_clusters", touch_after_first)

    rc = uf.main(
        ["cluster", "--scratch", str(scratch), "--target", "1", "--thresholds", "8,12"]
    )

    assert rc == 0
    assert calls == [8]
    assert not (scratch / "survivors.csv").exists()
    assert "cancel requested" in capsys.readouterr().err


def _materialize_multi_setup(tmp_path: Path, count: int = 3) -> tuple[Path, Path]:
    root = tmp_path / "ds"
    scratch = root / ".scratch"
    (scratch / "frames").mkdir(parents=True)
    (root / "downloads").mkdir()
    names = [chr(ord("a") + i) for i in range(count)]
    for name in names:
        _bright_jpeg(root / "downloads" / f"{name}.jpg", (800, 800))
    with (scratch / "index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "src", "w", "h", "dur_s", "t_s"])
        for name in names:
            w.writerow(
                [f"{name}_f0", "still", f"downloads/{name}.jpg", 800, 800, 0.0, 0.0]
            )
    with (scratch / "survivors.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id"])
        for name in names:
            w.writerow([f"{name}_f0"])
    return scratch, root / "img"


def test_materialize_cancel_before_start_leaves_outputs_untouched(
    tmp_path, monkeypatch, capsys
):
    scratch, out = _materialize_multi_setup(tmp_path)
    out.mkdir()
    old = out / "0001.jpg"
    old.write_bytes(b"old-output")
    _arm_cancel(tmp_path, monkeypatch, touch=True)

    rc = uf.main(["materialize", "--scratch", str(scratch), "--out", str(out)])

    assert rc == 0
    assert list(out.iterdir()) == [old]
    assert old.read_bytes() == b"old-output"
    assert not (scratch / "manifest.csv").exists()
    assert not (scratch / "contact_sheet.png").exists()
    assert "cancel requested" in capsys.readouterr().err


def test_materialize_mid_run_cancel_removes_new_outputs_only(
    tmp_path, monkeypatch
):
    scratch, out = _materialize_multi_setup(tmp_path)
    out.mkdir()
    pre = out / "0001.jpg"
    pre.write_bytes(b"old-output")
    cancel_file = _arm_cancel(tmp_path, monkeypatch)
    real = uf._materialize_one
    calls = []

    def touch_after_second(job):
        real(job)
        calls.append(job[1].name)
        if len(calls) == 2:
            cancel_file.touch()

    monkeypatch.setattr(uf, "_materialize_one", touch_after_second)

    with pytest.raises(uf.Cancelled):
        uf.materialize(scratch, out, 1, 4, *LUMA)

    assert calls == ["0002.jpg", "0003.jpg"]
    # Existing images keep their names and contents; this run allocates the
    # next free names (0002, 0003, ...) and only removes its own outputs.
    assert pre.exists()
    assert pre.read_bytes() == b"old-output"
    assert not (out / "0002.jpg").exists()
    assert not (out / "0003.jpg").exists()
    assert not (out / "0004.jpg").exists()
    assert not [p for p in out.iterdir() if p.name.startswith(".")]
    assert not (scratch / "manifest.csv").exists()
    assert not (scratch / "contact_sheet.png").exists()


def test_materialize_cancel_after_last_job_skips_manifest(tmp_path, monkeypatch):
    scratch, out = _materialize_multi_setup(tmp_path, count=1)
    cancel_file = _arm_cancel(tmp_path, monkeypatch)
    real = uf._materialize_one

    def touch_after(job):
        real(job)
        cancel_file.touch()

    monkeypatch.setattr(uf, "_materialize_one", touch_after)

    with pytest.raises(uf.Cancelled):
        uf.materialize(scratch, out, 1, 4, *LUMA)

    assert not list(out.glob("*.jpg"))
    assert not (scratch / "manifest.csv").exists()
    assert not (scratch / "contact_sheet.png").exists()
