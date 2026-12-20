"""Trash-backed delete batches (scripts/trash.py, docs/adr/0004).

Every destructive app operation routes through TrashBatch: files are
moved under a .trash folder with a manifest instead of being unlinked,
and restore_batch moves them back without ever overwriting.
"""

from pathlib import Path

import pytest

import scripts.trash as trash_mod
from scripts.trash import (
    MANIFEST_NAME,
    TRASH_DIRNAME,
    TrashBatch,
    read_manifest,
    restore_batch,
)


@pytest.fixture()
def tree(tmp_path):
    """A dataset-like tree: base/img/{0001.jpg, 0002.jpg, sub/0003.jpg}."""
    base = tmp_path / "datasets" / "sample"
    (base / "img" / "sub").mkdir(parents=True)
    (base / "img" / "0001.jpg").write_bytes(b"aaaa")
    (base / "img" / "0002.jpg").write_bytes(b"bb")
    (base / "img" / "sub" / "0003.jpg").write_bytes(b"cccc")
    return tmp_path / "datasets", base


def test_add_moves_file_preserving_relative_path(tree):
    datasets, base = tree
    batch = TrashBatch(datasets / TRASH_DIRNAME)
    entry = batch.add(base / "img" / "0001.jpg", base)
    assert entry.rel == "img/0001.jpg"
    assert entry.bytes == 4
    assert entry.is_dir is False
    assert not (base / "img" / "0001.jpg").exists()
    assert (batch.dir / "img" / "0001.jpg").read_bytes() == b"aaaa"


def test_add_moves_directory_tree(tree):
    datasets, base = tree
    batch = TrashBatch(datasets / TRASH_DIRNAME)
    entry = batch.add(base / "img" / "sub", base)
    assert entry.rel == "img/sub"
    assert entry.is_dir is True
    assert entry.bytes == 4  # sum of the tree's file sizes
    assert (batch.dir / "img" / "sub" / "0003.jpg").read_bytes() == b"cccc"
    assert not (base / "img" / "sub").exists()


def test_batches_land_under_the_trash_root_with_unique_names(tree):
    datasets, base = tree
    a = TrashBatch(datasets / TRASH_DIRNAME)
    b = TrashBatch(datasets / TRASH_DIRNAME)
    assert a.dir.parent == datasets / TRASH_DIRNAME
    assert b.dir.parent == datasets / TRASH_DIRNAME
    assert a.dir != b.dir
    assert a.dir.name.startswith("batch-")


def test_finish_writes_manifest_with_base_and_entries(tree):
    datasets, base = tree
    batch = TrashBatch(datasets / TRASH_DIRNAME)
    batch.add(base / "img" / "0001.jpg", base)
    batch.add(base / "img" / "sub", base)
    out = batch.finish()
    assert out == batch.dir
    manifest = read_manifest(batch.dir)
    assert manifest is not None
    # base is stored relative to the trash root's parent, so a batch
    # restores correctly even after the tree moves.
    assert manifest["base"] == "sample"
    assert [e["rel"] for e in manifest["entries"]] == ["img/0001.jpg", "img/sub"]
    assert sum(e["bytes"] for e in manifest["entries"]) == 8
    assert (batch.dir / MANIFEST_NAME).is_file()


def test_empty_batch_finish_raises_and_creates_nothing(tree):
    datasets, base = tree
    batch = TrashBatch(datasets / TRASH_DIRNAME)
    with pytest.raises(ValueError):
        batch.finish()
    assert not batch.dir.exists()
    assert not (datasets / TRASH_DIRNAME).exists()


def test_add_outside_base_is_rejected(tree):
    datasets, base = tree
    other = datasets.parent / "elsewhere"
    other.mkdir()
    victim = other / "x.jpg"
    victim.write_bytes(b"x")
    batch = TrashBatch(datasets / TRASH_DIRNAME)
    with pytest.raises(ValueError):
        batch.add(victim, base)
    assert victim.exists()  # nothing moved


def test_one_base_per_batch(tree):
    datasets, base = tree
    batch = TrashBatch(datasets / TRASH_DIRNAME)
    batch.add(base / "img" / "0001.jpg", base)
    with pytest.raises(ValueError):
        batch.add(datasets / "other" / "x.jpg", datasets / "other")


def test_restore_moves_everything_back(tree):
    datasets, base = tree
    batch = TrashBatch(datasets / TRASH_DIRNAME)
    batch.add(base / "img" / "0001.jpg", base)
    batch.add(base / "img" / "sub", base)
    batch.finish()
    result = restore_batch(batch.dir)
    assert result["restored"] == ["img/0001.jpg", "img/sub"]
    assert result["conflicts"] == []
    assert result["removed"] is True  # fully restored batch is cleaned up
    assert (base / "img" / "0001.jpg").read_bytes() == b"aaaa"
    assert (base / "img" / "sub" / "0003.jpg").read_bytes() == b"cccc"
    assert not batch.dir.exists()


def test_restore_resolves_base_from_the_manifest(tree):
    datasets, base = tree
    batch = TrashBatch(datasets / TRASH_DIRNAME)
    batch.add(base / "img" / "0002.jpg", base)
    batch.finish()
    # No explicit base: the manifest's base (relative to the trash root's
    # parent) locates the original directory.
    result = restore_batch(batch.dir)
    assert (base / "img" / "0002.jpg").read_bytes() == b"bb"
    assert result["restored"] == ["img/0002.jpg"]


def test_restore_reports_conflicts_without_overwriting(tree):
    datasets, base = tree
    batch = TrashBatch(datasets / TRASH_DIRNAME)
    batch.add(base / "img" / "0001.jpg", base)
    batch.add(base / "img" / "0002.jpg", base)
    batch.finish()
    # The user recreated one file in the meantime.
    (base / "img" / "0001.jpg").write_bytes(b"new")
    result = restore_batch(batch.dir)
    assert result["restored"] == ["img/0002.jpg"]
    assert result["conflicts"] == ["img/0001.jpg"]
    assert result["removed"] is False  # partial restore keeps the batch
    assert (base / "img" / "0001.jpg").read_bytes() == b"new"
    assert (batch.dir / "img" / "0001.jpg").exists()  # still in the trash


def test_restore_rerun_reports_already_restored(tree):
    datasets, base = tree
    batch = TrashBatch(datasets / TRASH_DIRNAME)
    batch.add(base / "img" / "0001.jpg", base)
    batch.add(base / "img" / "0002.jpg", base)
    batch.finish()
    (base / "img" / "0001.jpg").write_bytes(b"new")  # conflict keeps the batch
    first = restore_batch(batch.dir)
    assert first["restored"] == ["img/0002.jpg"]
    assert first["conflicts"] == ["img/0001.jpg"]
    # Rerun: the restored entry has no source left but its target exists.
    second = restore_batch(batch.dir)
    assert second["restored"] == []
    assert second["already"] == ["img/0002.jpg"]
    assert second["conflicts"] == ["img/0001.jpg"]


def test_read_manifest_rejects_non_batches(tmp_path):
    assert read_manifest(tmp_path / "nope") is None
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    assert read_manifest(plain) is None


def test_restore_rejects_a_non_batch(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(ValueError):
        restore_batch(plain)


def test_add_move_failure_removes_partial_dst_and_keeps_source(tree, monkeypatch):
    datasets, base = tree

    def partial_move(src, dst):
        Path(dst).write_bytes(b"part")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(trash_mod.shutil, "move", partial_move)
    batch = TrashBatch(datasets / TRASH_DIRNAME)

    with pytest.raises(OSError):
        batch.add(base / "img" / "0001.jpg", base)

    assert (base / "img" / "0001.jpg").read_bytes() == b"aaaa"
    assert not (batch.dir / "img" / "0001.jpg").exists()
    assert batch.count == 0


def test_finish_write_failure_removes_tmp_manifest(tree, monkeypatch):
    datasets, base = tree
    batch = TrashBatch(datasets / TRASH_DIRNAME)
    batch.add(base / "img" / "0001.jpg", base)

    def failing_write_text(self, data, *args, **kwargs):
        with self.open("w", encoding="utf-8") as handle:
            handle.write("partial")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_text", failing_write_text)

    with pytest.raises(OSError):
        batch.finish()

    assert not (batch.dir / MANIFEST_NAME).exists()
    assert not list(batch.dir.glob("*.tmp"))


def test_finish_replace_failure_removes_tmp_manifest(tree, monkeypatch):
    datasets, base = tree
    batch = TrashBatch(datasets / TRASH_DIRNAME)
    batch.add(base / "img" / "0001.jpg", base)

    def failing_replace(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(trash_mod.os, "replace", failing_replace)

    with pytest.raises(OSError):
        batch.finish()

    assert not (batch.dir / MANIFEST_NAME).exists()
    assert not list(batch.dir.glob("*.tmp"))
