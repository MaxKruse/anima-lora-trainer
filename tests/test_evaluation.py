"""Tests for shared LoRA discovery in scripts.evaluation.

discover_all_loras must live in the evaluation module (used by both the
standalone --evaluate runner and post-training evaluation) and handle
the three output layouts: flat files, .work/ single-run, and per-perm
subdirectories.
"""

from pathlib import Path

from scripts.evaluation import discover_all_loras


def _lora(d: Path, name: str) -> Path:
    p = d / f"{name}.safetensors"
    p.write_bytes(b"")
    return p


def test_discovers_top_level_loras(tmp_path: Path):
    a = _lora(tmp_path, "alpha")
    b = _lora(tmp_path, "beta")

    found = discover_all_loras(tmp_path)

    assert found == [(a, "alpha"), (b, "beta")]


def test_discovers_work_subdir(tmp_path: Path):
    work = tmp_path / ".work"
    work.mkdir()
    _lora(work, "alpha-step00000400")

    found = discover_all_loras(tmp_path)

    assert [label for _, label in found] == ["alpha-step00000400"]


def test_discovers_perm_subdirs_with_label(tmp_path: Path):
    perm = tmp_path / "p1"
    perm.mkdir()
    _lora(perm, "alpha")

    found = discover_all_loras(tmp_path)

    assert [label for _, label in found] == ["p1/alpha"]


def test_top_level_copy_deduped_against_work(tmp_path: Path):
    """A top-level copy of a .work/ LoRA is redundant; keep the .work file."""
    work = tmp_path / ".work"
    work.mkdir()
    _lora(work, "alpha")
    _lora(tmp_path, "alpha")

    found = discover_all_loras(tmp_path)

    assert [label for _, label in found] == ["alpha"]
    assert found[0][0].parent.name == ".work"


def test_ignores_samples_dir(tmp_path: Path):
    samples = tmp_path / "samples"
    samples.mkdir()
    _lora(samples, "not-a-lora")

    assert discover_all_loras(tmp_path) == []
