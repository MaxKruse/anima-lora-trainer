"""Phase wiring in scripts/train.py: config artifact phases + checkpoint
file bookkeeping (cleanup of non-kept saves, phase-local to overall
step renumbering).

These exercise the pure helpers without a GPU.
"""

import json

from scripts.train import (
    _build_config_from_params,
    _cleanup_extra_checkpoints,
    _rename_checkpoints_to_total,
)
from scripts.validation import build_training_phases


class TestConfigPhases:
    """training_config.json records the per-phase plan."""

    def _params(self, **overrides):
        p = {
            "network_dim": 8,
            "network_alpha": 1,
            "learning_rate": 0.0002,
            "batch_size": 4,
            "max_steps": 1000,
            "total_images": 12,
            "repeats": 334,
            "repeats_auto": True,
        }
        p.update(overrides)
        return p

    def test_character_config_records_two_phases(self):
        config = _build_config_from_params(self._params(), "character")
        phases = config["phases"]
        assert [p["steps"] for p in phases] == [400, 600]
        assert phases[0]["learning_rate"] == 0.0002
        assert phases[1]["learning_rate"] == 0.0002 / 5
        assert phases[0]["init_from_previous"] is False
        assert phases[1]["init_from_previous"] is True
        # Top-level fields keep their old meaning: total budget, starting LR.
        assert config["max_steps"] == 1000
        assert config["learning_rate"] == 0.0002
        assert sum(p["steps"] for p in phases) == config["max_steps"]

    def test_style_config_records_single_phase(self):
        config = _build_config_from_params(
            self._params(max_steps=1200, learning_rate=0.0001), "style"
        )
        assert config["phases"] == [
            {"steps": 1200, "learning_rate": 0.0001, "init_from_previous": False}
        ]

    def test_phases_match_plan_function(self):
        config = _build_config_from_params(self._params(), "character")
        expected = build_training_phases("character", 4, 1000, 0.0002)
        assert config["phases"] == expected


class TestCheckpointBookkeeping:
    """Phase-local step files are cleaned and renumbered to overall steps."""

    def test_cleanup_removes_non_kept_saves(self, tmp_path):
        name = "Emiru"
        for step in range(50, 601, 50):
            (tmp_path / f"{name}-phase1-step{step:08d}.safetensors").write_bytes(b"x")
        (tmp_path / f"{name}-phase1.safetensors").write_bytes(b"x")
        (tmp_path / "unrelated.txt").write_bytes(b"x")

        _cleanup_extra_checkpoints(tmp_path, f"{name}-phase1", {100, 350, 600})

        kept = {p.name for p in tmp_path.glob("*.safetensors")}
        assert kept == {
            f"{name}-phase1-step00000100.safetensors",
            f"{name}-phase1-step00000350.safetensors",
            f"{name}-phase1-step00000600.safetensors",
            f"{name}-phase1.safetensors",
        }
        assert (tmp_path / "unrelated.txt").exists()

    def test_cleanup_ignores_state_dirs(self, tmp_path):
        name = "Emiru"
        (tmp_path / f"{name}-phase1-step00000050-state").mkdir()
        _cleanup_extra_checkpoints(tmp_path, f"{name}-phase1", {100})
        assert (tmp_path / f"{name}-phase1-step00000050-state").is_dir()

    def test_rename_shifts_phase_steps_to_total(self, tmp_path):
        name = "Emiru"
        for step in (100, 350, 600):
            (tmp_path / f"{name}-phase1-step{step:08d}.safetensors").write_bytes(b"x")

        _rename_checkpoints_to_total(tmp_path, name, f"{name}-phase1", offset=400)

        names = {p.name for p in tmp_path.glob("*.safetensors")}
        assert names == {
            f"{name}-step00000500.safetensors",
            f"{name}-step00000750.safetensors",
            f"{name}-step00001000.safetensors",
        }

    def test_final_multi_phase_renames_to_total(self, tmp_path):
        # The last phase of a multi-phase run writes to its own -phaseN
        # prefix and is renumbered to overall steps like any other phase.
        name = "Emiru"
        for step in (100, 350, 600):
            (tmp_path / f"{name}-phase2-step{step:08d}.safetensors").write_bytes(b"x")

        _rename_checkpoints_to_total(tmp_path, name, f"{name}-phase2", offset=400)

        names = {p.name for p in tmp_path.glob("*.safetensors")}
        assert names == {
            f"{name}-step00000500.safetensors",
            f"{name}-step00000750.safetensors",
            f"{name}-step00001000.safetensors",
        }

    def test_single_phase_rename_is_noop(self, tmp_path):
        name = "Emiru"
        (tmp_path / f"{name}-step00000600.safetensors").write_bytes(b"x")
        (tmp_path / f"{name}.safetensors").write_bytes(b"x")

        _rename_checkpoints_to_total(tmp_path, name, name, offset=0)

        names = {p.name for p in tmp_path.glob("*.safetensors")}
        assert names == {
            f"{name}-step00000600.safetensors",
            f"{name}.safetensors",
        }

    def test_rename_overwrites_stale_target(self, tmp_path):
        # A stale overall-numbered file from an interrupted run must not
        # block the rename (Windows os.rename does not overwrite).
        name = "Emiru"
        (tmp_path / f"{name}-phase2-step00000600.safetensors").write_bytes(b"new")
        (tmp_path / f"{name}-step00001000.safetensors").write_bytes(b"stale")

        _rename_checkpoints_to_total(tmp_path, name, f"{name}-phase2", offset=400)

        assert not (tmp_path / f"{name}-phase2-step00000600.safetensors").exists()
        assert (tmp_path / f"{name}-step00001000.safetensors").read_bytes() == b"new"

    def test_rename_skips_state_dirs_and_final_model(self, tmp_path):
        name = "Emiru"
        (tmp_path / f"{name}-phase1-step00000100-state").mkdir()
        (tmp_path / f"{name}-phase1.safetensors").write_bytes(b"x")
        (tmp_path / f"{name}-phase1-step00000100.safetensors").write_bytes(b"x")

        _rename_checkpoints_to_total(tmp_path, name, f"{name}-phase1", offset=400)

        assert (tmp_path / f"{name}-phase1-step00000100-state").is_dir()
        assert (tmp_path / f"{name}-phase1.safetensors").exists()
        assert (tmp_path / f"{name}-step00000500.safetensors").exists()
