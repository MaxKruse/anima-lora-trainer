"""Phase wiring in scripts/train.py: config artifact phases + checkpoint
file bookkeeping (cleanup of non-kept saves, phase-local to overall
step renumbering).

These exercise the pure helpers without a GPU.
"""

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from scripts.train import (
    _build_config_from_params,
    _clear_cancel_file,
    _cleanup_extra_checkpoints,
    _plan_phases,
    _rename_checkpoints_to_total,
    _roll_phase_final,
    _stamp_output_names,
)
from scripts.validation import build_training_phases


class TestCancelFileClearing:
    """A stale cancel file from a force-killed run must not insta-cancel
    the next run with the same LoRA name (the trainer's finally-unlink is
    the only other removal path and never runs under taskkill)."""

    def test_clear_removes_existing_file(self, tmp_path):
        path = tmp_path / "My-LoRA.cancel"
        path.write_text("")
        _clear_cancel_file(path)
        assert not path.exists()

    def test_clear_tolerates_missing_file(self, tmp_path):
        _clear_cancel_file(tmp_path / "never.cancel")  # must not raise


class TestOutputNameStamping:
    """Rolled models carry the phase-suffixed output name in their metadata.

    Phase runs train under {name}-phaseN so phase-local step files cannot
    collide with overall-numbered checkpoints; the bookkeeping rolls the
    files back to clean names, and the stamp rewrites the ss_output_name
    metadata inside so it matches.
    """

    def _write(self, path, output_name):
        save_file(
            {"w": torch.zeros(4)},
            str(path),
            metadata={"ss_output_name": output_name, "ss_v2": "SDXL"},
        )

    def _meta(self, path):
        with safe_open(str(path), framework="pt") as f:
            return dict(f.metadata() or {})

    def test_phase_suffix_rewritten_to_clean_name(self, tmp_path):
        path = tmp_path / "My-LoRA.safetensors"
        self._write(path, "My-LoRA-phase2")
        _stamp_output_names(tmp_path, "My-LoRA")
        meta = self._meta(path)
        assert meta["ss_output_name"] == "My-LoRA"
        assert meta["ss_v2"] == "SDXL"  # other keys untouched
        assert load_file(str(path), device="cpu")["w"].shape == (4,)  # weights intact

    def test_clean_name_is_no_op(self, tmp_path):
        path = tmp_path / "My-LoRA.safetensors"
        self._write(path, "My-LoRA")
        _stamp_output_names(tmp_path, "My-LoRA")
        assert self._meta(path)["ss_output_name"] == "My-LoRA"

    def test_missing_metadata_is_skipped(self, tmp_path):
        path = tmp_path / "My-LoRA.safetensors"
        save_file({"w": torch.zeros(4)}, str(path))
        _stamp_output_names(tmp_path, "My-LoRA")
        assert self._meta(path) == {}

    def test_step_checkpoints_stamped_too(self, tmp_path):
        ckpt = tmp_path / "My-LoRA-step00000500.safetensors"
        self._write(ckpt, "My-LoRA-phase1")
        _stamp_output_names(tmp_path, "My-LoRA")
        assert self._meta(ckpt)["ss_output_name"] == "My-LoRA"


class TestConfigPhases:
    """training_config.json records the per-phase plan."""

    def _params(self, **overrides):
        p = {
            "network_dim": 8,
            "network_alpha": 1,
            "learning_rate": 0.0002,
            "batch_size": 4,
            "max_steps": 1000,
            "scheduler": "cosine",
            "total_images": 12,
            "repeats": 334,
            "repeats_auto": True,
        }
        p.update(overrides)
        return p

    def test_character_config_records_two_phases(self):
        config = _build_config_from_params(self._params(), "character")
        phases = config["phases"]
        assert [p["steps"] for p in phases] == [750, 250]
        assert phases[0]["learning_rate"] == 0.0002
        assert phases[1]["learning_rate"] == 0.0002 / 5
        assert phases[0]["init_from_previous"] is False
        assert phases[1]["init_from_previous"] is True
        # Top-level fields keep their old meaning: total budget, starting LR.
        assert config["max_steps"] == 1000
        assert config["learning_rate"] == 0.0002
        assert sum(p["steps"] for p in phases) == config["max_steps"]

    def test_style_config_records_two_phases(self):
        config = _build_config_from_params(
            self._params(max_steps=1200, learning_rate=0.0001), "style"
        )
        assert config["phases"] == [
            {
                "steps": 600,
                "learning_rate": 0.0001,
                "init_from_previous": False,
                "scheduler": "cosine_with_min_lr",
                "min_lr_ratio": 0.1,
            },
            {
                "steps": 600,
                "learning_rate": 0.0001 / 10,
                "init_from_previous": True,
                "scheduler": "constant",
            },
        ]

    def test_phases_match_plan_function(self):
        config = _build_config_from_params(self._params(), "character")
        expected = build_training_phases(
            "character", 4, 1000, 0.0002, self._params()["scheduler"]
        )
        assert config["phases"] == expected

    def test_config_records_vae_2d_flag(self):
        assert _build_config_from_params(self._params(), "character")["qwen_image_vae_2d"] is True
        p = self._params()
        p["qwen_image_vae_2d"] = False
        assert _build_config_from_params(p, "character")["qwen_image_vae_2d"] is False


class TestKohyaArgsVae:
    """VAE selection in _build_kohya_args: image-only 2D VAE by default."""

    @staticmethod
    def _build(params, tmp_path):
        from argparse import Namespace

        from scripts.train import _build_kohya_args

        class _Parser:
            def parse_args(self, argv=None):
                return Namespace()

        phase = {"steps": 100, "learning_rate": 0.0001, "init_from_previous": False}
        return _build_kohya_args(
            params, phase, "Name", [], _Parser(), tmp_path / "tb", None
        )

    @staticmethod
    def _params(**overrides):
        p = {
            "dataset_config": "ds.toml",
            "output_dir": "out",
            "network_dim": 8,
            "network_alpha": 1,
            "batch_size": 4,
            "optimizer": "AdamW8Bit",
            "scheduler": "cosine",
            "timestep_sampling": "sigmoid",
            "mixed_precision": "bf16",
        }
        p.update(overrides)
        return p

    def test_2d_vae_is_default(self, tmp_path):
        args = self._build(self._params(), tmp_path)
        assert args.qwen_image_vae_2d is True
        # 3D VAE tuning must not be applied to the 2D VAE: spatial chunking
        # has little effect on its peak memory and cache disabling is a no-op.
        assert getattr(args, "vae_chunk_size", None) is None
        assert getattr(args, "vae_disable_cache", None) is None

    def test_3d_vae_on_opt_out(self, tmp_path):
        args = self._build(self._params(qwen_image_vae_2d=False), tmp_path)
        assert args.qwen_image_vae_2d is False
        assert args.vae_chunk_size == 64
        assert args.vae_disable_cache is True


class TestKohyaArgsScheduler:
    """Per-phase scheduler and min LR ratio in _build_kohya_args."""

    @staticmethod
    def _build(params, tmp_path, phase):
        from argparse import Namespace

        from scripts.train import _build_kohya_args

        class _Parser:
            def parse_args(self, argv=None):
                return Namespace()

        return _build_kohya_args(
            params, phase, "Name", [], _Parser(), tmp_path / "tb", None
        )

    @staticmethod
    def _params(**overrides):
        p = {
            "dataset_config": "ds.toml",
            "output_dir": "out",
            "network_dim": 8,
            "network_alpha": 1,
            "batch_size": 4,
            "optimizer": "AdamW8Bit",
            "scheduler": "cosine",
            "timestep_sampling": "sigmoid",
            "mixed_precision": "bf16",
        }
        p.update(overrides)
        return p

    def test_phase_scheduler_overrides_global(self, tmp_path):
        phase = {
            "steps": 600,
            "learning_rate": 0.0001,
            "init_from_previous": False,
            "scheduler": "cosine_with_min_lr",
            "min_lr_ratio": 0.1,
        }
        args = self._build(self._params(), tmp_path, phase)
        assert args.lr_scheduler == "cosine_with_min_lr"
        assert args.lr_scheduler_min_lr_ratio == 0.1

    def test_constant_phase_has_no_min_lr_ratio(self, tmp_path):
        phase = {
            "steps": 600,
            "learning_rate": 1e-05,
            "init_from_previous": True,
            "scheduler": "constant",
        }
        args = self._build(self._params(), tmp_path, phase)
        assert args.lr_scheduler == "constant"
        assert getattr(args, "lr_scheduler_min_lr_ratio", None) is None

    def test_phase_without_scheduler_falls_back_to_global(self, tmp_path):
        phase = {"steps": 100, "learning_rate": 0.0001, "init_from_previous": False}
        args = self._build(self._params(scheduler="linear"), tmp_path, phase)
        assert args.lr_scheduler == "linear"


class TestPhaseIndex:
    def test_manifest_phase_is_zero_based(self):
        from scripts import train

        phase_index = getattr(train, "_phase_index", None)
        assert callable(phase_index)
        assert [phase_index(1), phase_index(2)] == [0, 1]

    def test_run_config_has_per_run_artifact(self, tmp_path):
        from scripts.train import _write_training_config

        _write_training_config(
            tmp_path, "Name-A", {"learning_rate": 0.0002}, "character"
        )

        assert (tmp_path / "Name-A_training_config.json").exists()
        assert (tmp_path / "training_config.json").exists()


class TestPlanPhases:
    """_plan_phases: the single phase-plan path shared by both run entries.

    Automagic3 keeps the type's two-phase plan (it adapts the LR within
    each phase); every optimizer shares the same plan structure.
    """

    def _params(self, **overrides):
        p = {
            "batch_size": 4,
            "learning_rate": 0.0002,
            "scheduler": "cosine",
            "optimizer": "AdamW8Bit",
        }
        p.update(overrides)
        return p

    def test_character_two_phases_with_default_optimizer(self):
        phases = _plan_phases(self._params(), "character", None, 1000)
        assert [p["steps"] for p in phases] == [750, 250]

    def test_character_two_phases_with_automagic3(self):
        phases = _plan_phases(
            self._params(optimizer="Automagic3"), "character", None, 1000
        )
        assert [p["steps"] for p in phases] == [750, 250]

    def test_optimizer_name_case_does_not_change_plan(self):
        phases = _plan_phases(
            self._params(optimizer="automagic3"), "character", None, 1000
        )
        assert [p["steps"] for p in phases] == [750, 250]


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


class TestRollPhaseFinal:
    """Phase final model is rolled into the overall checkpoint sequence.

    When the phase end coincides with a kept checkpoint position (the new
    75/25 and 50/50 splits), the step file at the phase end is already
    renamed to the overall number before the roll-over: same step, same
    weights, so the redundant phase final must be dropped, not fail on
    the name collision.
    """

    def test_roll_over_renames_when_dst_missing(self, tmp_path):
        src = tmp_path / "Name-phase1.safetensors"
        dst = tmp_path / "Name-step00000750.safetensors"
        src.write_bytes(b"final")

        result = _roll_phase_final(src, dst)

        assert result == dst
        assert dst.read_bytes() == b"final"
        assert not src.exists()

    def test_roll_over_drops_redundant_final_when_dst_exists(self, tmp_path):
        src = tmp_path / "Name-phase1.safetensors"
        dst = tmp_path / "Name-step00000750.safetensors"
        src.write_bytes(b"final")
        dst.write_bytes(b"step750")

        result = _roll_phase_final(src, dst)

        assert result == dst
        assert dst.read_bytes() == b"step750"
        assert not src.exists()

    def test_roll_over_noop_without_src(self, tmp_path):
        src = tmp_path / "Name-phase1.safetensors"
        dst = tmp_path / "Name-step00000750.safetensors"

        assert _roll_phase_final(src, dst) is None
        assert not dst.exists()
