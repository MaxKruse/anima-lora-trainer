"""Single-run config, kohya argument, and checkpoint helpers."""

import json
import sys

from scripts import train
from scripts.train import (
    _build_config_from_params,
    _clear_cancel_file,
    _cleanup_extra_checkpoints,
    _write_training_config,
)
from scripts.validation import build_training_phases


class TestCancelFileClearing:
    def test_clear_removes_existing_file(self, tmp_path):
        path = tmp_path / "My-LoRA.cancel"
        path.write_text("")
        _clear_cancel_file(path)
        assert not path.exists()

    def test_clear_tolerates_missing_file(self, tmp_path):
        _clear_cancel_file(tmp_path / "never.cancel")


class TestConfigPhases:
    def _params(self, **overrides):
        p = {
            "network_dim": 8,
            "network_alpha": 1,
            "learning_rate": 0.0002,
            "batch_size": 4,
            "max_steps": 800,
            "scheduler": "constant",
            "total_images": 12,
            "repeats": 267,
            "repeats_auto": True,
        }
        p.update(overrides)
        return p

    def test_character_config_records_one_phase(self):
        config = _build_config_from_params(self._params(), "character")
        assert config["phases"] == [
            {
                "steps": 800,
                "learning_rate": 0.0002,
                "init_from_previous": False,
                "scheduler": "constant",
            }
        ]
        assert config["max_steps"] == 800
        assert config["learning_rate"] == 0.0002

    def test_style_config_records_one_phase(self):
        config = _build_config_from_params(
            self._params(max_steps=1400, learning_rate=0.0001), "style"
        )
        assert [p["steps"] for p in config["phases"]] == [1400]
        assert config["phases"][0]["learning_rate"] == 0.0001

    def test_phases_match_plan_function(self):
        config = _build_config_from_params(self._params(), "character")
        assert config["phases"] == build_training_phases("character", 4, 800, 0.0002)

    def test_config_records_vae_2d_flag(self):
        assert _build_config_from_params(self._params(), "character")["qwen_image_vae_2d"] is True
        p = self._params()
        p["qwen_image_vae_2d"] = False
        assert _build_config_from_params(p, "character")["qwen_image_vae_2d"] is False


class TestKohyaArgsVae:
    @staticmethod
    def _build(params, tmp_path):
        from argparse import Namespace

        from scripts.train import _build_kohya_args

        class _Parser:
            def parse_args(self, argv=None):
                return Namespace()

        phase = {
            "steps": 100,
            "learning_rate": 0.0001,
            "scheduler": "constant",
            "init_from_previous": False,
        }
        return _build_kohya_args(params, phase, "Name", _Parser(), tmp_path / "tb")

    @staticmethod
    def _params(**overrides):
        p = {
            "dataset_config": "ds.toml",
            "output_dir": "out",
            "network_dim": 8,
            "network_alpha": 1,
            "batch_size": 4,
            "optimizer": "Automagic3",
            "scheduler": "constant",
            "timestep_sampling": "sigmoid",
            "mixed_precision": "bf16",
        }
        p.update(overrides)
        return p

    def test_2d_vae_is_default(self, tmp_path):
        args = self._build(self._params(), tmp_path)
        assert args.qwen_image_vae_2d is True
        assert getattr(args, "vae_chunk_size", None) is None
        assert getattr(args, "vae_disable_cache", None) is None
        assert args.lr_scheduler == "constant"
        assert args.save_every_n_steps is None

    def test_3d_vae_on_opt_out(self, tmp_path):
        args = self._build(self._params(qwen_image_vae_2d=False), tmp_path)
        assert args.qwen_image_vae_2d is False
        assert args.vae_chunk_size == 64
        assert args.vae_disable_cache is True


def test_run_config_has_per_run_artifact(tmp_path):
    _write_training_config(tmp_path, "Name-A", {"learning_rate": 0.0002}, "character")
    assert (tmp_path / "Name-A_training_config.json").exists()
    assert (tmp_path / "training_config.json").exists()
    for name in ("Name-A_training_config.json", "training_config.json"):
        config = json.loads((tmp_path / name).read_text(encoding="utf-8"))
        assert config["schema_version"] == 1
        assert config["lora_name"] == "Name-A"
        assert config["training_type"] == "character"


def test_job_manifest_has_schema_version(tmp_path, monkeypatch):
    img = tmp_path / "dataset" / "img"
    img.mkdir(parents=True)
    (img / "a.jpg").write_bytes(b"not-a-real-image")
    out = tmp_path / "dataset" / "out" / ".work"
    monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path / "data"))
    # Stop before kohya loads: the manifest is written before training starts.
    monkeypatch.setitem(sys.modules, "anima_train_network", None)
    params = {
        "training_images": str(img),
        "output_dir": str(out),
        "batch_size": 4,
        "max_steps": 1,
        "learning_rate": 0.0002,
        "training_type": "character",
        "lora_name": "Name-A",
        "rebalance_buckets": False,
    }

    train.run_single_training(params, out, "Name-A")

    manifest = json.loads((out / "job_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1


class TestCheckpointBookkeeping:
    def test_cleanup_removes_non_kept_saves(self, tmp_path):
        name = "Emiru"
        for step in range(50, 601, 50):
            (tmp_path / f"{name}-step{step:08d}.safetensors").write_bytes(b"x")
        (tmp_path / f"{name}.safetensors").write_bytes(b"x")
        (tmp_path / "unrelated.txt").write_bytes(b"x")

        _cleanup_extra_checkpoints(tmp_path, name, {100, 350, 600})

        kept = {p.name for p in tmp_path.glob("*.safetensors")}
        assert kept == {
            f"{name}-step00000100.safetensors",
            f"{name}-step00000350.safetensors",
            f"{name}-step00000600.safetensors",
            f"{name}.safetensors",
        }
        assert (tmp_path / "unrelated.txt").exists()

    def test_cleanup_ignores_state_dirs(self, tmp_path):
        name = "Emiru"
        (tmp_path / f"{name}-step00000050-state").mkdir()
        _cleanup_extra_checkpoints(tmp_path, name, {100})
        assert (tmp_path / f"{name}-step00000050-state").is_dir()
