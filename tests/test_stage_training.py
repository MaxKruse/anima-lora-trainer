"""Stage-plan wiring in scripts/train.py: CLI plan, params and boundaries."""

import json
import sys
from pathlib import Path

import pytest
import torch

_SD_SCRIPTS = str(Path(__file__).resolve().parent.parent / "sd-scripts")
if _SD_SCRIPTS not in sys.path:
    sys.path.insert(0, _SD_SCRIPTS)

from scripts.stage_plan import resolve_stages
from scripts.train import (
    _apply_stage_plan_args,
    _build_config_from_params,
    _check_plan_args,
    _parse_stage_plan,
    _run_single,
)
from scripts.stage_training import StageController, set_optimizer_learning_rate


def _args(*flags):
    from scripts.cli_args import build_parser

    return build_parser().parse_args(["--type", "character", *flags])


def _plan(*stages) -> str:
    return json.dumps({"stages": list(stages)})


class TestParseStagePlanCli:
    def test_valid_plan(self):
        stages = _parse_stage_plan(_plan({"max_steps": 400}, {"learning_rate": 0.0001}))
        assert stages == [
            {"max_steps": 400},
            {"learning_rate": 0.0001},
        ]

    def test_invalid_plan_exits_with_error(self):
        with pytest.raises(SystemExit):
            _parse_stage_plan("{oops")


class TestCheckPlanArgs:
    def test_clean_plan_passes(self):
        _check_plan_args(_args("--stage-plan", _plan({"max_steps": 400})))

    @pytest.mark.parametrize(
        "flags", [["--max-steps", "400"], ["--lr", "0.0001"], ["--learning-rate", "0.0001"]]
    )
    def test_conflicts_rejected(self, flags):
        with pytest.raises(SystemExit):
            _check_plan_args(_args("--stage-plan", _plan({}), *flags))

    def test_invalid_plan_json_rejected_early(self):
        with pytest.raises(SystemExit):
            _check_plan_args(_args("--stage-plan", "{oops"))


class TestApplyStagePlanArgs:
    def _apply(self, stages, **params):
        base = {"batch_size": 4, "learning_rate": 0.0002, "max_steps": None}
        base.update(params)
        args = _args("--stage-plan", _plan(*stages))
        return _apply_stage_plan_args(args, "character", "My-LoRA", base)

    def test_total_steps_and_output_names(self):
        params = self._apply([{"max_steps": 400}, {"max_steps": 600, "learning_rate": 0.0001}])
        assert params["max_steps"] == 1000
        assert params["learning_rate"] == 0.0002
        assert params["output_name"] == "My-LoRA_stage2"
        assert [s["name"] for s in params["stages"]] == ["My-LoRA", "My-LoRA_stage2"]
        assert [s["cumulative_step"] for s in params["stages"]] == [400, 1000]

    def test_first_stage_can_override_base_learning_rate(self):
        params = self._apply([{"max_steps": 100, "learning_rate": 0.0003}])
        assert params["learning_rate"] == 0.0003

    def test_missing_steps_use_the_type_default_budget(self):
        params = self._apply([{}, {"max_steps": 500}])
        assert params["stages"][0]["steps"] == 1000
        assert params["max_steps"] == 1500

    def test_single_stage_keeps_base_output_name(self):
        params = self._apply([{"max_steps": 400}])
        assert params["output_name"] == "My-LoRA"


class TestStageConfig:
    def test_training_config_records_each_stage_as_a_phase(self):
        params = {
            "network_dim": 8,
            "network_alpha": 1,
            "learning_rate": 0.0002,
            "batch_size": 4,
            "max_steps": 1000,
            "stages": resolve_stages(
                [{"max_steps": 400}, {"max_steps": 600, "learning_rate": 0.0001}],
                default_steps=1,
                base_learning_rate=0.0002,
            ),
            "total_images": 12,
            "repeats": 334,
        }
        config = _build_config_from_params(params, "character")
        assert config["max_steps"] == 1000
        assert config["phases"] == [
            {"steps": 400, "learning_rate": 0.0002, "init_from_previous": False, "scheduler": "constant"},
            {"steps": 600, "learning_rate": 0.0001, "init_from_previous": True, "scheduler": "constant"},
        ]

    def test_single_stage_still_records_one_phase(self):
        config = _build_config_from_params(
            {
                "network_dim": 8,
                "network_alpha": 1,
                "learning_rate": 0.0002,
                "batch_size": 4,
                "max_steps": 800,
                "total_images": 12,
                "repeats": 267,
            },
            "character",
        )
        assert config["phases"] == [
            {"steps": 800, "learning_rate": 0.0002, "init_from_previous": False, "scheduler": "constant"}
        ]


class TestSetOptimizerLearningRate:
    def test_resets_the_automagic_adaptive_lr(self):
        from library.automagic3 import Automagic3

        param = torch.nn.Parameter(torch.randn(8, 4))
        opt = Automagic3([param], lr=0.001, fused=False)
        param.grad = torch.randn_like(param)
        opt.step()
        assert opt.get_avg_learning_rate() != pytest.approx(0.0007)

        set_optimizer_learning_rate(opt, 0.0007)

        assert opt.get_avg_learning_rate() == pytest.approx(0.0007)
        assert opt.param_groups[0]["lr"] == pytest.approx(0.0007)

    def test_clamps_to_the_group_bounds(self):
        from library.automagic3 import Automagic3

        param = torch.nn.Parameter(torch.randn(8, 4))
        opt = Automagic3([param], lr=0.001, min_lr=0.0001, max_lr=0.01, fused=False)
        param.grad = torch.randn_like(param)
        opt.step()

        set_optimizer_learning_rate(opt, 0.5)

        assert opt.get_avg_learning_rate() == pytest.approx(0.01)


class _FakeTrainer:
    def __init__(self):
        self.saved = []

    def _save_model(self, **kwargs):
        self.saved.append(kwargs)


class _FakeAccelerator:
    def unwrap_model(self, network):
        return network


class TestStageController:
    def _stages(self, *specs):
        return resolve_stages(list(specs), default_steps=1, base_learning_rate=0.0002)

    def test_boundary_saves_the_finished_stage_and_resets_lr(self):
        stages = self._stages(
            {"max_steps": 10},
            {"max_steps": 10, "learning_rate": 0.0001},
            {"max_steps": 10},
        )
        for i, stage in enumerate(stages):
            stage["name"] = "LoRA" if i == 0 else f"LoRA_stage{i + 1}"
        param = torch.nn.Parameter(torch.randn(4, 4))
        opt = torch.optim.SGD([param], lr=0.0002)
        trainer = _FakeTrainer()
        controller = StageController(stages)

        controller.on_step_end(
            trainer, args=None, accelerator=_FakeAccelerator(), network=object(),
            optimizer=opt, global_step=10, save_dtype=None, epoch_no=0,
        )
        assert [c["ckpt_name"] for c in trainer.saved] == ["LoRA.safetensors"]
        assert opt.param_groups[0]["lr"] == pytest.approx(0.0001)

    def test_inherited_lr_does_not_reset(self):
        stages = self._stages({"max_steps": 10}, {"max_steps": 10})
        stages[0]["name"] = "LoRA"
        stages[1]["name"] = "LoRA_stage2"
        param = torch.nn.Parameter(torch.randn(4, 4))
        opt = torch.optim.SGD([param], lr=0.0002)
        trainer = _FakeTrainer()
        controller = StageController(stages)

        controller.on_step_end(
            trainer, args=None, accelerator=_FakeAccelerator(), network=object(),
            optimizer=opt, global_step=10, save_dtype=None, epoch_no=0,
        )
        assert [c["ckpt_name"] for c in trainer.saved] == ["LoRA.safetensors"]
        assert opt.param_groups[0]["lr"] == pytest.approx(0.0002)

    def test_final_boundary_does_not_save_a_snapshot(self):
        stages = self._stages({"max_steps": 10})
        stages[0]["name"] = "LoRA"
        trainer = _FakeTrainer()
        controller = StageController(stages)

        controller.on_step_end(
            trainer, args=None, accelerator=_FakeAccelerator(), network=object(),
            optimizer=None, global_step=10, save_dtype=None, epoch_no=0,
        )
        assert trainer.saved == []

    def test_non_boundary_step_does_nothing(self):
        stages = self._stages({"max_steps": 10}, {"max_steps": 10})
        stages[0]["name"] = "LoRA"
        stages[1]["name"] = "LoRA_stage2"
        trainer = _FakeTrainer()
        controller = StageController(stages)

        controller.on_step_end(
            trainer, args=None, accelerator=_FakeAccelerator(), network=object(),
            optimizer=None, global_step=5, save_dtype=None, epoch_no=0,
        )
        assert trainer.saved == []


class TestRunSingleStages:
    def _params(self):
        stages = resolve_stages(
            [{"max_steps": 10}, {"max_steps": 10}],
            default_steps=1,
            base_learning_rate=0.0002,
        )
        for i, stage in enumerate(stages):
            stage["name"] = "LoRA" if i == 0 else f"LoRA_stage{i + 1}"
        return {
            "batch_size": 4,
            "max_steps": 20,
            "learning_rate": 0.0002,
            "optimizer": "Automagic3",
            "training_type": "character",
            "stages": stages,
            "output_name": "LoRA_stage2",
        }

    def test_completed_stages_are_copied_to_the_output_dir(self, tmp_path, monkeypatch):
        from scripts import train

        monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path / "data"))
        img_dir = tmp_path / "img"
        img_dir.mkdir()
        out_dir = tmp_path / "out"

        def fake_run(params, work_dir, job_id):
            work_dir.mkdir(parents=True, exist_ok=True)
            (work_dir / "LoRA.safetensors").write_bytes(b"stage1")
            (work_dir / "LoRA_stage2.safetensors").write_bytes(b"stage2")
            return {"status": "completed", "exit_code": 0, "metrics_steps": [], "metrics_loss": [], "metrics_lr": []}

        monkeypatch.setattr(train, "run_single_training", fake_run)
        _run_single(object(), img_dir, out_dir, "LoRA", "character", self._params())

        assert (out_dir / "LoRA.safetensors").read_bytes() == b"stage1"
        assert (out_dir / "LoRA_stage2.safetensors").read_bytes() == b"stage2"
        assert (out_dir / "training_config.json").is_file()

    def test_failed_job_keeps_completed_stage_outputs(self, tmp_path, monkeypatch):
        from scripts import train

        monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path / "data"))
        img_dir = tmp_path / "img"
        img_dir.mkdir()
        out_dir = tmp_path / "out"

        def fake_run(params, work_dir, job_id):
            work_dir.mkdir(parents=True, exist_ok=True)
            (work_dir / "LoRA.safetensors").write_bytes(b"stage1")
            return {"status": "failed", "exit_code": 1, "metrics_steps": [], "metrics_loss": [], "metrics_lr": []}

        monkeypatch.setattr(train, "run_single_training", fake_run)
        with pytest.raises(SystemExit):
            _run_single(object(), img_dir, out_dir, "LoRA", "character", self._params())

        assert (out_dir / "LoRA.safetensors").read_bytes() == b"stage1"
        assert not (out_dir / "LoRA_stage2.safetensors").exists()
