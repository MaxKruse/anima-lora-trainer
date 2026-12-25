"""Stage-plan wiring in scripts/train.py: CLI plan, params and boundaries."""

import json
import sys
from argparse import Namespace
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
from scripts.stage_training import (
    CheckpointController,
    StageController,
    make_stage_trainer,
    set_optimizer_learning_rate,
)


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
        base = {
            "batch_size": 4,
            "learning_rate": 0.0002,
            "max_steps": None,
            "optimizer": "Automagic3",
            "scheduler": "constant",
        }
        base.update(params)
        args = _args("--stage-plan", _plan(*stages))
        return _apply_stage_plan_args(args, "character", "My-LoRA", base)

    def test_total_steps_and_output_names(self):
        params = self._apply([{"max_steps": 400}, {"max_steps": 600, "learning_rate": 0.0001}])
        assert params["max_steps"] == 1000
        assert params["learning_rate"] == 0.0002
        assert params["output_name"] == "My-LoRA"
        assert [s["name"] for s in params["stages"]] == ["My-LoRA_stage1", "My-LoRA"]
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
        assert [(p["steps"], p["learning_rate"], p["optimizer"], p["scheduler"]) for p in config["phases"]] == [
            (400, 0.0002, "Automagic3", "constant"),
            (600, 0.0001, "Automagic3", "constant"),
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
    num_processes = 1

    def unwrap_model(self, network):
        return network

    def prepare(self, *objs):
        return objs if len(objs) > 1 else objs[0]


class _FakeNetwork:
    def __init__(self):
        self.param = torch.nn.Parameter(torch.randn(4, 4))

    def parameters(self):
        return [self.param]

    def prepare_optimizer_params(self, text_encoder_lr, unet_lr, default_lr=None):
        return [{"params": [self.param]}]


def _stage_args(**overrides):
    args = Namespace(
        optimizer_type="Automagic3",
        optimizer_args=None,
        use_8bit_adam=False,
        use_lion_optimizer=False,
        fused_backward_pass=False,
        learning_rate=0.0002,
        lr_scheduler="constant",
        max_train_steps=20,
        lr_warmup_steps=0,
        lr_decay_steps=0,
        lr_scheduler_num_cycles=1,
        lr_scheduler_power=1.0,
        lr_scheduler_timescale=None,
        lr_scheduler_min_lr_ratio=None,
        lr_scheduler_args=None,
        lr_scheduler_type="",
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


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
            stage["name"] = "LoRA" if i == len(stages) - 1 else f"LoRA_stage{i + 1}"
        param = torch.nn.Parameter(torch.randn(4, 4))
        opt = torch.optim.SGD([param], lr=0.0002)
        trainer = _FakeTrainer()
        controller = StageController(stages)

        controller.on_step_end(
            trainer, args=None, accelerator=_FakeAccelerator(), network=object(),
            optimizer=opt, lr_scheduler=None, global_step=10, save_dtype=None, epoch_no=0,
        )
        assert [c["ckpt_name"] for c in trainer.saved] == ["LoRA_stage1.safetensors"]
        assert opt.param_groups[0]["lr"] == pytest.approx(0.0001)

    def test_inherited_lr_does_not_reset(self):
        stages = self._stages({"max_steps": 10}, {"max_steps": 10})
        stages[0]["name"] = "LoRA_stage1"
        stages[1]["name"] = "LoRA"
        param = torch.nn.Parameter(torch.randn(4, 4))
        opt = torch.optim.SGD([param], lr=0.0002)
        trainer = _FakeTrainer()
        controller = StageController(stages)

        controller.on_step_end(
            trainer, args=None, accelerator=_FakeAccelerator(), network=object(),
            optimizer=opt, lr_scheduler=None, global_step=10, save_dtype=None, epoch_no=0,
        )
        assert [c["ckpt_name"] for c in trainer.saved] == ["LoRA_stage1.safetensors"]
        assert opt.param_groups[0]["lr"] == pytest.approx(0.0002)

    def test_final_boundary_does_not_save_a_snapshot(self):
        stages = self._stages({"max_steps": 10})
        stages[0]["name"] = "LoRA"
        trainer = _FakeTrainer()
        controller = StageController(stages)

        controller.on_step_end(
            trainer, args=None, accelerator=_FakeAccelerator(), network=object(),
            optimizer=None, lr_scheduler=None, global_step=10, save_dtype=None, epoch_no=0,
        )
        assert trainer.saved == []

    def test_non_boundary_step_does_nothing(self):
        stages = self._stages({"max_steps": 10}, {"max_steps": 10})
        stages[0]["name"] = "LoRA_stage1"
        stages[1]["name"] = "LoRA"
        trainer = _FakeTrainer()
        controller = StageController(stages)

        controller.on_step_end(
            trainer, args=None, accelerator=_FakeAccelerator(), network=object(),
            optimizer=None, lr_scheduler=None, global_step=5, save_dtype=None, epoch_no=0,
        )
        assert trainer.saved == []

    def test_switching_optimizer_builds_a_new_optimizer_and_scheduler(self):
        stages = self._stages(
            {"max_steps": 10, "optimizer": "automagic3"},
            {"max_steps": 10, "optimizer": "adamw", "scheduler": "cosine"},
        )
        stages[0]["name"] = "LoRA_stage1"
        stages[1]["name"] = "LoRA"
        network = _FakeNetwork()
        old_opt = torch.optim.SGD([network.param], lr=0.0002)
        trainer = _FakeTrainer()
        controller = StageController(stages)

        result = controller.on_step_end(
            trainer, args=_stage_args(), accelerator=_FakeAccelerator(), network=network,
            optimizer=old_opt, lr_scheduler=None, global_step=10, save_dtype=None, epoch_no=0,
        )

        assert result is not None
        new_opt, new_sched = result
        assert isinstance(new_opt, torch.optim.AdamW)
        assert new_opt is not old_opt
        assert new_opt.param_groups[0]["lr"] == pytest.approx(0.0002)
        assert type(new_sched).__name__ == "LambdaLR"

    def test_same_adamw_keeps_state_but_restarts_the_stage_scheduler(self):
        stages = self._stages(
            {"max_steps": 10, "optimizer": "adamw", "scheduler": "constant"},
            {
                "max_steps": 10,
                "optimizer": "adamw",
                "scheduler": "cosine",
                "learning_rate": 0.0001,
                "lr_warmup_steps": 0,
            },
        )
        stages[0]["name"] = "LoRA_stage1"
        stages[1]["name"] = "LoRA"
        network = _FakeNetwork()
        opt = torch.optim.AdamW([network.param], lr=0.0002)
        network.param.grad = torch.randn_like(network.param)
        opt.step()
        old_sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
        trainer = _FakeTrainer()
        controller = StageController(stages)

        result = controller.on_step_end(
            trainer, args=_stage_args(), accelerator=_FakeAccelerator(), network=network,
            optimizer=opt, lr_scheduler=old_sched, global_step=10, save_dtype=None, epoch_no=0,
        )

        assert result is not None
        new_opt, new_sched = result
        assert new_opt is opt
        assert new_opt.state
        assert new_sched is not old_sched
        assert opt.param_groups[0]["lr"] == pytest.approx(0.0001)

    def test_automagic_switch_from_same_type_keeps_scheduler(self):
        stages = self._stages(
            {"max_steps": 10, "optimizer": "automagic3"},
            {"max_steps": 10, "optimizer": "automagic3"},
        )
        stages[0]["name"] = "LoRA_stage1"
        stages[1]["name"] = "LoRA"
        opt = torch.optim.SGD([torch.nn.Parameter(torch.randn(2, 2))], lr=0.0002)
        trainer = _FakeTrainer()
        controller = StageController(stages)

        result = controller.on_step_end(
            trainer, args=_stage_args(), accelerator=_FakeAccelerator(),
            network=_FakeNetwork(), optimizer=opt, lr_scheduler=None,
            global_step=10, save_dtype=None, epoch_no=0,
        )
        assert result is None


class TestCheckpointController:
    def test_saves_exactly_at_the_kept_steps(self):
        args = Namespace(output_name="Name", save_model_as="safetensors")
        trainer = _FakeTrainer()
        controller = CheckpointController([2, 5])

        for step in range(1, 6):
            controller.on_step_end(
                trainer, args=args, accelerator=_FakeAccelerator(), network=object(),
                global_step=step, save_dtype=None, epoch_no=0,
            )

        assert [c["ckpt_name"] for c in trainer.saved] == [
            "Name-step00000002.safetensors",
            "Name-step00000005.safetensors",
        ]
        assert [c["steps"] for c in trainer.saved] == [2, 5]

    def test_a_kept_step_is_saved_once(self):
        args = Namespace(output_name="Name", save_model_as="safetensors")
        trainer = _FakeTrainer()
        controller = CheckpointController([2])
        for _ in range(2):
            controller.on_step_end(
                trainer, args=args, accelerator=_FakeAccelerator(), network=object(),
                global_step=2, save_dtype=None, epoch_no=0,
            )

        assert [c["ckpt_name"] for c in trainer.saved] == ["Name-step00000002.safetensors"]


class TestTrainerHook:
    def _make_trainer(self, monkeypatch, stages, keep_points):
        import types

        class _Base:
            def __init__(self):
                self.saved = []

            def _save_model(self, **kwargs):
                self.saved.append(kwargs)

        monkeypatch.setitem(
            sys.modules,
            "anima_train_network",
            types.SimpleNamespace(AnimaNetworkTrainer=_Base),
        )
        return make_stage_trainer(stages, keep_points)

    def test_checkpoints_are_saved_without_stages(self, monkeypatch):
        trainer = self._make_trainer(monkeypatch, [], [2])
        args = Namespace(output_name="Name", save_model_as="safetensors")
        for step in (1, 2):
            trainer.on_train_step_end(
                args=args, accelerator=_FakeAccelerator(), network=object(),
                optimizer=None, lr_scheduler=None, global_step=step,
                save_dtype=None, epoch_no=0,
            )

        assert [c["ckpt_name"] for c in trainer.saved] == [
            "Name-step00000002.safetensors"
        ]
        assert trainer.get_scheduler_args(args) is args

    def test_stage_snapshot_and_step_checkpoint_both_save(self, monkeypatch):
        stages = resolve_stages(
            [{"max_steps": 2}, {"max_steps": 2}],
            default_steps=1,
            base_learning_rate=0.0002,
        )
        stages[0]["name"] = "LoRA_stage1"
        stages[1]["name"] = "LoRA"
        trainer = self._make_trainer(monkeypatch, stages, [2])
        args = Namespace(
            output_name="LoRA",
            save_model_as="safetensors",
            optimizer_type="Automagic3",
            optimizer_args=None,
            use_8bit_adam=False,
            use_lion_optimizer=False,
            fused_backward_pass=False,
            learning_rate=0.0002,
            lr_scheduler="constant",
            max_train_steps=4,
            lr_warmup_steps=0,
            lr_decay_steps=0,
            lr_scheduler_num_cycles=1,
            lr_scheduler_power=1.0,
            lr_scheduler_timescale=None,
            lr_scheduler_min_lr_ratio=None,
            lr_scheduler_args=None,
            lr_scheduler_type="",
        )
        trainer.on_train_step_end(
            args=args, accelerator=_FakeAccelerator(), network=object(),
            optimizer=None, lr_scheduler=None, global_step=2,
            save_dtype=None, epoch_no=0,
        )

        assert [c["ckpt_name"] for c in trainer.saved] == [
            "LoRA-step00000002.safetensors",
            "LoRA_stage1.safetensors",
        ]


class TestRunSingleStages:
    def _params(self):
        stages = resolve_stages(
            [{"max_steps": 10}, {"max_steps": 10}],
            default_steps=1,
            base_learning_rate=0.0002,
        )
        for i, stage in enumerate(stages):
            stage["name"] = "LoRA" if i == len(stages) - 1 else f"LoRA_stage{i + 1}"
        return {
            "batch_size": 4,
            "max_steps": 20,
            "learning_rate": 0.0002,
            "optimizer": "Automagic3",
            "training_type": "character",
            "stages": stages,
            "output_name": "LoRA",
        }

    def test_completed_stages_are_copied_to_the_output_dir(self, tmp_path, monkeypatch):
        from scripts import train

        monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path / "data"))
        img_dir = tmp_path / "img"
        img_dir.mkdir()
        out_dir = tmp_path / "out"

        def fake_run(params, work_dir, job_id):
            work_dir.mkdir(parents=True, exist_ok=True)
            (work_dir / "LoRA_stage1.safetensors").write_bytes(b"stage1")
            (work_dir / "LoRA.safetensors").write_bytes(b"stage2")
            return {"status": "completed", "exit_code": 0, "metrics_steps": [], "metrics_loss": [], "metrics_lr": []}

        monkeypatch.setattr(train, "run_single_training", fake_run)
        _run_single(object(), img_dir, out_dir, "LoRA", "character", self._params())

        assert (out_dir / "LoRA_stage1.safetensors").read_bytes() == b"stage1"
        assert (out_dir / "LoRA.safetensors").read_bytes() == b"stage2"
        assert (out_dir / "training_config.json").is_file()

    def test_failed_job_keeps_completed_stage_outputs(self, tmp_path, monkeypatch):
        from scripts import train

        monkeypatch.setenv("ANIMA_DATA_DIR", str(tmp_path / "data"))
        img_dir = tmp_path / "img"
        img_dir.mkdir()
        out_dir = tmp_path / "out"

        def fake_run(params, work_dir, job_id):
            work_dir.mkdir(parents=True, exist_ok=True)
            (work_dir / "LoRA_stage1.safetensors").write_bytes(b"stage1")
            return {"status": "failed", "exit_code": 1, "metrics_steps": [], "metrics_loss": [], "metrics_lr": []}

        monkeypatch.setattr(train, "run_single_training", fake_run)
        with pytest.raises(SystemExit):
            _run_single(object(), img_dir, out_dir, "LoRA", "character", self._params())

        assert (out_dir / "LoRA_stage1.safetensors").read_bytes() == b"stage1"
        assert not (out_dir / "LoRA.safetensors").exists()
