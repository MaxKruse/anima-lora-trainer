"""AutoLithium: two-phase self-adapting optimizer for sd-scripts.

AutoLithium runs the Akumi v3 recipe inside one optimizer: an AdamW settle
phase (warmup, then cosine decay to a near-zero floor) hands over at a fixed
fraction of the step budget to a fresh Automagic5-style detail phase at the
launch LR. The tests drive manual gradients on the CPU eager path and cover
registration, the phase schedule, the state reset, the explore LR bounds and
state round-trips.
"""

import copy
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SD_SCRIPTS = str(PROJECT_ROOT / "sd-scripts")
if _SD_SCRIPTS not in sys.path:
    sys.path.insert(0, _SD_SCRIPTS)

from library.autolithium import AutoLithium  # noqa: E402
from library.optimizer import (  # noqa: E402
    get_optimizer,
    get_scheduler_fix,
    is_self_adaptive_optimizer,
)


def _opt_args(**overrides) -> Namespace:
    """Minimal kohya args namespace for get_optimizer / get_scheduler_fix."""
    args = Namespace(
        optimizer_type="AutoLithium",
        optimizer_args=None,
        use_8bit_adam=False,
        use_lion_optimizer=False,
        fused_backward_pass=False,
        learning_rate=2e-4,
        lr_scheduler="cosine",
        max_train_steps=500,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _optimizer(p: torch.Tensor | None = None, **kw) -> tuple[AutoLithium, torch.Tensor]:
    initial = torch.zeros(16, 8) if p is None else p.clone()
    param = torch.nn.Parameter(initial)
    defaults = dict(
        lr=1e-3,
        total_steps=10,
        settle_fraction=0.5,
        warmup_fraction=0.2,
        settle_min_ratio=0.1,
        explore_lr_scale=1.0,
        max_explore_multiplier=2.0,
    )
    defaults.update(kw)
    return AutoLithium([param], **defaults), param


def _step(opt: AutoLithium, param: torch.Tensor, grad_value: float = 0.1) -> None:
    opt.zero_grad(set_to_none=True)
    param.grad = torch.full_like(param, grad_value)
    opt.step()


def _step_all(opt: AutoLithium, *params: torch.Tensor) -> None:
    opt.zero_grad(set_to_none=True)
    for param in params:
        param.grad = torch.full_like(param, 0.1)
    opt.step()


class TestRegistration:
    def test_resolves_to_autolithium(self):
        params = [torch.nn.Parameter(torch.randn(4, 4))]
        name, _args, opt = get_optimizer(_opt_args(), params)
        assert isinstance(opt, AutoLithium)
        assert name.endswith("AutoLithium")

    def test_case_insensitive(self):
        params = [torch.nn.Parameter(torch.randn(4, 4))]
        _name, _args, opt = get_optimizer(
            _opt_args(optimizer_type="autolithium"), params
        )
        assert isinstance(opt, AutoLithium)

    def test_passes_the_step_budget_as_total_steps(self):
        params = [torch.nn.Parameter(torch.randn(4, 4))]
        _name, _args, opt = get_optimizer(_opt_args(max_train_steps=800), params)
        assert opt.total_steps == 800
        assert opt.settle_steps == 480
        assert opt.explore_steps == 320

    def test_explicit_total_steps_wins(self):
        params = [torch.nn.Parameter(torch.randn(4, 4))]
        args = _opt_args(optimizer_args=["total_steps=123"])
        _name, _args, opt = get_optimizer(args, params)
        assert opt.total_steps == 123

    def test_fused_is_rejected(self):
        with pytest.raises(ValueError):
            AutoLithium(
                [torch.nn.Parameter(torch.randn(4, 4))],
                total_steps=10,
                fused=True,
            )

    def test_is_self_adaptive(self):
        assert is_self_adaptive_optimizer(_opt_args()) is True
        assert (
            is_self_adaptive_optimizer(_opt_args(optimizer_type="autolithium")) is True
        )

    def test_scheduler_guard_keeps_live_lr(self):
        params = [torch.nn.Parameter(torch.randn(4, 4))]
        _name, _args, opt = get_optimizer(_opt_args(), params)
        scheduler = get_scheduler_fix(_opt_args(), opt, 1)
        before = [group["lr"] for group in opt.param_groups]
        scheduler.step()
        assert [group["lr"] for group in opt.param_groups] == before
        assert scheduler.get_last_lr() == before


class TestSettlePhase:
    def test_initial_schedule_and_first_adamw_step(self):
        opt, p = _optimizer()
        assert opt.phase == "settle"
        assert opt.settle_steps == 5
        assert opt.explore_steps == 5
        assert opt.warmup_steps == 2
        # t=0 is the first warmup slot: peak / 2.
        assert opt.param_groups[0]["lr"] == pytest.approx(5e-4)

        _step(opt, p)
        # AdamW normalizes a constant gradient to ~1, so the update uses the
        # first schedule LR, not the launch LR.
        assert p.detach().mean().item() == pytest.approx(-5e-4, rel=1e-4)
        # The logged group LR is the slot for the next optimizer step.
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)

    def test_cosine_reaches_the_floor_then_resets(self):
        opt, p = _optimizer()
        _step(opt, p)
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)  # t=1 warmup end
        _step(opt, p)
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)  # t=2 cosine start
        _step(opt, p)
        assert opt.param_groups[0]["lr"] == pytest.approx(5.5e-4)  # t=3 midpoint
        _step(opt, p)
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-4)  # t=4 floor
        _step(opt, p)
        assert opt.phase == "explore"
        assert opt.settle_step == opt.settle_steps
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)  # explore reset

    def test_transition_clears_adamw_state(self):
        opt, p = _optimizer()
        for _ in range(4):
            _step(opt, p)
        assert "exp_avg" in opt.state[p]
        _step(opt, p)
        assert opt.phase == "explore"
        assert opt.state[p] == {}
        assert opt.param_groups[0]["max_lr"] == pytest.approx(2e-3)
        _step(opt, p)
        state = opt.state[p]
        assert "recent_move" in state
        assert state["recent_move"].dtype == torch.int8
        assert "exp_avg" not in state

    def test_multi_group_uses_each_groups_launch_lr(self):
        p1 = torch.nn.Parameter(torch.zeros(8, 4))
        p2 = torch.nn.Parameter(torch.zeros(8, 4))
        opt = AutoLithium(
            [{"params": [p1], "lr": 1e-3}, {"params": [p2], "lr": 5e-4}],
            lr=1e-3,
            total_steps=10,
            settle_fraction=0.5,
            warmup_fraction=0.0,
            settle_min_ratio=0.1,
            max_explore_multiplier=2.0,
        )
        for _ in range(5):
            _step_all(opt, p1, p2)
        assert opt.phase == "explore"
        groups = opt.param_groups
        assert groups[0]["lr"] == pytest.approx(1e-3)
        assert groups[1]["lr"] == pytest.approx(5e-4)
        assert groups[0]["max_lr"] == pytest.approx(2e-3)
        assert groups[1]["max_lr"] == pytest.approx(1e-3)


class TestExplorePhase:
    def test_aligned_gradients_grow_lr_up_to_the_cap(self):
        opt, p = _optimizer(
            total_steps=60,
            settle_fraction=0.2,
            warmup_fraction=0.0,
            max_explore_multiplier=1.5,
        )
        for _ in range(opt.settle_steps):
            _step(opt, p)
        assert opt.phase == "explore"
        reset_lr = opt.param_groups[0]["lr"]
        assert reset_lr == pytest.approx(1e-3)
        for _ in range(opt.explore_steps):
            _step(opt, p)
        assert reset_lr < opt.param_groups[0]["lr"] == pytest.approx(1.5e-3)

    def test_tiny_budget_still_runs_both_phases(self):
        opt, p = _optimizer(
            total_steps=2,
            settle_fraction=0.5,
            warmup_fraction=0.0,
        )
        assert opt.settle_steps == 1
        assert opt.explore_steps == 1
        _step(opt, p)
        assert opt.phase == "explore"
        _step(opt, p)
        assert torch.isfinite(p).all()


class TestStateRoundTrip:
    def test_settle_round_trip_continues_the_schedule(self):
        opt, p = _optimizer()
        for _ in range(2):
            _step(opt, p)
        saved_p = p.detach().clone()
        opt2, p2 = _optimizer(p=saved_p)
        # state_dict() hands out live state tensors; copy it before training
        # the original optimizer continues, as a serialized checkpoint would.
        opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
        assert opt2.phase == "settle"
        assert opt2.settle_step == opt.settle_step == 2
        assert opt2.param_groups[0]["lr"] == pytest.approx(opt.param_groups[0]["lr"])
        _step(opt, p)
        _step(opt2, p2)
        assert torch.allclose(p, p2, atol=1e-7)

    def test_explore_round_trip_keeps_adaptive_state(self):
        opt, p = _optimizer()
        for _ in range(5 + 3):
            _step(opt, p)
        assert opt.phase == "explore"
        saved_p = p.detach().clone()
        opt2, p2 = _optimizer(p=saved_p)
        opt2.load_state_dict(opt.state_dict())
        assert opt2.phase == "explore"
        assert opt2.param_groups[0]["lr"] == pytest.approx(opt.param_groups[0]["lr"])
        state = opt2.state[p2]
        assert state["recent_move"].dtype == torch.int8
        assert torch.isfinite(p2).all()


class TestValidation:
    @pytest.mark.parametrize(
        "kw",
        [
            {"total_steps": 0},
            {"settle_fraction": 0.0},
            {"settle_fraction": 1.0},
            {"warmup_fraction": -0.1},
            {"warmup_fraction": 1.1},
            {"settle_min_ratio": -0.1},
            {"settle_min_ratio": 1.1},
            {"explore_lr_scale": 0.0},
            {"max_explore_multiplier": 0.5},
            {"adam_beta1": 1.0},
            {"adam_beta2": 1.0},
            {"adam_eps": 0.0},
        ],
    )
    def test_invalid_configuration_rejected(self, kw):
        overrides = {"max_explore_multiplier": 2.0}
        overrides.update(kw)
        if overrides.get("max_explore_multiplier") == 0.5:
            overrides["explore_lr_scale"] = 1.0
        with pytest.raises(ValueError):
            AutoLithium(
                [torch.nn.Parameter(torch.randn(4, 4))],
                lr=1e-3,
                **overrides,
            )
