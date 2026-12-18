"""Automagic3 optimizer vendored into sd-scripts (library/automagic3.py).

Covers the kohya integration points, not the optimizer math itself (that is
upstream ostris/ai-toolkit code):

  * ``get_optimizer`` registration: "Automagic3" resolves to the vendored
    class, fused mode off by default (the trainer clips grads between
    backward and step, which the fused hook path bypasses), overridable via
    ``--optimizer_args fused=True``.
  * ``get_scheduler_fix`` returns the dummy scheduler for self-adapting
    optimizers, so kohya's LR scheduler cannot overwrite the adapted lr.
  * The group-lr mirror: the adapted lr lands on ``param_groups[i]["lr"]``,
    which is what the dummy scheduler's ``get_last_lr()`` (and thus kohya's
    TensorBoard logging) reports.

The behavior tests run a tiny CPU loop: consistent gradient signs vote the
lr up, alternating signs (the overshoot signature) vote it down.
"""

import sys
from argparse import Namespace
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SD_SCRIPTS = str(PROJECT_ROOT / "sd-scripts")
if _SD_SCRIPTS not in sys.path:
    sys.path.insert(0, _SD_SCRIPTS)

from library.automagic3 import Automagic3  # noqa: E402
from library.optimizer import get_optimizer, get_scheduler_fix  # noqa: E402


def _opt_args(**overrides) -> Namespace:
    """Minimal kohya args namespace for get_optimizer / get_scheduler_fix."""
    args = Namespace(
        optimizer_type="Automagic3",
        optimizer_args=None,
        use_8bit_adam=False,
        use_lion_optimizer=False,
        fused_backward_pass=False,
        learning_rate=1e-4,
        lr_scheduler="cosine",
    )
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


def _tiny_optimizer(**kw) -> Automagic3:
    # fused=False: the behavior tests drive grads manually and call step();
    # the fused path updates inside backward hooks instead.
    p = torch.nn.Parameter(torch.randn(64, 32))
    return Automagic3([p], lr=kw.pop("lr", 1e-4), fused=False, **kw)


def _run(opt: Automagic3, steps: int, sign) -> None:
    """Apply manual grads with the given per-step sign pattern, then step."""
    p = opt.param_groups[0]["params"][0]
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        p.grad = torch.full_like(p, 0.1 * sign(i))
        opt.step()


class TestRegistration:
    """get_optimizer resolves Automagic3 with kohya-safe defaults."""

    def test_resolves_to_vendored_class(self):
        params = [torch.nn.Parameter(torch.randn(4, 4))]
        name, _args, opt = get_optimizer(_opt_args(), params)
        assert isinstance(opt, Automagic3)
        assert name.endswith("Automagic3")

    def test_case_insensitive(self):
        params = [torch.nn.Parameter(torch.randn(4, 4))]
        _name, _args, opt = get_optimizer(_opt_args(optimizer_type="automagic3"), params)
        assert isinstance(opt, Automagic3)

    def test_fused_off_by_default(self):
        # The trainer clips grads and skips nan steps between backward and
        # step(); the fused backward-hook path bypasses both.
        params = [torch.nn.Parameter(torch.randn(4, 4))]
        _name, _args, opt = get_optimizer(_opt_args(), params)
        assert opt.fused is False

    def test_fused_overridable_via_optimizer_args(self):
        params = [torch.nn.Parameter(torch.randn(4, 4))]
        args = _opt_args(optimizer_args=["fused=True"])
        _name, _args, opt = get_optimizer(args, params)
        assert opt.fused is True

    def test_optimizer_kwargs_passed_through(self):
        params = [torch.nn.Parameter(torch.randn(4, 4))]
        args = _opt_args(optimizer_args=["polarity_history=4"])
        _name, _args, opt = get_optimizer(args, params)
        assert opt.param_groups[0]["polarity_history"] == 4


class TestSchedulerGuard:
    """Self-adapting optimizers get the dummy (logging-only) scheduler."""

    def test_dummy_scheduler_keeps_adapted_lr(self):
        opt = _tiny_optimizer()
        sched = get_scheduler_fix(_opt_args(), opt, 1)
        # Not a real torch scheduler: step() must not touch the lr.
        before = [g["lr"] for g in opt.param_groups]
        sched.step()
        assert [g["lr"] for g in opt.param_groups] == before
        assert sched.get_last_lr() == before

    def test_dummy_scheduler_reports_live_lr(self):
        opt = _tiny_optimizer()
        sched = get_scheduler_fix(_opt_args(), opt, 1)
        opt.param_groups[0]["lr"] = 3e-4  # what the controller would write
        assert sched.get_last_lr() == [3e-4]


class TestAdaptation:
    """The polarity controller moves the lr, and the group mirrors it."""

    def test_consistent_signs_vote_lr_up(self):
        opt = _tiny_optimizer(lr=1e-4)
        initial = opt.param_groups[0]["lr"]
        # H=8 default: the controller gates until 8 signs are stored, then
        # all-agreeing windows vote "step too small" -> lr rises.
        _run(opt, steps=14, sign=lambda i: 1)
        adapted = opt.param_groups[0]["lr"]
        assert adapted > initial
        # Weights actually moved (update = -lr * rsqrt-scaled grad < 0).
        assert opt.param_groups[0]["params"][0].abs().sum() < 64 * 32

    def test_alternating_signs_vote_lr_down(self):
        opt = _tiny_optimizer(lr=1e-4)
        initial = opt.param_groups[0]["lr"]
        _run(opt, steps=14, sign=lambda i: 1 if i % 2 == 0 else -1)
        assert opt.param_groups[0]["lr"] < initial

    def test_group_lr_mirrors_param_state(self):
        # kohya logging reads group["lr"] via the dummy scheduler; it must
        # track the controller's per-param lr tensor, not the launch value.
        opt = _tiny_optimizer(lr=1e-4)
        _run(opt, steps=14, sign=lambda i: 1)
        st_lr = opt.state[opt.param_groups[0]["params"][0]]["lr"]
        assert opt.param_groups[0]["lr"] == pytest.approx(float(st_lr))

    def test_state_dict_roundtrip_restores_adapted_lr(self):
        opt = _tiny_optimizer(lr=1e-4)
        _run(opt, steps=14, sign=lambda i: 1)
        adapted = opt.param_groups[0]["lr"]
        sd = opt.state_dict()

        p2 = torch.nn.Parameter(torch.randn(64, 32))
        opt2 = Automagic3([p2], lr=1e-3, fused=False)  # different launch lr on purpose
        opt2.load_state_dict(sd)
        assert opt2.param_groups[0]["lr"] == pytest.approx(adapted)