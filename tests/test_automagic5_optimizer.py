"""Automagic5 optimizer vendored into sd-scripts (library/automagic5.py).

Covers the kohya integration points, not the optimizer math itself (that is
upstream ostris/ai-toolkit code):

  * ``get_optimizer`` registration: "Automagic5" resolves to the vendored
    class, fused mode off by default (the trainer clips grads between
    backward and step, which the fused hook path bypasses - same reasoning
    as Automagic3), overridable via ``--optimizer_args fused=True``.
  * ``get_scheduler_fix`` returns the dummy scheduler for self-adapting
    optimizers, so kohya's LR scheduler cannot overwrite the adapted lr.
  * The group-lr mirror: the adapted pool lr lands on
    ``param_groups[i]["lr"]``, which is what the dummy scheduler's
    ``get_last_lr()`` (and thus kohya's TensorBoard logging) reports.

The behavior tests run a tiny CPU loop on the eager (non-Triton) path:
consistent gradients vote the lr up, a sustained sign flip votes it down.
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

from library.automagic5 import Automagic5  # noqa: E402
from library.optimizer import (  # noqa: E402
    get_optimizer,
    get_scheduler_fix,
    is_self_adaptive_optimizer,
)


def _opt_args(**overrides) -> Namespace:
    """Minimal kohya args namespace for get_optimizer / get_scheduler_fix."""
    args = Namespace(
        optimizer_type="Automagic5",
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


def _tiny_optimizer(**kw) -> Automagic5:
    # fused=False: the behavior tests drive grads manually and call step();
    # the fused path updates inside backward hooks instead.
    p = torch.nn.Parameter(torch.randn(64, 32))
    return Automagic5([p], lr=kw.pop("lr", 1e-4), fused=False, **kw)


def _run(opt: Automagic5, steps: int, sign) -> None:
    """Apply manual grads with the given per-step sign pattern, then step."""
    p = opt.param_groups[0]["params"][0]
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        p.grad = torch.full_like(p, 0.1 * sign(i))
        opt.step()


class TestRegistration:
    """get_optimizer resolves Automagic5 with kohya-safe defaults."""

    def test_resolves_to_vendored_class(self):
        params = [torch.nn.Parameter(torch.randn(4, 4))]
        name, _args, opt = get_optimizer(_opt_args(), params)
        assert isinstance(opt, Automagic5)
        assert name.endswith("Automagic5")

    def test_case_insensitive(self):
        params = [torch.nn.Parameter(torch.randn(4, 4))]
        _name, _args, opt = get_optimizer(
            _opt_args(optimizer_type="automagic5"), params
        )
        assert isinstance(opt, Automagic5)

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
        args = _opt_args(optimizer_args=["auto_pools=True"])
        _name, _args, opt = get_optimizer(args, params)
        assert opt.auto_pools is True


class TestSchedulerGuard:
    """Automagic5 is self-adaptive: it gets the dummy (logging-only) scheduler."""

    def test_automagic5_is_self_adaptive(self):
        assert is_self_adaptive_optimizer(_opt_args()) is True
        assert is_self_adaptive_optimizer(_opt_args(optimizer_type="automagic5")) is True
        # Automagic3 stays covered; unrelated optimizers are not.
        assert is_self_adaptive_optimizer(_opt_args(optimizer_type="automagic3")) is True
        assert is_self_adaptive_optimizer(_opt_args(optimizer_type="AdamW")) is False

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
    """The pooled cosine-SNR controller moves the lr; the group mirrors it."""

    def test_consistent_grads_vote_lr_up(self):
        opt = _tiny_optimizer(lr=1e-4)
        initial = opt.param_groups[0]["lr"]
        # Constant gradient: the int8 move EMA aligns with the raw grad, the
        # pooled cosine stays ~+1 and the SNR factor nudges the lr up.
        _run(opt, steps=20, sign=lambda i: 1)
        assert opt.param_groups[0]["lr"] > initial
        # Weights actually moved (update = -lr * unit-RMS update).
        assert opt.param_groups[0]["params"][0].abs().sum() < 64 * 32

    def test_sustained_sign_flip_votes_lr_down(self):
        opt = _tiny_optimizer(lr=1e-4)
        _run(opt, steps=10, sign=lambda i: 1)
        at_flip = opt.param_groups[0]["lr"]
        # The move EMA is slow (63/64): it keeps its sign for ~40 steps while
        # the grad flips, so the pooled cosine stays negative and the lr
        # falls (the SNR EMA lags a few steps before the factor drops below 1).
        _run(opt, steps=20, sign=lambda i: -1)
        assert opt.param_groups[0]["lr"] < at_flip

    def test_group_lr_mirrors_param_state(self):
        # kohya logging reads group["lr"] via the dummy scheduler; it must
        # track the controller's per-param lr tensor, not the launch value.
        opt = _tiny_optimizer(lr=1e-4)
        _run(opt, steps=20, sign=lambda i: 1)
        st_lr = opt.state[opt.param_groups[0]["params"][0]]["lr"]
        assert opt.param_groups[0]["lr"] == pytest.approx(float(st_lr))

    def test_state_dict_roundtrip_restores_adapted_lr(self):
        opt = _tiny_optimizer(lr=1e-4)
        _run(opt, steps=20, sign=lambda i: 1)
        adapted = opt.param_groups[0]["lr"]
        sd = opt.state_dict()

        p2 = torch.nn.Parameter(torch.randn(64, 32))
        opt2 = Automagic5([p2], lr=1e-3, fused=False)  # different launch lr on purpose
        opt2.load_state_dict(sd)
        assert opt2.param_groups[0]["lr"] == pytest.approx(adapted)

    def test_bf16_kahan_state_survives_roundtrip(self):
        # kohya trains bf16: the transient Kahan remainder is allocated but
        # must never be saved; the int8 move + fp32 lr state must restore.
        p = torch.nn.Parameter(torch.randn(64, 32).to(torch.bfloat16))
        opt = Automagic5([p], lr=1e-4, fused=False)
        _run(opt, steps=6, sign=lambda i: 1)
        st = opt.state[p]
        assert st["kahan_rem"] is not None  # lazily allocated on the first bf16 update
        assert st["recent_move"].dtype == torch.int8
        assert st["lr"].dtype == torch.float32
        assert torch.isfinite(p.float()).all()

        sd = opt.state_dict()
        assert all("kahan_rem" not in v for v in sd["state"].values())

        p2 = torch.nn.Parameter(torch.randn(64, 32).to(torch.bfloat16))
        opt2 = Automagic5([p2], lr=1e-3, fused=False)
        opt2.load_state_dict(sd)
        st2 = opt2.state[p2]
        assert st2["recent_move"].dtype == torch.int8
        assert st2["lr"].dtype == torch.float32
        assert "kahan_rem" not in st2
        assert opt2.param_groups[0]["lr"] == pytest.approx(opt.param_groups[0]["lr"])
        assert torch.isfinite(p2.float()).all()