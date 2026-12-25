"""In-process stage boundaries for one continuous kohya training call.

All stages of a job run in a single ``AnimaNetworkTrainer.train`` invocation,
so the LoRA weights stay alive across stage boundaries. Each stage can select
its own optimizer and (for the AdamW optimizers) learning-rate scheduler:

* the optimizer state (AdamW moments, Automagic history) carries over while
  the optimizer type stays the same; switching optimizer type starts a fresh
  optimizer;
* a stage's scheduler runs over the stage's own steps, so the scheduler is
  rebuilt at every stage boundary for the AdamW optimizers;
* self-adaptive optimizers ignore the scheduler and keep adapting their LR.
"""

import argparse
import logging
from typing import Any

from scripts.stage_plan import SCHEDULER_FIELDS, SELF_ADAPTIVE_OPTIMIZERS

logger = logging.getLogger(__name__)


class CheckpointController:
    """Saves step-named snapshots at the exact kept step positions.

    kohya's ``save_every_n_steps`` only saves on a fixed stride, and a stride
    that hits every kept position does not exist for most budgets (it
    degenerated to 1, saving a checkpoint after every step). Saving here, in
    the post-step hook, lands on the kept steps without any extra saves.
    """

    def __init__(self, keep_points: list[int] | tuple[int, ...]):
        self._keep = set(keep_points)
        self._saved: set[int] = set()

    def on_step_end(
        self,
        trainer: Any,
        args: Any,
        accelerator: Any,
        network: Any,
        global_step: int,
        save_dtype: Any,
        epoch_no: int,
    ) -> None:
        if global_step not in self._keep or global_step in self._saved:
            return
        from library import checkpoint_io

        self._saved.add(global_step)
        ckpt_name = checkpoint_io.get_step_ckpt_name(
            args, "." + args.save_model_as, global_step
        )
        trainer._save_model(
            args=args,
            accelerator=accelerator,
            save_dtype=save_dtype,
            ckpt_name=ckpt_name,
            unwrapped_nw=accelerator.unwrap_model(network),
            steps=global_step,
            epoch_no=epoch_no,
        )


def set_optimizer_learning_rate(optimizer: Any, learning_rate: float) -> None:
    """Set the live learning rate on every param group and its state tensors.

    The self-adapting optimizers store the adapted rate per parameter state
    (mirrored onto ``group["lr"]`` for logging); plain optimizers only use the
    group entry. Both are updated so the next step uses the new rate.
    """
    import torch

    raw = getattr(optimizer, "optimizer", optimizer)
    for group in raw.param_groups:
        group["lr"] = learning_rate
        min_lr = group.get("min_lr", learning_rate)
        max_lr = group.get("max_lr", learning_rate)
        target = min(max(learning_rate, min_lr), max_lr)
        if "initial_lr" in group:
            # PyTorch schedulers read initial_lr when they are rebuilt.
            group["initial_lr"] = target
        for param in group["params"]:
            state = raw.state.get(param)
            if not isinstance(state, dict):
                continue
            lr_state = state.get("lr")
            if isinstance(lr_state, torch.Tensor):
                lr_state.fill_(target)


def stage_args_for(args: Any, stage: dict[str, Any]) -> argparse.Namespace:
    """A copy of the kohya args namespace with one stage's settings applied."""
    stage_args = argparse.Namespace(**vars(args))
    stage_args.optimizer_type = stage["optimizer"]
    stage_args.learning_rate = stage["learning_rate"]
    stage_args.lr_scheduler = stage["scheduler"]
    stage_args.max_train_steps = stage["steps"]
    for field in SCHEDULER_FIELDS:
        setattr(stage_args, field, stage[field])
    return stage_args


class StageController:
    """Saves finished stage LoRAs and swaps optimizer / scheduler settings."""

    def __init__(self, stages: list[dict[str, Any]]):
        self.stages = stages
        self._completed = 0
        self._current_optimizer = stages[0]["optimizer"] if stages else None

    def on_step_end(
        self,
        trainer: Any,
        args: Any,
        accelerator: Any,
        network: Any,
        optimizer: Any,
        lr_scheduler: Any,
        global_step: int,
        save_dtype: Any,
        epoch_no: int,
    ) -> tuple[Any, Any] | None:
        replacement: tuple[Any, Any] | None = None
        # The final stage's LoRA is saved by the trainer's normal end-of-run
        # final save, so only stages before the last need a snapshot here.
        while (
            self._completed < len(self.stages) - 1
            and global_step >= self.stages[self._completed]["cumulative_step"]
        ):
            stage = self.stages[self._completed]
            trainer._save_model(
                args=args,
                accelerator=accelerator,
                save_dtype=save_dtype,
                ckpt_name=f"{stage['name']}.safetensors",
                unwrapped_nw=accelerator.unwrap_model(network),
                steps=global_step,
                epoch_no=epoch_no,
            )
            logger.info(
                "Stage %d/%d complete at step %d -> %s.safetensors",
                self._completed + 1,
                len(self.stages),
                global_step,
                stage["name"],
            )
            self._completed += 1
            next_stage = self.stages[self._completed]
            replacement = self._transition(
                args, accelerator, network, optimizer, lr_scheduler, next_stage
            )
            if replacement is not None:
                optimizer, lr_scheduler = replacement
        return replacement

    def _transition(
        self,
        args: Any,
        accelerator: Any,
        network: Any,
        optimizer: Any,
        lr_scheduler: Any,
        next_stage: dict[str, Any],
    ) -> tuple[Any, Any] | None:
        optimizer_type = next_stage["optimizer"]
        if optimizer_type != self._current_optimizer:
            new_optimizer, new_scheduler = self._build_optimizer_and_scheduler(
                args, accelerator, network, next_stage
            )
            self._current_optimizer = optimizer_type
            logger.info(
                "Stage %d/%d: optimizer -> %s (fresh optimizer state)",
                self._completed + 1,
                len(self.stages),
                optimizer_type,
            )
            return new_optimizer, new_scheduler
        if optimizer_type in SELF_ADAPTIVE_OPTIMIZERS:
            if next_stage["learning_rate_set"]:
                set_optimizer_learning_rate(optimizer, next_stage["learning_rate"])
                logger.info(
                    "Stage %d/%d: learning rate reset to %.6g",
                    self._completed + 1,
                    len(self.stages),
                    next_stage["learning_rate"],
                )
            return None
        raw_optimizer = getattr(optimizer, "optimizer", optimizer)
        set_optimizer_learning_rate(raw_optimizer, next_stage["learning_rate"])
        new_scheduler = self._build_scheduler(
            args, raw_optimizer, accelerator, next_stage
        )
        logger.info(
            "Stage %d/%d: scheduler -> %s at learning rate %.6g",
            self._completed + 1,
            len(self.stages),
            next_stage["scheduler"],
            next_stage["learning_rate"],
        )
        return optimizer, new_scheduler

    def _build_scheduler(
        self,
        args: Any,
        optimizer: Any,
        accelerator: Any,
        stage: dict[str, Any],
    ) -> Any:
        from library import optimizer as optimizer_util

        stage_args = stage_args_for(args, stage)
        scheduler = optimizer_util.get_scheduler_fix(
            stage_args, optimizer, accelerator.num_processes
        )
        return accelerator.prepare(scheduler)

    def _build_optimizer_and_scheduler(
        self,
        args: Any,
        accelerator: Any,
        network: Any,
        stage: dict[str, Any],
    ) -> tuple[Any, Any]:
        from library import optimizer as optimizer_util

        network = accelerator.unwrap_model(network)
        if hasattr(network, "prepare_optimizer_params_with_multiple_te_lrs"):
            results = network.prepare_optimizer_params_with_multiple_te_lrs(
                None, None, stage["learning_rate"]
            )
        else:
            results = network.prepare_optimizer_params(
                None, None, stage["learning_rate"]
            )
        trainable_params = results[0] if isinstance(results, tuple) else results
        stage_args = stage_args_for(args, stage)
        _, _, optimizer = optimizer_util.get_optimizer(stage_args, trainable_params)
        scheduler = optimizer_util.get_scheduler_fix(
            stage_args, optimizer, accelerator.num_processes
        )
        return accelerator.prepare(optimizer, scheduler)


def make_stage_trainer(
    stages: list[dict[str, Any]] | None,
    keep_points: list[int] | tuple[int, ...] = (),
) -> Any:
    """An AnimaNetworkTrainer with stage boundaries and checkpoint snapshots."""
    from anima_train_network import AnimaNetworkTrainer

    stages = stages or []

    class _StageTrainer(AnimaNetworkTrainer):
        def __init__(self):
            super().__init__()
            self._stage_controller = StageController(stages)
            self._checkpoint_controller = CheckpointController(keep_points)

        def get_scheduler_args(self, args):
            if not stages:
                return args
            return stage_args_for(args, self._stage_controller.stages[0])

        def on_train_step_end(
            self,
            args,
            accelerator,
            network,
            optimizer,
            lr_scheduler,
            global_step,
            save_dtype,
            epoch_no,
        ):
            self._checkpoint_controller.on_step_end(
                self, args, accelerator, network, global_step, save_dtype, epoch_no
            )
            if not stages:
                return None
            return self._stage_controller.on_step_end(
                self,
                args,
                accelerator,
                network,
                optimizer,
                lr_scheduler,
                global_step,
                save_dtype,
                epoch_no,
            )

    return _StageTrainer()
