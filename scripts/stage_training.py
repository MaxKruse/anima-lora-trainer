"""In-process stage boundaries for one continuous kohya training call.

All stages of a job run in a single ``AnimaNetworkTrainer.train`` invocation,
so the LoRA weights and the optimizer state stay alive across stage
boundaries. At each boundary the finished stage's LoRA is saved and, when the
next stage explicitly changed the learning rate, the optimizer's live rate is
reset to the new value (the adaptive moments / histories are kept).
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


def set_optimizer_learning_rate(optimizer: Any, learning_rate: float) -> None:
    """Set the live learning rate on every param group and its state tensors.

    The self-adapting optimizers store the adapted rate per parameter state
    (mirrored onto ``group["lr"]`` for logging); plain optimizers only use the
    group entry. Both are updated so the next step uses the new rate.
    """
    import torch

    for group in optimizer.param_groups:
        group["lr"] = learning_rate
        min_lr = group.get("min_lr", learning_rate)
        max_lr = group.get("max_lr", learning_rate)
        target = min(max(learning_rate, min_lr), max_lr)
        for param in group["params"]:
            state = optimizer.state.get(param)
            if not isinstance(state, dict):
                continue
            lr_state = state.get("lr")
            if isinstance(lr_state, torch.Tensor):
                lr_state.fill_(target)


class StageController:
    """Saves finished stage LoRAs and applies the next stage's LR override."""

    def __init__(self, stages: list[dict[str, Any]]):
        self.stages = stages
        self._completed = 0

    def on_step_end(
        self,
        trainer: Any,
        args: Any,
        accelerator: Any,
        network: Any,
        optimizer: Any,
        global_step: int,
        save_dtype: Any,
        epoch_no: int,
    ) -> None:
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
            if next_stage["learning_rate_set"]:
                set_optimizer_learning_rate(optimizer, next_stage["learning_rate"])
                logger.info(
                    "Stage %d/%d: learning rate reset to %.6g",
                    self._completed + 1,
                    len(self.stages),
                    next_stage["learning_rate"],
                )


def make_stage_trainer(stages: list[dict[str, Any]]) -> Any:
    """An AnimaNetworkTrainer that runs the stage boundary controller."""
    from anima_train_network import AnimaNetworkTrainer

    class _StageTrainer(AnimaNetworkTrainer):
        def __init__(self):
            super().__init__()
            self._stage_controller = StageController(stages)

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
            self._stage_controller.on_step_end(
                self,
                args,
                accelerator,
                network,
                optimizer,
                global_step,
                save_dtype,
                epoch_no,
            )

    return _StageTrainer()
