# Copyright 2026 Jayce-Ping
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Builds the trainer of a run: accelerator, auto-resume, model adapter."""

import os
from datetime import timedelta
from typing import Tuple

from accelerate import Accelerator, DistributedDataParallelKwargs, InitProcessGroupKwargs
from accelerate.utils import ProjectConfiguration, set_seed

from ..hparams import Arguments
from ..models.loader import load_model
from ..utils.checkpoint import (
    find_latest_checkpoint,
    find_latest_resumable_checkpoint,
    load_trainer_state,
)
from ..utils.logger_utils import setup_logger
from .trainer import ImagoTrainer

logger = setup_logger(__name__)


def _apply_auto_resume(config: Arguments) -> Tuple[int, int]:
    """Point the config at the newest checkpoint of this run when auto-resume is enabled.

    Returns:
        The epoch and the global optimizer step to continue from; ``(0, 0)`` for a fresh run.
    """
    if not config.model_args.auto_resume:
        return 0, 0
    checkpoints_dir = os.path.join(
        config.log_args.save_dir,
        str(config.log_args.run_name),
        "checkpoints",
    )
    newest = find_latest_checkpoint(checkpoints_dir)
    latest = find_latest_resumable_checkpoint(checkpoints_dir)
    if latest is None:
        if newest is not None:
            logger.warning(
                f"auto_resume ignored incomplete checkpoint directories under {checkpoints_dir}; "
                "no resumable checkpoint remains."
            )
        logger.info(
            f"auto_resume found no checkpoint-* under {checkpoints_dir}; "
            f"using configured resume_path={config.model_args.resume_path!r}."
        )
        return 0, 0
    checkpoint_path, checkpoint_epoch = latest
    if newest is not None and newest != latest:
        logger.warning(
            f"auto_resume skipped incomplete checkpoint {newest[0]} and fell back to "
            f"{checkpoint_path}."
        )
    trainer_state = load_trainer_state(checkpoint_path)
    if int(trainer_state["epoch"]) != checkpoint_epoch:
        raise ValueError(
            f"Checkpoint directory encodes epoch {checkpoint_epoch}, but trainer_state.json "
            f"encodes epoch {trainer_state['epoch']}: {checkpoint_path}"
        )
    resume_step = int(trainer_state["step"])

    # The weights the stage started from (the base model, or the configured `resume_path`) stay
    # the reference of the velocity norm regularization after a restart: remember them before
    # `resume_path` is redirected to this run's own checkpoint.
    config.model_args._auto_resumed = True
    config.model_args._initial_ref_resume_path = config.model_args.resume_path or None
    config.model_args.resume_path = checkpoint_path
    logger.info(
        f"auto_resume selected {checkpoint_path}: epoch {checkpoint_epoch}, global step "
        f"{resume_step}."
    )
    return checkpoint_epoch, resume_step


def load_trainer(config: Arguments) -> ImagoTrainer:
    """Create the accelerator and the model adapter of a run and return its trainer.

    With ``model.auto_resume`` the trainer continues from the newest checkpoint of the run.
    """
    if not config.log_args.run_name:
        raise ValueError(
            "log.run_name is required: checkpoints are written to "
            "<save_dir>/<run_name>/checkpoints and auto-resume looks for them there."
        )
    ddp_timeout_seconds = max(60, int(config.ddp_timeout))
    accelerator = Accelerator(
        # Forward passes run under bfloat16 autocast.
        mixed_precision="bf16",
        project_config=ProjectConfiguration(
            project_dir=os.path.join(config.log_args.save_dir, config.log_args.run_name),
        ),
        gradient_accumulation_steps=config.training_args.gradient_accumulation_steps,
        kwargs_handlers=[
            # Parameters that a forward pass does not use must not stall DDP's gradient sync.
            DistributedDataParallelKwargs(find_unused_parameters=True),
            InitProcessGroupKwargs(timeout=timedelta(seconds=ddp_timeout_seconds)),
        ],
    )
    logger.info(f"Using distributed process group timeout: {ddp_timeout_seconds}s")
    set_seed(config.training_args.seed, device_specific=True)

    resume_epoch, resume_step = _apply_auto_resume(config)
    adapter = load_model(config=config, accelerator=accelerator)
    trainer = ImagoTrainer(config=config, accelerator=accelerator, adapter=adapter)
    if resume_epoch > 0 or resume_step > 0:
        trainer.epoch = resume_epoch
        trainer.step = resume_step
        logger.info(
            f"auto_resume advanced trainer to epoch {resume_epoch}, global step {resume_step}."
        )
    return trainer
