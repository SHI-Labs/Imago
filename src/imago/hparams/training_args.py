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

"""Training arguments: rollout, objective and optimisation settings of one stage."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, List, Literal, Optional, Tuple, Union

from ..utils.dist import get_world_size
from ..utils.logger_utils import setup_logger
from .abc import ArgABC, normalize_resolution

logger = setup_logger(__name__, rank_zero_only=True)


def _as_clip_range(value: Union[float, Tuple[float, float]]) -> Tuple[float, float]:
    """Return ``(low, high)``; a scalar ``c`` means ``(-|c|, |c|)``."""
    if not isinstance(value, (tuple, list)):
        return (-abs(value), abs(value))
    if not value[0] < value[1]:
        raise ValueError(f"adv_clip_range must be (low, high) with low < high, got {value}.")
    return (value[0], value[1])


def _as_branch_range(value: Tuple[float, float]) -> Tuple[float, float]:
    """Return the noise-level range ``(t_lo, t_hi)`` after checking ``0 <= t_lo < t_hi <= 1``."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"branch_range must be [t_lo, t_hi], got {value!r}.")
    result = (float(value[0]), float(value[1]))
    if not 0.0 <= result[0] < result[1] <= 1.0:
        raise ValueError(f"branch_range must satisfy 0 <= t_lo < t_hi <= 1, got {result}.")
    return result


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_index(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_dave_schedule(
    dave_scale: List[float],
    dave_steps: List[int],
    dave_blocks: Optional[List[int]],
) -> List[float]:
    """Check the DAVE schedule and return ``dave_scale`` as floats.

    The model adapters pair ``dave_scale`` with ``sorted(dave_steps)``; entries that do not line
    up would be dropped silently, so they are rejected here.
    """
    if not isinstance(dave_steps, (list, tuple)) or not all(_is_index(s) for s in dave_steps):
        raise ValueError(f"dave_steps must be a list of step indices; got {dave_steps!r}.")
    if list(dave_steps) != sorted(set(dave_steps)):
        raise ValueError(f"dave_steps must be strictly increasing; got {dave_steps!r}.")
    if dave_blocks is not None and not (
        isinstance(dave_blocks, (list, tuple)) and all(_is_index(block) for block in dave_blocks)
    ):
        raise ValueError(
            f"dave_blocks must be a list of block indices or null; got {dave_blocks!r}."
        )
    if not isinstance(dave_scale, (list, tuple)) or not all(
        _is_finite_number(value) for value in dave_scale
    ):
        raise ValueError(f"dave_scale must be a list of finite numbers; got {dave_scale!r}.")
    if len(dave_scale) != len(dave_steps):
        raise ValueError(
            "dave_scale needs one scale per dave_steps entry; got "
            f"{len(dave_scale)} scales for {len(dave_steps)} steps."
        )
    return [float(value) for value in dave_scale]


@dataclass(repr=False)
class TrainingArguments(ArgABC):
    """Settings of one training stage (the ``train:`` block of a config).

    One epoch generates the rollouts of ``prompts_per_epoch`` prompts and, with the default
    ``gradient_accumulation_steps``, takes one optimizer step on them.

    The fields are also offered as keyword arguments to the model adapter (prompt encoding and
    rollout), which picks the names it knows.
    """

    # --- Rollouts ---

    # Image size in pixels: an int, or (height, width).
    resolution: Union[int, Tuple[int, int], List[int]] = 512
    # Denoising steps of a rollout.
    num_inference_steps: int = 10
    # Maximum prompt length in tokens; None uses the default of the model's text encoder
    # (300 for SANA, 512 for FLUX.2-Klein and Z-Image). ERNIE-Image ignores it: its prompts
    # are only truncated at the tokenizer's own limit.
    max_sequence_length: Optional[int] = None
    # Images per prompt. The images of one prompt form a group: they share a denoising prefix
    # and their rewards are compared with each other.
    group_size: int = 12
    # Prompts per epoch, summed over all processes. Rounded up when the process count or the
    # batch size does not divide it (see `_resolve_batch_geometry`).
    prompts_per_epoch: int = 8
    # Tree sampling: the step at which the images of a prompt branch from their shared prefix
    # is drawn among the denoising steps whose noise level t lies in [t_lo, t_hi]
    # (1 = pure noise, 0 = clean image).
    branch_range: Tuple[float, float] = (0.5, 1.0)
    # DAVE: at the denoising steps `dave_steps`, the token-mean of the features of the
    # transformer blocks `dave_blocks` (None: all blocks) is scaled by the matching entry of
    # `dave_scale` (1 leaves the features unchanged, 0 removes their mean).
    dave_scale: List[float] = field(default_factory=lambda: [0.5])
    dave_steps: List[int] = field(default_factory=lambda: [0])
    dave_blocks: Optional[List[int]] = None
    # Precision in which rollout latents are stored: "bf16", "fp16", "fp32", or None for the
    # precision the model produced them in.
    latent_storage_dtype: Optional[Literal["bf16", "fp16", "fp32"]] = "fp16"
    # Move the samples of a rollout to the CPU until their micro-batch is trained on. Bounds
    # the GPU memory held by an epoch of rollouts at the cost of one transfer per sample.
    offload_samples_to_cpu: bool = False

    # --- Objective ---

    # Advantages are clipped to this range before they scale the regression target.
    adv_clip_range: Tuple[float, float] = (-5.0, 5.0)
    # Weight of the velocity norm regularization, which keeps the norm of the predicted
    # velocity close to that of the weights the stage started from. 0 disables it.
    norm_reg_beta: float = 0.0

    # --- Optimisation ---

    # Images per training micro-batch on each process.
    per_device_batch_size: int = 1
    # Micro-batches accumulated per optimizer step: "auto" accumulates all micro-batches of an
    # epoch, i.e. one optimizer step per epoch whatever the number of processes; an integer
    # sets the number directly.
    gradient_accumulation_steps: Union[int, Literal["auto"]] = "auto"
    learning_rate: float = 1e-5
    adam_betas: Tuple[float, float] = (0.9, 0.999)
    adam_weight_decay: float = 1e-4
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    enable_gradient_checkpointing: bool = False
    # Number of epochs (rollout + update) of the stage. None or a negative value trains until
    # interrupted.
    max_epochs: Optional[int] = None
    seed: int = 42

    # --- EMA of the trained weights (the policy that generates the rollouts) ---

    # Upper bound of the decay: `decay(epoch) = min((epoch - flat_steps) * ramp_rate, ema_decay)`,
    # and 0 during the first `flat_steps` epochs.
    ema_decay: float = 0.5
    flat_steps: int = 0
    ramp_rate: float = 0.001
    # The EMA is updated every this many epochs.
    ema_update_interval: int = 1
    ema_device: Literal["cpu", "cuda"] = "cuda"
    # Device holding the frozen copy of the stage's initial weights (the regularizer's reference).
    ref_param_device: Literal["cpu", "cuda"] = "cuda"

    # --- Logging ---

    # Log sample images of the rollouts every N epochs; 0 never. Scalars are logged every epoch.
    sample_log_freq: int = 1

    # --- Derived in `__post_init__` (not config options) ---

    height: int = field(init=False)
    width: int = field(init=False)
    # Prompt groups each process rolls out per epoch.
    num_batches_per_epoch: int = field(init=False)

    def __post_init__(self):
        self.height, self.width = normalize_resolution(self.resolution)
        self.branch_range = _as_branch_range(self.branch_range)
        self.adv_clip_range = _as_clip_range(self.adv_clip_range)
        self.adam_betas = (self.adam_betas[0], self.adam_betas[1])
        self.dave_scale = _validate_dave_schedule(
            self.dave_scale, self.dave_steps, self.dave_blocks
        )

        if self.group_size < 2:
            raise ValueError(
                "group_size must be at least 2: the images of a prompt are compared with each "
                f"other, got {self.group_size}."
            )
        if self.ema_decay <= 0:
            raise ValueError(
                "Rollouts are generated by the EMA of the trained weights, so ema_decay must be "
                f"positive, got {self.ema_decay}."
            )
        self._resolve_batch_geometry(get_world_size())

    def _resolve_batch_geometry(self, world_size: int) -> None:
        """Align the prompts per epoch with the process count and derive the loop sizes.

        Each process generates whole prompt groups and trains on micro-batches of
        ``per_device_batch_size`` images. ``prompts_per_epoch`` is therefore rounded up until
        every process gets the same number of groups and the images of an epoch fill whole
        micro-batches on every process.
        """
        auto = self.gradient_accumulation_steps == "auto"
        images_per_iteration = world_size * self.per_device_batch_size
        step = images_per_iteration // math.gcd(self.group_size, images_per_iteration)
        step = math.lcm(step, world_size)
        aligned = ((self.prompts_per_epoch + step - 1) // step) * step
        if aligned != self.prompts_per_epoch:
            logger.warning(
                f"prompts_per_epoch raised from {self.prompts_per_epoch} to {aligned}, the next "
                f"multiple of {step}, so that {world_size} process(es) get equal numbers of "
                f"prompt groups (group_size {self.group_size}) and whole micro-batches of "
                f"{self.per_device_batch_size} images."
            )
            self.prompts_per_epoch = aligned

        self.num_batches_per_epoch = self.prompts_per_epoch // world_size
        if auto:
            images_per_process = self.num_batches_per_epoch * self.group_size
            self.gradient_accumulation_steps = images_per_process // self.per_device_batch_size
        else:
            self.gradient_accumulation_steps = int(self.gradient_accumulation_steps)
            if self.gradient_accumulation_steps < 1:
                raise ValueError(
                    "gradient_accumulation_steps must be >= 1 or 'auto', got "
                    f"{self.gradient_accumulation_steps}."
                )
        logger.info(
            f"Batch geometry for {world_size} process(es): {self.num_batches_per_epoch} prompt "
            f"group(s) per process and epoch, gradient_accumulation_steps="
            f"{self.gradient_accumulation_steps} ({'auto' if auto else 'as configured'})."
        )
