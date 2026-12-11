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

"""SDE rollout scheduler on the flow-matching Euler grid (used by FLUX.2, Z-Image and
ERNIE-Image)."""

from typing import List, Optional, Union

import numpy as np
import torch
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import retrieve_timesteps
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)

from .abc import SDESchedulerMixin


def calculate_shift(
    image_seq_len: int,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> float:
    """Resolution-dependent timestep shift ``mu``, linear in the image sequence length."""
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    mu = image_seq_len * m + b
    return mu


def set_scheduler_timesteps(
    scheduler: FlowMatchEulerDiscreteScheduler,
    num_inference_steps: int,
    seq_len: Optional[int] = None,
    sigmas: Optional[Union[List[float], np.ndarray]] = None,
    device: Optional[Union[str, torch.device]] = None,
    mu: Optional[float] = None,
) -> torch.Tensor:
    """Set the scheduler's timestep grid and return the timesteps.

    Args:
        scheduler: Scheduler to configure.
        num_inference_steps: Number of denoising steps.
        seq_len: Image sequence length used to derive ``mu`` when ``mu`` is not given.
        sigmas: Unshifted sigma grid. Defaults to ``linspace(1, 0, num_inference_steps)``.
        device: Device of the timesteps.
        mu: Timestep shift. Defaults to :func:`calculate_shift` of ``seq_len``.
    """
    sigmas = np.linspace(1.0, 0.0, num_inference_steps) if sigmas is None else sigmas
    if mu is None:
        assert seq_len is not None, "`seq_len` must be provided if `mu` is not given."
        mu = calculate_shift(
            seq_len,
            scheduler.config.get("base_image_seq_len", 256),
            scheduler.config.get("max_image_seq_len", 4096),
            scheduler.config.get("base_shift", 0.5),
            scheduler.config.get("max_shift", 1.15),
        )
    timesteps, num_inference_steps = retrieve_timesteps(
        scheduler,
        num_inference_steps,
        device,
        sigmas=sigmas,
        mu=mu,
    )
    return timesteps


class FlowMatchEulerDiscreteSDEScheduler(FlowMatchEulerDiscreteScheduler, SDESchedulerMixin):
    """``FlowMatchEulerDiscreteScheduler`` with SDE-DPM-Solver++ rollouts.

    Args:
        noise_level: Noise scale (eta) of the stochastic steps.
        sde_steps: Step indices that may be stochastic. ``None`` means every step but the last.
        num_sde_steps: Number of stochastic steps per rollout. ``None`` means all of ``sde_steps``.
        **kwargs: Configuration of the underlying ``FlowMatchEulerDiscreteScheduler``.
    """

    def __init__(
        self,
        noise_level: float = 0.7,
        sde_steps: Optional[Union[List[int], torch.Tensor]] = None,
        num_sde_steps: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._init_sde(noise_level, sde_steps, num_sde_steps)

    def step(
        self,
        velocity: torch.Tensor,
        latents: torch.Tensor,
        step_index: int,
        branch_size: int = 1,
    ) -> torch.Tensor:
        """Take one SDE-DPM-Solver++ step; see :meth:`SDESchedulerMixin.step`."""
        return SDESchedulerMixin.step(self, velocity, latents, step_index, branch_size)
