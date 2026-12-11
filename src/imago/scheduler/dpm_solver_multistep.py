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

"""SDE rollout scheduler on the DPM-Solver++ flow grid (used by SANA)."""

from typing import List, Optional, Union

import torch
from diffusers.schedulers.scheduling_dpmsolver_multistep import DPMSolverMultistepScheduler

from .abc import SDESchedulerMixin


class DPMSolverMultistepSDEScheduler(DPMSolverMultistepScheduler, SDESchedulerMixin):
    """``DPMSolverMultistepScheduler`` (flow prediction) with SDE-DPM-Solver++ rollouts.

    Args:
        noise_level: Noise scale (eta) of the stochastic steps.
        sde_steps: Step indices that may be stochastic. ``None`` means every step but the last.
        num_sde_steps: Number of stochastic steps per rollout. ``None`` means all of ``sde_steps``.
        **kwargs: Configuration of the underlying ``DPMSolverMultistepScheduler``.
    """

    def __init__(
        self,
        noise_level: float = 0.7,
        sde_steps: Optional[Union[List[int], torch.Tensor]] = None,
        num_sde_steps: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if self.config.prediction_type != "flow_prediction":
            raise ValueError(
                "DPMSolverMultistepSDEScheduler requires prediction_type='flow_prediction', got "
                f"{self.config.prediction_type!r}."
            )
        self._init_sde(noise_level, sde_steps, num_sde_steps)

    def step(
        self,
        velocity: torch.Tensor,
        latents: torch.Tensor,
        step_index: int,
        branch_size: int = 1,
    ) -> torch.Tensor:
        """Take one SDE-DPM-Solver++ step; see :meth:`SDESchedulerMixin.step`."""
        next_latents = SDESchedulerMixin.step(self, velocity, latents, step_index, branch_size)
        # Round the sample to the precision the caller stores latents in.
        return next_latents.to(latents.dtype).float()
