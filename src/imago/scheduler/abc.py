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

"""Shared rollout logic of the SDE schedulers: stochastic step selection, branch-step sampling
and the SDE-DPM-Solver++ transition."""

from typing import Any, List, Optional, Tuple, Union

import torch

from ..utils.base import to_broadcast_tensor
from ..utils.noise_schedule import noise_range_to_timestep_bounds
from .sde_dpm_solver import (
    DPMState,
    sde_dpm_solver_first_order_update,
    sde_dpm_solver_second_order_update,
)


class SDESchedulerMixin:
    """Stochastic rollouts on top of a ``diffusers`` scheduler.

    The mixin keeps the scheduler's own timestep/sigma grid and replaces its update rule with
    second-order multistep SDE-DPM-Solver++ on the steps listed in ``sde_steps``; the remaining
    steps use the same solver without noise.

    Usage:
        class MySDEScheduler(DiffusersScheduler, SDESchedulerMixin):
            def __init__(self, noise_level=1.0, sde_steps=None, num_sde_steps=None, **kwargs):
                super().__init__(**kwargs)
                self._init_sde(noise_level, sde_steps, num_sde_steps)

            def step(self, velocity, latents, step_index, branch_size=1):
                return SDESchedulerMixin.step(self, velocity, latents, step_index, branch_size)
    """

    # Provided by the diffusers scheduler
    sigmas: torch.Tensor
    timesteps: torch.Tensor
    config: Any

    def _init_sde(
        self,
        noise_level: float,
        sde_steps: Optional[Union[List[int], torch.Tensor]],
        num_sde_steps: Optional[int],
    ) -> None:
        """Store the rollout configuration.

        Args:
            noise_level: Noise scale (eta) of the stochastic steps.
            sde_steps: Step indices that may be stochastic. ``None`` means every step but the last.
            num_sde_steps: How many of ``sde_steps`` are stochastic in one rollout; when smaller
                than ``len(sde_steps)`` a random subset is used, chosen by the seed given to
                :meth:`set_seed`. ``None`` means all.
        """
        if noise_level < 0:
            raise ValueError(f"noise_level must be non-negative, got {noise_level}.")
        self.noise_level = noise_level
        self._sde_steps = (
            torch.tensor(sde_steps, dtype=torch.int64) if sde_steps is not None else None
        )
        self._num_sde_steps = num_sde_steps
        self.seed = 0
        self._sde_dpm_state: Optional[DPMState] = None

    def set_seed(self, seed: int) -> None:
        """Set the seed that selects the stochastic steps of the next rollouts."""
        self.seed = seed

    # Step selection
    @property
    def sde_steps(self) -> torch.Tensor:
        """Step indices eligible for noise injection."""
        if self._sde_steps is not None:
            return self._sde_steps
        return torch.arange(0, len(self.timesteps) - 1, dtype=torch.int64)

    @property
    def num_sde_steps(self) -> int:
        """Number of stochastic steps per rollout."""
        if self._num_sde_steps is not None:
            return self._num_sde_steps
        return len(self.sde_steps)

    @property
    def current_sde_steps(self) -> torch.Tensor:
        """Step indices that inject noise under the current seed."""
        if self.num_sde_steps >= len(self.sde_steps):
            return self.sde_steps
        generator = torch.Generator().manual_seed(self.seed)
        selected_indices = torch.randperm(len(self.sde_steps), generator=generator)[
            : self.num_sde_steps
        ]
        return self.sde_steps[selected_indices]

    def sample_branch_step(
        self,
        branch_range: Tuple[float, float],
        generator: Optional[torch.Generator] = None,
    ) -> int:
        """Sample the step at which the shared denoising prefix of a prompt group branches.

        Args:
            branch_range: Noise levels ``(t_lo, t_hi)`` (1 = pure noise, 0 = clean image); the
                branch step is drawn among the stochastic steps whose noise level lies in that
                range.
            generator: Random generator for the draw.

        Returns:
            A stochastic step index that has a successor timestep.
        """
        timestep_min, timestep_max = noise_range_to_timestep_bounds(
            float(branch_range[0]), float(branch_range[1])
        )

        active_indices = self.current_sde_steps.to(self.timesteps.device)
        valid_index_mask = (active_indices >= 0) & (active_indices < len(self.timesteps) - 1)
        active_indices = active_indices[valid_index_mask]
        active_timesteps = self.timesteps[active_indices].float()
        range_mask = (active_timesteps >= timestep_min - 1e-3) & (
            active_timesteps <= timestep_max + 1e-3
        )
        candidates = active_indices[range_mask]
        if candidates.numel() == 0:
            raise ValueError(
                f"No stochastic scheduler step lies inside branch_range={branch_range!r}. "
                "Configure sde_steps/num_sde_steps so that at least one non-final step has a "
                "noise level in the requested range."
            )

        rng_device = generator.device if generator is not None else candidates.device
        candidate_offset = torch.randint(
            candidates.numel(),
            (1,),
            generator=generator,
            device=rng_device,
        ).item()
        return int(candidates[candidate_offset].item())

    def noise_level_at(self, step_index: int) -> float:
        """Noise scale of a grid step: ``noise_level`` on the stochastic steps, 0 on the others."""
        return self.noise_level if step_index in self.current_sde_steps else 0.0

    # Transition
    def step(
        self,
        velocity: torch.Tensor,
        latents: torch.Tensor,
        step_index: int,
        branch_size: int = 1,
    ) -> torch.Tensor:
        """Take the SDE-DPM-Solver++ step from grid step ``step_index`` to the next one.

        The step continues the multistep history of the current rollout, which starts anew at
        ``step_index == 0``.

        Args:
            velocity: Velocity predicted by the model at ``latents``.
            latents: Current latents.
            step_index: Index of the current step in ``self.timesteps``.
            branch_size: When larger than 1, the single input trajectory is repeated this many
                times before the step, so that it branches into independent continuations.

        Returns:
            The next latents in float32.
        """
        step_index = int(step_index)
        if not 0 <= step_index < len(self.timesteps):
            raise ValueError(
                f"step_index must index scheduler.timesteps; got {step_index} for "
                f"{len(self.timesteps)} timesteps."
            )
        if not isinstance(branch_size, int) or branch_size < 1:
            raise ValueError(f"branch_size must be a positive integer; got {branch_size!r}.")
        if branch_size > 1:
            if latents.shape[0] != 1 or velocity.shape[0] != 1:
                raise ValueError(
                    "Branching requires a single shared input trajectory; got "
                    f"latents batch={latents.shape[0]} and velocity batch={velocity.shape[0]}."
                )
            latents = latents.repeat_interleave(branch_size, dim=0)
            velocity = velocity.repeat_interleave(branch_size, dim=0)
            if self._sde_dpm_state is not None and step_index != 0:
                self._sde_dpm_state.repeat_interleave_batch(branch_size)

        velocity = velocity.float()
        latents = latents.float()
        sigma = to_broadcast_tensor(self.sigmas[step_index], latents)

        if self._sde_dpm_state is None or step_index == 0:
            self._sde_dpm_state = DPMState(order=2)
        dpm_state = self._sde_dpm_state
        x0_pred = latents - sigma * velocity
        dpm_state.update(x0_pred)
        solver_sigmas = self.sigmas.to(torch.float64)

        if solver_sigmas[step_index] == 0:
            # Already at clean data: the update would take log(0).
            next_latents = latents
        else:
            noise_level = self.noise_level_at(step_index)
            # The first step has no history, and the second-order correction is undefined when
            # the target sigma is 0 (infinite log-SNR), so both use the first-order rule.
            final_step = step_index == len(self.timesteps) - 1 or solver_sigmas[step_index + 1] == 0
            if dpm_state.lower_order_nums < 1 or final_step:
                next_latents = sde_dpm_solver_first_order_update(
                    x0_pred, solver_sigmas, step_index, latents, eta=noise_level
                )
            else:
                next_latents = sde_dpm_solver_second_order_update(
                    dpm_state.model_outputs, solver_sigmas, step_index, latents, eta=noise_level
                )
        dpm_state.update_lower_order()
        return next_latents
