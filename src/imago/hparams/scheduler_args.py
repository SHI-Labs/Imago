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

"""Scheduler arguments: the stochastic sampler that generates the rollouts."""

from dataclasses import dataclass
from typing import List, Optional

from .abc import ArgABC


@dataclass(repr=False)
class SchedulerArguments(ArgABC):
    """Settings of the SDE-DPM-Solver++ rollout sampler (the ``scheduler:`` block of a config)."""

    # Scale of the noise injected at the stochastic steps. It must be positive: the images of a
    # prompt group share their denoising prefix and differ only through this noise.
    noise_level: float = 1.0
    # Denoising steps (0-based) that may be stochastic; None means every step except the last.
    sde_steps: Optional[List[int]] = None
    # How many of `sde_steps` are stochastic in one rollout; None means all of them. A smaller
    # number selects a random subset, drawn anew every epoch from `train.seed` and the epoch.
    num_sde_steps: Optional[int] = None

    def __post_init__(self):
        if self.noise_level <= 0:
            raise ValueError(
                "noise_level must be positive so that the images of a prompt group differ, got "
                f"{self.noise_level}."
            )
