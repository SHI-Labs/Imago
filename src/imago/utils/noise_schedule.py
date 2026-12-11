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

"""Conversions between scheduler timesteps and noise levels.

Timesteps are on the scheduler scale ``[0, 1000]``; the noise level ``t = timestep / 1000`` is the
sigma of the flow-matching path ``x_t = (1 - t) x_0 + t * noise`` (1 = pure noise, 0 = clean image).
"""

from typing import Tuple

import torch

TIMESTEP_MAX = 1000.0


def flow_match_sigma(timestep: torch.Tensor) -> torch.Tensor:
    """Map a timestep in ``[0, 1000]`` to the noise level (sigma) in ``[0, 1]``."""
    return (timestep / TIMESTEP_MAX).clamp(0.0, 1.0)


def noise_range_to_timestep_bounds(t_lo: float, t_hi: float) -> Tuple[float, float]:
    """Timestep bounds ``(timestep_min, timestep_max)`` of the noise levels ``[t_lo, t_hi]``."""
    return TIMESTEP_MAX * t_lo, TIMESTEP_MAX * t_hi
