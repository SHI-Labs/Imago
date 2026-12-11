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

"""EMA decay schedule: a callable mapping the update step to the decay rate."""

from typing import Callable

DecayFn = Callable[[int], float]


def piecewise_linear_decay(
    flat_steps: int = 0, ramp_rate: float = 0.001, max_decay: float = 0.5
) -> DecayFn:
    """Return a decay that is flat at zero, then ramps linearly, then holds.

    ``decay(t) = 0`` for ``t < flat_steps`` and ``min((t - flat_steps) * ramp_rate, max_decay)``
    afterwards.
    """
    assert flat_steps >= 0
    assert ramp_rate >= 0
    assert 0.0 <= max_decay <= 1.0

    def _decay(step: int) -> float:
        if step < flat_steps:
            return 0.0
        return min((step - flat_steps) * ramp_rate, max_decay)

    return _decay
