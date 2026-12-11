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

"""Map ``diffusers`` scheduler classes to their SDE counterparts."""

from typing import Dict, Type

from ..utils.registry import import_class

_SCHEDULER_REGISTRY: Dict[str, str] = {
    "DPMSolverMultistepScheduler": "imago.scheduler.dpm_solver_multistep.DPMSolverMultistepSDEScheduler",
    "FlowMatchEulerDiscreteScheduler": "imago.scheduler.flow_match_euler_discrete.FlowMatchEulerDiscreteSDEScheduler",
}


def get_sde_scheduler_class(scheduler) -> Type:
    """Return the SDE scheduler class for a ``diffusers`` scheduler instance or class.

    Raises:
        ImportError: If the scheduler class has no SDE counterpart.
    """
    class_name = (
        scheduler.__class__.__name__ if not isinstance(scheduler, type) else scheduler.__name__
    )

    if class_name not in _SCHEDULER_REGISTRY:
        raise ImportError(
            f"No SDE scheduler registered for '{class_name}'. "
            f"Registered schedulers: {list(_SCHEDULER_REGISTRY.keys())}"
        )

    return import_class(_SCHEDULER_REGISTRY[class_name])
