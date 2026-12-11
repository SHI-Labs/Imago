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

"""Resolve the ``reward_model`` of a reward config to a class."""

from typing import Dict, Type

from ..utils.registry import resolve_registered_class

# Registered names (lower case) -> python path of the class
_REWARD_MODEL_REGISTRY: Dict[str, str] = {
    "probscore": "imago.rewards.probscore.ProbScore",
}


def get_reward_model_class(identifier: str) -> Type:
    """Return the reward model class for a registered name or a python path.

    Args:
        identifier: A registered name (case-insensitive), e.g. ``"probscore"``, or the python
            path of a class, e.g. ``"my_package.rewards.MyReward"``.

    Raises:
        ImportError: If the reward model cannot be loaded.
    """
    return resolve_registered_class(
        identifier,
        _REWARD_MODEL_REGISTRY,
        component="reward model",
        path_example="my_package.rewards.MyReward",
    )
