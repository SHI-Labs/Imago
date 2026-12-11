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

"""Instantiate the reward models of a training config."""

from __future__ import annotations

from typing import Dict

from accelerate import Accelerator

from ..hparams import MultiRewardArguments
from ..utils.logger_utils import setup_logger
from .abc import PointwiseRewardModel
from .registry import get_reward_model_class

logger = setup_logger(__name__)


def load_reward_models(
    reward_args: MultiRewardArguments, accelerator: Accelerator
) -> Dict[str, PointwiseRewardModel]:
    """Instantiate every reward model listed under ``rewards`` in the config, keyed by its name.

    An entry without ``reward_model`` is skipped with a warning. Each model keeps its entry as
    ``model.config``.

    Raises:
        ImportError: If a reward model is neither a registered name nor an importable path.
    """
    models: Dict[str, PointwiseRewardModel] = {}
    for config in reward_args:
        if config.reward_model is None:
            logger.warning(f"Skipping reward '{config.name}': no reward_model specified")
            continue
        reward_model_class = get_reward_model_class(config.reward_model)
        models[config.name] = reward_model_class(config=config, accelerator=accelerator)
    return models
