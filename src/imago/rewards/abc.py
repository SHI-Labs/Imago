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

"""Interface of reward models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Union

import numpy as np
import torch
from accelerate import Accelerator
from diffusers.utils.outputs import BaseOutput
from PIL import Image

from ..hparams import RewardArguments


@dataclass
class RewardModelOutput(BaseOutput):
    """Rewards of one batch, one value per sample."""

    rewards: Union[torch.Tensor, np.ndarray, List[float]]


class PointwiseRewardModel(ABC):
    """Reward model that scores every sample on its own.

    A subclass implements ``__call__`` with the sample fields it needs as parameters; it is
    called with exactly those fields (all fields if it accepts ``**kwargs``), each as a list
    with one entry per sample. To use a custom reward, set ``reward_model`` in the config to its
    python path, e.g. ``my_package.rewards.MyReward``.

    Args:
        config: The ``rewards[]`` entry of the training config that selected this model. Keys the
            entry defines beyond the common ones are available as attributes of ``config``.
        accelerator: Accelerator of the run.
    """

    # False: images arrive as PIL images. True: as tensors of shape (C, H, W) in [0, 1].
    use_tensor_inputs: bool = False

    def __init__(self, config: RewardArguments, accelerator: Accelerator):
        self.accelerator = accelerator
        self.config = config
        self.device = accelerator.device if config.device == torch.device("cuda") else config.device
        self.dtype = config.dtype

    @abstractmethod
    def __call__(
        self,
        prompt: List[str],
        image: Union[List[Image.Image], List[torch.Tensor]],
        **kwargs,
    ) -> RewardModelOutput:
        """Compute per-sample rewards.

        Args:
            prompt: Text prompts, one per sample.
            image: Generated images, one per sample (see ``use_tensor_inputs``).
            **kwargs: Further sample fields.

        Returns:
            ``RewardModelOutput`` whose ``rewards`` has one value per sample.
        """
