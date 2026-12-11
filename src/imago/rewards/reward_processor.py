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

"""Compute the rewards of generated samples with the configured reward models."""

from __future__ import annotations

from typing import Dict, List

import torch
from accelerate import Accelerator

from ..samples import BaseSample
from ..utils.base import filter_kwargs, move_tensors_to_device
from ..utils.image import standardize_image_batch
from ..utils.progress import progress
from .abc import PointwiseRewardModel


class RewardProcessor:
    """Runs point-wise reward models over lists of samples.

    Args:
        accelerator: Accelerator of the run.
        reward_models: Reward models by name; each is called with ``model.config.batch_size``
            samples at a time.
        verbose: Whether the main process shows progress bars.
    """

    def __init__(
        self,
        accelerator: Accelerator,
        reward_models: Dict[str, PointwiseRewardModel],
        verbose: bool = True,
    ):
        for name, model in reward_models.items():
            if not isinstance(model, PointwiseRewardModel):
                raise TypeError(f"Reward '{name}' must be a PointwiseRewardModel instance.")
            batch_size = getattr(model.config, "batch_size", None)
            if not isinstance(batch_size, int) or batch_size <= 0:
                raise ValueError(
                    f"Invalid batch_size for reward '{name}': {batch_size}. "
                    "batch_size must be a positive integer."
                )
        self.accelerator = accelerator
        self.reward_models = reward_models
        self.verbose = verbose

    @property
    def show_progress_bar(self) -> bool:
        """Whether to show tqdm progress bars."""
        return self.verbose and self.accelerator.is_local_main_process

    def _compute_model_batch(
        self, model: PointwiseRewardModel, samples: List[BaseSample]
    ) -> torch.Tensor:
        """Score one batch of samples; returns float32 rewards on CPU."""
        # Pass the sample fields the model's __call__ declares, as lists over the batch
        accepted_fields = filter_kwargs(model.__call__, **samples[0])
        model_input = {
            key: [getattr(sample, key) for sample in samples]
            for key in accepted_fields
            if all(getattr(sample, key) is not None for sample in samples)
        }
        if "image" in model_input:
            output_type = "pt" if model.use_tensor_inputs else "pil"
            model_input["image"] = standardize_image_batch(model_input["image"], output_type)
        model_input = move_tensors_to_device(model_input, model.device)
        output = model(**model_input)
        return torch.as_tensor(
            output.rewards if hasattr(output, "rewards") else output,
            device="cpu",
            dtype=torch.float32,
        )

    def compute_rewards(self, samples: List[BaseSample]) -> Dict[str, torch.Tensor]:
        """Score all samples with every reward model.

        Each sample also gets its rewards as ``sample.extra_kwargs["rewards"] = {name: value}``.

        Returns:
            One tensor of ``len(samples)`` rewards per reward name.
        """
        results: Dict[str, torch.Tensor] = {}
        for name, model in self.reward_models.items():
            batch_size = model.config.batch_size
            rewards = [
                self._compute_model_batch(model, samples[i : i + batch_size])
                for i in progress(
                    range(0, len(samples), batch_size),
                    enabled=self.show_progress_bar,
                    desc=f"Rewards: {name}",
                )
            ]
            results[name] = torch.cat(rewards, dim=0)
        # Ranks finish their reward requests at different times.
        self.accelerator.wait_for_everyone()

        for i, sample in enumerate(samples):
            sample.extra_kwargs["rewards"] = {name: values[i] for name, values in results.items()}
        return results
