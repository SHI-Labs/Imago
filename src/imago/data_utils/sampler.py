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

"""Batch sampler for grouped rollouts."""

from typing import Iterator, List

import torch
from torch.utils.data import Sampler


class GroupContiguousSampler(Sampler):
    """Distributed batch sampler that yields one prompt group per batch.

    Each epoch draws ``prompts_per_epoch`` distinct prompts, the same on every rank, and gives
    each rank a contiguous block of them. A batch is one prompt repeated ``group_size`` times,
    so all rollouts of a group are produced (and later scored and normalised) on the same rank.

    The iterator never ends: after the batches of one epoch it moves on to the next epoch. The
    trainer pins the epoch with :meth:`set_epoch` before each rollout phase.

    Args:
        dataset_size: Number of prompts to draw from.
        group_size: Number of samples per prompt.
        prompts_per_epoch: Number of distinct prompts per epoch over all ranks.
        num_replicas: Number of ranks.
        rank: Index of this rank.
        seed: Base seed; epoch ``e`` is drawn with seed ``seed + e``.
    """

    def __init__(
        self,
        dataset_size: int,
        group_size: int,
        prompts_per_epoch: int,
        num_replicas: int,
        rank: int,
        seed: int = 0,
    ):
        if prompts_per_epoch > dataset_size:
            raise ValueError(
                f"prompts_per_epoch ({prompts_per_epoch}) must be <= dataset size ({dataset_size})."
            )
        if prompts_per_epoch % num_replicas != 0:
            raise ValueError(
                f"prompts_per_epoch ({prompts_per_epoch}) must be divisible by "
                f"num_replicas ({num_replicas}) for GroupContiguousSampler."
            )
        self.dataset_size = dataset_size
        self.group_size = group_size
        self.prompts_per_epoch = prompts_per_epoch
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        # Prompt groups, and therefore batches, of one rank per epoch.
        self.num_batches_per_epoch = prompts_per_epoch // num_replicas
        self.epoch = 0

    def epoch_prompts(self, epoch: int) -> List[int]:
        """Prompt indices drawn in ``epoch`` over all ranks, in group order.

        Rank ``r`` owns the slice ``[r * n, (r + 1) * n)`` with ``n = num_batches_per_epoch``.
        """
        g = torch.Generator()
        g.manual_seed(self.seed + epoch)
        indices = torch.randperm(self.dataset_size, generator=g)[: self.prompts_per_epoch].tolist()
        group_perm = torch.randperm(self.prompts_per_epoch, generator=g).tolist()
        return [indices[i] for i in group_perm]

    def __iter__(self) -> Iterator[List[int]]:
        while True:
            start = self.rank * self.num_batches_per_epoch
            for prompt_index in self.epoch_prompts(self.epoch)[
                start : start + self.num_batches_per_epoch
            ]:
                yield [prompt_index] * self.group_size
            self.epoch += 1

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch the next iterator starts from."""
        self.epoch = epoch
