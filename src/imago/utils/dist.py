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

"""Distributed helpers: world size and metric reductions over all ranks."""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List

import numpy as np
import torch
import torch.distributed as dist
from accelerate import Accelerator


def _is_distributed() -> bool:
    """Whether ``torch.distributed`` is available and initialized."""
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    """Number of distributed processes according to the environment, or 1 if it is not set.

    Checks ``WORLD_SIZE`` (PyTorch / Accelerate), ``OMPI_COMM_WORLD_SIZE`` (OpenMPI) and
    ``PMI_SIZE`` (Intel MPI / Slurm), in that order.
    """
    if "WORLD_SIZE" in os.environ:
        return int(os.environ["WORLD_SIZE"])
    if "OMPI_COMM_WORLD_SIZE" in os.environ:
        return int(os.environ["OMPI_COMM_WORLD_SIZE"])
    if "PMI_SIZE" in os.environ:
        return int(os.environ["PMI_SIZE"])
    return 1


def global_zero_std_ratio(
    accelerator: Accelerator,
    rewards: np.ndarray,
    group_indices: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Fraction of groups, over all ranks, whose reward standard deviation is below ``eps``.

    Args:
        accelerator: Accelerator of the run.
        rewards: Rewards of this rank, shape ``(N,)``.
        group_indices: Group index of each reward.
        eps: Threshold below which a group's standard deviation counts as zero.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    unique_groups = np.unique(group_indices)
    zero_std_count = sum(1 for gid in unique_groups if np.std(rewards[group_indices == gid]) < eps)
    n_groups = len(unique_groups)
    t = torch.tensor(
        [float(zero_std_count), float(n_groups)],
        device=accelerator.device,
        dtype=torch.float64,
    )
    t = accelerator.reduce(t, reduction="sum")
    denom = t[1].item()
    if denom < 1:
        return 0.0
    return t[0].item() / denom


def global_tensor_stats_batch(
    accelerator: Accelerator,
    tensors: Dict[str, torch.Tensor],
) -> Dict[str, Dict[str, float]]:
    """Min, max, mean and std of several per-sample tensors over all ranks.

    All tensors are reduced together with three all-reduce calls: ``(count, sum, sum_sq)`` of
    every tensor in one SUM, the local minima in one MIN and the local maxima in one MAX.
    Every rank must pass the same set of names.

    Args:
        accelerator: Accelerator of the run.
        tensors: Name -> 1-D tensor of this rank's values.

    Returns:
        ``{name: {"min": ..., "max": ..., "mean": ..., "std": ...}}``.
    """
    if not tensors:
        return {}

    # Sorted so that the packed slots line up across ranks
    keys = sorted(tensors)

    sum_triples: List[float] = []
    local_mins: List[float] = []
    local_maxes: List[float] = []

    for key in keys:
        x = tensors[key].detach().float()
        count = float(x.numel())
        if count == 0:
            sum_triples.extend([0.0, 0.0, 0.0])
            local_mins.append(float("inf"))
            local_maxes.append(float("-inf"))
        else:
            sum_triples.extend([count, float(x.sum()), float((x**2).sum())])
            local_mins.append(float(x.min()))
            local_maxes.append(float(x.max()))

    device = accelerator.device

    packed_sum = torch.tensor(sum_triples, device=device, dtype=torch.float64)
    packed_sum = accelerator.reduce(packed_sum, reduction="sum")

    packed_min = torch.tensor(local_mins, device=device, dtype=torch.float64)
    if _is_distributed():
        dist.all_reduce(packed_min, op=dist.ReduceOp.MIN)

    packed_max = torch.tensor(local_maxes, device=device, dtype=torch.float64)
    if _is_distributed():
        dist.all_reduce(packed_max, op=dist.ReduceOp.MAX)

    out: Dict[str, Dict[str, float]] = {}
    for i, key in enumerate(keys):
        global_count = packed_sum[3 * i].item()
        global_sum = packed_sum[3 * i + 1].item()
        global_sum_sq = packed_sum[3 * i + 2].item()
        global_min = packed_min[i].item()
        global_max = packed_max[i].item()

        if global_count < 1:
            out[key] = {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
        else:
            mean = global_sum / global_count
            std = max((global_sum_sq / global_count - mean**2), 0.0) ** 0.5
            if not math.isfinite(global_min):
                global_min = 0.0
            if not math.isfinite(global_max):
                global_max = 0.0
            out[key] = {
                "min": global_min,
                "max": global_max,
                "mean": mean,
                "std": std,
            }

    return out


def reduce_loss_info(
    accelerator: Accelerator,
    loss_info: Dict[str, List[torch.Tensor]],
) -> Dict[str, Any]:
    """Reduce the loss terms accumulated over one optimizer step across all ranks.

    - Per-sample tensors (``dim() > 0``) are concatenated and reduced with
      :func:`global_tensor_stats_batch` into ``{key}_{min|max|mean|std}``.
    - Scalars (``dim() == 0``) are averaged locally, then over ranks, and kept as ``{key}``.

    Args:
        accelerator: Accelerator of the run.
        loss_info: Name -> list of tensors, one per accumulated micro-batch.

    Returns:
        Flat dict of globally reduced metrics, ready to be logged.
    """
    per_sample: Dict[str, torch.Tensor] = {}
    scalars: Dict[str, torch.Tensor] = {}

    for k, v in loss_info.items():
        if v[0].dim() > 0:
            per_sample[k] = torch.cat(v)
        else:
            scalars[k] = torch.stack(v).mean()

    flat: Dict[str, Any] = {}

    if per_sample:
        stats = global_tensor_stats_batch(accelerator, per_sample)
        for k, s in stats.items():
            for stat_name, val in s.items():
                flat[f"{k}_{stat_name}"] = val

    if scalars:
        reduced_scalars = accelerator.reduce(scalars, reduction="mean")
        flat.update(reduced_scalars)

    return flat
