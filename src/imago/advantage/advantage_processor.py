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

"""Advantages from rollout rewards.

Each reward is standardised inside its prompt group, the standardised rewards are combined with
the reward weights, and the result is standardised once more over the whole batch (all
processes). Every process holds complete prompt groups, so only the batch statistics and the
logged metrics need communication, and those are small all-reduces.
"""

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from accelerate import Accelerator

from ..samples import BaseSample
from ..utils.dist import global_tensor_stats_batch, global_zero_std_ratio


class AdvantageProcessor:
    """Computes per-sample advantages and the reward / advantage metrics of an epoch.

    Args:
        accelerator: Accelerator of the run, used for the cross-process reductions.
        reward_weights: Weight of each reward, by reward name.
    """

    def __init__(self, accelerator: Accelerator, reward_weights: Dict[str, float]):
        self.accelerator = accelerator
        self.reward_weights = reward_weights

    def compute_advantages(
        self,
        samples: List[BaseSample],
        rewards: Dict[str, torch.Tensor],
    ) -> Dict[str, Any]:
        """Store an advantage in ``sample.extra_kwargs["advantage"]`` for every local sample.

        Args:
            samples: The samples of this process; samples of one prompt share ``unique_id``.
            rewards: Reward values by reward name, each aligned with ``samples``.

        Returns:
            Metrics to log: global reward and advantage statistics plus ``train_samples``, a few
            samples to show as images.
        """
        rewards = {key: torch.as_tensor(value).cpu().numpy() for key, value in rewards.items()}
        unique_ids = np.array([sample.unique_id for sample in samples], dtype=np.int64)
        _, group_indices = np.unique(unique_ids, return_inverse=True)

        # Standardise every reward inside each prompt group, then combine the rewards.
        weighted = []
        for key, reward in rewards.items():
            standardised = np.zeros_like(reward, dtype=np.float64)
            for group_id in np.unique(group_indices):
                mask = group_indices == group_id
                group_rewards = reward[mask]
                std = max(np.std(group_rewards), 1e-6)
                standardised[mask] = (group_rewards - np.mean(group_rewards)) / std
            weighted.append(standardised * self.reward_weights[key])
        combined = np.sum(weighted, axis=0)

        # Standardise over the whole batch.
        batch_mean, batch_std = self._global_mean_std(combined)
        advantages = (combined - batch_mean) / batch_std

        metrics = self._build_metrics(
            rewards, group_indices, advantages, batch_mean, batch_std, samples
        )
        for sample, advantage in zip(samples, torch.as_tensor(advantages).to(self.device)):
            sample.extra_kwargs["advantage"] = advantage
        return metrics

    @property
    def device(self) -> torch.device:
        return self.accelerator.device

    def _global_mean_std(self, values: np.ndarray) -> Tuple[float, float]:
        """Mean and std of ``values`` over all processes, from one all-reduced sum triple."""
        moments = torch.tensor(
            [float(len(values)), float(np.sum(values)), float(np.sum(values**2))],
            device=self.device,
        )
        moments = self.accelerator.reduce(moments, reduction="sum")
        count, total, total_sq = moments[0].item(), moments[1].item(), moments[2].item()
        mean = total / count
        std = max((total_sq / count - mean**2) ** 0.5, 1e-6)
        return mean, std

    def _build_metrics(
        self,
        rewards: Dict[str, np.ndarray],
        group_indices: np.ndarray,
        advantages: np.ndarray,
        batch_mean: float,
        batch_std: float,
        samples: List[BaseSample],
    ) -> Dict[str, Any]:
        """Global statistics of the rewards, of their per-group spread, and of the advantages."""
        reward_keys = sorted(rewards)
        group_ids = np.unique(group_indices)

        # All statistics are reduced over the processes in one batched call.
        arrays: Dict[str, np.ndarray] = {}
        for key in reward_keys:
            arrays[f"reward_{key}"] = rewards[key]
        for key in reward_keys:
            groups = [rewards[key][group_indices == group_id] for group_id in group_ids]
            arrays[f"reward_{key}_g_stds"] = np.array([np.std(group) for group in groups])
            arrays[f"reward_{key}_g_means"] = np.array([np.mean(group) for group in groups])
        arrays["adv"] = advantages
        arrays["adv_abs"] = np.abs(advantages)
        stats = global_tensor_stats_batch(
            self.accelerator,
            {k: torch.from_numpy(np.asarray(v, dtype=np.float64)) for k, v in arrays.items()},
        )

        metrics: Dict[str, Any] = {}
        for key in reward_keys:
            metrics[f"train/reward_{key}_mean"] = stats[f"reward_{key}"]["mean"]
            metrics[f"train/reward_{key}_std"] = stats[f"reward_{key}"]["std"]
        for key in reward_keys:
            # Fraction of prompt groups whose images all got the same reward.
            metrics[f"train/reward_{key}_zero_std_ratio"] = global_zero_std_ratio(
                self.accelerator, rewards[key], group_indices
            )
        metrics.update(self._branch_timestep_metrics(rewards, group_indices, samples))
        for key in reward_keys:
            group_stds = stats[f"reward_{key}_g_stds"]
            metrics[f"train/reward_{key}_group_std_mean"] = group_stds["mean"]
            metrics[f"train/reward_{key}_group_std_max"] = group_stds["max"]
            metrics[f"train/reward_{key}_group_std_min"] = group_stds["min"]
            metrics[f"train/reward_{key}_group_mean_std"] = stats[f"reward_{key}_g_means"]["std"]
        metrics.update(
            {
                "train/batch_norm_mean": batch_mean,
                "train/batch_norm_std": batch_std,
                "train/adv_min": stats["adv"]["min"],
                "train/adv_max": stats["adv"]["max"],
                "train/adv_std": stats["adv"]["std"],
                "train/adv_abs_mean": stats["adv_abs"]["mean"],
                "train_samples": samples[:30],
            }
        )
        return metrics

    def _branch_timestep_metrics(
        self,
        rewards: Dict[str, np.ndarray],
        group_indices: np.ndarray,
        samples: List[BaseSample],
        eps: float = 1e-6,
    ) -> Dict[str, float]:
        """Reward spread inside the prompt groups, broken down by branch timestep.

        The images of a group branch from one shared denoising prefix; the later the branch,
        the more alike they are. These metrics show, per branch timestep, how many groups were
        drawn there and how much their rewards still differ.
        """
        reward_keys = sorted(rewards)
        group_ids = np.unique(group_indices)
        # One row per local group: its branch timestep, then the std of each reward.
        local_rows = np.empty((len(group_ids), len(reward_keys) + 1), dtype=np.float64)
        for row, group_id in enumerate(group_ids):
            members = np.flatnonzero(group_indices == group_id)
            timesteps = np.asarray(
                [float(torch.as_tensor(samples[i].branch_timestep).item()) for i in members],
                dtype=np.float64,
            )
            if not np.allclose(timesteps, timesteps[0], atol=1e-3, rtol=0.0):
                raise RuntimeError(
                    "The samples of one prompt group must share one branch timestep; group "
                    f"{group_id} has {timesteps.tolist()}."
                )
            local_rows[row, 0] = timesteps[0]
            for column, key in enumerate(reward_keys, start=1):
                local_rows[row, column] = float(np.std(rewards[key][members]))

        rows = torch.as_tensor(local_rows, device=self.device, dtype=torch.float64)
        if self.accelerator.num_processes > 1:
            rows = self.accelerator.gather(rows)
        rows = rows.cpu().numpy()

        metrics: Dict[str, float] = {}
        rounded_timesteps = np.rint(rows[:, 0]).astype(np.int64)
        for timestep in np.unique(rounded_timesteps):
            at_timestep = rounded_timesteps == timestep
            metrics[f"train/branch_t{int(timestep)}_group_count"] = float(
                np.count_nonzero(at_timestep)
            )
            for column, key in enumerate(reward_keys, start=1):
                group_stds = rows[at_timestep, column]
                prefix = f"train/reward_{key}_branch_t{int(timestep)}"
                metrics[f"{prefix}_zero_std_ratio"] = float(np.mean(group_stds < eps))
                metrics[f"{prefix}_group_std_mean"] = float(np.mean(group_stds))
        return metrics
