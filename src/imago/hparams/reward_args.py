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

"""Reward arguments: the reward models that score the rollouts."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Dict, Iterator, List, Optional, Union

import torch

from .abc import ArgABC, dtype_map


@dataclass(repr=False)
class RewardArguments(ArgABC):
    """One reward model (an entry of the ``rewards:`` list of a config).

    Keys that are not declared here are options of the reward model itself (for ProbScore e.g.
    ``server_url`` and ``model_name``). They are kept in ``extra_kwargs`` and the model reads
    them as attributes of this object.
    """

    # Name under which the reward is logged (`train/reward_<name>_*`).
    name: str = "default"
    # Registered name of the reward model, or the python path of a reward class
    # (`my_module.MyReward`).
    reward_model: Optional[str] = None
    # Weight of this reward in the advantage; a reward with weight 0 is only logged.
    weight: float = 1.0
    # Number of samples scored per call of the reward model.
    batch_size: int = 16
    # Device and precision of a reward model that runs locally.
    device: Union[str, torch.device] = "cuda"
    dtype: Union[str, torch.dtype] = "bfloat16"
    extra_kwargs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.dtype, str):
            self.dtype = dtype_map[self.dtype]
        if isinstance(self.device, str):
            self.device = torch.device(self.device)

    @classmethod
    def from_dict(cls, args_dict: Dict[str, Any]) -> RewardArguments:
        """Build the entry from its YAML dict; undeclared keys go to ``extra_kwargs``."""
        declared = {f.name for f in fields(cls)} - {"extra_kwargs"}
        options = {k: v for k, v in args_dict.items() if k in declared}
        extras = {k: v for k, v in args_dict.items() if k not in declared}
        return cls(**options, extra_kwargs=extras)

    def __getattr__(self, name: str) -> Any:
        """Fall back to ``extra_kwargs`` for attributes that are not declared fields."""
        extras = self.__dict__.get("extra_kwargs")
        if extras and name in extras:
            return extras[name]
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update(d.pop("extra_kwargs"))
        d["dtype"] = str(self.dtype).split(".")[-1]
        d["device"] = str(self.device)
        return d


@dataclass(repr=False)
class MultiRewardArguments(ArgABC):
    """The ``rewards:`` list of a config."""

    reward_configs: List[RewardArguments] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.reward_configs)

    def __iter__(self) -> Iterator[RewardArguments]:
        return iter(self.reward_configs)

    @classmethod
    def from_dict(cls, args_input: Union[Dict, List]) -> MultiRewardArguments:
        """Build from the YAML list of reward configs (or a single config dict)."""
        if isinstance(args_input, dict):
            args_input = [args_input]
        if not isinstance(args_input, list):
            raise ValueError(
                f"`rewards` must be a list of reward configs, got {type(args_input).__name__}."
            )
        return cls(reward_configs=[RewardArguments.from_dict(r) for r in args_input])

    def to_dict(self) -> List[dict[str, Any]]:
        """The reward entries as the list a config holds under ``rewards:``."""
        return [r.to_dict() for r in self.reward_configs]
