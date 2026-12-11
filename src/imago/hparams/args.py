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

"""The complete configuration of a training run, loaded from one YAML file."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Optional

import yaml

from .abc import ArgABC, check_known_keys
from .data_args import DataArguments
from .log_args import LogArguments
from .model_args import ModelArguments
from .reward_args import MultiRewardArguments
from .scheduler_args import SchedulerArguments
from .training_args import TrainingArguments

# YAML section -> (attribute of ``Arguments``, class that parses the section).
_SECTIONS = {
    "data": ("data_args", DataArguments),
    "model": ("model_args", ModelArguments),
    "scheduler": ("scheduler_args", SchedulerArguments),
    "train": ("training_args", TrainingArguments),
    "log": ("log_args", LogArguments),
    "rewards": ("reward_args", MultiRewardArguments),
}


@dataclass(repr=False)
class Arguments(ArgABC):
    """Configuration of one training run: launcher settings plus one dataclass per section."""

    # Launcher settings, read from the YAML file by `imago-train` (see `imago/cli.py`); the
    # command line and, for multi-node jobs, the environment take precedence over them.
    # Accelerate config file selecting DDP or FSDP2.
    config_file: Optional[str] = None
    # Total number of training processes; None uses every visible GPU.
    num_processes: Optional[int] = None
    # Multi-node jobs: number of nodes, rank of this node, address and port of the main node.
    num_machines: int = 1
    machine_rank: int = 0
    main_process_ip: Optional[str] = None
    main_process_port: int = 29500

    # Timeout in seconds of the distributed process group.
    ddp_timeout: int = 3600

    data_args: DataArguments = field(default_factory=DataArguments)
    model_args: ModelArguments = field(default_factory=ModelArguments)
    scheduler_args: SchedulerArguments = field(default_factory=SchedulerArguments)
    training_args: TrainingArguments = field(default_factory=TrainingArguments)
    log_args: LogArguments = field(default_factory=LogArguments)
    reward_args: MultiRewardArguments = field(default_factory=MultiRewardArguments)

    def __post_init__(self):
        self._resolve_sde_steps()

    def _resolve_sde_steps(self) -> None:
        """Fill ``scheduler.sde_steps`` / ``scheduler.num_sde_steps`` left as null in the YAML.

        Null ``sde_steps`` means every denoising step except the last; null ``num_sde_steps``
        means all of ``sde_steps``.
        """
        scheduler = self.scheduler_args
        num_inference_steps = self.training_args.num_inference_steps
        if scheduler.sde_steps is None:
            scheduler.sde_steps = list(range(max(0, num_inference_steps - 1)))
        if scheduler.num_sde_steps is None:
            scheduler.num_sde_steps = len(scheduler.sde_steps)
        if scheduler.num_sde_steps <= 0:
            raise ValueError(
                "scheduler.num_sde_steps must be positive, got "
                f"num_sde_steps={scheduler.num_sde_steps!r} with sde_steps={scheduler.sde_steps!r} "
                f"and num_inference_steps={num_inference_steps!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        """The configuration as the nested dict of a YAML config (``from_dict`` accepts it)."""
        section_of = {attribute: name for name, (attribute, _) in _SECTIONS.items()}
        result = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in section_of:
                result[section_of[f.name]] = value.to_dict()
            else:
                result[f.name] = value
        return result

    @classmethod
    def from_dict(cls, args_dict: dict[str, Any]) -> Arguments:
        """Build the configuration from the dict of a parsed YAML file."""
        args_dict = dict(args_dict or {})
        section_attributes = {attribute for attribute, _ in _SECTIONS.values()}
        option_names = {f.name for f in fields(cls)} - section_attributes
        check_known_keys("config", args_dict, option_names | set(_SECTIONS))

        init_kwargs: dict[str, Any] = {}
        for key, value in args_dict.items():
            if key in _SECTIONS:
                attribute, section_cls = _SECTIONS[key]
                init_kwargs[attribute] = section_cls.from_dict(value)
            else:
                init_kwargs[key] = value
        return cls(**init_kwargs)

    @classmethod
    def load_from_yaml(cls, yaml_file: str) -> Arguments:
        """Load the configuration from a YAML file."""
        with open(yaml_file, "r", encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f))
