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

"""Base class of the configuration dataclasses."""

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Iterator, Tuple, Union

import torch
import yaml

# Precision names accepted in a config.
dtype_map = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def normalize_resolution(resolution: Union[int, Tuple[int, int], list]) -> Tuple[int, int]:
    """Return ``(height, width)`` for a scalar or ``(height, width)`` resolution."""
    if isinstance(resolution, (list, tuple)):
        if len(resolution) != 2:
            raise ValueError(f"resolution must be an int or (height, width), got {resolution!r}.")
        return (int(resolution[0]), int(resolution[1]))
    return (int(resolution), int(resolution))


def check_known_keys(owner: str, keys, known) -> None:
    """Reject config keys that ``owner`` does not define."""
    unknown = sorted(set(keys) - set(known))
    if unknown:
        raise ValueError(f"{owner}: unknown option(s) {unknown}; the options are {sorted(known)}.")


@dataclass
class ArgABC:
    """One section of a config.

    ``**section`` unpacks the options (and the values derived from them) as keyword arguments,
    so that the code consuming a section can pick the names it knows.
    """

    @classmethod
    def from_dict(cls, args_dict: Dict[str, Any]):
        """Build the section from the dict of its YAML block; unknown keys are rejected."""
        args_dict = dict(args_dict or {})
        check_known_keys(cls.__name__, args_dict, [f.name for f in fields(cls) if f.init])
        return cls(**args_dict)

    def to_dict(self) -> Dict[str, Any]:
        """The options of the section as a dict that ``from_dict`` accepts."""
        values = asdict(self)
        return {f.name: values[f.name] for f in fields(self) if f.init}

    def __str__(self) -> str:
        """Render the section as YAML."""
        return yaml.safe_dump(self.to_dict(), default_flow_style=False, sort_keys=False, indent=2)

    # Mapping protocol behind ``**section``.
    def keys(self) -> Iterator[str]:
        return (f.name for f in fields(self))

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(key) from None
