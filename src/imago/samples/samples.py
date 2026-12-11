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

"""Per-image rollout records produced by the model adapters."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Union

import torch

__all__ = ["BaseSample"]


def _stack_values(values: List[Any]) -> Union[torch.Tensor, Dict[str, Any], List[Any], None]:
    """Batch one field: stack same-shape tensors, recurse into dicts, otherwise keep a list."""
    if all(value is None for value in values):
        return None
    first = values[0]
    if isinstance(first, torch.Tensor):
        if all(value.shape == first.shape for value in values):
            return torch.stack(values)
        return values
    if isinstance(first, dict) and all(isinstance(value, dict) for value in values):
        return {key: _stack_values([value[key] for value in values]) for key in first}
    return values


@dataclass
class BaseSample:
    """One generated image with the tensors needed to train on it (no batch dimension).

    Entries of ``extra_kwargs`` (for example ``rewards`` and ``advantage``) are also readable as
    attributes and through the mapping interface (``keys()`` / ``sample[key]``).
    """

    # Final latent x_0 of the rollout.
    final_latent: Optional[torch.Tensor] = None
    # Tree sampling cache: the state at which the prompt group's shared prefix ends.
    branch_timestep: Optional[torch.Tensor] = None  # scheduler timestep (scalar)
    branch_latent: Optional[torch.Tensor] = None  # latent x_t at the branch step
    branch_velocity: Optional[torch.Tensor] = None  # rollout-policy velocity at x_t
    # Decoded image, shape (C, H, W) with values in [0, 1].
    image: Optional[torch.Tensor] = None
    prompt: Optional[str] = None
    prompt_ids: Optional[torch.Tensor] = None
    prompt_embeds: Optional[torch.Tensor] = None
    extra_kwargs: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return all fields as a flat dict, with ``extra_kwargs`` merged in."""
        result = {f.name: getattr(self, f.name) for f in fields(self)}
        result.update(result.pop("extra_kwargs"))
        return result

    def keys(self):
        return self.to_dict().keys()

    def __getattr__(self, key: str) -> Any:
        # Only reached when normal attribute lookup fails: fall back to ``extra_kwargs``.
        extra = self.__dict__.get("extra_kwargs", {})
        if key in extra:
            return extra[key]
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{key}'")

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(f"Key '{key}' not found in {type(self).__name__}") from None

    def to(self, device: Union[torch.device, str]) -> BaseSample:
        """Move every tensor field to ``device`` (in place) and return ``self``."""
        device = torch.device(device)
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, torch.Tensor):
                setattr(self, f.name, value.to(device))
        return self

    @property
    def unique_id(self) -> int:
        """Signed 64-bit id of the prompt; all samples of one prompt group share it."""
        hasher = hashlib.sha256()
        if self.prompt is not None:
            hasher.update(self.prompt.encode("utf-8"))
        return int.from_bytes(hasher.digest()[:8], byteorder="big", signed=True)

    @classmethod
    def stack(cls, samples: List[BaseSample]) -> Dict[str, Any]:
        """Batch a list of samples field by field.

        Tensors of equal shape are stacked, dicts are stacked recursively, anything else
        (strings, ragged tensors) is returned as a list, and a field that is ``None`` in every
        sample stays ``None``.
        """
        if not samples:
            raise ValueError("No samples to stack.")
        sample_dicts = [sample.to_dict() for sample in samples]
        return {
            key: _stack_values([sample_dict[key] for sample_dict in sample_dicts])
            for key in sample_dicts[0]
        }
