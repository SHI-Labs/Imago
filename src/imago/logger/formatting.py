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

"""Turn the trainer's log payload into scalars and captioned images."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image

from ..samples import BaseSample
from ..utils.image import tensor_to_pil_image


def _build_sample_caption(sample: BaseSample) -> str:
    """Caption of a sample: its reward(s) and its prompt."""
    parts = []
    rewards = sample.extra_kwargs.get("rewards")
    if isinstance(rewards, dict) and rewards:
        if len(rewards) == 1:
            parts.append(f"{next(iter(rewards.values())):.2f}")
        else:
            parts.append(", ".join(f"{k}: {v:.2f}" for k, v in rewards.items()))
    if sample.prompt:
        parts.append(sample.prompt)
    return " | ".join(parts)


@dataclass
class LogImage:
    """An image to log, with an optional caption.

    The image is written to a temporary JPEG file when a backend asks for it; the files are
    removed by :meth:`cleanup` or when the object is garbage collected.

    Args:
        _value: PIL image, or tensor of shape (C, H, W) or (1, C, H, W) with values in [0, 1].
        caption: Caption shown on the logging platform.
        quality: JPEG quality.
    """

    _value: Union[Image.Image, torch.Tensor] = field(repr=False)
    caption: Optional[str] = None
    quality: int = 85
    _temp_paths: List[str] = field(default_factory=list, init=False, repr=False)

    def get_pil(self) -> Image.Image:
        """Return the image as a PIL image."""
        if isinstance(self._value, Image.Image):
            return self._value
        if isinstance(self._value, torch.Tensor):
            return tensor_to_pil_image(self._value)[0]
        raise ValueError(f"Unsupported image type: {type(self._value)}")

    def get_value(self) -> str:
        """Write the image to a temporary JPEG file and return its path."""
        img = self.get_pil()
        fd, path = tempfile.mkstemp(suffix=".jpg")
        try:
            with os.fdopen(fd, "wb") as f:
                img.convert("RGB").save(f, format="JPEG", quality=self.quality)
        except Exception:
            if os.path.exists(path):
                os.unlink(path)
            raise
        self._temp_paths.append(path)
        return path

    def cleanup(self) -> None:
        """Remove the temporary files written so far."""
        for path in self._temp_paths:
            if os.path.exists(path):
                try:
                    os.unlink(path)
                except OSError:
                    pass
        self._temp_paths.clear()

    def __del__(self):
        self.cleanup()


class LogFormatter:
    """Normalises log payloads.

    - a list of samples becomes a list of :class:`LogImage` captioned with reward and prompt
      (samples without an image are left out);
    - a tensor or array holding a single number becomes a float;
    - everything else is passed through.
    """

    @classmethod
    def format_dict(cls, data: Dict[str, Any]) -> Dict[str, Any]:
        """Format every value of a log payload."""
        if not isinstance(data, dict):
            raise ValueError(f"LogFormatter expects a dict, got {type(data)}")
        return {k: cls._process_value(v) for k, v in data.items()}

    @classmethod
    def _process_value(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)) and value and isinstance(value[0], BaseSample):
            return [
                LogImage(sample.image, caption=_build_sample_caption(sample))
                for sample in value
                if sample.image is not None
            ]

        if isinstance(value, (torch.Tensor, np.ndarray)):
            if value.ndim == 0 or (value.ndim == 1 and value.shape[0] == 1):
                return cls._compute_mean(value)

        return value

    @classmethod
    def is_numerical(cls, value: Any) -> bool:
        """Whether ``value`` is a single number (python or numpy scalar, or 0-dim tensor/array)."""
        if isinstance(value, (int, float, complex, np.number)):
            return True
        return isinstance(value, (torch.Tensor, np.ndarray)) and value.ndim == 0

    @classmethod
    def to_scalar(cls, value: Any) -> Optional[float]:
        """Convert a single number to a float; returns ``None`` for anything else."""
        if cls.is_numerical(value):
            if isinstance(value, torch.Tensor):
                return value.detach().float().item()
            return float(value)
        return None

    @classmethod
    def _compute_mean(cls, value: Union[torch.Tensor, np.ndarray]) -> float:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().float().mean().item()
        return float(value.mean())
