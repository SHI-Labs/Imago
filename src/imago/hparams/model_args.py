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

"""Model arguments: which model is fine-tuned and which weights it starts from."""

import os
from dataclasses import dataclass
from typing import Any, Literal, Optional, Union

import torch

from .abc import ArgABC, dtype_map


@dataclass(repr=False)
class ModelArguments(ArgABC):
    """Model and initial weights (the ``model:`` block of a config).

    All parameters of the model's transformer are fine-tuned.
    """

    # Hugging Face id or local path of the base model, and the adapter that drives it.
    model_name_or_path: str = "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers"
    model_type: Literal["sana", "flux2-klein", "z-image", "ernie-image"] = "sana"
    # Precision of the trained parameters ("fp32", "bf16", "fp16" or the torch names). Forward
    # passes run under autocast, so "float32" keeps full-precision master weights. Checkpoints
    # are saved in this precision.
    master_weight_dtype: Union[str, torch.dtype] = "float32"

    # Checkpoint directory to start from instead of the base model's weights, e.g. the final
    # checkpoint of the previous stage. These weights are also the regularizer's reference.
    resume_path: Optional[str] = None
    # Continue an interrupted run from its newest checkpoint under
    # `<save_dir>/<run_name>/checkpoints`, which then takes precedence over `resume_path`.
    auto_resume: bool = True

    # Attention backend of the transformer (see the diffusers attention-backend docs); None
    # keeps the diffusers default.
    attn_backend: Optional[str] = None

    def __post_init__(self):
        if isinstance(self.master_weight_dtype, str):
            if self.master_weight_dtype not in dtype_map:
                raise ValueError(
                    f"master_weight_dtype must be one of {sorted(dtype_map)}, got "
                    f"{self.master_weight_dtype!r}."
                )
            self.master_weight_dtype = dtype_map[self.master_weight_dtype]
        if self.resume_path is not None:
            self.resume_path = os.path.expanduser(self.resume_path)

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["master_weight_dtype"] = str(self.master_weight_dtype).split(".")[-1]
        return d
