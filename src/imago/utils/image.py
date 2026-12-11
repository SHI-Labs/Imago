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

"""Conversion of image tensors to PIL images.

Image tensors are channel-first, ``(C, H, W)`` or ``(N, C, H, W)``, with values in ``[0, 1]``
(or already in ``[0, 255]``).
"""

from typing import List, Literal, Union

import torch
from PIL import Image

__all__ = [
    "tensor_to_pil_image",
    "tensor_list_to_pil_image",
    "normalize_to_uint8",
    "standardize_image_batch",
]


def normalize_to_uint8(data: torch.Tensor) -> torch.Tensor:
    """Convert an image tensor to uint8 in ``[0, 255]``.

    A tensor whose maximum is at most 1 is taken to be in ``[0, 1]`` and scaled by 255; any
    other tensor is taken to be in ``[0, 255]`` already.
    """
    if data.max().item() <= 1.0:
        data = data * 255
    return data.round().clamp(0, 255).to(torch.uint8)


def tensor_to_pil_image(tensor: torch.Tensor) -> List[Image.Image]:
    """Convert an image tensor of shape ``(C, H, W)`` or ``(N, C, H, W)`` to a list of PIL images."""
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)

    # (N, C, H, W) -> (N, H, W, C)
    array = normalize_to_uint8(tensor).cpu().numpy().transpose(0, 2, 3, 1)
    return [Image.fromarray(img) for img in array]


def tensor_list_to_pil_image(tensor_list: List[torch.Tensor]) -> List[Image.Image]:
    """Convert a list of image tensors, each ``(C, H, W)`` or ``(1, C, H, W)``, to PIL images.

    Tensors of one common shape are converted as a single batch (so the value range is detected
    on the whole batch); otherwise each tensor is converted on its own.
    """
    squeezed = [t.squeeze(0) if t.ndim == 4 and t.shape[0] == 1 else t for t in tensor_list]

    if all(t.shape == squeezed[0].shape for t in squeezed):
        return tensor_to_pil_image(torch.stack(squeezed, dim=0))

    return [tensor_to_pil_image(t)[0] for t in squeezed]


def standardize_image_batch(
    images: Union[torch.Tensor, List[torch.Tensor]],
    output_type: Literal["pil", "pt"] = "pil",
) -> Union[torch.Tensor, List[torch.Tensor], List[Image.Image]]:
    """Convert image tensors to a batch in the requested format.

    Args:
        images: One image ``(C, H, W)``, a batch ``(N, C, H, W)``, or a list of image tensors.
        output_type: ``"pil"`` for a list of PIL images; ``"pt"`` for tensors, where a single
            image gains a batch dimension and a batch or list is returned as it is.

    Raises:
        ValueError: If the input type or ``output_type`` is not supported.
    """
    if output_type not in ("pil", "pt"):
        raise ValueError(f"Unsupported output_type: {output_type!r}")

    if isinstance(images, torch.Tensor):
        if images.ndim == 3:
            images = images.unsqueeze(0)
        return tensor_to_pil_image(images) if output_type == "pil" else images

    if isinstance(images, list) and images and isinstance(images[0], torch.Tensor):
        return tensor_list_to_pil_image(images) if output_type == "pil" else images

    raise ValueError(f"Unsupported image input type: {type(images)}")
