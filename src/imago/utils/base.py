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

"""Small helpers shared across the package."""

import inspect
from typing import Any, Callable, List, Union

import torch


def filter_kwargs(func: Callable, **kwargs: Any) -> dict[str, Any]:
    """Keep the keyword arguments that ``func`` accepts.

    Args:
        func: Target function.
        **kwargs: Candidate keyword arguments.

    Returns:
        ``kwargs`` restricted to the parameters of ``func``, or all of them if ``func`` takes
        ``**kwargs`` itself.
    """
    sig = inspect.signature(func)
    has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_keyword:
        return kwargs

    valid_keys = set(sig.parameters.keys())
    return {k: v for k, v in kwargs.items() if k in valid_keys}


def create_generator(*args: int) -> torch.Generator:
    """Create a CPU torch Generator seeded by a tuple of integers.

    The seed is ``hash(args) % 2**32``; the hash of a tuple of ints is stable within and across
    runs, so the same keys always give the same generator.

    Args:
        *args: Integer keys (e.g. base seed, epoch, rank). Their order matters.
    """
    generator = torch.Generator()
    generator.manual_seed(hash(args) % (2**32))
    return generator


def to_broadcast_tensor(
    value: Union[int, float, List[int], List[float], torch.Tensor], ref_tensor: torch.Tensor
) -> torch.Tensor:
    """Convert a scalar, list or tensor to a tensor that broadcasts against ``ref_tensor``.

    The result has shape ``(batch_size, 1, ..., 1)`` with the device, dtype and number of
    dimensions of ``ref_tensor``; a single value is expanded to the batch size.
    """
    if not isinstance(value, torch.Tensor):
        value = torch.tensor(value if isinstance(value, list) else [value])

    value = value.to(device=ref_tensor.device, dtype=ref_tensor.dtype)

    if value.numel() == 1:
        value = value.expand(ref_tensor.shape[0])

    return value.view(-1, *([1] * (len(ref_tensor.shape) - 1)))


def move_tensors_to_device(value: Any, device: Union[torch.device, str]) -> Any:
    """Recursively move the tensors inside nested lists, tuples and dicts onto ``device``.

    Other leaves are returned unchanged; the input containers are not modified.
    """
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, list):
        return [move_tensors_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_tensors_to_device(item, device) for item in value)
    if isinstance(value, dict):
        return {k: move_tensors_to_device(v, device) for k, v in value.items()}
    return value
