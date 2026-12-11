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

"""A copy of a parameter list that tracks their EMA and can be swapped into the model."""

from collections.abc import Iterable
from contextlib import contextmanager
from typing import List, Optional

import torch
from torch.distributed.tensor import DTensor, distribute_tensor

from .ema_utils import DecayFn


def _copy_into(sources: List[torch.Tensor], parameters: List[torch.nn.Parameter]) -> None:
    """Overwrite ``parameters`` in place with ``sources``."""
    for source, param in zip(sources, parameters, strict=True):
        if param.numel() > 0:
            if source.device != param.device:
                source = source.to(param.device)
            param.data.copy_(source.data)
    # The parameters keep their identity, so an enclosing autocast region would otherwise go on
    # serving its cached low-precision copies of the previous weights.
    torch.clear_autocast_cache()


class EMAModuleWrapper:
    """Exponential moving average of a list of parameters.

    The stored tensors mirror the tracked parameters, including FSDP2-sharded ones (DTensors),
    and may live on another device. ``step`` updates the average and ``use_ema_parameters``
    temporarily loads it into the live parameters. With ``update_step_interval=0`` the wrapper
    is a frozen copy of the parameters it was created from.
    """

    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        decay_fn: Optional[DecayFn] = None,
        update_step_interval: int = 1,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            parameters: Parameters to copy and track.
            decay_fn: Maps the update step to the decay rate; required unless updates are off.
            update_step_interval: Update every N-th step; 0 disables updates.
            device: Device of the stored copy; defaults to each parameter's device.
        """
        assert update_step_interval >= 0, (
            f"update_step_interval must be >= 0, got {update_step_interval}"
        )
        self.ema_parameters = [p.clone().detach().to(device) for p in parameters]
        self.decay_fn = decay_fn
        self.update_step_interval = update_step_interval
        self.device = device

    @torch.no_grad()
    def step(self, parameters: Iterable[torch.nn.Parameter], optimization_step: int) -> None:
        """Update the average: ``ema = decay * ema + (1 - decay) * parameters``."""
        if self.update_step_interval <= 0:
            return
        if (optimization_step + 1) % self.update_step_interval != 0:
            return

        decay = self.decay_fn(optimization_step)
        one_minus_decay = 1 - decay
        for ema_param, param in zip(self.ema_parameters, parameters, strict=True):
            if ema_param.device != param.device:
                param = param.detach().to(ema_param.device)
            ema_param.mul_(decay).add_(param, alpha=one_minus_decay)

    @contextmanager
    def use_ema_parameters(self, parameters: Iterable[torch.nn.Parameter]):
        """Run the block with the stored weights loaded into ``parameters``, then restore them."""
        parameters = list(parameters)
        # The backup stays on each parameter's own device (and DTensor mesh).
        backup = [p.detach().clone() for p in parameters]
        _copy_into(self.ema_parameters, parameters)
        try:
            yield
        finally:
            _copy_into(backup, parameters)

    def load_full_parameters(self, tensors: Iterable[torch.Tensor]) -> None:
        """Replace the stored weights by full (unsharded) tensors given in parameter order.

        Each tensor takes the dtype of the entry it replaces and, where that entry is an
        FSDP2-sharded DTensor, is distributed the same way.
        """
        restored = []
        for new, current in zip(tensors, self.ema_parameters, strict=True):
            if new.shape != current.shape:
                raise ValueError(
                    f"Expected a tensor of shape {tuple(current.shape)}, got {tuple(new.shape)}."
                )
            new = new.to(dtype=current.dtype)
            if isinstance(current, DTensor):
                # Every rank passes the same full tensor; only its local shard is kept.
                new = distribute_tensor(
                    new.to(current.device_mesh.device_type),
                    current.device_mesh,
                    current.placements,
                )
            restored.append(new.to(self.device))
        self.ema_parameters = restored
