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

"""Checkpoints of the fine-tuned transformer, stored as one ``diffusers`` model folder."""

from __future__ import annotations

import os
from typing import Dict

import torch
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

from ..utils.checkpoint import WEIGHTS_FILENAME
from ..utils.logger_utils import setup_logger

logger = setup_logger(__name__)


class AdapterCheckpointMixin:
    """Save and load the transformer weights of a ``BaseAdapter``."""

    def _transformer_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return the full transformer state dict.

        Under FSDP2 the parameters are sharded, so every rank must call this (the gather is a
        collective); only the main process receives the tensors, the other ranks an empty dict.
        """
        if self._is_fsdp2():
            options = StateDictOptions(full_state_dict=True, cpu_offload=True)
            return get_model_state_dict(self.transformer, options=options)
        return self.pipeline.transformer.state_dict()

    def save_checkpoint(self, save_directory: str) -> None:
        """Save the trained weights of the transformer as a ``diffusers`` model folder.

        Writes ``config.json`` and a single ``diffusion_pytorch_model.safetensors`` holding the
        current (not the EMA) weights in their master precision; ``load_checkpoint`` and
        ``from_pretrained`` of the transformer class read it back.
        """
        state_dict = self._transformer_state_dict()
        if self.accelerator.is_main_process:
            os.makedirs(save_directory, exist_ok=True)
            state_dict = {name: tensor.to(device="cpu") for name, tensor in state_dict.items()}
            save_file(
                state_dict,
                os.path.join(save_directory, WEIGHTS_FILENAME),
                metadata={"format": "pt"},
            )
            self.pipeline.transformer.save_config(save_directory)
            logger.info(f"Checkpoint saved to {save_directory}")
        self.accelerator.wait_for_everyone()

    def load_checkpoint(self, path: str) -> None:
        """Replace the transformer by the weights saved in ``path``.

        Must run before the transformer is handed to ``accelerator.prepare``.
        """
        path = os.path.expanduser(path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint path not found: {path}")
        self.pipeline.transformer = type(self.pipeline.transformer).from_pretrained(path)
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            logger.info(f"Loaded transformer weights from {path}")
