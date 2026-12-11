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

"""Locate the checkpoints of a run and read/write the trainer counters stored with them."""

import json
import os
import re
from typing import Any, Dict, Optional, Tuple

WEIGHTS_FILENAME = "diffusion_pytorch_model.safetensors"
TRAINER_STATE_FILENAME = "trainer_state.json"

_CHECKPOINT_DIR_PATTERN = re.compile(r"^checkpoint-(\d+)$")


def load_trainer_state(checkpoint_dir: str) -> Optional[Dict[str, Any]]:
    """Load the trainer counters stored alongside the weights of a checkpoint.

    Returns ``None`` for a checkpoint without this file. A present but malformed file is treated
    as checkpoint corruption and raises ``ValueError``.
    """
    state_path = os.path.join(os.path.expanduser(checkpoint_dir), TRAINER_STATE_FILENAME)
    if not os.path.isfile(state_path):
        return None
    with open(state_path, "r", encoding="utf-8") as state_file:
        state = json.load(state_file)
    if not isinstance(state, dict):
        raise ValueError(f"Invalid trainer state in {state_path}: expected a JSON object.")
    for key in ("epoch", "step"):
        value = state.get(key)
        if not isinstance(value, int) or value < 0:
            raise ValueError(
                f"Invalid trainer state in {state_path}: {key!r} must be a non-negative integer."
            )
    return state


def save_trainer_state(
    checkpoint_dir: str,
    *,
    epoch: int,
    step: int,
    wandb_run_id: Optional[str] = None,
) -> str:
    """Atomically write the trainer counters and the W&B run id into a checkpoint directory.

    Returns:
        Path of the written file.
    """
    normalized_dir = os.path.expanduser(checkpoint_dir)
    os.makedirs(normalized_dir, exist_ok=True)
    state_path = os.path.join(normalized_dir, TRAINER_STATE_FILENAME)
    temporary_path = f"{state_path}.{os.getpid()}.tmp"
    state = {
        "version": 1,
        "epoch": int(epoch),
        "step": int(step),
        "wandb_run_id": wandb_run_id,
    }
    with open(temporary_path, "w", encoding="utf-8") as state_file:
        json.dump(state, state_file, indent=2, sort_keys=True)
        state_file.write("\n")
    os.replace(temporary_path, state_path)
    return state_path


def _list_checkpoints(checkpoints_dir: str) -> list[Tuple[str, int]]:
    """All ``checkpoint-{epoch}`` subdirectories as ``(path, epoch)``, in no particular order."""
    normalized_dir = os.path.expanduser(checkpoints_dir)
    if not os.path.isdir(normalized_dir):
        return []
    checkpoints = []
    for name in os.listdir(normalized_dir):
        match = _CHECKPOINT_DIR_PATTERN.match(name)
        path = os.path.join(normalized_dir, name)
        if match is not None and os.path.isdir(path):
            checkpoints.append((path, int(match.group(1))))
    return checkpoints


def find_latest_checkpoint(checkpoints_dir: str) -> Optional[Tuple[str, int]]:
    """Find the highest numbered ``checkpoint-{epoch}`` directory, complete or not.

    Returns:
        The newest checkpoint path and its epoch, or ``None`` when there is no checkpoint.
    """
    checkpoints = _list_checkpoints(checkpoints_dir)
    return max(checkpoints, key=lambda item: item[1]) if checkpoints else None


def is_complete_checkpoint(path: str) -> bool:
    """Whether a checkpoint directory was saved completely.

    The trainer counters are written last, after the weights, so a directory that holds both
    comes from a save that finished.
    """
    normalized_path = os.path.expanduser(path)
    return os.path.isfile(os.path.join(normalized_path, WEIGHTS_FILENAME)) and os.path.isfile(
        os.path.join(normalized_path, TRAINER_STATE_FILENAME)
    )


def find_latest_resumable_checkpoint(checkpoints_dir: str) -> Optional[Tuple[str, int]]:
    """Find the newest complete checkpoint.

    Incomplete checkpoint directories are skipped, so a job that was interrupted while saving
    falls back to the preceding complete checkpoint.
    """
    checkpoints = _list_checkpoints(checkpoints_dir)
    for path, epoch in sorted(checkpoints, key=lambda item: item[1], reverse=True):
        if is_complete_checkpoint(path):
            return path, epoch
    return None
