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

"""Logging arguments: experiment tracking and checkpoints."""

import os
from dataclasses import dataclass
from typing import Optional

from .abc import ArgABC


@dataclass(repr=False)
class LogArguments(ArgABC):
    """Experiment tracking and checkpointing (the ``log:`` block of a config)."""

    # Name of the run. Checkpoints go to `<save_dir>/<run_name>/checkpoints/checkpoint-<epoch>`,
    # which is also where `model.auto_resume` looks for them.
    run_name: Optional[str] = None
    save_dir: str = "saves"
    # Save a checkpoint every N epochs and once more when training ends; 0 never saves.
    save_freq: int = 25

    # Tracking backend: "wandb", or "none" to log to the console only.
    logging_backend: Optional[str] = None
    project: str = "imago"
    # Optional run group of the tracking backend.
    group: Optional[str] = None
    # Show progress bars.
    verbose: bool = True

    def __post_init__(self):
        self.save_dir = os.path.expanduser(self.save_dir)
        os.makedirs(self.save_dir, exist_ok=True)
