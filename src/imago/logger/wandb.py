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

"""Weights & Biases backend."""

import os
import uuid
from typing import Any, Dict, Optional

import wandb

from ..utils.checkpoint import load_trainer_state
from .abc import Logger
from .formatting import LogImage

WANDB_RUN_ID_FILENAME = "wandb_run_id"


class WandbLogger(Logger):
    """Logs to a W&B run that survives restarts.

    The run id is stored next to the checkpoints (``<save_dir>/<run_name>/wandb_run_id``) and in
    every checkpoint's trainer state, so a restarted job continues the same W&B run.
    """

    def _run_id_path(self) -> str:
        return os.path.join(
            self.config.log_args.save_dir,
            str(self.config.log_args.run_name),
            WANDB_RUN_ID_FILENAME,
        )

    def _checkpoint_run_id(self) -> Optional[str]:
        """Run id recorded in the checkpoint of this run that auto-resume continues from, if any.

        The checkpoint a new stage starts from (``model.resume_path``) belongs to another run,
        whose id must not be taken over.
        """
        model_args = self.config.model_args
        if not getattr(model_args, "_auto_resumed", False):
            return None
        trainer_state = load_trainer_state(model_args.resume_path)
        if trainer_state is None:
            return None
        run_id = trainer_state.get("wandb_run_id")
        return str(run_id).strip() if run_id else None

    def _persist_run_id(self, run_id: str) -> None:
        run_id_path = self._run_id_path()
        os.makedirs(os.path.dirname(run_id_path), exist_ok=True)
        temporary_path = f"{run_id_path}.{os.getpid()}.tmp"
        with open(temporary_path, "w", encoding="utf-8") as run_id_file:
            run_id_file.write(f"{run_id}\n")
        os.replace(temporary_path, run_id_path)

    def _resolve_run_id(self) -> str:
        """Pick the run id: ``WANDB_RUN_ID``, the resumed checkpoint's, the stored one, or new."""
        env_run_id = os.environ.get("WANDB_RUN_ID", "").strip()
        if env_run_id:
            return env_run_id

        checkpoint_run_id = self._checkpoint_run_id()
        if checkpoint_run_id:
            return checkpoint_run_id

        model_args = self.config.model_args
        resume_requested = model_args.auto_resume or bool(model_args.resume_path)
        run_id_path = self._run_id_path()
        if resume_requested and os.path.isfile(run_id_path):
            with open(run_id_path, "r", encoding="utf-8") as run_id_file:
                persisted_run_id = run_id_file.read().strip()
            if persisted_run_id:
                return persisted_run_id

        return uuid.uuid4().hex

    def _init_platform(self) -> None:
        run_id = self._resolve_run_id()
        self._persist_run_id(run_id)
        run = wandb.init(
            project=self.config.log_args.project,
            name=self.config.log_args.run_name,
            group=self.config.log_args.group,
            config=self.config.to_dict(),
            id=run_id,
            resume="allow",
        )
        self.run_id = run.id if run is not None else run_id
        self.run = run
        self.platform = wandb

    def _convert_to_platform(self, value: Any) -> Any:
        if isinstance(value, LogImage):
            return wandb.Image(value.get_value(), caption=value.caption)
        return value

    def _log_impl(self, data: Dict, step: int) -> None:
        self.platform.log(data, step=step)
