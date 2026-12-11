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

"""Data arguments: the training prompts and how they are preprocessed."""

from dataclasses import dataclass
from typing import Literal, Optional

from .abc import ArgABC


@dataclass(repr=False)
class DataArguments(ArgABC):
    """Prompt data and its preprocessing (the ``data:`` block of a config)."""

    # Folder holding the prompt splits, one `<split>.txt` per split with one prompt per line.
    dataset_dir: str = "data"
    # Split this run trains on: the prompts are read from `<dataset_dir>/<train_split>.txt`.
    train_split: str = "train"
    # Where the encoded prompts are cached; a cache is keyed by its content and reused.
    cache_dir: str = "~/.cache/imago/datasets"
    # Re-encode even when a matching cache exists.
    force_reprocess: bool = False
    preprocessing_batch_size: int = 8
    # "local": the processes of each node split the prompts among themselves and merge on that
    # node. "global": all processes of all nodes share the work (needs a shared filesystem).
    preprocess_parallelism: Literal["global", "local"] = "local"
    # Use only the first N prompts of a split.
    max_dataset_size: Optional[int] = None
    dataloader_num_workers: int = 4

    def __post_init__(self):
        if self.preprocess_parallelism not in ("global", "local"):
            raise ValueError(
                "preprocess_parallelism must be 'local' or 'global', got "
                f"{self.preprocess_parallelism!r}."
            )
