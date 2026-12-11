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

"""Training dataloader: encode the prompts a run will draw, cache them, sample them in groups."""

import hashlib
import json
import os
import shutil
from typing import List, Literal, Optional, Tuple

from accelerate import Accelerator
from torch.utils.data import DataLoader

from ..hparams import Arguments
from ..utils.base import filter_kwargs
from ..utils.logger_utils import setup_logger
from .dataset import (
    PreprocessCallable,
    PromptDataset,
    compute_cache_path,
    consolidate_parts,
    encode_shard,
    load_prompts,
)
from .sampler import GroupContiguousSampler

logger = setup_logger(__name__, rank_zero_only=False)

# The tokenizer is used before the DataLoader forks its workers; its own thread pool would
# then warn about (and risk) deadlocks.
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _get_local_process_info(accelerator: Accelerator) -> Tuple[int, int]:
    """Return this process's rank on its node and the number of processes on the node.

    Prefers the environment variables set by ``torchrun`` / ``accelerate launch`` and falls back
    to the accelerator.
    """
    local_rank = int(os.environ.get("LOCAL_RANK", accelerator.local_process_index))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
    if local_world_size == 1 and accelerator.num_processes > 1:
        num_machines = int(os.environ.get("NUM_MACHINES", os.environ.get("NNODES", 1)))
        local_world_size = accelerator.num_processes // num_machines
    return local_rank, local_world_size


def _build_cache(
    prompts: List[str],
    cache_path: str,
    split: str,
    accelerator: Accelerator,
    preprocess_func: PreprocessCallable,
    preprocess_kwargs: dict,
    batch_size: int,
    force_reprocess: bool,
    preprocess_parallelism: Literal["global", "local"],
) -> None:
    """Encode ``prompts`` on all ranks and consolidate the shards under ``cache_path``.

    Every rank writes one Arrow shard into the build directory ``<cache_path>.tmp``; a single
    owner then adds the dataset metadata and renames the directory to ``cache_path``.

    ``preprocess_parallelism`` selects who shares the work:

    - ``"local"``: the ranks of one node. Every node builds its own copy, so ``cache_path`` must
      be on node-local storage.
    - ``"global"``: all ranks of all nodes, which requires ``cache_path`` on a shared filesystem.
    """
    distributed = accelerator.num_processes > 1
    if not distributed:
        shard_index, num_shards, is_owner = 0, 1, True
    elif preprocess_parallelism == "local":
        shard_index, num_shards = _get_local_process_info(accelerator)
        is_owner = accelerator.is_local_main_process
    else:
        shard_index, num_shards = accelerator.process_index, accelerator.num_processes
        is_owner = accelerator.is_main_process

    build_dir = cache_path + ".tmp"
    sentinel = os.path.join(build_dir, "_build_meta.json")

    def _meta_matches() -> bool:
        try:
            with open(sentinel) as f:
                return json.load(f).get("num_shards") == num_shards
        except (json.JSONDecodeError, OSError):
            # Missing or truncated by an interrupted run: treat the build dir as stale.
            return False

    # 1. The owner prepares the build dir. Shards left by an interrupted attempt are reused
    #    unless the number of shards changed in between.
    if is_owner:
        if os.path.exists(build_dir) and not _meta_matches():
            logger.warning(f"Wiping stale build dir {build_dir} (num_shards changed)")
            shutil.rmtree(build_dir)
        os.makedirs(build_dir, exist_ok=True)
        if not os.path.isfile(sentinel):
            with open(sentinel, "w") as f:
                json.dump({"num_shards": num_shards}, f)
    if distributed:
        accelerator.wait_for_everyone()

    # 2. Every rank encodes its shard.
    logger.info(f"Preprocessing {split} dataset shard {shard_index:04d}/{num_shards - 1:04d}")
    encode_shard(
        prompts,
        cache_path,
        shard_index,
        num_shards,
        preprocess_func=preprocess_func,
        preprocess_kwargs=preprocess_kwargs,
        batch_size=batch_size,
        force_reprocess=force_reprocess,
        split=split,
    )
    if distributed:
        accelerator.wait_for_everyone()

    # 3. The owner consolidates the shards.
    if is_owner:
        consolidate_parts(cache_path, num_shards, split=split)
        logger.info(f"Consolidated {num_shards} part(s) for {split} split -> {cache_path}")
    if distributed:
        accelerator.wait_for_everyone()


def _sampler_epoch_advance(nb: int, num_workers: int, prefetch_factor: int = 2) -> int:
    """Number of sampler epochs the DataLoader runs ahead of the trainer within one epoch.

    The trainer consumes ``nb`` batches per epoch, but worker processes prefetch
    ``prefetch_factor * num_workers`` more, which come from the following sampler epochs.
    """
    draws = prefetch_factor * num_workers + nb if num_workers > 0 else nb
    return max(1, (draws - 1) // nb)


def _drawn_prompt_indices(
    sampler: GroupContiguousSampler, max_epochs: Optional[int], num_workers: int
) -> Optional[List[int]]:
    """Sorted indices of the prompts a run of ``max_epochs`` epochs can draw.

    Returns ``None`` when all prompts must be encoded: the run has no epoch limit, or it draws
    the whole split anyway.
    """
    if max_epochs is None or max_epochs < 0:
        return None
    advance = _sampler_epoch_advance(sampler.num_batches_per_epoch, num_workers)
    needed = set()
    # The trainer sets the sampler to its own epoch before every rollout phase, and the
    # DataLoader workers prefetch up to `advance` further sampler epochs; two more epochs are
    # a safety margin.
    for epoch in range(max_epochs + advance + 2):
        needed.update(sampler.epoch_prompts(epoch))
    if len(needed) >= sampler.dataset_size:
        return None
    return sorted(needed)


def get_dataloader(
    config: Arguments,
    accelerator: Accelerator,
    preprocess_func: PreprocessCallable,
) -> DataLoader:
    """Create the training dataloader of the split ``data.train_split``.

    Prompts are read from ``<data.dataset_dir>/<data.train_split>.txt``. Their text-encoder
    outputs are computed once with ``preprocess_func`` (in parallel on all ranks) and cached
    under ``data.cache_dir``; a matching cache from an earlier run is reused. Only the prompts
    the run will draw during its ``train.max_epochs`` epochs are encoded.

    Args:
        config: Training configuration.
        accelerator: Accelerator of the run.
        preprocess_func: Encodes a batch of prompts (the model adapter's ``preprocess_func``).

    Returns:
        The dataloader, which yields the encoded prompt of one prompt group at a time, repeated
        ``train.group_size`` times and collated.
    """
    data_args = config.data_args
    training_args = config.training_args
    split = data_args.train_split

    prompts = load_prompts(data_args.dataset_dir, split, data_args.max_dataset_size)
    sampler = GroupContiguousSampler(
        dataset_size=len(prompts),
        group_size=training_args.group_size,
        prompts_per_epoch=training_args.prompts_per_epoch,
        num_replicas=accelerator.num_processes,
        rank=accelerator.process_index,
        seed=training_args.seed,
    )

    # The prompt encoder picks the training arguments it knows; unset ones keep its defaults.
    preprocess_kwargs = filter_kwargs(
        preprocess_func,
        **{key: value for key, value in dict(**training_args).items() if value is not None},
    )
    extra_hash_strs = [config.model_args.model_type, config.model_args.model_name_or_path]
    indices = _drawn_prompt_indices(
        sampler, training_args.max_epochs, data_args.dataloader_num_workers
    )
    if indices is not None:
        digest = hashlib.md5(",".join(map(str, indices)).encode()).hexdigest()[:12]
        extra_hash_strs.append(f"subset{len(indices)}of{len(prompts)}-{digest}")
        if accelerator.is_local_main_process:
            logger.info(
                f"{split}: {training_args.max_epochs} epochs draw {len(indices)} of "
                f"{len(prompts)} prompts; only those are preprocessed"
            )

    cache_path = compute_cache_path(
        dataset_dir=data_args.dataset_dir,
        split=split,
        cache_dir=data_args.cache_dir,
        max_dataset_size=data_args.max_dataset_size,
        preprocess_func=preprocess_func,
        preprocess_kwargs=preprocess_kwargs,
        extra_hash_strs=extra_hash_strs,
    )
    if os.path.exists(cache_path) and not data_args.force_reprocess:
        if accelerator.is_local_main_process:
            logger.info(f"Loading {split} dataset from cache: {cache_path}")
    else:
        _build_cache(
            prompts if indices is None else [prompts[i] for i in indices],
            cache_path,
            split,
            accelerator,
            preprocess_func=preprocess_func,
            preprocess_kwargs=preprocess_kwargs,
            batch_size=data_args.preprocessing_batch_size,
            force_reprocess=data_args.force_reprocess,
            preprocess_parallelism=data_args.preprocess_parallelism,
        )

    return DataLoader(
        PromptDataset(cache_path, prompts, indices),
        batch_sampler=sampler,
        num_workers=data_args.dataloader_num_workers,
        pin_memory=True,
        collate_fn=PromptDataset.collate_fn,
    )
