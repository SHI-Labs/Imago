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

"""Text prompts and the on-disk cache of their text-encoder outputs.

A split is the file ``<dataset_dir>/<split>.txt`` with one prompt per line. Prompts are encoded
once, in parallel on all ranks, into a HuggingFace ``datasets`` directory named by a fingerprint
of everything that determines the encoder outputs; later runs with the same fingerprint reuse it.
"""

import hashlib
import inspect
import json
import os
import shutil
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Protocol, Set

import torch
from datasets import Dataset as HFDataset
from datasets import load_from_disk
from datasets.utils.logging import disable_progress_bar
from torch.utils.data import Dataset

from ..utils.logger_utils import setup_logger

logger = setup_logger(__name__, rank_zero_only=True)


class PreprocessCallable(Protocol):
    """Encodes a batch of prompts into the tensors the model consumes."""

    def __call__(self, prompt: List[str], **kwargs: Any) -> Dict[str, Any]: ...


# Prompts


def load_prompts(dataset_dir: str, split: str, max_dataset_size: Optional[int] = None) -> List[str]:
    """Read the prompts of ``<dataset_dir>/<split>.txt``, one per non-empty line.

    Args:
        dataset_dir: Directory holding the split files.
        split: Name of the split.
        max_dataset_size: Keep only this many leading prompts.
    """
    path = os.path.join(os.path.expanduser(dataset_dir), f"{split}.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find {path}")
    with open(path, "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]
    logger.info(f"Loaded {len(prompts)} prompts from {path}")
    if max_dataset_size is not None and len(prompts) > max_dataset_size:
        prompts = prompts[:max_dataset_size]
        logger.info(f"Dataset size limited to {max_dataset_size} samples.")
    return prompts


# Cache fingerprint


def compute_cache_path(
    dataset_dir: str,
    split: str,
    cache_dir: str,
    max_dataset_size: Optional[int],
    preprocess_func: Callable,
    preprocess_kwargs: Dict[str, Any],
    extra_hash_strs: Optional[List[str]] = None,
) -> str:
    """Return the cache directory for one split, named by a fingerprint of its content.

    The fingerprint covers the dataset name, the split, the size limit, the source code of
    ``preprocess_func``, the keyword arguments that reach the prompt encoder, and
    ``extra_hash_strs`` (model identity, prompt subset). Anything else, such as optimiser or
    sampling settings, leaves the cache valid.
    """
    dataset_name = os.path.basename(dataset_dir)
    size_limit = str(max_dataset_size) if max_dataset_size else "full"
    func_hash = hashlib.md5(f"func0:{_function_hash(preprocess_func)}".encode()).hexdigest()[:16]
    hashable_kwargs = _select_cache_relevant_kwargs(preprocess_func, preprocess_kwargs)
    kwargs_hash = hashlib.md5(str(sorted(hashable_kwargs.items())).encode()).hexdigest()[:16]
    extra_hash = "|".join(extra_hash_strs) if extra_hash_strs else ""

    combined = f"{dataset_name}|{split}|{size_limit}|{func_hash}|{kwargs_hash}|{extra_hash}"
    fingerprint = hashlib.md5(combined.encode()).hexdigest()
    return os.path.join(os.path.expanduser(cache_dir), fingerprint)


def _function_hash(func: Callable) -> str:
    """Hash a function by its source; a bound method also by the class of its instance."""
    class_prefix = ""
    if hasattr(func, "__self__"):
        class_prefix = f"{func.__self__.__class__.__qualname__}:"
    try:
        signature = class_prefix + "".join(inspect.getsource(func).split())
    except (TypeError, OSError):
        # No source available (built-in or dynamically defined): fall back to the qualified name.
        module = inspect.getmodule(func)
        module_name = module.__name__ if module else "unknown"
        func_name = getattr(func, "__qualname__", getattr(func, "__name__", "anonymous"))
        signature = class_prefix + f"{module_name}.{func_name}"
    return hashlib.md5(signature.encode()).hexdigest()[:16]


def _named_params(func: Callable) -> Set[str]:
    """Names of the explicit parameters of ``func`` (no ``self``, ``*args`` or ``**kwargs``)."""
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return set()
    variadic = (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    return {p.name for p in sig.parameters.values() if p.kind not in variadic} - {"self"}


def _select_cache_relevant_kwargs(
    preprocess_func: Callable, preprocess_kwargs: Dict[str, Any]
) -> Dict[str, Any]:
    """Keep the keyword arguments that can change the encoder outputs.

    These are the explicit parameters of ``preprocess_func`` and, when it is an adapter method
    that forwards ``**kwargs``, those of the adapter's ``encode_prompt``. If no parameter name
    can be determined, every argument is kept: hashing too much only costs a re-encode.
    """
    relevant_keys = _named_params(preprocess_func)
    forwards_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in inspect.signature(preprocess_func).parameters.values()
    )
    if forwards_kwargs and hasattr(preprocess_func, "__self__"):
        encoder = getattr(preprocess_func.__self__, "encode_prompt", None)
        if callable(encoder):
            relevant_keys |= _named_params(encoder)

    if not relevant_keys:
        return dict(preprocess_kwargs)
    return {k: v for k, v in preprocess_kwargs.items() if k in relevant_keys}


# Building the cache: every rank encodes one shard, one rank consolidates them


def shard_bounds(num_rows: int, shard_index: int, num_shards: int) -> range:
    """Rows of shard ``shard_index`` when ``num_rows`` rows are cut into contiguous shards."""
    shard_size = num_rows // num_shards
    start = shard_index * shard_size
    end = start + shard_size if shard_index < num_shards - 1 else num_rows
    return range(start, end)


def _shard_suffix(shard_index: int, num_shards: int) -> str:
    """File-name suffix of a shard; the second number is the last shard index."""
    return f"_shard{shard_index:04d}of{num_shards - 1:04d}"


def part_arrow_path(cache_path: str, shard_index: int, num_shards: int) -> str:
    """Arrow file of one shard inside the build directory ``<cache_path>.tmp``."""
    cache_path = os.path.expanduser(cache_path)
    return os.path.join(
        cache_path + ".tmp",
        "_parts",
        f"rank_{shard_index:04d}_of_{num_shards:04d}",
        f"cache-{os.path.basename(cache_path)}{_shard_suffix(shard_index, num_shards)}.arrow",
    )


def _move_to_cpu(obj: Any) -> Any:
    """Recursively move tensors to CPU within nested lists."""
    if isinstance(obj, torch.Tensor):
        return obj.cpu()
    if isinstance(obj, list):
        return [_move_to_cpu(x) for x in obj]
    return obj


def _encode_batch(
    batch: Dict[str, List[str]],
    preprocess_func: PreprocessCallable,
    preprocess_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """Encode one batch of prompts into per-prompt rows on CPU."""
    encoded = preprocess_func(**{"prompt": batch["prompt"], **preprocess_kwargs})
    rows: Dict[str, Any] = {"prompt": batch["prompt"]}
    for key, value in encoded.items():
        if isinstance(value, torch.Tensor):
            # Batch tensor: move once, then split into one tensor per prompt
            rows[key] = list(torch.unbind(value.cpu(), dim=0))
        elif isinstance(value, list):
            # Per-prompt tensors of different shapes
            rows[key] = [_move_to_cpu(x) for x in value]
        else:
            rows[key] = value
    return rows


def encode_shard(
    prompts: List[str],
    cache_path: str,
    shard_index: int,
    num_shards: int,
    preprocess_func: PreprocessCallable,
    preprocess_kwargs: Dict[str, Any],
    batch_size: int,
    force_reprocess: bool,
    split: str,
) -> None:
    """Encode this rank's shard of ``prompts`` into its Arrow file under the build directory.

    An Arrow file left by an interrupted attempt is reused unless ``force_reprocess`` is set.
    """
    shard = HFDataset.from_dict(
        {"prompt": [prompts[i] for i in shard_bounds(len(prompts), shard_index, num_shards)]}
    )
    fingerprint = os.path.basename(cache_path)
    desc = f"[Preprocessing {split} dataset]"
    if num_shards > 1:
        fingerprint += _shard_suffix(shard_index, num_shards)
        desc += f" Shard {shard_index:04d}/{num_shards - 1:04d}"

    arrow_path = part_arrow_path(cache_path, shard_index, num_shards)
    os.makedirs(os.path.dirname(arrow_path), exist_ok=True)
    if shard_index > 0:
        # One progress bar (shard 0) is enough for all ranks.
        disable_progress_bar()
    shard.map(
        _encode_batch,
        batched=True,
        batch_size=batch_size,
        fn_kwargs={"preprocess_func": preprocess_func, "preprocess_kwargs": preprocess_kwargs},
        remove_columns=shard.column_names,
        new_fingerprint=fingerprint,
        cache_file_name=arrow_path,
        desc=desc,
        load_from_cache_file=not force_reprocess,
    )


def consolidate_parts(cache_path: str, num_shards: int, split: Optional[str] = None) -> None:
    """Turn the build directory with all shards into the final cache directory.

    Writes the ``state.json`` and ``dataset_info.json`` that make ``<cache_path>.tmp`` loadable
    with ``load_from_disk`` (the shard files stay where they are, listed in shard order) and
    renames it to ``cache_path``.

    Raises:
        FileNotFoundError: If the build directory or a shard file is missing.
    """
    cache_path = os.path.expanduser(cache_path)
    build_dir = cache_path + ".tmp"
    if not os.path.isdir(build_dir):
        raise FileNotFoundError(
            f"expected build dir for consolidation, missing: {build_dir} "
            f"(merged_cache_path={cache_path})"
        )
    part_paths = [part_arrow_path(cache_path, i, num_shards) for i in range(num_shards)]
    for p in part_paths:
        if not os.path.isfile(p):
            raise FileNotFoundError(
                f"expected per-rank arrow file, missing: {p} "
                f"(merged_cache_path={cache_path}, num_shards={num_shards})"
            )

    template = HFDataset.from_file(part_paths[0])
    state = {
        "_data_files": [{"filename": os.path.relpath(p, build_dir)} for p in part_paths],
        "_fingerprint": os.path.basename(cache_path),
        "_format_columns": None,
        "_format_kwargs": {},
        "_format_type": None,
        "_output_all_columns": False,
        "_split": split,
    }
    with open(os.path.join(build_dir, "state.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    dataset_info = asdict(template.info)
    with open(os.path.join(build_dir, "dataset_info.json"), "w", encoding="utf-8") as f:
        json.dump({k: dataset_info[k] for k in sorted(dataset_info)}, f, indent=2)
    if os.path.exists(cache_path):
        shutil.rmtree(cache_path)
    os.replace(build_dir, cache_path)


# Dataset


class PromptDataset(Dataset):
    """Encoded prompts of one split, addressed by the prompt's index in the split.

    Args:
        cache_path: Cache directory written by :func:`consolidate_parts`.
        prompts: All prompts of the split.
        indices: Sorted indices of the prompts that are in the cache; ``None`` means all.

    Raises:
        RuntimeError: If the cached rows are not the expected prompts (a stale cache).
    """

    def __init__(self, cache_path: str, prompts: List[str], indices: Optional[List[int]] = None):
        self.rows = load_from_disk(cache_path)
        try:
            self.rows.set_format(type="torch", columns=self.rows.column_names)
        except Exception:
            pass
        self.num_prompts = len(prompts)
        self._row_of = None if indices is None else {int(o): p for p, o in enumerate(indices)}

        expected = prompts if indices is None else [prompts[i] for i in indices]
        cached = self.rows["prompt"][:]
        mismatches = [j for j in range(min(len(cached), len(expected))) if cached[j] != expected[j]]
        if len(cached) != len(expected) or mismatches:
            raise RuntimeError(
                f"The prompt cache {cache_path} does not match the prompt file "
                f"({len(cached)} rows for {len(expected)} prompts, {len(mismatches)} mismatches, "
                f"e.g. {mismatches[:3]}); set data.force_reprocess=true to rebuild it."
            )

    def __len__(self) -> int:
        return self.num_prompts

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if self._row_of is None:
            return self.rows[index]
        row = self._row_of.get(int(index))
        if row is None:
            raise IndexError(
                f"Prompt {index} is not in the cache: only the prompts this run draws were encoded."
            )
        return self.rows[row]

    @staticmethod
    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Stack same-shape tensors along a new batch dimension; keep everything else as lists."""
        if not batch:
            return {}

        collated_batch = {}
        for key in batch[0].keys():
            values = [sample[key] for sample in batch]
            if all(isinstance(v, torch.Tensor) for v in values) and all(
                v.shape == values[0].shape for v in values
            ):
                collated_batch[key] = torch.stack(values, dim=0)
            else:
                collated_batch[key] = values
        return collated_batch
