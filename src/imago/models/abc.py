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

"""Base class of the model adapters.

An adapter wraps a ``diffusers`` text-to-image pipeline whose transformer is fine-tuned. The
base class owns what is common to all backbones: component placement and precision, the EMA
rollout policy, the frozen reference weights of the velocity norm regularization, checkpoints,
and the rollout loop with tree sampling and DAVE.
"""

import os
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from accelerate import Accelerator
from diffusers.pipelines.pipeline_utils import DiffusionPipeline

from ..ema import EMAModuleWrapper, piecewise_linear_decay
from ..hparams import Arguments
from ..samples import BaseSample
from ..scheduler import SDESchedulerMixin, load_scheduler
from ..utils.base import filter_kwargs
from ..utils.logger_utils import setup_logger
from .checkpoint import AdapterCheckpointMixin

logger = setup_logger(__name__)

_LATENT_STORAGE_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def dave_attenuate(features: torch.Tensor, scale: float) -> torch.Tensor:
    """DAVE feature transform: rescale the token mean of ``features`` (batch, tokens, dim).

    ``h' = (h - mean_tokens(h)) + scale * mean_tokens(h)``, so ``scale = 1`` changes nothing and
    ``scale = 0`` removes the component shared by all tokens.
    """
    h = features.float()
    mean = h.mean(dim=1, keepdim=True)
    return ((h - mean) + scale * mean).to(features.dtype)


def _repeat_batch(value: Union[torch.Tensor, list], repeats: int) -> Union[torch.Tensor, list]:
    """Repeat every entry of a batch-first tensor or list ``repeats`` times."""
    if isinstance(value, torch.Tensor):
        return value.repeat_interleave(repeats, dim=0)
    return value * repeats


class BaseAdapter(AdapterCheckpointMixin, ABC):
    """Common machinery of the SANA, FLUX.2-Klein, Z-Image and ERNIE-Image adapters.

    Subclasses implement ``load_pipeline``, ``encode_prompt``, ``decode_latents``, the rollout
    ``inference``, the single transformer evaluation ``forward`` and ``_install_dave_hooks``.
    """

    def __init__(self, config: Arguments, accelerator: Accelerator):
        self.config = config
        self.accelerator = accelerator
        self.model_args = config.model_args
        self.training_args = config.training_args

        self.pipeline = self.load_pipeline()
        self.pipeline.scheduler = load_scheduler(
            pipeline_scheduler=self.pipeline.scheduler,
            scheduler_args=config.scheduler_args,
        )
        # The transformer as returned by ``accelerator.prepare`` (possibly wrapped).
        self._prepared_transformer: Optional[torch.nn.Module] = None
        self.ema_wrapper: Optional[EMAModuleWrapper] = None
        self._ref_ema: Optional[EMAModuleWrapper] = None
        self._initial_ref_weights: Optional[List[torch.Tensor]] = None
        # DAVE state read by the forward hooks: the scale of the current rollout step (None
        # outside DAVE steps), the transformer blocks it applies to (None: all) and, for
        # backbones whose blocks mix text and image tokens, the number of image tokens.
        self._dave_scale: Optional[float] = None
        self._dave_blocks: Optional[frozenset] = None
        self._dave_image_tokens: Optional[int] = None
        self._dave_hooks_installed = False

        self._load_resume_weights()
        self._freeze_components()
        self._mix_precision()
        if self.model_args.attn_backend is not None:
            self.pipeline.transformer.set_attention_backend(self.model_args.attn_backend)
        if self.training_args.enable_gradient_checkpointing:
            self.pipeline.transformer.enable_gradient_checkpointing()

    def _load_resume_weights(self) -> None:
        """Load ``model.resume_path``: a previous stage or the newest checkpoint of this run."""
        resume_path = self.model_args.resume_path
        if not resume_path:
            return
        if getattr(self.model_args, "_auto_resumed", False):
            # The run restarts from one of its own checkpoints, but the reference of the norm
            # regularization stays the weights the stage started from: keep a copy of them.
            initial_path = getattr(self.model_args, "_initial_ref_resume_path", None)
            if initial_path and os.path.normpath(initial_path) != os.path.normpath(resume_path):
                self.load_checkpoint(initial_path)
            self._initial_ref_weights = [
                p.detach().cpu().clone() for p in self.pipeline.transformer.parameters()
            ]
        self.load_checkpoint(resume_path)

    def post_init(self) -> None:
        """Create the EMA and reference weights; call after ``accelerator.prepare``."""
        self._init_ema()
        self._init_ref_parameters()

    # Components

    @abstractmethod
    def load_pipeline(self) -> DiffusionPipeline:
        """Load and return the diffusers pipeline."""

    @property
    def transformer(self) -> torch.nn.Module:
        """The transformer to call: the accelerator-prepared module once it exists."""
        if self._prepared_transformer is not None:
            return self._prepared_transformer
        return self.pipeline.transformer

    def set_prepared_transformer(self, module: torch.nn.Module) -> None:
        """Register the transformer returned by ``accelerator.prepare``."""
        self._prepared_transformer = module

    @property
    def transformer_config(self):
        return self.pipeline.transformer.config

    @property
    def scheduler(self) -> SDESchedulerMixin:
        return self.pipeline.scheduler

    @property
    def device(self) -> torch.device:
        return self.accelerator.device

    def move_components(self, names: Sequence[str], device: Union[torch.device, str]) -> None:
        """Move the named pipeline modules (e.g. ``"text_encoder"``, ``"vae"``) to ``device``."""
        for name in names:
            getattr(self.pipeline, name).to(device)

    def _freeze_components(self) -> None:
        """Train the whole transformer; freeze the text encoder and the VAE."""
        self.pipeline.text_encoder.requires_grad_(False).eval()
        self.pipeline.vae.requires_grad_(False).eval()
        self.pipeline.transformer.requires_grad_(True).train()

    def _mix_precision(self) -> None:
        """Keep master weights for the transformer and bfloat16 for the frozen modules."""
        for name, module in self.pipeline.components.items():
            if isinstance(module, torch.nn.Module):
                is_trained = name == "transformer"
                module.to(
                    dtype=self.model_args.master_weight_dtype if is_trained else torch.bfloat16
                )

    def get_trainable_parameters(self) -> List[torch.nn.Parameter]:
        return [p for p in self.transformer.parameters() if p.requires_grad]

    def log_trainable_parameters(self) -> None:
        parameters = list(self.transformer.parameters())
        total = sum(p.numel() for p in parameters)
        trainable = sum(p.numel() for p in parameters if p.requires_grad)
        size_gb = sum(p.numel() * p.element_size() for p in parameters) / 1024**3
        logger.info(
            f"Transformer parameters: {trainable:,d} trainable of {total:,d} ({size_gb:.2f} GB)"
        )

    def _is_fsdp2(self) -> bool:
        return self.accelerator.is_fsdp2

    # EMA and reference weights

    def _copy_device(self, name: str) -> torch.device:
        """Device of a weight copy configured as ``"cuda"`` (the training device) or ``"cpu"``."""
        return self.accelerator.device if name == "cuda" else torch.device("cpu")

    def _init_ema(self) -> None:
        """Create the EMA of the transformer weights, which serves as the rollout policy."""
        args = self.training_args
        self.ema_wrapper = EMAModuleWrapper(
            self.get_trainable_parameters(),
            decay_fn=piecewise_linear_decay(
                flat_steps=args.flat_steps, ramp_rate=args.ramp_rate, max_decay=args.ema_decay
            ),
            update_step_interval=args.ema_update_interval,
            device=self._copy_device(args.ema_device),
        )

    def ema_step(self, step: int) -> None:
        """Update the EMA weights after training step ``step``."""
        self.ema_wrapper.step(self.get_trainable_parameters(), optimization_step=step)

    def _init_ref_parameters(self) -> None:
        """Keep a frozen copy of the stage-initial weights as the norm regularization reference."""
        self._ref_ema = EMAModuleWrapper(
            self.get_trainable_parameters(),
            update_step_interval=0,
            device=self._copy_device(self.training_args.ref_param_device),
        )
        if self._initial_ref_weights is not None:
            # The transformer now holds a resumed checkpoint: restore the stage-initial weights.
            self._ref_ema.load_full_parameters(self._initial_ref_weights)
            self._initial_ref_weights = None
            logger.info("Restored the reference weights of the stage start after auto-resume.")

    def _reshard_fsdp2(self) -> None:
        for module in self.transformer.modules():
            if hasattr(module, "reshard"):
                module.reshard()

    @contextmanager
    def _use_parameters(self, weights: EMAModuleWrapper):
        """Run the block with ``weights`` loaded into the transformer, then restore it."""
        # Under FSDP2 the weights are swapped shard by shard, so the parameters must be in their
        # sharded state both when they are replaced and when they are restored.
        self._reshard_fsdp2()
        with weights.use_ema_parameters(self.get_trainable_parameters()):
            try:
                yield
            finally:
                self._reshard_fsdp2()

    def use_ema_parameters(self):
        """Context manager that runs its block with the EMA weights."""
        return self._use_parameters(self.ema_wrapper)

    def use_ref_parameters(self):
        """Context manager that runs its block with the frozen reference weights."""
        return self._use_parameters(self._ref_ema)

    # Prompt encoding

    def preprocess_func(self, prompt: List[str], **kwargs) -> Dict[str, Any]:
        """Encode a batch of prompts for the dataset cache; extra keyword arguments are filtered."""
        return self.encode_prompt(prompt, **filter_kwargs(self.encode_prompt, **kwargs))

    @abstractmethod
    def encode_prompt(self, prompt: List[str], **kwargs) -> Dict[str, Any]:
        """Encode prompts into the tensors (or per-prompt lists) consumed by ``inference``."""

    @abstractmethod
    def decode_latents(self, latents: torch.Tensor, **kwargs) -> torch.Tensor:
        """Decode latents into images."""

    # Rollout

    @property
    def latent_storage_dtype(self) -> Optional[torch.dtype]:
        return _LATENT_STORAGE_DTYPES.get(self.training_args.latent_storage_dtype)

    def cast_latents(
        self, latents: torch.Tensor, default_dtype: Optional[torch.dtype] = None
    ) -> torch.Tensor:
        """Cast latents to the storage dtype, clamping values that would overflow float16."""
        target = self.latent_storage_dtype or default_dtype
        if target is None or latents.dtype == target:
            return latents
        if target == torch.float16:
            abs_max = latents.abs().max().item()
            if abs_max > 65504.0:
                logger.warning(f"float16 overflow: abs_max={abs_max:.1f} > 65504, clamping.")
                latents = latents.clamp(-65504.0, 65504.0)
        return latents.to(target)

    @abstractmethod
    def _install_dave_hooks(self) -> None:
        """Register forward hooks that apply ``_dave_scale_for`` to the image features."""

    def _dave_scale_for(self, block_index: int) -> Optional[float]:
        """DAVE scale for a transformer block at the current rollout step (None: no change)."""
        if self._dave_blocks is not None and block_index not in self._dave_blocks:
            return None
        return self._dave_scale

    def _dave_schedule(
        self,
        dave_scale: Sequence[float],
        dave_steps: Sequence[int],
        dave_blocks: Optional[Sequence[int]],
    ) -> Dict[int, float]:
        """Arm DAVE for a rollout and return its scale per denoising step."""
        if not self._dave_hooks_installed:
            self._install_dave_hooks()
            self._dave_hooks_installed = True
        self._dave_blocks = None if dave_blocks is None else frozenset(dave_blocks)
        return {
            int(step): float(scale)
            for step, scale in zip(sorted(dave_steps), dave_scale, strict=True)
        }

    @staticmethod
    def _check_prompt_group(prompt: List[str], group_size: int) -> None:
        """A rollout call covers exactly one group: ``group_size`` copies of one prompt."""
        if group_size < 2:
            raise ValueError(f"branch_group_size must be at least 2; got {group_size}.")
        if len(prompt) != group_size or any(item != prompt[0] for item in prompt[1:]):
            raise ValueError(
                "Tree sampling requires one complete repeated prompt group per call."
            )

    @staticmethod
    def _group_leader(values: Union[torch.Tensor, list], name: str, group_size: int):
        """Return the first entry (batch of one) of a per-image input of one prompt group."""
        if len(values) != group_size:
            raise ValueError(
                f"{name} batch must equal branch_group_size={group_size}; got {len(values)}."
            )
        return values[:1]

    def _on_any_rank(self, flag: bool) -> bool:
        """Return whether ``flag`` is set on any rank (a collective call on every rank)."""
        reduced = torch.tensor(int(flag), dtype=torch.int32, device=self.device)
        torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.MAX)
        return bool(reduced.item())

    def _branch_sampling_rollout(
        self,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        conditioning: Dict[str, Union[torch.Tensor, list]],
        *,
        group_size: int,
        branch_range: Tuple[float, float],
        seed: int,
        dave_scales: Dict[int, float],
        latent_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """Denoise one prompt group with tree sampling and DAVE.

        The group shares a single trajectory (the prefix) up to a randomly drawn branch step.
        There the scheduler draws ``group_size`` independent transitions from the same state,
        and the trajectories continue separately. The branch state, its timestep and the
        velocity predicted there are returned with every sample: they are the single state the
        group is trained on.

        Args:
            latents: Initial noise of the shared prefix, batch of one.
            timesteps: Scheduler timesteps of the rollout.
            conditioning: Keyword arguments of ``forward`` for one image (batch of one).
            group_size: Number of images generated from the prompt.
            branch_range: Noise-level range ``(t_lo, t_hi)`` from which the branch step is drawn.
            seed: Seed of the branch step draw.
            dave_scales: DAVE feature scale per denoising step, from ``_dave_schedule``.
            latent_dtype: Latent dtype when no storage dtype is configured.

        Returns:
            The final latents (one row per image) and, per image, the sample fields that do not
            depend on the backbone: ``final_latent``, the ``branch_*`` cache and the conditioning
            entries.
        """
        branch_step = self.scheduler.sample_branch_step(
            branch_range,
            generator=torch.Generator().manual_seed(int(seed)),
        )
        latents = self.cast_latents(latents, default_dtype=latent_dtype)

        for step, t in enumerate(timesteps):
            self._dave_scale = dave_scales.get(step)
            is_branch_step = step == branch_step
            if is_branch_step:
                branch_latent = latents[0].detach().clone()

            # DAVE perturbs the branch forward, but training needs the unperturbed velocity of
            # the rollout policy at the branch state: evaluate it with an extra forward.
            needs_clean_velocity = is_branch_step and self._dave_scale is not None
            run_clean_forward = needs_clean_velocity
            if dave_scales and self._is_fsdp2():
                # FSDP2 gathers the parameters collectively in each forward, so every rank must
                # run the same number of forwards even if only one of them needs the result.
                run_clean_forward = self._on_any_rank(needs_clean_velocity)
            clean_velocity = None
            if run_clean_forward:
                dave_scale, self._dave_scale = self._dave_scale, None
                try:
                    clean = self.forward(
                        t=t,
                        latents=latents[:1],
                        **{name: value[:1] for name, value in conditioning.items()},
                    )
                finally:
                    self._dave_scale = dave_scale
                if needs_clean_velocity:
                    clean_velocity = clean[0].detach().clone()

            velocity = self.forward(t=t, latents=latents, **conditioning)
            next_latents = self.scheduler.step(
                velocity, latents, step, branch_size=group_size if is_branch_step else 1
            )
            latents = self.cast_latents(next_latents, default_dtype=latent_dtype)

            if is_branch_step:
                branch_velocity = (
                    clean_velocity if clean_velocity is not None else velocity[0].detach().clone()
                )
                conditioning = {
                    name: _repeat_batch(value, group_size) for name, value in conditioning.items()
                }

        self._dave_scale = None

        sample_fields = [
            {
                "final_latent": latents[index],
                "branch_timestep": timesteps[branch_step].detach().clone(),
                "branch_latent": branch_latent,
                "branch_velocity": branch_velocity,
                **{name: value[index] for name, value in conditioning.items()},
            }
            for index in range(group_size)
        ]
        return latents, sample_fields

    @abstractmethod
    def inference(self, *args, **kwargs) -> List[BaseSample]:
        """Roll out one prompt group and return one sample per generated image."""

    @abstractmethod
    def forward(self, *args, **kwargs) -> torch.Tensor:
        """Velocity (float32) that the transformer predicts at one state."""
