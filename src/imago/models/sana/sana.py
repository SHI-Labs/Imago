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

"""SANA text-to-image adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from diffusers.pipelines.pixart_alpha.pipeline_pixart_alpha import (
    ASPECT_RATIO_512_BIN,
    ASPECT_RATIO_1024_BIN,
)
from diffusers.pipelines.pixart_alpha.pipeline_pixart_sigma import ASPECT_RATIO_2048_BIN
from diffusers.pipelines.sana.pipeline_sana import ASPECT_RATIO_4096_BIN, SanaPipeline

from ...samples import BaseSample
from ..abc import BaseAdapter, dave_attenuate

# Prompt-enhancement instruction that the SANA pipeline prepends to every prompt.
SANA_COMPLEX_HUMAN_INSTRUCTION: Tuple[str, ...] = (
    "Given a user prompt, generate an 'Enhanced prompt' that provides detailed visual "
    "descriptions suitable for image generation. Evaluate the level of detail in the user prompt:",
    "- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, "
    "and spatial relationships to create vivid and concrete scenes.",
    "- If the prompt is already detailed, refine and enhance the existing details slightly "
    "without overcomplicating.",
    "Here are examples of how to transform or refine prompts:",
    "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round "
    "shape, sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red "
    "flowers.",
    "- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, "
    "featuring glowing street lamps, a diverse crowd of people in colorful clothing, and a "
    "double-decker bus passing by towering glass skyscrapers.",
    "Please generate only the enhanced description for the prompt below and avoid including any "
    "additional commentary or evaluations:",
    "User Prompt: ",
)

# Aspect-ratio buckets of the SANA checkpoints, by transformer ``sample_size``.
_ASPECT_RATIO_BINS = {
    16: ASPECT_RATIO_512_BIN,
    32: ASPECT_RATIO_1024_BIN,
    64: ASPECT_RATIO_2048_BIN,
    128: ASPECT_RATIO_4096_BIN,
}


@dataclass
class SanaSample(BaseSample):
    """SANA sample; ``prompt_attention_mask`` accompanies ``prompt_embeds`` in ``forward``."""

    prompt_attention_mask: Optional[torch.Tensor] = None


class SanaAdapter(BaseAdapter):
    """Adapter of the diffusers SANA pipeline."""

    def load_pipeline(self) -> SanaPipeline:
        return SanaPipeline.from_pretrained(
            self.model_args.model_name_or_path,
            low_cpu_mem_usage=False,
        )

    def _tokenize_prompt_ids(
        self,
        prompt: List[str],
        device: torch.device,
        max_sequence_length: int,
    ) -> torch.Tensor:
        """Return the token ids of the instruction-prefixed prompts that the text encoder keeps."""
        instruction = "\n".join(SANA_COMPLEX_HUMAN_INSTRUCTION)
        processed = self.pipeline._text_preprocessing(prompt, clean_caption=False)
        processed = [instruction + item for item in processed]
        max_length = len(self.pipeline.tokenizer.encode(instruction)) + max_sequence_length - 2
        token_ids = self.pipeline.tokenizer(
            processed,
            padding="max_length",
            max_length=max_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        ).input_ids
        # Like the pipeline: keep the BOS token and the last ``max_sequence_length - 1`` tokens.
        select_index = [0] + list(range(-max_sequence_length + 1, 0))
        return token_ids[:, select_index].to(device)

    def encode_prompt(
        self,
        prompt: List[str],
        max_sequence_length: int = 300,
    ) -> Dict[str, torch.Tensor]:
        """Encode prompts with SANA's Gemma text encoder.

        Returns:
            ``prompt_ids``, ``prompt_embeds`` and ``prompt_attention_mask``, one row per prompt.
        """
        device = self.pipeline.text_encoder.device
        prompt_embeds, prompt_attention_mask, _, _ = self.pipeline.encode_prompt(
            prompt=prompt,
            do_classifier_free_guidance=False,
            num_images_per_prompt=1,
            device=device,
            clean_caption=False,
            max_sequence_length=max_sequence_length,
            complex_human_instruction=SANA_COMPLEX_HUMAN_INSTRUCTION,
        )
        prompt_ids = self._tokenize_prompt_ids(prompt, device, max_sequence_length)
        return {
            "prompt_ids": prompt_ids,
            "prompt_embeds": prompt_embeds,
            "prompt_attention_mask": prompt_attention_mask,
        }

    def decode_latents(
        self,
        latents: torch.Tensor,
        original_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Decode DC-AE latents ``(B, 32, H/32, W/32)`` into images ``(B, 3, H, W)`` in [0, 1].

        ``original_size`` is the requested ``(height, width)`` when the latents were generated
        at a binned resolution; the images are resized and cropped back to it.
        """
        latents = latents.to(self.pipeline.vae.dtype)
        images = self.pipeline.vae.decode(
            latents / self.pipeline.vae.config.scaling_factor,
            return_dict=False,
        )[0]
        if original_size is not None:
            original_height, original_width = original_size
            images = self.pipeline.image_processor.resize_and_crop_tensor(
                images,
                original_width,
                original_height,
            )
        return self.pipeline.image_processor.postprocess(images, output_type="pt")

    def _resolve_generation_size(self, height: int, width: int) -> Tuple[int, int]:
        """Map a requested size to the closest aspect-ratio bucket the checkpoint was trained on."""
        sample_size = self.transformer_config.sample_size
        if sample_size not in _ASPECT_RATIO_BINS:
            raise ValueError(
                "SANA resolution binning requires transformer sample_size in "
                f"{sorted(_ASPECT_RATIO_BINS)}, got {sample_size}."
            )
        return self.pipeline.image_processor.classify_height_width_bin(
            height,
            width,
            ratios=_ASPECT_RATIO_BINS[sample_size],
        )

    def _install_dave_hooks(self) -> None:
        """Hook every transformer block; its output holds image tokens only (B, tokens, dim)."""

        def make_hook(block_index: int):
            def hook(module, args, output):
                scale = self._dave_scale_for(block_index)
                return output if scale is None else dave_attenuate(output, scale)

            return hook

        for index, block in enumerate(self.pipeline.transformer.transformer_blocks):
            block.register_forward_hook(make_hook(index))

    @torch.no_grad()
    def inference(
        self,
        prompt: List[str],
        prompt_ids: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_attention_mask: torch.Tensor,
        branch_group_size: int,
        branch_timestep_range: Tuple[float, float],
        branch_seed: int,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 20,
        dave_scale: Sequence[float] = (),
        dave_steps: Sequence[int] = (),
        dave_blocks: Optional[Sequence[int]] = None,
    ) -> List[SanaSample]:
        """Roll out one prompt group with tree sampling and return one sample per image.

        Args:
            prompt: The group's prompt, repeated once per image.
            prompt_ids: Token ids from ``encode_prompt``, one row per image.
            prompt_embeds: Prompt embeddings from ``encode_prompt``, one row per image.
            prompt_attention_mask: Attention mask from ``encode_prompt``, one row per image.
            branch_group_size: Number of images in the group.
            branch_timestep_range: Noise-level range ``(t_lo, t_hi)`` of the branch step.
            branch_seed: Seed of the branch step draw.
            height: Image height; generation uses the closest aspect-ratio bucket.
            width: Image width.
            num_inference_steps: Number of denoising steps.
            dave_scale: DAVE feature scale for each entry of ``dave_steps``.
            dave_steps: Denoising steps at which DAVE is applied.
            dave_blocks: Indices of the transformer blocks whose output DAVE rescales; None
                selects every block.
        """
        group_size = int(branch_group_size)
        self._check_prompt_group(prompt, group_size)
        dave_scales = self._dave_schedule(dave_scale, dave_steps, dave_blocks)

        # The group shares one trajectory until the branch step: start from a batch of one.
        device = self.device
        prompt_embeds = self._group_leader(prompt_embeds, "prompt_embeds", group_size).to(device)
        prompt_attention_mask = self._group_leader(
            prompt_attention_mask, "prompt_attention_mask", group_size
        ).to(device)
        generation_height, generation_width = self._resolve_generation_size(height, width)
        latents = self.pipeline.prepare_latents(
            batch_size=1,
            num_channels_latents=self.transformer_config.in_channels,
            height=generation_height,
            width=generation_width,
            dtype=torch.float32,
            device=device,
            generator=None,
        )
        self.scheduler.set_timesteps(num_inference_steps, device=device)

        latents, sample_fields = self._branch_sampling_rollout(
            latents,
            self.scheduler.timesteps,
            {"prompt_embeds": prompt_embeds, "prompt_attention_mask": prompt_attention_mask},
            group_size=group_size,
            branch_range=branch_timestep_range,
            seed=branch_seed,
            dave_scales=dave_scales,
            latent_dtype=torch.float32,
        )

        original_size = (
            (height, width) if (generation_height, generation_width) != (height, width) else None
        )
        images = self.decode_latents(latents, original_size=original_size)
        return [
            SanaSample(
                image=images[index], prompt=prompt[index], prompt_ids=prompt_ids[index], **fields
            )
            for index, fields in enumerate(sample_fields)
        ]

    def forward(
        self,
        t: torch.Tensor,
        latents: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Velocity that the transformer predicts at ``(latents, t)``, in float32.

        Args:
            t: Timestep: a scalar, or one value per latent.
            latents: Latents ``(B, C, H, W)``.
            prompt_embeds: Gemma prompt embeddings.
            prompt_attention_mask: Attention mask of ``prompt_embeds``.
        """
        device = latents.device
        batch_size = latents.shape[0]
        timestep = torch.as_tensor(t, device=device).reshape(-1)
        if timestep.numel() == 1:
            timestep = timestep.expand(batch_size)
        elif timestep.numel() != batch_size:
            raise ValueError(
                f"t must contain one value or batch_size({batch_size}) values, got "
                f"{timestep.numel()}."
            )

        transformer_dtype = self.pipeline.transformer.dtype
        return self.transformer(
            hidden_states=latents.to(dtype=transformer_dtype),
            encoder_hidden_states=prompt_embeds.to(device=device, dtype=transformer_dtype),
            encoder_attention_mask=prompt_attention_mask.to(device=device),
            timestep=timestep * self.transformer_config.timestep_scale,
            return_dict=False,
        )[0].float()
