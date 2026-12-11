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

"""Z-Image text-to-image adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline

from ...samples import BaseSample
from ...scheduler import set_scheduler_timesteps
from ..abc import BaseAdapter, dave_attenuate


def _get_z_image_inference_sigmas(num_inference_steps: int) -> List[float]:
    """Build the positive sigma grid used by the official Z-Image pipeline."""
    return torch.linspace(
        1.0,
        1.0 / num_inference_steps,
        num_inference_steps,
        dtype=torch.float32,
    ).tolist()


@dataclass
class ZImageSample(BaseSample):
    """Z-Image sample; ``prompt_embeds`` holds the embeddings of the non-padding tokens only."""


class ZImageAdapter(BaseAdapter):
    """Adapter of the diffusers Z-Image pipeline."""

    def load_pipeline(self) -> ZImagePipeline:
        return ZImagePipeline.from_pretrained(
            self.model_args.model_name_or_path, low_cpu_mem_usage=False
        )

    def encode_prompt(
        self,
        prompt: List[str],
        max_sequence_length: int = 512,
    ) -> Dict[str, Union[List[torch.Tensor], torch.Tensor]]:
        """Encode prompts with the Qwen text encoder.

        Returns:
            ``prompt_embeds``, a list with one ``(tokens, dim)`` tensor per prompt holding the
            embeddings of its non-padding tokens, and the padded token ids ``prompt_ids``.
        """
        tokenizer = self.pipeline.tokenizer
        device = self.pipeline.text_encoder.device
        templated = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_item}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            for prompt_item in prompt
        ]
        text_inputs = tokenizer(
            templated,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_tensors="pt",
        )
        prompt_ids = text_inputs.input_ids.to(device)
        prompt_masks = text_inputs.attention_mask.to(device).bool()
        hidden = self.pipeline.text_encoder(
            input_ids=prompt_ids,
            attention_mask=prompt_masks,
            output_hidden_states=True,
        ).hidden_states[-2]
        return {
            "prompt_embeds": [hidden[i][prompt_masks[i]] for i in range(len(hidden))],
            "prompt_ids": prompt_ids,
        }

    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents ``(B, C, H/8, W/8)`` into images ``(B, 3, H, W)`` in [0, 1]."""
        vae = self.pipeline.vae
        latents = latents.to(vae.dtype)
        latents = (latents / vae.config.scaling_factor) + vae.config.shift_factor
        images = vae.decode(latents, return_dict=False)[0]
        return self.pipeline.image_processor.postprocess(images, output_type="pt")

    def _install_dave_hooks(self) -> None:
        """Hook every main layer; its output is the sequence ``[image tokens, text tokens]``."""

        def make_hook(layer_index: int):
            def hook(module, args, output):
                scale = self._dave_scale_for(layer_index)
                if scale is None:
                    return output
                num_image_tokens = self._dave_image_tokens
                output = output.clone()
                output[:, :num_image_tokens] = dave_attenuate(output[:, :num_image_tokens], scale)
                return output

            return hook

        for index, layer in enumerate(self.pipeline.transformer.layers):
            layer.register_forward_hook(make_hook(index))

    @torch.no_grad()
    def inference(
        self,
        prompt: List[str],
        prompt_ids: torch.Tensor,
        prompt_embeds: Union[torch.Tensor, List[torch.Tensor]],
        branch_group_size: int,
        branch_timestep_range: Tuple[float, float],
        branch_seed: int,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 50,
        dave_scale: Sequence[float] = (),
        dave_steps: Sequence[int] = (),
        dave_blocks: Optional[Sequence[int]] = None,
    ) -> List[ZImageSample]:
        """Roll out one prompt group with tree sampling and return one sample per image.

        Args:
            prompt: The group's prompt, repeated once per image.
            prompt_ids: Token ids from ``encode_prompt``, one row per image.
            prompt_embeds: Prompt embeddings from ``encode_prompt``, one entry per image.
            branch_group_size: Number of images in the group.
            branch_timestep_range: Noise-level range ``(t_lo, t_hi)`` of the branch step.
            branch_seed: Seed of the branch step draw.
            height: Image height.
            width: Image width.
            num_inference_steps: Number of denoising steps.
            dave_scale: DAVE feature scale for each entry of ``dave_steps``.
            dave_steps: Denoising steps at which DAVE is applied.
            dave_blocks: Indices of the transformer layers whose image features DAVE rescales;
                None selects every layer.
        """
        group_size = int(branch_group_size)
        self._check_prompt_group(prompt, group_size)
        dave_scales = self._dave_schedule(dave_scale, dave_steps, dave_blocks)

        # The group shares one trajectory until the branch step: start from a batch of one.
        device = self.device
        prompt_embeds = [
            embeds.to(device)
            for embeds in self._group_leader(prompt_embeds, "prompt_embeds", group_size)
        ]
        latents = self.pipeline.prepare_latents(
            batch_size=1,
            num_channels_latents=self.pipeline.transformer.in_channels,
            height=height,
            width=width,
            dtype=torch.float32,
            device=device,
            generator=None,
        )
        image_seq_len = (latents.shape[2] // 2) * (latents.shape[3] // 2)
        self._dave_image_tokens = image_seq_len
        timesteps = set_scheduler_timesteps(
            self.scheduler,
            num_inference_steps,
            seq_len=image_seq_len,
            sigmas=_get_z_image_inference_sigmas(num_inference_steps),
            device=device,
        )

        latents, sample_fields = self._branch_sampling_rollout(
            latents,
            timesteps,
            {"prompt_embeds": prompt_embeds},
            group_size=group_size,
            branch_range=branch_timestep_range,
            seed=branch_seed,
            dave_scales=dave_scales,
            latent_dtype=self.pipeline.transformer.dtype,
        )

        images = self.decode_latents(latents)
        return [
            ZImageSample(
                image=images[index], prompt=prompt[index], prompt_ids=prompt_ids[index], **fields
            )
            for index, fields in enumerate(sample_fields)
        ]

    def forward(
        self,
        t: torch.Tensor,
        latents: torch.Tensor,
        prompt_embeds: Union[torch.Tensor, List[torch.Tensor]],
    ) -> torch.Tensor:
        """Velocity that the transformer predicts at ``(latents, t)``, in float32.

        Args:
            t: Timestep: a scalar, or one value per latent.
            latents: Latents ``(B, C, H, W)``.
            prompt_embeds: One ``(tokens, dim)`` embedding per latent (a list, or a tensor when
                all prompts have the same length).
        """
        device = latents.device
        batch_size = latents.shape[0]
        prompt_embeds = [embeds.to(device) for embeds in prompt_embeds]

        # Z-Image runs on reversed, normalized time and predicts the negated velocity.
        timestep = t.expand(batch_size).to(latents.dtype)
        reversed_timestep = (1000 - timestep) / 1000
        latent_model_input = latents.to(self.pipeline.transformer.dtype).unsqueeze(2)
        model_outputs = self.transformer(
            list(latent_model_input.unbind(dim=0)),
            reversed_timestep,
            prompt_embeds,
            return_dict=False,
        )[0]
        velocity = torch.stack([out.float() for out in model_outputs], dim=0).squeeze(2)
        return -velocity
