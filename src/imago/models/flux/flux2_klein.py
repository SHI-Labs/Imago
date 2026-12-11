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

"""FLUX.2-Klein text-to-image adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline, compute_empirical_mu

from ...samples import BaseSample
from ...scheduler import set_scheduler_timesteps
from ..abc import BaseAdapter

# Hidden-state layers of the Qwen3 text encoder that are concatenated into the prompt embedding.
_TEXT_ENCODER_LAYERS: Tuple[int, ...] = (9, 18, 27)


def _attenuate_token_mean(features: torch.Tensor, scale: float) -> torch.Tensor:
    """DAVE feature transform (see ``dave_attenuate``), written as ``h + (scale - 1) * mean``.

    The operation order differs from ``dave_attenuate`` and is kept so that rollouts stay
    reproducible bit for bit.
    """
    h = features.float()
    mean = h.mean(dim=1, keepdim=True)
    return (h + (scale - 1.0) * mean).to(features.dtype)


@dataclass
class Flux2KleinSample(BaseSample):
    """FLUX.2-Klein sample; the position ids accompany latents and embeddings in ``forward``."""

    latent_ids: Optional[torch.Tensor] = None
    text_ids: Optional[torch.Tensor] = None


class Flux2KleinAdapter(BaseAdapter):
    """Adapter of the diffusers FLUX.2-Klein pipeline."""

    def load_pipeline(self) -> Flux2KleinPipeline:
        return Flux2KleinPipeline.from_pretrained(
            self.model_args.model_name_or_path, low_cpu_mem_usage=False
        )

    def encode_prompt(
        self,
        prompt: List[str],
        max_sequence_length: int = 512,
    ) -> Dict[str, torch.Tensor]:
        """Encode prompts with the Qwen3 text encoder.

        Returns:
            ``prompt_ids``, ``prompt_embeds`` and the text position ids ``text_ids``, one row per
            prompt.
        """
        text_encoder = self.pipeline.text_encoder
        tokenizer = self.pipeline.tokenizer
        device = text_encoder.device

        all_input_ids = []
        all_attention_masks = []
        for single_prompt in prompt:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": single_prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = tokenizer(
                text,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=max_sequence_length,
            )
            all_input_ids.append(inputs["input_ids"])
            all_attention_masks.append(inputs["attention_mask"])
        input_ids = torch.cat(all_input_ids, dim=0).to(device)
        attention_mask = torch.cat(all_attention_masks, dim=0).to(device)

        output = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        # Concatenate the selected intermediate layers along the feature dimension.
        hidden = torch.stack([output.hidden_states[k] for k in _TEXT_ENCODER_LAYERS], dim=1)
        hidden = hidden.to(dtype=text_encoder.dtype, device=device)
        batch_size, num_layers, seq_len, hidden_dim = hidden.shape
        prompt_embeds = hidden.permute(0, 2, 1, 3).reshape(
            batch_size, seq_len, num_layers * hidden_dim
        )

        return {
            "prompt_ids": input_ids,
            "prompt_embeds": prompt_embeds,
            "text_ids": self.pipeline._prepare_text_ids(prompt_embeds).to(device),
        }

    def decode_latents(self, latents: torch.Tensor, latent_ids: torch.Tensor) -> torch.Tensor:
        """Decode packed latents ``(B, tokens, C)`` into images ``(B, 3, H, W)`` in [0, 1]."""
        vae = self.pipeline.vae
        latents = self.pipeline._unpack_latents_with_ids(latents, latent_ids)
        latents_bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
        latents_bn_std = torch.sqrt(
            vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps
        ).to(latents.device, latents.dtype)
        latents = latents * latents_bn_std + latents_bn_mean
        latents = self.pipeline._unpatchify_latents(latents)
        images = vae.decode(latents, return_dict=False)[0]
        return self.pipeline.image_processor.postprocess(images, output_type="pt")

    def _install_dave_hooks(self) -> None:
        """Hook the image stream of every block.

        Blocks are indexed globally: the double-stream blocks first, then the single-stream
        blocks. A double-stream block returns ``(text, image)`` hidden states; a single-stream
        block returns their concatenation, in which the image tokens come last.
        """

        def make_double_hook(block_index: int):
            def hook(module, args, output):
                scale = self._dave_scale_for(block_index)
                if scale is None:
                    return output
                text_hidden, image_hidden = output
                return text_hidden, _attenuate_token_mean(image_hidden, scale)

            return hook

        def make_single_hook(block_index: int):
            def hook(module, args, output):
                scale = self._dave_scale_for(block_index)
                if scale is None:
                    return output
                num_image_tokens = self._dave_image_tokens
                output = output.clone()
                output[:, -num_image_tokens:] = _attenuate_token_mean(
                    output[:, -num_image_tokens:], scale
                )
                return output

            return hook

        transformer = self.pipeline.transformer
        num_double_blocks = len(transformer.transformer_blocks)
        for index, block in enumerate(transformer.transformer_blocks):
            block.register_forward_hook(make_double_hook(index))
        for index, block in enumerate(transformer.single_transformer_blocks):
            block.register_forward_hook(make_single_hook(num_double_blocks + index))

    @torch.no_grad()
    def inference(
        self,
        prompt: List[str],
        prompt_ids: torch.Tensor,
        prompt_embeds: torch.Tensor,
        text_ids: torch.Tensor,
        branch_group_size: int,
        branch_timestep_range: Tuple[float, float],
        branch_seed: int,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 50,
        dave_scale: Sequence[float] = (),
        dave_steps: Sequence[int] = (),
        dave_blocks: Optional[Sequence[int]] = None,
    ) -> List[Flux2KleinSample]:
        """Roll out one prompt group with tree sampling and return one sample per image.

        Args:
            prompt: The group's prompt, repeated once per image.
            prompt_ids: Token ids from ``encode_prompt``, one row per image.
            prompt_embeds: Prompt embeddings from ``encode_prompt``, one row per image.
            text_ids: Text position ids from ``encode_prompt``, one row per image.
            branch_group_size: Number of images in the group.
            branch_timestep_range: Noise-level range ``(t_lo, t_hi)`` of the branch step.
            branch_seed: Seed of the branch step draw.
            height: Image height.
            width: Image width.
            num_inference_steps: Number of denoising steps.
            dave_scale: DAVE feature scale for each entry of ``dave_steps``.
            dave_steps: Denoising steps at which DAVE is applied.
            dave_blocks: Global indices of the transformer blocks whose image features DAVE
                rescales; None selects every block.
        """
        group_size = int(branch_group_size)
        self._check_prompt_group(prompt, group_size)
        dave_scales = self._dave_schedule(dave_scale, dave_steps, dave_blocks)

        # The group shares one trajectory until the branch step: start from a batch of one.
        device = self.device
        prompt_embeds = self._group_leader(prompt_embeds, "prompt_embeds", group_size).to(device)
        text_ids = self._group_leader(text_ids, "text_ids", group_size).to(device)
        latents, latent_ids = self.pipeline.prepare_latents(
            batch_size=1,
            num_latents_channels=self.transformer_config.in_channels // 4,
            height=height,
            width=width,
            dtype=prompt_embeds.dtype,
            device=device,
            generator=None,
            latents=None,
        )
        self._dave_image_tokens = latents.shape[1]
        mu = compute_empirical_mu(image_seq_len=latents.shape[1], num_steps=num_inference_steps)
        timesteps = set_scheduler_timesteps(
            scheduler=self.scheduler,
            num_inference_steps=num_inference_steps,
            device=device,
            mu=mu,
        )

        latents, sample_fields = self._branch_sampling_rollout(
            latents,
            timesteps,
            {"latent_ids": latent_ids, "prompt_embeds": prompt_embeds, "text_ids": text_ids},
            group_size=group_size,
            branch_range=branch_timestep_range,
            seed=branch_seed,
            dave_scales=dave_scales,
            latent_dtype=self.pipeline.transformer.dtype,
        )

        images = self.decode_latents(latents, latent_ids.expand(group_size, -1, -1))
        return [
            Flux2KleinSample(
                image=images[index], prompt=prompt[index], prompt_ids=prompt_ids[index], **fields
            )
            for index, fields in enumerate(sample_fields)
        ]

    def forward(
        self,
        t: torch.Tensor,
        latents: torch.Tensor,
        latent_ids: torch.Tensor,
        prompt_embeds: torch.Tensor,
        text_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Velocity that the transformer predicts at ``(latents, t)``, in float32.

        Args:
            t: Timestep: a scalar, or one value per latent.
            latents: Packed latents ``(B, tokens, C)``.
            latent_ids: Position ids of the latent tokens ``(B, tokens, 4)``.
            prompt_embeds: Qwen3 prompt embeddings.
            text_ids: Position ids of the text tokens.
        """
        batch_size = latents.shape[0]
        return self.transformer(
            hidden_states=latents.to(torch.float32),
            timestep=t.expand(batch_size) / 1000,
            guidance=None,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=latent_ids,
            return_dict=False,
        )[0].float()
