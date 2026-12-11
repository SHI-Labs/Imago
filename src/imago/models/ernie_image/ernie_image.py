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

"""ERNIE-Image text-to-image adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
from diffusers.models.transformers.transformer_ernie_image import ErnieImageTransformer2DModel
from diffusers.pipelines.ernie_image.pipeline_ernie_image import ErnieImagePipeline
from diffusers.utils.torch_utils import randn_tensor

from ...samples import BaseSample
from ..abc import BaseAdapter, dave_attenuate

# Epsilon of the VAE's latent batch norm. The official pipeline hard-codes the value the VAE was
# trained with; the ``batch_norm_eps`` of the published VAE config (1e-4) differs from it.
_LATENT_BN_EPS = 1e-5

# FSDP2 (accelerate's TRANSFORMER_BASED_WRAP policy) makes one shard group and one activation
# checkpoint of every module whose class is listed in the model's ``_no_split_modules``. The
# diffusers class declares none, which would leave the whole transformer in a single group, so
# its layer class is declared here. A class attribute also covers the transformers that
# ``load_checkpoint`` creates later.
if ErnieImageTransformer2DModel._no_split_modules is None:
    ErnieImageTransformer2DModel._no_split_modules = ["ErnieImageSharedAdaLNBlock"]


def _get_ernie_image_inference_sigmas(num_inference_steps: int) -> torch.Tensor:
    """Build the unshifted sigma grid used by the official ERNIE-Image pipeline."""
    return torch.linspace(1.0, 0.0, num_inference_steps + 1)[:-1]


@dataclass
class ErnieImageSample(BaseSample):
    """ERNIE-Image sample; ``prompt_embeds`` holds the embeddings of the prompt's own tokens."""


class ErnieImageAdapter(BaseAdapter):
    """Adapter of the diffusers ERNIE-Image pipeline."""

    def load_pipeline(self) -> ErnieImagePipeline:
        # The prompt enhancer is neither loaded nor used: prompts are encoded as they are.
        return ErnieImagePipeline.from_pretrained(
            self.model_args.model_name_or_path,
            pe=None,
            pe_tokenizer=None,
            low_cpu_mem_usage=False,
        )

    def _mix_precision(self) -> None:
        """Set the precisions as the base class does, keeping the text encoder's buffers.

        Casting a frozen module to bfloat16 also rounds its float32 buffers. In the text
        encoder these are the rotary position frequencies; with rounded frequencies the
        prompt embeddings would differ from those of the pipeline, which loads the text
        encoder in bfloat16 and leaves these buffers in float32.
        """
        text_encoder = self.pipeline.text_encoder
        buffers = {name: buffer.detach().clone() for name, buffer in text_encoder.named_buffers()}
        super()._mix_precision()
        for name, buffer in text_encoder.named_buffers():
            buffer.data = buffers[name]

    def encode_prompt(self, prompt: List[str]) -> Dict[str, List[torch.Tensor]]:
        """Encode prompts with the Mistral text encoder, as the pipeline does.

        Every prompt is encoded on its own, without a template and without padding.

        Returns:
            ``prompt_embeds``, a list with one ``(tokens, dim)`` tensor per prompt.
        """
        device = self.pipeline.text_encoder.device
        return {
            "prompt_embeds": self.pipeline.encode_prompt(
                prompt, device=device, num_images_per_prompt=1
            )
        }

    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents ``(B, 128, H/16, W/16)`` into images ``(B, 3, H, W)`` in [0, 1]."""
        vae = self.pipeline.vae
        latents = latents.to(vae.dtype)
        latents_bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
        latents_bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + _LATENT_BN_EPS).to(
            latents.device, latents.dtype
        )
        latents = latents * latents_bn_std + latents_bn_mean
        latents = self.pipeline._unpatchify_latents(latents)
        images = vae.decode(latents, return_dict=False)[0]
        return self.pipeline.image_processor.postprocess(images, output_type="pt")

    def _install_dave_hooks(self) -> None:
        """Hook every layer; its output is the sequence ``[image tokens, text tokens]``.

        The layers run sequence-first, ``(tokens, B, dim)``, so the image tokens are moved to
        the batch-first layout of ``dave_attenuate`` and back.
        """

        def make_hook(layer_index: int):
            def hook(module, args, output):
                scale = self._dave_scale_for(layer_index)
                if scale is None:
                    return output
                num_image_tokens = self._dave_image_tokens
                image_features = dave_attenuate(
                    output[:num_image_tokens].transpose(0, 1), scale
                ).transpose(0, 1)
                return torch.cat([image_features, output[num_image_tokens:]], dim=0)

            return hook

        for index, layer in enumerate(self.pipeline.transformer.layers):
            layer.register_forward_hook(make_hook(index))

    @torch.no_grad()
    def inference(
        self,
        prompt: List[str],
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
    ) -> List[ErnieImageSample]:
        """Roll out one prompt group with tree sampling and return one sample per image.

        Args:
            prompt: The group's prompt, repeated once per image.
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
        scale_factor = self.pipeline.vae_scale_factor
        if height % scale_factor != 0 or width % scale_factor != 0:
            raise ValueError(f"Height and width must be divisible by {scale_factor}.")
        dave_scales = self._dave_schedule(dave_scale, dave_steps, dave_blocks)

        # The group shares one trajectory until the branch step: start from a batch of one.
        device = self.device
        prompt_embeds = [
            embeds.to(device)
            for embeds in self._group_leader(prompt_embeds, "prompt_embeds", group_size)
        ]
        # The latents live in the patchified, batch-norm normalized space of the VAE.
        latents = randn_tensor(
            (
                1,
                self.transformer_config.in_channels,
                height // scale_factor,
                width // scale_factor,
            ),
            device=device,
            dtype=torch.float32,
        )
        self._dave_image_tokens = (latents.shape[2] // self.transformer_config.patch_size) * (
            latents.shape[3] // self.transformer_config.patch_size
        )
        # The scheduler applies its static shift to this grid, exactly as in the pipeline.
        self.scheduler.set_timesteps(
            sigmas=_get_ernie_image_inference_sigmas(num_inference_steps), device=device
        )

        latents, sample_fields = self._branch_sampling_rollout(
            latents,
            self.scheduler.timesteps,
            {"prompt_embeds": prompt_embeds},
            group_size=group_size,
            branch_range=branch_timestep_range,
            seed=branch_seed,
            dave_scales=dave_scales,
            latent_dtype=self.pipeline.transformer.dtype,
        )

        images = self.decode_latents(latents)
        return [
            ErnieImageSample(image=images[index], prompt=prompt[index], **fields)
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
        transformer_dtype = self.pipeline.transformer.dtype
        timestep = torch.as_tensor(t, device=device).reshape(-1)
        if timestep.numel() == 1:
            timestep = timestep.expand(batch_size)
        elif timestep.numel() != batch_size:
            raise ValueError(
                f"t must contain one value or batch_size({batch_size}) values, got "
                f"{timestep.numel()}."
            )

        # Shorter prompts are padded with zeros; the transformer masks the padding, so the
        # velocity of a latent does not depend on the other prompts of the batch.
        text_bth, text_lens = self.pipeline._pad_text(
            text_hiddens=list(prompt_embeds),
            device=device,
            dtype=transformer_dtype,
            text_in_dim=self.transformer_config.text_in_dim,
        )
        # Like the pipeline, the timestep is given in the precision of the transformer weights.
        return self.transformer(
            hidden_states=latents.to(transformer_dtype),
            timestep=timestep.to(transformer_dtype),
            text_bth=text_bth,
            text_lens=text_lens,
            return_dict=False,
        )[0].float()
