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

"""The Imago training loop: rollouts, rewards and advantages, direct-regression update."""

import os
from collections import defaultdict
from functools import partial
from typing import Any, Dict, List

import torch
from accelerate import Accelerator

from ..advantage import AdvantageProcessor
from ..data_utils.loader import get_dataloader
from ..hparams import Arguments
from ..logger import LogFormatter, load_logger
from ..models.abc import BaseAdapter
from ..rewards import RewardProcessor, load_reward_models
from ..samples import BaseSample
from ..utils.base import create_generator, filter_kwargs, to_broadcast_tensor
from ..utils.checkpoint import save_trainer_state
from ..utils.dist import reduce_loss_info
from ..utils.logger_utils import setup_logger
from ..utils.noise_schedule import flow_match_sigma
from ..utils.progress import progress

logger = setup_logger(__name__)

# Sample fields that a tree sampling rollout stores and the update trains on.
_BRANCH_FIELDS = ("final_latent", "branch_timestep", "branch_latent", "branch_velocity")


def regression_target(
    old_v_pred: torch.Tensor,
    noise: torch.Tensor,
    clean_latents: torch.Tensor,
    advantage: torch.Tensor,
) -> torch.Tensor:
    """Target velocity of the policy loss.

    ``noise - clean_latents`` is the velocity of the straight path that joins the branch state
    to the image the rollout produced, ``old_v_pred`` the velocity the rollout policy predicted
    at the branch state. The target moves the prediction towards the realised velocity when the
    image was better than its group (positive advantage) and away from it when it was worse::

        target_v = old_v_pred + advantage * (noise - clean_latents - old_v_pred)

    ``advantage`` must broadcast against the latents. The result carries no gradient.
    """
    flow_target_v = noise - clean_latents
    with torch.no_grad():
        return old_v_pred + advantage * (flow_target_v - old_v_pred)


def velocity_norm_ratio(v_theta: torch.Tensor, v_ref: torch.Tensor) -> torch.Tensor:
    """Per-sample ``rho = mean(v_theta^2) / mean(v_ref^2)``, the means taken over a sample.

    Gradients flow through ``v_theta`` only.
    """
    dims = tuple(range(1, v_theta.ndim))
    theta_sq = v_theta.float().pow(2).mean(dim=dims)
    ref_sq = v_ref.detach().float().pow(2).mean(dim=dims).clamp_min(1e-8)
    return theta_sq / ref_sq


def velocity_norm_penalty(ratio: torch.Tensor) -> torch.Tensor:
    """Velocity norm regularizer ``mean((sqrt(rho) - 1)^2)``.

    ``sqrt(rho)`` is the ratio of the RMS norms of the policy and reference velocities, so the
    penalty is zero when they agree and grows whether the policy's velocity swells or shrinks.
    """
    return (ratio.clamp_min(1e-8).sqrt() - 1.0).pow(2).mean()


class ImagoTrainer:
    """Reinforcement-learning post-training of a text-to-image flow model, one stage per run.

    Every epoch (see :meth:`start`):

    1. :meth:`sample`: the EMA of the trained weights generates ``group_size`` images for each
       prompt. The images of a prompt share their denoising prefix and branch at one step
       (tree sampling); the branch state and the velocity predicted there are cached. DAVE
       damps the token-mean of transformer features at early steps to keep the images diverse.
    2. :meth:`prepare_feedback`: the reward model scores the images and the rewards are
       standardised inside each prompt group into advantages.
    3. :meth:`optimize`: at the cached branch state the trained weights regress onto the
       rollout velocity shifted by the advantage (:func:`regression_target`), with the velocity
       norm regularization (:func:`velocity_norm_penalty`) holding the velocity norm at that
       of the stage's initial weights.
    4. The EMA takes a step towards the trained weights.
    """

    def __init__(self, accelerator: Accelerator, config: Arguments, adapter: BaseAdapter):
        self.accelerator = accelerator
        self.config = config
        self.training_args = config.training_args
        self.log_args = config.log_args
        self.adapter = adapter
        self.epoch = 0
        self.step = 0
        self.norm_reg_beta = self.training_args.norm_reg_beta
        self._grad_starvation_checked = False

        self.dataloader = self._init_dataloader()
        self.optimizer = self._init_optimizer()
        self._init_rewards()
        # The EMA and the frozen reference copy are taken from the prepared parameters.
        self.adapter.post_init()

        self.logger = load_logger(config) if accelerator.is_main_process else None
        self.accelerator.wait_for_everyone()

        self.autocast = partial(
            torch.autocast, device_type=accelerator.device.type, dtype=torch.bfloat16
        )
        if accelerator.is_local_main_process:
            self.adapter.log_trainable_parameters()

    # Setup

    def _init_dataloader(self) -> torch.utils.data.DataLoader:
        """Encode the prompts of this stage's split and build the rollout dataloader."""
        # The text encoder is only needed on the GPU while the prompts are encoded.
        self.adapter.move_components(["text_encoder"], self.accelerator.device)
        dataloader = get_dataloader(
            config=self.config,
            accelerator=self.accelerator,
            preprocess_func=self.adapter.preprocess_func,
        )
        self.adapter.move_components(["text_encoder"], "cpu")
        self.accelerator.wait_for_everyone()
        return dataloader

    def _init_optimizer(self) -> torch.optim.Optimizer:
        """Create the optimizer and wrap it and the transformer for distributed training."""
        optimizer = torch.optim.AdamW(
            self.adapter.get_trainable_parameters(),
            lr=self.training_args.learning_rate,
            betas=self.training_args.adam_betas,
            weight_decay=self.training_args.adam_weight_decay,
            eps=self.training_args.adam_epsilon,
        )
        transformer, optimizer = self.accelerator.prepare(self.adapter.transformer, optimizer)
        self.adapter.set_prepared_transformer(transformer)

        # An accelerate config with `downcast_bf16: 'yes'` silently lowers the precision of
        # the master weights inside `prepare`.
        if self.config.model_args.master_weight_dtype == torch.float32:
            downcast = [
                p.dtype
                for p in self.adapter.get_trainable_parameters()
                if p.is_floating_point() and p.dtype != torch.float32
            ]
            if downcast:
                raise RuntimeError(
                    f"master_weight_dtype=float32 was downgraded to {downcast[0]} during "
                    "accelerator.prepare(). Set `downcast_bf16: 'no'` in the accelerate config "
                    "(see configs/accelerate/)."
                )

        # The VAE, which decodes the rollouts, goes to the GPU as it is.
        self.adapter.move_components(["vae"], self.accelerator.device)
        return optimizer

    def _init_rewards(self) -> None:
        """Load the reward models and the helpers that turn rollouts into advantages."""
        reward_models = load_reward_models(self.config.reward_args, self.accelerator)
        self.reward_processor = RewardProcessor(
            accelerator=self.accelerator,
            reward_models=reward_models,
            verbose=self.log_args.verbose,
        )
        self.advantage_processor = AdvantageProcessor(
            accelerator=self.accelerator,
            reward_weights={name: model.config.weight for name, model in reward_models.items()},
        )

    @property
    def show_progress_bar(self) -> bool:
        return self.log_args.verbose and self.accelerator.is_local_main_process

    # Training loop

    def start(self) -> None:
        """Train until ``max_epochs`` is reached, saving checkpoints on the way and at the end."""
        max_epochs = self.training_args.max_epochs
        save_freq = self.log_args.save_freq
        while max_epochs is None or max_epochs < 0 or self.epoch < max_epochs:
            self.adapter.scheduler.set_seed(self.epoch + self.training_args.seed)
            if save_freq > 0 and self.epoch % save_freq == 0:
                self.save_checkpoint(self.epoch)

            with self.adapter.use_ema_parameters():
                samples = self.sample()
            self.prepare_feedback(samples)
            self.optimize(samples)
            self.adapter.ema_step(step=self.epoch)
            self.epoch += 1

        # The loop saves before an epoch runs, so the weights after the last epoch are saved here.
        if save_freq > 0:
            logger.info(f"Final checkpoint at epoch {self.epoch} (end of training).")
            self.save_checkpoint(self.epoch)

    def sample(self) -> List[BaseSample]:
        """Generate this process's rollouts of the epoch, one prompt group per call."""
        self.adapter.transformer.eval()
        self.dataloader.batch_sampler.set_epoch(self.epoch)
        data_iter = iter(self.dataloader)
        samples: List[BaseSample] = []

        with torch.no_grad(), self.autocast():
            for batch_index in progress(
                range(self.training_args.num_batches_per_epoch),
                enabled=self.show_progress_bar,
                desc=f"Epoch {self.epoch} Sampling",
            ):
                batch = next(data_iter)
                # Seed of the branch-step draw, distinct for every rollout call of the run.
                branch_seed = create_generator(
                    self.training_args.seed,
                    self.epoch,
                    self.accelerator.process_index,
                    batch_index,
                ).initial_seed()
                # The adapter picks the training arguments it knows (image size, rollout
                # steps, DAVE schedule) and the columns of the batch it needs.
                rollout_kwargs = {
                    **self.training_args,
                    **batch,
                    "branch_group_size": self.training_args.group_size,
                    "branch_timestep_range": self.training_args.branch_range,
                    "branch_seed": branch_seed,
                }
                sample_batch = self.adapter.inference(
                    **filter_kwargs(self.adapter.inference, **rollout_kwargs)
                )
                if self.training_args.offload_samples_to_cpu:
                    for sample in sample_batch:
                        sample.to("cpu")
                samples.extend(sample_batch)
        return samples

    def prepare_feedback(self, samples: List[BaseSample]) -> None:
        """Score the rollouts and store an advantage on every sample."""
        rewards = self.reward_processor.compute_rewards(samples)
        metrics = self.advantage_processor.compute_advantages(samples, rewards)
        self.log_data(self._gate_sample_images(metrics), step=self.step)

    def optimize(self, samples: List[BaseSample]) -> None:
        """One pass over the epoch's samples in shuffled micro-batches.

        Gradients accumulate over ``gradient_accumulation_steps`` micro-batches per optimizer
        step.
        """
        batch_size = self.training_args.per_device_batch_size
        num_batches = (len(samples) + batch_size - 1) // batch_size
        # The last key is the index of the pass over the samples; there is one pass per epoch.
        generator = create_generator(self.training_args.seed, self.epoch, 0)
        perm = torch.randperm(len(samples), generator=generator)
        shuffled = [samples[index] for index in perm]

        loss_info: Dict[str, list] = defaultdict(list)
        for batch_index in progress(
            range(num_batches),
            enabled=self.show_progress_bar,
            total=num_batches,
            desc=f"Epoch {self.epoch} Training",
            position=0,
        ):
            start = batch_index * batch_size
            record = self._build_branch_record(shuffled[start : start + batch_size])
            self.adapter.transformer.train()
            with self.autocast(), self.accelerator.accumulate(self.adapter.transformer):
                self._accumulate_gradients(record, loss_info)
                if self.accelerator.sync_gradients:
                    self._optimizer_step(loss_info)

    def _build_branch_record(self, samples: List[BaseSample]) -> Dict[str, Any]:
        """Stack a micro-batch and recover its training tuple from the cached branch state.

        A rollout stores the branch state ``x_t``, its timestep and the velocity the rollout
        policy predicted there. With the final latent ``x_0`` this determines the noise of the
        flow-matching interpolation ``x_t = (1 - sigma) * x_0 + sigma * noise``.
        """
        device = self.accelerator.device
        batch = BaseSample.stack([sample.to(device) for sample in samples])
        missing = [name for name in _BRANCH_FIELDS if batch.get(name) is None]
        if missing:
            raise ValueError(f"Rollout samples lack the cached branch fields {missing}.")

        clean_latents = batch["final_latent"]
        branch_latents = batch["branch_latent"]
        old_v_pred = batch["branch_velocity"]
        timestep = batch["branch_timestep"].reshape(-1)
        if timestep.shape[0] != clean_latents.shape[0]:
            raise ValueError(
                "The cached branch timestep must be one scalar per sample; got shape "
                f"{tuple(batch['branch_timestep'].shape)} for a batch of {len(samples)}."
            )
        if branch_latents.shape != clean_latents.shape or old_v_pred.shape != clean_latents.shape:
            raise ValueError(
                "The cached branch latent and velocity must have the final latent's shape; got "
                f"final={tuple(clean_latents.shape)}, branch={tuple(branch_latents.shape)}, "
                f"velocity={tuple(old_v_pred.shape)}."
            )

        sigma = to_broadcast_tensor(flow_match_sigma(timestep), clean_latents)
        if torch.any(sigma <= 0):
            raise ValueError("A branch timestep must have positive sigma.")
        # Solve the interpolation for the noise in full precision.
        with torch.autocast(device_type=clean_latents.device.type, enabled=False):
            sigma = sigma.float()
            noise = (branch_latents.float() - (1.0 - sigma) * clean_latents.float()) / sigma

        return {
            "batch": batch,
            "timestep": timestep,
            "noised_latents": branch_latents,
            "clean_latents": clean_latents,
            "noise": noise.to(clean_latents.dtype),
            "old_v_pred": old_v_pred,
        }

    def _predict_velocity(
        self, batch: Dict[str, Any], timestep: torch.Tensor, latents: torch.Tensor
    ) -> torch.Tensor:
        """Velocity that the model's current weights predict at ``(latents, timestep)``."""
        # The adapter picks the conditioning it needs from the stacked sample fields.
        forward_kwargs = {"t": timestep, "latents": latents, **batch}
        return self.adapter.forward(**filter_kwargs(self.adapter.forward, **forward_kwargs))

    def _accumulate_gradients(self, record: Dict[str, Any], loss_info: Dict[str, list]) -> None:
        """Compute the loss of one micro-batch and backpropagate it."""
        batch = record["batch"]
        timestep = record["timestep"]
        noised_latents = record["noised_latents"]
        loss_info["branch_timestep"].append(timestep.float().mean().detach())

        # The reference forward comes first: it swaps the weights in place, which must not
        # happen while the autograd graph of the policy forward is alive.
        with torch.no_grad(), self.adapter.use_ref_parameters():
            v_ref = self._predict_velocity(batch, timestep, noised_latents).detach()
        new_v_pred = self._predict_velocity(batch, timestep, noised_latents)

        advantage = torch.clamp(batch["advantage"], *self.training_args.adv_clip_range)
        advantage = advantage.view(-1, *([1] * (new_v_pred.dim() - 1)))
        target_v = regression_target(
            record["old_v_pred"], record["noise"], record["clean_latents"], advantage
        )
        sample_dims = tuple(range(1, new_v_pred.ndim))
        policy_loss = ((new_v_pred - target_v) ** 2).mean(dim=sample_dims).mean()

        ratio = velocity_norm_ratio(new_v_pred, v_ref)
        loss_info["norm_ratio"].append(ratio.mean().detach())
        loss = policy_loss
        if self.norm_reg_beta > 0:
            norm_loss = self.norm_reg_beta * velocity_norm_penalty(ratio)
            loss = loss + norm_loss
            loss_info["norm_loss"].append(norm_loss.detach())

        loss_info["policy_loss"].append(policy_loss.detach())
        loss_info["loss"].append(loss.detach())
        self.accelerator.backward(loss)

    def _optimizer_step(self, loss_info: Dict[str, list]) -> None:
        """Clip, step, and log the metrics accumulated since the previous optimizer step."""
        params = self.adapter.get_trainable_parameters()
        self._check_gradient_starvation(params)
        grad_norm = self.accelerator.clip_grad_norm_(params, self.training_args.max_grad_norm)
        self.optimizer.step()
        self.optimizer.zero_grad()
        # The parameters changed in place: drop the low-precision copies that autocast cached,
        # so that no later forward in this autocast region runs on the old weights.
        torch.clear_autocast_cache()

        metrics = reduce_loss_info(self.accelerator, loss_info)
        metrics["grad_norm"] = grad_norm
        self.log_data({f"train/{k}": v for k, v in metrics.items()}, step=self.step)
        self.step += 1
        loss_info.clear()

    def _check_gradient_starvation(self, params: List[torch.nn.Parameter]) -> None:
        """Fail on the first optimizer step of a launch if most parameters got no gradient.

        That happens when a forward ran on stale copies of the weights (autocast cache, an
        in-place weight swap) instead of the parameters themselves. Only parameters with a
        non-empty local shard count: FSDP2 can leave a process without any part of a small tensor.
        """
        if self._grad_starvation_checked or not params:
            return
        self._grad_starvation_checked = True
        local = [p for p in params if (p.to_local() if hasattr(p, "to_local") else p).numel() > 0]
        with_grad = sum(1 for p in local if p.grad is not None)
        if local and with_grad < int(0.8 * len(local)):
            raise RuntimeError(
                f"Gradient starvation at step {self.step}: only {with_grad}/{len(local)} locally "
                "non-empty trainable parameters have gradients. Check the autocast cache and the "
                "in-place weight swaps."
            )

    # Checkpoints and logging

    def save_checkpoint(self, epoch: int) -> None:
        """Save ``checkpoint-<epoch>``: the trained weights (not the EMA), then the counters."""
        save_directory = os.path.join(
            self.log_args.save_dir,
            str(self.log_args.run_name),
            "checkpoints",
            f"checkpoint-{epoch}",
        )
        self.adapter.save_checkpoint(save_directory)
        if self.accelerator.is_main_process:
            save_trainer_state(
                save_directory,
                epoch=epoch,
                step=self.step,
                wandb_run_id=getattr(self.logger, "run_id", None),
            )
        self.accelerator.wait_for_everyone()

    def _gate_sample_images(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Keep the sample images (``*_samples`` entries) every ``sample_log_freq`` epochs only."""
        freq = self.training_args.sample_log_freq
        if not (freq and freq > 0 and self.epoch % freq == 0):
            for key in [k for k in data if isinstance(k, str) and k.endswith("_samples")]:
                data.pop(key)
        return data

    def log_data(self, data: Dict[str, Any], step: int) -> None:
        """Send ``data`` to the experiment logger and print its scalars."""
        if self.logger is not None:
            self.logger.log_data(data, step=step)
        if not self.accelerator.is_local_main_process:
            return
        scalars = {k: LogFormatter.to_scalar(v) for k, v in data.items()}
        parts = [
            f"{k}={int(v)}"
            if isinstance(v, int) or (isinstance(v, float) and v.is_integer())
            else f"{k}={v:.4f}"
            for k, v in scalars.items()
            if v is not None
        ]
        if parts:
            logger.info(" ".join([f"[Step {step:04d} | Epoch {self.epoch:03d}]", *parts]))
