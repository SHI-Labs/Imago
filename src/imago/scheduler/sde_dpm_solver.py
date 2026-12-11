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

"""SDE-DPM-Solver++ updates for flow-matching models (``x_sigma = (1 - sigma) x_0 + sigma * noise``).

Each update draws the next latent from the Gaussian transition of the solver. ``eta`` scales the
injected noise; ``eta = 0`` gives the deterministic DPM-Solver++ step.
"""

from dataclasses import dataclass
from typing import List, Optional

import torch


@dataclass
class DPMState:
    """Multistep history of one rollout: the most recent data predictions, newest last."""

    order: int
    model_outputs: List[Optional[torch.Tensor]] = None
    lower_order_nums: int = 0

    def __post_init__(self):
        self.model_outputs = [None] * self.order

    def update(self, model_output: torch.Tensor) -> None:
        """Append the newest data prediction and drop the oldest."""
        for i in range(self.order - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
        self.model_outputs[-1] = model_output

    def update_lower_order(self) -> None:
        """Count one more completed step, up to the solver order."""
        if self.lower_order_nums < self.order:
            self.lower_order_nums += 1

    def repeat_interleave_batch(self, repeats: int) -> None:
        """Expand the cached history when one trajectory branches into ``repeats`` trajectories."""
        self.model_outputs = [
            output.repeat_interleave(repeats, dim=0) if output is not None else None
            for output in self.model_outputs
        ]


def _log_snr(sigma: torch.Tensor) -> torch.Tensor:
    """Half log-SNR ``log(alpha) - log(sigma)`` of the flow-matching path, where ``alpha = 1 - sigma``."""
    return torch.log(1 - sigma) - torch.log(sigma)


def sde_dpm_solver_first_order_update(
    model_output: torch.Tensor,
    sigmas: torch.Tensor,
    step_index: int,
    sample: torch.Tensor,
    eta: float = 1.0,
) -> torch.Tensor:
    """First-order step from ``sigmas[step_index]`` to ``sigmas[step_index + 1]``.

    Args:
        model_output: Data prediction ``x_0`` at the current step.
        sigmas: Sigma grid in float64.
        step_index: Index of the current step in ``sigmas``.
        sample: Current latent.
        eta: Noise scale of the transition.

    Returns:
        The next latent, drawn with the global random generator.
    """
    sigma_t, sigma_s = sigmas[step_index + 1], sigmas[step_index]
    alpha_t = 1 - sigma_t
    h = _log_snr(sigma_t) - _log_snr(sigma_s)

    b = float(eta) ** 2
    a = 1 + b
    if b == 0.0:
        # h is infinite on the final step (sigma_t = 0), where h * 0 would be NaN.
        exp_m_bh = torch.ones_like(h)
        exp_m_2bh = torch.ones_like(h)
    else:
        exp_m_bh = torch.exp(-h * b)
        exp_m_2bh = torch.exp(-2.0 * h * b)
    exp_m_ah = torch.exp(-h * a)

    dtype = sample.dtype
    device = sample.device
    sigma_t_f = sigma_t.to(device=device, dtype=dtype)
    sigma_s_f = sigma_s.to(device=device, dtype=dtype)
    alpha_t_f = alpha_t.to(device=device, dtype=dtype)
    exp_m_bh_f = exp_m_bh.to(device=device, dtype=dtype)
    exp_m_ah_f = exp_m_ah.to(device=device, dtype=dtype)
    exp_m_2bh_f = exp_m_2bh.to(device=device, dtype=dtype)

    mean = (sigma_t_f / sigma_s_f) * exp_m_bh_f * sample + (
        alpha_t_f * (1.0 - exp_m_ah_f)
    ) * model_output
    std = sigma_t_f * torch.sqrt(1.0 - exp_m_2bh_f)
    return mean + std * torch.randn_like(sample)


def sde_dpm_solver_second_order_update(
    model_output_list: List[torch.Tensor],
    sigmas: torch.Tensor,
    step_index: int,
    sample: torch.Tensor,
    eta: float = 1.0,
) -> torch.Tensor:
    """Second-order multistep step from ``sigmas[step_index]`` to ``sigmas[step_index + 1]``.

    Args:
        model_output_list: Data predictions of the previous and the current step, newest last.
        sigmas: Sigma grid in float64.
        step_index: Index of the current step in ``sigmas``.
        sample: Current latent.
        eta: Noise scale of the transition.

    Returns:
        The next latent, drawn with the global random generator.
    """
    sigma_t, sigma_s0, sigma_s1 = (
        sigmas[step_index + 1],
        sigmas[step_index],
        sigmas[step_index - 1],
    )
    alpha_t = 1 - sigma_t
    lambda_t, lambda_s0, lambda_s1 = _log_snr(sigma_t), _log_snr(sigma_s0), _log_snr(sigma_s1)

    m0, m1 = model_output_list[-1], model_output_list[-2]
    h, h_0 = lambda_t - lambda_s0, lambda_s0 - lambda_s1
    r0 = h_0 / h
    D0 = m0
    D1 = (1.0 / r0) * (m0 - m1)

    b = float(eta) ** 2
    a = 1 + b
    exp_m_bh = torch.exp(-h * b)
    exp_m_2bh = torch.exp(-2.0 * h * b)
    exp_m_ah = torch.exp(-h * a)

    dtype = sample.dtype
    device = sample.device
    sigma_t_f = sigma_t.to(device=device, dtype=dtype)
    sigma_s0_f = sigma_s0.to(device=device, dtype=dtype)
    alpha_t_f = alpha_t.to(device=device, dtype=dtype)
    exp_m_bh_f = exp_m_bh.to(device=device, dtype=dtype)
    exp_m_ah_f = exp_m_ah.to(device=device, dtype=dtype)
    exp_m_2bh_f = exp_m_2bh.to(device=device, dtype=dtype)

    mean = (
        (sigma_t_f / sigma_s0_f) * exp_m_bh_f * sample
        + alpha_t_f * (1.0 - exp_m_ah_f) * D0
        + 0.5 * alpha_t_f * (1.0 - exp_m_ah_f) * D1
    )
    std = sigma_t_f * torch.sqrt(1.0 - exp_m_2bh_f)
    return mean + std * torch.randn_like(sample)
