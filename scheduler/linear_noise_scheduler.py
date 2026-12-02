import torch
from torch import Tensor


class LinearNoiseScheduler:
    """
    Class for the linear noise scheduler that is used in DDPM and DDIM.
    """
    def __init__(self, num_timesteps: int, beta_start: float, beta_end: float) -> None:
        r"""
        Precompute the linear beta schedule and its derived quantities.

        .. math::

            \alpha_t = 1 - \beta_t

        .. math::

            ᾱ_t = \prod_{i=1}^{t} \alpha_i

        .. math::

            \sqrt{ᾱ_t}

        .. math::

            \sqrt{1 - ᾱ_t}

        :param num_timesteps: number of diffusion steps T
        :param beta_start: beta at t = 1
        :param beta_end: beta at t = T
        """
        self.num_timesteps: int = num_timesteps
        self.beta_start: float = beta_start
        self.beta_end: float = beta_end

        self.betas: Tensor = torch.linspace(beta_start, beta_end, num_timesteps)
        self.alphas: Tensor = 1. - self.betas
        self.alpha_cum_prod: Tensor = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_cum_prod: Tensor = torch.sqrt(self.alpha_cum_prod)
        self.sqrt_one_minus_alpha_cum_prod: Tensor = torch.sqrt(1 - self.alpha_cum_prod)

    def add_noise(
        self,
        original: Tensor,
        noise: Tensor,
        t: Tensor,
    ) -> Tensor:
        r"""
        Forward method for diffusion.

        .. math::

            \boldsymbol{x}_t = \sqrt{ᾱ_t}\, \boldsymbol{x}_0
            + \sqrt{1 - ᾱ_t}\, \boldsymbol{\epsilon} (reparam. of Equation. 4)

        :param original: Image on which noise is to be applied -> (B,C,H,W)
        :param noise: Random Noise Tensor (from normal dist) -> (B,C,H,W)
        :param t: timestep of the forward process of shape -> (B,)
        :return: noisy image of shape -> (B,C,H,W)
        """
        original_shape: torch.Size = original.shape
        batch_size: int = original_shape[0]

        sqrt_alpha_cum_prod: Tensor = self.sqrt_alpha_cum_prod.to(original.device)[t].reshape(batch_size)
        sqrt_one_minus_alpha_cum_prod: Tensor = self.sqrt_one_minus_alpha_cum_prod.to(original.device)[t].reshape(batch_size)

        # Reshape till (B,) becomes (B,1,1,1) if image is (B,C,H,W)
        for _ in range(len(original_shape) - 1):
            sqrt_alpha_cum_prod = sqrt_alpha_cum_prod.unsqueeze(-1)
        for _ in range(len(original_shape) - 1):
            sqrt_one_minus_alpha_cum_prod = sqrt_one_minus_alpha_cum_prod.unsqueeze(-1)
        
        # Apply and Return Forward process equation
        return (sqrt_alpha_cum_prod.to(original.device) * original
                + sqrt_one_minus_alpha_cum_prod.to(original.device) * noise)

    def sample_prev_timestep_ddpm(
        self,
        xt: Tensor,
        noise_pred: Tensor,
        t: int,
    ) -> tuple[Tensor, Tensor]:
        r"""
        Use the noise prediction by model to get
        xt-1 using xt and the noise predicted

        .. math::

            \boldsymbol{x}_0 \approx \hat{\boldsymbol{x}}_0 = \left( \boldsymbol{x}_t
            - \sqrt{1 - ᾱ_t\, \boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t)
            \right) / \sqrt{ᾱ_t} (Equation. 14)

        .. math::

            \boldsymbol{\mu}_\theta(\boldsymbol{x}_t, t) = \frac{1}{\sqrt{\alpha_t}}
            ( \boldsymbol{x}_t - \frac{\beta_t}{\sqrt{1 - ᾱ_t}\,
            \boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t) ) (Equation. 11)

        .. math::

            \tilde{\beta}_t = \frac{(1 - \alpha_t)(1 - ᾱ_{t-1})}{1 - ᾱ_t} (Equation. 7)

        :param xt: current timestep sample -> (B,C,H,W)
        :param noise_pred: model noise prediction -> (B,C,H,W)
        :param t: current timestep we are at (scalar)
        :return: (x_{t-1}, x0_pred), both -> (B,C,H,W)
        """
        x0: Tensor = ((xt - (self.sqrt_one_minus_alpha_cum_prod.to(xt.device)[t] * noise_pred)) /
              torch.sqrt(self.alpha_cum_prod.to(xt.device)[t]))
        x0 = torch.clamp(x0, -1., 1.)

        mean: Tensor = xt - ((self.betas.to(xt.device)[t]) * noise_pred) / (self.sqrt_one_minus_alpha_cum_prod.to(xt.device)[t])
        mean = mean / torch.sqrt(self.alphas.to(xt.device)[t])
        
        if t == 0:
            return mean, x0
        else:
            # beta here: and then sample via the reparametrisation trick mentioned in the paper
            variance: Tensor = (1 - self.alpha_cum_prod.to(xt.device)[t - 1]) / (1.0 - self.alpha_cum_prod.to(xt.device)[t])
            variance = variance * self.betas.to(xt.device)[t]
            sigma: Tensor = variance ** 0.5
            z: Tensor = torch.randn(xt.shape).to(xt.device)

            # OR
            # variance = self.betas[t]
            # sigma = variance ** 0.5
            # z = torch.randn(xt.shape).to(xt.device)
            return mean + sigma * z, x0

    def sample_prev_timestep_ddim(
        self,
        xt: Tensor,
        noise_pred: Tensor,
        t: int,
        t_prev: int,
        eta: float = 0.0,
        clamp_x0: bool = True,
    ) -> tuple[Tensor, Tensor]:
        r"""
        One DDIM step from timestep ``t`` down to an arbitrary earlier
        timestep ``t_prev`` (Song et al. 2021, Equation. 12).

        .. math::

            \hat{\boldsymbol{x}}_0 = \left( \boldsymbol{x}_t
            - \sqrt{1 - ᾱ_t}\, \boldsymbol{\epsilon}_\theta \right) / \sqrt{ᾱ_t}

        .. math::

            \sigma_t = \eta \sqrt{\frac{1 - ᾱ_{t_{prev}}}{1 - ᾱ_t}}
            \sqrt{1 - \frac{ᾱ_t}{ᾱ_{t_{prev}}}}

        .. math::

            \boldsymbol{x}_{t_{prev}} = \sqrt{ᾱ_{t_{prev}}}\, \hat{\boldsymbol{x}}_0
            + \sqrt{1 - ᾱ_{t_{prev}} - \sigma_t^2}\, \boldsymbol{\epsilon}_\theta
            + \sigma_t \boldsymbol{z}

        ``eta = 0`` gives the deterministic DDIM sampler, ``eta = 1`` together
        with ``t_prev = t - 1`` reproduces the DDPM sampler.

        :param xt: current timestep sample -> (B,C,H,W)
        :param noise_pred: model noise prediction -> (B,C,H,W)
        :param t: current timestep we are at (scalar)
        :param t_prev: next (earlier) timestep of the subsequence, -1 for the final step
        :param eta: interpolates between DDIM (0.0) and DDPM (1.0)
        :param clamp_x0: clamp the x0 prediction to the valid data range
        :return: (x_{t_prev}, x0_pred), both -> (B,C,H,W)
        """
        ab: Tensor = self.alpha_cum_prod.to(xt.device)
        ab_t: Tensor = ab[t]
        ab_prev: Tensor = ab[t_prev] if t_prev >= 0 else torch.ones_like(ab_t)

        x0: Tensor = (xt - torch.sqrt(1. - ab_t) * noise_pred) / torch.sqrt(ab_t)
        if clamp_x0:
            x0 = torch.clamp(x0, -1., 1.)

        sigma: Tensor = eta * torch.sqrt((1. - ab_prev) / (1. - ab_t)) * torch.sqrt(1. - ab_t / ab_prev)

        # direction pointing to x_t, Equation. 12
        dir_xt: Tensor = torch.sqrt((1. - ab_prev - sigma ** 2).clamp(min=0.)) * noise_pred
        x_prev: Tensor = torch.sqrt(ab_prev) * x0 + dir_xt

        if eta > 0. and t_prev >= 0:
            x_prev = x_prev + sigma * torch.randn_like(xt)
        return x_prev, x0

    def ddim_timesteps(self, num_steps: int) -> list[int]:
        """
        Evenly spaced subsequence of timesteps, descending, always ending at 0.

        :param num_steps: how many denoising steps to run
        :return: list of timesteps from high to low
        """
        num_steps = min(num_steps, self.num_timesteps)
        step: int = self.num_timesteps // num_steps
        taus: list[int] = list(range(0, self.num_timesteps, step))[:num_steps]
        return sorted(set(taus), reverse=True)