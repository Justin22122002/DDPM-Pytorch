import torch
from torch import Tensor


class LinearNoiseScheduler:
    """
    Class for the linear noise scheduler that is used in DDPM.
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

    def sample_prev_timestep(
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
