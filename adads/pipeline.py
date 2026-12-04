"""AdaDS inference: calibration stage -> adaptive timestep + learned noise -> one-step Marigold-LCM denoising."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL, LCMScheduler, UNet2DConditionModel
from safetensors.torch import load_file

from .models import CalibrationNet, NoiseSampler

MARIGOLD_LCM = "prs-eth/marigold-depth-lcm-v1-0"


class AdaDS(nn.Module):
    def __init__(self, marigold=MARIGOLD_LCM, tau=0.14, min_alpha_bar=0.6):
        super().__init__()
        self.vae = AutoencoderKL.from_pretrained(marigold, subfolder="vae")
        self.unet = UNet2DConditionModel.from_pretrained(marigold, subfolder="unet")
        self.scheduler = LCMScheduler.from_pretrained(marigold, subfolder="scheduler")
        self.calibration = CalibrationNet()
        self.sampler = NoiseSampler()
        self.tau, self.min_alpha_bar = tau, min_alpha_bar

        # Marigold's CLIP embedding of the empty prompt, stored in our checkpoint to skip loading CLIP.
        self.register_buffer("empty_text_embedding", torch.zeros(1, 2, 1024))
        # Candidate timesteps: the 50 timesteps LCM was distilled on (19, 39, ..., 999).
        cfg = self.scheduler.config
        k = cfg.num_train_timesteps // cfg.original_inference_steps
        timesteps = torch.arange(1, cfg.original_inference_steps + 1) * k - 1
        self.register_buffer("timesteps", timesteps, persistent=False)
        self.register_buffer("alpha_bars", self.scheduler.alphas_cumprod[timesteps], persistent=False)
        self.requires_grad_(False).eval()

    @classmethod
    def from_pretrained(cls, weights, **kwargs):
        model = cls(**kwargs)
        missing, unexpected = model.load_state_dict(load_file(weights), strict=False)
        assert not unexpected and all(k.startswith(("vae.", "unet.")) for k in missing), (missing, unexpected)
        return model

    def encode(self, x):
        return self.vae.encode(x).latent_dist.mode() * self.vae.config.scaling_factor

    def decode(self, z):
        return self.vae.decode(z / self.vae.config.scaling_factor).sample.mean(dim=1, keepdim=True)

    @torch.no_grad()
    def forward(self, rgb, depth):
        """
        :param rgb: (B, 3, H, W) image in [-1, 1].
        :param depth: (B, 1, h, w) metric depth prompt at any resolution (bicubically upsampled if h, w != H, W).
            Every pixel must be valid (finite and > 0); fill holes before calling.
        :return: (B, 1, H, W) metric depth.
        """
        if not (torch.isfinite(depth).all() and (depth > 0).all()):
            raise ValueError("The depth prompt must be dense: all values must be finite and > 0.")
        H, W = rgb.shape[-2:]
        if depth.shape[-2:] != (H, W):
            depth = F.interpolate(depth, (H, W), mode="bicubic", align_corners=False)
        # The networks need sides divisible by 32.
        size = (math.ceil(H / 32) * 32, math.ceil(W / 32) * 32)
        if size != (H, W):
            rgb = F.interpolate(rgb, size, mode="bilinear", align_corners=False)
            depth = F.interpolate(depth, size, mode="bilinear", align_corners=False)

        # Affine-normalize the prompt to [-1, 1] with its 2nd/98th percentiles.
        q = torch.tensor([0.02, 0.98], device=depth.device)
        lo, hi = torch.quantile(depth.flatten(1), q, dim=1)[..., None, None, None]
        depth_norm = ((depth - lo) / (hi - lo) * 2 - 1).clamp(-1, 1)

        z_x = self.encode(rgb)
        z_in = self.encode(depth_norm.repeat(1, 3, 1, 1))

        # Calibration stage: refined latent z_0 and its uncertainty sigma_0.
        res, log_var = self.calibration(rgb, z_in)
        z_0, var_0 = z_in + res, log_var.exp()

        # Adaptive timestep (Eq. 8): alpha_bar = tau / mean(sigma_0), clamped, snapped to the nearest LCM timestep.
        alpha_bar = (self.tau / var_0.sqrt().mean(dim=(1, 2, 3)).clamp_min(1e-6)).clamp_min(self.min_alpha_bar)
        idx = (alpha_bar[:, None] - self.alpha_bars[None]).square().argmin(dim=1)
        t, a = self.timesteps[idx], self.alpha_bars[idx].view(-1, 1, 1, 1)

        # Sampling stage: z_t = mu_t + sigma_t * S(z_x, mu_t, sigma_t, t).
        mu_t = a.sqrt() * z_0
        std_t = (a * var_0 + 1 - a).sqrt()
        t_embed = self.unet.time_embedding(self.unet.time_proj(t))
        z_t = mu_t + std_t * self.sampler(z_x, mu_t, std_t, t_embed)

        # One-step Marigold-LCM denoising (v-prediction with LCM boundary conditions).
        text = self.empty_text_embedding.expand(z_t.shape[0], -1, -1)
        v = self.unet(torch.cat([z_x, z_t], dim=1), t, encoder_hidden_states=text).sample
        c_skip, c_out = self.scheduler.get_scalings_for_boundary_condition_discrete(t)
        z_d = c_out.view(-1, 1, 1, 1) * (a.sqrt() * z_t - (1 - a).sqrt() * v) + c_skip.view(-1, 1, 1, 1) * z_t

        pred = (self.decode(z_d) + 1) / 2 * (hi - lo) + lo
        if pred.shape[-2:] != (H, W):
            pred = F.interpolate(pred, (H, W), mode="bilinear", align_corners=False)
        return pred
