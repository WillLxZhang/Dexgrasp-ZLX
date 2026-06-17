"""Clean-room no-tactile DexRep chunk diffusion policy.

This file is a minimal local implementation for the 4.2 clean A/B experiment.
It follows the low-dim global-condition diffusion shape used by Diffusion
Policy and DP3-style low-dimensional diffusion implementations
but does not copy their packages or enable point cloud/tactile branches.
"""

import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _env_flag(name, default="0"):
    return str(os.environ.get(name, default)).lower() in {"1", "true", "yes", "on"}


def _activation(name):
    name = str(name).lower()
    if name == "elu":
        return nn.ELU()
    if name == "selu":
        return nn.SELU()
    if name == "relu":
        return nn.ReLU()
    if name == "lrelu":
        return nn.LeakyReLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "sigmoid":
        return nn.Sigmoid()
    return nn.SiLU()


def _prediction_type_to_id(prediction_type):
    prediction_type = str(prediction_type).lower()
    if prediction_type in {"epsilon", "eps", "noise"}:
        return 0
    if prediction_type in {"sample", "x0", "action", "action_sample"}:
        return 1
    raise ValueError("unsupported diffusion prediction_type={}".format(prediction_type))


def _prediction_id_to_type(prediction_id):
    return "epsilon" if int(prediction_id) == 0 else "sample"


class ForceNormalizer(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = float(eps)
        self.register_buffer("median", torch.zeros(5, 3, dtype=torch.float32))
        self.register_buffer("iqr", torch.ones(5, 3, dtype=torch.float32))
        self.register_buffer("stats_fitted", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit(self, force):
        if force is None:
            return
        if isinstance(force, np.ndarray):
            force = torch.from_numpy(force)
        flat = force.detach().float().reshape(-1, 5, 3)
        if flat.numel() == 0:
            return
        quantiles = torch.quantile(
            flat,
            torch.tensor([0.25, 0.5, 0.75], device=flat.device),
            dim=0,
        )
        self.median.copy_(quantiles[1].to(device=self.median.device, dtype=self.median.dtype))
        self.iqr.copy_((quantiles[2] - quantiles[0]).clamp_min(self.eps).to(device=self.iqr.device, dtype=self.iqr.dtype))
        self.stats_fitted.fill_(True)

    def normalize(self, force):
        x = force.float()
        view_shape = [1] * (x.dim() - 2) + [5, 3]
        x = (x - self.median.view(*view_shape)) / self.iqr.view(*view_shape).clamp_min(self.eps)
        return x.clamp(-5.0, 5.0)

    def summary(self):
        return {
            "stats_fitted": bool(self.stats_fitted.item()),
            "median_mean": float(self.median.detach().float().mean().cpu()),
            "iqr_mean": float(self.iqr.detach().float().mean().cpu()),
            "iqr_min": float(self.iqr.detach().float().min().cpu()),
            "iqr_max": float(self.iqr.detach().float().max().cpu()),
        }


class TactileForceEncoderF2R(nn.Module):
    """Small force-only adapter encoder, deliberately no contact/onset heuristics."""

    def __init__(self, out_dim=32, hidden_dim=64, finger_embed_dim=8):
        super().__init__()
        self.force_norm = ForceNormalizer()
        self.finger_embed = nn.Parameter(torch.zeros(5, int(finger_embed_dim)))
        feature_dim = 8 + int(finger_embed_dim)
        self.finger_mlp = nn.Sequential(
            nn.Linear(feature_dim, int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
        )
        self.out = nn.Sequential(
            nn.Linear(int(hidden_dim) * 10, int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), int(out_dim)),
        )

    @torch.no_grad()
    def fit(self, force):
        self.force_norm.fit(force)

    def normalize_force(self, force):
        return self.force_norm.normalize(force)

    def _features_from_normalized(self, x):
        mag = x.norm(dim=-1, keepdim=True)
        prev_x = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        prev_mag = torch.cat([mag[:, :1], mag[:, :-1]], dim=1)
        delta_x = x - prev_x
        delta_mag = mag - prev_mag
        return torch.cat([x, mag, delta_x, delta_mag], dim=-1)

    def encode_normalized(self, x):
        if x is None:
            return None
        feat = self._features_from_normalized(x)
        embed = self.finger_embed.view(1, 1, 5, -1).expand(feat.size(0), feat.size(1), -1, -1)
        emb = self.finger_mlp(torch.cat([feat, embed], dim=-1))
        last = emb[:, -1]
        hist_mean = emb.mean(dim=1)
        pooled = torch.cat([last.reshape(last.size(0), -1), hist_mean.reshape(hist_mean.size(0), -1)], dim=-1)
        return self.out(pooled)

    def encode_delta(self, x):
        return self.encode_normalized(x) - self.encode_normalized(torch.zeros_like(x))

    def forward(self, force):
        return self.encode_delta(self.normalize_force(force))

    def summary(self):
        out = self.force_norm.summary()
        out.update(
            {
                "finger_embed_norm": float(self.finger_embed.detach().float().norm().cpu()),
                "feature_set": "force_xyz,mag,delta_xyz,delta_mag",
            }
        )
        return out


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x):
        half_dim = self.dim // 2
        scale = math.log(10000) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device, dtype=torch.float32) * -scale)
        emb = x.float().reshape(-1, 1) * emb.reshape(1, -1)
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return emb


class ActionNormalizer(nn.Module):
    MODE_TO_ID = {"identity": 0, "limits": 1, "gaussian": 2}

    def __init__(self, action_dim, mode="identity", eps=1e-6):
        super().__init__()
        self.action_dim = int(action_dim)
        self.eps = float(eps)
        mode_id = self.MODE_TO_ID.get(str(mode).lower(), 0)
        self.register_buffer("mode_id", torch.tensor(mode_id, dtype=torch.long))
        self.register_buffer("offset", torch.zeros(self.action_dim, dtype=torch.float32))
        self.register_buffer("scale", torch.ones(self.action_dim, dtype=torch.float32))
        self.register_buffer("data_min", -torch.ones(self.action_dim, dtype=torch.float32))
        self.register_buffer("data_max", torch.ones(self.action_dim, dtype=torch.float32))

    @property
    def mode(self):
        mode_id = int(self.mode_id.item())
        for name, value in self.MODE_TO_ID.items():
            if value == mode_id:
                return name
        return "identity"

    @torch.no_grad()
    def fit(self, actions):
        if isinstance(actions, np.ndarray):
            actions = torch.from_numpy(actions)
        actions = actions.detach().float().reshape(-1, self.action_dim)
        if actions.numel() == 0:
            return
        self.data_min.copy_(actions.min(dim=0).values)
        self.data_max.copy_(actions.max(dim=0).values)
        if self.mode == "identity":
            self.offset.zero_()
            self.scale.fill_(1.0)
        elif self.mode == "limits":
            data_range = (self.data_max - self.data_min).clamp_min(self.eps)
            self.offset.copy_((self.data_max + self.data_min) * 0.5)
            self.scale.copy_(data_range * 0.5)
        elif self.mode == "gaussian":
            self.offset.copy_(actions.mean(dim=0))
            self.scale.copy_(actions.std(dim=0, unbiased=False).clamp_min(self.eps))

    def _view_params(self, x):
        view_shape = [1] * (x.dim() - 1) + [self.action_dim]
        return self.offset.view(*view_shape), self.scale.view(*view_shape)

    def normalize(self, actions):
        if self.mode == "identity":
            return actions
        offset, scale = self._view_params(actions)
        return (actions - offset) / scale

    def unnormalize(self, actions):
        if self.mode == "identity":
            return actions
        offset, scale = self._view_params(actions)
        return actions * scale + offset

    def summary(self):
        return {
            "mode": self.mode,
            "offset_mean": float(self.offset.detach().float().mean().cpu()),
            "scale_mean": float(self.scale.detach().float().mean().cpu()),
            "data_min": float(self.data_min.detach().float().min().cpu()),
            "data_max": float(self.data_max.detach().float().max().cpu()),
        }


class ObservationNormalizer(nn.Module):
    MODE_TO_ID = {"identity": 0, "gaussian": 1}

    def __init__(self, obs_dim, mode="identity", eps=1e-6):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.eps = float(eps)
        mode_id = self.MODE_TO_ID.get(str(mode).lower(), 0)
        self.register_buffer("mode_id", torch.tensor(mode_id, dtype=torch.long))
        self.register_buffer("offset", torch.zeros(self.obs_dim, dtype=torch.float32))
        self.register_buffer("scale", torch.ones(self.obs_dim, dtype=torch.float32))

    @property
    def mode(self):
        mode_id = int(self.mode_id.item())
        for name, value in self.MODE_TO_ID.items():
            if value == mode_id:
                return name
        return "identity"

    @torch.no_grad()
    def fit(self, observations):
        if self.mode == "identity":
            self.offset.zero_()
            self.scale.fill_(1.0)
            return
        if isinstance(observations, np.ndarray):
            flat = observations.reshape(-1, self.obs_dim).astype(np.float32, copy=False)
            mean = torch.from_numpy(flat.mean(axis=0))
            std = torch.from_numpy(flat.std(axis=0)).clamp_min(self.eps)
        else:
            flat = observations.detach().float().reshape(-1, self.obs_dim)
            mean = flat.mean(dim=0)
            std = flat.std(dim=0, unbiased=False).clamp_min(self.eps)
        self.offset.copy_(mean.to(device=self.offset.device, dtype=self.offset.dtype))
        self.scale.copy_(std.to(device=self.scale.device, dtype=self.scale.dtype))

    def normalize(self, observations):
        if self.mode == "identity":
            return observations
        view_shape = [1] * (observations.dim() - 1) + [self.obs_dim]
        return (observations - self.offset.view(*view_shape)) / self.scale.view(*view_shape)

    def summary(self):
        return {
            "mode": self.mode,
            "offset_mean": float(self.offset.detach().float().mean().cpu()),
            "scale_mean": float(self.scale.detach().float().mean().cpu()),
            "scale_min": float(self.scale.detach().float().min().cpu()),
            "scale_max": float(self.scale.detach().float().max().cpu()),
        }


def _betas_for_alpha_bar(num_train_timesteps, max_beta=0.999):
    betas = []
    for i in range(int(num_train_timesteps)):
        t1 = i / float(num_train_timesteps)
        t2 = (i + 1) / float(num_train_timesteps)
        alpha_bar_t1 = math.cos((t1 + 0.008) / 1.008 * math.pi / 2.0) ** 2
        alpha_bar_t2 = math.cos((t2 + 0.008) / 1.008 * math.pi / 2.0) ** 2
        betas.append(min(1.0 - alpha_bar_t2 / alpha_bar_t1, max_beta))
    return torch.tensor(betas, dtype=torch.float32)


class LocalDDIMScheduler(nn.Module):
    """Small local scheduler for low-dim DDIM/DDPM experiments."""

    def __init__(
        self,
        num_train_timesteps=100,
        beta_start=1e-4,
        beta_end=2e-2,
        scheduler_type="local_linear_ddim",
        beta_schedule="linear",
        clip_sample=False,
        set_alpha_to_one=True,
        steps_offset=0,
        variance_type="fixed_small",
    ):
        super().__init__()
        self.num_train_timesteps = int(num_train_timesteps)
        scheduler_type = str(scheduler_type).lower()
        if scheduler_type == "local_ddim":
            scheduler_type = "local_linear_ddim"
        if scheduler_type == "local_ddpm":
            scheduler_type = "ddpm"
        beta_schedule = str(beta_schedule).lower()
        if scheduler_type in {"cosine_ddim", "ddpm"} and beta_schedule in {"linear", ""}:
            beta_schedule = "squaredcos_cap_v2"
        if beta_schedule == "squaredcos_cap_v2":
            betas = _betas_for_alpha_bar(self.num_train_timesteps)
        elif beta_schedule == "linear":
            betas = torch.linspace(float(beta_start), float(beta_end), self.num_train_timesteps)
        else:
            raise ValueError("unsupported DDIM beta_schedule={}".format(beta_schedule))
        alphas = 1.0 - betas
        self.scheduler_type = scheduler_type
        self.beta_schedule = beta_schedule
        self.clip_sample = bool(clip_sample)
        self.set_alpha_to_one = bool(set_alpha_to_one)
        self.steps_offset = int(steps_offset)
        self.variance_type = str(variance_type).lower()
        if self.scheduler_type == "ddpm" and self.variance_type != "fixed_small":
            raise ValueError("unsupported DDPM variance_type={}".format(self.variance_type))
        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas_cumprod", torch.cumprod(alphas, dim=0).float())
        self.register_buffer("final_alpha_cumprod", torch.tensor(1.0 if self.set_alpha_to_one else float(self.alphas_cumprod[0]), dtype=torch.float32))

    def add_noise(self, original_samples, noise, timesteps):
        timesteps = timesteps.to(original_samples.device).long()
        alpha_prod = self.alphas_cumprod.to(original_samples.device)[timesteps]
        sqrt_alpha = alpha_prod.sqrt().view(-1, 1, 1)
        sqrt_one_minus_alpha = (1.0 - alpha_prod).sqrt().view(-1, 1, 1)
        return sqrt_alpha * original_samples + sqrt_one_minus_alpha * noise

    def inference_timesteps(self, num_inference_steps, device):
        num_inference_steps = max(1, int(num_inference_steps))
        if self.scheduler_type in {"cosine_ddim", "ddpm"}:
            step_ratio = max(1, self.num_train_timesteps // num_inference_steps)
            timesteps = (torch.arange(num_inference_steps, dtype=torch.long, device=device) * step_ratio).flip(0)
            timesteps = timesteps + self.steps_offset
            return timesteps.clamp(0, self.num_train_timesteps - 1).long()
        if num_inference_steps == 1:
            return torch.tensor([self.num_train_timesteps - 1], dtype=torch.long, device=device)
        return torch.linspace(
            self.num_train_timesteps - 1,
            0,
            steps=num_inference_steps,
            dtype=torch.float32,
            device=device,
        ).round().long()

    def _predict_x0_eps(self, model_output, sample, alpha_prod_t, prediction_type):
        if prediction_type == "epsilon":
            pred_x0 = (sample - (1.0 - alpha_prod_t).sqrt() * model_output) / alpha_prod_t.sqrt().clamp_min(1e-8)
            pred_eps = model_output
        elif prediction_type == "sample":
            pred_x0 = model_output
            if self.clip_sample:
                pred_x0 = pred_x0.clamp(-1.0, 1.0)
            pred_eps = (sample - alpha_prod_t.sqrt() * pred_x0) / (1.0 - alpha_prod_t).sqrt().clamp_min(1e-8)
        else:
            raise ValueError("unsupported prediction_type={}".format(prediction_type))
        if prediction_type == "epsilon" and self.clip_sample:
            pred_x0 = pred_x0.clamp(-1.0, 1.0)
            pred_eps = (sample - alpha_prod_t.sqrt() * pred_x0) / (1.0 - alpha_prod_t).sqrt().clamp_min(1e-8)
        return pred_x0, pred_eps

    def _ddpm_step(self, model_output, timestep, prev_timestep, sample, prediction_type):
        alphas_cumprod = self.alphas_cumprod.to(sample.device)
        alpha_prod_t = alphas_cumprod[timestep].view(-1, 1, 1)
        if prev_timestep is None:
            alpha_prod_prev = torch.ones_like(alpha_prod_t)
            add_noise = torch.zeros(timestep.shape, dtype=torch.bool, device=sample.device)
        else:
            prev_timestep = prev_timestep.to(sample.device).long()
            valid_prev = prev_timestep >= 0
            prev_safe = prev_timestep.clamp(0, self.num_train_timesteps - 1)
            alpha_prod_prev = alphas_cumprod[prev_safe].view(-1, 1, 1)
            alpha_prod_prev = torch.where(valid_prev.view(-1, 1, 1), alpha_prod_prev, torch.ones_like(alpha_prod_prev))
            add_noise = valid_prev

        beta_prod_t = (1.0 - alpha_prod_t).clamp_min(1e-12)
        beta_prod_prev = (1.0 - alpha_prod_prev).clamp_min(0.0)
        current_alpha_t = (alpha_prod_t / alpha_prod_prev.clamp_min(1e-12)).clamp_min(1e-12)
        current_beta_t = 1.0 - current_alpha_t
        pred_x0, _ = self._predict_x0_eps(model_output, sample, alpha_prod_t, prediction_type)

        pred_original_coeff = alpha_prod_prev.sqrt() * current_beta_t / beta_prod_t
        current_sample_coeff = current_alpha_t.sqrt() * beta_prod_prev / beta_prod_t
        prev_sample = pred_original_coeff * pred_x0 + current_sample_coeff * sample

        if add_noise.any():
            variance = (beta_prod_prev * current_beta_t / beta_prod_t).clamp_min(1e-20)
            noise = torch.randn_like(sample)
            prev_sample = prev_sample + add_noise.view(-1, 1, 1).float() * variance.sqrt() * noise
        return prev_sample

    def step(self, model_output, timestep, prev_timestep, sample, prediction_type):
        if self.scheduler_type == "ddpm":
            return self._ddpm_step(model_output, timestep, prev_timestep, sample, prediction_type)

        alpha_prod_t = self.alphas_cumprod.to(sample.device)[timestep].view(-1, 1, 1)
        if prev_timestep is None or (torch.as_tensor(prev_timestep).long() < 0).all():
            alpha_prod_prev = self.final_alpha_cumprod.to(sample.device).view(1, 1, 1).expand_as(alpha_prod_t)
        else:
            alpha_prod_prev = self.alphas_cumprod.to(sample.device)[prev_timestep].view(-1, 1, 1)

        pred_x0, pred_eps = self._predict_x0_eps(model_output, sample, alpha_prod_t, prediction_type)
        return alpha_prod_prev.sqrt() * pred_x0 + (1.0 - alpha_prod_prev).sqrt() * pred_eps


class FiLMResidualBlock1D(nn.Module):
    def __init__(self, channels, cond_dim):
        super().__init__()
        groups = 8 if channels % 8 == 0 else 1
        self.norm1 = nn.GroupNorm(groups, channels)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.cond_proj = nn.Linear(cond_dim, channels * 2)
        self.act = nn.SiLU()

    def forward(self, x, cond):
        scale, bias = self.cond_proj(cond).chunk(2, dim=-1)
        h = self.conv1(self.act(self.norm1(x)))
        h = h * (1.0 + scale.unsqueeze(-1)) + bias.unsqueeze(-1)
        h = self.conv2(self.act(self.norm2(h)))
        return x + h


class ConditionalActionDenoiser1D(nn.Module):
    def __init__(self, action_dim, cond_dim, hidden_dim=128, num_blocks=3, timestep_dim=64, max_horizon=4, use_horizon_pos=False):
        super().__init__()
        self.in_proj = nn.Conv1d(int(action_dim), int(hidden_dim), kernel_size=1)
        self.use_horizon_pos = bool(use_horizon_pos)
        if self.use_horizon_pos:
            self.horizon_pos_emb = nn.Parameter(torch.zeros(1, int(hidden_dim), int(max_horizon)))
            nn.init.normal_(self.horizon_pos_emb, std=0.02)
        else:
            self.register_parameter("horizon_pos_emb", None)
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(timestep_dim),
            nn.Linear(timestep_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.cond_mlp = nn.Sequential(nn.Linear(cond_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.blocks = nn.ModuleList([FiLMResidualBlock1D(int(hidden_dim), int(cond_dim)) for _ in range(int(num_blocks))])
        groups = 8 if int(hidden_dim) % 8 == 0 else 1
        self.out = nn.Sequential(
            nn.GroupNorm(groups, int(hidden_dim)),
            nn.SiLU(),
            nn.Conv1d(int(hidden_dim), int(action_dim), kernel_size=1),
        )

    def forward(self, noisy_actions, timesteps, cond_vec):
        h = self.in_proj(noisy_actions.transpose(1, 2))
        if self.use_horizon_pos:
            if h.size(-1) > self.horizon_pos_emb.size(-1):
                raise ValueError("horizon {} exceeds positional table {}".format(h.size(-1), self.horizon_pos_emb.size(-1)))
            h = h + self.horizon_pos_emb[:, :, :h.size(-1)]
        cond = self.cond_mlp(cond_vec) + self.time_mlp(timesteps)
        for block in self.blocks:
            h = block(h, cond)
        return self.out(h).transpose(1, 2)


class Conv1dBlock(nn.Module):
    def __init__(self, inp_channels, out_channels, kernel_size=3, n_groups=8):
        super().__init__()
        groups = int(n_groups) if int(out_channels) % int(n_groups) == 0 else 1
        self.block = nn.Sequential(
            nn.Conv1d(inp_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x):
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, cond_dim, kernel_size=3, n_groups=8, cond_predict_scale=False):
        super().__init__()
        self.blocks = nn.ModuleList([
            Conv1dBlock(in_channels, out_channels, kernel_size=kernel_size, n_groups=n_groups),
            Conv1dBlock(out_channels, out_channels, kernel_size=kernel_size, n_groups=n_groups),
        ])
        self.cond_predict_scale = bool(cond_predict_scale)
        self.out_channels = int(out_channels)
        cond_channels = self.out_channels * 2 if self.cond_predict_scale else self.out_channels
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, cond_channels))
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, cond):
        out = self.blocks[0](x)
        embed = self.cond_encoder(cond)
        if self.cond_predict_scale:
            embed = embed.reshape(embed.shape[0], 2, self.out_channels, 1)
            scale = embed[:, 0]
            bias = embed[:, 1]
            out = scale * out + bias
        else:
            out = out + embed.unsqueeze(-1)
        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class Downsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class ConditionalUnet1D(nn.Module):
    """Local low-dim ConditionalUnet1D adapted to avoid external package deps."""

    def __init__(
        self,
        input_dim,
        global_cond_dim,
        diffusion_step_embed_dim=256,
        down_dims=(128, 256, 512),
        kernel_size=3,
        n_groups=8,
        cond_predict_scale=False,
    ):
        super().__init__()
        down_dims = tuple(int(x) for x in down_dims)
        all_dims = [int(input_dim)] + list(down_dims)
        start_dim = down_dims[0]
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_step_embed_dim),
            nn.Linear(diffusion_step_embed_dim, diffusion_step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(diffusion_step_embed_dim * 4, diffusion_step_embed_dim),
        )
        cond_dim = diffusion_step_embed_dim + int(global_cond_dim)
        in_out = list(zip(all_dims[:-1], all_dims[1:]))

        self.down_modules = nn.ModuleList()
        for idx, (dim_in, dim_out) in enumerate(in_out):
            is_last = idx >= len(in_out) - 1
            self.down_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(dim_in, dim_out, cond_dim, kernel_size, n_groups, cond_predict_scale),
                ConditionalResidualBlock1D(dim_out, dim_out, cond_dim, kernel_size, n_groups, cond_predict_scale),
                Downsample1d(dim_out) if not is_last else nn.Identity(),
            ]))

        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList([
            ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size, n_groups, cond_predict_scale),
            ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size, n_groups, cond_predict_scale),
        ])

        self.up_modules = nn.ModuleList()
        for idx, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = idx >= len(in_out) - 1
            self.up_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(dim_out * 2, dim_in, cond_dim, kernel_size, n_groups, cond_predict_scale),
                ConditionalResidualBlock1D(dim_in, dim_in, cond_dim, kernel_size, n_groups, cond_predict_scale),
                Upsample1d(dim_in) if not is_last else nn.Identity(),
            ]))

        self.final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size=kernel_size, n_groups=n_groups),
            nn.Conv1d(start_dim, int(input_dim), 1),
        )

    def forward(self, sample, timesteps, cond_vec):
        x = sample.transpose(1, 2)
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        if timesteps.dim() == 0:
            timesteps = timesteps[None]
        timesteps = timesteps.to(sample.device).expand(sample.shape[0])
        global_feature = torch.cat([self.diffusion_step_encoder(timesteps), cond_vec], dim=-1)

        skips = []
        for resnet, resnet2, downsample in self.down_modules:
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            skips.append(x)
            x = downsample(x)

        for mid in self.mid_modules:
            x = mid(x, global_feature)

        for resnet, resnet2, upsample in self.up_modules:
            skip = skips.pop()
            if skip.size(-1) != x.size(-1):
                skip = F.interpolate(skip, size=x.size(-1), mode="nearest")
            x = torch.cat([x, skip], dim=1)
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            x = upsample(x)

        if x.size(-1) != sample.size(1):
            x = F.interpolate(x, size=sample.size(1), mode="nearest")
        return self.final_conv(x).transpose(1, 2)


class TemporalConditionEncoderTCN(nn.Module):
    def __init__(self, frame_dim, cond_dim, hidden_dim=512, num_layers=3, kernel_size=3, dropout=0.0, pool="last"):
        super().__init__()
        self.pool = str(pool).lower()
        self.in_proj = nn.Linear(int(frame_dim), int(hidden_dim))
        layers = []
        for idx in range(int(num_layers)):
            dilation = 2 ** idx
            padding = dilation * (int(kernel_size) - 1) // 2
            layers.append(nn.Sequential(
                nn.Conv1d(int(hidden_dim), int(hidden_dim), kernel_size=int(kernel_size), padding=padding, dilation=dilation),
                nn.GroupNorm(8 if int(hidden_dim) % 8 == 0 else 1, int(hidden_dim)),
                nn.SiLU(),
                nn.Dropout(float(dropout)),
            ))
        self.layers = nn.ModuleList(layers)
        self.out = nn.Sequential(nn.Linear(int(hidden_dim), int(cond_dim)), nn.SiLU(), nn.Linear(int(cond_dim), int(cond_dim)))

    def forward(self, frame_emb):
        h = self.in_proj(frame_emb).transpose(1, 2)
        for layer in self.layers:
            y = layer(h)
            if y.size(-1) != h.size(-1):
                y = y[..., :h.size(-1)]
            h = h + y
        h = h.transpose(1, 2)
        if self.pool == "mean":
            pooled = h.mean(dim=1)
        elif self.pool == "last_mean":
            pooled = 0.5 * (h[:, -1] + h.mean(dim=1))
        else:
            pooled = h[:, -1]
        return self.out(pooled)


class DexRepFrameEncoder(nn.Module):
    def __init__(self, encoder_cfg, env_cfg):
        super().__init__()
        obs_dim_cfg = env_cfg["obs_dim"]
        self.obs_dim = [
            int(obs_dim_cfg["prop"]),
            int(obs_dim_cfg["dexrep_sensor"]),
            int(obs_dim_cfg["dexrep_pnl"]),
        ]
        self._register_obs_process_mask(pro_dim=int(obs_dim_cfg["prop"]))
        self.bn_type = encoder_cfg["bn_type"]
        if self.bn_type == "part":
            self.bn_pnl = nn.BatchNorm1d(self.obs_dim[2])
        elif self.bn_type == "full":
            self.bn_pnl = nn.BatchNorm1d(sum(self.obs_dim[1:]))
        elif self.bn_type == "null":
            self.bn_pnl = None
        else:
            raise NotImplementedError("bn_type not implemented: {}".format(self.bn_type))

        emb_dim = int(encoder_cfg["emb_dim"])
        self.emb_dim = emb_dim
        self.state_enc = nn.Linear(self.obs_dim[0], emb_dim)
        self.dexrep_sensor_enc = nn.Linear(self.obs_dim[1], emb_dim)
        self.dexrep_pointL_enc = nn.Linear(self.obs_dim[2], emb_dim)
        torch.nn.init.orthogonal_(self.state_enc.weight, gain=np.sqrt(2))
        torch.nn.init.orthogonal_(self.dexrep_sensor_enc.weight, gain=np.sqrt(2))
        torch.nn.init.orthogonal_(self.dexrep_pointL_enc.weight, gain=np.sqrt(2))

    def _register_obs_process_mask(self, pro_dim=100):
        reshape84_149_part = torch.arange(84, 149).reshape(5, 13)
        remove_indice_part = reshape84_149_part[:, -6:].reshape(-1)
        remove28_56 = torch.arange(28, 56)
        remove56_84 = torch.arange(56, 84)
        remove149_179 = torch.arange(149, 179)
        remove216_222 = torch.arange(216, 222)
        index_to_remove = torch.cat([remove56_84, remove149_179])
        if pro_dim == 134:
            final_remove = torch.cat([index_to_remove, remove_indice_part])
        elif pro_dim == 128:
            final_remove = torch.cat([index_to_remove, remove_indice_part, remove216_222])
        elif pro_dim == 100:
            final_remove = torch.cat([index_to_remove, remove_indice_part, remove216_222, remove28_56])
        else:
            raise NotImplementedError("pro_dim not implemented: {}".format(pro_dim))
        self.register_buffer("obs_mask", ~torch.isin(torch.arange(2582), final_remove), persistent=False)

    def obs_division(self, x):
        out = []
        start = 0
        for dim in self.obs_dim:
            out.append(x[:, start:start + dim])
            start += dim
        return out

    def forward(self, observations):
        if observations.dim() != 3:
            raise ValueError("DexRepFrameEncoder expects obs shape (B,K,D), got {}".format(observations.shape))
        if observations.size(-1) == 2582:
            observations = observations[..., self.obs_mask.to(observations.device)]
        batch_size, history_len, obs_dim = observations.shape
        flat_obs = observations.reshape(batch_size * history_len, obs_dim)
        if self.bn_type == "part":
            state, dexrep_sensor, dexrep_pnl_raw = self.obs_division(flat_obs)
            dexrep_pnl = self.bn_pnl(dexrep_pnl_raw)
        elif self.bn_type == "full":
            flat_obs = flat_obs.clone()
            flat_obs[:, self.obs_dim[0]:] = self.bn_pnl(flat_obs[:, self.obs_dim[0]:])
            state, dexrep_sensor, dexrep_pnl = self.obs_division(flat_obs)
        else:
            state, dexrep_sensor, dexrep_pnl = self.obs_division(flat_obs)
        state_emb = self.state_enc(state)
        sensor_emb = F.normalize(self.dexrep_sensor_enc(dexrep_sensor), dim=-1)
        pnl_emb = F.normalize(self.dexrep_pointL_enc(dexrep_pnl), dim=-1)
        frame_emb = torch.cat([state_emb, sensor_emb, pnl_emb], dim=-1)
        return frame_emb.reshape(batch_size, history_len, -1)


class DexRepDiffusionChunkPolicy(nn.Module):
    def __init__(self, obs_shape, actions_shape, initial_std, model_cfg, encoder_cfg, env_cfg, encoder_only=False, **kwargs):
        del obs_shape, encoder_only, kwargs
        super().__init__()
        self.action_dim = int(actions_shape)
        self.n_obs_steps = int(encoder_cfg.get("n_obs_steps", os.environ.get("DEXGRASP_TEMPORAL_HISTORY", 4)))
        self.action_chunk_horizon = int(encoder_cfg.get("action_chunk_horizon", os.environ.get("DEXGRASP_ACTION_CHUNK_HORIZON", 4)))
        if self.n_obs_steps < 1 or self.action_chunk_horizon < 1:
            raise ValueError("DexRepDiffusionChunkPolicy expects positive K/H")

        prediction_type = model_cfg.get("diffusion_prediction_type", os.environ.get("DEXGRASP_DIFFUSION_PREDICTION_TYPE", "sample"))
        self.register_buffer("prediction_type_id", torch.tensor(_prediction_type_to_id(prediction_type), dtype=torch.long))
        self.num_train_timesteps = int(model_cfg.get("diffusion_num_train_timesteps", os.environ.get("DEXGRASP_DIFFUSION_NUM_TRAIN_TIMESTEPS", 100)))
        self.num_inference_steps = int(model_cfg.get("diffusion_num_inference_steps", os.environ.get("DEXGRASP_DIFFUSION_NUM_INFERENCE_STEPS", 8)))
        self.cond_dim = int(model_cfg.get("diffusion_cond_dim", os.environ.get("DEXGRASP_DIFFUSION_COND_DIM", 512)))
        self.diffusion_arch = str(model_cfg.get("diffusion_arch", os.environ.get("DEXGRASP_DIFFUSION_ARCH", "mlp1d"))).lower()
        hidden_dim = int(model_cfg.get("diffusion_hidden_dim", os.environ.get("DEXGRASP_DIFFUSION_HIDDEN_DIM", 128)))
        num_blocks = int(model_cfg.get("diffusion_num_blocks", os.environ.get("DEXGRASP_DIFFUSION_NUM_BLOCKS", 3)))
        scheduler_type = model_cfg.get("diffusion_scheduler", os.environ.get("DEXGRASP_DIFFUSION_SCHEDULER", "local_linear_ddim"))
        beta_schedule = model_cfg.get("diffusion_beta_schedule", os.environ.get("DEXGRASP_DIFFUSION_BETA_SCHEDULE", "linear"))
        clip_sample = bool(model_cfg.get("ddim_clip_sample", _env_flag("DEXGRASP_DDIM_CLIP_SAMPLE", "0")))
        set_alpha_to_one = bool(model_cfg.get("ddim_set_alpha_to_one", _env_flag("DEXGRASP_DDIM_SET_ALPHA_TO_ONE", "1")))
        steps_offset = int(model_cfg.get("ddim_steps_offset", os.environ.get("DEXGRASP_DDIM_STEPS_OFFSET", 0)))
        variance_type = model_cfg.get("diffusion_variance_type", os.environ.get("DEXGRASP_DIFFUSION_VARIANCE_TYPE", "fixed_small"))

        self.frame_encoder = DexRepFrameEncoder(encoder_cfg, env_cfg)
        self.frame_emb_dim = len(self.frame_encoder.obs_dim) * int(encoder_cfg["emb_dim"])
        self.use_force_tactile = _env_flag("DEXGRASP_FORCE_TACTILE", "0")
        self.tactile_dim = int(model_cfg.get("tactile_force_dim", os.environ.get("DEXGRASP_FORCE_TACTILE_DIM", 32)))
        self.tactile_encoder = TactileForceEncoderF2R(out_dim=self.tactile_dim) if self.use_force_tactile else None
        self.tactile_proj = nn.Linear(self.tactile_dim, self.cond_dim, bias=False) if self.use_force_tactile else None
        self.tactile_gate_logit = (
            nn.Parameter(torch.tensor(float(os.environ.get("DEXGRASP_FORCE_TACTILE_GATE_INIT", "-5.0")), dtype=torch.float32))
            if self.use_force_tactile
            else None
        )
        self.tactile_residual_scale = (
            nn.Parameter(torch.tensor(float(os.environ.get("DEXGRASP_TACTILE_RESIDUAL_SCALE_INIT", "0.0")), dtype=torch.float32))
            if self.use_force_tactile
            else None
        )
        self.tactile_residual_alpha = float(model_cfg.get("tactile_residual_alpha", os.environ.get("DEXGRASP_TACTILE_RESIDUAL_ALPHA", 0.01)))
        obs_normalizer_mode = model_cfg.get("obs_normalizer", os.environ.get("DEXGRASP_OBS_NORMALIZER", "identity"))
        self.obs_normalizer = ObservationNormalizer(sum(self.frame_encoder.obs_dim), mode=obs_normalizer_mode)

        cond_encoder_type = str(model_cfg.get("temporal_cond_encoder", os.environ.get("DEXGRASP_TEMPORAL_COND_ENCODER", "flat"))).lower()
        self.temporal_cond_encoder = cond_encoder_type
        if cond_encoder_type == "tcn":
            tcn_hidden = int(model_cfg.get("temporal_cond_hidden_dim", os.environ.get("DEXGRASP_TEMPORAL_COND_HIDDEN_DIM", max(self.cond_dim, 512))))
            tcn_layers = int(model_cfg.get("temporal_cond_num_layers", os.environ.get("DEXGRASP_TEMPORAL_COND_NUM_LAYERS", 3)))
            tcn_kernel = int(model_cfg.get("temporal_cond_kernel_size", os.environ.get("DEXGRASP_TEMPORAL_COND_KERNEL_SIZE", 3)))
            tcn_dropout = float(model_cfg.get("temporal_cond_dropout", os.environ.get("DEXGRASP_TEMPORAL_COND_DROPOUT", 0.0)))
            tcn_pool = model_cfg.get("temporal_cond_pool", os.environ.get("DEXGRASP_TEMPORAL_COND_POOL", "last"))
            self.cond_encoder = TemporalConditionEncoderTCN(
                frame_dim=self.frame_emb_dim,
                cond_dim=self.cond_dim,
                hidden_dim=tcn_hidden,
                num_layers=tcn_layers,
                kernel_size=tcn_kernel,
                dropout=tcn_dropout,
                pool=tcn_pool,
            )
        else:
            cond_hidden = max(self.cond_dim, 512)
            self.cond_encoder = nn.Sequential(
                nn.Linear(self.frame_emb_dim * self.n_obs_steps, cond_hidden),
                _activation(model_cfg.get("activation", "elu")),
                nn.Linear(cond_hidden, self.cond_dim),
            )

        if self.diffusion_arch == "unet1d":
            down_dims_env = model_cfg.get("unet_down_dims", os.environ.get("DEXGRASP_UNET_DOWN_DIMS", "128,256,512"))
            if isinstance(down_dims_env, str):
                down_dims = tuple(int(x.strip()) for x in down_dims_env.split(",") if x.strip())
            else:
                down_dims = tuple(int(x) for x in down_dims_env)
            self.denoiser = ConditionalUnet1D(
                input_dim=self.action_dim,
                global_cond_dim=self.cond_dim,
                diffusion_step_embed_dim=int(model_cfg.get("diffusion_step_embed_dim", os.environ.get("DEXGRASP_DIFFUSION_STEP_EMBED_DIM", 256))),
                down_dims=down_dims,
                kernel_size=int(model_cfg.get("unet_kernel_size", os.environ.get("DEXGRASP_UNET_KERNEL_SIZE", 3))),
                n_groups=int(model_cfg.get("unet_n_groups", os.environ.get("DEXGRASP_UNET_N_GROUPS", 8))),
                cond_predict_scale=bool(model_cfg.get("unet_cond_predict_scale", _env_flag("DEXGRASP_UNET_COND_PREDICT_SCALE", "1"))),
            )
        else:
            self.denoiser = ConditionalActionDenoiser1D(
                action_dim=self.action_dim,
                cond_dim=self.cond_dim,
                hidden_dim=hidden_dim,
                num_blocks=num_blocks,
                max_horizon=self.action_chunk_horizon,
                use_horizon_pos=bool(model_cfg.get("diffusion_use_horizon_pos_emb", _env_flag("DEXGRASP_DIFFUSION_USE_HORIZON_POS_EMB", "0"))),
            )
        self.scheduler = LocalDDIMScheduler(
            num_train_timesteps=self.num_train_timesteps,
            scheduler_type=scheduler_type,
            beta_schedule=beta_schedule,
            clip_sample=clip_sample,
            set_alpha_to_one=set_alpha_to_one,
            steps_offset=steps_offset,
            variance_type=variance_type,
        )
        normalizer_mode = model_cfg.get("action_normalizer", os.environ.get("DEXGRASP_ACTION_NORMALIZER", "identity"))
        self.action_normalizer = ActionNormalizer(self.action_dim, mode=normalizer_mode)
        group_weights = model_cfg.get("action_group_weights", os.environ.get("DEXGRASP_ACTION_GROUP_WEIGHTS", "1.0,1.0,1.0"))
        if isinstance(group_weights, str):
            group_weights = [float(x.strip()) for x in group_weights.split(",") if x.strip()]
        group_weights = list(group_weights)
        while len(group_weights) < 3:
            group_weights.append(1.0)
        action_dim_weights = torch.ones(self.action_dim, dtype=torch.float32)
        action_dim_weights[:3] = float(group_weights[0])
        action_dim_weights[3:6] = float(group_weights[1])
        action_dim_weights[6:] = float(group_weights[2])
        self.register_buffer("action_dim_loss_weights", action_dim_weights)
        early_mode = str(model_cfg.get("early_offset_weight_mode", os.environ.get("DEXGRASP_EARLY_OFFSET_WEIGHT_MODE", "exp"))).lower()
        early_coeff = float(model_cfg.get("early_offset_weight_coeff", os.environ.get("DEXGRASP_EARLY_OFFSET_WEIGHT_COEFF", 0.08)))
        offsets = torch.arange(self.action_chunk_horizon, dtype=torch.float32)
        if early_mode in {"none", "flat", "uniform"}:
            offset_weights = torch.ones_like(offsets)
        elif early_mode in {"linear"}:
            offset_weights = torch.linspace(1.0 + early_coeff, 1.0, self.action_chunk_horizon)
        else:
            offset_weights = torch.exp(-early_coeff * offsets)
        offset_weights = offset_weights / offset_weights.mean().clamp_min(1e-6)
        self.register_buffer("offset_loss_weights", offset_weights)
        self.log_std = nn.Parameter(np.log(initial_std) * torch.ones(self.action_dim))
        self._history_buffer = None
        self._history_valid = None
        self._tactile_history_buffer = None
        self._tactile_history_valid = None
        self._last_action_stats = {}
        self._last_tactile_summary = {}

    @property
    def prediction_type(self):
        return _prediction_id_to_type(self.prediction_type_id.item())

    def _ensure_temporal(self, observations):
        if observations.dim() == 2:
            observations = observations.unsqueeze(1).repeat(1, self.n_obs_steps, 1)
        elif observations.dim() != 3:
            raise ValueError("diffusion DexRep expects obs shape (B,D) or (B,K,D), got {}".format(observations.shape))
        if observations.size(1) != self.n_obs_steps:
            raise ValueError("diffusion history length mismatch: got {}, expected {}".format(observations.size(1), self.n_obs_steps))
        return observations.float()

    def _ensure_tactile_temporal(self, tactile_force):
        if tactile_force is None:
            return None
        if tactile_force.dim() == 3:
            tactile_force = tactile_force.unsqueeze(1).repeat(1, self.n_obs_steps, 1, 1)
        elif tactile_force.dim() != 4:
            raise ValueError("force tactile expects shape (B,5,3) or (B,K,5,3), got {}".format(tactile_force.shape))
        if tactile_force.size(1) != self.n_obs_steps:
            raise ValueError("force tactile history length mismatch: got {}, expected {}".format(tactile_force.size(1), self.n_obs_steps))
        if tactile_force.size(-2) != 5 or tactile_force.size(-1) != 3:
            raise ValueError("force tactile expects last dims (5,3), got {}".format(tactile_force.shape))
        return tactile_force.float()

    def _prepare_tactile_normalized(self, tactile_force, cond_vec):
        if self.tactile_encoder is None or tactile_force is None:
            return None
        tactile_force = self._ensure_tactile_temporal(tactile_force.to(device=cond_vec.device, dtype=cond_vec.dtype))
        x = self.tactile_encoder.normalize_force(tactile_force)
        if self.training:
            whole_p = float(os.environ.get("DEXGRASP_FORCE_TACTILE_WHOLE_DROPOUT", "0.0"))
            finger_p = float(os.environ.get("DEXGRASP_FORCE_TACTILE_FINGER_DROPOUT", "0.0"))
            channel_p = float(os.environ.get("DEXGRASP_FORCE_TACTILE_CHANNEL_DROPOUT", "0.0"))
            if whole_p > 0:
                keep = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) >= whole_p).float()
                x = x * keep
            if finger_p > 0:
                keep = (torch.rand(x.shape[0], 1, x.shape[2], 1, device=x.device) >= finger_p).float()
                x = x * keep
            if channel_p > 0:
                keep = (torch.rand(x.shape[0], 1, 1, x.shape[3], device=x.device) >= channel_p).float()
                x = x * keep
        if _env_flag("DEXGRASP_ZERO_TACTILE_FORCE", "0"):
            x = torch.zeros_like(x)
        return x

    def _apply_force_tactile(self, cond_vec, tactile_force):
        if self.tactile_encoder is None or tactile_force is None:
            self._last_tactile_summary = {}
            return cond_vec
        if _env_flag("DEXGRASP_DISABLE_TACTILE_RESIDUAL", "0"):
            self._last_tactile_summary = {"disabled_residual": True}
            return cond_vec
        tactile_norm = self._prepare_tactile_normalized(tactile_force, cond_vec)
        tactile_vec = self.tactile_encoder.encode_delta(tactile_norm)
        tactile_cond = self.tactile_proj(tactile_vec)
        gate = torch.sigmoid(self.tactile_gate_logit).to(cond_vec.dtype)
        residual = self.tactile_residual_scale.to(cond_vec.dtype) * gate * tactile_cond
        residual_norm = residual.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        cond_norm = cond_vec.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        max_norm = float(self.tactile_residual_alpha) * cond_norm
        cap_scale = torch.clamp(max_norm / residual_norm, max=1.0)
        residual = residual * cap_scale
        ratio = residual.norm(dim=-1) / cond_vec.norm(dim=-1).clamp_min(1e-9)
        self._last_tactile_summary = {
            "gate": float(gate.detach().cpu()),
            "residual_scale": float(self.tactile_residual_scale.detach().cpu()),
            "tactile_dim": int(tactile_vec.shape[-1]),
            "force_abs_mean": float(tactile_norm.detach().abs().mean().cpu()),
            "force_abs_max": float(tactile_norm.detach().abs().max().cpu()),
            "tactile_vec_norm": float(tactile_vec.detach().norm(dim=-1).mean().cpu()),
            "residual_ratio_mean": float(ratio.detach().mean().cpu()),
            "residual_ratio_p95": float(torch.quantile(ratio.detach().float(), 0.95).cpu()),
            "residual_cap_alpha": float(self.tactile_residual_alpha),
            "residual_cap_hit_rate": float((cap_scale < 0.999).float().mean().detach().cpu()),
        }
        return cond_vec + residual

    def encode_condition(self, observations, tactile_force=None):
        observations = self._ensure_temporal(observations)
        if observations.size(-1) == 2582:
            observations = observations[..., self.frame_encoder.obs_mask.to(observations.device)]
        observations = self.obs_normalizer.normalize(observations)
        frame_emb = self.frame_encoder(observations)
        if self.temporal_cond_encoder == "tcn":
            cond_vec = self.cond_encoder(frame_emb)
        else:
            cond_vec = self.cond_encoder(frame_emb.reshape(frame_emb.size(0), -1))
        cond_vec = self._apply_force_tactile(cond_vec, tactile_force)
        return frame_emb, cond_vec

    def fit_action_normalizer(self, actions):
        self.action_normalizer.fit(actions)

    def fit_obs_normalizer(self, observations):
        self.obs_normalizer.fit(observations)

    def fit_tactile_force_normalizer(self, tactile_force):
        if self.tactile_encoder is not None:
            self.tactile_encoder.fit(tactile_force)

    def tactile_summary(self):
        if self.tactile_encoder is None:
            return {"enabled": False}
        out = {
            "enabled": True,
            "tactile_dim": int(self.tactile_dim),
            "gate": float(torch.sigmoid(self.tactile_gate_logit.detach()).cpu()),
            "gate_logit": float(self.tactile_gate_logit.detach().cpu()),
            "residual_scale": float(self.tactile_residual_scale.detach().cpu()),
            "residual_alpha": float(self.tactile_residual_alpha),
        }
        out.update(self.tactile_encoder.summary())
        return out

    def compute_loss(self, batch):
        observations = batch["obs"].float()
        actions = batch["actions"].float()
        if actions.dim() != 3:
            raise ValueError("diffusion chunk loss expects actions shape (B,H,A), got {}".format(actions.shape))
        action_mask = batch.get("action_mask")
        if action_mask is None:
            action_mask = torch.ones(actions.shape[:2], dtype=actions.dtype, device=actions.device)
        else:
            action_mask = action_mask.to(device=actions.device, dtype=actions.dtype)

        _, cond_vec = self.encode_condition(observations, batch.get("tactile_force"))
        nactions = self.action_normalizer.normalize(actions)
        noise = torch.randn_like(nactions)
        timesteps = torch.randint(0, self.num_train_timesteps, (nactions.shape[0],), device=nactions.device, dtype=torch.long)
        noisy_actions = self.scheduler.add_noise(nactions, noise, timesteps)
        pred = self.denoiser(noisy_actions, timesteps, cond_vec)
        target = noise if self.prediction_type == "epsilon" else nactions
        per_dim_loss = F.mse_loss(pred, target, reduction="none") * self.action_dim_loss_weights.view(1, 1, -1)
        per_step_loss = per_dim_loss.mean(dim=-1)
        loss_mask = action_mask * self.offset_loss_weights.view(1, -1)
        denom = loss_mask.sum().clamp_min(1.0)
        loss = (per_step_loss * loss_mask).sum() / denom
        return loss, {
            "loss": loss,
            "diffusion_loss": loss.detach(),
            "target_mse": loss.detach(),
            "mask_valid": action_mask.mean().detach(),
            "offset_weight_mean": self.offset_loss_weights.mean().detach(),
        }

    def forward(self, observations):
        return self.sample_action(observations, num_inference_steps=self.num_inference_steps)

    def reset_history(self, env_ids=None):
        if env_ids is None or self._history_buffer is None:
            self._history_buffer = None
            self._history_valid = None
            self._tactile_history_buffer = None
            self._tactile_history_valid = None
            return
        env_ids = torch.as_tensor(env_ids, device=self._history_buffer.device, dtype=torch.long).reshape(-1)
        if env_ids.numel() > 0:
            self._history_valid[env_ids] = False
            if self._tactile_history_valid is not None:
                self._tactile_history_valid[env_ids] = False

    def _history_from_current_obs(self, observations):
        batch_size = observations.size(0)
        if (
            self._history_buffer is None
            or self._history_buffer.size(0) != batch_size
            or self._history_buffer.size(-1) != observations.size(-1)
            or self._history_buffer.device != observations.device
        ):
            self._history_buffer = observations.unsqueeze(1).repeat(1, self.n_obs_steps, 1).detach().clone()
            self._history_valid = torch.ones(batch_size, dtype=torch.bool, device=observations.device)
            return self._history_buffer
        invalid = ~self._history_valid
        if invalid.any():
            self._history_buffer[invalid] = observations[invalid].unsqueeze(1).repeat(1, self.n_obs_steps, 1)
            self._history_valid[invalid] = True
        self._history_buffer = torch.cat([self._history_buffer[:, 1:], observations.unsqueeze(1).detach()], dim=1)
        return self._history_buffer

    def _history_from_current_tactile(self, tactile_force):
        tactile_force = tactile_force.float()
        if tactile_force.dim() != 3 or tactile_force.size(-2) != 5 or tactile_force.size(-1) != 3:
            raise ValueError("force tactile current frame expects shape (B,5,3), got {}".format(tactile_force.shape))
        batch_size = tactile_force.size(0)
        if (
            self._tactile_history_buffer is None
            or self._tactile_history_buffer.size(0) != batch_size
            or self._tactile_history_buffer.device != tactile_force.device
        ):
            self._tactile_history_buffer = tactile_force.unsqueeze(1).repeat(1, self.n_obs_steps, 1, 1).detach().clone()
            self._tactile_history_valid = torch.ones(batch_size, dtype=torch.bool, device=tactile_force.device)
            return self._tactile_history_buffer
        invalid = ~self._tactile_history_valid
        if invalid.any():
            self._tactile_history_buffer[invalid] = tactile_force[invalid].unsqueeze(1).repeat(1, self.n_obs_steps, 1, 1)
            self._tactile_history_valid[invalid] = True
        self._tactile_history_buffer = torch.cat([self._tactile_history_buffer[:, 1:], tactile_force.unsqueeze(1).detach()], dim=1)
        return self._tactile_history_buffer

    @torch.no_grad()
    def sample_action(self, observations, tactile_force=None, num_inference_steps=None):
        self.eval()
        if observations.dim() == 2:
            history = self._history_from_current_obs(observations.float())
        else:
            history = self._ensure_temporal(observations)
        if tactile_force is not None:
            if observations.dim() == 2 and tactile_force.dim() == 3:
                tactile_force = self._history_from_current_tactile(tactile_force)
            else:
                tactile_force = self._ensure_tactile_temporal(tactile_force)
        _, cond_vec = self.encode_condition(history, tactile_force)
        sample = torch.randn(
            history.shape[0],
            self.action_chunk_horizon,
            self.action_dim,
            device=history.device,
            dtype=history.dtype,
        )
        timesteps = self.scheduler.inference_timesteps(
            self.num_inference_steps if num_inference_steps is None else num_inference_steps,
            history.device,
        )
        for idx, timestep in enumerate(timesteps):
            t = torch.full((history.shape[0],), int(timestep.item()), device=history.device, dtype=torch.long)
            model_output = self.denoiser(sample, t, cond_vec)
            if idx + 1 < len(timesteps):
                prev_t = torch.full((history.shape[0],), int(timesteps[idx + 1].item()), device=history.device, dtype=torch.long)
            else:
                prev_t = None
            sample = self.scheduler.step(model_output, t, prev_t, sample, self.prediction_type)

        raw_action = self.action_normalizer.unnormalize(sample)
        action = raw_action.clamp(-1.0, 1.0)
        clamp_hit = (raw_action.lt(-1.0) | raw_action.gt(1.0)).float().mean()
        self._last_action_stats = {
            "min": float(action.min().detach().cpu()),
            "max": float(action.max().detach().cpu()),
            "mean": float(action.mean().detach().cpu()),
            "raw_min": float(raw_action.min().detach().cpu()),
            "raw_max": float(raw_action.max().detach().cpu()),
            "clamp_hit_rate": float(clamp_hit.detach().cpu()),
            "num_inference_steps": int(len(timesteps)),
            "prediction_type": self.prediction_type,
            "scheduler_type": self.scheduler.scheduler_type,
            "beta_schedule": self.scheduler.beta_schedule,
            "clip_sample": self.scheduler.clip_sample,
            "set_alpha_to_one": self.scheduler.set_alpha_to_one,
            "steps_offset": self.scheduler.steps_offset,
            "variance_type": self.scheduler.variance_type,
            "train_timesteps": int(self.num_train_timesteps),
            "diffusion_arch": self.diffusion_arch,
            "temporal_cond_encoder": self.temporal_cond_encoder,
        }
        return action

    @torch.no_grad()
    def act_inference(self, observations, tactile_force=None):
        t0 = time.perf_counter()
        action = self.sample_action(observations, tactile_force=tactile_force, num_inference_steps=self.num_inference_steps)
        self._last_action_stats["policy_wall_ms"] = (time.perf_counter() - t0) * 1000.0
        if self._last_tactile_summary:
            self._last_action_stats.update({"tactile_" + k: v for k, v in self._last_tactile_summary.items()})
        return action
