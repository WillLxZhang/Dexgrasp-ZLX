"""Clean-room no-tactile DexRep chunk diffusion policy.

This file is a minimal local implementation for the 4.2 clean A/B experiment.
It follows the low-dim global-condition diffusion shape used by Diffusion
Policy and DP3 (MIT licensed references)
but does not copy their packages or enable point cloud/tactile branches.
"""

import copy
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


def _decoder_activation_fn(name):
    name = str(name).lower()
    if name == "relu":
        return F.relu
    if name == "gelu":
        return F.gelu
    raise RuntimeError("unsupported decoder activation={}".format(name))


class ResidualFiLMAdapter(nn.Module):
    def __init__(self, d_model, hidden_mult=1, modulation_off=False):
        super().__init__()
        hidden_dim = max(int(d_model), int(d_model) * int(hidden_mult))
        self.modulation_off = bool(modulation_off)
        self.norm = nn.LayerNorm(int(d_model))
        self.fc1 = nn.Linear(int(d_model), hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 2 * int(d_model))
        self.gate = nn.Parameter(torch.zeros(int(d_model)))
        self.act = nn.GELU()
        self.reset_modulation_to_zero()

    def reset_modulation_to_zero(self):
        nn.init.zeros_(self.gate)

    def forward(self, residual, cond):
        if self.modulation_off:
            return residual
        scale, shift = self.fc2(self.act(self.fc1(self.norm(cond)))).chunk(2, dim=-1)
        gate = torch.tanh(self.gate).view(*([1] * (residual.dim() - 1)), -1)
        return residual + gate * (residual * scale + shift)


class MemoryConditionContext(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.0):
        super().__init__()
        d_model = int(d_model)
        nhead = int(nhead)
        if d_model % nhead != 0:
            raise ValueError("d_model={} must be divisible by nhead={}".format(d_model, nhead))
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.query_norm = nn.LayerNorm(d_model)
        self.memory_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(float(dropout))

    def _expand_attn_mask(self, memory_mask, batch_size, tgt_len, memory_len, device, dtype):
        additive = None
        blocked = torch.zeros(batch_size, self.nhead, tgt_len, memory_len, dtype=torch.bool, device=device)
        if memory_mask is None:
            return additive, blocked

        mask = memory_mask.to(device)
        expected = (int(tgt_len), int(memory_len))
        if mask.dim() == 2:
            if tuple(mask.shape) != expected:
                raise RuntimeError(
                    "memory_mask shape {} does not match target/memory shape {}".format(tuple(mask.shape), expected)
                )
            mask = mask.view(1, 1, int(tgt_len), int(memory_len)).expand(batch_size, self.nhead, -1, -1)
        elif mask.dim() == 3:
            if tuple(mask.shape[-2:]) != expected:
                raise RuntimeError(
                    "memory_mask shape {} does not match target/memory shape {}".format(tuple(mask.shape), expected)
                )
            leading = int(mask.shape[0])
            if leading == batch_size * self.nhead:
                mask = mask.view(batch_size, self.nhead, int(tgt_len), int(memory_len))
            elif leading == batch_size:
                mask = mask.view(batch_size, 1, int(tgt_len), int(memory_len)).expand(-1, self.nhead, -1, -1)
            elif leading == self.nhead:
                mask = mask.view(1, self.nhead, int(tgt_len), int(memory_len)).expand(batch_size, -1, -1, -1)
            elif leading == 1:
                mask = mask.view(1, 1, int(tgt_len), int(memory_len)).expand(batch_size, self.nhead, -1, -1)
            else:
                raise RuntimeError(
                    "cannot map memory_mask batch/head dimension {} to batch {} and nhead {}".format(
                        leading, batch_size, self.nhead
                    )
                )
        else:
            raise RuntimeError("unsupported memory_mask dim {}".format(mask.dim()))

        if mask.dtype == torch.bool:
            blocked = mask
        else:
            mask = mask.to(dtype=dtype)
            additive = mask
            blocked = ~torch.isfinite(mask)
        return additive, blocked

    def _apply_key_padding_mask(self, additive, blocked, memory_key_padding_mask, batch_size, memory_len, device, dtype):
        if memory_key_padding_mask is None:
            return additive, blocked
        mask = memory_key_padding_mask.to(device)
        if tuple(mask.shape) != (batch_size, memory_len):
            raise RuntimeError(
                "memory_key_padding_mask shape {} does not match batch/memory shape {}".format(
                    tuple(mask.shape), (batch_size, memory_len)
                )
            )
        if mask.dtype == torch.bool:
            blocked = blocked | mask.view(batch_size, 1, 1, memory_len)
            return additive, blocked

        pad_additive = mask.to(dtype=dtype).view(batch_size, 1, 1, memory_len)
        additive = pad_additive if additive is None else additive + pad_additive
        blocked = blocked | ~torch.isfinite(pad_additive)
        return additive, blocked

    def forward(self, query, memory, memory_mask=None, memory_key_padding_mask=None):
        if query.dim() != 3 or memory.dim() != 3:
            raise ValueError("MemoryConditionContext expects query/memory as (B,T,D)/(B,S,D)")
        batch_size, tgt_len, d_query = query.shape
        mem_batch, memory_len, d_memory = memory.shape
        if batch_size != mem_batch or d_query != self.d_model or d_memory != self.d_model:
            raise ValueError(
                "query/memory shape mismatch: query={}, memory={}, d_model={}".format(
                    tuple(query.shape), tuple(memory.shape), self.d_model
                )
            )

        device = query.device
        dtype = query.dtype
        memory_context = self.memory_norm(memory)
        q = self.q_proj(self.query_norm(query))
        k = self.k_proj(memory_context)
        v = self.v_proj(memory_context)

        q = q.view(batch_size, tgt_len, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, memory_len, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, memory_len, self.nhead, self.head_dim).transpose(1, 2)

        additive, blocked = self._expand_attn_mask(memory_mask, batch_size, tgt_len, memory_len, device, dtype)
        additive, blocked = self._apply_key_padding_mask(
            additive,
            blocked,
            memory_key_padding_mask,
            batch_size,
            memory_len,
            device,
            dtype,
        )

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        if additive is not None:
            scores = scores + additive
        scores = scores.masked_fill(blocked, float("-inf"))

        all_blocked = blocked.all(dim=-1, keepdim=True)
        scores = scores.masked_fill(all_blocked, 0.0)
        weights = torch.softmax(scores, dim=-1)
        weights = weights.masked_fill(all_blocked, 0.0)
        pooled = torch.matmul(self.dropout(weights), v)
        pooled = pooled.transpose(1, 2).contiguous().view(batch_size, tgt_len, self.d_model)
        pooled = self.out_proj(pooled)
        target_all_blocked = all_blocked.all(dim=1).squeeze(-1)
        return pooled.masked_fill(target_all_blocked.unsqueeze(-1), 0.0)


class ModulatedTransformerDecoderLayer(nn.Module):
    """TransformerDecoderLayer(norm_first=True) with zero-gated memory FiLM hooks."""

    def __init__(
        self,
        d_model,
        nhead,
        dim_feedforward=2048,
        dropout=0.1,
        activation="gelu",
        layer_norm_eps=1e-5,
        batch_first=True,
        norm_first=True,
        modulation_off=False,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm_first = bool(norm_first)
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = _decoder_activation_fn(activation)
        self.memory_condition_context = MemoryConditionContext(d_model, nhead=nhead, dropout=dropout)
        self.cross_residual_mod = ResidualFiLMAdapter(d_model, modulation_off=modulation_off)
        self.modulation_off = bool(modulation_off)

    def reset_modulation_to_zero(self):
        self.cross_residual_mod.reset_modulation_to_zero()

    def _sa_block(self, x, attn_mask, key_padding_mask):
        x = self.self_attn(
            x,
            x,
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]
        return self.dropout1(x)

    def _mha_block(self, x, mem, attn_mask, key_padding_mask):
        x = self.multihead_attn(
            x,
            mem,
            mem,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]
        return self.dropout2(x)

    def _ff_block(self, x):
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout3(x)

    def forward(
        self,
        tgt,
        memory,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
    ):
        x = tgt
        if self.norm_first:
            x = x + self._sa_block(self.norm1(x), tgt_mask, tgt_key_padding_mask)
            cross_query = self.norm2(x)
            memory_cond = self.memory_condition_context(
                cross_query,
                memory,
                memory_mask=memory_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
            cross = self._mha_block(cross_query, memory, memory_mask, memory_key_padding_mask)
            x = x + self.cross_residual_mod(cross, memory_cond)
            ffn = self._ff_block(self.norm3(x))
            x = x + ffn
        else:
            x = self.norm1(x + self._sa_block(x, tgt_mask, tgt_key_padding_mask))
            cross_query = x
            memory_cond = self.memory_condition_context(
                cross_query,
                memory,
                memory_mask=memory_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
            cross = self._mha_block(cross_query, memory, memory_mask, memory_key_padding_mask)
            x = self.norm2(x + self.cross_residual_mod(cross, memory_cond))
            ffn = self._ff_block(x)
            x = self.norm3(x + ffn)
        return x


class ModulatedTransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(int(num_layers))])
        self.num_layers = int(num_layers)
        self.norm = norm

    def reset_modulation_to_zero(self):
        for layer in self.layers:
            layer.reset_modulation_to_zero()

    def forward(
        self,
        tgt,
        memory,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
    ):
        output = tgt
        for layer in self.layers:
            output = layer(
                output,
                memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
        if self.norm is not None:
            output = self.norm(output)
        return output


class TokenwiseMemoryAdapter(nn.Module):
    def __init__(self, d_model, hidden_mult=2):
        super().__init__()
        hidden_dim = max(int(d_model), int(d_model) * int(hidden_mult))
        self.norm = nn.LayerNorm(int(d_model))
        self.fc1 = nn.Linear(int(d_model), hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, int(d_model))
        self.act = nn.GELU()
        self.reset_modulation_to_zero()

    def reset_modulation_to_zero(self):
        nn.init.zeros_(self.fc2.weight)
        if self.fc2.bias is not None:
            nn.init.zeros_(self.fc2.bias)

    def forward(self, memory):
        return self.fc2(self.act(self.fc1(self.norm(memory))))


class ConditionCacheTransformerDecoder(nn.Module):
    """Per-layer tokenwise memory cache; zero-init adapters preserve base decoder semantics."""

    def __init__(self, decoder_layer, num_layers, d_model, norm=None):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(int(num_layers))])
        self.memory_adapters = nn.ModuleList([TokenwiseMemoryAdapter(d_model) for _ in range(int(num_layers))])
        self.num_layers = int(num_layers)
        self.norm = norm

    def reset_modulation_to_zero(self):
        for adapter in self.memory_adapters:
            adapter.reset_modulation_to_zero()

    def forward(
        self,
        tgt,
        memory,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
    ):
        output = tgt
        for layer, memory_adapter in zip(self.layers, self.memory_adapters):
            layer_memory = memory + memory_adapter(memory)
            output = layer(
                output,
                layer_memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
        if self.norm is not None:
            output = self.norm(output)
        return output


class DPTransformerForDiffusion(nn.Module):
    """Local faithful transplant of Diffusion Policy's TransformerForDiffusion."""

    def __init__(
        self,
        input_dim,
        output_dim,
        horizon,
        n_obs_steps=None,
        cond_dim=0,
        n_layer=12,
        n_head=12,
        n_emb=768,
        p_drop_emb=0.1,
        p_drop_attn=0.1,
        causal_attn=False,
        time_as_cond=True,
        obs_as_cond=False,
        n_cond_layers=0,
    ):
        super().__init__()
        if n_obs_steps is None:
            n_obs_steps = horizon

        T = int(horizon)
        T_cond = 1
        if not time_as_cond:
            T += 1
            T_cond -= 1
        obs_as_cond = int(cond_dim) > 0
        if obs_as_cond:
            assert time_as_cond
            T_cond += int(n_obs_steps)

        self._dummy_variable = nn.Parameter(torch.empty(0))
        self.input_emb = nn.Linear(int(input_dim), int(n_emb))
        self.pos_emb = nn.Parameter(torch.zeros(1, T, int(n_emb)))
        self.drop = nn.Dropout(float(p_drop_emb))

        self.time_emb = SinusoidalPosEmb(int(n_emb))
        self.cond_obs_emb = nn.Linear(int(cond_dim), int(n_emb)) if obs_as_cond else None
        self.cond_pos_emb = None
        self.encoder = None
        self.decoder = None
        self.decoder_variant = str(os.environ.get("DEXGRASP_TRANSFORMER_DECODER_VARIANT", "base")).lower()
        self.transformer_modulation_off = _env_flag("DEXGRASP_TRANSFORMER_MODULATION_OFF", "0")
        encoder_only = False
        if T_cond > 0:
            self.cond_pos_emb = nn.Parameter(torch.zeros(1, T_cond, int(n_emb)))
            if int(n_cond_layers) > 0:
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=int(n_emb),
                    nhead=int(n_head),
                    dim_feedforward=4 * int(n_emb),
                    dropout=float(p_drop_attn),
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=int(n_cond_layers))
            else:
                self.encoder = nn.Sequential(
                    nn.Linear(int(n_emb), 4 * int(n_emb)),
                    nn.Mish(),
                    nn.Linear(4 * int(n_emb), int(n_emb)),
                )
            if self.decoder_variant in {
                "modulated",
                "cross_ffn_modulated",
                "modulated_cross_ffn",
                "attn_pool_cross_mod",
                "attnpool_cross_only",
                "attn_pool_cross_only",
            }:
                decoder_layer = ModulatedTransformerDecoderLayer(
                    d_model=int(n_emb),
                    nhead=int(n_head),
                    dim_feedforward=4 * int(n_emb),
                    dropout=float(p_drop_attn),
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                    modulation_off=self.transformer_modulation_off,
                )
                self.decoder = ModulatedTransformerDecoder(decoder_layer=decoder_layer, num_layers=int(n_layer))
            else:
                decoder_layer = nn.TransformerDecoderLayer(
                    d_model=int(n_emb),
                    nhead=int(n_head),
                    dim_feedforward=4 * int(n_emb),
                    dropout=float(p_drop_attn),
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                if self.decoder_variant in {"cond_cache", "memory_skip", "condition_cache"}:
                    self.decoder = ConditionCacheTransformerDecoder(decoder_layer=decoder_layer, num_layers=int(n_layer), d_model=int(n_emb))
                elif self.decoder_variant in {"base", "faithful", "pytorch"}:
                    self.decoder = nn.TransformerDecoder(decoder_layer=decoder_layer, num_layers=int(n_layer))
                else:
                    raise ValueError("unsupported transformer decoder variant={}".format(self.decoder_variant))
        else:
            encoder_only = True
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=int(n_emb),
                nhead=int(n_head),
                dim_feedforward=4 * int(n_emb),
                dropout=float(p_drop_attn),
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=int(n_layer))

        if causal_attn:
            mask = (torch.triu(torch.ones(T, T)) == 1).transpose(0, 1)
            mask = mask.float().masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, float(0.0))
            self.register_buffer("mask", mask)
            if time_as_cond and obs_as_cond:
                t, s = torch.meshgrid(torch.arange(T), torch.arange(T_cond), indexing="ij")
                memory_mask = t >= (s - 1)
                memory_mask = memory_mask.float().masked_fill(memory_mask == 0, float("-inf")).masked_fill(memory_mask == 1, float(0.0))
                self.register_buffer("memory_mask", memory_mask)
            else:
                self.memory_mask = None
        else:
            self.mask = None
            self.memory_mask = None

        self.ln_f = nn.LayerNorm(int(n_emb))
        self.head = nn.Linear(int(n_emb), int(output_dim))

        self.T = T
        self.T_cond = T_cond
        self.horizon = int(horizon)
        self.time_as_cond = bool(time_as_cond)
        self.obs_as_cond = bool(obs_as_cond)
        self.encoder_only = bool(encoder_only)
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)
        self.n_emb = int(n_emb)
        self.p_drop_emb = float(p_drop_emb)
        self.p_drop_attn = float(p_drop_attn)
        self.causal_attn = bool(causal_attn)
        self.n_cond_layers = int(n_cond_layers)

        self.apply(self._init_weights)
        if hasattr(self.decoder, "reset_modulation_to_zero"):
            self.decoder.reset_modulation_to_zero()

    def _init_weights(self, module):
        ignore_types = (
            nn.Dropout,
            SinusoidalPosEmb,
            nn.TransformerEncoderLayer,
            nn.TransformerDecoderLayer,
            nn.TransformerEncoder,
            nn.TransformerDecoder,
            nn.ModuleList,
            nn.Mish,
            nn.GELU,
            nn.Sequential,
            ResidualFiLMAdapter,
            MemoryConditionContext,
            ModulatedTransformerDecoderLayer,
            ModulatedTransformerDecoder,
            TokenwiseMemoryAdapter,
            ConditionCacheTransformerDecoder,
        )
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.MultiheadAttention):
            for name in ["in_proj_weight", "q_proj_weight", "k_proj_weight", "v_proj_weight"]:
                weight = getattr(module, name)
                if weight is not None:
                    torch.nn.init.normal_(weight, mean=0.0, std=0.02)
            for name in ["in_proj_bias", "bias_k", "bias_v"]:
                bias = getattr(module, name)
                if bias is not None:
                    torch.nn.init.zeros_(bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
        elif isinstance(module, DPTransformerForDiffusion):
            torch.nn.init.normal_(module.pos_emb, mean=0.0, std=0.02)
            if module.cond_obs_emb is not None:
                torch.nn.init.normal_(module.cond_pos_emb, mean=0.0, std=0.02)
        elif isinstance(module, ignore_types):
            pass
        else:
            raise RuntimeError("Unaccounted module {}".format(module))

    def get_optim_groups(self, weight_decay=1e-3):
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (torch.nn.Linear, torch.nn.MultiheadAttention)
        blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding)
        for mn, m in self.named_modules():
            for pn, _ in m.named_parameters():
                fpn = "{}.{}".format(mn, pn) if mn else pn
                if pn.endswith("bias") or pn.startswith("bias"):
                    no_decay.add(fpn)
                elif pn == "gate":
                    no_decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, whitelist_weight_modules):
                    decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, blacklist_weight_modules):
                    no_decay.add(fpn)

        no_decay.add("pos_emb")
        no_decay.add("_dummy_variable")
        if self.cond_pos_emb is not None:
            no_decay.add("cond_pos_emb")

        param_dict = {pn: p for pn, p in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0, "parameters {} made it into both decay/no_decay sets".format(str(inter_params))
        assert len(param_dict.keys() - union_params) == 0, "parameters {} were not separated".format(str(param_dict.keys() - union_params))
        return [
            {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": float(weight_decay)},
            {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
        ]

    def configure_optimizers(self, learning_rate=1e-4, weight_decay=1e-3, betas=(0.9, 0.95)):
        return torch.optim.AdamW(self.get_optim_groups(weight_decay=weight_decay), lr=learning_rate, betas=betas)

    def forward(self, sample, timestep, cond=None, **kwargs):
        del kwargs
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        timesteps = timesteps.expand(sample.shape[0])
        time_emb = self.time_emb(timesteps).unsqueeze(1)
        input_emb = self.input_emb(sample)

        if self.encoder_only:
            token_embeddings = torch.cat([time_emb, input_emb], dim=1)
            position_embeddings = self.pos_emb[:, : token_embeddings.shape[1], :]
            x = self.drop(token_embeddings + position_embeddings)
            x = self.encoder(src=x, mask=self.mask)
            x = x[:, 1:, :]
        else:
            cond_embeddings = time_emb
            if self.obs_as_cond:
                cond_obs_emb = self.cond_obs_emb(cond)
                cond_embeddings = torch.cat([cond_embeddings, cond_obs_emb], dim=1)
            position_embeddings = self.cond_pos_emb[:, : cond_embeddings.shape[1], :]
            memory = self.encoder(self.drop(cond_embeddings + position_embeddings))

            token_embeddings = input_emb
            position_embeddings = self.pos_emb[:, : token_embeddings.shape[1], :]
            x = self.drop(token_embeddings + position_embeddings)
            x = self.decoder(tgt=x, memory=memory, tgt_mask=self.mask, memory_mask=self.memory_mask)

        return self.head(self.ln_f(x))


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
        self.cond_mode = str(model_cfg.get("diffusion_cond_mode", os.environ.get("DEXGRASP_DIFFUSION_COND_MODE", "global"))).lower()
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
        obs_normalizer_mode = model_cfg.get("obs_normalizer", os.environ.get("DEXGRASP_OBS_NORMALIZER", "identity"))
        self.obs_normalizer = ObservationNormalizer(sum(self.frame_encoder.obs_dim), mode=obs_normalizer_mode)

        cond_encoder_type = str(model_cfg.get("temporal_cond_encoder", os.environ.get("DEXGRASP_TEMPORAL_COND_ENCODER", "flat"))).lower()
        self.temporal_cond_encoder = cond_encoder_type
        if cond_encoder_type == "frame_tokens":
            self.cond_encoder = nn.Identity()
            self.cond_dim = self.frame_emb_dim
        elif cond_encoder_type == "tcn":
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

        if self.diffusion_arch in {"dp_transformer_faithful", "transformer_dp_faithful"}:
            self.transformer_n_layer = int(model_cfg.get("transformer_n_layer", os.environ.get("DEXGRASP_TRANSFORMER_N_LAYER", 8)))
            self.transformer_n_head = int(model_cfg.get("transformer_n_head", os.environ.get("DEXGRASP_TRANSFORMER_N_HEAD", 4)))
            self.transformer_n_emb = int(model_cfg.get("transformer_n_emb", os.environ.get("DEXGRASP_TRANSFORMER_N_EMB", 768)))
            self.transformer_p_drop_emb = float(model_cfg.get("transformer_p_drop_emb", os.environ.get("DEXGRASP_TRANSFORMER_P_DROP_EMB", 0.0)))
            self.transformer_p_drop_attn = float(model_cfg.get("transformer_p_drop_attn", os.environ.get("DEXGRASP_TRANSFORMER_P_DROP_ATTN", 0.1)))
            self.transformer_causal_attn = bool(model_cfg.get("transformer_causal_attn", _env_flag("DEXGRASP_TRANSFORMER_CAUSAL_ATTN", "1")))
            self.transformer_time_as_cond = bool(model_cfg.get("transformer_time_as_cond", _env_flag("DEXGRASP_TRANSFORMER_TIME_AS_COND", "1")))
            self.transformer_n_cond_layers = int(model_cfg.get("transformer_n_cond_layers", os.environ.get("DEXGRASP_TRANSFORMER_N_COND_LAYERS", 0)))
            self.denoiser = DPTransformerForDiffusion(
                input_dim=self.action_dim,
                output_dim=self.action_dim,
                horizon=self.action_chunk_horizon,
                n_obs_steps=self.n_obs_steps,
                cond_dim=self.frame_emb_dim,
                n_layer=self.transformer_n_layer,
                n_head=self.transformer_n_head,
                n_emb=self.transformer_n_emb,
                p_drop_emb=self.transformer_p_drop_emb,
                p_drop_attn=self.transformer_p_drop_attn,
                causal_attn=self.transformer_causal_attn,
                time_as_cond=self.transformer_time_as_cond,
                obs_as_cond=True,
                n_cond_layers=self.transformer_n_cond_layers,
            )
        elif self.diffusion_arch == "unet1d":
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
        self._last_action_stats = {}

    def configure_denoiser_optimizer(self, learning_rate, weight_decay=1e-3, betas=(0.9, 0.95)):
        if not hasattr(self.denoiser, "get_optim_groups"):
            return None
        groups = self.denoiser.get_optim_groups(weight_decay=weight_decay)
        denoiser_param_ids = {id(p) for group in groups for p in group["params"]}
        extra_params = [
            p
            for p in self.parameters()
            if p.requires_grad and id(p) not in denoiser_param_ids
        ]
        if extra_params:
            groups.append({"params": extra_params, "weight_decay": float(weight_decay)})
        return torch.optim.AdamW(groups, lr=float(learning_rate), betas=tuple(betas))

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

    def encode_condition(self, observations):
        observations = self._ensure_temporal(observations)
        if observations.size(-1) == 2582:
            observations = observations[..., self.frame_encoder.obs_mask.to(observations.device)]
        observations = self.obs_normalizer.normalize(observations)
        frame_emb = self.frame_encoder(observations)
        if self.temporal_cond_encoder == "frame_tokens":
            cond_vec = frame_emb
        elif self.temporal_cond_encoder == "tcn":
            cond_vec = self.cond_encoder(frame_emb)
        else:
            cond_vec = self.cond_encoder(frame_emb.reshape(frame_emb.size(0), -1))
        return frame_emb, cond_vec

    def fit_action_normalizer(self, actions):
        self.action_normalizer.fit(actions)

    def fit_obs_normalizer(self, observations):
        self.obs_normalizer.fit(observations)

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

        _, cond_vec = self.encode_condition(observations)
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
            return
        env_ids = torch.as_tensor(env_ids, device=self._history_buffer.device, dtype=torch.long).reshape(-1)
        if env_ids.numel() > 0:
            self._history_valid[env_ids] = False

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

    @torch.no_grad()
    def sample_action(self, observations, num_inference_steps=None):
        self.eval()
        if observations.dim() == 2:
            history = self._history_from_current_obs(observations.float())
        else:
            history = self._ensure_temporal(observations)
        _, cond_vec = self.encode_condition(history)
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
    def act_inference(self, observations):
        t0 = time.perf_counter()
        action = self.sample_action(observations, num_inference_steps=self.num_inference_steps)
        self._last_action_stats["policy_wall_ms"] = (time.perf_counter() - t0) * 1000.0
        return action
