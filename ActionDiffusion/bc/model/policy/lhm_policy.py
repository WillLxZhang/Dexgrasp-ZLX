import os
import torch
import torch.nn as nn
import pytorch_lightning as pl
import torch.nn.functional as F
from ActionDiffusion.bc.model.policy.lqt_policy import ActorCriticDexRep,ActorCriticPNG
from ActionDiffusion.bc.model.policy.diffusion_h4 import DexRepDiffusionChunkPolicy
from ActionDiffusion.utils.parser_util import simple_instantiate
from ActionDiffusion.common.pytorch_util import dict_apply
from torch.distributions import MultivariateNormal
import numpy as np

import copy
import math

# import pathlib
# import hydra


def _env_flag(name, default="0"):
    return str(os.environ.get(name, default)).lower() in {"1", "true", "yes", "on"}


class LitBCModel(pl.LightningModule):
    def __init__(self, args,env_args):
        super().__init__()
        self.args = args

        self.model_cfg = self.args.policy
        self.actions_shape =  self.model_cfg.actions_shape
        self.learn_cfg = self.args.learn
        self.init_noise_std = self.learn_cfg.get("init_noise_std", 0.3)
        self.encoder_cfg = self.args.encoder
        self.cfg_env = env_args
        self.model = eval(self.model_cfg.actor_critic)(None, self.actions_shape, self.init_noise_std,self.model_cfg, self.encoder_cfg, self.cfg_env)
        self.use_ema = _env_flag("DEXGRASP_BC_USE_EMA", "0")
        self.ema_decay = float(os.environ.get("DEXGRASP_BC_EMA_DECAY", "0.9999"))
        self.ema_model = None
        if self.use_ema:
            self.ema_model = copy.deepcopy(self.model)
            self.ema_model.requires_grad_(False)
            self.ema_model.eval()
        self.freeze_backbone_epochs = int(os.environ.get("DEXGRASP_FREEZE_BACKBONE_EPOCHS", "0"))
        self.adapter_only_train = (
            _env_flag("DEXGRASP_TACTILE_ONLY_TRAIN", "0")
            or _env_flag("DEXGRASP_FREEZE_BACKBONE", "0")
        )
        self._freeze_backbone_active = None
        if self.adapter_only_train:
            self._set_backbone_freeze(True)

        a=1

    @torch.no_grad()
    def reset_ema_to_model(self):
        if self.ema_model is None:
            return
        self.ema_model.load_state_dict(self.model.state_dict(), strict=True)
        self.ema_model.requires_grad_(False)
        self.ema_model.eval()

    @torch.no_grad()
    def _update_ema(self):
        if self.ema_model is None:
            return
        decay = self.ema_decay
        ema_params = dict(self.ema_model.named_parameters())
        for name, param in self.model.named_parameters():
            ema_params[name].mul_(decay).add_(param.detach(), alpha=1.0 - decay)
        ema_buffers = dict(self.ema_model.named_buffers())
        for name, buffer in self.model.named_buffers():
            ema_buffers[name].copy_(buffer.detach())

    def on_train_batch_end(self, outputs, batch, batch_idx, *args):
        del outputs, batch, batch_idx, args
        self._update_ema()

    def _is_tactile_parameter(self, name):
        return name.startswith("tactile_") or name.startswith("tactile_encoder.") or name.startswith("tactile_proj.")

    def _set_backbone_freeze(self, freeze):
        freeze = bool(freeze)
        if self._freeze_backbone_active is freeze:
            return
        for name, param in self.model.named_parameters():
            param.requires_grad = True if self._is_tactile_parameter(name) else (not freeze)
        self._freeze_backbone_active = freeze
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(
            "freeze_backbone active={} current_epoch={} trainable_params={} total_params={}".format(
                freeze,
                int(getattr(self, "current_epoch", -1)),
                int(trainable),
                int(total),
            )
        )

    def on_train_epoch_start(self):
        if self.adapter_only_train:
            self._set_backbone_freeze(True)
        elif self.freeze_backbone_epochs > 0:
            self._set_backbone_freeze(int(self.current_epoch) < self.freeze_backbone_epochs)
        elif self._freeze_backbone_active is not False:
            self._set_backbone_freeze(False)

    def forward(self, batch):
        actions_mean = self.model(batch['obs'])
        return actions_mean


    def training_step(self, batch, batch_idx):
        if hasattr(self.model, "compute_loss"):
            loss, loss_dct = self.model.compute_loss(batch)
            for key, value in loss_dct.items():
                self.log_dict({'train_' + key: value}, prog_bar=(key == "loss"), on_epoch=True)
            return loss

        pred_action = self.forward(batch) #(B, 3+6+22)
        loss_dct = self.cal_loss(pred_action,batch['actions'])

        self.log_dict({'train_loss':loss_dct['loss']}, prog_bar=True, on_epoch=True)
        self.log_dict({'wrist_loss':loss_dct['wrist_loss']}, prog_bar=True, on_epoch=True)
        self.log_dict({'ori_loss':loss_dct['ori_loss']}, prog_bar=True, on_epoch=True)
        self.log_dict({'finger_loss':loss_dct['finger_loss']}, prog_bar=True, on_epoch=True)
        self.log_dict({'l1_loss':loss_dct['l1_loss']}, prog_bar=True, on_epoch=True)

        return loss_dct['loss']

    def validation_step(self, batch, batch_idx):
        if hasattr(self.model, "compute_loss"):
            loss, loss_dct = self.model.compute_loss(batch)
            for key, value in loss_dct.items():
                self.log_dict({'val_' + key: value}, prog_bar=(key == "loss"), on_epoch=True)
            return loss

        pred_action = self.forward(batch) #(B, 3+6+22)
        loss_dct = self.cal_loss(pred_action, batch['actions'])

        self.log_dict({'val_loss':loss_dct['loss']}, prog_bar=True, on_epoch=True)
        self.log_dict({'val_wrist_loss':loss_dct['wrist_loss']}, prog_bar=True, on_epoch=True)
        self.log_dict({'val_ori_loss':loss_dct['ori_loss']}, prog_bar=True, on_epoch=True)
        self.log_dict({'val_finger_loss':loss_dct['finger_loss']}, prog_bar=True, on_epoch=True)
        self.log_dict({'val_l1_loss':loss_dct['l1_loss']}, prog_bar=True, on_epoch=True)

    # def validation_epoch_end(self, outputs):
    #     avg_loss = torch.stack([x['val_loss'] for x in outputs]).mean()
    #     avg_acc = torch.stack([x['val_acc'] for x in outputs]).mean()
    #
    #     self.log('avg_val_loss', avg_loss)
    #     self.log('avg_val_acc', avg_acc)


    def cal_loss(self, predict, gt):
        wrist_loss = F.mse_loss(predict[:, :3], gt[:, :3])
        ori_loss = F.mse_loss(predict[:, 3:6], gt[:, 3:6])
        finger_loss = F.mse_loss(predict[:, 6:], gt[:, 6:])
        l1_loss = F.l1_loss(predict, gt)

        loss = 2 * wrist_loss + ori_loss + finger_loss+ l1_loss

        # loss = F.mse_loss(predict, gt)
        # if self.current_epoch in [1, 5,10,20]:
        #     a=1

        loss_dict  ={
            "loss": loss,
            'wrist_loss': wrist_loss,
            'ori_loss': ori_loss,
            'finger_loss':finger_loss,
            'l1_loss': l1_loss,
        }

        return loss_dict

    def configure_optimizers(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        if not params:
            raise RuntimeError("no trainable parameters selected for optimizer")
        print("optimizer_trainable_params={}".format(sum(p.numel() for p in params)))
        optimizer_name = os.environ.get("DEXGRASP_OPTIMIZER", "adam").lower()
        weight_decay = float(os.environ.get("DEXGRASP_WEIGHT_DECAY", "0.0"))
        if optimizer_name == "adamw":
            optimizer = torch.optim.AdamW(params, lr=self.args.lr, weight_decay=weight_decay)
        else:
            optimizer = torch.optim.Adam(params, lr=self.args.lr, weight_decay=weight_decay)

        scheduler_name = os.environ.get("DEXGRASP_LR_SCHEDULER", "").lower()
        if scheduler_name != "cosine":
            return {"optimizer": optimizer}

        warmup_steps = int(os.environ.get("DEXGRASP_LR_WARMUP_STEPS", "0"))
        total_steps_env = os.environ.get("DEXGRASP_LR_TOTAL_STEPS")
        if total_steps_env:
            total_steps = int(total_steps_env)
        else:
            total_steps = int(getattr(self.trainer, "estimated_stepping_batches", 0) or 0)
        total_steps = max(total_steps, warmup_steps + 1, 1)

        def lr_lambda(step):
            step = int(step)
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(max(progress, 0.0), 1.0)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }


class LitDP3Model(pl.LightningModule):
    def __init__(self, args, env_args):
        super().__init__()
        self.args = args
        self.model_cfg = self.args.policy
        self.actions_shape = self.model_cfg.actions_shape
        # self.learn_cfg = self.args.learn
        # self.init_noise_std = self.learn_cfg.get("init_noise_std", 0.3)
        # self.encoder_cfg = self.args.encoder
        # self.cfg_env = env_args
        self.model = simple_instantiate(args.policy) # DP3Lightning
        # self.log_std = nn.Parameter(np.log(0.8) * torch.ones(*self.model.action_shape))

        self.ema_model=None
        if args.training.use_ema:
            try:
                self.ema_model = copy.deepcopy(self.model)
            except:  # minkowski engine could not be copied. recreate it
                self.ema_model = simple_instantiate(args.policy)
        self.log_std = self.model.log_std

    def forward(self, batch):
        pred, target, loss_mask = self.model(batch)

        return pred, target, loss_mask


    def training_step(self, batch, batch_idx):
        pred, target, loss_mask = self.forward(batch) #(B, 3+6+22)
        loss, loss_dict = self.model.compute_loss(pred, target, loss_mask)

        for k,v in loss_dict.items():
            self.log_dict({'train_'+k: v}, prog_bar=True, on_epoch=True)

        return loss

    def validation_step(self, batch, batch_idx):
        pred, target, loss_mask = self.forward(batch) #(B, 3+6+22)
        loss, loss_dict = self.model.compute_loss(pred, target, loss_mask)

        for k,v in loss_dict.items():
            self.log_dict({'val_'+k: v}, prog_bar=True, on_epoch=True)

        return loss

    def configure_optimizers(self):
        params_list = [{'params': self.parameters(), 'lr': self.args.lr}]
        optimizer = torch.optim.Adam(params_list)
        return {"optimizer": optimizer}

    def act(self, observations):
        """
        current_obs_state (B,N,2460)
        """
        local_cond = None
        global_cond = None

        if observations.size()[-1] == 2582:
            observations = observations[..., self.model.obs_encoder.dexrep_encoder.obs_mask]

        T = self.model.horizon #(4)
        Da = self.model.action_dim
        Do = self.model.obs_feature_dim
        To = self.model.n_obs_steps
        dtype = self.model.dtype

        batch = {'obs':observations}

        if self.model.obs_as_dexrep_cond:
            B, N, D = observations.size()
            obs_dim = self.args.policy.dexrep_encoder_cfg.env_cfg.obs_dim.prop
            state =observations[...,:obs_dim]

            this_nobs = dict_apply(batch, lambda x: x[:, :self.model.n_obs_steps, ...].reshape(-1, *x.shape[2:]),
                                   skip_key=['obj_pcd', 'actions']) #(B*n_obs_steps, D)

            nobs_features = self.model.obs_encoder(this_nobs['obs']) #(B*n_obs_steps, ...)
            global_cond = nobs_features.reshape(B, -1)  #(B, n_obs_steps*D)

            cond_data = torch.zeros(size=(B, T, Da), device=self.device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
            a=1

        # run sampling
        nsample = self.model.conditional_sample(
            cond_data,
            cond_mask,
            local_cond=local_cond,
            global_cond=global_cond,
            **self.model.kwargs)

        # unnormalize prediction
        action_pred_mean = nsample[..., :Da]
        start = To - 1
        end = start + self.model.n_action_steps
        actions_mean = action_pred_mean[:,start:end] #(B, 7, 28)
        # actions_mean_flat = actions_mean.reshape(B, -1)  # (B, 28*7)
        actions_mean_flat = actions_mean.reshape(-1, Da)  # (B*T, 28)

        covariance = torch.diag(self.model.log_std.exp() * self.model.log_std.exp())
        # distribution = MultivariateNormal(actions_mean, scale_tril=covariance)
        distribution = MultivariateNormal(actions_mean_flat, scale_tril=covariance)

        actions = distribution.sample() #(B*T,28) or (B,T*28)

        # actions_log_prob = distribution.log_prob
        actions_log_prob = distribution.log_prob(actions).reshape(B,-1).mean(dim=-1) #(B,T)

        actions = actions.reshape(B, -1, Da)

        # nobs_features = nobs_features.reshape(B, -1, 384).mean(dim=1)
        value = self.model.obs_encoder.dexrep_encoder.critic(global_cond) #(B,384*n_obs)

        # sigma = self.model.log_std.repeat(actions_mean.shape[0], 1).detach()
        sigma = self.model.log_std.repeat(actions_mean.shape[0],(end-start), 1).detach()

        # sigma = self.model.log_std.repeat(actions_mean.shape[0], 1).reshape(B,-1,Da).detach()

        return actions.detach(), \
               actions_log_prob.detach(), \
               value.detach(), \
               actions_mean.detach(), \
               sigma, \
               state.detach(),\
               observations[..., state.shape[2]:].detach()

    def evaluate(self, obs_features, state, actions):
        B, _, D = obs_features.size()

        T = self.model.horizon #(4)
        Da = self.model.action_dim
        To = self.model.n_obs_steps

        dtype = self.model.dtype

        local_cond = None
        # global_cond = None

        nobs_features = self.model.obs_encoder.dexrep_encoder.evaluate_(obs_features, state)  # (N,384)


        global_cond = nobs_features.reshape(B, -1)  # (B, n_obs_steps*D)

        cond_data = torch.zeros(size=(B, T, Da), device=self.device, dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

        # run sampling
        nsample = self.model.conditional_sample(
            cond_data,
            cond_mask,
            local_cond=local_cond,
            global_cond=global_cond,
            **self.model.kwargs)
        action_pred_mean = nsample[..., :Da] #(B,8,28)
        # get action
        start = To - 1
        end = start + self.model.n_action_steps

        # action = action_pred[:, start:end]
        actions_mean = action_pred_mean[:,start:end] #(B,7,28)
        actions_mean_flat = actions_mean.reshape(-1, Da)  # (B*T, 28)

        covariance = torch.diag(self.model.log_std.exp() * self.model.log_std.exp())
        distribution = MultivariateNormal(actions_mean_flat, scale_tril=covariance)
        entropy = distribution.entropy()

        # actions = distribution.sample() #(B*T,28) or (B,T*28)
        actions_log_prob = distribution.log_prob(actions.reshape(-1,Da)).reshape(B,-1).mean(dim=-1) #(B,T)
        # actions = actions.reshape(B, -1, Da)

        # nobs_features = nobs_features.reshape(B, -1, 384).mean(dim=1)
        value = self.model.obs_encoder.dexrep_encoder.critic(global_cond) #(B,1)


        sigma = self.model.log_std.repeat(actions_mean.shape[0],(end-start), 1).detach()


        return actions_log_prob, entropy, value, actions_mean, sigma

# def main(cfg):
#     import torch
#     batch_size = 4
#     cfg.policy.batch_size = batch_size
#     model = LitBCModel(cfg.policy)
#
#
#     batch = {'pcd': torch.rand(batch_size,2048,3),
#              'start_state':torch.rand(batch_size,9),
#               'h2o_vec_state':torch.rand(batch_size,19, 3),
#              }
#     out =model.bc_forward(batch)
#     a=1
#
#
# if __name__ == '__main__':
#     main()
