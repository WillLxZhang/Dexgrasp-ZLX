import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from isaacgym.torch_utils import *
import torch
import pathlib
import random
import numpy as np
import re


import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from ActionDiffusion.bc.model.policy.lhm_policy import LitBCModel
from pytorch_lightning.callbacks import ModelCheckpoint, Callback, LearningRateMonitor
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import WeightedRandomSampler
from ActionDiffusion.bc.dataset.graspm3_dexrep import GraspM3DexRepDataset


THIS_DEXGRASP_DIR = pathlib.Path(__file__).resolve().parent
THIS_PROJECT_ROOT = THIS_DEXGRASP_DIR.parent


def assert_clean_runtime_paths():
    if pathlib.Path.cwd().resolve() != THIS_DEXGRASP_DIR:
        raise RuntimeError("train_bc_lighting_dexrep.py must run from its clean worktree dexgrasp directory")


def _env_flag(name, default="0"):
    return str(os.environ.get(name, default)).lower() in {"1", "true", "yes", "on"}


def _safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _checkpoint_meta(path):
    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise RuntimeError("checkpoint has no state_dict: {}".format(path))
    local_epoch = _safe_int(ckpt.get("epoch", -1), -1)
    offset = _safe_int(ckpt.get("dexgrasp_absolute_epoch_offset", 0), 0)
    absolute_epoch = _safe_int(ckpt.get("dexgrasp_absolute_epoch", offset + local_epoch), offset + local_epoch)
    global_step_offset = _safe_int(ckpt.get("dexgrasp_global_step_offset", 0), 0)
    local_global_step = _safe_int(ckpt.get("global_step", 0), 0)
    absolute_global_step = _safe_int(
        ckpt.get("dexgrasp_absolute_global_step", global_step_offset + local_global_step),
        global_step_offset + local_global_step,
    )
    return ckpt, absolute_epoch, absolute_global_step


def configure_weights_only_continuation(args):
    init_ckpt = os.environ.get("DEXGRASP_INIT_WEIGHTS_CKPT")
    if not init_ckpt:
        return None
    if os.environ.get("DEXGRASP_RESUME_CKPT"):
        raise RuntimeError("DEXGRASP_INIT_WEIGHTS_CKPT is mutually exclusive with DEXGRASP_RESUME_CKPT")

    ckpt, absolute_epoch, absolute_global_step = _checkpoint_meta(init_ckpt)
    next_absolute_epoch = absolute_epoch + 1
    os.environ["DEXGRASP_ABSOLUTE_EPOCH_OFFSET"] = str(next_absolute_epoch)
    os.environ["DEXGRASP_GLOBAL_STEP_OFFSET"] = str(absolute_global_step)
    os.environ["DEXGRASP_LR_STEP_OFFSET"] = str(absolute_global_step)

    target_epochs = os.environ.get("DEXGRASP_TARGET_ABSOLUTE_EPOCHS")
    if target_epochs:
        target_epochs = int(target_epochs)
        remaining_epochs = target_epochs - next_absolute_epoch
        if remaining_epochs <= 0:
            raise RuntimeError(
                "weights-only continuation has no remaining epochs: target={} next_absolute_epoch={}".format(
                    target_epochs, next_absolute_epoch
                )
            )
        args.num_epochs = remaining_epochs
    print(
        "weights_only_continuation_plan path={} checkpoint_epoch={} next_absolute_epoch={} "
        "global_step_offset={} local_num_epochs={} target_absolute_epochs={}".format(
            init_ckpt,
            absolute_epoch,
            next_absolute_epoch,
            absolute_global_step,
            args.num_epochs,
            os.environ.get("DEXGRASP_TARGET_ABSOLUTE_EPOCHS", "unset"),
        )
    )
    return ckpt


class AbsoluteEpochCheckpoint(Callback):
    def __init__(self, dirpath, every_n_epochs, absolute_epoch_offset, global_step_offset, save_weights_only, start_epoch=0):
        super().__init__()
        self.dirpath = pathlib.Path(dirpath)
        self.every_n_epochs = int(every_n_epochs)
        self.absolute_epoch_offset = int(absolute_epoch_offset)
        self.global_step_offset = int(global_step_offset)
        self.save_weights_only = bool(save_weights_only)
        self.start_epoch = int(start_epoch)
        self.dirpath.mkdir(parents=True, exist_ok=True)

    def _absolute_epoch(self, trainer):
        return self.absolute_epoch_offset + int(trainer.current_epoch)

    def _absolute_step(self, trainer):
        return self.global_step_offset + int(trainer.global_step)

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["dexgrasp_absolute_epoch_offset"] = self.absolute_epoch_offset
        checkpoint["dexgrasp_global_step_offset"] = self.global_step_offset
        checkpoint["dexgrasp_absolute_epoch"] = self._absolute_epoch(trainer)
        checkpoint["dexgrasp_absolute_global_step"] = self._absolute_step(trainer)

    def _patch_checkpoint_metadata(self, path, absolute_epoch, absolute_step):
        if not path.exists():
            return
        ckpt = torch.load(str(path), map_location="cpu")
        if not isinstance(ckpt, dict):
            return
        ckpt["dexgrasp_absolute_epoch_offset"] = self.absolute_epoch_offset
        ckpt["dexgrasp_global_step_offset"] = self.global_step_offset
        ckpt["dexgrasp_absolute_epoch"] = int(absolute_epoch)
        ckpt["dexgrasp_absolute_global_step"] = int(absolute_step)
        torch.save(ckpt, str(path))

    def on_train_epoch_end(self, trainer, pl_module):
        if self.every_n_epochs <= 0:
            return
        absolute_epoch = self._absolute_epoch(trainer)
        absolute_step = self._absolute_step(trainer)
        last_path = self.dirpath / "last.ckpt"
        self._patch_checkpoint_metadata(last_path, absolute_epoch, absolute_step)
        if absolute_epoch < self.start_epoch:
            return
        if (absolute_epoch + 1) % self.every_n_epochs != 0:
            return
        path = self.dirpath / "epoch={}-step={}.ckpt".format(absolute_epoch, absolute_step)
        if path.exists():
            print("absolute_epoch_checkpoint_skip_existing path={}".format(path))
            return
        trainer.save_checkpoint(str(path), weights_only=self.save_weights_only)
        self._patch_checkpoint_metadata(path, absolute_epoch, absolute_step)
        print("absolute_epoch_checkpoint_saved path={}".format(path))


class BCTrainer:
    def __init__(self, args, env_args, train_loader=None, test_loader=None):
        self.args = args
        self.env_args = env_args
        self.train_loader = train_loader
        self.test_loader = test_loader

        self.bc_model = LitBCModel(args, env_args.env)
        if hasattr(self.bc_model.model, "fit_action_normalizer") and self.train_loader is not None:
            actions = self.train_loader.dataset.data['vis_unscale_actions']
            self.bc_model.model.fit_action_normalizer(actions)
            if hasattr(self.bc_model.model, "fit_obs_normalizer"):
                self.bc_model.model.fit_obs_normalizer(self.train_loader.dataset.data['obs'])
            self.bc_model.reset_ema_to_model()
            print("action_normalizer_summary={}".format(self.bc_model.model.action_normalizer.summary()))
            if hasattr(self.bc_model.model, "obs_normalizer"):
                print("obs_normalizer_summary={}".format(self.bc_model.model.obs_normalizer.summary()))

    def load_init_weights_checkpoint(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise RuntimeError("checkpoint has no state_dict: {}".format(ckpt_path))
        result = self.bc_model.load_state_dict(ckpt["state_dict"], strict=True)
        print(
            "init_weights_checkpoint_loaded path={} epoch={} global_step={} state_keys={} "
            "missing_keys={} unexpected_keys={}".format(
                ckpt_path,
                ckpt.get("epoch", "unset"),
                ckpt.get("global_step", "unset"),
                len(ckpt["state_dict"]),
                list(result.missing_keys),
                list(result.unexpected_keys),
            )
        )

    def train(self, ckpt_path=None):

        save_weights_only = _env_flag("DEXGRASP_SAVE_WEIGHTS_ONLY", "0")
        ckpt_start_epoch = os.environ.get("DEXGRASP_CKPT_START_EPOCH")
        if ckpt_start_epoch is not None:
            callback = ModelCheckpoint(dirpath=self.args.exp_dir, filename='{epoch}-{step}',
                                       save_top_k=0, save_last=True,
                                       every_n_epochs=1,
                                       save_on_train_epoch_end=True,
                                       save_weights_only=save_weights_only)
        elif os.environ.get("DEXGRASP_CKPT_EVERY_N_EPOCHS"):
            callback = ModelCheckpoint(dirpath=self.args.exp_dir, filename='{epoch}-{step}',
                                       save_top_k=-1, save_last=True,
                                       every_n_epochs=int(os.environ["DEXGRASP_CKPT_EVERY_N_EPOCHS"]),
                                       save_on_train_epoch_end=True,
                                       save_weights_only=save_weights_only)
        elif os.environ.get("DEXGRASP_SAVE_EPOCH_CKPT") == "1":
            callback = ModelCheckpoint(dirpath=self.args.exp_dir, filename='{epoch}-{step}',
                                       save_top_k=-1, save_last=True, every_n_epochs=1,
                                       save_weights_only=save_weights_only)
        else:
            callback = ModelCheckpoint(dirpath=self.args.exp_dir, filename='{step}',
                                       save_top_k=-1, save_last=True, every_n_train_steps=50000,
                                       save_weights_only=save_weights_only)
        lr_monitor = LearningRateMonitor(logging_interval='step')
        callbacks = [callback, lr_monitor]
        if os.environ.get("DEXGRASP_ABSOLUTE_EPOCH_OFFSET") or ckpt_start_epoch is not None:
            callbacks.append(
                AbsoluteEpochCheckpoint(
                    dirpath=self.args.exp_dir,
                    every_n_epochs=int(os.environ.get("DEXGRASP_CKPT_EVERY_N_EPOCHS", "200")),
                    absolute_epoch_offset=int(os.environ.get("DEXGRASP_ABSOLUTE_EPOCH_OFFSET", "0")),
                    global_step_offset=int(os.environ.get("DEXGRASP_GLOBAL_STEP_OFFSET", "0")),
                    save_weights_only=save_weights_only,
                    start_epoch=int(os.environ.get("DEXGRASP_CKPT_START_EPOCH", "0")),
                )
            )
        tb_logger = TensorBoardLogger(save_dir=os.path.join(self.args.exp_dir, "tensorboard_logs"), name="tb")
        csv_logger = CSVLogger(save_dir=os.path.join(self.args.exp_dir, "csv_logs"), name="csv")
        trainer = pl.Trainer(accelerator='gpu', devices=-1, precision=32, max_epochs=self.args.num_epochs,
                             callbacks=callbacks, log_every_n_steps=5, check_val_every_n_epoch=5,
                             default_root_dir=os.path.join(self.args.exp_dir, "tensorboard_logs"),
                             logger=[tb_logger, csv_logger])

        trainer.fit(model=self.bc_model, train_dataloaders=self.train_loader, ckpt_path=ckpt_path, val_dataloaders=self.test_loader)
        if os.environ.get("DEXGRASP_SAVE_FINAL_CKPT") == "1":
            trainer.save_checkpoint(os.path.join(self.args.exp_dir, "last.ckpt"), weights_only=save_weights_only)


def main(args, env_args):
    train_seed = int(os.environ.get("DEXGRASP_TRAIN_SEED", args.get("seed", -1)))
    if train_seed >= 0:
        args.seed = train_seed
        random.seed(train_seed)
        np.random.seed(train_seed)
        torch.manual_seed(train_seed)
        torch.cuda.manual_seed_all(train_seed)
        pl.seed_everything(train_seed, workers=True)

    kstr = 'sim_action' if args.use_sim_action else 'vis_action'

    args.task_name = '1obj_seq2000_DexRep_pro100_start_uniform_{}_dsam_mod'.format(kstr)
    if os.environ.get("DEXGRASP_EXP_SUFFIX"):
        args.task_name = "{}_{}".format(args.task_name, os.environ["DEXGRASP_EXP_SUFFIX"])
    if os.environ.get("DEXGRASP_NUM_EPOCHS"):
        args.num_epochs = int(os.environ["DEXGRASP_NUM_EPOCHS"])
    configure_weights_only_continuation(args)
    if os.environ.get("DEXGRASP_BATCH_SIZE"):
        args.batch_size = int(os.environ["DEXGRASP_BATCH_SIZE"])
    if os.environ.get("DEXGRASP_TRAIN_DATA_DIR"):
        args.train_data_dir = os.environ["DEXGRASP_TRAIN_DATA_DIR"]
    if os.environ.get("DEXGRASP_TEST_DATA_DIR"):
        args.test_data_dir = os.environ["DEXGRASP_TEST_DATA_DIR"]
    if os.environ.get("DEXGRASP_SEQ_NUM"):
        args.seq_num = int(os.environ["DEXGRASP_SEQ_NUM"])
    if os.environ.get("DEXGRASP_VAL_SEQ_NUM"):
        args.val_seq_num = int(os.environ["DEXGRASP_VAL_SEQ_NUM"])
    if os.environ.get("DEXGRASP_TRAIN_OBJ_CODES"):
        args.train_obj_code_list = [
            code.strip()
            for code in os.environ["DEXGRASP_TRAIN_OBJ_CODES"].split(",")
            if code.strip()
        ]
    args.policy.actor_critic = os.environ.get("DEXGRASP_POLICY_ACTOR_CRITIC", "ActorCriticDexRep")
    if os.environ.get("DEXGRASP_TEMPORAL_HISTORY"):
        args.encoder.n_obs_steps = int(os.environ["DEXGRASP_TEMPORAL_HISTORY"])
    if os.environ.get("DEXGRASP_ACTION_CHUNK_HORIZON"):
        args.encoder.action_chunk_horizon = int(os.environ["DEXGRASP_ACTION_CHUNK_HORIZON"])
    if os.environ.get("DEXGRASP_DIFFUSION_PREDICTION_TYPE"):
        args.policy.diffusion_prediction_type = os.environ["DEXGRASP_DIFFUSION_PREDICTION_TYPE"]
    if os.environ.get("DEXGRASP_DIFFUSION_ARCH"):
        args.policy.diffusion_arch = os.environ["DEXGRASP_DIFFUSION_ARCH"]
    if os.environ.get("DEXGRASP_DIFFUSION_NUM_TRAIN_TIMESTEPS"):
        args.policy.diffusion_num_train_timesteps = int(os.environ["DEXGRASP_DIFFUSION_NUM_TRAIN_TIMESTEPS"])
    if os.environ.get("DEXGRASP_DIFFUSION_NUM_INFERENCE_STEPS"):
        args.policy.diffusion_num_inference_steps = int(os.environ["DEXGRASP_DIFFUSION_NUM_INFERENCE_STEPS"])
    if os.environ.get("DEXGRASP_DIFFUSION_COND_DIM"):
        args.policy.diffusion_cond_dim = int(os.environ["DEXGRASP_DIFFUSION_COND_DIM"])
    if os.environ.get("DEXGRASP_DIFFUSION_HIDDEN_DIM"):
        args.policy.diffusion_hidden_dim = int(os.environ["DEXGRASP_DIFFUSION_HIDDEN_DIM"])
    if os.environ.get("DEXGRASP_DIFFUSION_NUM_BLOCKS"):
        args.policy.diffusion_num_blocks = int(os.environ["DEXGRASP_DIFFUSION_NUM_BLOCKS"])
    if os.environ.get("DEXGRASP_DIFFUSION_SCHEDULER"):
        args.policy.diffusion_scheduler = os.environ["DEXGRASP_DIFFUSION_SCHEDULER"]
    if os.environ.get("DEXGRASP_DIFFUSION_BETA_SCHEDULE"):
        args.policy.diffusion_beta_schedule = os.environ["DEXGRASP_DIFFUSION_BETA_SCHEDULE"]
    if os.environ.get("DEXGRASP_DIFFUSION_VARIANCE_TYPE"):
        args.policy.diffusion_variance_type = os.environ["DEXGRASP_DIFFUSION_VARIANCE_TYPE"]
    if os.environ.get("DEXGRASP_DDIM_CLIP_SAMPLE"):
        args.policy.ddim_clip_sample = os.environ["DEXGRASP_DDIM_CLIP_SAMPLE"] in {"1", "true", "True", "yes", "on"}
    if os.environ.get("DEXGRASP_DDIM_SET_ALPHA_TO_ONE"):
        args.policy.ddim_set_alpha_to_one = os.environ["DEXGRASP_DDIM_SET_ALPHA_TO_ONE"] in {"1", "true", "True", "yes", "on"}
    if os.environ.get("DEXGRASP_DDIM_STEPS_OFFSET"):
        args.policy.ddim_steps_offset = int(os.environ["DEXGRASP_DDIM_STEPS_OFFSET"])
    if os.environ.get("DEXGRASP_ACTION_NORMALIZER"):
        args.policy.action_normalizer = os.environ["DEXGRASP_ACTION_NORMALIZER"]
    if os.environ.get("DEXGRASP_OBS_NORMALIZER"):
        args.policy.obs_normalizer = os.environ["DEXGRASP_OBS_NORMALIZER"]
    if os.environ.get("DEXGRASP_TEMPORAL_COND_ENCODER"):
        args.policy.temporal_cond_encoder = os.environ["DEXGRASP_TEMPORAL_COND_ENCODER"]
    if os.environ.get("DEXGRASP_TEMPORAL_COND_HIDDEN_DIM"):
        args.policy.temporal_cond_hidden_dim = int(os.environ["DEXGRASP_TEMPORAL_COND_HIDDEN_DIM"])
    if os.environ.get("DEXGRASP_TEMPORAL_COND_NUM_LAYERS"):
        args.policy.temporal_cond_num_layers = int(os.environ["DEXGRASP_TEMPORAL_COND_NUM_LAYERS"])
    if os.environ.get("DEXGRASP_TEMPORAL_COND_KERNEL_SIZE"):
        args.policy.temporal_cond_kernel_size = int(os.environ["DEXGRASP_TEMPORAL_COND_KERNEL_SIZE"])
    if os.environ.get("DEXGRASP_TEMPORAL_COND_DROPOUT"):
        args.policy.temporal_cond_dropout = float(os.environ["DEXGRASP_TEMPORAL_COND_DROPOUT"])
    if os.environ.get("DEXGRASP_TEMPORAL_COND_POOL"):
        args.policy.temporal_cond_pool = os.environ["DEXGRASP_TEMPORAL_COND_POOL"]
    if os.environ.get("DEXGRASP_UNET_DOWN_DIMS"):
        args.policy.unet_down_dims = os.environ["DEXGRASP_UNET_DOWN_DIMS"]
    if os.environ.get("DEXGRASP_UNET_KERNEL_SIZE"):
        args.policy.unet_kernel_size = int(os.environ["DEXGRASP_UNET_KERNEL_SIZE"])
    if os.environ.get("DEXGRASP_UNET_N_GROUPS"):
        args.policy.unet_n_groups = int(os.environ["DEXGRASP_UNET_N_GROUPS"])
    if os.environ.get("DEXGRASP_UNET_COND_PREDICT_SCALE"):
        args.policy.unet_cond_predict_scale = os.environ["DEXGRASP_UNET_COND_PREDICT_SCALE"] in {"1", "true", "True", "yes", "on"}
    if os.environ.get("DEXGRASP_TRANSFORMER_N_LAYER"):
        args.policy.transformer_n_layer = int(os.environ["DEXGRASP_TRANSFORMER_N_LAYER"])
    if os.environ.get("DEXGRASP_TRANSFORMER_N_HEAD"):
        args.policy.transformer_n_head = int(os.environ["DEXGRASP_TRANSFORMER_N_HEAD"])
    if os.environ.get("DEXGRASP_TRANSFORMER_N_EMB"):
        args.policy.transformer_n_emb = int(os.environ["DEXGRASP_TRANSFORMER_N_EMB"])
    if os.environ.get("DEXGRASP_TRANSFORMER_P_DROP_EMB"):
        args.policy.transformer_p_drop_emb = float(os.environ["DEXGRASP_TRANSFORMER_P_DROP_EMB"])
    if os.environ.get("DEXGRASP_TRANSFORMER_P_DROP_ATTN"):
        args.policy.transformer_p_drop_attn = float(os.environ["DEXGRASP_TRANSFORMER_P_DROP_ATTN"])
    if os.environ.get("DEXGRASP_TRANSFORMER_CAUSAL_ATTN"):
        args.policy.transformer_causal_attn = os.environ["DEXGRASP_TRANSFORMER_CAUSAL_ATTN"] in {"1", "true", "True", "yes", "on"}
    if os.environ.get("DEXGRASP_TRANSFORMER_TIME_AS_COND"):
        args.policy.transformer_time_as_cond = os.environ["DEXGRASP_TRANSFORMER_TIME_AS_COND"] in {"1", "true", "True", "yes", "on"}
    if os.environ.get("DEXGRASP_TRANSFORMER_N_COND_LAYERS"):
        args.policy.transformer_n_cond_layers = int(os.environ["DEXGRASP_TRANSFORMER_N_COND_LAYERS"])
    if os.environ.get("DEXGRASP_TRANSFORMER_DECODER_VARIANT"):
        args.policy.transformer_decoder_variant = os.environ["DEXGRASP_TRANSFORMER_DECODER_VARIANT"]
    if os.environ.get("DEXGRASP_TRANSFORMER_MODULATION_OFF"):
        args.policy.transformer_modulation_off = os.environ["DEXGRASP_TRANSFORMER_MODULATION_OFF"] in {"1", "true", "True", "yes", "on"}
    if os.environ.get("DEXGRASP_ACTION_GROUP_WEIGHTS"):
        args.policy.action_group_weights = os.environ["DEXGRASP_ACTION_GROUP_WEIGHTS"]
    if os.environ.get("DEXGRASP_EARLY_OFFSET_WEIGHT_MODE"):
        args.policy.early_offset_weight_mode = os.environ["DEXGRASP_EARLY_OFFSET_WEIGHT_MODE"]
    if os.environ.get("DEXGRASP_EARLY_OFFSET_WEIGHT_COEFF"):
        args.policy.early_offset_weight_coeff = float(os.environ["DEXGRASP_EARLY_OFFSET_WEIGHT_COEFF"])
    if args.policy.actor_critic == 'ActorCriticPNG':
        env_args.env.obs_dim.pop('dexrep_sensor')
        env_args.env.obs_dim.pop('dexrep_pnl')
    else:
        env_args.env.obs_dim.pop('pnG')

    # args.seq_num=100
    args.add_noise=False
    args.noise_val=0.02

    args.exp_dir = os.path.join(args.exp_dir, args.task_name)
    os.makedirs(args.exp_dir,exist_ok=True)

    print("train_config task_name={}".format(args.task_name))
    print("train_config actor_critic={}".format(args.policy.actor_critic))
    print("train_config temporal_history={}".format(args.encoder.n_obs_steps))
    print("train_config action_chunk_horizon={}".format(getattr(args.encoder, "action_chunk_horizon", "unset")))
    print("train_config train_seed={} sampler_seed={}".format(train_seed, os.environ.get("DEXGRASP_SAMPLER_SEED", "unset")))
    print("train_config diffusion_arch={}".format(getattr(args.policy, "diffusion_arch", "mlp1d")))
    print("train_config temporal_cond_encoder={}".format(getattr(args.policy, "temporal_cond_encoder", "flat")))
    print("train_config diffusion_prediction_type={}".format(getattr(args.policy, "diffusion_prediction_type", "unset")))
    print("train_config diffusion_train_steps={}".format(getattr(args.policy, "diffusion_num_train_timesteps", "unset")))
    print("train_config diffusion_inference_steps={}".format(getattr(args.policy, "diffusion_num_inference_steps", "unset")))
    print("train_config diffusion_scheduler={}".format(getattr(args.policy, "diffusion_scheduler", "local_linear_ddim")))
    print("train_config diffusion_beta_schedule={}".format(getattr(args.policy, "diffusion_beta_schedule", "linear")))
    print("train_config diffusion_variance_type={}".format(getattr(args.policy, "diffusion_variance_type", "fixed_small")))
    print("train_config ddim_clip_sample={}".format(getattr(args.policy, "ddim_clip_sample", False)))
    print("train_config ddim_set_alpha_to_one={}".format(getattr(args.policy, "ddim_set_alpha_to_one", True)))
    print("train_config ddim_steps_offset={}".format(getattr(args.policy, "ddim_steps_offset", 0)))
    print("train_config action_normalizer={}".format(getattr(args.policy, "action_normalizer", "identity")))
    print("train_config obs_normalizer={}".format(getattr(args.policy, "obs_normalizer", "identity")))
    print("train_config action_group_weights={}".format(getattr(args.policy, "action_group_weights", "1.0,1.0,1.0")))
    print("train_config early_offset_weight_mode={} coeff={}".format(getattr(args.policy, "early_offset_weight_mode", "exp"), getattr(args.policy, "early_offset_weight_coeff", 0.08)))
    print("train_config optimizer={} lr_scheduler={} warmup_steps={} weight_decay={}".format(
        os.environ.get("DEXGRASP_OPTIMIZER", "adam"),
        os.environ.get("DEXGRASP_LR_SCHEDULER", "none"),
        os.environ.get("DEXGRASP_LR_WARMUP_STEPS", "0"),
        os.environ.get("DEXGRASP_WEIGHT_DECAY", "0.0"),
    ))
    if getattr(args.policy, "diffusion_arch", "mlp1d") in {"dp_transformer_faithful", "transformer_dp_faithful"}:
        print("train_config transformer_n_layer={} transformer_n_head={} transformer_n_emb={} p_drop_emb={} p_drop_attn={} causal_attn={} time_as_cond={} n_cond_layers={}".format(
            getattr(args.policy, "transformer_n_layer", "unset"),
            getattr(args.policy, "transformer_n_head", "unset"),
            getattr(args.policy, "transformer_n_emb", "unset"),
            getattr(args.policy, "transformer_p_drop_emb", "unset"),
            getattr(args.policy, "transformer_p_drop_attn", "unset"),
            getattr(args.policy, "transformer_causal_attn", "unset"),
            getattr(args.policy, "transformer_time_as_cond", "unset"),
            getattr(args.policy, "transformer_n_cond_layers", "unset"),
        ))
        print("train_config transformer_decoder_variant={} transformer_modulation_off={}".format(
            getattr(args.policy, "transformer_decoder_variant", os.environ.get("DEXGRASP_TRANSFORMER_DECODER_VARIANT", "base")),
            getattr(args.policy, "transformer_modulation_off", os.environ.get("DEXGRASP_TRANSFORMER_MODULATION_OFF", "0")),
        ))
    print("train_config bc_use_ema={} bc_ema_decay={}".format(os.environ.get("DEXGRASP_BC_USE_EMA", "0"), os.environ.get("DEXGRASP_BC_EMA_DECAY", "0.9999")))
    print("train_config num_epochs={} ckpt_every={} ckpt_start_epoch={}".format(
        args.num_epochs,
        os.environ.get("DEXGRASP_CKPT_EVERY_N_EPOCHS", "default"),
        os.environ.get("DEXGRASP_CKPT_START_EPOCH", "unset"),
    ))
    print("train_config batch_size={} num_workers={}".format(args.batch_size, os.environ.get("DEXGRASP_NUM_WORKERS", "4")))
    print("train_config save_weights_only={}".format(os.environ.get("DEXGRASP_SAVE_WEIGHTS_ONLY", "0")))
    print("train_config train_data_dir={}".format(args.train_data_dir))
    print("train_config test_data_dir={}".format(args.test_data_dir))
    print("train_config exp_dir={}".format(args.exp_dir))

    ds_train = GraspM3DexRepDataset(args, ds_name='train')
    ds_test = GraspM3DexRepDataset(args, ds_name='test')

    num_workers = int(os.environ.get("DEXGRASP_NUM_WORKERS", "4"))
    train_sampler = None
    train_shuffle = True
    if os.environ.get("DEXGRASP_OBJECT_BALANCED_SAMPLER", "0") in {"1", "true", "True", "yes", "on"}:
        obj_ids = np.asarray(ds_train.data['obj_code_idx'], dtype=np.int64)
        unique, counts = np.unique(obj_ids, return_counts=True)
        count_map = {int(k): float(v) for k, v in zip(unique, counts)}
        weights = np.asarray([1.0 / count_map[int(obj_id)] for obj_id in obj_ids], dtype=np.float64)
        generator = torch.Generator()
        sampler_seed = int(os.environ.get("DEXGRASP_SAMPLER_SEED", train_seed if train_seed >= 0 else 0))
        generator.manual_seed(sampler_seed)
        train_sampler = WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(weights),
            replacement=True,
            generator=generator,
        )
        train_shuffle = False
        print("object_balanced_sampler enabled unique_objects={} sampler_seed={}".format(len(unique), sampler_seed))
    train_loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=train_shuffle, sampler=train_sampler, drop_last=True, num_workers=num_workers, pin_memory=True) #**args.dataloader
    test_loader = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False, drop_last=True,num_workers=num_workers, pin_memory=True)
    if os.environ.get("DEXGRASP_TARGET_ABSOLUTE_EPOCHS") and not os.environ.get("DEXGRASP_LR_TOTAL_STEPS"):
        os.environ["DEXGRASP_LR_TOTAL_STEPS"] = str(int(os.environ["DEXGRASP_TARGET_ABSOLUTE_EPOCHS"]) * len(train_loader))
        print("train_config lr_total_steps={}".format(os.environ["DEXGRASP_LR_TOTAL_STEPS"]))

    trainer = BCTrainer(args,env_args, train_loader, test_loader)
    if os.environ.get("DEXGRASP_INIT_WEIGHTS_CKPT"):
        trainer.load_init_weights_checkpoint(os.environ["DEXGRASP_INIT_WEIGHTS_CKPT"])
    trainer.train(ckpt_path=os.environ.get("DEXGRASP_RESUME_CKPT"))

if __name__ == "__main__":
    assert_clean_runtime_paths()
    from omegaconf import OmegaConf

    args = OmegaConf.load("{}/lhm_bc.yaml".format('../ActionDiffusion/bc/config'))
    env_args = OmegaConf.load("{}/shadow_hand_grasp_dexrep_ijrr.yaml".format('./cfg'))
    main(args, env_args)


