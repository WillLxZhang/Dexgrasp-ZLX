import pathlib
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
THIS_DEXGRASP_DIR = pathlib.Path(__file__).resolve().parent
THIS_PROJECT_ROOT = THIS_DEXGRASP_DIR.parent
for _path in (str(THIS_PROJECT_ROOT), str(THIS_DEXGRASP_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from isaacgym.torch_utils import *
import torch
import random
import numpy as np


import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from ActionDiffusion.bc.model.policy.lhm_policy import LitBCModel
from pytorch_lightning.callbacks import ModelCheckpoint, Callback, LearningRateMonitor
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import WeightedRandomSampler
from ActionDiffusion.bc.dataset.graspm3_dexrep import GraspM3DexRepDataset


def assert_clean_runtime_paths():
    if pathlib.Path.cwd().resolve() != THIS_DEXGRASP_DIR:
        raise RuntimeError("train_bc_lighting_dexrep.py must run from this branch's dexgrasp directory")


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
            print("action_normalizer_summary={}".format(self.bc_model.model.action_normalizer.summary()))
            if hasattr(self.bc_model.model, "obs_normalizer"):
                print("obs_normalizer_summary={}".format(self.bc_model.model.obs_normalizer.summary()))
            if (
                hasattr(self.bc_model.model, "fit_tactile_force_normalizer")
                and 'tactile_force' in self.train_loader.dataset.data
            ):
                self.bc_model.model.fit_tactile_force_normalizer(self.train_loader.dataset.data['tactile_force'])
            if hasattr(self.bc_model.model, "tactile_summary"):
                print("tactile_summary={}".format(self.bc_model.model.tactile_summary()))
        warmstart_ckpt = os.environ.get("DEXGRASP_WARMSTART_CKPT")
        if warmstart_ckpt:
            self._load_warmstart(warmstart_ckpt)
        self.bc_model.reset_ema_to_model()

    def _load_warmstart(self, ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        target_state = self.bc_model.model.state_dict()
        source_prefix = "ema_model." if os.environ.get("DEXGRASP_WARMSTART_USE_EMA", "1") in {"1", "true", "True", "yes", "on"} else "model."
        source_state = {k[len(source_prefix):]: v for k, v in state_dict.items() if k.startswith(source_prefix)}
        if not source_state and source_prefix == "ema_model.":
            source_prefix = "model."
            source_state = {k[len(source_prefix):]: v for k, v in state_dict.items() if k.startswith(source_prefix)}
        if not source_state:
            raise RuntimeError("warm-start checkpoint has no model.* or ema_model.* state: {}".format(ckpt_path))
        matched = {}
        skipped_missing = []
        skipped_shape = []
        for name, value in source_state.items():
            if name not in target_state:
                skipped_missing.append(name)
                continue
            if tuple(target_state[name].shape) != tuple(value.shape):
                skipped_shape.append((name, tuple(value.shape), tuple(target_state[name].shape)))
                continue
            matched[name] = value
        target_state.update(matched)
        self.bc_model.model.load_state_dict(target_state, strict=True)
        print(
            "warmstart_load path={} source_prefix={} matched={} skipped_missing={} skipped_shape={}".format(
                ckpt_path,
                source_prefix,
                len(matched),
                len(skipped_missing),
                len(skipped_shape),
            )
        )
        if skipped_shape:
            print("warmstart_skipped_shape_sample={}".format(skipped_shape[:10]))
        skipped_tactile = [
            name
            for name in target_state
            if name.startswith("tactile_") or name.startswith("tactile_encoder") or name.startswith("tactile_proj")
        ]
        print("warmstart_new_or_tactile_target_keys={}".format(len(skipped_tactile)))

    def train(self, ckpt_path=None):

        if os.environ.get("DEXGRASP_CKPT_START_EPOCH"):
            callback = StartEpochModelCheckpoint(
                dirpath=self.args.exp_dir,
                filename='{epoch}-{step}',
                start_epoch=int(os.environ["DEXGRASP_CKPT_START_EPOCH"]),
                every_n_epochs=int(os.environ.get("DEXGRASP_CKPT_EVERY_N_EPOCHS", "200")),
                save_last=True,
            )
        elif os.environ.get("DEXGRASP_CKPT_EVERY_N_EPOCHS"):
            callback = ModelCheckpoint(dirpath=self.args.exp_dir, filename='{epoch}-{step}',
                                       save_top_k=-1, save_last=True,
                                       every_n_epochs=int(os.environ["DEXGRASP_CKPT_EVERY_N_EPOCHS"]),
                                       save_on_train_epoch_end=True)
        elif os.environ.get("DEXGRASP_SAVE_EPOCH_CKPT") == "1":
            callback = ModelCheckpoint(dirpath=self.args.exp_dir, filename='{epoch}-{step}',
                                       save_top_k=-1, save_last=True, every_n_epochs=1)
        else:
            callback = ModelCheckpoint(dirpath=self.args.exp_dir, filename='{step}',
                                       save_top_k=-1, save_last=True, every_n_train_steps=50000)
        lr_monitor = LearningRateMonitor(logging_interval='step')
        callbacks = [callback, lr_monitor]
        tb_logger = TensorBoardLogger(save_dir=os.path.join(self.args.exp_dir, "tensorboard_logs"), name="tb")
        csv_logger = CSVLogger(save_dir=os.path.join(self.args.exp_dir, "csv_logs"), name="csv")
        trainer = pl.Trainer(accelerator='gpu', devices=-1, precision=32, max_epochs=self.args.num_epochs,
                             callbacks=callbacks, log_every_n_steps=5, check_val_every_n_epoch=5,
                             default_root_dir=os.path.join(self.args.exp_dir, "tensorboard_logs"),
                             logger=[tb_logger, csv_logger])

        trainer.fit(model=self.bc_model, train_dataloaders=self.train_loader, ckpt_path=ckpt_path, val_dataloaders=self.test_loader)
        if os.environ.get("DEXGRASP_SAVE_FINAL_CKPT") == "1":
            trainer.save_checkpoint(os.path.join(self.args.exp_dir, "last.ckpt"))


class StartEpochModelCheckpoint(Callback):
    def __init__(self, dirpath, filename='{epoch}-{step}', start_epoch=1199, every_n_epochs=200, save_last=True):
        super().__init__()
        self.dirpath = str(dirpath)
        self.filename = filename
        self.start_epoch = int(start_epoch)
        self.every_n_epochs = int(every_n_epochs)
        self.save_last = bool(save_last)
        if self.every_n_epochs < 1:
            raise ValueError("every_n_epochs must be >= 1")
        os.makedirs(self.dirpath, exist_ok=True)

    def _should_save_epoch(self, epoch):
        epoch = int(epoch)
        return epoch >= self.start_epoch and (epoch - self.start_epoch) % self.every_n_epochs == 0

    def _format_path(self, trainer):
        epoch = int(trainer.current_epoch)
        step = int(trainer.global_step)
        name = self.filename.format(epoch=epoch, step=step)
        if not name.endswith(".ckpt"):
            name = name + ".ckpt"
        return os.path.join(self.dirpath, name)

    def on_train_epoch_end(self, trainer, pl_module):
        del pl_module
        if self._should_save_epoch(trainer.current_epoch):
            path = self._format_path(trainer)
            trainer.save_checkpoint(path)
            print("checkpoint_saved path={}".format(path))

    def on_train_end(self, trainer, pl_module):
        del pl_module
        if self.save_last:
            path = os.path.join(self.dirpath, "last.ckpt")
            trainer.save_checkpoint(path)
            print("checkpoint_saved path={}".format(path))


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
    if os.environ.get("DEXGRASP_ACTION_GROUP_WEIGHTS"):
        args.policy.action_group_weights = os.environ["DEXGRASP_ACTION_GROUP_WEIGHTS"]
    if os.environ.get("DEXGRASP_EARLY_OFFSET_WEIGHT_MODE"):
        args.policy.early_offset_weight_mode = os.environ["DEXGRASP_EARLY_OFFSET_WEIGHT_MODE"]
    if os.environ.get("DEXGRASP_EARLY_OFFSET_WEIGHT_COEFF"):
        args.policy.early_offset_weight_coeff = float(os.environ["DEXGRASP_EARLY_OFFSET_WEIGHT_COEFF"])
    if os.environ.get("DEXGRASP_FORCE_TACTILE_DIM"):
        args.policy.tactile_force_dim = int(os.environ["DEXGRASP_FORCE_TACTILE_DIM"])
    if os.environ.get("DEXGRASP_TACTILE_RESIDUAL_ALPHA"):
        args.policy.tactile_residual_alpha = float(os.environ["DEXGRASP_TACTILE_RESIDUAL_ALPHA"])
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
    print("train_config bc_use_ema={} bc_ema_decay={}".format(os.environ.get("DEXGRASP_BC_USE_EMA", "0"), os.environ.get("DEXGRASP_BC_EMA_DECAY", "0.9999")))
    print("train_config force_tactile={} alpha={} gate_init={} residual_scale_init={} tactile_dim={} adapter_only={} freeze_backbone={}".format(
        os.environ.get("DEXGRASP_FORCE_TACTILE", "0"),
        os.environ.get("DEXGRASP_TACTILE_RESIDUAL_ALPHA", "0.01"),
        os.environ.get("DEXGRASP_FORCE_TACTILE_GATE_INIT", "-5.0"),
        os.environ.get("DEXGRASP_TACTILE_RESIDUAL_SCALE_INIT", "0.0"),
        os.environ.get("DEXGRASP_FORCE_TACTILE_DIM", "32"),
        os.environ.get("DEXGRASP_TACTILE_ONLY_TRAIN", "0"),
        os.environ.get("DEXGRASP_FREEZE_BACKBONE", "0"),
    ))
    print("train_config tactile_dropout whole={} finger={} channel={}".format(
        os.environ.get("DEXGRASP_FORCE_TACTILE_WHOLE_DROPOUT", "0.0"),
        os.environ.get("DEXGRASP_FORCE_TACTILE_FINGER_DROPOUT", "0.0"),
        os.environ.get("DEXGRASP_FORCE_TACTILE_CHANNEL_DROPOUT", "0.0"),
    ))
    print("train_config warmstart_ckpt={} warmstart_use_ema={}".format(
        os.environ.get("DEXGRASP_WARMSTART_CKPT", ""),
        os.environ.get("DEXGRASP_WARMSTART_USE_EMA", "1"),
    ))
    print("train_config num_epochs={} ckpt_every={} ckpt_start={}".format(
        args.num_epochs,
        os.environ.get("DEXGRASP_CKPT_EVERY_N_EPOCHS", "default"),
        os.environ.get("DEXGRASP_CKPT_START_EPOCH", "default"),
    ))
    print("train_config batch_size={} num_workers={}".format(args.batch_size, os.environ.get("DEXGRASP_NUM_WORKERS", "4")))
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

    trainer = BCTrainer(args,env_args, train_loader, test_loader)
    trainer.train(ckpt_path=os.environ.get("DEXGRASP_RESUME_CKPT"))

if __name__ == "__main__":
    assert_clean_runtime_paths()
    from omegaconf import OmegaConf

    args = OmegaConf.load("{}/lhm_bc.yaml".format('../ActionDiffusion/bc/config'))
    env_args = OmegaConf.load("{}/shadow_hand_grasp_dexrep_ijrr.yaml".format('./cfg'))
    main(args, env_args)


