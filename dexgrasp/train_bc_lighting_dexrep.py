import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from isaacgym.torch_utils import *
import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from torch.utils.data import DataLoader, WeightedRandomSampler

from ActionDiffusion.bc.dataset.graspm3_dexrep import GraspM3DexRepDataset
from ActionDiffusion.bc.model.policy.lhm_policy import LitBCModel


def _env_flag(name):
    return os.environ.get(name, "").lower() in {"1", "true", "yes", "on"}


def assert_clean_runtime_paths():
    from pathlib import Path

    if Path.cwd().resolve() != Path(__file__).resolve().parent:
        raise RuntimeError("train_bc_lighting_dexrep.py must run from this branch's dexgrasp directory")


def build_object_balanced_sampler(dataset):
    if not dataset.is_flat:
        raise ValueError("object-balanced sampler expects batch_seq_flat=True")

    seq_obj_ids = np.asarray(dataset.data["obj_code_idx"], dtype=np.int64)
    frame_obj_ids = np.repeat(seq_obj_ids, int(dataset.num_frame))
    if len(frame_obj_ids) != len(dataset):
        raise ValueError(
            "frame/object mapping length mismatch: {} vs dataset {}".format(
                len(frame_obj_ids),
                len(dataset),
            )
        )

    obj_ids, obj_counts = np.unique(frame_obj_ids, return_counts=True)
    obj_count_map = {int(obj_id): int(count) for obj_id, count in zip(obj_ids, obj_counts)}
    sample_weights = np.asarray(
        [1.0 / obj_count_map[int(obj_id)] for obj_id in frame_obj_ids],
        dtype=np.float64,
    )

    generator = None
    if os.environ.get("DEXGRASP_SAMPLER_SEED"):
        generator = torch.Generator()
        generator.manual_seed(int(os.environ["DEXGRASP_SAMPLER_SEED"]))

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
        generator=generator,
    )

    summary = []
    for obj_id, count in zip(obj_ids, obj_counts):
        obj_id = int(obj_id)
        obj_name = dataset.obj_code_name_list[obj_id]
        summary.append(
            {
                "obj_code_idx": obj_id,
                "obj_code": obj_name,
                "frame_count": int(count),
                "original_prob": float(count / len(frame_obj_ids)),
                "sample_weight": float(1.0 / count),
                "expected_epoch_samples": float(len(frame_obj_ids) / len(obj_ids)),
            }
        )

    return sampler, summary


class BCTrainer:
    def __init__(self, args, env_args, train_loader=None, test_loader=None):
        self.args = args
        self.env_args = env_args
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.bc_model = LitBCModel(args, env_args.env)

    def train(self, ckpt_path=None):
        if os.environ.get("DEXGRASP_CKPT_EVERY_N_EPOCHS"):
            callback = ModelCheckpoint(
                dirpath=self.args.exp_dir,
                filename="{epoch}-{step}",
                save_top_k=-1,
                save_last=True,
                every_n_epochs=int(os.environ["DEXGRASP_CKPT_EVERY_N_EPOCHS"]),
            )
        elif os.environ.get("DEXGRASP_SAVE_EPOCH_CKPT") == "1":
            callback = ModelCheckpoint(
                dirpath=self.args.exp_dir,
                filename="{epoch}-{step}",
                save_top_k=-1,
                save_last=True,
                every_n_epochs=1,
            )
        else:
            callback = ModelCheckpoint(
                dirpath=self.args.exp_dir,
                filename="{step}",
                save_top_k=-1,
                save_last=True,
                every_n_train_steps=50000,
            )

        lr_monitor = LearningRateMonitor(logging_interval="step")
        trainer = pl.Trainer(
            accelerator="gpu",
            devices=-1,
            precision=32,
            max_epochs=self.args.num_epochs,
            callbacks=[callback, lr_monitor],
            log_every_n_steps=5,
            check_val_every_n_epoch=5,
            default_root_dir=os.path.join(self.args.exp_dir, "tensorboard_logs"),
        )

        trainer.fit(
            model=self.bc_model,
            train_dataloaders=self.train_loader,
            ckpt_path=ckpt_path,
            val_dataloaders=self.test_loader,
        )
        if os.environ.get("DEXGRASP_SAVE_FINAL_CKPT") == "1":
            trainer.save_checkpoint(os.path.join(self.args.exp_dir, "last.ckpt"))


def main(args, env_args):
    train_seed = os.environ.get("DEXGRASP_TRAIN_SEED")
    if train_seed:
        train_seed = int(train_seed)
        pl.seed_everything(train_seed, workers=True)
        print("DEXGRASP_TRAIN_SEED={}".format(train_seed))

    kstr = "sim_action" if args.use_sim_action else "vis_action"
    args.task_name = "1obj_seq2000_DexRep_pro100_start_uniform_{}_dsam_mod".format(kstr)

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

    args.policy.actor_critic = os.environ.get("DEXGRASP_POLICY_ACTOR_CRITIC", args.policy.actor_critic)
    if os.environ.get("DEXGRASP_TEMPORAL_HISTORY"):
        args.encoder.n_obs_steps = int(os.environ["DEXGRASP_TEMPORAL_HISTORY"])
    if os.environ.get("DEXGRASP_TCN_DROPOUT"):
        args.encoder.tcn_dropout = float(os.environ["DEXGRASP_TCN_DROPOUT"])
    if os.environ.get("DEXGRASP_TCN_KERNEL_SIZE"):
        args.encoder.tcn_kernel_size = int(os.environ["DEXGRASP_TCN_KERNEL_SIZE"])
    if os.environ.get("DEXGRASP_TCN_DILATIONS"):
        args.encoder.tcn_dilations = [
            int(value.strip())
            for value in os.environ["DEXGRASP_TCN_DILATIONS"].split(",")
            if value.strip()
        ]

    if args.policy.actor_critic == "ActorCriticPNG":
        env_args.env.obs_dim.pop("dexrep_sensor")
        env_args.env.obs_dim.pop("dexrep_pnl")
    else:
        env_args.env.obs_dim.pop("pnG")

    args.add_noise = False
    args.noise_val = 0.02
    args.exp_dir = os.path.join(args.exp_dir, args.task_name)
    os.makedirs(args.exp_dir, exist_ok=True)

    print("train_config task_name={}".format(args.task_name))
    print("train_config actor_critic={}".format(args.policy.actor_critic))
    print("train_config obs_type={} obs_dim={}".format(args.obs_type, args.obs_dim))
    print("train_config temporal_history={}".format(args.encoder.n_obs_steps))
    print("train_config tcn_dropout={}".format(getattr(args.encoder, "tcn_dropout", "unset")))
    print("train_config tcn_kernel_size={}".format(getattr(args.encoder, "tcn_kernel_size", "unset")))
    print("train_config tcn_dilations={}".format(getattr(args.encoder, "tcn_dilations", "unset")))
    print("train_config object_balanced_sampler={}".format(int(_env_flag("DEXGRASP_OBJECT_BALANCED_SAMPLER"))))
    print("train_config sampler_seed={}".format(os.environ.get("DEXGRASP_SAMPLER_SEED", "unset")))
    print("train_config num_epochs={} ckpt_every={}".format(args.num_epochs, os.environ.get("DEXGRASP_CKPT_EVERY_N_EPOCHS", "default")))
    print("train_config batch_size={} num_workers={}".format(args.batch_size, os.environ.get("DEXGRASP_NUM_WORKERS", "4")))
    print("train_config train_data_dir={}".format(args.train_data_dir))
    print("train_config test_data_dir={}".format(args.test_data_dir))
    print("train_config train_obj_codes={}".format(args.train_obj_code_list))
    print("train_config exp_dir={}".format(args.exp_dir))

    ds_train = GraspM3DexRepDataset(args, ds_name="train")
    ds_test = GraspM3DexRepDataset(args, ds_name="test")

    num_workers = int(os.environ.get("DEXGRASP_NUM_WORKERS", "4"))
    if _env_flag("DEXGRASP_OBJECT_BALANCED_SAMPLER"):
        train_sampler, sampler_summary = build_object_balanced_sampler(ds_train)
        print("object_balanced_sampler enabled")
        print("object_balanced_sampler num_samples={}".format(len(ds_train)))
        for row in sampler_summary:
            print(
                "object_balance obj={obj_code} frame_count={frame_count} "
                "original_prob={original_prob:.6f} sample_weight={sample_weight:.10f} "
                "expected_epoch_samples={expected_epoch_samples:.2f}".format(**row)
            )
        train_loader = DataLoader(
            ds_train,
            batch_size=args.batch_size,
            sampler=train_sampler,
            shuffle=False,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=True,
        )
    else:
        train_loader = DataLoader(
            ds_train,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=True,
        )
    test_loader = DataLoader(
        ds_test,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    trainer = BCTrainer(args, env_args, train_loader, test_loader)
    trainer.train(ckpt_path=os.environ.get("DEXGRASP_RESUME_CKPT"))


if __name__ == "__main__":
    assert_clean_runtime_paths()
    from omegaconf import OmegaConf

    args = OmegaConf.load("{}/lhm_bc.yaml".format("../ActionDiffusion/bc/config"))
    env_args = OmegaConf.load("{}/shadow_hand_grasp_dexrep_ijrr.yaml".format("./cfg"))
    main(args, env_args)
