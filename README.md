# DexGrasp U-Net Branch

This branch contains the U-Net diffusion line, centered on `4.6B DPUnet H16 DDPM epsilon wide k5`.

## Method

Compared with the official single-frame DexRep BC baseline, this branch uses:

- `DexRepDiffusionChunkPolicy`
- observation history `K=8`
- action chunk horizon `H=16`
- DDPM scheduler with epsilon prediction
- 1D U-Net denoiser with down dims `256,512,1024`
- temporal convolution kernel size `5`
- action normalizer `limits`
- EMA for evaluation

## Code Changes

Core files:

- `ActionDiffusion/bc/model/policy/diffusion_h4.py`
- `ActionDiffusion/bc/model/policy/lhm_policy.py`
- `ActionDiffusion/bc/dataset/graspm3_dexrep.py`
- `dexgrasp/train_bc_lighting_dexrep.py`
- `dexgrasp/bc_env_infer.py`
- `dexgrasp/utils/test_env.py`

## Outcome

4.6B original top1:

- checkpoint: `epoch=2999-step=108000.ckpt`
- mean success: `0.7834615384615385`
- per-object success: bottle `0.875`, mug `0.75`, jar `0.75`, camera `0.6923076923076923`, console `0.85`

4.6B repro-late top1 selected for release:

- checkpoint: `epoch=3199-step=115200.ckpt`
- mean success: `0.7838461538461539`
- checkpoint is not committed to Git; it should be downloaded from HuggingFace into `ActionDiffusion/bc/saved_models/...`.

## Train

Run from this branch root:

```bash
cd dexgrasp

export DEXGRASP_EXP_SUFFIX=4.6B_DPUnet_H16_DDPM_epsilon_wide_k5_small5_e3000
export DEXGRASP_POLICY_ACTOR_CRITIC=DexRepDiffusionChunkPolicy
export DEXGRASP_TEMPORAL_HISTORY=8
export DEXGRASP_ACTION_CHUNK_HORIZON=16
export DEXGRASP_DIFFUSION_ARCH=unet1d
export DEXGRASP_DIFFUSION_COND_MODE=global
export DEXGRASP_TEMPORAL_COND_ENCODER=tcn
export DEXGRASP_DIFFUSION_PREDICTION_TYPE=epsilon
export DEXGRASP_DIFFUSION_SCHEDULER=ddpm
export DEXGRASP_DIFFUSION_BETA_SCHEDULE=squaredcos_cap_v2
export DEXGRASP_DIFFUSION_VARIANCE_TYPE=fixed_small
export DEXGRASP_DIFFUSION_NUM_TRAIN_TIMESTEPS=100
export DEXGRASP_DIFFUSION_NUM_INFERENCE_STEPS=50
export DEXGRASP_DIFFUSION_HIDDEN_DIM=256
export DEXGRASP_DIFFUSION_NUM_BLOCKS=6
export DEXGRASP_UNET_DOWN_DIMS=256,512,1024
export DEXGRASP_UNET_KERNEL_SIZE=5
export DEXGRASP_ACTION_NORMALIZER=limits
export DEXGRASP_OBS_NORMALIZER=gaussian
export DEXGRASP_ACTION_GROUP_WEIGHTS=1.5,1.0,1.0
export DEXGRASP_EARLY_OFFSET_WEIGHT_MODE=exp
export DEXGRASP_EARLY_OFFSET_WEIGHT_COEFF=0.08
export DEXGRASP_OPTIMIZER=adamw
export DEXGRASP_LR_SCHEDULER=cosine
export DEXGRASP_LR_WARMUP_STEPS=500
export DEXGRASP_BC_USE_EMA=1
export DEXGRASP_BC_EMA_DECAY=0.9999
export DEXGRASP_NUM_EPOCHS=3000
export DEXGRASP_BATCH_SIZE=256
export DEXGRASP_SEQ_NUM=1000
export DEXGRASP_VAL_SEQ_NUM=200
export DEXGRASP_CKPT_EVERY_N_EPOCHS=200
export DEXGRASP_TRAIN_DATA_DIR=dataset_subsets/small5_preproc/train
export DEXGRASP_TEST_DATA_DIR=dataset_subsets/small5_preproc/valid

python train_bc_lighting_dexrep.py
```

## Eval

Place the checkpoint under:

```text
ActionDiffusion/bc/saved_models/1obj_seq2000_DexRep_pro100_start_uniform_vis_action_dsam_mod_4.6B_repro_top5_late_wide_k5_small5_e3200/epoch=3199-step=115200.ckpt
```

Then run:

```bash
cd dexgrasp

export DEXGRASP_POLICY_CKPT=../ActionDiffusion/bc/saved_models/1obj_seq2000_DexRep_pro100_start_uniform_vis_action_dsam_mod_4.6B_repro_top5_late_wide_k5_small5_e3200/epoch=3199-step=115200.ckpt
export DEXGRASP_POLICY_ACTOR_CRITIC=DexRepDiffusionChunkPolicy
export DEXGRASP_EVAL_USE_EMA=1
export DEXGRASP_TEMPORAL_HISTORY=8
export DEXGRASP_ACTION_CHUNK_HORIZON=16
export DEXGRASP_ACTION_CHUNK_TEMPORAL_ENSEMBLE=1
export DEXGRASP_ACTION_CHUNK_TE_WEIGHT_MODE=act
export DEXGRASP_ACTION_CHUNK_TE_COEFF=0.01
export DEXGRASP_ACTION_EXEC_HORIZON=4
export DEXGRASP_DIFFUSION_ARCH=unet1d
export DEXGRASP_DIFFUSION_COND_MODE=global
export DEXGRASP_TEMPORAL_COND_ENCODER=tcn
export DEXGRASP_DIFFUSION_PREDICTION_TYPE=epsilon
export DEXGRASP_DIFFUSION_SCHEDULER=ddpm
export DEXGRASP_DIFFUSION_BETA_SCHEDULE=squaredcos_cap_v2
export DEXGRASP_DIFFUSION_VARIANCE_TYPE=fixed_small
export DEXGRASP_DIFFUSION_NUM_TRAIN_TIMESTEPS=100
export DEXGRASP_DIFFUSION_NUM_INFERENCE_STEPS=50
export DEXGRASP_DIFFUSION_HIDDEN_DIM=256
export DEXGRASP_DIFFUSION_NUM_BLOCKS=6
export DEXGRASP_UNET_DOWN_DIMS=256,512,1024
export DEXGRASP_UNET_KERNEL_SIZE=5
export DEXGRASP_ACTION_NORMALIZER=limits
export DEXGRASP_OBS_NORMALIZER=gaussian
export DEXGRASP_ACTION_GROUP_WEIGHTS=1.5,1.0,1.0
export DEXGRASP_EARLY_OFFSET_WEIGHT_MODE=exp
export DEXGRASP_EARLY_OFFSET_WEIGHT_COEFF=0.08
export DEXGRASP_EVAL_DATA_DIR=dataset_subsets/small5_raw/valid
export DEXGRASP_INFER_DATA_DIR=dataset_subsets/small5_raw/valid
export DEXGRASP_EVAL_OBJECTS=core-bottle-a02a1255256fbe01c9292f26f73f6538,core-mug-35ce7ede92198be2b759f7fb0032e59,core-jar-9669911986797a4584d1421a33bba279,core-camera-550aea46c75351a387cfe978d99ba05d,sem-VideoGameConsole-c6b291c802020785b785a4ac4a0dbd73
export DEXGRASP_INFER_BATCH_SIZE=40
export DEXGRASP_OBJ_TYPE=seen
export DEXGRASP_RESULT_SUFFIX=4.6B_repro3199_s0

python bc_env_infer.py \
  --task=ShadowHandGraspDexRepIjrr \
  --algo=ppo1 \
  --seed=0 \
  --rl_device=cuda:0 \
  --sim_device=cuda:0 \
  --num_objs=40 \
  --logdir=logs/dexrep_dexgrasp \
  --headless
```

## Notes

- `ActionDiffusion/bc/saved_models/` is intentionally ignored by Git.
- Full external dependencies such as IsaacGym, PyTorch3D, TorchSDF, and pytorch_kinematics are not vendored in this branch.
- The main branch contains the overall method evolution and visual artifacts.
