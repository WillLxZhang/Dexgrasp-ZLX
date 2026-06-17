# DexGrasp Force 分支
本分支对应 force / tactile 路线的 best shot，版本名 `4.11F2R DPUnet H16 DDPM epsilon wide k5 force tactile residual`。

## Method
本分支主要改动为：
- 基于 `4.6B DPUnet H16 DDPM epsilon wide k5` 搭建
- 从 raw observation 中恢复 5 个 fingertip 的 3D force，整理为每根手指的受力和变化量
- 使用小型 tactile force encoder 输出 32 维 tactile 向量
- 将 tactile 向量投影为 diffusion condition residual，并通过 gate 与 residual cap 限制幅度
- 训练时支持从 4.6B checkpoint warm-start，并只训练 tactile adapter / residual 相关参数

## 代码改动
集中于以下文件：
- `ActionDiffusion/bc/model/policy/diffusion_h4.py`
- `ActionDiffusion/bc/model/policy/lhm_policy.py`
- `ActionDiffusion/bc/dataset/graspm3_dexrep.py`
- `dexgrasp/train_bc_lighting_dexrep.py`
- `dexgrasp/bc_env_infer.py`
- `dexgrasp/utils/test_env.py`

## 结果

| checkpoint | bottle | mug | jar | camera | console | mean success |
| --- |  ---: | ---: | ---: | ---: | ---: | ---: |
| 2799-100800.ckpt | 31/40 (0.775) | 32/40 (0.80) | 28/40 (0.70) | 31/39 (0.7948717948717948) | 34/40 (0.85) | `0.7839743589743591` |
请从 `https://huggingface.co/WillZhang25/DexGrasp-ZLX` 下载对应权重。

## 复现命令行
### train

如需复现原始 force 训练流程，先将 4.6B warm-start checkpoint 放到以下位置：

```text
ActionDiffusion/bc/saved_models/1obj_seq2000_DexRep_pro100_start_uniform_vis_action_dsam_mod_4.6B_repro_top5_late_wide_k5_small5_e3200/epoch=3199-step=115200.ckpt
```

从本分支根目录进入 `dexgrasp` 后运行：

```bash
cd dexgrasp

export DEXGRASP_EXP_SUFFIX=4.11F2R_DPUnet_H16_DDPM_epsilon_wide_k5_force_tactile_residual_small5_e3200
export DEXGRASP_WARMSTART_CKPT=../ActionDiffusion/bc/saved_models/1obj_seq2000_DexRep_pro100_start_uniform_vis_action_dsam_mod_4.6B_repro_top5_late_wide_k5_small5_e3200/epoch=3199-step=115200.ckpt
export DEXGRASP_WARMSTART_USE_EMA=1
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
export DEXGRASP_FORCE_TACTILE=1
export DEXGRASP_FORCE_TACTILE_DIM=32
export DEXGRASP_FORCE_TACTILE_GATE_INIT=-5.0
export DEXGRASP_TACTILE_RESIDUAL_SCALE_INIT=0.0
export DEXGRASP_TACTILE_RESIDUAL_ALPHA=0.01
export DEXGRASP_FORCE_TACTILE_WHOLE_DROPOUT=0.0
export DEXGRASP_FORCE_TACTILE_FINGER_DROPOUT=0.0
export DEXGRASP_FORCE_TACTILE_CHANNEL_DROPOUT=0.0
export DEXGRASP_TACTILE_ONLY_TRAIN=1
export DEXGRASP_FREEZE_BACKBONE=1
export DEXGRASP_OPTIMIZER=adamw
export DEXGRASP_LR_SCHEDULER=cosine
export DEXGRASP_LR_WARMUP_STEPS=500
export DEXGRASP_WEIGHT_DECAY=0.0
export DEXGRASP_BC_USE_EMA=1
export DEXGRASP_BC_EMA_DECAY=0.9999
export DEXGRASP_NUM_EPOCHS=3200
export DEXGRASP_BATCH_SIZE=256
export DEXGRASP_SEQ_NUM=1000
export DEXGRASP_VAL_SEQ_NUM=200
export DEXGRASP_CKPT_EVERY_N_EPOCHS=200
export DEXGRASP_CKPT_START_EPOCH=1199
export DEXGRASP_SAVE_FINAL_CKPT=1
export DEXGRASP_NUM_WORKERS=4
export DEXGRASP_OBJECT_BALANCED_SAMPLER=0
export DEXGRASP_TRAIN_DATA_DIR=dataset_subsets/small5_preproc/train
export DEXGRASP_TEST_DATA_DIR=dataset_subsets/small5_preproc/valid

python train_bc_lighting_dexrep.py
```

## 评估

先将 checkpoint 放到以下位置：

```text
ActionDiffusion/bc/saved_models/1obj_seq2000_DexRep_pro100_start_uniform_vis_action_dsam_mod_4.11F2R_DPUnet_H16_DDPM_epsilon_wide_k5_force_tactile_residual_small5_e3200/2799-100800.ckpt
```

然后运行：

```bash
cd dexgrasp

export DEXGRASP_POLICY_CKPT=../ActionDiffusion/bc/saved_models/1obj_seq2000_DexRep_pro100_start_uniform_vis_action_dsam_mod_4.11F2R_DPUnet_H16_DDPM_epsilon_wide_k5_force_tactile_residual_small5_e3200/2799-100800.ckpt
export DEXGRASP_EXP_SUFFIX=4.11F2R_DPUnet_H16_DDPM_epsilon_wide_k5_force_tactile_residual_small5_e3200
export DEXGRASP_POLICY_ACTOR_CRITIC=DexRepDiffusionChunkPolicy
export DEXGRASP_BC_USE_EMA=0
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
export DEXGRASP_DDIM_CLIP_SAMPLE=1
export DEXGRASP_DDIM_SET_ALPHA_TO_ONE=1
export DEXGRASP_DDIM_STEPS_OFFSET=0
export DEXGRASP_FORCE_TACTILE=1
export DEXGRASP_FORCE_TACTILE_DIM=32
export DEXGRASP_FORCE_TACTILE_GATE_INIT=-5.0
export DEXGRASP_TACTILE_RESIDUAL_SCALE_INIT=0.0
export DEXGRASP_TACTILE_RESIDUAL_ALPHA=0.01
export DEXGRASP_FORCE_TACTILE_WHOLE_DROPOUT=0.0
export DEXGRASP_FORCE_TACTILE_FINGER_DROPOUT=0.0
export DEXGRASP_FORCE_TACTILE_CHANNEL_DROPOUT=0.0
export DEXGRASP_EVAL_DATA_DIR=dataset_subsets/small5_raw/historical_eval_40
export DEXGRASP_INFER_DATA_DIR=dataset_subsets/small5_raw/historical_eval_40
export DEXGRASP_EVAL_OBJECTS=core-bottle-a02a1255256fbe01c9292f26f73f6538,core-mug-35ce7ede92198be2b759f7fb0032e59,core-jar-9669911986797a4584d1421a33bba279,core-camera-550aea46c75351a387cfe978d99ba05d,sem-VideoGameConsole-c6b291c802020785b785a4ac4a0dbd73
export DEXGRASP_INFER_BATCH_SIZE=1
export DEXGRASP_OBJ_TYPE=seen
export DEXGRASP_RESULT_SUFFIX=4.11F2R_2799_s0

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

## 环境

通用依赖先按 `main` 分支 README 安装；为确保 `pytorch_kinematics`、`ActionDiffusion` 和 `dexgrasp` 从当前分支导入，切到本分支后执行：

```bash
pip install -e pytorch_kinematics
pip install -e .
```
