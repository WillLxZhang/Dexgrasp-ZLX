# DexGrasp U-Net 分支
本分支对应 U-Net diffusion 路线的 best shot，版本名 `4.6B DPUnet H16 DDPM epsilon wide k5`。

## Method
本分支主要改动为：
- 使用 `DexRepDiffusionChunkPolicy`
- 使用观测历史窗口 `K=8`，预测未来动作 chunk，horizon 为 `H=16`
- diffusion scheduler 使用 DDPM，目标为预测 epsilon prediction
- denoiser 使用 1D U-Net，通道宽度为 `256,512,1024`，temporal convolution kernel size = 5

## 代码改动
集中于以下文件：
- `ActionDiffusion/bc/model/policy/diffusion_h4.py`
- `ActionDiffusion/bc/model/policy/lhm_policy.py`
- `ActionDiffusion/bc/dataset/graspm3_dexrep.py`
- `dexgrasp/train_bc_lighting_dexrep.py`
- `dexgrasp/bc_env_infer.py`
- `dexgrasp/utils/test_env.py`

## 结果

下表使用 `dexgrasp/dataset_subsets/small5_raw/historical_eval_40` 复现历史 small5 rollout 协议。该协议包含每个物体的完整 `40/39` 条轨迹，其中包括训练 split 轨迹，因此不作为严格 held-out validation；严格按轨迹不重合的评估应使用 `dexgrasp/dataset_subsets/small5_raw/valid`。

| checkpoint | bottle | mug | jar | camera | console | mean success |
| --- |  ---: | ---: | ---: | ---: | ---: | ---: |
| epoch=3199-step=115200.ckpt | 30/40 (0.75) | 32/40 (0.80) | 30/40 (0.75) | 30/39 (0.7692307692307693) | 34/40 (0.85) | `0.7838461538461539` |
请从 `https://huggingface.co/WillZhang25/DexGrasp-ZLX` 下载对应权重

## 复现命令行
### train

从本分支根目录进入 `dexgrasp` 后运行：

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

## 评估

默认命令对应历史 `40/39` 条轨迹 rollout，用于和既有日志及上方结果表对齐。

先将 checkpoint 放到以下位置：

```text
ActionDiffusion/bc/saved_models/1obj_seq2000_DexRep_pro100_start_uniform_vis_action_dsam_mod_4.6B_repro_top5_late_wide_k5_small5_e3200/epoch=3199-step=115200.ckpt
```

然后运行：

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
export DEXGRASP_DDIM_CLIP_SAMPLE=1
export DEXGRASP_DDIM_SET_ALPHA_TO_ONE=1
export DEXGRASP_DDIM_STEPS_OFFSET=0
export DEXGRASP_EVAL_DATA_DIR=dataset_subsets/small5_raw/historical_eval_40
export DEXGRASP_INFER_DATA_DIR=dataset_subsets/small5_raw/historical_eval_40
export DEXGRASP_EVAL_OBJECTS=core-bottle-a02a1255256fbe01c9292f26f73f6538,core-mug-35ce7ede92198be2b759f7fb0032e59,core-jar-9669911986797a4584d1421a33bba279,core-camera-550aea46c75351a387cfe978d99ba05d,sem-VideoGameConsole-c6b291c802020785b785a4ac4a0dbd73
export DEXGRASP_INFER_BATCH_SIZE=1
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

其中 `DEXGRASP_INFER_BATCH_SIZE=1` 与历史 small5 rollout 保持一致：一次评估一个物体；`--num_objs=40` 保持不变，用于每个物体 rollout 40 条轨迹。

若要做严格 held-out trajectory 评估，将上面两行数据路径改为：

```bash
export DEXGRASP_EVAL_DATA_DIR=dataset_subsets/small5_raw/valid
export DEXGRASP_INFER_DATA_DIR=dataset_subsets/small5_raw/valid
```

`valid` 只包含训练 split 之外的 `10/9` 条轨迹，不和 `train` 轨迹重合；此结果不应直接和历史 `40/39` 协议的表格混用。

## 环境

通用依赖先按 `main` 分支 README 安装；切到本分支后执行 `pip install -e .`，确保 `ActionDiffusion` 和 `dexgrasp` 从当前分支导入。
