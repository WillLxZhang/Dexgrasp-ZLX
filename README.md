# DexGrasp Transformer 分支
本分支对应 Transformer diffusion 路线的 best shot，版本名 `4.16T DPTransformerAttnPoolCrossMod H16 DDPM epsilon condmixer2`。

## Method
本分支主要改动为：
- 使用 `DexRepDiffusionChunkPolicy`
- 使用观测历史窗口 `K=8`，预测未来动作 chunk，horizon 为 `H=16`
- diffusion scheduler 使用 DDPM，目标为预测 epsilon prediction
- denoiser 使用 DP Transformer，把 H16 动作序列作为 action tokens，把 K8 历史观测编码为 frame condition tokens
- 使用 2 层 condition mixer，并在 decoder 中使用 `attn_pool_cross_mod`，让 action tokens 通过 attention pooling 读取历史观测，同时保留 cross modulation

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
| epoch=1199-step=87600.ckpt | 36/40 (0.90) | 37/40 (0.925) | 31/40 (0.775) | 32/39 (0.8205128205128205) | 37/40 (0.925) | `0.8691025641025641` |

请从 `https://huggingface.co/WillZhang25/DexGrasp-ZLX` 下载对应权重


## 复现命令行
### train

从本分支根目录进入 `dexgrasp` 后运行：

```bash
cd dexgrasp

export DEXGRASP_EXP_SUFFIX=4.16T_DPTransformerAttnPoolCrossMod_H16_DDPM_epsilon_condmixer2_small5_e1400_dense899_1399
export DEXGRASP_POLICY_ACTOR_CRITIC=DexRepDiffusionChunkPolicy
export DEXGRASP_TEMPORAL_HISTORY=8
export DEXGRASP_ACTION_CHUNK_HORIZON=16
export DEXGRASP_DIFFUSION_ARCH=dp_transformer_faithful
export DEXGRASP_DIFFUSION_COND_MODE=frame_tokens
export DEXGRASP_TEMPORAL_COND_ENCODER=frame_tokens
export DEXGRASP_DIFFUSION_PREDICTION_TYPE=epsilon
export DEXGRASP_DIFFUSION_SCHEDULER=ddpm
export DEXGRASP_DIFFUSION_BETA_SCHEDULE=squaredcos_cap_v2
export DEXGRASP_DIFFUSION_VARIANCE_TYPE=fixed_small
export DEXGRASP_DIFFUSION_NUM_TRAIN_TIMESTEPS=100
export DEXGRASP_DIFFUSION_NUM_INFERENCE_STEPS=50
export DEXGRASP_DIFFUSION_COND_DIM=512
export DEXGRASP_DIFFUSION_HIDDEN_DIM=256
export DEXGRASP_DIFFUSION_NUM_BLOCKS=6
export DEXGRASP_TRANSFORMER_N_LAYER=8
export DEXGRASP_TRANSFORMER_N_HEAD=4
export DEXGRASP_TRANSFORMER_N_EMB=768
export DEXGRASP_TRANSFORMER_P_DROP_EMB=0.0
export DEXGRASP_TRANSFORMER_P_DROP_ATTN=0.1
export DEXGRASP_TRANSFORMER_CAUSAL_ATTN=1
export DEXGRASP_TRANSFORMER_TIME_AS_COND=1
export DEXGRASP_TRANSFORMER_N_COND_LAYERS=2
export DEXGRASP_TRANSFORMER_DECODER_VARIANT=attn_pool_cross_mod
export DEXGRASP_TRANSFORMER_MODULATION_OFF=0
export DEXGRASP_TEMPORAL_COND_HIDDEN_DIM=512
export DEXGRASP_TEMPORAL_COND_NUM_LAYERS=3
export DEXGRASP_TEMPORAL_COND_KERNEL_SIZE=3
export DEXGRASP_TEMPORAL_COND_POOL=last
export DEXGRASP_ACTION_NORMALIZER=limits
export DEXGRASP_OBS_NORMALIZER=gaussian
export DEXGRASP_ACTION_GROUP_WEIGHTS=1.5,1.0,1.0
export DEXGRASP_EARLY_OFFSET_WEIGHT_MODE=exp
export DEXGRASP_EARLY_OFFSET_WEIGHT_COEFF=0.08
export DEXGRASP_OPTIMIZER=adamw
export DEXGRASP_ADAMW_BETAS=0.9,0.95
export DEXGRASP_WEIGHT_DECAY=0.001
export DEXGRASP_LR_SCHEDULER=cosine
export DEXGRASP_LR_WARMUP_STEPS=1000
export DEXGRASP_BC_USE_EMA=1
export DEXGRASP_BC_EMA_DECAY=0.9999
export DEXGRASP_NUM_EPOCHS=1400
export DEXGRASP_BATCH_SIZE=128
export DEXGRASP_NUM_WORKERS=4
export DEXGRASP_SEQ_NUM=1000
export DEXGRASP_VAL_SEQ_NUM=200
export DEXGRASP_CKPT_EVERY_N_EPOCHS=50
export DEXGRASP_CKPT_START_EPOCH=899
export DEXGRASP_SAVE_WEIGHTS_ONLY=1
export DEXGRASP_TRAIN_DATA_DIR=dataset_subsets/small5_preproc/train
export DEXGRASP_TEST_DATA_DIR=dataset_subsets/small5_preproc/valid

python train_bc_lighting_dexrep.py
```

## 评估

先将 checkpoint 放到以下位置：

```text
ActionDiffusion/bc/saved_models/1obj_seq2000_DexRep_pro100_start_uniform_vis_action_dsam_mod_4.16T_DPTransformerAttnPoolCrossMod_H16_DDPM_epsilon_condmixer2_small5_e1400_dense899_1399/epoch=1199-step=87600.ckpt
```

然后运行：

```bash
cd dexgrasp

export DEXGRASP_POLICY_CKPT=../ActionDiffusion/bc/saved_models/1obj_seq2000_DexRep_pro100_start_uniform_vis_action_dsam_mod_4.16T_DPTransformerAttnPoolCrossMod_H16_DDPM_epsilon_condmixer2_small5_e1400_dense899_1399/epoch=1199-step=87600.ckpt
export DEXGRASP_POLICY_ACTOR_CRITIC=DexRepDiffusionChunkPolicy
export DEXGRASP_EVAL_USE_EMA=1
export DEXGRASP_TEMPORAL_HISTORY=8
export DEXGRASP_ACTION_CHUNK_HORIZON=16
export DEXGRASP_ACTION_CHUNK_TEMPORAL_ENSEMBLE=1
export DEXGRASP_ACTION_CHUNK_TE_WEIGHT_MODE=act
export DEXGRASP_ACTION_CHUNK_TE_COEFF=0.01
export DEXGRASP_ACTION_EXEC_HORIZON=4
export DEXGRASP_DIFFUSION_ARCH=dp_transformer_faithful
export DEXGRASP_DIFFUSION_COND_MODE=frame_tokens
export DEXGRASP_TEMPORAL_COND_ENCODER=frame_tokens
export DEXGRASP_DIFFUSION_PREDICTION_TYPE=epsilon
export DEXGRASP_DIFFUSION_SCHEDULER=ddpm
export DEXGRASP_DIFFUSION_BETA_SCHEDULE=squaredcos_cap_v2
export DEXGRASP_DIFFUSION_VARIANCE_TYPE=fixed_small
export DEXGRASP_DIFFUSION_NUM_TRAIN_TIMESTEPS=100
export DEXGRASP_DIFFUSION_NUM_INFERENCE_STEPS=50
export DEXGRASP_DIFFUSION_COND_DIM=512
export DEXGRASP_DIFFUSION_HIDDEN_DIM=256
export DEXGRASP_DIFFUSION_NUM_BLOCKS=6
export DEXGRASP_TRANSFORMER_N_LAYER=8
export DEXGRASP_TRANSFORMER_N_HEAD=4
export DEXGRASP_TRANSFORMER_N_EMB=768
export DEXGRASP_TRANSFORMER_P_DROP_EMB=0.0
export DEXGRASP_TRANSFORMER_P_DROP_ATTN=0.1
export DEXGRASP_TRANSFORMER_CAUSAL_ATTN=1
export DEXGRASP_TRANSFORMER_TIME_AS_COND=1
export DEXGRASP_TRANSFORMER_N_COND_LAYERS=2
export DEXGRASP_TRANSFORMER_DECODER_VARIANT=attn_pool_cross_mod
export DEXGRASP_TRANSFORMER_MODULATION_OFF=0
export DEXGRASP_TEMPORAL_COND_HIDDEN_DIM=512
export DEXGRASP_TEMPORAL_COND_NUM_LAYERS=3
export DEXGRASP_TEMPORAL_COND_KERNEL_SIZE=3
export DEXGRASP_TEMPORAL_COND_POOL=last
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
export DEXGRASP_RESULT_SUFFIX=416Tdense1399_sw1199_s0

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

通用依赖先按 `main` 分支 README 安装；为确保 `ActionDiffusion` 和 `dexgrasp` 从当前分支导入，切到本分支后执行：
```
pip install -e .
```
