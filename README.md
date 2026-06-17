# DexGrasp BC 分支
本分支对应 BC 路线的 best shot，版本名 `3.4A temporal DexRep TCN_K8`，历史 repeated rollout mean success 为 `0.5766 +/- 0.0115`。

## Method
本分支主要改动为：
- 使用 `ActorCriticDexRepTemporalTCN`
- 使用 DexRep 历史窗口 `K=8`，预测当前帧 action
- per-frame DexRep encoder 后接 causal TCN residual blocks，TCN kernel size = 3，dilations = `1,2`，dropout = `0.05`
- 训练使用 object-balanced sampler
- BC loss 保持不变：`2 * wrist_mse + ori_mse + finger_mse + l1`

## 代码改动
集中于以下文件：
- `ActionDiffusion/bc/model/policy/lqt_policy.py`
- `ActionDiffusion/bc/model/policy/lhm_policy.py`
- `ActionDiffusion/bc/dataset/graspm3_dexrep.py`
- `dexgrasp/train_bc_lighting_dexrep.py`
- `dexgrasp/bc_env_infer.py`
- `dexgrasp/utils/test_env.py`

## 结果

| checkpoint | bottle | mug | jar | camera | console | mean success |
| --- |  ---: | ---: | ---: | ---: | ---: | ---: |
| epoch=3599-step=262800.ckpt | 0.7250 | 0.5475 | 0.4000 | 0.5256 | 0.6850 | `0.5766 +/- 0.0115` |

请从 `https://huggingface.co/WillZhang25/DexGrasp-ZLX` 下载对应权重。

## 复现命令行
### train

从本分支根目录进入 `dexgrasp` 后运行：

```bash
cd dexgrasp

export DEXGRASP_EXP_SUFFIX=3.4A_temporal_tcn_K8_small5_e8000
export DEXGRASP_POLICY_ACTOR_CRITIC=ActorCriticDexRepTemporalTCN
export DEXGRASP_TEMPORAL_HISTORY=8
export DEXGRASP_TCN_DROPOUT=0.05
export DEXGRASP_TCN_KERNEL_SIZE=3
export DEXGRASP_TCN_DILATIONS=1,2
export DEXGRASP_OBJECT_BALANCED_SAMPLER=1
export DEXGRASP_NUM_EPOCHS=8000
export DEXGRASP_BATCH_SIZE=128
export DEXGRASP_SEQ_NUM=1000
export DEXGRASP_VAL_SEQ_NUM=200
export DEXGRASP_CKPT_EVERY_N_EPOCHS=200
export DEXGRASP_TRAIN_DATA_DIR=dataset_subsets/small5_preproc/train
export DEXGRASP_TEST_DATA_DIR=dataset_subsets/small5_preproc/valid

python train_bc_lighting_dexrep.py
```

## 评估

先将 checkpoint 放到以下位置：

```text
ActionDiffusion/bc/saved_models/1obj_seq2000_DexRep_pro100_start_uniform_vis_action_dsam_mod_3.4A_temporal_tcn_K8_small5_e8000/epoch=3599-step=262800.ckpt
```

然后运行：

```bash
cd dexgrasp

export DEXGRASP_POLICY_CKPT=../ActionDiffusion/bc/saved_models/1obj_seq2000_DexRep_pro100_start_uniform_vis_action_dsam_mod_3.4A_temporal_tcn_K8_small5_e8000/epoch=3599-step=262800.ckpt
export DEXGRASP_POLICY_ACTOR_CRITIC=ActorCriticDexRepTemporalTCN
export DEXGRASP_TEMPORAL_HISTORY=8
export DEXGRASP_TCN_DROPOUT=0.05
export DEXGRASP_TCN_KERNEL_SIZE=3
export DEXGRASP_TCN_DILATIONS=1,2
export DEXGRASP_EVAL_DATA_DIR=dataset_subsets/small5_raw/historical_eval_40
export DEXGRASP_INFER_DATA_DIR=dataset_subsets/small5_raw/historical_eval_40
export DEXGRASP_EVAL_OBJECTS=core-bottle-a02a1255256fbe01c9292f26f73f6538,core-mug-35ce7ede92198be2b759f7fb0032e59,core-jar-9669911986797a4584d1421a33bba279,core-camera-550aea46c75351a387cfe978d99ba05d,sem-VideoGameConsole-c6b291c802020785b785a4ac4a0dbd73
export DEXGRASP_INFER_BATCH_SIZE=1
export DEXGRASP_OBJ_TYPE=seen
export DEXGRASP_RESULT_SUFFIX=3.4A_tcn3599_s0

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

```bash
pip install -e .
```
