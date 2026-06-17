# 4.16T 1199 checkpoint 可视化与失败分析

本产物仅覆盖 1199 checkpoint 的可视化 rollout 与失败分析。

## 输入

- checkpoint：`/root/autodl-tmp/zlx/dexgrasp/DexGraspMotionChallenge2025_4_16T_DPTransformerAttnPoolCrossMod_H16_DDPM_epsilon_condmixer2/ActionDiffusion/bc/saved_models/1obj_seq2000_DexRep_pro100_start_uniform_vis_action_dsam_mod_4.16T_DPTransformerAttnPoolCrossMod_H16_DDPM_epsilon_condmixer2_small5_e3000/epoch=1199-step=87600.ckpt`
- 原始结果 yaml：`/root/autodl-tmp/zlx/dexgrasp/DexGraspMotionChallenge2025_4_16T_DPTransformerAttnPoolCrossMod_H16_DDPM_epsilon_condmixer2/dexgrasp/results/seen_epoch=1199-step=87600_1obj_seq2000_DexRep_pro100_start_uniform_vis_action_dsam_mod_4.16T_DPTransformerAttnPoolCrossMod_H16_DDPM_epsilon_condmixer2_small5_e3000_test_num40_416T_sw1199_s0.yaml`
- 官方 rollout 入口：`dexgrasp/bc_env_infer.py`

## Rollout 参数

| 参数 | 值 |
| --- | --- |
| seed | 0 |
| test_num | 40 |
| eval EMA | 1 |
| action horizon | H16 |
| execution horizon | 4 |
| temporal ensemble | 1 |
| te_weight_mode | act |
| te_coeff | 0.01 |
| infer_steps | 50 |
| train_steps | 100 |
| scheduler / prediction | DDPM / epsilon |
| normalizer | limits |
| model | DPTransformer faithful |
| decoder variant | attn_pool_cross_mod |
| cond mode | frame_tokens |
| temporal history | 8 |
| transformer | n_layer=8, n_head=4, n_emb=768, n_cond_layers=2 |

## 选中的 episode

| 物体 | 成功 seq / 视频 | 失败 seq / 视频 |
| --- | --- | --- |
| bottle | seq10 `/root/autodl-tmp/zlx/dexgrasp/Files/VIS/videos/4_16T_1199/bottle_success_seq10.mp4` | seq18 `/root/autodl-tmp/zlx/dexgrasp/Files/VIS/videos/4_16T_1199/bottle_failure_seq18.mp4` |
| mug | seq2 `/root/autodl-tmp/zlx/dexgrasp/Files/VIS/videos/4_16T_1199/mug_success_seq2.mp4` | seq20 `/root/autodl-tmp/zlx/dexgrasp/Files/VIS/videos/4_16T_1199/mug_failure_seq20.mp4` |
| jar | seq9 `/root/autodl-tmp/zlx/dexgrasp/Files/VIS/videos/4_16T_1199/jar_success_seq9.mp4` | seq38 `/root/autodl-tmp/zlx/dexgrasp/Files/VIS/videos/4_16T_1199/jar_failure_seq38.mp4` |
| camera | seq31 `/root/autodl-tmp/zlx/dexgrasp/Files/VIS/videos/4_16T_1199/camera_success_seq31.mp4` | seq6 `/root/autodl-tmp/zlx/dexgrasp/Files/VIS/videos/4_16T_1199/camera_failure_seq6.mp4` |
| console | seq39 `/root/autodl-tmp/zlx/dexgrasp/Files/VIS/videos/4_16T_1199/console_success_seq39.mp4` | seq6 `/root/autodl-tmp/zlx/dexgrasp/Files/VIS/videos/4_16T_1199/console_failure_seq6.mp4` |

## 失败类型统计

| failure_type | 数量 |
| --- | ---: |
| collision_or_penetration | 1 |
| miss_no_contact | 4 |

## 失败标注

| 物体 | seq_id | failure_type | 简短说明 | 视频 |
| --- | ---: | --- | --- | --- |
| bottle | 18 | miss_no_contact | 视频中手与物体明显偏离；rollout 信号显示最小掌心-物体距离 0.403 m，最大物体高度 0.695。 | `/root/autodl-tmp/zlx/dexgrasp/Files/VIS/videos/4_16T_1199/bottle_failure_seq18.mp4` |
| mug | 20 | collision_or_penetration | 视频中物体在短暂早期成功信号后被明显带偏/弹出；最终状态和 max-frame 标签均为失败。 | `/root/autodl-tmp/zlx/dexgrasp/Files/VIS/videos/4_16T_1199/mug_failure_seq20.mp4` |
| jar | 38 | miss_no_contact | 视频中手悬在物体外侧，未形成有效接触；rollout 信号显示最小掌心-物体距离 0.432 m，未抬升。 | `/root/autodl-tmp/zlx/dexgrasp/Files/VIS/videos/4_16T_1199/jar_failure_seq38.mp4` |
| camera | 6 | miss_no_contact | 视频中手未对准小物体；rollout 信号显示最小掌心-物体距离 0.396 m。 | `/root/autodl-tmp/zlx/dexgrasp/Files/VIS/videos/4_16T_1199/camera_failure_seq6.mp4` |
| console | 6 | miss_no_contact | 视频中手与物体偏离；rollout 信号显示最小掌心-物体距离 0.404 m。 | `/root/autodl-tmp/zlx/dexgrasp/Files/VIS/videos/4_16T_1199/console_failure_seq6.mp4` |

## 重放检查

| 物体 | 原始 success_num | 录制重放 success_num | max_success_step | 选中成功 seq | 选中失败 seq |
| --- | ---: | ---: | ---: | ---: | ---: |
| bottle | 37 | 36 | 63 | 10 | 18 |
| mug | 37 | 36 | 60 | 2 | 20 |
| jar | 31 | 28 | 62 | 9 | 38 |
| camera | 32 | 32 | 66 | 31 | 6 |
| console | 33 | 34 | 63 | 39 | 6 |

## 实现细节

- 临时脚本放在 `Files/VIS/scripts/`：`vis_rollout_416T_1199.py` 和 `make_failure_summary_416T_1199.py`。
- runner 复用官方 `bc_env_infer.py` 的模型与环境创建逻辑，并使用同一个 checkpoint、EMA、diffusion、action chunk 和 temporal ensemble 参数。
- per-seq 成功/失败选择使用 122-step replay 中的 max-success frame，和官方 `test_env.py` 的 object-level 聚合规则一致。
- 视频通过重放选中的 seq/env id 导出，policy 参数保持不变；只额外加入相机录制和 `Files/VIS` 内部的状态日志。
- 官方 object-level success count 来自给定 result yaml。选中视频的录制重放在并行训练负载下出现少量非确定漂移，已在“重放检查”表中列出；这不改变视频所用的 policy、checkpoint 或 rollout 参数。
- failure label 结合导出视频观察与 rollout 信号（`max_object_z`、`min_goal_dist`、`min_palm_object_dist`）给出。
- failure taxonomy 只应用于导出的 5 个失败视频，没有扩展到 seed0/test_num40 的全部失败 seq。

## 检查

- `Files/VIS/videos/4_16T_1199` 下视频数量：`10`
- failure taxonomy CSV：`/root/autodl-tmp/zlx/dexgrasp/Files/VIS/failure_taxonomy_4_16T_1199.csv`
- 本简版日志：`/root/autodl-tmp/zlx/dexgrasp/Files/VIS/vis_summary_4_16T_1199.md`
