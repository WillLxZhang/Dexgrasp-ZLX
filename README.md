# DexGrasp 抓取挑战 - Lingxi Zhang
## 1. Abstract
本项目基于 GraspM3 完成 DexGraspMotionChallenge2025 灵巧手抓取任务，选取其中 bottle、mug、jar、camera、console 5 个 seen object 进行统一 BC 策略的训练，在测试集上对每个物体进行 rollout，统计 5 个物体成功率均值。从官方 BC baseline 出发，探索了基于**官方 BC**、**U-Net diffusion** 和 **Transformer diffusion** 三条路线，成功率达到 86.91%。演进路线如下：

<p align="center">
  <img src="assets/dexgrasp_evolution_roadmap.svg" alt="DexGrasp method evolution roadmap" width="920">
</p>

## 2. 成功 / 失败视频

|  | bottle | mug | jar | camera | console |
| --- | --- | --- | --- | --- | --- |
| 成功 | [![bottle success seq10](media/videos/4_16T_1199/previews/bottle_success_seq10.gif)](media/videos/4_16T_1199/bottle_success_seq10.mp4)<br>seq10 | [![mug success seq2](media/videos/4_16T_1199/previews/mug_success_seq2.gif)](media/videos/4_16T_1199/mug_success_seq2.mp4)<br>seq2 | [![jar success seq9](media/videos/4_16T_1199/previews/jar_success_seq9.gif)](media/videos/4_16T_1199/jar_success_seq9.mp4)<br>seq9 | [![camera success seq31](media/videos/4_16T_1199/previews/camera_success_seq31.gif)](media/videos/4_16T_1199/camera_success_seq31.mp4)<br>seq31 | [![console success seq39](media/videos/4_16T_1199/previews/console_success_seq39.gif)](media/videos/4_16T_1199/console_success_seq39.mp4)<br>seq39 |
| 失败 | [![bottle failure seq18](media/videos/4_16T_1199/previews/bottle_failure_seq18.gif)](media/videos/4_16T_1199/bottle_failure_seq18.mp4)<br>seq18 | [![mug failure seq20](media/videos/4_16T_1199/previews/mug_failure_seq20.gif)](media/videos/4_16T_1199/mug_failure_seq20.mp4)<br>seq20 | [![jar failure seq38](media/videos/4_16T_1199/previews/jar_failure_seq38.gif)](media/videos/4_16T_1199/jar_failure_seq38.mp4)<br>seq38 | [![camera failure seq6](media/videos/4_16T_1199/previews/camera_failure_seq6.gif)](media/videos/4_16T_1199/camera_failure_seq6.mp4)<br>seq6 | [![console failure seq6](media/videos/4_16T_1199/previews/console_failure_seq6.gif)](media/videos/4_16T_1199/console_failure_seq6.mp4)<br>seq6 |

**失败形式统计**：

| 物体| 失败形式 | 描述 |
| --- | --- | --- |
| bottle  | `miss_no_contact` | 手与物体偏离 |
| mug |  `collision_or_penetration` | 短暂出现 early success signal 后，物体被明显带偏 / 弹出 |
| jar |  `miss_no_contact` | 手悬在物体外侧，无有效抬升 |
| camera |  `miss_no_contact` | 手未对准小物体 |
| console | `miss_no_contact` | 手与物体偏离 |

- 失败主要集中在接触前阶段：多数失败视频中手的到达姿态或相对位置有偏差，导致没有形成有效接触与包覆，物体停留在桌面附近
- 少数情况下短暂触发成功信号，但接触过程不稳定，物体被带偏或弹出，未能保持稳定抓取、抬升。

## 3. 评估
评估原则：5 个物体，每个物体评估 40 种分布，统计五种物体的抓取成功率平均值作为该路线成功率。

**失误：由于轨迹数量较为有限（并且缺乏搭建这种 Learning 项目经验），在项目起始确定 rollout 的规则的时候，为扩大 rollout 规模，共用了 40 条分布，由于成功率较低，故未深入探索其组成。**

**近日整理代码库时，发现其组成为：训练内分布 + 验证集分布 + 预处理过滤掉的分布（neither），其中训练内分布（物体性质、物体与手部状态初始化条件与训练集相同）占据较多的比重：**
```
bottle:  28 train + 9 valid + 3 neither = 40
mug:     28 train + 9 valid + 3 neither = 40
jar:     23 train + 8 valid + 9 neither = 40
camera:  26 train + 7 valid + 6 neither = 39
console: 30 train +10 valid + 0 neither = 40

total: 135 train + 43 valid + 21 neither = 199
```
**故补充了一组不同代际版本的 top 1 权重在未见分布上的成功率测试实验：**

使用 valid 与 neither 部分的分布，组成： bottle `12`、mug `12`、jar `17`、camera `13`、console `10`，共 `64` 条，结果如下：

| line | micro | rate |
|---|---:|---:|
| official baseline | `8/64` | `0.1250` |
| 3.3A temporal K4 | `23/64` | `0.3594` |
| 4.6B U-Net diffusion | `29/64` | `0.4531` |
| 4.11F2R force / tactile residual | `26/64` | `0.4062` |
| 4.16T Transformer diffusion | `38/64` | `0.5938` |
- 所有版本的成功率都较原来降低。不同版本提升趋势仍然存在，但幅度稍减。
- 说明架构改进带来了更强的策略能力，但收益有相当一部分来自对训练内或近训练分布状态的覆盖，但对为对未见初始化情况的泛化能力有待提高。

## 4. 数据集与模态使用

### 4.1. 数据集预处理
预处理后记录：train 原始 `150` 条，成功保存 `135` 条；valid 原始 `49` 条，成功保存 `43` 条。预处理后各物体成功轨迹数并不均衡，这可以解释部分 jar 早期成功率偏低：

| object | train success traj | valid success traj |
|---|---:|---:|
| bottle | 28 | 9 |
| mug | 28 | 9 |
| jar | 23 | 8 |
| camera | 26 | 7 |
| console | 30 | 10 |


### 4.2. 模态使用情况

- 使用 obs_type=dexrep 路线。预处理后，原始 obs ：raw obs = base_state(222) + DexRep(2360) = 2582 维
- `obs_process_numpy(pro_dim=100)` 把 `2582` 维裁剪成 `2460` 维，再拆成 prop [0:100] 、dexrep_sensor [100:1180]、dexrep_pnl [1180:2460] 三段：

| 字段 | 维度 | 含义 | 使用情况 |
| --- | ---: | --- | --- |
| `prop` | 100 | 从 base_state(222) 裁出： hand DOF position `28`、fingertip pose `5*7=35`、palm/hand pose `6`、previous/current action 前 `24` 维、object pose `7` | 使用 |
| `dexrep_sensor` | 1080 | signed_dis 80 + ambient_shape 1000。其中 signed_dis 是 20 个手部点到物体表面的最近距离和法线，ambient_shape 是手附近局部网格占据/邻近信息 | 使用 |
| `dexrep_pnl` | 1280 | 物体点云先编码为每个采样点 64 维 local feature，再取 20 个最近物体点，得 20*64=1280 | 使用 |


对于默认未使用的剩余模态：
| 模态  | 说明 |
| --- | --- |
| force / tactile | base_state(222) 里 fingertip force/torque 5*6=30 维，在 4.11F2R 版本做了探索 |
| RGB / depth | 未使用 |
| point cloud / DP3 | 未尝试 dp3 路线 |
| h2o | 未尝试 h2o 路线 |
| 其它状态（ hand velocity、hand DOF force、fingertip velocity、object linear/angular velocity等） | 未使用 |

## 5. 复现说明
本 repository 提供了 BC / U-Net / Transformer / Force 四条线路的代码，分别在 `bc`、`unet`、`transformer`、`force`四个 branch 上。

每个 branch 内部提供了单独的 README.md，涵盖如下内容：
- 本条路线 Method
- code changes：改动/新增了哪些脚本
- outcome：列举了该线路 top1 的 5 物体成功率和总成功率。（其中 4.6B 和 4.16T 的 top1提供了 HuggingFace URL，可供直接拉取复现：https://huggingface.co/WillZhang25/DexGrasp-ZLX）
- Reproduce（best only）:
  - train command
  - eval command

### 5.1. 环境 Setup

先在 `main` 分支安装通用依赖：

```bash
pip install -r requirements.txt
```
为确保 `ActionDiffusion` 和 `dexgrasp` 从当前分支导入，切到对应实验分支根目录执行 install，：

```bash
pip install -e .
```

IsaacGym 需按官方方式手动下载 SDK，解压到仓库根目录后安装：

```bash
cd isaacgym/python
pip install -e .
```

## 6. Evolution 路线记录
官方 3×Encoder with mlp baseline on small5 objects:

| baseline | 配置 | success |
|---|---|---:|
| small5 local baseline | single-frame DexRep MLP BC | `0.2444 +/- 0.0080` |

### 6.1. 路线 A：基于官方 single-frame BC（3×Encoder + mlp）的改动

基于官方 single-frame BC（3×Encoder + mlp）， 加入历史窗口等内容后，成功率提升至 0.5766。

| 阶段 | 改动 | success |
|---|---|---:|
| baseline | single-frame DexRep MLP BC | `0.2444 +/- 0.0080` |
| 3.2A object-balanced | 改 DataLoader sampler：按 `obj_code_idx` 给 frame 加权，让每个 object 在一个 epoch 内期望采样数相同 | `0.2689 +/- 0.0095` |
| 3.3A temporal K4 | K=4 history，concat embedding，predict current action | `0.5477 +/- 0.0118` |
| 3.4A TCN_K8（Baseline BC 改动路线 best） | K=8 + causal TCN，用一维因果卷积处理历史窗口，dilated conv 扩大时间感受野，取末帧 hidden 预测 current action | `0.5766 +/- 0.0115` |


**chunk / P3TE**，失败尝试：探究未来动作监督是否优于预测 current-action。

| 阶段 | 改动 | success |
|---|---|---:|
| 3.5A H8 chunk E=1/2/4 | simple deterministic chunk，预测 8 步 chunk，改变不同的执行动作数量 | `0.3157 +/- 0.0085``0.3601 +/- 0.0105` 、`0.4046 +/- 0.0125` |
| 3.6D H4 P2 queue | H4 + `[2,2,1,1]` horizon weight，对预测动作的损失进行加权，有适当提升 | `0.4557` |
| 3.6D H4 P2 + P3TE | 加上 chunk temporal ensemble | `0.5212` |
| 3.7A dual-head chunk P3TE | 同一个 temporal encoder 后面接两个头：主头仍预测当前一步动作，辅助头预测未来 H4 动作 chunk。训练时用 chunk loss 辅助主头学习，但正式 rollout 仍看主头 | primary `0.3441 +/- 0.0087`；diagnostic `0.5234 +/- 0.0127` |

分析：current-action 动作头的主要收益来自 temporal history， 尝试多类型改动均无提升——BC + MLP 动作头路线接近瓶颈

### 6.2. 路线 B：U-Net based diffusion

把 BC policy 改成 action diffusion，使用 H16 action chunk、K8 observation history + P3TE

| 阶段 | 改动 | success |
|---|---|---:|
| 4.3A | low-dim DP-Unet TCNcond H16（cosine DDIM / x0 预测动作） | `0.7486` |
| 4.5A | DDPM + epsilon（ DDPM / epsilon 预测噪声，以后均沿用预测噪声） | `0.7586` |
| 4.6A | local tokens only：把条件从全局压缩向量改为保留局部 condition tokens | `0.7440` |
| 4.6B（U-Net 路线 best） | 扩大 U-Net 通道宽度为 256,512,1024，并把 temporal conv kernel 从 3 改为 5 | `0.7835` |
| 4.11F2R | 基于 4.6B 搭建，从数据集恢复 5 个手指的 3D 受力，整理成每根手指的受力大小和变化量，再经过一个小 MLP 变成 32 维 tactile 向量，投影后加到原条件向量上，并用 gate 和限制幅度。但提升效果不显著。| `0.7840` |


### 6.3. 路线 C：Transformer based diffusion

把 denoiser 换成  DP Transformer，逐步优化 condition token/memory mask 设计。

| 阶段 | 改动 | success |
|---|---|---:|
| 4.8T | 用 Transformer 替代 U-Net 做 diffusion denoiser：把 H16 未来动作看成 16 个 action token，把 K8 历史观测编码成 condition tokens，去噪时由 action token 读取历史观测并输出动作 chunk。| `0.7538` |
| 4.9T | 在 4.8T 基础上先用 2 层 condition mixer 处理历史观测 tokens，让 8 帧历史信息先相互融合，再送给 decoder| `0.8141` |
| 4.15T | 在 4.9T 基础上加入 modulated decoder，让观测条件不只是被 cross-attention 读取，还能调节 decoder 每层更新动作 token 的方式，使物体/手状态更直接影响去噪过程。 | `0.8290` |
| 4.16T（Transformer 路线 best） | attention-pool cross-mod：在 4.15T 基础上继续改 condition 读取方式，让 decoder 更集中地从历史观测里挑关键信息，同时保留较克制的 cross modulation；dense899_1399 sweep best 为 `epoch=1199-step=87600`，per-object 为 bottle `36/40`、mug `37/40`、jar `31/40`、camera `32/39`、console `37/40`。| `0.8691` |


## 7. 后续方向
**提升对未见情形的稳定泛化！**
| 方向 | 状态 | 计划 |
| --- | --- | --- |
| force / tactile | 4.11F2R 与 4.6B 基本持平，力觉本身带来的收益未知 | 测试更强但受控的 tactile fusion |
| point cloud | 主线未使用 | 搭建 DP3 / pointcloud 分支并比较 |
| multi-expert RL models | 尚未来得及尝试 | distill multi-expert behavior into a unified Transformer without task id |
