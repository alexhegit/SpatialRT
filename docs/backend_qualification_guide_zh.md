<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SpatialRT 新硬件后端适配与验收标准（权重、场景、渲染与 RL 达标规范）

> 🌐 **语言**：[English](backend_qualification_guide.md) | **简体中文** · 📖 [在线文档](https://spatialrt.com/docs/?p=qualification-zh)
>
> **适用范围**：所有面向 SpatialRT 的新硬件后端（NVIDIA CUDA 新架构、AMD ROCm/HIP、华为昇腾 NPU、Apple Metal 及其他异构加速芯片）。  
> **文档目标**：给出完整、可脚本自动判定的端到端验收标准——明确**去哪里拉取公开权重与场景胶囊**、**渲染侧与 RL 侧必须跑哪些标准化指标**、以及**量化做到什么程度即可判定“渲染适配没问题 / RL 适配没问题”**。

---

## 一、分级验收总览：做到什么程度算“适配没问题”？

为区分不同适配阶段，验收标准分为 **4 个清晰等级**，按等级逐级授牌：

| 验收等级 | 目标定位 | 达标判定标准（一句话总结） |
| :--- | :--- | :--- |
| **L1 · 核心算子合格**<br/>*(Core Operator)* | 独立算子可并入主干 | 目录隔离零侵入 + 根仓库 `unittest` 跨平台全通过 + 内存/异步流安全 + 共享边无裂缝 + 独立解析真值通过 + 绑定 `HEAD` 的 Release 3 进程池化吞吐 & 100 轮显存平坦稳定性回执。 |
| **L2 · 渲染适配没问题**<br/>*(Production Renderer)* | 可替代 CUDA 做大规模视觉渲染 | 在 **真实 UE5 场景胶囊（室内 `S=128` + 室外 `S=256`）** 上与 CUDA `main` 逐像素对齐（`PSNR ≥ 45 dB`、深度误差达标、0 黑屏/0 畸变/0 重影）；突破小批限制支持 **`N ≥ 8,192`**（整批与分块一致）、支持非方形分辨率与四元数无死锁相机接口（按需含 Visual DR / Mode-A）。 |
| **L3 · RL 适配没问题**<br/>*(End-to-End RL)* | 可替代 CUDA 做端到端具身 RL / VLA | 通过 **1 项官方预训练权重零样本闭环对齐（误差 `≤ ±2 pp`）+ 1 项在线视觉 RL 训练闭环**；通过 **视觉因果消融（Blind=`0%`、Shuffled 显著下降）**、**独立外部真值迁移（官方 C++ `mujoco.mj_step` 或原生 `UE 5.8.2`）**与 **RL 数值确定性红线（`old_logprob` 漂移 `< 0.01`）**。 |
| **L4 · 集群与旗舰级认证**<br/>*(Cluster & VLA Scale)* | 可替代 CUDA 集群跑 1B+ VLA / 多卡人形 | 8–16 卡弱扩展效率 **`≥ 90%`**，`1.1B+` VLA 在线训练中渲染+I/O 占比 **`≤ 5%`**，在 `SyncBatchNorm + FP32` 等严格数值协议下长时程稳定无坍塌。 |

---

## 二、公开权重与场景资产拉取清单

全部官方场景胶囊与参考策略权重均已公开发布在 Hugging Face（提供 `xkqin/*` 主仓库与 `IPEC-COMMUNITY/*` 双镜像），第三方上游模型与物理基准均来自官方公开仓库。

### 2.1 官方场景胶囊与基准数据（Hugging Face Dataset）

- **主仓库**：`https://huggingface.co/datasets/xkqin/SpatialWorld`（83 个文件）
- **社区镜像**：`https://huggingface.co/datasets/IPEC-COMMUNITY/SpatialWorld`

| 资产包 | 仓库内精确路径 | 内容与规格 | 对应验收环节 |
| :--- | :--- | :--- | :--- |
| **必拉① · 室内真实 UE5 胶囊 + 机器人网格** | `capsules/robolab_and_wam/ue5_mansion_robolab_workcell_capsule.npz`<br/>`capsules/embodiments/{panda,go2,g1,uav}.{bin,json}` | 真实 UE5 室内工作台 360° 光场胶囊（`S=128`）+ 4 类具身动态网格 | **L2 必测**：室内真实场景逐像素 PSNR/Depth 对齐 CUDA、12 连杆动态网格光栅与吞吐基准 |
| **必拉② · 室外 3D 城市峡谷（5 峡谷 + 动态障碍）** | `capsules/aerial_3d_canyons/Canyon_{S1_Financial,S2_DowntownS,S3_DowntownNE,U1_Commercial,U2_BoulevardSW}.npz`<br/>`capsules/aerial_3d_canyons/aerial_dyn_obstacles_mesh.npz`<br/>`capsules/aerial_3d_canyons/canyon_vln_episodes.tar.gz` | 5 条真实 UE5 `BigCity` 摩天楼峡谷（3 训练 + 2 条 `>4 km` 未见）+ 168 面动态障碍/巡逻机网格 | **L2/L3 必测**：室外 6-DoF 渲染精度 + 单卡轻量端到端视觉避障 PPO 闭环 |
| **必拉③ · `OpenFlyV2` `S=256` 全套 63 条走廊** | `capsules/aerial_openflyv2_bigcity100_v2/openflyv2_bigcity_63corridors_v2.tar.part_{aa,ab}`<br/>`capsules/aerial_openflyv2_bigcity100_v2/manifest_bigcity100.json`<br/>`capsules/aerial_openflyv2_bigcity100_v2/SHA256SUMS` | 63 条 `S=256×256` 大城市全景走廊胶囊（覆盖官方 100 任务，`Train-West-60 / Unseen-East-25` 地理隔离） | **L2/L3/L4 必测**：`S=256` 高分渲染、走廊外防黑屏/防畸变、`1.10B` VLA 零样本对齐与在线 `Flow-GRPO / EG-FPO` |
| **选拉④ · 室内全量 72 栋 `Matterport3D R2R-CE`** | `capsules/indoor_mp3d_r2rce_72/mp3d_r2rce_72_capsules.tar`<br/>`capsules/indoor_mp3d_r2rce_72/esdf_72.tar.gz`<br/>`capsules/indoor_mp3d_r2rce_72/r2rce_full_splits.pt`<br/>`capsules/indoor_mp3d_r2rce_72/manifest_72.json` | 72 栋多层建筑（`10,287` 个 `S=128` 探针 + `3 cm` 精确 ESDF + 官方切分） | **L3/L4 压测**：61 栋同驻显存高并发渲染 + `VLN-CE` 零样本对齐 / 从零 DAgger 训练 |
| **选拉⑤ · 超高清 Mode-A/S=1024 与原生 UE5 真值包** | `capsules/aerial_3d_canyons/uhd_bigcity_1080p_gbuffer.npz`<br/>`capsules/aerial_3d_canyons/uhd_canyon_s3_s1024_capsule.npz`<br/>`ue5_hero8_linux/SpatialWorld_UE5_Hero8_Linux.tar.part_{aa,ab,ac}` | `1080p` G-Buffer、`S=1024` 超高清光场、Linux 原生 UE 5.8.2 Hero8 验证包 | Mode-A 验收、`S > 128` 超高清验证与跨引擎真值核验 |

```bash
# 快速拉取 L2/L3 最小必测场景集（需 pip install huggingface_hub）
hf download xkqin/SpatialWorld --repo-type dataset --local-dir ./spatialworld_data \
  --include "capsules/robolab_and_wam/ue5_mansion_robolab_workcell_capsule.npz" \
  --include "capsules/embodiments/*" \
  --include "capsules/aerial_3d_canyons/*"

# 拉取 OpenFlyV2 S=256 63 条走廊并做 SHA-256 完整性校验
hf download xkqin/SpatialWorld --repo-type dataset --local-dir ./spatialworld_data \
  --include "capsules/aerial_openflyv2_bigcity100_v2/*"
cd spatialworld_data/capsules/aerial_openflyv2_bigcity100_v2
sha256sum -c SHA256SUMS
cat openflyv2_bigcity_63corridors_v2.tar.part_* | tar -xf -
```

### 2.2 预训练策略权重与第三方上游底座

| 权重类型 | 拉取地址（精确 Repo / Commit） | 具体文件 / 资产 | 验收用途 |
| :--- | :--- | :--- | :--- |
| **① `1.10B` 空中 VLA 官方底座** *(必拉)* | `https://huggingface.co/IPEC-COMMUNITY/AeroBrain` | 完整仓库（`model.safetensors`, `config.json`, `tokenizer.json`，1.10B） | `OpenFlyV2` 官方 100 任务**零样本渲染一致性验真** + 在线后训练底座 |
| **② SpatialRT 官方参考策略权重** *(必拉)* | `https://huggingface.co/xkqin/SpatialRT`<br/>*(镜像：`IPEC-COMMUNITY/SpatialRT`)* | • `aerial_vla_openflyv2/aerobrain_1b_{flow_grpo,eg_fpo}_v2.pt`<br/>• `aerial_3d_canyons/{navrl_safety_critic_3d,xnavdp_3d_diffusion_rl,aerial_gym_ppo}_best.pt`<br/>• `indoor_r2rce_72buildings/r2rce_full72_cma_pm_best.pt`<br/>• `manipulation_and_locomotion/{panda_9dof_frictional_grasp,go2_quadruped_visual_door_barricade,g1_humanoid_29dof_30stairs}_ppo.pt` | **跨后端零样本闭环验真**：直接加载 CUDA 训好权重在新渲染器上闭环评测，暴露隐蔽坐标/FOV/深度/色域偏差 |
| **③ 纯开源机械臂物理与视觉 RL 基准** *(推荐)* | `https://github.com/google-deepmind/mujoco_playground` (`f9419645`)<br/>`https://github.com/google-deepmind/mujoco_menagerie` (`c78175e2`) | `franka_emika_panda` 官方 MJCF + `pick.py` / `open_cabinet.py` / `pick_cartesian.py` | **零 UE 依赖**验证纯像素 `64×64` RGB 视觉抓取 PPO + 官方 C++ `mujoco.mj_step` Float64 零样本迁移 |
| **④ 室内 R2R-CE 从零训练初始化** *(可选)* | `torchvision.models.resnet50(weights="IMAGENET1K_V2")`<br/>Stanford `GloVe-6B` (`glove.6B.50d.txt`) | ResNet-50 V2 + 50 维词向量 | 全量 72 栋 `VLN-CE` 从零 DAgger+PM 训练 |
| **⑤ 工业级生态扩展基准** *(L4 可选)* | `https://github.com/NVlabs/GR00T-VisualSim2Real`（VIRAL G1 人形）<br/>`https://github.com/NVlabs/RoboLab`（Franka 双相机） | G1 全身视觉操控 Teacher/Student；RoboLab `BananaInBowlTask` USD | 8–48 卡多机 `SyncBatchNorm + FP32` 稳定性及 `1280×720` 双相机去重影验收（需平台具备对应物理引擎） |

---

## 三、渲染侧验收要求：完整测试协议与量化达标线

新后端必须按以下 **4 组标准化指标**输出绑定精确 `git rev-parse HEAD` 的 JSON 回执、环境信息（SKU、架构代号、驱动/编译器/PyTorch 版本、Release 编译参数 `-O3 -DNDEBUG`、关闭插桩标志）及预览图像。

### 3.1 吞吐基准协议（3 独立进程池化 + 同构负载对比）

所有吞吐测试必须使用 **Release 非插桩生产构建**、**单流设备常驻 FP16 RGB-D (`[N, H, W, 4]`)**，并明确区分 `rgbd=True`（FP16 8B）与 `rgbd=False`（RGB 8-bit 3B）：

1. **标准代理负载（用于跨芯片横向对标）**：
   - 场景规格：`12` 连杆关节盒链（`96` 顶点、`144` 三角面），`P = 16, S = 192`，`128×128`，`B = 1,024`。
   - **采样规范**：启动 **3 个独立新进程**，每进程执行 **5 次预热 + 20 次设备 Event 精确计时**，汇总全部 **60 个样本（`pooled_60`）**，必须同时汇报：
     - 3 次独立进程各自的 `median_ms` / `fps_median`；
     - 池化 60 样本的 **`median_ms`、`fps_median`、`min_ms`、`max_ms`**（波动范围过宽需排查降频或同步抖动）。
2. **真实 UE5 场景胶囊吞吐（L2 必测）**：
   - 室内动态：`ue5_mansion_robolab_workcell_capsule.npz` + `12` 连杆网格，测 `128×128`（`N = 1,024 / 8,192`）与 `320×240`（`N = 4,096`）；
   - 室外高分：`openflyv2_bigcity_63corridors_v2`（`S=256`，输出 `256×256`），测单卡 `N = 1`（在线 RL 延迟）与 `N = 1,024–2,048`。
3. **跨架构实测参考锚点（用于定位吞吐是否合理发挥硬件算力）**：

| 参考硬件架构（同为 Mode-B `128×128` + `12` 连杆 FP16 RGB-D） | 硬件纹理单元 (TMU) | 实测单卡参考吞吐 | 达标定位参考 |
| :--- | :---: | :---: | :--- |
| NVIDIA RTX 4090 (CUDA v4, 6-DoF 真实场景, `N=1,024 / 8,192`) | 512 | `850K – 930K FPS` | 消费旗舰参考上限 |
| AMD Instinct MI300X (`gfx942`, `B=1,024` 标准代理, `pooled_60`) | 有 | `927,536 FPS` (`1.104 ms`, PR #11) | 数据中心高端 GPU 参考线 |
| AMD Instinct MI210 (`gfx90a`, `B=1,024` 标准代理, `pooled_60`) | 有 | `101,006 FPS` (`10.138 ms`) | 数据中心中端 GPU 参考线 |
| 华为昇腾 910B2 (48 AIV 软 TMU, 真实 UE5 `N=32,768` / `80² @ 65K`) | **0** | `10.7K – 21.5K FPS` | 纯无 TMU 向量 NPU 参考线 |

> **端到端吞吐达标底线**：带硬件 TMU 的 GPU 后端在 `128²` 12 连杆下应达到 **`≥ 80K FPS`**；纯无 TMU 向量 NPU 应达到 **`≥ 10K FPS`**；且接入 `1.10B+` VLA 在线训练时，**渲染 + 图像 I/O 占总训练墙钟必须 `≤ 5%`**。

### 3.2 长时程稳定性、尾延迟、显存平坦度与非方形分辨率协议（L1/L2 必测）

必须在生产路径下连续跑满 **`100` 轮迭代**，覆盖以下最小测试矩阵并输出完整 JSON：

| 必测用例（每项 `iters = 100`） | 必须记录的指标 | 硬性通过门槛（Pass Criteria） |
| :--- | :--- | :--- |
| `B = 256` / `128×128` | `median_ms`、`p5_ms`、`p95_ms`、`min_ms`、`max_ms`、`fps_median` | • **`memory_allocated_start == memory_allocated_end`**（`memory_flat = true`，严格 0 字节泄漏）<br/>• **`out_finite = true`**（全部帧 0 `NaN` / 0 `Inf`）<br/>• 尾延迟稳定：`(p95_ms - p5_ms) / median_ms ≤ 10%`（热稳态无显著抖动） |
| `B = 1,024` / `128×128` | 同上 + `memory_allocated_start / end` | 同上 |
| `B = 1,024` / **`160×120`（非方形）** | 同上 | 同上，且画面宽高比、主点中心 `(W/2, H/2)` 无拉伸/错位 |
| **L2 扩展用例**：`N ≥ 8,192`（或 `320×240`、`1280×720`） | 同上 + 峰值显存 | 支持分块/动态 tile-list 扩至 `≥ 8,192` 路并发不 OOM，显存平坦 |

### 3.3 正确性、像素/深度对齐与可视化验真协议（硬门槛）

| 核验项 | 具体测试要求 | 量化达标门槛 |
| :--- | :--- | :--- |
| **1. 硬件功能矩阵（7 项基础契约）** | ① 批次矩阵 `B1 / B32 / B256 / B1024` 全部有限且复用输出/workspace 指针地址不变；<br/>② **整批与分块严格一致**：`B1024 == concat(4 × B256)` 比特级相等；<br/>③ **越界 fail-closed**：超过上限（如 `B_max + 1`）必须在设备 guard、流查询、指针提取与核函数发射**之前**拦截，显存零分配、缓冲区哨兵值未被改写；<br/>④ **多世界/多相机隔离**：改动世界 0 的连杆姿态不得影响世界 1 的像素输出；<br/>⑤ **异步流顺序与生命周期**：生产者写位姿 → 当前流渲染 → 消费者读输出，全程零全局 `Synchronize`、零主机拷贝，正确调用 `record(tensor, stream)`；<br/>⑥ **双三角形共享斜边无裂缝**：归一化重心边方程消除相邻动态三角形 1 像素背景透缝；<br/>⑦ **独立解析真值**：恒定半径球面探针 + 非单位旋转相机，不靠自身实现生成期望值。 | • 7 项测试 **100% 通过**；<br/>• 解析球面中心射线：RGB 绝对误差 **`≤ 1e-3`**，深度误差 **`≤ 2 mm`**；<br/>• `CPU` 契约/指纹构建测试 + 根仓库 `python -m unittest discover -s tests` 在 Windows/Linux 跨平台 **100% 通过零报错**。 |
| **2. 可视化预览图与统计快照** | 输出真实场景 + 动态网格的 **`preview_rgb.png`**、`preview_depth.png`（及 `4×` 最近邻放大图便于肉眼查裂隙），并附 **`preview_stats.json`**。 | • 记录 `rgb_min / rgb_mean / rgb_max` 与米制 `depth_min / depth_mean / depth_max`；<br/>• 肉眼检查无撕裂、无半透明重影、无黑块、无深度条纹。 |
| **3. 真实 UE5 胶囊对标 CUDA `main`（L2 硬门槛）** | • 室内：`ue5_mansion_robolab_workcell_capsule.npz` + 12 连杆网格（`128² / 256²`）；<br/>• 室外：`Canyon_S1_Financial.npz` + `openflyv2_bigcity_63corridors_v2`（含走廊内 `d ≤ 18 m` 与走廊外 `d = 35–70 m`）；<br/>• 多房/非对齐：`P ≥ 48` + 奇数 `S = 101` 跨面接缝；<br/>• 极端姿态：天底 `pitch = ±90°`。 | • 室内 Mode-B：**`RGB PSNR ≥ 45 dB`**（同数学公式建议 `≥ 60 dB`），**`Depth MAE ≤ 5 mm`**，`≥ 99%` 像素误差 `≤ 2/255`；<br/>• 室外 `S=256`：走廊内 `PSNR ≥ 45 dB`，走廊外 `> 45 m` **零黑屏、零桶形畸变**；<br/>• 跨面 0 渗色，深度突变 `> 85 cm` 0 重影，腕部近距（`P=1`）**0% 半透明重影**；<br/>• L2 高层接口天底 `pitch = ±90°` **无万向节死锁**且输出全有限。 |
| **4. 扩展能力（若实现 Mode-A / Visual DR）** | Mode-A 对标 `uhd_bigcity_1080p_gbuffer.npz`；Visual DR 对标 `enabled=False` vs `None` 与跨 `65,535` 路 RNG。 | • Mode-A 静态：**`PSNR ≥ 80 dB`**，**`Depth MAE ≤ 0.01 mm`**；<br/>• `VisualDR(enabled=False)` 与 `None` 比特级一致且 **0 额外显存**；`65,536` 路跨批 RNG 不重复，局部 `reset(env_ids, seed)` 不干扰未选中环境。 |

---

## 四、RL 侧验收要求：做到什么程度算“RL 适配没问题”？

**核心原则**：仅看训练 reward 上升不足以证明适配正确，必须同时通过以下 **4 道闭环关卡**。

### 关卡 1 · 预训练权重零样本对齐（Zero-Shot Parity）
不训练任何一步，直接加载 **CUDA 训好或官方开源权重** 在新渲染后端上跑闭环评测：
- **标准任务 A（`OpenFlyV2` `1.10B AeroBrain-1B` 官方 100 任务）**：
  - 资产：`IPEC-COMMUNITY/AeroBrain` + `openflyv2_bigcity_63corridors_v2`（`25.0 m` 停止半径，`max_steps = 200`）。
  - **达标线**：`All-100 SR ∈ [70%, 78%]`（参考：原生 UE5 `73.0%`、A800 CUDA `76.0%`、昇腾 `73.0–75.0%`），碰撞率 `≤ 6%`。
- **标准任务 B（可选，室内全量 72 栋 `R2R-CE`）**：
  - 资产：`xkqin/SpatialRT` 的 `r2rce_full72_cma_pm_best.pt` + `mp3d_r2rce_72_capsules.tar`。
  - **达标线**：Oracle 一致性精确对齐（`86.62%`），`Val-Unseen (1,839)` 的 `SR` 相对 CUDA 基准（`23.87%`）偏差 **`≤ ±1.5 pp`**。

### 关卡 2 · 端到端在线 RL 训练闭环（至少任选 1 项跑通，推荐 2 项交叉覆盖）

| 可选 RL 闭环任务 | 推荐场景与协议 | 量化达标门槛（Pass Criteria） | 必须遵守的公平与审计红线 |
| :--- | :--- | :--- | :--- |
| **任务 1（推荐首选 · 轻量 3D 飞行）：<br/>室外 3D 城市峡谷视觉避障 PPO** | `Canyon_S1..S3` 训练、`Canyon_U1..U2`（`>4 km` 未见）测试；`128×128` RGB-D + 10-D 本体（零障碍坐标）；`≥ 2` 种子 | • 从未训练 `~0%` 收敛至未见峡谷 **`SR ≥ 75%`**；<br/>• 同步汇报**峰值 SR 与末轮 SR**（确认末轮无严重坍塌）；<br/>• 训练过程显存零增长。 | 严禁同街道训测冒充跨城市泛化；严禁只报峰值隐藏末轮掉点 |
| **任务 2（纯开源机械臂 · 零 UE）：<br/>`MuJoCo Playground` 纯像素抓取 PPO** | `PandaPickCubeCartesian`（`64×64` RGB，零本体、零 Teacher）；`10M` 步，3 固定种子（`42, 142, 242`） | • 官方 C++ `mujoco.mj_step` Float64 动力学评测：**3 种子均值高度判据 `SR ≥ 85%`**（参考 A800 `99%`、昇腾 `100%`），辅助三维 `< 5 cm` **`≥ 70%`**；<br/>• 亮度 OOD `[0.65, 1.35]` 跌幅 **`< 10 pp`**。 | 必须报告**全部 3 种子均值**（不能只挑最优种子）；如未用官方 OpenGL 渲染评测须明确标注“仅动力学迁至 C++” |
| **任务 3（旗舰 1.1B VLA · L3/L4）：<br/>`OpenFlyV2` `Flow-GRPO / EG-FPO`** | `Train-West-60` 16 轮在线后训练（`512` 轨）；严格仅在 `Train-West-60` 盲选快照 | • 全 16 轮 `old_logprob` rollout vs learner 复算漂移 **`< 0.01 nats`**；<br/>• 渲染+I/O 占总墙钟 **`≤ 5%`**；<br/>• 导出权重在原生 `UE 5.8.2`（或 CUDA 渲染器）评测 `Unseen-East-25`，SR 相对基座（`68%`）持平或正向提升（参考 `72%–80%`）。 | 严禁偷看 `Unseen-East-25` 选模；严禁混淆 8 次更新中途读数与 16 次更新总耗时；严禁用推算值充当原生基线实测 |

### 关卡 3 · 视觉因果消融（防“盲背轨迹 / 坐标泄露”强制验收）
每个视觉 RL 训出的策略**必须**加跑两项视觉干预测试：
1. **全黑盲视（`Blind Zero RGB / RGB-D`）**：成功率必须跌至 **`≈ 0%`（`< 2%`）**。
2. **跨环境错配洗牌（`Shuffled Observations`）**：成功率相对正常视觉必须大幅下跌 **`≥ 50 pp`**（理想为 `0%`）。

### 关卡 4 · 数值确定性、多卡扩展与卡端物理附加红线
- **RL 重要性采样数值确定性**：在非 CUDA 后端上务必实测 rollout 与 learner 复算的 `max |logp_new - logp_old| < 0.01`（若芯片默认开启低精度格式如 10-bit HF32/激进 TF32 导致超限，必须关闭以保持 IEEE-FP32 精度）。
- **多卡视觉训练稳定性（L4）**：多卡分布式视觉 DAgger / RL 必须验证跨卡 **`SyncBatchNorm` 统计量同步**与 **FP32 精度**无隐性退化，8–16 卡弱扩展效率 **`≥ 90%`**（按实际环境步吞吐计算，相同轨迹与更新预算对比）。
- **若后端同时包含卡端物理引擎**：
  - 自由连杆与斜向 `Capsule-Box` 接触开环误差 **`< 1 mm`**（相对官方 C++ `mujoco.mj_step` Float64），多盒连环碰撞误差 **`< 10 mm`**；
  - `≥ 1,000` 控制步 × `4,096` 环境长时程 **`0 NaN / 0 Inf`**；
  - 策略迁移必须报告官方 C++ Float64 **全部 3 种子均值**，不宣称未做过的真机 Sim-to-Real。

---

## 五、交付回执清单（提交验收时须附齐）

完成对应等级验证后，将以下最小证据包提交至 `<backend>/results/<sku>/`：
1. `env.txt`：`git rev-parse HEAD`、芯片型号与架构代号、驱动/编译器/PyTorch 版本、Release 编译参数（`-O3 -DNDEBUG`）；
2. `pytest_cpu.log` & `pytest_hw.log` & 根仓库 `unittest` 完整日志；
3. `bench_b1024_pooled.json`（3 独立进程 × 20 样本 `pooled_60` 吞吐回执）与 `stability.json`（`B256`、`B1024`、`160×120` 100 轮 `p5/p95`、`memory_flat=true`、`out_finite=true`）；
4. `preview_rgb.png` / `preview_depth.png` / `preview_stats.json` +（L2 起）真实 UE5 胶囊对标 CUDA 的 `PSNR / Depth MAE` JSON；
5. （L3/L4 起）零样本对齐、多随机种子训练曲线（含峰值与末轮）、视觉因果消融（`Normal / Blind / Shuffled`）及 `old_logprob` 最大漂移完整 JSON 回执。
