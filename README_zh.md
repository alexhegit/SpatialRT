<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/spatialrt-logo-dark.svg">
    <img alt="SpatialRT" src="docs/assets/logos/spatialrt-logo-light.svg" width="45%">
  </picture>
</p>

<p align="center"><b>无需图形管线、百万帧级的逼真具身交互引擎</b></p>

<p align="center">
🌐&nbsp;<a href="https://spatialrt.com">网站</a> &nbsp;&nbsp; 📄&nbsp;<a href="https://arxiv.org/abs/2612.14607">论文</a> &nbsp;&nbsp; 🤗&nbsp;<a href="https://huggingface.co/papers/2612.14607">Hugging Face</a> &nbsp;&nbsp; 🟢&nbsp;<a href="#community"><b>微信交流群</b></a> &nbsp;&nbsp; 💬&nbsp;<a href="https://discord.gg/b6hfTtGtDU"><b>Discord</b></a> &nbsp;&nbsp; 🔥&nbsp;<a href="ascend_npu/README_zh.md">华为昇腾 NPU</a> &nbsp;&nbsp; 🟥&nbsp;<a href="rocm_hip/README.md">ROCm/HIP（Mode-B）</a> &nbsp;&nbsp; 📝&nbsp;<a href="https://www.spatialrt.com/blog/ascend-npu/?lang=zh">昇腾技术博客</a> &nbsp;&nbsp; 📚&nbsp;<a href="docs/README.md">文档</a> &nbsp;&nbsp; 🌍&nbsp;<a href="README.md">English</a>
</p>

<p align="center">
  <a href="#community"><img alt="微信技术交流群" src="https://img.shields.io/badge/WeChat-扫码加入微信技术交流群-07C160?style=for-the-badge&logo=wechat&logoColor=white"></a>&nbsp;&nbsp;
  <a href="https://discord.gg/b6hfTtGtDU"><img alt="Join Discord" src="https://img.shields.io/badge/Discord-加入%20Discord%20社区-5865F2?style=for-the-badge&logo=discord&logoColor=white"></a>
</p>

## 🔥 最新动态

- [2026/12] 🟥 **合入 AMD ROCm/HIP 后端并提速 2.0×（[PR #7](https://github.com/xkqin/SpatialRT/pull/7)、[PR #11](https://github.com/xkqin/SpatialRT/pull/11)）：** 特别感谢 [**Motphys**](https://github.com/Motphys) 旗下 [**UniLab**](https://github.com/Motphys/UniLab) 团队及 [**@alexhegit**](https://github.com/alexhegit) 接入 SpatialRT 并贡献、持续优化独立 Mode-B ROCm/HIP 后端（[`rocm_hip/`](rocm_hip/README.md)），对 CUDA 零侵入；MI300X 已提速至 **92.75 万 FPS**（`1.104 ms` 池化中位数，`160×120` 达 **74.38 万 FPS**），MI210 达 **10.10 万 FPS**。
- [2026/12] 📖 **发布官方中英文使用与验收指南：** 上线[离线探针采样与烘焙指南](docs/probe_placement_and_baking_guide_zh.md)（[EN](docs/probe_placement_and_baking_guide.md) · [在线文档](https://spatialrt.com/docs/?p=baking-guide-zh)）与[新硬件后端适配与验收标准](docs/backend_qualification_guide_zh.md)（[EN](docs/backend_qualification_guide.md) · [在线文档](https://spatialrt.com/docs/?p=qualification-zh)）。
- [2026/12] 🚀 **CUDA v4 架构升级：** 通用 6-DoF 提速最高 **2.6×**、临时显存降至 **1/7**；单卡 RTX 4090 达 **279 万 FPS**（`80²`）、**93 万 FPS** 动态（`128²`，最高 **13.1 万并发世界**）、**289 万 FPS** Mode-A，Visual DR 提速 **+43%**（[架构文档](docs/architecture.md)）。
- [2026/12] ⚡ **合入社区 [PR #5](https://github.com/xkqin/SpatialRT/pull/5)：** 感谢 [**@TATP-233**](https://github.com/TATP-233) 将 Mode-B CUDA 光场渲染提速 **+26%–39%**（单卡 A800 达 **88.9 万 FPS**），欢迎继续提交 PR！
- [2026/12] 🎨 **视觉域随机化（`VisualDRCfg`）：** 原生 GPU 向量化 3D 相机、材质与 RGB-D 传感器退化，保留干净真值缓冲（关闭 `0%` 开销，开启训练约 `+10%` — [指南](docs/visual_dr.md)）。
- [2026/12] 🔥 **原生适配华为昇腾 NPU（`910B2 / 910C`）：** 独立纯 Ascend C 软纹理后端（[`ascend_npu/`](ascend_npu/README_zh.md)，0 光追 / 0 TMU），支持 65,535 并发世界、Mode-A 峰值 **205 万 FPS**、Mode-B 动态 **2.15 万 FPS** 及 1080p/720p 渲染（[技术博客](https://www.spatialrt.com/blog/ascend-npu/?lang=zh)）。
- [2026/12] 🎉 **v0.1.0 开源发布 & 论文上线（[arXiv:2612.14607](https://arxiv.org/abs/2612.14607)）：** 纯 CUDA SplitSpace 算子、场景胶囊烘焙器、3D-ESDF 与 Isaac Lab / RoboLab / MuJoCo / AirSim / OpenFlyV2 / UE 5.8.2 适配器。

## 💡 概述

SpatialRT 在单张 GPU/NPU 上将成千上万个并行世界的物理状态直接渲染为逼真 RGB-D，无需 Vulkan、OpenGL 或 RT Core。核心算子 **SplitSpace** 将静态世界一次烘焙为全局共享的只读**场景胶囊**，再在纯计算核中实时叠加动态机器人与物体，原生支持无光追数据中心卡（`A100/A800/H100/H800`）、RTX GPU、AMD ROCm/HIP 与华为昇腾 NPU。

## ✨ 亮点

- ⚙️ **零图形管线。** 纯计算算子覆盖 **NVIDIA CUDA**（`csrc/`）、**AMD ROCm/HIP**（[`rocm_hip/`](rocm_hip/README.md)）与 **华为昇腾 NPU**（[`ascend_npu/`](ascend_npu/README_zh.md)）。
- 🌍 **O(1) 共享显存。** 静态场景胶囊 2–6 秒烘焙完成，单卡全部并行环境共享一份只读副本。
- 📈 **百万帧级并发。** 单卡 RTX 4090 支持 **13.1 万动态 6-DoF 世界**（`128²` 93 万 FPS，`80²` 279 万 FPS）；单卡 A800 支持 40,960 路 `256²` 动态世界；48 卡 A800 达 89.3 万 FPS（97.4% 弱扩展效率）。
- 🔌 **两行接入。** 直接替换 Isaac Lab / RoboLab 的 RTX 相机，FP16 RGB-D 全程留在设备显存中。
- 🤖 **多智能体与视觉 DR。** 支持每世界 K 个智能体互见及 GPU 向量化视觉域随机化（关闭 `0%`，开启约 `+10%`）。
- 🧭 **空间工具。** 内置 Exact-EDT 3D-ESDF 净空/碰撞查询与可回滚 `WorldMutator` 动态场景改写。

## 🧩 支持的仿真器

| 仿真器 | 入口 |
| :--- | :--- |
| 🦾 NVIDIA Isaac Lab 2.2 / 2.3（PhysX）、3.0（Newton / Warp）、NVlabs RoboLab | `attach_spatialrt_to_robolab_env` |
| 🦿 MuJoCo / MJX | `attach_spatialrt_to_mujoco` |
| 🚁 AirSim 四旋翼 | `AirSimBatchedQuadrotorEnv` |
| 🛩️ OpenFlyV2（AeroBrain-1B） | `OpenFlyV2SplitSpaceAdapter` |
| 🎮 Unreal Engine 5.8.2（烘焙场景胶囊、实时引擎零样本评测） | `bake_capsule_from_ue5`、`SpatialRTUEDaemon` |
| 🧱 其他任何能以张量给出连杆位姿的物理引擎 | `SplitSpaceSensor` |

各自的参数和启动选项见[仿真器适配](docs/adapters.md)。

## 📦 安装

```bash
git clone https://github.com/xkqin/SpatialRT.git
cd SpatialRT
pip install -e .

spatialrt info                        # 查看 GPU 和 nvcc
spatialrt smoke-test --num-envs 1024  # 烘焙示例场景，渲染 1,024 个世界并测速
```

CUDA kernel 在第一次调用时按你的 GPU 自动编译。集群节点没有 `nvcc`、要用 Docker 或 CMake 构建，见[安装](docs/installation.md)。

## 🔌 两行接入现有任务

只加 `--headless` 启动 Isaac Lab 或 RoboLab 任务（不要加 `--enable_cameras`），然后：

```python
from spatialrt import strip_rtx_cameras_from_env_cfg, attach_spatialrt_to_robolab_env

cams = strip_rtx_cameras_from_env_cfg(env_cfg)                               # 1. 拿掉 RTX 相机
env = gym.make(task_name, cfg=env_cfg)
attach_spatialrt_to_robolab_env(env.unwrapped, cams, width=128, height=128)  # 2. 改用 SplitSpace 渲染
```

## 📚 文档

- 🧭 [离线探针采样点构造与高质量烘焙指南](docs/probe_placement_and_baking_guide_zh.md)（[English](docs/probe_placement_and_baking_guide.md) · [在线文档](https://spatialrt.com/docs/?p=baking-guide-zh)）
- ✅ [新硬件后端适配与验收标准](docs/backend_qualification_guide_zh.md)（[English](docs/backend_qualification_guide.md) · [在线文档](https://spatialrt.com/docs/?p=qualification-zh)）
- 🟥 [AMD ROCm/HIP 后端（`rocm_hip/`）](rocm_hip/README.md)
- 🔥 [华为昇腾 NPU（`ascend_npu/`）](ascend_npu/README_zh.md) · [技术日志](docs/blog_ascend_npu_zh.md) · [在线博客](https://www.spatialrt.com/blog/ascend-npu/?lang=zh)
- 🛠️ [安装](docs/installation.md)
- 🚀 [快速上手](docs/quickstart.md)
- 🧩 [仿真器适配](docs/adapters.md)
- 🎨 [视觉域随机化（`VisualDRCfg`）](docs/visual_dr.md)
- 🧊 [场景胶囊](docs/scene_capsules.md)
- 🏙️ [SpatialWorld-Bench](docs/spatialworld_bench.md)
- 🏗️ [架构](docs/architecture.md)
- 🧪 [示例](examples/README.md)

<a id="community"></a>

## 💬 加入社区

欢迎加入 SpatialRT 官方微信技术交流群与 Discord 社区，与作者团队和一线具身开发者实时交流仿真器接入、场景烘焙、昇腾 NPU / 国产卡 / Apple Metal 移植以及 VLA / 世界模型在线强化学习：

<div align="center">
<table>
  <tr>
    <th align="center" width="320">🟢 微信技术交流群 (WeChat Group)</th>
    <th align="center" width="320">💬 Discord 国际社区</th>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/assets/community/wechat_qr.png" alt="SpatialRT 微信交流群二维码" width="164">
      <br>
      <sub>打开微信扫码即可进群交流<br>（若群满 200 人或二维码过期，请在 Discord 或 GitHub Issue 留言提醒我们更新）</sub>
    </td>
    <td align="center">
      <br>
      <a href="https://discord.gg/b6hfTtGtDU">
        <img alt="Join SpatialRT Discord" src="https://img.shields.io/badge/Discord-Join%20Server-5865F2?style=for-the-badge&logo=discord&logoColor=white">
      </a>
      <br><br>
      <b><a href="https://discord.gg/b6hfTtGtDU">discord.gg/b6hfTtGtDU</a></b>
      <br><br>
      <sub>实时技术答疑、仿真器适配互助、异构芯片算子移植与具身 RL 讨论。</sub>
      <br><br>
    </td>
  </tr>
</table>
</div>

## 🤝 参与贡献

欢迎提交仿真器适配器、场景烘焙器、核函数优化及新硬件后端 PR（AMD ROCm、华为昇腾、Apple Metal、寒武纪 MLU、海光 DCU、摩尔线程、沐曦等）——详见[新硬件适配与验收标准](docs/backend_qualification_guide_zh.md)与[贡献指南](.github/CONTRIBUTING.md)。

🐛 问题和 bug 请提 [GitHub Issues](https://github.com/xkqin/SpatialRT/issues)。

## 📝 引用

如果 SpatialRT 对你的研究有帮助，欢迎引用：

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Li, Zhen and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## ⚖️ 许可证

[Apache License 2.0](LICENSE)
