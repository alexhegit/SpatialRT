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

<p align="center"><b>Photorealistic embodied interaction at a million FPS, without a graphics pipeline</b></p>

<p align="center">
🌐&nbsp;<a href="https://spatialrt.com">Website</a> &nbsp;&nbsp; 📄&nbsp;<a href="https://arxiv.org/abs/2612.14607">Paper</a> &nbsp;&nbsp; 🤗&nbsp;<a href="https://huggingface.co/papers/2612.14607">Hugging Face</a> &nbsp;&nbsp; 💬&nbsp;<a href="https://discord.gg/b6hfTtGtDU"><b>Discord</b></a> &nbsp;&nbsp; 🟢&nbsp;<a href="#community"><b>WeChat / 微信群</b></a> &nbsp;&nbsp; 🔥&nbsp;<a href="ascend_npu/README.md">Huawei Ascend NPU</a> &nbsp;&nbsp; 🟥&nbsp;<a href="rocm_hip/README.md">ROCm/HIP (Mode-B)</a> &nbsp;&nbsp; 📝&nbsp;<a href="https://www.spatialrt.com/blog/ascend-npu/">Ascend Blog</a> &nbsp;&nbsp; 📚&nbsp;<a href="docs/README.md">Documentation</a> &nbsp;&nbsp; 🌏&nbsp;<a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  <a href="https://discord.gg/b6hfTtGtDU"><img alt="Join Discord" src="https://img.shields.io/badge/Discord-Join%20SpatialRT%20Community-5865F2?style=for-the-badge&logo=discord&logoColor=white"></a>&nbsp;&nbsp;
  <a href="#community"><img alt="WeChat Group" src="https://img.shields.io/badge/WeChat-扫码加入微信技术交流群-07C160?style=for-the-badge&logo=wechat&logoColor=white"></a>
</p>

## 🔥 Latest news

- [2026/12] 🟥 **AMD ROCm/HIP Backend Merged & 2.0× Accelerated ([PR #7](https://github.com/xkqin/SpatialRT/pull/7), [PR #11](https://github.com/xkqin/SpatialRT/pull/11)):** Special thanks to [**Motphys**](https://github.com/Motphys) ([**UniLab**](https://github.com/Motphys/UniLab)) and [**@alexhegit**](https://github.com/alexhegit) for integrating SpatialRT into UniLab and contributing & optimizing the standalone Mode-B ROCm/HIP backend ([`rocm_hip/`](rocm_hip/README.md)) — now **927.5K FPS** (`1.104 ms` pooled median, `743.8K FPS` at `160×120`) on MI300X (`gfx942`) and **101.0K FPS** on MI210 (`gfx90a`), zero impact on CUDA.
- [2026/12] 📖 **Official Bilingual Guides Published (EN / 中文):** Released the [Offline Probe Placement & Baking Guide](docs/probe_placement_and_baking_guide.md) ([中文](docs/probe_placement_and_baking_guide_zh.md) · [Docs](https://spatialrt.com/docs/?p=baking-guide)) and [New-Hardware Backend Qualification Standard](docs/backend_qualification_guide.md) ([中文](docs/backend_qualification_guide_zh.md) · [Docs](https://spatialrt.com/docs/?p=qualification)).
- [2026/12] 🚀 **CUDA v4 Upgrade:** Up to **2.6×** faster 6-DoF rendering and **7×** less scratch VRAM — **2.79M FPS** (`80²`), **930K FPS** dynamic (`128²`, up to **131K worlds** on 1× RTX 4090), **2.89M FPS** Mode-A, and **+43%** faster Visual DR ([Architecture](docs/architecture.md)).
- [2026/12] ⚡ **Community [PR #5](https://github.com/xkqin/SpatialRT/pull/5) Merged:** Thanks to [**@TATP-233**](https://github.com/TATP-233) for accelerating Mode-B CUDA light-field rendering by **+26%–39%** (up to **889K FPS** on 1× A800). PRs are warmly welcome!
- [2026/12] 🎨 **Visual Domain Randomization (`VisualDRCfg`):** GPU-vectorized 3D camera, material, and RGB-D sensor noise with clean GT buffers (`0%` overhead when off, ~`10%` training overhead when on — [Guide](docs/visual_dr.md)).
- [2026/12] 🔥 **Huawei Ascend NPU Support (`910B2 / 910C`):** Standalone pure-AscendC backend with software TMU in [`ascend_npu/`](ascend_npu/) (0 RT / 0 TMU) — up to **2.05M FPS** Mode-A, **21.5K FPS** Mode-B dynamic across 65,535 worlds, and 1080p/720p rendering ([Blog](https://www.spatialrt.com/blog/ascend-npu/)).
- [2026/12] 🎉 **v0.1.0 & Paper ([arXiv:2612.14607](https://arxiv.org/abs/2612.14607)):** SplitSpace CUDA operator, Scene Capsule bakers, 3D-ESDF, and adapters for Isaac Lab, RoboLab, MuJoCo, AirSim, OpenFlyV2, and UE 5.8.2.

## 💡 Overview

SpatialRT turns physics states from thousands of parallel worlds into photorealistic RGB-D on one GPU/NPU — without Vulkan, OpenGL, or RT cores. Its **SplitSpace** operator bakes the static world once into a shared read-only **Scene Capsule** and renders moving robots, objects, and agents on top in pure compute kernels, running seamlessly on headless datacenter cards (`A100/A800/H100/H800`), RTX GPUs, AMD ROCm/HIP, and Huawei Ascend NPUs.

## ✨ Highlights

- ⚙️ **No graphics pipeline.** Pure compute backends across **NVIDIA CUDA** (`csrc/`), **AMD ROCm/HIP** ([`rocm_hip/`](rocm_hip/README.md)), and **Huawei Ascend NPU** ([`ascend_npu/`](ascend_npu/)).
- 🌍 **O(1) shared scene memory.** One Scene Capsule baked in 2–6 s serves every environment on the card.
- 📈 **Million-FPS scale.** Up to **131K dynamic 6-DoF worlds** on 1× RTX 4090 (**930K FPS** at `128²`, **2.79M FPS** at `80²`); **40,960** articulated `256²` worlds on 1× A800; **893K FPS** on 48× A800 (97.4% weak scaling).
- 🔌 **Two-line drop-in.** Replace Isaac Lab / RoboLab RTX cameras with SplitSpace; FP16 RGB-D stays on device.
- 🤖 **Multi-agent & Visual DR.** K mutually visible agents per world + GPU-vectorized Visual DR (`0%` off, ~`10%` on).
- 🧭 **Spatial tools.** Exact-EDT 3D-ESDF clearance/collision and deterministic `WorldMutator` scene edits.

## 🧩 Supported simulators

| Simulator | Entry point |
| :--- | :--- |
| 🦾 NVIDIA Isaac Lab 2.2 / 2.3 (PhysX), 3.0 (Newton / Warp), NVlabs RoboLab | `attach_spatialrt_to_robolab_env` |
| 🦿 MuJoCo / MJX | `attach_spatialrt_to_mujoco` |
| 🚁 AirSim quadrotors | `AirSimBatchedQuadrotorEnv` |
| 🛩️ OpenFlyV2 (AeroBrain-1B) | `OpenFlyV2SplitSpaceAdapter` |
| 🎮 Unreal Engine 5.8.2 (capsule baking, live zero-shot evaluation) | `bake_capsule_from_ue5`, `SpatialRTUEDaemon` |
| 🧱 Any physics engine that gives link poses as a tensor | `SplitSpaceSensor` |

Options and launch flags for each are in [Simulator Adapters](docs/adapters.md).

## 📦 Install

```bash
git clone https://github.com/xkqin/SpatialRT.git
cd SpatialRT
pip install -e .

spatialrt info                        # GPUs and nvcc
spatialrt smoke-test --num-envs 1024  # bake a demo scene, render 1,024 worlds, print FPS
```

The kernels compile for your GPU on first use. For clusters without `nvcc`, Docker and CMake builds, see [Installation](docs/installation.md).

## 🔌 Two lines in an existing task

Launch the Isaac Lab or RoboLab task with `--headless` (no `--enable_cameras`), then:

```python
from spatialrt import strip_rtx_cameras_from_env_cfg, attach_spatialrt_to_robolab_env

cams = strip_rtx_cameras_from_env_cfg(env_cfg)                               # 1. take the RTX cameras out
env = gym.make(task_name, cfg=env_cfg)
attach_spatialrt_to_robolab_env(env.unwrapped, cams, width=128, height=128)  # 2. render with SplitSpace
```

## 📚 Documentation

- 🧭 [Offline Probe Placement & High-Quality Baking Guide](docs/probe_placement_and_baking_guide.md) ([简体中文](docs/probe_placement_and_baking_guide_zh.md) · [Online Docs](https://spatialrt.com/docs/?p=baking-guide))
- ✅ [New-Hardware Backend Qualification & Acceptance Standard](docs/backend_qualification_guide.md) ([简体中文](docs/backend_qualification_guide_zh.md) · [Online Docs](https://spatialrt.com/docs/?p=qualification))
- 🟥 [AMD ROCm/HIP Backend (`rocm_hip/`)](rocm_hip/README.md)
- 🔥 [Huawei Ascend NPU (`ascend_npu/`)](ascend_npu/README.md) · [Changelog](docs/ascend_npu.md) · [Blog](https://www.spatialrt.com/blog/ascend-npu/)
- 🛠️ [Installation](docs/installation.md)
- 🚀 [Quickstart](docs/quickstart.md)
- 🧩 [Simulator Adapters](docs/adapters.md)
- 🎨 [Visual Domain Randomization (`VisualDRCfg`)](docs/visual_dr.md)
- 🧊 [Scene Capsules](docs/scene_capsules.md)
- 🏙️ [SpatialWorld-Bench](docs/spatialworld_bench.md)
- 🏗️ [Architecture](docs/architecture.md)
- 🧪 [Examples](examples/README.md)

<a id="community"></a>

## 💬 Join the Community

Connect directly with the SpatialRT authors and community engineers — ask questions, share benchmarks, discuss simulator adapters & new GPU/NPU ports, or team up on Embodied VLA / RL experiments:

<div align="center">
<table>
  <tr>
    <th align="center" width="320">💬 Discord (Global Community)</th>
    <th align="center" width="320">🟢 WeChat Group (微信技术交流群)</th>
  </tr>
  <tr>
    <td align="center">
      <br>
      <a href="https://discord.gg/b6hfTtGtDU">
        <img alt="Join SpatialRT Discord" src="https://img.shields.io/badge/Discord-Join%20Server-5865F2?style=for-the-badge&logo=discord&logoColor=white">
      </a>
      <br><br>
      <b><a href="https://discord.gg/b6hfTtGtDU">discord.gg/b6hfTtGtDU</a></b>
      <br><br>
      <sub>Real-time Q&amp;A, simulator integration help, Ascend / Metal / ROCm kernel ports, and Embodied RL discussions.</sub>
      <br><br>
    </td>
    <td align="center">
      <img src="docs/assets/community/wechat_qr.png" alt="SpatialRT WeChat Group QR Code" width="164">
      <br>
      <sub>Scan with WeChat to join the group.<br>(微信扫码进群；若二维码满员或过期，请通过 Discord 或 Issue 提醒我们更新)</sub>
    </td>
  </tr>
</table>
</div>

## 🤝 Contributing

PRs for simulator adapters, scene bakers, kernel optimizations, and new hardware backends (AMD ROCm, Huawei Ascend, Apple Metal, Cambricon MLU, Hygon DCU, Moore Threads, MetaX, etc.) are warmly welcome — see the [Backend Qualification Standard](docs/backend_qualification_guide.md) and [Contributing Guide](.github/CONTRIBUTING.md).

🐛 Questions and bug reports go to [GitHub Issues](https://github.com/xkqin/SpatialRT/issues).

## 📝 Citation

If SpatialRT helps your research, please cite:

```bibtex
@article{qin2026spatialrt,
  title   = {SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation},
  author  = {Qin, Xukun and Zhang, Pingrui and Wang, Haotian and Gao, Xianqiang and You, Zhongrui and Liu, Junli and Qu, Delin and Bao, Jiacheng and Yang, Haoran and Li, Zhen and Wang, Dong and Wang, Zhigang and Zhao, Bin},
  journal = {arXiv preprint arXiv:2612.14607},
  year    = {2026}
}
```

## ⚖️ License

[Apache License 2.0](LICENSE)
