<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SpatialRT Documentation

SpatialRT renders photorealistic RGB-D for embodied AI without a graphics pipeline: one pure-CUDA operator, SplitSpace, draws every camera of thousands of worlds on one GPU.

## Getting started

- [Installation](installation.md): pip, CMake, Docker, clusters without `nvcc`
- [Quickstart](quickstart.md): your first batch of frames in Python
- [AMD ROCm/HIP Backend (`rocm_hip/`)](../rocm_hip/README.md): standalone Mode-B ROCm/HIP backend qualified on AMD Instinct MI300X (`gfx942`, `927,536 FPS` pooled median) and MI210 (`gfx90a`, `101,006 FPS`)
- [Huawei Ascend NPU Backend (`ascend_npu/`)](ascend_npu.md): standalone Ascend C (`dav-c220-vec`) SplitSpace backend for Ascend 910B / 910C, hand-crafted software-TMU changelog, and [AIV ∥ AIC RL Blog (中文)](blog_ascend_npu_zh.md)

## User guide

- [Offline Probe Placement & High-Quality Baking Guide](probe_placement_and_baking_guide.md) ([简体中文](probe_placement_and_baking_guide_zh.md)): 7 visual-artifact diagnostics, parallax & Nyquist formulas, 3 production probe-placement algorithms (tabletop `P=1` + micro-tessellation, 72-building `3 cm` ESDF + `1.6× Z` 3D FPS, 63-corridor Poisson-disk + `64×64` depth auto-push-out), automated Off-Probe Bake QA Gate, and AI Coding Agent prompt template
- [New-Hardware Backend Qualification & Acceptance Standard](backend_qualification_guide.md) ([简体中文](backend_qualification_guide_zh.md)): L1–L4 qualification tiers, public Hugging Face capsule & checkpoint manifest, 3-process pooled rendering & stability protocol, and closed-loop RL + visual-causality acceptance gates
- [Simulator Adapters](adapters.md): Isaac Lab and RoboLab, MuJoCo, Unreal Engine 5.8.2, AirSim, OpenFlyV2, and any other physics engine
- [Visual Domain Randomization (`VisualDRCfg`)](visual_dr.md): GPU-vectorized 3D camera/material/tabletop randomization + decoupled RGB-D sensor degradation for `pixel-e2e` training (`0%` overhead when off, `~10%` end-to-end training overhead when fully enabled)
- [Scene Capsules](scene_capsules.md): the capsule format, and baking from meshes or from Unreal Engine
- [SpatialWorld-Bench](spatialworld_bench.md): `WorldMutator` and the paired evaluation protocol

## Design

- [Architecture](architecture.md): how SplitSpace splits a frame, the CUDA v4 kernels, and the code layout

## More

- [Examples](../examples/README.md)
- [Contributing](../.github/CONTRIBUTING.md)
