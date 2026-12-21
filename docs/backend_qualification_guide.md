<!--
Copyright 2026 The SpatialRT Team. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SpatialRT New-Hardware Backend Qualification & Acceptance Standard

> 🌐 **Language**: **English** | [简体中文](backend_qualification_guide_zh.md) · 📖 [Online Docs](https://spatialrt.com/docs/?p=qualification)
>
> **Scope**: All hardware backends targeting SpatialRT (new NVIDIA CUDA architectures, AMD ROCm/HIP, Huawei Ascend NPU, Apple Metal, and other heterogeneous accelerators).  
> **Purpose**: Define an objective, script-verifiable end-to-end qualification standard specifying **where to download public checkpoints and Scene Capsules**, **which rendering and RL metrics must be measured**, and **exact quantitative thresholds for declaring rendering parity and RL parity**.

---

## 1. Qualification Tiers: What Does "Fully Qualified" Mean?

Backends are certified across **4 progressive tiers**:

| Tier | Target Role | Quantitative Pass Criterion (Summary) |
| :--- | :--- | :--- |
| **L1 · Core Operator** | Standalone operator ready to merge into `main` | Directory-isolated with zero intrusion on default CUDA; cross-platform root `unittest` 100% green; memory & async-stream safe; crack-free shared-edge rasterization; independent analytic oracle passes; HEAD-bound Release 3-process pooled throughput & 100-iter flat-memory stability receipts. |
| **L2 · Production Renderer** | Drop-in visual renderer for large-scale workloads | Pixel-accurate alignment against CUDA `main` on **real UE5 Scene Capsules (indoor `S=128` + outdoor `S=256`)** (`PSNR ≥ 45 dB`, depth MAE within threshold, zero blackouts/distortion/double-images); scales beyond small batch caps to **`N ≥ 8,192`** (full-batch equals chunked concat), supports non-square resolutions and gimbal-lock-free quaternion camera inputs (plus Visual DR / Mode-A as applicable). |
| **L3 · End-to-End RL Ready** | Drop-in backend for closed-loop visual RL / VLA | Passes **1 official pretrained zero-shot closed-loop parity test (`≤ ±2 pp`) + 1 online visual RL training loop**; passes **visual causality ablations (`Blind ≈ 0%`, `Shuffled` drops sharply)**, **independent external physics/engine transfer (official C++ `mujoco.mj_step` or live `UE 5.8.2`)**, and **RL numerical determinism (`old_logprob` drift `< 0.01 nats`)**. |
| **L4 · Cluster & Flagship Certified** | Multi-card cluster ready for 1B+ VLA / humanoids | 8–16 card weak scaling efficiency **`≥ 90%`**, render+I/O share **`≤ 5%`** of wall-clock in `1.1B+` VLA online post-training, long-horizon multi-card stability under strict `SyncBatchNorm + FP32` protocols. |

---

## 2. Public Scene Capsules & Checkpoint Manifest

All official SpatialRT Scene Capsules and reference policy weights are publicly hosted on Hugging Face (primary `xkqin/*` and community mirror `IPEC-COMMUNITY/*`). Upstream VLA and physics benchmarks come from their official repositories.

### 2.1 Official Scene Capsules & Benchmark Data (Hugging Face Dataset)

- **Primary**: `https://huggingface.co/datasets/xkqin/SpatialWorld` (83 files)
- **Mirror**: `https://huggingface.co/datasets/IPEC-COMMUNITY/SpatialWorld`

| Asset Bundle | Exact Repo Path | Contents & Spec | Qualification Stage |
| :--- | :--- | :--- | :--- |
| **Required 1 · Indoor Real UE5 Capsule + Robot Meshes** | `capsules/robolab_and_wam/ue5_mansion_robolab_workcell_capsule.npz`<br/>`capsules/embodiments/{panda,go2,g1,uav}.{bin,json}` | Real UE5 indoor workcell 360° light-field capsule (`S=128`) + 4 articulated robot meshes | **L2 Required**: indoor pixel PSNR/Depth alignment vs CUDA, 12-link dynamic rasterization & throughput |
| **Required 2 · Outdoor 3D Urban Canyons (5 Canyons + Dynamic Obstacles)** | `capsules/aerial_3d_canyons/Canyon_{S1_Financial,S2_DowntownS,S3_DowntownNE,U1_Commercial,U2_BoulevardSW}.npz`<br/>`capsules/aerial_3d_canyons/aerial_dyn_obstacles_mesh.npz`<br/>`capsules/aerial_3d_canyons/canyon_vln_episodes.tar.gz` | 5 real UE5 `BigCity` skyscraper canyons (3 train + 2 unseen `>4 km`) + 168-tri dynamic obstacle/drone mesh | **L2/L3 Required**: outdoor 6-DoF accuracy + lightweight single-card visual obstacle-avoidance PPO |
| **Required 3 · `OpenFlyV2` `S=256` 63 Corridors** | `capsules/aerial_openflyv2_bigcity100_v2/openflyv2_bigcity_63corridors_v2.tar.part_{aa,ab}`<br/>`capsules/aerial_openflyv2_bigcity100_v2/manifest_bigcity100.json`<br/>`capsules/aerial_openflyv2_bigcity100_v2/SHA256SUMS` | 63 `S=256×256` urban flight capsules covering all 100 official tasks (`Train-West-60 / Unseen-East-25` geographic split) | **L2/L3/L4 Required**: `S=256` rendering, out-of-corridor stability, `1.10B` VLA zero-shot parity & online `Flow-GRPO / EG-FPO` |
| **Optional 4 · Full 72-Building `Matterport3D R2R-CE`** | `capsules/indoor_mp3d_r2rce_72/mp3d_r2rce_72_capsules.tar`<br/>`capsules/indoor_mp3d_r2rce_72/esdf_72.tar.gz`<br/>`capsules/indoor_mp3d_r2rce_72/r2rce_full_splits.pt`<br/>`capsules/indoor_mp3d_r2rce_72/manifest_72.json` | 72 multi-story buildings (`10,287` `S=128` probes + `3 cm` exact ESDF + official splits) | **L3/L4 Stress Test**: 61-building concurrent resident rendering + `VLN-CE` zero-shot parity / DAgger from scratch |
| **Optional 5 · Ultra-HD Mode-A / `S=1024` & Live UE5 Ground Truth** | `capsules/aerial_3d_canyons/uhd_bigcity_1080p_gbuffer.npz`<br/>`capsules/aerial_3d_canyons/uhd_canyon_s3_s1024_capsule.npz`<br/>`ue5_hero8_linux/SpatialWorld_UE5_Hero8_Linux.tar.part_{aa,ab,ac}` | `1080p` G-Buffer, `S=1024` Ultra-HD light field, Linux live UE 5.8.2 Hero8 package | Mode-A acceptance, `S > 128` Ultra-HD checks & live cross-engine verification |

```bash
# Download the minimal required L2/L3 scene set (pip install huggingface_hub)
hf download xkqin/SpatialWorld --repo-type dataset --local-dir ./spatialworld_data \
  --include "capsules/robolab_and_wam/ue5_mansion_robolab_workcell_capsule.npz" \
  --include "capsules/embodiments/*" \
  --include "capsules/aerial_3d_canyons/*"

# Download OpenFlyV2 S=256 (63 corridors) and verify SHA-256 checksums
hf download xkqin/SpatialWorld --repo-type dataset --local-dir ./spatialworld_data \
  --include "capsules/aerial_openflyv2_bigcity100_v2/*"
cd spatialworld_data/capsules/aerial_openflyv2_bigcity100_v2
sha256sum -c SHA256SUMS
cat openflyv2_bigcity_63corridors_v2.tar.part_* | tar -xf -
```

### 2.2 Pretrained Checkpoints & Upstream Benchmarks

| Checkpoint Category | Source Repo / Commit | Exact Files / Assets | Qualification Purpose |
| :--- | :--- | :--- | :--- |
| **1. `1.10B` Aerial VLA Base** *(Required)* | `https://huggingface.co/IPEC-COMMUNITY/AeroBrain` | Full model repo (`model.safetensors`, `config.json`, `tokenizer.json`, 1.10B) | `OpenFlyV2` 100-task **zero-shot visual parity** + online post-training base |
| **2. SpatialRT Official Policy Checkpoints** *(Required)* | `https://huggingface.co/xkqin/SpatialRT`<br/>*(Mirror: `IPEC-COMMUNITY/SpatialRT`)* | • `aerial_vla_openflyv2/aerobrain_1b_{flow_grpo,eg_fpo}_v2.pt`<br/>• `aerial_3d_canyons/{navrl_safety_critic_3d,xnavdp_3d_diffusion_rl,aerial_gym_ppo}_best.pt`<br/>• `indoor_r2rce_72buildings/r2rce_full72_cma_pm_best.pt`<br/>• `manipulation_and_locomotion/{panda_9dof_frictional_grasp,go2_quadruped_visual_door_barricade,g1_humanoid_29dof_30stairs}_ppo.pt` | **Cross-backend zero-shot closed-loop verification**: directly evaluate CUDA-trained policies on the new renderer to expose subtle coordinate, FOV, depth, or color bugs |
| **3. Open-Source Manipulation Physics & Visual RL** *(Recommended)* | `https://github.com/google-deepmind/mujoco_playground` (`f9419645`)<br/>`https://github.com/google-deepmind/mujoco_menagerie` (`c78175e2`) | Official `franka_emika_panda` MJCF + `pick.py` / `open_cabinet.py` / `pick_cartesian.py` | **Zero-UE** pure-pixel `64×64` RGB visual-grasping PPO + official C++ `mujoco.mj_step` Float64 transfer |
| **4. Indoor R2R-CE Scratch Init** *(Optional)* | `torchvision.models.resnet50(weights="IMAGENET1K_V2")`<br/>Stanford `GloVe-6B` (`glove.6B.50d.txt`) | ResNet-50 V2 + 50-D word embeddings | 72-building `VLN-CE` DAgger+PM training from scratch |
| **5. Ecosystem Scale Benchmarks** *(L4 Optional)* | `https://github.com/NVlabs/GR00T-VisualSim2Real` (VIRAL G1)<br/>`https://github.com/NVlabs/RoboLab` (Franka dual-cam) | G1 whole-body visuomotor Teacher/Student; RoboLab `BananaInBowlTask` USD | 8–48 card `SyncBatchNorm + FP32` stability & `1280×720` dual-camera verification |

---

## 3. Rendering Qualification Protocol & Quantitative Thresholds

Every backend must publish JSON receipts bound to exact `git rev-parse HEAD`, environment metadata (SKU, architecture target, driver/compiler/PyTorch versions, Release flags `-O3 -DNDEBUG`, instrumentation disabled), and preview renders across these **4 standardized suites**:

### 3.1 Throughput Benchmark Protocol (3 Fresh Processes Pooled + Controlled Anchors)

All throughput runs must use a **Release uninstrumented build**, **single-stream device-resident FP16 RGB-D (`[N, H, W, 4]`)**, and explicitly distinguish `rgbd=True` (FP16 8B/px) vs `rgbd=False` (RGB8 3B/px):

1. **Standard Cross-Chip Proxy Workload**:
   - Fixture: `12`-link articulated box chain (`96` vertices, `144` triangles), `P = 16, S = 192`, `128×128`, `B = 1,024`.
   - **Sampling protocol**: Launch **3 fresh OS processes**, each executing **5 warmups + 20 device-event timed iterations**, pooling all **60 samples (`pooled_60`)**. Report both:
     - Per-process `median_ms` / `fps_median` for each of the 3 runs;
     - Pooled 60-sample **`median_ms`, `fps_median`, `min_ms`, and `max_ms`** (flag thermal throttling or sync jitter if range is wide).
2. **Real UE5 Scene Capsule Throughput (L2 Required)**:
   - Indoor dynamic: `ue5_mansion_robolab_workcell_capsule.npz` + `12`-link mesh at `128×128` (`N = 1,024 / 8,192`) and `320×240` (`N = 4,096`);
   - Outdoor high-res: `openflyv2_bigcity_63corridors_v2` (`S=256`, output `256×256`) at `N = 1` (online RL latency) and `N = 1,024–2,048`.
3. **Cross-Architecture Reference Anchors**:

| Reference Hardware (Mode-B `128×128` + `12`-Link FP16 RGB-D) | Hardware TMUs | Measured Single-Card Throughput | Positioning Anchor |
| :--- | :---: | :---: | :--- |
| NVIDIA RTX 4090 (CUDA v4, real 6-DoF scene, `N=1,024 / 8,192`) | 512 | `850K – 930K FPS` | Consumer flagship ceiling |
| AMD Instinct MI300X (`gfx942`, `B=1,024` standard proxy, `pooled_60`) | Yes | `927,536 FPS` (`1.104 ms`, PR #11) | High-end datacenter GPU anchor |
| AMD Instinct MI210 (`gfx90a`, `B=1,024` standard proxy, `pooled_60`) | Yes | `101,006 FPS` (`10.138 ms`) | Mid-tier datacenter GPU anchor |
| Huawei Ascend 910B2 (48 AIV software TMU, real UE5 `N=32,768` / `80² @ 65K`) | **0** | `10.7K – 21.5K FPS` | TMU-free vector NPU anchor |

> **End-to-End Throughput Floor**: GPU backends with hardware TMUs should reach **`≥ 80K FPS`** on `128²` 12-link FP16 RGB-D; TMU-free vector NPUs should reach **`≥ 10K FPS`**; and when coupled to `1.10B+` VLA online training, **rendering + image I/O must account for `≤ 5%` of total wall-clock time**.

### 3.2 Stability, Tail Latency, Flat Memory & Non-Square Protocol (L1/L2 Required)

Run **`100` consecutive production iterations** on the matrix below and output complete JSON receipts:

| Required Case (`iters = 100` each) | Required Fields | Hard Pass Criteria |
| :--- | :--- | :--- |
| `B = 256` / `128×128` | `median_ms`, `p5_ms`, `p95_ms`, `min_ms`, `max_ms`, `fps_median` | • **`memory_allocated_start == memory_allocated_end`** (`memory_flat = true`, strictly 0-byte leak)<br/>• **`out_finite = true`** (0 `NaN` / 0 `Inf` across all frames)<br/>• Stable tail latency: `(p95_ms - p5_ms) / median_ms ≤ 10%` |
| `B = 1,024` / `128×128` | Same + `memory_allocated_start / end` | Same |
| `B = 1,024` / **`160×120` (Non-Square)** | Same | Same, with accurate aspect ratio and principal point `(W/2, H/2)` |
| **L2 Scaling Case**: `N ≥ 8,192` (plus `320×240`, `1280×720`) | Same + peak VRAM | Chunked / dynamic tile-list scaling to `≥ 8,192` worlds without OOM; flat memory |

### 3.3 Correctness, Pixel/Depth Alignment & Visual Sanity Protocol

| Verification Area | Required Tests | Quantitative Pass Gate |
| :--- | :--- | :--- |
| **1. Hardware Functional Matrix (7 Core Contracts)** | (1) Batch matrix `B1 / B32 / B256 / B1024` finite output with invariant reusable buffer pointers;<br/>(2) **Exact chunk decomposition**: `B1024 == concat(4 × B256)` bit-for-bit;<br/>(3) **Pre-device fail-closed bounds**: over-limit batches (`B_max + 1`) rejected *before* device guard, stream lookup, pointer extraction, or kernel launch (zero allocation, sentinel memory untouched);<br/>(4) **Cross-world isolation**: perturbing world 0 link poses must not alter world 1 pixels;<br/>(5) **Async stream ordering & lifetime**: producer → current-stream render → consumer with zero global `Synchronize`, zero host copy, proper `record(tensor, stream)`;<br/>(6) **Shared-edge crack-free rasterization**: normalized barycentric edge equations prevent 1-pixel cracks between adjacent dynamic triangles;<br/>(7) **Independent analytic oracle**: constant-radius spherical probe + non-identity camera verified analytically without self-generated references. | • All 7 hardware checks **100% pass**;<br/>• Analytic center ray: RGB abs error **`≤ 1e-3`**, depth error **`≤ 2 mm`**;<br/>• CPU contract/fingerprinted-build tests + root `python -m unittest discover -s tests` pass **100%** on both Linux and Windows. |
| **2. Visual Preview & Stats Snapshot** | Save **`preview_rgb.png`**, **`preview_depth.png`** (plus `4×` nearest-neighbor upscales for seam inspection) and **`preview_stats.json`**. | • Record `rgb_min/mean/max` and metric `depth_min/mean/max`;<br/>• Visual inspection confirms zero cracks, zero double-images, zero blackouts, zero depth banding. |
| **3. Real UE5 Capsules vs CUDA `main` (L2 Gate)** | • Indoor: `ue5_mansion_robolab_workcell_capsule.npz` + 12-link mesh (`128² / 256²`);<br/>• Outdoor: `Canyon_S1_Financial.npz` + `openflyv2_bigcity_63corridors_v2` (both inside corridor `d ≤ 18 m` and outside `d = 35–70 m`);<br/>• Multi-room / odd-res: `P ≥ 48` + odd `S = 101` face seams;<br/>• Extreme pose: nadir `pitch = ±90°`. | • Indoor Mode-B: **`RGB PSNR ≥ 45 dB`** (`≥ 60 dB` expected for matching math), **`Depth MAE ≤ 5 mm`**, `≥ 99%` pixels within `≤ 2/255`;<br/>• Outdoor `S=256`: in-corridor `PSNR ≥ 45 dB`, out-of-corridor `> 45 m` **zero blackouts & zero barrel distortion**;<br/>• Zero cross-face bleed, zero double-images across `> 85 cm` depth discontinuities, **`0%`** wrist-cam double-images (`P=1`);<br/>• L2 high-level quaternion camera handles nadir `pitch = ±90°` with **zero gimbal lock**. |
| **4. Extended Paths (if Mode-A / Visual DR Implemented)** | Mode-A against `uhd_bigcity_1080p_gbuffer.npz`; Visual DR `enabled=False` vs `None` and `65,535`-env RNG uniqueness. | • Mode-A static: **`PSNR ≥ 80 dB`**, **`Depth MAE ≤ 0.01 mm`**;<br/>• `VisualDR(enabled=False)` bit-identical to `None` with **0 extra VRAM**; unique RNG across `65,536` worlds; partial `reset(env_ids, seed)` strictly isolated. |

---

## 4. RL Qualification Protocol: When Is a Backend "RL-Ready"?

**Core Principle**: A rising training reward curve alone never proves visual RL correctness. A backend must clear all **4 closed-loop gates**:

### Gate 1 · Pretrained Zero-Shot Closed-Loop Parity
Without training a single step, load **official / CUDA-trained weights** and evaluate closed-loop on the new renderer:
- **Standard Task A (`OpenFlyV2` `1.10B AeroBrain-1B` Official 100 Tasks)**:
  - Assets: `IPEC-COMMUNITY/AeroBrain` + `openflyv2_bigcity_63corridors_v2` (`25.0 m` stop radius, `max_steps = 200`).
  - **Pass Gate**: `All-100 SR ∈ [70%, 78%]` (reference: live UE5 `73.0%`, A800 CUDA `76.0%`, Ascend `73.0–75.0%`), collision rate `≤ 6%`.
- **Standard Task B (Optional, Full 72-Building `R2R-CE`)**:
  - Assets: `r2rce_full72_cma_pm_best.pt` from `xkqin/SpatialRT` + `mp3d_r2rce_72_capsules.tar`.
  - **Pass Gate**: Exact Oracle match (`86.62%`), `Val-Unseen (1,839)` `SR` within **`≤ ±1.5 pp`** of CUDA reference (`23.87%`).

### Gate 2 · End-to-End Online Visual RL Training Loop (Pass ≥ 1 Task; 2 Recommended)

| Candidate RL Task | Recommended Protocol | Quantitative Pass Criteria | Fairness & Audit Red Lines |
| :--- | :--- | :--- | :--- |
| **Task 1 (Recommended Entry · Lightweight 3D Flight):<br/>Outdoor 3D Urban Canyon Obstacle-Avoidance PPO** | Train `Canyon_S1..S3`, eval unseen `Canyon_U1..U2` (`>4 km`); `128×128` RGB-D + 10-D proprio (zero obstacle coords); `≥ 2` seeds | • Converges from `~0%` to unseen **`SR ≥ 75%`**;<br/>• Report **both peak SR and final-step SR** (verify no late-stage collapse);<br/>• Zero VRAM growth over training. | Never train and test on the same street; never report peak SR while hiding final-step drop |
| **Task 2 (Pure Open-Source Manipulation · Zero UE):<br/>`MuJoCo Playground` Pure-Pixel Grasp PPO** | `PandaPickCubeCartesian` (`64×64` RGB, zero proprio, zero teacher); `10M` steps, 3 fixed seeds (`42, 142, 242`) | • Official C++ `mujoco.mj_step` Float64 transfer: **3-seed mean height criterion `SR ≥ 85%`** (ref: A800 `99%`, Ascend `100%`), auxiliary 3D `< 5 cm` **`≥ 70%`**;<br/>• Brightness OOD `[0.65, 1.35]` drop **`< 10 pp`**. | Always report the **full 3-seed mean** (never cherry-pick best seed); state explicitly if only dynamics (not OpenGL rendering) transferred to C++ |
| **Task 3 (Flagship 1.1B VLA · L3/L4):<br/>`OpenFlyV2` `Flow-GRPO / EG-FPO`** | `Train-West-60` 16-update online post-training (`512` rollouts); strict blind checkpoint selection on `Train-West-60` only | • Max rollout vs learner `old_logprob` drift **`< 0.01 nats`** across all 16 updates;<br/>• Render+I/O **`≤ 5%`** of wall-clock;<br/>• Exported policy evaluated in live `UE 5.8.2` (or CUDA) on `Unseen-East-25` matches or improves over base (`68%`, ref `72%–80%`). | Never peek at `Unseen-East-25` for checkpoint selection; never compare 8-update wall-clock against 16-update runs; never report extrapolated baselines as live measurements |

### Gate 3 · Visual Causality Ablation (Anti-Memorization / Anti-Leakage Check)
Every trained visual policy **must** pass two visual interventions:
1. **Blind Zero Observation (`Zero RGB / RGB-D`)**: Success rate must drop to **`≈ 0%` (`< 2%`)**.
2. **Cross-Env Shuffled Observation**: Success rate must drop by **`≥ 50 pp`** relative to normal vision (ideally `0%`).

### Gate 4 · Numerical Determinism, Multi-Card Scaling & On-Device Physics
- **Importance-Sampling Determinism**: Verify rollout vs learner `max |logp_new - logp_old| < 0.01` (disable aggressive 10-bit HF32 / reduced-precision matmul modes if they break IEEE-FP32 log-prob consistency).
- **Multi-Card Visual Stability (L4)**: Verify cross-rank **`SyncBatchNorm`** statistics sync and **FP32** stability; achieve **`≥ 90%`** weak scaling efficiency across 8–16 accelerators under equal trajectory & update budgets.
- **If the backend also ships on-device physics**:
  - Open-loop free-link and oblique `Capsule-Box` contact error **`< 1 mm`** vs official C++ `mujoco.mj_step` Float64 (multi-box chain `< 10 mm`);
  - `≥ 1,000` control steps × `4,096` worlds with **`0 NaN / 0 Inf`**;
  - Report full 3-seed mean in official C++ Float64; never claim unverified real-robot transfer.

---

## 5. Required Evidence Bundle (`<backend>/results/<sku>/`)

Submit this minimal, reproducible evidence bundle with your qualification PR:
1. `env.txt`: exact `git rev-parse HEAD`, accelerator SKU & architecture code, driver/compiler/PyTorch versions, Release flags (`-O3 -DNDEBUG`);
2. `pytest_cpu.log`, `pytest_hw.log`, and root `python -m unittest discover -s tests` log;
3. `bench_b1024_pooled.json` (3 fresh processes × 20 samples `pooled_60`) & `stability.json` (`B256`, `B1024`, `160×120`, 100 iters, `p5/p95`, `memory_flat=true`, `out_finite=true`);
4. `preview_rgb.png`, `preview_depth.png`, `preview_stats.json`, plus (L2+) real UE5 capsule `PSNR / Depth MAE` JSON against CUDA `main`;
5. (L3/L4+) Zero-shot parity JSON, multi-seed learning curves (peak & final), visual causality ablation (`Normal / Blind / Shuffled`), and max `old_logprob` drift receipt.
