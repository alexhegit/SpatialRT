# MI300X Mode-B Performance & Qualification Summary

Host: AMD Instinct MI300X VF (`gfx942`, 304 CUs)  
ROCm / PyTorch: HIP `7.2.53211`, PyTorch `2.14.1+rocm7.2`, Release (`-O3 -DNDEBUG`)  
Fixture: `B1024 / 128×128 / 12-link / P16·S192` unless noted

## Summary of Changes (Addressing PR #11 Review)

1. **Restored CUDA `v4` multi-step parallax convergence & 4-tap bilinear final RGB-D**:
   - `trace_single_probe` runs `2×NN` coarse steps + `3×bilin` refinement steps with wave-uniform `__all(fabsf(t_next - t) < 0.05f)` early exit after `it >= 2`, followed by `sample_probe_rgb_bilin_face` (if converged) or `sample_probe_rgbd_bilin_face` (4-tap edge-preserving bilinear final RGB-D). Removed dead code.
2. **Wave-uniform conservative probe early-exit**:
   - Replaced per-pixel `s_pw[0] > 0.72` shortcut with CUDA `v4`'s wave-uniform thresholds (`k == 1: s_p0_los && s_pw[1] < 0.005f && __all(best_err < 0.006f)`; `k == 2: s_p0_los && s_pw[2] < 0.08f && __all(best_err < 0.006f)`).
3. **4-byte `__half2` output alignment enforcement**:
   - Upgraded `out_frames` alignment check to `alignof(__half2)` (`4` bytes) in both `spatialrt_hip_render_lightfield_batch_checked` and `torch_adapter.cpp`.
   - Added hardware test `test_odd_offset_fp16_output_rejected_before_device_work`.
4. **Eliminated per-dispatch `getenv` & hardcoded `target_blocks = 4608`**:
   - Cached optional `SPATIALRT_HIP_TARGET_BLOCKS` override once; default target blocks are derived from cached device `multiProcessorCount * 15` (`4560` on MI300X 304 CUs, `1560` on MI210 104 CUs).

## 3-Process Pooled Throughput (`bench_b1024_pooled.json`)

3 fresh processes × (5 warmups + 20 HIP-event timed iters), Release non-qualification path:

| Run | median ms | aggregate FPS |
|---|---:|---:|
| Run 1 | 1.1044 | 927,191 |
| Run 2 | 1.1033 | 928,112 |
| Run 3 | 1.1045 | 927,084 |
| **Pooled (60 samples)** | **1.1040** | **927,536** |
| PR #7 stock (`28400f3`) | 2.2040 | 464,610 |
| **Speedup vs PR #7 stock** | — | **~2.00×** |

## 100-Iteration Stability & Non-Square Matrix (`stability.json`)

| Case | median ms | p5–p95 ms | min–max ms | FPS | `mem_flat` | `out_finite` |
|---|---:|---:|---:|---:|:---:|:---:|
| B256 / 128×128 | 0.5309 | 0.5259–0.5473 | 0.5251–0.5606 | 482,225 | true | true |
| B1024 / 128×128 | 1.1011 | 1.0903–1.1124 | 1.0842–1.1195 | 929,939 | true | true |
| B1024 / 120×160 | 1.3768 | 1.3628–1.3930 | 1.3536–1.4068 | 743,767 | true | true |

## Real UE5 Capsule Parity vs PR #7 Stock (`ue5_parity/ue5_parity_report.json`)

Evaluated on `ue5_mansion_robolab_workcell_capsule.npz` (`P=42, S=128`) and `Canyon_S1_Financial.npz` (`P=48, S=256`) across 16 off-probe 6-DoF views + 16 continuous probe-handoff views (`128×128`):

| Capsule | Split | Mean RGB PSNR | Min RGB PSNR | Pixels ≤ 2/255 | Depth median \|Δ\| | Depth MAE |
|---|---|---:|---:|---:|---:|---:|
| Workcell (`P=42, S=128`) | Off-probe (16) | **45.20 dB** | 33.91 dB | 96.51% | 0.00 mm | 214.8 mm* |
| Workcell (`P=42, S=128`) | Handoff (16) | **51.61 dB** | 42.88 dB | **98.95%** | 0.00 mm | 79.4 mm* |
| Workcell (`P=42, S=128`) | All (32) | **48.40 dB** | 33.91 dB | 97.73% | 0.00 mm | 147.1 mm* |
| Canyon (`P=48, S=256`) | Off-probe (16) | **57.19 dB** | 52.35 dB | **99.19%** | 0.00 mm | 4030 mm* |
| Canyon (`P=48, S=256`) | Handoff (16) | **62.92 dB** | 56.70 dB | **99.80%** | 0.00 mm | 6390 mm* |

\*Note: Reference here is PR #7 stock (`5×bilin`), whereas this PR matches CUDA `v4` (`2×NN + 3×bilin`). Depth median error is `0.000 mm` on both capsules (`p95 = 3.91 mm` on workcell), with tail MAE driven by sparse silhouette/skybox pixels (up to `71 m` on workcell, `787 m` on canyon). Side-by-side visuals: `ue5_parity/ue5_workcell_side_by_side.png`, `ue5_parity/ue5_canyon_side_by_side.png`.

## Correctness Logs

- CPU contract & build suite: **25/25 passed** (`pytest_cpu_vv.log`)
- MI300X hardware matrix: **8/8 passed** (`pytest_mi300x_vv.log`, including odd-offset FP16 alignment rejection)
- MI210 (`gfx90a`): no MI210 host accessible from this environment; `target_blocks` now scales automatically with `multiProcessorCount * 15` (`1560` on MI210 vs `4560` on MI300X).
