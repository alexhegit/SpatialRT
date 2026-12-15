# PR #7 review evidence (MI300X / gfx942)

Maintainer checklist from @xkqin's PR #7 review comment (2026-12-15).

This host has **AMD Instinct MI300X VF** (`gfx942`). MI200/MI210 (`gfx90a`) remains covered by the original PR Release numbers; this package answers the review items on available Instinct hardware and the code changes that make MI200/MI300X selection automatic.

## Environment

- Base tip: `66d103824a9e054a258305372de91e84e571a82e` (`fix(rocm): build HIP backend in release mode`)
- Follow-up commits on this branch add MI300X/Torch hipify-v2 compatibility, test isolation under `rocm_hip/tests/`, and review evidence
- PyTorch: `2.14.1+rocm7.2` / HIP `7.2.53211`
- Toolchain: `/opt/rocm/core-10.2`, `CMAKE_BUILD_TYPE=Release`, `CMAKE_HIP_FLAGS_RELEASE=-O3 -DNDEBUG`
- Device: `AMD Instinct MI300X VF` (see `env.txt`)

## 1. Isolate ROCm tests

- Moved `tests/test_rocm_hip_*.py` + fixture → `rocm_hip/tests/`
- Lazy `fcntl` import inside `ensure_spatialrt_hip_lib()` so importing the helper module is Windows-safe
- Root `python -m unittest discover -s tests` no longer collects ROCm pytest modules

## 2. Release hardware pytest log

- `pytest_mi300x_vv.log`: **7 passed** (`rocm_hip/tests/test_rocm_hip_mi210.py -vv`)
- CPU contracts/build: **24 passed** (`rocm_hip/tests/test_rocm_hip_{contract,build}.py`)

## 3. Visual sanity (RGB + Depth)

- `preview_rgb.png` / `preview_depth.png` (+ `*_x4.png` nearest upscale)
- Stats in `preview_stats.json` (depth meters): min / mean / max = `0.999 / 3.206 / 4.000`
- RGB preview uses 12 distinct per-link colors over a flat capsule background
- Please visually confirm orientation / shading / depth scale against the CUDA reference

## 4. Stability & non-square

From `stability.json` (100 iters). This run used `SPATIALRT_HIP_QUALIFICATION=1` (instrumentation on), so it is slightly pessimistic vs a production build.

| Case | median ms | FPS | mem flat |
|---|---:|---:|:---:|
| B256 / 128×128 | 0.583 | 439,311 | yes |
| B1024 / 128×128 | 2.196 | 466,362 | yes |
| B1024 / 160×120 | 2.218 | 461,788 | yes |

Production (non-qualification) B1024 / 128×128 / 12-link proxy on the same MI300X: median **2.204 ms**, **464,643 FPS** (~3.9× the MI210 Release anchor of 8.685 ms / 117,905 FPS).
