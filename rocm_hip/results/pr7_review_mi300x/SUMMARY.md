# PR #7 review evidence (MI300X / gfx942)

Maintainer checklist from @xkqin's PR #7 review comment (2026-12-15), plus same-HEAD rebind after the MI210 legacy-PyTorch adapter commit.

## Bound commit

**Exact PR HEAD:** `28400f383ffee4aa33267f81dda06679547587c7`  
(`fix(rocm): preserve legacy PyTorch HIP APIs`)

This package re-qualifies MI300X on that commit so MI210 and MI300X records bind the same tip. The `>=2.14` hipify-v2 branch is the primary path here; the `<2.14` `c10::hip::*` fallback is for the MI210 container stack and is not exercised on this host.

## Environment

- PyTorch: `2.14.1+rocm7.2` / HIP `7.2.53211`
- Toolchain: `/opt/rocm/core-10.2`, `CMAKE_BUILD_TYPE=Release`, `CMAKE_HIP_FLAGS_RELEASE=-O3 -DNDEBUG`
- Device: `AMD Instinct MI300X VF` / `gfx942` (see `env_28400f3.txt`)
- Production path: `SPATIALRT_HIP_QUALIFICATION=0` (no instrumentation)

## Correctness

| Suite | Result | Log |
|---|---|---|
| CPU contract + build | **25 passed** | `pytest_cpu_28400f3.log` |
| Hardware matrix (`test_rocm_hip_mi210.py -vv`) | **7 passed** | `pytest_mi300x_vv_28400f3.log` |

## Production B1024 / 128×128 / 12-link proxy

Three fresh-process runs (5 warmups + 20 HIP-event samples), same fixture as the MI210 controlled rebind:

| Run | median latency | aggregate FPS |
|---|---:|---:|
| 1 | 2.2037 ms | 464,673 |
| 2 | 2.2040 ms | 464,616 |
| 3 | 2.2043 ms | 464,549 |
| **pooled 60 samples** | **2.2040 ms** | **464,610** |

Pooled range: `2.1988–2.2283 ms`. See `bench_b1024_pooled_28400f3.json`.

Vs prior MI300X anchor on `a75c992` (2.204 ms / 464,643 FPS): **no observable change** (adapter is source-equivalent on Torch ≥2.14).

Vs MI210 controlled same-HEAD anchor (`10.138 ms` / 101,006 FPS from the MI210 follow-up comment): **~4.60×** on this proxy.  
(The older published MI210 `8.685 ms / 117,905 FPS` remains a historical/card-state reference, not the controlled A/B baseline.)

## Stability & non-square (production, 100 iters)

From `stability_28400f3.json`:

| Case | median | p5–p95 | aggregate FPS | `memory_allocated` |
|---|---:|---:|---:|:---:|
| B256 / 128×128 | 0.5835 ms | 0.5797–0.5874 | 438,722 | flat |
| B1024 / 128×128 | 2.2039 ms | 2.1999–2.2075 | 464,626 | flat |
| B1024 / 160×120 | 2.1689 ms | 2.1625–2.1761 | 472,124 | flat |

All outputs finite.

## Earlier review artifacts (still valid context)

Visual RGB/Depth previews and the original checklist responses under this directory (`preview_*.png`, prior `stability.json` with QUAL=1) were collected on the MI300X review path leading into this tip. The numbers above supersede prior production FPS claims for **HEAD=`28400f3`**.
