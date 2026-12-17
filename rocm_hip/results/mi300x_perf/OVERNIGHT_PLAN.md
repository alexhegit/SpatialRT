# MI300X Mode-B overnight optimization plan

Date: 2026-12-15 night → 2026-12-16 morning  
Host: DOPi / AMD Instinct MI300X VF (`gfx942`)  
Baseline fixture: B1024 / 128×128 / 12-link box-chain (96V/144T) / P16·S192 / Release  
Reference: `llm-wiki/my-projects/spatialrt-rocm/mi210-performance-roadmap-2026-12-15.md`

## Hardware context

| GPU | CU | Peak BW | Same-proxy FPS (known) |
|---|---:|---:|---:|
| MI210 | 104 | 1.6 TB/s | 117,905 (PR #7 Release) |
| MI300X | 304 | 5.3 TB/s | **464,643** (current baseline) |
| RTX 4090 (CUDA v4, public, not H2H) | — | — | ~850K–930K |

MI210 profiling showed the path is **instruction/resource limited**, not HBM (~1% of peak BW). Same should hold on MI300X; more CUs help, but the kernel still needs occupancy + fewer VALU ops.

## Targets (same proxy, GPU-event median)

| Gate | Latency / B1024 | FPS | vs current |
|---|---:|---:|---:|
| **Baseline (measured)** | 2.204 ms | 464,643 | 1.00× |
| **T1 overnight (must)** | ≤1.55 ms | **≥660K** | ≥1.42× |
| **T2 stretch** | ≤1.20 ms | **≥850K** | ≥1.83× ≈ 4090 public band |
| **T3 aspirational** | ≤1.00 ms | **≥1.02M** | ≥2.20× |
| **T4 (night-5+)** | ≤0.602 ms | **≥1.70M** | **~2× 4090 public (850K)** |

T2 closed the 4090 public band; T4 aims at **2×** that proxy. Not claimed as strict H2H.

## Phases (from MI210 roadmap, executed on gfx942)

1. **A — resource compression**: scalarize top-3 probe arrays (kill ~24 KiB phantom LDS); compact camera shared record; packed stores if safe.
2. **B — tracing algebra / sampling reuse**: precompute `eye-probe`, FMA updates, cache probe bases, single UV map for RGB+depth.
3. **C — reduce tracing work**: NN then bilin staging; wave64-uniform early exit only with measured histograms.
4. **D — tile grouping**: probe select once per camera/group.
5. **E — format/texture** (only if needed): HIP image objects, dynamic tile-list/`uint16`.

Hard gates every change: contract + MI300X hardware pytest (shared-edge, analytic oracle, B1025), Scratch=0, no FPS regression >2%.

## Progress log

See `PROGRESS.md`.

- Night-1: T1/T2/T3 PASS — **1.124M FPS** (Phase A–D + tertiary skip).
- Night-2: **1.317M FPS** / 0.777 ms (face-local bases, 2×NN trace, half2 stores, tb=2560); pytest 7/7.
- Night-3: **1.488M FPS** / 0.688 ms (1×NN, mode/shadow template, scratch=0, tb=4608); pytest 32/32.
- Night-4: **1.519M FPS** / 0.674 ms (shared seed cubemap UV). Kernel split rejected (−6%).
- Night-5: **2.059M FPS** / 0.497 ms — **T4 PASS (~2.42× 4090 public)**. NN final + primary early-out + primary-only 1×NN refine + `inv_focal`. pytest 32/32. Production lib left warm on DOPi.
