Same-HEAD MI300X rebind for `28400f383ffee4aa33267f81dda06679547587c7` (as requested after the MI210 legacy-PyTorch adapter landing).

### Correctness on exact HEAD
- CPU contract/build: **25/25 passed** (`pytest_cpu_28400f3.log`; includes the new version-gate contract)
- Hardware matrix on MI300X VF / `gfx942`: **7/7 passed** (`pytest_mi300x_vv_28400f3.log`)
- Torch `2.14.1+rocm7.2` takes the primary `c10::cuda::*` hipify-v2 branch (unchanged vs `a75c992` for this stack)

### Production B1024 / 128×128 / 12-link (3 fresh processes, pooled 60 samples)
- **2.2040 ms / 464,610 FPS** (`bench_b1024_pooled_28400f3.json`)
- Matches the prior MI300X `a75c992` anchor (2.204 ms) within noise — no adapter-side regression on ≥2.14

### Stability / memory / non-square (production, 100 iters)
| Case | median | FPS | mem flat |
|---|---:|---:|:---:|
| B256 / 128×128 | 0.5835 ms | 438,722 | yes |
| B1024 / 128×128 | 2.2039 ms | 464,626 | yes |
| B1024 / 160×120 | 2.1689 ms | 472,124 | yes |

### Cross-SKU note
Using the MI210 **controlled** same-HEAD anchor from the follow-up comment (`10.138 ms` / 101,006 FPS), this MI300X tip is ~**4.60×** on the shared proxy. The older published MI210 `8.685 ms / 117,905 FPS` stays a historical/card-state reference only.

Evidence package: `rocm_hip/results/pr7_review_mi300x/` (`SUMMARY.md`, `env_28400f3.txt`, benches, stability, pytest logs).
