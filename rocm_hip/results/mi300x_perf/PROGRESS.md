# MI300X Mode-B performance progress

Host: DOPi / MI300X VF (`gfx942`)  
Branch: `perf/mi300x-modeb-opt` (onto upstream `main` after PR #7 merge)  
Fixture: B1024 / 128² / 12-link / P16·S192 / Release / GPU-event median

## Scoreboard

| Gate / milestone | ms/B1024 | FPS | Notes |
|---|---:|---:|---|
| PR #7 stock (`28400f3`) | 2.204 | **464,610** | merge-line baseline |
| Night-2 best | 0.778 | **1,315,899** | |
| Night-3 best | 0.688 | **1,487,967** | |
| Night-4 best | 0.674 | **1,519,436** | shared seed UV |
| Night-5 mid | 0.544 | **1,882,976** | NN final + primary early-out |
| Night-5 best (pre-rebase) | 0.497 | **2,058,983** | before upstream shared-edge |
| **PR tip (rebased)** | **0.511** | **2,004,059** | night-5 + `48218af` vertex-anchored edges |
| vs 4090 public (850K) | — | **~2.36×** | **T4 (2×4090) PASS** |
| vs PR #7 stock | — | **~4.31×** | |

Hardware pytest after rebase: **32/32** (`pytest_pr_rebased.txt`).

## Quality (night-5 vs PR #7 stock `28400f3`)

Same-host MI300X A/B (`quality_ab_rgbd.py`) on pre-rebase night-5.

| Fixture | RGB PSNR | RGB MAE | Depth MAE | Depth max\|Δ\| | Notes |
|---|---:|---:|---:|---:|---|
| Constant preview | **99.0 dB** | **0** | ~0 | 0.002 m (1 px) | uint8 PNG bit-identical to stock review previews |
| Textured capsule | **51.87 dB** | 0.0020 | 2.7 mm | 11.7 mm | Expected: NN final vs stock bilin; structure intact |

Gates: analytic constant-sphere oracle + shared-edge no-crack **PASS**.  
Artifacts: `quality_night5/` (`vs_stock_fp16.json`, board / side-by-side / flicker).

## Night-5 changelog

Target T4: **≥1.70M** (~2× 850K public proxy).

1. **NN final RGB+depth** (drop bilin final) — ~1.52M→~1.88M.
2. **Primary-dominant early-out** (`pw0>0.72 && err<0.012`).
3. **1×NN refine only on primary probe** (`k==0`); secondary/tertiary seed+NN final.
4. **`s_inv_focal` broadcast** (mul vs div on pixel rays).
5. Rebased onto `main` retaining maintainer **vertex-anchored shared-edge** (`cx`/`cy`, no `e0c`/`e1c`).

### Rejected

| Change | Result | Action |
|---|---|---|
| 0×NN all probes | oracle fail | reverted |
| Wider primary skip | flat | kept 0.72/0.012 |
| bg/dyn kernel split | −6% (night-4) | rejected |

## Artifacts

- `bench_pr_rebased.json` — **~2.00M FPS** on current tip
- `bench_morning_ready_night5.json` — pre-rebase leave-warm ~2.06M
- `quality_night5/` — pytest + stock A/B + visuals
- hip md5 (PR tip): `985d8306c094ef04f2877aeba98c263c`
