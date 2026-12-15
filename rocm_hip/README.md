# SpatialRT standalone ROCm/HIP Mode-B backend

This directory is an isolated, explicit-import ROCm/HIP backend for SpatialRT's **Mode-B spherical light-field plus dynamic articulated mesh** path. It does not change `SplitSpaceSensor`, the default CUDA build, dispatch, or top-level `import spatialrt` behavior.

This branch is based on upstream `80c1dbc`. Its compatibility reference is CUDA v4 commit `d7537b38dc45fde01c1535ef83dd4ae1a45aa029`; the authoritative `csrc/splitspace_kernels.cu` SHA-256 is `03262062e92ffb6be0829a74b6ed9c3f514a040a55af117d941b11cd5aefdf72`. Compatibility is deliberately limited to the raw Mode-B Scene Capsule tensor/coordinate contract: probe positions/radii and camera/link poses use the left-handed-centimeter kernel contract; cameras are `[N,6]`, link poses are `[N_worlds,L,7]`, and output is device-resident FP16 RGB-D `[N,H,W,4]`. The HIP implementation is **not** the CUDA v4 algorithm, high-level Isaac API, or a performance-equivalent implementation.

The HIP entry point consumes preconverted camera Euler tensors `[x,y,z,pitch,yaw,roll]`; it does not perform CUDA v4's fused high-level Isaac state preparation. Callers must do that conversion before dispatch. This Euler interface retains the usual nadir/gimbal limitation, so CUDA v4's zero-nadir-gimbal-lock claim does not apply here.

## Bounded support matrix

| Path | Status |
|---|---|
| Mode-B raw spherical Scene Capsule | Supported |
| Dynamic articulated triangle mesh | Supported |
| PyTorch ROCm current stream | Supported |
| Reusable caller-owned output/workspaces | Supported |
| Physical B1/B32/B256/B1024 | Qualified on MI200-series / MI210 (`gfx90a`) and MI300X (`gfx942`) |
| Mode-A GBuffer | Not included |
| VisualDR / sensor DR | Not included |
| ESDF | Not included |
| CUDA texture-accelerated capsule sampling | Not exposed; raw capsule fallback only |
| Other AMD architectures beyond MI200/MI300X | Untested |

This first backend makes no broad AMD support, production-readiness, CUDA v4 algorithm equivalence, high-level API equivalence, or CUDA feature/performance parity claim.

## Prerequisites

- Linux with ROCm/HIP and CMake >= 3.21
- A ROCm build of PyTorch
- A C++20 host compiler accepted by the installed PyTorch headers

Do not mix CUDA and ROCm libraries in `LD_LIBRARY_PATH`.

## Build and install

Choose the architecture explicitly; no accelerator is hard-coded:

```bash
cd rocm_hip
export CMAKE_HIP_ARCHITECTURES=gfx942       # MI300X; use gfx90a for MI210
export PYTORCH_ROCM_ARCH="$CMAKE_HIP_ARCHITECTURES"
cmake -S . -B build \
  -DCMAKE_HIP_ARCHITECTURES="$CMAKE_HIP_ARCHITECTURES" \
  -DCMAKE_INSTALL_PREFIX="$PWD"
cmake --build build --target install -j
python setup.py build_ext --inplace
```

Or use the JIT-style helper after setting one of the architecture variables:

```python
from rocm_hip import ensure_spatialrt_hip_lib
ensure_spatialrt_hip_lib()
```

`ensure_spatialrt_hip_lib()` imports torch and invokes the toolchain only when explicitly called. Merely importing `spatialrt` or `rocm_hip` does not probe ROCm.

## Python API

```python
from rocm_hip import SplitSpaceHipSensor

sensor = SplitSpaceHipSensor()
shapes = sensor.workspace_shapes(n=32, height=64, width=64, vertices=3)
# Allocate reusable `out` (float16), `cam_scratch`/`pv_scratch` (uint8),
# and `tile_counts`/`tile_lists` (int32) once, then pass them to render_out.
out = sensor.render_out(
    v_pos, v_nrm, v_col, v_link, tris,
    probes_pos_cm, probes_rgb_u8, probes_rad_cm,
    link_poses_lh_cm_xyzw, cameras_lh_cm_deg,
    out, cam_scratch, pv_scratch, tile_counts, tile_lists,
    cams_per_world=1,
)
```

The operator dispatches exactly one checked physical batch for `1 <= N <= 1024`. A successful operator return means **submitted, not completed**; asynchronous HIP faults surface at a later synchronization. It uses the caller's current stream, performs no global synchronization or host copy, and records all input/output/workspace storage on that stream.

Device-resident indices and values are trusted. Dtype, device, rank, shape, contiguity, capacity, alignment, mutable overlap, finite scalar, and aggregate overflow limits are checked before pointer extraction or device work. B1025 is rejected before allocation, pointer extraction, stream lookup, guard installation, or native dispatch.

## Tests

CPU-only contracts:

```bash
python -m pytest rocm_hip/tests/test_rocm_hip_contract.py -q
```

Instinct build and runtime matrix (auto-selects `gfx90a` on MI200/MI210 or `gfx942` on MI300X).
ROCm tests live under `rocm_hip/tests/` so root `unittest discover -s tests` stays Windows-safe:

```bash
ROCR_VISIBLE_DEVICES=0 python -m pytest rocm_hip/tests/test_rocm_hip_mi210.py -q
```

The hardware test covers build/import/smoke, B1/B32/B256/B1024, exact physical-B1024 equality with concatenated 4x physical-B256 through the same HIP implementation, B1025 pre-device rejection, current-stream ordering/lifetime, reusable pointers, a two-triangle shared-edge no-crack fixture, and finite FP16 `[N,H,W,4]` output. A separate analytic constant-sphere center-ray test checks one explicit nonidentity-camera RGB-D value without using the HIP implementation to generate expected output. The decomposition equality is an isolation check, not an independent renderer oracle.

Setting `SPATIALRT_HIP_QUALIFICATION=1` before building the adapter enables
qualification-only private stage counters used by these tests. Default builds contain
no counters or hooks; they are not public API.

## Known limitations

- Qualified on MI200-series/MI210 (`gfx90a`) and MI300X (`gfx942`) with the recorded local ROCm/PyTorch stacks.
- Hardware evidence for the latest review cycle was collected on one MI300X; MI210 Release numbers remain those reported in the PR description.
- Only Mode-B is public. Mode-A, VisualDR, ESDF, RGB8, and optional PBR/scene runtime are outside this backend.
- No CUDA texture-object acceleration; raw probe RGB is read directly.
- Device tensor contents are trusted and are not semantically scanned.
- `P`, `S`, geometry, image, pixel, tile, and physical batch limits are intentionally bounded and fail closed.
- ABI `0x000100`, `N <= 1024`, and the fixed `4096 x int32` per-tile workspace remain unchanged in this first PR. A dynamic tile-list/`uint16` workspace and native scratch chunking are follow-up performance PRs, not part of this correctness/provenance change.
