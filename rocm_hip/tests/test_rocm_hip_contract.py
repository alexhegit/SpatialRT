# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only contracts for the standalone ROCm/HIP Mode-B backend."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROCM = Path(__file__).resolve().parents[1]


def _text(relative: str) -> str:
    return (ROCM / relative).read_text(encoding="utf-8")


def test_explicit_import_is_lazy_and_does_not_load_torch() -> None:
    sys.modules.pop("rocm_hip", None)
    before = "torch" in sys.modules
    module = importlib.import_module("rocm_hip")
    assert ("torch" in sys.modules) == before
    assert module.SplitSpaceHipSensor.__name__ == "SplitSpaceHipSensor"
    assert callable(module.ensure_spatialrt_hip_lib)


def test_backend_is_mode_b_only_and_pins_v4_provenance_without_parity_claim() -> None:
    header = _text("csrc/splitspace_kernels_hip.h")
    kernel = _text("csrc/splitspace_kernels_hip.hip")
    assert "SpatialRTRenderLightFieldBatchDesc" in header
    assert "spatialrt_hip_render_lightfield_batch_checked" in header
    assert "render_gbuffer" not in header
    assert "render_gbuffer" not in kernel
    assert "VisualDR" not in header
    assert "ESDF" not in header
    assert "[N_cams, H, W, 4]" in header
    for text in (header, kernel):
        assert "80c1dbc" in text
        assert "d7537b38dc45fde01c1535ef83dd4ae1a45aa029" in text
        assert "03262062e92ffb6be0829a74b6ed9c3f514a040a55af117d941b11cd5aefdf72" in text
    assert "tensor/coordinate contract" in header
    assert "algorithm" in header
    assert "high-level Isaac" in header
    assert "performance" in header


def test_build_is_portable_and_dependency_minimal() -> None:
    cmake = _text("CMakeLists.txt")
    setup = _text("setup.py")
    assert "CMAKE_HIP_ARCHITECTURES" in cmake
    assert "PYTORCH_ROCM_ARCH" in setup
    for forbidden in ("gfx90a", "rocblas", "OpenSSL", "/opt/spatialrt"):
        assert forbidden not in cmake
        assert forbidden not in setup


def test_torch_adapter_preserves_mi300x_hipify_v2_and_legacy_rocm_abis() -> None:
    adapter = _text("csrc/torch_adapter.cpp")
    selector = (
        "#if TORCH_VERSION_MAJOR > 2 || \\\n"
        "    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 14)"
    )
    guard_branch = f"""{selector}
using HIPGuard = c10::cuda::CUDAGuard;
using HIPStream = c10::cuda::CUDAStream;
#else
using HIPGuard = c10::hip::HIPGuard;
using HIPStream = c10::hip::HIPStream;
#endif"""
    allocator_branch = f"""{selector}
    c10::cuda::CUDACachingAllocator::recordStream(t.storage().data_ptr(), stream);
#else
    c10::hip::HIPCachingAllocator::recordStream(t.storage().data_ptr(), stream);
#endif"""
    assert guard_branch in adapter
    assert allocator_branch in adapter


def test_native_and_package_versions_are_consistently_v0_1_0() -> None:
    header = _text("csrc/splitspace_kernels_hip.h")
    kernel = _text("csrc/splitspace_kernels_hip.hip")
    adapter = _text("csrc/torch_adapter.cpp")
    setup = _text("setup.py")
    assert "0x000100 == v0.1.0" in header
    assert "return 0x000100;" in kernel
    assert 'm.def("kernel_version", &spatialrt_hip_kernel_version' in adapter
    assert 'version="0.1.0"' in setup


def test_qualification_instrumentation_is_opt_in() -> None:
    setup = _text("setup.py")
    adapter = _text("csrc/torch_adapter.cpp")
    assert 'os.environ.get("SPATIALRT_HIP_QUALIFICATION", "0") == "1"' in setup
    assert "SPATIALRT_QUALIFICATION_INSTRUMENTATION" in setup
    assert "define_macros=qualification_macros" in setup
    for stage in ("guard", "current_stream", "pointer_extraction", "native_checked_dispatch"):
        assert stage in adapter
    assert adapter.count("#if defined(SPATIALRT_QUALIFICATION_INSTRUMENTATION)") >= 3


def test_checked_descriptor_and_torch_adapter_are_fail_closed() -> None:
    kernel = _text("csrc/splitspace_kernels_hip.hip")
    adapter = _text("csrc/torch_adapter.cpp")
    assert "d->N_cams > 1024" in kernel
    assert "d->mode != 1" in kernel
    assert "spatialrt_checked_mul" in kernel
    assert "hipErrorInvalidValue" in kernel
    assert kernel.index("d->N_cams > 1024") < kernel.index("spatialrt_hip_render_lightfield_batch(", kernel.index("spatialrt_hip_render_lightfield_batch_checked"))
    assert "N >= 1 && N <= 1024" in adapter
    validation = adapter.index("N >= 1 && N <= 1024")
    for marker in ("HIPGuard guard", "getCurrentHIPStream", ".data_ptr<", "record(tensor, stream)"):
        assert validation < adapter.index(marker)
    out_start = adapter.index("Tensor render_lightfield_rgbd_out_trusted(")
    out_end = adapter.index("}  // namespace", out_start)
    out_body = adapter[out_start:out_end]
    assert "render_lightfield_rgbd_trusted" not in adapter
    assert out_body.count("spatialrt_hip_render_lightfield_batch_checked(&d)") == 1
    assert "torch::empty" not in out_body
    assert "record(tensor, stream)" in out_body
    assert "Synchronize" not in out_body
    assert "Memcpy" not in out_body


def test_workspace_shapes_fail_closed_before_allocation() -> None:
    from rocm_hip import SplitSpaceHipSensor

    assert SplitSpaceHipSensor.workspace_shapes(32, 16, 16, 3)["out"] == (32, 16, 16, 4)
    # 2^28 pixels / 2^20 tiles: B1024 at 512² is the supported top edge.
    max_shapes = SplitSpaceHipSensor.workspace_shapes(1024, 512, 512, 3)
    assert max_shapes["tile_counts"] == (1048576,)
    assert max_shapes["tile_lists"] == (1048576 * 4096,)
    for args in (
        (1025, 16, 16, 3),
        (1, 0, 16, 3),
        (1, 16, 2049, 3),
        (1, 16, 16, -1),
        (1024, 1024, 1024, 3),  # 2^30 pixels > 2^28
    ):
        try:
            SplitSpaceHipSensor.workspace_shapes(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"workspace_shapes accepted invalid arguments: {args}")


def test_readme_has_bounded_support_matrix_and_limitations() -> None:
    readme = _text("README.md")
    for required in (
        "Mode-B", "MI210", "MI300X", "B1024", "B1025", "VisualDR", "ESDF", "Mode-A",
        "current stream", "submitted, not completed", "CMAKE_HIP_ARCHITECTURES",
        "PYTORCH_ROCM_ARCH",
        "qualification-only",
        "80c1dbc",
        "d7537b38dc45fde01c1535ef83dd4ae1a45aa029",
        "03262062e92ffb6be0829a74b6ed9c3f514a040a55af117d941b11cd5aefdf72",
        "Euler",
        "nadir",
        "high-level Isaac",
        "dynamic tile-list",
        "scratch chunking",
        "rocm_hip/tests/",
    ):
        assert required in readme
    assert "all AMD" not in readme
    assert "CUDA-equivalent" not in readme
    assert "preserves the current" not in readme


def test_shared_tri_uses_vertex_anchored_local_coordinates_and_sku_table() -> None:
    kernel = _text("csrc/splitspace_kernels_hip.hip")
    assert "float dx = sample_x - t.cx;" in kernel
    assert "float dy = sample_y - t.cy;" in kernel
    assert "e0c" not in kernel
    assert "e1c" not in kernel

    sys.path.insert(0, str(ROCM / "tests"))
    try:
        import rocm_hip_fixture

        assert rocm_hip_fixture.resolve_hip_target("AMD Instinct MI210") == ("MI210", "gfx90a")
        assert rocm_hip_fixture.resolve_hip_target("AMD Instinct MI250X") == ("MI250X", "gfx90a")
        assert rocm_hip_fixture.resolve_hip_target("AMD Instinct MI300X VF") == ("MI300X", "gfx942")
        assert rocm_hip_fixture.resolve_hip_target("AMD Instinct MI300A") == ("MI300A", "gfx942")
        assert rocm_hip_fixture.resolve_hip_target("AMD Instinct MI325X") == ("MI325X", "gfx942")
        assert rocm_hip_fixture.resolve_hip_target("AMD Radeon RX 7900 XTX") == (
            "Radeon RX 7900",
            "gfx1100",
        )
    finally:
        sys.path.remove(str(ROCM / "tests"))
