// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <torch/version.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPCachingAllocator.h>
#include <c10/hip/HIPStream.h>
#include <splitspace_kernels_hip.h>

#include <array>
#if defined(SPATIALRT_QUALIFICATION_INSTRUMENTATION)
#include <atomic>
#endif
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace {
using torch::Tensor;

// PyTorch ROCm 2.14+ hipify-v2 keeps DeviceGuard/Stream/Allocator symbols
// under c10::cuda inside the c10/hip headers. Older ROCm releases expose the
// HIP-named symbols under c10::hip. Keep the MI300X hipify-v2 path primary and
// retain a source-compatible fallback for the qualified MI210 software stack.
#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 14)
using HIPGuard = c10::cuda::CUDAGuard;
using HIPStream = c10::cuda::CUDAStream;
#else
using HIPGuard = c10::hip::HIPGuard;
using HIPStream = c10::hip::HIPStream;
#endif

#if defined(SPATIALRT_QUALIFICATION_INSTRUMENTATION)
// Qualification-only counters. Production builds contain neither this state nor
// its increments and do not register the associated private hooks.
struct QualificationStageCounters {
    std::atomic<uint64_t> guard{0};
    std::atomic<uint64_t> current_stream{0};
    std::atomic<uint64_t> pointer_extraction{0};
    std::atomic<uint64_t> native_checked_dispatch{0};
};
QualificationStageCounters qualification_stage_counts;
#endif

constexpr int64_t kMaxProbeTexels = 100663296;

int64_t checked_nonnegative_mul(int64_t left, int64_t right,
                                const char* message) {
    TORCH_CHECK(left >= 0 && right >= 0 &&
                    (left == 0 || right <= std::numeric_limits<int64_t>::max() / left),
                message);
    return left * right;
}

struct LightfieldAggregates {
    int64_t probe_texels;
    int64_t total_pixels;
    int64_t tiles;
};

LightfieldAggregates require_lightfield_aggregate_bounds(
    int64_t P, int64_t S, int64_t N, int64_t height, int64_t width) {
    const int64_t side_texels = checked_nonnegative_mul(
        S, S, "aggregate checked ABI arithmetic overflow");
    const int64_t face_texels = checked_nonnegative_mul(
        side_texels, 6, "aggregate checked ABI arithmetic overflow");
    const int64_t probe_texels = checked_nonnegative_mul(
        face_texels, P, "aggregate checked ABI arithmetic overflow");
    const int64_t image_pixels = checked_nonnegative_mul(
        height, width, "aggregate checked ABI arithmetic overflow");
    const int64_t total_pixels = checked_nonnegative_mul(
        image_pixels, N, "aggregate checked ABI arithmetic overflow");
    const int64_t tiles_per_camera = checked_nonnegative_mul(
        (width + 15) / 16, (height + 15) / 16,
        "aggregate checked ABI arithmetic overflow");
    const int64_t tiles = checked_nonnegative_mul(
        tiles_per_camera, N, "aggregate checked ABI arithmetic overflow");
    TORCH_CHECK(probe_texels <= kMaxProbeTexels && total_pixels <= 268435456 &&
                    tiles <= SPATIALRT_MAX_LIGHTFIELD_TILES,
                "aggregate checked ABI bound exceeded");
    return {probe_texels, total_pixels, tiles};
}

void require_tensor(const Tensor& t, at::ScalarType dtype, int64_t rank,
                    const char* name, c10::Device device) {
    TORCH_CHECK(t.is_cuda(), name, " must be a ROCm device tensor");
    TORCH_CHECK(t.device() == device, name, " must be on the same ROCm device");
    TORCH_CHECK(t.scalar_type() == dtype, name, " has wrong dtype");
    TORCH_CHECK(t.dim() == rank, name, " has wrong rank");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(!t.requires_grad(), name, " must not require gradients");
}

void require_shape(const Tensor& t, std::initializer_list<int64_t> shape,
                   const char* name) {
    TORCH_CHECK(t.sizes() == at::IntArrayRef(shape), name, " has wrong shape");
}

struct TensorByteRange {
    uintptr_t begin;
    uintptr_t end;
};

size_t checked_size(int64_t value, const char* message) {
    TORCH_CHECK(value >= 0, message);
    const auto converted = static_cast<uint64_t>(value);
    TORCH_CHECK(converted <= std::numeric_limits<size_t>::max(), message);
    return static_cast<size_t>(converted);
}

size_t checked_size_mul(size_t left, size_t right, const char* message) {
    TORCH_CHECK(left == 0 || right <= std::numeric_limits<size_t>::max() / left,
                message);
    return left * right;
}

uintptr_t checked_pointer_add(uintptr_t base, size_t bytes,
                              const char* message) {
    TORCH_CHECK(bytes <= std::numeric_limits<uintptr_t>::max() - base, message);
    return base + bytes;
}

TensorByteRange checked_tensor_byte_range(const Tensor& tensor) {
    const size_t storage_bytes = tensor.storage().nbytes();
    const size_t storage_offset = checked_size(
        tensor.storage_offset(), "negative or unrepresentable storage offset");
    const size_t element_bytes = checked_size(
        tensor.element_size(), "negative or unrepresentable element size");
    const size_t offset_bytes = checked_size_mul(
        storage_offset, element_bytes, "storage offset byte overflow");
    const size_t tensor_bytes = tensor.nbytes();
    TORCH_CHECK(offset_bytes <= storage_bytes &&
                    tensor_bytes <= storage_bytes - offset_bytes,
                "storage capacity undersize");
    const auto storage_begin = reinterpret_cast<uintptr_t>(tensor.storage().data());
    const uintptr_t storage_end = checked_pointer_add(
        storage_begin, storage_bytes, "storage endpoint overflow");
    const uintptr_t begin = checked_pointer_add(
        storage_begin, offset_bytes, "tensor begin pointer overflow");
    const uintptr_t end = checked_pointer_add(
        begin, tensor_bytes, "tensor endpoint overflow");
    TORCH_CHECK(end <= storage_end, "tensor range exceeds storage range");
    return {begin, end};
}

bool byte_ranges_overlap(const TensorByteRange& left,
                         const TensorByteRange& right) {
    return left.begin < right.end && right.begin < left.end;
}

void record(const Tensor& t, const HIPStream& stream) {
#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 14)
    c10::cuda::CUDACachingAllocator::recordStream(t.storage().data_ptr(), stream);
#else
    c10::hip::HIPCachingAllocator::recordStream(t.storage().data_ptr(), stream);
#endif
}

Tensor render_lightfield_rgbd_out_trusted(
    const Tensor& v_pos, const Tensor& v_nrm, const Tensor& v_col,
    const Tensor& v_link, const Tensor& tris, const Tensor& probes_pos,
    const Tensor& probes_rgb, const Tensor& probes_rad, const Tensor& poses,
    const Tensor& cams, const Tensor& out, const Tensor& cam_scratch,
    const Tensor& pv_scratch, const Tensor& tile_counts, const Tensor& tile_lists,
    int64_t cams_per_world, double fov, double exposure,
    int64_t shadow_mode) {
    TORCH_CHECK(v_pos.is_cuda(), "v_pos must be a ROCm device tensor");
    const c10::Device device = v_pos.device();

    require_tensor(v_pos, at::kFloat, 2, "v_pos", device);
    require_tensor(v_nrm, at::kFloat, 2, "v_nrm", device);
    require_tensor(v_col, at::kFloat, 2, "v_col", device);
    require_tensor(v_link, at::kInt, 1, "v_link", device);
    require_tensor(tris, at::kInt, 2, "tris", device);
    require_tensor(probes_pos, at::kFloat, 2, "probes_pos", device);
    require_tensor(probes_rgb, at::kByte, 5, "probes_rgb", device);
    require_tensor(probes_rad, at::kFloat, 4, "probes_rad", device);
    require_tensor(poses, at::kFloat, 3, "poses", device);
    require_tensor(cams, at::kFloat, 2, "cams", device);

    require_tensor(out, at::kHalf, 4, "out", device);
    const int64_t height = out.size(1), width = out.size(2);
    const int64_t V = v_pos.size(0), T = tris.size(0);
    const int64_t P = probes_pos.size(0), S = probes_rad.size(2);
    const int64_t NW = poses.size(0), L = poses.size(1), N = cams.size(0);
    TORCH_CHECK(V <= 100000 && T <= 4096 && L <= 256,
                "geometry exceeds checked ABI bounds");
    TORCH_CHECK(P >= 1 && P <= 4096 && S >= 2 && S <= 2048,
                "light-field capsule exceeds checked ABI bounds");
    TORCH_CHECK(N >= 1 && N <= 1024, "batch exceeds checked ABI bounds");
    TORCH_CHECK(height >= 1 && height <= 2048 && width >= 1 && width <= 2048,
                "image exceeds checked ABI bounds");
    TORCH_CHECK(cams_per_world >= 1 && cams_per_world <= N &&
                N % cams_per_world == 0, "invalid cams_per_world relationship");
    TORCH_CHECK(NW == N / cams_per_world,
                "poses world count does not match cameras");
    const float fov_float = static_cast<float>(fov);
    TORCH_CHECK(std::isfinite(fov) && std::isfinite(fov_float) &&
                    fov_float > 0.0f && fov_float < 180.0f,
                "fov must be finite and in (0, 180) after float32 conversion");
    TORCH_CHECK(std::isfinite(exposure) && exposure >= 0.0 &&
                exposure <= std::numeric_limits<float>::max(),
                "exposure must be finite, nonnegative, and representable as float32");
    TORCH_CHECK(shadow_mode == 0 || shadow_mode == 1,
                "shadow_mode must be 0 or 1");
    const bool is_static = V == 0 && T == 0 && L == 0;
    const bool is_dynamic = V > 0 && T > 0 && L > 0;
    TORCH_CHECK(is_static || is_dynamic,
                "geometry must be fully static or fully dynamic");

    require_shape(v_pos, {V, 3}, "v_pos");
    require_shape(v_nrm, {V, 3}, "v_nrm");
    require_shape(v_col, {V, 4}, "v_col");
    require_shape(v_link, {V}, "v_link");
    require_shape(tris, {T, 3}, "tris");
    require_shape(probes_pos, {P, 3}, "probes_pos");
    require_shape(probes_rgb, {P, 6, S, S, 3}, "probes_rgb");
    require_shape(probes_rad, {P, 6, S, S}, "probes_rad");
    require_shape(poses, {NW, L, 7}, "poses");
    require_shape(cams, {N, 6}, "cams");

    const LightfieldAggregates aggregates = require_lightfield_aggregate_bounds(
        P, S, N, height, width);
    const int64_t tiles = aggregates.tiles;

    require_shape(out, {N, height, width, 4}, "out");
    require_tensor(cam_scratch, at::kByte, 1, "cam_scratch", device);
    require_tensor(pv_scratch, at::kByte, 1, "pv_scratch", device);
    require_tensor(tile_counts, at::kInt, 1, "tile_counts", device);
    require_tensor(tile_lists, at::kInt, 1, "tile_lists", device);
    TORCH_CHECK(cam_scratch.numel() >= N * static_cast<int64_t>(sizeof(SpatialRTCam)), "cam scratch undersize");
    TORCH_CHECK(pv_scratch.numel() >= N * V * static_cast<int64_t>(sizeof(SpatialRTProjVert)), "projected scratch undersize");
    TORCH_CHECK(tile_counts.numel() >= tiles, "tile counts undersize");
    TORCH_CHECK(tile_lists.numel() >= (is_dynamic ? tiles * SPATIALRT_MAX_TILE_TRIS : 0), "tile lists undersize");
    const std::array<Tensor, 15> validated = {
        v_pos, v_nrm, v_col, v_link, tris, probes_pos, probes_rgb, probes_rad,
        poses, cams, out, cam_scratch, pv_scratch, tile_counts, tile_lists};
    // Storage metadata only: no Tensor data_ptr, stream or device work until
    // all capacities, checked half-open ranges, alignments and mutable overlap
    // rules have passed. Read-only inputs may alias; output and four workspaces
    // are mutable and may overlap neither an input nor one another.
    const std::array<size_t, 15> alignment = {4,4,4,4,4,4,1,4,4,4,4,
        alignof(SpatialRTCam), alignof(SpatialRTProjVert),4,4};
    std::array<TensorByteRange, 15> ranges{};
    for (size_t i = 0; i < validated.size(); ++i) {
        const auto& t = validated[i];
        ranges[i] = checked_tensor_byte_range(t);
        TORCH_CHECK(ranges[i].begin % alignment[i] == 0, "storage misalignment");
        for (size_t j = 0; j < i; ++j) {
            if (i >= 10 || j >= 10) {
                TORCH_CHECK(!byte_ranges_overlap(ranges[i], ranges[j]),
                            "mutable tensor byte-range overlap rejected");
            }
        }
    }
    const HIPGuard guard(device.index());
#if defined(SPATIALRT_QUALIFICATION_INSTRUMENTATION)
    qualification_stage_counts.guard.fetch_add(1, std::memory_order_relaxed);
#endif
    const HIPStream stream = c10::hip::getCurrentHIPStream(device.index());
#if defined(SPATIALRT_QUALIFICATION_INSTRUMENTATION)
    qualification_stage_counts.current_stream.fetch_add(1, std::memory_order_relaxed);
#endif

    static_assert(sizeof(SpatialRTRenderLightFieldBatchDesc) == 312);
    static_assert(alignof(SpatialRTRenderLightFieldBatchDesc) == 8);
    static_assert(offsetof(SpatialRTRenderLightFieldBatchDesc, probes_pos_cm) == 88);
    static_assert(offsetof(SpatialRTRenderLightFieldBatchDesc, out_frames) == 232);
    static_assert(offsetof(SpatialRTRenderLightFieldBatchDesc, P) == 248);
    static_assert(offsetof(SpatialRTRenderLightFieldBatchDesc, N_worlds) == 256);
    static_assert(offsetof(SpatialRTRenderLightFieldBatchDesc, cams_per_world) == 300);
    static_assert(offsetof(SpatialRTRenderLightFieldBatchDesc, stream) == 304);
    SpatialRTRenderLightFieldBatchDesc d{};
    d.struct_size = sizeof(d);
    d.v_pos = v_pos.data_ptr<float>(); d.v_pos_elements = v_pos.numel();
    d.v_nrm = v_nrm.data_ptr<float>(); d.v_nrm_elements = v_nrm.numel();
    d.v_col = v_col.data_ptr<float>(); d.v_col_elements = v_col.numel();
    d.v_link = v_link.data_ptr<int>(); d.v_link_elements = v_link.numel();
    d.tris = tris.data_ptr<int>(); d.tris_elements = tris.numel();
    d.probes_pos_cm = probes_pos.data_ptr<float>();
    d.probes_pos_cm_elements = probes_pos.numel();
    d.probes_rgb = probes_rgb.data_ptr<uint8_t>();
    d.probes_rgb_bytes = probes_rgb.numel();
    d.probes_rad_cm = probes_rad.data_ptr<float>();
    d.probes_rad_cm_elements = probes_rad.numel();
    d.poses = poses.data_ptr<float>(); d.poses_elements = poses.numel();
    d.cam_deg = cams.data_ptr<float>(); d.cam_deg_elements = cams.numel();
    d.cam_scratch = reinterpret_cast<SpatialRTCam*>(cam_scratch.data_ptr());
    d.cam_scratch_elements = N;
    d.pv_scratch = reinterpret_cast<SpatialRTProjVert*>(pv_scratch.data_ptr());
    d.pv_scratch_elements = N * V;
    d.tile_counts_scratch = tile_counts.data_ptr<int>();
    d.tile_counts_scratch_elements = tiles;
    d.tile_lists_scratch = tile_lists.numel() ? tile_lists.data_ptr<int>() : nullptr;
    d.tile_lists_scratch_elements = tile_lists.numel();
    d.out_frames = out.data_ptr(); d.out_frames_bytes = out.nbytes();
    d.P = P; d.S = S; d.N_worlds = NW; d.N_cams = N;
    d.V = V; d.T = T; d.L = L; d.W = width; d.H = height;
    d.fov_deg = fov_float;
    d.exp_scale = static_cast<float>(exposure);
    d.shadow_mode = shadow_mode; d.mode = 1;
    d.cams_per_world = cams_per_world; d.stream = stream.stream();
#if defined(SPATIALRT_QUALIFICATION_INSTRUMENTATION)
    qualification_stage_counts.pointer_extraction.fetch_add(1, std::memory_order_relaxed);
#endif

    const std::array<Tensor, 15> lightfield_tensors = {
        v_pos, v_nrm, v_col, v_link, tris, probes_pos, probes_rgb, probes_rad,
        poses, cams, out, cam_scratch, pv_scratch, tile_counts, tile_lists};
    for (const auto& tensor : lightfield_tensors) record(tensor, stream);

#if defined(SPATIALRT_QUALIFICATION_INSTRUMENTATION)
    qualification_stage_counts.native_checked_dispatch.fetch_add(
        1, std::memory_order_relaxed);
#endif
    const int status = spatialrt_hip_render_lightfield_batch_checked(&d);
    TORCH_CHECK(status == 0,
                "spatialrt checked light-field dispatch failed with HIP status ",
                status);
    return out;
}
}  // namespace

TORCH_LIBRARY(spatialrt_hip, m) {
    m.def("render_lightfield_rgbd_out_trusted(Tensor v_pos, Tensor v_nrm, Tensor v_col, Tensor v_link, Tensor tris, Tensor probes_pos, Tensor probes_rgb, Tensor probes_rad, Tensor poses, Tensor cams, Tensor(a!) out, Tensor(b!) cam_scratch, Tensor(c!) pv_scratch, Tensor(d!) tile_counts, Tensor(e!) tile_lists, int cams_per_world, float fov, float exposure, int shadow_mode) -> Tensor(a!)");
}
TORCH_LIBRARY_IMPL(spatialrt_hip, CUDA, m) {
    m.impl("render_lightfield_rgbd_out_trusted", &render_lightfield_rgbd_out_trusted);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("kernel_version", &spatialrt_hip_kernel_version,
          "Return packed SpatialRT HIP kernel version.");
#if defined(SPATIALRT_QUALIFICATION_INSTRUMENTATION)
    m.def("_qualification_stage_counts", [] {
        pybind11::dict counts;
        counts["guard"] = qualification_stage_counts.guard.load(std::memory_order_relaxed);
        counts["current_stream"] = qualification_stage_counts.current_stream.load(
            std::memory_order_relaxed);
        counts["pointer_extraction"] = qualification_stage_counts.pointer_extraction.load(
            std::memory_order_relaxed);
        counts["native_checked_dispatch"] =
            qualification_stage_counts.native_checked_dispatch.load(std::memory_order_relaxed);
        return counts;
    });
    m.def("_reset_qualification_stage_counts", [] {
        qualification_stage_counts.guard.store(0, std::memory_order_relaxed);
        qualification_stage_counts.current_stream.store(0, std::memory_order_relaxed);
        qualification_stage_counts.pointer_extraction.store(0, std::memory_order_relaxed);
        qualification_stage_counts.native_checked_dispatch.store(0, std::memory_order_relaxed);
    });
    m.def("_validate_lightfield_aggregate_bounds",
          [](int64_t P, int64_t S, int64_t N, int64_t height, int64_t width) {
              TORCH_CHECK(P >= 1 && P <= 4096 && S >= 2 && S <= 2048,
                          "light-field capsule exceeds checked ABI bounds");
              TORCH_CHECK(N >= 1 && N <= 1024 && height >= 1 && height <= 2048 &&
                              width >= 1 && width <= 2048,
                          "qualification aggregate dimensions exceed checked ABI bounds");
              return require_lightfield_aggregate_bounds(P, S, N, height, width)
                  .probe_texels;
          });
#endif
}
