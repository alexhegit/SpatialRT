// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Standalone Mode-B HIP API on upstream baseline 80c1dbc. Compatibility was
// audited against CUDA v4 commit d7537b38dc45fde01c1535ef83dd4ae1a45aa029,
// csrc/splitspace_kernels.cu SHA-256
// 03262062e92ffb6be0829a74b6ed9c3f514a040a55af117d941b11cd5aefdf72.
// Compatibility is limited to the raw Scene Capsule tensor/coordinate contract;
// this is not CUDA v4 algorithm, high-level Isaac API, or performance parity.
// Output is device-resident FP16 RGB-D [N_cams, H, W, 4].
// Zero graphics-API, zero Vulkan/OpenGL context, and zero hardware RT-Core dependency.

#pragma once

#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
  #if defined(SPATIALRT_EXPORTS)
    #define SPATIALRT_API extern "C" __declspec(dllexport)
  #else
    #define SPATIALRT_API extern "C"
  #endif
#else
  #define SPATIALRT_API extern "C" __attribute__((visibility("default")))
#endif

#define SPATIALRT_TILE_SZ 16
#define SPATIALRT_MAX_TILE_TRIS 4096
#define SPATIALRT_MAX_LIGHTFIELD_TILES 1048576

struct alignas(16) SpatialRTCam {
    float eye[3];
    float cx;
    float fwd[3];
    float cy;
    float right[3];
    float pad2;
    float up[3];
    float focal;
    int bg_idx;
    int world_idx;
    int pad3[2];
};

struct alignas(16) SpatialRTProjVert {
    float sx;
    float sy;
    float inv_z;
    float z_cm;
    float r;
    float g;
    float b;
    float pad;
};
// Host-resident fail-closed descriptor for Mode B. Capacities are element counts
// except probes_rgb_bytes and out_frames_bytes. Device array contents remain
// trusted and are not semantically scanned by the host wrapper.
struct SpatialRTRenderLightFieldBatchDesc {
    uint64_t struct_size;

    const float* v_pos;             uint64_t v_pos_elements;
    const float* v_nrm;             uint64_t v_nrm_elements;
    const float* v_col;             uint64_t v_col_elements;
    const int* v_link;              uint64_t v_link_elements;
    const int* tris;                uint64_t tris_elements;
    const float* probes_pos_cm;     uint64_t probes_pos_cm_elements;
    const uint8_t* probes_rgb;      uint64_t probes_rgb_bytes;
    const float* probes_rad_cm;     uint64_t probes_rad_cm_elements;
    const float* poses;             uint64_t poses_elements;
    const float* cam_deg;           uint64_t cam_deg_elements;
    SpatialRTCam* cam_scratch;      uint64_t cam_scratch_elements;
    SpatialRTProjVert* pv_scratch;  uint64_t pv_scratch_elements;
    int* tile_counts_scratch;       uint64_t tile_counts_scratch_elements;
    int* tile_lists_scratch;        uint64_t tile_lists_scratch_elements;
    void* out_frames;               uint64_t out_frames_bytes;

    int32_t P;
    int32_t S;
    int32_t N_worlds;
    int32_t N_cams;
    int32_t V;
    int32_t T;
    int32_t L;
    int32_t W;
    int32_t H;
    float fov_deg;
    float exp_scale;
    int32_t shadow_mode;
    int32_t mode;
    int32_t cams_per_world;
    void* stream;
};

// Returns packed semantic kernel version (0x000100 == v0.1.0).
SPATIALRT_API int spatialrt_hip_kernel_version();
// Mode B trusted-pointer API, preserving the pinned upstream argument order and
// asynchronous stream contract.
SPATIALRT_API int spatialrt_hip_render_lightfield_batch(
    const float* v_pos, const float* v_nrm, const float* v_col,
    const int* v_link, const int* tris,
    const float* probes_pos_cm, const uint8_t* probes_rgb,
    const float* probes_rad_cm, const float* poses, const float* cam_deg,
    SpatialRTCam* cam_scratch, SpatialRTProjVert* pv_scratch,
    int* tile_counts_scratch, int* tile_lists_scratch, void* out_frames,
    int P, int S, int N_cams, int V, int T, int L, int W, int H,
    float fov_deg, float exp_scale, int shadow_mode, int mode,
    int cams_per_world, void* stream_ptr
);

// Validates every host-visible pointer/capacity, shape, scalar, and checked
// product before dispatch. Invalid descriptors synchronously return
// hipErrorInvalidValue and enqueue no work.
SPATIALRT_API int spatialrt_hip_render_lightfield_batch_checked(
    const SpatialRTRenderLightFieldBatchDesc* desc
);
