// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Pure-CUDA SplitSpace Operator Header (sm_80 / sm_86 / sm_89 / sm_90+)
// Zero graphics-API, zero Vulkan/OpenGL context, and zero hardware RT-Core dependency.

#pragma once

#include <stdint.h>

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

struct __align__(16) SpatialRTCam {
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

struct __align__(16) SpatialRTProjVert {
    // Below the 1.2 cm near plane sx/sy are homogeneous screen numerators
    // (screen * z); inv_z is zero. The layout remains 32 bytes.
    float sx;
    float sy;
    float inv_z;
    float z_cm;
    float r;
    float g;
    float b;
    float pad;
};

// Returns packed semantic kernel version (0x000100 == v0.1.0).
SPATIALRT_API int spatialrt_cuda_kernel_version();

// Mode A: Live G-Buffer SplitSpace Compositor
// Composites N_cams views of dynamic articulated links (from N_worlds = N_cams / cams_per_world)
// against pre-rendered background RGB + metric planar depth buffers in GPU HBM.
SPATIALRT_API int spatialrt_cuda_render_gbuffer_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const uint8_t* bg_rgb,
    const float* bg_depth_cm,
    const float* poses,
    const float* cam_deg,
    const int* bg_indices,
    SpatialRTCam* cam_scratch,
    SpatialRTProjVert* pv_scratch,
    int* tile_counts_scratch,
    int* tile_lists_scratch,
    void* out_frames,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int mode,
    int cams_per_world,
    void* stream_ptr
);

// Mode B: Standalone 360-Degree Spherical Light-Field + Dynamic Articulated Mesh SplitSpace Operator
// Evaluates 5-step fixed-point spherical depth-field ray intersection across top-3 visible scene
// capsule probes, fused in on-chip shared memory with 1/z perspective-exact dynamic triangle Z-buffering
// and N_worlds x K (cams_per_world) multi-agent 3D mutual occlusion.
SPATIALRT_API int spatialrt_cuda_create_rgb_texture(
    const void* rgba,
    int width,
    int rows,
    int pitch_bytes,
    unsigned long long* out_texture
);

SPATIALRT_API int spatialrt_cuda_destroy_rgb_texture(unsigned long long texture);

SPATIALRT_API int spatialrt_cuda_render_lightfield_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const float* probes_pos_cm,
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    unsigned long long rgb_texture,
    const float* poses,
    const float* cam_deg,
    SpatialRTCam* cam_scratch,
    SpatialRTProjVert* pv_scratch,
    int* tile_counts_scratch,
    int* tile_lists_scratch,
    void* out_frames,
    int P,
    int S,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int shadow_mode,
    int mode,
    int cams_per_world,
    void* stream_ptr
);

// Mode A Extended: Live G-Buffer SplitSpace Compositor with Per-World Dynamic Link & Tabletop Material DR
// (Camera intrinsics remain locked to the pre-rendered G-Buffer view to preserve foreground/background geometry.)
SPATIALRT_API int spatialrt_cuda_render_gbuffer_dr_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const uint8_t* bg_rgb,
    const float* bg_depth_cm,
    const float* poses,
    const float* cam_deg,
    const int* bg_indices,
    const float* link_mat_dr,
    const float* world_light_dr,
    const float* world_table_dr,
    SpatialRTCam* cam_scratch,
    SpatialRTProjVert* pv_scratch,
    int* tile_counts_scratch,
    int* tile_lists_scratch,
    void* out_frames,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int mode,
    int cams_per_world,
    void* stream_ptr
);

// Mode B Extended: 360-Degree Light-Field + Dynamic Mesh Operator with Per-Camera Intrinsics & Per-World 3D Material DR
SPATIALRT_API int spatialrt_cuda_render_lightfield_dr_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const float* probes_pos_cm,
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    unsigned long long rgb_texture,
    const float* poses,
    const float* cam_deg,
    const float* cam_intrinsics_dr,
    const float* link_mat_dr,
    const float* world_light_dr,
    const float* world_table_dr,
    SpatialRTCam* cam_scratch,
    SpatialRTProjVert* pv_scratch,
    int* tile_counts_scratch,
    int* tile_lists_scratch,
    void* out_frames,
    int P,
    int S,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    float fov_deg,
    float exp_scale,
    int shadow_mode,
    int mode,
    int cams_per_world,
    void* stream_ptr
);

// Decoupled Single-Pass Fused Sensor Observation DR Operator (Photometric + Parameterized Depth Noise/Dropout)
// Reads clean ground-truth FP16 RGB-D `[N_cams, H, W, 4]` once and writes degraded sensor observation
// into a separate `out_obs_rgbd_f16` buffer without mutating clean geometric depth/RGB.
SPATIALRT_API int spatialrt_cuda_apply_sensor_dr_batch(
    const void* clean_rgbd_f16,
    void* out_obs_rgbd_f16,
    const float* photo_params,
    const float* depth_params,
    const uint64_t* cam_base_seeds,
    const uint32_t* cam_frame_indices,
    int N_cams,
    int W,
    int H,
    int enable_photo,
    int enable_depth,
    int need_halo,
    int cam_offset,
    uint64_t rng_seed,
    uint32_t frame_idx,
    void* stream_ptr
);

// ============================================================================
// CUDA v4 Strictly General High-Throughput Operators (Mode A & Mode B)
// ============================================================================

// Packs [P, 6, S, S, 3] uint8 RGB into one hardware RGBA8 2D-layered cudaArray (6*P layers,
// 4 bytes/texel, zero cross-face bleed) and binds a bilinear texture object, plus packs
// [P, 6, S, S] float32 radial cm into compact FP16 meters (2 bytes/texel) for L1D/L2-resident
// 4-corner edge-preserving depth tracing with zero TMU pressure in the 5-step loop.
SPATIALRT_API int spatialrt_cuda_create_probe_tex_array(
    const uint8_t* probes_rgb_u8,
    const float* probes_rad_cm,
    void* out_probes_rad_f16,
    int P,
    int S,
    unsigned long long* out_array,
    unsigned long long* out_tex_rgb,
    void* stream_ptr
);

SPATIALRT_API int spatialrt_cuda_destroy_probe_tex_array(
    unsigned long long array_handle,
    unsigned long long tex_rgb
);

// Packs Mode A [B_bg, H, W, 3] uint8 RGB + [B_bg, H, W] float32 planar depth cm into
// coalesced [B_bg, H, W, 4] FP16 RGB-D (meters, 64-bit aligned) once at sensor init.
SPATIALRT_API int spatialrt_cuda_pack_gbuffer_bg(
    const uint8_t* bg_rgb_u8,
    const float* bg_depth_cm,
    void* out_bg_rgbd_f16,
    int B_bg,
    int W,
    int H,
    void* stream_ptr
);

// Fused single-kernel Isaac/MuJoCo camera state prep: converts right-handed meter poses +
// quaternions (+ optional env_origins, mount offset, extrinsics DR, intrinsics DR) directly
// into gimbal-lock-free SpatialRTCam structs in one CUDA launch.
// `spatialrt_cuda_prepare_isaac_cameras` indexes `env_origins` per camera (`i * env_orig_stride0`;
// use `env_orig_stride0 == 0` for broadcast `(3,)` / `(1, 3)` origins).
// `spatialrt_cuda_prepare_isaac_cameras_world_origins` indexes `env_origins` per world
// (`(i / cams_per_world) * env_orig_stride0`) via compile-time template specialization.
SPATIALRT_API int spatialrt_cuda_prepare_isaac_cameras(
    const float* base_pos_w,
    const float* base_quat_wxyz,
    const float* env_origins,
    const float* ext_pos_delta_m,
    const float* ext_quat_delta,
    const float* cam_intrinsics_dr,
    SpatialRTCam* out_cams,
    float* out_pos_w,
    float* out_quat_w_ros,
    int N_cams,
    int W,
    int H,
    float fov_deg,
    int cams_per_world,
    int is_opengl,
    float off_px, float off_py, float off_pz,
    float off_qw, float off_qx, float off_qy, float off_qz,
    int base_pos_stride0,
    int base_quat_stride0,
    int env_orig_stride0,
    void* stream_ptr
);

SPATIALRT_API int spatialrt_cuda_prepare_isaac_cameras_world_origins(
    const float* base_pos_w,
    const float* base_quat_wxyz,
    const float* env_origins,
    const float* ext_pos_delta_m,
    const float* ext_quat_delta,
    const float* cam_intrinsics_dr,
    SpatialRTCam* out_cams,
    float* out_pos_w,
    float* out_quat_w_ros,
    int N_cams,
    int W,
    int H,
    float fov_deg,
    int cams_per_world,
    int is_opengl,
    float off_px, float off_py, float off_pz,
    float off_qw, float off_qx, float off_qy, float off_qz,
    int base_pos_stride0,
    int base_quat_stride0,
    int env_orig_stride0,
    void* stream_ptr
);

// Fused single-kernel right-handed [N_worlds, L_in, F>=7] -> left-handed cm [N_worlds, L, 7]
// dynamic link pose converter with arbitrary row/link strides (zero-copy for Isaac Lab 13-float body states).
SPATIALRT_API int spatialrt_cuda_convert_rh_links(
    const float* link_states_w,
    const float* env_origins,
    float* out_lh_poses,
    int N_worlds,
    int L,
    int in_stride_w,
    int in_stride_l,
    int orig_stride_w,
    void* stream_ptr
);

// Mode B v4: Strictly general 6-DoF Spherical Light-Field + Dynamic Mesh SplitSpace Operator.
SPATIALRT_API int spatialrt_cuda_render_lightfield_v4_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const float* probes_pos_cm,
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    const void* probes_rad_f16,
    unsigned long long probe_rgb_tex_layered,
    unsigned long long legacy_rgb_texture,
    const float* poses,
    const float* cam_deg,
    const float* cam_intrinsics_dr,
    const float* link_mat_dr,
    const float* world_light_dr,
    const float* world_table_dr,
    SpatialRTCam* cam_scratch,
    SpatialRTProjVert* pv_scratch,
    int* tile_counts_scratch,
    void* tile_lists_scratch,
    void* out_frames,
    int P,
    int S,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    int max_tile_tris,
    int tile_list_is_u16,
    int has_tabletop,
    int cams_prebuilt,
    float fov_deg,
    float exp_scale,
    float max_depth_m,
    int shadow_mode,
    int mode,
    int cams_per_world,
    void* stream_ptr
);

// Mode A v4: Strictly general Live G-Buffer SplitSpace Compositor.
SPATIALRT_API int spatialrt_cuda_render_gbuffer_v4_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const void* bg_rgbd_f16,
    const float* poses,
    const float* cam_deg,
    const int* bg_indices,
    const float* link_mat_dr,
    const float* world_light_dr,
    const float* world_table_dr,
    SpatialRTCam* cam_scratch,
    SpatialRTProjVert* pv_scratch,
    int* tile_counts_scratch,
    void* tile_lists_scratch,
    void* out_frames,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    int max_tile_tris,
    int tile_list_is_u16,
    int has_tabletop,
    float fov_deg,
    float exp_scale,
    int mode,
    int cams_per_world,
    void* stream_ptr
);

// CG-Pro v5. Natural x64 host layout. Device pointers except the reserved bin plan.
struct SpatialRTOptionsV5 {
    uint32_t bytes, version;                  // sizeof(SpatialRTOptionsV5), 5
    uint32_t fill, probe, shade;              // GL/D3D, nearest/cluster, compat/GGX
    uint32_t cull_default;                    // 0 both, 1 back, 2 front
    uint32_t threshold, queue_capacity;       // default threshold 16, capacity in records
    const float* uv;
    const int32_t* layer;
    const uint8_t* cull;
    const int32_t* link_layer;
    uint64_t raw_tex, srgb_tex;
    void* queue;
    uint32_t* count;
    uint32_t* guard_error;                    // sticky across chunks, clear before frame
    void* bin_plan;                            // nullable
};

SPATIALRT_API int spatialrt_cuda_create_mesh_tex_v5(
    const uint8_t* rgba_device, int w, int h, int layers, int wrap, int linear,
    uint64_t* array_out, uint64_t* raw_out, uint64_t* srgb_out, void* stream);
SPATIALRT_API int spatialrt_cuda_destroy_mesh_tex_v5(uint64_t array_handle, uint64_t raw, uint64_t srgb);

// Mode B v5: Strictly general 6-DoF Spherical Light-Field + Dynamic Mesh SplitSpace Operator.
SPATIALRT_API int spatialrt_cuda_render_lightfield_v5_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const float* probes_pos_cm,
    const uint8_t* probes_rgb,
    const float* probes_rad_cm,
    const void* probes_rad_f16,
    unsigned long long probe_rgb_tex_layered,
    unsigned long long legacy_rgb_texture,
    const float* poses,
    const float* cam_deg,
    const float* cam_intrinsics_dr,
    const float* link_mat_dr,
    const float* world_light_dr,
    const float* world_table_dr,
    SpatialRTCam* cam_scratch,
    SpatialRTProjVert* pv_scratch,
    int* tile_counts_scratch,
    void* tile_lists_scratch,
    void* out_frames,
    int P,
    int S,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    int max_tile_tris,
    int tile_list_is_u16,
    int has_tabletop,
    int cams_prebuilt,
    float fov_deg,
    float exp_scale,
    float max_depth_m,
    int shadow_mode,
    int mode,
    int cams_per_world,
    const SpatialRTOptionsV5* opt,
    void* stream_ptr
);

// Mode A v5: Strictly general Live G-Buffer SplitSpace Compositor.
SPATIALRT_API int spatialrt_cuda_render_gbuffer_v5_batch(
    const float* v_pos,
    const float* v_nrm,
    const float* v_col,
    const int* v_link,
    const int* tris,
    const void* bg_rgbd_f16,
    const float* poses,
    const float* cam_deg,
    const int* bg_indices,
    const float* link_mat_dr,
    const float* world_light_dr,
    const float* world_table_dr,
    SpatialRTCam* cam_scratch,
    SpatialRTProjVert* pv_scratch,
    int* tile_counts_scratch,
    void* tile_lists_scratch,
    void* out_frames,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    int max_tile_tris,
    int tile_list_is_u16,
    int has_tabletop,
    float fov_deg,
    float exp_scale,
    int mode,
    int cams_per_world,
    const SpatialRTOptionsV5* opt,
    void* stream_ptr
);
