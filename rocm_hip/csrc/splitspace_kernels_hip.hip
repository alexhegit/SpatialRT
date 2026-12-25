// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Standalone Mode-B HIP port on upstream baseline 80c1dbc. Raw tensor/coordinate
// compatibility was audited against CUDA v4 commit
// d7537b38dc45fde01c1535ef83dd4ae1a45aa029, csrc/splitspace_kernels.cu
// SHA-256 03262062e92ffb6be0829a74b6ed9c3f514a040a55af117d941b11cd5aefdf72.
// This raw capsule fallback is not the CUDA v4 algorithm, high-level Isaac API,
// or a performance-equivalent implementation; CUDA texture acceleration is not
// exposed.
// Generated with hipify-clang, renamed for HIP, adjusted for host alignment,
// immediate hipMemsetAsync error propagation, and null-safe optional scratch.
// SpatialRT standalone Mode-B Light-Field SplitSpace operator
// ----------------------------------------------------------------------------
// Kernels:
//   1. k_build_cameras            : Builds pinhole camera basis & world_idx = cam_idx / K
//   2. k_project_and_shade_verts  : Batched SE(3) link FK + ACES PBR vertex shading
//   3. k_bin_triangles            : Lock-free atomic 16x16 screen-space tile binning
//   4. k_raster_tiles             : G-Buffer background composition + dynamic 1/z Z-buffer
//
// Ported mechanically for AMD HIP; validation remains hardware-specific.

#define SPATIALRT_EXPORTS 1
#include "splitspace_kernels_hip.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include <cstdlib>

__device__ __forceinline__ float3 f3_make(float x, float y, float z) {
    return make_float3(x, y, z);
}
__device__ __forceinline__ float3 f3_add(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__device__ __forceinline__ float3 f3_sub(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ __forceinline__ float3 f3_mul(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}
__device__ __forceinline__ float f3_dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ __forceinline__ float3 f3_cross(float3 a, float3 b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}
__device__ __forceinline__ float3 f3_norm(float3 v) {
    float inv = rsqrtf(fmaxf(f3_dot(v, v), 1e-12f));
    return f3_mul(v, inv);
}

// Left-handed cm quaternion rotation matching UE 5.8.2 TQuat::RotateVector(V):
// TT = 2*(Q x V); V' = V + W*TT + Q x TT
__device__ __forceinline__ float3 spatialrt_quat_rotate(float4 q, float3 v) {
    float3 qv = make_float3(q.x, q.y, q.z);
    float3 tt = f3_mul(f3_cross(qv, v), 2.0f);
    return f3_add(v, f3_add(f3_mul(tt, q.w), f3_cross(qv, tt)));
}

__device__ __forceinline__ float aces_tonemap_srgb(float x, float exp_scale) {
    x = fmaxf(x * exp_scale, 0.0f);
    float num = x * (2.51f * x + 0.03f);
    float den = x * (2.43f * x + 0.59f) + 0.14f;
    float lin = fminf(fmaxf(num / den, 0.0f), 1.0f);
    return powf(lin, 1.0f / 2.2f);
}

__global__ void k_build_cameras(
    const float* __restrict__ cam_deg,      // [N_cams, 6]: cx, cy, cz (cm), pitch, yaw, roll (deg)
    const int* __restrict__ bg_indices,     // [N_cams] optional background index
    SpatialRTCam* __restrict__ out_cams,    // [N_cams]
    int N_cams,
    int W,
    float fov_deg,
    int cams_per_world
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_cams) return;
    const float* c = cam_deg + i * 6;
    const float deg2rad = 3.14159265358979323846f / 180.0f;
    float sp, cp, sy, cy, sr, cr;
    sincosf(c[3] * deg2rad, &sp, &cp);
    sincosf(c[4] * deg2rad, &sy, &cy);
    sincosf(c[5] * deg2rad, &sr, &cr);

    SpatialRTCam oc;
    oc.eye[0] = c[0];
    oc.eye[1] = c[1];
    oc.eye[2] = c[2];
    oc.cx = 0.5f * float(W);

    oc.fwd[0] = cp * cy;
    oc.fwd[1] = cp * sy;
    oc.fwd[2] = sp;
    oc.cy = 0.0f;  // Mode-B projection uses H/2 directly

    oc.right[0] = sr * sp * cy - cr * sy;
    oc.right[1] = sr * sp * sy + cr * cy;
    oc.right[2] = -sr * cp;
    oc.pad2 = 0.0f;

    oc.up[0] = -(cr * sp * cy + sr * sy);
    oc.up[1] = cy * sr - cr * sp * sy;
    oc.up[2] = cr * cp;

    oc.focal = 0.5f * float(W) / tanf(0.5f * fov_deg * deg2rad);
    oc.bg_idx = bg_indices ? bg_indices[i] : 0;
    oc.world_idx = (cams_per_world > 1) ? (i / cams_per_world) : i;
    oc.pad3[0] = 0;
    oc.pad3[1] = 0;
    out_cams[i] = oc;
}

__global__ void k_project_and_shade_verts(
    const float* __restrict__ v_pos,           // [V, 3] link-local cm
    const float* __restrict__ v_nrm,           // [V, 3] link-local unit normal
    const float* __restrict__ v_col,           // [V, 4] linear r, g, b, roughness
    const int* __restrict__ v_link,            // [V] link index 0..L-1
    const float* __restrict__ poses,           // [N_worlds, L, 7] world cm + qx,qy,qz,qw
    const SpatialRTCam* __restrict__ cams,     // [N_cams]
    SpatialRTProjVert* __restrict__ out_pv,    // [N_cams, V]
    int N_cams,
    int V,
    int L,
    int W,
    int H,
    float exp_scale
) {
    int vid = blockIdx.x * blockDim.x + threadIdx.x;
    int cam_i = blockIdx.y;
    if (vid >= V || cam_i >= N_cams) return;

    const SpatialRTCam cam = cams[cam_i];
    int world_i = cam.world_idx;
    int lid = v_link[vid];
    const float* tf = poses + (size_t(world_i) * L + lid) * 7;
    float3 p_link = make_float3(tf[0], tf[1], tf[2]);
    float4 q_link = make_float4(tf[3], tf[4], tf[5], tf[6]);

    float3 lp = make_float3(v_pos[vid * 3 + 0], v_pos[vid * 3 + 1], v_pos[vid * 3 + 2]);
    float3 ln = make_float3(v_nrm[vid * 3 + 0], v_nrm[vid * 3 + 1], v_nrm[vid * 3 + 2]);

    float3 wp = f3_add(p_link, spatialrt_quat_rotate(q_link, lp));
    float3 wn = f3_norm(spatialrt_quat_rotate(q_link, ln));

    float3 eye = make_float3(cam.eye[0], cam.eye[1], cam.eye[2]);
    float3 fwd = make_float3(cam.fwd[0], cam.fwd[1], cam.fwd[2]);
    float3 right = make_float3(cam.right[0], cam.right[1], cam.right[2]);
    float3 up = make_float3(cam.up[0], cam.up[1], cam.up[2]);

    float3 rel = f3_sub(wp, eye);
    float z_cm = f3_dot(rel, fwd);

    SpatialRTProjVert pv;
    pv.z_cm = z_cm;
    if (z_cm > 1.2f) {
        float inv_z = 1.0f / z_cm;
        pv.inv_z = inv_z;
        pv.sx = 0.5f * float(W) + cam.focal * f3_dot(rel, right) * inv_z;
        pv.sy = 0.5f * float(H) - cam.focal * f3_dot(rel, up) * inv_z;
    } else {
        pv.inv_z = 0.0f;
        pv.sx = -1e5f;
        pv.sy = -1e5f;
    }

    // View-consistent double-sided normal + Lumen-calibrated hemisphere/key/fill PBR shading
    float3 v_dir = f3_norm(f3_mul(rel, -1.0f));
    if (f3_dot(wn, v_dir) < 0.0f) {
        wn = f3_mul(wn, -1.0f);
    }

    float3 base_c = make_float3(v_col[vid * 4 + 0], v_col[vid * 4 + 1], v_col[vid * 4 + 2]);
    float rough = v_col[vid * 4 + 3];

    if (rough < -1.5f) {
        // Procedural infinite-DPI natural oak tabletop material tag (evaluated per pixel)
        pv.r = base_c.x;
        pv.g = base_c.y;
        pv.b = base_c.z;
        pv.pad = -2.0f;
        out_pv[size_t(cam_i) * V + vid] = pv;
        return;
    }
    if (rough < 0.0f) {
        // Pre-baked unlit sRGB vertex color path
        pv.r = fminf(fmaxf(base_c.x, 0.0f), 1.0f);
        pv.g = fminf(fmaxf(base_c.y, 0.0f), 1.0f);
        pv.b = fminf(fmaxf(base_c.z, 0.0f), 1.0f);
        pv.pad = 0.0f;
        out_pv[size_t(cam_i) * V + vid] = pv;
        return;
    }

    float3 l_sun = f3_norm(make_float3(-0.48f, -0.36f, 0.80f));
    float3 l_fill = f3_norm(make_float3(0.42f, 0.55f, 0.72f));

    float ndl1 = fmaxf(f3_dot(wn, l_sun), 0.0f);
    float ndl2 = fmaxf(f3_dot(wn, l_fill), 0.0f);
    float hemi = 0.5f * wn.z + 0.5f;

    float3 amb = make_float3(
        0.30f + 0.16f * hemi + 0.08f * (1.0f - hemi),
        0.31f + 0.16f * hemi + 0.06f * (1.0f - hemi),
        0.33f + 0.17f * hemi + 0.03f * (1.0f - hemi)
    );
    float diff1 = 0.68f * ndl1;
    float diff2 = 0.28f * ndl2;

    float3 h1 = f3_norm(f3_add(l_sun, v_dir));
    float spec_pow = fmaxf(8.0f, 96.0f * (1.0f - rough));
    float spec = (0.06f + 0.12f * (1.0f - rough)) * powf(fmaxf(f3_dot(wn, h1), 0.0f), spec_pow);

    float lin_r = base_c.x * (amb.x + diff1 * 1.04f + diff2 * 0.94f) + spec;
    float lin_g = base_c.y * (amb.y + diff1 * 1.00f + diff2 * 0.97f) + spec;
    float lin_b = base_c.z * (amb.z + diff1 * 0.94f + diff2 * 1.04f) + spec;

    pv.r = aces_tonemap_srgb(lin_r, exp_scale);
    pv.g = aces_tonemap_srgb(lin_g, exp_scale);
    pv.b = aces_tonemap_srgb(lin_b, exp_scale);
    pv.pad = 0.0f;

    out_pv[size_t(cam_i) * V + vid] = pv;
}

__global__ void k_bin_triangles(
    const int* __restrict__ tris,                  // [T, 3]
    const SpatialRTProjVert* __restrict__ pv_all,  // [N_cams, V]
    int* __restrict__ tile_counts,                 // [N_cams * num_tiles]
    int* __restrict__ tile_lists,                  // [N_cams * num_tiles * SPATIALRT_MAX_TILE_TRIS]
    int N_cams,
    int V,
    int T,
    int W,
    int H,
    int tiles_x,
    int tiles_y
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int cam_i = blockIdx.y;
    if (tid >= T || cam_i >= N_cams) return;

    const SpatialRTProjVert* pv = pv_all ? pv_all + size_t(cam_i) * V : nullptr;
    int i0 = tris[tid * 3 + 0];
    int i1 = tris[tid * 3 + 1];
    int i2 = tris[tid * 3 + 2];

    SpatialRTProjVert v0 = pv[i0];
    SpatialRTProjVert v1 = pv[i1];
    SpatialRTProjVert v2 = pv[i2];

    if (v0.z_cm <= 1.2f || v1.z_cm <= 1.2f || v2.z_cm <= 1.2f) return;

    float area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v1.sy - v0.sy) * (v2.sx - v0.sx);
    if (fabsf(area) < 1e-4f) return;

    float min_x = fminf(v0.sx, fminf(v1.sx, v2.sx));
    float max_x = fmaxf(v0.sx, fmaxf(v1.sx, v2.sx));
    float min_y = fminf(v0.sy, fminf(v1.sy, v2.sy));
    float max_y = fmaxf(v0.sy, fmaxf(v1.sy, v2.sy));

    if (max_x < 0.0f || min_x >= float(W) || max_y < 0.0f || min_y >= float(H)) return;

    int tx0 = max(0, int(floorf(min_x)) / SPATIALRT_TILE_SZ);
    int tx1 = min(tiles_x - 1, int(floorf(max_x)) / SPATIALRT_TILE_SZ);
    int ty0 = max(0, int(floorf(min_y)) / SPATIALRT_TILE_SZ);
    int ty1 = min(tiles_y - 1, int(floorf(max_y)) / SPATIALRT_TILE_SZ);

    int num_tiles = tiles_x * tiles_y;
    size_t env_tile_base = size_t(cam_i) * num_tiles;

    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            size_t flat_tile = env_tile_base + ty * tiles_x + tx;
            int slot = atomicAdd(&tile_counts[flat_tile], 1);
            if (slot < SPATIALRT_MAX_TILE_TRIS) {
                tile_lists[flat_tile * SPATIALRT_MAX_TILE_TRIS + slot] = tid;
            }
        }
    }
}

struct SharedTri {
    float e0a, e0b, cx;
    float e1a, e1b, cy;
    float z2, dz0, dz1;
    float r2, dr0, dr1;
    float g2, dg0, dg1;
    float b2, db0, db1;
    float mat;
    int tri_id;
};

// Pre-normalized edge equations anchored locally at vertex C (cx, cy) keep
// tolerances in barycentric units and eliminate screen-origin FP32 cancellation.
// Out-parameter form avoids a large return-by-value temporary (VGPR/scratch).
__device__ __forceinline__ void make_shared_tri(
    const SpatialRTProjVert& a_in, const SpatialRTProjVert& b_in,
    const SpatialRTProjVert& c_in, int tri_id, SharedTri& st
) {
    SpatialRTProjVert a = a_in, b = b_in, c = c_in;
    float area = (b.sx - a.sx) * (c.sy - a.sy) -
                 (b.sy - a.sy) * (c.sx - a.sx);
    if (area < 0.0f) {
        SpatialRTProjVert tmp = b; b = c; c = tmp;
        area = -area;
    }
    if (area > 1e-6f) {
        float inv_a = 1.0f / area;
        st.e0a = -(c.sy - b.sy) * inv_a;
        st.e0b =  (c.sx - b.sx) * inv_a;
        st.cx  = c.sx;
        st.e1a = -(a.sy - c.sy) * inv_a;
        st.e1b =  (a.sx - c.sx) * inv_a;
        st.cy  = c.sy;
        st.z2 = c.inv_z; st.dz0 = a.inv_z - c.inv_z; st.dz1 = b.inv_z - c.inv_z;
        st.r2 = c.r; st.dr0 = a.r - c.r; st.dr1 = b.r - c.r;
        st.g2 = c.g; st.dg0 = a.g - c.g; st.dg1 = b.g - c.g;
        st.b2 = c.b; st.db0 = a.b - c.b; st.db1 = b.b - c.b;
        st.mat = (a.pad < -1.5f && b.pad < -1.5f && c.pad < -1.5f) ? -2.0f : 0.0f;
        st.tri_id = tri_id;
    } else {
        st.e0a = 0.0f; st.e0b = 0.0f; st.cx = 0.0f;
        st.e1a = 0.0f; st.e1b = 0.0f; st.cy = 0.0f;
        st.z2 = 0.0f; st.dz0 = 0.0f; st.dz1 = 0.0f;
        st.r2 = 0.0f; st.dr0 = 0.0f; st.dr1 = 0.0f;
        st.g2 = 0.0f; st.dg0 = 0.0f; st.dg1 = 0.0f;
        st.b2 = 0.0f; st.db0 = 0.0f; st.db1 = 0.0f;
        st.mat = 0.0f;
        st.tri_id = -1;
    }
}

__device__ __forceinline__ float hash2d_oak(float x, float y) {
    float h = sinf(x * 127.1f + y * 311.7f) * 43758.5453f;
    return h - floorf(h);
}

__device__ __forceinline__ float vnoise2d_oak(float x, float y) {
    float ix = floorf(x), iy = floorf(y);
    float fx = x - ix, fy = y - iy;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float a = hash2d_oak(ix, iy);
    float b = hash2d_oak(ix + 1.0f, iy);
    float c = hash2d_oak(ix, iy + 1.0f);
    float d = hash2d_oak(ix + 1.0f, iy + 1.0f);
    return (a * (1.0f - ux) + b * ux) * (1.0f - uy) + (c * (1.0f - ux) + d * ux) * uy;
}

__device__ __forceinline__ float3 eval_natural_oak_wood_srgb(
    float wx_cm, float wy_cm, float shade_mul
) {
    float u = wx_cm + 30.0f;
    float v = wy_cm + 140.0f;
    float plank_w = 24.0f;
    float pid = floorf(v / plank_w);
    float v_loc = v - pid * plank_w - 0.5f * plank_w;

    float p_seed = hash2d_oak(pid * 3.7f, 1.9f);
    float u_off = u + p_seed * 95.0f;
    float n1 = vnoise2d_oak(u_off * 0.048f, v * 0.20f);
    float n2 = vnoise2d_oak(u_off * 0.16f, v * 0.65f);
    float n3 = vnoise2d_oak(u_off * 0.72f, v * 5.20f);
    float n4 = vnoise2d_oak(u_off * 2.10f, v * 16.5f);
    float warp = (n1 - 0.5f) * 2.5f + (n2 - 0.5f) * 0.80f;

    float cx_arch = (p_seed - 0.5f) * 9.5f;
    float rad = sqrtf((v_loc - cx_arch) * (v_loc - cx_arch) * 1.85f + (u_off * 0.078f) * (u_off * 0.078f) + 6.0f) + warp;
    float ring_wave = 0.5f + 0.5f * sinf(rad * 3.45f);
    float ring = powf(fminf(fmaxf(ring_wave, 0.0f), 1.0f), 0.60f);
    float fine_fibers = 0.5f + 0.5f * sinf(v * 10.5f + warp * 3.4f + n3 * 2.1f);
    float micro_pores = (n4 < 0.24f) ? (0.72f + 1.15f * n4) : 1.0f;
    float grain_t = fminf(fmaxf(0.68f * ring + 0.20f * fine_fibers + 0.12f * n2, 0.0f), 1.0f);

    float plank_tint = (0.985f + 0.03f * p_seed) * (0.94f + 0.06f * micro_pores);
    float3 c_dark = make_float3(0.66f, 0.49f, 0.30f);
    float3 c_lite = make_float3(0.86f, 0.72f, 0.52f);
    float r = (c_dark.x + (c_lite.x - c_dark.x) * grain_t) * plank_tint * shade_mul;
    float g = (c_dark.y + (c_lite.y - c_dark.y) * grain_t) * plank_tint * shade_mul;
    float b = (c_dark.z + (c_lite.z - c_dark.z) * grain_t) * plank_tint * shade_mul;
    return make_float3(fminf(fmaxf(r, 0.0f), 1.0f), fminf(fmaxf(g, 0.0f), 1.0f), fminf(fmaxf(b, 0.0f), 1.0f));
}

// ============================================================================
// Multi-Probe 360-Degree Spherical Light-Field + Dynamic Mesh Fusion Kernel
// ============================================================================

__device__ __forceinline__ void dir_to_cubemap_uv(float3 d, int S, int& face, float& fx, float& fy) {
    float ax = fabsf(d.x), ay = fabsf(d.y), az = fabsf(d.z);
    float rx, ry;
    if (ax >= ay && ax >= az) {
        float inv = 1.0f / fmaxf(ax, 1e-6f);
        if (d.x >= 0.0f) { face = 0; rx =  d.y * inv; ry = d.z * inv; }
        else             { face = 1; rx = -d.y * inv; ry = d.z * inv; }
    } else if (ay >= ax && ay >= az) {
        float inv = 1.0f / fmaxf(ay, 1e-6f);
        if (d.y >= 0.0f) { face = 2; rx = -d.x * inv; ry = d.z * inv; }
        else             { face = 3; rx =  d.x * inv; ry = d.z * inv; }
    } else {
        float inv = 1.0f / fmaxf(az, 1e-6f);
        if (d.z >= 0.0f) { face = 4; rx =  d.y * inv; ry = -d.x * inv; }
        else             { face = 5; rx =  d.y * inv; ry =  d.x * inv; }
    }
    float hs = 0.5f * float(S);
    fx = fminf(fmaxf(hs * (1.0f + rx) - 0.5f, 0.0f), float(S - 1) - 1e-4f);
    fy = fminf(fmaxf(hs * (1.0f - ry) - 0.5f, 0.0f), float(S - 1) - 1e-4f);
}

// Indexed by probe id (selection / LOS). Hot path uses face-local bases below.
__device__ __forceinline__ float sample_probe_depth_nn(
    const float* __restrict__ probes_rad_cm, int p_idx, int S, float3 dir
) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    int ix = min(max(int(fx + 0.5f), 0), S - 1);
    int iy = min(max(int(fy + 0.5f), 0), S - 1);
    size_t idx = ((size_t(p_idx) * 6 + face) * S + iy) * S + ix;
    return probes_rad_cm[idx];
}

// Face-local NN: probe_rad points at one probe's 6*S*S depth cube.
__device__ __forceinline__ float sample_probe_depth_nn_face_uv(
    const float* __restrict__ probe_rad_cm, int S, int face, float fx, float fy
) {
    int ix = min(max(int(fx + 0.5f), 0), S - 1);
    int iy = min(max(int(fy + 0.5f), 0), S - 1);
    return probe_rad_cm[(size_t(face) * S + iy) * S + ix];
}

__device__ __forceinline__ float sample_probe_depth_nn_face(
    const float* __restrict__ probe_rad_cm, int S, float3 dir
) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    return sample_probe_depth_nn_face_uv(probe_rad_cm, S, face, fx, fy);
}

__device__ __forceinline__ float sample_probe_depth_bilin_face(
    const float* __restrict__ probe_rad_cm, int S, float3 dir
) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    int x0 = int(fx), y0 = int(fy);
    int x1 = min(x0 + 1, S - 1), y1 = min(y0 + 1, S - 1);
    float wx = fx - float(x0), wy = fy - float(y0);
    size_t base = size_t(face) * S * S;
    float d00 = probe_rad_cm[base + y0 * S + x0];
    float d10 = probe_rad_cm[base + y0 * S + x1];
    float d01 = probe_rad_cm[base + y1 * S + x0];
    float d11 = probe_rad_cm[base + y1 * S + x1];
    float d_min = fminf(fminf(d00, d10), fminf(d01, d11));
    float d_max = fmaxf(fmaxf(d00, d10), fmaxf(d01, d11));
    if (d_max - d_min > 85.0f) {
        int ix = min(max(int(fx + 0.5f), 0), S - 1);
        int iy = min(max(int(fy + 0.5f), 0), S - 1);
        return probe_rad_cm[base + iy * S + ix];
    }
    return (1.0f - wx) * (1.0f - wy) * d00 + wx * (1.0f - wy) * d10
         + (1.0f - wx) * wy * d01 + wx * wy * d11;
}

__device__ __forceinline__ float3 sample_probe_rgb_bilin_face(
    const uint8_t* __restrict__ probe_rgb, int S, float3 dir
) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    int x0 = int(fx), y0 = int(fy);
    int x1 = min(x0 + 1, S - 1), y1 = min(y0 + 1, S - 1);
    float wx = fx - float(x0), wy = fy - float(y0);
    size_t base = size_t(face) * S * S;
    const uint8_t* p00 = probe_rgb + (base + y0 * S + x0) * 3;
    const uint8_t* p10 = probe_rgb + (base + y0 * S + x1) * 3;
    const uint8_t* p01 = probe_rgb + (base + y1 * S + x0) * 3;
    const uint8_t* p11 = probe_rgb + (base + y1 * S + x1) * 3;
    float w00 = (1.0f - wx) * (1.0f - wy);
    float w10 = wx * (1.0f - wy);
    float w01 = (1.0f - wx) * wy;
    float w11 = wx * wy;
    const float inv255 = 1.0f / 255.0f;
    return make_float3(
        (w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0]) * inv255,
        (w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1]) * inv255,
        (w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2]) * inv255
    );
}

// Single cubemap UV for combined RGB + depth bilinear on a face-local probe.
__device__ __forceinline__ void sample_probe_rgbd_bilin_face(
    const uint8_t* __restrict__ probe_rgb,
    const float* __restrict__ probe_rad_cm,
    int S,
    float3 dir,
    float3& out_rgb,
    float& out_depth_cm
) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    int x0 = int(fx), y0 = int(fy);
    int x1 = min(x0 + 1, S - 1), y1 = min(y0 + 1, S - 1);
    float wx = fx - float(x0), wy = fy - float(y0);
    size_t base = size_t(face) * S * S;
    float d00 = probe_rad_cm[base + y0 * S + x0];
    float d10 = probe_rad_cm[base + y0 * S + x1];
    float d01 = probe_rad_cm[base + y1 * S + x0];
    float d11 = probe_rad_cm[base + y1 * S + x1];
    float d_min = fminf(fminf(d00, d10), fminf(d01, d11));
    float d_max = fmaxf(fmaxf(d00, d10), fmaxf(d01, d11));
    if (d_max - d_min > 85.0f) {
        int ix = min(max(int(fx + 0.5f), 0), S - 1);
        int iy = min(max(int(fy + 0.5f), 0), S - 1);
        out_depth_cm = probe_rad_cm[base + iy * S + ix];
    } else {
        out_depth_cm = (1.0f - wx) * (1.0f - wy) * d00 + wx * (1.0f - wy) * d10
                     + (1.0f - wx) * wy * d01 + wx * wy * d11;
    }
    const uint8_t* p00 = probe_rgb + (base + y0 * S + x0) * 3;
    const uint8_t* p10 = probe_rgb + (base + y0 * S + x1) * 3;
    const uint8_t* p01 = probe_rgb + (base + y1 * S + x0) * 3;
    const uint8_t* p11 = probe_rgb + (base + y1 * S + x1) * 3;
    float w00 = (1.0f - wx) * (1.0f - wy);
    float w10 = wx * (1.0f - wy);
    float w01 = (1.0f - wx) * wy;
    float w11 = wx * wy;
    const float inv255 = 1.0f / 255.0f;
    out_rgb = make_float3(
        (w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0]) * inv255,
        (w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1]) * inv255,
        (w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2]) * inv255
    );
}

// CUDA-v4-style tracing on cached probe bases:
// 2x NN coarse steps + 3x edge-preserving bilinear steps with wave-uniform
// convergence early exit, plus 4-tap bilinear final RGB-D.
__device__ __forceinline__ void trace_single_probe(
    const uint8_t* __restrict__ probe_rgb,
    const float* __restrict__ probe_rad_cm,
    float3 P_k,
    int S,
    float3 eye,
    float3 d,
    float t_seed,
    float3& out_rgb,
    float& out_t,
    float& out_rel_err
) {
    float t = fmaxf(1.5f, t_seed);
    float3 e_minus_p = f3_sub(eye, P_k);
    float dp_dot = f3_dot(e_minus_p, d);
    float r_last = t;
    bool converged_bilin = false;

    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        float3 u = make_float3(
            fmaf(d.x, t, e_minus_p.x),
            fmaf(d.y, t, e_minus_p.y),
            fmaf(d.z, t, e_minus_p.z)
        );
        float r_s = (it < 2)
            ? sample_probe_depth_nn_face(probe_rad_cm, S, u)
            : sample_probe_depth_bilin_face(probe_rad_cm, S, u);
        r_last = r_s;
        float inv_u = rsqrtf(fmaxf(f3_dot(u, u), 1e-12f));
        float t_next = fmaxf(1.5f, fmaf(r_s * (dp_dot + t), inv_u, -dp_dot));
        if (it >= 2 && __all(fabsf(t_next - t) < 0.05f)) {
            t = t_next;
            converged_bilin = true;
            break;
        }
        t = t_next;
    }

    float3 u_fin = make_float3(
        fmaf(d.x, t, e_minus_p.x),
        fmaf(d.y, t, e_minus_p.y),
        fmaf(d.z, t, e_minus_p.z)
    );
    float r_act = sqrtf(fmaxf(f3_dot(u_fin, u_fin), 1.0f));
    float r_prb;
    if (converged_bilin) {
        r_prb = r_last;
        out_rgb = sample_probe_rgb_bilin_face(probe_rgb, S, u_fin);
    } else {
        sample_probe_rgbd_bilin_face(probe_rgb, probe_rad_cm, S, u_fin, out_rgb, r_prb);
    }
    out_rel_err = fabsf(r_act - r_prb) / fmaxf(fminf(r_act, r_prb), 40.0f);
    out_t = t;
}

// Night-3/4: mode==1 FP16 RGB-D only; shadow templated for DCE.
// Night-4 rejected kernel split (dyn still VGPR=128; dual launch −6% FPS).
template <int kShadowMode>
__global__ void k_raster_lightfield_tiles(
    const float* __restrict__ probes_pos_cm,       // [P, 3] world cm
    const uint8_t* __restrict__ probes_rgb,        // [P, 6, S, S, 3] sRGB uint8
    const float* __restrict__ probes_rad_cm,       // [P, 6, S, S] radial distance cm
    const SpatialRTCam* __restrict__ cams,         // [N_cams]
    const float* __restrict__ poses,               // [N_worlds, L, 7]
    const int* __restrict__ tris,                  // [T, 3]
    const SpatialRTProjVert* __restrict__ pv_all,  // [N_cams, V]
    const int* __restrict__ tile_counts,           // [N_cams * num_tiles]
    const int* __restrict__ tile_lists,            // [N_cams * num_tiles * SPATIALRT_MAX_TILE_TRIS]
    __half* __restrict__ out_rgbd_f16,             // [N_cams, H, W, 4]
    int P,
    int S,
    int N_cams,
    int V,
    int L,
    int W,
    int H,
    int tiles_x,
    int tiles_y,
    int tiles_per_group
) {
    __shared__ SharedTri s_tris[32];
    __shared__ float s_pw[3];
    __shared__ float3 s_ppos[3];
    __shared__ const float* s_prad[3];
    __shared__ const uint8_t* s_prgb[3];
    __shared__ int s_kcount;
    __shared__ int s_p0_los;
    // Compact camera broadcast (Phase A): one load + LDS, not per-lane global loads.
    __shared__ float s_eye[3], s_fwd[3], s_right[3], s_up[3];
    __shared__ float s_focal;
    __shared__ float s_inv_focal;
    __shared__ int s_world_i;

    int cam_i = blockIdx.y;
    int lin_tid = threadIdx.y * SPATIALRT_TILE_SZ + threadIdx.x;
    int num_tiles = tiles_x * tiles_y;

    // Thread 0: broadcast camera + select top-3 LOS probes once per tile group
    // (Phase A scalar slots + Phase D reuse across tiles_per_group).
    if (lin_tid == 0) {
        SpatialRTCam cam = cams[cam_i];
        s_eye[0] = cam.eye[0]; s_eye[1] = cam.eye[1]; s_eye[2] = cam.eye[2];
        s_fwd[0] = cam.fwd[0]; s_fwd[1] = cam.fwd[1]; s_fwd[2] = cam.fwd[2];
        s_right[0] = cam.right[0]; s_right[1] = cam.right[1]; s_right[2] = cam.right[2];
        s_up[0] = cam.up[0]; s_up[1] = cam.up[1]; s_up[2] = cam.up[2];
        s_focal = cam.focal;
        s_inv_focal = 1.0f / cam.focal;
        s_world_i = cam.world_idx;

        float3 eye0 = make_float3(cam.eye[0], cam.eye[1], cam.eye[2]);
        int k_use = min(P, 3);
        s_kcount = k_use;
        float bs0 = 1e30f, bs1 = 1e30f, bs2 = 1e30f;
        float bd0 = 1e30f, bd1 = 1e30f, bd2 = 1e30f;
        int bi0 = 0, bi1 = 0, bi2 = 0;
        for (int pi = 0; pi < P; ++pi) {
            float dx = eye0.x - probes_pos_cm[pi * 3 + 0];
            if (fabsf(dx) > 4500.0f) continue;
            float dy = eye0.y - probes_pos_cm[pi * 3 + 1];
            if (fabsf(dy) > 4500.0f) continue;
            float dz = eye0.z - probes_pos_cm[pi * 3 + 2];
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= bs2) continue;
            float dist_cm = sqrtf(d2);
            float score = d2;
            if (dist_cm > 8.0f) {
                float wall_r = sample_probe_depth_nn(probes_rad_cm, pi, S, make_float3(dx, dy, dz));
                if (dist_cm > wall_r + 12.0f) {
                    score = d2 + 1.0e9f;
                }
            }
            if (score < bs0) {
                bs2 = bs1; bd2 = bd1; bi2 = bi1;
                bs1 = bs0; bd1 = bd0; bi1 = bi0;
                bs0 = score; bd0 = d2; bi0 = pi;
            } else if (score < bs1) {
                bs2 = bs1; bd2 = bd1; bi2 = bi1;
                bs1 = score; bd1 = d2; bi1 = pi;
            } else if (score < bs2) {
                bs2 = score; bd2 = d2; bi2 = pi;
            }
        }
        s_p0_los = (bs0 < 1.0e9f) ? 1 : 0;
        float wsum = 0.0f;
        for (int k = 0; k < k_use; ++k) {
            int pid = (k == 0) ? bi0 : (k == 1) ? bi1 : bi2;
            float d2k = (k == 0) ? bd0 : (k == 1) ? bd1 : bd2;
            float scorek = (k == 0) ? bs0 : (k == 1) ? bs1 : bs2;
            s_ppos[k] = make_float3(probes_pos_cm[pid * 3 + 0], probes_pos_cm[pid * 3 + 1], probes_pos_cm[pid * 3 + 2]);
            s_prad[k] = probes_rad_cm + size_t(pid) * 6 * S * S;
            s_prgb[k] = probes_rgb + size_t(pid) * 6 * S * S * 3;
            float dist_cm = sqrtf(d2k);
            float wk = 1.0f / (6.0f + dist_cm * 0.035f * dist_cm);
            if (scorek >= 1.0e9f && k > 0) wk *= 1e-4f;
            if (k == 2) wk *= 0.25f;
            s_pw[k] = wk;
            wsum += wk;
        }
        float inv_w = 1.0f / fmaxf(wsum, 1e-8f);
        for (int k = 0; k < k_use; ++k) s_pw[k] *= inv_w;
    }
    __syncthreads();

    int world_i = s_world_i;
    float3 eye = make_float3(s_eye[0], s_eye[1], s_eye[2]);
    float3 fwd = make_float3(s_fwd[0], s_fwd[1], s_fwd[2]);
    float3 right = make_float3(s_right[0], s_right[1], s_right[2]);
    float3 up = make_float3(s_up[0], s_up[1], s_up[2]);
    float focal = s_focal;
    float inv_focal = s_inv_focal;
    const SpatialRTProjVert* pv = pv_all ? pv_all + size_t(cam_i) * V : nullptr;

    int group_end = min((int(blockIdx.x) + 1) * tiles_per_group, num_tiles);
    for (int tile_idx = int(blockIdx.x) * tiles_per_group; tile_idx < group_end; ++tile_idx) {
        int tx = tile_idx % tiles_x;
        int ty = tile_idx / tiles_x;
        int px = tx * SPATIALRT_TILE_SZ + threadIdx.x;
        int py = ty * SPATIALRT_TILE_SZ + threadIdx.y;
        bool valid_px = (px < W && py < H);

        float best_r = 0.0f, best_g = 0.0f, best_b = 0.0f;
        float best_z = 1e9f;
        float best_mat = 0.0f;
        int best_tri_id = 0x7fffffff;

        if (valid_px) {
            float rx = (float(px) + 0.5f - 0.5f * float(W)) * inv_focal;
            float ry = (0.5f * float(H) - (float(py) + 0.5f)) * inv_focal;
            float3 raw_ray = make_float3(
                fwd.x + rx * right.x + ry * up.x,
                fwd.y + rx * right.y + ry * up.y,
                fwd.z + rx * right.z + ry * up.z
            );
            float inv_rlen = rsqrtf(fmaxf(f3_dot(raw_ray, raw_ray), 1e-12f));
            float3 d = f3_mul(raw_ray, inv_rlen);
            float cos_fwd = f3_dot(d, fwd);

            // One cubemap map for camera-ray seeds shared across top probes.
            int face_d; float fx_d, fy_d;
            dir_to_cubemap_uv(d, S, face_d, fx_d, fy_d);
            float d_init0 = sample_probe_depth_nn_face_uv(s_prad[0], S, face_d, fx_d, fy_d);
            float d_init1 = (s_kcount > 1)
                ? sample_probe_depth_nn_face_uv(s_prad[1], S, face_d, fx_d, fy_d)
                : d_init0;
            float t_min_seed = fminf(d_init0, d_init1);

            float acc_w = 0.0f;
            float3 acc_rgb = make_float3(0.0f, 0.0f, 0.0f);
            float best_err = 1e9f;
            float best_t_ray = d_init0;

            for (int k = 0; k < s_kcount; ++k) {
                // Wave-uniform LOS-verified adaptive early-exit matching CUDA v4:
                // only skips when primary probe has direct line-of-sight AND the entire wave
                // achieved < 0.6% depth consistency.
                if (k == 1 && s_p0_los && s_pw[1] < 0.005f && __all(best_err < 0.006f)) {
                    continue;
                }
                if (k == 2 && s_p0_los && s_pw[2] < 0.08f && __all(best_err < 0.006f)) {
                    continue;
                }
                float3 prgb;
                float pt, perr;
                float seed_k = (k == 0) ? t_min_seed
                    : (k == 1) ? d_init1
                    : sample_probe_depth_nn_face_uv(s_prad[k], S, face_d, fx_d, fy_d);
                trace_single_probe(s_prgb[k], s_prad[k], s_ppos[k], S, eye, d, seed_k,
                                   prgb, pt, perr);
                float vis_w = s_pw[k] / (1.0f + 42.0f * perr * perr);
                acc_rgb.x += vis_w * prgb.x;
                acc_rgb.y += vis_w * prgb.y;
                acc_rgb.z += vis_w * prgb.z;
                acc_w += vis_w;
                if (perr < best_err) {
                    best_err = perr;
                    best_t_ray = pt;
                }
            }
            float inv_aw = 1.0f / fmaxf(acc_w, 1e-8f);
            best_r = acc_rgb.x * inv_aw;
            best_g = acc_rgb.y * inv_aw;
            best_b = acc_rgb.z * inv_aw;
            best_z = best_t_ray * cos_fwd;

            if (kShadowMode && best_z < 2200.0f && L >= 2) {
                float3 w_pt = f3_add(eye, f3_mul(d, best_t_ray));
                const float* env_tf = poses + size_t(world_i) * L * 7;
                float sh_atten = 1.0f;
                for (int lid = 1; lid < L; ++lid) {
                    const float* ctf = env_tf + lid * 7;
                    float dz_g = w_pt.z - ctf[2];
                    if (dz_g > -18.0f && dz_g < 18.0f) {
                        float3 rel_b = make_float3(w_pt.x - ctf[0], w_pt.y - ctf[1], 0.0f);
                        float4 q_inv = make_float4(-ctf[3], -ctf[4], -ctf[5], ctf[6]);
                        float3 loc_b = spatialrt_quat_rotate(q_inv, rel_b);
                        float dx_b = fmaxf(fabsf(loc_b.x - 6.0f) - 19.0f, 0.0f) * (1.0f / 20.0f);
                        float dy_b = fmaxf(fabsf(loc_b.y - 5.0f) - 91.0f, 0.0f) * (1.0f / 20.0f);
                        float d2 = dx_b * dx_b + dy_b * dy_b;
                        if (d2 < 2.2f) {
                            sh_atten *= (1.0f - 0.36f * expf(-1.7f * d2));
                        }
                    }
                }
                best_r *= sh_atten;
                best_g *= sh_atten;
                best_b *= (sh_atten * 0.97f + 0.03f);
            }
        }

        size_t flat_tile = size_t(cam_i) * num_tiles + tile_idx;
        int count = min(tile_counts[flat_tile], SPATIALRT_MAX_TILE_TRIS);
        float sample_x = float(px) + 0.5f;
        float sample_y = float(py) + 0.5f;

        for (int base = 0; base < count; base += 32) {
            int chunk = min(32, count - base);
            if (lin_tid < chunk) {
                int tri_id = tile_lists[flat_tile * SPATIALRT_MAX_TILE_TRIS + base + lin_tid];
                SpatialRTProjVert a = pv[tris[tri_id * 3 + 0]];
                SpatialRTProjVert b = pv[tris[tri_id * 3 + 1]];
                SpatialRTProjVert c = pv[tris[tri_id * 3 + 2]];
                make_shared_tri(a, b, c, tri_id, s_tris[lin_tid]);
            }
            __syncthreads();

            if (valid_px) {
                #pragma unroll 1
                for (int k = 0; k < chunk; ++k) {
                    const SharedTri& t = s_tris[k];
                    if (t.tri_id < 0) continue;
                    float dx = sample_x - t.cx;
                    float dy = sample_y - t.cy;
                    float w0 = t.e0a * dx + t.e0b * dy;
                    if (w0 >= -2e-6f) {
                        float w1 = t.e1a * dx + t.e1b * dy;
                        if (w1 < -2e-6f || (w0 + w1) > 1.000002f) continue;
                        float iz = fmaf(w0, t.dz0, fmaf(w1, t.dz1, t.z2));
                        if (iz > 1e-6f) {
                            float z_cm = 1.0f / iz;
                            if (z_cm < best_z || (best_tri_id != 0x7fffffff && z_cm == best_z && t.tri_id < best_tri_id)) {
                                best_z = z_cm;
                                best_tri_id = t.tri_id;
                                best_r = fmaf(w0, t.dr0, fmaf(w1, t.dr1, t.r2));
                                best_g = fmaf(w0, t.dg0, fmaf(w1, t.dg1, t.g2));
                                best_b = fmaf(w0, t.db0, fmaf(w1, t.db1, t.b2));
                                best_mat = t.mat;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (valid_px) {
            if (best_mat < -1.5f && best_z < 1e7f) {
                float rx_o = (float(px) + 0.5f - 0.5f * float(W)) * inv_focal;
                float ry_o = (0.5f * float(H) - (float(py) + 0.5f)) * inv_focal;
                float3 hit_w = make_float3(
                    eye.x + best_z * (fwd.x + rx_o * right.x + ry_o * up.x),
                    eye.y + best_z * (fwd.y + rx_o * right.y + ry_o * up.y),
                    eye.z + best_z * (fwd.z + rx_o * right.z + ry_o * up.z)
                );
                float ao = 1.0f;
                if (L >= 2) {
                    const float* env_tf = poses + size_t(world_i) * L * 7;
                    int l_max = (L > 2) ? (L - 1) : L;
                    for (int lid = 1; lid < l_max; ++lid) {
                        const float* ctf = env_tf + lid * 7;
                        float dz_above = ctf[2] - hit_w.z;
                        if (dz_above > 0.35f && dz_above < 16.0f) {
                            float dx_o = hit_w.x - (ctf[0] + 0.18f * dz_above);
                            float dy_o = hit_w.y - (ctf[1] + 0.12f * dz_above);
                            float d2_o = (dx_o * dx_o + dy_o * dy_o) * (1.0f / 30.0f);
                            if (d2_o < 3.0f) {
                                float h_w = expf(-dz_above * 0.13f);
                                ao *= (1.0f - 0.17f * h_w * expf(-d2_o));
                            }
                        }
                    }
                    ao = fmaxf(ao, 0.68f);
                }
                float vign = 1.03f - 0.0005f * sqrtf((hit_w.x - 50.0f) * (hit_w.x - 50.0f) + hit_w.y * hit_w.y);
                vign = fminf(fmaxf(vign, 0.88f), 1.04f);
                float3 oak_c = eval_natural_oak_wood_srgb(hit_w.x, hit_w.y, ao * vign);
                best_r = oak_c.x;
                best_g = oak_c.y;
                best_b = oak_c.z;
            }
            size_t out_px = (size_t(cam_i) * H + py) * W + px;
            float d_m = (best_z < 1e8f) ? (best_z * 0.01f) : 0.0f;
            reinterpret_cast<__half2*>(out_rgbd_f16 + out_px * 4)[0] =
                __floats2half2_rn(best_r, best_g);
            reinterpret_cast<__half2*>(out_rgbd_f16 + out_px * 4)[1] =
                __floats2half2_rn(best_b, d_m);
        }
    }
}

SPATIALRT_API int spatialrt_hip_kernel_version() {
    return 0x000100;
}
namespace {
bool spatialrt_checked_mul(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

bool spatialrt_required(const void* pointer, uint64_t capacity, size_t minimum) {
    return pointer != nullptr && capacity >= minimum;
}

bool spatialrt_optional(const void* pointer, uint64_t capacity, size_t minimum) {
    return pointer ? capacity >= minimum : capacity == 0;
}

struct SpatialRTRange { uintptr_t begin; uintptr_t end; };

bool spatialrt_make_range(const void* pointer, size_t count, size_t element_size,
                          size_t alignment, SpatialRTRange* out) {
    if (pointer == nullptr || reinterpret_cast<uintptr_t>(pointer) % alignment != 0)
        return false;
    size_t bytes;
    if (!spatialrt_checked_mul(count, element_size, &bytes)) return false;
    const uintptr_t begin = reinterpret_cast<uintptr_t>(pointer);
    if (bytes > UINTPTR_MAX - begin) return false;
    out->begin = begin;
    out->end = begin + bytes;
    return true;
}

bool spatialrt_overlaps(SpatialRTRange a, SpatialRTRange b) {
    return a.begin < b.end && b.begin < a.end;
}
}  // namespace
SPATIALRT_API int spatialrt_hip_render_lightfield_batch(
    const float* v_pos, const float* v_nrm, const float* v_col,
    const int* v_link, const int* tris, const float* probes_pos_cm,
    const uint8_t* probes_rgb, const float* probes_rad_cm, const float* poses,
    const float* cam_deg, SpatialRTCam* cam_scratch,
    SpatialRTProjVert* pv_scratch, int* tile_counts_scratch,
    int* tile_lists_scratch, void* out_frames, int P, int S, int N_cams,
    int V, int T, int L, int W, int H, float fov_deg, float exp_scale,
    int shadow_mode, int mode, int cams_per_world, void* stream_ptr
) {
    if (mode != 1) return int(hipErrorInvalidValue);
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    int tiles_x = (W + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int tiles_y = (H + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    int k_cams = (cams_per_world > 1) ? cams_per_world : 1;
    hipError_t memset_status = hipMemsetAsync(
        tile_counts_scratch, 0, size_t(N_cams) * num_tiles * sizeof(int), stream);
    if (memset_status != hipSuccess) return int(memset_status);
    k_build_cameras<<<(N_cams + 127) / 128, 128, 0, stream>>>(
        cam_deg, nullptr, cam_scratch, N_cams, W, fov_deg, k_cams);
    if (V > 0 && T > 0) {
        dim3 blk_v(128, 1, 1), grd_v((V + 127) / 128, N_cams, 1);
        k_project_and_shade_verts<<<grd_v, blk_v, 0, stream>>>(
            v_pos, v_nrm, v_col, v_link, poses, cam_scratch, pv_scratch,
            N_cams, V, L, W, H, exp_scale);
        dim3 blk_t(128, 1, 1), grd_t((T + 127) / 128, N_cams, 1);
        k_bin_triangles<<<grd_t, blk_t, 0, stream>>>(
            tris, pv_scratch, tile_counts_scratch, tile_lists_scratch,
            N_cams, V, T, W, H, tiles_x, tiles_y);
    }
    // Phase D: group tiles so probe selection runs once per group.
    // Cache optional SPATIALRT_HIP_TARGET_BLOCKS override once; otherwise derive
    // default from cached device multiProcessorCount (15 blocks/CU -> 4560 on MI300X,
    // 1560 on MI210) to avoid over-subscribing smaller Instinct GPUs.
    static const int kEnvTargetBlocks = []() -> int {
        const char* env_tb = getenv("SPATIALRT_HIP_TARGET_BLOCKS");
        if (env_tb && env_tb[0]) {
            int v = atoi(env_tb);
            if (v >= 1) return v;
        }
        return -1;
    }();
    int target_blocks = kEnvTargetBlocks;
    if (target_blocks < 1) {
        static int cached_cu[64] = {0};
        int dev = 0;
        int cu_count = 0;
        if (hipGetDevice(&dev) == hipSuccess && dev >= 0 && dev < 64) {
            cu_count = cached_cu[dev];
            if (cu_count <= 0) {
                if (hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && cu_count > 0) {
                    cached_cu[dev] = cu_count;
                }
            }
        }
        target_blocks = (cu_count > 0) ? (cu_count * 15) : 1536;
    }
    int groups_per_camera = min(num_tiles, max(1, (target_blocks + N_cams - 1) / N_cams));
    int tiles_per_group = (num_tiles + groups_per_camera - 1) / groups_per_camera;
    int num_groups = (num_tiles + tiles_per_group - 1) / tiles_per_group;
    dim3 blk_r(SPATIALRT_TILE_SZ, SPATIALRT_TILE_SZ, 1);
    dim3 grd_r(num_groups, N_cams, 1);
    __half* out_rgbd = reinterpret_cast<__half*>(out_frames);
    if (shadow_mode == 1) {
        k_raster_lightfield_tiles<1><<<grd_r, blk_r, 0, stream>>>(
            probes_pos_cm, probes_rgb, probes_rad_cm, cam_scratch, poses, tris,
            pv_scratch, tile_counts_scratch, tile_lists_scratch, out_rgbd,
            P, S, N_cams, V, L, W, H, tiles_x, tiles_y, tiles_per_group);
    } else {
        k_raster_lightfield_tiles<0><<<grd_r, blk_r, 0, stream>>>(
            probes_pos_cm, probes_rgb, probes_rad_cm, cam_scratch, poses, tris,
            pv_scratch, tile_counts_scratch, tile_lists_scratch, out_rgbd,
            P, S, N_cams, V, L, W, H, tiles_x, tiles_y, tiles_per_group);
    }
    return int(hipGetLastError());
}

SPATIALRT_API int spatialrt_hip_render_lightfield_batch_checked(
    const SpatialRTRenderLightFieldBatchDesc* d
) {
    if (d == nullptr || d->struct_size < sizeof(SpatialRTRenderLightFieldBatchDesc))
        return int(hipErrorInvalidValue);
    if (d->P < 1 || d->P > 4096 || d->S < 2 || d->S > 2048 ||
        d->N_cams < 1 || d->N_cams > 1024 || d->W < 1 || d->W > 2048 ||
        d->H < 1 || d->H > 2048 || d->V < 0 || d->V > 100000 ||
        d->T < 0 || d->T > 4096 || d->L < 0 || d->L > 256 ||
        d->mode != 1 ||
        (d->shadow_mode != 0 && d->shadow_mode != 1) ||
        d->cams_per_world < 1 || d->cams_per_world > d->N_cams ||
        d->N_cams % d->cams_per_world != 0 ||
        d->N_worlds != d->N_cams / d->cams_per_world ||
        !isfinite(d->fov_deg) || d->fov_deg <= 0.0f || d->fov_deg >= 180.0f ||
        !isfinite(d->exp_scale) || d->exp_scale < 0.0f)
        return int(hipErrorInvalidValue);
    const bool is_static = d->V == 0 && d->T == 0 && d->L == 0;
    const bool is_dynamic = d->V > 0 && d->T > 0 && d->L > 0;
    if (!is_static && !is_dynamic) return int(hipErrorInvalidValue);

    size_t image_pixels, total_pixels, probe_texels, tmp, probe_rgb_bytes;
    size_t tiles_per_camera, total_tiles, output_bytes;
    const size_t tiles_x = (size_t(d->W) + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    const size_t tiles_y = (size_t(d->H) + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    if (!spatialrt_checked_mul(size_t(d->W), size_t(d->H), &image_pixels) ||
        !spatialrt_checked_mul(image_pixels, size_t(d->N_cams), &total_pixels) ||
        total_pixels > 268435456u ||
        !spatialrt_checked_mul(size_t(d->S), size_t(d->S), &probe_texels) ||
        !spatialrt_checked_mul(probe_texels, size_t(6), &probe_texels) ||
        !spatialrt_checked_mul(probe_texels, size_t(d->P), &probe_texels) ||
        probe_texels > 100663296u ||
        !spatialrt_checked_mul(probe_texels, size_t(3), &probe_rgb_bytes) ||
        !spatialrt_checked_mul(tiles_x, tiles_y, &tiles_per_camera) ||
        !spatialrt_checked_mul(tiles_per_camera, size_t(d->N_cams), &total_tiles) ||
        total_tiles > SPATIALRT_MAX_LIGHTFIELD_TILES ||
        !spatialrt_checked_mul(total_pixels, size_t(d->mode == 0 ? 3 : 8), &output_bytes))
        return int(hipErrorInvalidValue);
    if (!spatialrt_required(d->probes_pos_cm, d->probes_pos_cm_elements, size_t(d->P) * 3u) ||
        !spatialrt_required(d->probes_rgb, d->probes_rgb_bytes, probe_rgb_bytes) ||
        !spatialrt_required(d->probes_rad_cm, d->probes_rad_cm_elements, probe_texels) ||
        !spatialrt_required(d->cam_deg, d->cam_deg_elements, size_t(d->N_cams) * 6u) ||
        !spatialrt_required(d->cam_scratch, d->cam_scratch_elements, size_t(d->N_cams)) ||
        !spatialrt_required(d->tile_counts_scratch, d->tile_counts_scratch_elements, total_tiles) ||
        !spatialrt_required(d->out_frames, d->out_frames_bytes, output_bytes))
        return int(hipErrorInvalidValue);
    size_t projected_vertices = 0, pose_elements = 0, list_elements = 0;
    if (is_dynamic) {
        if (!spatialrt_checked_mul(size_t(d->V), 3u, &tmp) ||
            !spatialrt_required(d->v_pos, d->v_pos_elements, tmp) ||
            !spatialrt_required(d->v_nrm, d->v_nrm_elements, tmp) ||
            !spatialrt_checked_mul(size_t(d->V), 4u, &tmp) ||
            !spatialrt_required(d->v_col, d->v_col_elements, tmp) ||
            !spatialrt_required(d->v_link, d->v_link_elements, size_t(d->V)) ||
            !spatialrt_checked_mul(size_t(d->T), 3u, &tmp) ||
            !spatialrt_required(d->tris, d->tris_elements, tmp) ||
            !spatialrt_checked_mul(size_t(d->N_worlds), size_t(d->L), &tmp) ||
            !spatialrt_checked_mul(tmp, 7u, &pose_elements) ||
            !spatialrt_required(d->poses, d->poses_elements, pose_elements) ||
            !spatialrt_checked_mul(size_t(d->N_cams), size_t(d->V), &projected_vertices) ||
            !spatialrt_required(d->pv_scratch, d->pv_scratch_elements, projected_vertices) ||
            !spatialrt_checked_mul(total_tiles, size_t(SPATIALRT_MAX_TILE_TRIS), &list_elements) ||
            !spatialrt_required(d->tile_lists_scratch, d->tile_lists_scratch_elements, list_elements))
            return int(hipErrorInvalidValue);
    } else {
        if (!spatialrt_optional(d->v_pos, d->v_pos_elements, 0) ||
            !spatialrt_optional(d->v_nrm, d->v_nrm_elements, 0) ||
            !spatialrt_optional(d->v_col, d->v_col_elements, 0) ||
            !spatialrt_optional(d->v_link, d->v_link_elements, 0) ||
            !spatialrt_optional(d->tris, d->tris_elements, 0) ||
            !spatialrt_optional(d->poses, d->poses_elements, 0) ||
            !spatialrt_optional(d->pv_scratch, d->pv_scratch_elements, 0) ||
            !spatialrt_optional(d->tile_lists_scratch, d->tile_lists_scratch_elements, 0))
            return int(hipErrorInvalidValue);
    }

    // Validate native pointer alignment and all mutable active byte ranges before
    // dispatch. Read-only inputs may alias; mutable buffers may alias neither an
    // input nor one another. No HIP API is called on rejection.
    SpatialRTRange read_ranges[10], mutable_ranges[5];
    size_t read_count = 0, mutable_count = 0;
    auto add_read = [&](const void* p, size_t n, size_t e, size_t a) {
        return spatialrt_make_range(p, n, e, a, &read_ranges[read_count++]);
    };
    auto add_mutable = [&](const void* p, size_t n, size_t e, size_t a) {
        return spatialrt_make_range(p, n, e, a, &mutable_ranges[mutable_count++]);
    };
    if (!add_read(d->probes_pos_cm, size_t(d->P) * 3u, sizeof(float), alignof(float)) ||
        !add_read(d->probes_rgb, probe_rgb_bytes, 1u, 1u) ||
        !add_read(d->probes_rad_cm, probe_texels, sizeof(float), alignof(float)) ||
        !add_read(d->cam_deg, size_t(d->N_cams) * 6u, sizeof(float), alignof(float)) ||
        !add_mutable(d->cam_scratch, size_t(d->N_cams), sizeof(SpatialRTCam), alignof(SpatialRTCam)) ||
        !add_mutable(d->tile_counts_scratch, total_tiles, sizeof(int), alignof(int)) ||
        !add_mutable(d->out_frames, output_bytes, 1u, alignof(__half2)))
        return int(hipErrorInvalidValue);
    if (is_dynamic) {
        if (!add_read(d->v_pos, size_t(d->V) * 3u, sizeof(float), alignof(float)) ||
            !add_read(d->v_nrm, size_t(d->V) * 3u, sizeof(float), alignof(float)) ||
            !add_read(d->v_col, size_t(d->V) * 4u, sizeof(float), alignof(float)) ||
            !add_read(d->v_link, size_t(d->V), sizeof(int), alignof(int)) ||
            !add_read(d->tris, size_t(d->T) * 3u, sizeof(int), alignof(int)) ||
            !add_read(d->poses, pose_elements, sizeof(float), alignof(float)) ||
            !add_mutable(d->pv_scratch, projected_vertices, sizeof(SpatialRTProjVert), alignof(SpatialRTProjVert)) ||
            !add_mutable(d->tile_lists_scratch, list_elements, sizeof(int), alignof(int)))
            return int(hipErrorInvalidValue);
    }
    for (size_t i = 0; i < mutable_count; ++i) {
        for (size_t j = 0; j < read_count; ++j)
            if (spatialrt_overlaps(mutable_ranges[i], read_ranges[j]))
                return int(hipErrorInvalidValue);
        for (size_t j = 0; j < i; ++j)
            if (spatialrt_overlaps(mutable_ranges[i], mutable_ranges[j]))
                return int(hipErrorInvalidValue);
    }

    return spatialrt_hip_render_lightfield_batch(
        d->v_pos, d->v_nrm, d->v_col, d->v_link, d->tris,
        d->probes_pos_cm, d->probes_rgb, d->probes_rad_cm, d->poses,
        d->cam_deg, d->cam_scratch, d->pv_scratch, d->tile_counts_scratch,
        d->tile_lists_scratch, d->out_frames, d->P, d->S, d->N_cams,
        d->V, d->T, d->L, d->W, d->H, d->fov_deg, d->exp_scale,
        d->shadow_mode, d->mode, d->cams_per_world, d->stream);
}
