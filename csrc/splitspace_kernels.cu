// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// SpatialRT Pure-CUDA 4-Kernel SplitSpace Synthesis Operator
// ----------------------------------------------------------------------------
// Kernels:
//   1. k_build_cameras            : Builds pinhole camera basis & world_idx = cam_idx / K
//   2. k_project_and_shade_verts  : Batched SE(3) link FK + ACES PBR vertex shading
//   3. k_bin_triangles            : Lock-free atomic 16x16 screen-space tile binning
//   4. k_raster_lightfield_tiles  : Top-3 LOS probe selection + 5-step fixed-point spherical
//                                   depth intersection + 85cm/35cm discontinuity gating +
//                                   SharedTri[32] 1/z perspective-exact dynamic Z-buffer
//   (plus k_raster_tiles for live G-Buffer SplitSpace background composition)
//
// Runs natively on non-RTX datacenter GPUs (A100/A800 sm_80, H100/H800/H20 sm_90, L40S sm_89)
// and workstation GPUs (RTX 3090 sm_86, RTX 4090 sm_89) with ZERO graphics context.

#define SPATIALRT_EXPORTS 1
#include "splitspace_kernels.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

static constexpr float NEAR_CLIP_CM = 1.2f;

// Resolve coplanar dynamic surfaces by stable primitive ID within FP32 roundoff.
// Background occlusion stays strict; the relative tolerance is about 2 ppm.
template <bool InverseDepth = false>
__device__ __forceinline__ bool prefer_dynamic_depth(float value, float best, int entry, int best_entry, float background) {
    if (InverseDepth ? (value <= background) : (value >= background)) return false;
    float delta = InverseDepth ? (value - best) : (best - value);
    if (best_entry < 0) return delta > 0.0f;
    float tolerance = 1.9073486328125e-6f * fmaxf(fabsf(value), fabsf(best));
    return delta > tolerance || (fabsf(delta) <= tolerance && entry < best_entry);
}

__device__ __forceinline__ SpatialRTProjVert near_intersection(SpatialRTProjVert a, SpatialRTProjVert b) {
    // Canonical edge order makes adjacent triangles compute the same intersection.
    if (a.z_cm > b.z_cm) { SpatialRTProjVert tmp = a; a = b; b = tmp; }
    if (b.z_cm == NEAR_CLIP_CM) return b;
    float t = (NEAR_CLIP_CM - a.z_cm) / (b.z_cm - a.z_cm);
    float bx = b.sx * b.z_cm, by = b.sy * b.z_cm;
    SpatialRTProjVert v;
    v.z_cm = NEAR_CLIP_CM;
    v.inv_z = 1.0f / NEAR_CLIP_CM;
    v.sx = (a.sx + t * (bx - a.sx)) * v.inv_z;
    v.sy = (a.sy + t * (by - a.sy)) * v.inv_z;
    v.r = a.r + t * (b.r - a.r);
    v.g = a.g + t * (b.g - a.g);
    v.b = a.b + t * (b.b - a.b);
    v.pad = (a.pad < -1.5f && b.pad < -1.5f) ? -2.0f : 0.0f;
    return v;
}

__device__ __forceinline__ int clip_near_triangle(
    SpatialRTProjVert a, SpatialRTProjVert b, SpatialRTProjVert c, SpatialRTProjVert* polygon) {
    if (a.z_cm >= NEAR_CLIP_CM && b.z_cm >= NEAR_CLIP_CM && c.z_cm >= NEAR_CLIP_CM) {
        polygon[0] = a; polygon[1] = b; polygon[2] = c;
        return 3;
    }
    SpatialRTProjVert input[3] = {a, b, c};
    SpatialRTProjVert previous = c;
    bool was_inside = previous.z_cm >= NEAR_CLIP_CM;
    int count = 0;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        SpatialRTProjVert current = input[i];
        bool inside = current.z_cm >= NEAR_CLIP_CM;
        if (inside != was_inside) polygon[count++] = near_intersection(previous, current);
        if (inside) polygon[count++] = current;
        previous = current;
        was_inside = inside;
    }
    return count;
}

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

__device__ __forceinline__ float linear_to_srgb(float x) {
    x = fminf(fmaxf(x, 0.0f), 1.0f);
    return x <= 0.0031308f ? 12.92f * x : 1.055f * powf(x, 1.0f / 2.4f) - 0.055f;
}

__device__ __forceinline__ float aces_tonemap_srgb(float x, float exp_scale) {
    x = fmaxf(x * exp_scale, 0.0f);
    float num = x * (2.51f * x + 0.03f);
    float den = x * (2.43f * x + 0.59f) + 0.14f;
    float lin = fminf(fmaxf(num / den, 0.0f), 1.0f);
    return linear_to_srgb(lin);
}

template <bool UseDR = false>
__global__ void k_build_cameras(
    const float* __restrict__ cam_deg,            // [N_cams, 6]: cx, cy, cz (cm), pitch, yaw, roll (deg)
    const int* __restrict__ bg_indices,           // [N_cams] optional background index
    const float* __restrict__ cam_intrinsics_dr,  // [N_cams, 3] optional (focal_px, cx_px, cy_px)
    SpatialRTCam* __restrict__ out_cams,          // [N_cams]
    int N_cams,
    int W,
    int H,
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

    oc.fwd[0] = cp * cy;
    oc.fwd[1] = cp * sy;
    oc.fwd[2] = sp;

    oc.right[0] = sr * sp * cy - cr * sy;
    oc.right[1] = sr * sp * sy + cr * cy;
    oc.right[2] = -sr * cp;
    oc.pad2 = 0.0f;

    oc.up[0] = -(cr * sp * cy + sr * sy);
    oc.up[1] = cy * sr - cr * sp * sy;
    oc.up[2] = cr * cp;

    if (UseDR && cam_intrinsics_dr != nullptr) {
        const float* intr = cam_intrinsics_dr + i * 3;
        oc.focal = intr[0];
        oc.cx = intr[1];
        oc.cy = intr[2];
    } else {
        oc.focal = 0.5f * float(W) / tanf(0.5f * fov_deg * deg2rad);
        oc.cx = 0.5f * float(W);
        oc.cy = 0.5f * float(H);
    }
    oc.bg_idx = bg_indices ? bg_indices[i] : 0;
    oc.world_idx = (cams_per_world > 1) ? (i / cams_per_world) : i;
    oc.pad3[0] = 0;
    oc.pad3[1] = 0;
    out_cams[i] = oc;
}

template <bool UseDR = false>
__global__ void k_project_and_shade_verts(
    const float* __restrict__ v_pos,           // [V, 3] link-local cm
    const float* __restrict__ v_nrm,           // [V, 3] link-local unit normal
    const float* __restrict__ v_col,           // [V, 4] linear r, g, b, roughness
    const int* __restrict__ v_link,            // [V] link index 0..L-1
    const float* __restrict__ poses,           // [N_worlds, L, 7] world cm + qx,qy,qz,qw
    const SpatialRTCam* __restrict__ cams,     // [N_cams]
    const float* __restrict__ link_mat_dr,     // [N_worlds, L, 4] optional albedo/roughness DR
    const float* __restrict__ world_light_dr,  // [N_worlds, 4] optional sun dir + dyn exposure DR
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
    float cx = UseDR ? cam.cx : (0.5f * float(W));
    float cy = UseDR ? cam.cy : (0.5f * float(H));
    if (z_cm >= NEAR_CLIP_CM) {
        float inv_z = 1.0f / z_cm;
        pv.inv_z = inv_z;
        pv.sx = cx + cam.focal * f3_dot(rel, right) * inv_z;
        pv.sy = cy - cam.focal * f3_dot(rel, up) * inv_z;
    } else {
        pv.inv_z = 0.0f;
        pv.sx = cx * z_cm + cam.focal * f3_dot(rel, right);
        pv.sy = cy * z_cm - cam.focal * f3_dot(rel, up);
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

    if (UseDR && link_mat_dr != nullptr) {
        const float* lm = link_mat_dr + (size_t(world_i) * L + lid) * 4;
        float mw = lm[3];
        if (mw >= 0.0f) {
            base_c = make_float3(
                fminf(fmaxf(lm[0], 0.0f), 1.0f),
                fminf(fmaxf(lm[1], 0.0f), 1.0f),
                fminf(fmaxf(lm[2], 0.0f), 1.0f)
            );
            if (rough >= 0.0f) {
                rough = fminf(fmaxf(mw, 0.03f), 0.98f);
            } else {
                base_c = make_float3(linear_to_srgb(base_c.x), linear_to_srgb(base_c.y), linear_to_srgb(base_c.z));
            }
        } else {
            base_c = make_float3(
                fminf(fmaxf(base_c.x * lm[0], 0.0f), 1.0f),
                fminf(fmaxf(base_c.y * lm[1], 0.0f), 1.0f),
                fminf(fmaxf(base_c.z * lm[2], 0.0f), 1.0f)
            );
            if (rough >= 0.0f) {
                rough = fminf(fmaxf(rough + (-mw - 1.0f), 0.03f), 0.98f);
            }
        }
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
    float exp_eff = exp_scale;
    if (UseDR && world_light_dr != nullptr) {
        const float* wl = world_light_dr + size_t(world_i) * 4;
        l_sun = f3_norm(make_float3(wl[0], wl[1], wl[2]));
        exp_eff = exp_scale * wl[3];
    }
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

    pv.r = aces_tonemap_srgb(lin_r, exp_eff);
    pv.g = aces_tonemap_srgb(lin_g, exp_eff);
    pv.b = aces_tonemap_srgb(lin_b, exp_eff);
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

    const SpatialRTProjVert* pv = pv_all + size_t(cam_i) * V;
    int i0 = tris[tid * 3 + 0];
    int i1 = tris[tid * 3 + 1];
    int i2 = tris[tid * 3 + 2];

    SpatialRTProjVert polygon[4];
    int count = clip_near_triangle(pv[i0], pv[i1], pv[i2], polygon);
    for (int piece = 0; piece < count - 2; ++piece) {
        SpatialRTProjVert v0 = polygon[0], v1 = polygon[piece + 1], v2 = polygon[piece + 2];
        float area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v1.sy - v0.sy) * (v2.sx - v0.sx);
        if (fabsf(area) < 1e-4f) continue;

        float min_x = fminf(v0.sx, fminf(v1.sx, v2.sx));
        float max_x = fmaxf(v0.sx, fmaxf(v1.sx, v2.sx));
        float min_y = fminf(v0.sy, fminf(v1.sy, v2.sy));
        float max_y = fmaxf(v0.sy, fmaxf(v1.sy, v2.sy));

        if (max_x < 0.0f || min_x >= float(W) || max_y < 0.0f || min_y >= float(H)) continue;

        int tx0 = int(floorf(fmaxf(0.0f, min_x))) / SPATIALRT_TILE_SZ;
        int tx1 = int(floorf(fminf(float(W - 1), max_x))) / SPATIALRT_TILE_SZ;
        int ty0 = int(floorf(fmaxf(0.0f, min_y))) / SPATIALRT_TILE_SZ;
        int ty1 = int(floorf(fminf(float(H - 1), max_y))) / SPATIALRT_TILE_SZ;

        int num_tiles = tiles_x * tiles_y;
        size_t env_tile_base = size_t(cam_i) * num_tiles;

        for (int ty = ty0; ty <= ty1; ++ty) {
            for (int tx = tx0; tx <= tx1; ++tx) {
                size_t flat_tile = env_tile_base + ty * tiles_x + tx;
                int slot = atomicAdd(&tile_counts[flat_tile], 1);
                if (slot < SPATIALRT_MAX_TILE_TRIS) {
                    // Low bit selects the second triangle of a clipped quad.
                    tile_lists[flat_tile * SPATIALRT_MAX_TILE_TRIS + slot] = tid * 2 + piece;
                }
            }
        }
    }
}

struct SharedTri {
    float x0, y0, z0, r0, g0, b0;
    float x1, y1, z1, r1, g1, b1;
    float x2, y2, z2, r2, g2, b2;
    float inv_area;
    float mat;
    int entry;
};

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

__device__ __forceinline__ float3 eval_natural_oak_wood_srgb(float wx_cm, float wy_cm, float shade_mul) {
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

// Per-world 3D world-space procedural tabletop surface DR (4 material families, 0 texture VRAM):
// tbl_dr[0]: style (0=wood planks, 1=matte ESD lab pad, 2=2-tone checkerboard, 3=terrazzo/granite stone)
// tbl_dr[1..2]: spatial seed offset (off_u, off_v) + derived 2D orientation
// tbl_dr[3]: frequency scale multiplier
// tbl_dr[4..6]: base sRGB color (r, g, b)
// tbl_dr[7]: pattern contrast [0.05 .. 1.6]
__device__ __forceinline__ float3 eval_dr_tabletop_srgb(
    float wx_cm, float wy_cm, float shade_mul, const float* __restrict__ tbl_dr
) {
    int style = int(tbl_dr[0] + 0.5f);
    float off_u = tbl_dr[1];
    float off_v = tbl_dr[2];
    float sc = fmaxf(tbl_dr[3], 0.20f);
    float3 c_base = make_float3(tbl_dr[4], tbl_dr[5], tbl_dr[6]);
    float contrast = fminf(fmaxf(tbl_dr[7], 0.05f), 1.6f);

    float theta = (hash2d_oak(off_u * 0.037f, off_v * 0.053f) - 0.5f) * 3.14159265f;
    float st, ct;
    sincosf(theta, &st, &ct);
    float ru = (wx_cm * ct - wy_cm * st) * sc + off_u;
    float rv = (wx_cm * st + wy_cm * ct) * sc + off_v;

    float3 rgb = c_base;
    if (style == 0) {
        float plank_w = 22.0f;
        float pid = floorf(rv / plank_w);
        float v_loc = rv - pid * plank_w - 0.5f * plank_w;
        float p_seed = hash2d_oak(pid * 3.7f + off_u * 0.01f, 1.9f);
        float u_off = ru + p_seed * 95.0f;
        float n1 = vnoise2d_oak(u_off * 0.048f, rv * 0.20f);
        float n2 = vnoise2d_oak(u_off * 0.16f, rv * 0.65f);
        float n3 = vnoise2d_oak(u_off * 0.72f, rv * 5.20f);
        float warp = (n1 - 0.5f) * 2.5f + (n2 - 0.5f) * 0.80f;
        float cx_arch = (p_seed - 0.5f) * 9.5f;
        float rad = sqrtf((v_loc - cx_arch) * (v_loc - cx_arch) * 1.85f + (u_off * 0.078f) * (u_off * 0.078f) + 6.0f) + warp;
        float ring = powf(fminf(fmaxf(0.5f + 0.5f * sinf(rad * 3.45f), 0.0f), 1.0f), 0.60f);
        float fibers = 0.5f + 0.5f * sinf(rv * 10.5f + warp * 3.4f + n3 * 2.1f);
        float grain_t = fminf(fmaxf(0.68f * ring + 0.20f * fibers + 0.12f * n2, 0.0f), 1.0f);
        float plank_tint = 0.96f + 0.07f * p_seed;
        float lo = fmaxf(0.15f, 1.0f - 0.26f * contrast);
        float hi = 1.0f + 0.22f * contrast;
        float m = (lo + (hi - lo) * grain_t) * plank_tint;
        rgb = f3_mul(c_base, m);
    } else if (style == 1) {
        float micro = vnoise2d_oak(ru * 1.65f, rv * 1.65f);
        float macro = vnoise2d_oak(ru * 0.055f, rv * 0.055f);
        float m = 1.0f + contrast * (0.09f * (micro - 0.5f) + 0.14f * (macro - 0.5f));
        rgb = f3_mul(c_base, m);
    } else if (style == 2) {
        float cell_cm = 11.0f;
        float gx = ru / cell_cm;
        float gy = rv / cell_cm;
        float fx = gx - floorf(gx);
        float fy = gy - floorf(gy);
        float ax = fminf(fx, 1.0f - fx);
        float ay = fminf(fy, 1.0f - fy);
        float edge = fminf(fmaxf(fminf(ax, ay) * 18.0f, 0.0f), 1.0f);
        float parity = fmodf(fabsf(floorf(gx) + floorf(gy)), 2.0f);
        float pat = 0.5f + (parity - 0.5f) * edge;
        float grain = 0.97f + 0.06f * vnoise2d_oak(ru * 1.1f, rv * 1.1f);
        float lo = fmaxf(0.10f, 1.0f - 0.45f * contrast);
        float hi = 1.0f + 0.30f * contrast;
        float m = (lo + (hi - lo) * pat) * grain;
        rgb = f3_mul(c_base, m);
    } else {
        float n1 = vnoise2d_oak(ru * 0.22f, rv * 0.22f);
        float n2 = vnoise2d_oak(ru * 0.85f, rv * 0.85f);
        float n3 = vnoise2d_oak(ru * 2.90f, rv * 2.90f);
        float fbm = 0.50f * n1 + 0.32f * n2 + 0.18f * n3;
        float chip_hi = (n3 > 0.78f) ? 0.22f : 0.0f;
        float chip_lo = (n2 < 0.20f && n3 < 0.35f) ? -0.20f : 0.0f;
        float m = 1.0f + contrast * ((fbm - 0.5f) * 0.45f + chip_hi + chip_lo);
        rgb = f3_mul(c_base, m);
    }

    return make_float3(
        fminf(fmaxf(rgb.x * shade_mul, 0.0f), 1.0f),
        fminf(fmaxf(rgb.y * shade_mul, 0.0f), 1.0f),
        fminf(fmaxf(rgb.z * shade_mul, 0.0f), 1.0f)
    );
}

template <bool UseDR = false>
__global__ void k_raster_tiles(
    const uint8_t* __restrict__ bg_rgb,            // [B_bg, H, W, 3] sRGB uint8
    const float* __restrict__ bg_depth_cm,         // [B_bg, H, W] planar depth cm
    const SpatialRTCam* __restrict__ cams,         // [N_cams]
    const float* __restrict__ poses,               // [N_worlds, L, 7]
    const int* __restrict__ tris,                  // [T, 3]
    const SpatialRTProjVert* __restrict__ pv_all,  // [N_cams, V]
    const int* __restrict__ tile_counts,           // [N_cams * num_tiles]
    const int* __restrict__ tile_lists,            // [N_cams * num_tiles * SPATIALRT_MAX_TILE_TRIS]
    const float* __restrict__ world_table_dr,      // [N_worlds, 8] optional tabletop DR
    uint8_t* __restrict__ out_rgb_u8,              // [N_cams, H, W, 3] if mode == 0
    __half* __restrict__ out_rgbd_f16,             // [N_cams, H, W, 4] if mode == 1
    int N_cams,
    int V,
    int L,
    int W,
    int H,
    int tiles_x,
    int tiles_y,
    int mode
) {
    __shared__ SharedTri s_tris[32];

    int tile_idx = blockIdx.x;
    int cam_i = blockIdx.y;
    int tx = tile_idx % tiles_x;
    int ty = tile_idx / tiles_x;

    int px = tx * SPATIALRT_TILE_SZ + threadIdx.x;
    int py = ty * SPATIALRT_TILE_SZ + threadIdx.y;
    int lin_tid = threadIdx.y * SPATIALRT_TILE_SZ + threadIdx.x;
    bool valid_px = (px < W && py < H);

    SpatialRTCam cam = cams[cam_i];
    int world_i = cam.world_idx;
    int bg_i = cam.bg_idx;
    size_t bg_px_off = (size_t(bg_i) * H + min(py, H - 1)) * W + min(px, W - 1);

    float best_r = 0.0f, best_g = 0.0f, best_b = 0.0f;
    float best_z = 1e9f;
    float best_mat = 0.0f;
    int best_entry = -1;

    if (valid_px) {
        best_r = float(bg_rgb[bg_px_off * 3 + 0]) * (1.0f / 255.0f);
        best_g = float(bg_rgb[bg_px_off * 3 + 1]) * (1.0f / 255.0f);
        best_b = float(bg_rgb[bg_px_off * 3 + 2]) * (1.0f / 255.0f);
        float dz = bg_depth_cm[bg_px_off];
        best_z = (dz > 1.0f) ? dz : 1e9f;

        if (best_z < 380.0f && L >= 12) {
            float rx = (float(px) + 0.5f - 0.5f * float(W)) / cam.focal;
            float ry = (0.5f * float(H) - (float(py) + 0.5f)) / cam.focal;
            float3 w_pt = make_float3(
                cam.eye[0] + best_z * (cam.fwd[0] + rx * cam.right[0] + ry * cam.up[0]),
                cam.eye[1] + best_z * (cam.fwd[1] + rx * cam.right[1] + ry * cam.up[1]),
                cam.eye[2] + best_z * (cam.fwd[2] + rx * cam.right[2] + ry * cam.up[2])
            );
            const float* env_tf = poses + size_t(world_i) * L * 7;
            float sh_atten = 1.0f;
            const int caster_ids[4] = {0, 6, 8, 11};
            const float caster_rad[4] = {9.5f, 7.5f, 6.8f, 5.2f};
            for (int ci = 0; ci < 4; ++ci) {
                const float* ctf = env_tf + caster_ids[ci] * 7;
                float dz_c = ctf[2] - w_pt.z;
                if (dz_c > -1.5f && dz_c < 55.0f) {
                    float sx_proj = ctf[0] + 0.22f * fmaxf(dz_c, 0.0f);
                    float sy_proj = ctf[1] + 0.16f * fmaxf(dz_c, 0.0f);
                    float dx = w_pt.x - sx_proj;
                    float dy = w_pt.y - sy_proj;
                    float r_eff = caster_rad[ci] + 0.14f * fmaxf(dz_c, 0.0f);
                    float d2 = (dx * dx + dy * dy) / (r_eff * r_eff);
                    if (d2 < 1.8f) {
                        float strength = (ci == 3 ? 0.34f : 0.22f) * expf(-1.6f * d2) / (1.0f + 0.03f * fmaxf(dz_c, 0.0f));
                        sh_atten *= (1.0f - strength);
                    }
                }
            }
            best_r *= sh_atten;
            best_g *= sh_atten;
            best_b *= (sh_atten * 0.98f + 0.02f);
        }
    }

    const float background_z = best_z;
    int num_tiles = tiles_x * tiles_y;
    size_t flat_tile = size_t(cam_i) * num_tiles + tile_idx;
    int count = min(tile_counts[flat_tile], SPATIALRT_MAX_TILE_TRIS);
    const SpatialRTProjVert* pv = pv_all + size_t(cam_i) * V;

    float sample_x = float(px) + 0.5f;
    float sample_y = float(py) + 0.5f;

    for (int base = 0; base < count; base += 32) {
        int chunk = min(32, count - base);
        if (lin_tid < chunk) {
            int entry = tile_lists[flat_tile * SPATIALRT_MAX_TILE_TRIS + base + lin_tid];
            int tri_id = entry >> 1;
            SpatialRTProjVert a = pv[tris[tri_id * 3 + 0]];
            SpatialRTProjVert b = pv[tris[tri_id * 3 + 1]];
            SpatialRTProjVert c = pv[tris[tri_id * 3 + 2]];
            if (a.z_cm < NEAR_CLIP_CM || b.z_cm < NEAR_CLIP_CM || c.z_cm < NEAR_CLIP_CM) {
                SpatialRTProjVert polygon[4];
                clip_near_triangle(a, b, c, polygon);
                int piece = entry & 1;
                a = polygon[0]; b = polygon[piece + 1]; c = polygon[piece + 2];
            }
            float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
            SharedTri st;
            if (area < 0.0f) {
                SpatialRTProjVert tmp = b; b = c; c = tmp;
                area = -area;
            }
            st.x0 = a.sx; st.y0 = a.sy; st.z0 = a.inv_z; st.r0 = a.r; st.g0 = a.g; st.b0 = a.b;
            st.x1 = b.sx; st.y1 = b.sy; st.z1 = b.inv_z; st.r1 = b.r; st.g1 = b.g; st.b1 = b.b;
            st.x2 = c.sx; st.y2 = c.sy; st.z2 = c.inv_z; st.r2 = c.r; st.g2 = c.g; st.b2 = c.b;
            st.inv_area = (area > 1e-6f) ? (1.0f / area) : 0.0f;
            st.mat = (a.pad < -1.5f && b.pad < -1.5f && c.pad < -1.5f) ? -2.0f : 0.0f;
            st.entry = entry;
            s_tris[lin_tid] = st;
        }
        __syncthreads();

        if (valid_px) {
            #pragma unroll 4
            for (int k = 0; k < chunk; ++k) {
                const SharedTri& t = s_tris[k];
                if (t.inv_area == 0.0f) continue;
                float w0 = (t.x2 - t.x1) * (sample_y - t.y1) - (t.y2 - t.y1) * (sample_x - t.x1);
                float w1 = (t.x0 - t.x2) * (sample_y - t.y2) - (t.y0 - t.y2) * (sample_x - t.x2);
                float w2 = (t.x1 - t.x0) * (sample_y - t.y0) - (t.y1 - t.y0) * (sample_x - t.x0);
                if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) {
                    w0 *= t.inv_area;
                    w1 *= t.inv_area;
                    w2 *= t.inv_area;
                    float iz = w0 * t.z0 + w1 * t.z1 + w2 * t.z2;
                    if (iz > 1e-6f) {
                        float z_cm = 1.0f / iz;
                        if (prefer_dynamic_depth(z_cm, best_z, t.entry, best_entry, background_z)) {
                            best_z = z_cm;
                            best_entry = t.entry;
                            // Vertex attributes vary on the surface, not affinely on screen.
                            // Use the same reciprocal-depth correction as the depth buffer.
                            const float u0 = w0 * t.z0 * z_cm;
                            const float u1 = w1 * t.z1 * z_cm;
                            const float u2 = w2 * t.z2 * z_cm;
                            best_r = u0 * t.r0 + u1 * t.r1 + u2 * t.r2;
                            best_g = u0 * t.g0 + u1 * t.g1 + u2 * t.g2;
                            best_b = u0 * t.b0 + u1 * t.b1 + u2 * t.b2;
                            best_mat = t.mat;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!valid_px) return;
    if (best_mat < -1.5f && best_z < 1e7f) {
        float rx_o = (float(px) + 0.5f - 0.5f * float(W)) / cam.focal;
        float ry_o = (0.5f * float(H) - (float(py) + 0.5f)) / cam.focal;
        float3 hit_w = make_float3(
            cam.eye[0] + best_z * (cam.fwd[0] + rx_o * cam.right[0] + ry_o * cam.up[0]),
            cam.eye[1] + best_z * (cam.fwd[1] + rx_o * cam.right[1] + ry_o * cam.up[1]),
            cam.eye[2] + best_z * (cam.fwd[2] + rx_o * cam.right[2] + ry_o * cam.up[2])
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
        float3 oak_c = (UseDR && world_table_dr != nullptr)
            ? eval_dr_tabletop_srgb(hit_w.x, hit_w.y, ao * vign, world_table_dr + size_t(world_i) * 8)
            : eval_natural_oak_wood_srgb(hit_w.x, hit_w.y, ao * vign);
        best_r = oak_c.x;
        best_g = oak_c.y;
        best_b = oak_c.z;
    }
    size_t out_px = (size_t(cam_i) * H + py) * W + px;
    if (mode == 0) {
        out_rgb_u8[out_px * 3 + 0] = uint8_t(fminf(fmaxf(best_r * 255.0f + 0.5f, 0.0f), 255.0f));
        out_rgb_u8[out_px * 3 + 1] = uint8_t(fminf(fmaxf(best_g * 255.0f + 0.5f, 0.0f), 255.0f));
        out_rgb_u8[out_px * 3 + 2] = uint8_t(fminf(fmaxf(best_b * 255.0f + 0.5f, 0.0f), 255.0f));
    } else {
        out_rgbd_f16[out_px * 4 + 0] = __float2half(best_r);
        out_rgbd_f16[out_px * 4 + 1] = __float2half(best_g);
        out_rgbd_f16[out_px * 4 + 2] = __float2half(best_b);
        float d_m = (best_z < 1e8f) ? (best_z * 0.01f) : 0.0f;
        out_rgbd_f16[out_px * 4 + 3] = __float2half(d_m);
    }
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

__device__ __forceinline__ float sample_probe_depth_bilin(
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
    // Edge-preserving depth interpolation across occlusion discontinuities
    float d_min = fminf(fminf(d00, d10), fminf(d01, d11));
    float d_max = fmaxf(fmaxf(d00, d10), fmaxf(d01, d11));
    if (d_max - d_min > 85.0f) {
        int ix = min(max(int(fx + 0.5f), 0), S - 1);
        int iy = min(max(int(fy + 0.5f), 0), S - 1);
        return probe_rad_cm[base + iy * S + ix];
    }
    return (1.0f - wx) * (1.0f - wy) * d00 + wx * (1.0f - wy) * d10 + (1.0f - wx) * wy * d01 + wx * wy * d11;
}

__device__ __forceinline__ void sample_probe_rgbd_bilin(
    const uint8_t* __restrict__ probe_rgb,
    const float* __restrict__ probe_rad_cm,
    cudaTextureObject_t rgb_texture,
    int p_idx,
    int texture_rows,
    int S,
    float3 dir,
    float3& out_rgb,
    float& out_depth
) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    int x0 = int(fx), y0 = int(fy);
    int x1 = min(x0 + 1, S - 1), y1 = min(y0 + 1, S - 1);
    float wx = fx - float(x0), wy = fy - float(y0);
    size_t base = size_t(face) * S * S;
    size_t i00 = base + y0 * S + x0;
    size_t i10 = base + y0 * S + x1;
    size_t i01 = base + y1 * S + x0;
    size_t i11 = base + y1 * S + x1;
    float d00 = probe_rad_cm[i00];
    float d10 = probe_rad_cm[i10];
    float d01 = probe_rad_cm[i01];
    float d11 = probe_rad_cm[i11];
    float d_min = fminf(fminf(d00, d10), fminf(d01, d11));
    float d_max = fmaxf(fmaxf(d00, d10), fmaxf(d01, d11));
    if (d_max - d_min > 85.0f) {
        int ix = min(max(int(fx + 0.5f), 0), S - 1);
        int iy = min(max(int(fy + 0.5f), 0), S - 1);
        out_depth = probe_rad_cm[base + iy * S + ix];
    } else {
        out_depth = (1.0f - wx) * (1.0f - wy) * d00 + wx * (1.0f - wy) * d10 + (1.0f - wx) * wy * d01 + wx * wy * d11;
    }
    if (rgb_texture != 0) {
        float u = fminf(float(face * S) + fx, float(face * S + S - 1)) + 0.5f;
        float v = fminf(float(p_idx * S) + fy, float(p_idx * S + S - 1)) + 0.5f;
        float4 c = tex2D<float4>(rgb_texture, u, v);
        out_rgb = make_float3(c.x, c.y, c.z);
    } else {
        const uint8_t* p00 = probe_rgb + i00 * 3;
        const uint8_t* p10 = probe_rgb + i10 * 3;
        const uint8_t* p01 = probe_rgb + i01 * 3;
        const uint8_t* p11 = probe_rgb + i11 * 3;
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
}

__device__ __forceinline__ float sample_probe_depth_nn_face(
    const float* __restrict__ probe_rad_cm, int S, float3 dir
) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    int ix = min(max(int(fx + 0.5f), 0), S - 1);
    int iy = min(max(int(fy + 0.5f), 0), S - 1);
    return probe_rad_cm[(size_t(face) * S + iy) * S + ix];
}

__device__ __forceinline__ void trace_single_probe(
    const uint8_t* __restrict__ probe_rgb,
    const float* __restrict__ probe_rad_cm,
    cudaTextureObject_t rgb_texture,
    int p_idx,
    int texture_rows,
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
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        float3 u = make_float3(
            fmaf(d.x, t, e_minus_p.x),
            fmaf(d.y, t, e_minus_p.y),
            fmaf(d.z, t, e_minus_p.z)
        );
        float r_s = (it < 2)
            ? sample_probe_depth_nn_face(probe_rad_cm, S, u)
            : sample_probe_depth_bilin(probe_rad_cm, S, u);
        float inv_u = rsqrtf(fmaxf(f3_dot(u, u), 1e-12f));
        float t_next = fmaxf(1.5f, fmaf(r_s * (dp_dot + t), inv_u, -dp_dot));
        if (it >= 2 && __all_sync(__activemask(), fabsf(t_next - t) < 0.05f)) {
            t = t_next;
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
    sample_probe_rgbd_bilin(probe_rgb, probe_rad_cm, rgb_texture, p_idx, texture_rows, S, u_fin, out_rgb, r_prb);
    out_rel_err = fabsf(r_act - r_prb) / fmaxf(fminf(r_act, r_prb), 40.0f);
    out_t = t;
}

template <bool UseDR = false, bool HAS_DYNAMIC = true>
__global__ void k_raster_lightfield_tiles(
    const float* __restrict__ probes_pos_cm,       // [P, 3] world cm
    const uint8_t* __restrict__ probes_rgb,        // [P, 6, S, S, 3] sRGB uint8
    const float* __restrict__ probes_rad_cm,       // [P, 6, S, S] radial distance cm
    cudaTextureObject_t rgb_texture,
    const SpatialRTCam* __restrict__ cams,         // [N_cams]
    const float* __restrict__ poses,               // [N_worlds, L, 7]
    const int* __restrict__ tris,                  // [T, 3]
    const SpatialRTProjVert* __restrict__ pv_all,  // [N_cams, V]
    const int* __restrict__ tile_counts,           // [N_cams * num_tiles]
    const int* __restrict__ tile_lists,            // [N_cams * num_tiles * SPATIALRT_MAX_TILE_TRIS]
    const float* __restrict__ world_table_dr,      // [N_worlds, 8] optional tabletop DR
    uint8_t* __restrict__ out_rgb_u8,              // [N_cams, H, W, 3] if mode == 0
    __half* __restrict__ out_rgbd_f16,             // [N_cams, H, W, 4] if mode == 1
    int P,
    int S,
    int N_cams,
    int V,
    int L,
    int W,
    int H,
    int tiles_x,
    int tiles_y,
    int shadow_mode,
    int mode,
    int tiles_per_group
) {
    __shared__ SharedTri s_tris[HAS_DYNAMIC ? 32 : 1];
    __shared__ int s_pidx[3];
    __shared__ float s_pw[3];
    __shared__ float3 s_ppos[3];
    __shared__ const float* s_prad[3];
    __shared__ const uint8_t* s_prgb[3];
    __shared__ int s_kcount;

    int cam_i = blockIdx.y;
    int lin_tid = threadIdx.y * SPATIALRT_TILE_SZ + threadIdx.x;

    SpatialRTCam cam = cams[cam_i];
    int world_i = cam.world_idx;
    float3 eye = make_float3(cam.eye[0], cam.eye[1], cam.eye[2]);
    float3 fwd = make_float3(cam.fwd[0], cam.fwd[1], cam.fwd[2]);
    float3 right = make_float3(cam.right[0], cam.right[1], cam.right[2]);
    float3 up = make_float3(cam.up[0], cam.up[1], cam.up[2]);

    // Thread 0 selects top-3 line-of-sight visible 360-degree probes once for this camera's tile group
    if (lin_tid == 0) {
        int k_use = min(P, 3);
        s_kcount = k_use;
        float best_score[3] = {1e30f, 1e30f, 1e30f};
        float best_d2[3] = {1e30f, 1e30f, 1e30f};
        int best_i[3] = {0, 0, 0};
        for (int pi = 0; pi < P; ++pi) {
            float dx = eye.x - probes_pos_cm[pi * 3 + 0];
            if (fabsf(dx) > 4500.0f) continue;
            float dy = eye.y - probes_pos_cm[pi * 3 + 1];
            if (fabsf(dy) > 4500.0f) continue;
            float dz = eye.z - probes_pos_cm[pi * 3 + 2];
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= best_score[2]) continue;
            float dist_cm = sqrtf(d2);
            float score = d2;
            if (dist_cm > 8.0f) {
                float wall_r = sample_probe_depth_nn(probes_rad_cm, pi, S, make_float3(dx, dy, dz));
                if (dist_cm > wall_r + 12.0f) {
                    score = d2 + 1.0e9f;
                }
            }
            if (score < best_score[0]) {
                best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                best_score[1] = best_score[0]; best_d2[1] = best_d2[0]; best_i[1] = best_i[0];
                best_score[0] = score;         best_d2[0] = d2;         best_i[0] = pi;
            } else if (score < best_score[1]) {
                best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                best_score[1] = score;         best_d2[1] = d2;         best_i[1] = pi;
            } else if (score < best_score[2]) {
                best_score[2] = score;         best_d2[2] = d2;         best_i[2] = pi;
            }
        }
        float wsum = 0.0f;
        for (int k = 0; k < k_use; ++k) {
            int pid = best_i[k];
            s_pidx[k] = pid;
            s_ppos[k] = make_float3(probes_pos_cm[pid * 3 + 0], probes_pos_cm[pid * 3 + 1], probes_pos_cm[pid * 3 + 2]);
            s_prad[k] = probes_rad_cm + size_t(pid) * 6 * S * S;
            s_prgb[k] = probes_rgb + size_t(pid) * 6 * S * S * 3;
            float dist_cm = sqrtf(best_d2[k]);
            float wk = 1.0f / (6.0f + dist_cm * 0.035f * dist_cm);
            if (best_score[k] >= 1.0e9f && k > 0) wk *= 1e-4f;
            if (k == 2) wk *= 0.25f;
            s_pw[k] = wk;
            wsum += wk;
        }
        float inv_w = 1.0f / fmaxf(wsum, 1e-8f);
        for (int k = 0; k < k_use; ++k) s_pw[k] *= inv_w;
    }
    __syncthreads();

    int group_end = min((int(blockIdx.x) + 1) * tiles_per_group, tiles_x * tiles_y);
    for (int tile_idx = int(blockIdx.x) * tiles_per_group; tile_idx < group_end; ++tile_idx) {
        int tx = tile_idx % tiles_x;
        int ty = tile_idx / tiles_x;
        int px = tx * SPATIALRT_TILE_SZ + threadIdx.x;
        int py = ty * SPATIALRT_TILE_SZ + threadIdx.y;
        bool valid_px = (px < W && py < H);

        float best_r = 0.0f, best_g = 0.0f, best_b = 0.0f;
        float best_z = 1e9f;
        float best_mat = 0.0f;
        int best_entry = -1;

        if (valid_px) {
            float cx = UseDR ? cam.cx : (0.5f * float(W));
            float cy = UseDR ? cam.cy : (0.5f * float(H));
            float rx = (float(px) + 0.5f - cx) / cam.focal;
            float ry = (cy - (float(py) + 0.5f)) / cam.focal;
            float3 raw_ray = make_float3(
                fwd.x + rx * right.x + ry * up.x,
                fwd.y + rx * right.y + ry * up.y,
                fwd.z + rx * right.z + ry * up.z
            );
            float inv_rlen = rsqrtf(fmaxf(f3_dot(raw_ray, raw_ray), 1e-12f));
            float3 d = f3_mul(raw_ray, inv_rlen);
            float cos_fwd = f3_dot(d, fwd);

            float d_init0 = sample_probe_depth_nn(probes_rad_cm, s_pidx[0], S, d);
            float d_init1 = (s_kcount > 1) ? sample_probe_depth_nn(probes_rad_cm, s_pidx[1], S, d) : d_init0;
            float t_min_seed = fminf(d_init0, d_init1);

            float acc_w = 0.0f;
            float3 acc_rgb = make_float3(0.0f, 0.0f, 0.0f);
            float best_err = 1e9f;
            float best_t_ray = d_init0;

            for (int k = 0; k < s_kcount; ++k) {
                float3 prgb;
                float pt, perr;
                float seed_k = (k == 0) ? t_min_seed
                    : (k == 1) ? d_init1
                    : sample_probe_depth_nn(probes_rad_cm, s_pidx[k], S, d);
                trace_single_probe(s_prgb[k], s_prad[k], rgb_texture, s_pidx[k], P * 6 * S, s_ppos[k], S, eye, d, seed_k, prgb, pt, perr);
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
            float inv_aw = 0.0f;
            inv_aw = 1.0f / fmaxf(acc_w, 1e-8f);
            best_r = acc_rgb.x * inv_aw;
            best_g = acc_rgb.y * inv_aw;
            best_b = acc_rgb.z * inv_aw;
            best_z = best_t_ray * cos_fwd;

            if (shadow_mode == 1 && best_z < 2200.0f && L >= 2) {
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

        if (HAS_DYNAMIC) {
            const float background_z = best_z;
            int num_tiles = tiles_x * tiles_y;
            size_t flat_tile = size_t(cam_i) * num_tiles + tile_idx;
            int count = min(tile_counts[flat_tile], SPATIALRT_MAX_TILE_TRIS);
            const SpatialRTProjVert* pv = pv_all + size_t(cam_i) * V;

            float sample_x = float(px) + 0.5f;
            float sample_y = float(py) + 0.5f;

            for (int base = 0; base < count; base += 32) {
                int chunk = min(32, count - base);
                if (lin_tid < chunk) {
                    int entry = tile_lists[flat_tile * SPATIALRT_MAX_TILE_TRIS + base + lin_tid];
                    int tri_id = entry >> 1;
                    SpatialRTProjVert a = pv[tris[tri_id * 3 + 0]];
                    SpatialRTProjVert b = pv[tris[tri_id * 3 + 1]];
                    SpatialRTProjVert c = pv[tris[tri_id * 3 + 2]];
                    if (a.z_cm < NEAR_CLIP_CM || b.z_cm < NEAR_CLIP_CM || c.z_cm < NEAR_CLIP_CM) {
                        SpatialRTProjVert polygon[4];
                        clip_near_triangle(a, b, c, polygon);
                        int piece = entry & 1;
                        a = polygon[0]; b = polygon[piece + 1]; c = polygon[piece + 2];
                    }
                    float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
                    SharedTri st;
                    if (area < 0.0f) {
                        SpatialRTProjVert tmp = b; b = c; c = tmp;
                        area = -area;
                    }
                    st.x0 = a.sx; st.y0 = a.sy; st.z0 = a.inv_z; st.r0 = a.r; st.g0 = a.g; st.b0 = a.b;
                    st.x1 = b.sx; st.y1 = b.sy; st.z1 = b.inv_z; st.r1 = b.r; st.g1 = b.g; st.b1 = b.b;
                    st.x2 = c.sx; st.y2 = c.sy; st.z2 = c.inv_z; st.r2 = c.r; st.g2 = c.g; st.b2 = c.b;
                    st.inv_area = (area > 1e-6f) ? (1.0f / area) : 0.0f;
                    st.mat = (a.pad < -1.5f && b.pad < -1.5f && c.pad < -1.5f) ? -2.0f : 0.0f;
                    st.entry = entry;
                    s_tris[lin_tid] = st;
                }
                __syncthreads();

                if (valid_px) {
                    #pragma unroll 4
                    for (int k = 0; k < chunk; ++k) {
                        const SharedTri& t = s_tris[k];
                        if (t.inv_area == 0.0f) continue;
                        float w0 = (t.x2 - t.x1) * (sample_y - t.y1) - (t.y2 - t.y1) * (sample_x - t.x1);
                        float w1 = (t.x0 - t.x2) * (sample_y - t.y2) - (t.y0 - t.y2) * (sample_x - t.x2);
                        float w2 = (t.x1 - t.x0) * (sample_y - t.y0) - (t.y1 - t.y0) * (sample_x - t.x0);
                        if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) {
                            w0 *= t.inv_area;
                            w1 *= t.inv_area;
                            w2 *= t.inv_area;
                            float iz = w0 * t.z0 + w1 * t.z1 + w2 * t.z2;
                            if (iz > 1e-6f) {
                                float z_cm = 1.0f / iz;
                                if (prefer_dynamic_depth(z_cm, best_z, t.entry, best_entry, background_z)) {
                                    best_z = z_cm;
                                    best_entry = t.entry;
                                    const float u0 = w0 * t.z0 * z_cm;
                                    const float u1 = w1 * t.z1 * z_cm;
                                    const float u2 = w2 * t.z2 * z_cm;
                                    best_r = u0 * t.r0 + u1 * t.r1 + u2 * t.r2;
                                    best_g = u0 * t.g0 + u1 * t.g1 + u2 * t.g2;
                                    best_b = u0 * t.b0 + u1 * t.b1 + u2 * t.b2;
                                    best_mat = t.mat;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }

            if (valid_px && best_mat < -1.5f && best_z < 1e7f) {
                float cx_o = UseDR ? cam.cx : (0.5f * float(W));
                float cy_o = UseDR ? cam.cy : (0.5f * float(H));
                float rx_o = (float(px) + 0.5f - cx_o) / cam.focal;
                float ry_o = (cy_o - (float(py) + 0.5f)) / cam.focal;
                float3 hit_w = make_float3(
                    cam.eye[0] + best_z * (cam.fwd[0] + rx_o * cam.right[0] + ry_o * cam.up[0]),
                    cam.eye[1] + best_z * (cam.fwd[1] + rx_o * cam.right[1] + ry_o * cam.up[1]),
                    cam.eye[2] + best_z * (cam.fwd[2] + rx_o * cam.right[2] + ry_o * cam.up[2])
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
                float3 oak_c = (UseDR && world_table_dr != nullptr)
                    ? eval_dr_tabletop_srgb(hit_w.x, hit_w.y, ao * vign, world_table_dr + size_t(world_i) * 8)
                    : eval_natural_oak_wood_srgb(hit_w.x, hit_w.y, ao * vign);
                best_r = oak_c.x;
                best_g = oak_c.y;
                best_b = oak_c.z;
            }
        }

        if (valid_px) {
            size_t out_px = (size_t(cam_i) * H + py) * W + px;
            if (mode == 0) {
                out_rgb_u8[out_px * 3 + 0] = uint8_t(fminf(fmaxf(best_r * 255.0f + 0.5f, 0.0f), 255.0f));
                out_rgb_u8[out_px * 3 + 1] = uint8_t(fminf(fmaxf(best_g * 255.0f + 0.5f, 0.0f), 255.0f));
                out_rgb_u8[out_px * 3 + 2] = uint8_t(fminf(fmaxf(best_b * 255.0f + 0.5f, 0.0f), 255.0f));
            } else {
                out_rgbd_f16[out_px * 4 + 0] = __float2half(best_r);
                out_rgbd_f16[out_px * 4 + 1] = __float2half(best_g);
                out_rgbd_f16[out_px * 4 + 2] = __float2half(best_b);
                float d_m = (best_z < 1e8f) ? (best_z * 0.01f) : 0.0f;
                out_rgbd_f16[out_px * 4 + 3] = __float2half(d_m);
            }
        }
    }
}

SPATIALRT_API int spatialrt_cuda_create_rgb_texture(
    const void* rgba,
    int width,
    int rows,
    int pitch_bytes,
    unsigned long long* out_texture
) {
    *out_texture = 0;
    cudaResourceDesc resource = {};
    resource.resType = cudaResourceTypePitch2D;
    resource.res.pitch2D.devPtr = const_cast<void*>(rgba);
    resource.res.pitch2D.width = width;
    resource.res.pitch2D.height = rows;
    resource.res.pitch2D.pitchInBytes = pitch_bytes;
    resource.res.pitch2D.desc = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);

    cudaTextureDesc description = {};
    description.addressMode[0] = cudaAddressModeClamp;
    description.addressMode[1] = cudaAddressModeClamp;
    description.filterMode = cudaFilterModeLinear;
    description.readMode = cudaReadModeNormalizedFloat;
    description.normalizedCoords = 0;

    cudaTextureObject_t texture = 0;
    cudaError_t error = cudaCreateTextureObject(&texture, &resource, &description, nullptr);
    if (error == cudaSuccess) {
        *out_texture = static_cast<unsigned long long>(texture);
    } else {
        (void)cudaGetLastError();
    }
    return int(error);
}

SPATIALRT_API int spatialrt_cuda_destroy_rgb_texture(unsigned long long texture) {
    if (texture == 0) return 0;
    cudaError_t error = cudaDestroyTextureObject(cudaTextureObject_t(texture));
    if (error != cudaSuccess) {
        (void)cudaGetLastError();
    }
    return int(error);
}

// ============================================================================
// Decoupled Single-Pass Fused Sensor Observation DR Kernel
// (Photometric DR + Parameterized Stereo/Structured-Light Depth Noise & Dropout)
// ============================================================================

__device__ __forceinline__ uint32_t spatialrt_splitmix32(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return uint32_t(z);
}

__device__ __forceinline__ float spatialrt_rand_u01(
    uint64_t seed, uint32_t cam_i, uint32_t x, uint32_t y, uint32_t chan
) {
    uint64_t h = seed
        ^ (uint64_t(cam_i) * 0x9e3779b97f4a7c15ULL)
        ^ (uint64_t(y) * 0x517cc1b727220a95ULL)
        ^ (uint64_t(x) * 0x94d049bb133111ebULL)
        ^ (uint64_t(chan) * 0xd6e8feb86659fd93ULL);
    return float(spatialrt_splitmix32(h) >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float2 spatialrt_randn2(
    uint64_t seed, uint32_t cam_i, uint32_t x, uint32_t y, uint32_t tag
) {
    float u1 = fmaxf(spatialrt_rand_u01(seed, cam_i, x, y, tag * 2u), 1e-7f);
    float u2 = spatialrt_rand_u01(seed, cam_i, x, y, tag * 2u + 1u);
    float r = sqrtf(-2.0f * logf(u1));
    float s, c;
    sincosf(6.2831853071795864769f * u2, &s, &c);
    return make_float2(r * c, r * s);
}

__device__ __forceinline__ float spatialrt_randn1(
    uint64_t seed, uint32_t cam_i, uint32_t x, uint32_t y, uint32_t tag
) {
    float u1 = fmaxf(spatialrt_rand_u01(seed, cam_i, x, y, tag * 2u), 1e-7f);
    float u2 = spatialrt_rand_u01(seed, cam_i, x, y, tag * 2u + 1u);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853071795864769f * u2);
}

// Standardized bilinear Gaussian random field on 7x7 pixel cells using tile-shared 5x5 grid
// (bit-exact with per-pixel evaluation while cutting Box-Muller RNG compute by 40x per tile)
__device__ __forceinline__ float spatialrt_patch_randn_shared(
    const float s_patch_g[5][5], int ix_min, int iy_min, int px, int py
) {
    const float inv_cell = 1.0f / 7.0f;
    float gx = float(px) * inv_cell;
    float gy = float(py) * inv_cell;
    int ix = int(floorf(gx));
    int iy = int(floorf(gy));
    float fx = gx - float(ix);
    float fy = gy - float(iy);
    int lx = ix - ix_min;
    int ly = iy - iy_min;

    float g00 = s_patch_g[ly][lx];
    float g10 = s_patch_g[ly][lx + 1];
    float g01 = s_patch_g[ly + 1][lx];
    float g11 = s_patch_g[ly + 1][lx + 1];

    float wx0 = 1.0f - fx, wx1 = fx;
    float wy0 = 1.0f - fy, wy1 = fy;
    float interp = (wx0 * g00 + wx1 * g10) * wy0 + (wx0 * g01 + wx1 * g11) * wy1;
    float var_x = wx0 * wx0 + wx1 * wx1;
    float var_y = wy0 * wy0 + wy1 * wy1;
    return interp * rsqrtf(fmaxf(var_x * var_y, 1e-6f));
}

__device__ __forceinline__ void eval_sensor_pixel_dr(
    float3& rgb,
    float& d_m,
    float max_nbr_jump_m,
    const float* __restrict__ pp,
    const float* __restrict__ dp,
    float sin_hue,
    float cos_hue,
    const float s_patch_g[5][5],
    int patch_ix_min,
    int patch_iy_min,
    int enable_photo,
    int enable_depth,
    int cam_i,
    int px,
    int py,
    int W,
    int H,
    uint64_t frame_seed
) {
    if (enable_photo && pp != nullptr) {
        // 1. Exposure * White-Balance + Brightness bias
        float r = rgb.x * pp[0] + pp[3];
        float g = rgb.y * pp[1] + pp[3];
        float b = rgb.z * pp[2] + pp[3];

        // 2. Contrast around 0.5
        float ctr = pp[4];
        r = (r - 0.5f) * ctr + 0.5f;
        g = (g - 0.5f) * ctr + 0.5f;
        b = (b - 0.5f) * ctr + 0.5f;

        // 3. Exact neutral-preserving Rodrigues Hue rotation & Saturation scale around (1,1,1)/sqrt(3)
        float sat = pp[6];
        float hue = pp[7];
        if (sat != 1.0f || hue != 0.0f) {
            float m = (r + g + b) * (1.0f / 3.0f);
            float cr = r - m, cg = g - m, cb = b - m;
            const float inv_s3 = 0.5773502691896258f;
            float kr = inv_s3 * (cb - cg);
            float kg = inv_s3 * (cr - cb);
            float kb = inv_s3 * (cg - cr);
            r = m + sat * (cr * cos_hue + kr * sin_hue);
            g = m + sat * (cg * cos_hue + kg * sin_hue);
            b = m + sat * (cb * cos_hue + kb * sin_hue);
        }

        // 4. Radial optical vignetting
        float vig = pp[9];
        if (vig > 0.0f) {
            float nx = (float(px) + 0.5f - 0.5f * float(W)) / (0.5f * float(max(W, 1)));
            float ny = (float(py) + 0.5f - 0.5f * float(H)) / (0.5f * float(max(H, 1)));
            float att = fmaxf(1.0f - vig * 0.5f * (nx * nx + ny * ny), 0.15f);
            r *= att; g *= att; b *= att;
        }

        // 5. Gamma curve
        float gam = pp[5];
        r = fminf(fmaxf(r, 0.0f), 1.0f);
        g = fminf(fmaxf(g, 0.0f), 1.0f);
        b = fminf(fmaxf(b, 0.0f), 1.0f);
        if (gam != 1.0f) {
            r = powf(r, gam);
            g = powf(g, gam);
            b = powf(b, gam);
        }

        // 6. Photon shot + Gaussian readout sensor noise
        float shot_s = pp[10];
        float read_s = pp[11];
        if (shot_s > 0.0f || read_s > 0.0f) {
            float luma = fmaxf(0.2126f * r + 0.7152f * g + 0.0722f * b, 0.0f);
            float std_px = sqrtf(shot_s * shot_s * luma + read_s * read_s);
            float2 n01 = spatialrt_randn2(frame_seed, uint32_t(cam_i), uint32_t(px), uint32_t(py), 1u);
            float n2 = spatialrt_randn1(frame_seed, uint32_t(cam_i), uint32_t(px), uint32_t(py), 2u);
            r = fminf(fmaxf(r + std_px * n01.x, 0.0f), 1.0f);
            g = fminf(fmaxf(g + std_px * n01.y, 0.0f), 1.0f);
            b = fminf(fmaxf(b + std_px * n2,    0.0f), 1.0f);
        }
        rgb = make_float3(r, g, b);
    }

    if (enable_depth && dp != nullptr) {
        float min_z = dp[0];
        float max_z = dp[1];
        if (d_m < min_z || d_m > max_z) {
            d_m = 0.0f;
            return;
        }

        // 1. Silhouette depth discontinuity dropout (stereo occlusion shadow approximation)
        float edge_thr = dp[4];
        float edge_prob = dp[5];
        if (edge_prob > 0.0f && max_nbr_jump_m > edge_thr * fmaxf(d_m, 0.15f)) {
            if (spatialrt_rand_u01(frame_seed, uint32_t(cam_i), uint32_t(px), uint32_t(py), 17u) < edge_prob) {
                d_m = 0.0f;
                return;
            }
        }

        // 2. Coarse contiguous 7x7 speckle/low-texture patch dropout (dp[6] = normal quantile z_thresh)
        float patch_z_thr = dp[6];
        if (patch_z_thr > -50.0f) {
            if (spatialrt_patch_randn_shared(s_patch_g, patch_ix_min, patch_iy_min, px, py) < patch_z_thr) {
                d_m = 0.0f;
                return;
            }
        }

        // 3. Stereo quadratic depth error: sigma(z) = sigma_0 + sigma_2 * z^2
        float sig0 = dp[2];
        float sig2 = dp[3];
        if (sig0 > 0.0f || sig2 > 0.0f) {
            float sig = sig0 + sig2 * d_m * d_m;
            float nz = spatialrt_randn1(frame_seed, uint32_t(cam_i), uint32_t(px), uint32_t(py), 9u);
            d_m = fmaxf(0.0f, d_m + sig * nz);
            if (d_m < min_z || d_m > max_z) {
                d_m = 0.0f;
                return;
            }
        }

        // 4. Discrete depth quantization step (e.g. 1 mm)
        float q_step = dp[7];
        if (q_step > 0.0f) {
            d_m = floorf(d_m / q_step + 0.5f) * q_step;
        }
    }
}

template <bool UseHalo>
__global__ void k_apply_sensor_dr(
    const ushort4* __restrict__ clean_rgbd,       // [N_cams * H * W] packed 4 x FP16
    ushort4* __restrict__ out_obs_rgbd,           // [N_cams * H * W] packed 4 x FP16
    const float* __restrict__ photo_params,       // [N_cams, 12]
    const float* __restrict__ depth_params,       // [N_cams, 8]
    const uint64_t* __restrict__ cam_base_seeds,  // [N_cams] optional per-camera episode noise seed
    const uint32_t* __restrict__ cam_frame_idxs,  // [N_cams] optional per-camera episode frame counter
    int N_cams,
    int W,
    int H,
    int enable_photo,
    int enable_depth,
    int cam_offset,
    uint64_t fallback_rng_seed,
    uint32_t fallback_frame_idx
) {
    __shared__ float s_r[UseHalo ? 18 : 1][UseHalo ? 18 : 1];
    __shared__ float s_g[UseHalo ? 18 : 1][UseHalo ? 18 : 1];
    __shared__ float s_b[UseHalo ? 18 : 1][UseHalo ? 18 : 1];
    __shared__ float s_d[UseHalo ? 18 : 1][UseHalo ? 18 : 1];
    __shared__ float s_pp[12];
    __shared__ float s_dp[8];
    __shared__ float s_sin_hue;
    __shared__ float s_cos_hue;
    __shared__ float s_patch_g[5][5];

    int tiles_x = (W + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int num_tiles = tiles_x * ((H + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ);
    int flat_blk = int(blockIdx.x);
    int cam_i = flat_blk / num_tiles;
    int tile_idx = flat_blk - cam_i * num_tiles;
    if (cam_i >= N_cams) return;
    int global_cam_i = cam_offset + cam_i;
    uint64_t base_s = (cam_base_seeds != nullptr) ? cam_base_seeds[cam_i] : fallback_rng_seed;
    uint32_t f_idx = (cam_frame_idxs != nullptr) ? cam_frame_idxs[cam_i] : fallback_frame_idx;
    uint64_t frame_seed = base_s ^ (uint64_t(f_idx) * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL);
    int tx = tile_idx % tiles_x;
    int ty = tile_idx / tiles_x;

    int px = tx * SPATIALRT_TILE_SZ + threadIdx.x;
    int py = ty * SPATIALRT_TILE_SZ + threadIdx.y;
    int lin_tid = threadIdx.y * SPATIALRT_TILE_SZ + threadIdx.x;

    bool has_pp = (enable_photo && photo_params != nullptr);
    bool has_dp = (enable_depth && depth_params != nullptr);
    int patch_ix_min = int(floorf(float(tx * SPATIALRT_TILE_SZ) * (1.0f / 7.0f)));
    int patch_iy_min = int(floorf(float(ty * SPATIALRT_TILE_SZ) * (1.0f / 7.0f)));

    if (has_pp && lin_tid < 12) {
        s_pp[lin_tid] = photo_params[size_t(cam_i) * 12 + lin_tid];
    }
    if (has_dp && lin_tid < 8) {
        s_dp[lin_tid] = depth_params[size_t(cam_i) * 8 + lin_tid];
    }
    if (lin_tid == 0) {
        float sh = 0.0f, ch = 1.0f;
        if (has_pp) {
            float hue = photo_params[size_t(cam_i) * 12 + 7];
            if (hue != 0.0f) sincosf(hue, &sh, &ch);
        }
        s_sin_hue = sh;
        s_cos_hue = ch;
    }
    // Precompute all 25 tile-covering 7x7 coarse patch grid vertices once per tile (bit-exact!)
    if (has_dp && lin_tid < 25) {
        int gy = lin_tid / 5;
        int gx = lin_tid - gy * 5;
        s_patch_g[gy][gx] = spatialrt_randn1(
            frame_seed, uint32_t(global_cam_i), uint32_t(patch_ix_min + gx), uint32_t(patch_iy_min + gy), 41u
        );
    }

    const uint2* clean_u2 = reinterpret_cast<const uint2*>(clean_rgbd);
    float3 rgb = make_float3(0.0f, 0.0f, 0.0f);
    float d_m = 0.0f;
    float max_jump = 0.0f;

    if (UseHalo) {
        size_t cam_base = size_t(cam_i) * H * W;
        for (int idx = lin_tid; idx < 324; idx += 256) {
            int sy = idx / 18;
            int sx = idx % 18;
            int gx = min(max(tx * SPATIALRT_TILE_SZ + sx - 1, 0), W - 1);
            int gy = min(max(ty * SPATIALRT_TILE_SZ + sy - 1, 0), H - 1);
            uint2 raw = __ldg(clean_u2 + cam_base + size_t(gy) * W + gx);
            float2 rg = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            float2 bd = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            s_r[sy][sx] = rg.x;
            s_g[sy][sx] = rg.y;
            s_b[sy][sx] = bd.x;
            s_d[sy][sx] = bd.y;
        }
        __syncthreads();

        if (px >= W || py >= H) return;
        int sx = threadIdx.x + 1;
        int sy = threadIdx.y + 1;
        rgb = make_float3(s_r[sy][sx], s_g[sy][sx], s_b[sy][sx]);
        d_m = s_d[sy][sx];

        if (has_pp && s_pp[8] > 0.0f) {
            float ba = fminf(fmaxf(s_pp[8], 0.0f), 1.0f);
            float br = (
                4.0f * s_r[sy][sx]
                + 2.0f * (s_r[sy][sx - 1] + s_r[sy][sx + 1] + s_r[sy - 1][sx] + s_r[sy + 1][sx])
                + (s_r[sy - 1][sx - 1] + s_r[sy - 1][sx + 1] + s_r[sy + 1][sx - 1] + s_r[sy + 1][sx + 1])
            ) * (1.0f / 16.0f);
            float bg = (
                4.0f * s_g[sy][sx]
                + 2.0f * (s_g[sy][sx - 1] + s_g[sy][sx + 1] + s_g[sy - 1][sx] + s_g[sy + 1][sx])
                + (s_g[sy - 1][sx - 1] + s_g[sy - 1][sx + 1] + s_g[sy + 1][sx - 1] + s_g[sy + 1][sx + 1])
            ) * (1.0f / 16.0f);
            float bb = (
                4.0f * s_b[sy][sx]
                + 2.0f * (s_b[sy][sx - 1] + s_b[sy][sx + 1] + s_b[sy - 1][sx] + s_b[sy + 1][sx])
                + (s_b[sy - 1][sx - 1] + s_b[sy - 1][sx + 1] + s_b[sy + 1][sx - 1] + s_b[sy + 1][sx + 1])
            ) * (1.0f / 16.0f);
            rgb.x = rgb.x + ba * (br - rgb.x);
            rgb.y = rgb.y + ba * (bg - rgb.y);
            rgb.z = rgb.z + ba * (bb - rgb.z);
        }

        if (has_dp && s_dp[5] > 0.0f) {
            float jx = fmaxf(fabsf(d_m - s_d[sy][sx - 1]), fabsf(d_m - s_d[sy][sx + 1]));
            float jy = fmaxf(fabsf(d_m - s_d[sy - 1][sx]), fabsf(d_m - s_d[sy + 1][sx]));
            max_jump = fmaxf(jx, jy);
        }
    } else {
        __syncthreads();
        if (px >= W || py >= H) return;
        size_t flat = (size_t(cam_i) * H + py) * W + px;
        uint2 raw = __ldg(clean_u2 + flat);
        float2 rg = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 bd = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        rgb.x = rg.x;
        rgb.y = rg.y;
        rgb.z = bd.x;
        d_m   = bd.y;
    }

    eval_sensor_pixel_dr(
        rgb, d_m, max_jump, has_pp ? s_pp : nullptr, has_dp ? s_dp : nullptr,
        s_sin_hue, s_cos_hue, s_patch_g, patch_ix_min, patch_iy_min,
        enable_photo, enable_depth, global_cam_i, px, py, W, H, frame_seed
    );

    __half2 oh01 = __halves2half2(__float2half(rgb.x), __float2half(rgb.y));
    __half2 oh23 = __halves2half2(__float2half(rgb.z), __float2half(d_m));
    uint2 out_u;
    out_u.x = *reinterpret_cast<const unsigned int*>(&oh01);
    out_u.y = *reinterpret_cast<const unsigned int*>(&oh23);
    __stcs(reinterpret_cast<uint2*>(out_obs_rgbd) + (size_t(cam_i) * H + py) * W + px, out_u);
}

SPATIALRT_API int spatialrt_cuda_kernel_version() {
    return 0x000200;
}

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
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int tiles_x = (W + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int tiles_y = (H + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    int k_cams = (cams_per_world > 1) ? cams_per_world : 1;

    cudaMemsetAsync(tile_counts_scratch, 0, size_t(N_cams) * num_tiles * sizeof(int), stream);

    k_build_cameras<false><<<(N_cams + 127) / 128, 128, 0, stream>>>(
        cam_deg, bg_indices, nullptr, cam_scratch, N_cams, W, H, fov_deg, k_cams
    );

    if (V > 0 && T > 0) {
        dim3 blk_v(128, 1, 1);
        dim3 grd_v((V + 127) / 128, N_cams, 1);
        k_project_and_shade_verts<false><<<grd_v, blk_v, 0, stream>>>(
            v_pos, v_nrm, v_col, v_link, poses, cam_scratch, nullptr, nullptr, pv_scratch,
            N_cams, V, L, W, H, exp_scale
        );

        dim3 blk_t(128, 1, 1);
        dim3 grd_t((T + 127) / 128, N_cams, 1);
        k_bin_triangles<<<grd_t, blk_t, 0, stream>>>(
            tris, pv_scratch, tile_counts_scratch, tile_lists_scratch,
            N_cams, V, T, W, H, tiles_x, tiles_y
        );
    }

    dim3 blk_r(SPATIALRT_TILE_SZ, SPATIALRT_TILE_SZ, 1);
    dim3 grd_r(num_tiles, N_cams, 1);
    k_raster_tiles<false><<<grd_r, blk_r, 0, stream>>>(
        bg_rgb, bg_depth_cm, cam_scratch, poses, tris, pv_scratch,
        tile_counts_scratch, tile_lists_scratch, nullptr,
        mode == 0 ? reinterpret_cast<uint8_t*>(out_frames) : nullptr,
        mode == 1 ? reinterpret_cast<__half*>(out_frames) : nullptr,
        N_cams, V, L, W, H, tiles_x, tiles_y, mode
    );

    return int(cudaGetLastError());
}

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
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int tiles_x = (W + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int tiles_y = (H + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    int k_cams = (cams_per_world > 1) ? cams_per_world : 1;

    cudaMemsetAsync(tile_counts_scratch, 0, size_t(N_cams) * num_tiles * sizeof(int), stream);

    k_build_cameras<false><<<(N_cams + 127) / 128, 128, 0, stream>>>(
        cam_deg, bg_indices, nullptr, cam_scratch, N_cams, W, H, fov_deg, k_cams
    );

    if (V > 0 && T > 0) {
        dim3 blk_v(128, 1, 1);
        dim3 grd_v((V + 127) / 128, N_cams, 1);
        k_project_and_shade_verts<true><<<grd_v, blk_v, 0, stream>>>(
            v_pos, v_nrm, v_col, v_link, poses, cam_scratch, link_mat_dr, world_light_dr, pv_scratch,
            N_cams, V, L, W, H, exp_scale
        );

        dim3 blk_t(128, 1, 1);
        dim3 grd_t((T + 127) / 128, N_cams, 1);
        k_bin_triangles<<<grd_t, blk_t, 0, stream>>>(
            tris, pv_scratch, tile_counts_scratch, tile_lists_scratch,
            N_cams, V, T, W, H, tiles_x, tiles_y
        );
    }

    dim3 blk_r(SPATIALRT_TILE_SZ, SPATIALRT_TILE_SZ, 1);
    dim3 grd_r(num_tiles, N_cams, 1);
    k_raster_tiles<true><<<grd_r, blk_r, 0, stream>>>(
        bg_rgb, bg_depth_cm, cam_scratch, poses, tris, pv_scratch,
        tile_counts_scratch, tile_lists_scratch, world_table_dr,
        mode == 0 ? reinterpret_cast<uint8_t*>(out_frames) : nullptr,
        mode == 1 ? reinterpret_cast<__half*>(out_frames) : nullptr,
        N_cams, V, L, W, H, tiles_x, tiles_y, mode
    );

    return int(cudaGetLastError());
}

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
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int tiles_x = (W + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int tiles_y = (H + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    int k_cams = (cams_per_world > 1) ? cams_per_world : 1;
    bool has_dynamic = V > 0 && T > 0;

    if (has_dynamic) {
        cudaMemsetAsync(tile_counts_scratch, 0, size_t(N_cams) * num_tiles * sizeof(int), stream);
    }

    k_build_cameras<false><<<(N_cams + 127) / 128, 128, 0, stream>>>(
        cam_deg, nullptr, nullptr, cam_scratch, N_cams, W, H, fov_deg, k_cams
    );

    if (has_dynamic) {
        dim3 blk_v(128, 1, 1);
        dim3 grd_v((V + 127) / 128, N_cams, 1);
        k_project_and_shade_verts<false><<<grd_v, blk_v, 0, stream>>>(
            v_pos, v_nrm, v_col, v_link, poses, cam_scratch, nullptr, nullptr, pv_scratch,
            N_cams, V, L, W, H, exp_scale
        );

        dim3 blk_t(128, 1, 1);
        dim3 grd_t((T + 127) / 128, N_cams, 1);
        k_bin_triangles<<<grd_t, blk_t, 0, stream>>>(
            tris, pv_scratch, tile_counts_scratch, tile_lists_scratch,
            N_cams, V, T, W, H, tiles_x, tiles_y
        );
    }

    const int target_blocks = 2048;
    int groups_per_camera = min(num_tiles, max(1, (target_blocks + N_cams - 1) / N_cams));
    int tiles_per_group = (num_tiles + groups_per_camera - 1) / groups_per_camera;
    int num_groups = (num_tiles + tiles_per_group - 1) / tiles_per_group;
    dim3 blk_r(SPATIALRT_TILE_SZ, SPATIALRT_TILE_SZ, 1);
    dim3 grd_r(num_groups, N_cams, 1);
    if (has_dynamic) {
        k_raster_lightfield_tiles<false, true><<<grd_r, blk_r, 0, stream>>>(
            probes_pos_cm, probes_rgb, probes_rad_cm, cudaTextureObject_t(rgb_texture), cam_scratch, poses, tris, pv_scratch,
            tile_counts_scratch, tile_lists_scratch, nullptr,
            mode == 0 ? reinterpret_cast<uint8_t*>(out_frames) : nullptr,
            mode == 1 ? reinterpret_cast<__half*>(out_frames) : nullptr,
            P, S, N_cams, V, L, W, H, tiles_x, tiles_y, shadow_mode, mode, tiles_per_group
        );
    } else {
        k_raster_lightfield_tiles<false, false><<<grd_r, blk_r, 0, stream>>>(
            probes_pos_cm, probes_rgb, probes_rad_cm, cudaTextureObject_t(rgb_texture), cam_scratch, poses, tris, pv_scratch,
            tile_counts_scratch, tile_lists_scratch, nullptr,
            mode == 0 ? reinterpret_cast<uint8_t*>(out_frames) : nullptr,
            mode == 1 ? reinterpret_cast<__half*>(out_frames) : nullptr,
            P, S, N_cams, V, L, W, H, tiles_x, tiles_y, shadow_mode, mode, tiles_per_group
        );
    }

    return int(cudaGetLastError());
}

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
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int tiles_x = (W + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int tiles_y = (H + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    int k_cams = (cams_per_world > 1) ? cams_per_world : 1;
    bool has_dynamic = V > 0 && T > 0;

    if (has_dynamic) {
        cudaMemsetAsync(tile_counts_scratch, 0, size_t(N_cams) * num_tiles * sizeof(int), stream);
    }

    k_build_cameras<true><<<(N_cams + 127) / 128, 128, 0, stream>>>(
        cam_deg, nullptr, cam_intrinsics_dr, cam_scratch, N_cams, W, H, fov_deg, k_cams
    );

    if (has_dynamic) {
        dim3 blk_v(128, 1, 1);
        dim3 grd_v((V + 127) / 128, N_cams, 1);
        k_project_and_shade_verts<true><<<grd_v, blk_v, 0, stream>>>(
            v_pos, v_nrm, v_col, v_link, poses, cam_scratch, link_mat_dr, world_light_dr, pv_scratch,
            N_cams, V, L, W, H, exp_scale
        );

        dim3 blk_t(128, 1, 1);
        dim3 grd_t((T + 127) / 128, N_cams, 1);
        k_bin_triangles<<<grd_t, blk_t, 0, stream>>>(
            tris, pv_scratch, tile_counts_scratch, tile_lists_scratch,
            N_cams, V, T, W, H, tiles_x, tiles_y
        );
    }

    const int target_blocks = 2048;
    int groups_per_camera = min(num_tiles, max(1, (target_blocks + N_cams - 1) / N_cams));
    int tiles_per_group = (num_tiles + groups_per_camera - 1) / groups_per_camera;
    int num_groups = (num_tiles + tiles_per_group - 1) / tiles_per_group;
    dim3 blk_r(SPATIALRT_TILE_SZ, SPATIALRT_TILE_SZ, 1);
    dim3 grd_r(num_groups, N_cams, 1);
    if (has_dynamic) {
        k_raster_lightfield_tiles<true, true><<<grd_r, blk_r, 0, stream>>>(
            probes_pos_cm, probes_rgb, probes_rad_cm, cudaTextureObject_t(rgb_texture), cam_scratch, poses, tris, pv_scratch,
            tile_counts_scratch, tile_lists_scratch, world_table_dr,
            mode == 0 ? reinterpret_cast<uint8_t*>(out_frames) : nullptr,
            mode == 1 ? reinterpret_cast<__half*>(out_frames) : nullptr,
            P, S, N_cams, V, L, W, H, tiles_x, tiles_y, shadow_mode, mode, tiles_per_group
        );
    } else {
        k_raster_lightfield_tiles<true, false><<<grd_r, blk_r, 0, stream>>>(
            probes_pos_cm, probes_rgb, probes_rad_cm, cudaTextureObject_t(rgb_texture), cam_scratch, poses, tris, pv_scratch,
            tile_counts_scratch, tile_lists_scratch, world_table_dr,
            mode == 0 ? reinterpret_cast<uint8_t*>(out_frames) : nullptr,
            mode == 1 ? reinterpret_cast<__half*>(out_frames) : nullptr,
            P, S, N_cams, V, L, W, H, tiles_x, tiles_y, shadow_mode, mode, tiles_per_group
        );
    }

    return int(cudaGetLastError());
}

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
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int tiles_x = (W + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int tiles_y = (H + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    dim3 blk(SPATIALRT_TILE_SZ, SPATIALRT_TILE_SZ, 1);
    dim3 grd(uint32_t(num_tiles) * uint32_t(N_cams), 1, 1);

    if (need_halo) {
        k_apply_sensor_dr<true><<<grd, blk, 0, stream>>>(
            reinterpret_cast<const ushort4*>(clean_rgbd_f16),
            reinterpret_cast<ushort4*>(out_obs_rgbd_f16),
            photo_params,
            depth_params,
            cam_base_seeds,
            cam_frame_indices,
            N_cams, W, H, enable_photo, enable_depth, cam_offset, rng_seed, frame_idx
        );
    } else {
        k_apply_sensor_dr<false><<<grd, blk, 0, stream>>>(
            reinterpret_cast<const ushort4*>(clean_rgbd_f16),
            reinterpret_cast<ushort4*>(out_obs_rgbd_f16),
            photo_params,
            depth_params,
            cam_base_seeds,
            cam_frame_indices,
            N_cams, W, H, enable_photo, enable_depth, cam_offset, rng_seed, frame_idx
        );
    }
    return int(cudaGetLastError());
}

// ============================================================================
// CUDA v4 Strictly General High-Throughput Operators (Mode A & Mode B)
// ============================================================================

__global__ void k_pack_probe_rgba8_and_rad_f16(
    const uint8_t* __restrict__ probes_rgb_u8,
    const float* __restrict__ probes_rad_cm,
    uchar4* __restrict__ out_rgba8,
    __half* __restrict__ out_rad_f16,
    size_t total_texels
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_texels) return;
    if (out_rgba8 != nullptr) {
        uchar4 c;
        c.x = probes_rgb_u8[idx * 3 + 0];
        c.y = probes_rgb_u8[idx * 3 + 1];
        c.z = probes_rgb_u8[idx * 3 + 2];
        c.w = 255;
        out_rgba8[idx] = c;
    }
    if (out_rad_f16 != nullptr) {
        float dm = fminf(fmaxf(probes_rad_cm[idx] * 0.01f, 0.0f), 65500.0f);
        out_rad_f16[idx] = __float2half(dm);
    }
}

SPATIALRT_API int spatialrt_cuda_create_probe_tex_array(
    const uint8_t* probes_rgb_u8,
    const float* probes_rad_cm,
    void* out_probes_rad_f16,
    int P,
    int S,
    unsigned long long* out_array,
    unsigned long long* out_tex_rgb,
    void* stream_ptr
) {
    *out_array = 0;
    *out_tex_rgb = 0;
    if (P <= 0 || S <= 0 || P * 6 > 2048 || S > 16384) {
        return int(cudaErrorInvalidValue);
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t total_texels = size_t(P) * 6 * size_t(S) * size_t(S);
    uchar4* d_rgba = nullptr;
    cudaError_t err = cudaMalloc(&d_rgba, total_texels * sizeof(uchar4));
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return int(err);
    }

    unsigned int blocks = static_cast<unsigned int>((total_texels + 255) / 256);
    k_pack_probe_rgba8_and_rad_f16<<<blocks, 256, 0, stream>>>(
        probes_rgb_u8, probes_rad_cm, d_rgba, reinterpret_cast<__half*>(out_probes_rad_f16), total_texels
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(d_rgba);
        return int(err);
    }

    cudaChannelFormatDesc desc = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);
    cudaExtent ext = make_cudaExtent(size_t(S), size_t(S), size_t(P) * 6);
    cudaArray_t arr = nullptr;
    err = cudaMalloc3DArray(&arr, &desc, ext, cudaArrayLayered);
    if (err != cudaSuccess) {
        cudaFree(d_rgba);
        (void)cudaGetLastError();
        return int(err);
    }

    cudaMemcpy3DParms copy_params = {};
    copy_params.srcPtr = make_cudaPitchedPtr(d_rgba, size_t(S) * sizeof(uchar4), size_t(S), size_t(S));
    copy_params.dstArray = arr;
    copy_params.extent = ext;
    copy_params.kind = cudaMemcpyDeviceToDevice;
    err = cudaMemcpy3DAsync(&copy_params, stream);
    if (err != cudaSuccess) {
        cudaFreeArray(arr);
        cudaFree(d_rgba);
        (void)cudaGetLastError();
        return int(err);
    }
    err = cudaStreamSynchronize(stream);
    cudaFree(d_rgba);
    if (err != cudaSuccess) {
        cudaFreeArray(arr);
        (void)cudaGetLastError();
        return int(err);
    }

    cudaResourceDesc res = {};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = arr;

    cudaTextureDesc td_rgb = {};
    td_rgb.addressMode[0] = cudaAddressModeClamp;
    td_rgb.addressMode[1] = cudaAddressModeClamp;
    td_rgb.filterMode = cudaFilterModeLinear;
    td_rgb.readMode = cudaReadModeNormalizedFloat;
    td_rgb.normalizedCoords = 0;

    cudaTextureObject_t tex_rgb = 0;
    err = cudaCreateTextureObject(&tex_rgb, &res, &td_rgb, nullptr);
    if (err != cudaSuccess) {
        cudaFreeArray(arr);
        (void)cudaGetLastError();
        return int(err);
    }

    *out_array = reinterpret_cast<unsigned long long>(arr);
    *out_tex_rgb = static_cast<unsigned long long>(tex_rgb);
    return 0;
}

SPATIALRT_API int spatialrt_cuda_destroy_probe_tex_array(
    unsigned long long array_handle,
    unsigned long long tex_rgb
) {
    cudaError_t first_err = cudaSuccess;
    if (tex_rgb != 0) {
        cudaError_t e = cudaDestroyTextureObject(cudaTextureObject_t(tex_rgb));
        if (e != cudaSuccess && first_err == cudaSuccess) first_err = e;
    }
    if (array_handle != 0) {
        cudaError_t e = cudaFreeArray(reinterpret_cast<cudaArray_t>(array_handle));
        if (e != cudaSuccess && first_err == cudaSuccess) first_err = e;
    }
    if (first_err != cudaSuccess) {
        (void)cudaGetLastError();
    }
    return int(first_err);
}

__global__ void k_pack_gbuffer_bg_f16(
    const uint8_t* __restrict__ bg_rgb_u8,
    const float* __restrict__ bg_depth_cm,
    uint2* __restrict__ out_bg_rgbd_f16,
    size_t total_px
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_px) return;
    const float inv255 = 1.0f / 255.0f;
    float r = float(bg_rgb_u8[idx * 3 + 0]) * inv255;
    float g = float(bg_rgb_u8[idx * 3 + 1]) * inv255;
    float b = float(bg_rgb_u8[idx * 3 + 2]) * inv255;
    float dz = bg_depth_cm[idx];
    float dm = (dz > 1.0f) ? fminf(dz * 0.01f, 65500.0f) : 0.0f;
    __half2 h01 = __halves2half2(__float2half(r), __float2half(g));
    __half2 h23 = __halves2half2(__float2half(b), __float2half(dm));
    uint2 u;
    u.x = *reinterpret_cast<const unsigned int*>(&h01);
    u.y = *reinterpret_cast<const unsigned int*>(&h23);
    out_bg_rgbd_f16[idx] = u;
}

SPATIALRT_API int spatialrt_cuda_pack_gbuffer_bg(
    const uint8_t* bg_rgb_u8,
    const float* bg_depth_cm,
    void* out_bg_rgbd_f16,
    int B_bg,
    int W,
    int H,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t total_px = size_t(B_bg) * size_t(H) * size_t(W);
    if (total_px == 0) return 0;
    unsigned int blocks = static_cast<unsigned int>((total_px + 255) / 256);
    k_pack_gbuffer_bg_f16<<<blocks, 256, 0, stream>>>(
        bg_rgb_u8, bg_depth_cm, reinterpret_cast<uint2*>(out_bg_rgbd_f16), total_px
    );
    return int(cudaGetLastError());
}

__device__ __forceinline__ float4 rh_quat_norm_wxyz(float w, float x, float y, float z) {
    float inv = rsqrtf(fmaxf(w * w + x * x + y * y + z * z, 1e-16f));
    return make_float4(w * inv, x * inv, y * inv, z * inv);
}

__device__ __forceinline__ float4 rh_quat_mul_wxyz(float4 a, float4 b) {
    // float4 stores (w, x, y, z) in (.x, .y, .z, .w)
    return make_float4(
        a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
        a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
        a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
        a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x
    );
}

__device__ __forceinline__ float3 rh_quat_rotate_wxyz(float4 q, float3 v) {
    float3 qv = make_float3(q.y, q.z, q.w);
    float3 tt = f3_mul(f3_cross(qv, v), 2.0f);
    return f3_add(v, f3_add(f3_mul(tt, q.x), f3_cross(qv, tt)));
}

template<bool ORIG_PER_WORLD>
__global__ void k_prepare_isaac_cameras(
    const float* __restrict__ base_pos_w,
    const float* __restrict__ base_quat_wxyz,
    const float* __restrict__ env_origins,
    const float* __restrict__ ext_pos_delta_m,
    const float* __restrict__ ext_quat_delta,
    const float* __restrict__ cam_intrinsics_dr,
    SpatialRTCam* __restrict__ out_cams,
    float* __restrict__ out_pos_w,
    float* __restrict__ out_quat_w_ros,
    int N_cams,
    int W,
    int H,
    float default_focal,
    int cams_per_world,
    int is_opengl,
    float3 off_pos_base,
    float4 off_quat_base,
    int base_pos_stride0,
    int base_quat_stride0,
    int env_orig_stride0
) {
    int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= N_cams) return;

    const int wi = (cams_per_world > 1) ? (i / cams_per_world) : i;

    const float* bp = base_pos_w + size_t(i) * base_pos_stride0;
    const float* bq = base_quat_wxyz + size_t(i) * base_quat_stride0;

    float3 orig = make_float3(0.0f, 0.0f, 0.0f);
    if (env_origins != nullptr) {
        const int orig_row = ORIG_PER_WORLD ? wi : i;
        const float* eo = env_origins + size_t(orig_row) * env_orig_stride0;
        orig = make_float3(eo[0], eo[1], eo[2]);
    }

    float3 pos_loc = make_float3(bp[0] - orig.x, bp[1] - orig.y, bp[2] - orig.z);
    float4 q_base = rh_quat_norm_wxyz(bq[0], bq[1], bq[2], bq[3]);

    float3 off_pos = off_pos_base;
    float4 off_quat = off_quat_base;
    if (ext_pos_delta_m != nullptr) {
        const float* ep = ext_pos_delta_m + size_t(i) * 3;
        off_pos.x += ep[0];
        off_pos.y += ep[1];
        off_pos.z += ep[2];
    }
    if (ext_quat_delta != nullptr) {
        const float* eq = ext_quat_delta + size_t(i) * 4;
        float4 dq = make_float4(eq[0], eq[1], eq[2], eq[3]);
        float4 prod = rh_quat_mul_wxyz(off_quat, dq);
        off_quat = rh_quat_norm_wxyz(prod.x, prod.y, prod.z, prod.w);
    }

    float3 cam_pos_m = f3_add(pos_loc, rh_quat_rotate_wxyz(q_base, off_pos));
    float4 q_prod = rh_quat_mul_wxyz(q_base, off_quat);
    float4 cam_q = rh_quat_norm_wxyz(q_prod.x, q_prod.y, q_prod.z, q_prod.w);

    if (out_pos_w != nullptr) {
        out_pos_w[size_t(i) * 3 + 0] = cam_pos_m.x + orig.x;
        out_pos_w[size_t(i) * 3 + 1] = cam_pos_m.y + orig.y;
        out_pos_w[size_t(i) * 3 + 2] = cam_pos_m.z + orig.z;
    }
    if (out_quat_w_ros != nullptr) {
        out_quat_w_ros[size_t(i) * 4 + 0] = cam_q.x;
        out_quat_w_ros[size_t(i) * 4 + 1] = cam_q.y;
        out_quat_w_ros[size_t(i) * 4 + 2] = cam_q.z;
        out_quat_w_ros[size_t(i) * 4 + 3] = cam_q.w;
    }

    // Build orthonormal camera basis directly from quaternion (zero Euler gimbal lock at +/-90 deg pitch)
    float w = cam_q.x, x = cam_q.y, y = cam_q.z, z = cam_q.w;
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, xz = x * z, yz = y * z;
    float wx = w * x, wy = w * y, wz = w * z;

    float3 col0 = make_float3(1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz),        2.0f * (xz - wy));
    float3 col1 = make_float3(2.0f * (xy - wz),        1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx));
    float3 col2 = make_float3(2.0f * (xz + wy),        2.0f * (yz - wx),        1.0f - 2.0f * (xx + yy));

    float3 f_rh, r_rh, u_rh;
    if (is_opengl) {
        f_rh = make_float3(-col2.x, -col2.y, -col2.z);
        r_rh = col0;
        u_rh = col1;
    } else {
        f_rh = col0;
        r_rh = make_float3(-col1.x, -col1.y, -col1.z);
        u_rh = col2;
    }

    SpatialRTCam oc;
    oc.eye[0]   =  cam_pos_m.x * 100.0f;
    oc.eye[1]   = -cam_pos_m.y * 100.0f;
    oc.eye[2]   =  cam_pos_m.z * 100.0f;
    oc.fwd[0]   =  f_rh.x;
    oc.fwd[1]   = -f_rh.y;
    oc.fwd[2]   =  f_rh.z;
    oc.right[0] =  r_rh.x;
    oc.right[1] = -r_rh.y;
    oc.right[2] =  r_rh.z;
    oc.up[0]    =  u_rh.x;
    oc.up[1]    = -u_rh.y;
    oc.up[2]    =  u_rh.z;
    oc.pad2     =  0.0f;

    if (cam_intrinsics_dr != nullptr) {
        const float* intr = cam_intrinsics_dr + size_t(i) * 3;
        oc.focal = intr[0];
        oc.cx    = intr[1];
        oc.cy    = intr[2];
    } else {
        oc.focal = default_focal;
        oc.cx    = 0.5f * float(W);
        oc.cy    = 0.5f * float(H);
    }
    oc.bg_idx    = 0;
    oc.world_idx = wi;
    oc.pad3[0]   = 0;
    oc.pad3[1]   = 0;
    out_cams[i]  = oc;
}

template<bool ORIG_PER_WORLD>
static int launch_prepare_isaac_cameras(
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
) {
    if (N_cams <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float deg2rad = 3.14159265358979323846f / 180.0f;
    float default_focal = 0.5f * float(W) / tanf(0.5f * fov_deg * deg2rad);
    int k_cams = (cams_per_world > 1) ? cams_per_world : 1;
    unsigned int blocks = static_cast<unsigned int>((N_cams + 255) / 256);
    k_prepare_isaac_cameras<ORIG_PER_WORLD><<<blocks, 256, 0, stream>>>(
        base_pos_w, base_quat_wxyz, env_origins, ext_pos_delta_m, ext_quat_delta, cam_intrinsics_dr,
        out_cams, out_pos_w, out_quat_w_ros,
        N_cams, W, H, default_focal, k_cams, is_opengl,
        make_float3(off_px, off_py, off_pz),
        make_float4(off_qw, off_qx, off_qy, off_qz),
        base_pos_stride0, base_quat_stride0, env_orig_stride0
    );
    return int(cudaGetLastError());
}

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
) {
    return launch_prepare_isaac_cameras<false>(
        base_pos_w, base_quat_wxyz, env_origins, ext_pos_delta_m, ext_quat_delta, cam_intrinsics_dr,
        out_cams, out_pos_w, out_quat_w_ros,
        N_cams, W, H, fov_deg, cams_per_world, is_opengl,
        off_px, off_py, off_pz, off_qw, off_qx, off_qy, off_qz,
        base_pos_stride0, base_quat_stride0, env_orig_stride0, stream_ptr
    );
}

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
) {
    return launch_prepare_isaac_cameras<true>(
        base_pos_w, base_quat_wxyz, env_origins, ext_pos_delta_m, ext_quat_delta, cam_intrinsics_dr,
        out_cams, out_pos_w, out_quat_w_ros,
        N_cams, W, H, fov_deg, cams_per_world, is_opengl,
        off_px, off_py, off_pz, off_qw, off_qx, off_qy, off_qz,
        base_pos_stride0, base_quat_stride0, env_orig_stride0, stream_ptr
    );
}

__global__ void k_convert_rh_links(
    const float* __restrict__ link_states_w,
    const float* __restrict__ env_origins,
    float* __restrict__ out_lh_poses,
    int N_worlds,
    int L,
    int in_stride_w,
    int in_stride_l,
    int orig_stride_w
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(N_worlds) * size_t(L);
    if (idx >= total) return;
    int world_i = int(idx / size_t(L));
    int lid = int(idx - size_t(world_i) * size_t(L));

    const float* src = link_states_w + size_t(world_i) * in_stride_w + size_t(lid) * in_stride_l;
    float px = src[0], py = src[1], pz = src[2];
    if (env_origins != nullptr) {
        const float* eo = env_origins + size_t(world_i) * orig_stride_w;
        px -= eo[0];
        py -= eo[1];
        pz -= eo[2];
    }
    float qw = src[3], qx = src[4], qy = src[5], qz = src[6];
    float inv_n = rsqrtf(fmaxf(qw * qw + qx * qx + qy * qy + qz * qz, 1e-16f));

    float* dst = out_lh_poses + idx * 7;
    dst[0] =  px * 100.0f;
    dst[1] = -py * 100.0f;
    dst[2] =  pz * 100.0f;
    dst[3] = -qx * inv_n;
    dst[4] =  qy * inv_n;
    dst[5] = -qz * inv_n;
    dst[6] =  qw * inv_n;
}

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
) {
    size_t total = size_t(N_worlds) * size_t(L);
    if (total == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    k_convert_rh_links<<<blocks, 256, 0, stream>>>(
        link_states_w, env_origins, out_lh_poses, N_worlds, L, in_stride_w, in_stride_l, orig_stride_w
    );
    return int(cudaGetLastError());
}

// Flat-1D vertex projection + Lumen-calibrated PBR shading (0 warp tail waste, breaks 65,535 gridDim.y limit)
template <bool UseDR = false>
__global__ void k_project_and_shade_verts_v4(
    const float* __restrict__ v_pos,
    const float* __restrict__ v_nrm,
    const float* __restrict__ v_col,
    const int* __restrict__ v_link,
    const float* __restrict__ poses,
    const SpatialRTCam* __restrict__ cams,
    const float* __restrict__ link_mat_dr,
    const float* __restrict__ world_light_dr,
    SpatialRTProjVert* __restrict__ out_pv,
    int N_cams,
    int V,
    int L,
    float exp_scale
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(N_cams) * size_t(V);
    if (idx >= total) return;
    int cam_i = int(idx / size_t(V));
    int vid = int(idx - size_t(cam_i) * size_t(V));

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
    if (z_cm >= NEAR_CLIP_CM) {
        float inv_z = 1.0f / z_cm;
        pv.inv_z = inv_z;
        pv.sx = cam.cx + cam.focal * f3_dot(rel, right) * inv_z;
        pv.sy = cam.cy - cam.focal * f3_dot(rel, up) * inv_z;
    } else {
        pv.inv_z = 0.0f;
        pv.sx = cam.cx * z_cm + cam.focal * f3_dot(rel, right);
        pv.sy = cam.cy * z_cm - cam.focal * f3_dot(rel, up);
    }

    float3 v_dir = f3_norm(f3_mul(rel, -1.0f));
    if (f3_dot(wn, v_dir) < 0.0f) {
        wn = f3_mul(wn, -1.0f);
    }

    float3 base_c = make_float3(v_col[vid * 4 + 0], v_col[vid * 4 + 1], v_col[vid * 4 + 2]);
    float rough = v_col[vid * 4 + 3];

    if (rough < -1.5f) {
        pv.r = base_c.x;
        pv.g = base_c.y;
        pv.b = base_c.z;
        pv.pad = -2.0f;
        out_pv[idx] = pv;
        return;
    }

    if (UseDR && link_mat_dr != nullptr) {
        const float* lm = link_mat_dr + (size_t(world_i) * L + lid) * 4;
        float mw = lm[3];
        if (mw >= 0.0f) {
            base_c = make_float3(
                fminf(fmaxf(lm[0], 0.0f), 1.0f),
                fminf(fmaxf(lm[1], 0.0f), 1.0f),
                fminf(fmaxf(lm[2], 0.0f), 1.0f)
            );
            if (rough >= 0.0f) {
                rough = fminf(fmaxf(mw, 0.03f), 0.98f);
            } else {
                base_c = make_float3(linear_to_srgb(base_c.x), linear_to_srgb(base_c.y), linear_to_srgb(base_c.z));
            }
        } else {
            base_c = make_float3(
                fminf(fmaxf(base_c.x * lm[0], 0.0f), 1.0f),
                fminf(fmaxf(base_c.y * lm[1], 0.0f), 1.0f),
                fminf(fmaxf(base_c.z * lm[2], 0.0f), 1.0f)
            );
            if (rough >= 0.0f) {
                rough = fminf(fmaxf(rough + (-mw - 1.0f), 0.03f), 0.98f);
            }
        }
    }

    if (rough < 0.0f) {
        pv.r = fminf(fmaxf(base_c.x, 0.0f), 1.0f);
        pv.g = fminf(fmaxf(base_c.y, 0.0f), 1.0f);
        pv.b = fminf(fmaxf(base_c.z, 0.0f), 1.0f);
        pv.pad = 0.0f;
        out_pv[idx] = pv;
        return;
    }

    float3 l_sun = f3_norm(make_float3(-0.48f, -0.36f, 0.80f));
    float exp_eff = exp_scale;
    if (UseDR && world_light_dr != nullptr) {
        const float* wl = world_light_dr + size_t(world_i) * 4;
        l_sun = f3_norm(make_float3(wl[0], wl[1], wl[2]));
        exp_eff = exp_scale * wl[3];
    }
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

    pv.r = aces_tonemap_srgb(lin_r, exp_eff);
    pv.g = aces_tonemap_srgb(lin_g, exp_eff);
    pv.b = aces_tonemap_srgb(lin_b, exp_eff);
    pv.pad = 0.0f;
    out_pv[idx] = pv;
}

template <typename TileIdxT>
__global__ void k_bin_triangles_v4(
    const int* __restrict__ tris,
    const SpatialRTProjVert* __restrict__ pv_all,
    int* __restrict__ tile_counts,
    TileIdxT* __restrict__ tile_lists,
    int N_cams,
    int V,
    int T,
    int W,
    int H,
    int tiles_x,
    int tiles_y,
    int max_tile_tris
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(N_cams) * size_t(T);
    if (idx >= total) return;
    int cam_i = int(idx / size_t(T));
    int tid = int(idx - size_t(cam_i) * size_t(T));

    const SpatialRTProjVert* pv = pv_all + size_t(cam_i) * V;
    int i0 = tris[tid * 3 + 0];
    int i1 = tris[tid * 3 + 1];
    int i2 = tris[tid * 3 + 2];

    SpatialRTProjVert polygon[4];
    int count = clip_near_triangle(pv[i0], pv[i1], pv[i2], polygon);
    for (int piece = 0; piece < count - 2; ++piece) {
        SpatialRTProjVert v0 = polygon[0], v1 = polygon[piece + 1], v2 = polygon[piece + 2];
        float area = (v1.sx - v0.sx) * (v2.sy - v0.sy) - (v1.sy - v0.sy) * (v2.sx - v0.sx);
        if (fabsf(area) < 1e-4f) continue;

        float min_x = fminf(v0.sx, fminf(v1.sx, v2.sx));
        float max_x = fmaxf(v0.sx, fmaxf(v1.sx, v2.sx));
        float min_y = fminf(v0.sy, fminf(v1.sy, v2.sy));
        float max_y = fmaxf(v0.sy, fmaxf(v1.sy, v2.sy));

        if (max_x < 0.0f || min_x >= float(W) || max_y < 0.0f || min_y >= float(H)) continue;

        int tx0 = int(floorf(fmaxf(0.0f, min_x))) / SPATIALRT_TILE_SZ;
        int tx1 = int(floorf(fminf(float(W - 1), max_x))) / SPATIALRT_TILE_SZ;
        int ty0 = int(floorf(fmaxf(0.0f, min_y))) / SPATIALRT_TILE_SZ;
        int ty1 = int(floorf(fminf(float(H - 1), max_y))) / SPATIALRT_TILE_SZ;

        int num_tiles = tiles_x * tiles_y;
        size_t env_tile_base = size_t(cam_i) * num_tiles;

        for (int ty = ty0; ty <= ty1; ++ty) {
            for (int tx = tx0; tx <= tx1; ++tx) {
                size_t flat_tile = env_tile_base + ty * tiles_x + tx;
                int slot = atomicAdd(&tile_counts[flat_tile], 1);
                if (slot < max_tile_tris) {
                    // Low bit selects the second triangle of a clipped quad.
                    tile_lists[flat_tile * size_t(max_tile_tris) + slot] = TileIdxT(tid * 2 + piece);
                }
            }
        }
    }
}

// Pre-normalized planes for 1/z and RGB/z anchored locally at vertex C (cx, cy)
// to eliminate screen-origin FP32 cancellation along shared edges.
struct SharedTriV4 {
    float e0a, e0b, cx;
    float e1a, e1b, cy;
    float z2, dz0, dz1;
    float r2, dr0, dr1;
    float g2, dg0, dg1;
    float b2, db0, db1;
    float mat;
    int entry;
};

__device__ __forceinline__ SharedTriV4 make_shared_tri_v4(
    const SpatialRTProjVert& a_in,
    const SpatialRTProjVert& b_in,
    const SpatialRTProjVert& c_in,
    int entry = 0
) {
    SpatialRTProjVert a = a_in, b = b_in, c = c_in;
    float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
    if (area < 0.0f) {
        SpatialRTProjVert tmp = b; b = c; c = tmp;
        area = -area;
    }
    SharedTriV4 st;
    if (area > 1e-6f) {
        float inv_a = __frcp_rn(area);
        st.e0a = -(c.sy - b.sy) * inv_a;
        st.e0b =  (c.sx - b.sx) * inv_a;
        st.cx  = c.sx;

        st.e1a = -(a.sy - c.sy) * inv_a;
        st.e1b =  (a.sx - c.sx) * inv_a;
        st.cy  = c.sy;

        st.z2  = c.inv_z;
        st.dz0 = a.inv_z - c.inv_z;
        st.dz1 = b.inv_z - c.inv_z;

        st.r2  = c.r * c.inv_z;
        st.dr0 = a.r * a.inv_z - st.r2;
        st.dr1 = b.r * b.inv_z - st.r2;

        st.g2  = c.g * c.inv_z;
        st.dg0 = a.g * a.inv_z - st.g2;
        st.dg1 = b.g * b.inv_z - st.g2;

        st.b2  = c.b * c.inv_z;
        st.db0 = a.b * a.inv_z - st.b2;
        st.db1 = b.b * b.inv_z - st.b2;

        st.mat = (a.pad < -1.5f && b.pad < -1.5f && c.pad < -1.5f) ? -2.0f : 0.0f;
        st.entry = entry;
    } else {
        st.e0a = 0.0f; st.e0b = 0.0f; st.cx = 0.0f;
        st.e1a = 0.0f; st.e1b = 0.0f; st.cy = 0.0f;
        st.z2 = 0.0f; st.dz0 = 0.0f; st.dz1 = 0.0f;
        st.r2 = 0.0f; st.dr0 = 0.0f; st.dr1 = 0.0f;
        st.g2 = 0.0f; st.dg0 = 0.0f; st.dg1 = 0.0f;
        st.b2 = 0.0f; st.db0 = 0.0f; st.db1 = 0.0f;
        st.mat = 0.0f;
        st.entry = -1;
    }
    return st;
}


__device__ __forceinline__ SharedTriV4 load_shared_tri_v4(
    const SpatialRTProjVert* pv, const int* tris, int entry
) {
    int tri_id = entry >> 1;
    SpatialRTProjVert a = pv[tris[tri_id * 3 + 0]];
    SpatialRTProjVert b = pv[tris[tri_id * 3 + 1]];
    SpatialRTProjVert c = pv[tris[tri_id * 3 + 2]];
    if (a.z_cm < NEAR_CLIP_CM || b.z_cm < NEAR_CLIP_CM || c.z_cm < NEAR_CLIP_CM) {
        SpatialRTProjVert polygon[4];
        clip_near_triangle(a, b, c, polygon);
        int piece = entry & 1;
        a = polygon[0]; b = polygon[piece + 1]; c = polygon[piece + 2];
    }
    return make_shared_tri_v4(a, b, c, entry);
}

__device__ __forceinline__ float sample_probe_depth_nn_f16(
    const __half* __restrict__ probes_rad_f16, int p_idx, int S, float3 dir
) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    int ix = min(max(int(fx + 0.5f), 0), S - 1);
    int iy = min(max(int(fy + 0.5f), 0), S - 1);
    size_t idx = ((size_t(p_idx) * 6 + face) * S + iy) * S + ix;
    return __half2float(__ldg(probes_rad_f16 + idx)) * 100.0f;
}

__device__ __forceinline__ float sample_probe_depth_bilin_f16(
    const __half* __restrict__ probe_rad_f16, int S, float3 dir
) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    int x0 = int(fx), y0 = int(fy);
    int x1 = min(x0 + 1, S - 1), y1 = min(y0 + 1, S - 1);
    float wx = fx - float(x0), wy = fy - float(y0);
    size_t base = size_t(face) * S * S;
    float d00 = __half2float(__ldg(probe_rad_f16 + base + y0 * S + x0)) * 100.0f;
    float d10 = __half2float(__ldg(probe_rad_f16 + base + y0 * S + x1)) * 100.0f;
    float d01 = __half2float(__ldg(probe_rad_f16 + base + y1 * S + x0)) * 100.0f;
    float d11 = __half2float(__ldg(probe_rad_f16 + base + y1 * S + x1)) * 100.0f;
    float d_min = fminf(fminf(d00, d10), fminf(d01, d11));
    float d_max = fmaxf(fmaxf(d00, d10), fmaxf(d01, d11));
    if (d_max - d_min > 85.0f) {
        int ix = min(max(int(fx + 0.5f), 0), S - 1);
        int iy = min(max(int(fy + 0.5f), 0), S - 1);
        return __half2float(__ldg(probe_rad_f16 + base + iy * S + ix)) * 100.0f;
    }
    return (1.0f - wx) * (1.0f - wy) * d00 + wx * (1.0f - wy) * d10
         + (1.0f - wx) * wy * d01 + wx * wy * d11;
}

__device__ __forceinline__ float sample_probe_depth_nn_face_f16(
    const __half* __restrict__ probe_rad_f16, int S, float3 dir
) {
    int face; float fx, fy;
    dir_to_cubemap_uv(dir, S, face, fx, fy);
    int ix = min(max(int(fx + 0.5f), 0), S - 1);
    int iy = min(max(int(fy + 0.5f), 0), S - 1);
    return __half2float(__ldg(probe_rad_f16 + (size_t(face) * S + iy) * S + ix)) * 100.0f;
}

__device__ __forceinline__ void trace_single_probe_v4(
    const __half* __restrict__ probe_rad_f16,
    cudaTextureObject_t probe_rgb_tex_layered,
    int p_idx,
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
        float3 u_vec = make_float3(
            fmaf(d.x, t, e_minus_p.x),
            fmaf(d.y, t, e_minus_p.y),
            fmaf(d.z, t, e_minus_p.z)
        );
        // Coarse convergence (it=0,1) uses 1-tap NN (4x fewer L1D loads);
        // refinement (it=2,3,4) uses exact 4-corner edge-preserving bilinear interpolation.
        float r_s = (it < 2)
            ? sample_probe_depth_nn_face_f16(probe_rad_f16, S, u_vec)
            : sample_probe_depth_bilin_f16(probe_rad_f16, S, u_vec);
        r_last = r_s;
        float inv_u = rsqrtf(fmaxf(f3_dot(u_vec, u_vec), 1e-12f));
        float t_next = fmaxf(1.5f, fmaf(r_s * (dp_dot + t), inv_u, -dp_dot));
        if (it >= 2 && __all_sync(__activemask(), fabsf(t_next - t) < 0.05f)) {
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
    int face; float fx, fy;
    dir_to_cubemap_uv(u_fin, S, face, fx, fy);

    float r_prb;
    if (converged_bilin) {
        r_prb = r_last;
    } else {
        int x0 = int(fx), y0 = int(fy);
        int x1 = min(x0 + 1, S - 1), y1 = min(y0 + 1, S - 1);
        float wx = fx - float(x0), wy = fy - float(y0);
        size_t base = size_t(face) * S * S;
        float d00 = __half2float(__ldg(probe_rad_f16 + base + y0 * S + x0)) * 100.0f;
        float d10 = __half2float(__ldg(probe_rad_f16 + base + y0 * S + x1)) * 100.0f;
        float d01 = __half2float(__ldg(probe_rad_f16 + base + y1 * S + x0)) * 100.0f;
        float d11 = __half2float(__ldg(probe_rad_f16 + base + y1 * S + x1)) * 100.0f;
        float d_min = fminf(fminf(d00, d10), fminf(d01, d11));
        float d_max = fmaxf(fmaxf(d00, d10), fmaxf(d01, d11));
        if (d_max - d_min > 85.0f) {
            int ix = min(max(int(fx + 0.5f), 0), S - 1);
            int iy = min(max(int(fy + 0.5f), 0), S - 1);
            r_prb = __half2float(__ldg(probe_rad_f16 + base + iy * S + ix)) * 100.0f;
        } else {
            r_prb = (1.0f - wx) * (1.0f - wy) * d00 + wx * (1.0f - wy) * d10
                  + (1.0f - wx) * wy * d01 + wx * wy * d11;
        }
    }

    float4 c = tex2DLayered<float4>(probe_rgb_tex_layered, fx + 0.5f, fy + 0.5f, p_idx * 6 + face);
    out_rgb = make_float3(c.x, c.y, c.z);
    out_rel_err = fabsf(r_act - r_prb) / fmaxf(fminf(r_act, r_prb), 40.0f);
    out_t = t;
}

template <bool HAS_DYNAMIC, bool USE_TEX, bool HAS_TABLETOP, typename TileIdxT>
__global__ __launch_bounds__(256, HAS_TABLETOP ? 3 : 4) void k_raster_lightfield_tiles_v4(
    const float* __restrict__ probes_pos_cm,
    const uint8_t* __restrict__ probes_rgb,
    const float* __restrict__ probes_rad_cm,
    const __half* __restrict__ probes_rad_f16,
    cudaTextureObject_t probe_rgb_tex_layered,
    cudaTextureObject_t legacy_rgb_texture,
    const SpatialRTCam* __restrict__ cams,
    const float* __restrict__ poses,
    const int* __restrict__ tris,
    const SpatialRTProjVert* __restrict__ pv_all,
    const int* __restrict__ tile_counts,
    const TileIdxT* __restrict__ tile_lists,
    const float* __restrict__ world_table_dr,
    uint8_t* __restrict__ out_rgb_u8,
    __half* __restrict__ out_rgbd_f16,
    int P,
    int S,
    int N_cams,
    int V,
    int L,
    int W,
    int H,
    int tiles_x,
    int tiles_y,
    int max_tile_tris,
    float max_depth_m,
    int shadow_mode,
    int mode,
    int tiles_per_group,
    int num_groups
) {
    __shared__ SharedTriV4 s_tris[HAS_DYNAMIC ? 32 : 1];
    __shared__ SpatialRTCam s_cam;
    __shared__ float s_inv_focal;
    __shared__ int s_pidx[3];
    __shared__ float s_pw[3];
    __shared__ float3 s_ppos[3];
    __shared__ const __half* s_prad_f16[USE_TEX ? 3 : 1];
    __shared__ const float* s_prad[USE_TEX ? 1 : 3];
    __shared__ const uint8_t* s_prgb[USE_TEX ? 1 : 3];
    __shared__ int s_kcount;
    __shared__ int s_p0_los;

    int flat_blk = int(blockIdx.x);
    int cam_i = flat_blk / num_groups;
    int grp_i = flat_blk - cam_i * num_groups;
    if (cam_i >= N_cams) return;

    int lin_tid = threadIdx.y * SPATIALRT_TILE_SZ + threadIdx.x;

    if (lin_tid == 0) {
        SpatialRTCam cam = cams[cam_i];
        s_cam = cam;
        s_inv_focal = 1.0f / cam.focal;
        float3 eye = make_float3(cam.eye[0], cam.eye[1], cam.eye[2]);
        if (P == 1) {
            s_kcount = 1;
            s_p0_los = 1;
            s_pidx[0] = 0;
            s_ppos[0] = make_float3(probes_pos_cm[0], probes_pos_cm[1], probes_pos_cm[2]);
            s_pw[0] = 1.0f;
            if (USE_TEX) {
                s_prad_f16[0] = probes_rad_f16;
            } else {
                s_prad[0] = probes_rad_cm;
                s_prgb[0] = probes_rgb;
            }
        } else {
            int k_use = min(P, 3);
            s_kcount = k_use;
            float best_score[3] = {1e30f, 1e30f, 1e30f};
            float best_d2[3] = {1e30f, 1e30f, 1e30f};
            int best_i[3] = {0, 0, 0};
            for (int pi = 0; pi < P; ++pi) {
                float dx = eye.x - probes_pos_cm[pi * 3 + 0];
                if (fabsf(dx) > 4500.0f) continue;
                float dy = eye.y - probes_pos_cm[pi * 3 + 1];
                if (fabsf(dy) > 4500.0f) continue;
                float dz = eye.z - probes_pos_cm[pi * 3 + 2];
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 >= best_score[2]) continue;
                float dist_cm = sqrtf(d2);
                float score = d2;
                if (dist_cm > 8.0f) {
                    float wall_r = USE_TEX
                        ? sample_probe_depth_nn_f16(probes_rad_f16, pi, S, make_float3(dx, dy, dz))
                        : sample_probe_depth_nn(probes_rad_cm, pi, S, make_float3(dx, dy, dz));
                    if (dist_cm > wall_r + 12.0f) {
                        score = d2 + 1.0e9f;
                    }
                }
                if (score < best_score[0]) {
                    best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                    best_score[1] = best_score[0]; best_d2[1] = best_d2[0]; best_i[1] = best_i[0];
                    best_score[0] = score;         best_d2[0] = d2;         best_i[0] = pi;
                } else if (score < best_score[1]) {
                    best_score[2] = best_score[1]; best_d2[2] = best_d2[1]; best_i[2] = best_i[1];
                    best_score[1] = score;         best_d2[1] = d2;         best_i[1] = pi;
                } else if (score < best_score[2]) {
                    best_score[2] = score;         best_d2[2] = d2;         best_i[2] = pi;
                }
            }
            s_p0_los = (best_score[0] < 1.0e9f) ? 1 : 0;
            float wsum = 0.0f;
            for (int k = 0; k < k_use; ++k) {
                int pid = best_i[k];
                s_pidx[k] = pid;
                s_ppos[k] = make_float3(probes_pos_cm[pid * 3 + 0], probes_pos_cm[pid * 3 + 1], probes_pos_cm[pid * 3 + 2]);
                if (USE_TEX) {
                    s_prad_f16[k] = probes_rad_f16 + size_t(pid) * 6 * S * S;
                } else {
                    s_prad[k] = probes_rad_cm + size_t(pid) * 6 * S * S;
                    s_prgb[k] = probes_rgb + size_t(pid) * 6 * S * S * 3;
                }
                float wk = 1.0f / (6.0f + 0.035f * best_d2[k]);
                if (best_score[k] >= 1.0e9f && k > 0) wk *= 1e-4f;
                if (k == 2) wk *= 0.25f;
                s_pw[k] = wk;
                wsum += wk;
            }
            float inv_w = 1.0f / fmaxf(wsum, 1e-8f);
            for (int k = 0; k < k_use; ++k) s_pw[k] *= inv_w;
        }
    }
    __syncthreads();

    int num_tiles = tiles_x * tiles_y;
    int group_end = min((grp_i + 1) * tiles_per_group, num_tiles);
    const SpatialRTProjVert* pv = HAS_DYNAMIC ? (pv_all + size_t(cam_i) * V) : nullptr;

    for (int tile_idx = grp_i * tiles_per_group; tile_idx < group_end; ++tile_idx) {
        int tx = tile_idx % tiles_x;
        int ty = tile_idx / tiles_x;
        int px = tx * SPATIALRT_TILE_SZ + threadIdx.x;
        int py = ty * SPATIALRT_TILE_SZ + threadIdx.y;
        bool valid_px = (px < W && py < H);

        float best_r = 0.0f, best_g = 0.0f, best_b = 0.0f;
        float best_z = 1e9f;
        float best_mat = 0.0f;
        int best_entry = -1;

        if (valid_px) {
            float rx = (float(px) + 0.5f - s_cam.cx) * s_inv_focal;
            float ry = (s_cam.cy - (float(py) + 0.5f)) * s_inv_focal;
            float3 eye = make_float3(s_cam.eye[0], s_cam.eye[1], s_cam.eye[2]);
            float3 fwd = make_float3(s_cam.fwd[0], s_cam.fwd[1], s_cam.fwd[2]);
            float3 raw_ray = make_float3(
                fwd.x + rx * s_cam.right[0] + ry * s_cam.up[0],
                fwd.y + rx * s_cam.right[1] + ry * s_cam.up[1],
                fwd.z + rx * s_cam.right[2] + ry * s_cam.up[2]
            );
            float inv_rlen = rsqrtf(fmaxf(f3_dot(raw_ray, raw_ray), 1e-12f));
            float3 d = f3_mul(raw_ray, inv_rlen);
            float cos_fwd = f3_dot(d, fwd);

            float d_init0 = USE_TEX
                ? sample_probe_depth_nn_f16(probes_rad_f16, s_pidx[0], S, d)
                : sample_probe_depth_nn(probes_rad_cm, s_pidx[0], S, d);
            float d_init1 = (s_kcount > 1)
                ? (USE_TEX
                    ? sample_probe_depth_nn_f16(probes_rad_f16, s_pidx[1], S, d)
                    : sample_probe_depth_nn(probes_rad_cm, s_pidx[1], S, d))
                : d_init0;
            float t_min_seed = fminf(d_init0, d_init1);

            float acc_w = 0.0f;
            float3 acc_rgb = make_float3(0.0f, 0.0f, 0.0f);
            float best_err = 1e9f;
            float best_t_ray = d_init0;

            for (int k = 0; k < s_kcount; ++k) {
                // Warp-coherent LOS-verified adaptive early-exit for occluded 2nd probe or weak 3rd probe:
                // only skips when primary probe has direct line-of-sight AND the entire warp already achieved
                // < 0.6% depth consistency (< 1.8cm at 3m); disoccluded edges automatically trace all 3 probes.
                if (k == 1 && s_p0_los && s_pw[1] < 0.005f && __all_sync(__activemask(), best_err < 0.006f)) {
                    continue;
                }
                if (k == 2 && s_p0_los && s_pw[2] < 0.08f && __all_sync(__activemask(), best_err < 0.006f)) {
                    continue;
                }
                float3 prgb;
                float pt, perr;
                float seed_k = (k == 0) ? t_min_seed
                    : (k == 1) ? d_init1
                    : (USE_TEX
                        ? sample_probe_depth_nn_f16(probes_rad_f16, s_pidx[k], S, d)
                        : sample_probe_depth_nn(probes_rad_cm, s_pidx[k], S, d));
                if (USE_TEX) {
                    trace_single_probe_v4(
                        s_prad_f16[k], probe_rgb_tex_layered, s_pidx[k], s_ppos[k], S, eye, d, seed_k, prgb, pt, perr
                    );
                } else {
                    trace_single_probe(
                        s_prgb[k], s_prad[k], legacy_rgb_texture, s_pidx[k], P * 6 * S, s_ppos[k], S, eye, d, seed_k, prgb, pt, perr
                    );
                }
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

            if (shadow_mode == 1 && best_z < 2200.0f && L >= 2) {
                float3 w_pt = f3_add(eye, f3_mul(d, best_t_ray));
                const float* env_tf = poses + size_t(s_cam.world_idx) * L * 7;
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

        if (HAS_DYNAMIC) {
            size_t flat_tile = size_t(cam_i) * num_tiles + tile_idx;
            int count = min(tile_counts[flat_tile], max_tile_tris);
            if (count > 0) {
                float sample_x = float(px) + 0.5f;
                float sample_y = float(py) + 0.5f;
                float best_inv_z = (best_z < 1e8f && best_z > 1e-4f) ? (1.0f / best_z) : 0.0f;
                const float background_inv_z = best_inv_z;
                bool hit_dyn = false;

                for (int base = 0; base < count; base += 32) {
                    int chunk = min(32, count - base);
                    if (lin_tid < chunk) {
                        int entry = int(tile_lists[flat_tile * size_t(max_tile_tris) + base + lin_tid]);
                        s_tris[lin_tid] = load_shared_tri_v4(pv, tris, entry);
                    }
                    __syncthreads();

                    if (valid_px) {
                        #pragma unroll 4
                        for (int k = 0; k < chunk; ++k) {
                            const SharedTriV4& t = s_tris[k];
                            if (t.entry < 0) continue;
                            float dx = sample_x - t.cx;
                            float dy = sample_y - t.cy;
                            float w0 = __fadd_rn(__fmul_rn(t.e0a, dx), __fmul_rn(t.e0b, dy));
                            if (w0 >= -2e-6f) {
                                float w1 = __fadd_rn(__fmul_rn(t.e1a, dx), __fmul_rn(t.e1b, dy));
                                if (w1 >= -2e-6f && (w0 + w1) <= 1.000002f) {
                                    float iz = fmaf(w0, t.dz0, fmaf(w1, t.dz1, t.z2));
                                    if (iz > 1e-6f && prefer_dynamic_depth<true>(iz, best_inv_z, t.entry, best_entry, background_inv_z)) {
                                        best_inv_z = iz;
                                        best_entry = t.entry;
                                        best_r = fmaf(w0, t.dr0, fmaf(w1, t.dr1, t.r2));
                                        best_g = fmaf(w0, t.dg0, fmaf(w1, t.dg1, t.g2));
                                        best_b = fmaf(w0, t.db0, fmaf(w1, t.db1, t.b2));
                                        if (HAS_TABLETOP) best_mat = t.mat;
                                        hit_dyn = true;
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();
                }

                if (valid_px && hit_dyn) {
                    best_z = 1.0f / best_inv_z;
                    best_r *= best_z;
                    best_g *= best_z;
                    best_b *= best_z;
                }
            }

            if (HAS_TABLETOP && valid_px && best_mat < -1.5f && best_z < 1e7f) {
                float rx_o = (float(px) + 0.5f - s_cam.cx) * s_inv_focal;
                float ry_o = (s_cam.cy - (float(py) + 0.5f)) * s_inv_focal;
                float3 hit_w = make_float3(
                    s_cam.eye[0] + best_z * (s_cam.fwd[0] + rx_o * s_cam.right[0] + ry_o * s_cam.up[0]),
                    s_cam.eye[1] + best_z * (s_cam.fwd[1] + rx_o * s_cam.right[1] + ry_o * s_cam.up[1]),
                    s_cam.eye[2] + best_z * (s_cam.fwd[2] + rx_o * s_cam.right[2] + ry_o * s_cam.up[2])
                );
                float ao = 1.0f;
                int world_i = s_cam.world_idx;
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
                float3 oak_c = (world_table_dr != nullptr)
                    ? eval_dr_tabletop_srgb(hit_w.x, hit_w.y, ao * vign, world_table_dr + size_t(world_i) * 8)
                    : eval_natural_oak_wood_srgb(hit_w.x, hit_w.y, ao * vign);
                best_r = oak_c.x;
                best_g = oak_c.y;
                best_b = oak_c.z;
            }
        }

        if (valid_px) {
            size_t out_px = (size_t(cam_i) * H + py) * W + px;
            if (mode == 0) {
                out_rgb_u8[out_px * 3 + 0] = uint8_t(fminf(fmaxf(best_r * 255.0f + 0.5f, 0.0f), 255.0f));
                out_rgb_u8[out_px * 3 + 1] = uint8_t(fminf(fmaxf(best_g * 255.0f + 0.5f, 0.0f), 255.0f));
                out_rgb_u8[out_px * 3 + 2] = uint8_t(fminf(fmaxf(best_b * 255.0f + 0.5f, 0.0f), 255.0f));
            } else {
                float d_m = (best_z < 1e8f) ? (best_z * 0.01f) : 0.0f;
                if (max_depth_m > 0.0f) {
                    d_m = fminf(fmaxf(d_m, 0.0f), max_depth_m);
                }
                __half2 h01 = __halves2half2(__float2half(best_r), __float2half(best_g));
                __half2 h23 = __halves2half2(__float2half(best_b), __float2half(d_m));
                uint2 packed;
                packed.x = *reinterpret_cast<const unsigned int*>(&h01);
                packed.y = *reinterpret_cast<const unsigned int*>(&h23);
                __stcs(reinterpret_cast<uint2*>(out_rgbd_f16) + out_px, packed);
            }
        }
    }
}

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
) {
    if (N_cams <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int tiles_x = (W + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int tiles_y = (H + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    int k_cams = (cams_per_world > 1) ? cams_per_world : 1;
    bool has_dynamic = (V > 0 && T > 0);
    bool use_dr_verts = (link_mat_dr != nullptr || world_light_dr != nullptr);

    if (has_dynamic) {
        cudaMemsetAsync(tile_counts_scratch, 0, size_t(N_cams) * num_tiles * sizeof(int), stream);
    }

    if (!cams_prebuilt) {
        unsigned int cam_blks = static_cast<unsigned int>((N_cams + 127) / 128);
        if (cam_intrinsics_dr != nullptr) {
            k_build_cameras<true><<<cam_blks, 128, 0, stream>>>(
                cam_deg, nullptr, cam_intrinsics_dr, cam_scratch, N_cams, W, H, fov_deg, k_cams
            );
        } else {
            k_build_cameras<false><<<cam_blks, 128, 0, stream>>>(
                cam_deg, nullptr, nullptr, cam_scratch, N_cams, W, H, fov_deg, k_cams
            );
        }
    }

    if (has_dynamic) {
        size_t total_v = size_t(N_cams) * size_t(V);
        unsigned int v_blks = static_cast<unsigned int>((total_v + 255) / 256);
        if (use_dr_verts) {
            k_project_and_shade_verts_v4<true><<<v_blks, 256, 0, stream>>>(
                v_pos, v_nrm, v_col, v_link, poses, cam_scratch, link_mat_dr, world_light_dr,
                pv_scratch, N_cams, V, L, exp_scale
            );
        } else {
            k_project_and_shade_verts_v4<false><<<v_blks, 256, 0, stream>>>(
                v_pos, v_nrm, v_col, v_link, poses, cam_scratch, nullptr, nullptr,
                pv_scratch, N_cams, V, L, exp_scale
            );
        }

        size_t total_t = size_t(N_cams) * size_t(T);
        unsigned int t_blks = static_cast<unsigned int>((total_t + 255) / 256);
        if (tile_list_is_u16) {
            k_bin_triangles_v4<uint16_t><<<t_blks, 256, 0, stream>>>(
                tris, pv_scratch, tile_counts_scratch, reinterpret_cast<uint16_t*>(tile_lists_scratch),
                N_cams, V, T, W, H, tiles_x, tiles_y, max_tile_tris
            );
        } else {
            k_bin_triangles_v4<int><<<t_blks, 256, 0, stream>>>(
                tris, pv_scratch, tile_counts_scratch, reinterpret_cast<int*>(tile_lists_scratch),
                N_cams, V, T, W, H, tiles_x, tiles_y, max_tile_tris
            );
        }
    }

    const int target_blocks = 4096;
    int groups_per_camera = min(num_tiles, max(1, (target_blocks + N_cams - 1) / N_cams));
    int tiles_per_group = (num_tiles + groups_per_camera - 1) / groups_per_camera;
    int num_groups = (num_tiles + tiles_per_group - 1) / tiles_per_group;
    dim3 blk_r(SPATIALRT_TILE_SZ, SPATIALRT_TILE_SZ, 1);
    dim3 grd_r(uint32_t(num_groups) * uint32_t(N_cams), 1, 1);

    bool use_tex = (probe_rgb_tex_layered != 0 && probes_rad_f16 != nullptr);
    uint8_t* out_u8 = (mode == 0) ? reinterpret_cast<uint8_t*>(out_frames) : nullptr;
    __half* out_f16 = (mode == 1) ? reinterpret_cast<__half*>(out_frames) : nullptr;

    #define LAUNCH_LF_V4(DYN, TEX, TBL, TIDXT) \
        k_raster_lightfield_tiles_v4<DYN, TEX, TBL, TIDXT><<<grd_r, blk_r, 0, stream>>>( \
            probes_pos_cm, probes_rgb, probes_rad_cm, \
            reinterpret_cast<const __half*>(probes_rad_f16), \
            cudaTextureObject_t(probe_rgb_tex_layered), \
            cudaTextureObject_t(legacy_rgb_texture), \
            cam_scratch, poses, tris, pv_scratch, tile_counts_scratch, \
            reinterpret_cast<const TIDXT*>(tile_lists_scratch), world_table_dr, \
            out_u8, out_f16, P, S, N_cams, V, L, W, H, tiles_x, tiles_y, \
            max_tile_tris, max_depth_m, shadow_mode, mode, tiles_per_group, num_groups \
        )

    if (!has_dynamic) {
        if (use_tex) { LAUNCH_LF_V4(false, true,  false, uint16_t); }
        else         { LAUNCH_LF_V4(false, false, false, uint16_t); }
    } else if (use_tex) {
        if (has_tabletop) {
            if (tile_list_is_u16) { LAUNCH_LF_V4(true, true, true,  uint16_t); }
            else                  { LAUNCH_LF_V4(true, true, true,  int);      }
        } else {
            if (tile_list_is_u16) { LAUNCH_LF_V4(true, true, false, uint16_t); }
            else                  { LAUNCH_LF_V4(true, true, false, int);      }
        }
    } else {
        if (has_tabletop) {
            if (tile_list_is_u16) { LAUNCH_LF_V4(true, false, true,  uint16_t); }
            else                  { LAUNCH_LF_V4(true, false, true,  int);      }
        } else {
            if (tile_list_is_u16) { LAUNCH_LF_V4(true, false, false, uint16_t); }
            else                  { LAUNCH_LF_V4(true, false, false, int);      }
        }
    }
    #undef LAUNCH_LF_V4

    return int(cudaGetLastError());
}

// Mode A v4: Strictly general Live G-Buffer SplitSpace Compositor
template <bool HAS_TABLETOP, typename TileIdxT>
__global__ void k_raster_gbuffer_v4(
    const uint2* __restrict__ bg_rgbd_u2,
    const SpatialRTCam* __restrict__ cams,
    const float* __restrict__ poses,
    const int* __restrict__ tris,
    const SpatialRTProjVert* __restrict__ pv_all,
    const int* __restrict__ tile_counts,
    const TileIdxT* __restrict__ tile_lists,
    const float* __restrict__ world_table_dr,
    uint8_t* __restrict__ out_rgb_u8,
    __half* __restrict__ out_rgbd_f16,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    int tiles_x,
    int tiles_y,
    int max_tile_tris,
    int mode
) {
    __shared__ SharedTriV4 s_tris[32];
    __shared__ float3 s_casters[4];

    int num_tiles = tiles_x * tiles_y;
    int flat_blk = int(blockIdx.x);
    int cam_i = flat_blk / num_tiles;
    int tile_idx = flat_blk - cam_i * num_tiles;
    if (cam_i >= N_cams) return;

    int tx = tile_idx % tiles_x;
    int ty = tile_idx / tiles_x;
    int px = tx * SPATIALRT_TILE_SZ + threadIdx.x;
    int py = ty * SPATIALRT_TILE_SZ + threadIdx.y;
    int lin_tid = threadIdx.y * SPATIALRT_TILE_SZ + threadIdx.x;
    bool valid_px = (px < W && py < H);

    SpatialRTCam cam = cams[cam_i];
    int world_i = cam.world_idx;
    int bg_i = cam.bg_idx;
    size_t flat_tile = size_t(cam_i) * num_tiles + tile_idx;
    int count = (V > 0 && T > 0) ? min(tile_counts[flat_tile], max_tile_tris) : 0;

    // Fast path for empty background tiles without 4-caster contact shadow: pure 64-bit __ldg -> __stcs copy
    if (count == 0 && L < 12 && mode == 1) {
        if (valid_px) {
            size_t bg_px = (size_t(bg_i) * H + py) * W + px;
            size_t out_px = (size_t(cam_i) * H + py) * W + px;
            __stcs(reinterpret_cast<uint2*>(out_rgbd_f16) + out_px, __ldg(bg_rgbd_u2 + bg_px));
        }
        return;
    }

    if (L >= 12) {
        if (lin_tid < 4) {
            const int caster_ids[4] = {0, 6, 8, 11};
            const float* ctf = poses + (size_t(world_i) * L + caster_ids[lin_tid]) * 7;
            s_casters[lin_tid] = make_float3(ctf[0], ctf[1], ctf[2]);
        }
        __syncthreads();
    }

    uint2 bg_u2 = make_uint2(0u, 0u);
    float best_r = 0.0f, best_g = 0.0f, best_b = 0.0f;
    float best_z = 1e9f;
    float best_inv_z = 0.0f;
    float best_mat = 0.0f;
    int best_entry = -1;
    bool modified = false;

    if (valid_px) {
        size_t bg_px_off = (size_t(bg_i) * H + py) * W + px;
        bg_u2 = __ldg(bg_rgbd_u2 + bg_px_off);
        float2 rg = __half22float2(*reinterpret_cast<const __half2*>(&bg_u2.x));
        float2 bd = __half22float2(*reinterpret_cast<const __half2*>(&bg_u2.y));
        best_r = rg.x;
        best_g = rg.y;
        best_b = bd.x;
        float bg_dm = bd.y;
        if (bg_dm > 0.01f) {
            best_z = bg_dm * 100.0f;
            best_inv_z = 1.0f / best_z;
        }

        if (L >= 12 && best_z < 380.0f) {
            float inv_focal = 1.0f / cam.focal;
            float rx = (float(px) + 0.5f - 0.5f * float(W)) * inv_focal;
            float ry = (0.5f * float(H) - (float(py) + 0.5f)) * inv_focal;
            float3 w_pt = make_float3(
                cam.eye[0] + best_z * (cam.fwd[0] + rx * cam.right[0] + ry * cam.up[0]),
                cam.eye[1] + best_z * (cam.fwd[1] + rx * cam.right[1] + ry * cam.up[1]),
                cam.eye[2] + best_z * (cam.fwd[2] + rx * cam.right[2] + ry * cam.up[2])
            );
            float sh_atten = 1.0f;
            const float caster_rad[4] = {9.5f, 7.5f, 6.8f, 5.2f};
            #pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                float3 cp = s_casters[ci];
                float dz_c = cp.z - w_pt.z;
                if (dz_c > -1.5f && dz_c < 55.0f) {
                    float dz_pos = fmaxf(dz_c, 0.0f);
                    float dx = w_pt.x - (cp.x + 0.22f * dz_pos);
                    float dy = w_pt.y - (cp.y + 0.16f * dz_pos);
                    float r_eff = caster_rad[ci] + 0.14f * dz_pos;
                    float d2 = (dx * dx + dy * dy) / (r_eff * r_eff);
                    if (d2 < 1.8f) {
                        float strength = (ci == 3 ? 0.34f : 0.22f) * expf(-1.6f * d2) / (1.0f + 0.03f * dz_pos);
                        sh_atten *= (1.0f - strength);
                    }
                }
            }
            if (sh_atten < 0.9999f) {
                best_r *= sh_atten;
                best_g *= sh_atten;
                best_b *= (sh_atten * 0.98f + 0.02f);
                modified = true;
            }
        }
    }

    const float background_inv_z = best_inv_z;
    if (count > 0) {
        const SpatialRTProjVert* pv = pv_all + size_t(cam_i) * V;
        float sample_x = float(px) + 0.5f;
        float sample_y = float(py) + 0.5f;
        bool hit_dyn = false;

        for (int base = 0; base < count; base += 32) {
            int chunk = min(32, count - base);
            if (lin_tid < chunk) {
                int entry = int(tile_lists[flat_tile * size_t(max_tile_tris) + base + lin_tid]);
                s_tris[lin_tid] = load_shared_tri_v4(pv, tris, entry);
            }
            __syncthreads();

            if (valid_px) {
                #pragma unroll 4
                for (int k = 0; k < chunk; ++k) {
                    const SharedTriV4& t = s_tris[k];
                    if (t.entry < 0) continue;
                    float dx = sample_x - t.cx;
                    float dy = sample_y - t.cy;
                    float w0 = __fadd_rn(__fmul_rn(t.e0a, dx), __fmul_rn(t.e0b, dy));
                    if (w0 >= -2e-6f) {
                        float w1 = __fadd_rn(__fmul_rn(t.e1a, dx), __fmul_rn(t.e1b, dy));
                        if (w1 >= -2e-6f && (w0 + w1) <= 1.000002f) {
                            float iz = fmaf(w0, t.dz0, fmaf(w1, t.dz1, t.z2));
                            if (iz > 1e-6f && prefer_dynamic_depth<true>(iz, best_inv_z, t.entry, best_entry, background_inv_z)) {
                                best_inv_z = iz;
                                best_entry = t.entry;
                                best_r = fmaf(w0, t.dr0, fmaf(w1, t.dr1, t.r2));
                                best_g = fmaf(w0, t.dg0, fmaf(w1, t.dg1, t.g2));
                                best_b = fmaf(w0, t.db0, fmaf(w1, t.db1, t.b2));
                                if (HAS_TABLETOP) best_mat = t.mat;
                                hit_dyn = true;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (valid_px && hit_dyn) {
            best_z = 1.0f / best_inv_z;
            best_r *= best_z;
            best_g *= best_z;
            best_b *= best_z;
            modified = true;
        }
    }

    if (!valid_px) return;

    if (HAS_TABLETOP && best_mat < -1.5f && best_z < 1e7f) {
        float inv_focal = 1.0f / cam.focal;
        float rx_o = (float(px) + 0.5f - 0.5f * float(W)) * inv_focal;
        float ry_o = (0.5f * float(H) - (float(py) + 0.5f)) * inv_focal;
        float3 hit_w = make_float3(
            cam.eye[0] + best_z * (cam.fwd[0] + rx_o * cam.right[0] + ry_o * cam.up[0]),
            cam.eye[1] + best_z * (cam.fwd[1] + rx_o * cam.right[1] + ry_o * cam.up[1]),
            cam.eye[2] + best_z * (cam.fwd[2] + rx_o * cam.right[2] + ry_o * cam.up[2])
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
        float3 oak_c = (world_table_dr != nullptr)
            ? eval_dr_tabletop_srgb(hit_w.x, hit_w.y, ao * vign, world_table_dr + size_t(world_i) * 8)
            : eval_natural_oak_wood_srgb(hit_w.x, hit_w.y, ao * vign);
        best_r = oak_c.x;
        best_g = oak_c.y;
        best_b = oak_c.z;
        modified = true;
    }

    size_t out_px = (size_t(cam_i) * H + py) * W + px;
    if (mode == 0) {
        out_rgb_u8[out_px * 3 + 0] = uint8_t(fminf(fmaxf(best_r * 255.0f + 0.5f, 0.0f), 255.0f));
        out_rgb_u8[out_px * 3 + 1] = uint8_t(fminf(fmaxf(best_g * 255.0f + 0.5f, 0.0f), 255.0f));
        out_rgb_u8[out_px * 3 + 2] = uint8_t(fminf(fmaxf(best_b * 255.0f + 0.5f, 0.0f), 255.0f));
    } else if (!modified) {
        __stcs(reinterpret_cast<uint2*>(out_rgbd_f16) + out_px, bg_u2);
    } else {
        float d_m = (best_z < 1e8f) ? (best_z * 0.01f) : 0.0f;
        __half2 h01 = __halves2half2(__float2half(best_r), __float2half(best_g));
        __half2 h23 = __halves2half2(__float2half(best_b), __float2half(d_m));
        uint2 packed;
        packed.x = *reinterpret_cast<const unsigned int*>(&h01);
        packed.y = *reinterpret_cast<const unsigned int*>(&h23);
        __stcs(reinterpret_cast<uint2*>(out_rgbd_f16) + out_px, packed);
    }
}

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
) {
    if (N_cams <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int tiles_x = (W + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int tiles_y = (H + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    int k_cams = (cams_per_world > 1) ? cams_per_world : 1;
    bool has_dynamic = (V > 0 && T > 0);
    bool use_dr_verts = (link_mat_dr != nullptr || world_light_dr != nullptr);

    if (has_dynamic) {
        cudaMemsetAsync(tile_counts_scratch, 0, size_t(N_cams) * num_tiles * sizeof(int), stream);
    }

    k_build_cameras<false><<<static_cast<unsigned int>((N_cams + 127) / 128), 128, 0, stream>>>(
        cam_deg, bg_indices, nullptr, cam_scratch, N_cams, W, H, fov_deg, k_cams
    );

    if (has_dynamic) {
        size_t total_v = size_t(N_cams) * size_t(V);
        unsigned int v_blks = static_cast<unsigned int>((total_v + 255) / 256);
        if (use_dr_verts) {
            k_project_and_shade_verts_v4<true><<<v_blks, 256, 0, stream>>>(
                v_pos, v_nrm, v_col, v_link, poses, cam_scratch, link_mat_dr, world_light_dr,
                pv_scratch, N_cams, V, L, exp_scale
            );
        } else {
            k_project_and_shade_verts_v4<false><<<v_blks, 256, 0, stream>>>(
                v_pos, v_nrm, v_col, v_link, poses, cam_scratch, nullptr, nullptr,
                pv_scratch, N_cams, V, L, exp_scale
            );
        }

        size_t total_t = size_t(N_cams) * size_t(T);
        unsigned int t_blks = static_cast<unsigned int>((total_t + 255) / 256);
        if (tile_list_is_u16) {
            k_bin_triangles_v4<uint16_t><<<t_blks, 256, 0, stream>>>(
                tris, pv_scratch, tile_counts_scratch, reinterpret_cast<uint16_t*>(tile_lists_scratch),
                N_cams, V, T, W, H, tiles_x, tiles_y, max_tile_tris
            );
        } else {
            k_bin_triangles_v4<int><<<t_blks, 256, 0, stream>>>(
                tris, pv_scratch, tile_counts_scratch, reinterpret_cast<int*>(tile_lists_scratch),
                N_cams, V, T, W, H, tiles_x, tiles_y, max_tile_tris
            );
        }
    }

    dim3 blk_r(SPATIALRT_TILE_SZ, SPATIALRT_TILE_SZ, 1);
    dim3 grd_r(uint32_t(num_tiles) * uint32_t(N_cams), 1, 1);
    uint8_t* out_u8 = (mode == 0) ? reinterpret_cast<uint8_t*>(out_frames) : nullptr;
    __half* out_f16 = (mode == 1) ? reinterpret_cast<__half*>(out_frames) : nullptr;

    #define LAUNCH_GB_V4(TBL, TIDXT) \
        k_raster_gbuffer_v4<TBL, TIDXT><<<grd_r, blk_r, 0, stream>>>( \
            reinterpret_cast<const uint2*>(bg_rgbd_f16), cam_scratch, poses, tris, pv_scratch, \
            tile_counts_scratch, reinterpret_cast<const TIDXT*>(tile_lists_scratch), world_table_dr, \
            out_u8, out_f16, N_cams, V, T, L, W, H, tiles_x, tiles_y, max_tile_tris, mode \
        )

    if (has_tabletop) {
        if (tile_list_is_u16) { LAUNCH_GB_V4(true,  uint16_t); }
        else                  { LAUNCH_GB_V4(true,  int);      }
    } else {
        if (tile_list_is_u16) { LAUNCH_GB_V4(false, uint16_t); }
        else                  { LAUNCH_GB_V4(false, int);      }
    }
    #undef LAUNCH_GB_V4

    return int(cudaGetLastError());
}

#include <math_constants.h>
#include <limits.h>

// -----------------------------------------------------------------------------
// CG-Pro v5. The scratch layout is shared with v4, its interpretation is not.
// -----------------------------------------------------------------------------
static_assert(sizeof(SpatialRTOptionsV5) == 112 && offsetof(SpatialRTOptionsV5, uv) == 32);
static_assert(sizeof(SpatialRTProjVert) == 32 && sizeof(SpatialRTCam) == 80);

SPATIALRT_API int spatialrt_cuda_destroy_mesh_tex_v5(uint64_t array_handle, uint64_t raw, uint64_t srgb) {
    cudaError_t a = raw ? cudaDestroyTextureObject(raw) : cudaSuccess;
    cudaError_t b = srgb ? cudaDestroyTextureObject(srgb) : cudaSuccess;
    cudaError_t c = array_handle ? cudaFreeArray(reinterpret_cast<cudaArray_t>(array_handle)) : cudaSuccess;
    return int(a ? a : b ? b : c);
}

SPATIALRT_API int spatialrt_cuda_create_mesh_tex_v5(
    const uint8_t* rgba_device, int w, int h, int layers, int wrap, int linear,
    uint64_t* array_out, uint64_t* raw_out, uint64_t* srgb_out, void* stream
) {
    if (!array_out || !raw_out || !srgb_out || !rgba_device || w <= 0 || h <= 0 || layers <= 0)
        return int(cudaErrorInvalidValue);
    *array_out = *raw_out = *srgb_out = 0;
    cudaArray_t array = nullptr;
    cudaChannelFormatDesc channel = cudaCreateChannelDesc<uchar4>();
    cudaExtent extent = make_cudaExtent(w, h, layers);
    cudaError_t err = cudaMalloc3DArray(&array, &channel, extent, cudaArrayLayered);
    if (err) return int(err);
    cudaMemcpy3DParms copy{};
    copy.srcPtr = make_cudaPitchedPtr(const_cast<uint8_t*>(rgba_device), size_t(w)*4, size_t(w)*4, h);
    copy.dstArray = array;
    copy.extent = extent;
    copy.kind = cudaMemcpyDeviceToDevice;
    err = cudaMemcpy3DAsync(&copy, reinterpret_cast<cudaStream_t>(stream));
    cudaResourceDesc resource{};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = array;
    cudaTextureDesc view{};
    view.addressMode[0] = view.addressMode[1] = wrap ? cudaAddressModeWrap : cudaAddressModeClamp;
    view.filterMode = linear ? cudaFilterModeLinear : cudaFilterModePoint;
    view.readMode = cudaReadModeNormalizedFloat;
    view.normalizedCoords = 1;
    cudaTextureObject_t raw = 0, srgb = 0;
    if (!err) err = cudaCreateTextureObject(&raw, &resource, &view, nullptr);
    view.sRGB = 1;
    if (!err) err = cudaCreateTextureObject(&srgb, &resource, &view, nullptr);
    if (err) {
        spatialrt_cuda_destroy_mesh_tex_v5(reinterpret_cast<uint64_t>(array), raw, srgb);
        return int(err);
    }
    *array_out = reinterpret_cast<uint64_t>(array);
    *raw_out = raw;
    *srgb_out = srgb;
    return 0;
}

#include <type_traits>
#define V5_INLINE __device__ __forceinline__

V5_INLINE float3 clamp_rgb_v5(float3 c) {
    return make_float3(__saturatef(c.x), __saturatef(c.y), __saturatef(c.z));
}

V5_INLINE void material_v5(float3& base, float& rough, const float* lm) {
    float3 color = make_float3(lm[0], lm[1], lm[2]);
    if (lm[3] >= 0) {
        base = clamp_rgb_v5(color);
        if (rough >= 0) rough = fminf(fmaxf(lm[3], 0.03f), 0.98f);
        else base = make_float3(linear_to_srgb(base.x), linear_to_srgb(base.y), linear_to_srgb(base.z));
    } else {
        base = clamp_rgb_v5(make_float3(base.x*color.x, base.y*color.y, base.z*color.z));
        if (rough >= 0) rough = fminf(fmaxf(rough + (-lm[3] - 1.0f), 0.03f), 0.98f);
    }
}

// GGX NDF, separable Smith masking and Schlick dielectric Fresnel.
// Return diffuse and specular factors including the incident cosine.
V5_INLINE float2 ggx_v5(float3 n, float3 v, float3 l, float rough) {
    float3 h = f3_norm(f3_add(l, v));
    float nv = fmaxf(1e-5f, f3_dot(n, v)), nl = __saturatef(f3_dot(n, l));
    float nh = __saturatef(f3_dot(n, h));
    float alpha = fmaxf(0.001f, rough * rough), a2 = alpha * alpha;
    float d = (1.f - nh * nh) + nh * nh * a2;
    float D = a2 / (3.14159265f * d * d);
    float F = 0.04f + 0.96f * powf(1.f - __saturatef(f3_dot(v, h)), 5.f);
    float gv = nv + sqrtf(a2 + (1.f - a2) * nv * nv);
    float gl = nl + sqrtf(a2 + (1.f - a2) * nl * nl);
    return make_float2(nl * (1.f - F) / 3.14159265f, nl * D * F / (gv * gl));
}

V5_INLINE float3 lighting_v5(float3 base_c, float rough, float3 wn, float3 v_dir,
                            float exp_scale, const float* wl, bool ggx) {
    if (f3_dot(wn, v_dir) < 0.0f) wn = f3_mul(wn, -1.0f);
    float3 l_sun = f3_norm(make_float3(-0.48f, -0.36f, 0.80f));
    float exp_eff = exp_scale;
    if (wl) {
        l_sun = f3_norm(make_float3(wl[0], wl[1], wl[2]));
        exp_eff *= wl[3];
    }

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
    if (ggx) {
        float2 sun = ggx_v5(wn, v_dir, l_sun, rough);
        float2 fill = ggx_v5(wn, v_dir, l_fill, rough);
        diff1 = 0.68f * sun.x;
        diff2 = 0.28f * fill.x;
        spec = 0.68f * sun.y + 0.28f * fill.y;
    }

    float lin_r = base_c.x * (amb.x + diff1 * 1.04f + diff2 * 0.94f) + spec;
    float lin_g = base_c.y * (amb.y + diff1 * 1.00f + diff2 * 0.97f) + spec;
    float lin_b = base_c.z * (amb.z + diff1 * 0.94f + diff2 * 1.04f) + spec;

    return make_float3(aces_tonemap_srgb(lin_r, exp_eff), aces_tonemap_srgb(lin_g, exp_eff),
                       aces_tonemap_srgb(lin_b, exp_eff));
}

template<bool UseDR, bool HasMeshTex>
__global__ void k_project_and_shade_verts_v5(
    const float* __restrict__ v_pos,
    const float* __restrict__ v_nrm,
    const float* __restrict__ v_col,
    const int* __restrict__ v_link,
    const float* __restrict__ poses,
    const SpatialRTCam* __restrict__ cams,
    const float* __restrict__ link_mat_dr,
    const float* __restrict__ world_light_dr,
    SpatialRTProjVert* __restrict__ out_pv,
    int N_cams,
    int V,
    int L,
    float exp_scale,
    const int* link_layer
) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(N_cams) * size_t(V);
    if (idx >= total) return;
    int cam_i = int(idx / size_t(V));
    int vid = int(idx - size_t(cam_i) * size_t(V));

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
    pv.inv_z = z_cm >= NEAR_CLIP_CM ? __fdiv_rn(1.f, z_cm) : 0.f;
    pv.sx = cam.cx * z_cm + cam.focal * f3_dot(rel, right);
    pv.sy = cam.cy * z_cm - cam.focal * f3_dot(rel, up);

    float3 color = make_float3(v_col[vid*4], v_col[vid*4+1], v_col[vid*4+2]);
    float rough = v_col[vid*4+3];
    pv.pad = 0;
    if (rough < -1.5f) {
        pv.pad = -2.f;
    } else if (HasMeshTex && link_layer[lid] >= 0) {
        pv.pad = rough;
        if (rough >= 0) color = wn;
    } else {
        if (UseDR && link_mat_dr)
            material_v5(color, rough, link_mat_dr + (size_t(world_i)*L + lid)*4);
        const float* wl = UseDR && world_light_dr ? world_light_dr + size_t(world_i)*4 : nullptr;
        color = rough < 0 ? clamp_rgb_v5(color) :
            lighting_v5(color, rough, wn, f3_norm(f3_mul(rel, -1.f)), exp_scale, wl, false);
    }
    pv.r = color.x;
    pv.g = color.y;
    pv.b = color.z;
    out_pv[idx] = pv;
}

// Unused fields are eliminated in binning and depth-only setup.
struct VertexV5 {
    float x, y, z, iz;
    float3 attr;
    float rough;
    float2 uv;
    float3 tint;
    int2 q;
};

V5_INLINE VertexV5 vertex_v5(const SpatialRTProjVert* pv, int i, const float* uv, const float* col) {
    SpatialRTProjVert p = pv[i];
    VertexV5 v{};
    v.x = p.sx; v.y = p.sy; v.z = p.z_cm; v.iz = p.inv_z;
    v.attr = make_float3(p.r, p.g, p.b);
    v.rough = p.pad;
    if (uv) {
        v.uv = make_float2(uv[i*2], uv[i*2+1]);
        v.tint = make_float3(col[i*4], col[i*4+1], col[i*4+2]);
    }
    return v;
}

V5_INLINE float3 lerp3_v5(float3 a, float3 b, float t) {
    return make_float3(fmaf(t,b.x-a.x,a.x), fmaf(t,b.y-a.y,a.y), fmaf(t,b.z-a.z,a.z));
}

// Always interpolate from outside to inside, independent of shared edge direction.
V5_INLINE VertexV5 intersection_v5(VertexV5 a, VertexV5 b) {
    if (b.z == NEAR_CLIP_CM) return b;
    float t = __fdiv_rn(NEAR_CLIP_CM - a.z, b.z - a.z);
    VertexV5 v{};
    v.z = NEAR_CLIP_CM;
    v.iz = __fdiv_rn(1.f, NEAR_CLIP_CM);
    v.x = fmaf(t,b.x-a.x,a.x);
    v.y = fmaf(t,b.y-a.y,a.y);
    v.attr = lerp3_v5(a.attr,b.attr,t);
    v.rough = fmaf(t,b.rough-a.rough,a.rough);
    v.uv = make_float2(fmaf(t,b.uv.x-a.uv.x,a.uv.x), fmaf(t,b.uv.y-a.uv.y,a.uv.y));
    v.tint = lerp3_v5(a.tint,b.tint,t);
    return v;
}

V5_INLINE bool clip_near_triangle_v5(VertexV5& a, VertexV5& b, VertexV5& c, int piece) {
    bool ia = a.z >= NEAR_CLIP_CM, ib = b.z >= NEAR_CLIP_CM, ic = c.z >= NEAR_CLIP_CM;
    if (ia == ib && ib == ic) return ia && !piece;
    // Rotate so the isolated vertex is A. Restore the polygon start for a quad.
    int rot = ib == ic ? 0 : ia == ic ? 1 : 2;
    if (rot == 1) { VertexV5 t = a; a = b; b = c; c = t; }
    if (rot == 2) { VertexV5 t = c; c = b; b = a; a = t; }
    if (a.z >= NEAR_CLIP_CM) {
        if (piece || a.z == NEAR_CLIP_CM) return false;
        b = intersection_v5(b,a);
        c = intersection_v5(c,a);
        return true;
    }
    VertexV5 ca = intersection_v5(a,c), ab = intersection_v5(a,b);
    if (b.z == NEAR_CLIP_CM || c.z == NEAR_CLIP_CM) {
        a = b.z == NEAR_CLIP_CM ? ca : ab;
        return !piece;
    }
    // Original Sutherland-Hodgman order: ca,ab,b,c / c,ca,ab,b / ab,b,c,ca.
    if (rot == 0) {
        a = ca;
        if (!piece) { c = b; b = ab; }
    } else if (rot == 1) {
        a = c;
        c = piece ? b : ab;
        b = piece ? ab : ca;
    } else {
        a = ab;
        if (piece) { b = c; c = ca; }
    }
    return true;
}

V5_INLINE bool snap_v5(VertexV5& v) {
    float x = 256.f * __fdiv_rn(v.x, v.z), y = 256.f * __fdiv_rn(v.y, v.z);
    if (!(fabsf(x) <= (1<<29) && fabsf(y) <= (1<<29))) return false;
    v.q = make_int2(__float2int_rn(x), __float2int_rn(y));
    return true;
}

V5_INLINE int64_t edge_v5(int2 a, int2 b, int2 p) {
    return int64_t(b.x-a.x)*(p.y-a.y) - int64_t(b.y-a.y)*(p.x-a.x);
}

V5_INLINE int bias_v5(int dx, int dy, int fill) {
    return !(dy < 0 || (dy == 0 && (fill ? dx > 0 : dx < 0)));
}

// Keep queue, upload and ABI-only fields out of raster kernels.
struct RasterArgsV5 {
    const float* uv;
    const int* layer;
    const uint8_t* cull;
    unsigned* guard_error;
    uint64_t raw_tex, srgb_tex;
    uint8_t fill, probe, shade, cull_default;

    explicit RasterArgsV5(const SpatialRTOptionsV5& o)
        : uv(o.uv), layer(o.layer), cull(o.cull), guard_error(o.guard_error),
          raw_tex(o.raw_tex), srgb_tex(o.srgb_tex), fill(o.fill), probe(o.probe),
          shade(o.shade), cull_default(o.cull_default) {}
};

struct TriV5 { VertexV5 a,b,c; int64_t area; };

V5_INLINE bool setup_tri_v5(TriV5& t, const SpatialRTProjVert* pv, const int* tris,
                            int entry, const RasterArgsV5& opt, const float* col = nullptr) {
    int tid = entry >> 1;
    const int* f = tris + 3*tid;
    const float* uv = col ? opt.uv : nullptr;
    t.a = vertex_v5(pv, f[0], uv, col);
    t.b = vertex_v5(pv, f[1], uv, col);
    t.c = vertex_v5(pv, f[2], uv, col);
    if (!(isfinite(t.a.z) && isfinite(t.b.z) && isfinite(t.c.z))) {
        atomicExch(opt.guard_error, 1u);
        return false;
    }
    if (t.a.z >= NEAR_CLIP_CM && t.b.z >= NEAR_CLIP_CM && t.c.z >= NEAR_CLIP_CM) {
        if (entry & 1) return false;
    } else if (!clip_near_triangle_v5(t.a,t.b,t.c,entry & 1)) return false;
    if (!(snap_v5(t.a) && snap_v5(t.b) && snap_v5(t.c))) {
        atomicExch(opt.guard_error, 1u);
        return false;
    }
    t.area = edge_v5(t.a.q,t.b.q,t.c.q);
    int cull = opt.cull ? opt.cull[tid] : opt.cull_default;
    if (!t.area || (cull == 1 && t.area < 0) || (cull == 2 && t.area > 0)) return false;
    if (t.area < 0) {
        VertexV5 tmp = t.b; t.b = t.c; t.c = tmp;
        t.area = -t.area;
    }
    return true;
}


struct MacroTriDescV5 { int cam, entry, tx0, ty0, tx1, ty1; };
static_assert(sizeof(MacroTriDescV5) == 24);

struct BinV5 {
    const int* tris;
    const SpatialRTProjVert* pv;
    int* counts;
    void* lists;
    int V, T, W, H, nx, tiles, cap;
    bool u16;
};

struct BoundsV5 { int x0, y0, x1, y1; };

V5_INLINE BoundsV5 bounds_v5(const TriV5& t, const BinV5& bin) {
    int2 a = t.a.q, b = t.b.q, c = t.c.q;
    return {
        max(0, (min(a.x,min(b.x,c.x)) + 127) >> 8),
        max(0, (min(a.y,min(b.y,c.y)) + 127) >> 8),
        min(bin.W-1, (max(a.x,max(b.x,c.x)) - 128) >> 8),
        min(bin.H-1, (max(a.y,max(b.y,c.y)) - 128) >> 8)
    };
}

V5_INLINE bool edge_max_v5(int2 a, int2 b, int2 lo, int2 hi, int fill) {
    int dx = b.x-a.x, dy = b.y-a.y;
    int2 p = make_int2(dy < 0 ? hi.x : lo.x, dx > 0 ? hi.y : lo.y);
    return edge_v5(a,b,p) >= bias_v5(dx,dy,fill);
}

template<class TileIdxT>
V5_INLINE void admit_v5(const BinV5& bin, int cam, int entry, const TriV5& t,
                        BoundsV5 box, int tx, int ty, int fill) {
    int2 lo = make_int2(max(tx*16,box.x0)*256+128, max(ty*16,box.y0)*256+128);
    int2 hi = make_int2(min(tx*16+15,box.x1)*256+128, min(ty*16+15,box.y1)*256+128);
    int2 a = t.a.q, b = t.b.q, c = t.c.q;
    if (!edge_max_v5(a,b,lo,hi,fill) || !edge_max_v5(b,c,lo,hi,fill) ||
        !edge_max_v5(c,a,lo,hi,fill)) return;
    int tile = cam*bin.tiles + ty*bin.nx + tx;
    int slot = atomicAdd(bin.counts + tile, 1);
    if (slot < bin.cap) {
        size_t i = size_t(tile)*bin.cap + slot;
        static_cast<TileIdxT*>(bin.lists)[i] = TileIdxT(entry);
    }
}

struct MacroQueueV5 {
    MacroTriDescV5* queue;
    unsigned* count;
    unsigned capacity, threshold;
};

template<class TileIdxT, bool UseMacro>
V5_INLINE void bin_piece_v5(const BinV5& bin, int cam, int entry, const TriV5& t,
                            int fill, const MacroQueueV5& q) {
    BoundsV5 b = bounds_v5(t,bin);
    if (b.x0 > b.x1 || b.y0 > b.y1) return;
    int x0 = b.x0>>4, y0 = b.y0>>4, x1 = b.x1>>4, y1 = b.y1>>4;
    if (UseMacro && (x1-x0+1)*(y1-y0+1) > q.threshold) {
        unsigned i = atomicAdd(q.count, 1u);
        if (i < q.capacity) {
            q.queue[i] = {cam,entry,x0,y0,x1,y1};
            return;
        }
    }
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x)
            admit_v5<TileIdxT>(bin,cam,entry,t,b,x,y,fill);
}

struct SnappedTriV5 { int2 a,b,c; };

__device__ __noinline__ SnappedTriV5 bin_clipped_v5(const SpatialRTProjVert* pv, const int* tris,
                                                    int entry, const RasterArgsV5& opt) {
    TriV5 t;
    if (!setup_tri_v5(t,pv,tris,entry,opt)) return {};
    return {t.a.q,t.b.q,t.c.q};
}

template<class TileIdxT, bool UseMacro>
__global__ __launch_bounds__(256,5) void k_bin_triangles_v5(
    BinV5 bin, int total, const __grid_constant__ RasterArgsV5 opt, MacroQueueV5 q) {
    unsigned idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int cam = idx/unsigned(bin.T), tid = int(idx)-cam*bin.T;
    const auto* pv = bin.pv + size_t(cam)*bin.V;
    const int* f = bin.tris + tid*3;
    TriV5 t;
    t.a = vertex_v5(pv,f[0],nullptr,nullptr);
    t.b = vertex_v5(pv,f[1],nullptr,nullptr);
    t.c = vertex_v5(pv,f[2],nullptr,nullptr);
    bool inside = t.a.z >= NEAR_CLIP_CM && t.b.z >= NEAR_CLIP_CM && t.c.z >= NEAR_CLIP_CM;
    if (inside) {
        if (!(isfinite(t.a.z) && isfinite(t.b.z) && isfinite(t.c.z) &&
              snap_v5(t.a) && snap_v5(t.b) && snap_v5(t.c))) {
            atomicExch(opt.guard_error,1u);
            return;
        }
        int2 a=t.a.q, b=t.b.q, c=t.c.q;
        int abx=b.x-a.x, aby=b.y-a.y, acx=c.x-a.x, acy=c.y-a.y;
        // Two products of signed 15-bit magnitudes fit in a signed int.
        int64_t area = (abs(abx)|abs(aby)|abs(acx)|abs(acy)) < 32768
            ? int64_t(abx*acy-aby*acx) : edge_v5(a,b,c);
        int cull = opt.cull ? opt.cull[tid] : opt.cull_default;
        if (!area || (area < 0 ? cull == 1 : cull == 2)) return;
        if (area < 0) { t.b.q=c; t.c.q=b; }
    } else if (t.a.z < NEAR_CLIP_CM && t.b.z < NEAR_CLIP_CM && t.c.z < NEAR_CLIP_CM &&
               isfinite(t.a.z) && isfinite(t.b.z) && isfinite(t.c.z)) return;
    #pragma unroll 1
    for (int piece=0; piece < (inside ? 1 : 2); ++piece) {
        int entry=tid*2+piece;
        if (!inside) {
            SnappedTriV5 tri = bin_clipped_v5(pv,bin.tris,entry,opt);
            if (tri.a.x == tri.b.x && tri.a.y == tri.b.y) continue;
            t.a.q=tri.a; t.b.q=tri.b; t.c.q=tri.c;
        }
        bin_piece_v5<TileIdxT,UseMacro>(bin,cam,entry,t,opt.fill,q);
    }
}

template<class TileIdxT>
__global__ void k_bin_macro_triangles_v5(BinV5 bin, RasterArgsV5 opt, MacroQueueV5 q) {
    unsigned jobs = min(*q.count, q.capacity);
    if (!jobs) return;
    unsigned stripes = max(1u,gridDim.x/jobs);
    for (unsigned task = blockIdx.x; task < jobs*stripes; task += gridDim.x) {
        unsigned j = task/stripes, stripe = task-j*stripes;
        MacroTriDescV5 m = q.queue[j];
        TriV5 t;
        if (!setup_tri_v5(t,bin.pv+size_t(m.cam)*bin.V,bin.tris,m.entry,opt)) continue;
        BoundsV5 b = bounds_v5(t,bin);
        unsigned w = m.tx1-m.tx0+1, n = w*(m.ty1-m.ty0+1);
        for (unsigned i = stripe*blockDim.x+threadIdx.x; i < n; i += stripes*blockDim.x)
            admit_v5<TileIdxT>(bin,m.cam,m.entry,t,b,m.tx0+i%w,m.ty0+i/w,opt.fill);
    }
}

// Each producer lane writes a column. All pixel lanes subsequently broadcast it.
struct SharedV5 {
    int edge[9][32];
    float plane[3][32];
    unsigned entry[32];
    unsigned rows[8];
};

struct EdgeV5 { int64_t q; int x,y; };

V5_INLINE EdgeV5 local_edge_v5(int2 a, int2 b, int2 p, int fill) {
    int dx = b.x-a.x, dy = b.y-a.y;
    int64_t q = (edge_v5(a,b,p)-bias_v5(dx,dy,fill)) >> 8;
    // Constant-positive edges need no wide record, even on very large quads.
    if (q + 15LL*(int64_t(min(0,-dy))+min(0,dx)) >= 0) return {0,0,0};
    return {q,-dy,dx};
}

V5_INLINE bool wide_v5(EdgeV5 e) {
    return (e.q < 0 ? -e.q : e.q) + 15LL*(int64_t(abs(e.x))+abs(e.y)) > INT_MAX;
}

V5_INLINE bool inside64_v5(EdgeV5 e, int x, int y) {
    return e.q + int64_t(e.x)*x + int64_t(e.y)*y >= 0;
}

// No intermediate narrowing in the rare wide case. One word covers two rows.
__device__ __noinline__ void mask_v5(int (*edges)[32], int lane, EdgeV5 a, EdgeV5 b, EdgeV5 c) {
    for (int row = 0; row < 16; row += 2) {
        unsigned bits = 0;
        #pragma unroll 1
        for (int i = 0; i < 32; ++i) {
            int x = i & 15, y = row + (i >> 4);
            if (inside64_v5(a,x,y) && inside64_v5(b,x,y) && inside64_v5(c,x,y)) bits |= 1u << i;
        }
        edges[row/2][lane] = int(bits);
    }
}

V5_INLINE float3 bary_v5(const TriV5& t, int2 p) {
    float inv = __fdiv_rn(1.f,float(t.area));
    return make_float3(float(edge_v5(t.b.q,t.c.q,p))*inv,
                       float(edge_v5(t.c.q,t.a.q,p))*inv,
                       float(edge_v5(t.a.q,t.b.q,p))*inv);
}

V5_INLINE float3 weight_v5(float3 w, const TriV5& t) {
    return make_float3(w.x*t.a.iz, w.y*t.b.iz, w.z*t.c.iz);
}

V5_INLINE float3 blend_v5(float3 w, float3 a, float3 b, float3 c) {
    return f3_add(f3_mul(a,w.x), f3_add(f3_mul(b,w.y), f3_mul(c,w.z)));
}

// Unbiased barycentric plane for the vertex opposite the edge a->b.
V5_INLINE float3 basis_v5(int2 a, int2 b, int2 p, float inv) {
    return make_float3(float(edge_v5(a,b,p))*inv, float(a.y-b.y)*(256.f*inv), float(b.x-a.x)*(256.f*inv));
}

V5_INLINE void store_plane_v5(float (*s)[32], int i, float3 p) {
    s[0][i] = p.x; s[1][i] = p.y; s[2][i] = p.z;
}

V5_INLINE float eval_plane_v5(const float (*s)[32], int i, float x, float y) {
    return fmaf(s[2][i],y,fmaf(s[1][i],x,s[0][i]));
}

// Store depth only. RGB, UV and material attributes are read for the winner.
V5_INLINE unsigned store_record_v5(SharedV5& s, int i, int entry, const TriV5& t, int2 p, int fill) {
    int2 a = t.a.q, b = t.b.q, c = t.c.q;
    EdgeV5 ab = local_edge_v5(a,b,p,fill);
    EdgeV5 bc = local_edge_v5(b,c,p,fill);
    EdgeV5 ca = local_edge_v5(c,a,p,fill);
    // Use an all-ones mask to skip edge arithmetic on fully covered tiles.
    bool full = !(ab.x | ab.y | bc.x | bc.y | ca.x | ca.y);
    if (full) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) s.edge[j][i] = -1;
        s.entry[i] = unsigned(entry) | 0x80000000u;
    } else if (wide_v5(ab) || wide_v5(bc) || wide_v5(ca)) {
        mask_v5(s.edge,i,ab,bc,ca);
        s.entry[i] = unsigned(entry) | 0x80000000u;
    } else {
        s.edge[0][i] = int(ab.q); s.edge[1][i] = ab.x; s.edge[2][i] = ab.y;
        s.edge[3][i] = int(bc.q); s.edge[4][i] = bc.x; s.edge[5][i] = bc.y;
        s.edge[6][i] = int(ca.q); s.edge[7][i] = ca.x; s.edge[8][i] = ca.y;
        s.entry[i] = entry;
    }

    // Difference form keeps constant depth exactly constant (including across fans).
    float inv = __fdiv_rn(1.f,float(t.area));
    float3 wb = basis_v5(c,a,p,inv), wc = basis_v5(a,b,p,inv);
    float3 iz = f3_add(f3_mul(wb,t.b.iz-t.a.iz),f3_mul(wc,t.c.iz-t.a.iz));
    iz.x += t.a.iz;
    store_plane_v5(s.plane,i,iz);
    // Bits 0..7 select two-row warps intersecting the snapped AABB.
    // Bits 8 and 9 indicate constant depth and constant depth with full coverage.
    int lo = max(0,(min(a.y,min(b.y,c.y))-p.y+255)>>9);
    int hi = min(7,(max(a.y,max(b.y,c.y))-p.y)>>9);
    if (hi < lo) return 0;
    unsigned rows = (256u-(1u<<lo)) & ((2u<<hi)-1);
    if (t.a.iz == t.b.iz && t.a.iz == t.c.iz)
        rows |= full ? 0x300u : 0x100u;
    return rows;
}

__device__ __noinline__ unsigned fallback_record_v5(
    SharedV5& s, int i, int entry, const SpatialRTProjVert* pv, const int* tris,
    int2 p, const RasterArgsV5& opt) {
    TriV5 t;
    if (!setup_tri_v5(t,pv,tris,entry,opt)) return 0;
    return store_record_v5(s,i,entry,t,p,opt.fill);
}

V5_INLINE unsigned load_record_v5(SharedV5& s, int i, int entry, const SpatialRTProjVert* pv,
                                 const int* tris, int2 p, const RasterArgsV5& opt) {
    TriV5 t;
    const int* f = tris + (entry>>1)*3;
    t.a = vertex_v5(pv,f[0],nullptr,nullptr);
    t.b = vertex_v5(pv,f[1],nullptr,nullptr);
    t.c = vertex_v5(pv,f[2],nullptr,nullptr);
    if (t.a.z < NEAR_CLIP_CM || t.b.z < NEAR_CLIP_CM || t.c.z < NEAR_CLIP_CM)
        return fallback_record_v5(s,i,entry,pv,tris,p,opt);
    // Binning already validated coordinates, winding and nonzero area.
    snap_v5(t.a); snap_v5(t.b); snap_v5(t.c);
    t.area = edge_v5(t.a.q,t.b.q,t.c.q);
    if (t.area < 0) {
        VertexV5 tmp=t.b; t.b=t.c; t.c=tmp;
        t.area = -t.area;
    }
    return store_record_v5(s,i,entry,t,p,opt.fill);
}

V5_INLINE int test_edge_v5(const int (*e)[32], int i, int x, int y) {
    return e[0][i] + e[1][i]*x + e[2][i]*y;
}

struct MaterialV5 {
    const float* col;
    const int* link;
    const float* mat;
    const float* light;
    float exposure;
    int L;
};

V5_INLINE float3 shade_lit_v5(float3 tint, float rough, float3 attr, float4 texel,
    const int* tris, int tid, int px, int py, const SpatialRTCam& cam, const MaterialV5& m, bool ggx) {
    if (m.mat) {
        int lid = m.link[tris[3*tid]];
        material_v5(tint,rough,m.mat + (size_t(cam.world_idx)*m.L+lid)*4);
    }
    float3 base = make_float3(texel.x*tint.x,texel.y*tint.y,texel.z*tint.z);
    float rx = (px+0.5f-cam.cx)/cam.focal, ry = (cam.cy-py-0.5f)/cam.focal;
    float3 view = make_float3(-cam.fwd[0]-rx*cam.right[0]-ry*cam.up[0],
                              -cam.fwd[1]-rx*cam.right[1]-ry*cam.up[1],
                              -cam.fwd[2]-rx*cam.right[2]-ry*cam.up[2]);
    const float* wl = m.light ? m.light + size_t(cam.world_idx)*4 : nullptr;
    return lighting_v5(base,rough,f3_norm(attr),f3_norm(view),m.exposure,wl,ggx);
}

// Carry a barycentric basis through the rare clip fan, rather than keeping
// all three vertices' color, roughness, tint and UV live during clipping.
__device__ __noinline__ float3 clipped_weights_v5(const SpatialRTProjVert* pv,
                                                  int3 ids, int piece, int2 p) {
    TriV5 t;
    t.a = vertex_v5(pv,ids.x,nullptr,nullptr);
    t.b = vertex_v5(pv,ids.y,nullptr,nullptr);
    t.c = vertex_v5(pv,ids.z,nullptr,nullptr);
    t.a.attr=make_float3(1,0,0);
    t.b.attr=make_float3(0,1,0);
    t.c.attr=make_float3(0,0,1);
    if (!clip_near_triangle_v5(t.a,t.b,t.c,piece)) return make_float3(0,0,0);
    snap_v5(t.a); snap_v5(t.b); snap_v5(t.c);
    t.area = edge_v5(t.a.q,t.b.q,t.c.q);
    float3 w = weight_v5(bary_v5(t,p),t);
    w = f3_mul(w,__fdiv_rn(1.f,w.x+w.y+w.z));
    return blend_v5(w,t.a.attr,t.b.attr,t.c.attr);
}

// Snapped 24.8 perspective barycentrics matching NVIDIA OpenGL 4.5 hardware TMU UV interpolation.
V5_INLINE float3 snapped_weights_v5(const SpatialRTProjVert* pv, int3 ids, int piece, int2 p) {
    TriV5 t;
    t.a = vertex_v5(pv,ids.x,nullptr,nullptr);
    t.b = vertex_v5(pv,ids.y,nullptr,nullptr);
    t.c = vertex_v5(pv,ids.z,nullptr,nullptr);
    if (t.a.z < NEAR_CLIP_CM || t.b.z < NEAR_CLIP_CM || t.c.z < NEAR_CLIP_CM)
        return clipped_weights_v5(pv,ids,piece,p);
    snap_v5(t.a); snap_v5(t.b); snap_v5(t.c);
    t.area = edge_v5(t.a.q,t.b.q,t.c.q);
    float3 w = weight_v5(bary_v5(t,p),t);
    return f3_mul(w,__fdiv_rn(1.f,w.x+w.y+w.z));
}

// Exact homogeneous ray-triangle barycentrics in screen-ray space for untextured vertex attributes:
// solves w_a*(x_a - px*z_a) + ... = 0, w_a*(y_a - py*z_a) + ... = 0, w_a+w_b+w_c = 1
// directly on the original unclipped vertices (exact ray-reference parity, zero snap drift).
V5_INLINE float3 ray_weights_v5(const SpatialRTProjVert* pv, int3 ids, float px, float py) {
    SpatialRTProjVert a = pv[ids.x], b = pv[ids.y], c = pv[ids.z];
    float ax = fmaf(-px, a.z_cm, a.sx), ay = fmaf(-py, a.z_cm, a.sy);
    float bx = fmaf(-px, b.z_cm, b.sx), by = fmaf(-py, b.z_cm, b.sy);
    float cx = fmaf(-px, c.z_cm, c.sx), cy = fmaf(-py, c.z_cm, c.sy);
    float3 w = make_float3(
        fmaf(bx, cy, -by * cx),
        fmaf(cx, ay, -cy * ax),
        fmaf(ax, by, -ay * bx)
    );
    float sum = w.x + w.y + w.z;
    return fabsf(sum) > 0.f ? f3_mul(w, __fdiv_rn(1.f, sum)) : make_float3(1.f, 0.f, 0.f);
}

__device__ __noinline__ float4 textured_winner_v5(
    const SpatialRTProjVert* pv, const int* tris, int3 ids, int tid, float3 w, int px, int py,
    const SpatialRTCam& cam, const MaterialV5& m, const RasterArgsV5& opt) {
    const float* uv = opt.uv;
    VertexV5 a = vertex_v5(pv,ids.x,uv,m.col);
    VertexV5 b = vertex_v5(pv,ids.y,uv,m.col);
    VertexV5 c = vertex_v5(pv,ids.z,uv,m.col);
    float3 color = blend_v5(w,a.attr,b.attr,c.attr);
    int layer = opt.layer[tid];
    if (layer >= 0 && a.rough >= -1.5f) {
        float u = f3_dot(w,make_float3(a.uv.x,b.uv.x,c.uv.x));
        float v = f3_dot(w,make_float3(a.uv.y,b.uv.y,c.uv.y));
        float4 tap = tex2DLayered<float4>(a.rough < 0 ? opt.raw_tex : opt.srgb_tex,u,v,layer);
        if (a.rough < 0) {
            color = make_float3(color.x*tap.x,color.y*tap.y,color.z*tap.z);
        } else {
            float rough = f3_dot(w,make_float3(a.rough,b.rough,c.rough));
            float3 tint = blend_v5(w,a.tint,b.tint,c.tint);
            color = shade_lit_v5(tint,rough,color,tap,tris,tid,px,py,cam,m,opt.shade);
        }
    }
    return make_float4(color.x,color.y,color.z,a.rough);
}

template<bool Mesh>
V5_INLINE float4 resolve_v5(const SpatialRTProjVert* pv, const int* tris, int entry, int px, int py,
                           const SpatialRTCam& cam, const MaterialV5& m, const RasterArgsV5& opt) {
    int tid = entry >> 1;
    const int* f = tris + tid*3;
    int3 ids = make_int3(f[0],f[1],f[2]);
    if constexpr (Mesh) {
        float3 w = snapped_weights_v5(pv,ids,entry&1,make_int2(px*256+128,py*256+128));
        return textured_winner_v5(pv,tris,ids,tid,w,px,py,cam,m,opt);
    }
    float3 w = ray_weights_v5(pv,ids,float(px)+0.5f,float(py)+0.5f);
    VertexV5 a = vertex_v5(pv,ids.x,nullptr,nullptr);
    VertexV5 b = vertex_v5(pv,ids.y,nullptr,nullptr);
    VertexV5 c = vertex_v5(pv,ids.z,nullptr,nullptr);
    float3 color = blend_v5(w,a.attr,b.attr,c.attr);
    return make_float4(color.x,color.y,color.z,a.rough);
}

template<bool Mesh, class TileIdxT>
V5_INLINE bool raster_tile_v5(SharedV5& s, const SpatialRTProjVert* pv, const int* tris,
                              const TileIdxT* lists, bool u16, size_t flat, int count, int cap, int T,
                              int px, int py, bool valid, const SpatialRTCam& cam, const MaterialV5& material,
                              const RasterArgsV5& opt, float& z, float& r, float& g, float& b, float& mat) {
    int x = threadIdx.x, y = threadIdx.y, lane = y*16+x;
    int2 p = make_int2((px-x)*256+128,(py-y)*256+128);
    bool overflow = count > cap;
    int n = overflow ? T*2 : count;
    float best = z > 0.f && isfinite(z) ? __fdiv_rn(1.f,z) : 0.f;
    int winner = -1;
    for (int base = 0; base < n; base += 32) {
        int chunk = min(32,n-base);
        if (lane < 32) {
            unsigned rows = 0;
            if (lane < chunk) {
                if (overflow) rows = fallback_record_v5(s,lane,base+lane,pv,tris,p,opt);
                else {
                    size_t off = flat*cap+base+lane;
                    int entry;
                    if constexpr (std::is_void<TileIdxT>::value)
                        entry = u16 ? static_cast<const uint16_t*>(lists)[off] : static_cast<const int*>(lists)[off];
                    else entry = lists[off];
                    rows = load_record_v5(s,lane,entry,pv,tris,p,opt);
                }
            }
            // A flat full-tile primitive hides every strictly farther flat
            // primitive in this chunk. Keep depth ties for entry-ID resolution.
            if (__any_sync(0xffffffffu,rows & 0x200u)) {
                float iz = rows ? s.plane[0][lane] : 0.f;
                unsigned front = __reduce_max_sync(0xffffffffu, (rows & 0x200u) ? __float_as_uint(iz) : 0u);
                if ((rows & 0x100u) && iz < __uint_as_float(front)) rows = 0;
            }
            #pragma unroll
            for (int j=0; j<8; ++j) {
                unsigned mask = __ballot_sync(0xffffffffu,rows & (1u<<j));
                if (lane == j) s.rows[j] = mask;
            }
        }
        __syncthreads();
        if (valid) {
            for (unsigned mask = s.rows[y/2]; mask; mask &= mask-1) {
                int i = __ffs(mask)-1;
                unsigned tag = s.entry[i];
                int entry = int(tag & 0x7fffffffu);
                if (tag >> 31) {
                    if (!((unsigned(s.edge[y/2][i]) >> (lane & 31)) & 1u)) continue;
                } else if ((test_edge_v5(s.edge,i,x,y) | test_edge_v5(s.edge+3,i,x,y) |
                            test_edge_v5(s.edge+6,i,x,y)) < 0) continue;
                float iz = eval_plane_v5(s.plane,i,x,y);
                if (isfinite(iz) && iz > 0 && (iz > best || (iz == best && entry < winner))) {
                    best = iz;
                    winner = entry;
                }
            }
        }
        __syncthreads();
    }
    if (winner < 0) return false;
    z = __fdiv_rn(1.f,best);
    float4 color = resolve_v5<Mesh>(pv,tris,winner,px,py,cam,material,opt);
    mat = color.w;
    r = color.x; g = color.y; b = color.z;
    return true;
}

__device__ __noinline__ float3 tabletop_v5(float3 hit_w, int world_i, int L,
                                         const float* poses, const float* world_table_dr) {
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
    float3 oak_c = (world_table_dr != nullptr)
        ? eval_dr_tabletop_srgb(hit_w.x, hit_w.y, ao * vign, world_table_dr + size_t(world_i) * 8)
        : eval_natural_oak_wood_srgb(hit_w.x, hit_w.y, ao * vign);
    return oak_c;
}

struct ProbeHitV5 {
    float3 rgb;
    float t, err, weight;
    int id;
};

template<bool Layered>
V5_INLINE float radial_v5(const __half* half_rad, const float* rad, size_t i) {
    if constexpr (Layered) return __half2float(__ldg(half_rad+i))*100.f;
    else return __ldg(rad+i);
}

// Same face tie order and clamp as dir_to_cubemap_uv. Share the reciprocal
// and avoid divergent paths for rays crossing a face boundary.
V5_INLINE void probe_uv_v5(float3 d, int S, int& face, float& fx, float& fy) {
    float ax=fabsf(d.x), ay=fabsf(d.y), az=fabsf(d.z);
    float major=fmaxf(ax,fmaxf(ay,az));
    bool x=ax==major, y=ay==major;
    float inv=1.f/fmaxf(major,1e-6f);
    face=x ? int(d.x<0) : y ? 2+int(d.y<0) : 4+int(d.z<0);
    float rx=x ? (d.x<0 ? -d.y : d.y) : y ? (d.y<0 ? d.x : -d.x) : d.y;
    float ry=(x || y) ? d.z : d.z<0 ? d.x : -d.x;
    float hs=0.5f*S, hi=fmaxf(0.f,float(S-1)-1e-4f);
    fx=fminf(fmaxf(hs*(1.f+rx*inv)-0.5f,0.f),hi);
    fy=fminf(fmaxf(hs*(1.f-ry*inv)-0.5f,0.f),hi);
}

V5_INLINE size_t seed_offset_v5(float3 d, int S) {
    int face; float fx,fy;
    probe_uv_v5(d,S,face,fx,fy);
    return (size_t(face)*S+int(fy+0.5f))*S+int(fx+0.5f);
}

struct DepthTapsV5 {
    float a,b,c,e;
    V5_INLINE bool edge() const {
        return fmaxf(fmaxf(a,b),fmaxf(c,e))-fminf(fminf(a,b),fminf(c,e)) > 85.f;
    }
    V5_INLINE float sample(float wx, float wy, bool jump) const {
        float nn = wy < .5f ? (wx < .5f ? a : b) : (wx < .5f ? c : e);
        return jump ? nn : (1-wx)*(1-wy)*a+wx*(1-wy)*b+(1-wx)*wy*c+wx*wy*e;
    }
};

template<bool Layered>
V5_INLINE DepthTapsV5 taps_v5(const __half* h, const float* f, size_t i, int dx, int dy) {
    return {radial_v5<Layered>(h,f,i),radial_v5<Layered>(h,f,i+dx),
            radial_v5<Layered>(h,f,i+dy),radial_v5<Layered>(h,f,i+dy+dx)};
}

template<bool Layered>
V5_INLINE ProbeHitV5 trace_probe_v5(const __half* half_rad, const float* rad, const uint8_t* rgb,
                                   cudaTextureObject_t tex, int id, int S, float3 delta, float3 d,
                                   float seed, float weight) {
    float t = fmaxf(1.5f,seed);
    float dot = f3_dot(delta,d);
    DepthTapsV5 taps;
    size_t last;
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
        float3 v = f3_add(delta,f3_mul(d,t));
        float r;
        if (it < 2) {
            r = radial_v5<Layered>(half_rad,rad,seed_offset_v5(v,S));
        } else {
            int face; float fx,fy;
            probe_uv_v5(v,S,face,fx,fy);
            int x=int(fx), y=int(fy);
            last=(size_t(face)*S+y)*S+x;
            taps=taps_v5<Layered>(half_rad,rad,last,x+1<S,y+1<S ? S : 0);
            r=taps.sample(fx-x,fy-y,taps.edge());
        }
        t = fmaxf(1.5f,fmaf(r*(dot+t),rsqrtf(fmaxf(f3_dot(v,v),1e-12f)),-dot));
    }

    // Reuse the last four taps for both the final residual and RGB gating.
    // An unconverged ray entering a different cell needs that cell's depth.
    float3 v = f3_add(delta,f3_mul(d,t));
    float radius = sqrtf(fmaxf(f3_dot(v,v),1.f));
    int face; float fx,fy;
    probe_uv_v5(v,S,face,fx,fy);
    int x = int(fx), y = int(fy);
    size_t i = (size_t(face)*S+y)*S+x;
    int dx = x+1 < S, dy = y+1 < S ? S : 0;
    if (i != last) taps=taps_v5<Layered>(half_rad,rad,i,dx,dy);
    bool jump = taps.edge();
    float r = taps.sample(fx-x,fy-y,jump);
    if (jump) {
        fx = floorf(fx+0.5f);
        fy = floorf(fy+0.5f);
    }
    float wx = fx-x, wy = fy-y;
    float3 color;
    if (Layered || tex) {
        float4 tap = Layered ? tex2DLayered<float4>(tex,fx+0.5f,fy+0.5f,id*6+face)
                             : tex2D<float4>(tex,face*S+fx+0.5f,id*S+fy+0.5f);
        color = make_float3(tap.x,tap.y,tap.z);
    } else {
        const uint8_t* p = rgb + i*3;
        float channels[3];
        #pragma unroll
        for (int k = 0; k < 3; ++k)
            channels[k] = ((1-wy)*((1-wx)*p[k]+wx*p[dx*3+k]) +
                           wy*((1-wx)*p[dy*3+k]+wx*p[(dx+dy)*3+k]))*(1.f/255.f);
        color = make_float3(channels[0],channels[1],channels[2]);
    }
    float err = fabsf(radius-r)/fmaxf(fminf(radius,r),40.f);
    if (!(t > 0 && isfinite(t) && isfinite(err) && r > 0)) err = CUDART_INF_F;
    return {color,t,err,weight/(1.f+42.f*err*err),id};
}

V5_INLINE bool better_probe_v5(ProbeHitV5 a, ProbeHitV5 b) {
    return a.err < b.err || (a.err == b.err && (a.t < b.t || (a.t == b.t && a.id < b.id)));
}

V5_INLINE float nearest_v5(ProbeHitV5 h) {
    return h.err < 0.015f ? h.t : CUDART_INF_F;
}

V5_INLINE void accumulate_v5(ProbeHitV5 h, float limit, ProbeHitV5& best, float3& sum, float& w) {
    if (h.err < 0.015f && h.t <= limit) {
        if (better_probe_v5(h,best)) best = h;
        sum = f3_add(sum,f3_mul(h.rgb,h.weight));
        w += h.weight;
    }
}

V5_INLINE ProbeHitV5 select_probe_v5(ProbeHitV5 a, ProbeHitV5 b, ProbeHitV5 c, bool cluster) {
    float t0 = fminf(nearest_v5(a),fminf(nearest_v5(b),nearest_v5(c)));
    if (!isfinite(t0)) {
        if (better_probe_v5(b,a)) a = b;
        if (better_probe_v5(c,a)) a = c;
        if (!isfinite(a.err)) { a.t = CUDART_INF_F; a.rgb = make_float3(0,0,0); }
        return a;
    }
    float limit = cluster ? t0 + fmaxf(8.f,0.015f*t0) : t0;
    ProbeHitV5 best{};
    best.err = CUDART_INF_F;
    float3 sum = make_float3(0,0,0);
    float w = 0;
    accumulate_v5(a,limit,best,sum,w);
    accumulate_v5(b,limit,best,sum,w);
    accumulate_v5(c,limit,best,sum,w);
    if (cluster && w > 0) best.rgb = f3_mul(sum,1.f/w);
    return best;
}


template<bool HAS_DYNAMIC, bool USE_TEX, bool Mesh, bool has_tabletop>
__global__ __launch_bounds__(256, 3) void k_raster_lightfield_tiles_v5(
    const float* __restrict__ probes_pos_cm,
    const uint8_t* __restrict__ probes_rgb,
    const float* __restrict__ probes_rad_cm,
    const __half* __restrict__ probes_rad_f16,
    cudaTextureObject_t probe_rgb_tex_layered,
    cudaTextureObject_t legacy_rgb_texture,
    const SpatialRTCam* __restrict__ cams,
    const float* __restrict__ poses,
    const int* __restrict__ tris,
    const SpatialRTProjVert* __restrict__ pv_all,
    const int* __restrict__ tile_counts,
    const void* __restrict__ tile_lists,
    const float* __restrict__ world_table_dr,
    uint8_t* __restrict__ out_rgb_u8,
    __half* __restrict__ out_rgbd_f16,
    int P,
    int S,
    int N_cams,
    int V,
    int L,
    int W,
    int H,
    int tiles_x,
    int tiles_y,
    int max_tile_tris,
    float max_depth_m,
    int shadow_mode,
    int mode,
    int tiles_per_group,
    int num_groups, int T, bool u16,
    const __grid_constant__ MaterialV5 material, const __grid_constant__ RasterArgsV5 opt
) {
    __shared__ SharedV5 s_tris;
    __shared__ SpatialRTCam s_cam;
    __shared__ float s_inv_focal;
    __shared__ int s_pidx[3];
    __shared__ float s_pw[3];
    __shared__ float3 s_ppos[3];
    __shared__ const __half* s_prad_f16[USE_TEX ? 3 : 1];
    __shared__ const float* s_prad[USE_TEX ? 1 : 3];
    __shared__ const uint8_t* s_prgb[USE_TEX ? 1 : 3];
    __shared__ int s_kcount;
    __shared__ bool s_p0_los;

    int flat_blk = int(blockIdx.x);
    int cam_i = flat_blk / num_groups;
    int grp_i = flat_blk - cam_i * num_groups;
    if (cam_i >= N_cams) return;

    int lin_tid = threadIdx.y * SPATIALRT_TILE_SZ + threadIdx.x;

    if (lin_tid < 32) {
        const SpatialRTCam& cam = cams[cam_i];
        int k_use = min(P,3);
        if (lin_tid == 0) {
            s_cam = cam;
            s_inv_focal = 1.f / cam.focal;
            s_kcount = k_use;
        }
        // Each lane keeps its own ordered top three. Merge heads in score,
        // then probe-index order, preserving the serial LOS selection on ties.
        float3 eye = make_float3(cam.eye[0],cam.eye[1],cam.eye[2]);
        float scores[3] = {CUDART_INF_F,CUDART_INF_F,CUDART_INF_F};
        int ids[3] = {INT_MAX,INT_MAX,INT_MAX};
        for (int pi=lin_tid; pi<P; pi+=32) {
            const float* p = probes_pos_cm + 3*pi;
            float3 delta = f3_sub(eye,make_float3(p[0],p[1],p[2]));
            float d2 = f3_dot(delta,delta);
            if (d2 >= scores[2]) continue;
            float score = d2;
            if (P > 1 && d2 > 64.f) {
                float wall = USE_TEX ? sample_probe_depth_nn_f16(probes_rad_f16,pi,S,delta)
                                     : sample_probe_depth_nn(probes_rad_cm,pi,S,delta);
                if (sqrtf(d2) > wall + 12.f) score += 1.e9f;
            }
            int id = pi;
            #pragma unroll
            for (int j=0; j<3; ++j) {
                if (score < scores[j] || (score == scores[j] && id < ids[j])) {
                    int prev = ids[j]; ids[j] = id; id = prev;
                    float cost = scores[j]; scores[j] = score; score = cost;
                }
            }
        }
        float wsum = 0.f;
        for (int k=0; k<k_use; ++k) {
            unsigned cost = __reduce_min_sync(0xffffffffu,__float_as_uint(scores[0]));
            int pid = __reduce_min_sync(0xffffffffu,__float_as_uint(scores[0]) == cost ? ids[0] : INT_MAX);
            if (ids[0] == pid) {
                scores[0]=scores[1]; scores[1]=scores[2];
                ids[0]=ids[1]; ids[1]=ids[2];
            }
            if (lin_tid == 0) {
                if (pid == INT_MAX) pid = 0;
                const float* p = probes_pos_cm + 3*pid;
                float3 pos = make_float3(p[0],p[1],p[2]);
                float3 delta = f3_sub(eye,pos);
                float d2 = f3_dot(delta,delta);
                bool los = __uint_as_float(cost) < 1.e9f;
                if (!k) s_p0_los = los;
                s_pidx[k] = pid;
                s_ppos[k] = pos;
                if constexpr (USE_TEX) {
                    s_prad_f16[k] = probes_rad_f16 + size_t(pid)*6*S*S;
                } else {
                    s_prad[k] = probes_rad_cm + size_t(pid)*6*S*S;
                    s_prgb[k] = probes_rgb + size_t(pid)*6*S*S*3;
                }
                float w = 1.f/(6.f+.035f*d2);
                if (!los && k) w *= 1.e-4f;
                if (k==2) w *= .25f;
                s_pw[k] = w;
                wsum += w;
            }
        }
        if (!lin_tid) {
            float inv_w = 1.f/fmaxf(wsum,1.e-8f);
            for (int k=0; k<k_use; ++k) s_pw[k] *= inv_w;
        }
    }
    __syncthreads();

    int num_tiles = tiles_x * tiles_y;
    int group_end = min(unsigned(grp_i + 1) * tiles_per_group, unsigned(num_tiles));
    const SpatialRTProjVert* pv = HAS_DYNAMIC ? (pv_all + size_t(cam_i) * V) : nullptr;

    for (int tile_idx = grp_i * tiles_per_group; tile_idx < group_end; ++tile_idx) {
        int tx = tile_idx % tiles_x;
        int ty = tile_idx / tiles_x;
        int px = tx * SPATIALRT_TILE_SZ + threadIdx.x;
        int py = ty * SPATIALRT_TILE_SZ + threadIdx.y;
        bool valid_px = (px < W && py < H);

        float best_r = 0.0f, best_g = 0.0f, best_b = 0.0f;
        float best_z = 1e9f;
        float best_mat = 0.0f;

        unsigned active = __ballot_sync(0xffffffffu,valid_px);
        if (valid_px) {
            float rx = (float(px) + 0.5f - s_cam.cx) * s_inv_focal;
            float ry = (s_cam.cy - (float(py) + 0.5f)) * s_inv_focal;
            float3 eye = make_float3(s_cam.eye[0], s_cam.eye[1], s_cam.eye[2]);
            float3 fwd = make_float3(s_cam.fwd[0], s_cam.fwd[1], s_cam.fwd[2]);
            float3 raw_ray = make_float3(
                fwd.x + rx * s_cam.right[0] + ry * s_cam.up[0],
                fwd.y + rx * s_cam.right[1] + ry * s_cam.up[1],
                fwd.z + rx * s_cam.right[2] + ry * s_cam.up[2]
            );
            float inv_rlen = rsqrtf(fmaxf(f3_dot(raw_ray, raw_ray), 1e-12f));
            float3 d = f3_mul(raw_ray, inv_rlen);
            float cos_fwd = f3_dot(d, fwd);

            size_t seed_i = seed_offset_v5(d,S);
            float d_init0 = radial_v5<USE_TEX>(USE_TEX ? s_prad_f16[0] : nullptr,
                                              USE_TEX ? nullptr : s_prad[0],seed_i);
            float d_init1 = s_kcount > 1
                ? radial_v5<USE_TEX>(USE_TEX ? s_prad_f16[1] : nullptr,USE_TEX ? nullptr : s_prad[1],seed_i)
                : d_init0;
            float t_min_seed = fminf(d_init0, d_init1);
            ProbeHitV5 a{}, b{}, c{};
            a.err = b.err = c.err = CUDART_INF_F;
            #pragma unroll 1
            for (int k = 0; k < s_kcount; ++k) {
                int pid = s_pidx[k];
                float seed = k == 0 ? t_min_seed : k == 1 ? d_init1 :
                    radial_v5<USE_TEX>(USE_TEX ? s_prad_f16[k] : nullptr,USE_TEX ? nullptr : s_prad[k],seed_i);
                // Nearest always traces every probe. Only skip a weak secondary
                // in cluster mode if every active lane passes both guards.
                if (opt.probe && k && s_p0_los && s_pw[k] < (k == 1 ? .005f : .08f)) {
                    ProbeHitV5 best = better_probe_v5(b,a) ? b : a;
                    float sep_cm = fmaxf(8.f,.015f*best.t);
                    if (__all_sync(active,best.err < .006f && seed >= best.t-sep_cm)) continue;
                }
                ProbeHitV5 h = trace_probe_v5<USE_TEX>(
                    USE_TEX ? s_prad_f16[k] : nullptr, USE_TEX ? nullptr : s_prad[k],
                    USE_TEX ? nullptr : s_prgb[k], USE_TEX ? probe_rgb_tex_layered : legacy_rgb_texture,
                    pid,S,f3_sub(eye,s_ppos[k]),d,seed,s_pw[k]);
                if (!k) a = h;
                else if (k == 1) b = h;
                else c = h;
            }
            ProbeHitV5 hit = select_probe_v5(a,b,c,opt.probe);
            float best_t_ray = hit.t;
            best_z = best_t_ray * cos_fwd;
            best_r = hit.rgb.x;
            best_g = hit.rgb.y;
            best_b = hit.rgb.z;

            if (shadow_mode == 1 && best_z < 2200.0f && L >= 2) {
                float3 w_pt = f3_add(eye, f3_mul(d, best_t_ray));
                const float* env_tf = poses + size_t(s_cam.world_idx) * L * 7;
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

        if (HAS_DYNAMIC) {
            size_t flat_tile = size_t(cam_i) * num_tiles + tile_idx;
            int count = tile_counts[flat_tile];
            if (count)
                raster_tile_v5<Mesh>(s_tris,pv,tris,tile_lists,u16,flat_tile,count,max_tile_tris,T,
                               px,py,valid_px,s_cam,material,opt,best_z,best_r,best_g,best_b,best_mat);

            if (has_tabletop && valid_px && best_mat < -1.5f && best_z < 1e7f) {
                float rx_o = (float(px) + 0.5f - s_cam.cx) * s_inv_focal;
                float ry_o = (s_cam.cy - (float(py) + 0.5f)) * s_inv_focal;
                float3 hit_w = make_float3(
                    s_cam.eye[0] + best_z * (s_cam.fwd[0] + rx_o * s_cam.right[0] + ry_o * s_cam.up[0]),
                    s_cam.eye[1] + best_z * (s_cam.fwd[1] + rx_o * s_cam.right[1] + ry_o * s_cam.up[1]),
                    s_cam.eye[2] + best_z * (s_cam.fwd[2] + rx_o * s_cam.right[2] + ry_o * s_cam.up[2])
                );
                float3 oak_c = tabletop_v5(hit_w,s_cam.world_idx,L,poses,world_table_dr);
                best_r = oak_c.x;
                best_g = oak_c.y;
                best_b = oak_c.z;
            }
        }

        if (valid_px) {
            size_t out_px = (size_t(cam_i) * H + py) * W + px;
            if (mode == 0) {
                out_rgb_u8[out_px * 3 + 0] = uint8_t(fminf(fmaxf(best_r * 255.0f + 0.5f, 0.0f), 255.0f));
                out_rgb_u8[out_px * 3 + 1] = uint8_t(fminf(fmaxf(best_g * 255.0f + 0.5f, 0.0f), 255.0f));
                out_rgb_u8[out_px * 3 + 2] = uint8_t(fminf(fmaxf(best_b * 255.0f + 0.5f, 0.0f), 255.0f));
            } else {
                float d_m = (best_z < 1e8f) ? (best_z * 0.01f) : 0.0f;
                if (max_depth_m > 0.0f) {
                    d_m = fminf(fmaxf(d_m, 0.0f), max_depth_m);
                }
                __half2 h01 = __halves2half2(__float2half(best_r), __float2half(best_g));
                __half2 h23 = __halves2half2(__float2half(best_b), __float2half(d_m));
                uint2 packed;
                packed.x = *reinterpret_cast<const unsigned int*>(&h01);
                packed.y = *reinterpret_cast<const unsigned int*>(&h23);
                __stcs(reinterpret_cast<uint2*>(out_rgbd_f16) + out_px, packed);
            }
        }
    }
}


__device__ __noinline__ float shadow_v5(const SpatialRTCam& cam, float best_z, int px, int py,
                                       int W, int H, const float3* s_casters) {
    float inv_focal = 1.0f / cam.focal;
    float rx = (float(px) + 0.5f - 0.5f * float(W)) * inv_focal;
    float ry = (0.5f * float(H) - (float(py) + 0.5f)) * inv_focal;
    float3 w_pt = make_float3(
        cam.eye[0] + best_z * (cam.fwd[0] + rx * cam.right[0] + ry * cam.up[0]),
        cam.eye[1] + best_z * (cam.fwd[1] + rx * cam.right[1] + ry * cam.up[1]),
        cam.eye[2] + best_z * (cam.fwd[2] + rx * cam.right[2] + ry * cam.up[2])
    );
    float sh_atten = 1.0f;
    const float caster_rad[4] = {9.5f, 7.5f, 6.8f, 5.2f};
    #pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        float3 cp = s_casters[ci];
        float dz_c = cp.z - w_pt.z;
        if (dz_c > -1.5f && dz_c < 55.0f) {
            float dz_pos = fmaxf(dz_c, 0.0f);
            float dx = w_pt.x - (cp.x + 0.22f * dz_pos);
            float dy = w_pt.y - (cp.y + 0.16f * dz_pos);
            float r_eff = caster_rad[ci] + 0.14f * dz_pos;
            float d2 = (dx * dx + dy * dy) / (r_eff * r_eff);
            if (d2 < 1.8f) {
                float strength = (ci == 3 ? 0.34f : 0.22f) * expf(-1.6f * d2) / (1.0f + 0.03f * dz_pos);
                sh_atten *= (1.0f - strength);
            }
        }
    }
    return sh_atten;
}

template<bool Mesh, bool has_tabletop, class TileIdxT>
__global__ __launch_bounds__(256, 3) void k_raster_gbuffer_v5(
    const uint2* __restrict__ bg_rgbd_u2,
    const SpatialRTCam* __restrict__ cams,
    const float* __restrict__ poses,
    const int* __restrict__ tris,
    const SpatialRTProjVert* __restrict__ pv_all,
    const int* __restrict__ tile_counts,
    const void* __restrict__ tile_lists,
    const float* __restrict__ world_table_dr,
    uint8_t* __restrict__ out_rgb_u8,
    __half* __restrict__ out_rgbd_f16,
    int N_cams,
    int V,
    int T,
    int L,
    int W,
    int H,
    int tiles_x,
    int tiles_y,
    int max_tile_tris,
    int mode,
    const __grid_constant__ MaterialV5 material, const __grid_constant__ RasterArgsV5 opt
) {
    __shared__ SharedV5 s_tris;
    __shared__ float3 s_casters[4];

    int num_tiles = tiles_x * tiles_y;
    int flat_blk = int(blockIdx.x);
    int cam_i = flat_blk / num_tiles;
    int tile_idx = flat_blk - cam_i * num_tiles;
    if (cam_i >= N_cams) return;

    int tx = tile_idx % tiles_x;
    int ty = tile_idx / tiles_x;
    int px = tx * SPATIALRT_TILE_SZ + threadIdx.x;
    int py = ty * SPATIALRT_TILE_SZ + threadIdx.y;
    int lin_tid = threadIdx.y * SPATIALRT_TILE_SZ + threadIdx.x;
    bool valid_px = (px < W && py < H);

    const SpatialRTCam& cam = cams[cam_i];
    int world_i = cam.world_idx;
    int bg_i = cam.bg_idx;
    size_t flat_tile = size_t(cam_i) * num_tiles + tile_idx;
    int count = (V > 0 && T > 0) ? tile_counts[flat_tile] : 0;

    // Fast path for empty background tiles without 4-caster contact shadow: pure 64-bit __ldg -> __stcs copy
    if (count == 0 && L < 12 && mode == 1) {
        if (valid_px) {
            size_t bg_px = (size_t(bg_i) * H + py) * W + px;
            size_t out_px = (size_t(cam_i) * H + py) * W + px;
            __stcs(reinterpret_cast<uint2*>(out_rgbd_f16) + out_px, __ldg(bg_rgbd_u2 + bg_px));
        }
        return;
    }

    if (L >= 12) {
        if (lin_tid < 4) {
            const int caster_ids[4] = {0, 6, 8, 11};
            const float* ctf = poses + (size_t(world_i) * L + caster_ids[lin_tid]) * 7;
            s_casters[lin_tid] = make_float3(ctf[0], ctf[1], ctf[2]);
        }
        __syncthreads();
    }

    uint2 bg_u2 = make_uint2(0u, 0u);
    float best_r = 0.0f, best_g = 0.0f, best_b = 0.0f;
    float best_z = CUDART_INF_F;
    float best_mat = 0.0f;
    bool modified = false;

    if (valid_px) {
        size_t bg_px_off = (size_t(bg_i) * H + py) * W + px;
        bg_u2 = __ldg(bg_rgbd_u2 + bg_px_off);
        float bg_dm = __high2float(*reinterpret_cast<const __half2*>(&bg_u2.y));
        if (bg_dm > 0.f) best_z = bg_dm * 100.f;
    }

    if (count && raster_tile_v5<Mesh>(s_tris,pv_all+size_t(cam_i)*V,tris,static_cast<const TileIdxT*>(tile_lists),false,flat_tile,count,
                                 max_tile_tris,T,px,py,valid_px,cam,material,opt,best_z,best_r,best_g,best_b,best_mat))
        modified = true;

    if (!valid_px) return;

    if (!modified) {
        float2 rg = __half22float2(*reinterpret_cast<const __half2*>(&bg_u2.x));
        best_r = rg.x;
        best_g = rg.y;
        best_b = __low2float(*reinterpret_cast<const __half2*>(&bg_u2.y));
        if (L >= 12 && best_z < 380.0f) {
            float sh_atten = shadow_v5(cam,best_z,px,py,W,H,s_casters);
            if (sh_atten < 0.9999f) {
                best_r *= sh_atten;
                best_g *= sh_atten;
                best_b *= (sh_atten * 0.98f + 0.02f);
                modified = true;
            }
        }
    }

    if (has_tabletop && best_mat < -1.5f && best_z < 1e7f) {
        float inv_focal = 1.0f / cam.focal;
        float rx_o = (float(px) + 0.5f - 0.5f * float(W)) * inv_focal;
        float ry_o = (0.5f * float(H) - (float(py) + 0.5f)) * inv_focal;
        float3 hit_w = make_float3(
            cam.eye[0] + best_z * (cam.fwd[0] + rx_o * cam.right[0] + ry_o * cam.up[0]),
            cam.eye[1] + best_z * (cam.fwd[1] + rx_o * cam.right[1] + ry_o * cam.up[1]),
            cam.eye[2] + best_z * (cam.fwd[2] + rx_o * cam.right[2] + ry_o * cam.up[2])
        );
        float3 oak_c = tabletop_v5(hit_w,world_i,L,poses,world_table_dr);
        best_r = oak_c.x;
        best_g = oak_c.y;
        best_b = oak_c.z;
        modified = true;
    }

    size_t out_px = (size_t(cam_i) * H + py) * W + px;
    if (mode == 0) {
        out_rgb_u8[out_px * 3 + 0] = uint8_t(fminf(fmaxf(best_r * 255.0f + 0.5f, 0.0f), 255.0f));
        out_rgb_u8[out_px * 3 + 1] = uint8_t(fminf(fmaxf(best_g * 255.0f + 0.5f, 0.0f), 255.0f));
        out_rgb_u8[out_px * 3 + 2] = uint8_t(fminf(fmaxf(best_b * 255.0f + 0.5f, 0.0f), 255.0f));
    } else if (!modified) {
        __stcs(reinterpret_cast<uint2*>(out_rgbd_f16) + out_px, bg_u2);
    } else {
        float d_m = (best_z < 1e8f) ? (best_z * 0.01f) : 0.0f;
        __half2 h01 = __halves2half2(__float2half(best_r), __float2half(best_g));
        __half2 h23 = __halves2half2(__float2half(best_b), __float2half(d_m));
        uint2 packed;
        packed.x = *reinterpret_cast<const unsigned int*>(&h01);
        packed.y = *reinterpret_cast<const unsigned int*>(&h23);
        __stcs(reinterpret_cast<uint2*>(out_rgbd_f16) + out_px, packed);
    }
}

#undef V5_INLINE

static bool valid_v5(const SpatialRTOptionsV5* o, int N, int V, int T, int L, int W, int H, int cap,
                     int u16, int mode, const void* cams, const void* out, const void* poses,
                     const void* pos, const void* nrm, const void* col, const void* link, const void* tris,
                     const void* pv, const void* counts, const void* lists) {
    if (!o || o->bytes < sizeof(*o) || o->version != 5 || o->fill > 1 || o->probe > 1 ||
        o->shade > 1 || o->cull_default > 2 || !o->guard_error || !cams || !out ||
        W <= 0 || H <= 0 || W > (1<<21) || H > (1<<21) || N <= 0 || N > INT_MAX-128 ||
        V < 0 || V > INT_MAX/4 || T < 0 || T > INT_MAX/3 || L < 0 || cap <= 0 ||
        (u16 && T > 32768) || mode < 0 || mode > 1) return false;
    size_t tiles = size_t((W+15)/16)*((H+15)/16);
    if (tiles > INT_MAX/N || size_t(N)*T > INT_MAX || size_t(N)*V > size_t(INT_MAX)*256 ||
        (o->queue_capacity && (!o->queue || !o->count || o->queue_capacity > INT_MAX))) return false;
    if ((o->uv || o->layer || o->link_layer || o->raw_tex || o->srgb_tex) &&
        !(o->uv && o->layer && o->link_layer && o->raw_tex && o->srgb_tex)) return false;
    return !T || (V && L && poses && pos && nrm && col && link && tris && pv && counts && lists);
}

static int launch_dynamic_v5(BinV5 bin, int N, const float* pos, const float* nrm, const float* poses,
                             const SpatialRTCam* cams, SpatialRTProjVert* pv, MaterialV5 m,
                             const SpatialRTOptionsV5& opt, cudaStream_t stream) {
    cudaError_t err = cudaMemsetAsync(bin.counts,0,size_t(N)*bin.tiles*sizeof(int),stream);
    if (err) return int(err);
    bool macro = bin.tiles > 64 && opt.queue_capacity;
    if (macro) {
        err = cudaMemsetAsync(opt.count,0,sizeof(unsigned),stream);
        if (err) return int(err);
    }
    unsigned blocks = unsigned((size_t(N)*bin.V+255)/256);
    #define PROJECT_V5(DR,TEX) k_project_and_shade_verts_v5<DR,TEX><<<blocks,256,0,stream>>>( \
        pos,nrm,m.col,m.link,poses,cams,m.mat,m.light,pv,N,bin.V,m.L,m.exposure,opt.link_layer)
    if (m.mat || m.light) {
        if (opt.uv) { PROJECT_V5(true,true); } else { PROJECT_V5(true,false); }
    } else {
        if (opt.uv) { PROJECT_V5(false,true); } else { PROJECT_V5(false,false); }
    }
    #undef PROJECT_V5
    unsigned total = N*bin.T, threads = total < 8192 ? 128 : 256;
    RasterArgsV5 args(opt);
    MacroQueueV5 q{static_cast<MacroTriDescV5*>(opt.queue),opt.count,opt.queue_capacity,opt.threshold};
    #define BIN_V5(TYPE, MACRO) k_bin_triangles_v5<TYPE,MACRO><<<(total+threads-1)/threads,threads,0,stream>>>(bin,total,args,q)
    if (bin.u16) {
        if (macro) { BIN_V5(uint16_t,true); } else { BIN_V5(uint16_t,false); }
    } else {
        if (macro) { BIN_V5(int,true); } else { BIN_V5(int,false); }
    }
    #undef BIN_V5
    if (macro) {
        if (bin.u16) k_bin_macro_triangles_v5<uint16_t><<<256,128,0,stream>>>(bin,args,q);
        else k_bin_macro_triangles_v5<int><<<256,128,0,stream>>>(bin,args,q);
    }
    return int(cudaGetLastError());
}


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
) {
    if (!valid_v5(opt,N_cams,V,T,L,W,H,max_tile_tris,tile_list_is_u16,mode,cam_scratch,out_frames,
                  poses,v_pos,v_nrm,v_col,v_link,tris,pv_scratch,tile_counts_scratch,tile_lists_scratch))
        return int(cudaErrorInvalidValue);
    if ((shadow_mode && L >= 2 && !poses) || !probes_pos_cm || P <= 0 || P > INT_MAX/6 || S <= 0 || S > 32768 ||
        (!cams_prebuilt && !cam_deg) || (!(probe_rgb_tex_layered && probes_rad_f16) &&
        (!probes_rad_cm || !probes_rgb))) return int(cudaErrorInvalidValue);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int tiles_x = (W + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int tiles_y = (H + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    int k_cams = (cams_per_world > 1) ? cams_per_world : 1;
    bool has_dynamic = (V > 0 && T > 0);
    if (!cams_prebuilt) {
        unsigned int cam_blks = static_cast<unsigned int>((N_cams + 127) / 128);
        if (cam_intrinsics_dr != nullptr) {
            k_build_cameras<true><<<cam_blks, 128, 0, stream>>>(
                cam_deg, nullptr, cam_intrinsics_dr, cam_scratch, N_cams, W, H, fov_deg, k_cams
            );
        } else {
            k_build_cameras<false><<<cam_blks, 128, 0, stream>>>(
                cam_deg, nullptr, nullptr, cam_scratch, N_cams, W, H, fov_deg, k_cams
            );
        }
    }

    MaterialV5 m{v_col,v_link,link_mat_dr,world_light_dr,exp_scale,L};
    if (has_dynamic) {
        BinV5 bin{tris,pv_scratch,tile_counts_scratch,tile_lists_scratch,V,T,W,H,tiles_x,num_tiles,
                  max_tile_tris,bool(tile_list_is_u16)};
        int err = launch_dynamic_v5(bin,N_cams,v_pos,v_nrm,poses,cam_scratch,pv_scratch,m,*opt,stream);
        if (err) return err;
    }
    const int target_blocks = N_cams <= 4 ? 8192 : 4096;
    int groups_per_camera = min(num_tiles, 1 + (target_blocks - 1) / N_cams);
    int tiles_per_group = 1 + (num_tiles - 1) / groups_per_camera;
    int num_groups = 1 + (num_tiles - 1) / tiles_per_group;
    dim3 blk_r(SPATIALRT_TILE_SZ, SPATIALRT_TILE_SZ, 1);
    dim3 grd_r(uint32_t(num_groups) * uint32_t(N_cams), 1, 1);

    bool use_tex = (probe_rgb_tex_layered != 0 && probes_rad_f16 != nullptr);
    uint8_t* out_u8 = (mode == 0) ? reinterpret_cast<uint8_t*>(out_frames) : nullptr;
    __half* out_f16 = (mode == 1) ? reinterpret_cast<__half*>(out_frames) : nullptr;

    #define LF_IMPL_V5(DYN, TEX, MESH, TABLE) \
        k_raster_lightfield_tiles_v5<DYN, TEX, MESH, TABLE><<<grd_r, blk_r, 0, stream>>>( \
            probes_pos_cm, probes_rgb, probes_rad_cm, \
            reinterpret_cast<const __half*>(probes_rad_f16), \
            cudaTextureObject_t(probe_rgb_tex_layered), \
            cudaTextureObject_t(legacy_rgb_texture), \
            cam_scratch, poses, tris, pv_scratch, tile_counts_scratch, \
            tile_lists_scratch, world_table_dr, \
            out_u8, out_f16, P, S, N_cams, V, L, W, H, tiles_x, tiles_y, \
            max_tile_tris, max_depth_m, shadow_mode, mode, tiles_per_group, num_groups, T, tile_list_is_u16, m, RasterArgsV5(*opt) \
        )

    #define LAUNCH_LF_V5(DYN,TEX,MESH) \
        if (DYN && has_tabletop) { LF_IMPL_V5(DYN,TEX,MESH,true); } else { LF_IMPL_V5(DYN,TEX,MESH,false); }
    if (!has_dynamic) {
        if (use_tex) { LF_IMPL_V5(false,true,false,false); } else { LF_IMPL_V5(false,false,false,false); }
    } else if (opt->uv) {
        if (use_tex) { LAUNCH_LF_V5(true,true,true); } else { LAUNCH_LF_V5(true,false,true); }
    } else {
        if (use_tex) { LAUNCH_LF_V5(true,true,false); } else { LAUNCH_LF_V5(true,false,false); }
    }
    #undef LAUNCH_LF_V5
    #undef LF_IMPL_V5
    return int(cudaGetLastError());
}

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
) {
    if (!valid_v5(opt,N_cams,V,T,L,W,H,max_tile_tris,tile_list_is_u16,mode,cam_scratch,out_frames,
                  poses,v_pos,v_nrm,v_col,v_link,tris,pv_scratch,tile_counts_scratch,tile_lists_scratch))
        return int(cudaErrorInvalidValue);
    if (!bg_rgbd_f16 || !cam_deg || (L >= 12 && !poses)) return int(cudaErrorInvalidValue);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int tiles_x = (W + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int tiles_y = (H + SPATIALRT_TILE_SZ - 1) / SPATIALRT_TILE_SZ;
    int num_tiles = tiles_x * tiles_y;
    int k_cams = (cams_per_world > 1) ? cams_per_world : 1;
    bool has_dynamic = (V > 0 && T > 0);
    k_build_cameras<false><<<static_cast<unsigned int>((N_cams + 127) / 128), 128, 0, stream>>>(
        cam_deg, bg_indices, nullptr, cam_scratch, N_cams, W, H, fov_deg, k_cams
    );

    MaterialV5 m{v_col,v_link,link_mat_dr,world_light_dr,exp_scale,L};
    if (has_dynamic) {
        BinV5 bin{tris,pv_scratch,tile_counts_scratch,tile_lists_scratch,V,T,W,H,tiles_x,num_tiles,
                  max_tile_tris,bool(tile_list_is_u16)};
        int err = launch_dynamic_v5(bin,N_cams,v_pos,v_nrm,poses,cam_scratch,pv_scratch,m,*opt,stream);
        if (err) return err;
    }
    dim3 blk_r(SPATIALRT_TILE_SZ, SPATIALRT_TILE_SZ, 1);
    dim3 grd_r(uint32_t(num_tiles) * uint32_t(N_cams), 1, 1);
    uint8_t* out_u8 = (mode == 0) ? reinterpret_cast<uint8_t*>(out_frames) : nullptr;
    __half* out_f16 = (mode == 1) ? reinterpret_cast<__half*>(out_frames) : nullptr;

    #define GB_IMPL_V5(MESH,TABLE,IDX) \
        k_raster_gbuffer_v5<MESH,TABLE,IDX><<<grd_r, blk_r, 0, stream>>>( \
            reinterpret_cast<const uint2*>(bg_rgbd_f16), cam_scratch, poses, tris, pv_scratch, \
            tile_counts_scratch, tile_lists_scratch, world_table_dr, \
            out_u8, out_f16, N_cams, V, T, L, W, H, tiles_x, tiles_y, max_tile_tris, mode, m, RasterArgsV5(*opt) \
        )

    #define LAUNCH_GB_V5(MESH,TABLE) \
        if (tile_list_is_u16) { GB_IMPL_V5(MESH,TABLE,uint16_t); } else { GB_IMPL_V5(MESH,TABLE,int); }
    if (opt->uv) {
        if (has_tabletop) { LAUNCH_GB_V5(true,true); } else { LAUNCH_GB_V5(true,false); }
    } else {
        if (has_tabletop) { LAUNCH_GB_V5(false,true); } else { LAUNCH_GB_V5(false,false); }
    }
    #undef GB_IMPL_V5
    #undef LAUNCH_GB_V5
    return int(cudaGetLastError());
}
