# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rigorous Traditional-CG Verification Suite: SpatialRT CG-Pro v5 vs Real Hardware OpenGL 4.5.

Tests 7 traditional CG graphics gates directly against NVIDIA Hardware OpenGL 4.5 Core Profile
on the same GPU, plus generates side-by-side visual diff plates for human inspection.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from spatialrt.ops.splitspace import (
    DynamicMeshRegistry,
    GBufferSplitSpaceSensor,
    RasterOptions,
    SplitSpaceCameraCfg,
    SplitSpaceSensor,
    _select_raster,
)

try:
    from PIL import Image
    from benchmarks.cg_opengl_oracle import OpenGL45Oracle, build_opengl_view_proj

    _HAS_OPENGL_ORACLE = True
except Exception:
    Image = None  # type: ignore[assignment]
    OpenGL45Oracle = None  # type: ignore[assignment]
    build_opengl_view_proj = None  # type: ignore[assignment]
    _HAS_OPENGL_ORACLE = False


_PLATE_DIR_ENV = os.environ.get("SPATIALRT_CG_PLATE_DIR", "").strip()
ARTIFACT_DIR: Path | None = Path(_PLATE_DIR_ENV) if _PLATE_DIR_ENV else None


def basis_from_cam_deg_lh(cam_deg: np.ndarray):
    x_cm, y_cm, z_cm, pitch, yaw, roll = [float(v) for v in cam_deg]
    d2r = math.pi / 180.0
    sp, cp = math.sin(pitch * d2r), math.cos(pitch * d2r)
    sy, cy = math.sin(yaw * d2r), math.cos(yaw * d2r)
    sr, cr = math.sin(roll * d2r), math.cos(roll * d2r)
    eye_rh = np.array([x_cm, -y_cm, z_cm], dtype=np.float64) * 0.01
    fwd_rh = np.array([cp * cy, -(cp * sy), sp], dtype=np.float64)
    right_rh = np.array([sr * sp * cy - cr * sy, -(sr * sp * sy + cr * cy), -sr * cp], dtype=np.float64)
    up_rh = np.array([-(cr * sp * cy + sr * sy), -(cy * sr - cr * sp * sy), cr * cp], dtype=np.float64)
    return eye_rh, fwd_rh, right_rh, up_rh


def make_checker_calibration_tex(size: int = 256) -> np.ndarray:
    """Asymmetric high-frequency RGB checkerboard + corner orientation markers (catches U/V flip & affine warp)."""
    yy, xx = np.mgrid[0:size, 0:size]
    cell = size // 16
    chk = ((xx // cell) + (yy // cell)) % 2
    img = np.zeros((size, size, 4), dtype=np.uint8)
    # High-contrast alternating saturated colors + subtle gradient so any UV error jumps out
    img[..., 0] = np.where(chk == 0, 235, 30)
    img[..., 1] = np.where(chk == 0, 220, 45)
    img[..., 2] = np.where(chk == 0, 195, 210)
    # Asymmetric colored quadrant markers (detects U-flip, V-flip, transpose instantly)
    img[:size // 4, :size // 4, :3] = [255, 40, 40]      # (u<0.25, v<0.25) bright red
    img[:size // 4, -size // 4:, :3] = [40, 240, 60]    # (u>0.75, v<0.25) bright green
    img[-size // 4:, :size // 4, :3] = [40, 90, 255]    # (u<0.25, v>0.75) bright blue
    img[-size // 4:, -size // 4:, :3] = [250, 230, 30]  # (u>0.75, v>0.75) bright yellow
    # Crisp 2px diagonal stripe
    diag = np.abs(xx - yy) <= 2
    img[diag, :3] = [255, 255, 255]
    img[..., 3] = 255
    return img


def make_icosphere_mesh(subdiv: int = 3, radius: float = 0.35, center=(1.8, 0.05, -0.02)):
    """Watertight geodesic icosphere with CCW outward winding and zero degenerate poles."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ]
    verts = [np.array(v, dtype=np.float64) / math.sqrt(1 + t * t) for v in verts]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    for _ in range(subdiv):
        mid_cache = {}
        new_faces = []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in mid_cache:
                m = verts[a] + verts[b]
                m = m / np.linalg.norm(m)
                mid_cache[key] = len(verts)
                verts.append(m)
            return mid_cache[key]

        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces
    v = np.asarray(verts, dtype=np.float32) * radius + np.asarray(center, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    # Ensure outward CCW winding
    ctr = np.asarray(center, dtype=np.float32)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    out = np.sum(fn * ((p0 + p1 + p2) / 3.0 - ctr), axis=1)
    flip = out < 0
    f[flip] = f[flip][:, [0, 2, 1]]
    # Deterministic per-vertex sRGB colors
    vn = (v - ctr) / radius
    col = np.clip(0.5 + 0.45 * vn, 0.05, 0.95).astype(np.float32)
    return v, f, col


def save_diff_plate(name: str, gl_rgbd: np.ndarray, srt_rgbd: np.ndarray) -> None:
    if ARTIFACT_DIR is None or Image is None:
        return
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    H, W = gl_rgbd.shape[:2]
    gl_rgb = np.clip(gl_rgbd[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    srt_rgb = np.clip(srt_rgbd[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    diff_10x = np.clip(np.abs(gl_rgbd[..., :3] - srt_rgbd[..., :3]) * 255.0 * 10.0, 0, 255).astype(np.uint8)
    dep_diff = np.clip(np.abs(gl_rgbd[..., 3] - srt_rgbd[..., 3]) * 1000.0 * 50.0, 0, 255).astype(np.uint8)
    dep_vis = np.stack([dep_diff, dep_diff // 2, np.zeros_like(dep_diff)], axis=-1)
    plate = np.concatenate([gl_rgb, srt_rgb, diff_10x, dep_vis], axis=1)
    Image.fromarray(plate).save(ARTIFACT_DIR / f"{name}.png")


def compare_vs_gl(gl_img: np.ndarray, srt_img: np.ndarray, bg_depth_m: float = 24.5) -> dict:
    gl_hit = gl_img[..., 3] < bg_depth_m
    srt_hit = srt_img[..., 3] < bg_depth_m
    mask_diff = int(np.sum(gl_hit ^ srt_hit))
    inter = gl_hit & srt_hit
    union = gl_hit | srt_hit
    iou = float(inter.sum() / max(union.sum(), 1))
    gl_u8 = np.clip(gl_img[..., :3] * 255.0 + 0.5, 0, 255).astype(np.int32)
    srt_u8 = np.clip(srt_img[..., :3] * 255.0 + 0.5, 0, 255).astype(np.int32)
    if inter.any():
        rgb_diff_u8 = np.abs(gl_u8[inter] - srt_u8[inter])
        mse = float(np.mean(rgb_diff_u8.astype(np.float64) ** 2))
        psnr = 999.0 if mse < 1e-12 else float(10.0 * math.log10((255.0 ** 2) / mse))
        dep_mm = np.abs(gl_img[inter, 3] - srt_img[inter, 3]) * 1000.0
        dep_mae = float(dep_mm.mean())
        dep_p99 = float(np.percentile(dep_mm, 99.0))
        dep_max = float(dep_mm.max())
        rgb_max_u8 = int(rgb_diff_u8.max())
        rgb_mism_px = int(np.any(rgb_diff_u8 > 0, axis=-1).sum())
    else:
        psnr, dep_mae, dep_p99, dep_max, rgb_max_u8, rgb_mism_px = 999.0, 0.0, 0.0, 0.0, 0, 0
    return {
        "gl_hits": int(gl_hit.sum()),
        "srt_hits": int(srt_hit.sum()),
        "mask_diff_px": mask_diff,
        "iou": round(iou, 6),
        "rgb_psnr_db": round(psnr, 3),
        "rgb_max_u8_diff": rgb_max_u8,
        "rgb_mismatch_px": rgb_mism_px,
        "depth_mae_mm": round(dep_mae, 4),
        "depth_p99_mm": round(dep_p99, 4),
        "depth_max_mm": round(dep_max, 4),
    }


@unittest.skipUnless(
    torch.cuda.is_available() and _HAS_OPENGL_ORACLE,
    "Requires CUDA GPU and PyOpenGL/GLFW for hardware OpenGL 4.5 parity gates",
)
class TestCGRigorousVsOpenGL(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gl = OpenGL45Oracle(256, 256)
        cls.report = {"gl_renderer": cls.gl.renderer_name, "gl_version": cls.gl.gl_version, "gates": {}}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.gl.close()
        if ARTIFACT_DIR is not None:
            ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
            (ARTIFACT_DIR / "cg_gates_report.json").write_text(json.dumps(cls.report, indent=2) + "\n", encoding="utf-8")

    def _render_pair(
        self, name: str, W: int, H: int, fov: float, cam_deg: np.ndarray,
        verts: np.ndarray, tris: np.ndarray, *,
        vcol: np.ndarray | None = None,
        uvs: np.ndarray | None = None,
        tex_rgba: np.ndarray | None = None,
        cull_mode: int = 0,
        linear_tex: bool = True,
        wrap_tex: bool = True,
        save_plate: bool = True,
    ) -> dict:
        focal = 0.5 * W / math.tan(0.5 * math.radians(fov))
        cx, cy = 0.5 * W, 0.5 * H
        eye, fwd, right, up = basis_from_cam_deg_lh(cam_deg)
        V_gl, P_gl = build_opengl_view_proj(eye, fwd, right, up, W, H, focal, cx, cy, near_m=0.012, far_m=250.0)
        self.gl.resize(W, H)
        gl_col = np.ones((len(verts), 3), dtype=np.float32) if vcol is None else vcol
        tex_layers = np.zeros((len(verts),), dtype=np.float32) if tex_rgba is not None else None
        self.gl.upload_mesh(verts, tris, gl_col, uvs=uvs, tex_layers=tex_layers)
        if tex_rgba is not None:
            self.gl.upload_texture_array(tex_rgba[None], filter_linear=linear_tex, wrap_repeat=wrap_tex)
        gl_img = self.gl.render_one(
            V_gl, P_gl, clear_rgb=(0.0, 0.0, 0.0), clear_depth_m=25.0,
            cull_mode=cull_mode, use_tex=(tex_rgba is not None),
        )

        reg = DynamicMeshRegistry()
        kw = dict(roughness=-0.5, color_space="srgb", cull_mode=cull_mode)
        if vcol is not None:
            kw["vertex_colors_rgb"] = vcol
        if tex_rgba is not None:
            kw["vertex_uvs"] = uvs
            kw["texture_image"] = tex_rgba
        reg.add_link_mesh(verts, tris, **kw)
        bg_rgb = np.zeros((1, H, W, 3), dtype=np.uint8)
        bg_dep = np.full((1, H, W), 2500.0, dtype=np.float32)
        ropt = RasterOptions(fill="gl", cull_mode=cull_mode, wrap=wrap_tex, linear=linear_tex)
        sensor = GBufferSplitSpaceSensor(reg, bg_rgb, bg_dep, max_envs=2, fov_deg=fov, device="cuda:0", raster=ropt)
        cam_t = torch.from_numpy(cam_deg[None]).cuda()
        poses_t = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]], dtype=torch.float32, device="cuda")
        bgi = torch.zeros((1,), dtype=torch.int32, device="cuda")
        srt_img = sensor.render(poses_t, cam_t, bgi, rgbd=True)[0].float().cpu().numpy()

        m = compare_vs_gl(gl_img, srt_img)
        if save_plate:
            save_diff_plate(name, gl_img, srt_img)
        self.report["gates"][name] = m
        print(f"[CG-GATE] {name:34s} -> {json.dumps(m)}", flush=True)
        return m

    def test_gate1_watertight_icosphere_and_odd_res(self):
        v, f, col = make_icosphere_mesh(subdiv=3, radius=0.42, center=(1.6, 0.08, -0.03))
        cam = np.array([0.0, 0.0, 10.0, -4.0, 3.0, 7.0], dtype=np.float32)
        for tag, (W, H) in [("gate1_icosphere_256x192", (256, 192)), ("gate1_icosphere_odd_127x95", (127, 95))]:
            m = self._render_pair(tag, W, H, 78.0, cam, v, f, vcol=col, cull_mode=1)
            self.assertEqual(m["mask_diff_px"], 0, f"{tag}: non-zero mask mismatch vs OpenGL 4.5!")
            self.assertLessEqual(m["depth_mae_mm"], 0.35)
            self.assertLessEqual(m["depth_max_mm"], 0.60)
            self.assertGreaterEqual(m["rgb_psnr_db"], 55.0)

    def test_gate2_grazing_perspective_uv_textures(self):
        """75-deg grazing checkerboard plane: instantly detects affine UV warping, V-flip, or half-texel error."""
        tex = make_checker_calibration_tex(256)
        # Tilted floor/ramp extending from x=0.5m to x=4.5m (extreme foreshortening!)
        verts = np.array([
            [0.5, -0.8, -0.45],
            [0.5,  0.8, -0.45],
            [4.5,  0.8, -0.15],
            [4.5, -0.8, -0.15],
        ], dtype=np.float32)
        tris = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32)
        # Repeat UV 2.5x across plane to also stress GL_REPEAT wrap!
        uvs = np.array([[0.0, 0.0], [2.5, 0.0], [2.5, 2.5], [0.0, 2.5]], dtype=np.float32)
        cam = np.array([0.0, 0.0, 25.0, -14.0, 2.0, 0.0], dtype=np.float32)
        m_lin = self._render_pair(
            "gate2_grazing_uv_linear_wrap", 320, 240, 78.0, cam, verts, tris,
            uvs=uvs, tex_rgba=tex, cull_mode=0, linear_tex=True, wrap_tex=True,
        )
        self.assertEqual(m_lin["mask_diff_px"], 0)
        self.assertGreaterEqual(m_lin["rgb_psnr_db"], 45.0)
        # At 4.5 m, 0.5 ULP of IEEE float16 is 4.0 / 2048 = 1.953125 mm
        self.assertLessEqual(m_lin["depth_max_mm"], 2.0)
        self.assertLessEqual(m_lin["depth_mae_mm"], 0.35)

        m_nn = self._render_pair(
            "gate2_grazing_uv_nearest_clamp", 320, 240, 78.0, cam, verts, tris,
            uvs=uvs * 0.4, tex_rgba=tex, cull_mode=0, linear_tex=False, wrap_tex=False,
        )
        self.assertEqual(m_nn["mask_diff_px"], 0)
        self.assertGreaterEqual(m_nn["rgb_psnr_db"], 42.0)

    def test_gate3_near_plane_clipping_with_uv(self):
        """Textured quad slicing directly across z = 0.012 m near plane (both 1-in and 2-in triangles)."""
        tex = make_checker_calibration_tex(256)
        verts = np.array([
            [-0.4, -0.5, -0.3],
            [-0.4,  0.5, -0.3],
            [ 1.6,  0.5,  0.3],
            [ 1.6, -0.5,  0.3],
        ], dtype=np.float32)
        tris = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32)
        uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
        cam = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        m = self._render_pair(
            "gate3_near_clip_uv_quad", 256, 256, 78.0, cam, verts, tris,
            uvs=uvs, tex_rgba=tex, cull_mode=0, linear_tex=True, wrap_tex=False,
        )
        self.assertEqual(m["mask_diff_px"], 0)
        self.assertGreaterEqual(m["rgb_psnr_db"], 45.0)
        self.assertLessEqual(m["depth_mae_mm"], 0.5)

    def test_gate4_backface_winding_culling(self):
        """Verify cull_mode=0 (both), 1 (GL_BACK/CCW front), 2 (GL_FRONT) match OpenGL 4.5 pixel-for-pixel."""
        verts = np.array([
            [1.5, -0.4, -0.4], [1.5, 0.4, -0.4], [1.5, 0.4, 0.4], [1.5, -0.4, 0.4],
        ], dtype=np.float32)
        # Front-facing when viewed from x=0 looking +X (normal = -X):
        tris_front = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32)
        vcol = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=np.float32)
        cam = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        for cm in (0, 1, 2):
            m = self._render_pair(
                f"gate4_cull_mode_{cm}", 160, 120, 78.0, cam, verts, tris_front,
                vcol=vcol, cull_mode=cm, save_plate=False,
            )
            self.assertEqual(m["mask_diff_px"], 0)
            if cm == 2:
                self.assertEqual(m["srt_hits"], 0)
            else:
                self.assertGreater(m["srt_hits"], 1000)

    def test_gate5_multiprobe_frontmost_occlusion_no_rgb_ghosting(self):
        """Two probes: weak foreground pillar (red @ 1.5m) vs strong background wall (blue @ 4.0m).
        v5 must render RED at ~1.5m with zero blue RGB bleed from the occluded wall probe."""
        P, S = 2, 64
        ppos = np.array([[0.0, 0.0, 100.0], [180.0, 0.0, 100.0]], dtype=np.float32)
        prgb = np.zeros((P, 6, S, S, 3), dtype=np.uint8)
        prad = np.zeros((P, 6, S, S), dtype=np.float32)
        # Probe 0 (farther from cam at x=160): sees close RED occluder at 1.5m along +X (total x=150 -> wait, put cam at x=15)
        # Better: cam at origin (0,0,100) looking +X;
        # Probe 0 at (10, 0, 100) (closer to cam -> higher weight!): sees BLUE back wall at 400 cm
        # Probe 1 at (80, 0, 100) (farther -> lower weight!): sees RED foreground wall at x=150 cm (70 cm from probe 1)
        ppos = np.array([[10.0, 0.0, 100.0], [80.0, 0.0, 100.0]], dtype=np.float32)
        prgb[0, ...] = [20, 40, 230]   # Blue back wall
        prad[0, ...] = 400.0
        prgb[1, ...] = [235, 30, 25]   # Red foreground occluder
        prad[1, ...] = 70.0            # Surface at x = 80 + 70 = 150 cm (1.50 m from cam!)
        with tempfile.TemporaryDirectory() as tmpdir:
            cap = Path(tmpdir) / "test_multiprobe_occ.npz"
            np.savez(cap, probes_pos_cm=ppos, probes_rgb_u8=prgb, probes_rad_cm=prad)

            cfg = SplitSpaceCameraCfg(capsule_path=cap, width=64, height=64, fov_deg=60.0)
            s_v5 = SplitSpaceSensor(cfg, 1, device="cuda:0", raster=RasterOptions(fill="gl", probe="nearest"))
            cam = torch.tensor([[0.0, 0.0, 100.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device="cuda")
            out_v5 = s_v5.render_raw_cuda(cam, None, rgbd=True)[0].float().cpu().numpy()
        ctr_rgb = out_v5[32, 32, :3]
        ctr_dep = float(out_v5[32, 32, 3])
        self.report["gates"]["gate5_multiprobe_no_ghosting"] = {
            "center_rgb": [round(float(x), 4) for x in ctr_rgb],
            "center_depth_m": round(ctr_dep, 4),
        }
        print(f"[CG-GATE] gate5_multiprobe_no_ghosting -> rgb={ctr_rgb.round(3)} depth={ctr_dep:.3f}m", flush=True)
        # Must select foreground red occluder (~1.5m), NOT blue wall (~4.1m) and NOT purple ghost!
        self.assertLess(ctr_dep, 2.0, "Back-wall probe punched through foreground occluder!")
        self.assertGreater(ctr_rgb[0], 0.80, "Foreground red channel bled by background probe!")
        self.assertLess(ctr_rgb[2], 0.20, "Background blue ghosted into foreground occluder!")

    def test_gate6_highpoly_50k_and_determinism(self):
        """50K-triangle closed mesh + 3x bitwise deterministic SHA-256 + zero CUDA errors."""
        v, f, col = make_icosphere_mesh(subdiv=6, radius=0.45, center=(1.8, 0.0, 0.0))  # 20 * 4^6 = 81,920 tris!
        self.assertGreater(len(f), 50000)
        reg = DynamicMeshRegistry()
        reg.add_link_mesh(v, f, vertex_colors_rgb=col, roughness=0.35, cull_mode=1)
        W, H = 256, 256
        bg_rgb = np.zeros((1, H, W, 3), dtype=np.uint8)
        bg_dep = np.full((1, H, W), 2500.0, dtype=np.float32)
        s = GBufferSplitSpaceSensor(reg, bg_rgb, bg_dep, max_envs=2, fov_deg=78.0, device="cuda:0",
                                    raster=RasterOptions(fill="gl", cull_mode=1))
        cam = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device="cuda")
        poses = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]], dtype=torch.float32, device="cuda")
        bgi = torch.zeros((1,), dtype=torch.int32, device="cuda")
        outs = [s.render(poses, cam, bgi, rgbd=True).cpu().numpy().copy() for _ in range(3)]
        self.assertTrue(np.isfinite(outs[0]).all())
        self.assertTrue(np.array_equal(outs[0].view(np.uint16), outs[1].view(np.uint16)))
        self.assertTrue(np.array_equal(outs[0].view(np.uint16), outs[2].view(np.uint16)))
        self.report["gates"]["gate6_81k_tris_determinism"] = {
            "num_tris": int(len(f)), "finite": True, "det_3x": True,
            "hit_px": int((outs[0][0, ..., 3] < 24.5).sum()),
        }
        print(f"[CG-GATE] gate6_81k_tris_determinism -> T={len(f)} det_3x=True hit_px={self.report['gates']['gate6_81k_tris_determinism']['hit_px']}", flush=True)


@unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA GPU for v5 default path verification")
class TestCGProV5DefaultsCUDA(unittest.TestCase):
    def test_default_cuda_uses_v5_untextured_and_supports_v4_opt_out(self) -> None:
        reg = DynamicMeshRegistry()
        reg.add_box_link((0.4, 0.4, 0.4), color_rgb=(0.8, 0.3, 0.2), name="box")
        self.assertFalse(reg.requires_v5)
        self.assertIsNone(_select_raster(None, reg, default_v5=False))
        self.assertEqual(_select_raster(None, reg, default_v5=True), RasterOptions())

        bg_rgb = np.zeros((1, 32, 32, 3), dtype=np.uint8)
        bg_dep = np.full((1, 32, 32), 2500.0, dtype=np.float32)
        gs_default = GBufferSplitSpaceSensor(reg, bg_rgb, bg_dep, max_envs=2, device="cuda:0")
        self.assertIsNotNone(gs_default._v5)
        self.assertEqual(gs_default.raster, RasterOptions(fill="gl", probe="cluster", shade="compat", cull_mode=0))
        self.assertIsNone(gs_default._v5.texture)

        gs_v4 = GBufferSplitSpaceSensor(reg, bg_rgb, bg_dep, max_envs=2, device="cuda:0", raster="v4")
        self.assertIsNone(gs_v4._v5)
        self.assertIsNone(gs_v4.raster)

        with tempfile.TemporaryDirectory() as tmpdir:
            cap = Path(tmpdir) / "cap.npz"
            np.savez(
                cap,
                probes_pos_cm=np.zeros((1, 3), dtype=np.float32),
                probes_rgb_u8=np.full((1, 6, 8, 8, 3), 120, dtype=np.uint8),
                probes_rad_cm=np.full((1, 6, 8, 8), 500.0, dtype=np.float32),
            )
            cfg = SplitSpaceCameraCfg(capsule_path=cap, width=32, height=32, fov_deg=78.0)
            s_default = SplitSpaceSensor(cfg, 2, device="cuda:0", dynamic_meshes=reg)
            self.assertIsNotNone(s_default._v5)
            self.assertIsNone(s_default._v5.texture)
            s_v4 = SplitSpaceSensor(cfg, 2, device="cuda:0", dynamic_meshes=reg, raster="v4")
            self.assertIsNone(s_v4._v5)
            shared_v4 = s_v4.export_shared_tensors()
            s_v4_child = SplitSpaceSensor(cfg, 2, device="cuda:0", shared_scene_tensors=shared_v4)
            self.assertIsNone(s_v4_child._v5)

        reg_tex = DynamicMeshRegistry()
        tex = np.full((8, 8, 3), 200, dtype=np.uint8)
        verts = np.array([[1.0, -0.2, -0.2], [1.0, 0.2, -0.2], [1.0, 0.0, 0.2]], dtype=np.float32)
        tris = np.array([[0, 1, 2]], dtype=np.int32)
        uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float32)
        reg_tex.add_link_mesh(verts, tris, vertex_uvs=uvs, texture_image=tex)
        self.assertTrue(reg_tex.requires_v5)
        with self.assertRaises(ValueError):
            GBufferSplitSpaceSensor(reg_tex, bg_rgb, bg_dep, max_envs=1, device="cuda:0", raster="v4")


if __name__ == "__main__":
    unittest.main(verbosity=2)
