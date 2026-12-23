# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rigorous Traditional-CG + Embodied High-Concurrency Benchmark: SpatialRT vs Hardware OpenGL 4.5."""
from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from benchmarks.cg_opengl_oracle import OpenGL45Oracle, build_opengl_view_proj
from spatialrt.ops.splitspace import (
    DynamicMeshRegistry,
    RasterOptions,
    GBufferSplitSpaceSensor,
    SplitSpaceCameraCfg,
    SplitSpaceSensor,
)


def make_uv_sphere_mesh(rings: int, segs: int, radius: float = 0.28, center=(2.2, 0.0, 0.0)):
    """Closed watertight CCW outward-winding UV sphere mesh in RH meters."""
    verts, uvs, tris = [], [], []
    cx, cy, cz = center
    for r in range(rings + 1):
        v = r / rings
        phi = math.pi * v  # 0 (north +Z) .. pi (south -Z)
        sp, cp = math.sin(phi), math.cos(phi)
        for s in range(segs + 1):
            u = s / segs
            th = 2.0 * math.pi * u
            x = cx + radius * sp * math.cos(th)
            y = cy + radius * sp * math.sin(th)
            z = cz + radius * cp
            verts.append([x, y, z])
            uvs.append([u * 4.0, v * 2.0])
    stride = segs + 1
    for r in range(rings):
        for s in range(segs):
            i0 = r * stride + s
            i1 = i0 + 1
            i2 = (r + 1) * stride + s
            i3 = i2 + 1
            # CCW outward winding when viewed from outside (+radial)
            tris.append([i0, i2, i1])
            tris.append([i1, i2, i3])
    v = np.asarray(verts, dtype=np.float32)
    uv = np.asarray(uvs, dtype=np.float32)
    f = np.asarray(tris, dtype=np.int32)
    # Remove degenerate pole triangles with zero area
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    f = f[area > 1e-9]
    return v, f, uv


def make_multi_link_robot(num_links: int = 12, target_tris: int = 524):
    """Articulated multi-link closed meshes matching target triangle count."""
    tris_per_link = max(12, target_tris // num_links)
    # rings*segs*2 ~= tris_per_link
    segs = max(4, int(round(math.sqrt(tris_per_link * 0.5))))
    rings = max(3, int(round(tris_per_link / (2.0 * segs))))
    reg = DynamicMeshRegistry()
    all_v, all_f = [], []
    v_off = 0
    for lid in range(num_links):
        ang = 2.0 * math.pi * lid / num_links
        ctr = (2.1 + 0.35 * math.cos(ang), 0.45 * math.sin(ang), -0.25 + 0.05 * lid)
        v, f, _ = make_uv_sphere_mesh(rings, segs, radius=0.14, center=ctr)
        reg.add_link_mesh(v, f, color_rgb=(0.75, 0.45, 0.30), roughness=0.35, name=f"link_{lid}")
        all_v.append(v)
        all_f.append(f + v_off)
        v_off += len(v)
    return reg, np.concatenate(all_v, axis=0), np.concatenate(all_f, axis=0)


def uv_ablation_geometry(triangles: int):
    """Use the historical high-poly topology and a separate exact 524-triangle robot."""
    # Each sphere has 2 * (rings - 1) * segments nondegenerate triangles.
    layouts = {524: [(5, 5)] * 5 + [(5, 6)] * 6 + [(4, 6)], 19488: [(29, 29)] * 12}
    links = []
    for lid, (rings, segs) in enumerate(layouts[triangles]):
        ang = 2.0 * math.pi * lid / 12
        ctr = (2.1 + 0.35 * math.cos(ang), 0.45 * math.sin(ang), -0.25 + 0.05 * lid)
        links.append(make_uv_sphere_mesh(rings, segs, radius=0.14, center=ctr))
    assert sum(len(f) for _, f, _ in links) == triangles
    return links


def time_uv_pair(links, mode, lit, factory):
    """Alternate measurements on the same GPU inputs, excluding upload and construction."""
    n = 1024
    cams = make_cams_lh(n, radius_cm=80.0 if mode == "ModeB" else 0.0)
    poses = torch.zeros((n, len(links), 7), device="cuda")
    poses[..., 6] = 1
    bg = torch.zeros(n, device="cuda", dtype=torch.int32)
    image = np.random.default_rng(2026).integers(0, 256, (256, 256, 3), dtype=np.uint8)

    def create(textured):
        reg = DynamicMeshRegistry()
        layer = reg.add_texture(image) if textured else None
        for lid, (v, f, uv) in enumerate(links):
            reg.add_link_mesh(v, f, color_rgb=(0.75, 0.45, 0.30), roughness=0.35 if lit else -0.5,
                              vertex_uvs=uv if textured else None, texture_layer=layer, name=f"link_{lid}")
        sensor = factory(reg, 128, 128, n)
        if mode == "ModeA":
            return lambda: sensor.render(poses, cams, bg, rgbd=True)
        return lambda: sensor.render_raw_cuda(cams, poses, rgbd=True)

    pair = [create(False), create(True)]
    plain, uv = (fn() for fn in pair)
    if not torch.equal(plain[..., 3], uv[..., 3]) or torch.equal(plain[..., :3], uv[..., :3]):
        raise AssertionError("Expected matching depth and a visible texture change")
    for fn in pair:
        time_cuda(fn, warmup=4, iters=6)
    samples = [[], []]
    for i in range(6):
        for j in (i % 2, 1 - i % 2):
            samples[j].append(time_cuda(pair[j], warmup=2, iters=12))
    a, b = map(float, np.median(samples, axis=1))
    return dict(mode=mode, T=sum(len(f) for _, f, _ in links), W=128, H=128, N=n,
                lighting="lit" if lit else "unlit", untextured_ms=a, uv_ms=b,
                overhead_pct=100 * (b / a - 1), samples_ms=dict(untextured=samples[0], uv=samples[1]))


def make_giant_fullscreen_quads(num_layers: int = 16):
    """16 overlapping full-screen quads right in front of the camera (1080p large-triangle torture)."""
    reg = DynamicMeshRegistry()
    all_v, all_f = [], []
    v_off = 0
    for k in range(num_layers):
        x = 0.8 + 0.08 * k
        s = 1.6  # spans entire 78-deg FOV
        v = np.array([
            [x, -s, -s], [x, s, -s], [x, s, s], [x, -s, s],
        ], dtype=np.float32)
        # CCW when viewed from x=0 looking +X: (-Y,-Z)->(-Y,+Z)->(+Y,+Z) is CW? Check normal (-1,0,0):
        # (v1-v0)=(0,2s,0), (v2-v0)=(0,2s,2s) -> cross=(4s^2,0,0) (+X away from cam), so flip to face -X:
        f = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32)
        reg.add_link_mesh(v, f, color_rgb=(0.2 + 0.04 * k, 0.8 - 0.03 * k, 0.4), roughness=-0.5, color_space="srgb")
        all_v.append(v)
        all_f.append(f + v_off)
        v_off += 4
    return reg, np.concatenate(all_v, axis=0), np.concatenate(all_f, axis=0)


def make_temp_capsule(path: Path, P: int = 42, S: int = 128, seed: int = 2026) -> Path:
    if path.exists():
        return path
    rng = np.random.default_rng(seed)
    ang = np.linspace(0.0, 2.0 * np.pi, P, endpoint=False)
    ppos = np.stack([180.0 * np.cos(ang), 180.0 * np.sin(ang), np.full(P, 110.0)], axis=1).astype(np.float32)
    prgb = rng.integers(30, 230, size=(P, 6, S, S, 3), dtype=np.uint8)
    prad = rng.uniform(220.0, 480.0, size=(P, 6, S, S)).astype(np.float32)
    np.savez(path, probes_pos_cm=ppos, probes_rgb_u8=prgb, probes_rad_cm=prad)
    return path


def time_cuda(fn, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return float(s.elapsed_time(e)) / iters


def make_cams_lh(N: int, radius_cm: float = 0.0):
    cams = np.zeros((N, 6), dtype=np.float32)
    if radius_cm > 0:
        ang = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
        cams[:, 0] = radius_cm * np.cos(ang)
        cams[:, 1] = radius_cm * np.sin(ang)
        cams[:, 2] = 15.0
        cams[:, 3] = -5.0
        cams[:, 4] = np.degrees(ang) + 180.0
    else:
        cams[:, 2] = 0.0
    return torch.from_numpy(cams).cuda()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="cgpro_v5")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cull-mode", type=int, choices=(0, 1, 2), default=0)
    ap.add_argument("--v4", action="store_true", help="Repeat the original two-sided sensor workload")
    ap.add_argument("--with-uv-ablation", action="store_true",
                    help="Run the paired v5 UV benchmark only, with true T=524 and T=19488")
    args = ap.parse_args()
    if args.v4 and args.with_uv_ablation:
        ap.error("UV ablation requires v5")

    if args.v4 and args.cull_mode:
        ap.error("v4 only supports cull-mode 0")
    raster = "v4" if args.v4 else RasterOptions(cull_mode=args.cull_mode)
    cap_path = make_temp_capsule(Path(tempfile.gettempdir()) / "spatialrt_bench_cap_P42_S128.npz")
    results = {
        "tag": args.tag,
        "backend": "v4" if args.v4 else "v5",
        "gpu": torch.cuda.get_device_name(0),
        "cull_mode": args.cull_mode,
        "cases": [],
    }

    def rec(name: str, W: int, H: int, N: int, T: int, mode_str: str, ms: float, gl_fps: float | None = None):
        fps = N / (ms / 1000.0)
        row = {
            "name": name, "W": W, "H": H, "N": N, "T": T, "mode": mode_str,
            "ms": round(ms, 4), "fps": round(fps, 1),
            "gl_fps": round(gl_fps, 1) if gl_fps is not None else None,
            "vs_gl": round(fps / gl_fps, 3) if (gl_fps is not None and gl_fps > 0) else None,
        }
        results["cases"].append(row)
        gl_s = f" | OpenGL={gl_fps:10,.1f} FPS ({row['vs_gl']:6.2f}x)" if gl_fps is not None else ""
        print(f"[{args.tag}] {name:30s} {W:4d}x{H:<4d} N={N:4d} T={T:5d} | {ms:8.3f} ms | {fps:11,.1f} FPS{gl_s}", flush=True)

    def gl_bench(W: int, H: int, N: int, v: np.ndarray, f: np.ndarray) -> float:
        gl.resize(W, H)
        col = np.full((len(v), 3), 0.7, dtype=np.float32)
        gl.upload_mesh(v, f, col)
        focal = 0.5 * W / math.tan(0.5 * math.radians(78.0))
        V_gl, P_gl = build_opengl_view_proj(
            np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]),
            np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]),
            W, H, focal, 0.5 * W, 0.5 * H,
        )
        views = [V_gl] * N
        iters = 20 if N <= 16 else (5 if N <= 256 else 2)
        return gl.bench_batch(views, P_gl, cull_mode=args.cull_mode, warmup=3, iters=iters)

    # Helper to construct Mode A with optional cull_mode if supported
    def make_modeA(reg, W, H, max_envs):
        bg_rgb = np.zeros((1, H, W, 3), dtype=np.uint8)
        bg_dep = np.full((1, H, W), 2500.0, dtype=np.float32)
        return GBufferSplitSpaceSensor(reg, bg_rgb, bg_dep, max_envs=max_envs, fov_deg=78.0,
                                       device="cuda:0", raster=raster)

    def make_modeB(reg, W, H, max_envs):
        cfg = SplitSpaceCameraCfg(capsule_path=cap_path, width=W, height=H, fov_deg=78.0, contact_shadow=False)
        return SplitSpaceSensor(cfg, max_envs, device="cuda:0", dynamic_meshes=reg, raster=raster)

    if args.with_uv_ablation:
        results.update(texture="256x256 RGB8 linear wrap", timing="median of 6 alternating pairs, 12 renders/sample")
        for triangles in (524, 19488):
            links = uv_ablation_geometry(triangles)
            for mode, factory in (("ModeA", make_modeA), ("ModeB", make_modeB)):
                for lit in (False, True):
                    row = time_uv_pair(links, mode, lit, factory)
                    results["cases"].append(row)
                    print(f"{mode} T={triangles} {row['lighting']} | {row['untextured_ms']:.4f} -> "
                          f"{row['uv_ms']:.4f} ms | {row['overhead_pct']:+.2f}%", flush=True)
                    torch.cuda.empty_cache()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        return

    gl = OpenGL45Oracle(128, 128)
    results["gl_renderer"] = gl.renderer_name
    results["gl_version"] = gl.gl_version

    # --- 1. CG Torture: Giant 1080p full-screen triangles (N=1, N=8) ---
    reg_g, vg, fg = make_giant_fullscreen_quads(16)
    for N in (1, 8):
        s = make_modeA(reg_g, 1920, 1080, N)
        cams = make_cams_lh(N)
        poses = torch.zeros((N, reg_g.num_links, 7), dtype=torch.float32, device="cuda")
        poses[..., 6] = 1.0
        bgi = torch.zeros((N,), dtype=torch.int32, device="cuda")
        ms = time_cuda(lambda: s.render(poses, cams, bgi, rgbd=True), warmup=5, iters=20)
        gl_fps = gl_bench(1920, 1080, N, vg, fg)
        rec(f"CG_giant_1080p_N{N}", 1920, 1080, N, len(fg), "ModeA", ms, gl_fps)
        del s
        torch.cuda.empty_cache()

    # --- 2. CG Torture: High-Poly 20K tris across N = 1, 16, 256, 1024 ---
    reg_hp, vhp, fhp = make_multi_link_robot(num_links=12, target_tris=20480)
    for (W, H, N) in [(512, 512, 1), (512, 512, 16), (128, 128, 256), (128, 128, 1024)]:
        s = make_modeA(reg_hp, W, H, N)
        cams = make_cams_lh(N)
        poses = torch.zeros((N, reg_hp.num_links, 7), dtype=torch.float32, device="cuda")
        poses[..., 6] = 1.0
        bgi = torch.zeros((N,), dtype=torch.int32, device="cuda")
        ms = time_cuda(lambda: s.render(poses, cams, bgi, rgbd=True), warmup=5, iters=20 if N <= 256 else 10)
        gl_fps = gl_bench(W, H, N, vhp, fhp)
        rec(f"CG_highpoly20k_{W}_N{N}", W, H, N, len(fhp), "ModeA", ms, gl_fps)
        del s
        torch.cuda.empty_cache()

    # --- 3. Embodied High-Concurrency Baseline Guard (Mode B & Mode A, T=524, N=1024/4096) ---
    reg_524, v524, f524 = make_multi_link_robot(num_links=12, target_tris=524)
    # Historical case IDs retain the requested count. Compare actual post-pole-filter T.
    assert (len(fg), len(fhp), len(f524)) == (32, 19488, 360)
    # Mode B static N=1024
    s_sta = make_modeB(DynamicMeshRegistry(), 128, 128, 1024)
    cams1024 = make_cams_lh(1024, radius_cm=80.0)
    ms = time_cuda(lambda: s_sta.render_raw_cuda(cams1024, None, rgbd=True), warmup=8, iters=30)
    rec("RL_ModeB_128_N1024_sta", 128, 128, 1024, 0, "ModeB", ms)
    del s_sta
    torch.cuda.empty_cache()

    # Mode B dyn N=1024, N=4096
    for N in (1024, 4096):
        s_b = make_modeB(reg_524, 128, 128, N)
        cams = make_cams_lh(N, radius_cm=80.0)
        poses = torch.zeros((N, reg_524.num_links, 7), dtype=torch.float32, device="cuda")
        poses[..., 6] = 1.0
        ms = time_cuda(lambda: s_b.render_raw_cuda(cams, poses, rgbd=True), warmup=8, iters=25 if N == 1024 else 12)
        gl_fps = gl_bench(128, 128, min(N, 1024), v524, f524) if N == 1024 else None
        rec(f"RL_ModeB_128_N{N}_T524", 128, 128, N, len(f524), "ModeB", ms, gl_fps)
        del s_b
        torch.cuda.empty_cache()

    # Mode A dyn N=1024, N=4096
    for N in (1024, 4096):
        s_a = make_modeA(reg_524, 128, 128, N)
        cams = make_cams_lh(N)
        poses = torch.zeros((N, reg_524.num_links, 7), dtype=torch.float32, device="cuda")
        poses[..., 6] = 1.0
        bgi = torch.zeros((N,), dtype=torch.int32, device="cuda")
        ms = time_cuda(lambda: s_a.render(poses, cams, bgi, rgbd=True), warmup=8, iters=30 if N == 1024 else 15)
        gl_fps = gl_bench(128, 128, N, v524, f524) if N == 1024 else None
        rec(f"RL_ModeA_128_N{N}_T524", 128, 128, N, len(f524), "ModeA", ms, gl_fps)
        del s_a
        torch.cuda.empty_cache()

    gl.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
