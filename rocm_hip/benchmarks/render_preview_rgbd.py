#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render a Mode-B RGB + Depth preview for visual sanity checks."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rocm_hip" / "tests"))

import numpy as np
import torch
from PIL import Image

from rocm_hip import ensure_spatialrt_hip_lib
from rocm_hip_fixture import make_workspaces, resolve_hip_target


def make_preview_scene(height: int, width: int):
    """Facing articulated arm over a constant-ish capsule for orientation checks."""
    device = torch.device("cuda")
    links = 12
    # Camera at origin looking +X; place a 12-link arm across the image plane.
    focal = (0.5 * width) / math.tan(0.5 * math.radians(78.0))
    # Keep links large enough to cover many pixels at z≈100cm.
    half = 100.0 * 10.0 / focal
    step = half * 1.35

    v_pos, v_nrm, v_col, v_link, tris = [], [], [], [], []
    for link in range(links):
        y0 = -step * (links * 0.5) + link * step
        z0 = -step * 0.35 * ((link % 3) - 1)
        # Box facing the camera (-X normal).
        corners = torch.tensor(
            [
                [100.0, y0 - half * 0.45, z0 - half * 0.45],
                [100.0, y0 - half * 0.45, z0 + half * 0.45],
                [100.0, y0 + half * 0.45, z0 - half * 0.45],
                [100.0, y0 + half * 0.45, z0 + half * 0.45],
                [115.0, y0 - half * 0.45, z0 - half * 0.45],
                [115.0, y0 - half * 0.45, z0 + half * 0.45],
                [115.0, y0 + half * 0.45, z0 - half * 0.45],
                [115.0, y0 + half * 0.45, z0 + half * 0.45],
            ],
            dtype=torch.float32,
            device=device,
        )
        box_tris = torch.tensor(
            [
                [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
                [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
            ],
            dtype=torch.int32,
            device=device,
        )
        base = link * 8
        v_pos.append(corners)
        v_nrm.append(torch.tensor([[-1.0, 0.0, 0.0]] * 8, device=device))
        # Distinct per-link colors for shading/orientation readout.
        hue = link / max(links - 1, 1)
        rgb = torch.tensor([0.15 + 0.75 * hue, 0.25 + 0.45 * (1 - hue), 0.90 - 0.55 * hue, -1.0], device=device)
        v_col.append(rgb.view(1, 4).expand(8, 4).contiguous())
        v_link.append(torch.full((8,), link, dtype=torch.int32, device=device))
        tris.append(box_tris + base)

    v_pos = torch.cat(v_pos)
    v_nrm = torch.cat(v_nrm)
    v_col = torch.cat(v_col)
    v_link = torch.cat(v_link)
    tris = torch.cat(tris)

    # Far constant sphere capsule → smooth background depth/RGB.
    p, s = 8, 64
    probes_pos = torch.zeros((p, 3), device=device)
    probes_rgb = torch.zeros((p, 6, s, s, 3), dtype=torch.uint8, device=device)
    # Face-dependent tint so capsule orientation is readable.
    face_colors = torch.tensor(
        [
            [40, 80, 160], [60, 120, 180], [50, 100, 150],
            [70, 90, 140], [45, 110, 170], [55, 95, 155],
        ],
        dtype=torch.uint8,
        device=device,
    )
    for face in range(6):
        probes_rgb[:, face] = face_colors[face]
    probes_rad = torch.full((p, 6, s, s), 400.0, device=device)

    poses = torch.zeros((1, links, 7), device=device)
    for link in range(links):
        angle = 0.12 * math.sin(0.55 * link)
        poses[0, link, 1] = 2.0 * math.sin(0.4 * link)
        poses[0, link, 5] = math.sin(0.5 * angle)
        poses[0, link, 6] = math.cos(0.5 * angle)

    # Identity-ish Euler camera at origin looking +X.
    cams = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], device=device)
    return (
        v_pos, v_nrm, v_col, v_link, tris,
        probes_pos, probes_rgb, probes_rad, poses, cams,
    ), (height, width)


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    finite = np.isfinite(depth)
    if not finite.any():
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    lo, hi = np.percentile(depth[finite], [2, 98])
    hi = max(hi, lo + 1e-3)
    norm = np.clip((depth - lo) / (hi - lo), 0, 1)
    r = np.clip(1.5 * norm - 0.2, 0, 1)
    g = np.clip(1.5 - abs(2 * norm - 1) * 1.2, 0, 1)
    b = np.clip(1.2 - 1.5 * norm, 0, 1)
    rgb = np.stack([r, g, b], axis=-1)
    rgb[~finite] = 0
    return (rgb * 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    sku, arch = resolve_hip_target(torch.cuda.get_device_name(0))
    os.environ.setdefault("CMAKE_HIP_ARCHITECTURES", arch)
    os.environ.setdefault("PYTORCH_ROCM_ARCH", arch)
    ensure_spatialrt_hip_lib()

    scene, (h, w) = make_preview_scene(args.height, args.width)
    ws = make_workspaces(torch, scene, h, w)
    out = torch.ops.spatialrt_hip.render_lightfield_rgbd_out_trusted(
        *scene, *ws, 1, 78.0, 0.98, 0
    )
    torch.cuda.synchronize()
    frame = out[0].float().cpu().numpy()
    rgb = np.clip(frame[..., :3], 0, 1)
    depth = frame[..., 3]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rgb_path = args.out_dir / "preview_rgb.png"
    depth_path = args.out_dir / "preview_depth.png"
    Image.fromarray((rgb * 255).astype(np.uint8)).save(rgb_path)
    Image.fromarray(colorize_depth(depth)).save(depth_path)

    # Also emit a 2x nearest upscale for easier PR viewing.
    Image.fromarray((rgb * 255).astype(np.uint8)).resize((w * 4, h * 4), Image.NEAREST).save(
        args.out_dir / "preview_rgb_x4.png"
    )
    Image.fromarray(colorize_depth(depth)).resize((w * 4, h * 4), Image.NEAREST).save(
        args.out_dir / "preview_depth_x4.png"
    )

    stats = {
        "device": torch.cuda.get_device_name(0),
        "sku": sku,
        "arch": arch,
        "resolution": [h, w],
        "rgb_min": [float(x) for x in rgb.min(axis=(0, 1))],
        "rgb_mean": [float(x) for x in rgb.mean(axis=(0, 1))],
        "rgb_max": [float(x) for x in rgb.max(axis=(0, 1))],
        "depth_min": float(np.nanmin(depth)),
        "depth_mean": float(np.nanmean(depth)),
        "depth_max": float(np.nanmax(depth)),
        "rgb_path": str(rgb_path),
        "depth_path": str(depth_path),
    }
    (args.out_dir / "preview_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
