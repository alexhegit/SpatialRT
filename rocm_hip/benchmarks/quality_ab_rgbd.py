#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mode-B RGB-D quality dump: constant preview + textured capsule (exposes NN vs bilin)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rocm_hip" / "tests"))

from rocm_hip import ensure_spatialrt_hip_lib
from rocm_hip_fixture import make_workspaces, resolve_hip_target
from render_preview_rgbd import make_preview_scene  # noqa: E402


def make_textured_scene(height: int, width: int):
    """Same geometry as preview, but spatially varying capsule RGB/depth."""
    scene, hw = make_preview_scene(height, width)
    (
        v_pos, v_nrm, v_col, v_link, tris,
        probes_pos, probes_rgb, probes_rad, poses, cams,
    ) = scene
    p, _, s, _, _ = probes_rgb.shape
    yy, xx = torch.meshgrid(
        torch.linspace(0, 1, s, device=probes_rgb.device),
        torch.linspace(0, 1, s, device=probes_rgb.device),
        indexing="ij",
    )
    for face in range(6):
        r = (40 + 180 * xx + 20 * face).clamp(0, 255).to(torch.uint8)
        g = (30 + 160 * yy + 10 * (5 - face)).clamp(0, 255).to(torch.uint8)
        b = (50 + 100 * ((xx + yy) * 0.5) + 15 * face).clamp(0, 255).to(torch.uint8)
        probes_rgb[:, face, :, :, 0] = r
        probes_rgb[:, face, :, :, 1] = g
        probes_rgb[:, face, :, :, 2] = b
        probes_rad[:, face] = 350.0 + 80.0 * xx + 40.0 * yy + 5.0 * face
    return (
        v_pos, v_nrm, v_col, v_link, tris,
        probes_pos, probes_rgb, probes_rad, poses, cams,
    ), hw


def render_frame(scene, h, w):
    ws = make_workspaces(torch, scene, h, w)
    out = torch.ops.spatialrt_hip.render_lightfield_rgbd_out_trusted(
        *scene, *ws, 1, 78.0, 0.98, 0
    )
    torch.cuda.synchronize()
    return out[0].detach().float().cpu().numpy()


def summarize(frame: np.ndarray) -> dict:
    rgb = frame[..., :3]
    depth = frame[..., 3]
    return {
        "rgb_min": [float(x) for x in rgb.min(axis=(0, 1))],
        "rgb_mean": [float(x) for x in rgb.mean(axis=(0, 1))],
        "rgb_max": [float(x) for x in rgb.max(axis=(0, 1))],
        "depth_min": float(np.nanmin(depth)),
        "depth_mean": float(np.nanmean(depth)),
        "depth_max": float(np.nanmax(depth)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    sku, arch = resolve_hip_target(torch.cuda.get_device_name(0))
    os.environ.setdefault("CMAKE_HIP_ARCHITECTURES", arch)
    os.environ.setdefault("PYTORCH_ROCM_ARCH", arch)
    lib = ensure_spatialrt_hip_lib()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "tag": args.tag,
        "device": torch.cuda.get_device_name(0),
        "sku": sku,
        "arch": arch,
        "lib": str(lib),
        "resolution": [args.height, args.width],
    }

    for name, maker in (
        ("preview", make_preview_scene),
        ("textured", make_textured_scene),
    ):
        scene, (h, w) = maker(args.height, args.width)
        frame = render_frame(scene, h, w)
        np.save(args.out_dir / f"{args.tag}_{name}_rgbd.npy", frame.astype(np.float16))
        report[name] = summarize(frame)

    (args.out_dir / f"{args.tag}_stats.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
