#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mode-B HIP throughput probe matching PR #7's MI210 proxy recipe.

Default recipe: B1024 / 128x128 / 12-link box-chain proxy, 5 warmups,
20 CUDA/HIP event measurements, device-resident FP16 RGB-D.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rocm_hip" / "tests"))

import torch
from rocm_hip_fixture import resolve_hip_target
from rocm_hip import ensure_spatialrt_hip_lib


def make_12_link_proxy(torch_mod, n: int, height: int, width: int, *, device: str = "cuda"):
    """Simple articulated box-chain proxy: 12 links, 8 verts / 12 tris per link."""
    links = 12
    verts_per = 8
    tris_per = 12
    p, s = 16, 192

    # Unit box corners in cm, then offset along +X per link.
    corners = torch_mod.tensor(
        [
            [-8, -8, -8], [-8, -8, 8], [-8, 8, -8], [-8, 8, 8],
            [8, -8, -8], [8, -8, 8], [8, 8, -8], [8, 8, 8],
        ],
        dtype=torch_mod.float32,
        device=device,
    )
    box_tris = torch_mod.tensor(
        [
            [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
            [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
            [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
        ],
        dtype=torch_mod.int32,
        device=device,
    )
    v_pos = []
    v_nrm = []
    v_col = []
    v_link = []
    tris = []
    for link in range(links):
        offset = torch_mod.tensor([float(link * 18), 0.0, 0.0], device=device)
        base = link * verts_per
        v_pos.append(corners + offset)
        nrm = torch_mod.tensor([[1.0, 0.0, 0.0]] * verts_per, dtype=torch_mod.float32, device=device)
        col = torch_mod.tensor([[0.85, 0.25, 0.12, -1.0]] * verts_per, dtype=torch_mod.float32, device=device)
        v_nrm.append(nrm)
        v_col.append(col)
        v_link.append(torch_mod.full((verts_per,), link, dtype=torch_mod.int32, device=device))
        tris.append(box_tris + base)
    v_pos = torch_mod.cat(v_pos, dim=0)
    v_nrm = torch_mod.cat(v_nrm, dim=0)
    v_col = torch_mod.cat(v_col, dim=0)
    v_link = torch_mod.cat(v_link, dim=0)
    tris = torch_mod.cat(tris, dim=0)

    probes_pos = torch_mod.zeros((p, 3), dtype=torch_mod.float32, device=device)
    probes_rgb = (
        torch_mod.arange(p * 6 * s * s * 3, device=device)
        .remainder(191)
        .add(32)
        .to(torch_mod.uint8)
        .reshape(p, 6, s, s, 3)
    )
    probes_rad = torch_mod.full((p, 6, s, s), 220.0, dtype=torch_mod.float32, device=device)

    poses = torch_mod.zeros((n, links, 7), dtype=torch_mod.float32, device=device)
    # Pose layout: xyz (cm) + quat xyzw. Mild Z-rotation keeps the dynamic path hot.
    for link in range(links):
        angle = 0.08 * math.sin(0.35 * link)
        poses[:, link, 0] = float(link) * 0.5
        poses[:, link, 5] = math.sin(0.5 * angle)
        poses[:, link, 6] = math.cos(0.5 * angle)
    cams = torch_mod.zeros((n, 6), dtype=torch_mod.float32, device=device)
    cams[:, 0] = -40.0
    cams[:, 1] = torch_mod.arange(n, device=device, dtype=torch_mod.float32).remainder(31) * 0.05
    cams[:, 2] = 10.0
    cams[:, 4] = 8.0  # yaw
    return (v_pos, v_nrm, v_col, v_link, tris, probes_pos, probes_rgb, probes_rad, poses, cams), (height, width)


def make_workspaces(torch_mod, args, h: int, w: int):
    n, vertices = args[-1].shape[0], args[0].shape[0]
    tiles = n * ((w + 15) // 16) * ((h + 15) // 16)
    return (
        torch_mod.empty((n, h, w, 4), dtype=torch_mod.float16, device=args[0].device),
        torch_mod.empty((n * 80,), dtype=torch_mod.uint8, device=args[0].device),
        torch_mod.empty((n * vertices * 32,), dtype=torch_mod.uint8, device=args[0].device),
        torch_mod.empty((tiles,), dtype=torch_mod.int32, device=args[0].device),
        torch_mod.empty((tiles * 4096,), dtype=torch_mod.int32, device=args[0].device),
    )


def measure(batch: int, height: int, width: int, warmups: int, iters: int) -> dict:
    sku, arch = resolve_hip_target(torch.cuda.get_device_name(0))
    os.environ.setdefault("CMAKE_HIP_ARCHITECTURES", arch)
    os.environ.setdefault("PYTORCH_ROCM_ARCH", arch)
    os.environ.setdefault("SPATIALRT_HIP_QUALIFICATION", "0")
    ensure_spatialrt_hip_lib()

    args, (h, w) = make_12_link_proxy(torch, batch, height, width)
    ws = make_workspaces(torch, args, h, w)
    render = torch.ops.spatialrt_hip.render_lightfield_rgbd_out_trusted

    def once():
        return render(*args, *ws, 1, 78.0, 0.98, 0)

    for _ in range(warmups):
        once()
    torch.cuda.synchronize()

    times_ms = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()
    for _ in range(iters):
        start.record()
        out = once()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    mem_after = torch.cuda.memory_allocated()
    mem_peak = torch.cuda.max_memory_allocated()

    assert out.shape == (batch, height, width, 4)
    assert out.dtype == torch.float16
    assert torch.isfinite(out).all().item()

    median_ms = statistics.median(times_ms)
    mean_ms = statistics.mean(times_ms)
    fps = (batch * 1000.0) / median_ms
    return {
        "device": torch.cuda.get_device_name(0),
        "sku": sku,
        "arch": arch,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "batch": batch,
        "height": height,
        "width": width,
        "links": 12,
        "vertices": int(args[0].shape[0]),
        "triangles": int(args[4].shape[0]),
        "probes": 16,
        "probe_side": 192,
        "warmups": warmups,
        "iters": iters,
        "times_ms": [round(t, 4) for t in times_ms],
        "median_ms": round(median_ms, 4),
        "mean_ms": round(mean_ms, 4),
        "min_ms": round(min(times_ms), 4),
        "max_ms": round(max(times_ms), 4),
        "fps_median": round(fps, 1),
        "memory_allocated_before": mem_before,
        "memory_allocated_after": mem_after,
        "memory_allocated_peak": mem_peak,
        "out_finite": True,
        "out_rgb_mean": [round(float(x), 6) for x in out[..., :3].float().mean(dim=(0, 1, 2)).tolist()],
        "out_depth_mean": round(float(out[..., 3].float().mean().item()), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()
    if torch.version.hip is None:
        raise SystemExit("requires PyTorch ROCm")
    result = measure(args.batch, args.height, args.width, args.warmups, args.iters)
    print(json.dumps(result, indent=2))
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
