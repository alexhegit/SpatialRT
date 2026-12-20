#!/usr/bin/env python3
# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real UE5 capsule Mode-B parity A/B (PR tip vs stock 28400f3).

Evaluates >=16 off-probe 6-DoF views + a continuous probe-handoff trajectory
on real public UE5 capsules from xkqin/SpatialWorld:
  - capsules/robolab_and_wam/ue5_mansion_robolab_workcell_capsule.npz
  - capsules/aerial_3d_canyons/Canyon_S1_Financial.npz
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rocm_hip" / "tests"))

from rocm_hip import ensure_spatialrt_hip_lib
from rocm_hip_fixture import make_workspaces, resolve_hip_target

HF_BASE = "https://huggingface.co/datasets/xkqin/SpatialWorld/resolve/main"
CAPSULES = {
    "workcell": "capsules/robolab_and_wam/ue5_mansion_robolab_workcell_capsule.npz",
    "canyon": "capsules/aerial_3d_canyons/Canyon_S1_Financial.npz",
}


def ensure_capsule(cache_dir: Path, name: str) -> Path:
    rel = CAPSULES[name]
    dst = cache_dir / Path(rel).name
    if not dst.exists() or dst.stat().st_size < 1024:
        cache_dir.mkdir(parents=True, exist_ok=True)
        url = f"{HF_BASE}/{rel}"
        print(f"Downloading {url} -> {dst}", flush=True)
        urllib.request.urlretrieve(url, dst)
    return dst


def load_capsule_arrays(path: Path):
    data = np.load(path, allow_pickle=False)
    keys = set(data.files)
    pos_key = next(k for k in ("probes_pos_cm", "probes_pos", "probe_positions", "pos_cm") if k in keys)
    rgb_key = next(k for k in ("probes_rgb_u8", "probes_rgb", "probe_rgb", "rgb") if k in keys)
    rad_key = next(k for k in ("probes_rad_cm", "probes_rad", "probe_rad_cm", "rad_cm", "probes_depth_cm") if k in keys)
    pos = np.asarray(data[pos_key], dtype=np.float32)
    rgb = np.asarray(data[rgb_key], dtype=np.uint8)
    rad = np.asarray(data[rad_key], dtype=np.float32)
    return pos, rgb, rad


def build_cameras(probes_pos: np.ndarray, n_offprobe: int = 16, n_handoff: int = 16) -> np.ndarray:
    """Generate >=16 off-probe 6-DoF views + continuous probe-handoff trajectory."""
    P = probes_pos.shape[0]
    rng = np.random.default_rng(20261220)
    cams = []

    # 16 off-probe 6-DoF views: midpoints/perturbed positions between nearby probes
    for i in range(n_offprobe):
        p0 = probes_pos[i % P]
        # Find nearest neighbor probe != p0
        dists = np.linalg.norm(probes_pos - p0[None, :], axis=1)
        dists[i % P] = 1e9
        nn = int(np.argmin(dists))
        p1 = probes_pos[nn]
        alpha = float(rng.uniform(0.25, 0.75))
        pos = (1.0 - alpha) * p0 + alpha * p1
        jitter = rng.normal(0.0, 0.05 * max(float(dists[nn]), 20.0), size=3)
        pos = pos + jitter
        pitch = float(rng.uniform(-20.0, 20.0))
        yaw = float(rng.uniform(-180.0, 180.0))
        roll = float(rng.uniform(-8.0, 8.0))
        cams.append([pos[0], pos[1], pos[2], pitch, yaw, roll])

    # Continuous probe-handoff trajectory between two closest probes
    best_pair = (0, min(1, P - 1))
    best_d = 1e9
    for i in range(P):
        for j in range(i + 1, P):
            d = float(np.linalg.norm(probes_pos[i] - probes_pos[j]))
            if 10.0 < d < best_d:
                best_d = d
                best_pair = (i, j)
    pa, pb = probes_pos[best_pair[0]], probes_pos[best_pair[1]]
    direction = pb - pa
    yaw0 = math.degrees(math.atan2(float(direction[1]), float(direction[0])))
    for k in range(n_handoff):
        t = k / max(n_handoff - 1, 1)
        pos = (1.0 - t) * pa + t * pb
        cams.append([pos[0], pos[1], pos[2], -5.0 + 10.0 * t, yaw0 + 15.0 * math.sin(math.pi * t), 0.0])

    return np.asarray(cams, dtype=np.float32)


def render_capsule(pos: np.ndarray, rgb: np.ndarray, rad: np.ndarray, cams: np.ndarray, h: int, w: int) -> np.ndarray:
    device = torch.device("cuda")
    empty = (
        torch.empty((0, 3), dtype=torch.float32, device=device),
        torch.empty((0, 3), dtype=torch.float32, device=device),
        torch.empty((0, 4), dtype=torch.float32, device=device),
        torch.empty((0,), dtype=torch.int32, device=device),
        torch.empty((0, 3), dtype=torch.int32, device=device),
    )
    probes_pos = torch.from_numpy(pos).to(device=device, dtype=torch.float32).contiguous()
    probes_rgb = torch.from_numpy(rgb).to(device=device, dtype=torch.uint8).contiguous()
    probes_rad = torch.from_numpy(rad).to(device=device, dtype=torch.float32).contiguous()
    poses = torch.empty((cams.shape[0], 0, 7), dtype=torch.float32, device=device)
    cams_t = torch.from_numpy(cams).to(device=device, dtype=torch.float32).contiguous()
    scene = (*empty, probes_pos, probes_rgb, probes_rad, poses, cams_t)
    ws = make_workspaces(torch, scene, h, w)
    out = torch.ops.spatialrt_hip.render_lightfield_rgbd_out_trusted(
        *scene, *ws, 1, 78.0, 0.98, 0
    )
    torch.cuda.synchronize()
    return out.detach().float().cpu().numpy()


def compute_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    # a, b: [N, H, W, 4], RGB in [0, 1], depth in meters
    rgb_a = np.clip(a[..., :3], 0.0, 1.0)
    rgb_b = np.clip(b[..., :3], 0.0, 1.0)
    d_a = a[..., 3]
    d_b = b[..., 3]

    per_view_psnr = []
    for i in range(a.shape[0]):
        mse_i = float(np.mean((rgb_a[i] - rgb_b[i]) ** 2))
        per_view_psnr.append(99.0 if mse_i < 1e-12 else 10.0 * math.log10(1.0 / mse_i))

    rgb_abs_u8 = np.abs(rgb_a - rgb_b) * 255.0
    within_2 = float(np.mean(np.all(rgb_abs_u8 <= 2.0, axis=-1)) * 100.0)
    d_abs_mm = np.abs(d_a - d_b) * 1000.0

    return {
        "num_views": int(a.shape[0]),
        "mean_rgb_psnr_db": round(float(np.mean(per_view_psnr)), 3),
        "min_rgb_psnr_db": round(float(np.min(per_view_psnr)), 3),
        "depth_mae_mm": round(float(np.mean(d_abs_mm)), 3),
        "depth_p99_mm": round(float(np.percentile(d_abs_mm, 99)), 3),
        "pct_pixels_within_2_u8": round(within_2, 3),
    }


def save_side_by_side(a: np.ndarray, b: np.ndarray, out_png: Path, title: str) -> None:
    # Pick 4 representative views (2 off-probe + 2 handoff)
    idxs = [0, 5, 16, 24]
    rows = []
    for idx in idxs:
        if idx >= a.shape[0]:
            continue
        im_b = Image.fromarray((np.clip(b[idx, ..., :3], 0, 1) * 255).astype(np.uint8)).resize((256, 256), Image.NEAREST)
        im_a = Image.fromarray((np.clip(a[idx, ..., :3], 0, 1) * 255).astype(np.uint8)).resize((256, 256), Image.NEAREST)
        diff = np.clip(np.abs(a[idx, ..., :3] - b[idx, ..., :3]) * 10.0, 0, 1)
        im_d = Image.fromarray((diff * 255).astype(np.uint8)).resize((256, 256), Image.NEAREST)
        row = Image.new("RGB", (256 * 3 + 16, 256), (18, 20, 26))
        row.paste(im_b, (0, 0))
        row.paste(im_a, (256 + 8, 0))
        row.paste(im_d, (512 + 16, 0))
        rows.append(row)
    board = Image.new("RGB", (256 * 3 + 16, 36 + len(rows) * (256 + 8)), (18, 20, 26))
    ImageDraw.Draw(board).text((10, 10), f"{title}  |  Left: stock 28400f3   Mid: PR tip   Right: |diff|x10", fill=(235, 235, 240))
    for r_i, row in enumerate(rows):
        board.paste(row, (0, 36 + r_i * (256 + 8)))
    board.save(out_png, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dump", "compare"], required=True)
    parser.add_argument("--tag", type=str, default="pr_tip")
    parser.add_argument("--ref-tag", type=str, default="stock28400f3")
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/spatialrt_ue5_capsules"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "dump":
        sku, arch = resolve_hip_target(torch.cuda.get_device_name(0))
        os.environ.setdefault("CMAKE_HIP_ARCHITECTURES", arch)
        os.environ.setdefault("PYTORCH_ROCM_ARCH", arch)
        ensure_spatialrt_hip_lib()
        for name in ("workcell", "canyon"):
            cap_path = ensure_capsule(args.cache_dir, name)
            pos, rgb, rad = load_capsule_arrays(cap_path)
            cams = build_cameras(pos, n_offprobe=16, n_handoff=16)
            frames = render_capsule(pos, rgb, rad, cams, args.height, args.width)
            np.save(args.out_dir / f"{args.tag}_{name}_rgbd.npy", frames.astype(np.float16))
            print(f"[{args.tag}] {name}: P={pos.shape[0]} S={rad.shape[2]} views={frames.shape[0]}", flush=True)
    else:
        report = {}
        for name in ("workcell", "canyon"):
            a = np.load(args.out_dir / f"{args.tag}_{name}_rgbd.npy").astype(np.float32)
            b = np.load(args.out_dir / f"{args.ref_tag}_{name}_rgbd.npy").astype(np.float32)
            off = compute_metrics(a[:16], b[:16])
            ho = compute_metrics(a[16:], b[16:])
            all_m = compute_metrics(a, b)
            report[name] = {"offprobe_16": off, "handoff_16": ho, "all_32": all_m}
            save_side_by_side(a, b, args.out_dir / f"ue5_{name}_side_by_side.png", f"UE5 {name}")
        (args.out_dir / "ue5_parity_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
