# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic generated P16/S192 Mode-B fixture (no binary payload)."""

from __future__ import annotations

# Qualified Instinct SKUs for the standalone Mode-B HIP backend.
# Device marketing names are matched as substrings of torch.cuda.get_device_name.
# Longer/more-specific tags first so e.g. MI210 is not shadowed by MI200.
HIP_QUALIFIED_DEVICES = (
    ("MI210", "gfx90a"),
    ("MI200", "gfx90a"),
    ("MI250", "gfx90a"),
    ("MI300X", "gfx942"),
    ("MI300", "gfx942"),
)


def resolve_hip_target(device_name: str) -> tuple[str, str]:
    """Return (sku_tag, hip_arch) for a qualified ROCm device name."""
    for sku, arch in HIP_QUALIFIED_DEVICES:
        if sku in device_name:
            return sku, arch
    supported = ", ".join(sku for sku, _ in HIP_QUALIFIED_DEVICES)
    raise RuntimeError(
        f"unsupported ROCm device for HIP qualification: {device_name!r}; "
        f"expected one of: {supported}"
    )


def make_fixture(torch, n: int, *, device: str = "cuda"):
    p, s, h, w, links = 16, 192, 16, 16, 1
    v_pos = torch.tensor([[120, -55, -55], [120, 55, -55], [120, 0, 55]],
                         dtype=torch.float32, device=device)
    v_nrm = torch.tensor([[-1, 0, 0]] * 3, dtype=torch.float32, device=device)
    v_col = torch.tensor([[1, 0.1, 0.05, -1]] * 3,
                         dtype=torch.float32, device=device)
    v_link = torch.zeros(3, dtype=torch.int32, device=device)
    tris = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
    probes_pos = torch.zeros((p, 3), dtype=torch.float32, device=device)
    # Generate directly on device; this replaces a roughly 24 MiB binary fixture.
    probes_rgb = (torch.arange(p * 6 * s * s * 3, device=device)
                  .remainder(191).add(32).to(torch.uint8)
                  .reshape(p, 6, s, s, 3))
    probes_rad = torch.full((p, 6, s, s), 200.0,
                            dtype=torch.float32, device=device)
    poses = torch.zeros((n, links, 7), dtype=torch.float32, device=device)
    poses[..., 6] = 1.0
    cams = torch.zeros((n, 6), dtype=torch.float32, device=device)
    cams[:, 1] = torch.arange(n, device=device, dtype=torch.float32).remainder(17) * 0.01
    return (v_pos, v_nrm, v_col, v_link, tris, probes_pos, probes_rgb,
            probes_rad, poses, cams), (h, w)


def make_workspaces(torch, args, h: int, w: int):
    n, vertices = args[-1].shape[0], args[0].shape[0]
    tiles = n * ((w + 15) // 16) * ((h + 15) // 16)
    return (
        torch.empty((n, h, w, 4), dtype=torch.float16, device=args[0].device),
        torch.empty((n * 80,), dtype=torch.uint8, device=args[0].device),
        torch.empty((n * vertices * 32,), dtype=torch.uint8, device=args[0].device),
        torch.empty((tiles,), dtype=torch.int32, device=args[0].device),
        torch.empty((tiles * 4096,), dtype=torch.int32, device=args[0].device),
    )
