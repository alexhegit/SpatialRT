# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adversarial CUDA checks for opt-in v5. No display or OpenGL required."""

from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from spatialrt import (
    DynamicMeshRegistry, GBufferSplitSpaceSensor, RasterOptions, SplitSpaceCameraCfg, SplitSpaceSensor,
)


def poses(n):
    out = torch.zeros((1, n, 7), device="cuda")
    out[..., 6] = 1.
    return out


def quad(size=2.0, z=1.0):
    return np.array([[z, size, -size], [z, -size, -size], [z, -size, size], [z, size, size]], np.float32)


FACES = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
UV = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)


def gbuffer(reg, size, raster=None):
    bg = np.zeros((1, size, size, 3), np.uint8)
    return GBufferSplitSpaceSensor(reg, bg, np.full(bg.shape[:3], 2500, np.float32), 1,
                                   fov_deg=90., raster=raster)


def check_bins(cam):
    reg = DynamicMeshRegistry()
    for z in (2., 1., 1.):
        reg.add_link_mesh(quad(3., z), FACES, (z/2, 0., 1. if reg.num_links == 1 else 0.), -1.)
    s = gbuffer(reg, 145, RasterOptions())
    s._v5.opt.queue_capacity = 1
    first = s.render(poses(3), cam).clone()
    assert s._v5.count.item() == 6
    assert torch.all(first[..., 3] == 1) and torch.all(first[..., 2] == 1)
    s._v5.opt.queue_capacity = 0
    assert torch.equal(first, s.render(poses(3), cam))
    s._max_tile_tris = 1
    assert torch.equal(first, s.render(poses(3), cam))
    s.check_raster_guard()

    reg = DynamicMeshRegistry()
    reg.add_link_mesh(quad(3., 2.), np.repeat(FACES[:1], 4097, axis=0))
    reg.add_link_mesh(quad(), FACES, (0., 1., 0.), -1.)
    s = gbuffer(reg, 16, RasterOptions())
    assert s._v5.opt.queue_capacity == 0
    assert torch.all(s.render(poses(2), cam)[..., 1] == 1)
    assert s.tile_counts.max() > 4096

    reg = DynamicMeshRegistry()
    reg.add_link_mesh(quad(150000.), FACES[:1], roughness=-1.)
    s = gbuffer(reg, 16, RasterOptions())
    # The diagonal spans 614.4 million subpixels. Its tile-local slopes require int64.
    wide = s.render(poses(1), cam)[0, ..., 3].cpu().numpy()
    np.testing.assert_array_equal(wide == 1., np.indices((16, 16)).sum(axis=0) >= 15)
    s.check_raster_guard()
    s.v_pos[:, 1:].mul_(2)
    s.render(poses(1), cam)
    with np.testing.assert_raises(OverflowError):
        s.check_raster_guard()

    for fill in ("gl", "d3d"):
        reg = DynamicMeshRegistry()
        reg.add_link_mesh(quad(7.5/8), FACES, roughness=-1.)
        s = gbuffer(reg, 16, RasterOptions(fill=fill))
        hit = s.render(poses(1), cam)[0, ..., 3].cpu().numpy() == 1.
        expected = np.zeros_like(hit)
        start = int(fill == "gl")
        expected[start:start+15, :15] = True
        np.testing.assert_array_equal(hit, expected)
    print("PASS queue saturation, tile overflow, exact ties, int64 mask, guard, GL/D3D ownership")


def check_probes(cam, path):
    def sensor(depths, colors, mode="cluster", reg=None):
        n = len(depths)
        np.savez(path, probes_pos_cm=np.zeros((n, 3), np.float32),
                 probes_rgb_u8=np.broadcast_to(np.asarray(colors, np.uint8).reshape(n, 1, 1, 1, 3), (n, 6, 4, 4, 3)),
                 probes_rad_cm=np.broadcast_to(np.asarray(depths, np.float32)[:, None, None, None], (n, 6, 4, 4)))
        cfg = SplitSpaceCameraCfg(path, width=17, height=17, fov_deg=90.)
        return SplitSpaceSensor(cfg, 1, dynamic_meshes=reg, raster=RasterOptions(probe=mode))

    colors = {100: [255, 0, 0], 107: [0, 255, 0], 114: [0, 0, 255]}
    for depths in permutations(colors):
        for mode in ("nearest", "cluster"):
            s = sensor(depths, [colors[d] for d in depths], mode)
            for legacy in (False, True):
                if legacy:
                    s._rgb_texture = 0
                pixel = s.render_raw_cuda(cam, None, rgbd=True)[0, 8, 8].float().cpu().numpy()
                assert pixel[2] == 0 and pixel[0] > 0 and (pixel[1] > 0) == (mode == "cluster")
                assert pixel[3] in (1., float(np.float16(1.07)))
    rgb = np.zeros((1, 6, 4, 4, 3), np.uint8)
    rgb[..., :2, 0], rgb[..., 2:, 2] = 255, 255
    depth = np.where(rgb[..., 0], 100., 400.).astype(np.float32)
    np.savez(path, probes_pos_cm=np.zeros((1, 3), np.float32), probes_rgb_u8=rgb, probes_rad_cm=depth)
    cfg = SplitSpaceCameraCfg(path, width=17, height=17, fov_deg=90.)
    s = SplitSpaceSensor(cfg, 1, raster=RasterOptions())
    for legacy in (False, True):
        if legacy:
            s._rgb_texture = 0
        row = s.render_raw_cuda(cam, None, rgbd=True)[0, 8].float().cpu().numpy()
        assert np.all(row[:8, 0] == 1.) and np.all(row[8:, 2] == 1.)
    print("PASS all six depth orders, both probe modes, layered and raw fallback silhouette gates")

    reg = DynamicMeshRegistry()
    img = np.full((3, 5, 3), [128, 64, 32], np.uint8)
    reg.add_link_mesh(quad(), FACES, roughness=-1., vertex_uvs=UV, texture_image=img)
    s = SplitSpaceSensor(cfg, 1, dynamic_meshes=reg)
    shared = s.export_shared_tensors()
    other = SplitSpaceSensor(cfg, 1, shared_scene_tensors=shared)
    assert other._v5.texture is s._v5.texture
    with torch.cuda.stream(torch.cuda.Stream()):
        got = other.render_raw_cuda(cam, poses(1), rgbd=False)[0, 8, 8].cpu().numpy()
    np.testing.assert_array_equal(got, img[0, 0])
    reg = DynamicMeshRegistry()
    reg.add_link_mesh(quad(), FACES, vertex_uvs=UV, texture_image=img, cull_mode=1)
    lit = [gbuffer(reg, 16, RasterOptions(shade=m)).render(poses(1), cam).clone() for m in ("compat", "ggx")]
    assert all(torch.isfinite(v).all() and torch.all(v[..., 3] == 1) for v in lit)
    assert not torch.equal(*lit)
    print("PASS shared cross-stream texture, default white tint, lit compat/GGX, automatic selection")

    # A converged primary alone must never suppress a weak, closer seed.
    for weak_index in (1, 2):
        n = weak_index + 1
        pos = np.zeros((n, 3), np.float32)
        pos[-1, 0] = -200.
        rad = np.full((n, 6, 8, 8), 500., np.float32)
        rad[-1] = 300.
        col = np.zeros((*rad.shape, 3), np.uint8)
        col[:-1, ..., 2] = 255
        col[-1, ..., 0] = 255
        np.savez(path, probes_pos_cm=pos, probes_rgb_u8=col, probes_rad_cm=rad)
        for mode in ("cluster", "nearest"):
            weak = SplitSpaceSensor(cfg, 1, raster=RasterOptions(probe=mode))
            center = weak.render_raw_cuda(cam, None, rgbd=True)[0, 8, 8].cpu().numpy()
            np.testing.assert_array_equal(center, [1., 0., 0., 1.])
    print("PASS weak second/third foreground probes in cluster and nearest")


if __name__ == "__main__":
    camera = torch.zeros((1, 6), device="cuda")
    check_bins(camera)
    with TemporaryDirectory() as directory:
        check_probes(camera, Path(directory) / "probes.npz")
