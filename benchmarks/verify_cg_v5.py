# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check CG-Pro v5 against NVIDIA GL with the same viewport, UV rows and CCW mesh."""

import numpy as np
import torch

from benchmarks.cg_opengl_oracle import OpenGL45Oracle, build_opengl_view_proj
from spatialrt import DynamicMeshRegistry, GBufferSplitSpaceSensor, RasterOptions


def main():
    w, h = 161, 129  # partial tiles on both axes
    gl = OpenGL45Oracle(w, h)
    print(gl.renderer_name, gl.gl_version)
    view, proj = build_opengl_view_proj(
        np.zeros(3), np.array([1., 0., 0.]), np.array([0., -1., 0.]), np.array([0., 0., 1.]),
        w, h, w/2, w/2, h/2, near_m=0.012, far_m=250.,
    )
    bg = np.zeros((1, h, w, 3), np.uint8)
    cam = torch.zeros((1, 6), device="cuda")
    poses = torch.zeros((1, 1, 7), device="cuda")
    poses[..., 6] = 1.
    texture = np.random.default_rng(97).integers(0, 256, (2, 5, 7, 4), dtype=np.uint8)
    gl.upload_texture_array(texture, filter_linear=False)
    xy = np.array([[12.5, 112.5], [144.5, 99.5], [75.5, 8.5]])
    uv = np.array([[-0.13, 0.21], [1.28, 0.07], [0.26, 1.15]], np.float32)
    faces = np.array([[0, 1, 2]], np.int32)
    failures = []
    try:
        for label, depths, textured, cull, reverse in [
            ("flat", [1., 1., 1.], False, 0, False),
            ("uv", [1., 2., 1.5], True, 0, False),
            ("near-quad", [.006, .024, .018], False, 0, False),
            ("near-uv", [.006, .024, .018], True, 0, False),
            ("near-two-out", [.006, .009, .024], True, 0, False),
            ("front", [1., 1., 1.], False, 1, False),
            ("back", [1., 1., 1.], False, 1, True),
            ("front-cull", [1., 1., 1.], False, 2, False),
            ("back-uv", [1., 2., 1.5], True, 2, True),
        ]:
            verts = np.column_stack((depths, ((w/2 - xy[:, 0]) * depths) / (w/2),
                                     ((h/2 - xy[:, 1]) * depths) / (w/2))).astype(np.float32)
            tri = faces[:, ::-1].copy() if reverse else faces
            colors = np.ones((3, 3), np.float32) if textured else np.full((3, 3), [0.82, 0.84, 0.88], np.float32)
            gl.upload_mesh(verts, tri, colors, uv, np.ones(3))
            ref = gl.render_one(view, proj, clear_depth_m=25., cull_mode=cull, use_tex=textured)
            reg = DynamicMeshRegistry()
            kwargs = {}
            if textured:
                reg.add_texture(texture[0])
                kwargs.update(vertex_uvs=uv, texture_layer=reg.add_texture(texture[1]))
            reg.add_link_mesh(verts, tri, roughness=-0.5, **kwargs)
            s = GBufferSplitSpaceSensor(reg, bg, np.full(bg.shape[:3], 2500., np.float32), 1,
                                        fov_deg=90., raster=RasterOptions(fill="gl", cull_mode=cull, linear=False))
            out = s.render(poses, cam)[0].cpu().numpy()
            rgb = s.render(poses, cam, rgbd=False)[0].cpu().numpy()
            s.check_raster_guard()
            hits = ref[..., 3] < 25.
            mask_diff = np.count_nonzero(hits != (out[..., 3] < 25.))
            depth_diff = np.count_nonzero(ref[..., 3].astype(np.float16) != out[..., 3])
            depth_error = np.abs(ref[..., 3] - out[..., 3]).max()
            rgb_diff = np.any(np.rint(ref[..., :3]*255) != rgb, axis=-1).sum()
            print(f"{label:14} hits={hits.sum()} mask_diff={mask_diff} depth_f16_diff={depth_diff} "
                  f"max_mm={depth_error*1000:.6f} rgb8_diff={rgb_diff}")
            if mask_diff or rgb_diff or not np.allclose(ref[..., 3], out[..., 3], rtol=0.00051, atol=1e-7):
                failures.append(label)
    finally:
        gl.close()
    if failures:
        raise AssertionError(f"OpenGL parity failures: {failures}")


if __name__ == "__main__":
    main()
