# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for broadcast/per-world `env_origins`, multi-camera chunking, and strict shape validation."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from spatialrt.ops.metal import MetalSplitSpaceSensor
from spatialrt.ops.splitspace import (
    DynamicMeshRegistry,
    GBufferSplitSpaceSensor,
    SplitSpaceCameraCfg,
    SplitSpaceSensor,
    _CameraDataCompat,
    _load_spatialrt_cuda_lib,
    _resolve_chunk_step,
)
from spatialrt.ops.visual_dr import VisualDRCfg, VisualDRController


def _make_test_capsule(path: Path, depth_cm: float = 800.0) -> Path:
    p_pos = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    p_rgb = np.tile(np.array([40, 90, 180], dtype=np.uint8), (1, 6, 8, 8, 1))
    p_rad = np.full((1, 6, 8, 8), depth_cm, dtype=np.float32)
    np.savez(path, probes_pos_m=p_pos, probes_rgb_u8=p_rgb, probes_rad_cm=p_rad)
    return path


def _make_three_link_registry() -> DynamicMeshRegistry:
    reg = DynamicMeshRegistry()
    reg.add_box_link((0.80, 0.80, 0.80), color_rgb=(0.95, 0.12, 0.10), name="target_box")
    reg.add_box_link((0.18, 0.18, 0.18), color_rgb=(0.12, 0.90, 0.18), name="side_box_l")
    reg.add_box_link((0.18, 0.18, 0.18), color_rgb=(0.90, 0.85, 0.12), name="side_box_r")
    return reg


def _make_cpu_helper_stub(cams_per_world: int = 1, convention: str = "ros") -> SplitSpaceSensor:
    sensor = object.__new__(SplitSpaceSensor)
    sensor.cams_per_world = cams_per_world
    sensor.num_envs = 256
    sensor.visual_dr = None
    sensor._offset_pos = torch.tensor([[0.15, -0.05, 0.08]], dtype=torch.float32)
    oq = torch.tensor([0.9961947, 0.0, 0.08715574, 0.0], dtype=torch.float32)
    sensor._offset_quat = (oq / torch.linalg.norm(oq)).view(1, 4)
    if convention == "opengl":
        sensor._basis_fwd = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32)
        sensor._basis_rgt = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        sensor._basis_up = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)
    else:
        sensor._basis_fwd = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        sensor._basis_rgt = torch.tensor([[0.0, -1.0, 0.0]], dtype=torch.float32)
        sensor._basis_up = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
    sensor.data = _CameraDataCompat(
        output={},
        pos_w=torch.zeros((1, 3), dtype=torch.float32),
        quat_w_ros=torch.zeros((1, 4), dtype=torch.float32),
    )
    return sensor


def _random_quats(n: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    q = torch.randn((n, 4), generator=gen, dtype=torch.float32)
    q[:, 0] = q[:, 0].abs() + 0.5
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    return q.to(device=device)


class TestEnvOriginsCPU(unittest.TestCase):
    def test_convert_rh_links_1d_and_singleton_with_three_links(self) -> None:
        """Bug #1: 1D (3,) env_origins must not unsqueeze into (3, 1) and broadcast along L=3."""
        gen = torch.Generator().manual_seed(101)
        n_worlds, n_links = 5, 3
        links_local = torch.zeros((n_worlds, n_links, 7), dtype=torch.float32)
        links_local[:, :, :3] = torch.randn((n_worlds, n_links, 3), generator=gen)
        links_local[:, :, 3:7] = _random_quats(n_worlds * n_links, gen, torch.device("cpu")).view(n_worlds, n_links, 4)

        orig_1d = torch.tensor([12.5, -7.25, 3.75], dtype=torch.float32)
        links_world = links_local.clone()
        links_world[:, :, :3] += orig_1d.view(1, 1, 3)

        ref = SplitSpaceSensor.convert_rh_links_to_cuda(links_local, None)
        out_1d = SplitSpaceSensor.convert_rh_links_to_cuda(links_world, orig_1d)
        out_s1 = SplitSpaceSensor.convert_rh_links_to_cuda(links_world, orig_1d.view(1, 3))
        out_w = SplitSpaceSensor.convert_rh_links_to_cuda(links_world, orig_1d.view(1, 3).repeat(n_worlds, 1))

        torch.testing.assert_close(out_1d, ref, rtol=0.0, atol=1e-4)
        torch.testing.assert_close(out_s1, ref, rtol=0.0, atol=1e-4)
        torch.testing.assert_close(out_w, ref, rtol=0.0, atol=1e-4)

        with self.assertRaises(ValueError):
            SplitSpaceSensor.convert_rh_links_to_cuda(links_world, torch.zeros((2, 3)))
        with self.assertRaises(ValueError):
            SplitSpaceSensor.convert_rh_links_to_cuda(links_world, torch.zeros((4,)))
        with self.assertRaises(ValueError):
            SplitSpaceSensor.convert_rh_links_to_cuda(torch.zeros((n_worlds, n_links, 6)), orig_1d)

    def test_convert_rh_cam_broadcast_per_world_partial_and_strided(self) -> None:
        gen = torch.Generator().manual_seed(202)
        for n_cams, k_cams in ((1, 4), (4, 2), (5, 2), (7, 3), (12, 4)):
            n_worlds = (n_cams + k_cams - 1) // k_cams
            sensor = _make_cpu_helper_stub(cams_per_world=k_cams)

            pos_local = torch.randn((n_cams, 3), generator=gen)
            quat = _random_quats(n_cams, gen, torch.device("cpu"))
            origins_w = torch.randn((n_worlds, 3), generator=gen) * 50.0
            origins_c = origins_w.repeat_interleave(k_cams, dim=0)[:n_cams].contiguous()
            pos_world = pos_local + origins_c

            ref_local = sensor.convert_rh_cam_to_cuda_deg(pos_local, quat, None)
            ref_cam = sensor.convert_rh_cam_to_cuda_deg(pos_world, quat, origins_c)
            ref_pos_w = sensor.data.pos_w.clone()

            # Per-world [W, 3] origins (exact & partial worlds)
            out_world = sensor.convert_rh_cam_to_cuda_deg(pos_world, quat, origins_w)
            torch.testing.assert_close(out_world, ref_cam, rtol=0.0, atol=1e-4)
            torch.testing.assert_close(out_world, ref_local, rtol=0.0, atol=1e-3)
            torch.testing.assert_close(sensor.data.pos_w, ref_pos_w, rtol=0.0, atol=1e-4)

            # Strided padded base_pos_w & origins_w with non-zero storage offsets
            padded_pos = torch.full((n_cams + 2, 7), float("nan"), dtype=torch.float32)
            padded_pos[1 : 1 + n_cams, 2:5] = pos_world
            padded_orig = torch.full((n_worlds + 2, 5), float("nan"), dtype=torch.float32)
            padded_orig[1 : 1 + n_worlds, 1:4] = origins_w
            out_strided = sensor.convert_rh_cam_to_cuda_deg(
                padded_pos[1 : 1 + n_cams, 2:5], quat, padded_orig[1 : 1 + n_worlds, 1:4]
            )
            torch.testing.assert_close(out_strided, ref_cam, rtol=0.0, atol=1e-4)

            # Broadcast singleton origins & singleton base_pos_w / base_quat_wxyz
            single_orig = origins_w[0]
            pos_w_single_orig = pos_local + single_orig.view(1, 3)
            ref_single_orig = sensor.convert_rh_cam_to_cuda_deg(
                pos_w_single_orig, quat, single_orig.view(1, 3).repeat(n_cams, 1)
            )
            for eo_variant in (single_orig, single_orig.view(1, 3), single_orig.view(1, 3).expand(n_cams, 3)):
                out_b = sensor.convert_rh_cam_to_cuda_deg(pos_w_single_orig, quat, eo_variant)
                torch.testing.assert_close(out_b, ref_single_orig, rtol=0.0, atol=1e-4)

            # Singleton base_pos_w with N-row base_quat_wxyz and per-world origins
            bp_one = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32)
            ref_bp1 = sensor.convert_rh_cam_to_cuda_deg(bp_one.view(1, 3).repeat(n_cams, 1), quat, origins_c)
            out_bp1_1d = sensor.convert_rh_cam_to_cuda_deg(bp_one, quat, origins_w)
            out_bp1_2d = sensor.convert_rh_cam_to_cuda_deg(bp_one.view(1, 3), quat, origins_w)
            torch.testing.assert_close(out_bp1_1d, ref_bp1, rtol=0.0, atol=1e-4)
            torch.testing.assert_close(out_bp1_2d, ref_bp1, rtol=0.0, atol=1e-4)

            # N-row base_pos_w with singleton base_quat_wxyz
            bq_one = quat[0]
            ref_bq1 = sensor.convert_rh_cam_to_cuda_deg(pos_world, bq_one.view(1, 4).repeat(n_cams, 1), origins_c)
            out_bq1_1d = sensor.convert_rh_cam_to_cuda_deg(pos_world, bq_one, origins_w)
            out_bq1_2d = sensor.convert_rh_cam_to_cuda_deg(pos_world, bq_one.view(1, 4), origins_w)
            torch.testing.assert_close(out_bq1_1d, ref_bq1, rtol=0.0, atol=1e-4)
            torch.testing.assert_close(out_bq1_2d, ref_bq1, rtol=0.0, atol=1e-4)

            # Differentiable autograd parity for per-world [W, 3] origins (full & partial worlds)
            pw_g1 = pos_world.detach().clone().requires_grad_(True)
            ow_g1 = origins_w.detach().clone().requires_grad_(True)
            deg_g1 = sensor.convert_rh_cam_to_cuda_deg(pw_g1, quat, ow_g1)
            (deg_g1.sum() + sensor.data.pos_w.sum()).backward()

            pw_g2 = pos_world.detach().clone().requires_grad_(True)
            ow_g2 = origins_w.detach().clone().requires_grad_(True)
            oc_g2 = ow_g2.repeat_interleave(k_cams, dim=0)[:n_cams]
            deg_g2 = sensor.convert_rh_cam_to_cuda_deg(pw_g2, quat, oc_g2)
            (deg_g2.sum() + sensor.data.pos_w.sum()).backward()

            torch.testing.assert_close(deg_g1, deg_g2, rtol=0.0, atol=1e-4)
            torch.testing.assert_close(pw_g1.grad, pw_g2.grad, rtol=0.0, atol=1e-4)
            torch.testing.assert_close(ow_g1.grad, ow_g2.grad, rtol=0.0, atol=1e-4)

    def test_metal_isaac_states_origin_dispatch_without_macos(self) -> None:
        """Validates MetalSplitSpaceSensor.render_from_isaac_states origin routing across all layouts on any OS."""
        gen = torch.Generator().manual_seed(303)
        n_cams, k_cams = 7, 3
        n_worlds = 3

        ms = object.__new__(MetalSplitSpaceSensor)
        ms.cfg = SplitSpaceCameraCfg(capsule_path="dummy.npz", width=8, height=8, cams_per_world=k_cams, max_depth_m=20.0)
        ms.num_envs = 16
        ms.cams_per_world = k_cams
        ms.num_worlds = (ms.num_envs + k_cams - 1) // k_cams
        ms.visual_dr = None
        ms._has_user_dyn = True
        ms.num_links = 3
        ms._offset_pos = torch.zeros((1, 3), dtype=torch.float32)
        ms._offset_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        ms._basis_fwd = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
        ms._basis_rgt = torch.tensor([[0.0, -1.0, 0.0]], dtype=torch.float32)
        ms._basis_up = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
        ms.data = _CameraDataCompat(
            output={},
            pos_w=torch.zeros((ms.num_envs, 3), dtype=torch.float32),
            quat_w_ros=torch.zeros((ms.num_envs, 4), dtype=torch.float32),
        )

        captured: list[tuple[torch.Tensor, torch.Tensor | None, int | None]] = []

        def fake_render_raw(cam_deg, lh_poses_gpu=None, rgbd=True, cams_per_world=None):
            captured.append((cam_deg.clone(), lh_poses_gpu.clone() if lh_poses_gpu is not None else None, cams_per_world))
            return torch.zeros((cam_deg.shape[0], 8, 8, 4), dtype=torch.float16)

        ms.render_raw_metal = fake_render_raw  # type: ignore[method-assign]

        pos_local = torch.randn((n_cams, 3), generator=gen)
        quat = _random_quats(n_cams, gen, torch.device("cpu"))
        links_local = torch.zeros((n_worlds, 3, 7), dtype=torch.float32)
        links_local[:, :, :3] = torch.randn((n_worlds, 3, 3), generator=gen)
        links_local[:, :, 3:7] = _random_quats(n_worlds * 3, gen, torch.device("cpu")).view(n_worlds, 3, 4)

        # 1. Per-world [3, 3] vs per-camera [7, 3]
        orig_w = torch.tensor([[10.0, -20.0, 5.0], [-30.0, 15.0, -8.0], [45.0, 12.0, 19.0]], dtype=torch.float32)
        orig_c = orig_w.repeat_interleave(k_cams, dim=0)[:n_cams].contiguous()
        pos_w = pos_local + orig_c
        links_w = links_local.clone()
        links_w[:, :, :3] += orig_w.unsqueeze(1)

        ms.render_from_isaac_states(pos_w, quat, env_origins=orig_w, dynamic_link_states_w=links_w)
        ms.render_from_isaac_states(pos_w, quat, env_origins=orig_c, dynamic_link_states_w=links_w)
        ms.render_from_isaac_states(pos_local, quat, env_origins=None, dynamic_link_states_w=links_local)

        cam_w, lh_w, kw = captured[0]
        cam_c, lh_c, kc = captured[1]
        cam_loc, lh_loc, _ = captured[2]
        self.assertEqual(kw, k_cams)
        self.assertEqual(kc, k_cams)
        torch.testing.assert_close(cam_w, cam_c, rtol=0.0, atol=1e-4)
        torch.testing.assert_close(cam_w, cam_loc, rtol=0.0, atol=1e-3)
        torch.testing.assert_close(lh_w, lh_c, rtol=0.0, atol=1e-4)
        torch.testing.assert_close(lh_w, lh_loc, rtol=0.0, atol=1e-3)

        # 2. 1D (3,) and (1, 3) broadcast origins with L=3 links (must not slice XYZ with [::k_cams])
        captured.clear()
        orig_1d = torch.tensor([11.0, -22.0, 33.0], dtype=torch.float32)
        pos_w1 = pos_local + orig_1d.view(1, 3)
        links_w1 = links_local.clone()
        links_w1[:, :, :3] += orig_1d.view(1, 1, 3)
        ms.render_from_isaac_states(pos_w1, quat, env_origins=orig_1d, dynamic_link_states_w=links_w1)
        ms.render_from_isaac_states(pos_w1, quat, env_origins=orig_1d.view(1, 3), dynamic_link_states_w=links_w1)
        for cam_b, lh_b, _ in captured:
            torch.testing.assert_close(cam_b, cam_loc, rtol=0.0, atol=1e-3)
            torch.testing.assert_close(lh_b, lh_loc, rtol=0.0, atol=1e-3)

    def test_resolve_chunk_step_and_partial_world_visual_dr_reset(self) -> None:
        self.assertEqual(_resolve_chunk_step(1, 2, 4), 1)
        self.assertEqual(_resolve_chunk_step(7, 5, 3), 3)
        self.assertEqual(_resolve_chunk_step(12, 6, 3), 6)
        self.assertEqual(_resolve_chunk_step(128, 128, 2), 128)
        with self.assertRaises(ValueError):
            _resolve_chunk_step(4, 2, 3)
        with self.assertRaises(ValueError):
            _resolve_chunk_step(5, 1, 2)

        # Visual DR partial final world reset: N=7, K=3 -> 3 worlds, world 2 has only camera 6.
        dr = VisualDRController(
            cfg=VisualDRCfg(enabled=True, seed=17, enable_photometric_dr=True, enable_link_material_dr=True),
            num_cams=7,
            num_worlds=3,
            cams_per_world=3,
            num_links=2,
            link_names=["l0", "l1"],
            width=16,
            height=16,
            base_fov_deg=78.0,
            max_depth_m=20.0,
            device=torch.device("cpu"),
        )
        w_t, c_t, _, nw, nc, is_full = dr._resolve_world_and_cam_ids([2])
        self.assertFalse(is_full)
        self.assertEqual(nw, 1)
        self.assertEqual(nc, 1)
        self.assertEqual(w_t.tolist(), [2])
        self.assertEqual(c_t.tolist(), [6])
        dr.reset(env_ids=[2], seed=99)

    def test_stale_prebuilt_abi_fallback_and_error(self) -> None:
        stale_lib = SimpleNamespace(spatialrt_cuda_prepare_isaac_cameras=object())
        fresh_lib = SimpleNamespace(
            spatialrt_cuda_prepare_isaac_cameras=object(),
            spatialrt_cuda_prepare_isaac_cameras_world_origins=object(),
        )
        calls: list[bool] = []

        def fake_ensure(_dev, force_recompile=False, skip_prebuilt=False):
            calls.append(bool(skip_prebuilt))
            return Path("fresh.so" if skip_prebuilt else "stale_prebuilt.so")

        def fake_cdll(path: str):
            return fresh_lib if path == "fresh.so" else stale_lib

        with (
            patch("spatialrt.ops.splitspace.ensure_spatialrt_cuda_lib", side_effect=fake_ensure),
            patch("ctypes.CDLL", side_effect=fake_cdll),
        ):
            loaded = _load_spatialrt_cuda_lib(
                torch.device("cuda:0"),
                ("spatialrt_cuda_prepare_isaac_cameras", "spatialrt_cuda_prepare_isaac_cameras_world_origins"),
            )
            self.assertIs(loaded, fresh_lib)
            self.assertEqual(calls, [False, True])

        # If even JIT fallback lacks the symbol, raise actionable RuntimeError
        with (
            patch("spatialrt.ops.splitspace.ensure_spatialrt_cuda_lib", return_value=Path("stale.so")),
            patch("ctypes.CDLL", return_value=stale_lib),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                _load_spatialrt_cuda_lib(
                    torch.device("cuda:0"),
                    ("spatialrt_cuda_prepare_isaac_cameras_world_origins",),
                )
            self.assertIn("spatialrt_cuda_prepare_isaac_cameras_world_origins", str(ctx.exception))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for CUDA env_origins regression tests")
class TestEnvOriginsCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.cap_path = _make_test_capsule(Path(cls._tmp.name) / "env_origins_capsule.npz")
        cls.dev = torch.device("cuda:0")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _build_scene_inputs(
        self,
        n_cams: int,
        k_cams: int,
        seed: int = 1234,
        single_origin: bool = False,
        include_isaac_13: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Builds world-space inputs where each camera sees link 0 centered at ~2.0m ahead (depth ~1.85m)."""
        gen = torch.Generator().manual_seed(seed)
        n_worlds = (n_cams + k_cams - 1) // k_cams

        if single_origin:
            orig_w = torch.tensor([[137.5, -84.25, 41.75]], dtype=torch.float32).repeat(n_worlds, 1)
        else:
            # Large asymmetric per-world origins (exact binary fractions): any wrong origin shifts the box off-screen,
            # while `(local + orig) - orig == local` stays IEEE-754 float32 exact when local uses 1/64m grid.
            w_idx = torch.arange(n_worlds, dtype=torch.float32)
            orig_w = torch.stack(
                [
                    (w_idx % 16) * 17.5 + (w_idx // 16) * 11.0 + 15.0,
                    -((w_idx % 13) * 19.0 + (w_idx // 13) * 7.5 + 11.0),
                    (w_idx % 7) * 13.25 - 20.0,
                ],
                dim=-1,
            )
        orig_c = orig_w.repeat_interleave(k_cams, dim=0)[:n_cams].contiguous()

        # Distinct local camera positions per camera within each world, looking along +X.
        c_idx = torch.arange(n_cams, dtype=torch.float32)
        cam_y = ((c_idx % k_cams) - 0.5 * (k_cams - 1)) * 0.125
        cam_x = torch.round((-0.25 + 0.08 * torch.sin(c_idx * 0.7)) * 64.0) / 64.0
        cam_z = torch.round((1.00 + 0.05 * torch.cos(c_idx * 0.9)) * 64.0) / 64.0
        pos_local = torch.stack([cam_x, cam_y, cam_z], dim=-1)
        # Small distinct per-camera rotations while keeping box squarely in view.
        yaw = 0.025 * torch.sin(c_idx * 1.1)
        quat = torch.stack([torch.cos(yaw * 0.5), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw * 0.5)], dim=-1)

        # Place 3 links per world: link 0 (0.8m cube) at local (+1.85, 0, 1.0) -> front face at x ~ 1.45m (depth ~1.6-1.8m).
        fields = 13 if include_isaac_13 else 7
        links_local = torch.zeros((n_worlds, 3, fields), dtype=torch.float32)
        links_local[:, :, 3] = 1.0  # qw = 1
        world_dx = torch.round((0.10 * torch.sin(torch.arange(n_worlds, dtype=torch.float32) * 0.5)) * 64.0) / 64.0
        links_local[:, 0, 0] = 1.875 + world_dx
        links_local[:, 0, 1] = 0.0
        links_local[:, 0, 2] = 1.00
        links_local[:, 1, 0] = 2.25
        links_local[:, 1, 1] = 0.625
        links_local[:, 1, 2] = 1.00
        links_local[:, 2, 0] = 2.25
        links_local[:, 2, 1] = -0.625
        links_local[:, 2, 2] = 1.00
        if include_isaac_13:
            links_local[:, :, 7:] = torch.randn((n_worlds, 3, 6), generator=gen)

        pos_world = pos_local + orig_c
        links_world = links_local.clone()
        links_world[:, :, :3] += orig_w.unsqueeze(1)

        return {
            "pos_local": pos_local.to(self.dev),
            "pos_world": pos_world.to(self.dev),
            "quat": quat.to(self.dev),
            "orig_w": orig_w.to(self.dev),
            "orig_c": orig_c.to(self.dev),
            "links_local": links_local.to(self.dev),
            "links_world": links_world.to(self.dev),
        }

    def test_bug1_broadcast_origins_and_singleton_camera_poses_with_guards(self) -> None:
        reg = _make_three_link_registry()
        n_cams = 16
        cfg = SplitSpaceCameraCfg(
            capsule_path=self.cap_path, width=32, height=32, fov_deg=78.0, offset_pos=(0.0, 0.0, 0.0), cams_per_world=1
        )
        sensor = SplitSpaceSensor(cfg, num_envs=n_cams, device=self.dev, dynamic_meshes=reg)
        data = self._build_scene_inputs(n_cams=n_cams, k_cams=1, seed=11, single_origin=True)

        # Reference: independently constructed local-coordinate render with env_origins=None
        ref_rgbd = sensor.render_from_isaac_states(
            data["pos_local"], data["quat"], env_origins=None, dynamic_link_states_w=data["links_local"]
        ).clone()
        ref_cam_scratch = sensor.cam_scratch[:n_cams].clone()
        ref_lh = sensor._lh_poses_scratch[:n_cams].clone()
        # Sanity: center pixels actually see the red box at ~1.7-2.2m (not background 8.0m)
        center_d = ref_rgbd[:, 16, 16, 3].float()
        self.assertTrue(bool(((center_d > 1.3) & (center_d < 2.5)).all().item()))

        # Guard-filled backing tensor: rows 1..15 filled with NaN/1e6 to catch any OOB stride read!
        orig_guard = torch.full((n_cams, 3), float("nan"), dtype=torch.float32, device=self.dev)
        orig_guard[0] = data["orig_w"][0]
        orig_1d_guarded = orig_guard[0]          # shape (3,)
        orig_s1_guarded = orig_guard[:1]         # shape (1, 3) with stride(0) == 3!
        orig_exp_zero = orig_s1_guarded.expand(n_cams, 3)  # shape (N, 3) with stride(0) == 0

        for label, eo in (
            ("1d_(3,)", orig_1d_guarded),
            ("2d_(1,3)", orig_s1_guarded),
            ("expand_(N,3)", orig_exp_zero),
            ("repeated_(N,3)", data["orig_c"]),
        ):
            with self.subTest(env_origins=label):
                out = sensor.render_from_isaac_states(
                    data["pos_world"], data["quat"], env_origins=eo, dynamic_link_states_w=data["links_world"]
                ).clone()
                self.assertTrue(bool(torch.isfinite(out).all().item()))
                torch.testing.assert_close(out, ref_rgbd, rtol=0.0, atol=1e-2)
                torch.testing.assert_close(sensor.cam_scratch[:n_cams, :3], ref_cam_scratch[:, :3], rtol=0.0, atol=1e-2)
                torch.testing.assert_close(sensor._lh_poses_scratch[:n_cams, :, :3], ref_lh[:, :, :3], rtol=0.0, atol=1e-2)

        # Singleton base_pos_w ((3,) and (1, 3)) with N-row base_quat_wxyz, guard-backed
        bp_guard = torch.full((n_cams, 3), float("nan"), dtype=torch.float32, device=self.dev)
        bp_guard[0] = data["pos_world"][0]
        ref_bp1 = sensor.render_from_isaac_states(
            bp_guard[:1].repeat(n_cams, 1), data["quat"], env_origins=data["orig_c"], dynamic_link_states_w=data["links_world"]
        ).clone()
        for bp_in in (bp_guard[0], bp_guard[:1], bp_guard[:1].expand(n_cams, 3)):
            out_bp1 = sensor.render_from_isaac_states(
                bp_in, data["quat"], env_origins=orig_s1_guarded, dynamic_link_states_w=data["links_world"]
            ).clone()
            self.assertTrue(torch.equal(out_bp1, ref_bp1))

        # Singleton base_quat_wxyz ((4,) and (1, 4)) with N-row base_pos_w, guard-backed
        bq_guard = torch.full((n_cams, 4), float("nan"), dtype=torch.float32, device=self.dev)
        bq_guard[0] = data["quat"][0]
        ref_bq1 = sensor.render_from_isaac_states(
            data["pos_world"], bq_guard[:1].repeat(n_cams, 1), env_origins=data["orig_c"], dynamic_link_states_w=data["links_world"]
        ).clone()
        for bq_in in (bq_guard[0], bq_guard[:1], bq_guard[:1].expand(n_cams, 4)):
            out_bq1 = sensor.render_from_isaac_states(
                data["pos_world"], bq_in, env_origins=orig_s1_guarded, dynamic_link_states_w=data["links_world"]
            ).clone()
            self.assertTrue(torch.equal(out_bq1, ref_bq1))

    def test_bug2_multicam_per_world_origins_full_and_partial_worlds(self) -> None:
        reg = _make_three_link_registry()
        cases = (
            (128, 2),  # Iconic Isaac Lab 64 worlds x 2 cams
            (1, 4),
            (5, 2),
            (7, 3),
            (129, 4),
        )
        for n_cams, k_cams in cases:
            with self.subTest(n_cams=n_cams, k_cams=k_cams):
                n_worlds = (n_cams + k_cams - 1) // k_cams
                cfg = SplitSpaceCameraCfg(
                    capsule_path=self.cap_path,
                    width=32,
                    height=32,
                    fov_deg=78.0,
                    offset_pos=(0.0, 0.0, 0.0),
                    cams_per_world=k_cams,
                )
                sensor = SplitSpaceSensor(cfg, num_envs=n_cams, device=self.dev, dynamic_meshes=reg)
                data = self._build_scene_inputs(n_cams=n_cams, k_cams=k_cams, seed=500 + n_cams, include_isaac_13=True)

                # Guard-backed [W, 3] origins: rows W..N_cams-1 filled with NaN!
                guard_orig = torch.full((max(n_cams, n_worlds) + 4, 3), float("nan"), dtype=torch.float32, device=self.dev)
                guard_orig[:n_worlds] = data["orig_w"]
                orig_w_guarded = guard_orig[:n_worlds]

                out_per_world = sensor.render_from_isaac_states(
                    data["pos_world"], data["quat"], env_origins=orig_w_guarded, dynamic_link_states_w=data["links_world"]
                ).clone()
                pos_w_world = sensor.data.pos_w.clone()

                out_per_cam = sensor.render_from_isaac_states(
                    data["pos_world"], data["quat"], env_origins=data["orig_c"], dynamic_link_states_w=data["links_world"]
                ).clone()
                pos_w_cam = sensor.data.pos_w.clone()

                out_local = sensor.render_from_isaac_states(
                    data["pos_local"], data["quat"], env_origins=None, dynamic_link_states_w=data["links_local"]
                ).clone()

                self.assertTrue(bool(torch.isfinite(out_per_world).all().item()))
                self.assertTrue(torch.equal(out_per_world, out_per_cam))
                self.assertTrue(torch.equal(pos_w_world, pos_w_cam))
                self.assertTrue(torch.equal(out_per_world, out_local))
                # Confirm every camera sees the dynamic box near center (not shifted off-screen by wrong origin)
                center_d = out_per_world[:, 16, 16, 3].float()
                self.assertTrue(bool(((center_d > 1.3) & (center_d < 2.3)).all().item()))

    def test_forced_multichunk_strided_and_zero_steady_state_alloc(self) -> None:
        reg = _make_three_link_registry()
        for n_cams, k_cams, scratch_cap in ((7, 3, 5), (17, 2, 6), (19, 4, 8), (35, 2, 17)):
            with self.subTest(n_cams=n_cams, k_cams=k_cams, scratch_cap=scratch_cap):
                cfg_full = SplitSpaceCameraCfg(
                    capsule_path=self.cap_path,
                    width=32,
                    height=32,
                    fov_deg=78.0,
                    offset_pos=(0.0, 0.0, 0.0),
                    cams_per_world=k_cams,
                    max_scratch_cams=n_cams,
                )
                sensor_full = SplitSpaceSensor(cfg_full, num_envs=n_cams, device=self.dev, dynamic_meshes=reg)
                data = self._build_scene_inputs(n_cams=n_cams, k_cams=k_cams, seed=900 + n_cams, include_isaac_13=True)

                ref_out = sensor_full.render_from_isaac_states(
                    data["pos_world"], data["quat"], env_origins=data["orig_c"], dynamic_link_states_w=data["links_world"]
                ).clone()

                # Force smaller scratch capacity to exercise multiple nonzero chunk starts.
                cfg_chunk = SplitSpaceCameraCfg(
                    capsule_path=self.cap_path,
                    width=32,
                    height=32,
                    fov_deg=78.0,
                    offset_pos=(0.0, 0.0, 0.0),
                    cams_per_world=k_cams,
                    max_scratch_cams=scratch_cap,
                )
                sensor_chunk = SplitSpaceSensor(cfg_chunk, num_envs=n_cams, device=self.dev, dynamic_meshes=reg)
                # Force exact scratch_cap even if _compute_v4_scratch_plan aligned slightly differently
                sensor_chunk._scratch_cams = scratch_cap

                # Padded non-zero-offset slices for pos, quat, origins, and links
                n_worlds = (n_cams + k_cams - 1) // k_cams
                p_pos = torch.full((n_cams + 3, 6), float("nan"), dtype=torch.float32, device=self.dev)
                p_pos[2 : 2 + n_cams, 1:4] = data["pos_world"]
                p_quat = torch.full((n_cams + 3, 8), float("nan"), dtype=torch.float32, device=self.dev)
                p_quat[1 : 1 + n_cams, 2:6] = data["quat"]
                p_orig_w = torch.full((n_worlds + 3, 5), float("nan"), dtype=torch.float32, device=self.dev)
                p_orig_w[2 : 2 + n_worlds, 1:4] = data["orig_w"]
                p_orig_c = torch.full((n_cams + 3, 5), float("nan"), dtype=torch.float32, device=self.dev)
                p_orig_c[1 : 1 + n_cams, 1:4] = data["orig_c"]
                p_links = torch.full((n_worlds + 2, 5, 13), float("nan"), dtype=torch.float32, device=self.dev)
                p_links[1 : 1 + n_worlds, :3, :] = data["links_world"]

                out_chunk_w = sensor_chunk.render_from_isaac_states(
                    p_pos[2 : 2 + n_cams, 1:4],
                    p_quat[1 : 1 + n_cams, 2:6],
                    env_origins=p_orig_w[2 : 2 + n_worlds, 1:4],
                    dynamic_link_states_w=p_links[1 : 1 + n_worlds],
                ).clone()
                out_chunk_c = sensor_chunk.render_from_isaac_states(
                    p_pos[2 : 2 + n_cams, 1:4],
                    p_quat[1 : 1 + n_cams, 2:6],
                    env_origins=p_orig_c[1 : 1 + n_cams, 1:4],
                    dynamic_link_states_w=p_links[1 : 1 + n_worlds],
                ).clone()

                self.assertTrue(torch.equal(out_chunk_w, ref_out))
                self.assertTrue(torch.equal(out_chunk_c, ref_out))

        # Steady-state zero-allocation check (both peak and end memory) on supported native float32 layouts
        cfg_z = SplitSpaceCameraCfg(
            capsule_path=self.cap_path, width=32, height=32, offset_pos=(0.0, 0.0, 0.0), cams_per_world=2
        )
        sensor_z = SplitSpaceSensor(cfg_z, num_envs=32, device=self.dev, dynamic_meshes=reg)
        data_z = self._build_scene_inputs(n_cams=32, k_cams=2, seed=777, include_isaac_13=True)
        for eo_case in (None, data_z["orig_w"][0], data_z["orig_w"][:1], data_z["orig_w"], data_z["orig_c"]):
            sensor_z.render_from_isaac_states(
                data_z["pos_world"], data_z["quat"], env_origins=eo_case, dynamic_link_states_w=data_z["links_world"]
            )
            torch.cuda.synchronize(self.dev)
            mem_before = torch.cuda.memory_allocated(self.dev)
            torch.cuda.reset_peak_memory_stats(self.dev)
            sensor_z.render_from_isaac_states(
                data_z["pos_world"], data_z["quat"], env_origins=eo_case, dynamic_link_states_w=data_z["links_world"]
            )
            torch.cuda.synchronize(self.dev)
            mem_after = torch.cuda.memory_allocated(self.dev)
            mem_peak = torch.cuda.max_memory_allocated(self.dev)
            self.assertEqual(mem_after, mem_before)
            self.assertEqual(mem_peak, mem_before)

        # Forced-multichunk + nonzero mount offset aliasing guard (`sensor.data.pos_w[:1]` / `quat_w_ros[:1]` fed back)
        cfg_alias = SplitSpaceCameraCfg(
            capsule_path=self.cap_path,
            width=32,
            height=32,
            offset_pos=(0.25, -0.10, 0.15),
            offset_quat_wxyz=(0.9961947, 0.0, 0.08715574, 0.0),
            cams_per_world=2,
            max_scratch_cams=4,
        )
        sensor_alias = SplitSpaceSensor(cfg_alias, num_envs=12, device=self.dev, dynamic_meshes=reg)
        sensor_alias._scratch_cams = 4
        data_al = self._build_scene_inputs(n_cams=12, k_cams=2, seed=404)
        sensor_alias.render_from_isaac_states(
            data_al["pos_world"], data_al["quat"], env_origins=data_al["orig_w"], dynamic_link_states_w=data_al["links_world"]
        )
        bp_snap = sensor_alias.data.pos_w[:1].clone()
        bq_snap = sensor_alias.data.quat_w_ros[:1].clone()
        out_aliased_bp = sensor_alias.render_from_isaac_states(
            sensor_alias.data.pos_w[:1], data_al["quat"], env_origins=data_al["orig_w"], dynamic_link_states_w=data_al["links_world"]
        ).clone()
        out_ref_bp = sensor_alias.render_from_isaac_states(
            bp_snap, data_al["quat"], env_origins=data_al["orig_w"], dynamic_link_states_w=data_al["links_world"]
        ).clone()
        self.assertTrue(torch.equal(out_aliased_bp, out_ref_bp))

        sensor_alias.render_from_isaac_states(
            data_al["pos_world"], data_al["quat"], env_origins=data_al["orig_w"], dynamic_link_states_w=data_al["links_world"]
        )
        bq_snap2 = sensor_alias.data.quat_w_ros[:1].clone()
        out_aliased_bq = sensor_alias.render_from_isaac_states(
            data_al["pos_world"], sensor_alias.data.quat_w_ros[:1], env_origins=data_al["orig_w"], dynamic_link_states_w=data_al["links_world"]
        ).clone()
        out_ref_bq = sensor_alias.render_from_isaac_states(
            data_al["pos_world"], bq_snap2, env_origins=data_al["orig_w"], dynamic_link_states_w=data_al["links_world"]
        ).clone()
        self.assertTrue(torch.equal(out_aliased_bq, out_ref_bq))

        # Dynamic links aliasing camera output buffer (`_pos_w_buf`) must not be overwritten before link conversion
        sensor_dl_al = SplitSpaceSensor(cfg_alias, num_envs=14, device=self.dev, dynamic_meshes=reg)
        sensor_dl_al._scratch_cams = 4
        # 14 * 3 = 42 floats in `_pos_w_buf` -> reshaped as (2 worlds, 3 links, 7 fields) for 4 cams (K=2)
        dl_alias_view = sensor_dl_al._pos_w_buf.view(2, 3, 7)
        dl_alias_view.copy_(data_al["links_world"][:2])
        dl_snap = dl_alias_view.clone()
        out_aliased_dl = sensor_dl_al.render_from_isaac_states(
            data_al["pos_world"][:4], data_al["quat"][:4], env_origins=data_al["orig_w"][:2], dynamic_link_states_w=dl_alias_view
        ).clone()
        out_ref_dl = sensor_dl_al.render_from_isaac_states(
            data_al["pos_world"][:4], data_al["quat"][:4], env_origins=data_al["orig_w"][:2], dynamic_link_states_w=dl_snap
        ).clone()
        self.assertTrue(torch.equal(out_aliased_dl, out_ref_dl))

    def test_contact_shadow_omitted_poses_preconverted_and_visual_dr_parity(self) -> None:
        reg = _make_three_link_registry()
        # 1. Omitted poses + L>=2 + contact_shadow=True must not read past single-world _dummy_lh_poses
        cfg_sh = SplitSpaceCameraCfg(
            capsule_path=self.cap_path,
            width=32,
            height=32,
            offset_pos=(0.0, 0.0, 0.0),
            cams_per_world=2,
            contact_shadow=True,
        )
        sensor_sh = SplitSpaceSensor(cfg_sh, num_envs=16, device=self.dev, dynamic_meshes=reg)
        data_sh = self._build_scene_inputs(n_cams=16, k_cams=2, seed=42)
        out_static = sensor_sh.render_from_isaac_states(
            data_sh["pos_world"], data_sh["quat"], env_origins=data_sh["orig_w"], dynamic_link_states_w=None
        ).clone()
        self.assertTrue(bool(torch.isfinite(out_static).all().item()))
        cam_deg = sensor_sh.convert_rh_cam_to_cuda_deg(data_sh["pos_world"], data_sh["quat"], data_sh["orig_w"])
        out_raw_static = sensor_sh.render_raw_cuda(cam_deg, lh_poses_gpu=None).clone()
        self.assertTrue(bool(torch.isfinite(out_raw_static).all().item()))

        # 2. Preconverted LH poses + per-world origins parity
        pre_lh = SplitSpaceSensor.convert_rh_links_to_cuda(data_sh["links_world"], data_sh["orig_w"])
        out_pre = sensor_sh.render_from_isaac_states(
            data_sh["pos_world"], data_sh["quat"], env_origins=data_sh["orig_w"], preconverted_lh_poses=pre_lh
        ).clone()
        out_raw_links = sensor_sh.render_from_isaac_states(
            data_sh["pos_world"], data_sh["quat"], env_origins=data_sh["orig_w"], dynamic_link_states_w=data_sh["links_world"]
        ).clone()
        self.assertTrue(torch.equal(out_pre, out_raw_links))

        # 3. Visual DR + partial last world (N=7, K=3 -> 3 worlds) reset + per-world origin parity
        dr_cfg = VisualDRCfg(
            enabled=True,
            seed=2026,
            enable_link_material_dr=True,
            key_light_dir_jitter_deg=15.0,
            fov_jitter_deg=3.0,
            extrinsics_pos_jitter_m=(0.01, 0.01, 0.01),
            extrinsics_rpy_jitter_deg=(1.0, 1.0, 1.0),
            enable_photometric_dr=True,
        )
        cfg_dr = SplitSpaceCameraCfg(
            capsule_path=self.cap_path, width=32, height=32, cams_per_world=3, visual_dr=dr_cfg
        )
        sensor_dr = SplitSpaceSensor(cfg_dr, num_envs=7, device=self.dev, dynamic_meshes=reg)
        data_dr = self._build_scene_inputs(n_cams=7, k_cams=3, seed=88)

        # Incompatible runtime cams_per_world override with 3D VisualDR must hit the VisualDR guard
        links_4w = torch.zeros((4, 3, 7), dtype=torch.float32, device=self.dev)
        links_4w[:, :, 3] = 1.0
        with self.assertRaises(ValueError) as dr_ctx:
            sensor_dr.render_from_isaac_states(
                data_dr["pos_world"], data_dr["quat"], dynamic_link_states_w=links_4w, cams_per_world=2
            )
        self.assertIn("VisualDR", str(dr_ctx.exception))

        sensor_dr.reset(seed=555)
        sensor_dr.reset(env_ids=[2])  # Partial final world (only camera 6)
        out_dr_w = sensor_dr.render_from_isaac_states(
            data_dr["pos_world"], data_dr["quat"], env_origins=data_dr["orig_w"], dynamic_link_states_w=data_dr["links_world"]
        ).clone()

        sensor_dr.reset(seed=555)
        sensor_dr.reset(env_ids=[2])
        out_dr_c = sensor_dr.render_from_isaac_states(
            data_dr["pos_world"], data_dr["quat"], env_origins=data_dr["orig_c"], dynamic_link_states_w=data_dr["links_world"]
        ).clone()
        self.assertTrue(torch.equal(out_dr_w, out_dr_c))

    def test_invalid_inputs_raise_value_error_before_launch(self) -> None:
        reg = _make_three_link_registry()
        cfg = SplitSpaceCameraCfg(capsule_path=self.cap_path, width=32, height=32, cams_per_world=2)
        sensor = SplitSpaceSensor(cfg, num_envs=8, device=self.dev, dynamic_meshes=reg)
        data = self._build_scene_inputs(n_cams=8, k_cams=2, seed=99)

        # Invalid K / num_envs in constructors
        with self.assertRaises(ValueError):
            SplitSpaceSensor(SplitSpaceCameraCfg(capsule_path=self.cap_path, cams_per_world=0), num_envs=4, device=self.dev)
        with self.assertRaises(ValueError):
            SplitSpaceSensor(cfg, num_envs=0, device=self.dev)

        # Invalid runtime cams_per_world (including int32 overflow 2**31)
        for bad_k in (0, -2, True, 2**31):
            with self.assertRaises(ValueError):
                sensor.render_from_isaac_states(data["pos_world"], data["quat"], cams_per_world=bad_k)

        # Wrong origin row count (neither 1, W=4, nor N=8)
        with self.assertRaises(ValueError):
            sensor.render_from_isaac_states(
                data["pos_world"], data["quat"], env_origins=torch.zeros((3, 3), device=self.dev)
            )
        # Wrong origin width / rank
        with self.assertRaises(ValueError):
            sensor.render_from_isaac_states(
                data["pos_world"], data["quat"], env_origins=torch.zeros((4, 2), device=self.dev)
            )
        with self.assertRaises(ValueError):
            sensor.render_from_isaac_states(
                data["pos_world"], data["quat"], env_origins=torch.zeros((1, 4, 3), device=self.dev)
            )
        # CPU tensor passed to CUDA sensor
        with self.assertRaises(ValueError):
            sensor.render_from_isaac_states(data["pos_world"].cpu(), data["quat"])
        with self.assertRaises(ValueError):
            sensor.render_from_isaac_states(data["pos_world"], data["quat"], env_origins=torch.zeros((3,)))
        # Incompatible bp / bq batch sizes
        with self.assertRaises(ValueError):
            sensor.render_from_isaac_states(data["pos_world"][:3], data["quat"][:5])
        # Exceeds max_envs
        with self.assertRaises(ValueError):
            sensor.render_from_isaac_states(
                torch.zeros((9, 3), device=self.dev), torch.zeros((9, 4), device=self.dev)
            )
        # Insufficient link worlds / links / fields
        with self.assertRaises(ValueError):
            sensor.render_from_isaac_states(
                data["pos_world"], data["quat"], dynamic_link_states_w=data["links_world"][:3]
            )
        with self.assertRaises(ValueError):
            sensor.render_from_isaac_states(
                data["pos_world"], data["quat"], dynamic_link_states_w=data["links_world"][:, :2, :]
            )
        with self.assertRaises(ValueError):
            sensor.render_from_isaac_states(
                data["pos_world"], data["quat"], dynamic_link_states_w=data["links_world"][:, :, :6]
            )
        # Runtime K=1 exceeds preallocated _lh_poses_scratch (4 worlds < 8 worlds)
        with self.assertRaises(ValueError):
            sensor.render_from_isaac_states(
                data["pos_world"],
                data["quat"],
                dynamic_link_states_w=torch.zeros((8, 3, 7), device=self.dev),
                cams_per_world=1,
            )
        # Scratch smaller than K when chunking is required
        sensor._scratch_cams = 1
        with self.assertRaises(ValueError):
            sensor.render_from_isaac_states(data["pos_world"], data["quat"])

        # GBuffer strict shape & dtype checks (including bg_depth mismatch)
        bg_rgb = np.full((2, 32, 32, 3), 120, dtype=np.uint8)
        bg_depth = np.full((2, 32, 32), 250.0, dtype=np.float32)
        with self.assertRaises(ValueError):
            GBufferSplitSpaceSensor(reg, bg_rgb, np.full((1, 32, 32), 250.0, dtype=np.float32), max_envs=6, device=self.dev)
        gs = GBufferSplitSpaceSensor(reg, bg_rgb, bg_depth, max_envs=6, cams_per_world=2, device=self.dev)
        g_cams = torch.zeros((5, 6), dtype=torch.float32, device=self.dev)
        g_poses = torch.zeros((3, 3, 7), dtype=torch.float32, device=self.dev)
        g_poses[:, :, 6] = 1.0
        g_idx = torch.zeros((5,), dtype=torch.int32, device=self.dev)
        out_g = gs.render(g_poses, g_cams, bg_indices_gpu=g_idx)
        self.assertEqual(tuple(out_g.shape), (5, 32, 32, 4))

        with self.assertRaises(ValueError):
            gs.render(g_poses, g_cams, bg_indices_gpu=g_idx.to(torch.int64))
        with self.assertRaises(ValueError):
            gs.render(g_poses[:2], g_cams, bg_indices_gpu=g_idx)
        with self.assertRaises(ValueError):
            gs.render(g_poses, torch.zeros((5, 5), device=self.dev), bg_indices_gpu=g_idx)

        # Device string without index ("cuda") normalizes cleanly
        sensor_no_idx = SplitSpaceSensor(cfg, num_envs=4, device="cuda", dynamic_meshes=reg)
        out_no_idx = sensor_no_idx.render_from_isaac_states(
            data["pos_world"][:4], data["quat"][:4], env_origins=data["orig_w"][:2], dynamic_link_states_w=data["links_world"][:2]
        )
        self.assertEqual(tuple(out_no_idx.shape), (4, 32, 32, 4))


if __name__ == "__main__":
    unittest.main()
