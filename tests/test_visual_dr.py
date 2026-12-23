# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rigorous CPU + CUDA GPU tests for SpatialRT Visual Domain Randomization (Visual DR)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import spatialrt
from spatialrt import (
    DynamicMeshRegistry,
    GBufferSplitSpaceSensor,
    SplitSpaceCameraCfg,
    SplitSpaceSensor,
    VisualDRCfg,
    build_demo_arena_capsule,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for Visual DR operator tests")
class TestSpatialRTVisualDRGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dev = torch.device("cuda:0")
        cls._tmp = tempfile.TemporaryDirectory()
        cls.cap_path = Path(cls._tmp.name) / "dr_test_arena.npz"
        build_demo_arena_capsule(cls.cap_path, device=cls.dev, face_res=96)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _build_tabletop_registry(self) -> DynamicMeshRegistry:
        reg = DynamicMeshRegistry()
        reg.add_procedural_tabletop(size_xy_m=(1.10, 1.30), z_top_m=0.0, name="work_tabletop")
        reg.add_cylinder_link(0.06, 0.36, color_rgb=(0.76, 0.78, 0.82), name="robot_arm_link")
        reg.add_box_link((0.14, 0.14, 0.14), color_rgb=(0.90, 0.22, 0.15), name="target_cube")
        return reg

    def test_disabled_dr_is_bit_exact_with_baseline(self) -> None:
        reg = self._build_tabletop_registry()
        n = 8
        cfg_base = SplitSpaceCameraCfg(capsule_path=self.cap_path, width=96, height=96, fov_deg=75.0)
        cfg_off = SplitSpaceCameraCfg(
            capsule_path=self.cap_path,
            width=96,
            height=96,
            fov_deg=75.0,
            visual_dr=VisualDRCfg(enabled=False),
        )
        s_base = SplitSpaceSensor(cfg_base, num_envs=n, device=self.dev, dynamic_meshes=reg)
        s_off = SplitSpaceSensor(cfg_off, num_envs=n, device=self.dev, dynamic_meshes=reg)

        pos = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)
        pos[:, 0] = -0.85
        pos[:, 2] = 0.42
        quat = torch.tensor([[0.9848, 0.0, 0.1736, 0.0]], device=self.dev).expand(n, 4).contiguous()
        links = torch.zeros((n, 3, 7), dtype=torch.float32, device=self.dev)
        links[:, :, 3] = 1.0
        links[:, 0, :3] = torch.tensor([0.35, 0.0, 0.0], device=self.dev)
        links[:, 1, :3] = torch.tensor([0.30, -0.15, 0.18], device=self.dev)
        links[:, 2, :3] = torch.tensor([0.38, 0.12, 0.07], device=self.dev)

        out_base = s_base.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
        out_off = s_off.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
        self.assertTrue(torch.equal(out_base, out_off))
        self.assertIsNone(s_off.out_obs_rgbd_f16)
        self.assertIsNone(s_base.data.fov_deg)
        # Verify zero duplicate depth clamp tensor allocation when sensor post-DR is inactive
        self.assertEqual(
            s_base.data.output["clean_depth"].data_ptr(),
            s_base.data.output["distance_to_image_plane"].data_ptr(),
        )

    def test_cross_65535_batch_rng_uniqueness(self) -> None:
        """Regression test for >65,535 camera chunking: cam 0 and cam 65,535 must never collide in RNG."""
        n_cams = 65536
        for blur_hi in (0.0, 0.25):  # Covers both UseHalo=False and UseHalo=True kernel instantiations
            dr_cfg = VisualDRCfg(
                enabled=True,
                seed=12345,
                enable_photometric_dr=True,
                exposure_gain_range=(1.0, 1.0),
                white_balance_jitter=0.0,
                brightness_jitter=0.0,
                contrast_range=(1.0, 1.0),
                gamma_range=(1.0, 1.0),
                saturation_range=(1.0, 1.0),
                hue_jitter_deg=0.0,
                blur_range=(blur_hi, blur_hi),
                vignette_range=(0.0, 0.0),
                rgb_shot_noise_std=0.02,
                rgb_read_noise_std=0.015,
                enable_depth_dr=True,
                depth_randomize_strength=False,
                depth_noise_base_m=0.005,
                depth_noise_quad_m=0.004,
                depth_edge_dropout_prob=0.0,
                depth_patch_dropout_prob=0.05,
                depth_quant_step_m=0.0,
            )
            cfg = SplitSpaceCameraCfg(capsule_path=self.cap_path, width=16, height=16, fov_deg=75.0, visual_dr=dr_cfg)
            sensor = SplitSpaceSensor(cfg, num_envs=n_cams, device=self.dev)

            pos = torch.zeros((n_cams, 3), dtype=torch.float32, device=self.dev)
            quat = torch.zeros((n_cams, 4), dtype=torch.float32, device=self.dev)
            quat[:, 0] = 1.0

            for _ in range(3):
                obs = sensor.render_from_isaac_states(pos, quat)
                c0 = obs[0]
                c65535 = obs[65535]
                diff_depth_px = int((c0[..., 3] != c65535[..., 3]).sum().item())
                diff_rgb_px = int((c0[..., :3] != c65535[..., :3]).any(dim=-1).sum().item())
                # Before cam_offset fix, diff_depth_px and diff_rgb_px were identically 0 (RNG seed collision)
                self.assertGreater(diff_depth_px, 120)
                self.assertGreater(diff_rgb_px, 200)
            del sensor

    def test_clean_ground_truth_depth_preserved_under_heavy_sensor_dr(self) -> None:
        reg = self._build_tabletop_registry()
        n = 8
        dr_cfg = VisualDRCfg.tabletop_manipulation_preset(seed=77, include_depth_dr=True)
        dr_cfg.depth_randomize_strength = False
        dr_cfg.depth_edge_dropout_prob = 0.75
        dr_cfg.depth_patch_dropout_prob = 0.10
        cfg = SplitSpaceCameraCfg(capsule_path=self.cap_path, width=96, height=96, fov_deg=75.0, visual_dr=dr_cfg)
        sensor = SplitSpaceSensor(cfg, num_envs=n, device=self.dev, dynamic_meshes=reg, raster="v4")

        pos = torch.zeros((n, 3), dtype=torch.float32, device=self.dev)
        pos[:, 0] = -0.80
        pos[:, 2] = 0.45
        quat = torch.tensor([[0.98, 0.0, 0.198, 0.0]], device=self.dev).expand(n, 4).contiguous()
        links = torch.zeros((n, 3, 7), dtype=torch.float32, device=self.dev)
        links[:, :, 3] = 1.0
        links[:, 0, :3] = torch.tensor([0.35, 0.0, 0.0], device=self.dev)
        links[:, 1, :3] = torch.tensor([0.28, -0.12, 0.18], device=self.dev)
        links[:, 2, :3] = torch.tensor([0.36, 0.10, 0.07], device=self.dev)

        obs = sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links)
        clean = sensor.data.output["clean_rgbd"]
        clean_depth = sensor.data.output["clean_depth"]
        obs_depth = sensor.data.output["distance_to_image_plane"]

        # Clean depth must remain positive across valid scene surfaces (zero dropout pollution)
        self.assertTrue(bool((clean_depth > 0.10).all()))
        # Degraded observation depth must actually contain dropped-out zero pixels
        zero_frac = float((obs_depth == 0.0).float().mean().item())
        self.assertGreater(zero_frac, 0.03)
        self.assertFalse(torch.equal(obs, clean))

        # Exposed randomized intrinsics must match [N, 3, 3] camera matrix
        self.assertEqual(sensor.data.intrinsic_matrices.shape, (n, 3, 3))
        self.assertGreater(float(sensor.data.fov_deg.std().item()), 0.2)

    def test_partial_async_reset_and_multicam_world_consistency(self) -> None:
        reg = self._build_tabletop_registry()
        # 4 worlds x 2 cameras/world = 8 camera streams
        dr_cfg = VisualDRCfg.tabletop_manipulation_preset(seed=2026, include_depth_dr=False)
        dr_cfg.rgb_shot_noise_std = 0.0
        dr_cfg.rgb_read_noise_std = 0.0
        cfg = SplitSpaceCameraCfg(
            capsule_path=self.cap_path, width=64, height=64, fov_deg=78.0, cams_per_world=2, visual_dr=dr_cfg
        )
        sensor = SplitSpaceSensor(cfg, num_envs=8, device=self.dev, dynamic_meshes=reg)

        mat_before = sensor.visual_dr.link_mat_dr.clone()
        tbl_before = sensor.visual_dr.world_table_dr.clone()
        intr_before = sensor.visual_dr.cam_intrinsics.clone()

        # Reset ONLY worlds [1, 3]; worlds [0, 2] (cameras 0,1 and 4,5) must stay completely unchanged
        sensor.reset(env_ids=[1, 3])
        mat_after = sensor.visual_dr.link_mat_dr
        tbl_after = sensor.visual_dr.world_table_dr
        intr_after = sensor.visual_dr.cam_intrinsics

        self.assertTrue(torch.equal(mat_before[0], mat_after[0]))
        self.assertTrue(torch.equal(mat_before[2], mat_after[2]))
        self.assertFalse(torch.equal(mat_before[1], mat_after[1]))
        self.assertFalse(torch.equal(tbl_before[3], tbl_after[3]))

        self.assertTrue(torch.equal(intr_before[0:2], intr_after[0:2]))
        self.assertTrue(torch.equal(intr_before[4:6], intr_after[4:6]))
        self.assertFalse(torch.equal(intr_before[2:4], intr_after[2:4]))

        # Deterministic seed reset must reproduce exact DR parameters
        sensor.reset(seed=999)
        snap1 = sensor.visual_dr.link_mat_dr.clone()
        sensor.reset(env_ids=[0, 1, 2])
        sensor.reset(seed=999)
        snap2 = sensor.visual_dr.link_mat_dr.clone()
        self.assertTrue(torch.equal(snap1, snap2))

    def test_mode_a_gbuffer_guards_cam_geom_dr_and_supports_material_sensor_dr(self) -> None:
        reg = self._build_tabletop_registry()
        bg_rgb = np.full((1, 64, 64, 3), 140, dtype=np.uint8)
        bg_depth = np.full((1, 64, 64), 240.0, dtype=np.float32)

        bad_dr = VisualDRCfg(enabled=True, fov_jitter_deg=4.0)
        with self.assertRaises(ValueError):
            GBufferSplitSpaceSensor(reg, bg_rgb, bg_depth, max_envs=4, visual_dr=bad_dr, device=self.dev)

        good_dr = VisualDRCfg(
            enabled=True,
            seed=11,
            enable_link_material_dr=True,
            full_color_link_names=("cube",),
            enable_tabletop_dr=True,
            enable_photometric_dr=True,
            enable_depth_dr=True,
        )
        gsensor = GBufferSplitSpaceSensor(reg, bg_rgb, bg_depth, max_envs=4, visual_dr=good_dr, device=self.dev)
        poses = torch.zeros((4, 3, 7), dtype=torch.float32, device=self.dev)
        poses[:, :, 6] = 1.0
        poses[:, 0, :3] = torch.tensor([45.0, 0.0, 0.0], device=self.dev)
        poses[:, 2, :3] = torch.tensor([45.0, 0.0, 8.0], device=self.dev)
        cams = torch.tensor([[-40.0, 0.0, 40.0, -22.0, 0.0, 0.0]], device=self.dev).expand(4, 6).contiguous()

        obs = gsensor.render(poses, cams, rgbd=True)
        self.assertEqual(obs.shape, (4, 64, 64, 4))
        # Clean buffer in out_rgbd_f16 must remain distinct from degraded obs buffer
        self.assertFalse(torch.equal(obs, gsensor.out_rgbd_f16[:4]))

    def test_gbuffer_legacy_positional_device_arg(self) -> None:
        """Regression test: 8th positional argument `device` in GBufferSplitSpaceSensor must stay backward-compatible."""
        reg = self._build_tabletop_registry()
        bg_rgb = np.full((1, 32, 32, 3), 120, dtype=np.uint8)
        bg_depth = np.full((1, 32, 32), 220.0, dtype=np.float32)

        gsensor_legacy = GBufferSplitSpaceSensor(reg, bg_rgb, bg_depth, 4, 78.0, 0.96, 1, str(self.dev))
        poses = torch.zeros((4, 3, 7), dtype=torch.float32, device=self.dev)
        poses[:, :, 6] = 1.0
        cams = torch.tensor([[-40.0, 0.0, 40.0, -22.0, 0.0, 0.0]], device=self.dev).expand(4, 6).contiguous()
        out_legacy = gsensor_legacy.render(poses, cams, rgbd=True)
        self.assertEqual(out_legacy.shape, (4, 32, 32, 4))

        dr_cfg = VisualDRCfg(enabled=True, seed=21, enable_link_material_dr=True, enable_photometric_dr=True)
        gsensor_kw = GBufferSplitSpaceSensor(
            reg, bg_rgb, bg_depth, 4, 78.0, 0.96, 1, str(self.dev), max_depth_m=15.0, visual_dr=dr_cfg
        )
        out_kw = gsensor_kw.render(poses, cams, rgbd=True)
        self.assertEqual(out_kw.shape, (4, 32, 32, 4))

    def test_reset_seed_isolation_and_empty_noop(self) -> None:
        """Regression test: partial/empty `reset(..., seed=...)` must not disturb unselected cameras' noise stream,
        and full `reset(seed=...)` must change pixel-level sensor noise even when depth strength is fixed.
        """
        dr_cfg = VisualDRCfg(
            enabled=True,
            seed=100,
            enable_depth_dr=True,
            depth_randomize_strength=False,
            depth_noise_base_m=0.003,
            depth_noise_quad_m=0.006,
            depth_edge_dropout_prob=0.0,
            depth_patch_dropout_prob=0.06,
            enable_photometric_dr=False,
        )
        cfg = SplitSpaceCameraCfg(capsule_path=self.cap_path, width=16, height=16, visual_dr=dr_cfg)
        sensor = SplitSpaceSensor(cfg, num_envs=4, device=self.dev)
        cam_pos = torch.tensor([[0.0, 0.0, 1.5]], device=self.dev).expand(4, 3).contiguous()
        cam_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=self.dev).expand(4, 4).contiguous()

        # Control 3-frame rollout from seed=100
        sensor.reset(seed=100)
        f1 = sensor.render_from_isaac_states(cam_pos, cam_quat)[..., 3].clone()
        _ = sensor.render_from_isaac_states(cam_pos, cam_quat)
        f3_ctrl = sensor.render_from_isaac_states(cam_pos, cam_quat)[..., 3].clone()
        self.assertFalse(torch.equal(f1[0], f3_ctrl[0]))

        # 1. Unseeded partial reset of env [1] must leave env 0's frame-3 noise bit-exact
        sensor.reset(seed=100)
        _ = sensor.render_from_isaac_states(cam_pos, cam_quat)
        _ = sensor.render_from_isaac_states(cam_pos, cam_quat)
        sensor.reset([1])
        f3_part_unseeded = sensor.render_from_isaac_states(cam_pos, cam_quat)[..., 3].clone()
        self.assertTrue(torch.equal(f3_part_unseeded[0], f3_ctrl[0]))
        self.assertTrue(torch.equal(f3_part_unseeded[2], f3_ctrl[2]))
        self.assertFalse(torch.equal(f3_part_unseeded[1], f3_ctrl[1]))

        # 2. Seeded partial reset `reset([1], seed=333)` must ALSO keep env 0/2/3 bit-exact with f3_ctrl
        sensor.reset(seed=100)
        _ = sensor.render_from_isaac_states(cam_pos, cam_quat)
        _ = sensor.render_from_isaac_states(cam_pos, cam_quat)
        sensor.reset([1], seed=333)
        f3_part_seeded = sensor.render_from_isaac_states(cam_pos, cam_quat)[..., 3].clone()
        self.assertTrue(torch.equal(f3_part_seeded[0], f3_ctrl[0]))
        self.assertTrue(torch.equal(f3_part_seeded[2], f3_ctrl[2]))
        self.assertTrue(torch.equal(f3_part_seeded[3], f3_ctrl[3]))
        self.assertFalse(torch.equal(f3_part_seeded[1], f3_ctrl[1]))

        # 3. Empty `reset([], seed=333)` and `reset(cam_ids=[], seed=333)` must be strict no-ops
        sensor.reset(seed=100)
        _ = sensor.render_from_isaac_states(cam_pos, cam_quat)
        _ = sensor.render_from_isaac_states(cam_pos, cam_quat)
        sensor.reset([], seed=333)
        sensor.reset(cam_ids=[], seed=444)
        f3_empty = sensor.render_from_isaac_states(cam_pos, cam_quat)[..., 3].clone()
        self.assertTrue(torch.equal(f3_empty, f3_ctrl))

        # 4. Full-batch `reset(seed=111)` vs `reset(seed=222)` must produce distinct noise, and seed=111 must replay bit-exact
        sensor.reset(seed=111)
        seq_111_a = torch.stack([sensor.render_from_isaac_states(cam_pos, cam_quat)[..., 3].clone() for _ in range(3)])
        sensor.reset(seed=222)
        seq_222 = torch.stack([sensor.render_from_isaac_states(cam_pos, cam_quat)[..., 3].clone() for _ in range(3)])
        sensor.reset(seed=111)
        seq_111_b = torch.stack([sensor.render_from_isaac_states(cam_pos, cam_quat)[..., 3].clone() for _ in range(3)])
        self.assertFalse(torch.equal(seq_111_a, seq_222))
        self.assertTrue(torch.equal(seq_111_a, seq_111_b))

    def test_multicam_explicit_env_ids_vs_cam_ids(self) -> None:
        """Regression test: `env_ids` strictly indexes worlds `[0, num_worlds)` while `cam_ids` indexes cameras `[0, num_cams)`."""
        reg = self._build_tabletop_registry()
        dr_cfg = VisualDRCfg.tabletop_manipulation_preset(seed=55)
        cfg = SplitSpaceCameraCfg(capsule_path=self.cap_path, width=32, height=32, cams_per_world=2, visual_dr=dr_cfg)
        sensor = SplitSpaceSensor(cfg, num_envs=8, device=self.dev, dynamic_meshes=reg)

        with self.assertRaises(IndexError):
            sensor.reset([1, 5])  # 4 worlds [0..3], so world index 5 must raise IndexError instead of guessing cam_ids
        with self.assertRaises(IndexError):
            sensor.reset([-1])
        with self.assertRaises(IndexError):
            sensor.reset(cam_ids=[8])
        with self.assertRaises(ValueError):
            sensor.reset([1], cam_ids=[1])

        mat_before = sensor.visual_dr.link_mat_dr.clone()
        intr_before = sensor.visual_dr.cam_intrinsics.clone()
        sensor.reset(cam_ids=[1, 5], seed=777)

        # Camera-only reset updates only cameras [1, 5] and leaves world-shared link materials untouched
        self.assertTrue(torch.equal(sensor.visual_dr.link_mat_dr, mat_before))
        for cid in (0, 2, 3, 4, 6, 7):
            self.assertTrue(torch.equal(sensor.visual_dr.cam_intrinsics[cid], intr_before[cid]))
        self.assertFalse(torch.equal(sensor.visual_dr.cam_intrinsics[1], intr_before[1]))
        self.assertFalse(torch.equal(sensor.visual_dr.cam_intrinsics[5], intr_before[5]))

    def test_rgb_texture_large_multiroom_unaligned_pitch_and_seam_safety(self) -> None:
        """Verifies 6xS pitch-aligned RGBA8 texture creation for multi-room (P=48, S=256), unaligned S=101, and 0 seam bleed."""
        # 1. Non-8-multiple S=101 + alternating 255/0 faces across P=4 to verify 32B pitch padding & zero face-seam bleed
        p_s, s_unaligned = 4, 101
        rgb_seam = np.zeros((p_s, 6, s_unaligned, s_unaligned, 3), dtype=np.uint8)
        for f in range(6):
            rgb_seam[:, f, :, :, :] = 255 if (f % 2 == 0) else 0
        pos_cm = np.array([[i * 1000.0, 0.0, 0.0] for i in range(p_s)], dtype=np.float32)
        rad_cm = np.full((p_s, 6, s_unaligned, s_unaligned), 300.0, dtype=np.float32)
        cap_unaligned = Path(self._tmp.name) / "unaligned_s101.npz"
        np.savez(cap_unaligned, probes_pos_cm=pos_cm, probes_rgb_u8=rgb_seam, probes_rad_cm=rad_cm)

        s1 = SplitSpaceSensor(
            SplitSpaceCameraCfg(capsule_path=cap_unaligned, width=128, height=128, fov_deg=110.0),
            num_envs=p_s,
            device=self.dev,
        )
        self.assertNotEqual(s1._rgb_texture, 0)
        cam_deg = torch.tensor([[i * 1000.0, 0.0, 0.0, -45.0, 45.0, 0.0] for i in range(p_s)], device=self.dev)
        out_tex = s1.render_raw_cuda(cam_deg, rgbd=True).clone()
        s1._rgb_texture = 0
        out_fb = s1.render_raw_cuda(cam_deg, rgbd=True).clone()
        self.assertTrue(torch.equal(out_tex[..., 3], out_fb[..., 3]))
        max_seam_err = float(((out_tex[..., :3].float() - out_fb[..., :3].float()).abs() * 255.0).max().item())
        self.assertLessEqual(max_seam_err, 1.0)
        del s1

        # 2. Large multi-room capsule (P=48, S=256 -> 6*S=1536, P*S=12288 <= 65000) must create hardware texture
        cap_large = Path(self._tmp.name) / "multiroom_p48_s256.npz"
        np.savez(
            cap_large,
            probes_pos_cm=np.zeros((48, 3), dtype=np.float32),
            probes_rgb_u8=np.full((48, 6, 256, 256, 3), 160, dtype=np.uint8),
            probes_rad_cm=np.full((48, 6, 256, 256), 400.0, dtype=np.float32),
        )
        s2 = SplitSpaceSensor(SplitSpaceCameraCfg(capsule_path=cap_large, width=64, height=64), num_envs=2, device=self.dev)
        self.assertNotEqual(s2._rgb_texture, 0)
        del s2

    def test_v4_general_6dof_parity_nadir_and_gbuffer_multiview(self) -> None:
        """Verifies CUDA v4 general 6-DoF Mode B parity, nadir gimbal-lock immunity, and multi-view Mode A parity."""
        import math

        reg = self._build_tabletop_registry()
        n = 8
        cfg = SplitSpaceCameraCfg(
            capsule_path=self.cap_path, width=64, height=64, fov_deg=78.0, offset_pos=(0.0, 0.0, 0.0)
        )
        sensor = SplitSpaceSensor(cfg, num_envs=n, device=self.dev, dynamic_meshes=reg, raster="v4")

        # 1. Arbitrary moving 6-DoF trajectories (distinct positions, yaws, pitches, rolls)
        t = torch.linspace(0.0, 2.0 * math.pi, n, device=self.dev)
        pos = torch.stack([
            -0.95 + 0.35 * torch.sin(t),
            0.40 * torch.cos(t),
            1.10 + 0.20 * torch.sin(t * 2.0),
        ], dim=-1).contiguous()
        yaw = 0.45 * torch.sin(t)
        pitch = 0.30 + 0.10 * torch.cos(t)
        roll = 0.12 * torch.sin(t * 3.0)
        cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
        cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
        cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
        quat = torch.stack([
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ], dim=-1).contiguous()

        links = torch.zeros((n, 3, 7), dtype=torch.float32, device=self.dev)
        links[:, :, 3] = 1.0
        links[:, 0, :3] = torch.tensor([0.35, 0.0, 0.55], device=self.dev)
        links[:, 1, :3] = torch.tensor([0.30, -0.15, 0.73], device=self.dev)
        links[:, 2, :3] = torch.tensor([0.38, 0.12, 0.62], device=self.dev)

        out_v4 = sensor.render_from_isaac_states(pos, quat, dynamic_link_states_w=links).clone()

        # Compare against legacy spatialrt_cuda_render_lightfield_batch on identical poses
        cam_deg = sensor.convert_rh_cam_to_cuda_deg(pos, quat)
        lh_poses = sensor.convert_rh_links_to_cuda(links)
        tiles = ((64 + 15) // 16) ** 2
        legacy_tile_lists = torch.empty((n * tiles * 4096,), dtype=torch.int32, device=self.dev)
        out_legacy = torch.empty_like(out_v4)
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        err = sensor._fn(
            sensor.v_pos.data_ptr(), sensor.v_nrm.data_ptr(), sensor.v_col.data_ptr(),
            sensor.v_link.data_ptr(), sensor.tris.data_ptr(),
            sensor.probes_pos.data_ptr(), sensor.probes_rgb.data_ptr(), sensor.probes_rad.data_ptr(),
            0, lh_poses.data_ptr(), cam_deg.data_ptr(),
            sensor.cam_scratch.data_ptr(), sensor.pv_scratch.data_ptr(),
            sensor.tile_counts.data_ptr(), legacy_tile_lists.data_ptr(), out_legacy.data_ptr(),
            sensor.P, sensor.S, n, sensor.V, sensor.T, sensor.num_links,
            64, 64, 78.0, float(cfg.exposure_scale), 0, 1, 1, stream,
        )
        self.assertEqual(err, 0)
        rgb_diff = (out_v4[..., :3].float() - out_legacy[..., :3].float()).abs()
        mse = float((rgb_diff ** 2).mean().item())
        psnr = 99.9 if mse < 1e-12 else 10.0 * math.log10(1.0 / mse)
        dep_leg_clamped = out_legacy[..., 3].float().clamp(0.0, float(cfg.max_depth_m))
        dep_p95_mm = float(torch.quantile((out_v4[..., 3].float() - dep_leg_clamped).abs().reshape(-1), 0.95).item() * 1000.0)
        self.assertGreaterEqual(psnr, 44.0)
        self.assertLessEqual(dep_p95_mm, 15.0)

        # 2. Gimbal-lock-free nadir check (pitch = +90 deg straight down in ROS & OpenGL conventions) on both v4 and default v5
        s45 = math.sqrt(0.5)
        nadir_pos = torch.tensor([[0.0, 0.0, 2.2]] * 4, dtype=torch.float32, device=self.dev)
        nadir_quat = torch.tensor([[s45, 0.0, s45, 0.0]] * 4, dtype=torch.float32, device=self.dev)
        out_nadir = sensor.render_from_isaac_states(nadir_pos, nadir_quat)
        self.assertTrue(bool(torch.isfinite(out_nadir).all().item()))
        self.assertGreater(float(out_nadir[..., 3].float().mean().item()), 0.5)
        sensor_v5 = SplitSpaceSensor(cfg, num_envs=4, device=self.dev, dynamic_meshes=reg)
        out_nadir_v5 = sensor_v5.render_from_isaac_states(nadir_pos, nadir_quat)
        self.assertTrue(bool(torch.isfinite(out_nadir_v5).all().item()))
        self.assertGreater(float(out_nadir_v5[..., 3].float().mean().item()), 0.5)

        # 3. Mode A v4 multi-view GBuffer (B=4) + 12-link contact shadows vs legacy GBuffer kernel
        reg12 = DynamicMeshRegistry()
        for i in range(12):
            reg12.add_box_link((0.10, 0.10, 0.16), color_rgb=(0.3 + 0.05 * i, 0.5, 0.8 - 0.04 * i), name=f"link_{i}")
        bg_rgb = np.stack([np.full((64, 64, 3), 90 + 30 * b, dtype=np.uint8) for b in range(4)], axis=0)
        bg_depth = np.stack([np.full((64, 64), 200.0 + 25.0 * b, dtype=np.float32) for b in range(4)], axis=0)
        gs = GBufferSplitSpaceSensor(reg12, bg_rgb, bg_depth, max_envs=8, fov_deg=78.0, device=self.dev, raster="v4")
        g_poses = torch.zeros((8, 12, 7), dtype=torch.float32, device=self.dev)
        g_poses[:, :, 6] = 1.0
        for li in range(12):
            g_poses[:, li, 0] = 35.0
            g_poses[:, li, 1] = -25.0 + 4.5 * li
            g_poses[:, li, 2] = 5.0 + 4.0 * li
        g_cams = torch.tensor([[-75.0, 0.0, 50.0, -22.0, 0.0, 0.0]], dtype=torch.float32, device=self.dev).expand(8, 6).contiguous()
        g_bg_idx = (torch.arange(8, dtype=torch.int32, device=self.dev) % 4).contiguous()
        g_v4 = gs.render(g_poses, g_cams, bg_indices_gpu=g_bg_idx, rgbd=True).clone()

        g_leg = torch.empty_like(g_v4)
        g_leg_tl = torch.empty((8 * tiles * 4096,), dtype=torch.int32, device=self.dev)
        err_g = gs._fn(
            gs.v_pos.data_ptr(), gs.v_nrm.data_ptr(), gs.v_col.data_ptr(),
            gs.v_link.data_ptr(), gs.tris.data_ptr(),
            gs.bg_rgb.data_ptr(), gs.bg_depth.data_ptr(),
            g_poses.data_ptr(), g_cams.data_ptr(), g_bg_idx.data_ptr(),
            gs.cam_scratch.data_ptr(), gs.pv_scratch.data_ptr(),
            gs.tile_counts.data_ptr(), g_leg_tl.data_ptr(), g_leg.data_ptr(),
            8, gs.V, gs.T, gs.num_links, 64, 64, 78.0, float(gs.exposure_scale), 1, 1, stream,
        )
        self.assertEqual(err_g, 0)
        g_mse = float(((g_v4[..., :3].float() - g_leg[..., :3].float()) ** 2).mean().item())
        g_psnr = 99.9 if g_mse < 1e-12 else 10.0 * math.log10(1.0 / g_mse)
        g_dmae_mm = float((g_v4[..., 3].float() - g_leg[..., 3].float()).abs().mean().item() * 1000.0)
        self.assertGreaterEqual(g_psnr, 50.0)
        self.assertLessEqual(g_dmae_mm, 1.0)


if __name__ == "__main__":
    unittest.main()
