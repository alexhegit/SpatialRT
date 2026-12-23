# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-CUDA SplitSpace RGB-D Sensor & Dynamic Articulated Mesh Registry.

Implements both:
  1. `SplitSpaceSensor` (`RoboLabCudaCamera` drop-in compatible):
     360-deg Spherical Light-Field Capsule + Dynamic Articulated Link Z-Buffer Fusion
     with native `N_worlds x K` (`cams_per_world`) multi-agent mutual occlusion.
  2. `GBufferSplitSpaceSensor`:
     Live UE 5.8.2 G-Buffer background + Batched CUDA Dynamic Link Z-Buffer Compositor.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .compiler import ensure_spatialrt_cuda_lib
from .color import ColorSpace, material_colors, validate_color_space
from .esdf import ESDFCollider
from .visual_dr import VisualDRCfg, VisualDRController

TILE_SZ = 16
MAX_TILE_TRIS = 4096
CUDA_MAX_GRID_Y = 65535


@dataclass
class SplitSpaceCameraCfg:
    """Camera configuration compatible with Isaac Lab's `TiledCameraCfg` (`ros` and `opengl` conventions)."""

    capsule_path: str | Path
    width: int = 128
    height: int = 128
    fov_deg: float = 78.0
    offset_pos: tuple[float, float, float] = (0.28, 0.0, 0.12)
    offset_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    convention: str = "ros"  # "ros" (+X fwd, +Y left, +Z up) or "opengl" (-Z fwd, +X right, +Y up)
    max_depth_m: float = 25.0
    exposure_scale: float = 0.98
    contact_shadow: bool = False
    cams_per_world: int = 1
    max_scratch_cams: int = 8192
    visual_dr: VisualDRCfg | None = None

    @classmethod
    def from_pinhole_params(
        cls,
        capsule_path: str | Path,
        width: int,
        height: int,
        focal_length: float,
        horizontal_aperture: float,
        offset_pos: tuple[float, float, float],
        offset_quat_wxyz: tuple[float, float, float, float],
        convention: str = "opengl",
        cams_per_world: int = 1,
    ) -> "SplitSpaceCameraCfg":
        hfov_deg = 2.0 * math.atan(0.5 * float(horizontal_aperture) / max(float(focal_length), 1e-6)) * (180.0 / math.pi)
        return cls(
            capsule_path=capsule_path,
            width=width,
            height=height,
            fov_deg=hfov_deg,
            offset_pos=offset_pos,
            offset_quat_wxyz=offset_quat_wxyz,
            convention=convention,
            cams_per_world=cams_per_world,
        )


@dataclass
class _CameraDataCompat:
    output: dict[str, torch.Tensor]
    pos_w: torch.Tensor
    quat_w_ros: torch.Tensor
    focal_px: torch.Tensor | None = None
    principal_point_px: torch.Tensor | None = None
    fov_deg: torch.Tensor | None = None
    intrinsic_matrices: torch.Tensor | None = None


_UNSET = object()


def _validate_cull(value: int) -> None:
    if not isinstance(value, (int, np.integer)) or value not in (0, 1, 2):
        raise ValueError("cull_mode must be 0 (both), 1 (back) or 2 (front)")


@dataclass(frozen=True)
class RasterOptions:
    """Configuration for the default CUDA v5 rasterizer.

    Textures are opt-in per mesh via ``DynamicMeshRegistry.add_link_mesh``;
    ``cull_mode`` defaults to ``0`` (double-sided) and ``shade`` defaults to
    ``"compat"``. Pass ``raster="v4"`` to opt out to the legacy CUDA v4 path.
    """

    fill: str = "gl"
    probe: str = "cluster"
    shade: str = "compat"
    cull_mode: int = 0
    wrap: bool = True
    linear: bool = True
    macro_threshold: int = 16

    def __post_init__(self) -> None:
        if self.fill not in ("gl", "d3d"):
            raise ValueError("fill must be gl or d3d")
        if self.probe not in ("nearest", "cluster"):
            raise ValueError("probe must be nearest or cluster")
        if self.shade not in ("compat", "ggx"):
            raise ValueError("shade must be compat or ggx")
        _validate_cull(self.cull_mode)
        if not isinstance(self.macro_threshold, int) or not 0 <= self.macro_threshold <= 0xffffffff:
            raise ValueError("macro_threshold must be a nonnegative uint32")
        if not isinstance(self.wrap, bool) or not isinstance(self.linear, bool):
            raise TypeError("wrap and linear must be bool")


class DynamicMeshRegistry:
    """RH meter-space meshes with normalized sRGB color inputs by default.

    Declare ``color_space="linear"`` for already-linear albedo. Color-space
    conversion and validation happen at registration, never per render call.
    """

    def __init__(self) -> None:
        self._v_pos: list[np.ndarray] = []
        self._v_nrm: list[np.ndarray] = []
        self._v_col: list[np.ndarray] = []
        self._v_link: list[np.ndarray] = []
        self._tris: list[np.ndarray] = []
        self._v_offset: int = 0
        self.num_links: int = 0
        self.link_names: list[str] = []

        self._textures: list[np.ndarray] = []
        self._uv: list[np.ndarray | None] = []
        self._layers: list[int] = []
        self._cull: list[int] = []

    @property
    def requires_v5(self) -> bool:
        return any(self._cull) or any(layer >= 0 for layer in self._layers)

    def add_texture(self, image: np.ndarray) -> int:
        """Store uint8 RGB(A) with v=0 at row 0, as in cg_opengl_oracle.py glTexImage3D.

        All layers must have the same dimensions. No row reversal or resampling.
        """
        img = np.asarray(image)
        if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] not in (3, 4) or not img.size:
            raise ValueError("texture must be a nonempty uint8 [H,W,3] or [H,W,4] array")
        if self._textures and self._textures[0].shape[:2] != img.shape[:2]:
            raise ValueError("all texture layers must have identical height and width")
        rgba = np.full((*img.shape[:2], 4), 255, dtype=np.uint8)
        rgba[..., :img.shape[2]] = img
        self._textures.append(rgba)
        return len(self._textures) - 1

    def add_link_mesh(
        self,
        verts_m: np.ndarray,
        tris: np.ndarray,
        color_rgb: tuple[float, float, float] | object = _UNSET,
        roughness: float = 0.40,
        vertex_colors_rgb: np.ndarray | None = None,
        vertex_normals_m: np.ndarray | None = None,
        vertex_roughness: np.ndarray | None = None,
        name: str | None = None,
        *,
        color_space: ColorSpace = "srgb",
        vertex_uvs: np.ndarray | None = None,
        texture_image: np.ndarray | None = None,
        texture_layer: int | None = None,
        cull_mode: int = 0,
    ) -> int:
        """Register an RH, meter-space mesh.

        color_rgb and vertex_colors_rgb use color_space for every material mode.
        Defaults to normalized sRGB; already-linear albedo needs explicit
        color_space="linear". Unlit materials (-1.5 <= roughness < 0) bypass
        lighting/tone mapping. Roughness below -1.5 selects a separate oak palette.
        For textures, split vertices at UV seams and supply a layer or an image.
        Omitted tint is white for textures and (0.82, 0.84, 0.88) otherwise.
        """
        _validate_cull(cull_mode)
        textured = texture_image is not None or texture_layer is not None
        if textured != (vertex_uvs is not None) or (texture_image is not None and texture_layer is not None):
            raise ValueError("provide vertex_uvs with exactly one texture_image or texture_layer")
        if texture_layer is not None and (not isinstance(texture_layer, (int, np.integer))
                                          or not 0 <= texture_layer < len(self._textures)):
            raise ValueError("texture_layer must refer to a registered texture")
        if color_rgb is _UNSET:
            color_rgb = (1., 1., 1.) if textured else (0.82, 0.84, 0.88)
        validate_color_space(color_space)
        v_m = np.asarray(verts_m, dtype=np.float32).reshape(-1, 3)
        faces = np.asarray(tris)
        if faces.size and len(v_m):
            if faces.dtype.kind == "f" and np.all(faces == np.floor(faces)):
                faces = faces.astype(np.int64)
            if faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(v_m):
                raise ValueError("triangle indices must be integers in [0,V)")
        if not np.isfinite(v_m).all():
            raise ValueError("mesh vertices must be finite")
        f_i = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
        uv = None
        if textured:
            uv = np.array(vertex_uvs, dtype=np.float32, copy=True)
            if uv.shape != (len(v_m), 2) or not np.isfinite(uv).all() or not len(f_i) or not len(v_m):
                raise ValueError("textured meshes need nonempty geometry and finite vertex_uvs of shape (V,2)")
        if len(v_m) == 0 or len(f_i) == 0:
            lid = self.add_box_link(
                (0.001, 0.001, 0.001), color_rgb=color_rgb, roughness=roughness,
                name=name, color_space=color_space,
            )
            self._cull[lid] = int(cull_mode)
            return lid

        v_lh = np.empty_like(v_m)
        v_lh[:, 0] = v_m[:, 0] * 100.0
        v_lh[:, 1] = -v_m[:, 1] * 100.0
        v_lh[:, 2] = v_m[:, 2] * 100.0
        f_lh = f_i[:, [0, 2, 1]].copy()

        p0, p1, p2 = v_lh[f_lh[:, 0]], v_lh[f_lh[:, 1]], v_lh[f_lh[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        auto_nrm = np.zeros_like(v_lh)
        np.add.at(auto_nrm, f_lh[:, 0], fn)
        np.add.at(auto_nrm, f_lh[:, 1], fn)
        np.add.at(auto_nrm, f_lh[:, 2], fn)
        auto_nrm /= np.maximum(np.linalg.norm(auto_nrm, axis=1, keepdims=True), 1e-8)

        if vertex_normals_m is not None and len(vertex_normals_m) == len(v_m):
            nm = np.asarray(vertex_normals_m, dtype=np.float32).reshape(len(v_m), 3)
            nrm = np.stack([nm[:, 0], -nm[:, 1], nm[:, 2]], axis=-1)
            n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
            bad = n_len[:, 0] < 1e-6
            nrm = nrm / np.maximum(n_len, 1e-8)
            if np.any(bad):
                nrm[bad] = auto_nrm[bad]
        else:
            nrm = auto_nrm

        if vertex_roughness is not None:
            vr = np.asarray(vertex_roughness, dtype=np.float32)
            if vr.shape not in ((len(v_lh),), (len(v_lh), 1)):
                raise ValueError(f"vertex_roughness must have shape ({len(v_lh)},) or ({len(v_lh)}, 1)")
            vr = vr.reshape(len(v_lh), 1)
        else:
            vr = np.full((len(v_lh), 1), float(roughness), dtype=np.float32)
        if not np.isfinite(vr).all():
            raise ValueError("roughness must contain only finite values")

        if vertex_colors_rgb is not None:
            vc = np.asarray(vertex_colors_rgb, dtype=np.float32)
            if vc.shape != (len(v_lh), 3):
                raise ValueError(f"vertex_colors_rgb must have shape ({len(v_lh)}, 3), got {vc.shape}")
        else:
            color = np.asarray(color_rgb, dtype=np.float32)
            if color.shape != (3,):
                raise ValueError(f"color_rgb must have shape (3,), got {color.shape}")
            vc = np.tile(color, (len(v_lh), 1))
        col = np.concatenate([material_colors(vc, vr[:, 0], color_space), vr], axis=1)

        if textured:
            classes = np.where(vr[:, 0] < -1.5, -1, vr[:, 0] >= 0)[f_i]
            if np.any(classes != classes[:, :1]):
                raise ValueError("a textured face cannot mix lit, unlit or procedural material classes")
        if texture_image is not None:
            texture_layer = self.add_texture(texture_image)
        self._uv.append(uv)
        self._layers.append(-1 if texture_layer is None else int(texture_layer))
        self._cull.append(int(cull_mode))
        lid = self.num_links
        self._v_pos.append(v_lh)
        self._v_nrm.append(nrm)
        self._v_col.append(col)
        self._v_link.append(np.full((len(v_lh),), lid, dtype=np.int32))
        self._tris.append(f_lh + self._v_offset)
        self._v_offset += len(v_lh)
        self.num_links += 1
        self.link_names.append(name or f"link_{lid}")
        return lid

    def add_box_link(
        self,
        size_xyz_m: tuple[float, float, float],
        color_rgb: tuple[float, float, float] = (0.85, 0.38, 0.15),
        roughness: float = 0.42,
        name: str | None = None,
        *,
        color_space: ColorSpace = "srgb",
    ) -> int:
        hx, hy, hz = 0.5 * size_xyz_m[0], 0.5 * size_xyz_m[1], 0.5 * size_xyz_m[2]
        verts = np.array([
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
        ], dtype=np.float32)
        tris = np.array([
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
        ], dtype=np.int32)
        return self.add_link_mesh(
            verts, tris, color_rgb=color_rgb, roughness=roughness, name=name, color_space=color_space,
        )

    def add_cylinder_link(
        self,
        radius_m: float,
        height_m: float,
        segs: int = 20,
        color_rgb: tuple[float, float, float] = (0.72, 0.74, 0.78),
        roughness: float = 0.32,
        name: str | None = None,
        *,
        color_space: ColorSpace = "srgb",
    ) -> int:
        ang = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        hz = 0.5 * height_m
        vb = np.stack([radius_m * ca, radius_m * sa, np.full(segs, -hz)], axis=1)
        vt = np.stack([radius_m * ca, radius_m * sa, np.full(segs, hz)], axis=1)
        verts = np.concatenate([vb, vt, [[0.0, 0.0, -hz]], [[0.0, 0.0, hz]]], axis=0).astype(np.float32)
        cb, ct = 2 * segs, 2 * segs + 1
        tris = []
        for i in range(segs):
            j = (i + 1) % segs
            tris.extend([[i, j, segs + j], [i, segs + j, segs + i], [cb, j, i], [ct, segs + i, segs + j]])
        return self.add_link_mesh(
            verts, np.asarray(tris, dtype=np.int32), color_rgb=color_rgb,
            roughness=roughness, name=name, color_space=color_space,
        )

    def add_procedural_tabletop(
        self,
        size_xy_m: tuple[float, float] = (1.20, 1.40),
        thickness_m: float = 0.04,
        z_top_m: float = 0.0,
        color_rgb: tuple[float, float, float] = (0.76, 0.60, 0.42),
        name: str = "procedural_tabletop",
        *,
        color_space: ColorSpace = "srgb",
    ) -> int:
        """Adds a zero-texture-VRAM 3D procedural tabletop link (`roughness=-2.0` tag) supporting per-world Visual DR."""
        hx, hy = 0.5 * float(size_xy_m[0]), 0.5 * float(size_xy_m[1])
        z0, z1 = float(z_top_m) - float(thickness_m), float(z_top_m)
        verts = np.array([
            [-hx, -hy, z0], [hx, -hy, z0], [hx, hy, z0], [-hx, hy, z0],
            [-hx, -hy, z1], [hx, -hy, z1], [hx, hy, z1], [-hx, hy, z1],
        ], dtype=np.float32)
        tris = np.array([
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
        ], dtype=np.int32)
        return self.add_link_mesh(
            verts, tris, color_rgb=color_rgb, roughness=-2.0, name=name, color_space=color_space,
        )

    def build_dict(self) -> dict[str, np.ndarray | int]:
        if self.num_links == 0:
            self.add_box_link((0.01, 0.01, 0.01), name="_dummy_hidden")
        result = {
            "num_links": self.num_links,
            "num_verts": int(self._v_offset),
            "num_tris": int(sum(len(t) for t in self._tris)),
            "v_pos": np.concatenate(self._v_pos, axis=0).astype(np.float32),
            "v_nrm": np.concatenate(self._v_nrm, axis=0).astype(np.float32),
            "v_col": np.concatenate(self._v_col, axis=0).astype(np.float32),
            "v_link": np.concatenate(self._v_link, axis=0).astype(np.int32),
            "tris": np.concatenate(self._tris, axis=0).astype(np.int32),
        }
        sizes = [len(t) for t in self._tris]
        if any(self._cull):
            result["tri_cull_mode"] = np.repeat(np.asarray(self._cull, dtype=np.uint8), sizes)
        if any(layer >= 0 for layer in self._layers):
            result["v_uv"] = np.concatenate([
                uv if uv is not None else np.zeros((len(v), 2), dtype=np.float32)
                for uv, v in zip(self._uv, self._v_pos)
            ])
            result["link_tex_layer"] = np.asarray(self._layers, dtype=np.int32)
            result["tri_tex_layer"] = np.repeat(result["link_tex_layer"], sizes)
            result["textures_rgba_u8"] = np.stack(self._textures)
        return result


def _quat_mul_wxyz(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def _quat_rotate_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qw = q[..., :1]
    qv = q[..., 1:]
    tt = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + qw * tt + torch.linalg.cross(qv, tt, dim=-1)


class _CudaRgbTexture:
    def __init__(self, lib: ctypes.CDLL, handle: int, rgba: torch.Tensor, dev: torch.device) -> None:
        self.lib = lib
        self.handle = handle
        self.rgba = rgba
        self.dev = dev

    def close(self) -> None:
        if self.handle:
            h = self.handle
            self.handle = 0
            if torch.cuda.is_initialized():
                with torch.cuda.device(self.dev):
                    self.lib.spatialrt_cuda_destroy_rgb_texture(h)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class _CudaProbeTexArray:
    """Owns hardware RGBA8 2D-layered RGB cudaArray + texture object and compact FP16 meter depth buffer."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        array_handle: int,
        tex_rgb: int,
        probes_rad_f16: torch.Tensor,
        dev: torch.device,
    ) -> None:
        self.lib = lib
        self.array_handle = array_handle
        self.tex_rgb = tex_rgb
        self.probes_rad_f16 = probes_rad_f16
        self.dev = dev

    def close(self) -> None:
        if self.array_handle or self.tex_rgb:
            arr, tex = self.array_handle, self.tex_rgb
            self.array_handle = 0
            self.tex_rgb = 0
            if torch.cuda.is_initialized():
                with torch.cuda.device(self.dev):
                    self.lib.spatialrt_cuda_destroy_probe_tex_array(arr, tex)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_INT32_MAX = 0x7FFFFFFF


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    iv = int(value)
    if iv <= 0 or iv > _INT32_MAX:
        raise ValueError(f"{name} must be an integer in [1, {_INT32_MAX}], got {value!r}")
    return iv


def _resolve_chunk_step(n_cams: int, scratch_cams: int, k_cams: int) -> int:
    if n_cams <= scratch_cams:
        return n_cams
    if scratch_cams >= k_cams:
        return (scratch_cams // k_cams) * k_cams
    raise ValueError(
        f"Chunked rendering with cams_per_world={k_cams} requires scratch capacity >= {k_cams}, "
        f"got scratch_cams={scratch_cams} for n_cams={n_cams}."
    )


def _normalize_cuda_device(device: str | torch.device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _load_spatialrt_cuda_lib(dev: torch.device, required_symbols: tuple[str, ...]) -> ctypes.CDLL:
    lib_path = ensure_spatialrt_cuda_lib(dev)
    lib = ctypes.CDLL(str(lib_path))
    missing = [sym for sym in required_symbols if not hasattr(lib, sym)]
    if not missing:
        return lib
    # A stale unversioned prebuilt binary in `spatialrt/_bin/` may lack newly added symbols;
    # fall back to the source-hashed JIT cache/compiler before failing with an actionable error.
    try:
        jit_path = ensure_spatialrt_cuda_lib(dev, skip_prebuilt=True)
        jit_lib = ctypes.CDLL(str(jit_path))
    except Exception as exc:
        raise RuntimeError(
            f"Loaded CUDA library '{lib_path}' is missing required symbol(s) {missing} "
            f"(likely a stale prebuilt binary in spatialrt/_bin/), and JIT rebuild failed: {exc}"
        ) from exc
    missing_jit = [sym for sym in required_symbols if not hasattr(jit_lib, sym)]
    if missing_jit:
        raise RuntimeError(
            f"Compiled CUDA library '{jit_path}' is missing required symbol(s) {missing_jit}."
        )
    return jit_lib


def _apply_env_origins_2d(
    x_n3: torch.Tensor,
    env_origins: torch.Tensor | None,
    n_cams: int,
    k_cams: int,
    n_worlds: int,
    *,
    subtract: bool,
) -> torch.Tensor:
    """Applies broadcast `(3,)`/`(1,3)`, per-camera `[N_cams,3]`, or per-world `[N_worlds,3]` origins without repeat_interleave."""
    if env_origins is None:
        return x_n3
    if not isinstance(env_origins, torch.Tensor):
        raise ValueError(f"env_origins must be a torch.Tensor or None, got {type(env_origins).__name__}")
    if env_origins.device != x_n3.device:
        raise ValueError(f"env_origins must be on device {x_n3.device}, got {env_origins.device}")
    if env_origins.ndim == 1:
        if env_origins.shape[0] != 3:
            raise ValueError(
                f"env_origins has invalid shape {tuple(env_origins.shape)} for "
                f"N_cams={n_cams}, N_worlds={n_worlds}, cams_per_world={k_cams}; expected (3,)."
            )
        eo_2d = env_origins.view(1, 3)
        eo_rows = 1
    elif env_origins.ndim == 2 and env_origins.shape[1] == 3 and env_origins.shape[0] >= 1:
        eo_2d = env_origins
        eo_rows = int(env_origins.shape[0])
    else:
        raise ValueError(
            f"env_origins has invalid shape {tuple(env_origins.shape)} for "
            f"N_cams={n_cams}, N_worlds={n_worlds}, cams_per_world={k_cams}; "
            f"expected (3,), (1, 3), ({n_worlds}, 3), or ({n_cams}, 3)."
        )

    eo_f32 = eo_2d if eo_2d.dtype == x_n3.dtype else eo_2d.to(x_n3.dtype)
    if eo_rows == 1 or eo_rows == n_cams:
        return (x_n3 - eo_f32) if subtract else (x_n3 + eo_f32)
    if eo_rows == n_worlds:
        full_w = n_cams // k_cams
        full_n = full_w * k_cams
        if full_w > 0:
            s0, s1 = int(x_n3.stride(0)), int(x_n3.stride(1))
            if s0 >= 0 and s1 >= 0:
                x_full = x_n3.as_strided((full_w, k_cams, 3), (s0 * k_cams, s0, s1), x_n3.storage_offset())
            else:
                x_full = x_n3[:full_n].reshape(full_w, k_cams, 3)
        else:
            x_full = None

        if torch.is_grad_enabled() and (x_n3.requires_grad or eo_f32.requires_grad):
            parts: list[torch.Tensor] = []
            if full_w > 0:
                assert x_full is not None
                p_full = (x_full - eo_f32[:full_w].unsqueeze(1)) if subtract else (x_full + eo_f32[:full_w].unsqueeze(1))
                parts.append(p_full.reshape(full_n, 3))
            if full_n < n_cams:
                p_tail = (
                    (x_n3[full_n:] - eo_f32[full_w : full_w + 1])
                    if subtract
                    else (x_n3[full_n:] + eo_f32[full_w : full_w + 1])
                )
                parts.append(p_tail)
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

        op = torch.sub if subtract else torch.add
        out = torch.empty((n_cams, 3), dtype=x_n3.dtype, device=x_n3.device)
        if full_w > 0:
            assert x_full is not None
            op(x_full, eo_f32[:full_w].unsqueeze(1), out=out[:full_n].view(full_w, k_cams, 3))
        if full_n < n_cams:
            op(x_n3[full_n:], eo_f32[full_w : full_w + 1], out=out[full_n:])
        return out
    raise ValueError(
        f"env_origins has incompatible shape {tuple(env_origins.shape)} for "
        f"N_cams={n_cams}, N_worlds={n_worlds}, cams_per_world={k_cams}; "
        f"expected (3,), (1, 3), ({n_worlds}, 3), or ({n_cams}, 3)."
    )


def _compute_v4_scratch_plan(
    dev: torch.device,
    num_envs: int,
    cams_per_world: int,
    has_dyn: bool,
    V: int,
    T: int,
    H: int,
    W: int,
    num_tiles: int,
    max_scratch_cap: int,
) -> tuple[int, int, bool]:
    """Computes L2-cache-aware chunk size, dynamic max_tile_tris, and uint16/int32 tile index flag."""
    if not has_dyn or V <= 0 or T <= 0:
        # Static scenes use flat 1D grids (no 65,535 gridDim.y cap) and only 80B/cam cam_scratch.
        return max(1, int(num_envs)), 1, True

    # Each original triangle can produce two clipped pieces; entries encode tid * 2 + piece.
    max_entries = 2 * T
    max_tile_tris = min(MAX_TILE_TRIS, max(32, ((max_entries + 31) // 32) * 32))
    tile_list_is_u16 = bool(max_entries <= 65536)
    elem_bytes = 2 if tile_list_is_u16 else 4

    pv_b = max(1, V) * 32
    counts_b = num_tiles * 4
    active_tl_b = min(max_entries, max_tile_tris) * 4 * elem_bytes
    working_per_cam = max(1, pv_b + counts_b + active_tl_b + 80)
    alloc_per_cam = max(1, num_tiles * max_tile_tris * elem_bytes + pv_b + counts_b + 80)

    try:
        props = torch.cuda.get_device_properties(dev)
        l2_bytes = int(getattr(props, "L2_cache_size", 0) or (4 * 1024 * 1024))
        sm_count = int(getattr(props, "multi_processor_count", 64) or 64)
    except Exception:
        l2_bytes = 4 * 1024 * 1024
        sm_count = 64

    try:
        free_bytes, _ = torch.cuda.mem_get_info(dev)
        out_bytes = num_envs * H * W * 8
        budget_bytes = max(64 * 1024 * 1024, int((free_bytes - out_bytes) * 0.45))
        vram_cap = max(cams_per_world, budget_bytes // alloc_per_cam)
    except Exception:
        vram_cap = max_scratch_cap

    # Size chunks so active vertex/tile working set fits in on-chip L2 while saturating all SMs.
    l2_target = max(cams_per_world, int((l2_bytes * 0.65) // working_per_cam))
    min_sat = max(cams_per_world, (sm_count * 8 + max(1, num_tiles) - 1) // max(1, num_tiles))
    target_cams = min(num_envs, max_scratch_cap, vram_cap, max(l2_target, min_sat))
    aligned = max(cams_per_world, (target_cams // cams_per_world) * cams_per_world)
    return min(num_envs, aligned), max_tile_tris, tile_list_is_u16


class _OptionsV5(ctypes.Structure):
    _fields_ = (
        [(field, ctypes.c_uint32) for field in (
            "bytes", "version", "fill", "probe", "shade", "cull_default", "threshold", "queue_capacity"
        )]
        + [(field, ctypes.c_void_p) for field in ("uv", "layer", "cull", "link_layer")]
        + [("raw_tex", ctypes.c_uint64), ("srgb_tex", ctypes.c_uint64)]
        + [(field, ctypes.c_void_p) for field in ("queue", "count", "guard_error", "bin_plan")]
    )


def _select_raster(raster, registry, shared=None, *, default_v5: bool = False):
    if raster == "v4":
        if registry is not None and registry.requires_v5:
            raise ValueError("mesh textures and per-link culling require the CUDA v5 rasterizer")
        if shared is not None and shared.get("mesh_texture_owner") is not None:
            raise ValueError("shared v5 mesh textures require the CUDA v5 rasterizer")
        return None
    if raster is not None and not isinstance(raster, RasterOptions):
        raise TypeError("raster must be a RasterOptions instance, 'v4', or None")
    if raster is None and shared is not None and "raster_options" in shared:
        raster = shared["raster_options"]
        if raster is None:
            if registry is not None and registry.requires_v5:
                return RasterOptions()
            return None
    if raster is None and registry is not None and registry.requires_v5:
        raster = RasterOptions()
    if raster is None and default_v5:
        raster = RasterOptions()
    return raster


def _v5_symbols(raster, mode):
    if raster is None:
        return ()
    return (f"spatialrt_cuda_render_{mode}_v5_batch", "spatialrt_cuda_create_mesh_tex_v5",
            "spatialrt_cuda_destroy_mesh_tex_v5")


class _MeshTexture:
    """Shared owner of both views and the single layered array."""

    def __init__(self, lib, dev, images, options):
        self.dev = dev
        self.sampler = options.wrap, options.linear
        self.images = images
        self.handles = None
        create = lib.spatialrt_cuda_create_mesh_tex_v5
        create.argtypes = ([ctypes.c_void_p] + [ctypes.c_int] * 5
                           + [ctypes.POINTER(ctypes.c_uint64)] * 3 + [ctypes.c_void_p])
        create.restype = ctypes.c_int
        self.destroy = lib.spatialrt_cuda_destroy_mesh_tex_v5
        self.destroy.argtypes = [ctypes.c_uint64] * 3
        self.destroy.restype = ctypes.c_int
        handles = [ctypes.c_uint64() for _ in range(3)]
        stream = torch.cuda.current_stream(dev)
        layers, h, w, _ = images.shape
        err = create(images.data_ptr(), w, h, layers, *self.sampler,
                     *(ctypes.byref(h) for h in handles), stream.cuda_stream)
        if err:
            raise RuntimeError(f"CUDA mesh texture upload failed with cudaError_t={err}")
        self.handles = tuple(h.value for h in handles)
        self.streams = {stream}
        self.ready = stream.record_event()

    def use(self, stream):
        if stream not in self.streams:
            stream.wait_event(self.ready)
            self.streams.add(stream)

    def close(self):
        if self.handles:
            with torch.cuda.device(self.dev):
                for stream in self.streams:
                    stream.synchronize()
                err = self.destroy(*self.handles)
                self.handles = None
                if err:
                    raise RuntimeError(f"CUDA texture release failed with cudaError_t={err}")

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass  # CUDA may already have shut down.


class _RasterState:
    """One host descriptor and bounded per-sensor queue, reused across chunks."""

    def __init__(self, sensor, md, tiles, shared=None):
        cfg = sensor.raster
        dev = sensor.dev
        if ctypes.sizeof(_OptionsV5) != 112 or _OptionsV5.uv.offset != 32 or _OptionsV5.guard_error.offset != 96:
            raise RuntimeError("v5 requires the natural 64-bit options layout")
        self.fn = getattr(sensor.lib, sensor._fn_v4.__name__.replace("_v4_", "_v5_"))
        self.fn.argtypes = [*sensor._fn_v4.argtypes[:-1], ctypes.POINTER(_OptionsV5), ctypes.c_void_p]
        self.fn.restype = ctypes.c_int
        self.guard_error = torch.zeros(1, dtype=torch.int32, device=dev)
        opt = self.opt = _OptionsV5(
            bytes=ctypes.sizeof(_OptionsV5), version=5, fill=cfg.fill == "d3d",
            probe=cfg.probe == "cluster", shade=cfg.shade == "ggx", cull_default=cfg.cull_mode,
            threshold=cfg.macro_threshold, guard_error=self.guard_error.data_ptr(),
        )
        self.ptr = ctypes.pointer(opt)
        self.buffers = {}
        if shared is not None and "v5_buffers" in shared:
            self.buffers = shared["v5_buffers"]
            if any(t.device != dev for t in self.buffers.values()):
                raise ValueError("shared v5 buffers must be on the sensor device")
        else:
            for key in ("v_uv", "tri_tex_layer", "tri_cull_mode", "link_tex_layer", "textures_rgba_u8"):
                if key in md:
                    self.buffers[key] = torch.from_numpy(md[key]).to(dev).contiguous()
        self.texture = None
        if "v_uv" in self.buffers:
            opt.uv = self.buffers["v_uv"].data_ptr()
            opt.layer = self.buffers["tri_tex_layer"].data_ptr()
            opt.link_layer = self.buffers["link_tex_layer"].data_ptr()
            owner = shared.get("mesh_texture_owner") if shared else None
            if owner is None or owner.sampler != (cfg.wrap, cfg.linear):
                owner = _MeshTexture(sensor.lib, dev, self.buffers["textures_rgba_u8"], cfg)
            self.texture = owner
            _, opt.raw_tex, opt.srgb_tex = owner.handles
        if "tri_cull_mode" in self.buffers:
            self.cull = self.buffers["tri_cull_mode"]
            if cfg.cull_mode:
                self.cull = torch.where(self.cull == 0, cfg.cull_mode, self.cull)
            opt.cull = self.cull.data_ptr()
        if tiles > 64 and getattr(sensor, "_has_user_dyn", True):
            # Cap at 6 MiB. Excess reservations execute inline on the producer.
            opt.queue_capacity = min(2 * sensor.T * sensor._scratch_cams, 1 << 18)
            self.queue = torch.empty((opt.queue_capacity, 6), dtype=torch.int32, device=dev)
            self.count = torch.empty(1, dtype=torch.int32, device=dev)
            opt.queue, opt.count = self.queue.data_ptr(), self.count.data_ptr()
        self.init_stream = torch.cuda.current_stream(dev)
        self.ready = self.init_stream.record_event()

    def __call__(self, *args):
        return self.fn(*args[:-1], self.ptr, args[-1])

    def begin(self):
        stream = torch.cuda.current_stream(self.guard_error.device)
        if stream != self.init_stream:
            stream.wait_event(self.ready)
        if self.texture:
            self.texture.use(stream)
        self.guard_error.zero_()


class _RasterSensor:
    def check_raster_guard(self) -> None:
        """Synchronize and reject the last v5 frame if any chunk exceeded the 24.8 guard."""
        if getattr(self, "_v5", None) is not None and self._v5.guard_error.item():
            raise OverflowError("Invalid v5 frame: nonfinite projection or |Q| > 2**29")


class SplitSpaceSensor(_RasterSensor):
    """High-throughput Pure-CUDA SplitSpace RGB-D Sensor (`sm_80` / `sm_86` / `sm_89` / `sm_90+`).

    Drop-in compatible with Isaac Lab 2.x & 3.0 (`SensorBase` / `TiledCamera`), MuJoCo, AirSim,
    and OpenFlyV2, while supporting native `N_worlds x K` (`cams_per_world`) multi-agent mutual occlusion.
    """

    def __new__(
        cls,
        cfg: SplitSpaceCameraCfg,
        num_envs: int,
        device: str | torch.device = "cuda:0",
        dynamic_meshes: DynamicMeshRegistry | None = None,
        shared_scene_tensors: dict[str, object] | None = None,
        visual_dr: VisualDRCfg | None = None,
        *,
        raster: RasterOptions | str | None = None,
    ) -> "SplitSpaceSensor":
        if cls is SplitSpaceSensor and str(device).lower().startswith("metal"):
            if raster is not None or _select_raster(raster, dynamic_meshes, shared_scene_tensors, default_v5=False) is not None:
                raise NotImplementedError("v5 raster options, mesh textures and culling require CUDA")
            from .metal import MetalSplitSpaceSensor

            return object.__new__(MetalSplitSpaceSensor)
        return object.__new__(cls)

    def __init__(
        self,
        cfg: SplitSpaceCameraCfg,
        num_envs: int,
        device: str | torch.device = "cuda:0",
        dynamic_meshes: DynamicMeshRegistry | None = None,
        shared_scene_tensors: dict[str, object] | None = None,
        visual_dr: VisualDRCfg | None = None,
        *,
        raster: RasterOptions | str | None = None,
    ) -> None:
        self.cfg = cfg
        self.num_envs = _validate_positive_int("num_envs", num_envs)  # Total camera streams N_cams = N_worlds * cams_per_world
        self.cams_per_world = _validate_positive_int("cfg.cams_per_world", cfg.cams_per_world)
        self.num_worlds = max(1, (self.num_envs + self.cams_per_world - 1) // self.cams_per_world)
        self.dev = _normalize_cuda_device(device)

        self.raster = _select_raster(raster, dynamic_meshes, shared_scene_tensors, default_v5=True)
        self.lib = _load_spatialrt_cuda_lib(
            self.dev,
            (
                "spatialrt_cuda_prepare_isaac_cameras",
                "spatialrt_cuda_prepare_isaac_cameras_world_origins",
                "spatialrt_cuda_convert_rh_links",
                "spatialrt_cuda_render_lightfield_v4_batch",
                "spatialrt_cuda_apply_sensor_dr_batch",
            ) + _v5_symbols(self.raster, "lightfield"),
        )
        self._fn = self.lib.spatialrt_cuda_render_lightfield_batch
        self._fn.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_uint64]
            + [ctypes.c_void_p] * 7
            + [ctypes.c_int] * 8
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn.restype = ctypes.c_int

        self._fn_dr = self.lib.spatialrt_cuda_render_lightfield_dr_batch
        self._fn_dr.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_uint64]
            + [ctypes.c_void_p] * 11
            + [ctypes.c_int] * 8
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn_dr.restype = ctypes.c_int

        self.lib.spatialrt_cuda_create_rgb_texture.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)
        ]
        self.lib.spatialrt_cuda_create_rgb_texture.restype = ctypes.c_int
        self.lib.spatialrt_cuda_destroy_rgb_texture.argtypes = [ctypes.c_uint64]
        self.lib.spatialrt_cuda_destroy_rgb_texture.restype = ctypes.c_int

        self.lib.spatialrt_cuda_create_probe_tex_array.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p,
        ]
        self.lib.spatialrt_cuda_create_probe_tex_array.restype = ctypes.c_int
        self.lib.spatialrt_cuda_destroy_probe_tex_array.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64
        ]
        self.lib.spatialrt_cuda_destroy_probe_tex_array.restype = ctypes.c_int

        _prep_cam_argtypes = (
            [ctypes.c_void_p] * 9
            + [ctypes.c_int] * 3
            + [ctypes.c_float, ctypes.c_int, ctypes.c_int]
            + [ctypes.c_float] * 7
            + [ctypes.c_int] * 3
            + [ctypes.c_void_p]
        )
        self._fn_prep_cams = self.lib.spatialrt_cuda_prepare_isaac_cameras
        self._fn_prep_cams.argtypes = _prep_cam_argtypes
        self._fn_prep_cams.restype = ctypes.c_int

        self._fn_prep_cams_world = self.lib.spatialrt_cuda_prepare_isaac_cameras_world_origins
        self._fn_prep_cams_world.argtypes = _prep_cam_argtypes
        self._fn_prep_cams_world.restype = ctypes.c_int

        self._fn_conv_links = self.lib.spatialrt_cuda_convert_rh_links
        self._fn_conv_links.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._fn_conv_links.restype = ctypes.c_int

        self._fn_v4 = self.lib.spatialrt_cuda_render_lightfield_v4_batch
        self._fn_v4.argtypes = (
            [ctypes.c_void_p] * 9
            + [ctypes.c_uint64] * 2
            + [ctypes.c_void_p] * 11
            + [ctypes.c_int] * 12
            + [ctypes.c_float] * 3
            + [ctypes.c_int] * 3
            + [ctypes.c_void_p]
        )
        self._fn_v4.restype = ctypes.c_int

        self._fn_sensor_dr = self.lib.spatialrt_cuda_apply_sensor_dr_batch
        self._fn_sensor_dr.argtypes = (
            [ctypes.c_void_p] * 6
            + [ctypes.c_int] * 7
            + [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p]
        )
        self._fn_sensor_dr.restype = ctypes.c_int

        self.W = int(cfg.width)
        self.H = int(cfg.height)
        shared_mesh = shared_scene_tensors is not None and "v5_mesh_info" in shared_scene_tensors
        if shared_mesh:
            md = {}
            self._has_user_dyn, self.num_links, self.V, self.T, names = shared_scene_tensors["v5_mesh_info"]
            self.link_names = list(names)
            if dynamic_meshes is not None and dynamic_meshes.num_links and (
                dynamic_meshes.num_links != self.num_links or dynamic_meshes._v_offset != self.V
                or sum(map(len, dynamic_meshes._tris)) != self.T
            ):
                raise ValueError("shared v5 mesh dimensions differ from the supplied registry")
        else:
            self._has_user_dyn = dynamic_meshes is not None and dynamic_meshes.num_links > 0
            reg = dynamic_meshes if self._has_user_dyn else DynamicMeshRegistry()
            md = reg.build_dict()
            self.link_names = list(reg.link_names)
            self.num_links = int(md["num_links"])
            self.V = int(md["num_verts"])
            self.T = int(md["num_tris"])
        with torch.cuda.device(self.dev):
            if shared_scene_tensors is not None:
                if self.raster is not None and any(
                    isinstance(t, torch.Tensor) and t.device != self.dev for t in shared_scene_tensors.values()
                ):
                    raise ValueError("shared scene tensors must be on the sensor device")
                if shared_mesh:
                    torch.cuda.current_stream(self.dev).wait_event(shared_scene_tensors["v5_ready"])
                self.probes_pos = shared_scene_tensors["probes_pos"]
                self.probes_rgb = shared_scene_tensors["probes_rgb"]
                self.probes_rad = shared_scene_tensors["probes_rad"]
                self.esdf_collider: ESDFCollider | None = shared_scene_tensors.get("esdf_collider")  # type: ignore[assignment]
                self.has_esdf = self.esdf_collider is not None
                self.v_pos = shared_scene_tensors.get("v_pos")
                self.v_nrm = shared_scene_tensors.get("v_nrm")
                self.v_col = shared_scene_tensors.get("v_col")
                self.v_link = shared_scene_tensors.get("v_link")
                self.tris = shared_scene_tensors.get("tris")
                if self.raster is not None and not shared_mesh:
                    # Never combine a legacy scene's mesh with unrelated v5 attributes.
                    self.v_pos = None
            else:
                cap = np.load(Path(cfg.capsule_path), allow_pickle=False)
                if "probes_pos_cm" in cap.files:
                    p_pos_cm = cap["probes_pos_cm"].astype(np.float32)
                else:
                    pm = cap["probes_pos_m"].astype(np.float32)
                    p_pos_cm = np.stack([pm[:, 0] * 100.0, -pm[:, 1] * 100.0, pm[:, 2] * 100.0], axis=-1)
                p_rgb = cap["probes_rgb_u8"].astype(np.uint8)
                p_rad_cm = (
                    cap["probes_rad_cm"].astype(np.float32)
                    if "probes_rad_cm" in cap.files
                    else (cap["probes_rad_m"].astype(np.float32) * 100.0)
                )
                self.probes_pos = torch.from_numpy(p_pos_cm).to(self.dev).contiguous()
                self.probes_rgb = torch.from_numpy(p_rgb).to(self.dev).contiguous()
                self.probes_rad = torch.from_numpy(p_rad_cm).to(self.dev).contiguous()
                self.has_esdf = "esdf_m" in cap.files and "esdf_bounds_m" in cap.files
                if self.has_esdf:
                    self.esdf_collider = ESDFCollider(cap["esdf_m"], cap["esdf_bounds_m"], device=self.dev)
                else:
                    self.esdf_collider = None
                self.v_pos = None

            if self.v_pos is None:
                self.v_pos = torch.from_numpy(md["v_pos"]).to(self.dev).contiguous()
                self.v_nrm = torch.from_numpy(md["v_nrm"]).to(self.dev).contiguous()
                self.v_col = torch.from_numpy(md["v_col"]).to(self.dev).contiguous()
                self.v_link = torch.from_numpy(md["v_link"]).to(self.dev).contiguous()
                self.tris = torch.from_numpy(md["tris"]).to(self.dev).contiguous()

            self.P = int(self.probes_pos.shape[0])
            self.S = int(self.probes_rgb.shape[2])
            self._has_tabletop = bool((self.v_col[:, 3] < -1.5).any().item()) if self._has_user_dyn else False

            probe_arr_owner = shared_scene_tensors.get("probe_tex_array_owner") if shared_scene_tensors is not None else None
            legacy_owner = shared_scene_tensors.get("rgb_texture_owner") if shared_scene_tensors is not None else None
            if probe_arr_owner is None and self.P * 6 <= 2048 and self.S <= 16384:
                arr_h = ctypes.c_uint64()
                rgb_h = ctypes.c_uint64()
                rad_f16 = torch.empty((self.P, 6, self.S, self.S), dtype=torch.float16, device=self.dev)
                init_stream = torch.cuda.current_stream(self.dev).cuda_stream
                err = self.lib.spatialrt_cuda_create_probe_tex_array(
                    self.probes_rgb.data_ptr(),
                    self.probes_rad.data_ptr(),
                    rad_f16.data_ptr(),
                    self.P,
                    self.S,
                    ctypes.byref(arr_h),
                    ctypes.byref(rgb_h),
                    init_stream,
                )
                if err == 0 and rgb_h.value != 0:
                    probe_arr_owner = _CudaProbeTexArray(self.lib, arr_h.value, rgb_h.value, rad_f16, self.dev)

            if probe_arr_owner is None and legacy_owner is None:
                # Fallback for >341-probe city capsules exceeding CUDA 2048 layered texture limit
                tex_w = 6 * self.S
                tex_h = self.P * self.S
                pitch_px = ((tex_w + 7) // 8) * 8
                if tex_w <= 65000 and tex_h <= 65000:
                    rgba = torch.empty((tex_h, pitch_px, 4), dtype=torch.uint8, device=self.dev)
                    rgba[:, :tex_w, :3] = self.probes_rgb.permute(0, 2, 1, 3, 4).reshape(tex_h, tex_w, 3)
                    rgba[:, :tex_w, 3] = 255
                    if pitch_px > tex_w:
                        rgba[:, tex_w:, :] = 0
                    handle = ctypes.c_uint64()
                    error = self.lib.spatialrt_cuda_create_rgb_texture(
                        rgba.data_ptr(), tex_w, tex_h, pitch_px * 4, ctypes.byref(handle)
                    )
                    if error == 0:
                        legacy_owner = _CudaRgbTexture(self.lib, handle.value, rgba, self.dev)

            self._probe_tex_array_owner: _CudaProbeTexArray | None = probe_arr_owner
            self._rgb_texture_owner: _CudaRgbTexture | None = legacy_owner
            if probe_arr_owner is not None:
                self._rgb_texture = probe_arr_owner.tex_rgb
            else:
                self._rgb_texture = legacy_owner.handle if legacy_owner is not None else 0

            self._offset_pos = torch.tensor(cfg.offset_pos, dtype=torch.float32, device=self.dev).view(1, 3)
            oq = torch.tensor(cfg.offset_quat_wxyz, dtype=torch.float32, device=self.dev)
            oq_norm = oq / torch.linalg.norm(oq).clamp_min(1e-8)
            self._offset_quat = oq_norm.view(1, 4)
            self._off_pos_xyz = (float(cfg.offset_pos[0]), float(cfg.offset_pos[1]), float(cfg.offset_pos[2]))
            oq_cpu = oq_norm.detach().cpu().tolist()
            self._off_quat_wxyz = (float(oq_cpu[0]), float(oq_cpu[1]), float(oq_cpu[2]), float(oq_cpu[3]))
            self._is_opengl = 1 if cfg.convention.lower() == "opengl" else 0

            if self._is_opengl:
                self._basis_fwd = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=self.dev)
                self._basis_rgt = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=self.dev)
                self._basis_up = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=self.dev)
            else:
                self._basis_fwd = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=self.dev)
                self._basis_rgt = torch.tensor([[0.0, -1.0, 0.0]], dtype=torch.float32, device=self.dev)
                self._basis_up = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=self.dev)

            tiles_x = (self.W + TILE_SZ - 1) // TILE_SZ
            tiles_y = (self.H + TILE_SZ - 1) // TILE_SZ
            num_tiles = tiles_x * tiles_y

            self._scratch_cams, self._max_tile_tris, self._tile_list_is_u16 = _compute_v4_scratch_plan(
                self.dev,
                self.num_envs,
                self.cams_per_world,
                self._has_user_dyn,
                self.V,
                self.T,
                self.H,
                self.W,
                num_tiles,
                int(cfg.max_scratch_cams),
            )
            self._scratch_worlds = max(1, (self._scratch_cams + self.cams_per_world - 1) // self.cams_per_world)

            self.cam_scratch = torch.empty((self._scratch_cams, 20), dtype=torch.float32, device=self.dev)
            self.pv_scratch = torch.empty(
                (self._scratch_cams, max(1, self.V), 8) if self._has_user_dyn else (1, 1, 8),
                dtype=torch.float32,
                device=self.dev,
            )
            self.tile_counts = torch.empty(
                (self._scratch_cams * num_tiles,) if self._has_user_dyn else (1,),
                dtype=torch.int32,
                device=self.dev,
            )
            self.tile_lists = torch.empty(
                (self._scratch_cams * num_tiles * self._max_tile_tris,) if self._has_user_dyn else (1,),
                dtype=torch.uint16 if self._tile_list_is_u16 else torch.int32,
                device=self.dev,
            )
            self._v5 = _RasterState(self, md, num_tiles, shared_scene_tensors) if self.raster is not None else None
            self._render_batch = self._v5 or self._fn_v4
            self._lh_poses_scratch = torch.empty(
                (self._scratch_worlds, self.num_links, 7) if self._has_user_dyn else (1, 1, 7),
                dtype=torch.float32,
                device=self.dev,
            )
            self.out_rgbd_f16 = torch.empty((self.num_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev)
            self.out_obs_rgbd_f16: torch.Tensor | None = None
            self.out_rgb_u8: torch.Tensor | None = None

            self._dummy_lh_poses = torch.zeros((1, self.num_links, 7), dtype=torch.float32, device=self.dev)
            self._dummy_lh_poses[:, :, 2] = -999999.0
            self._dummy_lh_poses[:, :, 6] = 1.0

            self._pos_w_buf = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.dev)
            self._quat_w_ros_buf = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.dev)
            self._pos_w_storage_ptr = int(self._pos_w_buf.untyped_storage().data_ptr())
            self._quat_w_storage_ptr = int(self._quat_w_ros_buf.untyped_storage().data_ptr())
            self._lh_scratch_storage_ptr = int(self._lh_poses_scratch.untyped_storage().data_ptr())
            self.data = _CameraDataCompat(
                output={},
                pos_w=self._pos_w_buf,
                quat_w_ros=self._quat_w_ros_buf,
            )

            eff_dr_cfg = visual_dr if visual_dr is not None else cfg.visual_dr
            self.visual_dr: VisualDRController | None = None
            if eff_dr_cfg is not None and eff_dr_cfg.enabled:
                self.visual_dr = VisualDRController(
                    cfg=eff_dr_cfg,
                    num_cams=self.num_envs,
                    num_worlds=self.num_worlds,
                    cams_per_world=self.cams_per_world,
                    num_links=self.num_links,
                    link_names=self.link_names,
                    width=self.W,
                    height=self.H,
                    base_fov_deg=float(cfg.fov_deg),
                    max_depth_m=float(cfg.max_depth_m),
                    device=self.dev,
                    allow_cam_geom_dr=True,
                )
                if eff_dr_cfg.has_sensor_post_dr:
                    self.out_obs_rgbd_f16 = torch.empty(
                        (self.num_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev
                    )
                self._sync_camera_data_intrinsics()

    # ---- Isaac Lab 2.x & 3.0 SensorBase / TiledCamera Drop-In Compatibility Interface ----
    has_debug_vis_implementation: bool = False
    supports_batch_update: bool = False
    is_initialized: bool = True
    _is_visualizing: bool = False

    @property
    def device(self) -> str:
        return str(self.dev)

    @property
    def num_instances(self) -> int:
        return self.num_envs

    @property
    def image_shape(self) -> tuple[int, int]:
        return (self.H, self.W)

    def _sync_camera_data_intrinsics(self) -> None:
        if self.visual_dr is not None:
            self.data.focal_px = self.visual_dr.cam_intrinsics[:, 0]
            self.data.principal_point_px = self.visual_dr.cam_intrinsics[:, 1:3]
            self.data.fov_deg = self.visual_dr.fov_deg_eff
            self.data.intrinsic_matrices = self.visual_dr.build_intrinsic_matrices()

    def reset(self, env_ids=None, seed: int | None = None, *args, cam_ids=None, **kwargs) -> None:
        if self.visual_dr is not None:
            seed_val = int(seed) if (isinstance(seed, int) and not isinstance(seed, bool)) else None
            self.visual_dr.reset(env_ids=env_ids, seed=seed_val, cam_ids=cam_ids)
            self._sync_camera_data_intrinsics()

    def update(self, dt: float = 0.0, force_recompute: bool = False, *args, **kwargs) -> None:
        pass

    def set_debug_vis(self, debug_vis: bool) -> bool:
        return False

    def _clear_callbacks(self) -> None:
        pass

    def export_shared_tensors(self) -> dict[str, object]:
        """Shares static LightField + dynamic link mesh buffers across multi-camera rigs with 0 extra VRAM."""
        return {
            "probes_pos": self.probes_pos,
            "probes_rgb": self.probes_rgb,
            "probes_rad": self.probes_rad,
            "probe_tex_array_owner": self._probe_tex_array_owner,
            "rgb_texture_owner": self._rgb_texture_owner,
            "esdf_collider": self.esdf_collider,
            "v_pos": self.v_pos,
            "v_nrm": self.v_nrm,
            "v_col": self.v_col,
            "v_link": self.v_link,
            "tris": self.tris,
            **({
                "v5_mesh_info": (self._has_user_dyn, self.num_links, self.V, self.T, tuple(self.link_names)),
                "raster_options": self.raster,
                "v5_buffers": self._v5.buffers,
                "mesh_texture_owner": self._v5.texture,
                "v5_ready": self._v5.ready,
            } if self._v5 is not None else {"raster_options": None}),
        }

    def convert_rh_cam_to_cuda_deg(
        self,
        base_pos_w: torch.Tensor,
        base_quat_wxyz: torch.Tensor,
        env_origins: torch.Tensor | None = None,
        cams_per_world: int | None = None,
    ) -> torch.Tensor:
        if not isinstance(base_pos_w, torch.Tensor):
            raise ValueError(f"base_pos_w must be a torch.Tensor, got {type(base_pos_w).__name__}")
        if not isinstance(base_quat_wxyz, torch.Tensor):
            raise ValueError(f"base_quat_wxyz must be a torch.Tensor, got {type(base_quat_wxyz).__name__}")
        if base_pos_w.device != base_quat_wxyz.device:
            raise ValueError(
                f"base_pos_w ({base_pos_w.device}) and base_quat_wxyz ({base_quat_wxyz.device}) must share a device."
            )
        if base_pos_w.ndim == 1:
            if base_pos_w.shape[0] != 3:
                raise ValueError(f"1D base_pos_w must have shape (3,), got {tuple(base_pos_w.shape)}")
            bp_2d = base_pos_w.view(1, 3)
            bp_rows = 1
        elif base_pos_w.ndim == 2 and base_pos_w.shape[1] == 3 and base_pos_w.shape[0] >= 1:
            bp_2d = base_pos_w
            bp_rows = int(base_pos_w.shape[0])
        else:
            raise ValueError(f"base_pos_w must have shape (3,), (1, 3), or (N_cams, 3), got {tuple(base_pos_w.shape)}")

        if base_quat_wxyz.ndim == 1:
            if base_quat_wxyz.shape[0] != 4:
                raise ValueError(f"1D base_quat_wxyz must have shape (4,), got {tuple(base_quat_wxyz.shape)}")
            bq_2d = base_quat_wxyz.view(1, 4)
            bq_rows = 1
        elif base_quat_wxyz.ndim == 2 and base_quat_wxyz.shape[1] == 4 and base_quat_wxyz.shape[0] >= 1:
            bq_2d = base_quat_wxyz
            bq_rows = int(base_quat_wxyz.shape[0])
        else:
            raise ValueError(
                f"base_quat_wxyz must have shape (4,), (1, 4), or (N_cams, 4), got {tuple(base_quat_wxyz.shape)}"
            )

        if bp_rows != bq_rows and bp_rows != 1 and bq_rows != 1:
            raise ValueError(
                f"base_pos_w shape {tuple(base_pos_w.shape)} and base_quat_wxyz shape {tuple(base_quat_wxyz.shape)} "
                f"have incompatible batch sizes ({bp_rows} vs {bq_rows})."
            )
        n = bp_rows if bp_rows >= bq_rows else bq_rows
        k_cams = self.cams_per_world if cams_per_world is None else _validate_positive_int("cams_per_world", cams_per_world)
        n_worlds = (n + k_cams - 1) // k_cams

        bp_f32 = bp_2d if bp_2d.dtype == torch.float32 else bp_2d.to(torch.float32)
        bq_f32 = bq_2d if bq_2d.dtype == torch.float32 else bq_2d.to(torch.float32)
        bp_exp = bp_f32.expand(n, 3)
        bq_exp = bq_f32.expand(n, 4)

        pos_loc = _apply_env_origins_2d(bp_exp, env_origins, n, k_cams, n_worlds, subtract=True)
        q_base = F.normalize(bq_exp, dim=-1)
        if self.visual_dr is not None and self.visual_dr.cfg.has_cam_extrinsics_dr:
            if n > self.num_envs:
                raise ValueError(f"Requested n_cams={n} > max_envs={self.num_envs}")
            off_pos = self._offset_pos + self.visual_dr.ext_pos_delta_m[:n]
            off_quat = F.normalize(_quat_mul_wxyz(self._offset_quat.expand(n, 4), self.visual_dr.ext_quat_delta[:n]), dim=-1)
        else:
            off_pos = self._offset_pos.expand_as(pos_loc)
            off_quat = self._offset_quat.expand_as(q_base)
        cam_pos_m = pos_loc + _quat_rotate_wxyz(q_base, off_pos)
        cam_q = F.normalize(_quat_mul_wxyz(q_base, off_quat), dim=-1)

        self.data.pos_w = _apply_env_origins_2d(cam_pos_m, env_origins, n, k_cams, n_worlds, subtract=False)
        self.data.quat_w_ros = cam_q

        f_rh = _quat_rotate_wxyz(cam_q, self._basis_fwd.expand(n, 3))
        r_rh = _quat_rotate_wxyz(cam_q, self._basis_rgt.expand(n, 3))
        u_rh = _quat_rotate_wxyz(cam_q, self._basis_up.expand(n, 3))

        fx, fy, fz = f_rh[:, 0], -f_rh[:, 1], f_rh[:, 2]
        rz = r_rh[:, 2]
        uz = u_rh[:, 2]

        rad2deg = 180.0 / 3.141592653589793
        pitch_deg = torch.asin(fz.clamp(-1.0, 1.0)) * rad2deg
        yaw_deg = torch.atan2(fy, fx) * rad2deg
        roll_deg = torch.atan2(-rz, uz) * rad2deg

        return torch.stack([
            cam_pos_m[:, 0] * 100.0,
            -cam_pos_m[:, 1] * 100.0,
            cam_pos_m[:, 2] * 100.0,
            pitch_deg,
            yaw_deg,
            roll_deg,
        ], dim=-1).contiguous()

    @staticmethod
    def convert_rh_links_to_cuda(
        link_states_w: torch.Tensor,
        env_origins: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Converts right-handed meter poses `[N_worlds, L, 7]` (`xyz_m, qw, qx, qy, qz`) to CUDA kernel coordinates."""
        if not isinstance(link_states_w, torch.Tensor) or link_states_w.ndim != 3 or link_states_w.shape[-1] < 7:
            shape_desc = tuple(link_states_w.shape) if isinstance(link_states_w, torch.Tensor) else type(link_states_w).__name__
            raise ValueError(f"link_states_w must be a 3D tensor [N_worlds, L, F>=7], got {shape_desc}")
        pos_m = link_states_w[:, :, :3]
        if env_origins is not None:
            if not isinstance(env_origins, torch.Tensor):
                raise ValueError(f"env_origins must be a torch.Tensor or None, got {type(env_origins).__name__}")
            if env_origins.device != link_states_w.device:
                raise ValueError(f"env_origins must be on device {link_states_w.device}, got {env_origins.device}")
            n_worlds = int(link_states_w.shape[0])
            if env_origins.ndim == 1:
                if env_origins.shape[0] != 3:
                    raise ValueError(
                        f"1D env_origins must have shape (3,) for N_worlds={n_worlds}, got {tuple(env_origins.shape)}"
                    )
                eo = env_origins.view(1, 1, 3)
            elif env_origins.ndim == 2 and env_origins.shape[1] == 3 and env_origins.shape[0] in (1, n_worlds):
                eo = env_origins.unsqueeze(1)
            else:
                raise ValueError(
                    f"env_origins shape {tuple(env_origins.shape)} incompatible with link_states_w "
                    f"N_worlds={n_worlds}; expected (3,), (1, 3), or ({n_worlds}, 3)."
                )
            pos_m = pos_m - eo
        q_wxyz = F.normalize(link_states_w[:, :, 3:7], dim=-1)
        qw, qx, qy, qz = q_wxyz[..., 0], q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3]
        return torch.stack([
            pos_m[..., 0] * 100.0,
            -pos_m[..., 1] * 100.0,
            pos_m[..., 2] * 100.0,
            -qx,
            qy,
            -qz,
            qw,
        ], dim=-1).contiguous()

    # Keep exact alias for RoboLab / Isaac Lab compatibility
    convert_isaac_links_to_cuda = convert_rh_links_to_cuda

    def _apply_sensor_post_dr(self, clean_rgbd: torch.Tensor, stream: int) -> torch.Tensor:
        assert self.visual_dr is not None and self.visual_dr.cfg.has_sensor_post_dr
        n_cams = int(clean_rgbd.shape[0])
        if self.out_obs_rgbd_f16 is None or self.out_obs_rgbd_f16.shape[0] < n_cams:
            self.out_obs_rgbd_f16 = torch.empty((self.num_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev)
        obs_buf = self.out_obs_rgbd_f16[:n_cams]
        dr = self.visual_dr
        cfg_dr = dr.cfg
        en_photo = 1 if (cfg_dr.enable_photometric_dr and dr.photo_params is not None) else 0
        en_depth = 1 if (cfg_dr.enable_depth_dr and dr.depth_params is not None) else 0
        need_halo = 1 if cfg_dr.needs_halo_tile else 0
        seed_u64 = int(dr.active_seed) & 0xFFFFFFFFFFFFFFFF
        f_idx = int(dr.frame_idx) & 0xFFFFFFFF

        pp_ptr = dr.photo_params[:n_cams].data_ptr() if (en_photo and dr.photo_params is not None) else 0
        dp_ptr = dr.depth_params[:n_cams].data_ptr() if (en_depth and dr.depth_params is not None) else 0
        bs_ptr = dr.cam_base_seeds[:n_cams].data_ptr() if dr.cam_base_seeds is not None else 0
        fi_ptr = dr.cam_frame_indices[:n_cams].data_ptr() if dr.cam_frame_indices is not None else 0
        err = self._fn_sensor_dr(
            clean_rgbd.data_ptr(),
            obs_buf.data_ptr(),
            pp_ptr,
            dp_ptr,
            bs_ptr,
            fi_ptr,
            n_cams,
            self.W,
            self.H,
            en_photo,
            en_depth,
            need_halo,
            0,
            seed_u64,
            f_idx,
            stream,
        )
        if err != 0:
            raise RuntimeError(f"SpatialRT Sensor Post-DR CUDA kernel failed with cudaError_t={err}")
        dr.frame_idx += 1
        if dr.cam_frame_indices is not None:
            dr.cam_frame_indices[:n_cams].add_(1)
        return obs_buf

    def _active_probe_tex_handles(self) -> tuple[int, int, int]:
        if self._rgb_texture != 0 and self._probe_tex_array_owner is not None:
            return (
                int(self._probe_tex_array_owner.probes_rad_f16.data_ptr()),
                int(self._probe_tex_array_owner.tex_rgb),
                0,
            )
        return 0, 0, int(self._rgb_texture)

    def render_raw_cuda(
        self,
        cam_deg_gpu: torch.Tensor,
        lh_poses_gpu: torch.Tensor | None = None,
        rgbd: bool = True,
        cams_per_world: int | None = None,
        apply_sensor_dr: bool = True,
        max_depth_m: float = 0.0,
    ) -> torch.Tensor:
        """Direct low-level CUDA launch with `[N_cams, 6]` camera poses and `[N_worlds, L, 7]` link poses.

        Note: Decoupled FP16 sensor post-DR (`enable_photometric_dr` / `enable_depth_dr`) runs when
        `rgbd=True` and `apply_sensor_dr=True`; `rgbd=False` outputs raw 3D-rendered `uint8` RGB directly.
        """
        if not isinstance(cam_deg_gpu, torch.Tensor):
            raise ValueError(f"cam_deg_gpu must be a torch.Tensor, got {type(cam_deg_gpu).__name__}")
        if cam_deg_gpu.device != self.dev:
            raise ValueError(f"cam_deg_gpu must be on device {self.dev}, got {cam_deg_gpu.device}")
        if cam_deg_gpu.ndim != 2 or cam_deg_gpu.shape[1] != 6 or cam_deg_gpu.shape[0] < 1:
            raise ValueError(f"cam_deg_gpu must have shape (N_cams, 6) with N_cams >= 1, got {tuple(cam_deg_gpu.shape)}")
        n_cams = int(cam_deg_gpu.shape[0])
        if n_cams > self.num_envs:
            raise ValueError(f"Requested n_cams={n_cams} > max_envs={self.num_envs}")
        k_cams = self.cams_per_world if cams_per_world is None else _validate_positive_int("cams_per_world", cams_per_world)
        n_worlds = (n_cams + k_cams - 1) // k_cams

        has_dyn = self._has_user_dyn and lh_poses_gpu is not None
        if has_dyn:
            assert lh_poses_gpu is not None
            if not isinstance(lh_poses_gpu, torch.Tensor):
                raise ValueError(f"lh_poses_gpu must be a torch.Tensor, got {type(lh_poses_gpu).__name__}")
            if lh_poses_gpu.device != self.dev:
                raise ValueError(f"lh_poses_gpu must be on device {self.dev}, got {lh_poses_gpu.device}")
            if lh_poses_gpu.ndim != 3 or lh_poses_gpu.shape != (n_worlds, self.num_links, 7):
                raise ValueError(
                    f"lh_poses_gpu must have shape ({n_worlds}, {self.num_links}, 7) for "
                    f"N_cams={n_cams}, cams_per_world={k_cams}, got {tuple(lh_poses_gpu.shape)}"
                )
            poses_buf = (
                lh_poses_gpu
                if (lh_poses_gpu.dtype == torch.float32 and lh_poses_gpu.is_contiguous())
                else lh_poses_gpu.to(torch.float32).contiguous()
            )
            v_cnt, t_cnt = self.V, self.T
        else:
            poses_buf = self._dummy_lh_poses
            v_cnt, t_cnt = 0, 0

        dr = self.visual_dr if (self.visual_dr is not None and self.visual_dr.cfg.has_kernel_3d_dr) else None
        if dr is not None and has_dyn:
            if k_cams != self.cams_per_world or n_worlds > self.num_worlds:
                raise ValueError(
                    f"3D VisualDR was initialized for cams_per_world={self.cams_per_world}, "
                    f"num_worlds={self.num_worlds}, but render_raw_cuda received cams_per_world={k_cams}, "
                    f"N_worlds={n_worlds} (N_cams={n_cams})."
                )

        step = _resolve_chunk_step(n_cams, self._scratch_cams, k_cams)

        if rgbd:
            out_buf = self.out_rgbd_f16[:n_cams]
        else:
            if self.out_rgb_u8 is None:
                self.out_rgb_u8 = torch.empty((self.num_envs, self.H, self.W, 3), dtype=torch.uint8, device=self.dev)
            out_buf = self.out_rgb_u8[:n_cams]

        cam_ctg = (
            cam_deg_gpu
            if (cam_deg_gpu.dtype == torch.float32 and cam_deg_gpu.is_contiguous())
            else cam_deg_gpu.to(torch.float32).contiguous()
        )
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        rad_f16_ptr, rgb_layered_tex, leg_tex = self._active_probe_tex_handles()

        has_intr = dr is not None and dr.cfg.has_cam_intrinsics_dr
        has_tbl_i = 1 if (has_dyn and self._has_tabletop) else 0
        u16_i = 1 if self._tile_list_is_u16 else 0
        sh_i = 1 if (has_dyn and self.cfg.contact_shadow) else 0
        mode_i = 1 if rgbd else 0
        fov_f = float(self.cfg.fov_deg)
        exp_f = float(self.cfg.exposure_scale)
        max_d_f = float(max_depth_m)

        if self._v5 is not None:
            self._v5.begin()
        for s in range(0, n_cams, step):
            e = min(n_cams, s + step)
            chunk_n = e - s
            w_s = s // k_cams
            w_e = (e + k_cams - 1) // k_cams
            poses_chunk = poses_buf[w_s:w_e] if has_dyn else poses_buf
            intr_ptr = dr.cam_intrinsics[s:e].data_ptr() if (dr is not None and has_intr) else 0
            lmat_ptr = dr.link_mat_dr[w_s:w_e].data_ptr() if (dr is not None and has_dyn and dr.link_mat_dr is not None) else 0
            wlgt_ptr = dr.world_light_dr[w_s:w_e].data_ptr() if (dr is not None and has_dyn and dr.world_light_dr is not None) else 0
            wtbl_ptr = dr.world_table_dr[w_s:w_e].data_ptr() if (dr is not None and has_dyn and dr.world_table_dr is not None) else 0
            err = self._render_batch(
                self.v_pos.data_ptr(),
                self.v_nrm.data_ptr(),
                self.v_col.data_ptr(),
                self.v_link.data_ptr(),
                self.tris.data_ptr(),
                self.probes_pos.data_ptr(),
                self.probes_rgb.data_ptr(),
                self.probes_rad.data_ptr(),
                rad_f16_ptr,
                rgb_layered_tex,
                leg_tex,
                poses_chunk.data_ptr(),
                cam_ctg[s:e].data_ptr(),
                intr_ptr,
                lmat_ptr,
                wlgt_ptr,
                wtbl_ptr,
                self.cam_scratch.data_ptr(),
                self.pv_scratch.data_ptr(),
                self.tile_counts.data_ptr(),
                self.tile_lists.data_ptr(),
                out_buf[s:e].data_ptr(),
                self.P,
                self.S,
                chunk_n,
                v_cnt,
                t_cnt,
                self.num_links,
                self.W,
                self.H,
                self._max_tile_tris,
                u16_i,
                has_tbl_i,
                0,
                fov_f,
                exp_f,
                max_d_f,
                sh_i,
                mode_i,
                k_cams,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"SpatialRT SplitSpace CUDA v{5 if self._v5 else 4} kernel failed with cudaError_t={err}")

        if rgbd and apply_sensor_dr and self.visual_dr is not None and self.visual_dr.cfg.has_sensor_post_dr:
            return self._apply_sensor_post_dr(out_buf, stream)
        return out_buf

    def render_from_isaac_states(
        self,
        base_pos_w: torch.Tensor,
        base_quat_wxyz: torch.Tensor,
        env_origins: torch.Tensor | None = None,
        dynamic_link_states_w: torch.Tensor | None = None,
        preconverted_lh_poses: torch.Tensor | None = None,
        cams_per_world: int | None = None,
        return_clean: bool = False,
    ) -> torch.Tensor:
        """Renders `[N_cams, H, W, 4]` FP16 RGB-D directly in GPU HBM from right-handed meter poses."""
        k_cams = self.cams_per_world if cams_per_world is None else _validate_positive_int("cams_per_world", cams_per_world)

        if not isinstance(base_pos_w, torch.Tensor):
            raise ValueError(f"base_pos_w must be a torch.Tensor, got {type(base_pos_w).__name__}")
        if base_pos_w.device != self.dev:
            raise ValueError(f"base_pos_w must be on device {self.dev}, got {base_pos_w.device}")
        if base_pos_w.ndim == 1:
            if base_pos_w.shape[0] != 3:
                raise ValueError(f"1D base_pos_w must have shape (3,), got {tuple(base_pos_w.shape)}")
            bp_rows = 1
        elif base_pos_w.ndim == 2 and base_pos_w.shape[1] == 3 and base_pos_w.shape[0] >= 1:
            bp_rows = int(base_pos_w.shape[0])
        else:
            raise ValueError(f"base_pos_w must have shape (3,), (1, 3), or (N_cams, 3), got {tuple(base_pos_w.shape)}")

        if not isinstance(base_quat_wxyz, torch.Tensor):
            raise ValueError(f"base_quat_wxyz must be a torch.Tensor, got {type(base_quat_wxyz).__name__}")
        if base_quat_wxyz.device != self.dev:
            raise ValueError(f"base_quat_wxyz must be on device {self.dev}, got {base_quat_wxyz.device}")
        if base_quat_wxyz.ndim == 1:
            if base_quat_wxyz.shape[0] != 4:
                raise ValueError(f"1D base_quat_wxyz must have shape (4,), got {tuple(base_quat_wxyz.shape)}")
            bq_rows = 1
        elif base_quat_wxyz.ndim == 2 and base_quat_wxyz.shape[1] == 4 and base_quat_wxyz.shape[0] >= 1:
            bq_rows = int(base_quat_wxyz.shape[0])
        else:
            raise ValueError(
                f"base_quat_wxyz must have shape (4,), (1, 4), or (N_cams, 4), got {tuple(base_quat_wxyz.shape)}"
            )

        if bp_rows != bq_rows and bp_rows != 1 and bq_rows != 1:
            raise ValueError(
                f"base_pos_w shape {tuple(base_pos_w.shape)} and base_quat_wxyz shape {tuple(base_quat_wxyz.shape)} "
                f"have incompatible batch sizes ({bp_rows} vs {bq_rows})."
            )
        n_cams = bp_rows if bp_rows >= bq_rows else bq_rows
        if n_cams > self.num_envs:
            raise ValueError(f"Requested n_cams={n_cams} > max_envs={self.num_envs}")
        n_worlds = (n_cams + k_cams - 1) // k_cams

        out_storage_ptrs = (self._pos_w_storage_ptr, self._quat_w_storage_ptr)
        bp = (
            base_pos_w
            if (
                base_pos_w.dtype == torch.float32
                and base_pos_w.stride(-1) == 1
                and (bp_rows == 1 or 0 <= base_pos_w.stride(0) <= _INT32_MAX)
                and int(base_pos_w.untyped_storage().data_ptr()) not in out_storage_ptrs
            )
            else base_pos_w.to(torch.float32).contiguous().clone()
        )
        bq = (
            base_quat_wxyz
            if (
                base_quat_wxyz.dtype == torch.float32
                and base_quat_wxyz.stride(-1) == 1
                and (bq_rows == 1 or 0 <= base_quat_wxyz.stride(0) <= _INT32_MAX)
                and int(base_quat_wxyz.untyped_storage().data_ptr()) not in out_storage_ptrs
            )
            else base_quat_wxyz.to(torch.float32).contiguous().clone()
        )
        bp_s0 = 0 if bp_rows == 1 else int(bp.stride(0))
        bq_s0 = 0 if bq_rows == 1 else int(bq.stride(0))

        if env_origins is not None:
            if not isinstance(env_origins, torch.Tensor):
                raise ValueError(f"env_origins must be a torch.Tensor or None, got {type(env_origins).__name__}")
            if env_origins.device != self.dev:
                raise ValueError(f"env_origins must be on device {self.dev}, got {env_origins.device}")
            if env_origins.ndim == 1:
                if env_origins.shape[0] != 3:
                    raise ValueError(
                        f"env_origins has invalid shape {tuple(env_origins.shape)} for "
                        f"N_cams={n_cams}, N_worlds={n_worlds}, cams_per_world={k_cams}; expected (3,)."
                    )
                eo_rows = 1
            elif env_origins.ndim == 2 and env_origins.shape[1] == 3 and env_origins.shape[0] >= 1:
                eo_rows = int(env_origins.shape[0])
            else:
                raise ValueError(
                    f"env_origins has invalid shape {tuple(env_origins.shape)} for "
                    f"N_cams={n_cams}, N_worlds={n_worlds}, cams_per_world={k_cams}; "
                    f"expected (3,), (1, 3), ({n_worlds}, 3), or ({n_cams}, 3)."
                )
            eo = (
                env_origins
                if (
                    env_origins.dtype == torch.float32
                    and env_origins.stride(-1) == 1
                    and (eo_rows == 1 or 0 <= env_origins.stride(0) <= _INT32_MAX)
                    and int(env_origins.untyped_storage().data_ptr()) not in out_storage_ptrs
                )
                else env_origins.to(torch.float32).contiguous().clone()
            )
            if eo_rows == 1:
                eo_s0 = 0
                world_s0 = 0
                eo_per_world = False
            elif eo_rows == n_cams:
                # Per-camera origins: cameras sharing a world are expected to have identical origins;
                # world-level dynamic link poses use the first camera's origin for each world (`stride * k_cams`).
                eo_s0 = int(eo.stride(0))
                world_s0 = eo_s0 * k_cams
                if world_s0 > _INT32_MAX:
                    eo = eo.contiguous().clone()
                    eo_s0 = int(eo.stride(0))
                    world_s0 = eo_s0 * k_cams
                    if world_s0 > _INT32_MAX:
                        raise ValueError(
                            f"env_origins world stride ({world_s0}) exceeds signed 32-bit CUDA limit ({_INT32_MAX})."
                        )
                eo_per_world = False
            elif eo_rows == n_worlds:
                eo_s0 = int(eo.stride(0))
                world_s0 = eo_s0
                eo_per_world = True
            else:
                raise ValueError(
                    f"env_origins has incompatible shape {tuple(env_origins.shape)} for "
                    f"N_cams={n_cams}, N_worlds={n_worlds}, cams_per_world={k_cams}; "
                    f"expected (3,), (1, 3), ({n_worlds}, 3), or ({n_cams}, 3)."
                )
        else:
            eo = None
            eo_s0 = 0
            world_s0 = 0
            eo_per_world = False

        has_pre_lh = self._has_user_dyn and preconverted_lh_poses is not None
        has_raw_links = self._has_user_dyn and (not has_pre_lh) and (dynamic_link_states_w is not None)
        has_dyn = has_pre_lh or has_raw_links
        if has_pre_lh:
            assert preconverted_lh_poses is not None
            if not isinstance(preconverted_lh_poses, torch.Tensor):
                raise ValueError(
                    f"preconverted_lh_poses must be a torch.Tensor, got {type(preconverted_lh_poses).__name__}"
                )
            if preconverted_lh_poses.device != self.dev:
                raise ValueError(
                    f"preconverted_lh_poses must be on device {self.dev}, got {preconverted_lh_poses.device}"
                )
            if preconverted_lh_poses.ndim != 3 or preconverted_lh_poses.shape != (n_worlds, self.num_links, 7):
                raise ValueError(
                    f"preconverted_lh_poses must have shape ({n_worlds}, {self.num_links}, 7) for "
                    f"N_cams={n_cams}, cams_per_world={k_cams}, got {tuple(preconverted_lh_poses.shape)}"
                )
            pre_lh_ctg = (
                preconverted_lh_poses
                if (
                    preconverted_lh_poses.dtype == torch.float32
                    and preconverted_lh_poses.is_contiguous()
                    and int(preconverted_lh_poses.untyped_storage().data_ptr()) not in out_storage_ptrs
                )
                else preconverted_lh_poses.to(torch.float32).contiguous().clone()
            )
            dl = None
            dl_sw = dl_sl = 0
        elif has_raw_links:
            assert dynamic_link_states_w is not None
            if not isinstance(dynamic_link_states_w, torch.Tensor):
                raise ValueError(
                    f"dynamic_link_states_w must be a torch.Tensor, got {type(dynamic_link_states_w).__name__}"
                )
            if dynamic_link_states_w.device != self.dev:
                raise ValueError(
                    f"dynamic_link_states_w must be on device {self.dev}, got {dynamic_link_states_w.device}"
                )
            if (
                dynamic_link_states_w.ndim != 3
                or dynamic_link_states_w.shape[0] != n_worlds
                or dynamic_link_states_w.shape[1] < self.num_links
                or dynamic_link_states_w.shape[2] < 7
            ):
                raise ValueError(
                    f"dynamic_link_states_w must have shape ({n_worlds}, L>={self.num_links}, F>=7) for "
                    f"N_cams={n_cams}, cams_per_world={k_cams}, got {tuple(dynamic_link_states_w.shape)}"
                )
            pre_lh_ctg = None
            dl_out_storage_ptrs = (self._lh_scratch_storage_ptr, self._pos_w_storage_ptr, self._quat_w_storage_ptr)
            dl = (
                dynamic_link_states_w
                if (
                    dynamic_link_states_w.dtype == torch.float32
                    and dynamic_link_states_w.stride(-1) == 1
                    and 0 <= dynamic_link_states_w.stride(0) <= _INT32_MAX
                    and 0 <= dynamic_link_states_w.stride(1) <= _INT32_MAX
                    and int(dynamic_link_states_w.untyped_storage().data_ptr()) not in dl_out_storage_ptrs
                )
                else dynamic_link_states_w[:, : self.num_links, :7].to(torch.float32).contiguous().clone()
            )
            dl_sw = int(dl.stride(0))
            dl_sl = int(dl.stride(1))
            if dl_sw > _INT32_MAX or dl_sl > _INT32_MAX:
                raise ValueError(
                    f"dynamic_link_states_w strides ({dl_sw}, {dl_sl}) exceed signed 32-bit CUDA limit ({_INT32_MAX})."
                )
        else:
            pre_lh_ctg = None
            dl = None
            dl_sw = dl_sl = 0

        dr = self.visual_dr
        has_ext_dr = dr is not None and dr.cfg.has_cam_extrinsics_dr
        has_intr_dr = dr is not None and dr.cfg.has_cam_intrinsics_dr
        has_3d_dr = dr is not None and dr.cfg.has_kernel_3d_dr
        has_post_dr = dr is not None and dr.cfg.has_sensor_post_dr
        has_depth_dr = has_post_dr and dr is not None and dr.cfg.enable_depth_dr
        if dr is not None and has_3d_dr and has_dyn:
            if k_cams != self.cams_per_world or n_worlds > self.num_worlds:
                raise ValueError(
                    f"3D VisualDR was initialized for cams_per_world={self.cams_per_world}, "
                    f"num_worlds={self.num_worlds}, but render_from_isaac_states received "
                    f"cams_per_world={k_cams}, N_worlds={n_worlds} (N_cams={n_cams})."
                )

        step = _resolve_chunk_step(n_cams, self._scratch_cams, k_cams)
        if has_raw_links:
            max_chunk_w = (min(n_cams, step) + k_cams - 1) // k_cams
            if max_chunk_w > int(self._lh_poses_scratch.shape[0]):
                raise ValueError(
                    f"Runtime cams_per_world={k_cams} requires {max_chunk_w} link-pose worlds per chunk "
                    f"(N_cams={n_cams}, scratch_cams={self._scratch_cams}), exceeding preallocated "
                    f"scratch capacity {int(self._lh_poses_scratch.shape[0])}; configure "
                    f"SplitSpaceCameraCfg(cams_per_world={k_cams}) at initialization."
                )

        stream = torch.cuda.current_stream(self.dev).cuda_stream
        v_cnt, t_cnt = (self.V, self.T) if has_dyn else (0, 0)
        clean_buf = self.out_rgbd_f16[:n_cams]
        rad_f16_ptr, rgb_layered_tex, leg_tex = self._active_probe_tex_handles()

        max_d = float(self.cfg.max_depth_m)
        kernel_max_d = max_d if (not has_depth_dr) else 0.0
        has_tbl_i = 1 if (has_dyn and self._has_tabletop) else 0
        u16_i = 1 if self._tile_list_is_u16 else 0
        sh_i = 1 if (has_dyn and self.cfg.contact_shadow) else 0
        fov_f = float(self.cfg.fov_deg)
        exp_f = float(self.cfg.exposure_scale)
        opx, opy, opz = self._off_pos_xyz
        oqw, oqx, oqy, oqz = self._off_quat_wxyz
        fn_prep = self._fn_prep_cams_world if eo_per_world else self._fn_prep_cams

        bp_addr = bp.data_ptr()
        bq_addr = bq.data_ptr()
        eo_addr = eo.data_ptr() if eo is not None else 0
        dl_addr = dl.data_ptr() if dl is not None else 0

        if self._v5 is not None:
            self._v5.begin()
        for s in range(0, n_cams, step):
            e = min(n_cams, s + step)
            chunk_n = e - s
            w_s = s // k_cams
            w_e = (e + k_cams - 1) // k_cams
            chunk_w = w_e - w_s

            bp_ptr = bp_addr + s * bp_s0 * 4
            bq_ptr = bq_addr + s * bq_s0 * 4
            # Every chunk starts on a world boundary (s % k_cams == 0), so w_s * world_s0 is exact
            # for broadcast (0), per-world (w_s * eo_s0), and per-camera (w_s * k_cams * eo_s0 == s * eo_s0).
            eo_ptr = (eo_addr + w_s * world_s0 * 4) if eo_addr else 0
            ep_ptr = dr.ext_pos_delta_m[s:e].data_ptr() if (dr is not None and has_ext_dr) else 0
            eq_ptr = dr.ext_quat_delta[s:e].data_ptr() if (dr is not None and has_ext_dr) else 0
            intr_ptr = dr.cam_intrinsics[s:e].data_ptr() if (dr is not None and has_intr_dr) else 0

            err = fn_prep(
                bp_ptr,
                bq_ptr,
                eo_ptr,
                ep_ptr,
                eq_ptr,
                intr_ptr,
                self.cam_scratch.data_ptr(),
                self._pos_w_buf[s:e].data_ptr(),
                self._quat_w_ros_buf[s:e].data_ptr(),
                chunk_n,
                self.W,
                self.H,
                fov_f,
                k_cams,
                self._is_opengl,
                opx, opy, opz,
                oqw, oqx, oqy, oqz,
                bp_s0,
                bq_s0,
                eo_s0,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"SpatialRT camera prep CUDA kernel failed with cudaError_t={err}")

            if has_raw_links:
                dl_ptr = dl_addr + w_s * dl_sw * 4
                err = self._fn_conv_links(
                    dl_ptr,
                    eo_ptr,
                    self._lh_poses_scratch.data_ptr(),
                    chunk_w,
                    self.num_links,
                    dl_sw,
                    dl_sl,
                    world_s0,
                    stream,
                )
                if err != 0:
                    raise RuntimeError(f"SpatialRT link conversion CUDA kernel failed with cudaError_t={err}")
                poses_ptr = self._lh_poses_scratch.data_ptr()
            elif has_pre_lh:
                assert pre_lh_ctg is not None
                poses_ptr = pre_lh_ctg[w_s:w_e].data_ptr()
            else:
                poses_ptr = self._dummy_lh_poses.data_ptr()

            lmat_ptr = dr.link_mat_dr[w_s:w_e].data_ptr() if (dr is not None and has_3d_dr and has_dyn and dr.link_mat_dr is not None) else 0
            wlgt_ptr = dr.world_light_dr[w_s:w_e].data_ptr() if (dr is not None and has_3d_dr and has_dyn and dr.world_light_dr is not None) else 0
            wtbl_ptr = dr.world_table_dr[w_s:w_e].data_ptr() if (dr is not None and has_3d_dr and has_dyn and dr.world_table_dr is not None) else 0

            err = self._render_batch(
                self.v_pos.data_ptr(),
                self.v_nrm.data_ptr(),
                self.v_col.data_ptr(),
                self.v_link.data_ptr(),
                self.tris.data_ptr(),
                self.probes_pos.data_ptr(),
                self.probes_rgb.data_ptr(),
                self.probes_rad.data_ptr(),
                rad_f16_ptr,
                rgb_layered_tex,
                leg_tex,
                poses_ptr,
                0,
                0,
                lmat_ptr,
                wlgt_ptr,
                wtbl_ptr,
                self.cam_scratch.data_ptr(),
                self.pv_scratch.data_ptr(),
                self.tile_counts.data_ptr(),
                self.tile_lists.data_ptr(),
                clean_buf[s:e].data_ptr(),
                self.P,
                self.S,
                chunk_n,
                v_cnt,
                t_cnt,
                self.num_links,
                self.W,
                self.H,
                self._max_tile_tris,
                u16_i,
                has_tbl_i,
                1,
                fov_f,
                exp_f,
                kernel_max_d,
                sh_i,
                1,
                k_cams,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"SpatialRT SplitSpace CUDA v{5 if self._v5 else 4} kernel failed with cudaError_t={err}")

        self.data.pos_w = self._pos_w_buf[:n_cams]
        self.data.quat_w_ros = self._quat_w_ros_buf[:n_cams]

        if has_post_dr:
            obs_buf = self._apply_sensor_post_dr(clean_buf, stream)
            obs_rgb = obs_buf[..., :3]
            obs_depth = obs_buf[..., 3:4]
            clean_rgb = clean_buf[..., :3]
            clean_depth = clean_buf[..., 3:4].clamp(0.0, max_d) if has_depth_dr else clean_buf[..., 3:4]
        else:
            obs_buf = clean_buf
            obs_rgb = obs_buf[..., :3]
            obs_depth = obs_buf[..., 3:4]
            clean_rgb = obs_rgb
            clean_depth = obs_depth

        self.data.output = {
            "rgb": obs_rgb,
            "distance_to_image_plane": obs_depth,
            "rgbd": obs_buf,
            "clean_rgb": clean_rgb,
            "clean_depth": clean_depth,
            "clean_rgbd": clean_buf,
        }
        return clean_buf if return_clean else obs_buf

    def query_esdf_clearance_m(
        self,
        points_w: torch.Tensor,
        env_origins: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.has_esdf or self.esdf_collider is None:
            raise RuntimeError("This scene capsule does not include a precomputed 3D-ESDF grid.")
        return self.esdf_collider.query_clearance_m(points_w, env_origins=env_origins)


class GBufferSplitSpaceSensor(_RasterSensor):
    """Mode A Live G-Buffer SplitSpace Compositor: fuses live UE 5.8.2 `(bg_rgb, bg_depth_cm)` buffers
    with `N` concurrent dynamic articulated robots & interactive items in GPU HBM.
    """

    def __new__(
        cls,
        dynamic_meshes: DynamicMeshRegistry,
        bg_rgb_u8: np.ndarray | torch.Tensor,
        bg_depth_cm: np.ndarray | torch.Tensor,
        max_envs: int,
        fov_deg: float = 78.0,
        exposure_scale: float = 0.96,
        cams_per_world: int = 1,
        device: str | torch.device = "cuda:0",
        *,
        max_depth_m: float = 25.0,
        visual_dr: VisualDRCfg | None = None,
        raster: RasterOptions | str | None = None,
    ) -> "GBufferSplitSpaceSensor":
        if cls is GBufferSplitSpaceSensor and str(device).lower().startswith("metal"):
            if raster is not None or _select_raster(raster, dynamic_meshes, default_v5=False) is not None:
                raise NotImplementedError("v5 raster options, mesh textures and culling require CUDA")
            from .metal import MetalGBufferSplitSpaceSensor

            return object.__new__(MetalGBufferSplitSpaceSensor)
        return object.__new__(cls)

    def __init__(
        self,
        dynamic_meshes: DynamicMeshRegistry,
        bg_rgb_u8: np.ndarray | torch.Tensor,
        bg_depth_cm: np.ndarray | torch.Tensor,
        max_envs: int,
        fov_deg: float = 78.0,
        exposure_scale: float = 0.96,
        cams_per_world: int = 1,
        device: str | torch.device = "cuda:0",
        *,
        max_depth_m: float = 25.0,
        visual_dr: VisualDRCfg | None = None,
        raster: RasterOptions | str | None = None,
    ) -> None:
        self.dev = _normalize_cuda_device(device)
        self.raster = _select_raster(raster, dynamic_meshes, default_v5=True)
        self.lib = _load_spatialrt_cuda_lib(
            self.dev,
            (
                "spatialrt_cuda_render_gbuffer_batch",
                "spatialrt_cuda_render_gbuffer_dr_batch",
                "spatialrt_cuda_pack_gbuffer_bg",
                "spatialrt_cuda_render_gbuffer_v4_batch",
                "spatialrt_cuda_apply_sensor_dr_batch",
            ) + _v5_symbols(self.raster, "gbuffer"),
        )
        self._fn = self.lib.spatialrt_cuda_render_gbuffer_batch
        self._fn.argtypes = (
            [ctypes.c_void_p] * 15
            + [ctypes.c_int] * 6
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn.restype = ctypes.c_int

        self._fn_dr = self.lib.spatialrt_cuda_render_gbuffer_dr_batch
        self._fn_dr.argtypes = (
            [ctypes.c_void_p] * 18
            + [ctypes.c_int] * 6
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn_dr.restype = ctypes.c_int

        self._fn_pack_bg = self.lib.spatialrt_cuda_pack_gbuffer_bg
        self._fn_pack_bg.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        self._fn_pack_bg.restype = ctypes.c_int

        self._fn_v4 = self.lib.spatialrt_cuda_render_gbuffer_v4_batch
        self._fn_v4.argtypes = (
            [ctypes.c_void_p] * 17
            + [ctypes.c_int] * 9
            + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        )
        self._fn_v4.restype = ctypes.c_int

        self._fn_sensor_dr = self.lib.spatialrt_cuda_apply_sensor_dr_batch
        self._fn_sensor_dr.argtypes = (
            [ctypes.c_void_p] * 6
            + [ctypes.c_int] * 7
            + [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p]
        )
        self._fn_sensor_dr.restype = ctypes.c_int

        md = dynamic_meshes.build_dict()
        self.link_names = list(dynamic_meshes.link_names)
        self.num_links = int(md["num_links"])
        self.V = int(md["num_verts"])
        self.T = int(md["num_tris"])
        self.max_envs = _validate_positive_int("max_envs", max_envs)
        self.fov_deg = float(fov_deg)
        self.exposure_scale = float(exposure_scale)
        self.cams_per_world = _validate_positive_int("cams_per_world", cams_per_world)
        self.num_worlds = max(1, (self.max_envs + self.cams_per_world - 1) // self.cams_per_world)
        self.max_depth_m = float(max_depth_m)

        with torch.cuda.device(self.dev):
            self.bg_rgb = torch.as_tensor(bg_rgb_u8, dtype=torch.uint8, device=self.dev).contiguous()
            self.bg_depth = torch.as_tensor(bg_depth_cm, dtype=torch.float32, device=self.dev).contiguous()
            if self.bg_rgb.ndim != 4 or self.bg_rgb.shape[-1] != 3 or self.bg_rgb.shape[0] < 1:
                raise ValueError(f"Expected background RGB [B>=1, H, W, 3], got {tuple(self.bg_rgb.shape)}")
            self.B_bg = int(self.bg_rgb.shape[0])
            self.H = int(self.bg_rgb.shape[1])
            self.W = int(self.bg_rgb.shape[2])
            if tuple(self.bg_depth.shape) != (self.B_bg, self.H, self.W):
                raise ValueError(
                    f"Expected background depth {(self.B_bg, self.H, self.W)}, got {tuple(self.bg_depth.shape)}"
                )

            self._bg_rgbd_f16 = torch.empty((self.B_bg, self.H, self.W, 4), dtype=torch.float16, device=self.dev)
            init_stream = torch.cuda.current_stream(self.dev).cuda_stream
            err_pack = self._fn_pack_bg(
                self.bg_rgb.data_ptr(),
                self.bg_depth.data_ptr(),
                self._bg_rgbd_f16.data_ptr(),
                self.B_bg,
                self.W,
                self.H,
                init_stream,
            )
            if err_pack != 0:
                raise RuntimeError(f"SpatialRT GBuffer background pack kernel failed with cudaError_t={err_pack}")

            self.v_pos = torch.from_numpy(md["v_pos"]).to(self.dev).contiguous()
            self.v_nrm = torch.from_numpy(md["v_nrm"]).to(self.dev).contiguous()
            self.v_col = torch.from_numpy(md["v_col"]).to(self.dev).contiguous()
            self.v_link = torch.from_numpy(md["v_link"]).to(self.dev).contiguous()
            self.tris = torch.from_numpy(md["tris"]).to(self.dev).contiguous()
            self._has_tabletop = bool((self.v_col[:, 3] < -1.5).any().item()) if (self.V > 0 and self.T > 0) else False

            tiles_x = (self.W + TILE_SZ - 1) // TILE_SZ
            tiles_y = (self.H + TILE_SZ - 1) // TILE_SZ
            num_tiles = tiles_x * tiles_y

            self._scratch_cams, self._max_tile_tris, self._tile_list_is_u16 = _compute_v4_scratch_plan(
                self.dev,
                self.max_envs,
                self.cams_per_world,
                self.V > 0 and self.T > 0,
                self.V,
                self.T,
                self.H,
                self.W,
                num_tiles,
                8192,
            )
            self.bg_indices = torch.zeros((self.max_envs,), dtype=torch.int32, device=self.dev)
            self.cam_scratch = torch.empty((self._scratch_cams, 20), dtype=torch.float32, device=self.dev)
            self.pv_scratch = torch.empty((self._scratch_cams, max(1, self.V), 8), dtype=torch.float32, device=self.dev)
            self.tile_counts = torch.empty((self._scratch_cams * num_tiles,), dtype=torch.int32, device=self.dev)
            self.tile_lists = torch.empty(
                (self._scratch_cams * num_tiles * self._max_tile_tris,),
                dtype=torch.uint16 if self._tile_list_is_u16 else torch.int32,
                device=self.dev,
            )
            self._v5 = _RasterState(self, md, num_tiles) if self.raster is not None else None
            self._render_batch = self._v5 or self._fn_v4
            self.out_rgb_u8: torch.Tensor | None = None
            self.out_rgbd_f16 = torch.empty((self.max_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev)
            self.out_obs_rgbd_f16: torch.Tensor | None = None

            self.visual_dr: VisualDRController | None = None
            if visual_dr is not None and visual_dr.enabled:
                self.visual_dr = VisualDRController(
                    cfg=visual_dr,
                    num_cams=self.max_envs,
                    num_worlds=self.num_worlds,
                    cams_per_world=self.cams_per_world,
                    num_links=self.num_links,
                    link_names=self.link_names,
                    width=self.W,
                    height=self.H,
                    base_fov_deg=self.fov_deg,
                    max_depth_m=self.max_depth_m,
                    device=self.dev,
                    allow_cam_geom_dr=False,
                )
                if visual_dr.has_sensor_post_dr:
                    self.out_obs_rgbd_f16 = torch.empty(
                        (self.max_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev
                    )

    def reset(self, env_ids=None, seed: int | None = None, *, cam_ids=None) -> None:
        if self.visual_dr is not None:
            self.visual_dr.reset(env_ids=env_ids, seed=seed, cam_ids=cam_ids)

    def render(
        self,
        lh_poses_gpu: torch.Tensor,
        cam_deg_gpu: torch.Tensor,
        bg_indices_gpu: torch.Tensor | None = None,
        rgbd: bool = True,
        apply_sensor_dr: bool = True,
    ) -> torch.Tensor:
        if not isinstance(cam_deg_gpu, torch.Tensor):
            raise ValueError(f"cam_deg_gpu must be a torch.Tensor, got {type(cam_deg_gpu).__name__}")
        if cam_deg_gpu.device != self.dev:
            raise ValueError(f"cam_deg_gpu must be on device {self.dev}, got {cam_deg_gpu.device}")
        if cam_deg_gpu.ndim != 2 or cam_deg_gpu.shape[1] != 6 or cam_deg_gpu.shape[0] < 1:
            raise ValueError(f"cam_deg_gpu must have shape (N_cams, 6) with N_cams >= 1, got {tuple(cam_deg_gpu.shape)}")
        n_cams = int(cam_deg_gpu.shape[0])
        if n_cams > self.max_envs:
            raise ValueError(f"Requested n_cams={n_cams} > max_envs={self.max_envs}")

        k_cams = self.cams_per_world
        n_worlds = (n_cams + k_cams - 1) // k_cams

        if not isinstance(lh_poses_gpu, torch.Tensor):
            raise ValueError(f"lh_poses_gpu must be a torch.Tensor, got {type(lh_poses_gpu).__name__}")
        if lh_poses_gpu.device != self.dev:
            raise ValueError(f"lh_poses_gpu must be on device {self.dev}, got {lh_poses_gpu.device}")
        if lh_poses_gpu.ndim != 3 or lh_poses_gpu.shape != (n_worlds, self.num_links, 7):
            raise ValueError(
                f"lh_poses_gpu must have shape ({n_worlds}, {self.num_links}, 7) for "
                f"N_cams={n_cams}, cams_per_world={k_cams}, got {tuple(lh_poses_gpu.shape)}"
            )

        if bg_indices_gpu is not None:
            if not isinstance(bg_indices_gpu, torch.Tensor):
                raise ValueError(f"bg_indices_gpu must be a torch.Tensor or None, got {type(bg_indices_gpu).__name__}")
            if bg_indices_gpu.device != self.dev:
                raise ValueError(f"bg_indices_gpu must be on device {self.dev}, got {bg_indices_gpu.device}")
            if bg_indices_gpu.ndim != 1 or bg_indices_gpu.shape[0] != n_cams or bg_indices_gpu.dtype != torch.int32:
                raise ValueError(
                    f"bg_indices_gpu must be 1D int32 tensor of shape ({n_cams},), "
                    f"got shape={tuple(bg_indices_gpu.shape)} dtype={bg_indices_gpu.dtype}"
                )
            bg_idx = bg_indices_gpu if bg_indices_gpu.is_contiguous() else bg_indices_gpu.contiguous()
        else:
            bg_idx = self.bg_indices[:n_cams]

        step = _resolve_chunk_step(n_cams, self._scratch_cams, k_cams)

        if rgbd:
            out_buf = self.out_rgbd_f16[:n_cams]
        else:
            if self.out_rgb_u8 is None:
                self.out_rgb_u8 = torch.empty((self.max_envs, self.H, self.W, 3), dtype=torch.uint8, device=self.dev)
            out_buf = self.out_rgb_u8[:n_cams]
        poses_ctg = (
            lh_poses_gpu
            if (lh_poses_gpu.dtype == torch.float32 and lh_poses_gpu.is_contiguous())
            else lh_poses_gpu.to(torch.float32).contiguous()
        )
        cam_ctg = (
            cam_deg_gpu
            if (cam_deg_gpu.dtype == torch.float32 and cam_deg_gpu.is_contiguous())
            else cam_deg_gpu.to(torch.float32).contiguous()
        )
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        dr = self.visual_dr if (self.visual_dr is not None and self.visual_dr.cfg.has_kernel_3d_dr) else None
        has_tbl_i = 1 if self._has_tabletop else 0
        u16_i = 1 if self._tile_list_is_u16 else 0
        mode_i = 1 if rgbd else 0

        if self._v5 is not None:
            self._v5.begin()
        for s in range(0, n_cams, step):
            e = min(n_cams, s + step)
            chunk_n = e - s
            w_s = s // k_cams
            w_e = (e + k_cams - 1) // k_cams
            poses_chunk = poses_ctg[w_s:w_e]
            lmat_ptr = dr.link_mat_dr[w_s:w_e].data_ptr() if (dr is not None and dr.link_mat_dr is not None) else 0
            wlgt_ptr = dr.world_light_dr[w_s:w_e].data_ptr() if (dr is not None and dr.world_light_dr is not None) else 0
            wtbl_ptr = dr.world_table_dr[w_s:w_e].data_ptr() if (dr is not None and dr.world_table_dr is not None) else 0
            err = self._render_batch(
                self.v_pos.data_ptr(),
                self.v_nrm.data_ptr(),
                self.v_col.data_ptr(),
                self.v_link.data_ptr(),
                self.tris.data_ptr(),
                self._bg_rgbd_f16.data_ptr(),
                poses_chunk.data_ptr(),
                cam_ctg[s:e].data_ptr(),
                bg_idx[s:e].data_ptr(),
                lmat_ptr,
                wlgt_ptr,
                wtbl_ptr,
                self.cam_scratch.data_ptr(),
                self.pv_scratch.data_ptr(),
                self.tile_counts.data_ptr(),
                self.tile_lists.data_ptr(),
                out_buf[s:e].data_ptr(),
                chunk_n,
                self.V,
                self.T,
                self.num_links,
                self.W,
                self.H,
                self._max_tile_tris,
                u16_i,
                has_tbl_i,
                self.fov_deg,
                self.exposure_scale,
                mode_i,
                k_cams,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"SpatialRT GBuffer CUDA v{5 if self._v5 else 4} kernel failed with cudaError_t={err}")

        if rgbd and apply_sensor_dr and self.visual_dr is not None and self.visual_dr.cfg.has_sensor_post_dr:
            if self.out_obs_rgbd_f16 is None or self.out_obs_rgbd_f16.shape[0] < n_cams:
                self.out_obs_rgbd_f16 = torch.empty((self.max_envs, self.H, self.W, 4), dtype=torch.float16, device=self.dev)
            obs_buf = self.out_obs_rgbd_f16[:n_cams]
            dr_post = self.visual_dr
            cfg_dr = dr_post.cfg
            en_photo = 1 if (cfg_dr.enable_photometric_dr and dr_post.photo_params is not None) else 0
            en_depth = 1 if (cfg_dr.enable_depth_dr and dr_post.depth_params is not None) else 0
            need_halo = 1 if cfg_dr.needs_halo_tile else 0
            seed_u64 = int(dr_post.active_seed) & 0xFFFFFFFFFFFFFFFF
            f_idx = int(dr_post.frame_idx) & 0xFFFFFFFF
            pp_ptr = dr_post.photo_params[:n_cams].data_ptr() if (en_photo and dr_post.photo_params is not None) else 0
            dp_ptr = dr_post.depth_params[:n_cams].data_ptr() if (en_depth and dr_post.depth_params is not None) else 0
            bs_ptr = dr_post.cam_base_seeds[:n_cams].data_ptr() if dr_post.cam_base_seeds is not None else 0
            fi_ptr = dr_post.cam_frame_indices[:n_cams].data_ptr() if dr_post.cam_frame_indices is not None else 0
            err = self._fn_sensor_dr(
                out_buf.data_ptr(),
                obs_buf.data_ptr(),
                pp_ptr,
                dp_ptr,
                bs_ptr,
                fi_ptr,
                n_cams,
                self.W,
                self.H,
                en_photo,
                en_depth,
                need_halo,
                0,
                seed_u64,
                f_idx,
                stream,
            )
            if err != 0:
                raise RuntimeError(f"SpatialRT GBuffer Sensor Post-DR CUDA kernel failed with cudaError_t={err}")
            dr_post.frame_idx += 1
            if dr_post.cam_frame_indices is not None:
                dr_post.cam_frame_indices[:n_cams].add_(1)
            return obs_buf
        return out_buf


# Drop-in aliases for Isaac Lab / RoboLab scripts
RoboLabCameraCfg = SplitSpaceCameraCfg
RoboLabCudaCamera = SplitSpaceSensor
