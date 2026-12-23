# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real Hardware OpenGL 4.5 Core Profile Reference Oracle for CG-Grade SpatialRT Verification.

Renders identical RH meter-space scenes (meshes, UVs, textures, camera intrinsics/extrinsics,
near-plane clipping, backface culling, linear metric Z-depth) on the GPU's physical hardware
rasterizer (ROPs + TMUs) to provide an unbiased traditional-CG ground truth and throughput
baseline against SpatialRT CUDA.
"""
from __future__ import annotations

import ctypes
import math
import time
from typing import Any

import glfw
import numpy as np
from OpenGL import GL


_VERT_SHADER = """
#version 450 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_col;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in float in_layer;

uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_col;
out vec2 v_uv;
out float v_layer;
out float v_depth_m;

void main() {
    vec4 eye_pos = u_view * vec4(in_pos, 1.0);
    v_depth_m = -eye_pos.z;
    v_col = in_col;
    v_uv = in_uv;
    v_layer = in_layer;
    gl_Position = u_proj * eye_pos;
}
"""

_FRAG_SHADER = """
#version 450 core
in vec3 v_col;
in vec2 v_uv;
in float v_layer;
in float v_depth_m;

uniform int u_use_tex;
uniform sampler2DArray u_tex_array;

layout(location = 0) out vec4 out_rgbd;

void main() {
    vec3 rgb = v_col;
    if (u_use_tex != 0 && v_layer >= 0.0) {
        vec4 texel = texture(u_tex_array, vec3(v_uv, floor(v_layer + 0.5)));
        rgb = rgb * texel.rgb;
    }
    out_rgbd = vec4(rgb, v_depth_m);
}
"""


def _compile_program(vert_src: str, frag_src: str) -> int:
    def _compile(src: str, stage: int) -> int:
        s = GL.glCreateShader(stage)
        GL.glShaderSource(s, src)
        GL.glCompileShader(s)
        if not GL.glGetShaderiv(s, GL.GL_COMPILE_STATUS):
            log = GL.glGetShaderInfoLog(s).decode("utf-8", errors="replace")
            raise RuntimeError(f"Shader compile failed: {log}")
        return s

    vs = _compile(vert_src, GL.GL_VERTEX_SHADER)
    fs = _compile(frag_src, GL.GL_FRAGMENT_SHADER)
    prog = GL.glCreateProgram()
    GL.glAttachShader(prog, vs)
    GL.glAttachShader(prog, fs)
    GL.glLinkProgram(prog)
    if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
        log = GL.glGetProgramInfoLog(prog).decode("utf-8", errors="replace")
        raise RuntimeError(f"Program link failed: {log}")
    GL.glDeleteShader(vs)
    GL.glDeleteShader(fs)
    return prog


def build_opengl_view_proj(
    eye_rh_m: np.ndarray,
    fwd_rh: np.ndarray,
    right_rh: np.ndarray,
    up_rh: np.ndarray,
    W: int,
    H: int,
    focal_px: float,
    cx_px: float,
    cy_px: float,
    near_m: float = 0.012,
    far_m: float = 250.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact OpenGL RH view + projection matrices matching SpatialRT pinhole semantics.

    Returns column-major float32 (4, 4) matrices ready for glUniformMatrix4fv(..., GL_FALSE, ...).
    OpenGL eye-space uses +X=right, +Y=up, -Z=forward. After glReadPixels, flipping Y (`img[::-1]`)
    maps OpenGL pixel centers to SpatialRT's top-down `(px + 0.5, py + 0.5)` grid identically.
    """
    e = np.asarray(eye_rh_m, dtype=np.float64)
    r = np.asarray(right_rh, dtype=np.float64)
    u = np.asarray(up_rh, dtype=np.float64)
    f = np.asarray(fwd_rh, dtype=np.float64)

    # Row-major view matrix V such that p_eye = V @ p_world
    V = np.eye(4, dtype=np.float64)
    V[0, :3] = r
    V[1, :3] = u
    V[2, :3] = -f
    V[0, 3] = -np.dot(r, e)
    V[1, 3] = -np.dot(u, e)
    V[2, 3] = np.dot(f, e)

    # Row-major projection matrix P
    P = np.zeros((4, 4), dtype=np.float64)
    P[0, 0] = 2.0 * focal_px / float(W)
    P[0, 2] = -(2.0 * cx_px / float(W) - 1.0)
    P[1, 1] = 2.0 * focal_px / float(H)
    P[1, 2] = -(1.0 - 2.0 * cy_px / float(H))
    P[2, 2] = -(far_m + near_m) / (far_m - near_m)
    P[2, 3] = -2.0 * far_m * near_m / (far_m - near_m)
    P[3, 2] = -1.0

    # Transpose to column-major for OpenGL GL_FALSE upload
    return np.ascontiguousarray(V.T, dtype=np.float32), np.ascontiguousarray(P.T, dtype=np.float32)


def camera_basis_from_quat_wxyz(
    pos_m: np.ndarray, quat_wxyz: np.ndarray, convention: str = "ros"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact match to SpatialRT `k_prepare_isaac_cameras` RH basis extraction."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    if convention == "opengl":
        fwd = -R[:, 2]
        right = R[:, 0]
        up = R[:, 1]
    else:  # ros: +X fwd, +Y left, +Z up
        fwd = R[:, 0]
        right = -R[:, 1]
        up = R[:, 2]
    return np.asarray(pos_m, dtype=np.float64), fwd, right, up


class OpenGL45Oracle:
    """Headless Hardware OpenGL 4.5 RGBA32F + DEPTH32F FBO reference renderer."""

    def __init__(self, width: int, height: int) -> None:
        if not glfw.init():
            raise RuntimeError("glfw.init() failed")
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 5)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        self.win = glfw.create_window(max(16, width), max(16, height), "SpatialRT_GL45_Oracle", None, None)
        if not self.win:
            glfw.terminate()
            raise RuntimeError("glfw.create_window() failed")
        glfw.make_context_current(self.win)
        self.renderer_name = GL.glGetString(GL.GL_RENDERER).decode("utf-8", errors="replace")
        self.gl_version = GL.glGetString(GL.GL_VERSION).decode("utf-8", errors="replace")

        self.prog = _compile_program(_VERT_SHADER, _FRAG_SHADER)
        self.u_view = GL.glGetUniformLocation(self.prog, "u_view")
        self.u_proj = GL.glGetUniformLocation(self.prog, "u_proj")
        self.u_use_tex = GL.glGetUniformLocation(self.prog, "u_use_tex")
        self.u_tex_array = GL.glGetUniformLocation(self.prog, "u_tex_array")

        self.W = 0
        self.H = 0
        self.fbo = GL.glGenFramebuffers(1)
        self.color_tex = GL.glGenTextures(1)
        self.depth_rb = GL.glGenRenderbuffers(1)
        self.resize(width, height)

        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)
        self.ebo = GL.glGenBuffers(1)
        self.tex_array = None
        self.num_indices = 0

    def resize(self, width: int, height: int) -> None:
        if width == self.W and height == self.H:
            return
        self.W, self.H = int(width), int(height)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.color_tex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA32F, self.W, self.H, 0, GL.GL_RGBA, GL.GL_FLOAT, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.color_tex, 0)

        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.depth_rb)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT32F, self.W, self.H)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, self.depth_rb)
        status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
        if status != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"FBO incomplete: {hex(status)}")
        GL.glViewport(0, 0, self.W, self.H)

    def upload_mesh(
        self,
        verts_m: np.ndarray,
        tris: np.ndarray,
        colors_rgb: np.ndarray,
        uvs: np.ndarray | None = None,
        tex_layers: np.ndarray | None = None,
    ) -> None:
        V = len(verts_m)
        uv = np.zeros((V, 2), dtype=np.float32) if uvs is None else np.asarray(uvs, dtype=np.float32).reshape(V, 2)
        lay = np.full((V, 1), -1.0, dtype=np.float32) if tex_layers is None else np.asarray(tex_layers, dtype=np.float32).reshape(V, 1)
        packed = np.concatenate([
            np.asarray(verts_m, dtype=np.float32).reshape(V, 3),
            np.asarray(colors_rgb, dtype=np.float32).reshape(V, 3),
            uv,
            lay,
        ], axis=1)
        packed = np.ascontiguousarray(packed, dtype=np.float32)
        idx = np.ascontiguousarray(tris, dtype=np.uint32).reshape(-1)
        self.num_indices = int(idx.size)

        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, packed.nbytes, packed, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL.GL_STATIC_DRAW)

        stride = 9 * 4
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(12))
        GL.glEnableVertexAttribArray(2)
        GL.glVertexAttribPointer(2, 2, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(24))
        GL.glEnableVertexAttribArray(3)
        GL.glVertexAttribPointer(3, 1, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(32))
        GL.glBindVertexArray(0)

    def upload_texture_array(self, textures_rgba_u8: np.ndarray, filter_linear: bool = True, wrap_repeat: bool = True) -> None:
        """Upload [K, TH, TW, 4] uint8 RGBA textures as GL_TEXTURE_2D_ARRAY."""
        arr = np.ascontiguousarray(textures_rgba_u8, dtype=np.uint8)
        assert arr.ndim == 4 and arr.shape[-1] == 4
        K, TH, TW, _ = arr.shape
        if self.tex_array is not None:
            GL.glDeleteTextures([self.tex_array])
        self.tex_array = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, self.tex_array)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage3D(
            GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_RGBA8, TW, TH, K, 0,
            GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, arr,
        )
        flt = GL.GL_LINEAR if filter_linear else GL.GL_NEAREST
        wrp = GL.GL_REPEAT if wrap_repeat else GL.GL_CLAMP_TO_EDGE
        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MIN_FILTER, flt)
        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MAG_FILTER, flt)
        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_WRAP_S, wrp)
        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_WRAP_T, wrp)
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, 0)

    def render_one(
        self,
        view_col: np.ndarray,
        proj_col: np.ndarray,
        *,
        clear_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0),
        clear_depth_m: float = 0.0,
        cull_mode: int = 0,
        use_tex: bool = False,
        readback: bool = True,
    ) -> np.ndarray | None:
        """Render single frame. cull_mode: 0=off, 1=GL_BACK (CCW front), 2=GL_FRONT."""
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glViewport(0, 0, self.W, self.H)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)
        if cull_mode == 0:
            GL.glDisable(GL.GL_CULL_FACE)
        else:
            GL.glEnable(GL.GL_CULL_FACE)
            GL.glFrontFace(GL.GL_CCW)
            GL.glCullFace(GL.GL_BACK if cull_mode == 1 else GL.GL_FRONT)

        GL.glClearColor(clear_rgb[0], clear_rgb[1], clear_rgb[2], clear_depth_m)
        GL.glClearDepth(1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        GL.glUseProgram(self.prog)
        GL.glUniformMatrix4fv(self.u_view, 1, GL.GL_FALSE, view_col)
        GL.glUniformMatrix4fv(self.u_proj, 1, GL.GL_FALSE, proj_col)
        GL.glUniform1i(self.u_use_tex, 1 if (use_tex and self.tex_array is not None) else 0)
        if use_tex and self.tex_array is not None:
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, self.tex_array)
            GL.glUniform1i(self.u_tex_array, 0)

        GL.glBindVertexArray(self.vao)
        GL.glDrawElements(GL.GL_TRIANGLES, self.num_indices, GL.GL_UNSIGNED_INT, None)
        GL.glBindVertexArray(0)

        if not readback:
            return None
        raw = GL.glReadPixels(0, 0, self.W, self.H, GL.GL_RGBA, GL.GL_FLOAT)
        img = np.frombuffer(raw, dtype=np.float32).reshape(self.H, self.W, 4)
        return np.ascontiguousarray(img[::-1])

    def bench_batch(
        self,
        views_col: list[np.ndarray],
        proj_col: np.ndarray,
        *,
        cull_mode: int = 1,
        use_tex: bool = False,
        warmup: int = 5,
        iters: int = 20,
    ) -> float:
        """Device-resident OpenGL 4.5 FBO draw-only FPS (no glReadPixels, glFinish at end)."""
        N = len(views_col)
        for _ in range(warmup):
            for v in views_col:
                self.render_one(v, proj_col, cull_mode=cull_mode, use_tex=use_tex, readback=False)
        GL.glFinish()
        t0 = time.perf_counter()
        for _ in range(iters):
            for v in views_col:
                self.render_one(v, proj_col, cull_mode=cull_mode, use_tex=use_tex, readback=False)
        GL.glFinish()
        dt = time.perf_counter() - t0
        return float(N * iters / max(dt, 1e-9))

    def close(self) -> None:
        if self.tex_array is not None:
            GL.glDeleteTextures([self.tex_array])
        GL.glDeleteBuffers(1, [self.vbo])
        GL.glDeleteBuffers(1, [self.ebo])
        GL.glDeleteVertexArrays(1, [self.vao])
        GL.glDeleteRenderbuffers(1, [self.depth_rb])
        GL.glDeleteTextures([self.color_tex])
        GL.glDeleteFramebuffers(1, [self.fbo])
        GL.glDeleteProgram(self.prog)
        glfw.destroy_window(self.win)
        glfw.terminate()
