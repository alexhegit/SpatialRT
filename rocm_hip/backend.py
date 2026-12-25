# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build/load helpers and a minimal reusable-buffer Mode-B sensor API."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import Any

# fcntl is Unix-only; import lazily inside the build lock so merely importing
# this module does not break Windows / non-ROCm environments.

_ROOT = Path(__file__).resolve().parent
_STAMP_NAME = ".build-fingerprint.json"
_LOCK_NAME = ".build.lock"
_FINGERPRINT_FORMAT = 1
_LOADED_FINGERPRINT: dict[str, Any] | None = None
_SOURCE_FILES = (
    "CMakeLists.txt",
    "setup.py",
    "backend.py",
    "csrc/splitspace_kernels_hip.h",
    "csrc/splitspace_kernels_hip.hip",
    "csrc/torch_adapter.cpp",
)


def _requested_arch() -> str:
    cmake_arch = os.environ.get("CMAKE_HIP_ARCHITECTURES")
    torch_arch = os.environ.get("PYTORCH_ROCM_ARCH")
    if cmake_arch and torch_arch and cmake_arch != torch_arch:
        raise RuntimeError("CMAKE_HIP_ARCHITECTURES and PYTORCH_ROCM_ARCH must match")
    arch = cmake_arch or torch_arch
    if not arch:
        raise RuntimeError("Set CMAKE_HIP_ARCHITECTURES or PYTORCH_ROCM_ARCH")
    return arch


def _tool_identity(command: list[str]) -> str:
    executable = shutil.which(command[0])
    if executable is None:
        return "not-found"
    try:
        result = subprocess.run(
            [executable, *command[1:]],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return f"{executable}:error:{type(error).__name__}"
    output = "\n".join(part.strip() for part in (result.stdout, result.stderr) if part.strip())
    return f"{executable}:exit={result.returncode}:{output}"


def _runtime_identity() -> dict[str, str]:
    torch = importlib.import_module("torch")
    return {
        "torch_version": str(torch.__version__),
        "torch_hip_version": str(torch.version.hip),
        "python_version": platform.python_version(),
        "python_soabi": str(sysconfig.get_config_var("SOABI")),
        "python_ext_suffix": str(sysconfig.get_config_var("EXT_SUFFIX")),
        "hipcc": _tool_identity(["hipcc", "--version"]),
        "cmake": _tool_identity(["cmake", "--version"]),
    }


def _build_fingerprint(root: Path, arch: str) -> dict[str, Any]:
    source_hashes = {
        relative: hashlib.sha256((root / relative).read_bytes()).hexdigest()
        for relative in _SOURCE_FILES
    }
    inputs = {
        "architecture": {
            "CMAKE_HIP_ARCHITECTURES": os.environ.get("CMAKE_HIP_ARCHITECTURES"),
            "PYTORCH_ROCM_ARCH": os.environ.get("PYTORCH_ROCM_ARCH"),
            "effective": arch,
        },
        "build_options": {
            "ROCM_HOME": os.environ.get("ROCM_HOME"),
            "SPATIALRT_HIP_QUALIFICATION": os.environ.get("SPATIALRT_HIP_QUALIFICATION", "0"),
        },
        "runtime": _runtime_identity(),
        "source_sha256": source_hashes,
    }
    encoded = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "format": _FINGERPRINT_FORMAT,
        "fingerprint": hashlib.sha256(encoded).hexdigest(),
        "inputs": inputs,
    }


def _artifacts_complete(root: Path) -> bool:
    extensions = list(root.glob("_C*.so"))
    return (
        (root / "_lib" / "libspatialrt_hip.so").is_file()
        and (root / "_include" / "splitspace_kernels_hip.h").is_file()
        and len(extensions) == 1
    )


def _read_stamp(root: Path) -> dict[str, Any] | None:
    try:
        value = json.loads((root / _STAMP_NAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _require_controlled_root(root: Path) -> Path:
    resolved = root.resolve()
    if resolved.name != "rocm_hip":
        raise RuntimeError("refusing to manage build artifacts outside a rocm_hip directory")
    return resolved


def _clean_build_artifacts(root: Path) -> None:
    root = _require_controlled_root(root)
    for directory_name in ("build", "_lib", "_include"):
        shutil.rmtree(root / directory_name, ignore_errors=True)
    for extension in root.glob("_C*.so"):
        extension.unlink(missing_ok=True)
    (root / _STAMP_NAME).unlink(missing_ok=True)
    for temporary_stamp in root.glob(f"{_STAMP_NAME}.tmp-*"):
        temporary_stamp.unlink(missing_ok=True)


def _write_stamp_atomic(root: Path, stamp: dict[str, Any]) -> None:
    root = _require_controlled_root(root)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f"{_STAMP_NAME}.tmp-", dir=root)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(stamp, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, root / _STAMP_NAME)
    finally:
        temporary.unlink(missing_ok=True)


def ensure_spatialrt_hip_lib(*, build: bool = True) -> Path:
    """Return the core library, optionally building core and PyTorch adapter.

    No ROCm or torch import occurs until this function is explicitly called.
    """
    global _LOADED_FINGERPRINT
    import fcntl

    root = _require_controlled_root(_ROOT)
    library = root / "_lib" / "libspatialrt_hip.so"
    with (root / _LOCK_NAME).open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        arch = _requested_arch()
        fingerprint = _build_fingerprint(root, arch)
        loaded_module = sys.modules.get("rocm_hip._C")
        if loaded_module is not None:
            if _LOADED_FINGERPRINT is None:
                raise RuntimeError(
                    "loaded rocm_hip._C identity cannot be proven; restart the process"
                )
            if _LOADED_FINGERPRINT != fingerprint:
                raise RuntimeError(
                    "requested ROCm build fingerprint differs from the loaded module; restart the process"
                )
            if not _artifacts_complete(root) or _read_stamp(root) != fingerprint:
                raise RuntimeError(
                    "ROCm artifact changed after the module was loaded; restart or rebuild in a fresh process"
                )
            return library
        if _LOADED_FINGERPRINT is not None:
            raise RuntimeError(
                "loaded rocm_hip._C identity cannot be proven after module removal; restart the process"
            )

        if _artifacts_complete(root) and _read_stamp(root) == fingerprint:
            importlib.import_module("rocm_hip._C")
            _LOADED_FINGERPRINT = fingerprint
            if not _artifacts_complete(root) or _read_stamp(root) != fingerprint:
                raise RuntimeError(
                    "ROCm artifact changed while loading the module; restart the process"
                )
            return library
        if not build:
            raise RuntimeError("ROCm/HIP backend has no matching complete build")

        _clean_build_artifacts(root)
        build_dir = root / "build"
        subprocess.run([
            "cmake", "-S", str(root), "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_HIP_ARCHITECTURES={arch}",
            f"-DCMAKE_INSTALL_PREFIX={root}",
        ], check=True)
        subprocess.run([
            "cmake", "--build", str(build_dir), "--config", "Release",
            "--target", "install", "-j",
        ], check=True)
        env = os.environ.copy()
        env["PYTORCH_ROCM_ARCH"] = arch
        subprocess.run([
            sys.executable, str(root / "setup.py"), "build_ext", "--inplace", "--force",
        ], cwd=root, env=env, check=True)
        if not _artifacts_complete(root):
            raise RuntimeError("ROCm/HIP build completed without all required artifacts")
        importlib.invalidate_caches()
        importlib.import_module("rocm_hip._C")
        _LOADED_FINGERPRINT = fingerprint
        _write_stamp_atomic(root, fingerprint)
        if not _artifacts_complete(root) or _read_stamp(root) != fingerprint:
            raise RuntimeError("ROCm artifact changed before build completion; restart the process")
        return library


class SplitSpaceHipSensor:
    """Mode-B spherical light-field renderer with caller-owned reusable buffers.

    Device tensor contents (including indices) are trusted. Host-visible tensor
    metadata is checked by the extension before any allocation, pointer access,
    stream lookup, or device operation.
    """

    def __init__(self) -> None:
        ensure_spatialrt_hip_lib()

    @staticmethod
    def workspace_shapes(n: int, height: int, width: int, vertices: int) -> dict[str, tuple[int, ...]]:
        if not 1 <= n <= 1024:
            raise ValueError("physical batch must be in [1, 1024]")
        if not 1 <= height <= 2048 or not 1 <= width <= 2048:
            raise ValueError("height and width must be in [1, 2048]")
        if not 0 <= vertices <= 100000:
            raise ValueError("vertices must be in [0, 100000]")
        if n * height * width > 268435456:
            raise ValueError("total pixel bound exceeded (max 268,435,456)")
        tiles = n * ((width + 15) // 16) * ((height + 15) // 16)
        if tiles > 1048576:
            raise ValueError("tile bound exceeded (max 1,048,576 tiles; B1024 at 512²)")
        return {
            "out": (n, height, width, 4),
            "cam_scratch": (n * 80,),
            "pv_scratch": (n * vertices * 32,),
            "tile_counts": (tiles,),
            "tile_lists": (tiles * 4096 if vertices else 0,),
        }

    def render_out(self, *tensors: Any, cams_per_world: int, fov: float = 78.0,
                   exposure: float = 0.98, shadow_mode: int = 0) -> Any:
        import torch

        return torch.ops.spatialrt_hip.render_lightfield_rgbd_out_trusted(
            *tensors, cams_per_world, fov, exposure, shadow_mode
        )
