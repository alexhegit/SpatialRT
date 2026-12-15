# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only build fingerprint contracts for the standalone ROCm backend."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from rocm_hip import backend

SOURCE_FILES = (
    "CMakeLists.txt",
    "setup.py",
    "backend.py",
    "csrc/splitspace_kernels_hip.h",
    "csrc/splitspace_kernels_hip.hip",
    "csrc/torch_adapter.cpp",
)


@pytest.fixture(autouse=True)
def _reset_loaded_extension_identity(monkeypatch):
    monkeypatch.setattr(backend, "_LOADED_FINGERPRINT", None, raising=False)
    monkeypatch.delitem(sys.modules, "rocm_hip._C", raising=False)


def _source_tree(tmp_path: Path) -> Path:
    root = tmp_path / "rocm_hip"
    for relative in SOURCE_FILES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"source:{relative}\n", encoding="utf-8")
    return root


def _artifacts(root: Path) -> None:
    (root / "_lib").mkdir(parents=True, exist_ok=True)
    (root / "_include").mkdir(parents=True, exist_ok=True)
    (root / "_lib" / "libspatialrt_hip.so").write_bytes(b"lib")
    (root / "_include" / "splitspace_kernels_hip.h").write_text("header", encoding="utf-8")
    (root / "_C.test.so").write_bytes(b"extension")


def _identity(**updates: str) -> dict[str, str]:
    identity = {
        "torch_version": "2.7.1+rocm6.3",
        "torch_hip_version": "6.3.42133",
        "python_version": "3.12.8",
        "python_soabi": "cpython-312-x86_64-linux-gnu",
        "python_ext_suffix": ".cpython-312-x86_64-linux-gnu.so",
        "hipcc": "HIP version: 6.3.42133",
        "cmake": "cmake version 3.28.3",
    }
    identity.update(updates)
    return identity


def _fingerprint(monkeypatch: pytest.MonkeyPatch, root: Path, **identity: str) -> dict:
    monkeypatch.setattr(backend, "_runtime_identity", lambda: _identity(**identity))
    monkeypatch.setenv("CMAKE_HIP_ARCHITECTURES", "gfx90a")
    monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx90a")
    return backend._build_fingerprint(root, backend._requested_arch())


def test_fingerprint_binds_sources_arch_torch_and_hip(monkeypatch, tmp_path) -> None:
    root = _source_tree(tmp_path)
    baseline = _fingerprint(monkeypatch, root)

    (root / "csrc/splitspace_kernels_hip.hip").write_text("changed\n", encoding="utf-8")
    source_changed = _fingerprint(monkeypatch, root)
    monkeypatch.setenv("CMAKE_HIP_ARCHITECTURES", "gfx942")
    monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx942")
    arch_changed = backend._build_fingerprint(root, backend._requested_arch())
    monkeypatch.setenv("CMAKE_HIP_ARCHITECTURES", "gfx90a")
    monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx90a")
    torch_changed = _fingerprint(monkeypatch, root, torch_version="2.8.0+rocm6.3")
    hip_changed = _fingerprint(monkeypatch, root, torch_hip_version="6.4.0")

    assert len({
        baseline["fingerprint"], source_changed["fingerprint"], arch_changed["fingerprint"],
        torch_changed["fingerprint"], hip_changed["fingerprint"],
    }) == 5
    assert set(baseline["inputs"]["source_sha256"]) == set(SOURCE_FILES)


def test_matching_stamp_and_complete_artifacts_are_reused(monkeypatch, tmp_path) -> None:
    root = _source_tree(tmp_path)
    stamp = _fingerprint(monkeypatch, root)
    _artifacts(root)
    (root / backend._STAMP_NAME).write_text(json.dumps(stamp), encoding="utf-8")
    calls = []
    monkeypatch.setattr(backend, "_ROOT", root)
    monkeypatch.setattr(backend.subprocess, "run", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(backend.importlib, "import_module", lambda name: SimpleNamespace())

    assert backend.ensure_spatialrt_hip_lib() == root / "_lib" / "libspatialrt_hip.so"
    assert backend._LOADED_FINGERPRINT == stamp
    assert calls == []


@pytest.mark.parametrize(
    "mutation",
    ["source", "arch", "torch", "hip"],
)
def test_fingerprint_mismatch_forces_clean_rebuild(monkeypatch, tmp_path, mutation) -> None:
    root = _source_tree(tmp_path)
    old_stamp = _fingerprint(monkeypatch, root)
    _artifacts(root)
    (root / "build" / "stale").mkdir(parents=True)
    (root / "build" / "stale" / "object.o").write_bytes(b"old")
    (root / backend._STAMP_NAME).write_text(json.dumps(old_stamp), encoding="utf-8")

    if mutation == "source":
        (root / "setup.py").write_text("new source\n", encoding="utf-8")
    elif mutation == "arch":
        monkeypatch.setenv("CMAKE_HIP_ARCHITECTURES", "gfx942")
        monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx942")
    elif mutation == "torch":
        monkeypatch.setattr(backend, "_runtime_identity", lambda: _identity(torch_version="2.8.0"))
    else:
        monkeypatch.setattr(backend, "_runtime_identity", lambda: _identity(torch_hip_version="6.4.0"))

    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[0] == "cmake" and "--build" not in command:
            assert not (root / "build" / "stale").exists()
            assert not (root / "_lib").exists()
            assert not (root / "_include").exists()
            assert not list(root.glob("_C*.so"))
        if command[0] == "cmake" and "--build" in command:
            (root / "_lib").mkdir()
            (root / "_include").mkdir()
            (root / "_lib" / "libspatialrt_hip.so").write_bytes(b"new")
            (root / "_include" / "splitspace_kernels_hip.h").write_text("new", encoding="utf-8")
        if command[0] != "cmake":
            (root / "_C.test.so").write_bytes(b"new")

    monkeypatch.setattr(backend, "_ROOT", root)
    monkeypatch.setattr(backend.subprocess, "run", fake_run)
    monkeypatch.setattr(backend.importlib, "import_module", lambda name: SimpleNamespace())

    backend.ensure_spatialrt_hip_lib()

    assert len(calls) == 3
    configure = calls[0]
    build = calls[1]
    assert "-DCMAKE_BUILD_TYPE=Release" in configure
    assert build[build.index("--config") + 1] == "Release"
    assert calls[-1][-2:] == ["--inplace", "--force"]
    assert json.loads((root / backend._STAMP_NAME).read_text(encoding="utf-8")) == backend._build_fingerprint(
        root, backend._requested_arch()
    )


@pytest.mark.parametrize("missing", ["stamp", "library", "header", "extension"])
def test_partial_artifact_or_stamp_is_never_reused(monkeypatch, tmp_path, missing) -> None:
    root = _source_tree(tmp_path)
    stamp = _fingerprint(monkeypatch, root)
    _artifacts(root)
    stamp_path = root / backend._STAMP_NAME
    stamp_path.write_text(json.dumps(stamp), encoding="utf-8")
    targets = {
        "stamp": stamp_path,
        "library": root / "_lib" / "libspatialrt_hip.so",
        "header": root / "_include" / "splitspace_kernels_hip.h",
        "extension": root / "_C.test.so",
    }
    if missing == "stamp":
        stamp_path.write_text('{"format": 1}', encoding="utf-8")
    else:
        targets[missing].unlink()
    calls = []

    def fail_on_build(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(backend, "_ROOT", root)
    monkeypatch.setattr(backend.subprocess, "run", fail_on_build)

    with pytest.raises(subprocess.CalledProcessError):
        backend.ensure_spatialrt_hip_lib()
    assert calls
    assert not stamp_path.exists()


def test_failed_build_never_writes_valid_stamp(monkeypatch, tmp_path) -> None:
    root = _source_tree(tmp_path)
    _fingerprint(monkeypatch, root)
    (root / backend._STAMP_NAME).write_text("stale", encoding="utf-8")
    monkeypatch.setattr(backend, "_ROOT", root)

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(2, command)

    monkeypatch.setattr(backend.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        backend.ensure_spatialrt_hip_lib()
    assert not (root / backend._STAMP_NAME).exists()


def test_loaded_matching_fingerprint_reuses_complete_disk_artifacts(monkeypatch, tmp_path) -> None:
    root = _source_tree(tmp_path)
    stamp = _fingerprint(monkeypatch, root)
    _artifacts(root)
    (root / backend._STAMP_NAME).write_text(json.dumps(stamp), encoding="utf-8")
    monkeypatch.setattr(backend, "_ROOT", root)
    monkeypatch.setattr(backend, "_LOADED_FINGERPRINT", stamp)
    monkeypatch.setitem(sys.modules, "rocm_hip._C", SimpleNamespace())
    monkeypatch.setattr(
        backend.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("matching loaded module must not rebuild"),
    )

    assert backend.ensure_spatialrt_hip_lib() == root / "_lib" / "libspatialrt_hip.so"


def test_loaded_mismatched_fingerprint_fails_without_mutating_disk(monkeypatch, tmp_path) -> None:
    root = _source_tree(tmp_path)
    loaded = _fingerprint(monkeypatch, root)
    _artifacts(root)
    stamp_path = root / backend._STAMP_NAME
    stamp_path.write_text(json.dumps(loaded), encoding="utf-8")
    (root / backend._LOCK_NAME).touch()
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    monkeypatch.setenv("CMAKE_HIP_ARCHITECTURES", "gfx942")
    monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx942")
    monkeypatch.setattr(backend, "_ROOT", root)
    monkeypatch.setattr(backend, "_LOADED_FINGERPRINT", loaded)
    monkeypatch.setitem(sys.modules, "rocm_hip._C", SimpleNamespace())
    monkeypatch.setattr(
        backend.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("mismatched loaded module must not rebuild"),
    )

    with pytest.raises(RuntimeError, match="restart"):
        backend.ensure_spatialrt_hip_lib()

    assert {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()} == before


def test_foreign_preloaded_module_fails_closed(monkeypatch, tmp_path) -> None:
    root = _source_tree(tmp_path)
    stamp = _fingerprint(monkeypatch, root)
    _artifacts(root)
    (root / backend._STAMP_NAME).write_text(json.dumps(stamp), encoding="utf-8")
    monkeypatch.setattr(backend, "_ROOT", root)
    monkeypatch.setitem(sys.modules, "rocm_hip._C", SimpleNamespace())
    monkeypatch.setattr(
        backend.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("foreign loaded module must not rebuild"),
    )

    with pytest.raises(RuntimeError, match="identity.*restart"):
        backend.ensure_spatialrt_hip_lib()


def test_loaded_module_rejects_disk_artifacts_replaced_by_another_process(monkeypatch, tmp_path) -> None:
    root = _source_tree(tmp_path)
    loaded = _fingerprint(monkeypatch, root)
    _artifacts(root)
    (root / backend._STAMP_NAME).write_text(json.dumps(loaded), encoding="utf-8")
    monkeypatch.setattr(backend, "_ROOT", root)
    monkeypatch.setattr(backend, "_LOADED_FINGERPRINT", loaded)
    monkeypatch.setitem(sys.modules, "rocm_hip._C", SimpleNamespace())
    replacement = dict(loaded)
    replacement["fingerprint"] = "0" * 64
    (root / backend._STAMP_NAME).write_text(json.dumps(replacement), encoding="utf-8")

    with pytest.raises(RuntimeError, match="artifact.*changed.*restart"):
        backend.ensure_spatialrt_hip_lib()


def test_process_lock_serializes_different_builds_and_same_fingerprint_reuses(tmp_path) -> None:
    root = _source_tree(tmp_path)
    log = tmp_path / "build.log"
    overlap = tmp_path / "overlap"
    active = tmp_path / "active"
    script = tmp_path / "build_worker.py"
    script.write_text(textwrap.dedent(f"""
        import os
        import sys
        import time
        from pathlib import Path
        from types import SimpleNamespace

        sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
        from rocm_hip import backend

        root = Path(sys.argv[1])
        log = Path(sys.argv[2])
        active = Path(sys.argv[3])
        overlap = Path(sys.argv[4])
        arch = sys.argv[5]
        backend._ROOT = root
        backend._runtime_identity = lambda: {_identity()!r}
        backend.importlib.import_module = lambda name: SimpleNamespace()
        os.environ["CMAKE_HIP_ARCHITECTURES"] = arch
        os.environ["PYTORCH_ROCM_ARCH"] = arch

        calls = 0
        def fake_run(command, **kwargs):
            global calls
            calls += 1
            if calls == 1:
                try:
                    fd = os.open(active, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.close(fd)
                except FileExistsError:
                    overlap.write_text("overlap", encoding="utf-8")
                with log.open("a", encoding="utf-8") as stream:
                    stream.write(f"build:{{arch}}\\n")
                time.sleep(0.25)
            elif calls == 2:
                (root / "_lib").mkdir(exist_ok=True)
                (root / "_include").mkdir(exist_ok=True)
                (root / "_lib" / "libspatialrt_hip.so").write_text(arch, encoding="utf-8")
                (root / "_include" / "splitspace_kernels_hip.h").write_text(arch, encoding="utf-8")
            else:
                (root / "_C.test.so").write_text(arch, encoding="utf-8")
                active.unlink(missing_ok=True)

        backend.subprocess.run = fake_run
        backend.ensure_spatialrt_hip_lib()
    """), encoding="utf-8")

    def run_pair(first: str, second: str) -> None:
        command = [sys.executable, str(script), str(root), str(log), str(active), str(overlap)]
        one = subprocess.Popen([*command, first], env=os.environ.copy())
        two = subprocess.Popen([*command, second], env=os.environ.copy())
        assert one.wait(timeout=15) == 0
        assert two.wait(timeout=15) == 0

    run_pair("gfx90a", "gfx942")
    assert not overlap.exists()
    stamp = json.loads((root / backend._STAMP_NAME).read_text(encoding="utf-8"))
    final_arch = stamp["inputs"]["architecture"]["effective"]
    assert (root / "_lib" / "libspatialrt_hip.so").read_text(encoding="utf-8") == final_arch
    assert (root / "_include" / "splitspace_kernels_hip.h").read_text(encoding="utf-8") == final_arch
    assert (root / "_C.test.so").read_text(encoding="utf-8") == final_arch
    assert (root / backend._LOCK_NAME).is_file()

    before = log.read_text(encoding="utf-8").count("build:")
    run_pair(final_arch, final_arch)
    assert log.read_text(encoding="utf-8").count("build:") == before
