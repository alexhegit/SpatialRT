# Copyright 2026 The SpatialRT Team. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation.

Top-level Python package exports. Uses PEP-562 lazy module resolution for GPU/torch submodules
so `import spatialrt` and `spatialrt.__version__` work cleanly even on CPU-only login nodes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .version import __version__

if TYPE_CHECKING:
    from .adapters.airsim import AirSimBatchedQuadrotorEnv, AirSimQuadrotorCfg
    from .adapters.mujoco import MuJoCoSplitSpaceBridge, attach_spatialrt_to_mujoco, extract_mujoco_dynamic_meshes
    from .adapters.openflyv2 import OpenFlyV2ProtocolCfg, OpenFlyV2SplitSpaceAdapter
    from .adapters.robolab import (
        SpatialRTRoboLabRig,
        attach_spatialrt_to_robolab_env,
        strip_hydra_cameras_from_env_cfg,
        strip_rtx_cameras_from_env_cfg,
    )
    from .adapters.ue5_daemon import RLBatchShmClient, SpatialRTUEDaemon
    from .baker.mesh_baker import (
        bake_capsule_from_mesh_gpu,
        build_demo_arena_capsule,
        load_obj_or_stl_mesh,
        load_urdf_dynamic_links,
    )
    from .baker.ue5_baker import bake_capsule_from_ue5, capture_ue5_cubemap_probes
    from .ops.compiler import ensure_spatialrt_cuda_lib, ensure_spatialrt_metal_lib, get_runtime_diagnostics
    from .ops.color import linear_to_srgb as linear_to_srgb, srgb_to_linear as srgb_to_linear
    from .ops.metal import MetalGBufferSplitSpaceSensor, MetalSplitSpaceSensor
    from .ops.esdf import ESDFCollider
    from .ops.splitspace import (
        DynamicMeshRegistry,
        RasterOptions,
        GBufferSplitSpaceSensor,
        RoboLabCameraCfg,
        RoboLabCudaCamera,
        SplitSpaceCameraCfg,
        SplitSpaceSensor,
    )
    from .ops.visual_dr import VisualDRCfg, VisualDRController
    from .world.capsule import SceneCapsule
    from .world.mutator import WorldMutator

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Core CUDA operators & ESDF
    "ensure_spatialrt_cuda_lib": (".ops.compiler", "ensure_spatialrt_cuda_lib"),
    "ensure_spatialrt_metal_lib": (".ops.compiler", "ensure_spatialrt_metal_lib"),
    "get_runtime_diagnostics": (".ops.compiler", "get_runtime_diagnostics"),
    "ESDFCollider": (".ops.esdf", "ESDFCollider"),
    "DynamicMeshRegistry": (".ops.splitspace", "DynamicMeshRegistry"),
    "RasterOptions": (".ops.splitspace", "RasterOptions"),
    "srgb_to_linear": (".ops.color", "srgb_to_linear"),
    "linear_to_srgb": (".ops.color", "linear_to_srgb"),
    "SplitSpaceCameraCfg": (".ops.splitspace", "SplitSpaceCameraCfg"),
    "SplitSpaceSensor": (".ops.splitspace", "SplitSpaceSensor"),
    "GBufferSplitSpaceSensor": (".ops.splitspace", "GBufferSplitSpaceSensor"),
    "MetalSplitSpaceSensor": (".ops.metal", "MetalSplitSpaceSensor"),
    "MetalGBufferSplitSpaceSensor": (".ops.metal", "MetalGBufferSplitSpaceSensor"),
    "RoboLabCameraCfg": (".ops.splitspace", "RoboLabCameraCfg"),
    "RoboLabCudaCamera": (".ops.splitspace", "RoboLabCudaCamera"),
    "VisualDRCfg": (".ops.visual_dr", "VisualDRCfg"),
    "VisualDRController": (".ops.visual_dr", "VisualDRController"),
    # Scene Capsules & WorldMutator
    "SceneCapsule": (".world.capsule", "SceneCapsule"),
    "WorldMutator": (".world.mutator", "WorldMutator"),
    # Non-RTX GPU & UE5 Bakers
    "load_obj_or_stl_mesh": (".baker.mesh_baker", "load_obj_or_stl_mesh"),
    "load_urdf_dynamic_links": (".baker.mesh_baker", "load_urdf_dynamic_links"),
    "bake_capsule_from_mesh_gpu": (".baker.mesh_baker", "bake_capsule_from_mesh_gpu"),
    "build_demo_arena_capsule": (".baker.mesh_baker", "build_demo_arena_capsule"),
    "capture_ue5_cubemap_probes": (".baker.ue5_baker", "capture_ue5_cubemap_probes"),
    "bake_capsule_from_ue5": (".baker.ue5_baker", "bake_capsule_from_ue5"),
    # 2-Line Simulator Adapters
    "strip_rtx_cameras_from_env_cfg": (".adapters.robolab", "strip_rtx_cameras_from_env_cfg"),
    "strip_hydra_cameras_from_env_cfg": (".adapters.robolab", "strip_hydra_cameras_from_env_cfg"),
    "attach_spatialrt_to_robolab_env": (".adapters.robolab", "attach_spatialrt_to_robolab_env"),
    "SpatialRTRoboLabRig": (".adapters.robolab", "SpatialRTRoboLabRig"),
    "extract_mujoco_dynamic_meshes": (".adapters.mujoco", "extract_mujoco_dynamic_meshes"),
    "attach_spatialrt_to_mujoco": (".adapters.mujoco", "attach_spatialrt_to_mujoco"),
    "MuJoCoSplitSpaceBridge": (".adapters.mujoco", "MuJoCoSplitSpaceBridge"),
    "SpatialRTUEDaemon": (".adapters.ue5_daemon", "SpatialRTUEDaemon"),
    "RLBatchShmClient": (".adapters.ue5_daemon", "RLBatchShmClient"),
    "AirSimQuadrotorCfg": (".adapters.airsim", "AirSimQuadrotorCfg"),
    "AirSimBatchedQuadrotorEnv": (".adapters.airsim", "AirSimBatchedQuadrotorEnv"),
    "OpenFlyV2ProtocolCfg": (".adapters.openflyv2", "OpenFlyV2ProtocolCfg"),
    "OpenFlyV2SplitSpaceAdapter": (".adapters.openflyv2", "OpenFlyV2SplitSpaceAdapter"),
}

__all__ = ["__version__", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name, __package__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
