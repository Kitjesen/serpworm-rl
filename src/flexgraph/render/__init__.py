"""Native NVRTC GPU PBR rendering + zero-dependency interactive viewer (``flexgraph.render``)."""
from __future__ import annotations

from typing import Any

from flexgraph.render.pbr_camera_gpu import (
    PBR_PALETTE,
    GpuPbrCamera,
    LinkVisualSpec,
    PbrCameraCfg,
    PbrGraph,
    PbrMaterial,
    PbrRenderResult,
    build_robot_visuals_from_graph,
    depth_to_colormap,
    is_pbr_renderer_available,
    look_at_pose,
    orbit_pose,
)

__all__ = [
    'PBR_PALETTE',
    'GpuPbrCamera',
    'LinkVisualSpec',
    'PbrCameraCfg',
    'PbrGraph',
    'PbrMaterial',
    'PbrRenderResult',
    'build_robot_visuals_from_graph',
    'depth_to_colormap',
    'is_pbr_renderer_available',
    'look_at_pose',
    'orbit_pose',
    'FlexGraphViewer',
]

_LAZY = {'FlexGraphViewer': 'flexgraph.render.interactive_viewer'}


def __getattr__(name: str) -> Any:
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    import importlib

    return getattr(importlib.import_module(mod), name)
