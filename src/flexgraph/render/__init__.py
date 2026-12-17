"""Unified OpenGL 4.6 Core PBR + NVRTC GPU PBR rendering + viewer (``flexgraph.render``)."""
from __future__ import annotations

import inspect
import os
from typing import Any, Sequence
import warnings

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
    'create_pbr_camera',
    'depth_to_colormap',
    'is_pbr_renderer_available',
    'look_at_pose',
    'orbit_pose',
    'resolve_render_backend',
    'FlexGraphViewer',
    'GlPbrCamera',
    'is_gl_pbr_available',
]

_LAZY = {
    'FlexGraphViewer': 'flexgraph.render.interactive_viewer',
    'GlPbrCamera': 'flexgraph.render.gl_pbr_camera',
    'is_gl_pbr_available': 'flexgraph.render.gl_pbr_camera',
}


def resolve_render_backend(backend: str = 'auto') -> str:
    """Resolve ``'auto'`` / ``'gl'`` / ``'cuda'`` to the active PBR camera backend."""
    raw = str(backend or 'auto').strip().lower()
    if raw == 'auto':
        env_b = os.environ.get('FLEXGRAPH_RENDER_BACKEND', '').strip().lower()
        if env_b in ('gl', 'opengl', 'cuda', 'nvrtc'):
            raw = env_b
    if raw in ('opengl',):
        raw = 'gl'
    elif raw in ('nvrtc',):
        raw = 'cuda'
    if raw not in ('auto', 'gl', 'cuda'):
        raise ValueError(f'Unsupported render backend {backend!r}; expected auto/gl/cuda')
    if raw == 'cuda':
        return 'cuda'
    import importlib

    gl_mod = importlib.import_module('flexgraph.render.gl_pbr_camera')
    if gl_mod.is_gl_pbr_available():
        return 'gl'
    if raw == 'gl':
        raise RuntimeError('OpenGL 4.3+ Core PBR backend requested but unavailable (glfw + PyOpenGL required)')
    warnings.warn('OpenGL PBR backend unavailable; falling back to CUDA NVRTC GpuPbrCamera', RuntimeWarning, stacklevel=2)
    return 'cuda'


def create_pbr_camera(
    cfg: PbrCameraCfg | None = None,
    visuals: Sequence[LinkVisualSpec] = (),
    *,
    backend: str = 'auto',
    **kwargs: Any,
) -> Any:
    """Construct the unified PBR camera (defaults to OpenGL 4.6 Core ``GlPbrCamera``)."""
    resolved = resolve_render_backend(backend)
    if resolved == 'gl':
        import importlib

        cls = importlib.import_module('flexgraph.render.gl_pbr_camera').GlPbrCamera
    else:
        cls = GpuPbrCamera
    sig = inspect.signature(cls.__init__)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_var_kw:
        filtered = kwargs
    else:
        valid = {k for k in sig.parameters if k not in ('self', 'cfg', 'visuals')}
        filtered = {k: v for k, v in kwargs.items() if k in valid}
    return cls(cfg, visuals, **filtered)


def __getattr__(name: str) -> Any:
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    import importlib

    return getattr(importlib.import_module(mod), name)
