"""Unified Command-Line Interface for the FlexGraph Multi-Physics Platform (``flexgraph.cli``).

Entrypoints:
    python -m flexgraph <subcommand> [options]
    flexgraph <subcommand> [options]

Subcommands:
    list        List Zoo robots, built-in archetypes, preset scenes, and live backend availability.
    info        Inspect bodies, joints, DoFs, constraints, colliders, mass, and recommended solver.
    view        Launch native NVRTC PBR viewer (GUI or headless PNG/MP4, zero MuJoCo).
    train       Train policies via FastGpuPPO (Go2) or FlexGraphPPOTrainer (other archetypes).
    sim2sim     Run independent MuJoCo Sim2Sim for PyTorch (.pt) and/or pure-Rust (.swb) policies.
    export-rust Export a checkpoint (.pt) to a zero-dependency pure-Rust (.swb) binary with parity check.
    bench       Run GPU/Rust microbenchmarks and output a formatted Markdown table.
    audit       Run GPUSimBench-grade community audit (Idle/Contact, Cross-Engine, Physics Fidelity, Figures/LaTeX).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable, Sequence
import xml.etree.ElementTree as ET

__all__ = [
    'build_parser',
    'main',
    'probe_backends',
    'collect_robot_info',
    'run_benchmarks',
    'format_bench_markdown',
]

_ROBOT_ALIASES: dict[str, str] = {
    'go2': 'unitree_go2',
    'g1': 'unitree_g1',
    'franka': 'franka_panda',
    'panda': 'franka_panda',
    'allegro': 'allegro_hand',
    'fourbar': 'fourbar_quadruped',
    'serpworm': 'serpworm_v9',
}

_GO2_LEGS = (
    ('FL', +1.0, +1.0),
    ('FR', +1.0, -1.0),
    ('RL', -1.0, +1.0),
    ('RR', -1.0, -1.0),
)


def _resolve_robot_name(name: str) -> str:
    return _ROBOT_ALIASES.get(name.strip().lower(), name.strip())


# ---------------------------------------------------------------------------
# Backend Probing (`flexgraph list`)
# ---------------------------------------------------------------------------
def _safe_bool_probe(fn: Callable[[], bool]) -> bool:
    try:
        return bool(fn())
    except Exception:
        return False


def probe_backends() -> dict[str, Any]:
    """Probe live hardware and software backend availability without crashing on missing extras."""
    import importlib.util

    cuda_ok = False
    gpu_name = 'none'
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            gpu_name = str(torch.cuda.get_device_name(0))
    except Exception:
        pass

    nvrtc_ok = _safe_bool_probe(lambda: __import__('flexgraph.gpu_nvrtc', fromlist=['is_gpu_nvrtc_available']).is_gpu_nvrtc_available())
    fs_ok = _safe_bool_probe(lambda: __import__('flexgraph.featherstone', fromlist=['is_featherstone_gpu_available']).is_featherstone_gpu_available())
    col_ok = _safe_bool_probe(lambda: __import__('flexgraph.collision', fromlist=['is_gpu_collision_available']).is_gpu_collision_available())
    pbr_ok = _safe_bool_probe(lambda: __import__('flexgraph.render', fromlist=['is_pbr_renderer_available']).is_pbr_renderer_available())
    sph_ok = _safe_bool_probe(
        lambda: nvrtc_ok and importlib.util.find_spec('flexgraph.continuum.fluid_sph_gpu') is not None
    )
    engine_ok = _safe_bool_probe(
        lambda: __import__('flexgraph.engine', fromlist=['is_unified_engine_available']).is_unified_engine_available()
    )
    diff_pbr_ok = _safe_bool_probe(
        lambda: __import__('flexgraph.render.diff_pbr_gpu', fromlist=['is_diff_pbr_available']).is_diff_pbr_available()
    )

    rust_deploy_ok = False
    rust_lib_path = ''
    try:
        from flexgraph.deploy_rust import find_deploy_rust_lib

        p = find_deploy_rust_lib()
        rust_deploy_ok = Path(p).is_file()
        rust_lib_path = str(p)
    except Exception:
        try:
            from serpworm.deploy.rust_export import find_rust_cdylib

            p = find_rust_cdylib()
            rust_deploy_ok = Path(p).is_file()
            rust_lib_path = str(p)
        except Exception:
            pass

    mujoco_ok = importlib.util.find_spec('mujoco') is not None

    return {
        'cuda': cuda_ok,
        'gpu': gpu_name,
        'NVRTC': nvrtc_ok,
        'Featherstone': fs_ok,
        'Collision': col_ok,
        'PBR': pbr_ok,
        'SPH': sph_ok,
        'Unified Engine': engine_ok,
        'Diff PBR': diff_pbr_ok,
        'Rust Deploy': rust_deploy_ok,
        'rust_lib_path': rust_lib_path,
        'MuJoCo': mujoco_ok,
    }


def _cmd_list(args: argparse.Namespace) -> int:
    from flexgraph.assets_zoo import list_zoo_robots, zoo_info
    from flexgraph.scene_io import list_preset_scenes
    from flexgraph.trainer import BUILTIN_ARCHETYPES

    zoo_rows = []
    for name in list_zoo_robots():
        info = zoo_info(name)
        zoo_rows.append({
            'name': name,
            'n_dof': int(info.get('n_dof', 0)),
            'solver': str(info.get('solver', '')),
            'description': str(info.get('description', '')),
        })

    backends = probe_backends()
    presets = list_preset_scenes()
    archetypes = list(BUILTIN_ARCHETYPES)
    from flexgraph.assets_zoo.scenes import list_scenes

    proc_scenes = list_scenes()

    if args.json:
        print(
            json.dumps(
                {
                    'zoo_robots': zoo_rows,
                    'archetypes': archetypes,
                    'preset_scenes': presets,
                    'procedural_scenes': proc_scenes,
                    'backends': backends,
                },
                indent=2,
            )
        )
        return 0

    print('=== FlexGraph Zoo Robots (6) ===')
    print(f'{"Name":<20} {"DoFs":>4}  {"Solver":<14} Description')
    print('-' * 70)
    for r in zoo_rows:
        print(f'{r["name"]:<20} {r["n_dof"]:>4}  {r["solver"]:<14} {r["description"]}')

    print('\n=== Built-in FlexGraph Archetypes ===')
    print('  ' + ', '.join(archetypes))

    print('\n=== Built-in 3D Procedural Scenes ===')
    print('  ' + ', '.join(proc_scenes))

    print('\n=== Declarative Preset Scenes ===')
    print('  ' + ', '.join(presets))

    print('\n=== Backend Availability ===')
    print(f'  GPU: {backends["gpu"]} (CUDA={"OK" if backends["cuda"] else "NO"})')
    for key in ('NVRTC', 'Featherstone', 'Collision', 'PBR', 'SPH', 'Unified Engine', 'Diff PBR', 'Rust Deploy', 'MuJoCo'):
        tag = 'AVAILABLE' if backends[key] else 'UNAVAILABLE'
        print(f'  {key:<16} {tag}')
    return 0


# ---------------------------------------------------------------------------
# Asset Introspection (`flexgraph info <robot>`)
# ---------------------------------------------------------------------------
def collect_robot_info(target: str) -> dict[str, Any]:
    """Load a Zoo robot, archetype, URDF/MJCF file, or SceneConfig and return structured metadata."""
    from flexgraph.assets_zoo import (
        ZOO_ROBOTS,
        load_industrial_mjcf,
        load_industrial_urdf,
        load_zoo_robot,
    )
    from flexgraph.featherstone import compile_articulation_tree, is_featherstone_compatible
    from flexgraph.trainer import BUILTIN_ARCHETYPES, build_archetype

    resolved = _resolve_robot_name(target)
    p = Path(target)
    source = 'zoo'
    equalities: list[Any] = []
    sensors_n = 0
    tendons_n = 0

    if p.is_file() and p.suffix.lower() in ('.json', '.yaml', '.yml'):
        from flexgraph.scene_io import load_scene

        sc = load_scene(p)
        return {
            'kind': 'scene',
            'name': sc.name,
            'source': str(p),
            'version': sc.version,
            'dt': sc.dt,
            'robots': [f'{r.name} ({r.source}:{r.asset})' for r in sc.robots],
            'rigid_objects': len(sc.rigid_objects),
            'terrain': sc.terrain.kind,
            'continuum': [c.kind for c in sc.continuum],
            'camera_enabled': sc.camera.enabled,
            'recommended_solver': 'UnifiedGpuWorld',
        }

    if resolved in ZOO_ROBOTS:
        bundle = load_zoo_robot(resolved)
        graph = bundle.graph
        equalities = list(bundle.equalities)
        sensors_n = len(bundle.sensors)
        tendons_n = len(bundle.tendons) + len(graph.tendons)
        source = f'assets_zoo ({resolved})'
    elif target in BUILTIN_ARCHETYPES:
        graph, _ = build_archetype(target)
        tendons_n = len(graph.tendons)
        source = f'builtin_archetype ({target})'
    elif p.is_file() and p.suffix.lower() == '.urdf':
        bundle = load_industrial_urdf(p)
        graph = bundle.graph
        equalities = list(bundle.equalities)
        sensors_n = len(bundle.sensors)
        tendons_n = len(bundle.tendons) + len(graph.tendons)
        source = f'urdf ({p})'
    elif p.is_file() and p.suffix.lower() in ('.xml', '.mjcf'):
        bundle = load_industrial_mjcf(p)
        graph = bundle.graph
        equalities = list(bundle.equalities)
        sensors_n = len(bundle.sensors)
        tendons_n = len(bundle.tendons) + len(graph.tendons)
        source = f'mjcf ({p})'
    elif p.is_file() and p.suffix.lower() in ('.usda', '.usd'):
        from flexgraph.assets_zoo.usd_importer import load_usda_robot  # type: ignore[import-not-found]

        bundle = load_usda_robot(p)
        graph = bundle.graph
        equalities = list(bundle.equalities)
        sensors_n = len(bundle.sensors)
        tendons_n = len(bundle.tendons) + len(graph.tendons)
        source = f'usda ({p})'
    else:
        avail = sorted(list(ZOO_ROBOTS) + list(BUILTIN_ARCHETYPES))
        raise ValueError(f'Unknown robot/asset {target!r}. Expected a file path or one of: {avail}')

    fs_ok, fs_reason = is_featherstone_compatible(graph)
    n_bodies = len(graph.bodies)
    n_joints = len(graph.joints)
    n_act = len(graph.actuators)
    n_beams = len(graph.beams)
    total_mass = float(sum(b.mass_kg for b in graph.bodies))

    eq_counts: dict[str, int] = {}
    for eq in equalities:
        k = str(getattr(eq, 'kind', 'unknown'))
        eq_counts[k] = eq_counts.get(k, 0) + 1
    if not equalities and isinstance(graph.metadata.get('equalities'), list):
        for eq in graph.metadata['equalities']:
            k = str(eq.get('kind', 'unknown')) if isinstance(eq, dict) else str(getattr(eq, 'kind', 'unknown'))
            eq_counts[k] = eq_counts.get(k, 0) + 1
    n_constraints = int(sum(eq_counts.values()))

    capsule_cols = len(graph.metadata.get('capsule_colliders', []))
    contact_sites = len(graph.contact_sites)
    mesh_cols = len(graph.mesh_colliders)

    if fs_ok:
        tree = compile_articulation_tree(graph)
        n_q = int(tree.n_q)
        n_v = int(tree.n_v)
        n_act = int(tree.n_act)
        floating = bool(tree.joint_type[0] == 0)
        n_colliders = len(tree.colliders)
        rec_solver = (
            'ConstrainedFeatherstoneGpuSolver / UnifiedGpuWorld'
            if n_constraints > 0
            else 'FeatherstoneGpuSolver / UnifiedGpuWorld'
        )
    else:
        floating = not all(b.fixed for b in graph.bodies)
        n_q = 7 * n_bodies
        n_v = 6 * n_bodies
        n_colliders = capsule_cols + contact_sites + mesh_cols
        rec_solver = 'FlexGraphGpuSolver / GraphSchurSolver'

    return {
        'kind': 'robot',
        'name': str(graph.name),
        'source': source,
        'bodies': n_bodies,
        'body_names': [b.name for b in graph.bodies],
        'joints': n_joints,
        'actuators': n_act,
        'dofs_q': n_q,
        'dofs_v': n_v,
        'floating_base': floating,
        'constraints': n_constraints,
        'constraint_breakdown': eq_counts,
        'colliders': n_colliders,
        'capsule_colliders': capsule_cols,
        'contact_sites': contact_sites,
        'mesh_colliders': mesh_cols,
        'beams': n_beams,
        'tendons': tendons_n,
        'sensors': sensors_n,
        'total_mass_kg': round(total_mass, 6),
        'featherstone_compatible': bool(fs_ok),
        'featherstone_note': str(fs_reason),
        'recommended_solver': rec_solver,
    }


def _cmd_info(args: argparse.Namespace) -> int:
    info = collect_robot_info(args.robot)
    if args.json:
        print(json.dumps(info, indent=2))
        return 0

    if info.get('kind') == 'scene':
        print(f'Scene: {info["name"]} ({info["source"]})')
        print(f'  Schema:      {info["version"]}')
        print(f'  Timestep:    {info["dt"]} s')
        print(f'  Robots:      {", ".join(info["robots"]) if info["robots"] else "none"}')
        print(f'  Rigid Objs:  {info["rigid_objects"]}')
        print(f'  Terrain:     {info["terrain"]}')
        print(f'  Continuum:   {", ".join(info["continuum"]) if info["continuum"] else "none"}')
        print(f'  Camera:      {"enabled" if info["camera_enabled"] else "disabled"}')
        print(f'  Solver:      {info["recommended_solver"]}')
        return 0

    base_str = 'floating' if info['floating_base'] else 'fixed'
    eq_str = (
        f'{info["constraints"]} (' + ', '.join(f'{k}:{v}' for k, v in sorted(info['constraint_breakdown'].items())) + ')'
        if info['constraints'] > 0
        else '0'
    )
    print(f'Robot: {info["name"]}')
    print(f'  Source:             {info["source"]}')
    print(f'  Bodies:             {info["bodies"]}')
    print(f'  Joints:             {info["joints"]} ({info["actuators"]} actuated)')
    print(f'  DoFs:               n_q={info["dofs_q"]}, n_v={info["dofs_v"]} ({base_str} base)')
    print(f'  Constraints:        {eq_str}')
    print(f'  Colliders:          {info["colliders"]} (capsules={info["capsule_colliders"]}, sites={info["contact_sites"]}, meshes={info["mesh_colliders"]})')
    if info['beams'] or info['tendons']:
        print(f'  Flexible Elements:  beams={info["beams"]}, tendons={info["tendons"]}')
    print(f'  Total Mass:         {info["total_mass_kg"]:.3f} kg')
    print(f'  Recommended Solver: {info["recommended_solver"]}')
    return 0


# ---------------------------------------------------------------------------
# Native Zero-MuJoCo PBR Viewer (`flexgraph view <robot>`)
# ---------------------------------------------------------------------------
def _build_view_terrain(terrain: str) -> tuple[Any, Any | None]:
    from flexgraph.lab.fast_quadruped import build_go2_terrain_world

    key = terrain.strip().lower()
    world, _ = build_go2_terrain_world(key)
    return world, None


def _cmd_view(args: argparse.Namespace) -> int:
    import torch

    from flexgraph.assets_zoo import ZOO_ROBOTS, load_industrial_mjcf, load_industrial_urdf, load_zoo_robot
    from flexgraph.featherstone import FeatherstoneGpuSolver, is_featherstone_compatible
    from flexgraph.featherstone.constraints import ConstrainedFeatherstoneGpuSolver
    from flexgraph.gpu_nvrtc import FlexGraphGpuSolver
    from flexgraph.render import FlexGraphViewer, PbrCameraCfg
    from flexgraph.scene_io import PRESET_SCENES, _build_terrain, _load_robot_entry, load_scene, make_preset_scene
    from flexgraph.trainer import BUILTIN_ARCHETYPES, build_archetype

    target = args.robot
    resolved = _resolve_robot_name(target)
    p = Path(target)

    world, mesh = _build_view_terrain(args.terrain)
    equalities: list[Any] = []

    if (p.is_file() and p.suffix.lower() in ('.json', '.yaml', '.yml')) or (target.lower() in PRESET_SCENES):
        sc = load_scene(p) if p.is_file() else make_preset_scene(target)
        if not sc.robots:
            raise ValueError(f'Scene {sc.name!r} has no robots to view')
        graph, equalities = _load_robot_entry(sc.robots[0])
        world, mesh = _build_terrain(sc.terrain, sc.gravity, 'cuda')
    elif resolved in ZOO_ROBOTS:
        bundle = load_zoo_robot(resolved)
        graph = bundle.graph
        equalities = bundle.equality_specs()
    elif target in BUILTIN_ARCHETYPES:
        graph, arch_world = build_archetype(target)
        if args.terrain == 'flat':
            world = arch_world
    elif p.is_file() and p.suffix.lower() == '.urdf':
        bundle = load_industrial_urdf(p)
        graph = bundle.graph
        equalities = bundle.equality_specs()
    elif p.is_file() and p.suffix.lower() in ('.xml', '.mjcf'):
        bundle = load_industrial_mjcf(p)
        graph = bundle.graph
        equalities = bundle.equality_specs()
    else:
        raise ValueError(f'Unknown view target {target!r}')

    fs_ok, _ = is_featherstone_compatible(graph)
    if fs_ok and equalities:
        solver: Any = ConstrainedFeatherstoneGpuSolver(
            graph, world, equalities=equalities, batch=1, device='cuda', dtype=torch.float32
        )
    elif fs_ok:
        solver = FeatherstoneGpuSolver(graph, world, batch=1, device='cuda', dtype=torch.float32)
    else:
        solver = FlexGraphGpuSolver(graph, world, batch=1, device='cuda', dtype=torch.float32)
    solver.reset()

    headless = bool(args.headless or args.out or getattr(args, 'web', False))
    cam_cfg = (
        PbrCameraCfg.fast(args.width, args.height)
        if args.fast
        else PbrCameraCfg.quality(args.width, args.height)
    )
    viewer = FlexGraphViewer(
        graph,
        solver,
        world=world,
        mesh=mesh,
        cfg=cam_cfg,
        width=int(args.width),
        height=int(args.height),
        headless=headless,
        steps_per_frame=max(1, int(args.steps)),
        yaw_deg=float(args.yaw),
        pitch_deg=float(args.pitch),
        distance=args.distance,
        title=f'FlexGraph — {graph.name} ({args.terrain})',
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ext = out_path.suffix.lower()
        if ext == '.mp4':
            viewer.record_mp4(
                str(out_path),
                n_frames=int(args.frames),
                fps=int(args.fps),
                orbit_deg_per_frame=float(args.orbit),
                simulate=True,
            )
            print(f'Rendered MP4 ({args.frames} frames, {args.width}x{args.height}) -> {out_path}')
        elif ext == '.gif':
            import imageio

            frames = []
            for _ in range(int(args.frames)):
                viewer.step_sim()
                viewer.yaw += math.radians(float(args.orbit))
                frames.append(viewer.render_frame(overlay=not args.no_overlay))
            imageio.mimsave(str(out_path), frames, fps=int(args.fps))
            print(f'Rendered GIF ({len(frames)} frames, {args.width}x{args.height}) -> {out_path}')
        else:
            from PIL import Image

            for _ in range(max(1, int(args.settle_frames))):
                viewer.step_sim()
            img = viewer.render_frame(overlay=not args.no_overlay)
            Image.fromarray(img).save(str(out_path))
            print(f'Rendered image ({img.shape[1]}x{img.shape[0]}) -> {out_path}')
        return 0

    if bool(getattr(args, 'web', False)):
        from flexgraph.render.web_viewer import FlexGraphWebViewer

        web = FlexGraphWebViewer(
            viewer=viewer,
            host=str(getattr(args, 'host', '127.0.0.1')),
            port=int(getattr(args, 'port', 8765)),
            title=f'FlexGraph — {graph.name} ({args.terrain})',
            paused=bool(getattr(args, 'paused', False)),
        )
        timeout_s = float(getattr(args, 'web_timeout', 0.0) or 0.0)
        url = web.start(background=True)
        print(f'FlexGraph Web 3D Viewer serving at {url} (Ctrl+C to stop)', flush=True)
        try:
            if timeout_s > 0.0:
                time.sleep(timeout_s)
            else:
                while True:
                    time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            web.stop()
        return 0

    if headless:
        t0 = time.perf_counter()
        img = viewer.step_frame()
        dt_ms = (time.perf_counter() - t0) * 1e3
        print(f'Headless render OK: {graph.name} {img.shape[1]}x{img.shape[0]} mean_rgb={img.mean():.1f} ({dt_ms:.2f} ms)')
        return 0

    viewer.run()
    return 0


# ---------------------------------------------------------------------------
# Training Router (`flexgraph train <robot>`)
# ---------------------------------------------------------------------------
def _cmd_train(args: argparse.Namespace) -> int:
    resolved = _resolve_robot_name(args.robot)
    out = Path(args.out)

    if resolved == 'unitree_go2':
        from flexgraph.lab.fast_ppo import FastGpuPPO, FastPPOConfig
        from flexgraph.lab.fast_quadruped import FusedGo2QuadrupedEnv

        env = FusedGo2QuadrupedEnv(
            num_envs=int(args.envs),
            terrain=str(args.terrain),
            seed=int(args.seed),
            device='cuda' if args.device == 'auto' else str(args.device),
        )
        ppo_cfg = FastPPOConfig(
            horizon=int(args.horizon),
            use_cuda_graph=not bool(args.no_cuda_graph),
            capture_rollout_graph=not bool(args.no_cuda_graph),
            seed=int(args.seed),
        )
        trainer = FastGpuPPO(env, ppo_cfg)

        def _log(m: dict[str, float]) -> None:
            print(
                f'iter {int(m["iteration"]):4d}/{args.iters} | steps={int(m["total_steps"]):8,d} '
                f'| rew={m["mean_reward"]:+.4f} | term={m["term_rate"]*100:.2f}% '
                f'| kl={m["kl"]:.4f} | sps={m["sps"]:,.0f}',
                flush=True,
            )

        res = trainer.train(int(args.iters), log_interval=max(1, int(args.log_interval)), callback=_log)
        ckpt_path = out if out.suffix.lower() == '.pt' else (out / 'go2_fast_policy.pt')
        trainer.save(ckpt_path, extra={'terrain': args.terrain, 'train_res': res})
        summary_path = ckpt_path.parent / 'train_summary.json'
        summary_path.write_text(
            json.dumps(
                {
                    'robot': 'unitree_go2',
                    'envs': int(args.envs),
                    'iters': int(args.iters),
                    'steps': int(res['steps']),
                    'wall_s': float(res['wall_s']),
                    'sps': float(res['sps']),
                    'checkpoint': str(ckpt_path),
                },
                indent=2,
            ),
            encoding='utf-8',
        )
        print(f'Saved FastGpuPPO checkpoint -> {ckpt_path} ({res["sps"]:,.0f} steps/s)')
        return 0

    from flexgraph.trainer import BUILTIN_ARCHETYPES, FlexGraphPPOTrainer, FlexGraphTrainConfig

    arch = 'serpworm_N5' if resolved == 'serpworm_v9' else args.robot
    if arch not in BUILTIN_ARCHETYPES:
        raise ValueError(
            f'Training robot {args.robot!r} is not supported; use "unitree_go2" or one of {list(BUILTIN_ARCHETYPES)}'
        )
    out_dir = out.parent if out.suffix.lower() == '.pt' else out
    train_cfg = FlexGraphTrainConfig(
        morphologies=(arch,),
        envs_per_morph=int(args.envs),
        rollouts=int(args.iters),
        horizon=int(args.horizon),
        policy_arch=str(args.policy_arch),
        device=str(args.device),
        seed=int(args.seed),
    )
    trainer = FlexGraphPPOTrainer(train_cfg, out_dir=out_dir)
    try:
        summary = trainer.train()
    finally:
        trainer.close()
    print(f'FlexGraphPPOTrainer finished ({arch}, {args.iters} iters) -> {out_dir}')
    if isinstance(summary, dict) and 'best_reward' in summary:
        print(f'  best_reward={summary["best_reward"]}')
    return 0


# ---------------------------------------------------------------------------
# Independent MuJoCo Sim2Sim (`flexgraph sim2sim`)
# ---------------------------------------------------------------------------
def _build_go2_mujoco_xml_standalone(*, dt: float = 0.005) -> tuple[str, dict[str, Any]]:
    """Self-contained exact MuJoCo Go2 physics XML builder (zero external script deps)."""
    import numpy as np

    from flexgraph.featherstone import build_go2_rigid_quadruped_graph, compile_articulation_tree

    graph = build_go2_rigid_quadruped_graph()
    tree = compile_articulation_tree(graph)

    root = ET.Element('mujoco', model='go2_sim2sim_cli')
    ET.SubElement(root, 'compiler', angle='radian', coordinate='local', autolimits='true')
    ET.SubElement(
        root,
        'option',
        timestep=f'{float(dt):.6f}',
        gravity=f'{graph.gravity[0]:.6f} {graph.gravity[1]:.6f} {graph.gravity[2]:.6f}',
        integrator='implicitfast',
        iterations='50',
        tolerance='1e-8',
    )
    wb = ET.SubElement(root, 'worldbody')
    ET.SubElement(
        wb,
        'geom',
        name='ground_plane',
        type='plane',
        size='45 45 0.1',
        pos='0 0 0',
        contype='2',
        conaffinity='1',
        condim='3',
        friction='0.01 0.005 0.0001',
    )

    caps_by_body: dict[int, list[Any]] = {}
    for col in tree.colliders:
        caps_by_body.setdefault(int(col.body_id), []).append(col)

    def _add_colliders(elem: ET.Element, tb: int) -> None:
        for col in caps_by_body.get(tb, ()):
            if col.is_sphere:
                ET.SubElement(
                    elem,
                    'geom',
                    name=f'{col.name}_col',
                    type='sphere',
                    pos=f'{col.p_a[0]:.6f} {col.p_a[1]:.6f} {col.p_a[2]:.6f}',
                    size=f'{col.radius_m:.6f}',
                    contype='1',
                    conaffinity='2',
                    condim='3',
                    friction=f'{col.mu:.4f} 0.005 0.0001',
                )
            else:
                ET.SubElement(
                    elem,
                    'geom',
                    name=f'{col.name}_col',
                    type='capsule',
                    fromto=(
                        f'{col.p_a[0]:.6f} {col.p_a[1]:.6f} {col.p_a[2]:.6f} '
                        f'{col.p_b[0]:.6f} {col.p_b[1]:.6f} {col.p_b[2]:.6f}'
                    ),
                    size=f'{col.radius_m:.6f}',
                    contype='1',
                    conaffinity='2',
                    condim='3',
                    friction=f'{col.mu:.4f} 0.005 0.0001',
                )

    def _add_inertial(elem: ET.Element, tb: int) -> None:
        cx, cy, cz = tree.com[tb]
        ib = tree.I_body[tb]
        ET.SubElement(
            elem,
            'inertial',
            pos=f'{cx:.6f} {cy:.6f} {cz:.6f}',
            mass=f'{tree.mass[tb]:.6f}',
            fullinertia=f'{ib[0]:.8f} {ib[4]:.8f} {ib[8]:.8f} {ib[1]:.8f} {ib[2]:.8f} {ib[5]:.8f}',
        )

    z0 = float(tree.q_default[2])
    torso = ET.SubElement(wb, 'body', name='torso', pos=f'0 0 {z0:.6f}')
    ET.SubElement(torso, 'freejoint', name='root_free')
    _add_inertial(torso, 0)
    _add_colliders(torso, 0)

    actuator = ET.SubElement(root, 'actuator')
    body_elems: dict[int, ET.Element] = {0: torso}

    for tb in range(1, tree.n_bodies):
        p_tb = tree.parent[tb]
        px, py, pz = tree.X_T_pos[tb]
        be = ET.SubElement(body_elems[p_tb], 'body', name=tree.body_names[tb], pos=f'{px:.6f} {py:.6f} {pz:.6f}')
        body_elems[tb] = be
        ax = tree.axis_local[tb]
        arm = float(tree.armature[tree.v_offset[tb]])
        j_kw: dict[str, str] = {
            'name': tree.joint_names[tb],
            'type': 'hinge',
            'axis': f'{ax[0]:.6f} {ax[1]:.6f} {ax[2]:.6f}',
            'armature': f'{arm:.6f}',
            'damping': '0.0',
        }
        if tree.has_limits[tb]:
            j_kw['limited'] = 'true'
            j_kw['range'] = f'{tree.q_min[tb]:.6f} {tree.q_max[tb]:.6f}'
        ET.SubElement(be, 'joint', **j_kw)
        _add_inertial(be, tb)
        _add_colliders(be, tb)
        tlim = float(tree.tau_max[tb])
        ET.SubElement(
            actuator,
            'motor',
            name=f'{tree.joint_names[tb]}_motor',
            joint=tree.joint_names[tb],
            gear='1',
            ctrllimited='true',
            ctrlrange=f'{-tlim:.6f} {tlim:.6f}',
        )

    specs = {
        'q_default': np.asarray(tree.q_default, dtype=np.float64),
        'kp': np.asarray([tree.kp[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
        'kd': np.asarray([tree.kd[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
        'tau_max': np.asarray([tree.tau_max[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
        'omega_max': np.asarray([tree.omega_max[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
        'total_mass_kg': float(sum(tree.mass)),
    }
    return ET.tostring(root, encoding='unicode'), specs


def _run_go2_mujoco_policy(
    act_fn: Callable[[Any], Any],
    *,
    cmd: tuple[float, float, float] = (1.0, 0.0, 0.0),
    duration_s: float = 6.0,
    dt: float = 0.005,
    decimation: int = 4,
    action_scale: float = 0.30,
    clip_actions: float = 5.0,
) -> dict[str, Any]:
    """Run an independent MuJoCo Go2 rollout driven by any ``act_fn(obs_48d) -> act_12d``."""
    import mujoco
    import numpy as np

    step_dt = float(dt) * int(decimation)
    steps = max(1, int(round(float(duration_s) / step_dt)))
    cmd_arr = np.asarray(cmd, dtype=np.float64)

    xml_str, specs = _build_go2_mujoco_xml_standalone(dt=dt)
    mj_model = mujoco.MjModel.from_xml_string(xml_str)
    mj_data = mujoco.MjData(mj_model)
    torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, 'torso')
    foot_geom_ids = [
        mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f'{lbl}_foot_col')
        for lbl, _, _ in _GO2_LEGS
    ]

    q_def = specs['q_default']
    q_def_j = q_def[7:19].copy()
    mj_data.qpos[0:3] = q_def[0:3]
    mj_data.qpos[3:7] = [q_def[6], q_def[3], q_def[4], q_def[5]]
    mj_data.qpos[7:19] = q_def_j
    mj_data.qvel[:] = 0.0
    mujoco.mj_forward(mj_model, mj_data)

    kp, kd, tmax, wmax = specs['kp'], specs['kd'], specs['tau_max'], specs['omega_max']
    last_action = np.zeros(12, dtype=np.float32)

    vx_hist = np.zeros(steps, dtype=np.float64)
    vy_hist = np.zeros(steps, dtype=np.float64)
    wz_hist = np.zeros(steps, dtype=np.float64)
    h_hist = np.zeros(steps, dtype=np.float64)
    tilt_hist = np.zeros(steps, dtype=np.float64)
    fc_hist = np.zeros((steps, 4), dtype=np.float64)
    qpos_end = np.zeros_like(mj_data.qpos)
    f6_buf = np.zeros(6, dtype=np.float64)
    fell = False

    def _obs_and_state() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        R_bw = mj_data.xmat[torso_id].reshape(3, 3).T
        v_lin_b = R_bw @ mj_data.qvel[0:3]
        w_ang_b = mj_data.qvel[3:6].copy()
        g_b = R_bw @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        obs = np.empty(48, dtype=np.float32)
        obs[0:3] = v_lin_b * 2.0
        obs[3:6] = w_ang_b * 0.25
        obs[6:9] = g_b
        obs[9] = cmd_arr[0] * 2.0
        obs[10] = cmd_arr[1] * 2.0
        obs[11] = cmd_arr[2] * 0.25
        obs[12:24] = mj_data.qpos[7:19] - q_def_j
        obs[24:36] = mj_data.qvel[6:18] * 0.05
        obs[36:48] = last_action
        tilt_deg = float(math.degrees(math.acos(float(np.clip(-g_b[2], -1.0, 1.0)))))
        return obs, v_lin_b, w_ang_b, tilt_deg

    t0 = time.perf_counter()
    for t in range(steps):
        obs_np, _, _, _ = _obs_and_state()
        act_raw = np.asarray(act_fn(obs_np), dtype=np.float32).reshape(12)
        act_cl = np.clip(act_raw, -clip_actions, clip_actions).astype(np.float32)
        last_action = act_cl
        q_tgt = q_def_j + float(action_scale) * act_cl.astype(np.float64)

        for _ in range(int(decimation)):
            qj = mj_data.qpos[7:19]
            qdj = mj_data.qvel[6:18]
            tau_pred = kp * (q_tgt - qj) - kd * qdj
            tcap = np.where(
                tau_pred * qdj > 0.0,
                tmax * np.clip(1.0 - np.abs(qdj) / wmax, 0.0, 1.0),
                tmax,
            )
            mj_data.ctrl[:] = np.clip(tau_pred, -tcap, tcap)
            mujoco.mj_step(mj_model, mj_data)

        _, v_b, w_b, tilt_deg = _obs_and_state()
        foot_f = np.zeros(4, dtype=np.float64)
        for ci in range(mj_data.ncon):
            c = mj_data.contact[ci]
            for fi, gid in enumerate(foot_geom_ids):
                if c.geom1 == gid or c.geom2 == gid:
                    mujoco.mj_contactForce(mj_model, mj_data, ci, f6_buf)
                    foot_f[fi] += float(np.linalg.norm(f6_buf[:3]))

        vx_hist[t] = float(v_b[0])
        vy_hist[t] = float(v_b[1])
        wz_hist[t] = float(w_b[2])
        h_hist[t] = float(mj_data.qpos[2])
        tilt_hist[t] = tilt_deg
        fc_hist[t] = (foot_f > 1.0).astype(np.float64)

        if mj_data.qpos[2] < 0.14 or tilt_deg > 60.0 or not np.all(np.isfinite(mj_data.qpos)):
            fell = True

    wall_s = max(time.perf_counter() - t0, 1e-9)
    qpos_end[:] = mj_data.qpos
    ss = min(steps - 1, int(round(0.6 / step_dt)))
    fc_ss = fc_hist[ss:]
    diag_sync = float(0.5 * (np.mean(fc_ss[:, 0] == fc_ss[:, 3]) + np.mean(fc_ss[:, 1] == fc_ss[:, 2])))

    return {
        'duration_s': float(duration_s),
        'steps': int(steps),
        'wall_s': float(wall_s),
        'cmd': [float(cmd[0]), float(cmd[1]), float(cmd[2])],
        'mean_vx': float(np.mean(vx_hist[ss:])),
        'mean_vy': float(np.mean(vy_hist[ss:])),
        'mean_wz': float(np.mean(wz_hist[ss:])),
        'vx_mae': float(np.mean(np.abs(vx_hist[ss:] - cmd[0]))),
        'mean_height': float(np.mean(h_hist[ss:])),
        'max_tilt_deg': float(np.max(tilt_hist[ss:])),
        'diag_trot_sync': diag_sync,
        'dist_x': float(mj_data.qpos[0] - q_def[0]),
        'falls': int(fell),
        'qpos_end': qpos_end.tolist(),
    }


def _load_fast_ppo_actor(ckpt_path: Path, device: str = 'cpu') -> tuple[Any, dict[str, Any]]:
    import torch

    from flexgraph.lab.fast_ppo import AsymmetricActorCritic

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get('cfg', {})
    model = AsymmetricActorCritic(
        obs_dim=int(ckpt['obs_dim']),
        critic_obs_dim=int(ckpt.get('critic_obs_dim', ckpt['obs_dim'])),
        action_dim=int(ckpt['action_dim']),
        actor_hidden_dims=tuple(cfg.get('actor_hidden_dims', (512, 256, 128))),
        critic_hidden_dims=tuple(cfg.get('critic_hidden_dims', (512, 256, 128))),
        activation=str(cfg.get('activation', 'elu')),
        initial_std=float(cfg.get('initial_std', 0.8)),
        min_std=float(cfg.get('min_std', 0.12)),
        max_std=float(cfg.get('max_std', 1.5)),
        normalize_obs=bool(cfg.get('normalize_obs', True)),
        obs_clip=float(cfg.get('obs_clip', 10.0)),
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, ckpt


def _cmd_sim2sim(args: argparse.Namespace) -> int:
    robot = _resolve_robot_name(args.robot)
    if robot != 'unitree_go2':
        raise ValueError(f'MuJoCo Sim2Sim currently supports unitree_go2, got {args.robot!r}')

    ckpt_path = Path(args.ckpt) if args.ckpt else None
    rust_swb_path = Path(args.rust_swb) if args.rust_swb else None
    if ckpt_path is not None and ckpt_path.suffix.lower() == '.swb' and rust_swb_path is None:
        rust_swb_path = ckpt_path
        ckpt_path = None
    if ckpt_path is None and rust_swb_path is None:
        raise ValueError('Provide a .pt checkpoint path and/or --rust-swb <path.swb>')

    cmd = (float(args.vx), float(args.vy), float(args.wz))
    results: dict[str, Any] = {'robot': robot, 'cmd': list(cmd), 'seconds': float(args.seconds)}

    if ckpt_path is not None:
        import torch

        model, _ = _load_fast_ppo_actor(ckpt_path, device=str(args.device))
        dev = torch.device(args.device)

        @torch.no_grad()
        def _pt_act(obs_np: Any) -> Any:
            t = torch.from_numpy(obs_np).to(device=dev, dtype=torch.float32).unsqueeze(0)
            return model.act_inference(t)[0].detach().cpu().numpy()

        pt_res = _run_go2_mujoco_policy(
            _pt_act,
            cmd=cmd,
            duration_s=float(args.seconds),
            dt=float(args.dt),
            decimation=int(args.decimation),
            action_scale=float(args.action_scale),
        )
        results['pytorch'] = pt_res
        print(
            f'[PyTorch MuJoCo Sim2Sim] {ckpt_path.name} | {args.seconds:.1f}s | '
            f'falls={pt_res["falls"]} | vx={pt_res["mean_vx"]:.3f} m/s (cmd {cmd[0]:.2f}) | '
            f'trot_sync={pt_res["diag_trot_sync"]*100:.1f}% | h={pt_res["mean_height"]:.3f}m | '
            f'max_tilt={pt_res["max_tilt_deg"]:.1f}deg'
        )

    if rust_swb_path is not None:
        from flexgraph.deploy_rust import RustMlpPolicyRuntime

        rt = RustMlpPolicyRuntime(rust_swb_path)
        try:
            rt_res = _run_go2_mujoco_policy(
                rt.infer,
                cmd=cmd,
                duration_s=float(args.seconds),
                dt=float(args.dt),
                decimation=int(args.decimation),
                action_scale=float(args.action_scale),
            )
        finally:
            if hasattr(rt, 'close'):
                rt.close()
        results['rust'] = rt_res
        print(
            f'[Pure-Rust MuJoCo Sim2Sim] {rust_swb_path.name} | {args.seconds:.1f}s | '
            f'falls={rt_res["falls"]} | vx={rt_res["mean_vx"]:.3f} m/s (cmd {cmd[0]:.2f}) | '
            f'trot_sync={rt_res["diag_trot_sync"]*100:.1f}% | h={rt_res["mean_height"]:.3f}m | '
            f'max_tilt={rt_res["max_tilt_deg"]:.1f}deg'
        )

    if 'pytorch' in results and 'rust' in results:
        import numpy as np

        diff_q = float(np.max(np.abs(np.asarray(results['pytorch']['qpos_end']) - np.asarray(results['rust']['qpos_end']))))
        diff_vx = abs(results['pytorch']['mean_vx'] - results['rust']['mean_vx'])
        results['parity'] = {'qpos_end_max_diff': diff_q, 'mean_vx_diff': diff_vx}
        print(f'[Parity PyTorch vs Pure-Rust] mean_vx_diff={diff_vx:.2e} m/s | qpos_end_max_diff={diff_q:.2e}')

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding='utf-8')
    return 0


# ---------------------------------------------------------------------------
# Pure-Rust SWB Exporter (`flexgraph export-rust`)
# ---------------------------------------------------------------------------
def _detect_checkpoint_arch(ckpt_path: Path) -> str:
    import torch

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f'Unsupported checkpoint payload type: {type(ckpt).__name__}')
    schema = str(ckpt.get('schema', '')).lower()
    if 'fast_ppo' in schema:
        return 'fast_ppo'
    sd = ckpt.get('model') or ckpt.get('model_state_dict') or ckpt.get('state_dict') or {}
    if isinstance(sd, dict):
        keys = set(sd.keys())
        if any(k.startswith('actor.') for k in keys) and 'obs_dim' in ckpt and 'action_dim' in ckpt:
            return 'fast_ppo'
        if any('context_tcn.' in k or 'actor_moe.' in k for k in keys):
            return 'flexwm'
        if any('est_tcn.' in k for k in keys):
            return 'estnet'
    mtype = str(ckpt.get('model_type', '')).lower()
    if 'flexwm' in mtype:
        return 'flexwm'
    if 'est' in mtype:
        return 'estnet'
    return 'fast_ppo' if ('obs_dim' in ckpt and 'action_dim' in ckpt) else 'estnet'


def _cmd_export_rust(args: argparse.Namespace) -> int:
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arch = str(args.arch).strip().lower()
    if arch == 'auto':
        arch = _detect_checkpoint_arch(ckpt_path)

    pt_bytes = ckpt_path.stat().st_size

    if arch == 'fast_ppo':
        from flexgraph.deploy_rust import RustMlpPolicyRuntime, export_fast_ppo_to_swb

        report = export_fast_ppo_to_swb(
            ckpt_path,
            out_path,
            robot_name=_resolve_robot_name(args.robot),
            action_scale=float(args.action_scale),
        )
        swb_bytes = out_path.stat().st_size
        ratio = pt_bytes / max(swb_bytes, 1)
        crc = report.get('crc32', 0) if isinstance(report, dict) else 0
        print(
            f'Exported fast_ppo -> {out_path} '
            f'({swb_bytes / 1024:.1f} KB vs {pt_bytes / 1024:.1f} KB .pt, {ratio:.1f}x smaller, crc32=0x{int(crc):08X})'
        )
        if not args.no_parity:
            try:
                import numpy as np
                import torch

                model, ckpt = _load_fast_ppo_actor(ckpt_path, device='cpu')
                obs_dim = int(ckpt['obs_dim'])
                rng = np.random.default_rng(0)
                rt = RustMlpPolicyRuntime(out_path)
                try:
                    max_diff = 0.0
                    for _ in range(8):
                        obs = rng.standard_normal(obs_dim).astype(np.float32)
                        with torch.no_grad():
                            y_pt = model.act_inference(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
                        y_rs = np.asarray(rt.infer(obs), dtype=np.float32)
                        max_diff = max(max_diff, float(np.max(np.abs(y_pt - y_rs))))
                finally:
                    if hasattr(rt, 'close'):
                        rt.close()
                print(f'  Parity check (PyTorch vs Rust DLL, 8 probes): max_abs_diff={max_diff:.3e}')
            except FileNotFoundError as exc:
                print(f'  Parity check skipped (Rust DLL not built): {exc}')
        return 0

    if arch in ('estnet', 'flexwm', 'temporal'):
        from serpworm.deploy.rust_export import export_checkpoint_to_swb

        report = export_checkpoint_to_swb(ckpt_path, out_path)
        swb_bytes = out_path.stat().st_size
        ratio = pt_bytes / max(swb_bytes, 1)
        print(
            f'Exported {report.get("model_type", arch)} -> {out_path} '
            f'({swb_bytes / 1024:.1f} KB vs {pt_bytes / 1024:.1f} KB .pt, {ratio:.1f}x smaller, '
            f'crc32=0x{int(report.get("crc32", 0)):08X})'
        )
        return 0

    raise ValueError(f'Unsupported --arch {args.arch!r}')


# ---------------------------------------------------------------------------
# GPU & Rust Microbenchmarks (`flexgraph bench`)
# ---------------------------------------------------------------------------
def _bench_featherstone(quick: bool) -> dict[str, Any]:
    import torch

    from flexgraph.featherstone import FeatherstoneGpuSolver, build_go2_rigid_quadruped_graph
    from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

    B = 512 if quick else 4096
    n_calls = 40 if quick else 100
    substeps = 4
    graph = build_go2_rigid_quadruped_graph()
    world = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    solver = FeatherstoneGpuSolver(graph, world, batch=B, dt=0.005, device='cuda', dtype=torch.float32, pgs_iters=8)
    solver.reset()
    for _ in range(5):
        solver.step(steps=substeps)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_calls):
        solver.step(steps=substeps)
    torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-9)
    pol_sps = (n_calls * B) / elapsed
    lat_ms = (elapsed / n_calls) * 1e3
    return {
        'suite': 'featherstone',
        'workload': f'Go2 B={B} ({substeps} substeps)',
        'throughput': f'{pol_sps / 1e6:.2f}M env-steps/s',
        'latency': f'{lat_ms:.3f} ms/call',
        'status': 'OK',
        'value': pol_sps,
    }


def _bench_collision(quick: bool) -> dict[str, Any]:
    import torch

    from flexgraph.collision import BoxShape, GpuRigidStackSolver, RigidBodyCollider

    B = 256 if quick else 1024
    n_steps = 40 if quick else 120
    half = (0.05, 0.05, 0.05)
    bodies = [
        RigidBodyCollider(
            shape=BoxShape(half),
            mass=0.5,
            position=(0.0, 0.0, 0.05 + i * 0.101),
            friction=0.6,
            restitution=0.05,
        )
        for i in range(5)
    ]
    solver = GpuRigidStackSolver(bodies, num_envs=B, dt=0.005, device='cuda')
    for _ in range(5):
        solver.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        solver.step()
    torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-9)
    sps = (n_steps * B) / elapsed
    lat_ms = (elapsed / n_steps) * 1e3
    return {
        'suite': 'collision',
        'workload': f'5-box stack B={B}',
        'throughput': f'{sps / 1e6:.2f}M env-steps/s',
        'latency': f'{lat_ms:.3f} ms/step',
        'status': 'OK',
        'value': sps,
    }


def _bench_render(quick: bool) -> dict[str, Any]:
    import torch

    from flexgraph.featherstone import FeatherstoneGpuSolver, build_go2_rigid_quadruped_graph
    from flexgraph.render import GpuPbrCamera, PbrCameraCfg, build_robot_visuals_from_graph, look_at_pose
    from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

    B = 32 if quick else 128
    n_frames = 30 if quick else 80
    graph = build_go2_rigid_quadruped_graph()
    world = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    solver = FeatherstoneGpuSolver(graph, world, batch=B, dt=0.005, device='cuda', dtype=torch.float32)
    solver.reset()
    visuals = build_robot_visuals_from_graph(graph, tree=solver.tree)
    cam = GpuPbrCamera(PbrCameraCfg.fast(64, 64), visuals, world=world, batch=B, device='cuda')
    pose = look_at_pose((1.2, -1.0, 0.7), (0.0, 0.0, 0.25), device='cuda').expand(B, 7).contiguous()
    for _ in range(5):
        cam.render(solver.x, pose)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_frames):
        cam.render(solver.x, pose)
    torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-9)
    fps = (n_frames * B) / elapsed
    lat_ms = (elapsed / n_frames) * 1e3
    return {
        'suite': 'render',
        'workload': f'Go2 64x64 RGB-D B={B}',
        'throughput': f'{fps / 1e3:.1f}k FPS',
        'latency': f'{lat_ms:.3f} ms/batch',
        'status': 'OK',
        'value': fps,
    }


def _bench_fluid(quick: bool) -> dict[str, Any]:
    import torch

    from flexgraph.continuum.fluid_sph_gpu import SphFluidGpuSolver, make_fluid_block, make_fluid_tank_world

    spacing = 0.04 if quick else 0.025
    n_steps = 20 if quick else 50
    substeps = 4
    tank = make_fluid_tank_world((-0.3, 0.3), (-0.25, 0.25), z_min=0.0, wall_height=0.6)
    pts = make_fluid_block((-0.24, 0.24), (-0.20, 0.20), (0.02, 0.22), spacing=spacing, dtype=torch.float32)
    solver = SphFluidGpuSolver(pts, tank, batch=1, spacing=spacing, dt=0.004, substeps=substeps, device='cuda', dtype=torch.float32)
    for _ in range(2):
        solver.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        solver.step()
    torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-9)
    n_p = int(solver.N)
    ptcl_sps = (n_steps * substeps * n_p) / elapsed
    lat_ms = (elapsed / n_steps) * 1e3
    return {
        'suite': 'fluid',
        'workload': f'WCSPH N={n_p:,d} ({substeps} substeps)',
        'throughput': f'{ptcl_sps / 1e6:.2f}M ptcl-sub/s',
        'latency': f'{lat_ms:.3f} ms/step',
        'status': 'OK',
        'value': ptcl_sps,
    }


def _bench_rust(quick: bool) -> dict[str, Any]:
    from flexgraph.deploy_rust import benchmark_rust_swb, export_fast_ppo_to_swb

    ckpt = Path('runs/go2_fast/go2_fast_policy.pt')
    if not ckpt.is_file():
        return {
            'suite': 'rust',
            'workload': 'Go2 48D->12D MLP (.swb)',
            'throughput': 'N/A',
            'latency': 'N/A',
            'status': 'SKIP (no ckpt)',
            'value': 0.0,
        }
    iters = 500 if quick else 5000
    with tempfile.TemporaryDirectory() as tmp:
        swb = Path(tmp) / 'go2_bench.swb'
        export_fast_ppo_to_swb(ckpt, swb, robot_name='unitree_go2')
        stats = benchmark_rust_swb(swb, iters=iters)
    p50 = float(stats.get('p50_us', stats.get('median_us', stats.get('mean_us', 0.0))))
    p99 = float(stats.get('p99_us', p50))
    rate = 1e6 / max(p50, 1e-6)
    return {
        'suite': 'rust',
        'workload': f'Go2 48D->12D MLP ({iters} iters)',
        'throughput': f'{rate / 1e3:.1f}k infer/s',
        'latency': f'p50={p50:.2f} us (p99={p99:.2f} us)',
        'status': 'OK',
        'value': p50,
    }


def run_benchmarks(suite: str = 'quick') -> list[dict[str, Any]]:
    """Run selected benchmark suite(s) and return structured result rows."""
    key = str(suite).strip().lower()
    quick = key == 'quick'
    runners: dict[str, Callable[[bool], dict[str, Any]]] = {
        'featherstone': _bench_featherstone,
        'collision': _bench_collision,
        'render': _bench_render,
        'fluid': _bench_fluid,
        'rust': _bench_rust,
    }
    if key in ('quick', 'all'):
        selected = ['featherstone', 'collision', 'render', 'fluid', 'rust']
    elif key in runners:
        selected = [key]
    else:
        raise ValueError(f'Unknown bench suite {suite!r}; expected quick, all, or one of {list(runners)}')

    rows: list[dict[str, Any]] = []
    for name in selected:
        try:
            rows.append(runners[name](quick))
        except Exception as exc:
            rows.append({
                'suite': name,
                'workload': '-',
                'throughput': 'N/A',
                'latency': 'N/A',
                'status': f'SKIP ({type(exc).__name__})',
                'value': 0.0,
            })
    return rows


def format_bench_markdown(rows: Sequence[dict[str, Any]]) -> str:
    """Format benchmark result rows as a clean Markdown table."""
    lines = [
        '| Suite | Workload | Throughput | Latency | Status |',
        '| :--- | :--- | ---: | ---: | :---: |',
    ]
    for r in rows:
        lines.append(
            f'| {r["suite"]} | {r["workload"]} | {r["throughput"]} | {r["latency"]} | {r["status"]} |'
        )
    return '\n'.join(lines)


def _cmd_bench(args: argparse.Namespace) -> int:
    rows = run_benchmarks(args.suite)
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    print(format_bench_markdown(rows))
    return 0


def _cmd_scenes(args: argparse.Namespace) -> int:
    from flexgraph.assets_zoo.scenes import build_scene, list_scenes, scene_info
    from flexgraph.scene_io import list_preset_scenes

    target = getattr(args, 'info', '') or ''
    export_usda = getattr(args, 'export_usda', '') or ''

    if target:
        sc = build_scene(target)
        info = sc.summary()
        if export_usda:
            out_p = sc.export_usda(export_usda)
            info['exported_usda'] = str(out_p)
        if args.json:
            print(json.dumps(info, indent=2))
            return 0
        print(f'=== FlexGraph 3D Scene: {info["name"]} ({info["category"]}) ===')
        print(f'  Description       : {info["description"]}')
        print(f'  Static Mesh Parts : {info["num_static_parts"]} ({info["num_static_vertices"]} verts, {info["num_static_triangles"]} tris)')
        print(f'  Dynamic Objects   : {info["num_dynamic_objects"]} ({", ".join(info["dynamic_object_names"])})')
        print(f'  Bounds (m)        : min={info["bounds_min"]}, max={info["bounds_max"]}')
        print(f'  Cameras           : {", ".join(info["cameras"])}')
        print(f'  Recommended Robots: {", ".join(info["recommended_robots"])}')
        if 'exported_usda' in info:
            print(f'  Exported USDA     : {info["exported_usda"]}')
        return 0

    proc_rows = [scene_info(name) for name in list_scenes()]
    presets = list_preset_scenes()
    if args.json:
        print(json.dumps({'procedural_scenes': proc_rows, 'preset_scenes': presets}, indent=2))
        return 0

    print('=== FlexGraph Built-In 3D Procedural Scenes ===')
    print(f'{"Name":<26} {"Category":<11} {"Tris":>6} {"DynObj":>6}  Recommended Robots')
    print('-' * 78)
    for r in proc_rows:
        robots_s = ', '.join(r['recommended_robots'])
        print(
            f'{r["name"]:<26} {r["category"]:<11} {r["num_static_triangles"]:>6} '
            f'{r["num_dynamic_objects"]:>6}  {robots_s}'
        )
    print('\n=== Declarative SceneConfig Presets ===')
    print('  ' + ', '.join(presets))
    return 0


def _collect_tasks_catalog() -> list[dict[str, Any]]:
    """Collect registered RL tasks from ``flexgraph.lab.suite`` (with fallback to core envs)."""
    try:
        from flexgraph.lab import suite as lab_suite  # type: ignore[attr-defined]

        list_fn = getattr(lab_suite, 'list_tasks', None)
        spec_fn = getattr(lab_suite, 'get_task_spec', None)
        cfg_fn = getattr(lab_suite, 'get_task_cfg', None)
        if callable(list_fn):
            rows: list[dict[str, Any]] = []
            for tid in list_fn():
                entry: dict[str, Any] = {'task_id': str(tid), 'source': 'flexgraph.lab.suite'}
                if callable(spec_fn):
                    try:
                        sp = spec_fn(tid)
                        for k in ('robot', 'category', 'obs_dim', 'critic_obs_dim', 'action_dim', 'description'):
                            if hasattr(sp, k):
                                entry[k] = getattr(sp, k)
                    except Exception:
                        pass
                elif callable(cfg_fn):
                    try:
                        cfg = cfg_fn(tid)
                        if isinstance(cfg, dict):
                            entry.update(cfg)
                        else:
                            for k in ('robot', 'category', 'description', 'obs_dim', 'act_dim', 'default_num_envs', 'dt'):
                                if hasattr(cfg, k):
                                    entry[k] = getattr(cfg, k)
                    except Exception:
                        pass
                rows.append(entry)
            if rows:
                return rows
    except Exception:
        pass

    return [
        {
            'task_id': 'FlexGraph-Go2-Flat-v0',
            'robot': 'unitree_go2',
            'category': 'locomotion',
            'description': 'Fused GPU Unitree Go2 quadruped velocity tracking on flat terrain.',
            'source': 'flexgraph.lab.fast_quadruped',
        },
        {
            'task_id': 'FlexGraph-Go2-Stairs-v0',
            'robot': 'unitree_go2',
            'category': 'locomotion',
            'description': 'Unitree Go2 pure-BVH 10-step staircase climbing with GPU height scanner.',
            'source': 'scripts.train_go2_stairs_bvh',
        },
        {
            'task_id': 'FlexGraph-G1-Walk-v0',
            'robot': 'unitree_g1',
            'category': 'humanoid',
            'description': 'Unitree G1 23-DoF bipedal humanoid walking with Z2 symmetry.',
            'source': 'scripts.train_g1_fast',
        },
        {
            'task_id': 'FlexGraph-Franka-Grasp-v0',
            'robot': 'franka_panda',
            'category': 'manipulation',
            'description': 'Franka Panda 8-DoF tabletop cube grasp & lift with condim=4 torsional friction.',
            'source': 'scripts.train_franka_grasp',
        },
    ]


def _cmd_tasks(args: argparse.Namespace) -> int:
    catalog = _collect_tasks_catalog()
    target = getattr(args, 'info', '') or ''
    if target:
        hit = next((r for r in catalog if r['task_id'].lower() == target.lower()), None)
        if hit is None:
            avail = [r['task_id'] for r in catalog]
            raise ValueError(f'Unknown task {target!r}; available: {avail}')
        if args.json:
            print(json.dumps(hit, indent=2, default=str))
            return 0
        print(f'=== FlexGraph RL Task: {hit["task_id"]} ===')
        for k, v in hit.items():
            if k != 'task_id':
                print(f'  {k:<18}: {v}')
        return 0

    if args.json:
        print(json.dumps({'tasks': catalog}, indent=2, default=str))
        return 0

    print(f'=== FlexGraph RL Task Suite ({len(catalog)}) ===')
    print(f'{"Task ID":<32} {"Robot":<16} Description')
    print('-' * 82)
    for r in catalog:
        print(f'{str(r.get("task_id", "")):<32} {str(r.get("robot", "-")):<16} {str(r.get("description", ""))}')
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from benchmarks.bench_community_audit import format_audit_summary, run_community_audit

    secs = [s.strip().upper() for s in str(args.sections).split(',') if s.strip()]
    copy_dir = Path(args.copy_artifact_dir) if args.copy_artifact_dir else None
    results = run_community_audit(
        sections=secs,
        mode=str(args.mode),
        out_dir=Path(args.out_dir),
        generate_plots=not bool(args.no_plot),
        copy_artifact_dir=copy_dir,
        merge_existing=bool(getattr(args, 'merge', False)),
    )
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print('\n' + format_audit_summary(results))
    return 0


# ---------------------------------------------------------------------------
# Argument Parser & Main Entrypoint
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='flexgraph',
        description='FlexGraph multi-physics NVRTC robotics platform CLI.',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    # list
    p_list = sub.add_parser('list', help='List Zoo robots, archetypes, preset scenes, and backend status.')
    p_list.add_argument('--json', action='store_true', help='Output JSON instead of human-readable tables.')
    p_list.set_defaults(func=_cmd_list)

    # info
    p_info = sub.add_parser('info', help='Inspect a robot, archetype, URDF/MJCF, or scene file.')
    p_info.add_argument('robot', help='Zoo robot name, archetype, URDF/MJCF path, or scene JSON/YAML.')
    p_info.add_argument('--json', action='store_true', help='Output JSON.')
    p_info.set_defaults(func=_cmd_info)

    # view
    p_view = sub.add_parser('view', help='Render/view a robot with native GpuPbrCamera (zero MuJoCo).')
    p_view.add_argument('robot', help='Zoo robot name, archetype, or URDF/MJCF path.')
    p_view.add_argument('--terrain', default='flat', choices=('flat', 'stairs', 'rough'))
    p_view.add_argument('--headless', action='store_true', help='Render without opening a GUI window.')
    p_view.add_argument('--out', default='', help='Output PNG/JPG image or MP4/GIF video path.')
    p_view.add_argument('--width', type=int, default=640)
    p_view.add_argument('--height', type=int, default=360)
    p_view.add_argument('--frames', type=int, default=60, help='Frame count for MP4/GIF recording.')
    p_view.add_argument('--steps', type=int, default=4, help='Physics substeps per rendered frame.')
    p_view.add_argument('--settle-frames', type=int, default=2, help='Sim frames before capturing a still image.')
    p_view.add_argument('--fps', type=int, default=30)
    p_view.add_argument('--orbit', type=float, default=1.5, help='Camera yaw degrees/frame for MP4/GIF.')
    p_view.add_argument('--yaw', type=float, default=35.0)
    p_view.add_argument('--pitch', type=float, default=22.0)
    p_view.add_argument('--distance', type=float, default=None)
    p_view.add_argument('--fast', action='store_true', help='Use fast PBR preset instead of quality.')
    p_view.add_argument('--no-overlay', action='store_true', help='Disable FPS HUD overlay.')
    p_view.add_argument('--web', action='store_true', help='Serve interactive browser 3D viewer over HTTP.')
    p_view.add_argument('--host', default='127.0.0.1', help='Bind host for --web server.')
    p_view.add_argument('--port', type=int, default=8765, help='Bind port for --web server (0 = ephemeral).')
    p_view.add_argument('--paused', action='store_true', help='Start --web server paused.')
    p_view.add_argument('--web-timeout', type=float, default=0.0, help='Optional auto-stop timeout (s) for --web.')
    p_view.set_defaults(func=_cmd_view)

    # train
    p_train = sub.add_parser('train', help='Train a policy via FastGpuPPO or FlexGraphPPOTrainer.')
    p_train.add_argument('robot', help='Target robot (e.g. unitree_go2) or built-in archetype.')
    p_train.add_argument('--envs', type=int, default=4096)
    p_train.add_argument('--iters', type=int, default=100)
    p_train.add_argument('--out', default='runs/flexgraph_cli')
    p_train.add_argument('--terrain', default='flat', choices=('flat', 'rough', 'stairs'))
    p_train.add_argument('--horizon', type=int, default=24)
    p_train.add_argument('--seed', type=int, default=42)
    p_train.add_argument('--log-interval', type=int, default=10)
    p_train.add_argument('--policy-arch', default='him_dreamwaq', choices=('him_dreamwaq', 'flexwm'))
    p_train.add_argument('--device', default='auto')
    p_train.add_argument('--no-cuda-graph', action='store_true')
    p_train.set_defaults(func=_cmd_train)

    # sim2sim
    p_sim = sub.add_parser('sim2sim', help='Run independent MuJoCo Sim2Sim (.pt and/or pure-Rust .swb).')
    p_sim.add_argument('ckpt', nargs='?', default=None, help='Path to PyTorch .pt checkpoint or .swb binary.')
    p_sim.add_argument('--robot', default='unitree_go2')
    p_sim.add_argument('--seconds', type=float, default=6.0)
    p_sim.add_argument('--rust-swb', default='', help='Optional pure-Rust .swb model path.')
    p_sim.add_argument('--vx', type=float, default=1.0)
    p_sim.add_argument('--vy', type=float, default=0.0)
    p_sim.add_argument('--wz', type=float, default=0.0)
    p_sim.add_argument('--dt', type=float, default=0.005)
    p_sim.add_argument('--decimation', type=int, default=4)
    p_sim.add_argument('--action-scale', type=float, default=0.30)
    p_sim.add_argument('--device', default='cpu')
    p_sim.add_argument('--out-json', default='')
    p_sim.set_defaults(func=_cmd_sim2sim)

    # export-rust
    p_exp = sub.add_parser('export-rust', help='Export a checkpoint (.pt) to a zero-dependency Rust .swb binary.')
    p_exp.add_argument('ckpt', help='Source PyTorch checkpoint (.pt).')
    p_exp.add_argument('--out', required=True, help='Destination .swb file path.')
    p_exp.add_argument('--arch', default='auto', choices=('auto', 'fast_ppo', 'estnet', 'flexwm'))
    p_exp.add_argument('--robot', default='unitree_go2')
    p_exp.add_argument('--action-scale', type=float, default=0.30)
    p_exp.add_argument('--no-parity', action='store_true', help='Skip PyTorch vs Rust DLL parity check.')
    p_exp.set_defaults(func=_cmd_export_rust)

    # bench
    p_bench = sub.add_parser('bench', help='Run GPU/Rust microbenchmarks and print a Markdown table.')
    p_bench.add_argument(
        '--suite',
        default='quick',
        choices=('quick', 'all', 'featherstone', 'collision', 'render', 'fluid', 'rust'),
    )
    p_bench.add_argument('--json', action='store_true', help='Output JSON.')
    p_bench.set_defaults(func=_cmd_bench)

    # scenes
    p_scenes = sub.add_parser('scenes', help='List/inspect built-in 3D procedural scenes and export OpenUSD (.usda).')
    p_scenes.add_argument('--info', default='', help='Inspect a specific procedural scene by name.')
    p_scenes.add_argument('--export-usda', default='', help='Export the scene specified by --info to OpenUSD .usda.')
    p_scenes.add_argument('--json', action='store_true', help='Output JSON.')
    p_scenes.set_defaults(func=_cmd_scenes)

    # tasks
    p_tasks = sub.add_parser('tasks', help='List or inspect registered FlexGraph RL tasks.')
    p_tasks.add_argument('--info', default='', help='Inspect a specific registered task ID.')
    p_tasks.add_argument('--json', action='store_true', help='Output JSON.')
    p_tasks.set_defaults(func=_cmd_tasks)

    # audit
    p_audit = sub.add_parser(
        'audit',
        help='Run GPUSimBench-grade community audit (Sections A,B,C,D,E + SVG/PNG Figures + Booktabs LaTeX).',
    )
    p_audit.add_argument('--sections', default='A,B,C', help='Comma-separated sections (A,B,C,D,E).')
    p_audit.add_argument('--mode', default='quick', choices=('quick', 'full'))
    p_audit.add_argument('--out-dir', default='benchmarks/results')
    p_audit.add_argument('--copy-artifact-dir', default='', help='Optional dir to copy PNG figures into.')
    p_audit.add_argument('--merge', action='store_true', help='Merge selected sections into existing audit_results.json.')
    p_audit.add_argument('--no-plot', action='store_true', help='Skip SVG/PNG figure & LaTeX generation.')
    p_audit.add_argument('--json', action='store_true', help='Output raw JSON results.')
    p_audit.set_defaults(func=_cmd_audit)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
