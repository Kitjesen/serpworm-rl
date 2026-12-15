"""Comprehensive GPU verification & benchmark suite for ``flexgraph.warp``.

Tests:
  1. Typed GPU primitives, zero-copy ``GpuArray`` validation, strict error checks
  2. 1D/2D/3D arrays + 1D/2D/3D ``tid()`` unpacking + ``atomic_add`` (FP32/FP64/int32/vec3) + backward AD
  3. Vector / Matrix / Quaternion / SE(3) Transform math + scalar ops + central FD parity (FP32 & FP64)
  4. NaN-free gradients at singular points (zero norm, zero sqrt, zero matrix inverse)
  5. Control flow (``if/elif/else``), nested ``for range`` (incl. runtime ``n > 64`` stride checkpointing & ``n == 0``),
     and nested ``@fg_func`` helpers (single + tuple returns + array-reading helper)
  6. Real mini-physics (a): Batched 3D spring-damper + SDF ground & obstacle contact with multi-step
     ``Tape`` BPTT (both per-step trajectory buffers AND in-place/ping-pong buffers) — FP32 & FP64 FD parity
  7. Real mini-physics (b): Isaac-Lab-style reward + quaternion orientation error kernel plugged into
     ``torch.autograd.Function`` (``fg_autograd_op``) training a PyTorch ``nn.Linear`` controller via ``loss.backward()``
  8. ``torch.cuda.CUDAGraph`` capture & replay exact bitwise parity (``max_diff == 0``)
  9. Monotonic content-addressed kernel cache (zero pointer-reuse growth)
 10. Live RTX 5060 throughput comparison: fused ``@fg_kernel`` physics/SDF rollout vs PyTorch eager
"""
from __future__ import annotations

import math
import time

import pytest
import torch
import torch.nn as nn

import flexgraph.warp as wp
from flexgraph.math3d import (
    quat_conj as ref_quat_conj,
    quat_mul as ref_quat_mul,
    quat_rotate as ref_quat_rotate,
    quat_to_mat as ref_quat_to_mat,
)
from flexgraph.warp.runtime import _MODULE_CACHE

pytestmark = pytest.mark.skipif(
    not wp.is_warp_available(),
    reason='CUDA GPU + bundled NVRTC runtime required',
)


# ---------------------------------------------------------------------------
# Gradient Parity Utility (Central Finite Differences)
# ---------------------------------------------------------------------------
def _central_fd_check(
    eval_scalar_loss,
    x: torch.Tensor,
    grad_analytic: torch.Tensor,
    *,
    eps: float,
    min_cos: float = 0.9999,
    max_rel_err: float = 1e-3,
    label: str = '',
) -> tuple[float, float]:
    """Compare analytic gradient tensor against central finite differences on GPU."""
    assert torch.isfinite(grad_analytic).all(), f'{label}: non-finite analytic grad!'
    flat_x = x.detach().clone().reshape(-1)
    fd_flat = torch.zeros_like(flat_x)
    n = flat_x.numel()
    for idx in range(n):
        orig = flat_x[idx].item()
        flat_x[idx] = orig + eps
        lp = float(eval_scalar_loss(flat_x.reshape(x.shape).contiguous()))
        flat_x[idx] = orig - eps
        lm = float(eval_scalar_loss(flat_x.reshape(x.shape).contiguous()))
        flat_x[idx] = orig
        fd_flat[idx] = (lp - lm) / (2.0 * eps)

    ga = grad_analytic.detach().reshape(-1).to(torch.float64)
    gf = fd_flat.to(torch.float64)
    norm_a = float(torch.linalg.vector_norm(ga).item())
    norm_f = float(torch.linalg.vector_norm(gf).item())
    assert norm_f > 1e-12, f'{label}: degenerate zero FD gradient'
    cos = float(torch.dot(ga, gf).item() / (norm_a * norm_f + 1e-30))
    rel_err = float(torch.linalg.vector_norm(ga - gf).item() / (norm_f + 1e-12))
    print(f'  [FD {label}] cos={cos:.8f}, rel_err={rel_err:.3e} (||ga||={norm_a:.4e}, ||gf||={norm_f:.4e})')
    assert cos > min_cos, f'{label}: cos={cos:.8f} <= {min_cos}'
    assert rel_err < max_rel_err, f'{label}: rel_err={rel_err:.3e} >= {max_rel_err}'
    return cos, rel_err


# ---------------------------------------------------------------------------
# 1. Zero-Copy Wrappers & Strict Validation
# ---------------------------------------------------------------------------
def test_zero_copy_gpu_array_and_validation() -> None:
    t = torch.randn(16, 3, device='cuda', dtype=torch.float32)
    arr = wp.from_torch(t, dtype=wp.vec3, requires_grad=True)
    assert arr.data_ptr() == t.data_ptr(), 'GpuArray must be strictly zero-copy'
    assert arr.shape == (16,)
    assert arr.ndim == 1
    assert arr.grad is not None and arr.grad.shape == (16, 3)

    # Reject CPU tensors, non-contiguous tensors, mismatched shapes, mixed dtypes
    with pytest.raises(ValueError, match='CUDA'):
        wp.from_torch(torch.randn(8, 3), dtype=wp.vec3)
    with pytest.raises(ValueError, match='contiguous'):
        wp.from_torch(torch.randn(8, 3, device='cuda').t(), dtype=wp.vec3)
    with pytest.raises(ValueError, match='trailing shape'):
        wp.from_torch(torch.randn(8, 4, device='cuda'), dtype=wp.vec3)

    @wp.fg_kernel(diff=False)
    def copy_k(src: wp.array1d(wp.vec3), dst: wp.array1d(wp.vec3)):
        i = wp.tid()
        dst[i] = src[i]

    # Non-contiguous launch rejection
    nc = torch.randn(3, 16, device='cuda').t()
    out = torch.zeros(16, 3, device='cuda')
    with pytest.raises(ValueError, match='contiguous'):
        wp.launch(copy_k, dim=16, inputs=[nc], outputs=[out])

    # Mixed FP32/FP64 launch rejection
    t64 = torch.randn(16, 3, device='cuda', dtype=torch.float64)
    with pytest.raises(TypeError, match='mixed'):
        wp.launch(copy_k, dim=16, inputs=[t64], outputs=[out])


# ---------------------------------------------------------------------------
# 2. 1D/2D/3D Arrays, Multi-D tid(), Scalars (int32/uint32/bool_), block_dim, atomic_add
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('tdtype', [torch.float32, torch.float64])
def test_arrays_1d_2d_3d_and_atomic_add(tdtype: torch.dtype) -> None:
    torch.manual_seed(11)

    @wp.fg_kernel
    def grid_3d_scatter(
        vol: wp.array3d(wp.float32),
        plane: wp.array2d(wp.float32),
        scale: wp.float32,
        mask_flag: wp.bool_,
        out_bins: wp.array1d(wp.float32),
        out_bdim: wp.array1d(wp.int32),
    ):
        i, j, k = wp.tid()
        val = vol[i, j, k] * plane[i, j] * scale
        if mask_flag and (0 <= i < vol.shape0):
            b = (i + j + k) % out_bins.shape0
            wp.atomic_add(out_bins, b, val)
        if i == 0 and j == 0 and k == 0:
            out_bdim[0] = wp.block_dim()

    D, H, W, BINS = 4, 5, 6, 7
    vol = torch.randn(D, H, W, device='cuda', dtype=tdtype)
    plane = torch.randn(D, H, device='cuda', dtype=tdtype)
    out_bins = torch.zeros(BINS, device='cuda', dtype=tdtype)
    out_bdim = torch.zeros(1, device='cuda', dtype=torch.int32)

    with wp.Tape() as tape:
        wp.launch(
            grid_3d_scatter,
            dim=(D, H, W),
            inputs=[vol, plane, 1.75, True],
            outputs=[out_bins, out_bdim],
            block_size=128,
        )

    assert int(out_bdim.item()) == 128

    # PyTorch reference
    vol_ref = vol.detach().clone().requires_grad_(True)
    plane_ref = plane.detach().clone().requires_grad_(True)
    ii = torch.arange(D, device='cuda')[:, None, None]
    jj = torch.arange(H, device='cuda')[None, :, None]
    kk = torch.arange(W, device='cuda')[None, None, :]
    b_idx = ((ii + jj + kk) % BINS).reshape(-1)
    contrib = (vol_ref * plane_ref[:, :, None] * 1.75).reshape(-1)
    bins_ref = torch.zeros(BINS, device='cuda', dtype=tdtype).scatter_add(0, b_idx, contrib)

    tol = 1e-5 if tdtype == torch.float32 else 1e-12
    assert torch.allclose(out_bins, bins_ref, atol=tol, rtol=tol)

    w_out = torch.randn(BINS, device='cuda', dtype=tdtype)
    tape.backward(grads={out_bins: w_out})
    (bins_ref * w_out).sum().backward()

    g_vol = tape.get_grad(vol)
    g_plane = tape.get_grad(plane)
    assert g_vol is not None and g_plane is not None
    assert torch.allclose(g_vol, vol_ref.grad, atol=tol, rtol=tol)
    assert torch.allclose(g_plane, plane_ref.grad, atol=tol, rtol=tol)

    # Also test uint32 + vec3 atomic_add
    @wp.fg_kernel(diff=False)
    def uint_and_vec3_atomic(
        vals: wp.array1d(wp.vec3),
        u_in: wp.array1d(wp.uint32),
        out_vec: wp.array1d(wp.vec3),
        out_u: wp.array1d(wp.uint32),
    ):
        i = wp.tid()
        wp.atomic_add(out_vec, 0, vals[i])
        wp.atomic_add(out_u, 0, u_in[i])

    vals = torch.randn(64, 3, device='cuda', dtype=tdtype)
    u_in = torch.full((64,), 3, device='cuda', dtype=torch.uint32)
    out_vec = torch.zeros(1, 3, device='cuda', dtype=tdtype)
    out_u = torch.zeros(1, device='cuda', dtype=torch.uint32)
    wp.launch(uint_and_vec3_atomic, dim=64, inputs=[vals, u_in], outputs=[out_vec, out_u])
    assert int(out_u.item()) == 64 * 3
    assert torch.allclose(out_vec[0], vals.sum(dim=0), atol=1e-4 if tdtype == torch.float32 else 1e-12)


# ---------------------------------------------------------------------------
# 3. Full Math Library: vec2/3/4, mat33, quat, transform + FD Gradient Parity (FP32 & FP64)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('tdtype', [torch.float32, torch.float64])
def test_vector_mat33_quat_transform_and_fd_parity(tdtype: torch.dtype) -> None:
    torch.manual_seed(42)

    @wp.fg_kernel
    def all_math_ops(
        a: wp.array1d(wp.vec3),
        b: wp.array1d(wp.vec3),
        q_in: wp.array1d(wp.quat),
        M_in: wp.array1d(wp.mat33),
        tf_in: wp.array1d(wp.transform),
        s_in: wp.array1d(wp.float32),
        out_loss: wp.array1d(wp.float32),
    ):
        i = wp.tid()
        va = a[i]
        vb = b[i]
        q0 = q_in[i]
        M = M_in[i]
        tf = tf_in[i]
        s = s_in[i]

        # Vector ops + struct field read/write
        c = wp.cross(va, vb)
        u = wp.normalize(va + wp.vec3(0.1, -0.2, 0.3))
        d_val = wp.dot(c, u) + wp.length(vb)
        v_mod = va
        v_mod.y = v_mod.y * 1.3 + s * 0.2

        # Quaternion & SE(3) transform ops
        q_axis = wp.quat_from_axis_angle(vb + wp.vec3(0.0, 0.0, 1.5), s)
        q_prod = wp.quat_mul(q0, wp.quat_conj(q_axis))
        v_rot = wp.quat_rotate(q_prod, v_mod)
        p_tf = tf.p + wp.quat_rotate(tf.q, u)
        tf2 = wp.transform(p_tf, q_prod)
        pt_out = wp.transform_point(tf2, vb)

        # Mat33 ops: mul, transpose, det, inv, mat-vec
        Mt = wp.mat33_transpose(M)
        MMt = wp.mat33_mul(M, Mt)
        Mi = wp.mat33_inv(M)
        det_m = wp.mat33_det(M)
        mv = (MMt @ v_rot) + (Mi * pt_out)

        # Scalar transcendentals + clamp/min/max/abs/pow/select/where
        sc = (
            wp.sin(s)
            + wp.cos(s * 0.7)
            + wp.tan(wp.clamp(s * 0.3, -0.8, 0.8))
            + wp.exp(wp.clamp(s * 0.2, -2.0, 2.0))
            + wp.log(wp.abs(s) + 1.5)
            + wp.tanh(s)
            + wp.sqrt(s * s + 0.5)
            + wp.pow(wp.abs(s) + 0.8, 2.3)
        )
        sel = wp.where(s > 0.0, wp.max(d_val, sc), wp.min(d_val, sc))
        sel2 = wp.select(va.x > vb.x, mv.x + mv.y, mv.z - det_m * 0.1)

        out_loss[i] = sel + sel2 + wp.dot(v_rot, pt_out) * 0.1 + det_m * 0.25 + tf2.p.z * 0.3

    N = 6
    a = torch.randn(N, 3, device='cuda', dtype=tdtype) * 0.6 + 0.25
    b = torch.randn(N, 3, device='cuda', dtype=tdtype) * 0.6 + 0.2
    q_raw = torch.randn(N, 4, device='cuda', dtype=tdtype)
    q_in = (q_raw / torch.linalg.vector_norm(q_raw, dim=-1, keepdim=True)).contiguous()
    # Well-conditioned 3x3 matrices (I * 2.5 + small noise)
    eye = torch.eye(3, device='cuda', dtype=tdtype).unsqueeze(0).expand(N, 3, 3)
    M_in = (2.5 * eye + 0.2 * torch.randn(N, 3, 3, device='cuda', dtype=tdtype)).contiguous()
    tf_p = torch.randn(N, 3, device='cuda', dtype=tdtype) * 0.5
    tf_q = torch.randn(N, 4, device='cuda', dtype=tdtype)
    tf_q = tf_q / torch.linalg.vector_norm(tf_q, dim=-1, keepdim=True)
    tf_in = torch.cat([tf_p, tf_q], dim=-1).contiguous()
    # Keep s away from non-smooth kink points (0.0) for clean FD verification
    s_in = torch.tensor([-0.65, -0.32, 0.28, 0.54, -0.81, 0.73], device='cuda', dtype=tdtype)

    out_loss = torch.zeros(N, device='cuda', dtype=tdtype)
    with wp.Tape() as tape:
        wp.launch(all_math_ops, dim=N, inputs=[a, b, q_in, M_in, tf_in, s_in], outputs=[out_loss])
    tape.backward(loss=out_loss)

    eps = 4e-3 if tdtype == torch.float32 else 1e-6
    rel_tol = 1e-3 if tdtype == torch.float32 else 1e-6

    def _run(a_=a, b_=b, q_=q_in, M_=M_in, tf_=tf_in, s_=s_in) -> float:
        o = torch.zeros(N, device='cuda', dtype=tdtype)
        wp.launch(all_math_ops, dim=N, inputs=[a_, b_, q_, M_, tf_, s_], outputs=[o], record_tape=False)
        return float(o.sum().item())

    tag = 'fp32' if tdtype == torch.float32 else 'fp64'
    _central_fd_check(lambda x: _run(a_=x), a, tape.get_grad(a), eps=eps, max_rel_err=rel_tol, label=f'math.a.{tag}')
    _central_fd_check(lambda x: _run(b_=x), b, tape.get_grad(b), eps=eps, max_rel_err=rel_tol, label=f'math.b.{tag}')
    _central_fd_check(lambda x: _run(q_=x), q_in, tape.get_grad(q_in), eps=eps, max_rel_err=rel_tol, label=f'math.q.{tag}')
    _central_fd_check(lambda x: _run(M_=x), M_in, tape.get_grad(M_in), eps=eps, max_rel_err=rel_tol, label=f'math.M.{tag}')
    _central_fd_check(lambda x: _run(tf_=x), tf_in, tape.get_grad(tf_in), eps=eps, max_rel_err=rel_tol, label=f'math.tf.{tag}')
    _central_fd_check(lambda x: _run(s_=x), s_in, tape.get_grad(s_in), eps=eps, max_rel_err=rel_tol, label=f'math.s.{tag}')

    # Exact forward check of quaternion convention vs flexgraph.math3d
    @wp.fg_kernel(diff=False)
    def quat_check(
        qa: wp.array1d(wp.quat),
        qb: wp.array1d(wp.quat),
        v: wp.array1d(wp.vec3),
        q_out: wp.array1d(wp.quat),
        v_out: wp.array1d(wp.vec3),
        R_out: wp.array1d(wp.mat33),
    ):
        i = wp.tid()
        qp = wp.quat_mul(qa[i], wp.quat_conj(qb[i]))
        q_out[i] = qp
        v_out[i] = wp.quat_rotate(qp, v[i])
        R_out[i] = wp.quat_to_mat33(qp)

    q_o = torch.zeros_like(q_in)
    v_o = torch.zeros_like(a)
    R_o = torch.zeros_like(M_in)
    wp.launch(quat_check, dim=N, inputs=[q_in, tf_q.contiguous(), a], outputs=[q_o, v_o, R_o])
    qp_ref = ref_quat_mul(q_in, ref_quat_conj(tf_q))
    v_ref = ref_quat_rotate(qp_ref, a)
    R_ref = ref_quat_to_mat(qp_ref)
    tol = 1e-5 if tdtype == torch.float32 else 1e-12
    assert torch.allclose(q_o, qp_ref, atol=tol)
    assert torch.allclose(v_o, v_ref, atol=tol)
    assert torch.allclose(R_o, R_ref, atol=tol)


# ---------------------------------------------------------------------------
# 4. NaN-Free Singular Point Gradients
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('tdtype', [torch.float32, torch.float64])
def test_nan_free_singular_gradients(tdtype: torch.dtype) -> None:
    @wp.fg_kernel
    def singular_ops(
        v: wp.array1d(wp.vec3),
        s: wp.array1d(wp.float32),
        M: wp.array1d(wp.mat33),
        out: wp.array1d(wp.float32),
    ):
        i = wp.tid()
        u = wp.normalize(v[i])
        l = wp.length(v[i])
        sq = wp.sqrt(s[i])
        pw = wp.pow(s[i], 2.0) + wp.pow(s[i] - 2.0, 2.0)
        ab = wp.abs(s[i])
        Mi = wp.mat33_inv(M[i])
        out[i] = wp.dot(u, v[i]) + l + sq + pw + ab + Mi[0, 0]

    v = torch.zeros(4, 3, device='cuda', dtype=tdtype)
    s = torch.zeros(4, device='cuda', dtype=tdtype)
    M = torch.zeros(4, 3, 3, device='cuda', dtype=tdtype)
    out = torch.zeros(4, device='cuda', dtype=tdtype)

    with wp.Tape() as tape:
        wp.launch(singular_ops, dim=4, inputs=[v, s, M], outputs=[out])
    tape.backward(loss=out)

    assert torch.isfinite(out).all()
    for name, ten in (('v', v), ('s', s), ('M', M)):
        g = tape.get_grad(ten)
        assert g is not None and torch.isfinite(g).all(), f'Non-finite singular grad for {name}: {g}'


# ---------------------------------------------------------------------------
# 5. Control Flow (if/elif/else), Nested Loops (incl. n > 64 Stride Checkpointing & n == 0),
#    and @fg_func Helpers (Tuple Return + Array-Reading Helper)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('tdtype', [torch.float32, torch.float64])
def test_control_flow_loops_strided_checkpoint_and_fg_func(tdtype: torch.dtype) -> None:
    torch.manual_seed(7)

    @wp.fg_func
    def eval_pair(x: wp.float32, w: wp.float32) -> tuple[wp.float32, wp.float32]:
        if x < -0.5:
            return x * w - 0.1, w * w
        elif x < 0.5:
            return wp.sin(x) * w, wp.cos(x)
        else:
            return 0.4 * wp.tanh(x) + w, 0.25 * x * x + 0.1

    @wp.fg_func
    def weighted_lookup(arr: wp.array1d(wp.float32), idx: wp.int32, alpha: wp.float32) -> wp.float32:
        return arr[idx] * alpha

    @wp.fg_kernel
    def nonlinear_loop_kernel(
        x0: wp.array1d(wp.float32),
        weights: wp.array1d(wp.float32),
        n_iters: wp.int32,
        out_y: wp.array1d(wp.float32),
    ):
        i = wp.tid()
        x = x0[i]
        acc = 0.0
        # Exercise strided checkpointing when n_iters > 64, AND empty loop when n_iters == 0!
        for k in range(n_iters):
            w_idx = k % weights.shape0
            w = weighted_lookup(weights, w_idx, 0.02)
            a, b = eval_pair(x, w)
            x = x + 0.03 * a
            acc = acc + 0.01 * b
        out_y[i] = x + acc

    N, W_LEN = 8, 5
    x0 = torch.tensor([-0.9, -0.7, -0.2, 0.1, 0.35, 0.75, 1.1, 1.4], device='cuda', dtype=tdtype)
    weights = torch.randn(W_LEN, device='cuda', dtype=tdtype) * 0.5 + 0.3

    # Test 1: n_iters == 0 (empty loop edge case: output == x0, d/dx0 == 1, d/dw == 0)
    out0 = torch.zeros(N, device='cuda', dtype=tdtype)
    with wp.Tape() as tape0:
        wp.launch(nonlinear_loop_kernel, dim=N, inputs=[x0, weights, 0], outputs=[out0])
    tape0.backward(loss=out0)
    assert torch.allclose(out0, x0)
    assert torch.allclose(tape0.get_grad(x0), torch.ones_like(x0))
    assert torch.allclose(tape0.get_grad(weights), torch.zeros_like(weights))

    # Test 2: n_iters == 80 (> 64 -> exercises strided checkpointing + replay!)
    n_iters = 80
    out80 = torch.zeros(N, device='cuda', dtype=tdtype)
    with wp.Tape() as tape80:
        wp.launch(nonlinear_loop_kernel, dim=N, inputs=[x0, weights, n_iters], outputs=[out80])
    tape80.backward(loss=out80)

    eps = 1.5e-3 if tdtype == torch.float32 else 1e-6
    eps_w = 2e-2 if tdtype == torch.float32 else 1e-6
    rel_tol = 1e-3 if tdtype == torch.float32 else 1e-6

    def _run_loop(x_=x0, w_=weights) -> float:
        o = torch.zeros(N, device='cuda', dtype=tdtype)
        wp.launch(nonlinear_loop_kernel, dim=N, inputs=[x_, w_, n_iters], outputs=[o], record_tape=False)
        return float(o.sum().item())

    tag = 'fp32' if tdtype == torch.float32 else 'fp64'
    _central_fd_check(lambda x: _run_loop(x_=x), x0, tape80.get_grad(x0), eps=eps, max_rel_err=rel_tol, label=f'loop80.x0.{tag}')
    _central_fd_check(lambda w: _run_loop(w_=w), weights, tape80.get_grad(weights), eps=eps_w, max_rel_err=rel_tol, label=f'loop80.w.{tag}')


# ---------------------------------------------------------------------------
# 6. Real Mini-Physics (a): Batched 3D Spring-Damper + SDF Ground Contact Multi-Step BPTT
# ---------------------------------------------------------------------------
@wp.fg_func
def sdf_scene(p: wp.vec3, sphere_c: wp.vec3, sphere_r: wp.float32) -> tuple[wp.float32, wp.vec3]:
    """Smooth-normal SDF combining flat ground z=0 and a rigid sphere obstacle."""
    d_ground = p.z
    rel = p - sphere_c
    dist_s = wp.length(rel)
    d_sphere = dist_s - sphere_r
    if d_ground <= d_sphere:
        return d_ground, wp.vec3(0.0, 0.0, 1.0)
    else:
        return d_sphere, wp.normalize(rel)


@wp.fg_kernel
def spring_sdf_step(
    pos: wp.array1d(wp.vec3),
    vel: wp.array1d(wp.vec3),
    anchor: wp.array1d(wp.vec3),
    k_spring: wp.array1d(wp.float32),
    c_damp: wp.float32,
    k_contact: wp.float32,
    c_contact: wp.float32,
    mu_fric: wp.float32,
    dt: wp.float32,
    pos_next: wp.array1d(wp.vec3),
    vel_next: wp.array1d(wp.vec3),
):
    i = wp.tid()
    p = pos[i]
    v = vel[i]
    anc = anchor[i]
    ks = k_spring[i]

    # Spring-damper + gravity
    f = -ks * (p - anc) - c_damp * v + wp.vec3(0.0, 0.0, -9.81)

    # SDF ground + sphere contact with Kelvin-Voigt normal & smooth Coulomb-tanh tangential friction
    d, n = sdf_scene(p, wp.vec3(0.5, 0.0, 0.15), 0.25)
    if d < 0.0:
        pen = -d
        vn = wp.dot(v, n)
        fn = wp.max(0.0, k_contact * pen - c_contact * vn)
        f = f + fn * n
        vt = v - vn * n
        vt_speed = wp.sqrt(wp.dot(vt, vt) + 1e-4)
        fric_mag = mu_fric * fn * wp.tanh(vt_speed * 5.0)
        f = f - (fric_mag / vt_speed) * vt

    v_new = v + dt * f
    p_new = p + dt * v_new
    vel_next[i] = v_new
    pos_next[i] = p_new


@pytest.mark.parametrize('tdtype', [torch.float32, torch.float64])
def test_mini_physics_a_spring_sdf_bptt(tdtype: torch.dtype) -> None:
    torch.manual_seed(123)
    N, T = 8, 12
    dt = 0.015

    # Position particles near ground/sphere so both active contact and free flight occur
    pos0 = torch.randn(N, 3, device='cuda', dtype=tdtype) * 0.25
    pos0[:, 2] = torch.linspace(-0.08, 0.18, N, device='cuda', dtype=tdtype)
    vel0 = torch.randn(N, 3, device='cuda', dtype=tdtype) * 0.4
    anchor = torch.randn(N, 3, device='cuda', dtype=tdtype) * 0.2
    anchor[:, 2] = 0.05
    k_spring = torch.linspace(15.0, 35.0, N, device='cuda', dtype=tdtype)
    target = torch.randn(N, 3, device='cuda', dtype=tdtype) * 0.3

    def _rollout_tape(p0: torch.Tensor, v0: torch.Tensor, ks: torch.Tensor):
        pos_hist = torch.zeros(T + 1, N, 3, device='cuda', dtype=tdtype)
        vel_hist = torch.zeros(T + 1, N, 3, device='cuda', dtype=tdtype)
        pos_hist[0] = p0
        vel_hist[0] = v0
        with wp.Tape() as tape:
            for t in range(T):
                wp.launch(
                    spring_sdf_step,
                    dim=N,
                    inputs=[pos_hist[t], vel_hist[t], anchor, ks, 1.2, 400.0, 12.0, 0.4, dt],
                    outputs=[pos_hist[t + 1], vel_hist[t + 1]],
                )
        final_p = pos_hist[T]
        diff = final_p - target
        loss_val = 0.5 * (diff * diff).sum()
        tape.backward(grads={pos_hist[T]: diff.detach()})
        return float(loss_val.item()), tape.get_grad(pos_hist[0]), tape.get_grad(vel_hist[0]), tape.get_grad(ks)

    def _rollout_loss(p0: torch.Tensor, v0: torch.Tensor, ks: torch.Tensor) -> float:
        p = p0.clone()
        v = v0.clone()
        p_n = torch.empty_like(p)
        v_n = torch.empty_like(v)
        for _ in range(T):
            wp.launch(
                spring_sdf_step,
                dim=N,
                inputs=[p, v, anchor, ks, 1.2, 400.0, 12.0, 0.4, dt],
                outputs=[p_n, v_n],
                record_tape=False,
            )
            p, p_n = p_n, p
            v, v_n = v_n, v
        diff = p - target
        return float((0.5 * (diff * diff).sum()).item())

    _, g_p0, g_v0, g_ks = _rollout_tape(pos0, vel0, k_spring)
    eps = 1e-3 if tdtype == torch.float32 else 1e-6
    eps_k = 5e-2 if tdtype == torch.float32 else 1e-5
    rel_tol = 1e-3 if tdtype == torch.float32 else 1e-6
    tag = 'fp32' if tdtype == torch.float32 else 'fp64'

    _central_fd_check(lambda x: _rollout_loss(x, vel0, k_spring), pos0, g_p0, eps=eps, max_rel_err=rel_tol, label=f'physA.pos0.{tag}')
    _central_fd_check(lambda x: _rollout_loss(pos0, x, k_spring), vel0, g_v0, eps=eps, max_rel_err=rel_tol, label=f'physA.vel0.{tag}')
    _central_fd_check(lambda x: _rollout_loss(pos0, vel0, x), k_spring, g_ks, eps=eps_k, max_rel_err=rel_tol, label=f'physA.k.{tag}')

    # Also verify ping-pong 2-buffer Tape rollout matches per-step Tape gradients identically!
    p_a = pos0.clone()
    v_a = vel0.clone()
    p_b = torch.zeros_like(p_a)
    v_b = torch.zeros_like(v_a)
    with wp.Tape() as tape_pp:
        for t in range(T):
            if t % 2 == 0:
                wp.launch(
                    spring_sdf_step,
                    dim=N,
                    inputs=[p_a, v_a, anchor, k_spring, 1.2, 400.0, 12.0, 0.4, dt],
                    outputs=[p_b, v_b],
                )
            else:
                wp.launch(
                    spring_sdf_step,
                    dim=N,
                    inputs=[p_b, v_b, anchor, k_spring, 1.2, 400.0, 12.0, 0.4, dt],
                    outputs=[p_a, v_a],
                )
    p_final_pp = p_a if (T % 2 == 0) else p_b
    tape_pp.backward(grads={p_final_pp: (p_final_pp - target).detach()})
    tol_pp = 1e-5 if tdtype == torch.float32 else 1e-12
    assert torch.allclose(tape_pp.get_grad(p_a), g_p0, atol=tol_pp, rtol=tol_pp)
    assert torch.allclose(tape_pp.get_grad(v_a), g_v0, atol=tol_pp, rtol=tol_pp)
    assert torch.allclose(tape_pp.get_grad(k_spring), g_ks, atol=tol_pp, rtol=tol_pp)


# ---------------------------------------------------------------------------
# 7. Real Mini-Physics (b): Isaac-Lab-Style Reward + Quaternion Error in torch.autograd.Function
#    Training a PyTorch nn.Linear Controller via loss.backward() + Adam
# ---------------------------------------------------------------------------
@wp.fg_kernel
def isaac_reward_and_step_kernel(
    pos: wp.array1d(wp.vec3),
    vel: wp.array1d(wp.vec3),
    q_cur: wp.array1d(wp.quat),
    pos_tgt: wp.array1d(wp.vec3),
    q_tgt: wp.array1d(wp.quat),
    act_force: wp.array1d(wp.vec3),
    act_omega: wp.array1d(wp.vec3),
    dt: wp.float32,
    out_pos: wp.array1d(wp.vec3),
    out_q: wp.array1d(wp.quat),
    out_reward: wp.array1d(wp.float32),
):
    i = wp.tid()
    p = pos[i]
    v = vel[i]
    q = q_cur[i]
    pt = pos_tgt[i]
    qt = q_tgt[i]
    f = act_force[i]
    w = act_omega[i]

    # Rigid body 1-step translational + SO(3) rotational update
    v_new = v + dt * (f + wp.vec3(0.0, 0.0, -9.81))
    p_new = p + dt * v_new

    w_len_sq = wp.dot(w, w)
    if w_len_sq > 1e-8:
        w_norm = wp.sqrt(w_len_sq)
        dq = wp.quat_from_axis_angle(w, dt * w_norm)
    else:
        dq = wp.quat(0.5 * dt * w.x, 0.5 * dt * w.y, 0.5 * dt * w.z, 1.0)
    q_new = wp.normalize(wp.quat_mul(dq, q))

    # Geodesic orientation error via q_err = conj(q_tgt) * q_new:
    # sin^2(theta/2) = ||q_err.xyz||^2 = 1 - (q_tgt . q_new)^2
    q_err = wp.quat_mul(wp.quat_conj(qt), q_new)
    ori_err_sq = q_err.x * q_err.x + q_err.y * q_err.y + q_err.z * q_err.z
    pos_err_sq = wp.length_sq(p_new - pt)
    act_pen = 5e-4 * (wp.length_sq(f) + wp.length_sq(w))

    # Isaac-Lab-style exponential tracking + action regularization reward
    reward = 2.0 * wp.exp(-2.0 * pos_err_sq) + 2.0 * wp.exp(-4.0 * ori_err_sq) - act_pen

    out_pos[i] = p_new
    out_q[i] = q_new
    out_reward[i] = reward


@pytest.mark.parametrize('tdtype', [torch.float32, torch.float64])
def test_mini_physics_b_autograd_fd_parity(tdtype: torch.dtype) -> None:
    torch.manual_seed(99)
    B = 8
    dt = 0.2
    pos = torch.randn(B, 3, device='cuda', dtype=tdtype) * 0.4
    vel = torch.randn(B, 3, device='cuda', dtype=tdtype) * 0.2
    q_cur = torch.randn(B, 4, device='cuda', dtype=tdtype)
    q_cur = (q_cur / torch.linalg.vector_norm(q_cur, dim=-1, keepdim=True)).contiguous().requires_grad_(True)
    pos_tgt = torch.randn(B, 3, device='cuda', dtype=tdtype) * 0.4
    q_tgt = torch.randn(B, 4, device='cuda', dtype=tdtype)
    q_tgt = (q_tgt / torch.linalg.vector_norm(q_tgt, dim=-1, keepdim=True)).contiguous()
    act_f = (torch.randn(B, 3, device='cuda', dtype=tdtype) * 1.5).requires_grad_(True)
    act_w = (torch.randn(B, 3, device='cuda', dtype=tdtype) * 1.2).requires_grad_(True)

    _, _, reward = wp.fg_autograd_op(
        isaac_reward_and_step_kernel,
        dim=B,
        inputs=[pos, vel, q_cur, pos_tgt, q_tgt, act_f, act_w, dt],
    )
    loss = -reward.sum()
    loss.backward()

    eps_act = 1e-2 if tdtype == torch.float32 else 1e-6
    eps_q = 2e-3 if tdtype == torch.float32 else 1e-6
    rel_tol = 1e-3 if tdtype == torch.float32 else 1e-6
    tag = 'fp32' if tdtype == torch.float32 else 'fp64'

    def _eval(f_=act_f, w_=act_w, q_=q_cur) -> float:
        with torch.no_grad():
            _, _, r = wp.fg_autograd_op(
                isaac_reward_and_step_kernel,
                dim=B,
                inputs=[pos, vel, q_.detach(), pos_tgt, q_tgt, f_.detach(), w_.detach(), dt],
            )
            return float((-r.to(torch.float64).sum()).item())

    _central_fd_check(lambda x: _eval(f_=x), act_f, act_f.grad, eps=eps_act, max_rel_err=rel_tol, label=f'isaac.act_f.{tag}')
    _central_fd_check(lambda x: _eval(w_=x), act_w, act_w.grad, eps=eps_act, max_rel_err=rel_tol, label=f'isaac.act_w.{tag}')
    _central_fd_check(lambda x: _eval(q_=x), q_cur, q_cur.grad, eps=eps_q, max_rel_err=rel_tol, label=f'isaac.q_cur.{tag}')


def test_mini_physics_b_train_nn_linear_controller() -> None:
    """Plug @fg_kernel via fg_autograd_op into nn.Linear + loss.backward() + Adam and verify training."""
    torch.manual_seed(2026)
    B = 256
    dt = 0.25

    pos = torch.randn(B, 3, device='cuda', dtype=torch.float32) * 0.4
    vel = torch.randn(B, 3, device='cuda', dtype=torch.float32) * 0.2
    q_cur = torch.randn(B, 4, device='cuda', dtype=torch.float32)
    q_cur = (q_cur / torch.linalg.vector_norm(q_cur, dim=-1, keepdim=True)).contiguous()
    pos_tgt = pos + torch.randn(B, 3, device='cuda', dtype=torch.float32) * 0.45
    # Target orientation within ~45 deg of current (q_tgt = dq_t * q_cur => world-frame rot axis ~ dq_t.xyz)
    dq_t = torch.cat([0.35 * torch.randn(B, 3, device='cuda'), torch.ones(B, 1, device='cuda')], dim=-1)
    dq_t = dq_t / torch.linalg.vector_norm(dq_t, dim=-1, keepdim=True)
    q_tgt = ref_quat_mul(dq_t, q_cur).contiguous()

    # Observation: [pos_tgt - pos (3), vel (3), world_rot_err = (q_tgt * conj(q_cur)).xyz (3)]
    q_err_world = ref_quat_mul(q_tgt, ref_quat_conj(q_cur))
    q_err_world = torch.where(q_err_world[:, 3:4] < 0.0, -q_err_world, q_err_world)
    obs = torch.cat([pos_tgt - pos, vel, q_err_world[:, :3]], dim=-1).contiguous()

    controller = nn.Linear(9, 6, device='cuda', dtype=torch.float32)
    nn.init.normal_(controller.weight, std=0.05)
    nn.init.zeros_(controller.bias)
    opt = torch.optim.Adam(controller.parameters(), lr=0.25)

    losses: list[float] = []
    for _ in range(200):
        opt.zero_grad()
        act = controller(obs)
        act_f = act[:, :3].contiguous()
        act_w = act[:, 3:].contiguous()
        _, _, reward = wp.fg_autograd_op(
            isaac_reward_and_step_kernel,
            dim=B,
            inputs=[pos, vel, q_cur, pos_tgt, q_tgt, act_f, act_w, dt],
        )
        # Max possible reward is 4.0 -> minimize (4.0 - reward)
        loss = (4.0 - reward).mean()
        loss.backward()
        assert controller.weight.grad is not None and torch.isfinite(controller.weight.grad).all()
        opt.step()
        losses.append(float(loss.item()))

    print(f'  [nn.Linear controller] loss: init={losses[0]:.4f} -> final={losses[-1]:.4f}')
    assert losses[-1] < losses[0] * 0.15, f'Controller failed to train: {losses[0]:.4f} -> {losses[-1]:.4f}'


# ---------------------------------------------------------------------------
# 8. CUDA Graph Capture & Replay Bitwise Parity (max_diff == 0)
# ---------------------------------------------------------------------------
def test_cuda_graph_capture_and_replay_exact() -> None:
    torch.manual_seed(77)
    N = 2048
    dt = 0.01

    pos_init = torch.randn(N, 3, device='cuda', dtype=torch.float32) * 0.3
    vel_init = torch.randn(N, 3, device='cuda', dtype=torch.float32) * 0.5
    anchor = torch.randn(N, 3, device='cuda', dtype=torch.float32) * 0.2
    k_spring = torch.full((N,), 25.0, device='cuda', dtype=torch.float32)

    # Eager reference (4 steps)
    p_e, v_e = pos_init.clone(), vel_init.clone()
    p_tmp, v_tmp = torch.empty_like(p_e), torch.empty_like(v_e)
    for _ in range(4):
        wp.launch(
            spring_sdf_step,
            dim=N,
            inputs=[p_e, v_e, anchor, k_spring, 1.0, 300.0, 10.0, 0.3, dt],
            outputs=[p_tmp, v_tmp],
        )
        p_e.copy_(p_tmp)
        v_e.copy_(v_tmp)
    torch.cuda.synchronize()

    # Captured CUDA Graph using capture_cuda_graph() helper
    p_g, v_g = pos_init.clone(), vel_init.clone()
    p_g2, v_g2 = torch.empty_like(p_g), torch.empty_like(v_g)

    def _body() -> None:
        for _ in range(2):
            wp.launch(
                spring_sdf_step,
                dim=N,
                inputs=[p_g, v_g, anchor, k_spring, 1.0, 300.0, 10.0, 0.3, dt],
                outputs=[p_g2, v_g2],
            )
            wp.launch(
                spring_sdf_step,
                dim=N,
                inputs=[p_g2, v_g2, anchor, k_spring, 1.0, 300.0, 10.0, 0.3, dt],
                outputs=[p_g, v_g],
            )

    cg = wp.capture_cuda_graph(_body, warmup=2)
    p_g.copy_(pos_init)
    v_g.copy_(vel_init)
    cg.replay()
    torch.cuda.synchronize()

    max_diff_p = float((p_g - p_e).abs().max().item())
    max_diff_v = float((v_g - v_e).abs().max().item())
    print(f'  [CUDAGraph] max_diff_p={max_diff_p}, max_diff_v={max_diff_v}')
    assert max_diff_p == 0.0
    assert max_diff_v == 0.0

    # Also test native torch.cuda.CUDAGraph directly
    g_native = torch.cuda.CUDAGraph()
    p_n, v_n = pos_init.clone(), vel_init.clone()
    p_n2, v_n2 = torch.empty_like(p_n), torch.empty_like(v_n)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        wp.launch(spring_sdf_step, dim=N, inputs=[p_n, v_n, anchor, k_spring, 1.0, 300.0, 10.0, 0.3, dt], outputs=[p_n2, v_n2])
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    with torch.cuda.graph(g_native):
        for _ in range(2):
            wp.launch(spring_sdf_step, dim=N, inputs=[p_n, v_n, anchor, k_spring, 1.0, 300.0, 10.0, 0.3, dt], outputs=[p_n2, v_n2])
            wp.launch(spring_sdf_step, dim=N, inputs=[p_n2, v_n2, anchor, k_spring, 1.0, 300.0, 10.0, 0.3, dt], outputs=[p_n, v_n])
    p_n.copy_(pos_init)
    v_n.copy_(vel_init)
    g_native.replay()
    torch.cuda.synchronize()
    assert float((p_n - p_e).abs().max().item()) == 0.0
    assert float((v_n - v_e).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 9. Monotonic Content-Addressed Cache (Zero Pointer-Reuse Growth)
# ---------------------------------------------------------------------------
def test_monotonic_cache_no_pointer_key_leak() -> None:
    @wp.fg_kernel(diff=False)
    def axpy_k(x: wp.array1d(wp.float32), a: wp.float32, y: wp.array1d(wp.float32)):
        i = wp.tid()
        y[i] = a * x[i] + 1.0

    # Prime FP32 & FP64 entries
    x32 = torch.randn(32, device='cuda', dtype=torch.float32)
    y32 = torch.zeros_like(x32)
    wp.launch(axpy_k, dim=32, inputs=[x32, 2.0], outputs=[y32])
    x64 = torch.randn(32, device='cuda', dtype=torch.float64)
    y64 = torch.zeros_like(x64)
    wp.launch(axpy_k, dim=32, inputs=[x64, 2.0], outputs=[y64])

    n_cached = len(_MODULE_CACHE)
    for _ in range(10):
        xt = torch.randn(64, device='cuda', dtype=torch.float32)
        yt = torch.zeros_like(xt)
        wp.launch(axpy_k, dim=64, inputs=[xt, 3.0], outputs=[yt])
        assert torch.allclose(yt, 3.0 * xt + 1.0, atol=1e-6, rtol=1e-5)
    assert len(_MODULE_CACHE) == n_cached, 'Kernel cache must not grow across distinct tensor allocations'


# ---------------------------------------------------------------------------
# 9b. In-Place Read-Write Multi-Step Tape BPTT, Nested Loops, vec2/vec4 & Scalar Param Grad
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('tdtype', [torch.float32, torch.float64])
def test_inplace_tape_bptt_nested_loops_vec2_vec4_and_scalar_param_grad(tdtype: torch.dtype) -> None:
    torch.manual_seed(314)

    # In-place read-write symplectic oscillator kernel on Tape
    @wp.fg_kernel
    def inplace_oscillator(
        x: wp.array1d(wp.vec2),
        v: wp.array1d(wp.vec2),
        k: wp.float32,
        dt: wp.float32,
    ):
        i = wp.tid()
        xi = x[i]
        vi = v[i]
        f = -k * xi - 0.3 * wp.vec2(xi.x * xi.x * xi.x, xi.y * xi.y * xi.y)
        v_new = vi + dt * f
        x_new = xi + dt * v_new
        v[i] = v_new
        x[i] = x_new

    N, STEPS = 6, 8
    x0 = torch.randn(N, 2, device='cuda', dtype=tdtype) * 0.5
    v0 = torch.randn(N, 2, device='cuda', dtype=tdtype) * 0.3
    tgt = torch.randn(N, 2, device='cuda', dtype=tdtype) * 0.4

    x_buf = x0.clone()
    v_buf = v0.clone()
    with wp.Tape() as tape:
        for _ in range(STEPS):
            wp.launch(inplace_oscillator, dim=N, inputs=[x_buf, v_buf, 12.0, 0.03])
    diff = x_buf - tgt
    tape.backward(grads={x_buf: diff.detach()})

    def _run_ip(xi_: torch.Tensor, vi_: torch.Tensor) -> float:
        xb = xi_.clone()
        vb = vi_.clone()
        for _ in range(STEPS):
            wp.launch(inplace_oscillator, dim=N, inputs=[xb, vb, 12.0, 0.03], record_tape=False)
        d = xb - tgt
        return float((0.5 * (d * d).sum()).item())

    eps = 2e-3 if tdtype == torch.float32 else 1e-6
    rel_tol = 1e-3 if tdtype == torch.float32 else 1e-6
    tag = 'fp32' if tdtype == torch.float32 else 'fp64'
    _central_fd_check(lambda z: _run_ip(z, v0), x0, tape.get_grad(x_buf), eps=eps, max_rel_err=rel_tol, label=f'inplace.x0.{tag}')
    _central_fd_check(lambda z: _run_ip(x0, z), v0, tape.get_grad(v_buf), eps=eps, max_rel_err=rel_tol, label=f'inplace.v0.{tag}')

    # Nested for loops + vec4 + differentiable scalar nn.Parameter via fg_autograd_op
    @wp.fg_kernel
    def nested_loop_vec4(
        u: wp.array1d(wp.vec4),
        alpha: wp.float32,
        out_s: wp.array1d(wp.float32),
    ):
        i = wp.tid()
        v4 = u[i]
        acc = 0.0
        for a in range(3):
            row = 0.0
            for b in range(4):
                row = row + wp.sin(v4[b] * alpha + wp.float32(a + 1) * 0.2)
            acc = acc + row * row * 0.1
        out_s[i] = acc + wp.dot(v4, v4) * alpha

    u = (torch.randn(6, 4, device='cuda', dtype=tdtype) * 0.5).requires_grad_(True)
    alpha = torch.tensor(0.7, device='cuda', dtype=tdtype, requires_grad=True)
    out_s = wp.fg_autograd_op(nested_loop_vec4, dim=6, inputs=[u, alpha])
    out_s.sum().backward()

    def _run_nl(u_=u, a_=alpha) -> float:
        with torch.no_grad():
            o = wp.fg_autograd_op(nested_loop_vec4, dim=6, inputs=[u_.detach(), a_.detach()])
            return float(o.sum().item())

    _central_fd_check(lambda z: _run_nl(u_=z), u, u.grad, eps=eps, max_rel_err=rel_tol, label=f'nested.u.{tag}')
    _central_fd_check(lambda z: _run_nl(a_=z), alpha.reshape(1), alpha.grad.reshape(1), eps=eps, max_rel_err=rel_tol, label=f'nested.alpha.{tag}')


# ---------------------------------------------------------------------------
# 9c. QA Regression Tests (#1-#6)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('tdtype', [torch.float32, torch.float64])
def test_qa_regressions_early_return_and_asin_acos(tdtype: torch.dtype) -> None:
    tol = 1e-5 if tdtype == torch.float32 else 1e-12

    # #1a: @fg_func early return with non-returning elif branch
    @wp.fg_func
    def fn_early_elif(x: wp.float32) -> wp.float32:
        y = 0.0
        if x < 0.0:
            return -1.0
        elif x < 1.0:
            y = x * 2.0
        return y + 10.0

    # #1b: nested conditional early return inside outer if
    @wp.fg_func
    def fn_nested_ret(a: wp.float32, b: wp.float32) -> wp.float32:
        if a > 0.0:
            if b > 0.0:
                return -5.0 * a
            y = 2.0 * a
        else:
            y = 3.0 * a
        return y + 10.0

    @wp.fg_kernel
    def k_early_funcs(
        x: wp.array1d(wp.float32),
        b: wp.array1d(wp.float32),
        out1: wp.array1d(wp.float32),
        out2: wp.array1d(wp.float32),
    ):
        i = wp.tid()
        out1[i] = fn_early_elif(x[i])
        out2[i] = fn_nested_ret(x[i], b[i])

    x = torch.tensor([-2.0, 0.5, 2.0], device='cuda', dtype=tdtype)
    b = torch.tensor([1.0, 1.0, -1.0], device='cuda', dtype=tdtype)
    out1 = torch.zeros_like(x)
    out2 = torch.zeros_like(x)
    with wp.Tape() as tape:
        wp.launch(k_early_funcs, dim=3, inputs=[x, b], outputs=[out1, out2])
    assert torch.allclose(out1, torch.tensor([-1.0, 11.0, 10.0], device='cuda', dtype=tdtype), atol=tol)
    # a=-2 (else -> 3*(-2)+10=4), a=0.5,b=1 (inner ret -> -2.5), a=2,b=-1 (fallthrough -> 2*2+10=14)
    assert torch.allclose(out2, torch.tensor([4.0, -2.5, 14.0], device='cuda', dtype=tdtype), atol=tol)
    tape.backward(grads={out1: torch.ones_like(out1), out2: torch.ones_like(out2)})
    # d(out1)/dx = [0, 2, 0], d(out2)/dx = [3, -5, 2] -> sum = [3, -3, 2]
    assert torch.allclose(tape.get_grad(x), torch.tensor([3.0, -3.0, 2.0], device='cuda', dtype=tdtype), atol=tol)

    # #1c: @fg_kernel early return with else branch must not overwrite skipped elements
    @wp.fg_kernel
    def k_early_ret_else(x: wp.array1d(wp.float32), out: wp.array1d(wp.float32)):
        i = wp.tid()
        if x[i] < 0.0:
            return
        else:
            y = x[i] * 2.0
        out[i] = y

    xk = torch.tensor([-1.0, 3.0, 4.0], device='cuda', dtype=tdtype)
    outk = torch.tensor([99.0, 99.0, 99.0], device='cuda', dtype=tdtype)
    with wp.Tape() as tape_k:
        wp.launch(k_early_ret_else, dim=3, inputs=[xk], outputs=[outk])
    assert torch.allclose(outk, torch.tensor([99.0, 6.0, 8.0], device='cuda', dtype=tdtype), atol=tol)
    tape_k.backward(loss=outk)
    assert torch.allclose(tape_k.get_grad(xk), torch.tensor([0.0, 2.0, 2.0], device='cuda', dtype=tdtype), atol=tol)

    # #2: asin/acos clamped & boundary |x| >= 1.0 must have zero grad (never 1e12)
    @wp.fg_kernel
    def k_asin_acos(x: wp.array1d(wp.float32), out: wp.array1d(wp.float32)):
        i = wp.tid()
        out[i] = wp.asin(x[i]) + 2.0 * wp.acos(x[i])

    xa = torch.tensor([-1.5, -1.0, 0.5, 1.0, 1.5], device='cuda', dtype=tdtype)
    oa = torch.zeros_like(xa)
    with wp.Tape() as tape_a:
        wp.launch(k_asin_acos, dim=5, inputs=[xa], outputs=[oa])
    tape_a.backward(loss=oa)
    expected_g = torch.tensor([0.0, 0.0, -1.0 / math.sqrt(0.75), 0.0, 0.0], device='cuda', dtype=tdtype)
    assert torch.allclose(tape_a.get_grad(xa), expected_g, atol=tol, rtol=tol)


@pytest.mark.parametrize('tdtype', [torch.float32, torch.float64])
def test_qa_regressions_no_bwd_primal_mutation_and_autograd_guards(tdtype: torch.dtype) -> None:
    tol = 1e-5 if tdtype == torch.float32 else 1e-12

    # #3a: @fg_func doing atomic_add must NOT mutate primal array during tape.backward()
    @wp.fg_func
    def scatter_into_bins(bins: wp.array1d(wp.float32), idx: wp.int32, val: wp.float32):
        wp.atomic_add(bins, idx, val)

    @wp.fg_kernel
    def k_scatter_helper(x: wp.array1d(wp.float32), bins: wp.array1d(wp.float32)):
        i = wp.tid()
        scatter_into_bins(bins, 0, x[i] * 2.0)

    x = torch.full((10,), 1.0, device='cuda', dtype=tdtype)
    bins = torch.zeros(1, device='cuda', dtype=tdtype)
    with wp.Tape() as tape:
        wp.launch(k_scatter_helper, dim=10, inputs=[x], outputs=[bins])
    assert torch.allclose(bins, torch.tensor([20.0], device='cuda', dtype=tdtype), atol=tol)
    tape.backward(loss=bins)
    # Primal `bins` must remain 20.0 (never doubled to 40.0!)
    assert torch.allclose(bins, torch.tensor([20.0], device='cuda', dtype=tdtype), atol=tol)
    assert torch.allclose(tape.get_grad(x), torch.full_like(x, 2.0), atol=tol)

    # #3b: expression-form `old = atomic_add(...)` rejected in diff=True, allowed in diff=False
    @wp.fg_kernel(diff=True)
    def k_atomic_expr_diff(x: wp.array1d(wp.float32), acc: wp.array1d(wp.float32), out: wp.array1d(wp.float32)):
        i = wp.tid()
        old = wp.atomic_add(acc, 0, x[i])
        out[i] = old

    with pytest.raises(wp.WarpCompileError, match='expression-form'):
        wp.compile_kernel_source(k_atomic_expr_diff, real_dtype='float32', dim_ndim=1, diff=True)

    @wp.fg_kernel(diff=False)
    def k_atomic_expr_nodiff(x: wp.array1d(wp.float32), acc: wp.array1d(wp.float32), out: wp.array1d(wp.float32)):
        i = wp.tid()
        old = wp.atomic_add(acc, 0, x[i])
        out[i] = old

    acc = torch.zeros(1, device='cuda', dtype=tdtype)
    out_old = torch.zeros_like(x)
    wp.launch(k_atomic_expr_nodiff, dim=10, inputs=[x], outputs=[acc, out_old])
    assert torch.allclose(acc, torch.tensor([10.0], device='cuda', dtype=tdtype), atol=tol)

    # #4: CPU 0-D tensor passed to fg_autograd_op rejected upfront (no illegal CUDA address)
    @wp.fg_kernel
    def k_scale(x: wp.array1d(wp.float32), s: wp.float32, y: wp.array1d(wp.float32)):
        i = wp.tid()
        y[i] = x[i] * s

    s_cpu = torch.tensor(2.5, dtype=tdtype, requires_grad=True)
    with pytest.raises(ValueError, match='CUDA'):
        wp.fg_autograd_op(k_scale, dim=10, inputs=[x, s_cpu])

    # #5: fg_autograd_op rejects read_write / write_only input arrays without mutating leaf
    @wp.fg_kernel
    def k_mutates_input(x: wp.array1d(wp.float32), y: wp.array1d(wp.float32)):
        i = wp.tid()
        x[i] = x[i] * 2.0
        y[i] = x[i] * 3.0

    x_leaf = torch.tensor([1.0, 2.0], device='cuda', dtype=tdtype, requires_grad=True)
    x_orig = x_leaf.detach().clone()
    with pytest.raises(ValueError, match='mutated'):
        wp.fg_autograd_op(k_mutates_input, dim=2, inputs=[x_leaf])
    assert torch.equal(x_leaf.detach(), x_orig), 'Leaf input must not be mutated before rejection'


@pytest.mark.parametrize('tdtype', [torch.float32, torch.float64])
def test_qa_regression_conditional_and_partial_overwrite_tape(tdtype: torch.dtype) -> None:
    tol = 1e-5 if tdtype == torch.float32 else 1e-12

    # #6a: Conditional overwrite in Step 2 must pass upstream grads of un-overwritten elements to Step 1
    @wp.fg_kernel
    def k_step1(x: wp.array1d(wp.float32), y: wp.array1d(wp.float32)):
        i = wp.tid()
        y[i] = x[i] * 2.0

    @wp.fg_kernel
    def k_step2_cond(z: wp.array1d(wp.float32), y: wp.array1d(wp.float32)):
        i = wp.tid()
        if i < 2:
            y[i] = z[i] * 3.0

    x = torch.tensor([1.0, 2.0, 3.0, 4.0], device='cuda', dtype=tdtype)
    z = torch.tensor([5.0, 6.0, 7.0, 8.0], device='cuda', dtype=tdtype)
    y = torch.zeros(4, device='cuda', dtype=tdtype)
    with wp.Tape() as tape:
        wp.launch(k_step1, dim=4, inputs=[x], outputs=[y])
        wp.launch(k_step2_cond, dim=4, inputs=[z], outputs=[y])
    assert torch.allclose(y, torch.tensor([15.0, 18.0, 6.0, 8.0], device='cuda', dtype=tdtype), atol=tol)
    tape.backward(grads={y: torch.ones(4, device='cuda', dtype=tdtype)})
    assert torch.allclose(tape.get_grad(x), torch.tensor([0.0, 0.0, 2.0, 2.0], device='cuda', dtype=tdtype), atol=tol)
    assert torch.allclose(tape.get_grad(z), torch.tensor([3.0, 3.0, 0.0, 0.0], device='cuda', dtype=tdtype), atol=tol)

    # #6b: Partial dim launch overwrite (dim=2 into 4-element buffer)
    y2 = torch.zeros(4, device='cuda', dtype=tdtype)
    with wp.Tape() as tape2:
        wp.launch(k_step1, dim=4, inputs=[x], outputs=[y2])
        wp.launch(k_step1, dim=2, inputs=[z], outputs=[y2])
    tape2.backward(grads={y2: torch.ones(4, device='cuda', dtype=tdtype)})
    assert torch.allclose(tape2.get_grad(x), torch.tensor([0.0, 0.0, 2.0, 2.0], device='cuda', dtype=tdtype), atol=tol)
    assert torch.allclose(tape2.get_grad(z), torch.tensor([2.0, 2.0, 0.0, 0.0], device='cuda', dtype=tdtype), atol=tol)

    # #6c: Conditional in-place read_write overwrite
    @wp.fg_kernel
    def k_cond_inplace(a: wp.array1d(wp.float32)):
        i = wp.tid()
        if i < 2:
            a[i] = a[i] * 3.0

    a_buf = torch.tensor([1.0, 2.0, 3.0, 4.0], device='cuda', dtype=tdtype)
    with wp.Tape() as tape3:
        wp.launch(k_cond_inplace, dim=4, inputs=[a_buf])
    tape3.backward(grads={a_buf: torch.ones(4, device='cuda', dtype=tdtype)})
    assert torch.allclose(tape3.get_grad(a_buf), torch.tensor([3.0, 3.0, 1.0, 1.0], device='cuda', dtype=tdtype), atol=tol)


# ---------------------------------------------------------------------------
# 10. Live RTX 5060 Throughput Benchmark: @fg_kernel Physics+SDF vs PyTorch Eager
# ---------------------------------------------------------------------------
def test_rtx5060_benchmark_warp_vs_pytorch_eager() -> None:
    """Compare fused @fg_kernel multi-substep 3D physics + SDF loop vs PyTorch eager on RTX 5060."""
    torch.manual_seed(0)

    @wp.fg_kernel(diff=False)
    def fused_physics_sdf_substeps(
        pos_in: wp.array1d(wp.vec3),
        vel_in: wp.array1d(wp.vec3),
        anchor: wp.array1d(wp.vec3),
        k_spring: wp.array1d(wp.float32),
        dt: wp.float32,
        n_substeps: wp.int32,
        pos_out: wp.array1d(wp.vec3),
        vel_out: wp.array1d(wp.vec3),
    ):
        i = wp.tid()
        p = pos_in[i]
        v = vel_in[i]
        anc = anchor[i]
        ks = k_spring[i]
        for _s in range(n_substeps):
            f = -ks * (p - anc) - 1.2 * v + wp.vec3(0.0, 0.0, -9.81)
            d, n = sdf_scene(p, wp.vec3(0.5, 0.0, 0.15), 0.25)
            if d < 0.0:
                pen = -d
                vn = wp.dot(v, n)
                fn = wp.max(0.0, 400.0 * pen - 12.0 * vn)
                f = f + fn * n
                vt = v - vn * n
                vt_speed = wp.sqrt(wp.dot(vt, vt) + 1e-4)
                fric = 0.4 * fn * wp.tanh(vt_speed * 5.0)
                f = f - (fric / vt_speed) * vt
            v = v + dt * f
            p = p + dt * v
        pos_out[i] = p
        vel_out[i] = v

    def _pytorch_eager_substeps(
        pos: torch.Tensor,
        vel: torch.Tensor,
        anchor: torch.Tensor,
        k_spring: torch.Tensor,
        dt: float,
        n_substeps: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = pos.clone()
        v = vel.clone()
        grav = torch.tensor([0.0, 0.0, -9.81], device=pos.device, dtype=pos.dtype)
        sc = torch.tensor([0.5, 0.0, 0.15], device=pos.device, dtype=pos.dtype)
        up = torch.tensor([0.0, 0.0, 1.0], device=pos.device, dtype=pos.dtype)
        ks = k_spring[:, None]
        for _ in range(n_substeps):
            f = -ks * (p - anchor) - 1.2 * v + grav
            d_g = p[:, 2]
            rel = p - sc
            dist_s = torch.linalg.vector_norm(rel, dim=-1)
            d_s = dist_s - 0.25
            use_g = d_g <= d_s
            d = torch.where(use_g, d_g, d_s)
            n = torch.where(use_g[:, None], up.expand_as(p), rel / dist_s.clamp_min(1e-12)[:, None])
            active = d < 0.0
            pen = (-d).clamp_min(0.0)
            vn = (v * n).sum(dim=-1)
            fn = (400.0 * pen - 12.0 * vn).clamp_min(0.0) * active.to(pos.dtype)
            f = f + fn[:, None] * n
            vt = v - vn[:, None] * n
            vt_sp = torch.sqrt((vt * vt).sum(dim=-1) + 1e-4)
            fric = 0.4 * fn * torch.tanh(vt_sp * 5.0)
            f = f - (fric / vt_sp)[:, None] * vt
            v = v + dt * f
            p = p + dt * v
        return p, v

    B = 16384
    N_SUB = 20
    N_ITERS = 40
    dt = 0.005

    pos = torch.randn(B, 3, device='cuda', dtype=torch.float32) * 0.3
    vel = torch.randn(B, 3, device='cuda', dtype=torch.float32) * 0.2
    anchor = torch.randn(B, 3, device='cuda', dtype=torch.float32) * 0.2
    k_spring = torch.full((B,), 25.0, device='cuda', dtype=torch.float32)
    pos_out = torch.empty_like(pos)
    vel_out = torch.empty_like(vel)

    # Verify numerical parity before timing
    wp.launch(fused_physics_sdf_substeps, dim=B, inputs=[pos, vel, anchor, k_spring, dt, N_SUB], outputs=[pos_out, vel_out])
    p_ref, v_ref = _pytorch_eager_substeps(pos, vel, anchor, k_spring, dt, N_SUB)
    torch.cuda.synchronize()
    assert torch.allclose(pos_out, p_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(vel_out, v_ref, atol=1e-4, rtol=1e-4)

    # Warmup both
    for _ in range(5):
        wp.launch(fused_physics_sdf_substeps, dim=B, inputs=[pos, vel, anchor, k_spring, dt, N_SUB], outputs=[pos_out, vel_out])
        _pytorch_eager_substeps(pos, vel, anchor, k_spring, dt, N_SUB)
    torch.cuda.synchronize()

    # Time PyTorch eager
    t0 = time.perf_counter()
    for _ in range(N_ITERS):
        _pytorch_eager_substeps(pos, vel, anchor, k_spring, dt, N_SUB)
    torch.cuda.synchronize()
    dt_eager = (time.perf_counter() - t0) / N_ITERS

    # Time @fg_kernel eager launch
    t0 = time.perf_counter()
    for _ in range(N_ITERS):
        wp.launch(fused_physics_sdf_substeps, dim=B, inputs=[pos, vel, anchor, k_spring, dt, N_SUB], outputs=[pos_out, vel_out])
    torch.cuda.synchronize()
    dt_warp = (time.perf_counter() - t0) / N_ITERS

    # Time @fg_kernel inside CUDAGraph
    cg = wp.capture_cuda_graph(
        lambda: wp.launch(
            fused_physics_sdf_substeps,
            dim=B,
            inputs=[pos, vel, anchor, k_spring, dt, N_SUB],
            outputs=[pos_out, vel_out],
        ),
        warmup=3,
    )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(N_ITERS):
        cg.replay()
    torch.cuda.synchronize()
    dt_graph = (time.perf_counter() - t0) / N_ITERS

    speedup_warp = dt_eager / dt_warp
    speedup_graph = dt_eager / dt_graph
    substeps_per_sec = (B * N_SUB) / dt_graph
    print(
        f'\n  [RTX 5060 Benchmark: B={B}, substeps={N_SUB}]\n'
        f'    PyTorch eager : {dt_eager * 1e3:7.3f} ms/call\n'
        f'    @fg_kernel    : {dt_warp * 1e3:7.3f} ms/call  ({speedup_warp:6.1f}x speedup)\n'
        f'    @fg_kernel+CG : {dt_graph * 1e3:7.3f} ms/call  ({speedup_graph:6.1f}x speedup, '
        f'{substeps_per_sec / 1e9:.2f} B particle-substeps/s)'
    )
    assert speedup_warp >= 10.0, f'Expected >=10x speedup vs PyTorch eager, got {speedup_warp:.1f}x'
