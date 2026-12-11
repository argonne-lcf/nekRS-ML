"""Periodic RoPE for the global attention path (docs/boundary_conditions_plan.md,
Phase 3)."""

import math

import pytest
import torch

from attn_utils import apply_rope, periodic_lattice_basis, periodic_rope_frame

# periodic_vectors as written by the nekRS plugin for wirepin/coarse (P=7):
# hex lattice in x-y (pitch 3.078) plus the axial period in z, including
# combinations and ~1e-7 mesh mismatch between opposite faces.
WIREPIN_SHIFTS = torch.tensor(
    [
        [0, 0, 69.192853169629558],
        [1.5391321825439708, -2.6658554702423984, -69.192853169629558],
        [1.5391321825439708, 2.6658554702423984, -69.192853169629558],
        [1.5391323296924073, 2.6658555514277431, 0],
        [1.539132390581416, -2.6658555514277427, 0],
        [1.5391324177351833, -2.6658550369217013, 69.192853169629558],
        [1.5391328221745628, 2.6658542996800145, 69.192853169629558],
        [3.0782647608664955, 0, -69.192853169629558],
        [3.0782647608664955, 0, 0],
        [3.078264866389727, 0, 69.192853169629558],
    ],
    dtype=torch.float64,
)


def test_wirepin_lattice_basis():
    b = periodic_lattice_basis(WIREPIN_SHIFTS)
    assert b.shape == (3, 3)
    # hex cell area and axial period are recovered
    vol = abs(torch.linalg.det(b).item())
    assert vol == pytest.approx(3.0782648 * 2.6658555 * 69.1928532, rel=1e-6)
    # every shift is an integer combination of the basis
    coef = torch.linalg.solve(b.T, WIREPIN_SHIFTS.T).T
    assert (coef - coef.round()).abs().max() < 1e-6


def test_basis_rejects_non_lattice():
    with pytest.raises(ValueError):
        periodic_lattice_basis(
            torch.tensor([[1.0, 0, 0], [1.5, 0, 0], [0, 1.0, 0]], dtype=torch.float64)
        )


def test_no_periodicity_is_empty_basis():
    assert periodic_lattice_basis(torch.zeros(0, 3)).shape == (0, 3)


def _scores(q, k, rq, rk, p):
    qr = apply_rope(q, rq, periodic_dims=p)
    kr = apply_rope(k, rk, periodic_dims=p)
    return qr @ kr.transpose(-1, -2)


def _frame_apply(m, off, sc, x):
    return (x @ m.T - off) / sc


@pytest.mark.parametrize("head_dim", [30, 32, 64])
def test_scores_invariant_under_lattice_translation(head_dim):
    torch.manual_seed(0)
    b = periodic_lattice_basis(WIREPIN_SHIFTS)
    m, off, sc = periodic_rope_frame(
        b, torch.tensor([-2.0, -2.0, 0.0]), torch.tensor([2.0, 2.0, 69.2])
    )
    q = torch.randn(1, 2, 5, head_dim, dtype=torch.float64)
    k = torch.randn(1, 2, 7, head_dim, dtype=torch.float64)
    xq = torch.rand(1, 5, 3, dtype=torch.float64) * torch.tensor([3.0, 2.6, 69.0])
    xk = torch.rand(1, 7, 3, dtype=torch.float64) * torch.tensor([3.0, 2.6, 69.0])
    s0 = _scores(q, k, _frame_apply(m, off, sc, xq), _frame_apply(m, off, sc, xk), 3)
    # exact for vectors of the fitted lattice (integer combinations of b)...
    lattice = [b[0], b[1], b[2], b[0] - b[1], 2 * b[1] + b[2], -b[0] + 3 * b[2]]
    for shift in lattice:
        for n in (1, -2):
            s1 = _scores(
                q, k,
                _frame_apply(m, off, sc, xq),
                _frame_apply(m, off, sc, xk + n * shift),
                3,
            )
            assert torch.allclose(s0, s1, atol=1e-9, rtol=1e-9)
    # ...and to mesh accuracy for the raw plugin shifts, which deviate from
    # the fitted lattice by ~1e-7 (opposite periodic faces do not match
    # exactly)
    for shift in WIREPIN_SHIFTS:
        s1 = _scores(
            q, k,
            _frame_apply(m, off, sc, xq),
            _frame_apply(m, off, sc, xk + shift),
            3,
        )
        assert torch.allclose(s0, s1, atol=1e-3, rtol=1e-4)
    # ...but not under a generic (non-lattice) translation of the keys
    s2 = _scores(
        q, k,
        _frame_apply(m, off, sc, xq),
        _frame_apply(m, off, sc, xk + torch.tensor([0.7, 0.3, 5.0], dtype=torch.float64)),
        3,
    )
    assert not torch.allclose(s0, s2, atol=1e-3)


def test_partial_periodicity_frame():
    # periodic in x (L=2) and z (L=3), wall-bounded in y: complement is y
    shifts = torch.tensor([[2.0, 0, 0], [0, 0, 3.0], [2.0, 0, 3.0]], dtype=torch.float64)
    b = periodic_lattice_basis(shifts)
    assert b.shape == (2, 3)
    pmin, pmax = torch.tensor([0.0, -1.0, 0.0]), torch.tensor([2.0, 1.0, 3.0])
    m, off, sc = periodic_rope_frame(b, pmin, pmax)
    x = torch.tensor([[1.0, 0.5, 1.5]], dtype=torch.float64)
    r = _frame_apply(m, off, sc, x)
    # periodic coordinates are fractional: 1/2 and 1/2
    assert sorted(r[0, :2].abs().tolist()) == pytest.approx([0.5, 0.5])
    # complement coordinate normalised to [0, 1] over the box (y=0.5 -> 0.75
    # or 0.25 depending on the complement's sign)
    assert min(abs(r[0, 2].item() - 0.75), abs(r[0, 2].item() - 0.25)) < 1e-12
    torch.manual_seed(1)
    q = torch.randn(1, 1, 4, 32, dtype=torch.float64)
    k = torch.randn(1, 1, 4, 32, dtype=torch.float64)
    xq = torch.rand(1, 4, 3, dtype=torch.float64)
    xk = torch.rand(1, 4, 3, dtype=torch.float64)
    s0 = _scores(q, k, _frame_apply(m, off, sc, xq), _frame_apply(m, off, sc, xk), 2)
    s1 = _scores(q, k, _frame_apply(m, off, sc, xq),
                 _frame_apply(m, off, sc, xk + torch.tensor([2.0, 0, -3.0], dtype=torch.float64)), 2)
    assert torch.allclose(s0, s1, atol=1e-9, rtol=1e-9)


def test_periodic_dims_zero_is_unchanged():
    torch.manual_seed(2)
    x = torch.randn(2, 4, 6, 32)
    c = torch.rand(2, 6, 3)
    assert torch.equal(apply_rope(x, c), apply_rope(x, c, periodic_dims=0))


def test_hierarchical_layer_uses_frame_for_global_geometry():
    import torch.nn as nn
    from hierarchical import HierarchicalLayer

    layer = HierarchicalLayer(
        inner_block=nn.Identity(), hidden_channels=32, num_heads=2,
        k_summary=2, poly_order=1,
    )
    b = periodic_lattice_basis(WIREPIN_SHIFTS)
    pmin, pmax = torch.tensor([-2.0, -2.0, 0.0]), torch.tensor([2.0, 2.0, 69.2])
    m, off, sc = periodic_rope_frame(b, pmin, pmax)
    layer.set_rope_frame(m, off, sc, 3)
    assert layer.pool.rope_periodic_dims == 3 and layer.readout.rope_periodic_dims == 3
    torch.manual_seed(3)
    pos_elem = torch.rand(2 * 8, 3, dtype=torch.float64)  # 2 elements, P=1
    idx = torch.arange(16)
    st = layer._compute_global_static(pos_elem, pmin, pmax, idx, 1, pos_elem)
    ref = _frame_apply(m, off, sc, pos_elem).reshape(2, 8, 3)
    assert torch.allclose(st["node_pos_norm"], ref)
    assert torch.allclose(st["centroids_norm"], ref.mean(dim=1))
    with pytest.raises(RuntimeError):
        layer._static_cache = st
        layer.set_rope_frame(m, off, sc, 3)
