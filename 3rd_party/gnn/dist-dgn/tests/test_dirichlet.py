"""Velocity Dirichlet BCs as a hard diffusion constraint (Phase 4)."""

import pytest
import torch

import dirichlet
from diffusion_process import DiffusionProcess

N_LOCAL, N_HALO, F = 12, 3, 3


def _mask_and_values(seed=0):
    """Per-component mask: a no-slip node (u=v=w pinned), a symmetry node
    (one component pinned), an inflow node (all pinned, nonzero), rest free."""
    g = torch.Generator().manual_seed(seed)
    mask = torch.zeros(N_LOCAL, F, dtype=torch.bool)
    values = torch.zeros(N_LOCAL, F)
    mask[0] = True                      # wall: all zero
    mask[1, 1] = True                   # symmetry plane: v = 0 only
    mask[2] = True                      # inflow
    values[2] = torch.tensor([1.3, -0.2, 0.05])
    mask[5, 0] = mask[5, 2] = True      # two components pinned
    values[5, 0], values[5, 2] = 0.7, -0.4
    free = torch.randn(N_LOCAL, F, generator=g)
    return mask, values, free


def test_tile_rows_layout():
    mask, _, _ = _mask_and_values()
    rows = N_LOCAL + N_HALO
    tiled = dirichlet.tile_rows(mask, 4, 4 * rows)
    assert tiled.shape == (4 * rows, F) and tiled.dtype == torch.bool
    for b in range(4):
        assert torch.equal(tiled[b * rows : b * rows + N_LOCAL], mask)
        assert not tiled[b * rows + N_LOCAL : (b + 1) * rows].any()  # halo padding


@pytest.mark.parametrize("r", [0, 1, 17, 49])
def test_noising_leaves_dirichlet_entries_clean(r):
    torch.manual_seed(r)
    dp = DiffusionProcess(50, "cosine")
    mask, values, free = _mask_and_values()
    batch_size, rows = 3, N_LOCAL + N_HALO
    x0_local = torch.where(mask, values, free)
    x0 = dirichlet.tile_rows(x0_local, batch_size, batch_size * rows)
    bc = dirichlet.tile_rows(mask, batch_size, batch_size * rows)
    batch = torch.arange(batch_size).repeat_interleave(rows)
    noise = torch.randn_like(x0)
    rr = torch.full((batch_size,), r, dtype=torch.long)
    x_r, noise_used, _ = dp.forward(x0, rr, batch=batch, dirichlet_mask=bc, noise=noise)
    x_r = dirichlet.constrain_noised(x_r, x0, bc)
    # Dirichlet entries: exactly the clean value, no noise
    assert torch.equal(x_r[bc], x0[bc])
    assert torch.all(noise_used[bc] == 0)
    # free entries are actually noised
    assert not torch.allclose(x_r[~bc], x0[~bc])


def test_sampling_overwrite_every_step_gives_exact_bcs():
    torch.manual_seed(1)
    mask, values, _ = _mask_and_values()
    field = torch.randn(N_LOCAL + N_HALO, F)
    field = dirichlet.apply_dirichlet(field, mask, values)
    for _ in range(10):  # stand-in for reverse steps: arbitrary updates
        field = 0.9 * field + 0.3 * torch.randn_like(field)
        field = dirichlet.apply_dirichlet(field, mask, values)
        assert torch.equal(field[:N_LOCAL][mask], values[mask])
    # free entries were not touched by the overwrite
    upd = 0.5 * field + 1.0
    after = dirichlet.apply_dirichlet(upd, mask, values)
    assert torch.equal(after[:N_LOCAL][~mask], upd[:N_LOCAL][~mask])
    # halo slots are left to the halo swap
    assert torch.equal(after[N_LOCAL:], upd[N_LOCAL:])


def test_per_component_constraint():
    mask, values, free = _mask_and_values()
    out = dirichlet.apply_dirichlet(torch.cat([free, torch.zeros(N_HALO, F)]), mask, values)
    assert torch.equal(out[0], torch.zeros(F))                 # no-slip wall
    assert out[1, 1] == 0 and out[1, 0] == free[1, 0] and out[1, 2] == free[1, 2]
    assert torch.equal(out[2], values[2])                     # inflow
    assert out[5, 1] == free[5, 1]


def test_masked_loss_ignores_dirichlet_entries():
    torch.manual_seed(2)
    mask, _, _ = _mask_and_values()
    batch_size, rows = 2, N_LOCAL + N_HALO
    bc = dirichlet.tile_rows(mask, batch_size, batch_size * rows)
    batch = torch.arange(batch_size).repeat_interleave(rows)
    sq = torch.rand(batch_size * rows, F)
    loss = dirichlet.masked_batch_mean(sq, ~bc, batch, batch_size)
    for b in range(batch_size):
        sel = (batch == b).unsqueeze(-1) & ~bc
        assert loss[b].item() == pytest.approx(sq[sel].mean().item())
    # arbitrary errors at Dirichlet entries do not change the loss
    sq2 = sq.clone()
    sq2[bc] = 1e6
    assert torch.equal(dirichlet.masked_batch_mean(sq2, ~bc, batch, batch_size), loss)
