"""Velocity Dirichlet BCs as a hard constraint in the diffusion process
(docs/boundary_conditions_plan.md, Phase 4).

Small, torch-only helpers used by trainer.py and unit-tested directly
(tests/test_dirichlet.py), so they can be tested without MPI or the
trainer.

Layout conventions: per-node tensors are (n_local, F) over the rank's owned
(reduced) nodes; a training batch holds batch_size blocks of
[n_local owned rows | halo padding rows]; masks are bool, True = Dirichlet.
"""

import torch

Tensor = torch.Tensor


def tile_rows(local: Tensor, batch_size: int, n_rows: int) -> Tensor:
    """Tile a (n_local, F) per-node tensor over a batch of ``batch_size``
    blocks of [n_local owned | halo padding] rows (``n_rows`` in total).
    Halo padding rows get zeros (False for bool)."""
    per = n_rows // batch_size
    block = torch.zeros((per, local.shape[1]), dtype=local.dtype, device=local.device)
    block[: local.shape[0]] = local
    return block.repeat(batch_size, 1)


def apply_dirichlet(field: Tensor, mask: Tensor, values: Tensor) -> Tensor:
    """Overwrite the Dirichlet entries of a single-sample field with the
    boundary values. ``mask``/``values`` are (n_local, F); rows of ``field``
    beyond n_local (halo slots) are left untouched."""
    n_local = mask.shape[0]
    head = torch.where(mask, values.to(field.dtype), field[:n_local])
    return torch.cat([head, field[n_local:]], dim=0)


def constrain_noised(field_r: Tensor, field_start: Tensor, mask: Tensor) -> Tensor:
    """Training-side constraint: Dirichlet entries of the noised field are
    the clean field (x_r = x_0) at every diffusion step, matching what
    sampling imposes."""
    return torch.where(mask, field_start, field_r)


def masked_batch_mean(
    sq_err: Tensor, keep: Tensor, batch: Tensor, batch_size: int
) -> Tensor:
    """Per-batch-element mean of ``sq_err`` (num_rows, F) over the entries
    where ``keep`` (same shape, 0/1) is 1. Returns (batch_size,)."""
    keep = keep.to(sq_err.dtype)
    num = torch.zeros(batch_size, dtype=sq_err.dtype, device=sq_err.device)
    den = torch.zeros_like(num)
    num = num.index_add(0, batch, (sq_err * keep).sum(dim=1))
    den = den.index_add(0, batch, keep.sum(dim=1))
    return num / den.clamp(min=1.0)
