"""Tests for the plugin-BC graph helpers (docs/boundary_conditions_plan.md)."""

import pytest
import torch
import torch_geometric.utils as pyg_utils
from torch_geometric.data import Data

import graph_connectivity as gcon


def _random_graph(n=40, e=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos = torch.rand(n, 3, generator=g, dtype=torch.float64)
    ei = torch.randint(0, n, (2, e), generator=g)
    return pos, ei


def test_symmetrize_matches_pyg_and_cartesian():
    pos, ei = _random_graph()
    disp = pos[ei[0]] - pos[ei[1]]
    ei_s, d_s = gcon.symmetrize_edges_with_disp(ei, disp, pos.shape[0], tol=1e-12)

    ref = pyg_utils.remove_self_loops(ei)[0]
    ref = pyg_utils.coalesce(ref)
    ref = pyg_utils.to_undirected(ref)
    assert torch.equal(ei_s, ref)
    # Same convention as PyG Cartesian: pos[row] - pos[col]
    assert torch.allclose(d_s, pos[ei_s[0]] - pos[ei_s[1]], rtol=0, atol=0)


def test_symmetrize_rejects_inconsistent_duplicates():
    ei = torch.tensor([[0, 0], [1, 1]])
    disp = torch.tensor([[1.0, 0, 0], [2.0, 0, 0]], dtype=torch.float64)
    with pytest.raises(RuntimeError):
        gcon.symmetrize_edges_with_disp(ei, disp, 2, tol=1e-6)


def _periodic_ring():
    """1D periodic ring of length 4, four 2-node elements:
    e0:(x=0,1) e1:(1,2) e2:(2,3) e3:(3,4==0). Global ids by position mod 4."""
    x = torch.tensor([0.0, 1, 1, 2, 2, 3, 3, 4], dtype=torch.float64)
    pos = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], dim=1)
    gid = torch.tensor([1, 2, 2, 3, 3, 4, 4, 1])
    local_unique = torch.tensor([1, 1, 0, 1, 0, 1, 0, 0])
    canon = pos.clone()
    canon[7, 0] = 0.0  # periodic image of node 0
    # Emulate the plugin: intra-element neighbours, then every node also takes
    # the neighbours of its coincident copies (same gid), with the
    # displacement measured from that copy (gnn.cpp get_node_masks).
    intra = {}
    for e in range(4):
        a, b = 2 * e, 2 * e + 1
        intra[a] = [b]
        intra[b] = [a]
    src, dst, disp = [], [], []
    for n in range(8):
        for c in range(8):
            if gid[c] != gid[n]:
                continue
            for nb in intra[c]:
                # second pass: all coincident copies of the neighbour too,
                # same physical displacement
                for nb2 in range(8):
                    if gid[nb2] != gid[nb] or nb2 == n:
                        continue
                    src.append(nb2)
                    dst.append(n)
                    disp.append(pos[nb] - pos[c])
    ei = torch.tensor([src, dst])
    disp = torch.stack(disp)
    return pos, gid, local_unique, canon, ei, disp


def test_reduced_graph_keeps_physical_displacement_across_seam():
    pos, gid, local_unique, canon, ei, disp = _periodic_ring()
    data_full = Data(
        x=None,
        pos=pos,
        pos_orig=pos,
        global_ids=gid,
        edge_index=ei,
        local_unique_mask=local_unique,
        halo_unique_mask=torch.zeros_like(local_unique),
        cond_node_features=torch.tensor([]),
    )
    data_full.edge_index, data_full.edge_disp = gcon.symmetrize_edges_with_disp(
        ei, disp, pos.shape[0], tol=1e-12
    )
    data_full.pos_canonical = canon
    data_full.disp_tol = 1e-12

    red, idx_keep = gcon.get_reduced_graph(data_full)
    # reduced nodes: x = 0, 1, 2, 3 (gids 1..4)
    assert torch.equal(red.pos[:, 0], torch.tensor([0.0, 1, 2, 3], dtype=torch.float64))
    eir, dr = red.edge_index, red.edge_disp
    # every reduced edge joins neighbours one unit apart physically
    assert torch.allclose(dr.abs()[:, 0], torch.ones(eir.shape[1], dtype=torch.float64))
    # the seam edge (x=0 <-> x=3): physical displacement +-1, not -+3
    seam = (eir[0] == 0) & (eir[1] == 3)
    assert seam.sum() == 1
    assert dr[seam][0, 0].item() == 1.0
    assert (pos[idx_keep][eir[0][seam]] - pos[idx_keep][eir[1][seam]])[0, 0].item() == -3.0
    # antisymmetry
    for k in range(eir.shape[1]):
        rev = (eir[0] == eir[1, k]) & (eir[1] == eir[0, k])
        assert torch.equal(dr[rev][0], -dr[k])
    # canonical positions are carried and match across the upsample map
    idx_r2f = gcon.get_upsample_indices(data_full, red, idx_keep)
    assert torch.equal(red.pos_canonical[idx_r2f], canon)
