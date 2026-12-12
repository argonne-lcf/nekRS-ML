"""Synthetic gnn plugin outputs for repartitioning tests.

A box of nex x ney x nez hex elements of order N with uniform node spacing,
periodic in x: the nodes on the x = L face carry the global ids of the x = 0
face (as nekRS' periodic global numbering does) but keep their own physical
coordinates. Elements are spread over ``src_size`` writers in a scrambled
order, so file order, writer order and global element order all differ.

Files mirror gnn.cpp gnnWrite: pos_node, global_ids, edge_index (nei, own
records), global_element_ids, Np, plus per-node BC-style data
(pos_canonical float64, dirichlet_mask int32) whose values are functions of
the coordinates, so routed data can be checked against the routed positions.
"""

import os

import numpy as np

NEX, NEY, NEZ, N = 4, 2, 2, 2
NQ = N + 1
NP = NQ**3
L = float(NEX)  # unit elements


def lattice():
    """Element-local lattice offsets (i, j, k), x fastest."""
    lin = np.arange(NP)
    return lin % NQ, (lin // NQ) % NQ, lin // (NQ * NQ)


def element_coords(eid):
    ex, ey, ez = eid % NEX, (eid // NEX) % NEY, eid // (NEX * NEY)
    i, j, k = lattice()
    return np.stack([ex + i / N, ey + j / N, ez + k / N], axis=1)


def element_gids(eid):
    ex, ey, ez = eid % NEX, (eid // NEX) % NEY, eid // (NEX * NEY)
    i, j, k = lattice()
    ni, nj = NEX * N, NEY * N + 1
    gi = (ex * N + i) % ni  # periodic wrap in x
    gj = ey * N + j
    gk = ez * N + k
    return (1 + gi + gj * ni + gk * ni * nj).astype(np.int64)


def canonical(pos):
    out = pos.copy()
    out[np.isclose(out[:, 0], L), 0] = 0.0
    return out


def dirichlet_mask(pos):
    y, z = pos[:, 1], pos[:, 2]
    return np.stack(
        [np.isclose(y, 0.0), np.isclose(z, 0.0), np.isclose(y, NEY)], axis=1
    ).astype(np.int32)


def template():
    i, j, k = lattice()
    lin = np.arange(NP)
    edges = []
    for di, dj, dk in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
        ok = (i + di < NQ) & (j + dj < NQ) & (k + dk < NQ)
        nbr = (i + di) + (j + dj) * NQ + (k + dk) * NQ * NQ
        edges.append(np.stack([lin[ok], nbr[ok]], axis=1))
        edges.append(np.stack([nbr[ok], lin[ok]], axis=1))
    return np.concatenate(edges)


def writer_elements(src_size):
    """Scrambled element lists per writer."""
    nel = NEX * NEY * NEZ
    perm = np.random.default_rng(7).permutation(nel)
    return [perm[s::src_size] for s in range(src_size)]


def write(out_dir, src_size=2):
    os.makedirs(out_dir, exist_ok=True)
    tmpl = template()
    for s, eids in enumerate(writer_elements(src_size)):
        tag = f"_rank_{s}_size_{src_size}.bin"
        pos = np.concatenate([element_coords(e) for e in eids])
        gid = np.concatenate([element_gids(e) for e in eids])
        offs = np.arange(len(eids))[:, None, None] * NP
        ei = (tmpl[None] + offs).reshape(-1, 2).astype(np.int32)
        pos.astype(np.float64).tofile(os.path.join(out_dir, "pos_node" + tag))
        gid.tofile(os.path.join(out_dir, "global_ids" + tag))
        ei.tofile(os.path.join(out_dir, "edge_index" + tag))
        np.asarray(eids, dtype=np.int64).tofile(
            os.path.join(out_dir, "global_element_ids" + tag)
        )
        canonical(pos).tofile(os.path.join(out_dir, "pos_canonical" + tag))
        dirichlet_mask(pos).tofile(os.path.join(out_dir, "dirichlet_mask" + tag))
    with open(os.path.join(out_dir, f"Np_rank_0_size_{src_size}"), "w") as f:
        f.write(f"{NP}\n")


def check_local(rp, arrs):
    """Per-rank checks of a Repartitioner built on the synthetic outputs."""
    elems = rp.elems
    assert rp.element_ids is not None
    ne = elems.n_elements
    pos = elems.pos.reshape(ne, NP, 3)
    for e, eid in enumerate(rp.element_ids):
        np.testing.assert_array_equal(pos[e], element_coords(int(eid)))

    def path(name):
        return lambda s: rp.source._path(name, s)

    mask = rp.read_field(path("dirichlet_mask"), 3, dtype=np.int32)
    assert mask.dtype == np.int32
    np.testing.assert_array_equal(mask, dirichlet_mask(elems.pos))
    canon = rp.read_field(path("pos_canonical"), 3)
    np.testing.assert_array_equal(canon, canonical(elems.pos))

    # edge_disp: element-local, one GLL step along one axis, aligned with
    # edge_index; across the periodic seam it differs from the
    # representatives' coordinate difference by exactly L in x.
    ei = arrs["edge_index"].astype(np.int64)
    disp = arrs["edge_disp"]
    assert disp.shape == (ei.shape[0], 3)
    step = np.abs(disp)
    assert np.allclose(np.sort(step, axis=1)[:, :2], 0.0)
    assert np.allclose(step.max(axis=1), 1.0 / N)
    diff = elems.pos[ei[:, 0]] - elems.pos[ei[:, 1]] - disp
    assert np.allclose(diff[:, 1:], 0.0)
    assert np.all(np.isclose(diff[:, 0], 0.0) | np.isclose(np.abs(diff[:, 0]), L))
    return int(np.sum(~np.isclose(diff[:, 0], 0.0)))
