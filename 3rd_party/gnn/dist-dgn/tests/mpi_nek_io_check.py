"""Collective write check for repartition.fld.write_fld (mpiexec -n 3).

Ranks own uneven element counts with an interleaved global numbering
(global id g lives on rank g % size, except rank 0 also takes the tail), so
record order in the file differs from global order. Every element's data is a
function of its global id, which rank 0 checks after reading the file back.
"""

import sys

import numpy as np
from mpi4py import MPI

import nek_io  # noqa: F401  (puts 3rd_party/gnn on sys.path)
from repartition.fld import FldHeader, write_fld

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
fname = sys.argv[1]

N, nelgt = 2, 11
np_pts = (N + 1) ** 3
owner = np.arange(nelgt) % size
owner[-2:] = 0  # uneven counts
gids = np.nonzero(owner == rank)[0].astype(np.int64)[::-1].copy()


def element_data(g):
    i = np.arange(np_pts, dtype=np.float64)
    xyz = np.stack([g + i / np_pts, 10 * g + i, -g - i], axis=1)
    uvw = np.stack([np.sin(g + i), np.cos(g * i), g * 1e-3 + i], axis=1)
    return xyz, uvw


coords = np.stack([element_data(g)[0] for g in gids]) if gids.size else np.zeros((0, np_pts, 3))
vel = np.stack([element_data(g)[1] for g in gids]) if gids.size else np.zeros((0, np_pts, 3))
write_fld(comm, fname, coords, gids, fields={"U": vel}, time=0.25, step=4, precision=64)
comm.Barrier()

if rank == 0:
    h = FldHeader(fname)
    emap = h.read_element_map(fname).astype(np.int64) - 1
    assert sorted(emap.tolist()) == list(range(nelgt)), emap
    xyz_all = h.read_field(fname, "X", 0, nelgt).reshape(nelgt, np_pts, 3)
    uvw_all = h.read_field(fname, "U", 0, nelgt).reshape(nelgt, np_pts, 3)
    for rec, g in enumerate(emap):
        xyz, uvw = element_data(g)
        np.testing.assert_array_equal(xyz_all[rec], xyz)
        np.testing.assert_array_equal(uvw_all[rec], uvw)
    # rank-ordered records: rank 0's elements come first
    n0 = int(np.sum(owner == 0))
    assert set(emap[:n0].tolist()) == set(np.nonzero(owner == 0)[0].tolist())
    print("NEK_IO_MPI_OK", flush=True)
