"""Collective write check for nek_io.write_nek_field (run with mpiexec -n 3).

Ranks own uneven element counts with an interleaved global numbering
(global id g lives on rank g % size, except rank 0 also takes the tail), so
record order in the file differs from global order. Every element's data is a
function of its global id, which rank 0 checks after reading the file back.
"""

import sys

import numpy as np
from mpi4py import MPI

import nek_io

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
nek_io.write_nek_field(comm, fname, coords, vel, gids, time=0.25, step=4, precision=64)
comm.Barrier()

if rank == 0:
    out = nek_io.read_nek_field(fname)
    assert sorted(out["emap"].tolist()) == list(range(nelgt)), out["emap"]
    for rec, g in enumerate(out["emap"]):
        xyz, uvw = element_data(g)
        np.testing.assert_array_equal(out["coords"][rec], xyz)
        np.testing.assert_array_equal(out["velocity"][rec], uvw)
    # rank-ordered records: rank 0's elements come first
    n0 = int(np.sum(owner == 0))
    assert set(out["emap"][:n0].tolist()) == set(np.nonzero(owner == 0)[0].tolist())
    print("NEK_IO_MPI_OK", flush=True)
