""".f records routed into a graph partition by element id (mpiexec -n 4).

Two .f files are written collectively from two different scrambled
partitions (so their element maps differ) and listed by a .nek5000
metafile. A third, uneven partition -- rank 0 owns no elements -- reads
both through one FldPartitionReader, which rebuilds its routing for the
second file. Every rank checks coordinates and velocity of its elements.
"""

import os
import sys

import numpy as np
from mpi4py import MPI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nek_io  # noqa: E402,F401  (puts 3rd_party/gnn on sys.path)
import synthetic_plugin as sp  # noqa: E402
from repartition import (  # noqa: E402
    FldPartitionReader,
    read_nek5000_metafile,
    write_nek5000_metafile,
)
from repartition.fld import fld_filename, write_fld  # noqa: E402

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
out_dir = sys.argv[1]
nel = sp.NEX * sp.NEY * sp.NEZ


def coords(eids):
    out = np.zeros((len(eids), sp.NP, 3))
    for i, e in enumerate(eids):
        out[i] = sp.element_coords(int(e))
    return out


def write(index, eids, scale):
    pos = coords(eids)
    write_fld(
        comm, fld_filename(out_dir, "case", index), pos, eids,
        fields={"U": scale * pos}, step=index,
    )


rng = np.random.default_rng(1)  # same permutations on every rank
write(1, rng.permutation(nel)[rank::size], 2.0)
write(2, np.array_split(rng.permutation(nel), size)[size - 1 - rank], 3.0)
if rank == 0:
    write_nek5000_metafile(os.path.join(out_dir, "case.nek5000"), "case", 2)
comm.Barrier()
files = read_nek5000_metafile(os.path.join(out_dir, "case.nek5000"))
assert files == [fld_filename(out_dir, "case", k) for k in (1, 2)], files

# uneven graph partition, rank 0 empty
weights = np.arange(size, dtype=float)
cuts = np.round(np.cumsum(weights) / weights.sum() * nel).astype(int)
mine = np.split(rng.permutation(nel), cuts[:-1])[rank]

reader = FldPartitionReader(comm, mine, sp.NP, files[0])
x = reader.read(files[0], "X").reshape(-1, sp.NP, 3)
np.testing.assert_array_equal(x, coords(mine))
np.testing.assert_array_equal(reader.read(files[0], "U").reshape(x.shape), 2.0 * x)
np.testing.assert_array_equal(reader.read(files[1], "U").reshape(x.shape), 3.0 * x)
assert comm.allreduce(len(mine)) == nel
if rank == 0:
    assert len(mine) == 0
    print("FLD_READER_MPI_OK", flush=True)
