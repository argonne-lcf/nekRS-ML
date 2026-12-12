"""Repartitioned plugin outputs -> routed BC data -> .f file (mpiexec -n 3).

Synthetic gnn_outputs written by 2 writers are repartitioned onto the
current ranks (rcb). Every rank checks its element ids, typed BC fields and
rebuilt edge_disp against the routed coordinates; then all ranks write one
.f file from the repartitioned layout and rank 0 checks every element.
"""

import os
import sys

import numpy as np
from mpi4py import MPI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nek_io  # noqa: E402,F401  (puts 3rd_party/gnn on sys.path)
import synthetic_plugin as sp  # noqa: E402
from repartition import BinSource, Repartitioner  # noqa: E402
from repartition.fld import FldHeader, write_fld  # noqa: E402

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
out_dir = sys.argv[1]
if rank == 0:
    sp.write(out_dir, src_size=2)
comm.Barrier()

rp = Repartitioner(BinSource(out_dir), comm, method="rcb", edge_disp=True)
arrs = rp.graph_arrays()
# Whether a rank sees seam-crossing edges depends on the partition (rcb
# along x puts the x = 0 and x = L elements on different ranks); the serial
# test covers that case.
sp.check_local(rp, arrs)

nel = sp.NEX * sp.NEY * sp.NEZ
all_eids = np.concatenate(comm.allgather(rp.element_ids))
assert sorted(all_eids.tolist()) == list(range(nel)), all_eids

fname = os.path.join(out_dir, "repart0.f00001")
pos = rp.elems.pos.reshape(-1, sp.NP, 3)
write_fld(comm, fname, pos, rp.element_ids, fields={"U": 2.0 * pos}, precision=64)
comm.Barrier()
if rank == 0:
    h = FldHeader(fname)
    emap = h.read_element_map(fname).astype(np.int64) - 1
    xyz = h.read_field(fname, "X", 0, nel).reshape(nel, sp.NP, 3)
    uvw = h.read_field(fname, "U", 0, nel).reshape(nel, sp.NP, 3)
    for rec, eid in enumerate(emap):
        np.testing.assert_array_equal(xyz[rec], sp.element_coords(int(eid)))
        np.testing.assert_array_equal(uvw[rec], 2.0 * xyz[rec])
    print("REPART_IO_MPI_OK", flush=True)
