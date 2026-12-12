"""Repartition-package features Dist-DGN relies on: global element ids,
typed node fields (int32 BC masks) and element-local edge displacements."""

import os
import sys

import numpy as np
from mpi4py import MPI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nek_io  # noqa: E402,F401  (puts 3rd_party/gnn on sys.path)
import synthetic_plugin as sp  # noqa: E402
from repartition import BinSource, Repartitioner  # noqa: E402
from test_nek_io import needs_mpi, run_mpi_script  # noqa: E402


def test_bin_source_serial(tmp_path):
    sp.write(str(tmp_path), src_size=2)
    rp = Repartitioner(
        BinSource(str(tmp_path)), MPI.COMM_SELF, method="block", edge_disp=True
    )
    arrs = rp.graph_arrays()
    # one rank holds every element, in source (writer-major) order
    np.testing.assert_array_equal(
        rp.element_ids, np.concatenate(sp.writer_elements(2))
    )
    assert sp.check_local(rp, arrs) > 0


def test_edge_disp_is_opt_in(tmp_path):
    sp.write(str(tmp_path), src_size=2)
    rp = Repartitioner(BinSource(str(tmp_path)), MPI.COMM_SELF, method="block")
    assert "edge_disp" not in rp.graph_arrays()


def test_element_ids_absent_for_old_outputs(tmp_path):
    sp.write(str(tmp_path), src_size=2)
    for s in range(2):
        os.remove(tmp_path / f"global_element_ids_rank_{s}_size_2.bin")
    rp = Repartitioner(BinSource(str(tmp_path)), MPI.COMM_SELF, method="block")
    assert rp.element_ids is None


@needs_mpi
def test_repartition_io_three_ranks(tmp_path):
    res = run_mpi_script("mpi_repartition_io_check.py", 3, str(tmp_path))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "REPART_IO_MPI_OK" in res.stdout, res.stdout + res.stderr
