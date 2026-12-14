"""Training data from nekRS .f files: the .nek5000 metafile, the
FldPartitionReader that routes .f records into the graph partition by global
element id, and the trainer's path helpers (incl. legacy model names)."""

import os
import sys

import numpy as np
import pytest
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
from test_nek_io import needs_mpi, run_mpi_script  # noqa: E402

NEL = sp.NEX * sp.NEY * sp.NEZ


def _coords(eids):
    return np.stack([sp.element_coords(int(e)) for e in eids])


def _write(path, eids, scale, comm=MPI.COMM_SELF):
    pos = _coords(eids)
    write_fld(comm, path, pos, np.asarray(eids), fields={"U": scale * pos})


def test_metafile_round_trip(tmp_path):
    meta = tmp_path / "dgn.nek5000"
    write_nek5000_metafile(str(meta), "dgn", 3)
    assert read_nek5000_metafile(str(meta)) == [
        fld_filename(str(tmp_path), "dgn", k) for k in (1, 2, 3)
    ]


def test_metafile_nekrs_style(tmp_path):
    # nekRS numbers its checkpoints from 0
    (tmp_path / "case.nek5000").write_text(
        "filetemplate: case%01d.f%05d\nfirsttimestep: 0\nnumtimesteps: 2\n"
    )
    files = read_nek5000_metafile(str(tmp_path / "case.nek5000"))
    assert files == [str(tmp_path / "case0.f00000"), str(tmp_path / "case0.f00001")]


def test_metafile_rejects_other_files(tmp_path):
    (tmp_path / "x.nek5000").write_text("hello\n")
    with pytest.raises(ValueError):
        read_nek5000_metafile(str(tmp_path / "x.nek5000"))


def test_reader_serial_permutations(tmp_path):
    """File records and graph elements in two different scrambled orders."""
    rng = np.random.default_rng(0)
    f1 = str(tmp_path / "case0.f00001")
    f2 = str(tmp_path / "case0.f00002")
    _write(f1, rng.permutation(NEL), 2.0)
    _write(f2, rng.permutation(NEL), 3.0)  # another writer order
    target = rng.permutation(NEL)
    reader = FldPartitionReader(MPI.COMM_SELF, target, sp.NP, f1)
    x = reader.read(f1, "X").reshape(NEL, sp.NP, 3)
    np.testing.assert_array_equal(x, _coords(target))
    np.testing.assert_array_equal(
        reader.read(f1, "U").reshape(NEL, sp.NP, 3), 2.0 * x
    )
    # the second file has another element map: the routing is rebuilt
    np.testing.assert_array_equal(
        reader.read(f2, "U").reshape(NEL, sp.NP, 3), 3.0 * x
    )


def test_reader_rejects_mismatched_graph(tmp_path):
    f1 = str(tmp_path / "case0.f00001")
    _write(f1, np.arange(NEL), 1.0)
    with pytest.raises(ValueError, match="points per element"):
        FldPartitionReader(MPI.COMM_SELF, np.arange(NEL), 8, f1)
    with pytest.raises(ValueError, match="elements"):
        FldPartitionReader(MPI.COMM_SELF, np.arange(NEL - 1), sp.NP, f1)
    with pytest.raises(ValueError, match="permutation"):
        FldPartitionReader(MPI.COMM_SELF, np.zeros(NEL, dtype=np.int64), sp.NP, f1)


@pytest.fixture(scope="module")
def trainer_mod():
    for k in ("PALS_LOCAL_RANKID", "PALS_LOCAL_SIZE"):
        os.environ.setdefault(k, "0" if k.endswith("RANKID") else "1")
    import trainer

    return trainer


def test_fld_path_detection(trainer_mod):
    T = trainer_mod.DGNTrainer
    for p in ("/r/ext_cyl_3d.nek5000", "/r/ext_cyl_3d0.f00012", "/r/ext_cyl_3d0.f*"):
        assert T.is_fld_path(p), p
    for p in ("/r/gnn_outputs_poly_3/", "/r/trainingData.bp", "/r/fld_u_time_1.0_rank_0_size_4.bin"):
        assert not T.is_fld_path(p), p
    assert T.is_fld_file("/r/case0.f00001")
    assert not T.is_fld_file("/r/case.nek5000")
    assert T.stats_path(T, "/r/ext_cyl_3d.nek5000") == "/r/ext_cyl_3d_data_stats.npz"
    assert T.stats_path(T, "/r/ext_cyl_3d0.f*") == "/r/data_stats.npz"
    assert T.stats_path(T, "/r/gnn_outputs_poly_3") == "/r/gnn_outputs_poly_3/data_stats.npz"


def test_model_name_has_no_rank_count(trainer_mod, tmp_path):
    """Saved files are named without the rank count; files written before
    carry _SIZE_<n> and are found by resolve_saved_path."""
    resolve = trainer_mod.DGNTrainer.resolve_saved_path
    new = tmp_path / "DGT_POLY_3_SEED_12_H128_T4.tar"
    assert resolve(str(new)) == str(new)  # nothing on disk: unchanged
    for s in (4, 2):
        (tmp_path / f"DGT_POLY_3_SIZE_{s}_SEED_12_H128_T4.tar").write_bytes(b"")
    (tmp_path / "DGT_POLY_3_SIZE_2_SEED_12_H64_T4.tar").write_bytes(b"")
    # no file at the current rank count (1): the smallest legacy size wins
    assert resolve(str(new)) == str(tmp_path / "DGT_POLY_3_SIZE_2_SEED_12_H128_T4.tar")
    (tmp_path / "DGT_POLY_3_SIZE_1_SEED_12_H128_T4.tar").write_bytes(b"")
    assert resolve(str(new)) == str(tmp_path / "DGT_POLY_3_SIZE_1_SEED_12_H128_T4.tar")
    new.write_bytes(b"")
    assert resolve(str(new)) == str(new)


@needs_mpi
def test_reader_four_ranks(tmp_path):
    res = run_mpi_script("mpi_fld_reader_check.py", 4, str(tmp_path))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "FLD_READER_MPI_OK" in res.stdout, res.stdout + res.stderr
