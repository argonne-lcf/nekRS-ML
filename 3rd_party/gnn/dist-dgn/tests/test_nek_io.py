"""Tests for the Nek5000 field writer (repartition.fld.write_fld) and the
Dist-DGN sample writer (nek_io.NekSampleWriter)."""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from mpi4py import MPI

import nek_io  # puts 3rd_party/gnn on sys.path
from repartition.fld import (
    HEADER_BYTES,
    FldHeader,
    FldSource,
    fld_filename,
    fld_header,
    write_fld,
    write_nek5000_metafile,
)

HERE = os.path.dirname(os.path.abspath(__file__))


def _hex_elements(n_elem: int, N: int):
    """Element-local GLL-like coordinates for ``n_elem`` unit cubes placed
    along x, x index fastest (nekRS / Nek5000 ordering)."""
    nq = N + 1
    r = np.linspace(0.0, 1.0, nq)
    z, y, x = np.meshgrid(r, r, r, indexing="ij")  # x fastest after ravel
    ref = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
    return np.stack([ref + np.array([e, 0.0, 0.0]) for e in range(n_elem)])


def _field(coords):
    x, y, z = coords[..., 0], coords[..., 1], coords[..., 2]
    return np.stack([np.sin(x) + y, np.cos(y) * z, x * y - z], axis=-1)


def _read_back(fname, name):
    """Records of field ``name`` in file order -> (nel, Np, ncomp)."""
    h = FldHeader(fname)
    arr = h.read_field(fname, name, 0, h.nelo)
    return arr.reshape(h.nelo, h.nxyz, -1)


def test_header_layout_and_pymech_parse(tmp_path):
    h = fld_header(4, 4, 12, 12, 1.5, 7, "XU")
    assert len(h) == HEADER_BYTES
    s = h.decode()
    tok = s.split()
    assert tok[:7] == ["#std", "4", "4", "4", "4", "12", "12"]
    assert float(tok[7]) == 1.5 and int(tok[8]) == 7
    assert s[83:93].strip() == "XU"
    pymech_field = pytest.importorskip("pymech.neksuite.field")
    p = tmp_path / "h.f00001"
    p.write_bytes(h)
    hdr = pymech_field.read_header(str(p))
    assert hdr.wdsz == 4 and tuple(hdr.orders) == (4, 4, 4)
    assert hdr.nb_elems == 12 and hdr.variables == "XU"


@pytest.mark.parametrize("precision", [32, 64])
def test_roundtrip_with_permuted_element_map(tmp_path, precision):
    N, n_elem = 3, 5
    coords = _hex_elements(n_elem, N)
    vel = _field(coords)
    prs = coords[..., 0] * coords[..., 1]
    gids = np.array([3, 0, 4, 1, 2], dtype=np.int64)  # record e is element gids[e]
    fname = str(tmp_path / "t0.f00001")
    write_fld(
        MPI.COMM_SELF, fname, coords, gids, fields={"U": vel, "P": prs},
        time=2.0, step=3, precision=precision,
    )

    np_pts = (N + 1) ** 3
    wd = precision // 8
    assert os.path.getsize(fname) == 136 + 4 * n_elem + 7 * np_pts * wd * n_elem

    # The repartition package's own reader
    h = FldHeader(fname)
    assert (h.nx, h.nelo, h.rdcode, h.istep) == (N + 1, n_elem, "XUP", 3)
    assert h.time == 2.0 and h.wdsiz == wd
    np.testing.assert_array_equal(h.read_element_map(fname), gids + 1)
    np.testing.assert_array_equal(h.read_element_map(fname, 1, 3), gids[1:3] + 1)
    tol = 0 if precision == 64 else 1e-5
    np.testing.assert_allclose(_read_back(fname, "X"), coords, atol=tol)
    np.testing.assert_allclose(_read_back(fname, "U"), vel, atol=tol)
    np.testing.assert_allclose(_read_back(fname, "P")[..., 0], prs, atol=tol)

    # FldSource carries the element map as 0-based element ids
    elems, _ = FldSource(fname).read_elements(MPI.COMM_SELF)
    np.testing.assert_array_equal(elems.eids, gids)

    # Independent reader: pymech places record e at element gids[e].
    neksuite = pytest.importorskip("pymech.neksuite")
    ds = neksuite.readnek(fname)
    assert ds.nel == n_elem and abs(ds.time - 2.0) < 1e-12
    for e, g in enumerate(gids):
        el = ds.elem[g]
        # pymech arrays are (dim, nz, ny, nx); flatten back to x-fastest
        np.testing.assert_allclose(el.pos.reshape(3, -1).T, coords[e], atol=tol)
        np.testing.assert_allclose(el.vel.reshape(3, -1).T, vel[e], atol=tol)
        np.testing.assert_allclose(el.pres.reshape(-1), prs[e], atol=tol)


def test_rejects_bad_inputs(tmp_path):
    coords = _hex_elements(2, 1)
    f = str(tmp_path / "x0.f00001")
    with pytest.raises(ValueError, match="global element ids"):
        write_fld(MPI.COMM_SELF, f, coords, np.array([1, 2]))
    with pytest.raises(ValueError, match="unsupported field"):
        write_fld(MPI.COMM_SELF, f, coords, np.array([0, 1]), fields={"V": coords})
    with pytest.raises(ValueError, match="field U"):
        write_fld(MPI.COMM_SELF, f, coords, np.array([0, 1]), fields={"U": coords[:, :4]})


def _write_plugin_files(d, coords, gids, rank=0, size=1):
    tag = f"_rank_{rank}_size_{size}.bin"
    coords.reshape(-1, 3).astype(np.float64).tofile(os.path.join(d, "pos_node" + tag))
    np.asarray(gids, dtype=np.int64).tofile(os.path.join(d, "global_element_ids" + tag))


def test_sample_writer_restores_element_layout(tmp_path):
    """Two N=1 elements sharing a face: 16 element-local nodes, 12 unique.
    The reduced values must be scattered back so shared nodes agree and each
    element sees its own nodes in order."""
    N = 1
    coords = _hex_elements(2, N)  # element 1 is element 0 shifted by +1 in x
    full = coords.reshape(-1, 3)
    # unique nodes by coordinate (what the plugin's reduction does)
    uniq, inv = np.unique(np.round(full, 12), axis=0, return_inverse=True)
    inv = inv.ravel()
    assert uniq.shape[0] == 12
    values_reduced = _field(uniq)

    _write_plugin_files(str(tmp_path), coords, [1, 0])
    w = nek_io.NekSampleWriter.from_plugin_outputs(
        MPI.COMM_SELF, str(tmp_path), inv, uniq.shape[0], precision=64
    )
    assert w.N == N and w.n_points == 8

    elem = w.to_element_layout(values_reduced)
    np.testing.assert_allclose(elem, _field(coords), atol=1e-14)
    # shared face: element 0 x=1 nodes == element 1 x=0 nodes
    np.testing.assert_array_equal(elem[0, 1::2], elem[1, 0::2])

    # 2-feature model (u, v): w is written as zero
    fname = str(tmp_path / "s0.f00001")
    w.write(fname, values_reduced[:, :2])
    np.testing.assert_array_equal(FldHeader(fname).read_element_map(fname), [2, 1])
    u = _read_back(fname, "U")
    np.testing.assert_allclose(u[..., :2], _field(coords)[..., :2], atol=1e-14)
    assert np.all(u[..., 2] == 0)
    np.testing.assert_allclose(_read_back(fname, "X"), coords, atol=0)


def test_sample_writer_checks_inputs(tmp_path):
    coords = _hex_elements(2, 1)
    with pytest.raises(FileNotFoundError, match="global_element_ids"):
        nek_io.NekSampleWriter.from_plugin_outputs(
            MPI.COMM_SELF, str(tmp_path), np.zeros(16, int), 12
        )
    with pytest.raises(ValueError, match="one per graph node"):
        nek_io.NekSampleWriter(MPI.COMM_SELF, coords, [0, 1], np.zeros(15, int), 12)
    with pytest.raises(ValueError, match="past the rank"):
        nek_io.NekSampleWriter(MPI.COMM_SELF, coords, [0, 1], np.full(16, 12), 12)
    with pytest.raises(ValueError, match="multiple of the element count"):
        nek_io.NekSampleWriter(MPI.COMM_SELF, coords, [0, 1, 2], np.zeros(16, int), 12)
    w = nek_io.NekSampleWriter(MPI.COMM_SELF, coords, [0, 1], np.zeros(16, int), 12)
    with pytest.raises(ValueError, match="expected 12 rows"):
        w.to_element_layout(np.zeros((11, 3)))


def test_metafile(tmp_path):
    p = tmp_path / "dgn.nek5000"
    write_nek5000_metafile(str(p), "dgn", 4)
    assert p.read_text().splitlines() == [
        "filetemplate: dgn%01d.f%05d",
        "firsttimestep: 1",
        "numtimesteps: 4",
    ]
    assert fld_filename("out", "dgn", 3) == os.path.join("out", "dgn0.f00003")


needs_mpi = pytest.mark.skipif(
    shutil.which("mpiexec") is None or "PBS_JOBID" not in os.environ,
    reason="needs mpiexec inside a PBS job (compute node)",
)


def run_mpi_script(script, nranks, *args):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.dirname(HERE) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        ["mpiexec", "-n", str(nranks), sys.executable, os.path.join(HERE, script), *args],
        capture_output=True, text=True, env=env, timeout=300,
    )


@needs_mpi
def test_parallel_write_three_ranks(tmp_path):
    """Three ranks with uneven element counts and an interleaved global
    numbering write one file collectively; rank 0 checks it."""
    res = run_mpi_script("mpi_nek_io_check.py", 3, str(tmp_path / "p0.f00001"))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "NEK_IO_MPI_OK" in res.stdout, res.stdout + res.stderr
