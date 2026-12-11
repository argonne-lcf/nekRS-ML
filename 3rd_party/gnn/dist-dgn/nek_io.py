"""Write Dist-DGN samples as Nek5000 field files (``.f%05d``).

The files can be opened in ParaView/VisIt through a ``.nek5000`` metafile and
used as nekRS restart files (``startFrom = "dgn0.f00001"+U``).

File layout (Nek5000 ``mfo_*`` writer, single file, ``nfileo = 1``)::

    132-byte ASCII header
    float32 6.54321                 endianness tag
    int32[nelgt]                    1-based global element number of each record
    X block: per element  x[Np], y[Np], z[Np]
    U block: per element  u[Np], v[Np], w[Np]
    P block: per element  p[Np]                      (optional)

Inside an element the points follow the tensor-product GLL ordering with the
x index fastest, which is the element-local order of nekRS and of the gnn
plugin's ``e*Np + i`` node numbering.

Every rank writes its own elements with collective MPI-IO at offsets given by
an exclusive prefix sum of the element counts, so the cost per rank is
independent of the number of ranks. Element records are in rank order; the
element map makes the file independent of the partition.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

HEADER_BYTES = 132
ENDIAN_TAG = 6.54321


def gll_order_from_np(n_points: int) -> int:
    """Polynomial order N from the number of GLL points per hex element."""
    nq = int(round(n_points ** (1.0 / 3.0)))
    if nq**3 != n_points:
        raise ValueError(f"Np={n_points} is not a cube; only 3D hex meshes are supported")
    return nq - 1


def nek_header(
    wdsize: int,
    nx: int,
    nelo: int,
    nelgt: int,
    time: float,
    step: int,
    rdcode: str,
) -> bytes:
    """Nek5000 header (``mfo_write_hdr``)::

    '#std',1x,i1,1x,i2,1x,i2,1x,i2,1x,i10,1x,i10,1x,e20.13,1x,i9,1x,i6,1x,i6,1x,10a
    """
    # Fortran e20.13 writes 0.1234567890123E+01; Python's 'e' gives 1.2345E+00.
    # Both parse as the same float, and Nek5000/pymech/VisIt read the value
    # with a list-directed read, so the Python format is fine.
    hdr = (
        f"#std {wdsize:1d} {nx:2d} {nx:2d} {nx:2d} {nelo:10d} {nelgt:10d} "
        f"{time:20.13E} {step:9d} {0:6d} {1:6d} {rdcode:<10s}"
    )
    if len(hdr) > HEADER_BYTES:
        raise ValueError("Nek5000 header too long")
    return hdr.ljust(HEADER_BYTES).encode("ascii")


def write_nek_field(
    comm,
    filename: str,
    coords: np.ndarray,
    velocity: np.ndarray,
    global_element_ids: np.ndarray,
    time: float = 0.0,
    step: int = 0,
    precision: int = 32,
    pressure: Optional[np.ndarray] = None,
) -> None:
    """Collectively write one Nek5000 field file.

    Args:
        comm: mpi4py communicator; every rank must call this.
        filename: output path (e.g. ``dgn0.f00001``).
        coords: (n_elem_local, Np, 3) node coordinates.
        velocity: (n_elem_local, Np, 3) velocity.
        global_element_ids: (n_elem_local,) 0-based global element ids.
        time, step: written to the header.
        precision: 32 or 64 (bits per value).
        pressure: optional (n_elem_local, Np) pressure.
    """
    from mpi4py import MPI

    if precision not in (32, 64):
        raise ValueError("precision must be 32 or 64")
    dtype = np.float32 if precision == 32 else np.float64
    wdsize = precision // 8

    n_elem = int(global_element_ids.shape[0])
    if coords.shape[0] != n_elem or velocity.shape[0] != n_elem:
        raise ValueError("coords/velocity/global_element_ids disagree on the element count")
    if coords.ndim != 3 or coords.shape[2] != 3 or velocity.shape != coords.shape:
        raise ValueError("coords and velocity must have shape (n_elem, Np, 3)")
    n_points = coords.shape[1]
    nx = gll_order_from_np(n_points) + 1

    counts = np.array([n_elem], dtype=np.int64)
    nelgt = np.zeros(1, dtype=np.int64)
    comm.Allreduce(counts, nelgt, op=MPI.SUM)
    nelgt = int(nelgt[0])
    elem_offset = np.zeros(1, dtype=np.int64)
    comm.Exscan(counts, elem_offset, op=MPI.SUM)
    elem_offset = int(elem_offset[0]) if comm.Get_rank() > 0 else 0

    # Element map must be a permutation of 0..nelgt-1.
    gids = np.asarray(global_element_ids, dtype=np.int64)
    gmin = np.array([gids.min() if n_elem else nelgt], dtype=np.int64)
    gmax = np.array([gids.max() if n_elem else -1], dtype=np.int64)
    comm.Allreduce(MPI.IN_PLACE, gmin, op=MPI.MIN)
    comm.Allreduce(MPI.IN_PLACE, gmax, op=MPI.MAX)
    if gmin[0] != 0 or gmax[0] != nelgt - 1:
        raise ValueError(
            f"global element ids span [{gmin[0]}, {gmax[0]}], expected [0, {nelgt - 1}]"
        )

    rdcode = "XU" + ("P" if pressure is not None else "")

    # (n_elem, Np, 3) -> (n_elem, 3, Np): component-major inside each element.
    xyz = np.ascontiguousarray(np.transpose(coords, (0, 2, 1)), dtype=dtype)
    uvw = np.ascontiguousarray(np.transpose(velocity, (0, 2, 1)), dtype=dtype)
    emap = (gids + 1).astype(np.int32)

    vec_elem_bytes = 3 * n_points * wdsize
    off_map = HEADER_BYTES + 4
    off_x = off_map + 4 * nelgt
    off_u = off_x + vec_elem_bytes * nelgt
    off_p = off_u + vec_elem_bytes * nelgt

    if comm.Get_rank() == 0:
        d = os.path.dirname(os.path.abspath(filename))
        os.makedirs(d, exist_ok=True)
    comm.Barrier()

    amode = MPI.MODE_WRONLY | MPI.MODE_CREATE
    fh = MPI.File.Open(comm, filename, amode)
    try:
        fh.Set_size(0)  # truncate if the file already exists
        if comm.Get_rank() == 0:
            fh.Write_at(
                0, nek_header(wdsize, nx, nelgt, nelgt, time, step, rdcode)
            )
            fh.Write_at(HEADER_BYTES, np.array([ENDIAN_TAG], dtype=np.float32))
        fh.Write_at_all(off_map + 4 * elem_offset, emap)
        fh.Write_at_all(off_x + vec_elem_bytes * elem_offset, xyz)
        fh.Write_at_all(off_u + vec_elem_bytes * elem_offset, uvw)
        if pressure is not None:
            p = np.ascontiguousarray(pressure.reshape(n_elem, n_points), dtype=dtype)
            fh.Write_at_all(off_p + n_points * wdsize * elem_offset, p)
    finally:
        fh.Close()


def write_nek5000_metafile(path: str, prefix: str, n_steps: int, first: int = 1) -> None:
    """``.nek5000`` metafile listing ``<prefix>0.f%05d`` for ParaView/VisIt."""
    d = os.path.dirname(os.path.abspath(path))
    with open(path, "w") as f:
        f.write(f"filetemplate: {os.path.relpath(os.path.join(d, prefix), d)}%01d.f%05d\n")
        f.write(f"firsttimestep: {first}\n")
        f.write(f"numtimesteps: {n_steps}\n")


def nek_field_filename(directory: str, prefix: str, index: int) -> str:
    """Nek5000 naming: ``<prefix>0.f<index:05d>`` (the 0 is the file-id digit)."""
    return os.path.join(directory, f"{prefix}0.f{index:05d}")


def read_nek_field(filename: str):
    """Minimal serial reader for files written by :func:`write_nek_field`.

    Returns a dict with ``header`` (str), ``emap`` (0-based int64),
    ``coords``/``velocity`` (nelgt, Np, 3) and ``pressure`` (nelgt, Np) or None,
    in file record order.
    """
    with open(filename, "rb") as f:
        header = f.read(HEADER_BYTES).decode("ascii")
        tok = header.split()
        wdsize, nx, nelgt = int(tok[1]), int(tok[2]), int(tok[6])
        rdcode = header[83:93].strip()
        tag = np.frombuffer(f.read(4), dtype=np.float32)[0]
        if abs(tag - ENDIAN_TAG) > 1e-5:
            raise ValueError("unexpected endian tag (byte-swapped file?)")
        emap = np.frombuffer(f.read(4 * nelgt), dtype=np.int32).astype(np.int64) - 1
        dtype = np.float32 if wdsize == 4 else np.float64
        n_points = nx**3

        def vec():
            a = np.frombuffer(f.read(3 * n_points * nelgt * wdsize), dtype=dtype)
            return a.reshape(nelgt, 3, n_points).transpose(0, 2, 1)

        coords = vec() if "X" in rdcode else None
        velocity = vec() if "U" in rdcode else None
        pressure = None
        if "P" in rdcode:
            pressure = np.frombuffer(f.read(n_points * nelgt * wdsize), dtype=dtype).reshape(
                nelgt, n_points
            )
    return {
        "header": header,
        "emap": emap,
        "coords": coords,
        "velocity": velocity,
        "pressure": pressure,
        "N": nx - 1,
    }


class NekSampleWriter:
    """Maps reduced-graph samples back to element order and writes them.

    The gnn plugin numbers graph nodes ``e*Np + i`` (rank-local element ``e``,
    GLL point ``i``). The trainer's ``idx_reduced2full`` maps every one of
    those nodes to its row in the rank's reduced graph, whose first
    ``n_nodes_local`` rows are exactly the rows the sampler returns, so

        field_full = pred[:n_nodes_local][idx_reduced2full]

    restores the element-local layout without a halo exchange. Nodes shared
    by several elements get the same value, which keeps the field C0 within
    a rank.
    """

    def __init__(
        self,
        comm,
        gnn_outputs_path: str,
        idx_reduced2full: np.ndarray,
        n_nodes_local: int,
        precision: int = 32,
    ):
        rank, size = comm.Get_rank(), comm.Get_size()
        tag = f"_rank_{rank}_size_{size}.bin"
        gid_path = os.path.join(gnn_outputs_path, "global_element_ids" + tag)
        if not os.path.exists(gid_path):
            raise FileNotFoundError(
                f"{gid_path} not found: regenerate gnn_outputs with a nekRS build "
                "whose gnn plugin writes global_element_ids"
            )
        self.comm = comm
        self.precision = precision
        self.global_element_ids = np.fromfile(gid_path, dtype=np.int64)
        n_elem = self.global_element_ids.shape[0]

        # Coordinates in float64 straight from the plugin, independent of the
        # model dtype (pos_orig is rounded to it).
        pos = np.fromfile(os.path.join(gnn_outputs_path, "pos_node" + tag), dtype=np.float64)
        pos = pos.reshape(-1, 3)
        if pos.shape[0] % n_elem != 0:
            raise ValueError("pos_node rows are not a multiple of the element count")
        self.n_points = pos.shape[0] // n_elem
        self.N = gll_order_from_np(self.n_points)
        self.coords = pos.reshape(n_elem, self.n_points, 3)

        self.idx_reduced2full = np.asarray(idx_reduced2full, dtype=np.int64)
        if self.idx_reduced2full.shape[0] != pos.shape[0]:
            raise ValueError(
                f"idx_reduced2full has {self.idx_reduced2full.shape[0]} entries, "
                f"expected one per plugin node ({pos.shape[0]})"
            )
        if self.idx_reduced2full.size and self.idx_reduced2full.max() >= n_nodes_local:
            raise ValueError("idx_reduced2full points past the rank's reduced nodes")
        self.n_nodes_local = int(n_nodes_local)

    def to_element_layout(self, values: np.ndarray) -> np.ndarray:
        """(n_nodes_local, F) reduced values -> (n_elem, Np, F)."""
        values = np.asarray(values)
        if values.shape[0] != self.n_nodes_local:
            raise ValueError(
                f"expected {self.n_nodes_local} rows (owned reduced nodes), got {values.shape[0]}"
            )
        full = values[self.idx_reduced2full]
        return full.reshape(self.coords.shape[0], self.n_points, -1)

    def write(
        self,
        filename: str,
        values: np.ndarray,
        time: float = 0.0,
        step: int = 0,
    ) -> None:
        """Write the first (up to) three features as velocity; missing
        components (e.g. w for a 2D-trained model) are written as zero."""
        elem = self.to_element_layout(values)
        n_feat = elem.shape[2]
        vel = np.zeros(self.coords.shape, dtype=np.float64)
        vel[:, :, : min(3, n_feat)] = elem[:, :, : min(3, n_feat)]
        write_nek_field(
            self.comm,
            filename,
            self.coords,
            vel,
            self.global_element_ids,
            time=time,
            step=step,
            precision=self.precision,
        )
