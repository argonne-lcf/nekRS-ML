"""Read nekRS/Nek5000 .f field files as a graph + data source.

Format (verified against 3rd_party/nek5000/core/prepost.f mfo_write_hdr and
ic.f parse_std_hdr / mfi_getv):
- bytes 0-131: ASCII header
  '#std wdsiz nx ny nz nelo nelgo time istep fid0 nfileo rdcode p0th ifpm'
- bytes 132-135: float32 6.54321 endianness probe
- bytes 136 .. 136+4*nelo: int32 global element id per element (file order)
- field data from offs = 136+4*nelo, fields in rdcode order (X, U, P, T,
  S..): per element, components interleaved: [c0(nxyz), c1(nxyz), ...],
  elements in map order, wdsiz = 4 or 8.

write_fld is the inverse: a collective MPI-IO writer for model outputs (e.g.
Dist-DGN samples), readable by ParaView/VisIt through a .nek5000 metafile
and by nekRS as a restart file (startFrom = "dgn0.f00001"+U+time=0).

The graph is reconstructed from the mesh record (X): nodes are the GLL
points in the file's element order (lattice index i + j*nq + k*nq^2, i
fastest -- the same convention as the gnn plugin); global ids are assigned
by distributed coordinate coincidence matching (rendezvous hash over
quantized coordinates). Any consistent numbering of the coincidence classes
is valid downstream, since consumers only ever compare gids for equality.
"""

import os

import numpy as np

from .element_data import LocalElements
from .mpiutil import alltoallv, alltoallv_2d
from .redistribute import Routing
from .templates import stencil_template


class FldHeader:
    def __init__(self, path):
        with open(path, "rb") as f:
            hdr = f.read(132).decode("ascii", errors="replace").split()
            probe = np.frombuffer(f.read(4), dtype=np.float32)[0]
        assert hdr[0] == "#std", f"not a std .f file: {path}"
        self.wdsiz = int(hdr[1])
        self.nx, self.ny, self.nz = int(hdr[2]), int(hdr[3]), int(hdr[4])
        self.nelo = int(hdr[5])
        self.nelgo = int(hdr[6])
        self.time = float(hdr[7])
        self.istep = int(hdr[8])
        self.rdcode = hdr[11]
        self.swap = not np.isclose(probe, 6.54321, atol=1e-4)
        if self.swap:
            probe2 = probe.byteswap()
            assert np.isclose(probe2, 6.54321, atol=1e-4), (
                f"cannot determine endianness of {path}"
            )
        assert self.nelo == self.nelgo, (
            "multi-file .f sets are not supported (nekRS writes single files)"
        )
        self.nxyz = self.nx * self.ny * self.nz
        self.data_start = 136 + 4 * self.nelo

        # (code, ncomp) in file order
        self.fields = []
        code = self.rdcode.upper()
        i = 0
        while i < len(code):
            c = code[i]
            if c == "X":
                self.fields.append(("X", 3))
            elif c == "U":
                self.fields.append(("U", 3))
            elif c == "P":
                self.fields.append(("P", 1))
            elif c == "T":
                self.fields.append(("T", 1))
            elif c == "S":
                ns = int(code[i + 1 : i + 3])
                for s in range(ns):
                    self.fields.append((f"S{s:02d}", 1))
                i += 2
            i += 1

    def field_offset_bytes(self, name):
        off = self.data_start
        for code, ncomp in self.fields:
            if code == name:
                return off, ncomp
            off += self.nelo * ncomp * self.nxyz * self.wdsiz
        raise KeyError(f"field {name} not in rdcode {self.rdcode}")

    def read_field(self, path, name, e0, e1):
        """Elements [e0, e1) of a field -> ((e1-e0)*nxyz, ncomp) float64."""
        off, ncomp = self.field_offset_bytes(name)
        dtype = np.float32 if self.wdsiz == 4 else np.float64
        nel = e1 - e0
        raw = np.fromfile(
            path,
            dtype=dtype,
            count=nel * ncomp * self.nxyz,
            offset=off + e0 * ncomp * self.nxyz * self.wdsiz,
        )
        if self.swap:
            raw = raw.byteswap()
        arr = raw.reshape(nel, ncomp, self.nxyz).transpose(0, 2, 1)
        return np.ascontiguousarray(
            arr.reshape(nel * self.nxyz, ncomp), dtype=np.float64
        )

    def read_element_map(self, path, e0=0, e1=None):
        """1-based global element numbers of file records [e0, e1)."""
        e1 = self.nelo if e1 is None else e1
        m = np.fromfile(
            path, dtype=np.int32, count=e1 - e0, offset=136 + 4 * e0
        )
        return m.byteswap() if self.swap else m


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

HEADER_BYTES = 132
ENDIAN_TAG = 6.54321

# rdcode order of the records write_fld supports, with component counts
_WRITE_FIELDS = (("U", 3), ("P", 1), ("T", 1))


def gll_points_1d(np_pts):
    """Points per direction nq from the GLL points per hex element."""
    nq = int(round(np_pts ** (1.0 / 3.0)))
    if nq**3 != np_pts:
        raise ValueError(
            f"Np={np_pts} is not a cube; only 3D hex meshes are supported"
        )
    return nq


def fld_header(wdsiz, nq, nelo, nelgt, time, step, rdcode):
    """132-byte header in Nek5000's mfo_write_hdr layout::

    '#std',1x,i1,1x,i2,1x,i2,1x,i2,1x,i10,1x,i10,1x,e20.13,1x,i9,1x,i6,1x,i6,1x,10a

    Readers (Nek5000 parse_std_hdr, FldHeader, pymech, VisIt) tokenize it,
    so Python's E format for the time is equivalent to Fortran's e20.13.
    """
    hdr = (
        f"#std {wdsiz:1d} {nq:2d} {nq:2d} {nq:2d} {nelo:10d} {nelgt:10d} "
        f"{time:20.13E} {step:9d} {0:6d} {1:6d} {rdcode:<10s}"
    )
    if len(hdr) > HEADER_BYTES:
        raise ValueError("Nek5000 header too long")
    return hdr.ljust(HEADER_BYTES).encode("ascii")


def fld_filename(directory, prefix, index):
    """Nek5000 naming <prefix>0.f<index:05d> (the 0 is the file-id digit)."""
    return os.path.join(directory, f"{prefix}0.f{index:05d}")


def write_nek5000_metafile(path, prefix, n_steps, first=1):
    """.nek5000 metafile listing <prefix>0.f%05d for ParaView/VisIt."""
    with open(path, "w") as f:
        f.write(f"filetemplate: {prefix}%01d.f%05d\n")
        f.write(f"firsttimestep: {first}\n")
        f.write(f"numtimesteps: {n_steps}\n")



def read_nek5000_metafile(path):
    """Field files a .nek5000 metafile lists, in step order.

    nekRS writes <case>.nek5000 next to its checkpoints::

        filetemplate: <case>%01d.f%05d
        firsttimestep: 0
        numtimesteps: <n>

    Relative templates are resolved against the metafile's directory.
    """
    keys = {}
    with open(path) as f:
        for line in f:
            if ":" in line:
                k, v = line.split(":", 1)
                keys[k.strip().lower()] = v.strip()
    try:
        template = keys["filetemplate"]
        first = int(keys.get("firsttimestep", 0))
        n = int(keys["numtimesteps"])
    except KeyError as e:
        raise ValueError(f"{path}: not a .nek5000 metafile (missing {e})")
    base = os.path.dirname(os.path.abspath(path))
    if not os.path.isabs(template):
        template = os.path.join(base, template)
    return [template % (0, step) for step in range(first, first + n)]


def _block_lo(h, n, size):
    """First item of block h when n items are block-distributed."""
    return -(-h * n // size)


class FldPartitionReader:
    """Read .f node fields straight into an existing element partition.

    The target partition is given by the 0-based nekRS global element id of
    each local element (gnn plugin global_element_ids, or
    Repartitioner.element_ids), in local element order. The .f files of a
    run store elements in writer order with a map of their global ids, so
    each rank reads one contiguous block of file records and the records
    are routed to the ranks that own them. The routing is a rendezvous on
    the element id (one alltoallv each way), built once from the first
    file's element map and reused for every file with the same map, so the
    per-file cost is one contiguous read and one alltoallv.

    read() returns (n_local_elements * Np, ncomp) float64 node data in
    local element order, element-major -- the layout of the graph nodes.
    """

    def __init__(self, comm, element_ids, np_pts, fld_path):
        self.comm = comm
        self.element_ids = np.ascontiguousarray(element_ids, dtype=np.int64)
        self.Np = int(np_pts)
        self.routing = None
        self.rec_map = None
        self._build(fld_path)

    def _build(self, fld_path):
        comm = self.comm
        rank, size = comm.Get_rank(), comm.Get_size()
        hdr = FldHeader(fld_path)
        if hdr.nxyz != self.Np:
            raise ValueError(
                f"{fld_path} has {hdr.nxyz} points per element, the graph "
                f"has {self.Np}: the .f files must be written at the graph's "
                "polynomial order (gnnPolynomialOrder = polynomialOrder)"
            )
        nel = hdr.nelo
        self.n_elements_total = nel
        n_owned = comm.allreduce(int(self.element_ids.size))
        if n_owned != nel:
            raise ValueError(
                f"{fld_path} has {nel} elements, the graph has {n_owned}"
            )
        own = self.element_ids
        bad = bool(own.size) and bool(own.min() < 0 or own.max() >= nel)
        if comm.allreduce(int(bad)):  # collective: every rank raises
            raise ValueError("graph element ids out of range of the .f file")

        r0, r1 = rank * nel // size, (rank + 1) * nel // size
        self.rec_range = (r0, r1)
        self.rec_map = hdr.read_element_map(fld_path, r0, r1).astype(np.int64)
        rec = self.rec_map - 1

        def home(e):
            return (e * size) // nel

        lo = _block_lo(rank, nel, size)
        n_home = _block_lo(rank + 1, nel, size) - lo

        def to_home(eids, payload):
            h = home(eids)
            order = np.argsort(h, kind="stable")
            sc = np.bincount(h, minlength=size).astype(np.int64)
            rc = np.empty(size, dtype=np.int64)
            comm.Alltoall(sc, rc)
            out = [alltoallv(a[order], sc, rc, comm) for a in (eids, payload)]
            return order, sc, rc, out[0], out[1]

        # owners -> home: who holds each element, and where
        _, _, rc, e_own, i_own = to_home(own, np.arange(own.size, dtype=np.int64))
        k = e_own - lo
        owner_rank = np.full(n_home, -1, dtype=np.int64)
        owner_idx = np.full(n_home, -1, dtype=np.int64)
        owner_rank[k] = np.repeat(np.arange(size, dtype=np.int64), rc)
        owner_idx[k] = i_own
        ok = np.bincount(k, minlength=n_home)
        if comm.allreduce(int((ok != 1).sum())) != 0:
            raise ValueError("graph element ids are not a permutation")

        # readers -> home -> readers: destination of each file record
        order, sc, rc, e_rec, _ = to_home(rec, np.zeros(rec.size, dtype=np.int64))
        k = e_rec - lo
        dest_r = alltoallv(owner_rank[k], rc, sc, comm)
        dest_i = alltoallv(owner_idx[k], rc, sc, comm)
        dest_rank = np.empty(rec.size, dtype=np.int64)
        dest_idx = np.empty(rec.size, dtype=np.int64)
        dest_rank[order] = dest_r
        dest_idx[order] = dest_i

        send_order = np.argsort(dest_rank, kind="stable")
        scounts = np.bincount(dest_rank, minlength=size).astype(np.int64)
        rcounts = np.empty(size, dtype=np.int64)
        comm.Alltoall(scounts, rcounts)
        recv_idx = alltoallv(dest_idx[send_order], scounts, rcounts, comm)
        recv_order = np.argsort(recv_idx, kind="stable")
        assert np.array_equal(
            recv_idx[recv_order], np.arange(own.size, dtype=np.int64)
        ), "fld routing did not deliver every local element exactly once"
        self.routing = Routing(
            Np=self.Np,
            send_order=send_order,
            scounts=scounts,
            rcounts=rcounts,
            recv_order=recv_order,
        )

    def has_field(self, path, name):
        return any(code == name for code, _ in FldHeader(path).fields)

    def read(self, path, name="U"):
        """Field name of .f file path in this rank's element layout."""
        hdr = FldHeader(path)
        r0, r1 = self.rec_range
        if hdr.nxyz != self.Np or hdr.nelo != self.n_elements_total:
            raise ValueError(f"{path} does not match the mesh of the run")
        same = np.array_equal(hdr.read_element_map(path, r0, r1), self.rec_map)
        if not self.comm.allreduce(bool(same), op=_mpi_land()):
            # another writer partition (e.g. a restart at another rank
            # count): rebuild the routing from this file's map
            self._build(path)
        local = hdr.read_field(path, name, r0, r1)
        return self.routing.route_node_array(local, self.comm)


def write_fld(
    comm,
    filename,
    coords,
    element_ids,
    fields=None,
    time=0.0,
    step=0,
    precision=32,
):
    """Collectively write one single-file Nek5000 field file.

    Every rank passes its own elements, in any order and any partition:
    records are written in rank order at offsets from an exclusive scan of
    the element counts (one Exscan, then one collective write per record
    type), and the element map makes the file partition-independent.

    Args:
        comm: mpi4py communicator; every rank must call this.
        coords: (n_elem_local, Np, 3) GLL coordinates (lattice order, x
            fastest -- the gnn plugin's element-local node order).
        element_ids: (n_elem_local,) 0-based global element ids. Over all
            ranks they must be a permutation of 0..nelgt-1.
        fields: dict with any of "U" (n_elem_local, Np, 3), "P" and "T"
            (n_elem_local, Np). Written in the rdcode order X U P T.
        time, step: header values. ParaView orders a .nek5000 series by
            time, so give each file a distinct one.
        precision: 32 or 64 bits per value.
    """
    from mpi4py import MPI

    if precision not in (32, 64):
        raise ValueError("precision must be 32 or 64")
    dtype = np.float32 if precision == 32 else np.float64
    wdsiz = precision // 8
    fields = dict(fields or {})
    unknown = set(fields) - {c for c, _ in _WRITE_FIELDS}
    if unknown:
        raise ValueError(f"unsupported field records {sorted(unknown)}")

    coords = np.asarray(coords)
    eids = np.asarray(element_ids, dtype=np.int64).reshape(-1)
    n_elem = eids.shape[0]
    if coords.ndim != 3 or coords.shape[0] != n_elem or coords.shape[2] != 3:
        raise ValueError("coords must have shape (n_elem_local, Np, 3)")
    np_pts = coords.shape[1]
    nq = gll_points_1d(np_pts)

    records = [("X", 3, coords)]
    for code, ncomp in _WRITE_FIELDS:
        if code in fields:
            arr = np.asarray(fields[code])
            want = (n_elem, np_pts, ncomp) if ncomp > 1 else (n_elem, np_pts)
            if arr.shape != want:
                raise ValueError(
                    f"field {code} has shape {arr.shape}, expected {want}"
                )
            records.append((code, ncomp, arr.reshape(n_elem, np_pts, ncomp)))
    rdcode = "".join(code for code, _, _ in records)

    count = np.array([n_elem], dtype=np.int64)
    nelgt = np.zeros(1, dtype=np.int64)
    comm.Allreduce(count, nelgt, op=MPI.SUM)
    nelgt = int(nelgt[0])
    e_off = np.zeros(1, dtype=np.int64)
    comm.Exscan(count, e_off, op=MPI.SUM)
    e_off = int(e_off[0]) if comm.Get_rank() > 0 else 0

    # The map must be a permutation of 0..nelgt-1; min/max plus the total
    # count is a cheap necessary check that catches stale or mixed-up ids.
    lim = np.array(
        [eids.min() if n_elem else nelgt, -(eids.max() if n_elem else -1)],
        dtype=np.int64,
    )
    comm.Allreduce(MPI.IN_PLACE, lim, op=MPI.MIN)
    if lim[0] != 0 or -lim[1] != nelgt - 1:
        raise ValueError(
            f"global element ids span [{lim[0]}, {-lim[1]}], "
            f"expected [0, {nelgt - 1}]"
        )

    if comm.Get_rank() == 0:
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
    comm.Barrier()

    fh = MPI.File.Open(comm, filename, MPI.MODE_WRONLY | MPI.MODE_CREATE)
    try:
        fh.Set_size(0)  # truncate an existing file
        if comm.Get_rank() == 0:
            fh.Write_at(
                0, fld_header(wdsiz, nq, nelgt, nelgt, time, step, rdcode)
            )
            fh.Write_at(
                HEADER_BYTES, np.array([ENDIAN_TAG], dtype=np.float32)
            )
        off = HEADER_BYTES + 4
        fh.Write_at_all(off + 4 * e_off, (eids + 1).astype(np.int32))
        off += 4 * nelgt
        for _, ncomp, arr in records:
            # (n, Np, ncomp) -> (n, ncomp, Np): component-major per element
            blk = np.ascontiguousarray(np.transpose(arr, (0, 2, 1)), dtype=dtype)
            elem_bytes = ncomp * np_pts * wdsiz
            fh.Write_at_all(off + elem_bytes * e_off, blk)
            off += elem_bytes * nelgt
    finally:
        fh.Close()


def _mpi_min():
    from mpi4py import MPI

    return MPI.MIN


def _mpi_land():
    from mpi4py import MPI

    return MPI.LAND


def _mpi_max():
    from mpi4py import MPI

    return MPI.MAX


def _min_gll_spacing(pos, template, np_pts, comm):
    ne = pos.shape[0] // np_pts
    if ne == 0:
        local = np.inf
    else:
        offs = np.arange(ne, dtype=np.int64) * np_pts
        ei = (template[None, :, :] + offs[:, None, None]).reshape(-1, 2)
        d = np.linalg.norm(pos[ei[:, 0]] - pos[ei[:, 1]], axis=1)
        local = float(d.min())
    return comm.allreduce(local, op=min)


def assign_gids(
    pos, template, np_pts, comm, bin_factor=4.0, periodic=(False,) * 3
):
    """Assign positive int64 gids to coincidence classes of coordinates.

    Quantizes coordinates to bins of size (min GLL spacing / bin_factor):
    coincident copies (equal up to roundoff) fall in the same bin, distinct
    GLL points never do. Bin keys are rendezvous-hashed; each home rank
    numbers its unique keys with a global exclusive scan.

    periodic: per-axis flags. On a periodic axis, nodes sitting on the
    domain max face are folded onto the min face before quantization, so
    periodic images join the same coincidence class -- matching the
    topology-aware global numbering nekRS builds from periodic BCs. (This is
    what makes coordinate-only .f reconstruction equivalent to
    mesh->globalIds for periodic boxes.)
    """
    size = comm.Get_size()
    h = _min_gll_spacing(pos, template, np_pts, comm) / bin_factor

    if any(periodic):
        pos = pos.copy()
        lo = np.empty(3)
        hi = np.empty(3)
        comm.Allreduce(pos.min(axis=0), lo, op=_mpi_min())
        comm.Allreduce(pos.max(axis=0), hi, op=_mpi_max())
        for ax in range(3):
            if periodic[ax]:
                on_max = np.abs(pos[:, ax] - hi[ax]) < h
                pos[on_max, ax] = lo[ax]

    key = np.round(pos / h).astype(np.int64)  # (n, 3)

    hashed = (
        key[:, 0] * np.int64(73856093)
        ^ key[:, 1] * np.int64(19349663)
        ^ key[:, 2] * np.int64(83492791)
    )
    home = (hashed % size + size) % size

    order = np.argsort(home, kind="stable")
    scounts = np.bincount(home, minlength=size).astype(np.int64)
    rcounts = np.empty(size, dtype=np.int64)
    comm.Alltoall(scounts, rcounts)
    recv = alltoallv_2d(key[order], scounts, rcounts, comm)

    uniq, inverse = np.unique(recv, axis=0, return_inverse=True)
    n_uniq = np.int64(uniq.shape[0])
    offset = np.zeros_like(n_uniq)
    comm.Exscan(n_uniq, offset)
    gid_back = alltoallv(
        1 + offset + inverse.astype(np.int64), rcounts, scounts, comm
    )
    gids = np.empty(pos.shape[0], dtype=np.int64)
    gids[order] = gid_back
    return gids


class FldSource:
    """Graph + field source built from one or more .f files.

    mesh_file: the .f file containing the mesh (rdcode with X); usually the
    first checkpoint. All files must share nx and element count/order.
    """

    def __init__(self, mesh_file, periodic=(False,) * 3):
        self.mesh_file = mesh_file
        self.periodic = periodic
        self.hdr = FldHeader(mesh_file)
        self.Np = self.hdr.nxyz
        assert self.hdr.nx == self.hdr.ny == self.hdr.nz, (
            "only hex elements with equal order per direction are supported"
        )
        self.nq = self.hdr.nx
        self.n_elements_total = self.hdr.nelo
        self.src_size = None  # not partition-based

    def my_ordinal_range(self, comm):
        rank, size = comm.Get_rank(), comm.Get_size()
        n = self.n_elements_total
        return rank * n // size, (rank + 1) * n // size

    def read_elements(self, comm):
        o0, o1 = self.my_ordinal_range(comm)
        pos = self.hdr.read_field(self.mesh_file, "X", o0, o1)
        template = stencil_template(self.nq)
        gids = assign_gids(pos, template, self.Np, comm, periodic=self.periodic)
        eids = self.hdr.read_element_map(self.mesh_file, o0, o1)
        elems = LocalElements(
            Np=self.Np,
            ordinals=np.arange(o0, o1, dtype=np.int64),
            pos=pos,
            gids=gids,
            eids=eids.astype(np.int64) - 1,
        )
        return elems, template

    def read_node_field(self, comm, spec, ncols=None, dtype=np.float64):
        """spec: (path, field_name) of a .f file field, e.g. (f, "U")."""
        path, name = spec
        hdr = FldHeader(path)
        assert hdr.nxyz == self.Np and hdr.nelo == self.n_elements_total, (
            f"{path} is not compatible with the mesh file"
        )
        o0, o1 = self.my_ordinal_range(comm)
        return hdr.read_field(path, name, o0, o1).astype(dtype, copy=False)
