"""Write Dist-DGN samples as Nek5000 field files (``.f%05d``).

The files open in ParaView/VisIt through a ``.nek5000`` metafile and serve as
nekRS restart files (``startFrom = "dgn0.f00001"+U+time=0``). The file format
and the collective writer live in the shared repartition package
(``repartition.fld.write_fld``); this module only maps a sample from the
trainer's reduced graph back to whole elements.
"""

from __future__ import annotations

import os
import sys

import numpy as np

_GNN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _GNN_DIR not in sys.path:
    sys.path.insert(0, _GNN_DIR)

from repartition.fld import (  # noqa: E402
    fld_filename,
    gll_points_1d,
    write_fld,
    write_nek5000_metafile,
)

__all__ = [
    "NekSampleWriter",
    "fld_filename",
    "write_fld",
    "write_nek5000_metafile",
]


def _plugin_element_data(gnn_outputs_path: str, rank: int, size: int):
    """Element ids and float64 coordinates of this rank's plugin outputs."""
    tag = f"_rank_{rank}_size_{size}.bin"
    gid_path = os.path.join(gnn_outputs_path, "global_element_ids" + tag)
    if not os.path.exists(gid_path):
        raise FileNotFoundError(
            f"{gid_path} not found: regenerate gnn_outputs with a nekRS build "
            "whose gnn plugin writes global_element_ids"
        )
    eids = np.fromfile(gid_path, dtype=np.int64)
    pos = np.fromfile(
        os.path.join(gnn_outputs_path, "pos_node" + tag), dtype=np.float64
    ).reshape(-1, 3)
    return eids, pos


class NekSampleWriter:
    """Maps reduced-graph samples back to element order and writes them.

    Graph nodes are numbered ``e*Np + i`` (local element ``e``, GLL point
    ``i``), both for the plugin's own partition and for a repartitioned
    graph. The trainer's ``idx_reduced2full`` maps every one of those nodes
    to its row in the rank's reduced graph, whose first ``n_nodes_local``
    rows are the rows the sampler returns, so

        field_full = pred[:n_nodes_local][idx_reduced2full]

    restores the element-local layout without a halo exchange. Nodes shared
    by several elements get the same value, which keeps the field C0.

    Args:
        coords: (n_elem * Np, 3) float64 node coordinates, element-major.
        element_ids: (n_elem,) 0-based global element ids.
    """

    def __init__(
        self,
        comm,
        coords: np.ndarray,
        element_ids: np.ndarray,
        idx_reduced2full: np.ndarray,
        n_nodes_local: int,
        precision: int = 32,
    ):
        self.comm = comm
        self.precision = precision
        self.element_ids = np.asarray(element_ids, dtype=np.int64).reshape(-1)
        n_elem = self.element_ids.shape[0]
        coords = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
        if n_elem == 0 or coords.shape[0] % n_elem:
            raise ValueError(
                "coordinate rows are not a multiple of the element count"
            )
        self.n_points = coords.shape[0] // n_elem
        self.N = gll_points_1d(self.n_points) - 1
        self.coords = coords.reshape(n_elem, self.n_points, 3)

        self.idx_reduced2full = np.asarray(idx_reduced2full, dtype=np.int64)
        if self.idx_reduced2full.shape[0] != coords.shape[0]:
            raise ValueError(
                f"idx_reduced2full has {self.idx_reduced2full.shape[0]} "
                f"entries, expected one per graph node ({coords.shape[0]})"
            )
        if (
            self.idx_reduced2full.size
            and self.idx_reduced2full.max() >= n_nodes_local
        ):
            raise ValueError(
                "idx_reduced2full points past the rank's reduced nodes"
            )
        self.n_nodes_local = int(n_nodes_local)

    @classmethod
    def from_plugin_outputs(
        cls,
        comm,
        gnn_outputs_path,
        idx_reduced2full,
        n_nodes_local,
        precision=32,
    ):
        """For a graph read natively from gnn_outputs at this rank count."""
        eids, pos = _plugin_element_data(
            gnn_outputs_path, comm.Get_rank(), comm.Get_size()
        )
        return cls(comm, pos, eids, idx_reduced2full, n_nodes_local, precision)

    @classmethod
    def from_trainer(cls, trainer, comm, precision: int = 32):
        """Element data of the trainer's graph, native or repartitioned."""
        idx = trainer.idx_reduced2full
        idx = idx.cpu().numpy() if hasattr(idx, "cpu") else np.asarray(idx)
        n_nodes_local = int(trainer.data_reduced.n_nodes_local)
        repart = getattr(trainer, "repart", None)
        if repart is None:
            return cls.from_plugin_outputs(
                comm,
                trainer.cfg.gnn_outputs_path,
                idx,
                n_nodes_local,
                precision,
            )
        if repart.element_ids is None:
            raise FileNotFoundError(
                f"{trainer.cfg.gnn_outputs_path} has no global element ids: "
                "regenerate it with a nekRS build whose gnn plugin writes "
                "global_element_ids"
            )
        return cls(
            comm,
            repart.elems.pos,
            repart.element_ids,
            idx,
            n_nodes_local,
            precision,
        )

    def to_element_layout(self, values: np.ndarray) -> np.ndarray:
        """(n_nodes_local, F) reduced values -> (n_elem, Np, F)."""
        values = np.asarray(values)
        if values.shape[0] != self.n_nodes_local:
            raise ValueError(
                f"expected {self.n_nodes_local} rows (owned reduced nodes), "
                f"got {values.shape[0]}"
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
        n_feat = min(3, elem.shape[2])
        vel = np.zeros(self.coords.shape, dtype=np.float64)
        vel[:, :, :n_feat] = elem[:, :, :n_feat]
        write_fld(
            self.comm,
            filename,
            self.coords,
            self.element_ids,
            fields={"U": vel},
            time=time,
            step=step,
            precision=self.precision,
        )
