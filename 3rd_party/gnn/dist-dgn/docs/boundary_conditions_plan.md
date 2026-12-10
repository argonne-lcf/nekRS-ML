# Boundary-condition-aware graphs for the DGN (plan)

Branch: `dgn_boundary_conditions` (off `dist_attention` @ 721a9071)

## Goal

Have the nekRS `gnn` plugin emit the boundary-condition structure of the mesh
(periodicity and Dirichlet nodes) so the Python side never has to reconstruct
it after the fact, and make the diffusion model respect both kinds of BC when
it trains and when it generates samples. The fix belongs in nekRS because real
engineering geometries (for example the hex-lattice wire-wrapped pin) can't be
handled by axis-aligned Python folds (`transform_x/y/z`).

## What we know today

### Periodicity
- `mesh->globalIds` come from Nek5000's `glo_num` (`meshGlobalIds.cpp`), which
  already **merges periodic dofs**. Periodic images therefore share a global
  id but keep their own coordinates.
- Measured on wirepin poly-7 r12: about 9.3k such nodes per rank. They are
  offset by hex lattice vectors of length about 3.078 ((±3.078, 0) and
  (±1.539, ±2.666)). The z-periodic copies sit on different ranks and reach
  each other through the halo.
- Because ids are shared, **the topology is already correct**:
  - The reduced graph merges periodic copies.
  - The plugin merges the neighbour lists of same-id nodes, so edges cross
    the seam.
  - The redistribution softmax aggregation makes predictions identical at
    periodic copies.
- What breaks is **geometry**. Every Python consumer that assumes nodes with
  the same id share a position:

  | consumer | where | effect at a periodic seam |
  |---|---|---|
  | `idx_reduced2full` position assertion | `trainer.setup_local_graph` | setup aborts (the wirepin failure) |
  | per-element node positions via `pos[idx_reduced2full]` | `DGTAttentionBlock`, `HierarchicalLayer` | an element takes its partner's coordinates, shifted by a lattice vector, which corrupts local RoPE and element centroids |
  | edge features from `Cartesian`/`Distance` on reduced positions | `trainer` (about line 1570) | seam edges come out about one lattice length long, and normalising by the longest edge then squashes every other edge |
  | rank-consistent noise hashed on positions | `_consistent_noise`, `pos_orig_full` | periodic copies of the same dof get different noise |
  | global RoPE on normalised absolute positions | `SummaryReadout`, `PerceiverPool` | no notion that opposite faces are neighbours |

### Dirichlet
- The diffusion code already has the hook: `diffusion_process.forward(...,
  dirichlet_mask=)` zeroes the noise on masked entries. The trainer passes
  `BC_mask = None`, and the reverse sampler does nothing with BCs.
- Note: with noise zeroed, masked entries become `sqrt(abar_t) * x0` rather
  than `x0`, which is a scaled value and not a clamp to the boundary value.
- nekRS has all the information needed:
  - `mesh->EToB` gives the boundary id of each element face.
  - `bcMap::ellipticType(bid, "x-velocity" | "y-velocity" | "z-velocity")`
    gives the **per-component** DIRICHLET / NEUMANN / ZERO_NORMAL /
    ZERO_TANGENTIAL type that nekRS's own solvers use.
  - `faceNodes` maps faces to volume nodes.
- For ext_cyl, symmetry planes (`zeroYValue/zeroGradient`) are Dirichlet in
  one component only, so the mask must be per component.

## Design principles
1. **nekRS is the source of truth.** The plugin writes BC structure explicitly
   and Python only consumes it. The `transform_*` folds get deprecated.
2. **Additive and backward compatible.** Only new files are added. Existing
   files keep their meaning, so dist-gnn, sr-gnn and old `gnn_outputs_*`
   directories keep working. Python enables BC handling when the new files
   exist.
3. **Exact local geometry, periodic global geometry.** Element-local
   quantities (local attention, edges) use each element's own unshifted
   coordinates. Quantities that span the domain (global attention, noise ids)
   use a periodic-aware representation.

## Phase 1: nekRS `gnn` plugin (`src/plugins/gnn*.cpp`)

New outputs, per rank unless noted. Write them in `gnnWrite`, `gnnWriteADIOS`
and `gnnWriteDB`.

| file | shape / type | content |
|---|---|---|
| `periodic_shift_rank_R_size_S.bin` | N×3 f64 | translation from this node's copy to its gid's **canonical copy** (the ogs-flagged owner). It is zero for non-periodic nodes, and canonical pos = pos − shift |
| `periodic_vectors` (rank 0, text) | P×3 | the deduplicated lattice / translation vectors (up to sign) seen across all ranks |
| `edge_disp_rank_R_size_S.bin` | E×3 f64 | displacement for each edge, computed **inside the element the edge came from**. For an edge i←j added through a coincident copy c of i, it is x_j − x_c, so it is correct across seams |
| `dirichlet_mask_rank_R_size_S.bin` | N×3 i8 | per velocity component: 1 if any face touching the node is DIRICHLET for that component. Shared nodes are reduced with ogs-max (Dirichlet wins) |
| `dirichlet_values_rank_R_size_S.bin` | N×3 f64 | velocity at the node, taken from nekRS's velocity field (which satisfies the BCs) when the plugin writes, interpolated to the GNN mesh. Only meaningful where the mask is 1; zero elsewhere. This makes the BC values self-contained in `gnn_outputs_*` for inference |
| `boundary_id_rank_R_size_S.bin` | N i32 | boundary id at the node (0 = interior), with a deterministic tie-break at corners. Available as a conditioning feature |
| `bc_types` (rank 0, text) | per bid | the bcMap type names, for provenance |

Implementation notes:
- **Periodic shift.** For each gid, take the canonical copy's position (owner
  flag from `ogsGsUnique`). Broadcast it to all copies with ogs gather-scatter
  over the position (owner value, zeros elsewhere, add), then compute
  shift = pos − canonical. This covers copies on the same rank and on other
  ranks in one pass. The lattice vectors are the unique nonzero shifts
  (Allgather, then dedupe with a tolerance).
- **Edge displacements.** Edges are created in `get_graph_nodes` (within the
  element) and in `get_node_masks` (merging neighbour lists from coincident
  copies, both local and halo). Record the contributing copy alongside each
  added neighbour and compute the displacement in that copy's frame.
- **Dirichlet mask.** Loop over e, f with `EToB > 0` and mark `faceNodes` for
  each component whose `ellipticType` is DIRICHLET. ZERO_NORMAL and
  ZERO_TANGENTIAL on unaligned boundaries are mixed constraints: write them as
  a separate code for now and leave them unconstrained in v1.
- **Coarser GNN mesh** (`gnnMeshPOrder < nekMeshPOrder`): `EToB` depends only
  on element faces, so reuse `nekMesh->EToB`. Take `faceNodes` from the GNN
  mesh's reference nodes.
- **Self-checks** (verbose mode):
  - every periodic shift is ± a lattice vector;
  - canonical positions agree within each gid group;
  - in the snapshots, |u| at wall Dirichlet nodes is about 0.

## Phase 2: Python data pipeline (`trainer.py`, `graph_connectivity.py`, `create_halo_info_par.py`)
- Load the new files when present.
- Replace the position equality check in `idx_reduced2full` with canonical
  positions.
- Keep raw full-graph positions for per-element geometry. Build `pos_full`
  from data_full, not through `idx_reduced2full`.
- Build edge features from `edge_disp` instead of `Cartesian`/`Distance` on
  positions.
- Use canonical positions in `_consistent_noise` and in the `pos_orig_full`
  halo exchange.
- Deprecate `transform_*`: warn, and ignore them when periodic files exist.

## Phase 3: model geometry (`graph_transformer.py`, `hierarchical.py`, `attn_utils.py`)
- Local element attention keeps RoPE on the element's own raw coordinates.
  This is exact, because elements are never split by a seam.
- Global attention (pool centroids, readout) uses a **periodic-aware RoPE**
  (decided: from the start).
  Express positions in lattice coordinates and choose frequencies that are
  integer multiples of 2π/L_i along each periodic direction, so the q·k
  phase depends on displacement modulo the lattice. Non-periodic directions
  keep the current scheme.
- Element centroids are computed from raw element nodes, then mapped to
  lattice coordinates.

## Phase 4: diffusion with Dirichlet BCs (`trainer.py`, `diffusion_process.py`, `inference.py`)
Scope (decided): **velocity only, all three components carried through.**
The mask is per component, so a no-slip wall pins u = v = w = 0, while a
symmetry plane pins only its normal component.
- **Training:**
  - Pass the per-component `dirichlet_mask` for the selected field
    components.
  - At masked entries, set x_r = x0, the clean boundary value. The current
    code gives the scaled value.
  - Exclude masked entries from the loss.
  - Optionally feed the mask and boundary id as conditioning features.
- **Sampling (decided):** overwrite masked entries with the boundary values at
  **every reverse diffusion step** (hard constraint, as in inpainting), not
  only at the end, and on every generated sample when sampling runs
  repeatedly. Outputs then satisfy the BCs exactly.
- **Boundary values (decided):** read from `dirichlet_values_*` in
  `gnn_outputs_*`, which inference loads with the rest of the graph. Walls
  come out as zero automatically. Caveat: a time-varying Dirichlet inflow
  would need values per snapshot. Check whether the ext_cyl and pb146 inflows
  are steady.
- **Periodic BCs need no extra diffusion handling.** The shared gids plus
  gid aggregation already make periodic copies identical. Phase 2's
  canonical-noise fix makes the noise consistent as well.

## Phase 5: validation
Target cases (decided): **ext_cyl, wirepin, pb146** only.

| case | periodicity | velocity BCs |
|---|---|---|
| ext_cyl | none | inflow, outflow, wall, per-component symmetry |
| wirepin | hex lattice + z | walls |
| pb146 | none | inflow, outflow, walls |

- **No-regression rule (decided).** When regenerating `gnn_outputs_*` with
  the updated plugin, every file that exists today must be **byte-identical**
  to the current one (checked with `cmp` on all files). Only new files may
  differ. Regenerate into a fresh directory and compare before replacing
  anything.
- **Plugin self-checks** (as above) on all three cases.
- **Python unit tests:**
  - canonical positions coincide across a seam;
  - edge features are seam-invariant (no edge longer than the element
    diameter);
  - periodic RoPE is invariant to lattice translations;
  - Dirichlet entries are untouched by noising and by sampling.
- **End-to-end:**
  - ext_cyl regression: unchanged when no BC files are present, and
    satisfies the BCs when they are;
  - wirepin trains past setup;
  - generated samples satisfy the BCs exactly.

## Decisions (2026-12-10)
1. **Dirichlet scope:** velocity only, with all three components carried
   through to the diffusion model.
2. **BC values:** self-contained in `gnn_outputs_*` (`dirichlet_values_*`),
   enforced at every reverse diffusion step.
3. **Global attention periodicity: periodic RoPE from the start** (Option A).
   The physics is periodic, so global attention must treat opposite periodic
   faces as adjacent. Wirepin is not trained on an interim encoding.
   Non-periodic directions, and non-periodic cases (ext_cyl, pb146), keep the
   current encoding unchanged.
4. **Data regeneration:** allowed. Existing files must stay byte-identical.
   Cases are ext_cyl, wirepin and pb146; tgv is out of scope.

## Remaining open question
- **Mixed constraints** (unaligned SYM/SHL, ZERO_NORMAL). Leave them
  unconstrained in v1, or project the normal component? None of the three
  target cases has an unaligned symmetry plane, so v1 leaves them
  unconstrained.

## Suggested order of work
1. Phase 1 periodic outputs and self-checks on wirepin, with the
   byte-identical regression check on ext_cyl.
2. Phase 2: wirepin past setup with correct local geometry, edges and
   noise.
3. Phase 3: periodic RoPE for global attention. This must be done **before
   any wirepin training**.
4. Phase 1 Dirichlet mask and values, checked on ext_cyl, then pb146.
5. Phase 4 training and sampling with the Dirichlet constraint at every
   reverse step.
6. Phase 5 end-to-end runs on ext_cyl, wirepin and pb146.
