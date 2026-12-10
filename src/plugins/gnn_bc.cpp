// Boundary-condition structure for the GNN graph: periodicity and velocity
// Dirichlet nodes. See 3rd_party/gnn/dist-dgn/docs/boundary_conditions_plan.md.
//
// Scalability: every exchange here is either a nekRS gather-scatter
// (neighbour-only communication through the mesh's ogs handle) or a
// fixed-size reduction/broadcast (O(log P)). Nothing gathers per-node or
// per-rank data on a single rank.

#include "nrs.hpp"
#include "platform.hpp"
#include "mesh.h"
#include "ogsInterface.h"
#include "bcMap.hpp"
#include "gnn.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>

namespace {

// Tolerance used by the MPI merge op below. File-scope because MPI user ops
// cannot carry state; it is set right before each reduction.
double g_vecTol = 0.0;
constexpr int kVecBufLen = 1 + 3 * gnn_t::kMaxPeriodicVectors;

bool sameVec(const double *a, const double *b, double tol)
{
  const double d0 = a[0] - b[0], d1 = a[1] - b[1], d2 = a[2] - b[2];
  return d0 * d0 + d1 * d1 + d2 * d2 < tol * tol;
}

// Canonical sign: first component with |x| > tol is positive.
void canonicalSign(double *v, double tol)
{
  for (int d = 0; d < 3; d++) {
    if (std::abs(v[d]) > tol) {
      if (v[d] < 0) {
        v[0] = -v[0];
        v[1] = -v[1];
        v[2] = -v[2];
      }
      return;
    }
  }
}

// Append v to the set stored in buf = [count, x0,y0,z0, x1,...] unless it is
// already present. count < 0 marks overflow (too many distinct vectors).
void insertVec(double *buf, const double *v, double tol)
{
  int n = static_cast<int>(buf[0]);
  if (n < 0) return;
  for (int i = 0; i < n; i++) {
    if (sameVec(buf + 1 + 3 * i, v, tol)) return;
  }
  if (n == gnn_t::kMaxPeriodicVectors) {
    buf[0] = -1;
    return;
  }
  buf[1 + 3 * n + 0] = v[0];
  buf[1 + 3 * n + 1] = v[1];
  buf[1 + 3 * n + 2] = v[2];
  buf[0] = n + 1;
}

// MPI user op: set union of two vector sets (one element = whole buffer).
void mergeVecSets(void *in, void *inout, int *len, MPI_Datatype *)
{
  for (int e = 0; e < *len; e++) {
    const double *a = static_cast<double *>(in) + e * kVecBufLen;
    double *b = static_cast<double *>(inout) + e * kVecBufLen;
    const int na = static_cast<int>(a[0]);
    if (na < 0 || b[0] < 0) {
      b[0] = -1;
      continue;
    }
    for (int i = 0; i < na; i++) insertVec(b, a + 1 + 3 * i, g_vecTol);
  }
}

} // namespace

void gnn_t::fill_intra_element_disp()
{
  // Every neighbour pushed by get_graph_nodes()/add_p1_neighbors() lives in
  // the same element as its owner, so the coordinate difference is the
  // physical displacement.
  for (dlong n = 0; n < N; n++) {
    graphNode_t &g = graphNodes[n];
    const dlong own = g.localId;
    g.nbrDisp.resize(g.nbrIds.size());
    for (size_t k = 0; k < g.nbrIds.size(); k++) {
      const dlong nb = g.nbrIds[k];
      for (int d = 0; d < 3; d++) {
        g.nbrDisp[k][d] = pos_node[nb + d * N] - pos_node[own + d * N];
      }
    }
  }
}

void gnn_t::get_periodic_shift()
{
  if (verbose) printf("[RANK %d] -- in get_periodic_shift() \n", rank);
  MPI_Comm &comm = platform->comm.mpiComm;
  hlong *ids = mesh->globalIds;

  // Tolerance relative to the global bounding-box diagonal. Non-periodic
  // copies of a node agree to round-off; periodic copies differ by O(L).
  double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
  for (dlong n = 0; n < N; n++) {
    for (int d = 0; d < 3; d++) {
      lo[d] = std::min(lo[d], (double)pos_node[n + d * N]);
      hi[d] = std::max(hi[d], (double)pos_node[n + d * N]);
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, lo, 3, MPI_DOUBLE, MPI_MIN, comm);
  MPI_Allreduce(MPI_IN_PLACE, hi, 3, MPI_DOUBLE, MPI_MAX, comm);
  double diag = 0;
  for (int d = 0; d < 3; d++) diag += (hi[d] - lo[d]) * (hi[d] - lo[d]);
  diag = std::sqrt(diag);
  const double tol = 1e-6 * (diag > 0 ? diag : 1.0);

  // Canonical copy of each global id = the copy flagged by ogsGsUnique (one
  // per id across all ranks). Broadcast its coordinates to all copies with a
  // single 3-field gather-scatter (owner contributes x, others 0, sum).
  hlong *flag = (hlong *)malloc(N * sizeof(hlong));
  for (dlong n = 0; n < N; n++) flag[n] = ids[n];
  ogsGsUnique(flag, N, comm);

  pos_canonical = new dfloat[3 * (size_t)N];
  dfloat *canon = pos_canonical;
  for (dlong n = 0; n < N; n++) {
    const bool owner = (ids[n] == 0) || (flag[n] > 0);
    for (int d = 0; d < 3; d++) canon[n + d * N] = owner ? pos_node[n + d * N] : 0.0;
  }
  free(flag);
  void *fields[3] = {canon, canon + N, canon + 2 * (size_t)N};
  ogsHostGatherScatterMany(fields, 3, ogsDfloat, ogsAdd, ogs->hostGsh);

  periodic_shift = new dfloat[3 * (size_t)N]();
  double localSet[kVecBufLen] = {0};
  dlong nPeriodic = 0;
  for (dlong n = 0; n < N; n++) {
    double s[3], s2 = 0;
    for (int d = 0; d < 3; d++) {
      s[d] = pos_node[n + d * N] - canon[n + d * N];
      s2 += s[d] * s[d];
    }
    if (s2 < tol * tol) continue;  // round-off only: not a periodic copy
    nPeriodic++;
    for (int d = 0; d < 3; d++) periodic_shift[n + d * N] = s[d];
    canonicalSign(s, tol);
    insertVec(localSet, s, tol);
  }

  // Global set union of the (few) distinct shift vectors: one fixed-size
  // element per rank, merged by a tree reduction, then broadcast so every
  // rank holds a bit-identical list.
  MPI_Datatype vecSetType;
  MPI_Type_contiguous(kVecBufLen, MPI_DOUBLE, &vecSetType);
  MPI_Type_commit(&vecSetType);
  MPI_Op mergeOp;
  MPI_Op_create(&mergeVecSets, 1, &mergeOp);
  g_vecTol = tol;
  double globalSet[kVecBufLen] = {0};
  MPI_Reduce(localSet, globalSet, 1, vecSetType, mergeOp, 0, comm);
  if (rank == 0 && globalSet[0] > 0) {
    // Deterministic order: lexicographic.
    const int n = static_cast<int>(globalSet[0]);
    std::vector<std::array<double, 3>> v(n);
    for (int i = 0; i < n; i++) {
      for (int d = 0; d < 3; d++) v[i][d] = globalSet[1 + 3 * i + d];
    }
    std::sort(v.begin(), v.end());
    for (int i = 0; i < n; i++) {
      for (int d = 0; d < 3; d++) globalSet[1 + 3 * i + d] = v[i][d];
    }
  }
  MPI_Bcast(globalSet, 1, vecSetType, 0, comm);
  MPI_Op_free(&mergeOp);
  MPI_Type_free(&vecSetType);

  periodic_translational = globalSet[0] >= 0;
  periodic_vectors.clear();
  for (int i = 0; i < static_cast<int>(globalSet[0]); i++) {
    periodic_vectors.push_back({(dfloat)globalSet[1 + 3 * i],
                                (dfloat)globalSet[2 + 3 * i],
                                (dfloat)globalSet[3 + 3 * i]});
  }

  long long nPeriodicGlobal = nPeriodic;
  MPI_Allreduce(MPI_IN_PLACE, &nPeriodicGlobal, 1, MPI_LONG_LONG, MPI_SUM, comm);
  if (rank == 0) {
    printf("GNN periodicity: %lld periodic node copies, %zu distinct shift vectors%s\n",
           nPeriodicGlobal,
           periodic_vectors.size(),
           periodic_translational ? "" : " (OVERFLOW: non-translational periodicity?)");
    for (const auto &v : periodic_vectors) {
      printf("  shift (%.9g, %.9g, %.9g) |%.9g|\n",
             v[0], v[1], v[2], std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
    }
    fflush(stdout);
  }
}

void gnn_t::get_dirichlet_mask()
{
  if (verbose) printf("[RANK %d] -- in get_dirichlet_mask() \n", rank);
  MPI_Comm &comm = platform->comm.mpiComm;
  dirichlet_mask = new dlong[3 * (size_t)N]();
  boundary_id = new dlong[N]();

  // Element-face boundary ids depend only on the element and face, so the
  // nekRS mesh's EToB also serves a coarser GNN mesh (same elements).
  const int *EToB = nekMesh->EToB;
  if (!EToB || bcMap::size("velocity") == 0) {
    if (rank == 0) printf("GNN Dirichlet: no velocity boundary conditions found, mask is empty\n");
    return;
  }

  static const char *comp[3] = {"x-velocity", "y-velocity", "z-velocity"};
  const int Nfaces = mesh->Nfaces;
  const int Nfp = mesh->Nfp;
  long long nMixedFaces = 0;
  for (dlong e = 0; e < mesh->Nelements; e++) {
    for (int f = 0; f < Nfaces; f++) {
      const int bid = EToB[e * Nfaces + f];
      if (bid < 1) continue;  // interior or periodic face
      int isDirichlet[3];
      bool mixed = false;
      for (int c = 0; c < 3; c++) {
        const int t = bcMap::ellipticType(bid, comp[c]);
        isDirichlet[c] = (t == ellipticBcType::DIRICHLET);
        mixed = mixed || t == ellipticBcType::ZERO_NORMAL || t == ellipticBcType::ZERO_TANGENTIAL;
      }
      if (mixed) nMixedFaces++;
      for (int n = 0; n < Nfp; n++) {
        const dlong idx = e * mesh->Np + mesh->faceNodes[f * Nfp + n];
        for (int c = 0; c < 3; c++) {
          if (isDirichlet[c]) dirichlet_mask[idx + c * N] = 1;
        }
        boundary_id[idx] = std::max(boundary_id[idx], (dlong)bid);
      }
    }
  }

  // Shared nodes: Dirichlet wins (max); copies on other elements/ranks agree.
  void *fields[3] = {dirichlet_mask, dirichlet_mask + N, dirichlet_mask + 2 * (size_t)N};
  ogsHostGatherScatterMany(fields, 3, ogsInt, ogsMax, ogs->hostGsh);
  ogsHostGatherScatter(boundary_id, ogsInt, ogsMax, ogs->hostGsh);

  long long counts[4] = {0, 0, 0, nMixedFaces};
  for (int c = 0; c < 3; c++) {
    for (dlong n = 0; n < N; n++) counts[c] += dirichlet_mask[n + c * N];
  }
  MPI_Allreduce(MPI_IN_PLACE, counts, 4, MPI_LONG_LONG, MPI_SUM, comm);
  if (rank == 0) {
    printf("GNN Dirichlet (velocity): node copies with Dirichlet x/y/z = %lld / %lld / %lld\n",
           counts[0], counts[1], counts[2]);
    if (counts[3] > 0) {
      printf("GNN Dirichlet: WARNING %lld faces carry mixed (ZERO_NORMAL/ZERO_TANGENTIAL) "
             "constraints; these are left unconstrained in the mask\n", counts[3]);
    }
    fflush(stdout);
  }
}

void gnn_t::get_dirichlet_values()
{
  if (verbose) printf("[RANK %d] -- in get_dirichlet_values() \n", rank);
  MPI_Comm &comm = platform->comm.mpiComm;
  dirichlet_values = new dfloat[3 * (size_t)N]();
  if (!nrs || bcMap::size("velocity") == 0) return;

  // Evaluate the velocity Dirichlet BCs exactly as nekRS does in
  // applyDirichletVelocity(): the BC kernel (zeroValue, symmetry
  // components, user codedFixedValueVelocity, neknek) writes into a scratch
  // field prefilled with TINY, then two gather-scatter sweeps (max, min)
  // resolve nodes shared between faces/elements/ranks. We cannot call
  // applyDirichletVelocity itself: UDF_Setup runs before the elliptic solvers
  // (and their mask ids) exist. The solver mask copy is replaced by our own
  // dirichlet_mask. Reading o_U instead would be wrong when the run starts
  // from an initial condition that violates the BCs.
  // Caveat: BC functions that read usrwrk/rho/mue see their values at
  // gnnSetup() time.
  mesh_t *fmesh = nrs->mesh;
  const dlong fOff = nrs->fieldOffset;
  constexpr dfloat TINY = -1e30;
  double startTime = 0;
  platform->options.getArgs("START TIME", startTime);
  auto o_bc = platform->deviceMemoryPool.reserve<dfloat>(nrs->NVfields * fOff);
  platform->linAlg->fill(nrs->NVfields * fOff, TINY, o_bc);
  const auto neknekOffset = nrs->neknek ? nrs->neknek->fieldOffset() : 0;
  for (int sweep = 0; sweep < 2; sweep++) {
    nrs->velocityDirichletBCKernel(fmesh->Nelements,
                                   fOff,
                                   startTime,
                                   fmesh->o_sgeo,
                                   nrs->o_zeroNormalMaskVelocity,  // unused by the kernel
                                   fmesh->o_x,
                                   fmesh->o_y,
                                   fmesh->o_z,
                                   fmesh->o_vmapM,
                                   fmesh->o_EToB,
                                   nrs->o_EToB,
                                   nrs->o_rho,
                                   nrs->o_mue,
                                   neknekOffset,
                                   nrs->neknek ? nrs->neknek->o_pointMap() : o_NULL,
                                   nrs->neknek ? nrs->neknek->o_U() : o_NULL,
                                   nrs->o_usrwrk,
                                   nrs->o_U,
                                   o_bc);
    oogs::startFinish(o_bc, nrs->NVfields, fOff, ogsDfloat, (sweep == 0) ? ogsMax : ogsMin, nrs->gsh);
  }

  // Host copy; TINY (no BC) -> 0 so interpolation to a coarser GNN mesh
  // cannot smear the sentinel (GLL endpoint weights are only exact to
  // round-off).
  std::vector<dfloat> bcHost(nrs->NVfields * (size_t)fOff);
  o_bc.copyTo(bcHost.data(), nrs->NVfields * fOff);
  std::vector<int> hasValFine(3 * (size_t)fmesh->Nlocal, 0);
  for (int c = 0; c < 3; c++) {
    for (dlong n = 0; n < fmesh->Nlocal; n++) {
      dfloat &v = bcHost[n + c * (size_t)fOff];
      if (v > 0.5 * TINY) hasValFine[n + c * (size_t)fmesh->Nlocal] = 1;
      else v = 0;
    }
  }

  std::vector<dfloat> u(3 * (size_t)N);
  std::vector<dfloat> uNow(3 * (size_t)N);  // current o_U, for diagnostics
  if (gnnMeshPOrder == nekMeshPOrder) {
    for (int c = 0; c < 3; c++) {
      std::copy(bcHost.begin() + c * (size_t)fOff, bcHost.begin() + c * (size_t)fOff + N,
                u.begin() + c * (size_t)N);
      nrs->o_U.slice(c * fOff, N).copyTo(uNow.data() + c * (size_t)N, N);
    }
  } else {
    o_bc.copyFrom(bcHost.data(), nrs->NVfields * fOff);
    std::vector<dfloat> tmp(3 * (size_t)fieldOffset);
    interpolateField(nrs, o_bc, tmp.data(), 3);
    for (int c = 0; c < 3; c++) {
      std::copy(tmp.begin() + c * (size_t)fieldOffset, tmp.begin() + c * (size_t)fieldOffset + N,
                u.begin() + c * (size_t)N);
    }
    interpolateField(nrs, nrs->o_U, tmp.data(), 3);
    for (int c = 0; c < 3; c++) {
      std::copy(tmp.begin() + c * (size_t)fieldOffset, tmp.begin() + c * (size_t)fieldOffset + N,
                uNow.begin() + c * (size_t)N);
    }
  }

  // Masked entries take the BC value. Consistency checks:
  //  - (same-order mesh) every masked entry received a BC value and vice versa
  //  - max |u_current - u_bc| at masked entries (0 for a restart that
  //    satisfies the BCs; large if starting from an initial condition)
  long long nMissing = 0, nExtra = 0;
  double maxDev = 0.0;
  for (int c = 0; c < 3; c++) {
    for (dlong n = 0; n < N; n++) {
      const bool m = dirichlet_mask[n + c * N];
      if (gnnMeshPOrder == nekMeshPOrder) {
        const bool h = hasValFine[n + c * (size_t)fmesh->Nlocal];
        nMissing += (m && !h);
        nExtra += (!m && h);
      }
      if (m) {
        dirichlet_values[n + c * N] = u[n + c * (size_t)N];
        maxDev = std::max(maxDev, (double)std::abs(uNow[n + c * (size_t)N] - u[n + c * (size_t)N]));
      }
    }
  }
  long long cnt[2] = {nMissing, nExtra};
  MPI_Allreduce(MPI_IN_PLACE, cnt, 2, MPI_LONG_LONG, MPI_SUM, comm);
  MPI_Allreduce(MPI_IN_PLACE, &maxDev, 1, MPI_DOUBLE, MPI_MAX, comm);
  if (rank == 0) {
    printf("GNN Dirichlet values: evaluated with the nekRS BC kernel at t = %g\n", startTime);
    printf("GNN Dirichlet self-check: mask/kernel disagreement: %lld masked without value, "
           "%lld valued but unmasked\n", cnt[0], cnt[1]);
    printf("GNN Dirichlet self-check: max |u(t0) - u_bc| at Dirichlet nodes = %.3e%s\n", maxDev,
           maxDev > 1e-8 ? " (initial field does not satisfy the BCs yet; values use the BCs)" : "");
    fflush(stdout);
  }
}

void gnn_t::write_bc_metadata(const std::string &path)
{
  // Rank 0 only: small text files describing the BC structure.
  std::ofstream pv(path + "/periodic_vectors");
  pv << "# translational " << (periodic_translational ? 1 : 0)
     << " count " << periodic_vectors.size() << "\n";
  pv << std::setprecision(17);
  for (const auto &v : periodic_vectors) pv << v[0] << '\t' << v[1] << '\t' << v[2] << '\n';

  std::ofstream bt(path + "/bc_types");
  bt << "# bid velocity_bc dirichlet_x dirichlet_y dirichlet_z\n";
  const int nbid = bcMap::size("velocity");
  static const char *comp[3] = {"x-velocity", "y-velocity", "z-velocity"};
  for (int bid = 1; bid <= nbid; bid++) {
    bt << bid << '\t' << bcMap::text(bid, "velocity");
    for (int c = 0; c < 3; c++) {
      bt << '\t' << (bcMap::ellipticType(bid, comp[c]) == ellipticBcType::DIRICHLET ? 1 : 0);
    }
    bt << '\n';
  }
}
