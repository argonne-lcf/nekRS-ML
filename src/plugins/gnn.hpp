
#if !defined(nekrs_gnn_hpp_)
#define nekrs_gnn_hpp_

#include "nrs.hpp"
#include "nekInterfaceAdapter.hpp"
#include <map>
#include <string>
#include <vector>
#ifdef NEKRS_ENABLE_SMARTREDIS
#include "smartRedis.hpp"
#endif
#include "adiosStreamer.hpp"
#include <array>

// Field to write into a step of a BP5 file. 
// Set the field and name in the UDF file
typedef struct {
    std::string name;
    occa::memory o_field;
    int num_dim;
} bpField_t;

typedef struct {
    dlong localId;
    hlong baseId;
    std::vector<dlong> nbrIds;
    // Physical displacement x(nbr) - x(this node) for each entry of nbrIds,
    // measured inside the element that produced the edge. Because coincident
    // copies of a node (same global id) are the same physical point, a
    // displacement can be passed between copies unchanged, so it stays
    // correct across element and periodic seams, where coordinates of copies
    // differ by a lattice translation.
    std::vector<std::array<dfloat, 3>> nbrDisp;
} graphNode_t;

typedef struct {
    dlong localId;    // local node id
    hlong baseId;     // original global index
    dlong newId;         // new global id
    int owned;        // owner node flag 
} parallelNode_t;

template <typename T> 
void writeToFile(const std::string& filename, T* data, int nRows, int nCols); 

template <typename T> 
void writeToFileBinary(const std::string& filename, T* data, int nRows, int nCols); 

void writeToFileF(const std::string& filename, dfloat* data, int nRows, int nCols); 
void writeToFileBinaryF(const std::string& filename, dfloat* data, int nRows, int nCols); 

int compareBaseId(const void *a, const void *b);
int compareLocalId(const void *a, const void *b);  

class gnn_t 
{
public:
    gnn_t(nrs_t *nrs, int poly_order = 0, bool log_verbose = false);
    ~gnn_t(); 

    // attributes 
    mesh_t *mesh;
    dlong fieldOffset;
    std::string writePath;

    // member functions 
    void gnnSetup();
    void gnnWrite();
    void interpolateField(nrs_t* nrs, occa::memory& o_field_fine, dfloat* field_coarse, int dim);
#ifdef NEKRS_ENABLE_SMARTREDIS
    void gnnWriteDB(smartredis_client_t* client);
#endif
    void gnnWriteADIOS(adios_client_t* client);
    void writeToFileBP(nrs_t* nrs,
                       adios_client_t* client,
                       const std::vector<bpField_t>& fields,
                       dfloat time,
                       int tstep);

    // max distinct periodic shift vectors tracked (see get_periodic_shift)
    static constexpr int kMaxPeriodicVectors = 64;

private:
    // MPI stuff 
    int rank;
    int size;

    // nekrs objects
    nrs_t *nrs;           // flow solver, needed for velocity Dirichlet values
    mesh_t *nekMesh;      // fine (nekRS) mesh, needed for minDistance when GNN mesh is coarser
    dlong nekFieldOffset;  // fine mesh field offset, needed for interpolation
    ogs_t *ogs;

    // Graph attributes
    int gnnMeshPOrder;
    int nekMeshPOrder;
    dlong N;
    hlong num_edges;
    int num_edges_local;
    int num_vertices_local;

    // allocated in constructor 
    dfloat *pos_node; 
    dlong *node_element_ids;
    dlong *local_unique_mask;
    dlong *halo_unique_mask;
    dlong *edge_index;
    dlong *edge_index_local;
    dlong *edge_index_local_vertex;

    // node objects 
    parallelNode_t *localNodes;
    parallelNode_t *haloNodes;
    graphNode_t *graphNodes; 
    graphNode_t *graphNodes_element;

    // member functions 
    void get_graph_nodes();
    void get_graph_nodes_element();
    void add_p1_neighbors();
    void get_global_node_index();
    void get_node_positions();
    void get_node_element_ids();
    void get_node_masks();
    void get_edge_index();
    void get_edge_index_element_local();
    void get_edge_index_element_local_vertex();
    
    void write_edge_index(const std::string& filename);
    void write_edge_index_element_local(const std::string& filename);
    void write_edge_index_element_local_vertex(const std::string& filename);

    // binary write functions 
    void write_edge_index_binary(const std::string& filename);
    void write_edge_index_element_local_vertex_binary(const std::string& filename); 

    // Host staging buffers for writeToFileBP, keyed by field name and reused
    // across steps -- it is called once per snapshot, so allocating per call
    // would churn. Freed in the destructor.
    std::map<std::string, dfloat*> bp_buffers;

    // for print statements
    bool verbose = false; 

    // model features
    bool multiscale = false;

    // conditional node features
    bool hasCondFeatures = false;
    int nCondFeatures = 0;
    std::vector<std::string> condFeatureNames;
    dfloat *cond_node_features = nullptr;

    void get_cond_node_features();
    void get_wall_distance(dfloat* dest);
    void get_inflow_distance(dfloat* dest);
    void get_y_coordinate(dfloat* dest);

    // ~~~~ Boundary-condition structure (see docs/boundary_conditions_plan.md)
    // Periodicity: nekRS global ids already merge periodic dofs, so copies of
    // one id can sit at different coordinates (offset by a lattice vector).
    //   periodic_shift[n + d*N] = x_d(n) - x_d(canonical copy of id(n));
    //   zero for non-periodic copies. Canonical copy = the ogsGsUnique owner.
    dfloat *periodic_shift = nullptr;
    // Coordinates of the canonical copy, N x 3. Bit-identical on every copy
    // of a global id across all ranks (owner value + exact zeros, summed),
    // so it is a rank-independent per-node key (e.g. for consistent noise).
    dfloat *pos_canonical = nullptr;
    // Distinct nonzero shifts over all ranks, each with its sign canonicalised
    // (first nonzero component > 0). periodic_translational == false means
    // more than kMaxPeriodicVectors distinct shifts were found (for example
    // rotational periodicity) and the list is incomplete.
    std::vector<std::array<dfloat, 3>> periodic_vectors;
    bool periodic_translational = true;
    // Per-edge physical displacement x(src) - x(dst), aligned with edge_index
    // (src = edge_index row 0 = neighbour, dst = row 1 = owner).
    dfloat *edge_disp = nullptr;
    // Velocity Dirichlet BCs (per component, nekRS ellipticType semantics).
    dlong *dirichlet_mask = nullptr;     // N x 3, 1 = Dirichlet in component d
    dfloat *dirichlet_values = nullptr;  // N x 3, velocity at plugin time where mask == 1, else 0
    dlong *boundary_id = nullptr;        // N, max boundary id touching the node (0 = interior)

    void fill_intra_element_disp();
    void get_periodic_shift();
    void get_dirichlet_mask();
    void get_dirichlet_values();
    void write_bc_metadata(const std::string& path);
};

#endif

