
#include "nrs.hpp"
#include "mesh.h"
#include "platform.hpp"
#include "nekInterfaceAdapter.hpp"
#include "meshNekReader.hpp"
#include "ogsInterface.h"
#include "gnn.hpp"
#include "bcMap.hpp"
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <algorithm>
#include <cctype>

template <typename T>
void writeToFile(const std::string& filename, T* data, int nRows, int nCols)
{
    std::cout << "Writing file: " << filename << std::endl;
    std::ofstream file_cpu(filename);
    if (!file_cpu.is_open())
    {
        std::cout << "Error opening file." << std::endl;
        exit(1);
    }

    // Write to file:
    for (int i = 0; i < nRows; i++)
    {
        for (int j = 0; j < nCols; j++)
        {
            file_cpu << data[j * nRows + i] << '\t';
        }
        file_cpu << '\n';
    }
}

void writeToFileF(const std::string& filename, dfloat* data, int nRows, int nCols)
{
    writeToFile(filename, data, nRows, nCols);
}

template <typename T>
void writeToFileBinary(const std::string& filename, T* data, int nRows, int nCols)
{
    std::cout << "Writing file (binary): " << filename << std::endl;
    std::ofstream file_cpu(filename, std::ios::binary);
    if (!file_cpu.is_open())
    {
        std::cout << "Error opening file." << std::endl;
        exit(1);
    }

    // Write to file:
    for (int i = 0; i < nRows; i++)
    {
        for (int j = 0; j < nCols; j++)
        {
            int index = j * nRows + i;
            file_cpu.write(reinterpret_cast<const char*>(&data[index]), sizeof(T));
        }
    }
}

void writeToFileBinaryF(const std::string& filename, dfloat* data, int nRows, int nCols)
{
    writeToFileBinary(filename, data, nRows, nCols);
}

gnn_t::gnn_t(nrs_t *nrs_, int poly_order, bool log_verbose)
{
    // set MPI rank and size 
    MPI_Comm &comm = platform->comm.mpiComm;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    nrs = nrs_;
    nekMesh = nrs_->mesh;
    nekFieldOffset = nrs_->fieldOffset;
    verbose = log_verbose;

    // parse poly_order value
    if (poly_order <= 0) {
        platform->options.getArgs("GNN POLY ORDER", gnnMeshPOrder);
    } else {
        gnnMeshPOrder = poly_order;
    }
    nekMeshPOrder = nrs_->mesh->N;

    // create GNN mesh if needed
    if (gnnMeshPOrder == nekMeshPOrder){
        mesh = nrs_->mesh;
    } else if (gnnMeshPOrder < nekMeshPOrder) {
        if (rank == 0) std::cout << "Generating GNN mesh with polynomial degree " << gnnMeshPOrder << std::endl;
        mesh = createMeshMG(nrs_->mesh, gnnMeshPOrder);
    } else {
        if (rank == 0) std::cout << "\nError: GNN polynimial degree must be <= nekRS degree\n" << std::endl;
        MPI_Abort(comm, 1);
    }
    ogs = mesh->ogs;
    fieldOffset = mesh->Np * (mesh->Nelements);
    fieldOffset = alignStride<dlong>(fieldOffset);

    // allocate memory 
    N = mesh->Nelements * mesh->Np; // total number of nodes
    pos_node = new dfloat[N * mesh->dim](); 
    node_element_ids = new dlong[N]();
    local_unique_mask = new dlong[N](); 
    halo_unique_mask = new dlong[N]();

    graphNodes = (graphNode_t*) calloc(N, sizeof(graphNode_t)); // full domain
    graphNodes_element = (graphNode_t*) calloc(mesh->Np, sizeof(graphNode_t)); // a single element

    // Parse conditional node features from config
    // Use the non-template getArgs(key) to get the full comma-separated string;
    // the template overload getArgs(key, string&) splits on whitespace and returns only the first token.
    std::string condFeatStr = platform->options.getArgs("GNN COND FEATURES");
    if (condFeatStr != "none" && !condFeatStr.empty()) {
        hasCondFeatures = true;
        // Parse comma-separated feature names
        std::stringstream ss(condFeatStr);
        std::string token;
        while (std::getline(ss, token, ',')) {
            // Trim whitespace
            size_t start = token.find_first_not_of(" \t");
            size_t end = token.find_last_not_of(" \t");
            if (start != std::string::npos) {
                condFeatureNames.push_back(token.substr(start, end - start + 1));
            }
        }
        nCondFeatures = condFeatureNames.size();
    }

    if (verbose) {
        printf("\n[RANK %d] -- Finished instantiating gnn_t object\n", rank);
        printf("[RANK %d] -- The polynomial degree of the GNN mesh is %d \n", rank, gnnMeshPOrder);
        printf("[RANK %d] -- The number of elements of the GNN mesh is %d \n", rank, mesh->Nelements);
        printf("[RANK %d] -- The number of nodes of the GNN mesh is %d \n", rank, N);
        if (hasCondFeatures) {
            printf("[RANK %d] -- Conditional features:", rank);
            for (const auto& f : condFeatureNames) printf(" %s", f.c_str());
            printf("\n");
        }
        printf("[RANK %d] -- The field offset is %d \n", rank, fieldOffset);
        fflush(stdout);
    }
}

gnn_t::~gnn_t()
{
    if (verbose) std::cout << "[RANK " << rank << "] -- gnn_t destructor\n" << std::endl;
    //if (gnnMeshPOrder < nekMeshPOrder) delete mesh;
    delete[] pos_node;
    delete[] node_element_ids;
    delete[] local_unique_mask;
    delete[] halo_unique_mask;
    delete[] edge_index;
    delete[] edge_index_local;
    delete[] edge_index_local_vertex;
    free(localNodes);
    free(haloNodes);
    free(graphNodes);
    free(graphNodes_element);
    if (cond_node_features) delete[] cond_node_features;
    delete[] periodic_shift;
    delete[] pos_canonical;
    delete[] edge_disp;
    delete[] dirichlet_mask;
    delete[] dirichlet_values;
    delete[] boundary_id;
    for (auto& kv : bp_buffers) delete[] kv.second;
}

void gnn_t::gnnSetup()
{
    if (verbose) std::cout << "[RANK " << rank << "] -- in gnnSetup()" << std::endl;

    // set multiscale flag
    int poly_order = mesh->Nq - 1;
    if (platform->options.compareArgs("SR GNN MULTISCALE", "TRUE") && poly_order > 1) {
        multiscale = true;
    }
    if (verbose) std::cout << "[RANK " << rank << "] -- using multiscale flag: " << multiscale << std::endl;

    get_node_positions(); // needed by fill_intra_element_disp()
    get_graph_nodes(); // populates graphNodes
    if (multiscale) add_p1_neighbors(); // adds additional edges on mesh nodes (p=1)  
    fill_intra_element_disp(); // physical displacement for every intra-element edge
    get_graph_nodes_element(); // populates graphNodes_element
    get_node_element_ids(); 
    get_node_masks();
    get_edge_index();

    // Boundary-condition structure (periodicity, velocity Dirichlet)
    get_periodic_shift();
    get_dirichlet_mask();
    get_dirichlet_values();
    get_edge_index_element_local();
    get_edge_index_element_local_vertex();

    // Compute conditional node features if requested in [ML] section
    if (hasCondFeatures) get_cond_node_features();
}

void gnn_t::gnnWrite()
{
    if (verbose) printf("[RANK %d] -- in gnnWrite() \n", rank);
    MPI_Comm &comm = platform->comm.mpiComm;

    // output directory
    std::filesystem::path currentPath = std::filesystem::current_path();
    currentPath /= "gnn_outputs";
    writePath = currentPath.string();
    int poly_order = mesh->Nq - 1; 
    writePath = writePath + "_poly_" + std::to_string(poly_order);
    //if (multiscale) writePath = writePath + "_multiscale"; // unnecessary and breaks SR-GNN pre-processing pipeline
    if (rank == 0)
    {
        if (!std::filesystem::exists(writePath))
        {
            std::filesystem::create_directory(writePath);
        }
    }
    MPI_Barrier(comm);
     
    std::string irank = "_rank_" + std::to_string(rank);
    std::string nranks = "_size_" + std::to_string(size);

    // Writing as binary files: 
    //write_edge_index_binary(writePath + "/edge_index" + irank + nranks + ".bin");
    writeToFileBinary(writePath + "/pos_node" + irank + nranks + ".bin", pos_node, N, 3);
    writeToFileBinary(writePath + "/local_unique_mask" + irank + nranks + ".bin", local_unique_mask, N, 1); 
    writeToFileBinary(writePath + "/halo_unique_mask" + irank + nranks + ".bin", halo_unique_mask, N, 1); 
    writeToFileBinary(writePath + "/global_ids" + irank + nranks + ".bin", mesh->globalIds, N, 1);
    writeToFileBinary(writePath + "/edge_index" + irank + nranks + ".bin", edge_index, num_edges, 2);
    writeToFileBinary(writePath + "/node_element_ids" + irank + nranks + ".bin", node_element_ids, N, 1);

    // Global (0-based, int64) element id of each rank-local element, used to write
    // model outputs back as partition-independent Nek5000 field files.
    {
        std::vector<int64_t> global_element_ids(mesh->Nelements);
        for (dlong e = 0; e < mesh->Nelements; e++) {
            global_element_ids[e] = static_cast<int64_t>(nek::localElementIdToGlobal(e));
        }
        writeToFileBinary(writePath + "/global_element_ids" + irank + nranks + ".bin",
                          global_element_ids.data(), mesh->Nelements, 1);
    }

    // Boundary-condition structure (new files only; existing outputs unchanged)
    writeToFileBinary(writePath + "/periodic_shift" + irank + nranks + ".bin", periodic_shift, N, 3);
    writeToFileBinary(writePath + "/pos_canonical" + irank + nranks + ".bin", pos_canonical, N, 3);
    writeToFileBinary(writePath + "/edge_disp" + irank + nranks + ".bin", edge_disp, num_edges, 3);
    writeToFileBinary(writePath + "/dirichlet_mask" + irank + nranks + ".bin", dirichlet_mask, N, 3);
    writeToFileBinary(writePath + "/dirichlet_values" + irank + nranks + ".bin", dirichlet_values, N, 3);
    writeToFileBinary(writePath + "/boundary_id" + irank + nranks + ".bin", boundary_id, N, 1);
    if (rank == 0) write_bc_metadata(writePath);

    // Writing number of elements, gll points per element, and product of the two  
    if (rank == 0) writeToFile(writePath + "/Np" + irank + nranks, &mesh->Np, 1, 1);

    // Writing element-local edge index as text file (small)
    if (rank == 0) writeToFile(writePath + "/edge_index_element_local", edge_index_local, num_edges_local, 2);
    if (rank == 0) writeToFile(writePath + "/edge_index_element_local_vertex", edge_index_local_vertex, num_vertices_local, 2);

    // Write stacked conditional node features (N x nCondFeatures) if computed
    if (cond_node_features) {
        writeToFileBinary(writePath + "/cond_node_features" + irank + nranks + ".bin",
                          cond_node_features, N, nCondFeatures);
        if (rank == 0) {
            printf("Wrote cond_node_features (%d features:", nCondFeatures);
            for (const auto& f : condFeatureNames) printf(" %s", f.c_str());
            printf(") to %s\n", writePath.c_str());
        }
    }
}

#ifdef NEKRS_ENABLE_SMARTREDIS
void gnn_t::gnnWriteDB(smartredis_client_t* client)
{
    if (verbose) printf("[RANK %d] -- in gnnWriteDB() \n", rank);
    MPI_Comm &comm = platform->comm.mpiComm;
    unsigned long int num_nodes = N;
    unsigned long int num_edg = num_edges;
    unsigned long int num_edg_l = num_edges_local;
    unsigned long int num_vert_l = num_vertices_local;
    std::string irank = "_rank_" + std::to_string(rank);
    std::string nranks = "_size_" + std::to_string(size);

    // Writing the graph data
    client->_client->put_tensor("pos_node" + irank + nranks, pos_node, {3,num_nodes},
                    SRTensorTypeDouble, SRMemLayoutContiguous);
    client->_client->put_tensor("local_unique_mask" + irank + nranks, local_unique_mask, {num_nodes},
                    SRTensorTypeInt32, SRMemLayoutContiguous);
    client->_client->put_tensor("halo_unique_mask" + irank + nranks, halo_unique_mask, {num_nodes},
                    SRTensorTypeInt32, SRMemLayoutContiguous);
    client->_client->put_tensor("global_ids" + irank + nranks, mesh->globalIds, {num_nodes,1},
                    SRTensorTypeInt64, SRMemLayoutContiguous);
    
    // Writing edge information
    client->_client->put_tensor("edge_index" + irank + nranks, edge_index, {2,num_edg},
                    SRTensorTypeInt32, SRMemLayoutContiguous);

    // Boundary-condition structure
    client->_client->put_tensor("periodic_shift" + irank + nranks, periodic_shift, {3,num_nodes},
                    SRTensorTypeDouble, SRMemLayoutContiguous);
    client->_client->put_tensor("pos_canonical" + irank + nranks, pos_canonical, {3,num_nodes},
                    SRTensorTypeDouble, SRMemLayoutContiguous);
    client->_client->put_tensor("edge_disp" + irank + nranks, edge_disp, {3,num_edg},
                    SRTensorTypeDouble, SRMemLayoutContiguous);
    client->_client->put_tensor("dirichlet_mask" + irank + nranks, dirichlet_mask, {3,num_nodes},
                    SRTensorTypeInt32, SRMemLayoutContiguous);
    client->_client->put_tensor("dirichlet_values" + irank + nranks, dirichlet_values, {3,num_nodes},
                    SRTensorTypeDouble, SRMemLayoutContiguous);
    client->_client->put_tensor("boundary_id" + irank + nranks, boundary_id, {num_nodes},
                    SRTensorTypeInt32, SRMemLayoutContiguous);

    // Writing some graph statistics
    client->_client->put_tensor("Np" + irank + nranks, &mesh->Np, {1},
                    SRTensorTypeInt32, SRMemLayoutContiguous);

    MPI_Barrier(comm);
    if (verbose) printf("[RANK %d] -- done sending graph data to DB \n", rank);
}
#endif // NEKRS_ENABLE_SMARTREDIS

void gnn_t::gnnWriteADIOS(adios_client_t* client)
{
    MPI_Comm &comm = platform->comm.mpiComm;
#if defined(NEKRS_ENABLE_ADIOS)
    if (verbose && rank == 0) printf("[RANK %d] -- in gnnWriteADIOS() \n", rank);
    unsigned long _size = size;
    unsigned long _rank = rank;
    client->_num_dim = mesh->dim;

    // Get global size of data
    hlong _N, _num_edges, _field_offset;
    hlong global_N, global_num_edges, global_field_offset;
    _N = N;
    _num_edges = num_edges;
    _field_offset = fieldOffset;
    MPI_Allreduce(&_N, &global_N, 1, MPI_HLONG, MPI_SUM, comm);
    MPI_Allreduce(&_num_edges, &global_num_edges, 1, MPI_HLONG, MPI_SUM, comm);
    MPI_Allreduce(&_field_offset, &global_field_offset, 1, MPI_HLONG, MPI_SUM, comm);
    client->_N = _N;
    client->_global_N = global_N;
    client->_num_edges = _num_edges;
    client->_global_num_edges = global_num_edges;
    client->_field_offset = _field_offset;
    client->_global_field_offset = global_field_offset;

    // Gather size of data
    hlong* gathered_N = new hlong[size];
    hlong* gathered_num_edges = new hlong[size];
    hlong* gathered_field_offset = new hlong[size];
    hlong offset_N = 0;
    hlong offset_num_edges = 0;
    hlong offset_field_offset = 0;
    MPI_Allgather(&_N, 1, MPI_HLONG, gathered_N, 1, MPI_HLONG, comm);
    MPI_Allgather(&_num_edges, 1, MPI_HLONG, gathered_num_edges, 1, MPI_HLONG, comm);
    MPI_Allgather(&_field_offset, 1, MPI_HLONG, gathered_field_offset, 1, MPI_HLONG, comm);
    for (int i=0; i<rank; i++) {
        offset_N += gathered_N[i];
        offset_num_edges += gathered_num_edges[i];
        offset_field_offset += gathered_field_offset[i];
    }
    client->_offset_N = offset_N;
    client->_offset_num_edges = offset_num_edges;
    client->_offset_field_offset = offset_field_offset;

    // Define ADIOS2 variables to send
    auto posFloats = client->_write_io.DefineVariable<dfloat>("pos_node", 
                                                            {client->_global_N * client->_num_dim}, 
                                                            {client->_offset_N * client->_num_dim}, 
                                                            {client->_N * client->_num_dim});
    auto locInts = client->_write_io.DefineVariable<dlong>("local_unique_mask", 
                                                            {client->_global_N}, 
                                                            {client->_offset_N}, 
                                                            {client->_N});
    auto haloInts = client->_write_io.DefineVariable<dlong>("halo_unique_mask", 
                                                            {client->_global_N}, 
                                                            {client->_offset_N}, 
                                                            {client->_N});
    auto globInts = client->_write_io.DefineVariable<hlong>("global_ids", 
                                                            {client->_global_N}, 
                                                            {client->_offset_N}, 
                                                            {client->_N});
    auto edgeInts = client->_write_io.DefineVariable<dlong>("edge_index", 
                                                            {client->_global_num_edges * 2}, 
                                                            {client->_offset_num_edges * 2}, 
                                                            {client->_num_edges * 2});
    auto shiftFloats = client->_write_io.DefineVariable<dfloat>("periodic_shift",
                                                            {client->_global_N * 3},
                                                            {client->_offset_N * 3},
                                                            {client->_N * 3});
    auto canonFloats = client->_write_io.DefineVariable<dfloat>("pos_canonical",
                                                            {client->_global_N * 3},
                                                            {client->_offset_N * 3},
                                                            {client->_N * 3});
    auto edgeDispFloats = client->_write_io.DefineVariable<dfloat>("edge_disp",
                                                            {client->_global_num_edges * 3},
                                                            {client->_offset_num_edges * 3},
                                                            {client->_num_edges * 3});
    auto dirMaskInts = client->_write_io.DefineVariable<dlong>("dirichlet_mask",
                                                            {client->_global_N * 3},
                                                            {client->_offset_N * 3},
                                                            {client->_N * 3});
    auto dirValFloats = client->_write_io.DefineVariable<dfloat>("dirichlet_values",
                                                            {client->_global_N * 3},
                                                            {client->_offset_N * 3},
                                                            {client->_N * 3});
    auto bidInts = client->_write_io.DefineVariable<dlong>("boundary_id",
                                                            {client->_global_N},
                                                            {client->_offset_N},
                                                            {client->_N});
    // Global (0-based) element id of each local element, one entry per element in
    // writer-rank order, so model outputs can be written back as .f files.
    hlong _nel = mesh->Nelements, global_nel = 0, offset_nel = 0;
    MPI_Allreduce(&_nel, &global_nel, 1, MPI_HLONG, MPI_SUM, comm);
    MPI_Exscan(&_nel, &offset_nel, 1, MPI_HLONG, MPI_SUM, comm);
    if (rank == 0) offset_nel = 0;
    std::vector<hlong> global_element_ids(mesh->Nelements);
    for (dlong e = 0; e < mesh->Nelements; e++) {
        global_element_ids[e] = static_cast<hlong>(nek::localElementIdToGlobal(e));
    }
    auto eidInts = client->_write_io.DefineVariable<hlong>("global_element_ids",
                                                            {(size_t)global_nel},
                                                            {(size_t)offset_nel},
                                                            {(size_t)_nel});
    // Conditional node features, component-major per writer block like pos_node.
    adios2::Variable<dfloat> condFloats;
    if (cond_node_features) {
        const size_t nc = nCondFeatures;
        condFloats = client->_write_io.DefineVariable<dfloat>("cond_node_features",
                                                            {client->_global_N * nc},
                                                            {client->_offset_N * nc},
                                                            {client->_N * nc});
    }
    // Periodic lattice vectors (the periodic_vectors text file of gnnWrite):
    // periodic_info = {translational, count}, rank 0 only.
    const int nPerVec = static_cast<int>(periodic_vectors.size());
    int periodic_info[2] = {periodic_translational ? 1 : 0, nPerVec};
    std::vector<double> periodic_flat;
    for (const auto &v : periodic_vectors) periodic_flat.insert(periodic_flat.end(), v.begin(), v.end());
    auto perInfoInts = client->_write_io.DefineVariable<int>("periodic_info", {2}, {0}, {2});
    adios2::Variable<double> perVecFloats;
    if (nPerVec > 0) {
        perVecFloats = client->_write_io.DefineVariable<double>("periodic_vectors",
                                                            {(size_t)(3 * nPerVec)}, {0},
                                                            {(size_t)(3 * nPerVec)});
    }
    auto NpInts = client->_write_io.DefineVariable<dlong>("Np", {1}, {0}, {1});
    auto NInts = client->_write_io.DefineVariable<hlong>("N", {_size}, {0}, {_size});
    auto numedgesInts = client->_write_io.DefineVariable<hlong>("num_edges", {_size}, {0}, {_size});
    auto fieldOffsetInts = client->_write_io.DefineVariable<hlong>("field_offset", {_size}, {0}, {_size});

    // Write the graph data
    adios2::Engine graphWriter = client->_write_io.Open("graph_tmp.bp", adios2::Mode::Write);
    graphWriter.BeginStep();

    graphWriter.Put<dfloat>(posFloats, pos_node);
    graphWriter.Put<dlong>(locInts, local_unique_mask);
    graphWriter.Put<dlong>(haloInts, halo_unique_mask);
    graphWriter.Put<hlong>(globInts, mesh->globalIds);
    graphWriter.Put<dlong>(edgeInts, edge_index);
    graphWriter.Put<dfloat>(shiftFloats, periodic_shift);
    graphWriter.Put<dfloat>(canonFloats, pos_canonical);
    graphWriter.Put<dfloat>(edgeDispFloats, edge_disp);
    graphWriter.Put<dlong>(dirMaskInts, dirichlet_mask);
    graphWriter.Put<dfloat>(dirValFloats, dirichlet_values);
    graphWriter.Put<dlong>(bidInts, boundary_id);
    graphWriter.Put<hlong>(eidInts, global_element_ids.data());
    if (cond_node_features) graphWriter.Put<dfloat>(condFloats, cond_node_features);
    if (rank == 0) {
        graphWriter.Put<int>(perInfoInts, periodic_info);
        if (nPerVec > 0) graphWriter.Put<double>(perVecFloats, periodic_flat.data());
        graphWriter.Put<dlong>(NpInts, &mesh->Np);
        graphWriter.Put<hlong>(NInts, gathered_N);
        graphWriter.Put<hlong>(numedgesInts, gathered_num_edges);
        graphWriter.Put<hlong>(fieldOffsetInts, gathered_field_offset);
    }

    graphWriter.EndStep();
    graphWriter.Close();
    delete[] gathered_N;
    delete[] gathered_num_edges;
    delete[] gathered_field_offset;
    MPI_Barrier(comm);
    if (rank == 0) {
        std::rename("graph_tmp.bp", "graph.bp");
    }
    if (verbose and rank == 0) printf("[RANK %d] -- done sending graph data \n", rank);
#else
    if (verbose and rank == 0) printf("[RANK %d] -- ADIOS is not enabled!, Falling back to binary write.\n", rank);
    fflush(stdout);
    gnnWrite();
#endif
}

// Equivalent of writeToFile or writeToFileBinary but write to ADIOS2 BP5 format
// Write one snapshot -- one ADIOS step -- of an arbitrary set of fields into the
// BP5 training data file.
// NOTE: gnnWriteADIOS() must have run first. 
void gnn_t::writeToFileBP(nrs_t* nrs,
                          adios_client_t* client,
                          const std::vector<bpField_t>& fields,
                          dfloat time,
                          int tstep)
{
#if defined(NEKRS_ENABLE_ADIOS)
    MPI_Comm &comm = platform->comm.mpiComm;

    if (fields.empty()) {
        if (rank == 0) {
            printf("[GNN WRITE BP] -- Error: no fields given to writeToFileBP\n");
        }
        fflush(stdout);
        MPI_Abort(comm, 1);
    }

    // Idempotent, so the UDF does not have to special-case its first step.
    client->openDataFile();

    if (rank == 0) {
        printf("[GNN WRITE BP] -- Writing snapshot at tstep %d and physical time %g \n",
               tstep, time);
    }

    client->beginDataStep();
    for (const auto& f : fields) {
        // One buffer per name, sized on first sight of that name. A given name
        // must keep its component count for the life of the file -- the ADIOS
        // variable is defined once, on the first step that puts it.
        auto it = bp_buffers.find(f.name);
        if (it == bp_buffers.end()) {
            it = bp_buffers.emplace(f.name, new dfloat[f.num_dim * fieldOffset]()).first;
        }
        interpolateField(nrs, const_cast<occa::memory&>(f.o_field), it->second, f.num_dim);
        client->putField(f.name, it->second, f.num_dim);
    }
    client->putScalar("tstep", tstep);
    client->putScalar("time", time);
    client->endDataStep();

    MPI_Barrier(comm);
    if (rank == 0 and verbose) {
        printf("[GNN WRITE BP] -- Done writing snapshot\n");
    }
#else
    if (rank == 0) printf("[RANK %d] -- Error: Adios is not enabled!\n", rank);
    fflush(stdout);
    MPI_Abort(platform->comm.mpiComm, 1);
#endif
}

void gnn_t::get_node_positions()
{
    if (verbose) printf("[RANK %d] -- in get_node_positions() \n", rank);
    auto [x, y, z] = mesh->xyzHost();
    for (int n=0; n < N; n++)
    {
        pos_node[n + 0*N] = x[n];
        pos_node[n + 1*N] = y[n];
        pos_node[n + 2*N] = z[n];
    }
}

void gnn_t::get_node_element_ids()
{
    if (verbose) printf("[RANK %d] -- in get_node_element_ids() \n", rank);
    for (int e = 0; e < mesh->Nelements; e++) // loop through the element 
    {
        for (int i = 0; i < mesh->Np; i++) // loop through the gll nodes 
        {
            node_element_ids[e * mesh->Np + i] = e;
        } 
    }
}

void gnn_t::get_node_masks()
{
	if (verbose) printf("[RANK %d] -- in get_node_masks() \n", rank);

    hlong *ids =  mesh->globalIds; // global node ids 
    MPI_Comm &comm = platform->comm.mpiComm; // mpi comm 
    occa::device device = platform->device.occaDevice(); // occa device 

    //use the host gs to find what nodes are local to this rank
    int *minRank = (int *) calloc(N,sizeof(int));
    int *maxRank = (int *) calloc(N,sizeof(int));
    hlong *flagIds   = (hlong *) calloc(N,sizeof(hlong));

    // Pre-fill the min and max ranks
    for (dlong i=0; i<N; i++)
    {   
        minRank[i] = rank;
        maxRank[i] = rank;
        flagIds[i] = ids[i];
    }   

    ogsHostGatherScatter(minRank, ogsInt, ogsMin, ogs->hostGsh); //minRank[n] contains the smallest rank taking part in the gather of node n
    ogsHostGatherScatter(maxRank, ogsInt, ogsMax, ogs->hostGsh); //maxRank[n] contains the largest rank taking part in the gather of node n
    ogsGsUnique(flagIds, N, comm); //one unique node in each group is 'flagged' kept positive while others are turned negative.

    //count local and halo nodes
    int Nlocal = 0; //  number of local nodes
    int Nhalo = 0; // number of halo nodes
    int NownedHalo = 0; //  number of owned halo nodes
    int NlocalGather = 0; // number of local gathered nodes
    int NhaloGather = 0; // number of halo gathered nodes
    for (dlong i=0;i<N;i++)
    {
        if (ids[i]==0) continue;
        if ((minRank[i]!=rank)||(maxRank[i]!=rank))
        {
            Nhalo++;
            if (flagIds[i]>0)
            {
                NownedHalo++;
            }
        }
        else
        {
            Nlocal++;
        }
    }

    // SB: test 
    if (verbose) {
        printf("[RANK %d] -- \tN: %d \n", rank, N);
        printf("[RANK %d] -- \tNlocal: %d \n", rank, Nlocal);
        printf("[RANK %d] -- \tNhalo: %d \n", rank, Nhalo);
        fflush(stdout);
    }

    // ~~~~ For parsing the local coincident nodes
    if (Nlocal)
    {
        localNodes = (parallelNode_t*) calloc(Nlocal,sizeof(parallelNode_t));
        dlong cnt=0;
        for (dlong i=0;i<N;i++) // loop through all nodes
        {
            if (ids[i]==0) continue; // skip internal (unique) nodes

            if ((minRank[i]==rank)&&(maxRank[i]==rank))
            {
                localNodes[cnt].localId = i; // the local node id
                localNodes[cnt].baseId  = ids[i]; // the global node id
                localNodes[cnt].owned   = 0; // flag
                cnt++;
            }
        }

        // sort based on base ids then local id
        qsort(localNodes, Nlocal, sizeof(parallelNode_t), compareBaseId);

        // get the number of nodes to be gathered
        int freq = 0;
        NlocalGather = 0;
        localNodes[0].newId = 0; // newId is a "new" global node ID, starting at 0 from node 0
        localNodes[0].owned = 1; // a flag specifying that this is the owner node
        for (dlong i=1; i < Nlocal; i++)
        {
            int s = 0;
            // if the global node id of current node is not equal to previous, then assign as new owner
            if (localNodes[i].baseId != localNodes[i-1].baseId)
            {   
                NlocalGather++;
                s = 1;
            }
            localNodes[i].newId = NlocalGather; // interpret as cluster ids
            localNodes[i].owned = s;
        }
        NlocalGather++;
 

        // // SB: testing things out 
        // for (dlong i=0; i < Nlocal; i++)
        // {
        //     if (verbose) printf("[RANK %d] --- Local ID: %d \t Global ID: %d \t New ID: %d \n", 
        //             rank, localNodes[i].localId, localNodes[i].baseId, localNodes[i].newId);
        // }
        if (verbose) std::cout << "[RANK  " << rank << "] -- NlocalGather: " << NlocalGather << std::endl;
   
        // ~~~~ get the mask to move from coincident to non-coincident representation.
        // first, sort based on local ids
        qsort(localNodes, Nlocal, sizeof(parallelNode_t), compareLocalId); 

        // local_unique_mask: [N x 1] array
        // -- 1 if this is a local node we keep
        // -- 0 if this is a local node we discard

        // Loop through all local nodes
        for (dlong i=0;i<N;i++) // loop through all nodes
        {
            if (ids[i]==0) // this indicates an internal node
            {
                local_unique_mask[i] = 1;
            }
            else
            {
                local_unique_mask[i] = 0;
            }
        }

        // Loop through local coincident nodes
        // -- THIS DOES NOT INCLUDE HALO NODES
        for (dlong i=0; i < Nlocal; i++)
        {
            dlong local_id = localNodes[i].localId; // the local node id
            if (localNodes[i].owned == 1)
            {
                local_unique_mask[local_id] = 1;
            }
        }

        // ~~~~ Add additional graph node neighbors for coincident LOCAL nodes 
        // Store the coincident node Ids  
        std::vector<dlong> coincidentOwn[NlocalGather]; // each element is a vector of localIds belonging to the same globalID 
        std::vector<std::vector<dlong>> coincidentNei[NlocalGather]; // each element is a vector of vectors, containing the neighbor IDs of the corresponding localIDs. 
        for (dlong i = 0; i < Nlocal; i++)
        {
            // get the newID:
            dlong nid = localNodes[i].newId;

            // get the localID
            dlong lid = localNodes[i].localId;

            // get the graph node 
            graphNode_t node = graphNodes[lid];
            
            // place owner id in list  
            coincidentOwn[nid].push_back(node.localId); // each element contains an integer

            // place neighbor vector in list 
            coincidentNei[nid].push_back(node.nbrIds); // each element contains a vector 
        }

        // populate hash-table for global-to-local ID lookups 
        std::unordered_map<dlong, std::set<dlong>> globalToLocalMap;
        for (dlong i = 0; i < Nlocal; ++i)
        {
            dlong lid = localNodes[i].localId;
            hlong gid = localNodes[i].baseId; 
            globalToLocalMap[gid].insert(lid);
        }

        // SB: new neighbor modification 
        cnt = num_edges; 
        for (dlong i = 0; i < Nlocal; i++)
        {
            dlong lid = localNodes[i].localId; // localId of node  
            dlong nid = localNodes[i].newId; // newID of node  
            hlong gid = localNodes[i].baseId; // globalID of node 

            graphNode_t node_i = graphNodes[lid]; // graph node 
            
            // printf("node_%d -- localId = %d \t newId = %d \n", i, lid, nid);
            std::vector<dlong> same_ids = coincidentOwn[nid]; 

            for (dlong j = 0; j < same_ids.size(); j++)
            {
                graphNode_t node_j = graphNodes[same_ids[j]]; // graph node that has same local id  
                
                // printf("\t node_%d -- localId = %d \t same_ids[j] = %d \t newId = %d \n", j, node_j.localId, same_ids[j], nid);

                if (node_j.localId != node_i.localId) // if they are different nodes 
                { 
                    for (dlong k = 0; k < node_j.nbrIds.size(); k++) // loop through node j nei
                    {
                        if (std::find(  graphNodes[lid].nbrIds.begin(), 
                                        graphNodes[lid].nbrIds.end(), 
                                        node_j.nbrIds[k]  ) != graphNodes[lid].nbrIds.end() ) 
                        {
                            // node_j.nbrIds[k] is present in nbrIds, so skip 
                            continue; 
                        } 
                        else // node_j.nbrIds[k] is not present in nbrIds, so add 
                        {
                            if (node_i.localId != node_j.nbrIds[k]) // no self-loops 
                            { 
                                graphNodes[lid].nbrIds.push_back( node_j.nbrIds[k] );
                                graphNodes[lid].nbrDisp.push_back( node_j.nbrDisp[k] ); // same physical point as node_i
                                num_edges++; 
                            }
                        }
                    }
                }
            }

            // Append neighbor list with all other nodes sharing same global Id
            for (dlong j = 0; j < graphNodes[lid].nbrIds.size(); j++)
            {
                dlong added_id_local = graphNodes[lid].nbrIds[j]; // local id of nei 
                hlong added_id_global = graphNodes[added_id_local].baseId; // global id of nei 
                const std::array<dfloat, 3> added_disp = graphNodes[lid].nbrDisp[j]; // copy: vector may grow below
                for (dlong additional_id : globalToLocalMap[added_id_global]) // for all local ids with the same global id as "added_id_global" 
                {
                    if (std::find(  graphNodes[lid].nbrIds.begin(), 
                                    graphNodes[lid].nbrIds.end(), 
                                    additional_id  ) != graphNodes[lid].nbrIds.end() ) 
                    {
                        // additional_id is present in nbrIds, so skip 
                        continue; 
                    } 
                    else // additional_id is not present in nbrIds, so add 
                    {
                        if (graphNodes[lid].localId != additional_id) // no self-loops 
                        { 
                            graphNodes[lid].nbrIds.push_back( additional_id );
                            graphNodes[lid].nbrDisp.push_back( added_disp ); // coincident copy of the neighbour
                            num_edges++; 
                        }
                    }
                }
            }

        }
        num_edges = cnt; 
    }
    else // dummy 
    {
        localNodes = (parallelNode_t*) calloc(1,sizeof(parallelNode_t));
    }

    // ~~~~ For parsing the halo coincident nodes 
    {
        haloNodes = (parallelNode_t*) calloc(Nhalo+1,sizeof(parallelNode_t));
        dlong cnt=0;
        for (dlong i=0;i<N;i++) // loop through all GLL points
        {   
            if (ids[i]==0) continue; // skip unique points
            if ((minRank[i]!=rank)||(maxRank[i]!=rank)) // add if the coinc. node is on another rank
            {   
                haloNodes[cnt].localId = i; // local node ID of the halo node
                haloNodes[cnt].baseId  = flagIds[i]; // global node ID of the halo node
                haloNodes[cnt].owned   = 0; // is this the owner node
                cnt++;
            }   
        }   
            
        if(Nhalo)
        {
            qsort(haloNodes, Nhalo, sizeof(parallelNode_t), compareBaseId);

            //move the flagged node to the lowest local index if present
            cnt = 0;
            NhaloGather=0;
            haloNodes[0].newId = 0;
            haloNodes[0].owned = 1;

            for (dlong i=1;i<Nhalo;i++)
            {
                int s = 0;
                if (abs(haloNodes[i].baseId)!=abs(haloNodes[i-1].baseId))
                { //new gather node
                    s = 1;
                    cnt = i;
                    NhaloGather++;
                }
                haloNodes[i].owned = s;
                haloNodes[i].newId = NhaloGather;
                if (haloNodes[i].baseId>0)
                {
                    haloNodes[i].baseId   = -abs(haloNodes[i].baseId);
                    haloNodes[cnt].baseId =  abs(haloNodes[cnt].baseId);
                }
            }
            NhaloGather++;

            // sort based on local ids
            qsort(haloNodes, Nhalo, sizeof(parallelNode_t), compareLocalId);

            // ~~~~ Gets the mask 
            for (dlong i = 0; i < Nhalo; i++)
            {
                // Fill halo nodes 
                // halo_unique_mask: [N x 1] integer array  
                // -- 1 if this is a halo (nonlocal) node we keep 
                // -- 0 if this is a halo (nonlocal) node we discard 
                dlong local_id = haloNodes[i].localId;
                if (haloNodes[i].owned == 1) // if this is the owner node
                {
                    halo_unique_mask[local_id] = 1;
                }
            }



            // SB -- new neighbor modifications here 
            
            // ~~~~ Add additional graph node neighbors for coincident HALO nodes
            // Store the coincident node Ids  
            std::vector<dlong> coincidentOwnHalo[NhaloGather];
            std::vector<std::vector<dlong>> coincidentNeiHalo[NhaloGather];
            for (dlong i = 0; i < Nhalo; i++)
            {
                // get the newID:
                dlong nid = haloNodes[i].newId;

                // get the localID
                dlong lid = haloNodes[i].localId;

                // get the graph node 
                graphNode_t node = graphNodes[lid];
                
                // place owner id in list  
                coincidentOwnHalo[nid].push_back(node.localId); // each element contains an integer

                // place neighbor vector in list 
                coincidentNeiHalo[nid].push_back(node.nbrIds); // each element contains a vector 
            }
            
            // populate hash-table for global-to-local ID lookups 
            std::unordered_map<dlong, std::set<dlong>> globalToLocalMapHalo;
            for (dlong i = 0; i < Nhalo; ++i)
            {
                dlong lid = haloNodes[i].localId;
                hlong gid = abs(haloNodes[i].baseId); 

                // get the globalId from graphNode (baseIds have some negative signs in "haloNodes") 
                // hlong gid = graphNodes[lid].baseId;

                globalToLocalMapHalo[gid].insert(lid);
            }

            // SB: new neighbor modification 
            cnt = num_edges; 
            for (dlong i = 0; i < Nhalo; i++)
            {
                dlong lid = haloNodes[i].localId; // localId of node  
                dlong nid = haloNodes[i].newId; // newID of node  
                hlong gid = abs(haloNodes[i].baseId); // globalID of node 

                graphNode_t node_i = graphNodes[lid]; // graph node 
                
                // printf("node_%d -- localId = %d \t newId = %d \n", i, lid, nid);
                std::vector<dlong> same_ids = coincidentOwnHalo[nid]; 

                for (dlong j = 0; j < same_ids.size(); j++)
                {
                    graphNode_t node_j = graphNodes[same_ids[j]]; // graph node that has same local id  
                    
                    // if (rank == 0) printf("\t node_%d -- localId = %d \t same_ids[j] = %d \t newId = %d \n", j, node_j.localId, same_ids[j], nid);

                    if (node_j.localId != node_i.localId) // if they are different nodes 
                    { 
                        for (dlong k = 0; k < node_j.nbrIds.size(); k++) // loop through node j nei
                        {
                            if (std::find(  graphNodes[lid].nbrIds.begin(), 
                                            graphNodes[lid].nbrIds.end(), 
                                            node_j.nbrIds[k]  ) != graphNodes[lid].nbrIds.end() ) 
                            {
                                // node_j.nbrIds[k] is present in nbrIds, so skip 
                                continue; 
                            } 
                            else // node_j.nbrIds[k] is not present in nbrIds, so add 
                            {
                                if (node_i.localId != node_j.nbrIds[k]) // no self-loops 
                                { 
                                    graphNodes[lid].nbrIds.push_back( node_j.nbrIds[k] );
                                    graphNodes[lid].nbrDisp.push_back( node_j.nbrDisp[k] ); // same physical point as node_i
                                    num_edges++; 
                                }
                            }
                        }
                    }
                }

                // Append neighbor list with all other nodes sharing same global Id
                for (dlong j = 0; j < graphNodes[lid].nbrIds.size(); j++)
                {
                    dlong added_id_local = graphNodes[lid].nbrIds[j]; // local id of nei 
                    hlong added_id_global = graphNodes[added_id_local].baseId; // global id of nei 
                    const std::array<dfloat, 3> added_disp = graphNodes[lid].nbrDisp[j]; // copy: vector may grow below
                    for (dlong additional_id : globalToLocalMapHalo[added_id_global]) // for all local ids with the same global id as "added_id_global" 
                    {
                        if (std::find(  graphNodes[lid].nbrIds.begin(), 
                                        graphNodes[lid].nbrIds.end(), 
                                        additional_id  ) != graphNodes[lid].nbrIds.end() ) 
                        {
                            // additional_id is present in nbrIds, so skip 
                            continue; 
                        } 
                        else // additional_id is not present in nbrIds, so add 
                        {
                            if (graphNodes[lid].localId != additional_id) // no self-loops 
                            { 
                                graphNodes[lid].nbrIds.push_back( additional_id );
                                graphNodes[lid].nbrDisp.push_back( added_disp ); // coincident copy of the neighbour
                                num_edges++; 
                            }
                        }
                    }
                }
            }
            num_edges = cnt; 
        }
    }
    free(minRank); free(maxRank); free(flagIds);
}

void gnn_t::get_edge_index()
{
    if (verbose) printf("[RANK %d] -- in get_edge_index() \n", rank);

    // loop through graph nodes
    num_edges = 0;
    for (dlong i = 0; i < N; i++)
    {               
        dlong num_nbr = graphNodes[i].nbrIds.size();
        num_edges += num_nbr;
    }

    edge_index = new dlong[num_edges * 2]();
    edge_disp = new dfloat[num_edges * 3]();

    hlong c = 0;
    for (dlong i = 0; i < N; i++)
    {               
        int num_nbr = graphNodes[i].nbrIds.size();
        dlong idx_own = graphNodes[i].localId; 
                    
        for (int j = 0; j < num_nbr; j++)
        {           
            dlong idx_nei = graphNodes[i].nbrIds[j];
            edge_index[c+0*num_edges] = idx_nei;
            edge_index[c+1*num_edges] = idx_own;
            for (int d = 0; d < 3; d++) edge_disp[c + d*num_edges] = graphNodes[i].nbrDisp[j][d];
            c++;
        }
    }
}

void gnn_t::get_edge_index_element_local()
{
    if (verbose) printf("[RANK %d] -- in get_edge_index_element_local() \n", rank);

    num_edges_local = 0;
    for (int i = 0; i < mesh->Np; i++)
    {               
        int num_nbr = graphNodes_element[i].nbrIds.size();
        num_edges_local += num_nbr;
    }         
    
    edge_index_local = new dlong[num_edges_local * 2]();
    dlong c = 0;
    for (int i = 0; i < mesh->Np; i++)
    {               
        int num_nbr = graphNodes_element[i].nbrIds.size();
        dlong idx_own = graphNodes_element[i].localId; 
        for (int j = 0; j < num_nbr; j++)
        {           
            dlong idx_nei = graphNodes_element[i].nbrIds[j];  
            edge_index_local[c+0*num_edges_local] = idx_nei;
            edge_index_local[c+1*num_edges_local] = idx_own;
            c++;
        }
    }         
}

void gnn_t::get_edge_index_element_local_vertex()
{
    if (verbose) printf("[RANK %d] -- in get_edge_index_element_local_vertex() \n", rank);

    // loop through vertex node indices
    int n_vertex_nodes = 8;
    num_vertices_local = n_vertex_nodes * n_vertex_nodes;
    edge_index_local_vertex = new dlong[num_vertices_local * 2]();
    int c = 0;
    for (int i = 0; i < n_vertex_nodes; i++)
    {
        dlong idx_own = mesh->vertexNodes[i];  
        for (int j = 0; j < n_vertex_nodes; j++)
        {
            dlong idx_nei = mesh->vertexNodes[j];
            edge_index_local_vertex[c+0*num_vertices_local] = idx_nei;
            edge_index_local_vertex[c+1*num_vertices_local] = idx_own;
            c++;
        }
    }
}


void gnn_t::write_edge_index(const std::string& filename)
{
    if (verbose) printf("[RANK %d] -- in write_edge_index() \n", rank);

    std::cout << "Writing file: " << filename << std::endl;
    std::ofstream file_cpu(filename);
    if (!file_cpu.is_open())
    {
        std::cout << "Error opening file." << std::endl;
        exit(1);
    }
                    
    // loop through graph nodes
    for (int i = 0; i < N; i++)
    {               
        int num_nbr = graphNodes[i].nbrIds.size();
        dlong idx_own = graphNodes[i].localId; 
                    
        for (int j = 0; j < num_nbr; j++)
        {           
            dlong idx_nei = graphNodes[i].nbrIds[j];  
            file_cpu << idx_nei << '\t' << idx_own << '\n'; 
        }
    }           
}

void gnn_t::write_edge_index_binary(const std::string& filename)
{
    if (verbose) printf("[RANK %d] -- in write_edge_index() \n", rank);

    std::cout << "Writing file: " << filename << std::endl;
    std::ofstream file_cpu(filename, std::ios::binary);
    if (!file_cpu.is_open())
    {
        std::cout << "Error opening file." << std::endl;
        exit(1);
    }
                    
    // loop through graph nodes
    for (int i = 0; i < N; i++)
    {               
        int num_nbr = graphNodes[i].nbrIds.size();
        dlong idx_own = graphNodes[i].localId; 
                    
        for (int j = 0; j < num_nbr; j++)
        {           
            dlong idx_nei = graphNodes[i].nbrIds[j];  
            // file_cpu << idx_nei << '\t' << idx_own << '\n'; 
            file_cpu.write(reinterpret_cast<const char*>(&idx_nei), sizeof(dlong));
            file_cpu.write(reinterpret_cast<const char*>(&idx_own), sizeof(dlong));
        }
    }           
}

void gnn_t::write_edge_index_element_local(const std::string& filename)
{
    if (verbose) printf("[RANK %d] -- in write_edge_index_element_local() \n", rank);

    std::cout << "Writing file: " << filename << std::endl;
    std::ofstream file_cpu(filename);
    if (!file_cpu.is_open())
    {
        std::cout << "Error opening file." << std::endl;
        exit(1);
    }

    // loop through graph nodes
    for (int i = 0; i < mesh->Np; i++)
    {               
        int num_nbr = graphNodes_element[i].nbrIds.size();
        dlong idx_own = graphNodes_element[i].localId; 
                    
        for (int j = 0; j < num_nbr; j++)
        {           
            dlong idx_nei = graphNodes_element[i].nbrIds[j];  
            file_cpu << idx_nei << '\t' << idx_own << '\n'; 
        }
    }           
} 

void gnn_t::write_edge_index_element_local_vertex(const std::string& filename)
{
    if (verbose) printf("[RANK %d] -- in write_edge_index_element_local_vertex() \n", rank);

    std::cout << "Writing file: " << filename << std::endl;
    std::ofstream file_cpu(filename);
    if (!file_cpu.is_open())
    {
        std::cout << "Error opening file." << std::endl;
        exit(1);
    }

    // loop through vertex node indices 
    int n_vertex_nodes = 8; 
    for (int i = 0; i < n_vertex_nodes; i++)
    {
        dlong idx_own = mesh->vertexNodes[i];  
        for (int j = 0; j < n_vertex_nodes; j++)
        {
            dlong idx_nei = mesh->vertexNodes[j]; 
            file_cpu << idx_nei << '\t' << idx_own << '\n';
        }
    }
}

void gnn_t::write_edge_index_element_local_vertex_binary(const std::string& filename)
{
    if (verbose) printf("[RANK %d] -- in write_edge_index_element_local_vertex_binary() \n", rank);

    std::cout << "Writing file: " << filename << std::endl;
    std::ofstream file_cpu(filename, std::ios::binary);
    if (!file_cpu.is_open())
    {
        std::cout << "Error opening file." << std::endl;
        exit(1);
    }

    // loop through vertex node indices 
    int n_vertex_nodes = 8; 
    for (int i = 0; i < n_vertex_nodes; i++)
    {
        dlong idx_own = mesh->vertexNodes[i];  
        for (int j = 0; j < n_vertex_nodes; j++)
        {
            dlong idx_nei = mesh->vertexNodes[j]; 
            // file_cpu << idx_nei << '\t' << idx_own << '\n';
            file_cpu.write(reinterpret_cast<const char*>(&idx_nei), sizeof(dlong));
            file_cpu.write(reinterpret_cast<const char*>(&idx_own), sizeof(dlong));
        }
    }
}

void gnn_t::get_wall_distance(dfloat* dest)
{
    MPI_Comm &comm = platform->comm.mpiComm;

    // Auto-detect wall boundary IDs from the velocity boundary type map
    const int nBIDs = bcMap::size("velocity");
    std::vector<dlong> wallBIDs;
    for (int bid = 1; bid <= nBIDs; bid++) {
        if (bcMap::id(bid, "velocity") == bcMap::bcTypeW) {
            wallBIDs.push_back(bid);
        }
    }

    if (wallBIDs.empty()) {
        if (rank == 0) printf("WARNING: wallDistance requested but no wall boundaries (bcTypeW) found.\n");
        for (dlong i = 0; i < N; i++) dest[i] = 0.0;
        return;
    }

    if (rank == 0 && verbose) {
        printf("Computing wall distance (wall BIDs:");
        for (auto b : wallBIDs) printf(" %lld", (long long)b);
        printf(") ...\n");
    }

    // Compute on the fine (nekRS) mesh — it has EToB, vmapM, and distance kernels
    auto dist_host = nekMesh->minDistance(wallBIDs, "cheap_dist");

    if (gnnMeshPOrder == nekMeshPOrder) {
        // Same mesh: copy directly
        for (dlong i = 0; i < N; i++) dest[i] = dist_host[i];
    } else {
        // Interpolate from fine mesh to coarser GNN mesh
        std::vector<dfloat> dist_padded(nekFieldOffset, 0.0);
        for (dlong i = 0; i < (dlong)dist_host.size(); i++) dist_padded[i] = dist_host[i];

        auto o_dist = platform->device.malloc<dfloat>(nekFieldOffset);
        o_dist.copyFrom(dist_padded.data(), nekFieldOffset);

        auto o_tmp = platform->deviceMemoryPool.reserve<dfloat>(fieldOffset);
        nekMesh->interpolate(o_dist, mesh, o_tmp);

        dfloat* tmp = new dfloat[fieldOffset]();
        o_tmp.copyTo(tmp, fieldOffset);
        for (dlong i = 0; i < N; i++) dest[i] = tmp[i];

        o_dist.free();
        delete[] tmp;
    }

    if (rank == 0 && verbose) printf("Done computing wall distance.\n");
}

void gnn_t::get_inflow_distance(dfloat* dest)
{
    MPI_Comm &comm = platform->comm.mpiComm;

    if (rank == 0 && verbose) printf("Computing inflow distance (x - x_min) ...\n");

    // x-coordinates are stored at pos_node[0 .. N-1] (column-major layout)
    dfloat x_min_local = pos_node[0];
    for (dlong i = 1; i < N; i++) {
        if (pos_node[i] < x_min_local) x_min_local = pos_node[i];
    }
    dfloat x_min;
    MPI_Allreduce(&x_min_local, &x_min, 1, MPI_DOUBLE, MPI_MIN, comm);

    for (dlong i = 0; i < N; i++) {
        dest[i] = pos_node[i] - x_min;
    }

    if (rank == 0 && verbose) printf("Done computing inflow distance (x_min = %.6f).\n", x_min);
}

void gnn_t::get_y_coordinate(dfloat* dest)
{
    MPI_Comm &comm = platform->comm.mpiComm;

    if (rank == 0 && verbose) printf("Extracting y-coordinate ...\n");

    // y-coordinates are stored at pos_node[n + 1*N] (column-major layout)
    for (dlong i = 0; i < N; i++) {
        dest[i] = pos_node[i + 1*N];
    }

    if (rank == 0 && verbose) printf("Done extracting y-coordinate.\n");
}

void gnn_t::get_cond_node_features()
{
    // Allocate stacked array: N rows x nCondFeatures columns (column-major)
    cond_node_features = new dfloat[N * nCondFeatures]();

    int col = 0;
    for (const auto& feat : condFeatureNames) {
        dfloat* dest = cond_node_features + col * N; // pointer to column
        // Convert to lowercase for case-insensitive comparison
        std::string feat_lower = feat;
        std::transform(feat_lower.begin(), feat_lower.end(), feat_lower.begin(), ::tolower);
        
        if (feat_lower == "walldistance") {
            get_wall_distance(dest);
        } else if (feat_lower == "inflowdistance") {
            get_inflow_distance(dest);
        } else if (feat_lower == "ycoordinate") {
            get_y_coordinate(dest);
        } else {
            if (rank == 0) printf("WARNING: Unknown conditional feature '%s', skipping.\n", feat.c_str());
        }
        col++;
    }
}

void gnn_t::interpolateField(nrs_t* nrs, occa::memory& o_field_fine, dfloat* field_coarse, int dim)
{
    if (gnnMeshPOrder == nekMeshPOrder){
        o_field_fine.copyTo(field_coarse, dim * fieldOffset);
    } else if (gnnMeshPOrder < nekMeshPOrder){
        auto o_tmp = platform->deviceMemoryPool.reserve<dfloat>(fieldOffset);
        for (int i = 0; i < dim; i++) {
            nrs->mesh->interpolate(o_field_fine.slice(i * nrs->fieldOffset, nrs->fieldOffset), mesh, o_tmp);
            o_tmp.copyTo(field_coarse + i * fieldOffset, fieldOffset);
        }
    }
}

