#include <filesystem>
#include <thread>
#include <chrono>
#include <iostream>
#include <vector>
#include "adiosStreamer.hpp"

// Initialize the ADIOS2 client
adios_client_t::adios_client_t(MPI_Comm comm, nrs_t *nrs)
                               : _comm(comm)
{
#if defined(NEKRS_ENABLE_ADIOS)
    // Set nekrs object
    _nrs = nrs;

    // Set MPI rank and size
    MPI_Comm_rank(_comm, &_rank);
    MPI_Comm_size(_comm, &_size);

    // Set up adios2 parameters
    platform->options.getArgs("ADIOS ML ENGINE",_engine);
    platform->options.getArgs("ADIOS ML TRANSPORT",_transport);
    platform->options.getArgs("ADIOS ML STREAM",_stream);

    // Initialize adios2
    if (_rank == 0)
        printf("\nInitializing ADIOS2 client ...\n");
    try
    {
        _adios = new adios2::ADIOS(_comm);

        _stream_io = _adios->DeclareIO("streamIO");
        _stream_io.SetEngine(_engine);
        if (_stream == "sync") {
            // block if reader is not ready, sync sim and trainer here
            _params["RendezvousReaderCount"] = "1";
            // block when queue is full
            _params["QueueFullPolicy"] = "Block";
            // number of steps writer allows to be queued before taking action (0 means no limit to queued steps)
            _params["QueueLimit"] = "1";
        } else if (_stream == "async") {
            // block if reader is not ready, sync sim and trainer here
            _params["RendezvousReaderCount"] = "1";
            // "Block" or "Discard" when queue is full
            _params["QueueFullPolicy"] = "Discard";
            // number of steps writer allows to be queued before taking action (0 means no limit to queued steps)
            // With QueueFullPolicy=Discard, the newest step is discarded
            // Keep queue small so GNN training sees new data with short lag
            _params["QueueLimit"] = "3";
            // number of steps writer allows to be queued before taking action WHEN NO reader is connected (0 means no limit to queued steps)
            _params["ReserveQueueLimit"] = "0";
        }
        _params["DataTransport"] = _transport;
        _params["OpenTimeoutSecs"] = "600";
        _stream_io.SetParameters(_params);

        _write_io = _adios->DeclareIO("writeIO");
    }
    catch (std::exception &e)
    {
        printf("Exception, STOPPING PROGRAM from rank %d\n", _rank);
        std::cout << e.what() << "\n";
        fflush(stdout);
    }
    MPI_Barrier(_comm);
    if (_rank == 0)
        printf("All done\n");
    fflush(stdout);
#endif
}

// destructor
adios_client_t::~adios_client_t()
{
#if defined(NEKRS_ENABLE_ADIOS)
    // Close the stream for transfering the solution data
    closeStream();
#endif
}

#if defined(NEKRS_ENABLE_ADIOS)
// check if nekRS should quit
int adios_client_t::check_run()
{
    // int (not dlong): the value is broadcast as MPI_INT and written as int by the trainer
    int exit_val = 1;
    int exists = 0;
    std::string fname = "check-run.bp";

    // Check if check-run file exists
    if (_rank == 0) {
        if (std::filesystem::exists(fname)) {
            printf("Found check-run file!\n");
            fflush(stdout);
            exists = 1;
        }
    }
    MPI_Bcast(&exists, 1, MPI_INT, 0, _comm);

    // Read check-run file if exists
    if (exists) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        adios2::Engine reader = _write_io.Open(fname, adios2::Mode::Read);
        reader.BeginStep();
        adios2::Variable<int> var = _write_io.InquireVariable<int>("check-run");
        if (_rank == 0 and var) {
            reader.Get(var, &exit_val);
        }
        reader.EndStep();
        reader.Close();
        MPI_Bcast(&exit_val, 1, MPI_INT, 0, _comm);
    }

    if (exit_val == 0 && _rank == 0) {
        printf("ML training says time to quit ...\n");
    }
    fflush(stdout);

    return exit_val;
}

// Open the solution transfer stream
void adios_client_t::openStream()
{
    try
    {
        if (_rank == 0) std::cout << "Opening ADIOS2 solutionStream ... " << std::endl;
        _solWriter = _stream_io.Open("solutionStream", adios2::Mode::Write);
        MPI_Barrier(_comm);
        if (_rank == 0) std::cout << "Done ... " << std::endl;
    }
    catch (std::exception &e)
    {
        std::cout << "Error opening ADIOS2 solutionStream, STOPPING PROGRAM from rank " << _rank << "\n";
        std::cout << e.what() << "\n";
    }
}

// Close the solution transfer stream
void adios_client_t::closeStream()
{
    try
    {
        if (_rank == 0) std::cout << "Closing ADIOS2 solutionStream " << std::endl;
        _solWriter.Close();
    }
    catch (std::exception &e)
    {
        std::cout << "Error closing ADIOS2 solutionStream, STOPPING PROGRAM from rank " << _rank << "\n";
        std::cout << e.what() << "\n";
    }
}

// write checkpoint file
void adios_client_t::checkpoint()
{
    if (_rank == 0)
        printf("\nWriting checkpoint for GNN inference ...\n");

    // nekRS v26: mesh lives in meshV and the velocity in fluid->o_U
    if (!_nrs->fluid) {
        if (_rank == 0) printf("checkpoint: no fluid solver active, skipping\n");
        return;
    }

    std::string fname = "checkpoint.bp";
    unsigned long num_dim = _nrs->meshV->dim;
    unsigned long field_offset = _nrs->fieldOffset;
    std::vector<dfloat> U(num_dim * field_offset, 0.0);
    _nrs->fluid->o_U.copyTo(U.data(), num_dim * field_offset);

    adios2::Variable<dfloat> varU = _write_io.DefineVariable<dfloat>(
        "checkpoint",
        {_size * num_dim * field_offset},
        {_rank * num_dim * field_offset},
        {num_dim * field_offset});
    adios2::Engine writer = _write_io.Open(fname, adios2::Mode::Write);
    writer.BeginStep();
    writer.Put<dfloat>(varU, U.data());
    writer.EndStep();
    writer.Close();
}

#endif // NEKRS_ENABLE_ADIOS
