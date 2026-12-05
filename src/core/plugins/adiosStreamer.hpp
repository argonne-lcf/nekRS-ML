#if !defined(nekrs_adiosstreamer_hpp_)
#define nekrs_adiosstreamer_hpp_

#include "nekrsSys.hpp"
#include "nrs.hpp"
#if defined(NEKRS_ENABLE_ADIOS)
#include "adios2.h"
#endif

class adios_client_t
{
public:
  // comm is taken by value: nekRS v26 returns platform->comm.mpiComm() by value,
  // so a reference would not bind to it and could dangle if stored.
  adios_client_t(MPI_Comm comm, nrs_t *nrs);
  ~adios_client_t();

#if defined(NEKRS_ENABLE_ADIOS)
  // adios objects
  adios2::ADIOS *_adios = nullptr;
  adios2::IO _stream_io;
  adios2::IO _write_io;
  adios2::Engine _solWriter;

  // solution variables and array sizes
  unsigned long _num_dim = 0;
  unsigned long _N = 0, _num_edges = 0;
  unsigned long _global_N = 0, _global_num_edges = 0;
  unsigned long _offset_N = 0, _offset_num_edges = 0;
  unsigned long _field_offset = 0, _global_field_offset = 0, _offset_field_offset = 0;

  // adios variables
  adios2::Variable<dfloat> uIn, uOut;

  // member functions
  int check_run();
  void checkpoint();
  void openStream();
  void closeStream();

private:
  // Streamer parameters
  std::string _engine;
  std::string _transport;
  std::string _stream;

  // adios parameters
  adios2::Params _params;

  // nekRS objects
  nrs_t *_nrs = nullptr;
#endif

private:
  // MPI stuff
  int _rank = 0, _size = 1;
  MPI_Comm _comm;
};

#endif
