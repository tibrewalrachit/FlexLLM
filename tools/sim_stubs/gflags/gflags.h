#ifndef _SIM_STUB_GFLAGS_H_
#define _SIM_STUB_GFLAGS_H_
// Host-simulation stub of gflags - see tools/sim_stubs/README.md.
#include <string>

#define DEFINE_string(name, val, txt) static std::string FLAGS_##name = val;

namespace gflags {
inline void ParseCommandLineFlags(int*, char***, bool) {}
}

#endif
