#ifndef _SIM_STUB_HLS_VECTOR_H_
#define _SIM_STUB_HLS_VECTOR_H_
// Host-simulation stub of Vitis hls::vector - see tools/sim_stubs/README.md.
// Only for g++ compile/run checks without the Vitis/TAPA toolchain; NOT synthesis-accurate.
#include <cstddef>

namespace hls {

template <typename T, int N>
struct vector {
    T data_[N];
    vector() {
        for (int i = 0; i < N; i++) data_[i] = T();
    }
    explicit vector(const T& x) {
        for (int i = 0; i < N; i++) data_[i] = x;
    }
    T& operator[](int i) { return data_[i]; }
    const T& operator[](int i) const { return data_[i]; }
};

}  // namespace hls

#endif
