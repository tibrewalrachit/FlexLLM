#ifndef _SIM_STUB_HLS_STREAM_H_
#define _SIM_STUB_HLS_STREAM_H_
// Host-simulation stub of hls::stream - see tools/sim_stubs/README.md.
// Unbounded FIFO (depth ignored): fine for sequential single-thread simulation of
// feed-forward chains; will NOT reproduce backpressure/deadlock behavior.
#include <deque>

namespace hls {

template <typename T, int DEPTH = 0>
class stream {
public:
    std::deque<T> q;
    void write(const T& x) { q.push_back(x); }
    T read() { T x = q.front(); q.pop_front(); return x; }
    bool empty() const { return q.empty(); }
    bool full() const { return false; }
};

}  // namespace hls

#endif
