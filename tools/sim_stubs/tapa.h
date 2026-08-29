#ifndef _SIM_STUB_TAPA_H_
#define _SIM_STUB_TAPA_H_
// Host-simulation stub of the TAPA runtime - see tools/sim_stubs/README.md.
//
// Semantics: tapa::task().invoke(f, ...) runs f IMMEDIATELY and SEQUENTIALLY, and streams
// are unbounded FIFOs. This simulates feed-forward task graphs whose invocation order is
// topological (each task fully consumes its inputs produced by earlier invokes). It will
// NOT simulate cyclic graphs (e.g. the Llama decode loop's io-sync back-edge) - those need
// the real `tapa g++` csim, which runs tasks as coroutines. Compile-checking anything is
// fine; running is only meaningful for the unit-test chains in the speech projects.
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tapa {

// ---------------------------------------------------------------- streams

template <typename T>
class istream {
public:
    std::shared_ptr<std::deque<T>> q;
    istream() : q(std::make_shared<std::deque<T>>()) {}
    T read() { T x = q->front(); q->pop_front(); return x; }
    bool try_read(T& x) {
        if (q->empty()) return false;
        x = q->front(); q->pop_front(); return true;
    }
    bool empty() const { return q->empty(); }
};

template <typename T>
class ostream {
public:
    std::shared_ptr<std::deque<T>> q;
    ostream() : q(std::make_shared<std::deque<T>>()) {}
    void write(const T& x) { q->push_back(x); }
    bool try_write(const T& x) { q->push_back(x); return true; }
    bool full() const { return false; }
};

template <typename T, uint64_t DEPTH = 2>
class stream : public istream<T>, public ostream<T> {
public:
    stream() {
        // share one queue between the two faces
        this->ostream<T>::q = this->istream<T>::q;
    }
    explicit stream(const char*) : stream() {}
};

template <typename T, uint64_t N>
class istreams {
public:
    istream<T> s[N];
    istream<T>& operator[](uint64_t i) { return s[i]; }
};

template <typename T, uint64_t N>
class ostreams {
public:
    ostream<T> s[N];
    ostream<T>& operator[](uint64_t i) { return s[i]; }
};

template <typename T, uint64_t N, uint64_t DEPTH = 2>
class streams {
public:
    stream<T, DEPTH> s[N];
    stream<T, DEPTH>& operator[](uint64_t i) { return s[i]; }
};

// ---------------------------------------------------------------- mmap

template <typename T>
class mmap {
public:
    T* p;
    uint64_t n;
    mmap() : p(nullptr), n(0) {}
    mmap(T* ptr, uint64_t size) : p(ptr), n(size) {}
    template <typename A>
    mmap(std::vector<T, A>& v) : p(v.data()), n(v.size()) {}
    T& operator[](uint64_t i) { return p[i]; }
    const T& operator[](uint64_t i) const { return p[i]; }
    uint64_t size() const { return n; }
};

template <typename T, int N>
class mmaps {
public:
    mmap<T> m[N];
    mmaps() {}
    template <typename A>
    mmaps(std::vector<std::vector<T, A>>& vs) {
        for (int i = 0; i < N; i++) m[i] = mmap<T>(vs[i]);
    }
    mmap<T>& operator[](int i) { return m[i]; }
};

template <typename T>
mmap<T> read_only_mmap(std::vector<T>& v) { return mmap<T>(v); }
template <typename T, typename A>
mmap<T> read_only_mmap(std::vector<T, A>& v) { return mmap<T>(v.data(), v.size()); }
template <typename T>
mmap<T> write_only_mmap(std::vector<T>& v) { return mmap<T>(v); }
template <typename T, typename A>
mmap<T> write_only_mmap(std::vector<T, A>& v) { return mmap<T>(v.data(), v.size()); }
template <typename T>
mmap<T> read_write_mmap(std::vector<T>& v) { return mmap<T>(v); }
template <typename T, typename A>
mmap<T> read_write_mmap(std::vector<T, A>& v) { return mmap<T>(v.data(), v.size()); }

template <typename T>
using aligned_allocator = std::allocator<T>;

// ---------------------------------------------------------------- task graph (sequential)

struct join_t {};
struct detach_t {};
constexpr join_t join{};
constexpr detach_t detach{};

class task {
public:
    task() {}
    template <typename F, typename... Args>
    task& invoke(F&& f, Args&&... args) {
        f(std::forward<Args>(args)...);
        return *this;
    }
    // .invoke<tapa::join>(...) / .invoke<tapa::detach>(...) tag forms
    template <auto Tag, typename F, typename... Args>
    task& invoke(F&& f, Args&&... args) {
        f(std::forward<Args>(args)...);
        return *this;
    }
};

// ---------------------------------------------------------------- host invoke

template <typename F, typename... Args>
int64_t invoke(F&& f, const std::string& /*bitstream*/, Args&&... args) {
    f(std::forward<Args>(args)...);
    return 0;
}

}  // namespace tapa

#endif
