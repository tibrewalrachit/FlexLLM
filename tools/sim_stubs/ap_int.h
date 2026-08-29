#ifndef _SIM_STUB_AP_INT_H_
#define _SIM_STUB_AP_INT_H_
// Host-simulation stub of ap_int/ap_uint - see tools/sim_stubs/README.md.
// Backed by int64_t with sign-extension/masking to W bits on construction and assignment.
// Enough for the fp32-centric speech modules and unit tests; NOT bit-accurate for W > 64
// or for the packed-DSP arithmetic tricks in PE.h.
#include <cstdint>

template <int W>
class ap_int {
public:
    int64_t v;
    ap_int() : v(0) {}
    ap_int(int64_t x) : v(clamp(x)) {}
    ap_int& operator=(int64_t x) { v = clamp(x); return *this; }
    operator int64_t() const { return v; }
    ap_int& operator+=(int64_t x) { v = clamp(v + x); return *this; }
    static int64_t clamp(int64_t x) {
        if (W >= 64) return x;
        int64_t m = (int64_t(1) << W) - 1;
        int64_t r = x & m;
        if (r & (int64_t(1) << (W - 1))) r -= (int64_t(1) << W);
        return r;
    }
    uint64_t range(int hi, int lo) const { return (*this)(hi, lo); }
    bool operator[](int i) const { return (v >> i) & 1; }
    // range select x(hi, lo) - value semantics only (no proxy write-back)
    uint64_t operator()(int hi, int lo) const {
        int w = hi - lo + 1;
        uint64_t m = (w >= 64) ? ~0ull : ((1ull << w) - 1);
        return (uint64_t(v) >> lo) & m;
    }
};

template <int W>
class ap_uint {
public:
    uint64_t v;
    ap_uint() : v(0) {}
    ap_uint(uint64_t x) : v(clamp(x)) {}
    ap_uint& operator=(uint64_t x) { v = clamp(x); return *this; }
    operator uint64_t() const { return v; }
    static uint64_t clamp(uint64_t x) {
        if (W >= 64) return x;
        return x & ((uint64_t(1) << W) - 1);
    }
    uint64_t range(int hi, int lo) const { return (*this)(hi, lo); }
    bool operator[](int i) const { return (v >> i) & 1; }
    // range select x(hi, lo) - value semantics only (no proxy write-back)
    uint64_t operator()(int hi, int lo) const {
        int w = hi - lo + 1;
        uint64_t m = (w >= 64) ? ~0ull : ((1ull << w) - 1);
        return (v >> lo) & m;
    }
};

#endif
