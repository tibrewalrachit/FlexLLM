#ifndef _SIM_STUB_AP_FIXED_H_
#define _SIM_STUB_AP_FIXED_H_
// Host-simulation stub - see tools/sim_stubs/README.md. Fixed-point maps to double:
// NOT bit-accurate; sufficient for compile checks of headers that merely include it.
template <int W, int I>
struct ap_fixed {
    double v;
    ap_fixed() : v(0) {}
    ap_fixed(double x) : v(x) {}
    operator double() const { return v; }
};

template <int W, int I>
struct ap_ufixed {
    double v;
    ap_ufixed() : v(0) {}
    ap_ufixed(double x) : v(x) {}
    operator double() const { return v; }
};

#endif
