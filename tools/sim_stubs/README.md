# Host-simulation stubs (no Vitis/TAPA required)

Minimal stand-ins for `tapa.h`, `ap_int.h`, `ap_fixed.h`, `hls_vector.h`, `hls_math.h`,
`hls_stream.h`, and `gflags/gflags.h`, so the speech-extension modules and their unit
testbenches can be **compiled and run with plain g++** on machines without the FPGA
toolchain (CI, laptops):

```bash
g++ -std=c++17 -I Modules -I tools/sim_stubs -I <project_dir> <project_dir>/<tb>.cpp -o tb && ./tb
```

## What they are good for

- Syntax/type checking every header that the real `tapa g++` would compile.
- **Running feed-forward unit-test chains numerically** (activations, LayerNorm,
  Conformer conv module, ConvT1D, cross-attention): `tapa::task().invoke(...)` executes
  tasks immediately and sequentially, and streams are unbounded FIFOs, so any graph whose
  invoke order is topological produces the same values as csim.

## What they are NOT

- Not bit-accurate: `ap_int<W>` is int64-backed (wrong for W > 64 and for PE.h's packed-DSP
  tricks), `ap_fixed` is a double.
- Not a concurrency model: cyclic task graphs (the Llama decode loop's io-sync back-edge,
  anything with feedback streams) will deadlock or read from empty queues here. Use the
  real toolchain: `tapa g++` for csim, `tapa compile` + cosim for the rest.
- Depth/backpressure is ignored, so FIFO-sizing bugs are invisible.

When the real toolchain is installed, do **not** put `tools/sim_stubs` on the include
path - the genuine headers must win.
