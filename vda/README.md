# VDA — Voice Dataflow Accelerator: M1 architecture study

Quantitative sizing model for a statically scheduled, **SRAM-weight-resident**
inference accelerator specialized for streaming speech:

- **ASR**: Nemotron 3.5 ASR Streaming 0.6B (primary, cache-aware) and Parakeet
  Unified 0.6B (secondary, buffered/recompute — kept distinct on purpose).
- **TTS**: Magpie TTS Multilingual v2607 (~364M) + NanoCodec 22.05 kHz / 21.5 fps
  causal decoder (31.6M, profiled exactly — not assumed).

Weights live in on-chip SRAM; per-stream state (KV cache, conv history, LSTM
state) lives in LPDDR5X and streams through the fabric every model tick.
Optimization target: **concurrent real-time streams per watt under a strict
per-stream deadline**, exploiting **deadline-aware periodic microbatching**
(hundreds of phase-staggered streams turn GEMV into deadline-constrained GEMM).

## Layout

```
configs/       workloads (with {value, source, confidence} on every number),
               architectures, technology assumptions
workloads/     builders producing the Operator/Workload IR + per-model CSV/JSON
extraction/    op calculators, state profilers, .nemo checkpoint inspector
model/         SRAM / LPDDR / tiles / NoC / energy / area / card bottleneck solver
scheduler/     discrete-event periodic-microbatching simulator + policies
experiments/   m1_baseline, sweeps (streams/sram/memory/microbatch/precision),
               pareto, m1_report
tests/         hand-calculation + model sanity tests (pytest)
reports/m1/    generated artifacts incl. VDA_M1_ARCHITECTURE.md
```

## Run everything

```bash
cd vda
pip install numpy matplotlib pyyaml pytest
python -m pytest tests -q                    # hand-calc + model sanity
python -m workloads.nemotron.build           # per-workload operator graphs
python -m workloads.nanocodec.build          #   (writes CSV/JSON + codec profile)
python -m experiments.m1_baseline            # core M1 question + TTFA + energy
python -m experiments.sweep_streams
python -m experiments.sweep_sram
python -m experiments.sweep_memory
python -m experiments.sweep_precision
python -m experiments.sweep_microbatch       # DES (slowest, ~minutes)
python -m experiments.pareto                 # full architecture sweep
python -m experiments.m1_report              # assembles reports/m1/VDA_M1_ARCHITECTURE.md
```

## Modeling principles

- No magic constants: model hyperparameters come from `configs/workloads/*.yaml`
  with per-value `{source, confidence}`; low-confidence values are swept and
  listed in `reports/m1/open_questions.md`.
- Nothing is reported without its **binding constraint** and the runner-up
  (`streams_max = min(compute, state BW, state capacity, SRAM fit, scheduler
  deadline, NoC)`).
- The DES verifies the batching arithmetic instead of trusting it.
- Checkpoint inspection (`extraction/model_inspector.py`) upgrades config-derived
  graphs to exact per-tensor counts when the `.nemo` files are available.

Status and findings: `STATUS.md`, `reports/m1/VDA_M1_ARCHITECTURE.md`.
The FPGA/HLS track (§19-21 of the program) builds on the FlexLLM speech
extension in this repository (`Modules/`, `Parakeet_ASR/`, `Magpie_TTS/`,
`docs/NeMo_Speech_Extension.md`).
