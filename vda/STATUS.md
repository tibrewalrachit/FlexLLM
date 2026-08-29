# VDA STATUS

*Updated: 2026-08-29 (M1 initial delivery)*

## Completed

- §27 tasks 1-12, in order:
  1. Repo structure created under `vda/` (existing FlexLLM HLS work untouched).
  2. Checkpoint/API registry documented (`extraction/model_inspector.py`
     docstring + config `source` tags): Nemotron 3.5 ASR streaming 0.6B,
     Parakeet Unified family, Magpie v2607 (357M card), NanoCodec 21.5 fps.
  3. Model-inspection utilities (`.nemo` tar/config/tensor reader; falls back
     to documented-hyperparameter builders in this checkpoint-less environment).
  4. Parameter extraction: Nemotron 625M modeled vs 600M card (+4%); Magpie
     321M vs 364M (-12%, dims unpublished - open question #4); NanoCodec
     decoder 30.3M vs 31.6M paper (-4%).
  5. NanoCodec decoder profiled: **19.6 GMAC/s per realtime stream**
     (`reports/m1/nanocodec_profile.{csv,md}`).
  6. Nemotron per-layer state: 24L x **56** frames (card; corrects the 70-frame
     hand calc) x 1024 x K/V = 2.75 MB/stream KV8; conv history 197 KB.
  7. Workload/Operator IR (`model/workload.py`) + per-model CSV/JSON graphs.
  8. First-order compute/SRAM/LPDDR/NoC/energy/area model (`model/`).
  9. Periodic-stream DES with 4 launch policies (`scheduler/`).
  10. Hand calculations reproduced as unit tests (18 tests green).
  11. Architecture sweep: 1,296 configs (`reports/m1/architecture_sweep.csv`).
  12. `reports/m1/VDA_M1_ARCHITECTURE.md` generated from artifacts.

## Measured (modeled) results

- **M1 answer: YES** - 2x512 MB dies + x128 LPDDR5X (102 GB/s sustainable)
  carries 1,781 Nemotron 80 ms streams max (binding: LPDDR state BW; compute
  next at ~1,790) plus 200 Magpie+NanoCodec TTS streams, at ~12 W modeled -
  the 150 W envelope has >10x margin, absorbing the low-confidence energy data.
- Duplex SRAM floor: **~686 MB card** (ASR die 422 MB, TTS die 256 MB, incl.
  overheads); W8A8 infeasible (818 MB/die).
- Parakeet recompute streaming costs **56x** cache-aware compute -> persistent
  KV/conv state support is the load-bearing hardware feature.
- NanoCodec (not the transformer) dominates TTS compute (2.8x Magpie) -> T-CONV
  raised to 8x1024 MACs/die.
- Accelerator TTFA ~2.1 ms (unloaded) vs 30 ms target.

## Changed assumptions

- KV cache context: 70 -> **56 frames** (model card).
- Card SRAM "250-500 MB sufficient" -> **refuted** at die level; >=448 MB/die.
- T-CONV 8x512 -> 8x1024 (NanoCodec profile).
- Added explicit 3x datapath-overhead energy factor (confidence: low).

## Current bottleneck

- Runtime: **LPDDR state bandwidth** at KV8 (compute takes over under KV4).
- Design: **SRAM capacity** (die floor 422 MB for the ASR stack).

## Next tasks

1. Obtain `.nemo` checkpoints; replace config-derived dims for open questions
   #1/#4/#6 (Magpie -12% params residual is the priority).
2. Extend the DES with a shared-LPDDR service station (ASR+TTS interference).
3. DRAM-efficiency refinement (bank model or trace-driven) for the 75% figure.
4. Begin FPGA track weeks 1-2 (§21): the FlexLLM speech-extension skeleton in
   this repo (`Modules/`, `Parakeet_ASR/`, `Magpie_TTS/`) is the starting
   point; add golden-tensor conformance harness against NeMo.
