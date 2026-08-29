# Open questions (uncertain architectural facts)

Format: question / why it matters / current assumption / range / how to resolve.

## 1. Nemotron encoder internals (d_ff, heads, subsampling channels, vocab)
- **Why**: d_ff sets 2/3 of encoder MACs and SRAM; vocab sets joint-GEMM cost
  and embedding SRAM (kept INT8-sensitive).
- **Assumption**: d_ff 4096, 8 heads, 256 subsampling channels, vocab 8192
  (NeMo FastConformer defaults; params land within +4% of the card's 600M).
- **Range**: d_ff 3072-4608; vocab 4k-16k (multilingual BPE).
- **Resolve**: `extraction/model_inspector.py` on the `.nemo` checkpoint
  (tarred `model_config.yaml` alone answers all four).

## 2. Nemotron chunk-mode right-context and new-frame count per tick
- **Why**: KV read volume per tick and lookahead latency.
- **Assumption**: 80 ms mode = 1 new frame, right context 1 frame (card lists
  {0,1,3,6,13}).
- **Resolve**: NeMo streaming config per chunk mode.

## 3. RNN-T prediction network size / layers and average symbol rate
- **Why**: T-SEQ sizing and joint GEMM rate; symbol rate scales greedy-loop cost.
- **Assumption**: 1x LSTM 640, 0.35 symbols/frame (confidence low).
- **Range**: 1-2 layers, 512-1024 hidden; 0.2-0.6 symbols/frame by language.
- **Resolve**: checkpoint + measured emission statistics on LibriSpeech/FLEURS.

## 4. Magpie v2607 dims (d_model, heads, d_ff, local transformer, text vocab)
- **Why**: modeled params land at 321M vs 364M reported (-12%); the residual is
  somewhere in LT size / d_ff / context-audio encoder we did not model.
- **Assumption**: d_model 1024, d_ff 4096, LT 4x512.
- **Resolve**: `.nemo` inspection; highest-value single extraction task.

## 5. Magpie average decode context length + long-form sliding window
- **Why**: self-KV read volume (167 MB/s/stream is the TTS LPDDR driver) scales
  linearly with it.
- **Assumption**: average 256 stacked positions (max 512-frame utterances).
- **Range**: 128-1024; sliding-window long-form caps it.
- **Resolve**: NeMo inference config + serving-trace statistics.

## 6. NanoCodec MRF kernel sizes / convs-per-layer
- **Why**: +-20% on codec MACs (the dominant TTS compute) though params are
  pinned (modeled 30.3M vs 31.6M paper).
- **Assumption**: kernels [3,5,7], ResBlock1-style 2 convs/layer (fitted).
- **Resolve**: checkpoint tensor shapes.

## 7. LPDDR5X sustainable efficiency under the real access pattern
- **Why**: directly scales the ASR stream ceiling (binding constraint).
- **Assumption**: 75% of theoretical for large sequential state bursts,
  ~50/50 R/W within a tick window.
- **Range**: 60-85%.
- **Resolve**: DRAM-sim (or FPGA HBM proxy with LPDDR-shaped bursts), then
  Track-A LPDDR PHY bring-up.

## 8. Energy parameters (SRAM read, INT4 MAC, datapath overhead)
- **Why**: streams/W claim vs H100; all tagged confidence: low.
- **Assumption**: 0.08 pJ/B, 0.015 pJ/MAC, 3x datapath overhead (N6).
- **Range**: each +-2x (sensitivity swept: card total moves <2x, stays <<150 W).
- **Resolve**: Track-A test chip measurements (its #1 purpose).

## 9. SRAM overhead stack (banking utilization, ECC, double-buffering)
- **Why**: decides 448 vs 512 MB dies; currently 32% overhead over raw weights.
- **Resolve**: bank-level floorplan of one T-GEMM weight slice + FPGA URAM
  utilization data as a lower bound.

## 10. H100 baseline conditions (power, precision, batching) for the 240-stream figure
- **Why**: the 5x streams/W product target is defined against it.
- **Assumption**: 500 W under load, FP16/BF16 serving (both unstated by NVIDIA).
- **Resolve**: reproduce with NeMo/Riva on rented H100, nvidia-smi power logs,
  identical chunk/precision settings.
