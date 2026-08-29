# FlexLLM Speech Extension: NeMo ASR/TTS Primitives for Voice-AI Accelerators

**Status:** design + compilable skeleton (phase 0 delivered on branch, see §10 roadmap)
**Target models:** NVIDIA **Parakeet** (FastConformer ASR, CTC + TDT heads) and
**Magpie-TTS** (encoder–decoder TTS over multi-codebook audio-codec tokens)
**Goal:** extend FlexLLM's composable High-Level Synthesis library so that **speech
accelerators can be assembled from parameterized HLS primitives** the same way the
Llama-3.2-1B accelerators are today — and so that a *new* voice-AI company's model stack
becomes a config file plus task-graph wiring, not a new hardware project.

---

## 1. Goals and non-goals

**Goals**

1. A **primitive catalog** (§3): every hardware building block speech models need that the
   LLM library lacks, specified with stream contracts and reuse maps, ordered by tier.
2. **Layer-accurate mappings** (§4, §5) from Parakeet and Magpie onto primitive chains —
   every layer accounted for, every reuse of the existing library called out.
3. A **compilable skeleton**: reference bodies for the tractable primitives, contract
   stubs for the hard ones, and two example projects whose full task graphs compile and
   run (`Parakeet_ASR/`, `Magpie_TTS/`).
4. **Composability** as a first-class property (§9): the same primitives cover Whisper-style
   encoders, LFSC/EnCodec-style codecs, speech-LLM hybrids.

**Non-goals (this phase):** bitstreams, cosim, numeric parity with NeMo checkpoints
(needs exported weights), the RapidStream floorplan configs, W4A4 calibration of the new
modules. All are roadmap items (§10).

## 2. FlexLLM in one page (what the extension builds on)

FlexLLM (`Modules/`) is a header-only Vitis/TAPA HLS C++ library of free-function
templates. Conventions the extension follows everywhere:

- **Two execution flavors** per module: `pref_*` processes a *sequence* (blocks of
  `io_parallel` tokens/frames, lanes = positions, spatial pipeline — the prefill
  pattern), `dec_*` processes *one step* (channel-blocked lanes, temporally shared
  engines, HBM-resident caches — the decode pattern).
- **Composition**: projects wrap library templates in thin non-template functions that
  fix template arguments (and add per-layer loops), then chain them in one
  `tapa::task().invoke(...)` graph. See `SpinQuant_Llama_32_1B/SpinQuant_Prefilling_mem_opt.h:807`.
- **Config contract**: each project ships a complete `config_u280*.h` that *replaces*
  `Modules/config.h` (shared `_CONFIG_H_` guard). Every dimension macro has a hand-kept
  `log2_` twin driving accumulator widths.
- **Quantization suite** (`quant.h`, `PE.h`): W4A4 GEMMs (per-token asymmetric dynamic
  activation quant + per-output-channel symmetric weights carrying `{scale, row_sum}`),
  int8 static-scale attention, fp32 everything elementwise. DSP-packed PEs
  (`PE_i4xi4_pack_2x2_1xDSP`, …).
- **Existing modules**: systolic GEMMs + weight loaders (`Linear_Layer.h`), i8 attention
  engines + K/V cache managers + causal mask (`MHA.h`), `Softmax.h`, RMSNorm
  (`LayerNorm.h`), `RoPE.h`, Walsh–Hadamard (`FHT.h`), `Swish.h`, residual + rich stream
  plumbing (`Residual_Layer.h`, `data_io.h`), top-k sampling + embedding fetch
  (`Logits.h`), segment/memory attention (`HMT.h`).

## 3. Primitive catalog

Legend — **REF**: reference body implemented and unit-tested in this skeleton;
**STUB**: signature + stream contract fixed, shape-correct body (consumes/produces exact
element counts so graphs run), real body scheduled per §10; **EDIT**: extension of an
existing module. "Reuse" lists what the primitive composes with instead of duplicating.

### Tier A — compute primitives with new dataflow

| Primitive | Header | Status | What / why | Reuse |
|---|---|---|---|---|
| `pref_DWConv1D_fp32xfp32` | `Conv1D.h` | REF | Streaming **causal depthwise Conv1D**, bounded per-channel history `(k-1)*dilation` — no sequence buffering. Conformer conv module (k=9), codec residual convs. | frame-major stream layout; `pref_io_padding/discard` for odd lengths |
| `pref_DWConv1D_tile_fp32xfp32` | `Conv1D.h` | REF | Full-tile depthwise reference: 'same' padding, stride, dilation. Bit-matches NeMo *offline* checkpoints (non-causal convs); correctness oracle for the streaming variant. | — |
| `pref_Conv1D_fp32xfp32` | `Conv1D.h` | REF | Generic dense Conv1D (naive MACs, on-chip tile) for small-channel codec generator blocks (dilated residual convs, output projection). | `pref_conv1d_weight_loader_fp32` |
| `dec_DWConv1D_step_fp32` | `Conv1D.h` | REF | Single-frame depthwise step; left context in/out on explicit state streams (owned by a `Streaming_Cache.h` manager) — the streaming/AR form. | `pref_ring_state_cache_manager` |
| *pointwise conv* | — | — | **Not a primitive.** kernel=1 conv ≡ `pref_/dec_Linear_Layer_*` — reuse the GEMMs, their loaders, and the whole quant chain. | `Linear_Layer.h` |
| `pref_im2col_stream_adapter_template` | `Conv2D.h` | STUB | **Conv2D by lowering**: line-buffer patch extraction feeding the *existing* systolic GEMM (weights repacked `[ch_out][k_h*k_w*ch_in]`). Decision rationale in §11-R1. For FastConformer's 8× depthwise-separable subsampling. | `Linear_Layer.h` GEMMs + quant |
| `pref_ConvT1D_fp32xfp32` | `ConvTranspose1D.h` | REF | Transposed conv as a **composite**: `pref_stream_expander` (zero-stuff ×stride) → `pref_Conv1D` 'same'. Codec upsampling. Polyphase (skip-the-zeros) variant is the phase-4 TODO. | `Streaming_Cache.h`, `Conv1D.h` |
| `dec_LSTM_Gates` | `LSTM.h` | REF | LSTM **as a composition**: the 4-gate projection is the existing `dec_Linear_Layer` with out-dim 4H; this module is only the gate nonlinearities + `c/h` update. TDT prediction network. | `dec_Linear_Layer_*` + loaders |
| `dec_lstm_state_buffer_template` | `LSTM.h` | REF | h/c recirculation between steps (zero-state at step 0). | — |
| `pref_relpos_uv_bias_add_template` | `RelPos_MHA.h` | REF | Transformer-XL u/v per-head bias add on the streamed Q. matrix_ac = existing QK engine on (Q+u). | `MHA.h` engines unchanged |
| `pref_rel_shift_template` | `RelPos_MHA.h` | STUB | Rel-position → key-position index remap for the matrix_bd path. | — |
| `pref_relpos_score_add_template` | `RelPos_MHA.h` | REF | ac + shifted bd score add. | — |
| `pref_cross_K/V_writer_template` | `Cross_Attention.h` | REF | Encoder-side: park per-decoder-layer cross K/V in HBM once. Consumes the `pref_io_buffer`/`_transpose` output shape directly. | `data_io.h` width converters |
| `dec_cross_K/V_cache_manager_template` | `Cross_Attention.h` | REF | Decoder-side **load-only replay**, fixed memory length — `dec_K/V_cache_manager_template` minus the store phase. Cross-attention needs **no new attention engines** (§7). | `MHA.h`/`MHA_fp32.h` engines |
| `pref_/dec_Attention_Mask_template` | `Attention_Mask.h` | REF | Parameterized mask: `MASK_NONE / MASK_CAUSAL / MASK_PADDING / MASK_CHUNK_BAND` (+ runtime `valid_len`, `left_ctx`, `chunk_size`). Drop-in for `pref_causal_mask_template` (already a standalone task, so a pure wiring change). | Softmax path unchanged |
| `pref_/dec_MHA_fp32_qxk/axv_template` | `MHA_fp32.h` | REF | **fp32 reference attention engines**, stream-shape compatible with the i8 chain minus quant steps. Purpose: functional bring-up of any new model *before* calibration; also runnable via `tools/sim_stubs` without the FPGA toolchain. | i8 engines swap in per site |

### Tier B — activations & normalization (elementwise, `Swish.h` pattern)

| Primitive | Header | Status | Notes |
|---|---|---|---|
| Sigmoid, Tanh, ReLU, LeakyReLU(α), GELU (tanh approx) | `Activations.h` | REF | pref_ + dec_ flavors |
| `pref_Snake` + alpha loader | `Activations.h` | REF | codec decoder: `x + sin²(αx)/α`, per-channel learned α |
| `pref_Scale_Bias` + loader | `Activations.h` | REF | per-channel affine = **inference BatchNorm folded offline** (`scale=γ/√(σ²+ε)`, `bias=β−μ·scale`); also mel-window multiply, feature normalization. No running-stats primitive needed for inference. |
| `pref_/dec_GLU` | `Activations.h` | REF | channel split (value half buffered) + sigmoid gate + multiply; Conformer conv module |
| true LayerNorm | `LayerNorm.h` | EDIT | `enable_mean` template flag appended to `pref_/dec_Layer_Norm`: Σx accumulated in a second 4-way array inside the same II=4 loop; `enable_mean=false` is bit-identical legacy RMSNorm (unit-tested). The flagship "extend, don't fork" example. |

### Tier C — embedding & token plumbing (`Embedding.h`)

| Primitive | Status | Notes |
|---|---|---|
| `pref_/dec_Embedding_Layer` | REF | standalone HBM gather (generalizes the fetch half of `dec_Sampling_Embedding_Layer`, `Logits.h:146`) |
| `dec_MultiCodebook_Embedding_Layer` | REF | Σ over N codebook sub-tables per audio frame (Magpie input) |
| `pref_/dec_Pos_Encoding_Add` | REF | absolute PE (sinusoidal or learned — host precomputes the table, `RoPE_sin_cos.h` precedent) with `pos_bias` for incremental decode |

### Tier D — decode / search control (`Decode_Control.h`; subsystem prefixes `ctc_/tdt_/maskgit_`, precedent `hmt_`)

| Primitive | Status | Notes |
|---|---|---|
| `pref_Argmax_Layer` | REF | per-frame vocab argmax (`sort_top_k` with k=1 shape) |
| `ctc_greedy_collapse_template` | REF | blank/repeat collapse FSM; variable-length output via **count side-stream** (the library's pattern for data-dependent lengths) |
| `tdt_greedy_controller_template` | STUB | token+duration greedy loop; contract fixed: trip bound `enc_len × MAX_SYMBOLS_PER_FRAME`, frame-request stream to the joint/LSTM subgraph, `-1` terminator |
| `dec_MultiCodebook_Sampling_Layer` | STUB | per-codebook top-k multinomial (generalizes `Logits.h:282` to N heads) |
| `maskgit_controller_template` | STUB | name reserved for the Magpie local transformer's parallel-decode mode (phase 5) |

### Tier E — audio frontend (`Audio_Frontend.h`; host-side until phase 5)

Phase 1–4 keep log-mel extraction on the **host**, exactly how token embeddings arrive in
the Llama projects. On-chip reuse map: window ≡ `pref_Scale_Bias`; **mel filterbank ≡
`pref_Linear_Layer_fp32xfp32`** with the [n_mels × n_fft/2+1] matrix as weights (not a
new module); `pref_Log_Layer` REF; `pref_STFT_r2_template` STUB (radix-2 with complex
twiddles over `FHT.h`'s omega-network scaffolding — the Hadamard butterfly itself is *not*
an FFT).

### Tier F — streaming & rate infrastructure (`Streaming_Cache.h`)

| Primitive | Status | Notes |
|---|---|---|
| `pref_stream_expander` | REF | zero-stuff (ConvT1D) or repeat (naive length regulator) time upsampling ×factor |
| `pref_stream_compressor` | REF | keep-every-Nth time downsampling (stride at stage boundaries) |
| `pref_ring_state_cache_manager_template` | STUB | HBM ring for chunked-streaming left context (attention K/V + DWConv history); pairs with `MASK_CHUNK_BAND` and `dec_DWConv1D_step` |

### Support added alongside

- `Linear_fp32_ref.h`: `pref_/dec_Linear_Layer_fp32xfp32_ref` — same stream contracts as
  the production fp32 GEMMs but driving the **unpacked** systolic array / naive MACs, for
  bring-up and toolchain-free simulation. One-name swap to the packed or W4A4 path.
- `tools/sim_stubs/`: minimal `tapa.h`/`ap_int.h`/`hls_*` stand-ins so all of the above
  **compiles and runs with plain g++** (feed-forward graphs only; see its README).

## 4. Parakeet mapping (FastConformer + CTC/TDT)

Representative dims (Parakeet-TDT-0.6B-v2): d_model 1024, 24 layers, 8 heads × 128,
d_ff 4096, DW kernel 9, 128 mels, 8× subsampling, vocab 1024+blank.
**Action item (phase 1): extract exact dims from the target checkpoint's config into
`Parakeet_ASR/config_u280.h`** (all such values are flagged there).

| NeMo module | FlexLLM primitive chain | Flavor | Quant (target) | Status |
|---|---|---|---|---|
| log-mel frontend | host (→ Tier E on-chip later) | — | fp32 | host |
| 3× depthwise-separable Conv2D subsampling (stride 2 each) | `pref_im2col_stream_adapter` + `pref_Linear_Layer` (+`pref_DWConv1D` for the DW stages, `pref_stream_compressor` for stride) | pref | fp32 → W4A4 later | stub adapter; single-stage stand-in wired |
| linear proj → d_model | `pref_weight_loader` + GEMM | pref | W4A4 | wired (fp32 ref) |
| ½FFN₁ (macaron) | LN(`enable_mean`) → up GEMM → `pref_Swish` → down GEMM (0.5 folded into weights) → residual | pref | W4A4 GEMMs | wired |
| rel-pos MHSA | LN → Q/K/V GEMMs → `pref_relpos_uv_bias_add` (u into Q) → **existing** QK engine → *(bd path: qxpos GEMM + `pref_rel_shift` + score add — phase 2)* → `MASK_NONE`/`MASK_CHUNK_BAND` → `pref_Softmax` → AV engine → O GEMM → residual | pref | i8 attention, W4A4 GEMMs | wired (ac path, fp32 engines) |
| conv module | LN → pointwise GEMM (C→2C) → `pref_GLU` → `pref_DWConv1D` k=9 → `pref_Scale_Bias` (BN folded) → `pref_Swish` → pointwise GEMM → residual | pref | fp32 convs phase 1 | wired + **numerically unit-tested end to end** (`Conformer_Conv_tb`) |
| ½FFN₂ + final LN | as FFN₁; final LN folded into last block's drain | pref | W4A4 | wired |
| CTC head | vocab GEMM → `pref_io_discard` (1025 → pad) → `pref_Argmax_Layer` → `ctc_greedy_collapse` → count+tokens to HBM | pref | W4A4 GEMM | wired & runs |
| TDT prediction net | `dec_Embedding_Layer` → [x‖h] merge → `dec_Linear` (4H gates) → `dec_LSTM_Gates` → `dec_lstm_state_buffer` | dec | fp32 (small) | modules REF; graph stub |
| TDT joint + search | enc/pred `dec_Linear`s → add → `dec_ReLU` → vocab + duration heads → `tdt_greedy_controller` | dec | W4A4 heads | controller stub wired |

Skeleton project: `Parakeet_ASR/` — kernels `Parakeet_Frontend`,
`Parakeet_Encoder_Block` (host-sequenced per layer), `Parakeet_CTC_Head`,
`Parakeet_TDT_Decoding`; full graphs compile and run (§10 gate 3).

## 5. Magpie-TTS mapping (encoder–decoder + local transformer + codec)

Representative dims (~357M class): d_model 768 (deliberately non-power-of-two — exercises
the pad/discard and ceil-log2 paths), 12 heads × 64, 6 encoder / 12 decoder layers,
d_ff 3072, 8 codebooks × 1024. **Action item (phase 3): extract exact dims + the real
codec architecture from the checkpoint.**

| Magpie stage | FlexLLM primitive chain | Flavor | Status |
|---|---|---|---|
| text tokenize | host | — | host |
| text embed + abs PE | `pref_Embedding_Layer` → `pref_Pos_Encoding_Add` | pref | wired & runs |
| 6× encoder layer | LN(mean) → QKV GEMMs → QK engine → `MASK_PADDING(valid_len)` → softmax → AV → O GEMM → res → LN → FFN(`pref_GELU`) → res | pref | wired & runs |
| cross-KV build | per decoder layer: K/V GEMMs → width buffers → `pref_cross_K/V_writer` → HBM | pref | wired & runs (all 12 layers) |
| AR decoder ×12 (per frame) | `dec_MultiCodebook_Embedding` + `dec_Pos_Encoding_Add` → per layer {LN → self-attn (KV cache append + replay + `dec_MHA_fp32` engines) → res → LN → **cross-attn** (`dec_cross_*` replay + `MASK_PADDING` + engines) → res → LN → FFN(GELU) → res} | dec | wired & runs; cross-attn **numerically unit-tested** (`Cross_Attention_tb`) |
| frame stacking + local transformer | same dec primitives at tiny dims; AR mode = this pipeline, MaskGit mode = `maskgit_controller` | dec | phase 3/5 |
| multi-codebook sampling | logits GEMM (8×1024 heads) → `dec_MultiCodebook_Sampling` | dec | stub wired |
| codec decoder (generator) | codec embed → `pref_Conv1D` → `pref_Snake` → [`pref_stream_expander`+`pref_Conv1D`]×2 (ConvT1D two-task form) → dilated residual block (`pref_Conv1D` d=3 + `pref_Residual_Layer`) → output conv → `pref_Tanh` → waveform | pref | wired & runs; composite **unit-tested** (`ConvT1D_tb`) |

Skeleton project: `Magpie_TTS/` — kernels `Magpie_Text_Embed`,
`Magpie_Text_Encoder_Block`, `Magpie_Cross_KV_Builder`, `Magpie_AR_Embed`,
`Magpie_AR_Decoder_Layer`, `Magpie_AR_Sampling`, `Magpie_Codec_Decoder`.

## 6. Quantization strategy per stage

Follow the proven SpinQuant scheme; stage new datatypes in this order:

| Stage | Phase-1 | Deployment target | Rationale |
|---|---|---|---|
| Transformer GEMMs (QKVO, FFN, heads, pointwise convs) | fp32 `_ref` | **W4A4** (`pref_quant_layer_fp32_qint` chain, `{scale,row_sum}` weights) | identical shape to Llama GEMMs; swap is per-call-site |
| Attention QK/AV | fp32 `MHA_fp32.h` | **i8×i8 static** per-head scales (`MHA.h` engines) | needs per-model calibration tables first |
| Depthwise/dense convs | fp32 | i8 weights + per-token act quant (phase 2 `_i8xi8` variants reusing `PE.h`) | small FLOP share; quantize after parity |
| LSTM (pred-net) | fp32 | fp32 or i8 gates | tiny; recurrence-sensitive |
| Norms, softmax, activations, residuals, PE adds | fp32 | fp32 | matches existing library |
| Codec decoder | fp32 | fp32 (evaluate i8 later) | waveform-quality sensitive |
| Rotation trick | n/a | evaluate SpinQuant-style FHT (R4 analog) before the down projections if int4 outliers appear | `FHT.h` is ready |

## 7. Execution patterns — where each model piece runs

- **pref (prefill) pattern**: Parakeet encoder, Magpie text encoder, codec decoder —
  whole sequence, spatial pipeline, weights streamed per token block.
- **dec (decode) pattern**: TDT decoding, Magpie AR decoder + local transformer —
  one step, temporally shared engines, HBM caches; SpinQuant's decode tricks
  (KV-in-weight-channels, engine muxing) apply directly at production time.
- **Third pattern — cross-attention** (new, promoted from `HMT.h`'s memory-slot
  attention): a pref-side producer writes K/V **once** to HBM
  (`pref_cross_K/V_writer`), dec-side **load-only** managers replay them every step at a
  fixed length. No new attention engines; masking is `MASK_PADDING`.
- **Rate changes** are explicit tasks (`im2col` stride, `stream_expander/compressor`),
  so each wrapper derives its stage's frame count from one top-level `seq_len` —
  the property gate 3 verifies (§10).

The skeleton projects sequence per-layer kernels from the host (acyclic graphs, runnable
everywhere); fusing the layer loop in-kernel with the SpinQuant io-ring + ready-stream
back-edge is a mechanical phase-2 change.

## 8. Streaming story (cache-aware streaming Conformer, phase 5)

Chunked inference = the same encoder graph with three substitutions:
`MASK_CHUNK_BAND(left_ctx, chunk_size)` for the attention mask;
`pref_ring_state_cache_manager` replaying/absorbing per-layer left context (attention
K/V tails and the DWConv's (k−1)·dilation frames); `dec_DWConv1D_step` (or the causal
streaming `pref_DWConv1D`, already causal) for the conv module. The skeleton's causal
DWConv is deliberately the streaming-deployable form; offline checkpoints with 'same'
padding use the tile variant or are fine-tuned causal (NeMo supports both). On-chip
`Audio_Frontend.h` completes the microphone-to-text pipeline.

## 9. Composability: the "new voice-AI customer" workflow

Assembling an accelerator for a new architecture:

1. **Config**: copy a project `config_u280.h`, fill the macro contract — model dims with
   `log2_` twins, speech macros (`N_MELS`, `CONV_KERNEL`, `N_CODEBOOKS`, …), parallelism
   constants. (The full legacy macro set must be present — §11-R3.)
2. **Pick primitives** from §3 + the LLM library; anything pointwise-conv-, GEMM-, or
   attention-shaped is already there.
3. **Wrap + wire**: thin wrappers fixing template args, one `tapa::task()` graph per
   kernel; reuse the loaders/drainers/width-converters from `data_io.h` for all HBM and
   rate-change glue.
4. **Bring up fp32** with the `_ref` GEMMs + `MHA_fp32` engines (runnable with plain g++
   via `tools/sim_stubs` — no FPGA toolchain needed for functional work), then swap
   call sites to the quantized engines with calibration tables.
5. **Synthesize** with the existing `tapa compile` → RapidStream flow.

Worked micro-example — a **Whisper-style encoder** needs *zero new modules*: host mel →
2× `pref_Conv1D` (GELU) → `pref_Pos_Encoding_Add` → N× {LN(mean) → MHSA with `MASK_NONE`
→ FFN(GELU)} — every row already in the catalog. A speech-LLM (audio encoder + Llama
decoder) is this encoder next to the unmodified SpinQuant decode kernel.

## 10. Roadmap

- **P0 (this delivery)**: catalog, mappings, 14 new/edited `Modules/` headers, two
  project skeletons, sim stubs, verification gates below.
- **P1 — Parakeet-CTC parity**: weight exporter from the NeMo checkpoint (layouts are
  specified in `Parakeet_Encoder_Prefilling.h`), real im2col body, matrix_bd rel-pos
  path, csim numeric parity vs NeMo (fp32 convs + W4A4 transformer).
- **P2 — TDT + performance**: LSTM/joint graph + `tdt_greedy_controller` body; W4A4/i8
  swap-in with calibration; in-kernel layer ring; `tapa compile` + RapidStream configs;
  optimized (systolic/DSP-packed) conv variants.
- **P3 — Magpie core**: exact checkpoint dims, real multi-codebook sampler, frame
  stacking, local transformer (AR mode), end-to-end TTS csim parity.
- **P4 — codec at real dims**: streaming line-buffer Conv1D + polyphase ConvT1D, Snake
  cost optimization, i8 conv evaluation.
- **P5 — streaming + frontend**: ring state cache body, chunked E2E, on-chip STFT/mel,
  MaskGit mode.

**Verification gates delivered in P0** (all runnable via `tools/sim_stubs`, commands in
each project's `Tapa_Command`):

1. *Compile*: all new headers + both project graphs compile (g++ 13, and by construction
   the `tapa g++` path uses identical sources).
2. *Numeric unit tests vs CPU golds*: `Activations_tb` (7 activations incl. Snake, GLU),
   `LayerNorm_mean_tb` (true-LN + legacy RMS parity), `Conformer_Conv_tb` (the 7-primitive
   conv-module chain, max err ~4e-9), `Cross_Attention_tb` (writers + replay + engines +
   padding mask + softmax, ~5e-8), `ConvT1D_tb` (~2e-8).
3. *Stream accounting*: `Parakeet_Encoder_Prefilling_tb` (frontend → conformer blocks →
   CTC head) and `Magpie_TTS_tb` (embed → encoder → cross-KV → AR frames → sampler →
   codec → waveform) run to completion with sane outputs — the TAPA-deadlock class of
   bug is caught now, not in P1.

## 11. Risks and open decisions

- **R1 im2col vs native Conv2D**: lowering reuses the entire GEMM/quant stack at the cost
  of ×k² patch bandwidth (on-chip). Subsampling is a small FLOP share; revisit natively
  only if profiling flags it.
- **R2 non-power-of-two dims** (mels 80/128, vocab 1025, T/8 lengths, d_model 768):
  handled by runtime dims + `pref_io_padding/discard`; every new `max_*` macro **must**
  ship a correct `log2_` twin — a stale twin silently truncates accumulators.
- **R3 config-guard collision**: project configs replace `Modules/config.h` wholesale, so
  they must define the full legacy macro set; new headers default their own macros via
  `#ifndef`. A namespaced config is a possible future cleanup, deliberately not done here.
- **R4 recurrences**: LSTM h/c dependence serializes time steps (fine at pred-net size);
  Snake/tanh/sigmoid DSP cost unmeasured until synthesis (P2).
- **R5 rate-change consistency**: mismatched per-stage frame counts deadlock TAPA graphs
  — gate 3 exists precisely for this; keep it green on every wiring change.
- **R6 variable trip counts** (CTC/TDT/sampling): all bounded by `MAX_*` macros with
  count side-streams; TAPA-friendly by construction.
- **R7 skeleton fidelity deltas** (documented in the kernel headers): causal-vs-same
  DWConv, single-stage subsampling stand-in, ac-only rel-pos, host-sequenced layer loop,
  K_parallel=1 self-attn cache in the Magpie skeleton. Each has its production
  counterpart named in place.
