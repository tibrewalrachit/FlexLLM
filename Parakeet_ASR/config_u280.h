#ifndef _CONFIG_H_
#define _CONFIG_H_

#include <tapa.h>
#include <ap_int.h>
#include <ap_fixed.h>
#include <hls_vector.h>
#include <hls_math.h>
#include <hls_stream.h>
#include <vector>
#include <iostream>
#include <cmath>
#include <cstdint>

using namespace std;

// ============================================================================
// Parakeet ASR (NeMo FastConformer encoder + CTC / TDT heads) - U280 config.
//
// This file is the project's COMPLETE config contract: it replaces Modules/config.h
// (same _CONFIG_H_ guard, picked up first on the include path - the SpinQuant projects
// work the same way), so every legacy macro the module library defaults to MUST be
// defined here even when it is speech-specific in meaning.
//
// Representative dims for Parakeet-TDT-0.6B-v2 (FastConformer-XL):
//   d_model 1024, 24 conformer layers, 8 heads x 128, d_ff 4096, conv kernel 9,
//   128 mel bins, 8x conv subsampling, BPE vocab 1024 + blank.
// ACTION ITEM (phase-1): extract the exact dims from the target NeMo checkpoint's
// config and regenerate this file (see docs/NeMo_Speech_Extension.md section 4).
// Every new max_* macro MUST keep its log2_ twin in sync - accumulator widths are
// derived from them (stale twin = silent overflow).
// ============================================================================

// //conformer encoder ("decoder block" = conformer block for the module library)
#define DECODER_LAYER_NUM 24
#define MAX_PRE_SEQ_LEN 1024            // max SUBSAMPLED frame count (~82 s of audio)
#define MAX_DEC_SEQ_LEN 1024            // TDT: max emitted symbols
#define MAX_SUM_SEQ_LEN (MAX_PRE_SEQ_LEN + MAX_DEC_SEQ_LEN)
#define log2_MAX_PRE_SEQ_LEN 10
#define log2_MAX_SUM_SEQ_LEN 11

#define HIDDEN_DIM 1024                 // d_model
#define log2_HIDDEN_DIM 10

#define KV_HIDDEN_DIM 1024              // no GQA in Conformer MHSA
#define log2_KV_HIDDEN_DIM 10

#define HEAD_DIM 128
#define log2_HEAD_DIM 7
#define sqrt_HEAD_DIM 11.313708499f

#define Q_HEAD_NUM (HIDDEN_DIM/HEAD_DIM)          // 8
#define KV_HEAD_NUM (KV_HIDDEN_DIM/HEAD_DIM)      // 8
#define ATTN_GROUP_NUM (HIDDEN_DIM/KV_HIDDEN_DIM) // 1

#define INTER_DIM 4096                  // d_ff
#define log2_INTER_DIM 12
#define sqrt_INTER_DIM 64.0f

#define VOCAB_SIZE 1025                 // 1024 BPE tokens + blank (blank id = 1024)

// //speech front-end
#define N_MELS 128
#define MAX_MEL_SEQ_LEN (MAX_PRE_SEQ_LEN * SUB_FACTOR)
#define SUB_FACTOR 8                    // conv subsampling time reduction
#define SUB_KERNEL 3                    // subsampling conv2d kernel (both dims)
#define SUB_FLAT_DIM ((N_MELS/SUB_FACTOR) * SUB_KERNEL * SUB_KERNEL)  // im2col row = 144

// //conformer conv module
#define CONV_KERNEL 9                   // FastConformer depthwise kernel

// //CTC / TDT decoding
#define CTC_BLANK_ID 1024
#define MAX_SYMBOLS_PER_FRAME 4
#define PRED_HIDDEN 640                 // TDT prediction-network LSTM hidden size
#define TDT_DURATIONS 5                 // duration head classes {0,1,2,3,4}
#define MAX_CTC_TOKENS 512

// // U280 fp32 skeleton config (phase-1 bring-up; W4A4/i8 parallelism follows in phase-2)
// Prefilling (encoder) config
constexpr int  TOKEN_PARALLEL = 8;      // frames per pass
constexpr int  PRE_W_PARALLEL = 16;     // fp32 GEMM weight lanes
constexpr int  PRE_K_PARALLEL = 16;     // K cache lane width (positions)
constexpr int  PRE_V_PARALLEL = 16;     // V cache lane width (channels)
// Decoding (TDT) config
constexpr int  T_BLOCK_PARALLEL = 8;
constexpr int  DEC_W_PARALLEL = 8;

#endif
