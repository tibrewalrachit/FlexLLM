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
// Magpie-TTS (NeMo encoder-decoder TTS over audio-codec tokens) - U280 config.
// Complete config contract replacing Modules/config.h (same guard) - see the
// Parakeet_ASR/config_u280.h note.
//
// Representative dims for a ~357M Magpie-TTS variant: d_model 768, 12 heads x 64,
// 6 encoder + 12 decoder layers, d_ff 3072, 8 codebooks x 1024 entries.
// ACTION ITEM (phase-3): extract exact dims (incl. the audio codec's real channel
// widths and upsampling factors) from the target NeMo checkpoint.
// NOTE: HIDDEN_DIM=768 is intentionally NOT a power of two - it exercises the
// library's ceil-log2 accumulator-width and pad/discard paths (design doc risks).
// ============================================================================

// //decoder transformer (the "decoder block" of the module library)
#define DECODER_LAYER_NUM 12
#define ENCODER_LAYER_NUM 6
#define MAX_PRE_SEQ_LEN 256             // max text (encoder) length, padded to 16
#define MAX_DEC_SEQ_LEN 512             // max generated audio frames
#define MAX_SUM_SEQ_LEN (MAX_PRE_SEQ_LEN + MAX_DEC_SEQ_LEN)
#define log2_MAX_PRE_SEQ_LEN 8
#define log2_MAX_SUM_SEQ_LEN 10

#define HIDDEN_DIM 768                  // d_model
#define log2_HIDDEN_DIM 10              // ceil(log2(768))

#define KV_HIDDEN_DIM 768
#define log2_KV_HIDDEN_DIM 10

#define HEAD_DIM 64
#define log2_HEAD_DIM 6
#define sqrt_HEAD_DIM 8

#define Q_HEAD_NUM (HIDDEN_DIM/HEAD_DIM)          // 12
#define KV_HEAD_NUM (KV_HIDDEN_DIM/HEAD_DIM)      // 12
#define ATTN_GROUP_NUM (HIDDEN_DIM/KV_HIDDEN_DIM) // 1

#define INTER_DIM 3072                  // d_ff
#define log2_INTER_DIM 12
#define sqrt_INTER_DIM 55.42562584f

#define VOCAB_SIZE 256                  // byte-level text vocab

// //audio codec tokens
#define N_CODEBOOKS 8
#define CODEBOOK_SIZE 1024

// //codec decoder (small representative dims; real codec dims are a phase-4 item -
// //the tile-based reference convs would not fit them on chip anyway, see design doc)
#define CODEC_EMB_DIM 128               // summed codec-token embedding width
#define CODEC_CH 64                     // conv channel count inside the generator
#define CODEC_KERNEL 7
#define CODEC_UP_0 4                    // first ConvT1D upsampling factor
#define CODEC_UP_1 2                    // second ConvT1D upsampling factor
#define MAX_CODEC_FRAMES 256

// // U280 fp32 skeleton config
// Prefilling (text encoder / cross-KV build) config
constexpr int  TOKEN_PARALLEL = 8;
constexpr int  PRE_W_PARALLEL = 16;
constexpr int  PRE_K_PARALLEL = 16;
constexpr int  PRE_V_PARALLEL = 16;
constexpr int  EMBED_PARALLEL = 8;
// Decoding (AR frame loop) config
constexpr int  T_BLOCK_PARALLEL = 8;
constexpr int  DEC_W_PARALLEL = 8;
constexpr int  CROSS_K_PARALLEL = 16;   // must match the pref-side cross-KV writer
constexpr int  CROSS_V_PARALLEL = 16;

#endif
