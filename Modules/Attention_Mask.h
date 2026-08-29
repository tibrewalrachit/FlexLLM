#ifndef _ATTENTION_MASK_H_
#define _ATTENTION_MASK_H_
#include "config.h"

// Parameterized attention-mask task for the speech extension.
// Drop-in generalization of pref_causal_mask_template (MHA.h): sits on the attention-score
// stream between the QK^T engine (after dequant) and the Softmax, same stream shape
// ([seq_len/io_parallel] blocks x head_num x io_hidden_dim kv positions), so switching a
// model from causal LLM attention to bidirectional/chunked speech attention is a pure
// wiring change in the project top-level.
//
// Modes:
//   MASK_NONE       - bidirectional encoder attention (Parakeet offline, Magpie text encoder).
//                     Positions >= valid_len are still masked so batched variable-length
//                     audio works (valid_len == kv length; pass io_hidden_dim to disable).
//   MASK_CAUSAL     - lower-triangular; bit-equivalent to pref_causal_mask_template when
//                     valid_len >= io_hidden_dim.
//   MASK_PADDING    - alias of MASK_NONE semantics with valid_len required; kept as a
//                     distinct mode so project wiring documents intent.
//   MASK_CHUNK_BAND - cache-aware streaming Conformer: query at position q (chunk index
//                     q/chunk_size) may attend to its whole current chunk (non-causal
//                     inside the chunk) plus left_ctx positions of left context, i.e.
//                     chunk_start - left_ctx <= k < chunk_start + chunk_size.

enum MaskMode {
    MASK_NONE = 0,
    MASK_CAUSAL = 1,
    MASK_PADDING = 2,
    MASK_CHUNK_BAND = 3
};

template <typename T, int io_parallel, MaskMode mode, int max_hidden_dim = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN, int head_num = 1>
void pref_Attention_Mask_template(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int io_hidden_dim = max_hidden_dim,   // kv positions streamed per query row
    int valid_len = max_hidden_dim,       // key-padding boundary (kv positions >= valid_len masked)
    int left_ctx = 0,                     // MASK_CHUNK_BAND: left-context length in kv positions
    int chunk_size = max_hidden_dim       // MASK_CHUNK_BAND: chunk length in query/kv positions
){
    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
        #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        attn_head_loop: for (int H = 0; H < head_num; H++){
            mask_loop: for (int k = 0; k < io_hidden_dim; k++) {
            #pragma HLS loop_tripcount min=1 max=max_hidden_dim
            #pragma HLS pipeline II=1
                hls::vector<T, io_parallel> input_pack = input_stream.read();
                hls::vector<T, io_parallel> output_pack;
                for(int i = 0; i < io_parallel; i++){
                    int q = M * io_parallel + i;
                    bool pass;
                    if(mode == MASK_CAUSAL){
                        pass = (k <= q) && (k < valid_len);
                    }
                    else if(mode == MASK_CHUNK_BAND){
                        int chunk_start = (q / chunk_size) * chunk_size;
                        pass = (k >= chunk_start - left_ctx) && (k < chunk_start + chunk_size) && (k < valid_len);
                    }
                    else{ // MASK_NONE / MASK_PADDING
                        pass = (k < valid_len);
                    }
                    if(pass){
                        output_pack[i] = input_pack[i];
                    }
                    else {
                        output_pack[i] = -1e32;
                    }
                }
                output_stream.write(output_pack);
            }
        }
    }
}

// Decode-side twin: one query step at position q_pos; lanes are CONSECUTIVE KV POSITIONS
// (kv position = k * kv_parallel + i), heads handled by the caller's head loop - matching
// how the decode-side cache managers replay scores. Used by the Magpie AR decoder's
// cross-attention (MASK_PADDING over the encoder memory length); self-attention causality
// in decode is usually already enforced by the KV cache length.

template <typename T, int kv_parallel, MaskMode mode, int max_kv_len = MAX_SUM_SEQ_LEN>
void dec_Attention_Mask_template(
    tapa::istream<hls::vector<T, kv_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, kv_parallel>>& output_stream,
    int kv_len = max_kv_len,              // kv positions streamed (kv_len/kv_parallel packs)
    int valid_len = max_kv_len,
    int q_pos = 0,
    int left_ctx = 0,
    int chunk_size = max_kv_len
){
    mask_loop: for (int k = 0; k < kv_len/kv_parallel; k++) {
    #pragma HLS loop_tripcount min=1 max=max_kv_len/kv_parallel
    #pragma HLS pipeline II=1
        hls::vector<T, kv_parallel> input_pack = input_stream.read();
        hls::vector<T, kv_parallel> output_pack;
        for(int i = 0; i < kv_parallel; i++){
            int pos = k * kv_parallel + i;
            bool pass;
            if(mode == MASK_CAUSAL){
                pass = (pos <= q_pos) && (pos < valid_len);
            }
            else if(mode == MASK_CHUNK_BAND){
                int chunk_start = (q_pos / chunk_size) * chunk_size;
                pass = (pos >= chunk_start - left_ctx) && (pos < chunk_start + chunk_size) && (pos < valid_len);
            }
            else{ // MASK_NONE / MASK_PADDING
                pass = (pos < valid_len);
            }
            if(pass){
                output_pack[i] = input_pack[i];
            }
            else {
                output_pack[i] = -1e32;
            }
        }
        output_stream.write(output_pack);
    }
}

#endif
