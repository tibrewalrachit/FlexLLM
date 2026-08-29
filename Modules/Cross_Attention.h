#ifndef _CROSS_ATTENTION_H_
#define _CROSS_ATTENTION_H_
#include "config.h"

// Cross-attention support (Magpie AR decoder attending to the text-encoder memory; any
// encoder-decoder speech model).
//
// KEY REUSE FACT: cross-attention needs NO new attention engines. The existing
// dec_MHA_i8xi8_qxk_template / dec_MHA_i8xi8_axv_template (MHA.h) compute Q x K^T and
// A x V regardless of where K/V came from. What differs from self-attention:
//   1. K/V are computed ONCE from the encoder output (by the encoder kernel, using the
//      existing pref_ K/V projection + quant path) and written to HBM by
//      pref_cross_KV_writer_template below;
//   2. every decode step REPLAYS them read-only with a FIXED length (no append/store
//      phase, no causal growth) - the load-only cache managers below, which are
//      dec_K_cache_manager_template / dec_V_cache_manager_template (MHA.h) minus their
//      store phase;
//   3. masking is MASK_PADDING over the encoder's valid length (Attention_Mask.h), not
//      causal.
// In-repo precursor: HMT.h's memory-slot attention (fixed-size memory, decoder-side
// queries) - this header is that pattern promoted to a first-class primitive.
//
// HBM layouts intentionally match the self-attention caches so testbench plumbing carries
// over: K [block_id][head][mem_pos/K_parallel][head_dim] lanes = K_parallel positions;
// V stored transposed like pref_V_cache_manager_template.

// ---------------------------------------------------------------- encoder-side KV writers
// Drain the encoder's K / V streams for one decoder layer's cross-attention into HBM.
// Input contract for BOTH writers: [M kv-position block][channel] packs of
// hls::vector<T, KV_parallel> where lanes are KV_parallel consecutive positions and
// channels are head-major (h*head_dim + d) - exactly the output of
// pref_io_buffer<T, io_parallel, KV_parallel> after the K/V projection GEMM.
// Storage layouts match what the load-only managers below replay.

template <typename T, int K_parallel, int K_head_num, int K_head_dim = HEAD_DIM, int max_mem_len = MAX_PRE_SEQ_LEN>
void pref_cross_K_writer_template(
    tapa::istream<hls::vector<T, K_parallel>>& k_stream,
    tapa::mmap<hls::vector<T, K_parallel>> k_mem,
    int block_id,
    int mem_len = max_mem_len,
    int addr_bias = 0
){
    mem_block_loop: for (int M = 0; M < mem_len/K_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_mem_len/K_parallel
        channel_loop: for (int c = 0; c < K_head_num * K_head_dim; c++) {
        #pragma HLS pipeline II=1
            hls::vector<T, K_parallel> k_pack = k_stream.read();
            int H = c / K_head_dim;
            int d = c % K_head_dim;
            int bias = addr_bias + ((block_id * K_head_num + H) * (max_mem_len/K_parallel) + M) * K_head_dim;
            k_mem[bias + d] = k_pack;
        }
    }
}

template <typename T, int V_parallel, int V_head_num, int V_head_dim = HEAD_DIM, int max_mem_len = MAX_PRE_SEQ_LEN>
void pref_cross_V_writer_template(
    tapa::istream<hls::vector<T, V_parallel>>& v_stream,
    tapa::mmap<hls::vector<T, V_parallel>> v_mem,
    int block_id,
    int mem_len = max_mem_len,
    int addr_bias = 0
){
    mem_block_loop: for (int M = 0; M < mem_len/V_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_mem_len/V_parallel
        channel_loop: for (int c = 0; c < V_head_num * V_head_dim; c++) {
        #pragma HLS pipeline II=1
            hls::vector<T, V_parallel> v_pack = v_stream.read();
            int H = c / V_head_dim;
            int d = c % V_head_dim;
            int bias = addr_bias + ((block_id * V_head_num + H) * V_head_dim + d) * (max_mem_len/V_parallel);
            v_mem[bias + M] = v_pack;
        }
    }
}

// ---------------------------------------------------------------- decode-side load-only K manager
// Per decode step: replays the encoder K memory for every head, in the exact stream shape
// dec_MHA_i8xi8_qxk_template expects from dec_K_cache_manager_template - but with no store
// phase and a FIXED mem_len (the encoder length), independent of the decode step.

template <typename T, int K_parallel, int K_head_num, int K_head_dim = HEAD_DIM, int max_mem_len = MAX_PRE_SEQ_LEN>
void dec_cross_K_cache_manager_template(
    tapa::mmap<hls::vector<T, K_parallel>> k_mem,
    tapa::ostream<hls::vector<T, K_parallel>>& k_stream,
    int block_id,
    int mem_len = max_mem_len,
    int addr_bias = 0
){
    head_loop: for (int H = 0; H < K_head_num; H++){
        mem_block_loop: for (int M = 0; M < mem_len/K_parallel; M++){
        #pragma HLS loop_tripcount min=1 max=max_mem_len/K_parallel
            int bias = addr_bias + ((block_id * K_head_num + H) * (max_mem_len/K_parallel) + M) * K_head_dim;
            replay_loop: for (int k = 0; k < K_head_dim; k++) {
            #pragma HLS pipeline II=1
                k_stream.write(k_mem[bias + k]);
            }
        }
    }
}

// ---------------------------------------------------------------- decode-side load-only V manager
// Same idea for V (stored transposed, replayed in the shape dec_MHA_i8xi8_axv_template
// consumes from dec_V_cache_manager_template).

template <typename T, int V_parallel, int V_head_num, int V_head_dim = HEAD_DIM, int max_mem_len = MAX_PRE_SEQ_LEN>
void dec_cross_V_cache_manager_template(
    tapa::mmap<hls::vector<T, V_parallel>> v_mem,
    tapa::ostream<hls::vector<T, V_parallel>>& v_stream,
    int block_id,
    int mem_len = max_mem_len,
    int addr_bias = 0
){
    head_loop: for (int H = 0; H < V_head_num; H++){
        dim_loop: for (int k = 0; k < V_head_dim; k++) {
            int bias = addr_bias + ((block_id * V_head_num + H) * V_head_dim + k) * (max_mem_len/V_parallel);
            replay_loop: for (int M = 0; M < mem_len/V_parallel; M++) {
            #pragma HLS loop_tripcount min=1 max=max_mem_len/V_parallel
            #pragma HLS pipeline II=1
                v_stream.write(v_mem[bias + M]);
            }
        }
    }
}

#endif
