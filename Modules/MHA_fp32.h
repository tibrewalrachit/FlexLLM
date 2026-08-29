#ifndef _MHA_FP32_H_
#define _MHA_FP32_H_
#include "config.h"

// fp32 reference attention engines.
//
// WHY THIS EXISTS: the library's production attention path is i8xi8 with static
// calibration scales (MHA.h) - the right deployment answer, but it needs per-model
// calibration tables before anything runs. These fp32 engines are drop-in stream-shape
// compatible with the i8 chain MINUS the quant/dequant steps, so a NEW model (a new
// voice-AI customer's architecture) can be brought up functionally in fp32 first, then
// each attention site swapped to the i8 path once scales are calibrated. They are naive
// MAC loops, not DSP-packed systolic arrays - bring-up and unit-test material, not the
// performance path. Also the phase-1 path for the speech skeletons (Parakeet encoder,
// Magpie), matching the design doc's staged quantization strategy.
//
// Stream-shape contracts (identical to the i8 chain):
//   pref qxk: Q [M block][head][head_dim] vec<io_parallel>  x  K replay from
//             pref_K_cache_manager_template [M][head][group][N][dim] vec<K_parallel>
//             -> scores [M][head][kv position] vec<io_parallel>
//   pref axv: A [M][head][seq_len] vec<io_parallel>  x  V replay from
//             pref_V_cache_manager_template [M][head][group][dim block][position] vec<V_parallel>
//             -> out [M][head][head_dim] vec<io_parallel>
// The 1/sqrt(head_dim) factor is applied in qxk via mha_scale_factor (divisor), the same
// convention the i8 path folds into its Q quantizer.

// ---------------------------------------------------------------- prefill Q x K^T

template <typename T, int io_parallel, int K_parallel, int mha_head_num, int mha_head_dim = HEAD_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_MHA_fp32_qxk_template(
    tapa::istream<hls::vector<T, io_parallel>>& q_stream,
    tapa::istream<hls::vector<T, K_parallel>>& k_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& score_stream,
    int seq_len = max_seq_len,
    const T mha_scale_factor = 1.0
){
    T Q[io_parallel][mha_head_dim];
    #pragma HLS ARRAY_PARTITION variable=Q dim=1 complete
    T acc[io_parallel][K_parallel];
    #pragma HLS ARRAY_PARTITION variable=acc dim=0 complete

    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        attn_head_loop: for (int H = 0; H < mha_head_num; H++){
            q_buf_loop: for (int d = 0; d < mha_head_dim; d++) {
            #pragma HLS pipeline II=1
                hls::vector<T, io_parallel> q_pack = q_stream.read();
                for(int i = 0; i < io_parallel; i++){
                    Q[i][d] = q_pack[i];
                }
            }
            kv_block_loop: for (int N = 0; N < seq_len/K_parallel; N++){
            #pragma HLS loop_tripcount min=1 max=max_seq_len/K_parallel
                init_acc_loop: for(int i = 0; i < io_parallel; i++){
                #pragma HLS unroll
                    for(int j = 0; j < K_parallel; j++){
                        acc[i][j] = 0;
                    }
                }
                mac_loop: for (int d = 0; d < mha_head_dim; d++) {
                #pragma HLS pipeline II=4
                    hls::vector<T, K_parallel> k_pack = k_stream.read();
                    for(int i = 0; i < io_parallel; i++){
                        for(int j = 0; j < K_parallel; j++){
                            acc[i][j] += Q[i][d] * k_pack[j];
                        }
                    }
                }
                emit_loop: for(int j = 0; j < K_parallel; j++){
                #pragma HLS pipeline II=1
                    hls::vector<T, io_parallel> score_pack;
                    for(int i = 0; i < io_parallel; i++){
                        score_pack[i] = acc[i][j] / mha_scale_factor;
                    }
                    score_stream.write(score_pack);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- prefill A x V

template <typename T, int io_parallel, int V_parallel, int mha_head_num, int mha_head_dim = HEAD_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_MHA_fp32_axv_template(
    tapa::istream<hls::vector<T, io_parallel>>& a_stream,
    tapa::istream<hls::vector<T, V_parallel>>& v_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len
){
    T A[io_parallel][max_seq_len];
    #pragma HLS ARRAY_PARTITION variable=A dim=1 complete
    #pragma HLS bind_storage variable=A type=ram_2p impl=uram
    T acc[io_parallel][V_parallel];
    #pragma HLS ARRAY_PARTITION variable=acc dim=0 complete

    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        attn_head_loop: for (int H = 0; H < mha_head_num; H++){
            a_buf_loop: for (int k = 0; k < seq_len; k++) {
            #pragma HLS loop_tripcount min=1 max=max_seq_len
            #pragma HLS pipeline II=1
                hls::vector<T, io_parallel> a_pack = a_stream.read();
                for(int i = 0; i < io_parallel; i++){
                    A[i][k] = a_pack[i];
                }
            }
            dim_block_loop: for (int N = 0; N < mha_head_dim/V_parallel; N++){
                init_acc_loop: for(int i = 0; i < io_parallel; i++){
                #pragma HLS unroll
                    for(int j = 0; j < V_parallel; j++){
                        acc[i][j] = 0;
                    }
                }
                mac_loop: for (int k = 0; k < seq_len; k++) {
                #pragma HLS loop_tripcount min=1 max=max_seq_len
                #pragma HLS pipeline II=4
                    hls::vector<T, V_parallel> v_pack = v_stream.read();
                    for(int i = 0; i < io_parallel; i++){
                        for(int j = 0; j < V_parallel; j++){
                            acc[i][j] += A[i][k] * v_pack[j];
                        }
                    }
                }
                emit_loop: for(int j = 0; j < V_parallel; j++){
                #pragma HLS pipeline II=1
                    hls::vector<T, io_parallel> out_pack;
                    for(int i = 0; i < io_parallel; i++){
                        out_pack[i] = acc[i][j];
                    }
                    output_stream.write(out_pack);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- decode Q x K^T (one step)
// Heads loop sequentially. Q arrives as [head][head_dim/block_parallel] vec<block_parallel>;
// K replays as [head][N][dim] vec<K_parallel> (dec_cross_K_cache_manager_template order,
// which also matches a fixed-length self-attention replay). Scores leave as
// [head][kv_len/K_parallel] vec<K_parallel> - lanes are consecutive kv positions, feeding
// dec_Attention_Mask_template and a per-head dec_Softmax<T, K_parallel, ...> loop.

template <typename T, int block_parallel, int K_parallel, int mha_head_num, int mha_head_dim = HEAD_DIM, int max_kv_len = MAX_SUM_SEQ_LEN>
void dec_MHA_fp32_qxk_template(
    tapa::istream<hls::vector<T, block_parallel>>& q_stream,
    tapa::istream<hls::vector<T, K_parallel>>& k_stream,
    tapa::ostream<hls::vector<T, K_parallel>>& score_stream,
    int kv_len = max_kv_len,
    const T mha_scale_factor = 1.0
){
    T Q[mha_head_dim];

    attn_head_loop: for (int H = 0; H < mha_head_num; H++){
        q_buf_loop: for (int k = 0; k < mha_head_dim/block_parallel; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, block_parallel> q_pack = q_stream.read();
            for(int i = 0; i < block_parallel; i++){
                Q[k * block_parallel + i] = q_pack[i];
            }
        }
        kv_block_loop: for (int N = 0; N < kv_len/K_parallel; N++){
        #pragma HLS loop_tripcount min=1 max=max_kv_len/K_parallel
            T acc[K_parallel];
            #pragma HLS ARRAY_PARTITION variable=acc complete
            init_acc_loop: for(int j = 0; j < K_parallel; j++){
            #pragma HLS unroll
                acc[j] = 0;
            }
            mac_loop: for (int d = 0; d < mha_head_dim; d++) {
            #pragma HLS pipeline II=4
                hls::vector<T, K_parallel> k_pack = k_stream.read();
                for(int j = 0; j < K_parallel; j++){
                    acc[j] += Q[d] * k_pack[j];
                }
            }
            hls::vector<T, K_parallel> score_pack;
            for(int j = 0; j < K_parallel; j++){
                score_pack[j] = acc[j] / mha_scale_factor;
            }
            score_stream.write(score_pack);
        }
    }
}

// ---------------------------------------------------------------- decode A x V (one step)
// A arrives as [head][kv_len/V_parallel] vec<V_parallel> (post-softmax, lanes = positions);
// V replays as [head][dim][N] vec<V_parallel> (dec_cross_V_cache_manager_template order).
// Output: [head][head_dim/block_parallel] vec<block_parallel>.

template <typename T, int block_parallel, int V_parallel, int mha_head_num, int mha_head_dim = HEAD_DIM, int max_kv_len = MAX_SUM_SEQ_LEN>
void dec_MHA_fp32_axv_template(
    tapa::istream<hls::vector<T, V_parallel>>& a_stream,
    tapa::istream<hls::vector<T, V_parallel>>& v_stream,
    tapa::ostream<hls::vector<T, block_parallel>>& output_stream,
    int kv_len = max_kv_len
){
    T A[max_kv_len];
    T out[mha_head_dim];

    attn_head_loop: for (int H = 0; H < mha_head_num; H++){
        a_buf_loop: for (int N = 0; N < kv_len/V_parallel; N++) {
        #pragma HLS loop_tripcount min=1 max=max_kv_len/V_parallel
        #pragma HLS pipeline II=1
            hls::vector<T, V_parallel> a_pack = a_stream.read();
            for(int j = 0; j < V_parallel; j++){
                A[N * V_parallel + j] = a_pack[j];
            }
        }
        dim_loop: for (int d = 0; d < mha_head_dim; d++){
            T acc = 0;
            mac_loop: for (int N = 0; N < kv_len/V_parallel; N++) {
            #pragma HLS loop_tripcount min=1 max=max_kv_len/V_parallel
            #pragma HLS pipeline II=4
                hls::vector<T, V_parallel> v_pack = v_stream.read();
                for(int j = 0; j < V_parallel; j++){
                    acc += A[N * V_parallel + j] * v_pack[j];
                }
            }
            out[d] = acc;
        }
        emit_loop: for (int k = 0; k < mha_head_dim/block_parallel; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, block_parallel> out_pack;
            for(int i = 0; i < block_parallel; i++){
                out_pack[i] = out[k * block_parallel + i];
            }
            output_stream.write(out_pack);
        }
    }
}

#endif
