#ifndef _RELPOS_MHA_H_
#define _RELPOS_MHA_H_
#include "config.h"

// Relative-positional multi-head self-attention (Transformer-XL style), as used by the
// Conformer/FastConformer encoder in Parakeet.
//
// Decomposition (Transformer-XL / NeMo RelPositionMultiHeadAttention):
//   score(q, k) = (Q + u) K^T  +  (Q + v) R^T  |rel-shifted
//                 \_ matrix_ac _/  \_ matrix_bd _/
// where R are relative-position embeddings projected by pos_proj (a plain Linear), and
// u, v are learned per-head bias vectors.
//
// REUSE MAP - only the bd path is new:
//   matrix_ac: fold u into Q right after the Q projection (one vector add - the existing
//              dequant already streams Q; add pref_relpos_u_bias_add below), then the
//              EXISTING pref_MHA_i8xi8_qxk_template computes (Q+u) K^T unchanged.
//   R projection: EXISTING pref_Linear_Layer_* on the host-precomputed sinusoid table
//                 (or precompute R = pos_proj(sinusoids) offline and stream it, like the
//                 RoPE tables - preferred, zero runtime cost; see design doc).
//   matrix_bd: (Q + v) R^T is another GEMM over the same engines - instantiate a second
//              pref_MHA_i8xi8_qxk_template with R in place of K (stub wrapper below).
//   rel_shift: pure index remap on the bd score stream (stub below).
//   final add: matrix_ac + shifted matrix_bd -> existing pref_Residual_Layer shape.
//
// Quantization note (design doc 6): phase-1 runs the bd path fp32 (pref_MHA-style fp32
// engine or the fp32 systolic array) while ac stays on the i8 path; revisit i8 bd once
// per-head R scales are calibrated.

// ---------------------------------------------------------------- u/v bias add (real body)
// Adds a per-head learned bias vector (u for the ac path, v for the bd path) to the
// streamed Q: head_num x head_dim biases arrive once on bias_stream, then Q streams
// through in the library's [seq block][head][head_dim] order.

template <typename T, int io_parallel, int head_dim = HEAD_DIM, int max_head_num = Q_HEAD_NUM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_relpos_uv_bias_add_template(
    tapa::istream<hls::vector<T, io_parallel>>& q_stream,
    tapa::istream<T>& bias_stream,                 // head_num * head_dim values, once
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int head_num = max_head_num,
    int seq_len = max_seq_len
){
    T bias[max_head_num][head_dim];

    bias_load_loop: for (int H = 0; H < head_num; H++){
        for (int k = 0; k < head_dim; k++) {
        #pragma HLS pipeline II=1
            bias[H][k] = bias_stream.read();
        }
    }

    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        head_loop: for (int H = 0; H < head_num; H++){
            dim_loop: for (int k = 0; k < head_dim; k++) {
            #pragma HLS pipeline II=1
                hls::vector<T, io_parallel> q_pack = q_stream.read();
                hls::vector<T, io_parallel> out_pack;
                for(int i = 0; i < io_parallel; i++){
                    out_pack[i] = q_pack[i] + bias[H][k];
                }
                output_stream.write(out_pack);
            }
        }
    }
}

// ---------------------------------------------------------------- rel-shift (stub)
// Transformer-XL relative shift: bd scores arrive indexed by relative position
// r in [0, 2*seq_len-1) (R spans -(seq_len-1)..seq_len-1); output re-indexes them to
// absolute key position k for each query q: out[q][k] = in[q][(seq_len - 1) + k - q].
// Same stream shape in and out ([seq block][head][seq_len] like the mask/softmax path),
// so it drops between the bd GEMM and the score add.
// TODO(phase-2): real body = per-query row buffer of 2*seq_len-1 scores + remapped read.

template <typename T, int io_parallel, int max_seq_len = MAX_PRE_SEQ_LEN, int head_num = 1>
void pref_rel_shift_template(
    tapa::istream<hls::vector<T, io_parallel>>& bd_stream,   // [seq block][head][2*seq_len-1] rel positions
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream, // [seq block][head][seq_len] key positions
    int seq_len = max_seq_len
){
    // ---- shape-correct STUB: drains rel-position rows, emits zero key-position rows ----
    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        attn_head_loop: for (int H = 0; H < head_num; H++){
            in_loop: for (int k = 0; k < 2 * seq_len - 1; k++) {
            #pragma HLS loop_tripcount min=1 max=2*max_seq_len
            #pragma HLS pipeline II=1
                bd_stream.read();
            }
            out_loop: for (int k = 0; k < seq_len; k++) {
            #pragma HLS loop_tripcount min=1 max=max_seq_len
            #pragma HLS pipeline II=1
                hls::vector<T, io_parallel> zero_pack;
                for(int i = 0; i < io_parallel; i++){
                    zero_pack[i] = 0;
                }
                output_stream.write(zero_pack);
            }
        }
    }
}

// ---------------------------------------------------------------- ac + bd score add (real body)
// Elementwise add of the two score streams ([seq block][head][kv positions]) - the same
// shape pref_Residual_Layer adds, duplicated here with head_num looping so the project
// graph reads naturally.

template <typename T, int io_parallel, int max_hidden_dim = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN, int head_num = 1>
void pref_relpos_score_add_template(
    tapa::istream<hls::vector<T, io_parallel>>& ac_stream,
    tapa::istream<hls::vector<T, io_parallel>>& bd_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int io_hidden_dim = max_hidden_dim
){
    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        attn_head_loop: for (int H = 0; H < head_num; H++){
            add_loop: for (int k = 0; k < io_hidden_dim; k++) {
            #pragma HLS loop_tripcount min=1 max=max_hidden_dim
            #pragma HLS pipeline II=1
                hls::vector<T, io_parallel> ac_pack = ac_stream.read();
                hls::vector<T, io_parallel> bd_pack = bd_stream.read();
                hls::vector<T, io_parallel> out_pack;
                for(int i = 0; i < io_parallel; i++){
                    out_pack[i] = ac_pack[i] + bd_pack[i];
                }
                output_stream.write(out_pack);
            }
        }
    }
}

#endif
