#ifndef _PARAKEET_ENCODER_PREFILLING_H_
#define _PARAKEET_ENCODER_PREFILLING_H_

#include "config_u280.h"
#include "PE.h"
#include "data_io.h"
#include "Linear_Layer.h"
#include "Linear_fp32_ref.h"
#include "MHA.h"
#include "MHA_fp32.h"
#include "Attention_Mask.h"
#include "RelPos_MHA.h"
#include "Softmax.h"
#include "Residual_Layer.h"
#include "Swish.h"
#include "Activations.h"
#include "LayerNorm.h"
#include "Conv1D.h"
#include "Conv2D.h"
#include "Decode_Control.h"

// ============================================================================
// Parakeet FastConformer encoder + CTC head - phase-1 fp32 skeleton.
//
// Three top-level kernels, HOST-SEQUENCED per layer (the host invokes
// Parakeet_Encoder_Block once per conformer layer, activations round-tripping
// through io_mmap regions). This keeps every task graph acyclic, so it runs
// under both `tapa g++` csim and the tools/sim_stubs sequential simulator.
// TODO(phase-2): fuse the layer loop in-kernel with the SpinQuant io-ring +
// ready-stream back-edge (SpinQuant_Prefilling_mem_opt.h) to remove the host
// round trips; swap _ref GEMMs for the W4A4 quant chain per the design doc.
//
// io_mmap regions (each REGION_SIZE = MAX_PRE_SEQ_LEN/TOKEN_PARALLEL*HIDDEN_DIM
// packs; the mel region is the same size by construction):
//   region 0                    : host-written log-mel features [seq*8][N_MELS]
//   region 1                    : frontend output = conformer input [seq][HIDDEN]
//   region 1+b (b=1..L)         : output of conformer block b-1
//   region 1+DECODER_LAYER_NUM  : encoder output -> CTC head / TDT joint
//
// Weight mmap layouts (fp32; offline exporter must emit these orders):
//   w_sub_mmap    : subsampling projection [ceil(H/wp)][SUB_FLAT_DIM] packs
//   w_qkvo_mmap   : per matrix region {q,k,v,o}, region stride
//                   DECODER_LAYER_NUM*QKVO_W_SIZE, layer-major inside;
//                   attention out-channels HEAD-MAJOR (h*HEAD_DIM+d)
//   w_ffn_mmap    : regions {ffn1_up, ffn1_down, ffn2_up, ffn2_down}; the 0.5
//                   macaron half-step scale is FOLDED into the down matrices
//   w_convpw_mmap : regions {pw1 (H->2H, value half then gate half), pw2 (H->H)}
//   w_dw_mmap     : depthwise taps, per layer per channel k taps then bias
//   w_bn_mmap     : folded BatchNorm {scale,bias} per channel per layer
//   gamma_mmap    : norm slots, index = block_id*NORM_SLOTS + slot with slots
//                   {0:ln_ffn1, 1:ln_mhsa, 2:ln_conv, 3:ln_ffn2, 4:relpos_u_bias};
//                   gammas at [slot_idx], betas at [TOTAL_SLOTS + slot_idx]
//   w_ctc_mmap    : CTC head [ceil(VOCAB/wp)][HIDDEN] packs
//
// Skeleton deltas vs NeMo FastConformer (documented, phase-2 items):
//   - rel-pos attention runs matrix_ac only (u-bias folded into Q); the matrix_bd
//     path (pref_MHA_qxpos + pref_rel_shift_template + pref_relpos_score_add_template)
//     is stubbed at module level and not yet wired here
//   - depthwise conv is CAUSAL (streaming-deployable); NeMo offline checkpoints use
//     'same' padding - use pref_DWConv1D_tile_fp32xfp32 for bit-matching those
//   - subsampling is a single-stage im2col stand-in for the 3-stage
//     depthwise-separable stack; the im2col adapter body is a phase-2 stub
//   - the final encoder LayerNorm is folded into the last block's drain (omitted)
// ============================================================================

#define NORM_SLOTS 5
#define TOTAL_NORM_SLOTS (NORM_SLOTS * DECODER_LAYER_NUM)
#define REGION_SIZE (MAX_PRE_SEQ_LEN/TOKEN_PARALLEL * HIDDEN_DIM)
#define QKVO_W_SIZE ((HIDDEN_DIM/PRE_W_PARALLEL) * HIDDEN_DIM)
#define FFN_W_SIZE ((INTER_DIM/PRE_W_PARALLEL) * HIDDEN_DIM)   // up and down are equal
#define PW1_W_SIZE ((2*HIDDEN_DIM/PRE_W_PARALLEL) * HIDDEN_DIM)
#define PW2_W_SIZE ((HIDDEN_DIM/PRE_W_PARALLEL) * HIDDEN_DIM)

// ---------------------------------------------------------------------------- frontend wrappers

void pref_mel_loader(
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> io_mmap,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& mel_stream,
    int seq_len
){
    pref_input_loader<float, TOKEN_PARALLEL, N_MELS, MAX_MEL_SEQ_LEN>(
        io_mmap, mel_stream, 0, seq_len * SUB_FACTOR, N_MELS);
}

void pref_sub_im2col(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& mel_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& patch_stream,
    int seq_len
){
    pref_im2col_stream_adapter_template<float, TOKEN_PARALLEL, SUB_KERNEL, SUB_KERNEL,
                                        SUB_FACTOR, SUB_FACTOR, 1, N_MELS, MAX_MEL_SEQ_LEN>(
        mel_stream, patch_stream, seq_len * SUB_FACTOR, N_MELS, 1);
}

void pref_sub_weight_loader(
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_sub_mmap,
    tapa::ostream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    int seq_len
){
    pref_weight_loader<float, PRE_W_PARALLEL, TOKEN_PARALLEL, SUB_FLAT_DIM, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        w_sub_mmap, w_stream, 0, seq_len, SUB_FLAT_DIM, HIDDEN_DIM);
}

void pref_sub_proj(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& patch_stream,
    tapa::istream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& embed_stream,
    int seq_len
){
    pref_Linear_Layer_fp32xfp32_ref<TOKEN_PARALLEL, PRE_W_PARALLEL, SUB_FLAT_DIM, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        patch_stream, w_stream, embed_stream, seq_len, SUB_FLAT_DIM, HIDDEN_DIM);
}

void pref_embed_drainer(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& embed_stream,
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> io_mmap,
    int seq_len
){
    pref_output_drainer<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        embed_stream, io_mmap, 1, seq_len, HIDDEN_DIM);
}

// ---------------------------------------------------------------------------- frontend top

void Parakeet_Frontend(
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> io_mmap,
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_sub_mmap,
    int seq_len   // SUBSAMPLED frame count; host wrote seq_len*SUB_FACTOR mel frames
){
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> mel_stream("mel");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> patch_stream("patch");
    tapa::stream<hls::vector<float, PRE_W_PARALLEL>, 64> w_sub_stream("w_sub");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> embed_stream("embed");

    tapa::task()
        .invoke(pref_mel_loader, io_mmap, mel_stream, seq_len)
        .invoke(pref_sub_im2col, mel_stream, patch_stream, seq_len)
        .invoke(pref_sub_weight_loader, w_sub_mmap, w_sub_stream, seq_len)
        .invoke(pref_sub_proj, patch_stream, w_sub_stream, embed_stream, seq_len)
        .invoke(pref_embed_drainer, embed_stream, io_mmap, seq_len)
    ;
}

// ---------------------------------------------------------------------------- conformer block wrappers

void pref_block_input_loader(
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> io_mmap,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& x_stream,
    int seq_len, int block_id
){
    pref_input_loader<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        io_mmap, x_stream, block_id + 1, seq_len, HIDDEN_DIM);
}

void pref_res_fork(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& main_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& res_stream,
    int seq_len
){
    pref_stream_distributor<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        in_stream, main_stream, res_stream, 2, HIDDEN_DIM, seq_len);
}

// One loader per norm site; slot picks {0:ln_ffn1, 1:ln_mhsa, 2:ln_conv, 3:ln_ffn2, 4:u_bias}.
void pref_norm_gamma_loader(
    tapa::mmap<float> gamma_mmap,
    tapa::ostream<float>& gamma_stream,
    int block_id, int slot
){
    pref_Layer_Norm_gamma_beta_loader<float, HIDDEN_DIM, true, TOTAL_NORM_SLOTS>(
        gamma_mmap, gamma_stream, block_id * NORM_SLOTS + slot);
}

// The u-bias slot reuses the same table but has no beta.
void pref_u_bias_loader(
    tapa::mmap<float> gamma_mmap,
    tapa::ostream<float>& u_stream,
    int block_id
){
    pref_Layer_Norm_gamma_beta_loader<float, HIDDEN_DIM, false, TOTAL_NORM_SLOTS>(
        gamma_mmap, u_stream, block_id * NORM_SLOTS + 4);
}

void pref_conformer_layer_norm(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::istream<float>& gamma_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    // enable_mean=true: true LayerNorm (NeMo Conformer), with beta.
    pref_Layer_Norm<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN, true, false, true>(
        in_stream, gamma_stream, out_stream, seq_len, HIDDEN_DIM);
}

void pref_qkvo_weight_loader(
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_qkvo_mmap,
    tapa::ostream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    int seq_len, int block_id, int matrix   // matrix: 0=q 1=k 2=v 3=o
){
    // Block-major layout: matrices of layer b at units (b*4 + matrix) * QKVO_W_SIZE,
    // addressed through the loader's block_id stride.
    pref_weight_loader<float, PRE_W_PARALLEL, TOKEN_PARALLEL, HIDDEN_DIM, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        w_qkvo_mmap, w_stream, block_id * 4 + matrix, seq_len, HIDDEN_DIM, HIDDEN_DIM);
}

void pref_hh_gemm(   // HIDDEN -> HIDDEN fp32 GEMM (q/k/v/o/pw2)
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_Linear_Layer_fp32xfp32_ref<TOKEN_PARALLEL, PRE_W_PARALLEL, HIDDEN_DIM, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        in_stream, w_stream, out_stream, seq_len, HIDDEN_DIM, HIDDEN_DIM);
}

void pref_attn_fork3(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& q_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& k_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& v_stream,
    int seq_len
){
    pref_stream_distributor_3<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        in_stream, q_stream, k_stream, v_stream, 3, HIDDEN_DIM, seq_len);
}

void pref_q_u_bias_add(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& q_stream,
    tapa::istream<float>& u_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_relpos_uv_bias_add_template<float, TOKEN_PARALLEL, HEAD_DIM, Q_HEAD_NUM, MAX_PRE_SEQ_LEN>(
        q_stream, u_stream, out_stream, Q_HEAD_NUM, seq_len);
}

void pref_k_width_buffer(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& k_stream,
    tapa::ostream<hls::vector<float, PRE_K_PARALLEL>>& k_wide_stream,
    int seq_len
){
    pref_io_buffer<float, TOKEN_PARALLEL, PRE_K_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        k_stream, k_wide_stream, seq_len, HIDDEN_DIM);
}

void pref_k_cache(
    tapa::istream<hls::vector<float, PRE_K_PARALLEL>>& k_wide_stream,
    tapa::mmap<hls::vector<float, PRE_K_PARALLEL>> k_cache,
    tapa::ostream<hls::vector<float, PRE_K_PARALLEL>>& k_replay_stream,
    int seq_len, int block_id
){
    pref_K_cache_manager_template<float, TOKEN_PARALLEL, PRE_K_PARALLEL, KV_HEAD_NUM, HEAD_DIM, 1, MAX_PRE_SEQ_LEN>(
        k_wide_stream, k_cache, k_replay_stream, block_id, seq_len);
}

void pref_v_transpose(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& v_stream,
    tapa::ostream<hls::vector<float, PRE_V_PARALLEL>>& v_t_stream,
    int seq_len
){
    pref_io_buffer_transpose<float, TOKEN_PARALLEL, PRE_V_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        v_stream, v_t_stream, seq_len, HIDDEN_DIM);
}

void pref_v_cache(
    tapa::istream<hls::vector<float, PRE_V_PARALLEL>>& v_t_stream,
    tapa::mmap<hls::vector<float, PRE_V_PARALLEL>> v_cache,
    tapa::ostream<hls::vector<float, PRE_V_PARALLEL>>& v_replay_stream,
    int seq_len, int block_id
){
    pref_V_cache_manager_template<float, TOKEN_PARALLEL, PRE_V_PARALLEL, KV_HEAD_NUM, HEAD_DIM, 1, MAX_PRE_SEQ_LEN>(
        v_t_stream, v_cache, v_replay_stream, block_id, seq_len);
}

void pref_attn_qxk(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& q_stream,
    tapa::istream<hls::vector<float, PRE_K_PARALLEL>>& k_replay_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& score_stream,
    int seq_len
){
    pref_MHA_fp32_qxk_template<float, TOKEN_PARALLEL, PRE_K_PARALLEL, Q_HEAD_NUM, HEAD_DIM, MAX_PRE_SEQ_LEN>(
        q_stream, k_replay_stream, score_stream, seq_len, sqrt_HEAD_DIM);
}

void pref_attn_mask(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& score_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& masked_stream,
    int seq_len
){
    // Bidirectional encoder attention; valid_len = seq_len (single utterance).
    // Streaming: switch to MASK_CHUNK_BAND with left_ctx/chunk_size (phase-5).
    pref_Attention_Mask_template<float, TOKEN_PARALLEL, MASK_NONE, MAX_PRE_SEQ_LEN, MAX_PRE_SEQ_LEN, Q_HEAD_NUM>(
        score_stream, masked_stream, seq_len, seq_len, seq_len);
}

void pref_attn_softmax(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& masked_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& attn_stream,
    int seq_len
){
    pref_Softmax<float, TOKEN_PARALLEL, MAX_PRE_SEQ_LEN, MAX_PRE_SEQ_LEN, Q_HEAD_NUM, false, true, false>(
        masked_stream, attn_stream, seq_len, seq_len);
}

void pref_attn_axv(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& attn_stream,
    tapa::istream<hls::vector<float, PRE_V_PARALLEL>>& v_replay_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& ctx_stream,
    int seq_len
){
    pref_MHA_fp32_axv_template<float, TOKEN_PARALLEL, PRE_V_PARALLEL, Q_HEAD_NUM, HEAD_DIM, MAX_PRE_SEQ_LEN>(
        attn_stream, v_replay_stream, ctx_stream, seq_len);
}

void pref_residual_add(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& res_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_Residual_Layer<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        in_stream, res_stream, out_stream, seq_len);
}

void pref_ffn_weight_loader(
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_ffn_mmap,
    tapa::ostream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    int seq_len, int block_id, int matrix   // 0=ffn1_up 1=ffn1_down 2=ffn2_up 3=ffn2_down
){
    // Block-major layout: matrices of layer b at units (b*4 + matrix) * FFN_W_SIZE
    // (up and down have equal pack counts, so one stride serves all four).
    if (matrix == 0 || matrix == 2) {
        pref_weight_loader<float, PRE_W_PARALLEL, TOKEN_PARALLEL, HIDDEN_DIM, INTER_DIM, MAX_PRE_SEQ_LEN>(
            w_ffn_mmap, w_stream, block_id * 4 + matrix, seq_len, HIDDEN_DIM, INTER_DIM);
    } else {
        pref_weight_loader<float, PRE_W_PARALLEL, TOKEN_PARALLEL, INTER_DIM, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
            w_ffn_mmap, w_stream, block_id * 4 + matrix, seq_len, INTER_DIM, HIDDEN_DIM);
    }
}

void pref_ffn_up_gemm(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_Linear_Layer_fp32xfp32_ref<TOKEN_PARALLEL, PRE_W_PARALLEL, HIDDEN_DIM, INTER_DIM, MAX_PRE_SEQ_LEN>(
        in_stream, w_stream, out_stream, seq_len, HIDDEN_DIM, INTER_DIM);
}

void pref_ffn_swish(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_Swish<float, TOKEN_PARALLEL, INTER_DIM, MAX_PRE_SEQ_LEN>(in_stream, out_stream, seq_len, INTER_DIM);
}

void pref_ffn_down_gemm(   // 0.5 macaron scale folded into weights
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_Linear_Layer_fp32xfp32_ref<TOKEN_PARALLEL, PRE_W_PARALLEL, INTER_DIM, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        in_stream, w_stream, out_stream, seq_len, INTER_DIM, HIDDEN_DIM);
}

void pref_convpw_weight_loader(
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_convpw_mmap,
    tapa::ostream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    int seq_len, int block_id, int matrix   // 0=pw1 (H->2H) 1=pw2 (H->H)
){
    // Block-major layout in PW2_W_SIZE units: layer b holds pw1 (2 units) then pw2
    // (1 unit) at unit base b*3.
    if (matrix == 0) {
        pref_weight_loader<float, PRE_W_PARALLEL, TOKEN_PARALLEL, HIDDEN_DIM, 2*HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
            w_convpw_mmap, w_stream, 0, seq_len, HIDDEN_DIM, 2*HIDDEN_DIM,
            block_id * 3 * PW2_W_SIZE);
    } else {
        pref_weight_loader<float, PRE_W_PARALLEL, TOKEN_PARALLEL, HIDDEN_DIM, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
            w_convpw_mmap, w_stream, 0, seq_len, HIDDEN_DIM, HIDDEN_DIM,
            (block_id * 3 + 2) * PW2_W_SIZE);
    }
}

void pref_conv_pw1_gemm(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_Linear_Layer_fp32xfp32_ref<TOKEN_PARALLEL, PRE_W_PARALLEL, HIDDEN_DIM, 2*HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        in_stream, w_stream, out_stream, seq_len, HIDDEN_DIM, 2*HIDDEN_DIM);
}

void pref_conv_glu(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_GLU<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(in_stream, out_stream, seq_len, HIDDEN_DIM);
}

void pref_conv_dw_weights(
    tapa::mmap<float> w_dw_mmap,
    tapa::ostream<float>& w_stream,
    int block_id
){
    pref_conv1d_dw_weight_loader_fp32<float, CONV_KERNEL, HIDDEN_DIM, DECODER_LAYER_NUM>(
        w_dw_mmap, w_stream, block_id, HIDDEN_DIM);
}

void pref_conv_dw(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::istream<float>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    // CAUSAL depthwise conv (streaming-deployable). Offline NeMo checkpoints use
    // 'same' padding: swap in pref_DWConv1D_tile_fp32xfp32<..., causal=false> to bit-match.
    pref_DWConv1D_fp32xfp32<float, TOKEN_PARALLEL, CONV_KERNEL, 1, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        in_stream, w_stream, out_stream, seq_len, HIDDEN_DIM);
}

void pref_conv_bn_weights(
    tapa::mmap<hls::vector<float, 2>> w_bn_mmap,
    tapa::ostream<hls::vector<float, 2>>& sb_stream,
    int block_id
){
    pref_scale_bias_loader<float, HIDDEN_DIM, DECODER_LAYER_NUM>(w_bn_mmap, sb_stream, block_id);
}

void pref_conv_bn(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, 2>>& sb_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_Scale_Bias<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        in_stream, sb_stream, out_stream, seq_len, HIDDEN_DIM);
}

void pref_conv_swish(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_Swish<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(in_stream, out_stream, seq_len, HIDDEN_DIM);
}

void pref_block_output_drainer(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> io_mmap,
    int seq_len, int block_id
){
    pref_output_drainer<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        out_stream, io_mmap, block_id + 2, seq_len, HIDDEN_DIM);
}

// ---------------------------------------------------------------------------- conformer block top
// One conformer block: FFN1(half) -> rel-pos MHSA (ac path) -> conv module -> FFN2(half).
// Host invokes with block_id = 0 .. DECODER_LAYER_NUM-1.

void Parakeet_Encoder_Block(
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> io_mmap,
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_qkvo_mmap,
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_ffn_mmap,
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_convpw_mmap,
    tapa::mmap<float> w_dw_mmap,
    tapa::mmap<hls::vector<float, 2>> w_bn_mmap,
    tapa::mmap<float> gamma_mmap,
    tapa::mmap<hls::vector<float, PRE_K_PARALLEL>> k_cache,
    tapa::mmap<hls::vector<float, PRE_V_PARALLEL>> v_cache,
    int seq_len,
    int block_id
){
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> x_in("x_in");
    // FFN1
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> x_ln_ffn1("x_ln_ffn1");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 8*HIDDEN_DIM> x_res0("x_res0");
    tapa::stream<float, 64> gamma_ffn1("gamma_ffn1");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> ln_ffn1_out("ln_ffn1_out");
    tapa::stream<hls::vector<float, PRE_W_PARALLEL>, 64> w_ffn1_up("w_ffn1_up");
    tapa::stream<hls::vector<float, PRE_W_PARALLEL>, 64> w_ffn1_down("w_ffn1_down");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> ffn1_mid("ffn1_mid");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> ffn1_sw("ffn1_sw");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> ffn1_out("ffn1_out");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> res0_out("res0_out");
    // MHSA
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> x_ln_att("x_ln_att");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 8*HIDDEN_DIM> x_res1("x_res1");
    tapa::stream<float, 64> gamma_att("gamma_att");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> ln_att_out("ln_att_out");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> xq("xq"), xk("xk"), xv("xv");
    tapa::stream<hls::vector<float, PRE_W_PARALLEL>, 64> w_q("w_q"), w_k("w_k"), w_v("w_v"), w_o("w_o");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> q_raw("q_raw"), k_raw("k_raw"), v_raw("v_raw");
    tapa::stream<float, 64> u_bias("u_bias");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> q_biased("q_biased");
    tapa::stream<hls::vector<float, PRE_K_PARALLEL>, 64> k_wide("k_wide"), k_replay("k_replay");
    tapa::stream<hls::vector<float, PRE_V_PARALLEL>, 64> v_t("v_t"), v_replay("v_replay");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> scores("scores"), masked("masked"), attn("attn"), ctx("ctx");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> att_out("att_out"), res1_out("res1_out");
    // conv module
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> x_ln_conv("x_ln_conv");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 8*HIDDEN_DIM> x_res2("x_res2");
    tapa::stream<float, 64> gamma_conv("gamma_conv");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> ln_conv_out("ln_conv_out");
    tapa::stream<hls::vector<float, PRE_W_PARALLEL>, 64> w_pw1("w_pw1"), w_pw2("w_pw2");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> pw1_out("pw1_out"), glu_out("glu_out");
    tapa::stream<float, 64> dw_w("dw_w");
    tapa::stream<hls::vector<float, 2>, 64> bn_sb("bn_sb");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> dw_out("dw_out"), bn_out("bn_out"), conv_sw("conv_sw");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> pw2_out("pw2_out"), res2_out("res2_out");
    // FFN2
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> x_ln_ffn2("x_ln_ffn2");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 8*HIDDEN_DIM> x_res3("x_res3");
    tapa::stream<float, 64> gamma_ffn2("gamma_ffn2");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> ln_ffn2_out("ln_ffn2_out");
    tapa::stream<hls::vector<float, PRE_W_PARALLEL>, 64> w_ffn2_up("w_ffn2_up"), w_ffn2_down("w_ffn2_down");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> ffn2_mid("ffn2_mid"), ffn2_sw("ffn2_sw"), ffn2_out("ffn2_out");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> block_out("block_out");

    tapa::task()
        // FFN1 (macaron half-step; 0.5 folded into ffn1_down weights)
        .invoke(pref_block_input_loader, io_mmap, x_in, seq_len, block_id)
        .invoke(pref_res_fork, x_in, x_ln_ffn1, x_res0, seq_len)
        .invoke(pref_norm_gamma_loader, gamma_mmap, gamma_ffn1, block_id, 0)
        .invoke(pref_conformer_layer_norm, x_ln_ffn1, gamma_ffn1, ln_ffn1_out, seq_len)
        .invoke(pref_ffn_weight_loader, w_ffn_mmap, w_ffn1_up, seq_len, block_id, 0)
        .invoke(pref_ffn_up_gemm, ln_ffn1_out, w_ffn1_up, ffn1_mid, seq_len)
        .invoke(pref_ffn_swish, ffn1_mid, ffn1_sw, seq_len)
        .invoke(pref_ffn_weight_loader, w_ffn_mmap, w_ffn1_down, seq_len, block_id, 1)
        .invoke(pref_ffn_down_gemm, ffn1_sw, w_ffn1_down, ffn1_out, seq_len)
        .invoke(pref_residual_add, ffn1_out, x_res0, res0_out, seq_len)
        // MHSA (rel-pos ac path; bd path is a phase-2 stub - see header note)
        .invoke(pref_res_fork, res0_out, x_ln_att, x_res1, seq_len)
        .invoke(pref_norm_gamma_loader, gamma_mmap, gamma_att, block_id, 1)
        .invoke(pref_conformer_layer_norm, x_ln_att, gamma_att, ln_att_out, seq_len)
        .invoke(pref_attn_fork3, ln_att_out, xq, xk, xv, seq_len)
        .invoke(pref_qkvo_weight_loader, w_qkvo_mmap, w_q, seq_len, block_id, 0)
        .invoke(pref_hh_gemm, xq, w_q, q_raw, seq_len)
        .invoke(pref_u_bias_loader, gamma_mmap, u_bias, block_id)
        .invoke(pref_q_u_bias_add, q_raw, u_bias, q_biased, seq_len)
        .invoke(pref_qkvo_weight_loader, w_qkvo_mmap, w_k, seq_len, block_id, 1)
        .invoke(pref_hh_gemm, xk, w_k, k_raw, seq_len)
        .invoke(pref_k_width_buffer, k_raw, k_wide, seq_len)
        .invoke(pref_k_cache, k_wide, k_cache, k_replay, seq_len, block_id)
        .invoke(pref_qkvo_weight_loader, w_qkvo_mmap, w_v, seq_len, block_id, 2)
        .invoke(pref_hh_gemm, xv, w_v, v_raw, seq_len)
        .invoke(pref_v_transpose, v_raw, v_t, seq_len)
        .invoke(pref_v_cache, v_t, v_cache, v_replay, seq_len, block_id)
        .invoke(pref_attn_qxk, q_biased, k_replay, scores, seq_len)
        .invoke(pref_attn_mask, scores, masked, seq_len)
        .invoke(pref_attn_softmax, masked, attn, seq_len)
        .invoke(pref_attn_axv, attn, v_replay, ctx, seq_len)
        .invoke(pref_qkvo_weight_loader, w_qkvo_mmap, w_o, seq_len, block_id, 3)
        .invoke(pref_hh_gemm, ctx, w_o, att_out, seq_len)
        .invoke(pref_residual_add, att_out, x_res1, res1_out, seq_len)
        // conv module: pw1 -> GLU -> DWConv -> BN(folded) -> Swish -> pw2
        .invoke(pref_res_fork, res1_out, x_ln_conv, x_res2, seq_len)
        .invoke(pref_norm_gamma_loader, gamma_mmap, gamma_conv, block_id, 2)
        .invoke(pref_conformer_layer_norm, x_ln_conv, gamma_conv, ln_conv_out, seq_len)
        .invoke(pref_convpw_weight_loader, w_convpw_mmap, w_pw1, seq_len, block_id, 0)
        .invoke(pref_conv_pw1_gemm, ln_conv_out, w_pw1, pw1_out, seq_len)
        .invoke(pref_conv_glu, pw1_out, glu_out, seq_len)
        .invoke(pref_conv_dw_weights, w_dw_mmap, dw_w, block_id)
        .invoke(pref_conv_dw, glu_out, dw_w, dw_out, seq_len)
        .invoke(pref_conv_bn_weights, w_bn_mmap, bn_sb, block_id)
        .invoke(pref_conv_bn, dw_out, bn_sb, bn_out, seq_len)
        .invoke(pref_conv_swish, bn_out, conv_sw, seq_len)
        .invoke(pref_convpw_weight_loader, w_convpw_mmap, w_pw2, seq_len, block_id, 1)
        .invoke(pref_hh_gemm, conv_sw, w_pw2, pw2_out, seq_len)
        .invoke(pref_residual_add, pw2_out, x_res2, res2_out, seq_len)
        // FFN2 (macaron half-step)
        .invoke(pref_res_fork, res2_out, x_ln_ffn2, x_res3, seq_len)
        .invoke(pref_norm_gamma_loader, gamma_mmap, gamma_ffn2, block_id, 3)
        .invoke(pref_conformer_layer_norm, x_ln_ffn2, gamma_ffn2, ln_ffn2_out, seq_len)
        .invoke(pref_ffn_weight_loader, w_ffn_mmap, w_ffn2_up, seq_len, block_id, 2)
        .invoke(pref_ffn_up_gemm, ln_ffn2_out, w_ffn2_up, ffn2_mid, seq_len)
        .invoke(pref_ffn_swish, ffn2_mid, ffn2_sw, seq_len)
        .invoke(pref_ffn_weight_loader, w_ffn_mmap, w_ffn2_down, seq_len, block_id, 3)
        .invoke(pref_ffn_down_gemm, ffn2_sw, w_ffn2_down, ffn2_out, seq_len)
        .invoke(pref_residual_add, ffn2_out, x_res3, block_out, seq_len)
        .invoke(pref_block_output_drainer, block_out, io_mmap, seq_len, block_id)
    ;
}

// ---------------------------------------------------------------------------- CTC head wrappers

void pref_ctc_input_loader(
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> io_mmap,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& x_stream,
    int seq_len
){
    pref_input_loader<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        io_mmap, x_stream, DECODER_LAYER_NUM + 1, seq_len, HIDDEN_DIM);
}

void pref_ctc_weight_loader(
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_ctc_mmap,
    tapa::ostream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    int seq_len
){
    pref_weight_loader<float, PRE_W_PARALLEL, TOKEN_PARALLEL, HIDDEN_DIM, VOCAB_SIZE, MAX_PRE_SEQ_LEN>(
        w_ctc_mmap, w_stream, 0, seq_len, HIDDEN_DIM, VOCAB_SIZE);
}

#define VOCAB_PAD (((VOCAB_SIZE + PRE_W_PARALLEL - 1)/PRE_W_PARALLEL) * PRE_W_PARALLEL)

void pref_ctc_gemm(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& x_stream,
    tapa::istream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& logits_pad_stream,
    int seq_len
){
    pref_Linear_Layer_fp32xfp32_ref<TOKEN_PARALLEL, PRE_W_PARALLEL, HIDDEN_DIM, VOCAB_PAD, MAX_PRE_SEQ_LEN>(
        x_stream, w_stream, logits_pad_stream, seq_len, HIDDEN_DIM, VOCAB_SIZE);
}

void pref_ctc_discard(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& logits_pad_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& logits_stream,
    int seq_len
){
    // VOCAB_SIZE=1025 is not a multiple of PRE_W_PARALLEL: drop the pad lanes.
    pref_io_discard<float, TOKEN_PARALLEL, VOCAB_PAD, VOCAB_SIZE, MAX_PRE_SEQ_LEN>(
        logits_pad_stream, logits_stream, seq_len, VOCAB_PAD, VOCAB_SIZE);
}

void pref_ctc_argmax(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& logits_stream,
    tapa::ostream<int>& argmax_stream,
    int seq_len
){
    pref_Argmax_Layer<float, TOKEN_PARALLEL, VOCAB_SIZE, MAX_PRE_SEQ_LEN>(
        logits_stream, argmax_stream, seq_len, VOCAB_SIZE);
}

void ctc_collapse(
    tapa::istream<int>& argmax_stream,
    tapa::ostream<int>& token_stream,
    tapa::ostream<int>& count_stream,
    int seq_len
){
    ctc_greedy_collapse_template<MAX_PRE_SEQ_LEN>(
        argmax_stream, token_stream, count_stream, seq_len, CTC_BLANK_ID, MAX_CTC_TOKENS);
}

// token_mmap layout: [0] = token count, [1..count] = collapsed token ids.
void ctc_token_drainer(
    tapa::istream<int>& token_stream,
    tapa::istream<int>& count_stream,
    tapa::mmap<int> token_mmap
){
    int count = count_stream.read();
    token_mmap[0] = count;
    token_write_loop: for (int t = 0; t < count; t++) {
    #pragma HLS loop_tripcount min=0 max=MAX_CTC_TOKENS
    #pragma HLS pipeline II=1
        token_mmap[1 + t] = token_stream.read();
    }
}

// ---------------------------------------------------------------------------- CTC head top

void Parakeet_CTC_Head(
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> io_mmap,
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_ctc_mmap,
    tapa::mmap<int> token_mmap,
    int seq_len
){
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> x_stream("ctc_x");
    tapa::stream<hls::vector<float, PRE_W_PARALLEL>, 64> w_stream("ctc_w");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> logits_pad("ctc_logits_pad");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> logits("ctc_logits");
    tapa::stream<int, 64> argmax_ids("ctc_argmax");
    tapa::stream<int, MAX_CTC_TOKENS> tokens("ctc_tokens");
    tapa::stream<int, 4> count("ctc_count");

    tapa::task()
        .invoke(pref_ctc_input_loader, io_mmap, x_stream, seq_len)
        .invoke(pref_ctc_weight_loader, w_ctc_mmap, w_stream, seq_len)
        .invoke(pref_ctc_gemm, x_stream, w_stream, logits_pad, seq_len)
        .invoke(pref_ctc_discard, logits_pad, logits, seq_len)
        .invoke(pref_ctc_argmax, logits, argmax_ids, seq_len)
        .invoke(ctc_collapse, argmax_ids, tokens, count, seq_len)
        .invoke(ctc_token_drainer, tokens, count, token_mmap)
    ;
}

#endif
