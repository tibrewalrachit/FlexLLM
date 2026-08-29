#ifndef _MAGPIE_TEXT_ENCODER_PREFILLING_H_
#define _MAGPIE_TEXT_ENCODER_PREFILLING_H_

#include "config_u280.h"
#include "PE.h"
#include "data_io.h"
#include "Linear_Layer.h"
#include "Linear_fp32_ref.h"
#include "MHA.h"
#include "MHA_fp32.h"
#include "Attention_Mask.h"
#include "Softmax.h"
#include "Residual_Layer.h"
#include "Activations.h"
#include "LayerNorm.h"
#include "Embedding.h"
#include "Cross_Attention.h"

// ============================================================================
// Magpie-TTS text encoder + cross-KV build - phase-3 fp32 skeleton.
//
// Host sequence (acyclic kernels, like Parakeet_ASR):
//   1. Magpie_Text_Embed          token ids -> embeddings + abs PE -> region 0
//   2. Magpie_Text_Encoder_Block  x ENCODER_LAYER_NUM (block_id = 0..5):
//        LN -> bidirectional MHSA (MASK_PADDING) -> res -> LN -> FFN(GELU) -> res
//        region b -> region b+1
//   3. Magpie_Cross_KV_Builder    per DECODER layer: K/V projections of the encoder
//        output -> pref_cross_K/V_writer -> k_mem / v_mem (the AR decoder replays
//        these read-only every step - the library's third execution pattern)
//
// Weight layouts mirror Parakeet_ASR (block-major units through the loader's
// block_id stride); norm slots: 2 per encoder layer {0: ln_att, 1: ln_ffn}.
// ============================================================================

#define ENC_NORM_SLOTS 2
#define ENC_TOTAL_NORM_SLOTS (ENC_NORM_SLOTS * ENCODER_LAYER_NUM)
#define TXT_REGION_SIZE (MAX_PRE_SEQ_LEN/TOKEN_PARALLEL * HIDDEN_DIM)
#define ENC_QKVO_W_SIZE ((HIDDEN_DIM/PRE_W_PARALLEL) * HIDDEN_DIM)
#define ENC_FFN_W_SIZE ((INTER_DIM/PRE_W_PARALLEL) * HIDDEN_DIM)

// ---------------------------------------------------------------------------- embed frontend

void magpie_token_loader(
    tapa::mmap<int> token_mmap,
    tapa::ostream<int>& token_stream,
    int seq_len
){
    token_loop: for (int n = 0; n < seq_len; n++) {
    #pragma HLS loop_tripcount min=1 max=MAX_PRE_SEQ_LEN
    #pragma HLS pipeline II=1
        token_stream.write(token_mmap[n]);
    }
}

void magpie_text_embed(
    tapa::istream<int>& token_stream,
    tapa::mmap<hls::vector<float, EMBED_PARALLEL>> vocab_lib,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& embed_stream,
    int seq_len
){
    pref_Embedding_Layer<float, TOKEN_PARALLEL, EMBED_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        token_stream, vocab_lib, embed_stream, seq_len, HIDDEN_DIM);
}

void magpie_pos_add(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& embed_stream,
    tapa::mmap<float> pos_table,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_Pos_Encoding_Add<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        embed_stream, pos_table, out_stream, seq_len, HIDDEN_DIM);
}

void magpie_embed_drainer(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& embed_stream,
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> io_mmap,
    int seq_len
){
    pref_output_drainer<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        embed_stream, io_mmap, 0, seq_len, HIDDEN_DIM);
}

void Magpie_Text_Embed(
    tapa::mmap<int> token_mmap,
    tapa::mmap<hls::vector<float, EMBED_PARALLEL>> vocab_lib,
    tapa::mmap<float> pos_table,
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> io_mmap,
    int seq_len
){
    tapa::stream<int, 64> token_stream("tokens");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> embed_stream("embed");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> pos_stream("pos");

    tapa::task()
        .invoke(magpie_token_loader, token_mmap, token_stream, seq_len)
        .invoke(magpie_text_embed, token_stream, vocab_lib, embed_stream, seq_len)
        .invoke(magpie_pos_add, embed_stream, pos_table, pos_stream, seq_len)
        .invoke(magpie_embed_drainer, pos_stream, io_mmap, seq_len)
    ;
}

// ---------------------------------------------------------------------------- encoder block wrappers

void enc_input_loader(
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> io_mmap,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& x_stream,
    int seq_len, int block_id
){
    pref_input_loader<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        io_mmap, x_stream, block_id, seq_len, HIDDEN_DIM);
}

void enc_res_fork(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& main_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& res_stream,
    int seq_len
){
    pref_stream_distributor<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        in_stream, main_stream, res_stream, 2, HIDDEN_DIM, seq_len);
}

void enc_norm_gamma_loader(
    tapa::mmap<float> gamma_mmap,
    tapa::ostream<float>& gamma_stream,
    int block_id, int slot
){
    pref_Layer_Norm_gamma_beta_loader<float, HIDDEN_DIM, true, ENC_TOTAL_NORM_SLOTS>(
        gamma_mmap, gamma_stream, block_id * ENC_NORM_SLOTS + slot);
}

void enc_layer_norm(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::istream<float>& gamma_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_Layer_Norm<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN, true, false, true>(
        in_stream, gamma_stream, out_stream, seq_len, HIDDEN_DIM);
}

void enc_qkvo_weight_loader(
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_qkvo_mmap,
    tapa::ostream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    int seq_len, int block_id, int matrix
){
    pref_weight_loader<float, PRE_W_PARALLEL, TOKEN_PARALLEL, HIDDEN_DIM, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        w_qkvo_mmap, w_stream, block_id * 4 + matrix, seq_len, HIDDEN_DIM, HIDDEN_DIM);
}

void enc_hh_gemm(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_Linear_Layer_fp32xfp32_ref<TOKEN_PARALLEL, PRE_W_PARALLEL, HIDDEN_DIM, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        in_stream, w_stream, out_stream, seq_len, HIDDEN_DIM, HIDDEN_DIM);
}

void enc_attn_fork3(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& q_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& k_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& v_stream,
    int seq_len
){
    pref_stream_distributor_3<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        in_stream, q_stream, k_stream, v_stream, 3, HIDDEN_DIM, seq_len);
}

void enc_k_width_buffer(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& k_stream,
    tapa::ostream<hls::vector<float, PRE_K_PARALLEL>>& k_wide_stream,
    int seq_len
){
    pref_io_buffer<float, TOKEN_PARALLEL, PRE_K_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        k_stream, k_wide_stream, seq_len, HIDDEN_DIM);
}

void enc_k_cache(
    tapa::istream<hls::vector<float, PRE_K_PARALLEL>>& k_wide_stream,
    tapa::mmap<hls::vector<float, PRE_K_PARALLEL>> k_cache,
    tapa::ostream<hls::vector<float, PRE_K_PARALLEL>>& k_replay_stream,
    int seq_len, int block_id
){
    pref_K_cache_manager_template<float, TOKEN_PARALLEL, PRE_K_PARALLEL, KV_HEAD_NUM, HEAD_DIM, 1, MAX_PRE_SEQ_LEN>(
        k_wide_stream, k_cache, k_replay_stream, block_id, seq_len);
}

void enc_v_transpose(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& v_stream,
    tapa::ostream<hls::vector<float, PRE_V_PARALLEL>>& v_t_stream,
    int seq_len
){
    pref_io_buffer_transpose<float, TOKEN_PARALLEL, PRE_V_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        v_stream, v_t_stream, seq_len, HIDDEN_DIM);
}

void enc_v_cache(
    tapa::istream<hls::vector<float, PRE_V_PARALLEL>>& v_t_stream,
    tapa::mmap<hls::vector<float, PRE_V_PARALLEL>> v_cache,
    tapa::ostream<hls::vector<float, PRE_V_PARALLEL>>& v_replay_stream,
    int seq_len, int block_id
){
    pref_V_cache_manager_template<float, TOKEN_PARALLEL, PRE_V_PARALLEL, KV_HEAD_NUM, HEAD_DIM, 1, MAX_PRE_SEQ_LEN>(
        v_t_stream, v_cache, v_replay_stream, block_id, seq_len);
}

void enc_attn_qxk(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& q_stream,
    tapa::istream<hls::vector<float, PRE_K_PARALLEL>>& k_replay_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& score_stream,
    int seq_len
){
    pref_MHA_fp32_qxk_template<float, TOKEN_PARALLEL, PRE_K_PARALLEL, Q_HEAD_NUM, HEAD_DIM, MAX_PRE_SEQ_LEN>(
        q_stream, k_replay_stream, score_stream, seq_len, sqrt_HEAD_DIM);
}

void enc_attn_mask(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& score_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& masked_stream,
    int seq_len, int valid_len
){
    // Bidirectional + key padding over the batch's real text length.
    pref_Attention_Mask_template<float, TOKEN_PARALLEL, MASK_PADDING, MAX_PRE_SEQ_LEN, MAX_PRE_SEQ_LEN, Q_HEAD_NUM>(
        score_stream, masked_stream, seq_len, seq_len, valid_len);
}

void enc_attn_softmax(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& masked_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& attn_stream,
    int seq_len
){
    pref_Softmax<float, TOKEN_PARALLEL, MAX_PRE_SEQ_LEN, MAX_PRE_SEQ_LEN, Q_HEAD_NUM, false, true, false>(
        masked_stream, attn_stream, seq_len, seq_len);
}

void enc_attn_axv(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& attn_stream,
    tapa::istream<hls::vector<float, PRE_V_PARALLEL>>& v_replay_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& ctx_stream,
    int seq_len
){
    pref_MHA_fp32_axv_template<float, TOKEN_PARALLEL, PRE_V_PARALLEL, Q_HEAD_NUM, HEAD_DIM, MAX_PRE_SEQ_LEN>(
        attn_stream, v_replay_stream, ctx_stream, seq_len);
}

void enc_residual_add(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& res_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_Residual_Layer<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        in_stream, res_stream, out_stream, seq_len);
}

void enc_ffn_weight_loader(
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_ffn_mmap,
    tapa::ostream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    int seq_len, int block_id, int matrix   // 0=up 1=down
){
    if (matrix == 0) {
        pref_weight_loader<float, PRE_W_PARALLEL, TOKEN_PARALLEL, HIDDEN_DIM, INTER_DIM, MAX_PRE_SEQ_LEN>(
            w_ffn_mmap, w_stream, block_id * 2, seq_len, HIDDEN_DIM, INTER_DIM);
    } else {
        pref_weight_loader<float, PRE_W_PARALLEL, TOKEN_PARALLEL, INTER_DIM, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
            w_ffn_mmap, w_stream, block_id * 2 + 1, seq_len, INTER_DIM, HIDDEN_DIM);
    }
}

void enc_ffn_up_gemm(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_Linear_Layer_fp32xfp32_ref<TOKEN_PARALLEL, PRE_W_PARALLEL, HIDDEN_DIM, INTER_DIM, MAX_PRE_SEQ_LEN>(
        in_stream, w_stream, out_stream, seq_len, HIDDEN_DIM, INTER_DIM);
}

void enc_ffn_gelu(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_GELU<float, TOKEN_PARALLEL, INTER_DIM, MAX_PRE_SEQ_LEN>(in_stream, out_stream, seq_len, INTER_DIM);
}

void enc_ffn_down_gemm(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int seq_len
){
    pref_Linear_Layer_fp32xfp32_ref<TOKEN_PARALLEL, PRE_W_PARALLEL, INTER_DIM, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        in_stream, w_stream, out_stream, seq_len, INTER_DIM, HIDDEN_DIM);
}

void enc_output_drainer(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> io_mmap,
    int seq_len, int block_id
){
    pref_output_drainer<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
        out_stream, io_mmap, block_id + 1, seq_len, HIDDEN_DIM);
}

// ---------------------------------------------------------------------------- encoder block top

void Magpie_Text_Encoder_Block(
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> io_mmap,
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_qkvo_mmap,
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_ffn_mmap,
    tapa::mmap<float> gamma_mmap,
    tapa::mmap<hls::vector<float, PRE_K_PARALLEL>> k_cache,
    tapa::mmap<hls::vector<float, PRE_V_PARALLEL>> v_cache,
    int seq_len,
    int valid_len,
    int block_id
){
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> x_in("x_in");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> x_ln_att("x_ln_att");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 8*HIDDEN_DIM> x_res0("x_res0");
    tapa::stream<float, 64> gamma_att("gamma_att");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> ln_att_out("ln_att_out");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> xq("xq"), xk("xk"), xv("xv");
    tapa::stream<hls::vector<float, PRE_W_PARALLEL>, 64> w_q("w_q"), w_k("w_k"), w_v("w_v"), w_o("w_o");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> q_raw("q_raw"), k_raw("k_raw"), v_raw("v_raw");
    tapa::stream<hls::vector<float, PRE_K_PARALLEL>, 64> k_wide("k_wide"), k_replay("k_replay");
    tapa::stream<hls::vector<float, PRE_V_PARALLEL>, 64> v_t("v_t"), v_replay("v_replay");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> scores("scores"), masked("masked"), attn("attn"), ctx("ctx");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> att_out("att_out"), res0_out("res0_out");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> x_ln_ffn("x_ln_ffn");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 8*HIDDEN_DIM> x_res1("x_res1");
    tapa::stream<float, 64> gamma_ffn("gamma_ffn");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> ln_ffn_out("ln_ffn_out");
    tapa::stream<hls::vector<float, PRE_W_PARALLEL>, 64> w_up("w_up"), w_down("w_down");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> ffn_mid("ffn_mid"), ffn_act("ffn_act"), ffn_out("ffn_out");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> block_out("block_out");

    tapa::task()
        .invoke(enc_input_loader, io_mmap, x_in, seq_len, block_id)
        .invoke(enc_res_fork, x_in, x_ln_att, x_res0, seq_len)
        .invoke(enc_norm_gamma_loader, gamma_mmap, gamma_att, block_id, 0)
        .invoke(enc_layer_norm, x_ln_att, gamma_att, ln_att_out, seq_len)
        .invoke(enc_attn_fork3, ln_att_out, xq, xk, xv, seq_len)
        .invoke(enc_qkvo_weight_loader, w_qkvo_mmap, w_q, seq_len, block_id, 0)
        .invoke(enc_hh_gemm, xq, w_q, q_raw, seq_len)
        .invoke(enc_qkvo_weight_loader, w_qkvo_mmap, w_k, seq_len, block_id, 1)
        .invoke(enc_hh_gemm, xk, w_k, k_raw, seq_len)
        .invoke(enc_k_width_buffer, k_raw, k_wide, seq_len)
        .invoke(enc_k_cache, k_wide, k_cache, k_replay, seq_len, block_id)
        .invoke(enc_qkvo_weight_loader, w_qkvo_mmap, w_v, seq_len, block_id, 2)
        .invoke(enc_hh_gemm, xv, w_v, v_raw, seq_len)
        .invoke(enc_v_transpose, v_raw, v_t, seq_len)
        .invoke(enc_v_cache, v_t, v_cache, v_replay, seq_len, block_id)
        .invoke(enc_attn_qxk, q_raw, k_replay, scores, seq_len)
        .invoke(enc_attn_mask, scores, masked, seq_len, valid_len)
        .invoke(enc_attn_softmax, masked, attn, seq_len)
        .invoke(enc_attn_axv, attn, v_replay, ctx, seq_len)
        .invoke(enc_qkvo_weight_loader, w_qkvo_mmap, w_o, seq_len, block_id, 3)
        .invoke(enc_hh_gemm, ctx, w_o, att_out, seq_len)
        .invoke(enc_residual_add, att_out, x_res0, res0_out, seq_len)
        .invoke(enc_res_fork, res0_out, x_ln_ffn, x_res1, seq_len)
        .invoke(enc_norm_gamma_loader, gamma_mmap, gamma_ffn, block_id, 1)
        .invoke(enc_layer_norm, x_ln_ffn, gamma_ffn, ln_ffn_out, seq_len)
        .invoke(enc_ffn_weight_loader, w_ffn_mmap, w_up, seq_len, block_id, 0)
        .invoke(enc_ffn_up_gemm, ln_ffn_out, w_up, ffn_mid, seq_len)
        .invoke(enc_ffn_gelu, ffn_mid, ffn_act, seq_len)
        .invoke(enc_ffn_weight_loader, w_ffn_mmap, w_down, seq_len, block_id, 1)
        .invoke(enc_ffn_down_gemm, ffn_act, w_down, ffn_out, seq_len)
        .invoke(enc_residual_add, ffn_out, x_res1, block_out, seq_len)
        .invoke(enc_output_drainer, block_out, io_mmap, seq_len, block_id)
    ;
}

// ---------------------------------------------------------------------------- cross-KV builder
// For each AR-decoder layer, project the final encoder output into that layer's
// cross-attention K/V and park them in HBM. Wrappers loop DECODER_LAYER_NUM
// internally (acyclic: the encoder output region is re-read per layer).

void xkv_input_loader(
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> io_mmap,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& x_stream,
    int mem_len
){
    decoder_block_loop: for (int block_id = 0; block_id < DECODER_LAYER_NUM; block_id++){
        pref_input_loader<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
            io_mmap, x_stream, ENCODER_LAYER_NUM, mem_len, HIDDEN_DIM);
    }
}

void xkv_fork(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& k_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& v_stream,
    int mem_len
){
    decoder_block_loop: for (int block_id = 0; block_id < DECODER_LAYER_NUM; block_id++){
        pref_stream_distributor<float, TOKEN_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
            in_stream, k_stream, v_stream, 2, HIDDEN_DIM, mem_len);
    }
}

void xkv_weight_loader(   // w_xk_mmap and w_xv_mmap each hold DECODER_LAYER_NUM matrices, layer-major
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_xkv_mmap,
    tapa::ostream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    int mem_len
){
    decoder_block_loop: for (int block_id = 0; block_id < DECODER_LAYER_NUM; block_id++){
        pref_weight_loader<float, PRE_W_PARALLEL, TOKEN_PARALLEL, HIDDEN_DIM, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
            w_xkv_mmap, w_stream, block_id, mem_len, HIDDEN_DIM, HIDDEN_DIM);
    }
}

void xkv_gemm(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, PRE_W_PARALLEL>>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int mem_len
){
    decoder_block_loop: for (int block_id = 0; block_id < DECODER_LAYER_NUM; block_id++){
        pref_Linear_Layer_fp32xfp32_ref<TOKEN_PARALLEL, PRE_W_PARALLEL, HIDDEN_DIM, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
            in_stream, w_stream, out_stream, mem_len, HIDDEN_DIM, HIDDEN_DIM);
    }
}

void xkv_k_width_buffer(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& k_stream,
    tapa::ostream<hls::vector<float, CROSS_K_PARALLEL>>& k_wide_stream,
    int mem_len
){
    decoder_block_loop: for (int block_id = 0; block_id < DECODER_LAYER_NUM; block_id++){
        pref_io_buffer<float, TOKEN_PARALLEL, CROSS_K_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
            k_stream, k_wide_stream, mem_len, HIDDEN_DIM);
    }
}

void xkv_k_writer(
    tapa::istream<hls::vector<float, CROSS_K_PARALLEL>>& k_wide_stream,
    tapa::mmap<hls::vector<float, CROSS_K_PARALLEL>> k_mem,
    int mem_len
){
    decoder_block_loop: for (int block_id = 0; block_id < DECODER_LAYER_NUM; block_id++){
        pref_cross_K_writer_template<float, CROSS_K_PARALLEL, KV_HEAD_NUM, HEAD_DIM, MAX_PRE_SEQ_LEN>(
            k_wide_stream, k_mem, block_id, mem_len);
    }
}

void xkv_v_width_buffer(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& v_stream,
    tapa::ostream<hls::vector<float, CROSS_V_PARALLEL>>& v_t_stream,
    int mem_len
){
    decoder_block_loop: for (int block_id = 0; block_id < DECODER_LAYER_NUM; block_id++){
        pref_io_buffer_transpose<float, TOKEN_PARALLEL, CROSS_V_PARALLEL, HIDDEN_DIM, MAX_PRE_SEQ_LEN>(
            v_stream, v_t_stream, mem_len, HIDDEN_DIM);
    }
}

void xkv_v_writer(
    tapa::istream<hls::vector<float, CROSS_V_PARALLEL>>& v_t_stream,
    tapa::mmap<hls::vector<float, CROSS_V_PARALLEL>> v_mem,
    int mem_len
){
    decoder_block_loop: for (int block_id = 0; block_id < DECODER_LAYER_NUM; block_id++){
        pref_cross_V_writer_template<float, CROSS_V_PARALLEL, KV_HEAD_NUM, HEAD_DIM, MAX_PRE_SEQ_LEN>(
            v_t_stream, v_mem, block_id, mem_len);
    }
}

void Magpie_Cross_KV_Builder(
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> io_mmap,
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_xk_mmap,
    tapa::mmap<hls::vector<float, PRE_W_PARALLEL>> w_xv_mmap,
    tapa::mmap<hls::vector<float, CROSS_K_PARALLEL>> k_mem,
    tapa::mmap<hls::vector<float, CROSS_V_PARALLEL>> v_mem,
    int mem_len
){
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> x_stream("xkv_x");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 8*HIDDEN_DIM> xk_in("xkv_xk"), xv_in("xkv_xv");
    tapa::stream<hls::vector<float, PRE_W_PARALLEL>, 64> w_k("xkv_wk"), w_v("xkv_wv");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> k_raw("xkv_k_raw"), v_raw("xkv_v_raw");
    tapa::stream<hls::vector<float, CROSS_K_PARALLEL>, 64> k_wide("xkv_k_wide");
    tapa::stream<hls::vector<float, CROSS_V_PARALLEL>, 64> v_t("xkv_v_t");

    tapa::task()
        .invoke(xkv_input_loader, io_mmap, x_stream, mem_len)
        .invoke(xkv_fork, x_stream, xk_in, xv_in, mem_len)
        .invoke(xkv_weight_loader, w_xk_mmap, w_k, mem_len)
        .invoke(xkv_gemm, xk_in, w_k, k_raw, mem_len)
        .invoke(xkv_k_width_buffer, k_raw, k_wide, mem_len)
        .invoke(xkv_k_writer, k_wide, k_mem, mem_len)
        .invoke(xkv_weight_loader, w_xv_mmap, w_v, mem_len)
        .invoke(xkv_gemm, xv_in, w_v, v_raw, mem_len)
        .invoke(xkv_v_width_buffer, v_raw, v_t, mem_len)
        .invoke(xkv_v_writer, v_t, v_mem, mem_len)
    ;
}

#endif
