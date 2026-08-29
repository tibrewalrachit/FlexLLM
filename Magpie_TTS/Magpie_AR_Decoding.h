#ifndef _MAGPIE_AR_DECODING_H_
#define _MAGPIE_AR_DECODING_H_

#include "config_u280.h"
#include "data_io.h"
#include "Linear_fp32_ref.h"
#include "MHA_fp32.h"
#include "Attention_Mask.h"
#include "Cross_Attention.h"
#include "Softmax.h"
#include "Residual_Layer.h"
#include "Activations.h"
#include "LayerNorm.h"
#include "Embedding.h"
#include "Decode_Control.h"

// ============================================================================
// Magpie-TTS autoregressive decoder - phase-3 fp32 skeleton.
//
// Host loop per generated audio frame `step`:
//   1. Magpie_AR_Embed          prev frame's N_CODEBOOKS ids -> summed codec embedding
//                               + abs PE -> step activation region 0
//   2. Magpie_AR_Decoder_Layer  x DECODER_LAYER_NUM (block_id = 0..11):
//        LN -> causal self-attn (KV cache) -> res
//        LN -> cross-attn over the text-encoder memory (read-only replay) -> res
//        LN -> FFN(GELU) -> res            region b -> region b+1
//   3. Magpie_AR_Sampling       region L -> per-codebook logits -> multi-codebook
//                               sampling (stub) -> next frame's ids
//
// Skeleton simplification, documented: the decode-side SELF-attention cache reuses the
// cross-attention load-only managers with K_parallel = 1 plus a small appender task
// (append this step's K/V, then replay 0..step). The production path is
// dec_K/V_cache_manager_template (MHA.h) with head-parallel lanes and the KV-cache-in-
// weight-channel trick of SpinQuant_Decoding. Frame stacking and the Local Transformer
// (AR / MaskGit modes) are phase-3/5 items - dec_MultiCodebook_Sampling_Layer and
// maskgit_controller_template (Decode_Control.h) hold their contracts.
//
// Norm slots: 3 per decoder layer {0: ln_self, 1: ln_cross, 2: ln_ffn}, gammas then
// betas (dec_Layer_Norm_gamma_beta_loader layout, vec<T_BLOCK_PARALLEL> packs).
// ============================================================================

#define DEC_NORM_SLOTS 3
#define DEC_TOTAL_NORM_SLOTS (DEC_NORM_SLOTS * DECODER_LAYER_NUM)

// ---------------------------------------------------------------------------- embed step

void ar_prev_ids_loader(
    tapa::mmap<int> ids_mmap,
    tapa::ostream<int>& ids_stream
){
    ids_loop: for (int c = 0; c < N_CODEBOOKS; c++) {
    #pragma HLS pipeline II=1
        ids_stream.write(ids_mmap[c]);
    }
}

void ar_codebook_embed(
    tapa::istream<int>& ids_stream,
    tapa::mmap<hls::vector<float, T_BLOCK_PARALLEL>> codebook_lib,
    tapa::ostream<hls::vector<float, T_BLOCK_PARALLEL>>& emb_stream
){
    dec_MultiCodebook_Embedding_Layer<float, T_BLOCK_PARALLEL, HIDDEN_DIM, N_CODEBOOKS>(
        ids_stream, codebook_lib, emb_stream, HIDDEN_DIM, CODEBOOK_SIZE);
}

void ar_pos_add(
    tapa::istream<hls::vector<float, T_BLOCK_PARALLEL>>& emb_stream,
    tapa::mmap<hls::vector<float, T_BLOCK_PARALLEL>> pos_table,
    tapa::ostream<hls::vector<float, T_BLOCK_PARALLEL>>& out_stream,
    int step_id
){
    dec_Pos_Encoding_Add<float, T_BLOCK_PARALLEL, HIDDEN_DIM>(
        emb_stream, pos_table, out_stream, HIDDEN_DIM, step_id);
}

void ar_embed_drainer(
    tapa::istream<hls::vector<float, T_BLOCK_PARALLEL>>& emb_stream,
    tapa::mmap<hls::vector<float, T_BLOCK_PARALLEL>> io_step_mmap,
    int step_id
){
    dec_output_drainer<float, T_BLOCK_PARALLEL, HIDDEN_DIM, MAX_DEC_SEQ_LEN>(
        emb_stream, io_step_mmap, 0, step_id, HIDDEN_DIM);
}

void Magpie_AR_Embed(
    tapa::mmap<int> ids_mmap,
    tapa::mmap<hls::vector<float, T_BLOCK_PARALLEL>> codebook_lib,
    tapa::mmap<hls::vector<float, T_BLOCK_PARALLEL>> pos_table,
    tapa::mmap<hls::vector<float, T_BLOCK_PARALLEL>> io_step_mmap,
    int step_id
){
    tapa::stream<int, N_CODEBOOKS> ids_stream("ar_ids");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> emb_stream("ar_emb");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> pos_stream("ar_pos");

    tapa::task()
        .invoke(ar_prev_ids_loader, ids_mmap, ids_stream)
        .invoke(ar_codebook_embed, ids_stream, codebook_lib, emb_stream)
        .invoke(ar_pos_add, emb_stream, pos_table, pos_stream, step_id)
        .invoke(ar_embed_drainer, pos_stream, io_step_mmap, step_id)
    ;
}

// ---------------------------------------------------------------------------- decoder layer wrappers

void dec_layer_input_loader(
    tapa::mmap<hls::vector<float, T_BLOCK_PARALLEL>> io_step_mmap,
    tapa::ostream<hls::vector<float, T_BLOCK_PARALLEL>>& x_stream,
    int step_id, int block_id
){
    dec_input_loader<float, T_BLOCK_PARALLEL, HIDDEN_DIM, MAX_DEC_SEQ_LEN>(
        io_step_mmap, x_stream, block_id, step_id, HIDDEN_DIM);
}

void dec_fork(
    tapa::istream<hls::vector<float, T_BLOCK_PARALLEL>>& in_stream,
    tapa::ostream<hls::vector<float, T_BLOCK_PARALLEL>>& main_stream,
    tapa::ostream<hls::vector<float, T_BLOCK_PARALLEL>>& res_stream
){
    fork_loop: for (int k = 0; k < HIDDEN_DIM/T_BLOCK_PARALLEL; k++) {
    #pragma HLS pipeline II=1
        hls::vector<float, T_BLOCK_PARALLEL> pack = in_stream.read();
        main_stream.write(pack);
        res_stream.write(pack);
    }
}

void dec_norm_gamma_loader(
    tapa::mmap<hls::vector<float, T_BLOCK_PARALLEL>> gamma_mmap,
    tapa::ostream<hls::vector<float, T_BLOCK_PARALLEL>>& gamma_stream,
    int block_id, int slot
){
    dec_Layer_Norm_gamma_beta_loader<float, T_BLOCK_PARALLEL, HIDDEN_DIM, true, DEC_TOTAL_NORM_SLOTS>(
        gamma_mmap, gamma_stream, block_id * DEC_NORM_SLOTS + slot);
}

void dec_layer_norm_true(
    tapa::istream<hls::vector<float, T_BLOCK_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, T_BLOCK_PARALLEL>>& gamma_stream,
    tapa::ostream<hls::vector<float, T_BLOCK_PARALLEL>>& out_stream
){
    dec_Layer_Norm<float, T_BLOCK_PARALLEL, HIDDEN_DIM, true, false, true>(
        in_stream, gamma_stream, out_stream, HIDDEN_DIM);
}

void dec_self_weight_loader(
    tapa::mmap<hls::vector<float, DEC_W_PARALLEL>> w_self_mmap,
    tapa::ostream<hls::vector<float, DEC_W_PARALLEL>>& w_stream,
    int block_id, int matrix   // 0=q 1=k 2=v 3=o
){
    dec_weight_loader<float, 1, DEC_W_PARALLEL, HIDDEN_DIM, HIDDEN_DIM>(
        w_self_mmap, w_stream, block_id * 4 + matrix, HIDDEN_DIM, HIDDEN_DIM);
}

void dec_hh_gemm(
    tapa::istream<hls::vector<float, T_BLOCK_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, DEC_W_PARALLEL>>& w_stream,
    tapa::ostream<hls::vector<float, DEC_W_PARALLEL>>& out_stream
){
    dec_Linear_Layer_fp32xfp32_ref<T_BLOCK_PARALLEL, DEC_W_PARALLEL, HIDDEN_DIM, HIDDEN_DIM>(
        in_stream, w_stream, out_stream, HIDDEN_DIM, HIDDEN_DIM);
}

void dec_fork3(
    tapa::istream<hls::vector<float, T_BLOCK_PARALLEL>>& in_stream,
    tapa::ostream<hls::vector<float, T_BLOCK_PARALLEL>>& q_stream,
    tapa::ostream<hls::vector<float, T_BLOCK_PARALLEL>>& k_stream,
    tapa::ostream<hls::vector<float, T_BLOCK_PARALLEL>>& v_stream
){
    fork_loop: for (int k = 0; k < HIDDEN_DIM/T_BLOCK_PARALLEL; k++) {
    #pragma HLS pipeline II=1
        hls::vector<float, T_BLOCK_PARALLEL> pack = in_stream.read();
        q_stream.write(pack);
        k_stream.write(pack);
        v_stream.write(pack);
    }
}

// Append this step's K/V (head-major channel streams) into the K_parallel=1 self caches
// laid out exactly as the cross managers replay them, then signal readiness.
void dec_self_kv_appender(
    tapa::istream<hls::vector<float, DEC_W_PARALLEL>>& k_stream,
    tapa::istream<hls::vector<float, DEC_W_PARALLEL>>& v_stream,
    tapa::mmap<hls::vector<float, 1>> k_cache,
    tapa::mmap<hls::vector<float, 1>> v_cache,
    tapa::ostream<bool>& ready_stream,
    int step_id, int block_id
){
    append_loop: for (int n = 0; n < HIDDEN_DIM/DEC_W_PARALLEL; n++) {
    #pragma HLS pipeline II=1
        hls::vector<float, DEC_W_PARALLEL> k_pack = k_stream.read();
        hls::vector<float, DEC_W_PARALLEL> v_pack = v_stream.read();
        for (int i = 0; i < DEC_W_PARALLEL; i++) {
            int c = n * DEC_W_PARALLEL + i;
            int H = c / HEAD_DIM;
            int d = c % HEAD_DIM;
            hls::vector<float, 1> k1; k1[0] = k_pack[i];
            hls::vector<float, 1> v1; v1[0] = v_pack[i];
            k_cache[((block_id * KV_HEAD_NUM + H) * MAX_SUM_SEQ_LEN + step_id) * HEAD_DIM + d] = k1;
            v_cache[((block_id * KV_HEAD_NUM + H) * HEAD_DIM + d) * MAX_SUM_SEQ_LEN + step_id] = v1;
        }
    }
    ready_stream.write(true);
}

void dec_ready_fanout(
    tapa::istream<bool>& ready_in_stream,
    tapa::ostream<bool>& ready_out_0,
    tapa::ostream<bool>& ready_out_1
){
    bool r = ready_in_stream.read();
    ready_out_0.write(r);
    ready_out_1.write(r);
}

void dec_self_k_replay(
    tapa::istream<bool>& ready_stream,
    tapa::mmap<hls::vector<float, 1>> k_cache,
    tapa::ostream<hls::vector<float, 1>>& k_replay_stream,
    int step_id, int block_id
){
    ready_stream.read();   // wait for the appender
    dec_cross_K_cache_manager_template<float, 1, KV_HEAD_NUM, HEAD_DIM, MAX_SUM_SEQ_LEN>(
        k_cache, k_replay_stream, block_id, step_id + 1);
}

void dec_self_v_replay(
    tapa::istream<bool>& ready_stream,
    tapa::mmap<hls::vector<float, 1>> v_cache,
    tapa::ostream<hls::vector<float, 1>>& v_replay_stream,
    int step_id, int block_id
){
    ready_stream.read();
    dec_cross_V_cache_manager_template<float, 1, KV_HEAD_NUM, HEAD_DIM, MAX_SUM_SEQ_LEN>(
        v_cache, v_replay_stream, block_id, step_id + 1);
}

void dec_self_qxk(
    tapa::istream<hls::vector<float, T_BLOCK_PARALLEL>>& q_stream,
    tapa::istream<hls::vector<float, 1>>& k_replay_stream,
    tapa::ostream<hls::vector<float, 1>>& score_stream,
    int step_id
){
    dec_MHA_fp32_qxk_template<float, T_BLOCK_PARALLEL, 1, Q_HEAD_NUM, HEAD_DIM, MAX_SUM_SEQ_LEN>(
        q_stream, k_replay_stream, score_stream, step_id + 1, sqrt_HEAD_DIM);
}

void dec_self_softmax(
    tapa::istream<hls::vector<float, 1>>& score_stream,
    tapa::ostream<hls::vector<float, 1>>& attn_stream,
    int step_id
){
    attn_head_loop: for (int H = 0; H < Q_HEAD_NUM; H++){
        // is_versal=true path: II=1 loop, safe for kv_len not divisible by 4
        dec_Softmax<float, 1, MAX_SUM_SEQ_LEN, false, true, true>(
            score_stream, attn_stream, step_id + 1);
    }
}

void dec_self_axv(
    tapa::istream<hls::vector<float, 1>>& attn_stream,
    tapa::istream<hls::vector<float, 1>>& v_replay_stream,
    tapa::ostream<hls::vector<float, T_BLOCK_PARALLEL>>& ctx_stream,
    int step_id
){
    dec_MHA_fp32_axv_template<float, T_BLOCK_PARALLEL, 1, Q_HEAD_NUM, HEAD_DIM, MAX_SUM_SEQ_LEN>(
        attn_stream, v_replay_stream, ctx_stream, step_id + 1);
}

void dec_gemm_out_to_block(   // vec<DEC_W_PARALLEL> -> vec<T_BLOCK_PARALLEL> (equal widths here)
    tapa::istream<hls::vector<float, DEC_W_PARALLEL>>& in_stream,
    tapa::ostream<hls::vector<float, T_BLOCK_PARALLEL>>& out_stream
){
    static_assert(DEC_W_PARALLEL == T_BLOCK_PARALLEL, "width converter assumes equal pack widths");
    conv_loop: for (int k = 0; k < HIDDEN_DIM/T_BLOCK_PARALLEL; k++) {
    #pragma HLS pipeline II=1
        hls::vector<float, DEC_W_PARALLEL> pack = in_stream.read();
        hls::vector<float, T_BLOCK_PARALLEL> out_pack;
        for (int i = 0; i < T_BLOCK_PARALLEL; i++) out_pack[i] = pack[i];
        out_stream.write(out_pack);
    }
}

void dec_residual(
    tapa::istream<hls::vector<float, T_BLOCK_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, T_BLOCK_PARALLEL>>& res_stream,
    tapa::ostream<hls::vector<float, T_BLOCK_PARALLEL>>& out_stream
){
    dec_Residual_Layer<float, T_BLOCK_PARALLEL, HIDDEN_DIM>(in_stream, res_stream, out_stream, HIDDEN_DIM);
}

void dec_cross_weight_loader(
    tapa::mmap<hls::vector<float, DEC_W_PARALLEL>> w_xqo_mmap,
    tapa::ostream<hls::vector<float, DEC_W_PARALLEL>>& w_stream,
    int block_id, int matrix   // 0=q 1=o
){
    dec_weight_loader<float, 1, DEC_W_PARALLEL, HIDDEN_DIM, HIDDEN_DIM>(
        w_xqo_mmap, w_stream, block_id * 2 + matrix, HIDDEN_DIM, HIDDEN_DIM);
}

void dec_cross_k_replay(
    tapa::mmap<hls::vector<float, CROSS_K_PARALLEL>> k_mem,
    tapa::ostream<hls::vector<float, CROSS_K_PARALLEL>>& k_stream,
    int mem_len, int block_id
){
    dec_cross_K_cache_manager_template<float, CROSS_K_PARALLEL, KV_HEAD_NUM, HEAD_DIM, MAX_PRE_SEQ_LEN>(
        k_mem, k_stream, block_id, mem_len);
}

void dec_cross_v_replay(
    tapa::mmap<hls::vector<float, CROSS_V_PARALLEL>> v_mem,
    tapa::ostream<hls::vector<float, CROSS_V_PARALLEL>>& v_stream,
    int mem_len, int block_id
){
    dec_cross_V_cache_manager_template<float, CROSS_V_PARALLEL, KV_HEAD_NUM, HEAD_DIM, MAX_PRE_SEQ_LEN>(
        v_mem, v_stream, block_id, mem_len);
}

void dec_cross_qxk(
    tapa::istream<hls::vector<float, T_BLOCK_PARALLEL>>& q_stream,
    tapa::istream<hls::vector<float, CROSS_K_PARALLEL>>& k_stream,
    tapa::ostream<hls::vector<float, CROSS_K_PARALLEL>>& score_stream,
    int mem_len
){
    dec_MHA_fp32_qxk_template<float, T_BLOCK_PARALLEL, CROSS_K_PARALLEL, Q_HEAD_NUM, HEAD_DIM, MAX_PRE_SEQ_LEN>(
        q_stream, k_stream, score_stream, mem_len, sqrt_HEAD_DIM);
}

void dec_cross_mask(
    tapa::istream<hls::vector<float, CROSS_K_PARALLEL>>& score_stream,
    tapa::ostream<hls::vector<float, CROSS_K_PARALLEL>>& masked_stream,
    int mem_len, int valid_len
){
    attn_head_loop: for (int H = 0; H < Q_HEAD_NUM; H++){
        dec_Attention_Mask_template<float, CROSS_K_PARALLEL, MASK_PADDING, MAX_PRE_SEQ_LEN>(
            score_stream, masked_stream, mem_len, valid_len);
    }
}

void dec_cross_softmax(
    tapa::istream<hls::vector<float, CROSS_K_PARALLEL>>& masked_stream,
    tapa::ostream<hls::vector<float, CROSS_K_PARALLEL>>& attn_stream,
    int mem_len
){
    attn_head_loop: for (int H = 0; H < Q_HEAD_NUM; H++){
        dec_Softmax<float, CROSS_K_PARALLEL, MAX_PRE_SEQ_LEN, false, true, true>(
            masked_stream, attn_stream, mem_len);
    }
}

void dec_cross_axv(
    tapa::istream<hls::vector<float, CROSS_V_PARALLEL>>& attn_stream,
    tapa::istream<hls::vector<float, CROSS_V_PARALLEL>>& v_stream,
    tapa::ostream<hls::vector<float, T_BLOCK_PARALLEL>>& ctx_stream,
    int mem_len
){
    dec_MHA_fp32_axv_template<float, T_BLOCK_PARALLEL, CROSS_V_PARALLEL, Q_HEAD_NUM, HEAD_DIM, MAX_PRE_SEQ_LEN>(
        attn_stream, v_stream, ctx_stream, mem_len);
}

void dec_ffn_weight_loader(
    tapa::mmap<hls::vector<float, DEC_W_PARALLEL>> w_ffn_mmap,
    tapa::ostream<hls::vector<float, DEC_W_PARALLEL>>& w_stream,
    int block_id, int matrix   // 0=up 1=down (equal pack counts)
){
    if (matrix == 0) {
        dec_weight_loader<float, 1, DEC_W_PARALLEL, HIDDEN_DIM, INTER_DIM>(
            w_ffn_mmap, w_stream, block_id * 2, HIDDEN_DIM, INTER_DIM);
    } else {
        dec_weight_loader<float, 1, DEC_W_PARALLEL, INTER_DIM, HIDDEN_DIM>(
            w_ffn_mmap, w_stream, block_id * 2 + 1, INTER_DIM, HIDDEN_DIM);
    }
}

void dec_ffn_up_gemm(
    tapa::istream<hls::vector<float, T_BLOCK_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, DEC_W_PARALLEL>>& w_stream,
    tapa::ostream<hls::vector<float, DEC_W_PARALLEL>>& out_stream
){
    dec_Linear_Layer_fp32xfp32_ref<T_BLOCK_PARALLEL, DEC_W_PARALLEL, HIDDEN_DIM, INTER_DIM>(
        in_stream, w_stream, out_stream, HIDDEN_DIM, INTER_DIM);
}

void dec_ffn_gelu(
    tapa::istream<hls::vector<float, DEC_W_PARALLEL>>& in_stream,
    tapa::ostream<hls::vector<float, DEC_W_PARALLEL>>& out_stream
){
    dec_GELU<float, DEC_W_PARALLEL, INTER_DIM>(in_stream, out_stream, INTER_DIM);
}

void dec_ffn_down_gemm(
    tapa::istream<hls::vector<float, DEC_W_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, DEC_W_PARALLEL>>& w_stream,
    tapa::ostream<hls::vector<float, DEC_W_PARALLEL>>& out_stream
){
    dec_Linear_Layer_fp32xfp32_ref<DEC_W_PARALLEL, DEC_W_PARALLEL, INTER_DIM, HIDDEN_DIM>(
        in_stream, w_stream, out_stream, INTER_DIM, HIDDEN_DIM);
}

void dec_layer_output_drainer(
    tapa::istream<hls::vector<float, T_BLOCK_PARALLEL>>& out_stream,
    tapa::mmap<hls::vector<float, T_BLOCK_PARALLEL>> io_step_mmap,
    int step_id, int block_id
){
    dec_output_drainer<float, T_BLOCK_PARALLEL, HIDDEN_DIM, MAX_DEC_SEQ_LEN>(
        out_stream, io_step_mmap, block_id + 1, step_id, HIDDEN_DIM);
}

// ---------------------------------------------------------------------------- decoder layer top

void Magpie_AR_Decoder_Layer(
    tapa::mmap<hls::vector<float, T_BLOCK_PARALLEL>> io_step_mmap,
    tapa::mmap<hls::vector<float, DEC_W_PARALLEL>> w_self_mmap,
    tapa::mmap<hls::vector<float, DEC_W_PARALLEL>> w_xqo_mmap,
    tapa::mmap<hls::vector<float, DEC_W_PARALLEL>> w_ffn_mmap,
    tapa::mmap<hls::vector<float, T_BLOCK_PARALLEL>> gamma_mmap,
    tapa::mmap<hls::vector<float, 1>> self_k_cache,
    tapa::mmap<hls::vector<float, 1>> self_v_cache,
    tapa::mmap<hls::vector<float, CROSS_K_PARALLEL>> k_mem,
    tapa::mmap<hls::vector<float, CROSS_V_PARALLEL>> v_mem,
    int step_id,
    int block_id,
    int mem_len,
    int valid_len
){
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> x_in("x_in");
    // self-attention
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> x_ln_self("x_ln_self");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, HIDDEN_DIM> x_res0("x_res0");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> gamma_self("gamma_self");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> ln_self_out("ln_self_out");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> xq("xq"), xk("xk"), xv("xv");
    tapa::stream<hls::vector<float, DEC_W_PARALLEL>, 64> w_q("w_q"), w_k("w_k"), w_v("w_v"), w_o("w_o");
    tapa::stream<hls::vector<float, DEC_W_PARALLEL>, 64> q_raw("q_raw"), k_raw("k_raw"), v_raw("v_raw");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> q_blk("q_blk");
    tapa::stream<bool, 2> kv_ready_raw("kv_ready_raw"), kv_ready_k("kv_ready_k"), kv_ready_v("kv_ready_v");
    tapa::stream<hls::vector<float, 1>, 64> k_replay("k_replay"), v_replay("v_replay");
    tapa::stream<hls::vector<float, 1>, 64> self_scores("self_scores"), self_attn("self_attn");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> self_ctx("self_ctx");
    tapa::stream<hls::vector<float, DEC_W_PARALLEL>, 64> self_o("self_o");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> self_o_blk("self_o_blk"), res0_out("res0_out");
    // cross-attention
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> x_ln_cross("x_ln_cross");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, HIDDEN_DIM> x_res1("x_res1");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> gamma_cross("gamma_cross");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> ln_cross_out("ln_cross_out");
    tapa::stream<hls::vector<float, DEC_W_PARALLEL>, 64> w_xq("w_xq"), w_xo("w_xo");
    tapa::stream<hls::vector<float, DEC_W_PARALLEL>, 64> xq2_raw("xq2_raw");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> q2_blk("q2_blk");
    tapa::stream<hls::vector<float, CROSS_K_PARALLEL>, 64> k_mem_replay("k_mem_replay");
    tapa::stream<hls::vector<float, CROSS_V_PARALLEL>, 64> v_mem_replay("v_mem_replay");
    tapa::stream<hls::vector<float, CROSS_K_PARALLEL>, 64> x_scores("x_scores"), x_masked("x_masked"), x_attn("x_attn");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> cross_ctx("cross_ctx");
    tapa::stream<hls::vector<float, DEC_W_PARALLEL>, 64> cross_o("cross_o");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> cross_o_blk("cross_o_blk"), res1_out("res1_out");
    // FFN
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> x_ln_ffn("x_ln_ffn");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, HIDDEN_DIM> x_res2("x_res2");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> gamma_ffn("gamma_ffn");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> ln_ffn_out("ln_ffn_out");
    tapa::stream<hls::vector<float, DEC_W_PARALLEL>, 64> w_up("w_up"), w_down("w_down");
    tapa::stream<hls::vector<float, DEC_W_PARALLEL>, 64> ffn_mid("ffn_mid"), ffn_act("ffn_act"), ffn_out("ffn_out");
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> ffn_out_blk("ffn_out_blk"), block_out("block_out");

    tapa::task()
        // self-attention
        .invoke(dec_layer_input_loader, io_step_mmap, x_in, step_id, block_id)
        .invoke(dec_fork, x_in, x_ln_self, x_res0)
        .invoke(dec_norm_gamma_loader, gamma_mmap, gamma_self, block_id, 0)
        .invoke(dec_layer_norm_true, x_ln_self, gamma_self, ln_self_out)
        .invoke(dec_fork3, ln_self_out, xq, xk, xv)
        .invoke(dec_self_weight_loader, w_self_mmap, w_q, block_id, 0)
        .invoke(dec_hh_gemm, xq, w_q, q_raw)
        .invoke(dec_gemm_out_to_block, q_raw, q_blk)
        .invoke(dec_self_weight_loader, w_self_mmap, w_k, block_id, 1)
        .invoke(dec_hh_gemm, xk, w_k, k_raw)
        .invoke(dec_self_weight_loader, w_self_mmap, w_v, block_id, 2)
        .invoke(dec_hh_gemm, xv, w_v, v_raw)
        .invoke(dec_self_kv_appender, k_raw, v_raw, self_k_cache, self_v_cache, kv_ready_raw, step_id, block_id)
        .invoke(dec_ready_fanout, kv_ready_raw, kv_ready_k, kv_ready_v)
        .invoke(dec_self_k_replay, kv_ready_k, self_k_cache, k_replay, step_id, block_id)
        .invoke(dec_self_v_replay, kv_ready_v, self_v_cache, v_replay, step_id, block_id)
        .invoke(dec_self_qxk, q_blk, k_replay, self_scores, step_id)
        .invoke(dec_self_softmax, self_scores, self_attn, step_id)
        .invoke(dec_self_axv, self_attn, v_replay, self_ctx, step_id)
        .invoke(dec_self_weight_loader, w_self_mmap, w_o, block_id, 3)
        .invoke(dec_hh_gemm, self_ctx, w_o, self_o)
        .invoke(dec_gemm_out_to_block, self_o, self_o_blk)
        .invoke(dec_residual, self_o_blk, x_res0, res0_out)
        // cross-attention over the text-encoder memory
        .invoke(dec_fork, res0_out, x_ln_cross, x_res1)
        .invoke(dec_norm_gamma_loader, gamma_mmap, gamma_cross, block_id, 1)
        .invoke(dec_layer_norm_true, x_ln_cross, gamma_cross, ln_cross_out)
        .invoke(dec_cross_weight_loader, w_xqo_mmap, w_xq, block_id, 0)
        .invoke(dec_hh_gemm, ln_cross_out, w_xq, xq2_raw)
        .invoke(dec_gemm_out_to_block, xq2_raw, q2_blk)
        .invoke(dec_cross_k_replay, k_mem, k_mem_replay, mem_len, block_id)
        .invoke(dec_cross_v_replay, v_mem, v_mem_replay, mem_len, block_id)
        .invoke(dec_cross_qxk, q2_blk, k_mem_replay, x_scores, mem_len)
        .invoke(dec_cross_mask, x_scores, x_masked, mem_len, valid_len)
        .invoke(dec_cross_softmax, x_masked, x_attn, mem_len)
        .invoke(dec_cross_axv, x_attn, v_mem_replay, cross_ctx, mem_len)
        .invoke(dec_cross_weight_loader, w_xqo_mmap, w_xo, block_id, 1)
        .invoke(dec_hh_gemm, cross_ctx, w_xo, cross_o)
        .invoke(dec_gemm_out_to_block, cross_o, cross_o_blk)
        .invoke(dec_residual, cross_o_blk, x_res1, res1_out)
        // FFN
        .invoke(dec_fork, res1_out, x_ln_ffn, x_res2)
        .invoke(dec_norm_gamma_loader, gamma_mmap, gamma_ffn, block_id, 2)
        .invoke(dec_layer_norm_true, x_ln_ffn, gamma_ffn, ln_ffn_out)
        .invoke(dec_ffn_weight_loader, w_ffn_mmap, w_up, block_id, 0)
        .invoke(dec_ffn_up_gemm, ln_ffn_out, w_up, ffn_mid)
        .invoke(dec_ffn_gelu, ffn_mid, ffn_act)
        .invoke(dec_ffn_weight_loader, w_ffn_mmap, w_down, block_id, 1)
        .invoke(dec_ffn_down_gemm, ffn_act, w_down, ffn_out)
        .invoke(dec_gemm_out_to_block, ffn_out, ffn_out_blk)
        .invoke(dec_residual, ffn_out_blk, x_res2, block_out)
        .invoke(dec_layer_output_drainer, block_out, io_step_mmap, step_id, block_id)
    ;
}

// ---------------------------------------------------------------------------- sampling step

void ar_logits_input_loader(
    tapa::mmap<hls::vector<float, T_BLOCK_PARALLEL>> io_step_mmap,
    tapa::ostream<hls::vector<float, T_BLOCK_PARALLEL>>& x_stream,
    int step_id
){
    dec_input_loader<float, T_BLOCK_PARALLEL, HIDDEN_DIM, MAX_DEC_SEQ_LEN>(
        io_step_mmap, x_stream, DECODER_LAYER_NUM, step_id, HIDDEN_DIM);
}

void ar_logits_weight_loader(
    tapa::mmap<hls::vector<float, DEC_W_PARALLEL>> w_logits_mmap,
    tapa::ostream<hls::vector<float, DEC_W_PARALLEL>>& w_stream
){
    dec_weight_loader<float, 1, DEC_W_PARALLEL, HIDDEN_DIM, N_CODEBOOKS*CODEBOOK_SIZE>(
        w_logits_mmap, w_stream, 0, HIDDEN_DIM, N_CODEBOOKS*CODEBOOK_SIZE);
}

void ar_logits_gemm(
    tapa::istream<hls::vector<float, T_BLOCK_PARALLEL>>& x_stream,
    tapa::istream<hls::vector<float, DEC_W_PARALLEL>>& w_stream,
    tapa::ostream<hls::vector<float, DEC_W_PARALLEL>>& logits_stream
){
    dec_Linear_Layer_fp32xfp32_ref<T_BLOCK_PARALLEL, DEC_W_PARALLEL, HIDDEN_DIM, N_CODEBOOKS*CODEBOOK_SIZE>(
        x_stream, w_stream, logits_stream, HIDDEN_DIM, N_CODEBOOKS*CODEBOOK_SIZE);
}

void ar_sampler(
    tapa::istream<hls::vector<float, DEC_W_PARALLEL>>& logits_stream,
    tapa::ostream<int>& ids_stream,
    float rand_seed
){
    dec_MultiCodebook_Sampling_Layer<float, DEC_W_PARALLEL, 5, CODEBOOK_SIZE, N_CODEBOOKS>(
        logits_stream, ids_stream, rand_seed, CODEBOOK_SIZE);
}

void ar_ids_drainer(
    tapa::istream<int>& ids_stream,
    tapa::mmap<int> ids_mmap
){
    ids_loop: for (int c = 0; c < N_CODEBOOKS; c++) {
    #pragma HLS pipeline II=1
        ids_mmap[c] = ids_stream.read();
    }
}

void Magpie_AR_Sampling(
    tapa::mmap<hls::vector<float, T_BLOCK_PARALLEL>> io_step_mmap,
    tapa::mmap<hls::vector<float, DEC_W_PARALLEL>> w_logits_mmap,
    tapa::mmap<int> ids_mmap,
    int step_id,
    float rand_seed
){
    tapa::stream<hls::vector<float, T_BLOCK_PARALLEL>, 64> x_stream("smp_x");
    tapa::stream<hls::vector<float, DEC_W_PARALLEL>, 64> w_stream("smp_w");
    tapa::stream<hls::vector<float, DEC_W_PARALLEL>, 64> logits_stream("smp_logits");
    tapa::stream<int, N_CODEBOOKS> ids_stream("smp_ids");

    tapa::task()
        .invoke(ar_logits_input_loader, io_step_mmap, x_stream, step_id)
        .invoke(ar_logits_weight_loader, w_logits_mmap, w_stream)
        .invoke(ar_logits_gemm, x_stream, w_stream, logits_stream)
        .invoke(ar_sampler, logits_stream, ids_stream, rand_seed)
        .invoke(ar_ids_drainer, ids_stream, ids_mmap)
    ;
}

#endif
