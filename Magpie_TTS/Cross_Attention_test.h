#ifndef _CROSS_ATTENTION_TEST_H_
#define _CROSS_ATTENTION_TEST_H_

#include "config_u280.h"
#include "Cross_Attention.h"
#include "MHA_fp32.h"
#include "Attention_Mask.h"
#include "Softmax.h"

// Reduced TAPA top unit-testing the cross-attention pattern end to end:
//   encoder side: K/V streams -> pref_cross_K/V_writer -> HBM
//   decoder side: load-only replay -> dec qxk -> MASK_PADDING -> softmax -> axv
// Small dims; one decode step, one "layer" (block_id 0).

constexpr int XAT_BP = 4;       // block_parallel (q/output packs)
constexpr int XAT_KP = 8;       // K_parallel / V_parallel (memory packs)
constexpr int XAT_HEADS = 2;
constexpr int XAT_HD = 8;       // head_dim
constexpr int XAT_MEM = 16;     // encoder memory length

void xat_k_feed(
    tapa::mmap<hls::vector<float, XAT_KP>> k_in_mmap,
    tapa::ostream<hls::vector<float, XAT_KP>>& k_stream
){
    feed_loop: for (int n = 0; n < XAT_MEM/XAT_KP * XAT_HEADS * XAT_HD; n++) {
    #pragma HLS pipeline II=1
        k_stream.write(k_in_mmap[n]);
    }
}

void xat_k_write(
    tapa::istream<hls::vector<float, XAT_KP>>& k_stream,
    tapa::mmap<hls::vector<float, XAT_KP>> k_mem,
    tapa::ostream<bool>& done_stream
){
    pref_cross_K_writer_template<float, XAT_KP, XAT_HEADS, XAT_HD, XAT_MEM>(k_stream, k_mem, 0, XAT_MEM);
    done_stream.write(true);
}

void xat_v_write(
    tapa::istream<hls::vector<float, XAT_KP>>& v_stream,
    tapa::mmap<hls::vector<float, XAT_KP>> v_mem,
    tapa::ostream<bool>& done_stream
){
    pref_cross_V_writer_template<float, XAT_KP, XAT_HEADS, XAT_HD, XAT_MEM>(v_stream, v_mem, 0, XAT_MEM);
    done_stream.write(true);
}

void xat_k_replay(
    tapa::istream<bool>& done_stream,
    tapa::mmap<hls::vector<float, XAT_KP>> k_mem,
    tapa::ostream<hls::vector<float, XAT_KP>>& k_stream
){
    done_stream.read();
    dec_cross_K_cache_manager_template<float, XAT_KP, XAT_HEADS, XAT_HD, XAT_MEM>(k_mem, k_stream, 0, XAT_MEM);
}

void xat_v_replay(
    tapa::istream<bool>& done_stream,
    tapa::mmap<hls::vector<float, XAT_KP>> v_mem,
    tapa::ostream<hls::vector<float, XAT_KP>>& v_stream
){
    done_stream.read();
    dec_cross_V_cache_manager_template<float, XAT_KP, XAT_HEADS, XAT_HD, XAT_MEM>(v_mem, v_stream, 0, XAT_MEM);
}

void xat_q_feed(
    tapa::mmap<hls::vector<float, XAT_BP>> q_mmap,
    tapa::ostream<hls::vector<float, XAT_BP>>& q_stream
){
    feed_loop: for (int n = 0; n < XAT_HEADS * XAT_HD/XAT_BP; n++) {
    #pragma HLS pipeline II=1
        q_stream.write(q_mmap[n]);
    }
}

void xat_qxk(
    tapa::istream<hls::vector<float, XAT_BP>>& q_stream,
    tapa::istream<hls::vector<float, XAT_KP>>& k_stream,
    tapa::ostream<hls::vector<float, XAT_KP>>& score_stream,
    float scale
){
    dec_MHA_fp32_qxk_template<float, XAT_BP, XAT_KP, XAT_HEADS, XAT_HD, XAT_MEM>(
        q_stream, k_stream, score_stream, XAT_MEM, scale);
}

void xat_mask(
    tapa::istream<hls::vector<float, XAT_KP>>& score_stream,
    tapa::ostream<hls::vector<float, XAT_KP>>& masked_stream,
    int valid_len
){
    attn_head_loop: for (int H = 0; H < XAT_HEADS; H++){
        dec_Attention_Mask_template<float, XAT_KP, MASK_PADDING, XAT_MEM>(
            score_stream, masked_stream, XAT_MEM, valid_len);
    }
}

void xat_softmax(
    tapa::istream<hls::vector<float, XAT_KP>>& masked_stream,
    tapa::ostream<hls::vector<float, XAT_KP>>& attn_stream
){
    attn_head_loop: for (int H = 0; H < XAT_HEADS; H++){
        dec_Softmax<float, XAT_KP, XAT_MEM, false, true, true>(masked_stream, attn_stream, XAT_MEM);
    }
}

void xat_axv(
    tapa::istream<hls::vector<float, XAT_KP>>& attn_stream,
    tapa::istream<hls::vector<float, XAT_KP>>& v_stream,
    tapa::ostream<hls::vector<float, XAT_BP>>& ctx_stream
){
    dec_MHA_fp32_axv_template<float, XAT_BP, XAT_KP, XAT_HEADS, XAT_HD, XAT_MEM>(
        attn_stream, v_stream, ctx_stream, XAT_MEM);
}

void xat_drainer(
    tapa::istream<hls::vector<float, XAT_BP>>& ctx_stream,
    tapa::mmap<hls::vector<float, XAT_BP>> out_mmap
){
    drain_loop: for (int n = 0; n < XAT_HEADS * XAT_HD/XAT_BP; n++) {
    #pragma HLS pipeline II=1
        out_mmap[n] = ctx_stream.read();
    }
}

void Cross_Attention_Module_tb(
    tapa::mmap<hls::vector<float, XAT_BP>> q_mmap,
    tapa::mmap<hls::vector<float, XAT_KP>> k_in_mmap,
    tapa::mmap<hls::vector<float, XAT_KP>> v_in_mmap,
    tapa::mmap<hls::vector<float, XAT_KP>> k_mem,
    tapa::mmap<hls::vector<float, XAT_KP>> v_mem,
    tapa::mmap<hls::vector<float, XAT_BP>> out_mmap,
    int valid_len,
    float scale
){
    tapa::stream<hls::vector<float, XAT_KP>, 64> k_in("xat_k_in"), v_in("xat_v_in");
    tapa::stream<bool, 2> k_done("xat_k_done"), v_done("xat_v_done");
    tapa::stream<hls::vector<float, XAT_KP>, 64> k_replay("xat_k_replay"), v_replay("xat_v_replay");
    tapa::stream<hls::vector<float, XAT_BP>, 64> q_in("xat_q_in"), ctx("xat_ctx");
    tapa::stream<hls::vector<float, XAT_KP>, 64> scores("xat_scores"), masked("xat_masked"), attn("xat_attn");

    tapa::task()
        .invoke(xat_k_feed, k_in_mmap, k_in)
        .invoke(xat_k_write, k_in, k_mem, k_done)
        .invoke(xat_k_feed, v_in_mmap, v_in)   // same [M][channel] feed shape as K
        .invoke(xat_v_write, v_in, v_mem, v_done)
        .invoke(xat_k_replay, k_done, k_mem, k_replay)
        .invoke(xat_v_replay, v_done, v_mem, v_replay)
        .invoke(xat_q_feed, q_mmap, q_in)
        .invoke(xat_qxk, q_in, k_replay, scores, scale)
        .invoke(xat_mask, scores, masked, valid_len)
        .invoke(xat_softmax, masked, attn)
        .invoke(xat_axv, attn, v_replay, ctx)
        .invoke(xat_drainer, ctx, out_mmap)
    ;
}

#endif
