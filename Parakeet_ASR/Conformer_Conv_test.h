#ifndef _CONFORMER_CONV_TEST_H_
#define _CONFORMER_CONV_TEST_H_

#include "config_u280.h"
#include "PE.h"
#include "data_io.h"
#include "Linear_Layer.h"
#include "Linear_fp32_ref.h"
#include "LayerNorm.h"
#include "Activations.h"
#include "Swish.h"
#include "Conv1D.h"

// Reduced TAPA top unit-testing the Conformer CONV MODULE chain end to end -
// the composability smoke test: seven primitives from five headers in one graph.
//   LayerNorm(mean,beta) -> pointwise GEMM (C->2C) -> GLU -> causal DWConv1D
//   -> Scale_Bias (folded BN) -> Swish -> pointwise GEMM (C->C)
// Small dims so the CPU gold in the tb is exact and fast.

constexpr int CCT_P = 4;        // io_parallel
constexpr int CCT_CH = 16;      // channels
constexpr int CCT_SEQ = 16;     // frames
constexpr int CCT_WP = 8;       // GEMM weight lanes
constexpr int CCT_K = 5;        // depthwise kernel

void cct_input_loader(
    tapa::mmap<hls::vector<float, CCT_P>> x_mmap,
    tapa::ostream<hls::vector<float, CCT_P>>& x_stream
){
    pref_input_loader<float, CCT_P, CCT_CH, CCT_SEQ>(x_mmap, x_stream, 0, CCT_SEQ, CCT_CH);
}

void cct_gamma_loader(
    tapa::mmap<float> gamma_mmap,
    tapa::ostream<float>& gamma_stream
){
    pref_Layer_Norm_gamma_beta_loader<float, CCT_CH, true, 1>(gamma_mmap, gamma_stream, 0);
}

void cct_layer_norm(
    tapa::istream<hls::vector<float, CCT_P>>& x_stream,
    tapa::istream<float>& gamma_stream,
    tapa::ostream<hls::vector<float, CCT_P>>& out_stream
){
    pref_Layer_Norm<float, CCT_P, CCT_CH, CCT_SEQ, true, false, true>(
        x_stream, gamma_stream, out_stream, CCT_SEQ, CCT_CH);
}

void cct_pw1_weights(
    tapa::mmap<hls::vector<float, CCT_WP>> w_mmap,
    tapa::ostream<hls::vector<float, CCT_WP>>& w_stream
){
    pref_weight_loader<float, CCT_WP, CCT_P, CCT_CH, 2*CCT_CH, CCT_SEQ>(
        w_mmap, w_stream, 0, CCT_SEQ, CCT_CH, 2*CCT_CH);
}

void cct_pw1_gemm(
    tapa::istream<hls::vector<float, CCT_P>>& x_stream,
    tapa::istream<hls::vector<float, CCT_WP>>& w_stream,
    tapa::ostream<hls::vector<float, CCT_P>>& out_stream
){
    pref_Linear_Layer_fp32xfp32_ref<CCT_P, CCT_WP, CCT_CH, 2*CCT_CH, CCT_SEQ>(
        x_stream, w_stream, out_stream, CCT_SEQ, CCT_CH, 2*CCT_CH);
}

void cct_glu(
    tapa::istream<hls::vector<float, CCT_P>>& x_stream,
    tapa::ostream<hls::vector<float, CCT_P>>& out_stream
){
    pref_GLU<float, CCT_P, CCT_CH, CCT_SEQ>(x_stream, out_stream, CCT_SEQ, CCT_CH);
}

void cct_dw_weights(
    tapa::mmap<float> w_mmap,
    tapa::ostream<float>& w_stream
){
    pref_conv1d_dw_weight_loader_fp32<float, CCT_K, CCT_CH, 1>(w_mmap, w_stream, 0, CCT_CH);
}

void cct_dwconv(
    tapa::istream<hls::vector<float, CCT_P>>& x_stream,
    tapa::istream<float>& w_stream,
    tapa::ostream<hls::vector<float, CCT_P>>& out_stream
){
    pref_DWConv1D_fp32xfp32<float, CCT_P, CCT_K, 1, CCT_CH, CCT_SEQ>(
        x_stream, w_stream, out_stream, CCT_SEQ, CCT_CH);
}

void cct_bn_weights(
    tapa::mmap<hls::vector<float, 2>> sb_mmap,
    tapa::ostream<hls::vector<float, 2>>& sb_stream
){
    pref_scale_bias_loader<float, CCT_CH, 1>(sb_mmap, sb_stream, 0);
}

void cct_bn(
    tapa::istream<hls::vector<float, CCT_P>>& x_stream,
    tapa::istream<hls::vector<float, 2>>& sb_stream,
    tapa::ostream<hls::vector<float, CCT_P>>& out_stream
){
    pref_Scale_Bias<float, CCT_P, CCT_CH, CCT_SEQ>(x_stream, sb_stream, out_stream, CCT_SEQ, CCT_CH);
}

void cct_swish(
    tapa::istream<hls::vector<float, CCT_P>>& x_stream,
    tapa::ostream<hls::vector<float, CCT_P>>& out_stream
){
    pref_Swish<float, CCT_P, CCT_CH, CCT_SEQ>(x_stream, out_stream, CCT_SEQ, CCT_CH);
}

void cct_pw2_weights(
    tapa::mmap<hls::vector<float, CCT_WP>> w_mmap,
    tapa::ostream<hls::vector<float, CCT_WP>>& w_stream
){
    pref_weight_loader<float, CCT_WP, CCT_P, CCT_CH, CCT_CH, CCT_SEQ>(
        w_mmap, w_stream, 0, CCT_SEQ, CCT_CH, CCT_CH);
}

void cct_pw2_gemm(
    tapa::istream<hls::vector<float, CCT_P>>& x_stream,
    tapa::istream<hls::vector<float, CCT_WP>>& w_stream,
    tapa::ostream<hls::vector<float, CCT_P>>& out_stream
){
    pref_Linear_Layer_fp32xfp32_ref<CCT_P, CCT_WP, CCT_CH, CCT_CH, CCT_SEQ>(
        x_stream, w_stream, out_stream, CCT_SEQ, CCT_CH, CCT_CH);
}

void cct_output_drainer(
    tapa::istream<hls::vector<float, CCT_P>>& out_stream,
    tapa::mmap<hls::vector<float, CCT_P>> out_mmap
){
    pref_output_drainer<float, CCT_P, CCT_CH, CCT_SEQ>(out_stream, out_mmap, 0, CCT_SEQ, CCT_CH);
}

void Conformer_Conv_Module_tb(
    tapa::mmap<hls::vector<float, CCT_P>> x_mmap,
    tapa::mmap<float> gamma_mmap,
    tapa::mmap<hls::vector<float, CCT_WP>> w_pw1_mmap,
    tapa::mmap<float> w_dw_mmap,
    tapa::mmap<hls::vector<float, 2>> sb_mmap,
    tapa::mmap<hls::vector<float, CCT_WP>> w_pw2_mmap,
    tapa::mmap<hls::vector<float, CCT_P>> out_mmap
){
    tapa::stream<hls::vector<float, CCT_P>, 64> x_in("cct_x_in"), ln_out("cct_ln_out"),
        pw1_out("cct_pw1_out"), glu_out("cct_glu_out"), dw_out("cct_dw_out"),
        bn_out("cct_bn_out"), sw_out("cct_sw_out"), pw2_out("cct_pw2_out");
    tapa::stream<float, 64> gamma("cct_gamma"), dw_w("cct_dw_w");
    tapa::stream<hls::vector<float, CCT_WP>, 64> w_pw1("cct_w_pw1"), w_pw2("cct_w_pw2");
    tapa::stream<hls::vector<float, 2>, 64> sb("cct_sb");

    tapa::task()
        .invoke(cct_input_loader, x_mmap, x_in)
        .invoke(cct_gamma_loader, gamma_mmap, gamma)
        .invoke(cct_layer_norm, x_in, gamma, ln_out)
        .invoke(cct_pw1_weights, w_pw1_mmap, w_pw1)
        .invoke(cct_pw1_gemm, ln_out, w_pw1, pw1_out)
        .invoke(cct_glu, pw1_out, glu_out)
        .invoke(cct_dw_weights, w_dw_mmap, dw_w)
        .invoke(cct_dwconv, glu_out, dw_w, dw_out)
        .invoke(cct_bn_weights, sb_mmap, sb)
        .invoke(cct_bn, dw_out, sb, bn_out)
        .invoke(cct_swish, bn_out, sw_out)
        .invoke(cct_pw2_weights, w_pw2_mmap, w_pw2)
        .invoke(cct_pw2_gemm, sw_out, w_pw2, pw2_out)
        .invoke(cct_output_drainer, pw2_out, out_mmap)
    ;
}

#endif
