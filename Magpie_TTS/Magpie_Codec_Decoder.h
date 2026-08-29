#ifndef _MAGPIE_CODEC_DECODER_H_
#define _MAGPIE_CODEC_DECODER_H_

#include "config_u280.h"
#include "data_io.h"
#include "Conv1D.h"
#include "ConvTranspose1D.h"
#include "Streaming_Cache.h"
#include "Activations.h"
#include "Residual_Layer.h"

// ============================================================================
// Neural audio codec decoder (waveform generator) - phase-4 fp32 skeleton.
//
// Representative HiFi-GAN/SEANet-shaped generator over the codec-token embeddings:
//   [T][CODEC_EMB_DIM] -> Conv1D k7 -> Snake -> [zero-stuff x CODEC_UP_0 -> Conv1D k7]
//   -> Snake -> dilated residual block (Conv1D k7 d3 + skip) -> Snake
//   -> [zero-stuff x CODEC_UP_1 -> Conv1D k7] -> Conv1D k7 -> tanh -> waveform
//
// The host writes the SUMMED codec-token embeddings for all generated frames into
// codec_io_mmap (region 0) and reads the waveform back (region 1 layout below).
// ConvTranspose1D appears in its recommended two-task form (expander + conv).
//
// Real codec dims (e.g. 22 kHz NeMo audio codec) are far larger and upsample by
// several hundred; the TILE-based reference convs here buffer [ch][seq] on chip and
// cannot hold that - the phase-4 item is the streaming line-buffer Conv1D +
// polyphase ConvT1D pair (Conv1D.h / ConvTranspose1D.h TODOs). Weight streams follow
// pref_conv1d_weight_loader_fp32's [co][ci][k]+bias layout, one region per conv,
// snake alphas via pref_snake_alpha_loader slots.
// ============================================================================

#define CODEC_T1 (MAX_CODEC_FRAMES * CODEC_UP_0)                 // after first upsample
#define CODEC_T2 (MAX_CODEC_FRAMES * CODEC_UP_0 * CODEC_UP_1)    // after second upsample
// weight region sizes (in floats)
#define CODEC_W0_SIZE (CODEC_CH*CODEC_EMB_DIM*CODEC_KERNEL + CODEC_CH)
#define CODEC_WCC_SIZE (CODEC_CH*CODEC_CH*CODEC_KERNEL + CODEC_CH)
#define CODEC_WOUT_SIZE (1*CODEC_CH*CODEC_KERNEL + 1)

void codec_input_loader(
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> codec_io_mmap,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& x_stream,
    int n_frames
){
    pref_input_loader<float, TOKEN_PARALLEL, CODEC_EMB_DIM, MAX_CODEC_FRAMES>(
        codec_io_mmap, x_stream, 0, n_frames, CODEC_EMB_DIM);
}

void codec_weight_loader(   // one conv's weights; region picked by unit offset
    tapa::mmap<float> w_mmap,
    tapa::ostream<float>& w_stream,
    int n_values, int addr_bias
){
    load_loop: for (int i = 0; i < n_values; i++) {
    #pragma HLS loop_tripcount min=1 max=CODEC_WCC_SIZE
    #pragma HLS pipeline II=1
        w_stream.write(w_mmap[addr_bias + i]);
    }
}

void codec_conv_in(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& x_stream,
    tapa::istream<float>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int n_frames
){
    pref_Conv1D_fp32xfp32<float, TOKEN_PARALLEL, CODEC_KERNEL, 1, 1, false,
                          CODEC_EMB_DIM, CODEC_CH, MAX_CODEC_FRAMES>(
        x_stream, w_stream, out_stream, n_frames, CODEC_EMB_DIM, CODEC_CH);
}

void codec_snake(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& x_stream,
    tapa::istream<float>& alpha_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int n_samples   // frame count AT THIS STAGE's rate (callers pass the upsampled count)
){
    pref_Snake<float, TOKEN_PARALLEL, CODEC_CH, CODEC_T2>(
        x_stream, alpha_stream, out_stream, n_samples, CODEC_CH);
}

void codec_alpha_loader(
    tapa::mmap<float> alpha_mmap,
    tapa::ostream<float>& alpha_stream,
    int slot
){
    pref_snake_alpha_loader<float, CODEC_CH, 4>(alpha_mmap, alpha_stream, slot);
}

void codec_up0_expander(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& x_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int n_frames
){
    pref_stream_expander<float, TOKEN_PARALLEL, CODEC_UP_0, true, CODEC_CH, MAX_CODEC_FRAMES>(
        x_stream, out_stream, n_frames, CODEC_CH);
}

void codec_up0_conv(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& x_stream,
    tapa::istream<float>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int n_frames
){
    pref_Conv1D_fp32xfp32<float, TOKEN_PARALLEL, CODEC_KERNEL, 1, 1, false,
                          CODEC_CH, CODEC_CH, CODEC_T1>(
        x_stream, w_stream, out_stream, n_frames * CODEC_UP_0, CODEC_CH, CODEC_CH);
}

void codec_res_fork(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& main_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& res_stream,
    int n_frames
){
    pref_stream_distributor<float, TOKEN_PARALLEL, CODEC_CH, CODEC_T1>(
        in_stream, main_stream, res_stream, 2, CODEC_CH, n_frames * CODEC_UP_0);
}

void codec_res_conv(   // dilated conv inside the residual block
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& x_stream,
    tapa::istream<float>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int n_frames
){
    pref_Conv1D_fp32xfp32<float, TOKEN_PARALLEL, CODEC_KERNEL, 1, 3, false,
                          CODEC_CH, CODEC_CH, CODEC_T1>(
        x_stream, w_stream, out_stream, n_frames * CODEC_UP_0, CODEC_CH, CODEC_CH);
}

void codec_res_add(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& in_stream,
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& res_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int n_frames
){
    pref_Residual_Layer<float, TOKEN_PARALLEL, CODEC_CH, CODEC_T1>(
        in_stream, res_stream, out_stream, n_frames * CODEC_UP_0);
}

void codec_up1_expander(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& x_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int n_frames
){
    pref_stream_expander<float, TOKEN_PARALLEL, CODEC_UP_1, true, CODEC_CH, CODEC_T1>(
        x_stream, out_stream, n_frames * CODEC_UP_0, CODEC_CH);
}

void codec_up1_conv(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& x_stream,
    tapa::istream<float>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int n_frames
){
    pref_Conv1D_fp32xfp32<float, TOKEN_PARALLEL, CODEC_KERNEL, 1, 1, false,
                          CODEC_CH, CODEC_CH, CODEC_T2>(
        x_stream, w_stream, out_stream, n_frames * CODEC_UP_0 * CODEC_UP_1, CODEC_CH, CODEC_CH);
}

void codec_conv_out(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& x_stream,
    tapa::istream<float>& w_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int n_frames
){
    pref_Conv1D_fp32xfp32<float, TOKEN_PARALLEL, CODEC_KERNEL, 1, 1, false,
                          CODEC_CH, 1, CODEC_T2>(
        x_stream, w_stream, out_stream, n_frames * CODEC_UP_0 * CODEC_UP_1, CODEC_CH, 1);
}

void codec_tanh(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& x_stream,
    tapa::ostream<hls::vector<float, TOKEN_PARALLEL>>& out_stream,
    int n_frames
){
    pref_Tanh<float, TOKEN_PARALLEL, 1, CODEC_T2>(
        x_stream, out_stream, n_frames * CODEC_UP_0 * CODEC_UP_1, 1);
}

void codec_wave_drainer(
    tapa::istream<hls::vector<float, TOKEN_PARALLEL>>& wave_stream,
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> codec_io_mmap,
    int n_frames
){
    // waveform lands in region 1 = after the embedding region
    pref_output_drainer<float, TOKEN_PARALLEL, 1, CODEC_T2>(
        wave_stream, codec_io_mmap, 0, n_frames * CODEC_UP_0 * CODEC_UP_1, 1,
        MAX_CODEC_FRAMES/TOKEN_PARALLEL * CODEC_EMB_DIM);
}

void Magpie_Codec_Decoder(
    tapa::mmap<hls::vector<float, TOKEN_PARALLEL>> codec_io_mmap,
    tapa::mmap<float> w_codec_mmap,     // regions: conv_in | up0 | res | up1 | conv_out
    tapa::mmap<float> alpha_mmap,       // snake alpha slots 0..2
    int n_frames
){
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> x_emb("cd_x_emb");
    tapa::stream<float, 64> w_in("cd_w_in"), w_up0("cd_w_up0"), w_res("cd_w_res"), w_up1("cd_w_up1"), w_out("cd_w_out");
    tapa::stream<float, 64> alpha0("cd_alpha0"), alpha1("cd_alpha1"), alpha2("cd_alpha2");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> conv_in_out("cd_conv_in_out"), snake0_out("cd_snake0_out");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> up0_stuffed("cd_up0_stuffed"), up0_out("cd_up0_out"), snake1_out("cd_snake1_out");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> res_main("cd_res_main");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 8*CODEC_CH> res_skip("cd_res_skip");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> res_conv_out("cd_res_conv_out"), res_out("cd_res_out"), snake2_out("cd_snake2_out");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> up1_stuffed("cd_up1_stuffed"), up1_out("cd_up1_out");
    tapa::stream<hls::vector<float, TOKEN_PARALLEL>, 64> wave_raw("cd_wave_raw"), wave("cd_wave");

    tapa::task()
        .invoke(codec_input_loader, codec_io_mmap, x_emb, n_frames)
        .invoke(codec_weight_loader, w_codec_mmap, w_in, CODEC_W0_SIZE, 0)
        .invoke(codec_conv_in, x_emb, w_in, conv_in_out, n_frames)
        .invoke(codec_alpha_loader, alpha_mmap, alpha0, 0)
        .invoke(codec_snake, conv_in_out, alpha0, snake0_out, n_frames)
        // ConvTranspose1D stage 0 in its two-task form
        .invoke(codec_up0_expander, snake0_out, up0_stuffed, n_frames)
        .invoke(codec_weight_loader, w_codec_mmap, w_up0, CODEC_WCC_SIZE, CODEC_W0_SIZE)
        .invoke(codec_up0_conv, up0_stuffed, w_up0, up0_out, n_frames)
        .invoke(codec_alpha_loader, alpha_mmap, alpha1, 1)
        .invoke(codec_snake, up0_out, alpha1, snake1_out, n_frames * CODEC_UP_0)
        // dilated residual block
        .invoke(codec_res_fork, snake1_out, res_main, res_skip, n_frames)
        .invoke(codec_weight_loader, w_codec_mmap, w_res, CODEC_WCC_SIZE, CODEC_W0_SIZE + CODEC_WCC_SIZE)
        .invoke(codec_res_conv, res_main, w_res, res_conv_out, n_frames)
        .invoke(codec_res_add, res_conv_out, res_skip, res_out, n_frames)
        .invoke(codec_alpha_loader, alpha_mmap, alpha2, 2)
        .invoke(codec_snake, res_out, alpha2, snake2_out, n_frames * CODEC_UP_0)
        // ConvTranspose1D stage 1
        .invoke(codec_up1_expander, snake2_out, up1_stuffed, n_frames)
        .invoke(codec_weight_loader, w_codec_mmap, w_up1, CODEC_WCC_SIZE, CODEC_W0_SIZE + 2*CODEC_WCC_SIZE)
        .invoke(codec_up1_conv, up1_stuffed, w_up1, up1_out, n_frames)
        // output projection to mono waveform
        .invoke(codec_weight_loader, w_codec_mmap, w_out, CODEC_WOUT_SIZE, CODEC_W0_SIZE + 3*CODEC_WCC_SIZE)
        .invoke(codec_conv_out, up1_out, w_out, wave_raw, n_frames)
        .invoke(codec_tanh, wave_raw, wave, n_frames)
        .invoke(codec_wave_drainer, wave, codec_io_mmap, n_frames)
    ;
}

#endif
