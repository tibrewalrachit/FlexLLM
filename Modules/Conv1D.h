#ifndef _CONV1D_H_
#define _CONV1D_H_
#include "config.h"

// 1-D convolution modules for the speech extension.
//
// Uses in the target models:
//   - Parakeet/FastConformer conv module: depthwise k=9 (offline: same padding; streaming: causal)
//   - Neural audio codec decoder (Magpie): stacks of dilated residual Conv1D + upsampling
//     (upsampling = pref_stream_expander + Conv1D, see ConvTranspose1D.h)
// Pointwise conv (kernel=1) is NOT here on purpose: it is exactly pref_Linear_Layer_* /
// dec_Linear_Layer_* over the channel dim - reuse those (weights, quant, systolic engines).
//
// Data layout matches the library convention: token(frame)-major stream, i.e. for each block
// of io_parallel consecutive time frames, io_hidden_dim channel values stream through
// (hls::vector lanes = frames). Time therefore advances across lanes and blocks.
//
// Weight stream layout (pref_conv1d_dw_weight_loader_fp32): per channel, kernel taps in
// time order followed by the channel bias -> ch * (kernel + 1) values.
//
// TODO(phase-2): DSP-packed int8 variants (pref_DWConv1D_i8xi8) reusing PE.h cells, and a
// systolic generic Conv1D; measure whether the Conformer conv module ever bottlenecks first
// (it is a small FLOP share next to the attention + FFN GEMMs).

#ifndef CONV_KERNEL
#define CONV_KERNEL 9
#endif

// ---------------------------------------------------------------- depthwise weight loader

template <typename T, int kernel, int max_ch = HIDDEN_DIM, int decoder_layer_num = DECODER_LAYER_NUM>
void pref_conv1d_dw_weight_loader_fp32(
    tapa::mmap<T> weight_mmap,
    tapa::ostream<T>& weight_stream,
    int block_id,
    int ch = max_ch,
    int addr_bias = 0
){
    int bias = addr_bias + block_id * max_ch * (kernel + 1);
    weight_load_loop: for(int i = 0; i < ch * (kernel + 1); i++){
    #pragma HLS loop_tripcount min=1 max=max_ch*(kernel+1)
    #pragma HLS pipeline II=1
        weight_stream.write(weight_mmap[bias + i]);
    }
}

// ---------------------------------------------------------------- streaming causal depthwise Conv1D
// Bounded state: per-channel history of the last (kernel-1)*dilation frames, so the module
// streams block by block without buffering the sequence (left zero padding at t < 0).
// stride is fixed at 1 here (Conformer conv module and codec residual convs are stride-1;
// strided subsampling goes through Conv2D.h / pref_stream_compressor).

template <typename T, int io_parallel, int kernel, int dilation = 1,
          int max_ch = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_DWConv1D_fp32xfp32(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::istream<T>& weight_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int ch = max_ch
){
    static_assert(kernel >= 1, "pref_DWConv1D_fp32xfp32: kernel must be >= 1");
    const int hist_len = (kernel - 1) * dilation;

    T weight[max_ch][kernel];
    T bias[max_ch];
    T history[max_ch][(kernel - 1) * dilation + 1];  // +1 pads the array when kernel == 1

    weight_load_loop: for (int c = 0; c < ch; c++) {
    #pragma HLS loop_tripcount min=1 max=max_ch
        tap_load_loop: for (int j = 0; j < kernel; j++) {
        #pragma HLS pipeline II=1
            weight[c][j] = weight_stream.read();
        }
        bias[c] = weight_stream.read();
        hist_init_loop: for (int h = 0; h < hist_len; h++) {
        #pragma HLS pipeline II=1
            history[c][h] = 0;
        }
    }

    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        ch_loop: for (int c = 0; c < ch; c++) {
        #pragma HLS loop_tripcount min=1 max=max_ch
            hls::vector<T, io_parallel> in_pack = input_stream.read();
            hls::vector<T, io_parallel> out_pack;
            lane_loop: for(int i = 0; i < io_parallel; i++){
                T acc = bias[c];
                tap_loop: for (int j = 0; j < kernel; j++) {
                #pragma HLS unroll
                    int offset = (kernel - 1 - j) * dilation;   // frames into the past
                    int lane = i - offset;
                    T x;
                    if (lane >= 0) {
                        x = in_pack[lane];
                    }
                    else if (M * io_parallel + lane >= 0) {
                        x = history[c][hist_len + lane];        // lane is negative
                    }
                    else {
                        x = 0;                                  // causal left padding
                    }
                    acc += weight[c][j] * x;
                }
                out_pack[i] = acc;
            }
            output_stream.write(out_pack);

            // Slide the per-channel history: keep the last hist_len frames of (history ++ pack).
            hist_update_loop: for (int h = 0; h < hist_len; h++) {
            #pragma HLS pipeline II=1
                int src = h + io_parallel;                      // index into (history ++ pack)
                history[c][h] = (src < hist_len) ? history[c][src] : in_pack[src - hist_len];
            }
        }
    }
}

// ---------------------------------------------------------------- full-tile reference depthwise Conv1D
// Naive-but-correct reference that buffers the whole [ch][seq_len] tile on chip, supporting
// 'same' (non-causal) padding, stride, and dilation - the offline Conformer conv module and
// the CPU-gold comparison target for the streaming variant above.
// Memory cost: max_ch * max_seq_len elements of T (URAM). NOT the deployment path for long
// sequences; TODO(phase-2): replace call sites with the streaming variant + a right-context
// delay line once the streaming 'same' variant lands.

template <typename T, int io_parallel, int kernel, int stride = 1, int dilation = 1, bool causal = false,
          int max_ch = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_DWConv1D_tile_fp32xfp32(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::istream<T>& weight_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int ch = max_ch
){
    T weight[max_ch][kernel];
    T bias[max_ch];
    T A[max_ch][max_seq_len];
    #pragma HLS bind_storage variable=A type=ram_2p impl=uram

    weight_load_loop: for (int c = 0; c < ch; c++) {
    #pragma HLS loop_tripcount min=1 max=max_ch
        tap_load_loop: for (int j = 0; j < kernel; j++) {
        #pragma HLS pipeline II=1
            weight[c][j] = weight_stream.read();
        }
        bias[c] = weight_stream.read();
    }

    in_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        in_ch_loop: for (int c = 0; c < ch; c++) {
        #pragma HLS loop_tripcount min=1 max=max_ch
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> in_pack = input_stream.read();
            for(int i = 0; i < io_parallel; i++){
                A[c][M * io_parallel + i] = in_pack[i];
            }
        }
    }

    // 'same' centers the window (left pad = ((kernel-1)/2)*dilation); causal puts it all left.
    const int left_pad = causal ? (kernel - 1) * dilation : ((kernel - 1) / 2) * dilation;
    int out_seq_len = seq_len / stride;

    out_block_loop: for (int M = 0; M < out_seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        out_ch_loop: for (int c = 0; c < ch; c++) {
        #pragma HLS loop_tripcount min=1 max=max_ch
        #pragma HLS pipeline II=kernel
            hls::vector<T, io_parallel> out_pack;
            for(int i = 0; i < io_parallel; i++){
                int f = (M * io_parallel + i) * stride;
                T acc = bias[c];
                for (int j = 0; j < kernel; j++) {
                    int src = f - left_pad + j * dilation;
                    if (src >= 0 && src < seq_len) {
                        acc += weight[c][j] * A[c][src];
                    }
                }
                out_pack[i] = acc;
            }
            output_stream.write(out_pack);
        }
    }
}

// ---------------------------------------------------------------- generic Conv1D weight loader
// Layout: [co][ci][kernel] taps followed by [co] biases -> co*ci*kernel + co values.

template <typename T, int kernel, int max_ch_in = HIDDEN_DIM, int max_ch_out = HIDDEN_DIM, int decoder_layer_num = DECODER_LAYER_NUM>
void pref_conv1d_weight_loader_fp32(
    tapa::mmap<T> weight_mmap,
    tapa::ostream<T>& weight_stream,
    int block_id,
    int ch_in = max_ch_in,
    int ch_out = max_ch_out,
    int addr_bias = 0
){
    int bias = addr_bias + block_id * (max_ch_out * max_ch_in * kernel + max_ch_out);
    weight_load_loop: for(int i = 0; i < ch_out * ch_in * kernel + ch_out; i++){
    #pragma HLS loop_tripcount min=1 max=max_ch_out*max_ch_in*kernel+max_ch_out
    #pragma HLS pipeline II=1
        weight_stream.write(weight_mmap[bias + i]);
    }
}

// ---------------------------------------------------------------- generic (dense) Conv1D, full-tile reference
// Naive C_in x C_out x kernel MAC loops over an on-chip tile; intended for the audio codec
// decoder's small-channel residual blocks (ch <= a few hundred), not for d_model-sized layers.
// TODO(phase-2): im2col + systolic GEMM variant (mirror Conv2D.h) for large channel counts.

template <typename T, int io_parallel, int kernel, int stride = 1, int dilation = 1, bool causal = false,
          int max_ch_in = HIDDEN_DIM, int max_ch_out = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_Conv1D_fp32xfp32(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::istream<T>& weight_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int ch_in = max_ch_in,
    int ch_out = max_ch_out
){
    T weight[max_ch_out][max_ch_in][kernel];
    #pragma HLS bind_storage variable=weight type=ram_2p impl=uram
    T bias[max_ch_out];
    T A[max_ch_in][max_seq_len];
    #pragma HLS bind_storage variable=A type=ram_2p impl=uram

    weight_load_loop: for (int co = 0; co < ch_out; co++) {
    #pragma HLS loop_tripcount min=1 max=max_ch_out
        for (int ci = 0; ci < ch_in; ci++) {
            for (int j = 0; j < kernel; j++) {
            #pragma HLS pipeline II=1
                weight[co][ci][j] = weight_stream.read();
            }
        }
    }
    bias_load_loop: for (int co = 0; co < ch_out; co++) {
    #pragma HLS pipeline II=1
        bias[co] = weight_stream.read();
    }

    in_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        in_ch_loop: for (int c = 0; c < ch_in; c++) {
        #pragma HLS loop_tripcount min=1 max=max_ch_in
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> in_pack = input_stream.read();
            for(int i = 0; i < io_parallel; i++){
                A[c][M * io_parallel + i] = in_pack[i];
            }
        }
    }

    const int left_pad = causal ? (kernel - 1) * dilation : ((kernel - 1) / 2) * dilation;
    int out_seq_len = seq_len / stride;

    out_block_loop: for (int M = 0; M < out_seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        out_ch_loop: for (int co = 0; co < ch_out; co++) {
        #pragma HLS loop_tripcount min=1 max=max_ch_out
            hls::vector<T, io_parallel> out_pack;
            lane_loop: for(int i = 0; i < io_parallel; i++){
                int f = (M * io_parallel + i) * stride;
                T acc = bias[co];
                ci_loop: for (int ci = 0; ci < ch_in; ci++) {
                #pragma HLS loop_tripcount min=1 max=max_ch_in
                #pragma HLS pipeline II=kernel
                    for (int j = 0; j < kernel; j++) {
                        int src = f - left_pad + j * dilation;
                        if (src >= 0 && src < seq_len) {
                            acc += weight[co][ci][j] * A[ci][src];
                        }
                    }
                }
                out_pack[i] = acc;
            }
            output_stream.write(out_pack);
        }
    }
}

// ---------------------------------------------------------------- decode-side depthwise step
// One time frame per invocation for streaming/autoregressive graphs. The (kernel-1)*dilation
// left-context frames arrive on state_in_stream and the updated context leaves on
// state_out_stream (ring storage is owned by a Streaming_Cache.h manager, mirroring how the
// KV cache managers own attention state). Channel-blocked layout like every dec_* module.

template <typename T, int block_parallel, int kernel, int dilation = 1, int max_ch = HIDDEN_DIM>
void dec_DWConv1D_step_fp32(
    tapa::istream<hls::vector<T, block_parallel>>& input_stream,      // ch/block_parallel packs
    tapa::istream<T>& weight_stream,                                  // ch*(kernel+1), per step
    tapa::istream<hls::vector<T, block_parallel>>& state_in_stream,   // (kernel-1)*dilation frames x ch packs
    tapa::ostream<hls::vector<T, block_parallel>>& state_out_stream,
    tapa::ostream<hls::vector<T, block_parallel>>& output_stream,
    int ch = max_ch
){
    const int hist_len = (kernel - 1) * dilation;
    T history[(kernel - 1) * dilation + 1][max_ch];

    state_load_loop: for (int h = 0; h < hist_len; h++) {
        for (int k = 0; k < ch/block_parallel; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, block_parallel> state_pack = state_in_stream.read();
            for(int i = 0; i < block_parallel; i++){
                history[h][k * block_parallel + i] = state_pack[i];
            }
        }
    }

    T current[max_ch];

    ch_block_loop: for (int k = 0; k < ch/block_parallel; k++) {
    #pragma HLS loop_tripcount min=1 max=max_ch/block_parallel
        hls::vector<T, block_parallel> in_pack = input_stream.read();
        hls::vector<T, block_parallel> out_pack;
        lane_loop: for(int i = 0; i < block_parallel; i++){
            int c = k * block_parallel + i;
            current[c] = in_pack[i];
            T w_tap[kernel];
            tap_read_loop: for (int j = 0; j < kernel; j++) {
                w_tap[j] = weight_stream.read();
            }
            T acc = weight_stream.read();   // per-channel bias follows the taps
            tap_loop: for (int j = 0; j < kernel; j++) {
            #pragma HLS unroll
                int offset = (kernel - 1 - j) * dilation;
                T x = (offset == 0) ? in_pack[i] : history[hist_len - offset][c];
                acc += w_tap[j] * x;
            }
            out_pack[i] = acc;
        }
        output_stream.write(out_pack);
    }

    // Emit the updated context: drop the oldest frame, append the current one.
    state_store_loop: for (int h = 1; h < hist_len + 1; h++) {
        for (int k = 0; k < ch/block_parallel; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, block_parallel> state_pack;
            for(int i = 0; i < block_parallel; i++){
                int c = k * block_parallel + i;
                state_pack[i] = (h < hist_len) ? history[h][c] : current[c];
            }
            state_out_stream.write(state_pack);
        }
    }
}

#endif
