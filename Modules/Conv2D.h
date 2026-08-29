#ifndef _CONV2D_H_
#define _CONV2D_H_
#include "config.h"

// 2-D convolution support for the ASR feature-frontend subsampling stack
// (FastConformer: 3 stages of stride-2 depthwise-separable Conv2D over [time x freq],
// 256 channels, 8x total time reduction).
//
// DESIGN DECISION (see docs/NeMo_Speech_Extension.md): no native Conv2D systolic engine.
// Conv2D is lowered to im2col + the EXISTING systolic GEMM (pref_Linear_Layer_*), reusing
// its weight loaders, quantizers, and PE cells:
//   - im2col adapter: for each output pixel (t_out, f_out), emit the k_h*k_w*ch_in input
//     patch as one "input row"; the GEMM's weight matrix is [ch_out][k_h*k_w*ch_in].
//   - depthwise stage: lower to per-channel pref_DWConv1D over time x a small freq loop,
//     or fold into the same im2col with a block-diagonal weight (document per checkpoint).
// Cost: the patch stream re-reads each input pixel up to k_h*k_w times (on-chip line
// buffer, no extra HBM traffic). Subsampling is a small share of encoder FLOPs; revisit
// with a native engine only if profiling says otherwise.
//
// Patch ordering contract (must match the offline weight repacking):
//   row = (t_out, f_out); patch elements stream as ci-major, then kh, then kw:
//     for ci in [0, ch_in): for kh in [0, k_h): for kw in [0, k_w):
//         x[t_out*stride_t - pad_t + kh][f_out*stride_f - pad_f + kw][ci]
//   out-of-range taps are zero (same-style padding).
//
// TODO(phase-2): implement the line-buffer im2col body below (currently a shape-correct
// zero-fill stub so project graphs run in csim); then instantiate
//   pref_im2col_stream_adapter_template -> pref_quant_layer_fp32_qint -> pref_Linear_Layer_i4xi4
// in the Parakeet subsampling stage.

#ifndef N_MELS
#define N_MELS 128
#endif

// Input layout: frame(time)-major stream of freq x ch_in values per frame block
// (io_parallel frames per block), matching the library convention with
// io_hidden_dim = n_freq * ch_in flattened channel dim.
// Output: for each block of io_parallel output pixels (t_out-major, f_out inner),
// k_h*k_w*ch_in patch values stream through - directly consumable as GEMM input rows.

template <typename T, int io_parallel, int k_h, int k_w, int stride_t, int stride_f,
          int max_ch_in = 1, int max_freq = N_MELS, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_im2col_stream_adapter_template(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& patch_stream,
    int seq_len = max_seq_len,          // input frame (time) count
    int n_freq = max_freq,
    int ch_in = max_ch_in
){
    // ---- shape-correct STUB ----
    // Consumes: (seq_len/io_parallel) blocks x (n_freq*ch_in) packs.
    // Produces: (seq_len/stride_t/io_parallel) blocks x (n_freq/stride_f * k_h*k_w*ch_in) packs.
    // TODO(phase-2): real line-buffer body (k_h row buffers of n_freq*ch_in each).
    in_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        in_pix_loop: for (int k = 0; k < n_freq * ch_in; k++) {
        #pragma HLS loop_tripcount min=1 max=max_freq*max_ch_in
        #pragma HLS pipeline II=1
            input_stream.read();
        }
    }
    out_block_loop: for (int M = 0; M < seq_len/stride_t/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        out_patch_loop: for (int k = 0; k < (n_freq/stride_f) * k_h * k_w * ch_in; k++) {
        #pragma HLS loop_tripcount min=1 max=max_freq*k_h*k_w*max_ch_in
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> zero_pack;
            for(int i = 0; i < io_parallel; i++){
                zero_pack[i] = 0;
            }
            patch_stream.write(zero_pack);
        }
    }
}

#endif
