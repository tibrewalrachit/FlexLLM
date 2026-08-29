#ifndef _CONVTRANSPOSE1D_H_
#define _CONVTRANSPOSE1D_H_
#include "config.h"
#include "Streaming_Cache.h"
#include "Conv1D.h"

// Transposed 1-D convolution for the audio-codec decoder's upsampling stages (Magpie /
// HiFi-GAN-style generators).
//
// Implemented as a composite, demonstrating the library's composition philosophy:
//   ConvTranspose1D(stride s, kernel k)  ==  zero-stuff x s (pref_stream_expander)
//                                            followed by Conv1D(stride 1, kernel k, 'same').
// This is mathematically the standard equivalence (up to the padding/cropping convention -
// the reference here uses centered 'same' output of length seq_len * s, matching
// output_padding-free PyTorch ConvTranspose1d with padding = (k - s) / 2 for even k = 2s
// codec configurations; verify the exact crop against the target checkpoint's config).
//
// The composite costs k MACs per *stuffed* sample, s x more than needed.
// TODO(phase-4): polyphase variant - split the kernel into s phase filters of length k/s
// and skip the zeros; same primitive interface, 1/s the MACs.
//
// NOTE: as a two-task pipeline, invoke the two stages as separate tasks in the project
// task graph with an intermediate stream (preferred, keeps them floorplannable), or call
// this single-task wrapper for csim convenience / unit testing.

template <typename T, int io_parallel, int kernel, int stride,
          int max_ch_in = HIDDEN_DIM, int max_ch_out = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_ConvT1D_fp32xfp32(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::istream<T>& weight_stream,   // pref_conv1d_weight_loader_fp32 layout: [co][ci][k] + [co] bias
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,         // input frame count; output frame count = seq_len * stride
    int ch_in = max_ch_in,
    int ch_out = max_ch_out
){
    // csim-ONLY convenience wrapper: the two stages run back to back in one task, so the
    // intermediate stream must hold the entire stuffed sequence. In a synthesized project
    // graph, invoke the two stages as separate tasks with a shallow stream instead.
    tapa::stream<hls::vector<T, io_parallel>, (max_seq_len * stride / io_parallel) * max_ch_in>
        stuffed_stream("convt1d_stuffed");
    pref_stream_expander<T, io_parallel, stride, /*zero_stuff=*/true, max_ch_in, max_seq_len>(
        input_stream, stuffed_stream, seq_len, ch_in);
    pref_Conv1D_fp32xfp32<T, io_parallel, kernel, /*stride=*/1, /*dilation=*/1, /*causal=*/false,
                          max_ch_in, max_ch_out, max_seq_len * stride>(
        stuffed_stream, weight_stream, output_stream, seq_len * stride, ch_in, ch_out);
}

#endif
