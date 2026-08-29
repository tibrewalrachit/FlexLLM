#ifndef _STREAMING_CACHE_H_
#define _STREAMING_CACHE_H_
#include "config.h"

#ifndef CONV_KERNEL
#define CONV_KERNEL 9
#endif

// Streaming-rate and streaming-state utilities for the speech extension.
//
//   - pref_stream_expander:   zero-stuff (or repeat) upsampling by an integer factor.
//                             Zero-stuff + Conv1D = ConvTranspose1D (see ConvTranspose1D.h);
//                             repeat mode is a fixed-rate length regulator.
//   - pref_stream_compressor: keep-every-Nth downsampling (stride at a stage boundary,
//                             e.g. after subsampling convs).
//   - pref_ring_state_cache_manager_template: HBM-resident left-context ring for chunked
//                             streaming inference (documented stub).
//
// Both rate changers keep the library's frame(token)-major layout: expansion/compression
// happens along the time axis (lanes+blocks), channel count unchanged. Rates must divide
// io_parallel-blocked lengths evenly; pad upstream with pref_io_padding (data_io.h) when
// they do not.

// ---------------------------------------------------------------- expander (time upsampling x factor)
// For each input frame f, emits `factor` output frames: the frame itself at phase 0, then
// (factor-1) zero frames (zero_stuff=true, ConvTranspose1D) or repeats (zero_stuff=false,
// naive length regulation). Implemented tile-wise per input block: reads one block of
// io_parallel frames x ch, writes `factor` blocks.

template <typename T, int io_parallel, int factor, bool zero_stuff = true,
          int max_ch = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_stream_expander(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,   // input frame count; output frame count = seq_len * factor
    int ch = max_ch
){
    T A[io_parallel][max_ch];
    #pragma HLS ARRAY_PARTITION variable=A dim=1 complete

    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        in_ch_loop: for (int c = 0; c < ch; c++) {
        #pragma HLS loop_tripcount min=1 max=max_ch
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> in_pack = input_stream.read();
            for(int i = 0; i < io_parallel; i++){
                A[i][c] = in_pack[i];
            }
        }
        // Output frames g = 0 .. io_parallel*factor - 1 of this block:
        // g corresponds to input lane g/factor, phase g%factor.
        out_block_loop: for (int G = 0; G < factor; G++){
            out_ch_loop: for (int c = 0; c < ch; c++) {
            #pragma HLS loop_tripcount min=1 max=max_ch
            #pragma HLS pipeline II=1
                hls::vector<T, io_parallel> out_pack;
                for(int i = 0; i < io_parallel; i++){
                    int g = G * io_parallel + i;
                    int lane = g / factor;
                    int phase = g % factor;
                    if (phase == 0 || !zero_stuff) {
                        out_pack[i] = A[lane][c];
                    }
                    else {
                        out_pack[i] = 0;
                    }
                }
                output_stream.write(out_pack);
            }
        }
    }
}

// ---------------------------------------------------------------- compressor (time downsampling x factor)
// Keeps frames with f % factor == 0. Reads `factor` input blocks per output block.

template <typename T, int io_parallel, int factor,
          int max_ch = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_stream_compressor(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,   // input frame count; output frame count = seq_len / factor
    int ch = max_ch
){
    T A[io_parallel][max_ch];
    #pragma HLS ARRAY_PARTITION variable=A dim=1 complete

    out_block_loop: for (int M = 0; M < seq_len/factor/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        in_block_loop: for (int G = 0; G < factor; G++){
            in_ch_loop: for (int c = 0; c < ch; c++) {
            #pragma HLS loop_tripcount min=1 max=max_ch
            #pragma HLS pipeline II=1
                hls::vector<T, io_parallel> in_pack = input_stream.read();
                for(int i = 0; i < io_parallel; i++){
                    int g = G * io_parallel + i;        // frame index within the factor-group
                    if (g % factor == 0) {
                        A[g / factor][c] = in_pack[i];
                    }
                }
            }
        }
        out_ch_loop: for (int c = 0; c < ch; c++) {
        #pragma HLS loop_tripcount min=1 max=max_ch
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> out_pack;
            for(int i = 0; i < io_parallel; i++){
                out_pack[i] = A[i][c];
            }
            output_stream.write(out_pack);
        }
    }
}

// ---------------------------------------------------------------- streaming left-context ring (stub)
// Contract (phase-5, cache-aware streaming Conformer):
//   Per chunk invocation, for one layer's streaming state (attention left-context K/V or
//   DWConv left-context frames):
//     1. replay the stored left context (ctx_len frames x state_dim) from the HBM ring
//        onto state_out_stream,
//     2. absorb this chunk's tail (ctx_len newest frames) from state_in_stream and store
//        it as the next chunk's left context at the same ring slot.
//   Ring layout: state_mmap[(block_id * num_layers_states + state_id) * ctx_len * state_dim ...].
//   The generalization of dec_K_cache_manager_template's store/replay split to arbitrary
//   per-layer streaming state; pairs with MASK_CHUNK_BAND (Attention_Mask.h) and
//   dec_DWConv1D_step_fp32 (Conv1D.h).
// TODO(phase-5): implement; until then this stub replays zeros and drains the input so a
// chunked graph runs shape-correct in csim.

template <typename T, int io_parallel, int max_ctx_len = CONV_KERNEL, int max_state_dim = HIDDEN_DIM>
void pref_ring_state_cache_manager_template(
    tapa::mmap<hls::vector<T, io_parallel>> state_mmap,
    tapa::istream<hls::vector<T, io_parallel>>& state_in_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& state_out_stream,
    int block_id,
    int ctx_len = max_ctx_len,
    int state_dim = max_state_dim
){
    // Shape-correct stub: emit ctx_len*state_dim zero packs, absorb ctx_len*state_dim packs.
    replay_loop: for (int n = 0; n < ctx_len * state_dim / io_parallel; n++) {
    #pragma HLS loop_tripcount min=1 max=max_ctx_len*max_state_dim/io_parallel
    #pragma HLS pipeline II=1
        hls::vector<T, io_parallel> zero_pack;
        for(int i = 0; i < io_parallel; i++){
            zero_pack[i] = 0;
        }
        state_out_stream.write(zero_pack);
    }
    absorb_loop: for (int n = 0; n < ctx_len * state_dim / io_parallel; n++) {
    #pragma HLS loop_tripcount min=1 max=max_ctx_len*max_state_dim/io_parallel
    #pragma HLS pipeline II=1
        hls::vector<T, io_parallel> in_pack = state_in_stream.read();
        state_mmap[block_id * (max_ctx_len * max_state_dim / io_parallel) + n] = in_pack;
    }
}

#endif
