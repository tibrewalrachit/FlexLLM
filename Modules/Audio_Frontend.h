#ifndef _AUDIO_FRONTEND_H_
#define _AUDIO_FRONTEND_H_
#include "config.h"

// On-chip audio feature frontend (phase-5). Phase 1-4 keep log-mel extraction on the HOST,
// exactly as token embeddings arrive precomputed in the Llama projects today: the host
// writes [n_frames x N_MELS] fp32 features to io_mmap and pref_input_loader (data_io.h)
// streams them in.
//
// REUSE MAP for the eventual on-chip pipeline (per 25ms/10ms frame):
//   pre-emphasis        -> trivial elementwise (1-tap IIR), part of the STFT framer
//   window (Hann)       -> pref_Scale_Bias (Activations.h) with the window as 'scale'
//   FFT (N_FFT=512)     -> pref_STFT_r2_template below; the butterfly/shuffle network
//                          scaffolding of FHT.h (omega-network, ping-pong buffer) carries
//                          over, adding complex twiddle factors and a real-input fold
//   |.|^2               -> trivial elementwise
//   mel filterbank      -> pref_Linear_Layer_fp32xfp32 (Linear_Layer.h) with the
//                          [N_MELS x (N_FFT/2+1)] mel matrix as weights - NOT a new module
//   log                 -> pref_Log_Layer below
//   per-feature norm    -> pref_Scale_Bias with precomputed mean/std

#ifndef N_MELS
#define N_MELS 128
#endif
#ifndef N_FFT
#define N_FFT 512
#endif
#ifndef log2_N_FFT
#define log2_N_FFT 9
#endif

// ---------------------------------------------------------------- log compression (real body)

template <typename T, int io_parallel, int max_hidden_dim = N_MELS, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_Log_Layer(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int io_hidden_dim = max_hidden_dim,
    const T eps = 5.960464477539063e-08   // 2^-24, NeMo log_zero_guard default
){
    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        in_buf_loop: for (int k = 0; k < io_hidden_dim; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> temp_pack = input_stream.read();
            hls::vector<T, io_parallel> out_pack;
            for(int i = 0; i < io_parallel; i++){
                out_pack[i] = log(temp_pack[i] + eps);
            }
            output_stream.write(out_pack);
        }
    }
}

// ---------------------------------------------------------------- STFT (stub)
// Contract (phase-5): per audio frame, N_FFT windowed samples in, N_FFT/2+1 power-spectrum
// bins out. Radix-2 DIT over the FHT.h omega-network scaffolding with complex twiddles
// (const table, log2_N_FFT stages), followed by |.|^2. Real-input: either 2-for-1 packing
// or a direct real FFT fold.
// TODO(phase-5): implement; the stub is shape-correct (drains N_FFT, emits N_FFT/2+1 zeros
// per frame block lane).

template <typename T, int io_parallel, int n_fft = N_FFT, int log2_n_fft = log2_N_FFT, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_STFT_r2_template(
    tapa::istream<hls::vector<T, io_parallel>>& frame_stream,     // [frame block][N_FFT] windowed samples
    tapa::ostream<hls::vector<T, io_parallel>>& power_stream,     // [frame block][N_FFT/2+1] power bins
    int seq_len = max_seq_len
){
    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        drain_loop: for (int k = 0; k < n_fft; k++) {
        #pragma HLS pipeline II=1
            frame_stream.read();
        }
        emit_loop: for (int k = 0; k < n_fft/2 + 1; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> zero_pack;
            for(int i = 0; i < io_parallel; i++){
                zero_pack[i] = 0;
            }
            power_stream.write(zero_pack);
        }
    }
}

#endif
