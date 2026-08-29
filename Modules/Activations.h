#ifndef _ACTIVATIONS_H_
#define _ACTIVATIONS_H_
#include "config.h"

// Elementwise activation modules for the speech extension (Parakeet / Magpie / audio codec).
// Follows the Swish.h pattern: pref_* streams a [seq_len x io_hidden_dim] tile block,
// dec_* streams a single token of io_hidden_dim split across block_parallel lanes.
// Swish/SiLU itself lives in Swish.h; the multiplicative gate lives in Linear_Layer.h
// (pref_Gate_Layer_fp32xfp32 / dec_Gate_Layer_fp32xfp32).

// ---------------------------------------------------------------- Sigmoid

template <typename T, int io_parallel, int max_hidden_dim = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_Sigmoid(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int io_hidden_dim = max_hidden_dim
){
    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        in_buf_loop: for (int k = 0; k < io_hidden_dim; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> temp_pack = input_stream.read();
            hls::vector<T, io_parallel> out_pack;
            for(int i = 0; i < io_parallel; i++){
                out_pack[i] = 1 / (1 + exp(-temp_pack[i]));
            }
            output_stream.write(out_pack);
        }
    }
}

template <typename T, int block_parallel, int max_hidden_dim = HIDDEN_DIM>
void dec_Sigmoid(
    tapa::istream<hls::vector<T, block_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, block_parallel>>& output_stream,
    int io_hidden_dim = max_hidden_dim
){
    in_buf_loop: for (int k = 0; k < io_hidden_dim/block_parallel; k++) {
    #pragma HLS pipeline II=1
        hls::vector<T, block_parallel> temp_pack = input_stream.read();
        hls::vector<T, block_parallel> out_pack;
        for(int i = 0; i < block_parallel; i++){
            out_pack[i] = 1 / (1 + exp(-temp_pack[i]));
        }
        output_stream.write(out_pack);
    }
}

// ---------------------------------------------------------------- Tanh

template <typename T, int io_parallel, int max_hidden_dim = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_Tanh(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int io_hidden_dim = max_hidden_dim
){
    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        in_buf_loop: for (int k = 0; k < io_hidden_dim; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> temp_pack = input_stream.read();
            hls::vector<T, io_parallel> out_pack;
            for(int i = 0; i < io_parallel; i++){
                out_pack[i] = tanh(temp_pack[i]);
            }
            output_stream.write(out_pack);
        }
    }
}

template <typename T, int block_parallel, int max_hidden_dim = HIDDEN_DIM>
void dec_Tanh(
    tapa::istream<hls::vector<T, block_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, block_parallel>>& output_stream,
    int io_hidden_dim = max_hidden_dim
){
    in_buf_loop: for (int k = 0; k < io_hidden_dim/block_parallel; k++) {
    #pragma HLS pipeline II=1
        hls::vector<T, block_parallel> temp_pack = input_stream.read();
        hls::vector<T, block_parallel> out_pack;
        for(int i = 0; i < block_parallel; i++){
            out_pack[i] = tanh(temp_pack[i]);
        }
        output_stream.write(out_pack);
    }
}

// ---------------------------------------------------------------- ReLU

template <typename T, int io_parallel, int max_hidden_dim = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_ReLU(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int io_hidden_dim = max_hidden_dim
){
    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        in_buf_loop: for (int k = 0; k < io_hidden_dim; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> temp_pack = input_stream.read();
            hls::vector<T, io_parallel> out_pack;
            for(int i = 0; i < io_parallel; i++){
                out_pack[i] = (temp_pack[i] > 0) ? temp_pack[i] : T(0);
            }
            output_stream.write(out_pack);
        }
    }
}

template <typename T, int block_parallel, int max_hidden_dim = HIDDEN_DIM>
void dec_ReLU(
    tapa::istream<hls::vector<T, block_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, block_parallel>>& output_stream,
    int io_hidden_dim = max_hidden_dim
){
    in_buf_loop: for (int k = 0; k < io_hidden_dim/block_parallel; k++) {
    #pragma HLS pipeline II=1
        hls::vector<T, block_parallel> temp_pack = input_stream.read();
        hls::vector<T, block_parallel> out_pack;
        for(int i = 0; i < block_parallel; i++){
            out_pack[i] = (temp_pack[i] > 0) ? temp_pack[i] : T(0);
        }
        output_stream.write(out_pack);
    }
}

// ---------------------------------------------------------------- LeakyReLU (HiFi-GAN-style codec blocks, alpha ~ 0.1)

template <typename T, int io_parallel, int max_hidden_dim = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_LeakyReLU(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int io_hidden_dim = max_hidden_dim,
    const T alpha = 0.1
){
    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        in_buf_loop: for (int k = 0; k < io_hidden_dim; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> temp_pack = input_stream.read();
            hls::vector<T, io_parallel> out_pack;
            for(int i = 0; i < io_parallel; i++){
                out_pack[i] = (temp_pack[i] > 0) ? temp_pack[i] : T(alpha * temp_pack[i]);
            }
            output_stream.write(out_pack);
        }
    }
}

// ---------------------------------------------------------------- GELU (tanh approximation; Magpie transformer FFN)

template <typename T, int io_parallel, int max_hidden_dim = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_GELU(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int io_hidden_dim = max_hidden_dim
){
    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        in_buf_loop: for (int k = 0; k < io_hidden_dim; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> temp_pack = input_stream.read();
            hls::vector<T, io_parallel> out_pack;
            for(int i = 0; i < io_parallel; i++){
                T x = temp_pack[i];
                T inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
                out_pack[i] = 0.5f * x * (1 + tanh(inner));
            }
            output_stream.write(out_pack);
        }
    }
}

template <typename T, int block_parallel, int max_hidden_dim = HIDDEN_DIM>
void dec_GELU(
    tapa::istream<hls::vector<T, block_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, block_parallel>>& output_stream,
    int io_hidden_dim = max_hidden_dim
){
    in_buf_loop: for (int k = 0; k < io_hidden_dim/block_parallel; k++) {
    #pragma HLS pipeline II=1
        hls::vector<T, block_parallel> temp_pack = input_stream.read();
        hls::vector<T, block_parallel> out_pack;
        for(int i = 0; i < block_parallel; i++){
            T x = temp_pack[i];
            T inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
            out_pack[i] = 0.5f * x * (1 + tanh(inner));
        }
        output_stream.write(out_pack);
    }
}

// ---------------------------------------------------------------- Snake (neural audio codec decoder: x + sin^2(alpha*x)/alpha)
// Per-channel learned alpha arrives on a stream (one T per channel), loaded once per invocation,
// following the gamma/beta loader pattern of LayerNorm.h.
// TODO(phase-4): measure DSP/LUT cost of sin() on U280; consider piecewise-linear approximation.

template <typename T, int io_hidden_dim = HIDDEN_DIM, int decoder_layer_num = DECODER_LAYER_NUM>
void pref_snake_alpha_loader(
    tapa::mmap<T> alpha_mmap,
    tapa::ostream<T>& alpha_stream,
    int block_id
){
    alpha_loop: for(int i = 0; i < io_hidden_dim; i++){
    #pragma HLS pipeline II=1
        T alpha = alpha_mmap[block_id * io_hidden_dim + i];
        alpha_stream.write(alpha);
    }
}

template <typename T, int io_parallel, int max_hidden_dim = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_Snake(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::istream<T>& alpha_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int io_hidden_dim = max_hidden_dim
){
    T alpha[max_hidden_dim];

    alpha_load_loop: for (int k = 0; k < io_hidden_dim; k++) {
    #pragma HLS pipeline II=1
        alpha[k] = alpha_stream.read();
    }

    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        in_buf_loop: for (int k = 0; k < io_hidden_dim; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> temp_pack = input_stream.read();
            hls::vector<T, io_parallel> out_pack;
            for(int i = 0; i < io_parallel; i++){
                T a = alpha[k];
                T s = sin(a * temp_pack[i]);
                out_pack[i] = temp_pack[i] + s * s / a;
            }
            output_stream.write(out_pack);
        }
    }
}

// ---------------------------------------------------------------- Scale_Bias (per-channel affine y = scale*x + bias)
// This is inference-time BatchNorm1d (Conformer conv module) with running stats folded offline:
// scale = gamma / sqrt(var + eps), bias = beta - mean * scale. Also reusable as a windowing
// multiply (Audio_Frontend.h) and any per-channel affine.

template <typename T, int io_hidden_dim = HIDDEN_DIM, int decoder_layer_num = DECODER_LAYER_NUM>
void pref_scale_bias_loader(
    tapa::mmap<hls::vector<T, 2>> scale_bias_mmap,
    tapa::ostream<hls::vector<T, 2>>& scale_bias_stream,
    int block_id
){
    scale_bias_loop: for(int i = 0; i < io_hidden_dim; i++){
    #pragma HLS pipeline II=1
        hls::vector<T, 2> scale_bias = scale_bias_mmap[block_id * io_hidden_dim + i];
        scale_bias_stream.write(scale_bias);
    }
}

template <typename T, int io_parallel, int max_hidden_dim = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_Scale_Bias(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::istream<hls::vector<T, 2>>& scale_bias_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int io_hidden_dim = max_hidden_dim
){
    T scale[max_hidden_dim];
    T bias[max_hidden_dim];

    scale_bias_load_loop: for (int k = 0; k < io_hidden_dim; k++) {
    #pragma HLS pipeline II=1
        hls::vector<T, 2> scale_bias = scale_bias_stream.read();
        scale[k] = scale_bias[0];
        bias[k] = scale_bias[1];
    }

    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        in_buf_loop: for (int k = 0; k < io_hidden_dim; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> temp_pack = input_stream.read();
            hls::vector<T, io_parallel> out_pack;
            for(int i = 0; i < io_parallel; i++){
                out_pack[i] = temp_pack[i] * scale[k] + bias[k];
            }
            output_stream.write(out_pack);
        }
    }
}

// ---------------------------------------------------------------- GLU (Conformer conv module: split channels, a * sigmoid(b))
// Input rows arrive channel-major with 2*io_hidden_dim channels per token block: the value half
// (channels [0, io_hidden_dim)) followed by the gate half ([io_hidden_dim, 2*io_hidden_dim)).
// The value half is buffered on chip (BRAM/URAM cost: io_parallel * max_hidden_dim elements),
// then multiplied by sigmoid(gate) as the gate half streams through.

template <typename T, int io_parallel, int max_hidden_dim = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_GLU(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int io_hidden_dim = max_hidden_dim   // output channel count = half the input channel count
){
    T A[io_parallel][max_hidden_dim];
    #pragma HLS ARRAY_PARTITION variable=A dim=1 complete
    #pragma HLS bind_storage variable=A type=ram_2p impl=uram

    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        value_buf_loop: for (int k = 0; k < io_hidden_dim; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> temp_pack = input_stream.read();
            for(int i = 0; i < io_parallel; i++){
                A[i][k] = temp_pack[i];
            }
        }
        gate_mul_loop: for (int k = 0; k < io_hidden_dim; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> gate_pack = input_stream.read();
            hls::vector<T, io_parallel> out_pack;
            for(int i = 0; i < io_parallel; i++){
                out_pack[i] = A[i][k] / (1 + exp(-gate_pack[i]));
            }
            output_stream.write(out_pack);
        }
    }
}

template <typename T, int block_parallel, int max_hidden_dim = HIDDEN_DIM>
void dec_GLU(
    tapa::istream<hls::vector<T, block_parallel>>& input_stream,
    tapa::ostream<hls::vector<T, block_parallel>>& output_stream,
    int io_hidden_dim = max_hidden_dim
){
    hls::vector<T, block_parallel> A[max_hidden_dim/block_parallel];

    value_buf_loop: for (int k = 0; k < io_hidden_dim/block_parallel; k++) {
    #pragma HLS pipeline II=1
        A[k] = input_stream.read();
    }
    gate_mul_loop: for (int k = 0; k < io_hidden_dim/block_parallel; k++) {
    #pragma HLS pipeline II=1
        hls::vector<T, block_parallel> gate_pack = input_stream.read();
        hls::vector<T, block_parallel> out_pack;
        for(int i = 0; i < block_parallel; i++){
            out_pack[i] = A[k][i] / (1 + exp(-gate_pack[i]));
        }
        output_stream.write(out_pack);
    }
}

#endif
