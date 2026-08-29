#ifndef _LINEAR_FP32_REF_H_
#define _LINEAR_FP32_REF_H_
#include "config.h"
#include "PE.h"
#include "Linear_Layer.h"

// fp32 reference GEMM wrappers - the bring-up companions of MHA_fp32.h.
//
// pref_Linear_Layer_fp32xfp32 (Linear_Layer.h) is the production fp32 path: it drives the
// DSP-PACKED float systolic array (2 floats per ap_uint<64> word). These _ref variants
// keep the exact same stream contracts but drive the UNPACKED engines / plain MAC loops,
// so a new model can be brought up and unit-tested (including on hosts without the Vitis
// toolchain, via tools/sim_stubs) before switching each call site to the packed or W4A4
// engines. Swap is one function name per call site.

// ---------------------------------------------------------------- prefill GEMM (unpacked systolic)
// Same contract as pref_Linear_Layer_fp32xfp32: weights arrive from pref_weight_loader,
// re-streamed per io block; output = ceil(out/wp) blocks x wp channels per io block
// (pad/discard downstream when wp does not divide out - same as the production path).

template <int io_parallel, int weight_parallel, int max_input_dim = HIDDEN_DIM, int max_output_dim = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_Linear_Layer_fp32xfp32_ref(
    tapa::istream<hls::vector<float, io_parallel>>& input_seq,
    tapa::istream<hls::vector<float, weight_parallel>>& weight_loader,
    tapa::ostream<hls::vector<float, io_parallel>>& output_seq,
    int seq_len = max_seq_len,
    int input_hidden_dim = max_input_dim,
    int output_hidden_dim = max_output_dim
){
    hls::vector<float, io_parallel> A[max_input_dim];
    #pragma HLS bind_storage variable=A type=ram_2p impl=uram

    hls::stream<hls::vector<float, io_parallel>> block_A_loader;
    #pragma HLS BIND_STORAGE variable=block_A_loader type=fifo impl=srl
    hls::stream<hls::vector<float, weight_parallel>> block_B_loader;
    #pragma HLS BIND_STORAGE variable=block_B_loader type=fifo impl=srl
    hls::stream<hls::vector<float, io_parallel>> block_C_drainer;
    #pragma HLS BIND_STORAGE variable=block_C_drainer type=fifo impl=srl

    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        in_buf_loop: for (int k = 0; k < input_hidden_dim; k++) {
        #pragma HLS pipeline II=1
            A[k] = input_seq.read();
        }

        weight_block_loop: for(int N = 0; N < ((output_hidden_dim + weight_parallel - 1)/weight_parallel); N++){
        #pragma HLS DATAFLOW
            init_block_AB: for(int k = 0; k < input_hidden_dim; k++){
            #pragma HLS PIPELINE II=1
                block_A_loader.write(A[k]);
                block_B_loader.write(weight_loader.read());
            }

            systolic_array_fp32xfp32_2D<io_parallel, weight_parallel>(
                block_A_loader, block_B_loader, block_C_drainer, input_hidden_dim
            );

            drain_loop: for (int n = 0; n < weight_parallel; n++) {
            #pragma HLS pipeline II=1
                output_seq.write(block_C_drainer.read());
            }
        }
    }
}

// ---------------------------------------------------------------- decode GEMM (naive MAC)
// Single-token GEMM: input vector arrives as input_dim/block_parallel packs (channel
// order), weights from dec_weight_loader<float, 1, weight_parallel> ([out/wp][in] packs),
// output leaves as out_dim/weight_parallel packs of vec<weight_parallel> in channel order.
// Choose weight_parallel == block_parallel to keep one pack width through the graph.

template <int block_parallel, int weight_parallel, int max_input_dim = HIDDEN_DIM, int max_output_dim = HIDDEN_DIM>
void dec_Linear_Layer_fp32xfp32_ref(
    tapa::istream<hls::vector<float, block_parallel>>& input_seq,
    tapa::istream<hls::vector<float, weight_parallel>>& weight_loader,
    tapa::ostream<hls::vector<float, weight_parallel>>& output_seq,
    int input_hidden_dim = max_input_dim,
    int output_hidden_dim = max_output_dim
){
    float A[max_input_dim];
    #pragma HLS bind_storage variable=A type=ram_2p impl=uram

    in_buf_loop: for (int k = 0; k < input_hidden_dim/block_parallel; k++) {
    #pragma HLS pipeline II=1
        hls::vector<float, block_parallel> A_pack = input_seq.read();
        for (int i = 0; i < block_parallel; i++) {
            A[k * block_parallel + i] = A_pack[i];
        }
    }

    weight_block_loop: for(int N = 0; N < output_hidden_dim/weight_parallel; N++){
    #pragma HLS loop_tripcount min=1 max=max_output_dim/weight_parallel
        float acc[weight_parallel];
        #pragma HLS ARRAY_PARTITION variable=acc complete
        init_acc_loop: for (int j = 0; j < weight_parallel; j++) {
        #pragma HLS unroll
            acc[j] = 0;
        }
        mac_loop: for(int k = 0; k < input_hidden_dim; k++){
        #pragma HLS loop_tripcount min=1 max=max_input_dim
        #pragma HLS PIPELINE II=4
            hls::vector<float, weight_parallel> w_pack = weight_loader.read();
            for (int j = 0; j < weight_parallel; j++) {
                acc[j] += A[k] * w_pack[j];
            }
        }
        hls::vector<float, weight_parallel> out_pack;
        for (int j = 0; j < weight_parallel; j++) {
            out_pack[j] = acc[j];
        }
        output_seq.write(out_pack);
    }
}

#endif
