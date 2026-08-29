#ifndef _LSTM_H_
#define _LSTM_H_
#include "config.h"

// LSTM support for the Parakeet TDT/RNN-T prediction network (1-2 LSTM layers).
//
// COMPOSITION DECISION: the LSTM cell is NOT one monolithic module. The heavy part - the
// 4-gate projection [i|f|g|o] = W_x x_t + W_h h_{t-1} + b - is exactly a GEMM with output
// dim 4*H over input dim D+H, so it reuses the EXISTING dec_Linear_Layer_fp32xfp32 (or the
// W4A4 path with quant wrappers) with its weight loaders unchanged. This header adds only
// what is genuinely new:
//   - dec_LSTM_Gates: the elementwise gate nonlinearities + cell-state update
//   - dec_lstm_state_buffer_template: h/c recirculation between steps
// Cell wiring per step t (project task graph):
//   [x_t ++ h_{t-1}] -> dec_Linear_Layer (out 4H, gate order i,f,g,o - PyTorch convention)
//                    -> dec_LSTM_Gates (consumes c_{t-1}, produces h_t, c_t)
//                    -> dec_lstm_state_buffer (feeds h_t back, holds c_t)
//
// The h/c loop-carried dependence serializes time steps (latency ~ T x cell latency); the
// prediction network is small (H <= 640), so this is acceptable - see the design doc's
// risk section. TODO(phase-2): fuse the two matmuls' partial sums and pipeline gate packs
// as they drain from the systolic array instead of buffering full 4H.

// ---------------------------------------------------------------- gate nonlinearity + state update
// gates_stream carries the 4H pre-activations in gate-major order (all of i, then f, g, o),
// H/block_parallel packs each. c state streams in/out in the same H layout.
//   i = sigmoid(g_i); f = sigmoid(g_f); g = tanh(g_g); o = sigmoid(g_o)
//   c_t = f * c_{t-1} + i * g;  h_t = o * tanh(c_t)

template <typename T, int block_parallel, int max_hidden_dim = HIDDEN_DIM>
void dec_LSTM_Gates(
    tapa::istream<hls::vector<T, block_parallel>>& gates_stream,   // 4 * H/block_parallel packs
    tapa::istream<hls::vector<T, block_parallel>>& c_in_stream,    // H/block_parallel packs
    tapa::ostream<hls::vector<T, block_parallel>>& h_out_stream,   // H/block_parallel packs
    tapa::ostream<hls::vector<T, block_parallel>>& c_out_stream,   // H/block_parallel packs
    int hidden_dim = max_hidden_dim
){
    hls::vector<T, block_parallel> gate_i[max_hidden_dim/block_parallel];
    hls::vector<T, block_parallel> gate_f[max_hidden_dim/block_parallel];
    hls::vector<T, block_parallel> gate_g[max_hidden_dim/block_parallel];

    gate_i_loop: for (int k = 0; k < hidden_dim/block_parallel; k++) {
    #pragma HLS pipeline II=1
        gate_i[k] = gates_stream.read();
    }
    gate_f_loop: for (int k = 0; k < hidden_dim/block_parallel; k++) {
    #pragma HLS pipeline II=1
        gate_f[k] = gates_stream.read();
    }
    gate_g_loop: for (int k = 0; k < hidden_dim/block_parallel; k++) {
    #pragma HLS pipeline II=1
        gate_g[k] = gates_stream.read();
    }
    gate_o_loop: for (int k = 0; k < hidden_dim/block_parallel; k++) {
    #pragma HLS pipeline II=1
        hls::vector<T, block_parallel> g_o = gates_stream.read();
        hls::vector<T, block_parallel> c_prev = c_in_stream.read();
        hls::vector<T, block_parallel> h_pack;
        hls::vector<T, block_parallel> c_pack;
        for(int i = 0; i < block_parallel; i++){
            T i_gate = 1 / (1 + exp(-gate_i[k][i]));
            T f_gate = 1 / (1 + exp(-gate_f[k][i]));
            T g_gate = tanh(gate_g[k][i]);
            T o_gate = 1 / (1 + exp(-g_o[i]));
            T c_new = f_gate * c_prev[i] + i_gate * g_gate;
            c_pack[i] = c_new;
            h_pack[i] = o_gate * tanh(c_new);
        }
        h_out_stream.write(h_pack);
        c_out_stream.write(c_pack);
    }
}

// ---------------------------------------------------------------- h/c state recirculation
// Holds h and c between steps. Per step: replays h_{t-1} (to be concatenated after x_t by a
// dec_stream_merger into the gate GEMM's input) and c_{t-1} (to dec_LSTM_Gates), then absorbs
// h_t / c_t. step_id == 0 replays zero state.
// TODO(phase-2): multi-layer variant indexed by layer_id; HBM spill for many parallel
// hypotheses (beam search).

template <typename T, int block_parallel, int max_hidden_dim = HIDDEN_DIM>
void dec_lstm_state_buffer_template(
    tapa::istream<hls::vector<T, block_parallel>>& h_in_stream,
    tapa::istream<hls::vector<T, block_parallel>>& c_in_stream,
    tapa::ostream<hls::vector<T, block_parallel>>& h_out_stream,
    tapa::ostream<hls::vector<T, block_parallel>>& c_out_stream,
    int step_id,
    int hidden_dim = max_hidden_dim
){
    static hls::vector<T, block_parallel> h_state[max_hidden_dim/block_parallel];
    static hls::vector<T, block_parallel> c_state[max_hidden_dim/block_parallel];

    replay_loop: for (int k = 0; k < hidden_dim/block_parallel; k++) {
    #pragma HLS pipeline II=1
        hls::vector<T, block_parallel> h_pack;
        hls::vector<T, block_parallel> c_pack;
        for(int i = 0; i < block_parallel; i++){
            h_pack[i] = (step_id == 0) ? T(0) : h_state[k][i];
            c_pack[i] = (step_id == 0) ? T(0) : c_state[k][i];
        }
        h_out_stream.write(h_pack);
        c_out_stream.write(c_pack);
    }
    absorb_loop: for (int k = 0; k < hidden_dim/block_parallel; k++) {
    #pragma HLS pipeline II=1
        h_state[k] = h_in_stream.read();
        c_state[k] = c_in_stream.read();
    }
}

#endif
