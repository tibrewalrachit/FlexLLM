#ifndef _DECODE_CONTROL_H_
#define _DECODE_CONTROL_H_
#include "config.h"

// Decode/search control primitives for speech models. Naming follows the hmt_* subsystem
// precedent: ctc_* / tdt_* / maskgit_* prefix instead of pref_/dec_ where the module is a
// mode-independent controller.
//
// Contents:
//   pref_Argmax_Layer            - per-frame argmax over the vocab dim (real body)
//   ctc_greedy_collapse_template - blank/repeat collapse FSM (real body)
//   tdt_greedy_controller_template      - TDT/RNN-T greedy loop (documented stub)
//   dec_MultiCodebook_Sampling_Layer    - per-codebook top-k sampling (documented stub)
//   maskgit_controller_template         - reserved name (phase-5 stub)
// Single-token top-k sampling stays in Logits.h (dec_Logits_Max_K_Layer /
// dec_Sampling_Embedding_Layer) - reuse those for LLM-style decoding.

#ifndef CTC_BLANK_ID
#define CTC_BLANK_ID 1024           // NeMo convention: blank = vocab_size (last id)
#endif
#ifndef MAX_SYMBOLS_PER_FRAME
#define MAX_SYMBOLS_PER_FRAME 4
#endif

// ---------------------------------------------------------------- per-frame argmax (CTC head)
// Streams [seq block][vocab] logits in the library layout (lanes = frames) and emits one
// argmax id per frame, in frame order. The reduction mirrors sort_top_k (Logits.h) with
// top_k = 1, kept scalar per lane.

template <typename T, int io_parallel, int max_logits_num = VOCAB_SIZE, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_Argmax_Layer(
    tapa::istream<hls::vector<T, io_parallel>>& logits_stream,
    tapa::ostream<int>& argmax_idx_stream,
    int seq_len = max_seq_len,
    int logits_num = max_logits_num
){
    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        T max_val[io_parallel];
        int max_idx[io_parallel];
        #pragma HLS ARRAY_PARTITION variable=max_val complete
        #pragma HLS ARRAY_PARTITION variable=max_idx complete

        init_loop: for(int i = 0; i < io_parallel; i++){
        #pragma HLS unroll
            max_val[i] = -1e32;
            max_idx[i] = 0;
        }
        vocab_loop: for (int k = 0; k < logits_num; k++) {
        #pragma HLS loop_tripcount min=1 max=max_logits_num
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> logits_pack = logits_stream.read();
            for(int i = 0; i < io_parallel; i++){
                if(logits_pack[i] > max_val[i]){
                    max_val[i] = logits_pack[i];
                    max_idx[i] = k;
                }
            }
        }
        emit_loop: for(int i = 0; i < io_parallel; i++){
        #pragma HLS pipeline II=1
            argmax_idx_stream.write(max_idx[i]);
        }
    }
}

// ---------------------------------------------------------------- CTC greedy collapse FSM
// Standard CTC greedy decoding: drop blanks, drop repeats (a repeat separated by a blank
// is kept). Consumes exactly seq_len argmax ids; emits at most max_out_tokens ids followed
// by the token count on token_count_stream (count-carrying side stream - the pattern for
// every variable-length output in this library, since TAPA consumers need a known count).

template <int max_seq_len = MAX_PRE_SEQ_LEN>
void ctc_greedy_collapse_template(
    tapa::istream<int>& argmax_idx_stream,
    tapa::ostream<int>& token_stream,
    tapa::ostream<int>& token_count_stream,
    int seq_len = max_seq_len,
    int blank_id = CTC_BLANK_ID,
    int max_out_tokens = max_seq_len
){
    int prev_id = blank_id;
    int count = 0;
    collapse_loop: for (int t = 0; t < seq_len; t++) {
    #pragma HLS loop_tripcount min=1 max=max_seq_len
    #pragma HLS pipeline II=1
        int id = argmax_idx_stream.read();
        if (id != blank_id && id != prev_id && count < max_out_tokens) {
            token_stream.write(id);
            count++;
        }
        prev_id = id;
    }
    token_count_stream.write(count);
}

// ---------------------------------------------------------------- TDT greedy controller (stub)
// Contract (phase-2): Token-and-Duration Transducer greedy decoding.
//   Per encoder frame f (advancing by predicted durations):
//     joint(enc[f], pred_state) -> vocab logits + duration logits (the joint GEMM and the
//     prediction-network LSTM live OUTSIDE this module, wired via the streams below);
//     token  = argmax(vocab logits)  - if != blank, emit and step the prediction network;
//     f     += durations[argmax(duration logits)] (duration 0 allowed at most
//              MAX_SYMBOLS_PER_FRAME consecutive times, then forced +1: bounds the loop).
//   Termination: f >= enc_len. Emits token ids + final count (side stream), plus a
//   step-request stream telling the LSTM/joint subgraph which frame to process next -
//   this is the variable-trip-count control task with bounded max trips
//   (enc_len * MAX_SYMBOLS_PER_FRAME) that TAPA needs.
// TODO(phase-2): implement; shape-correctness of the stub: consumes nothing, emits count 0.

template <int max_enc_len = MAX_PRE_SEQ_LEN, int max_symbols_per_frame = MAX_SYMBOLS_PER_FRAME>
void tdt_greedy_controller_template(
    tapa::istream<int>& vocab_argmax_stream,     // from the joint's vocab head (per step)
    tapa::istream<int>& duration_argmax_stream,  // from the joint's duration head (per step)
    tapa::ostream<int>& frame_request_stream,    // frame index for the next joint evaluation; -1 = done
    tapa::ostream<int>& token_stream,
    tapa::ostream<int>& token_count_stream,
    int enc_len = max_enc_len,
    int blank_id = CTC_BLANK_ID
){
    // ---- STUB: immediately terminates (requests nothing, emits zero tokens). ----
    frame_request_stream.write(-1);
    token_count_stream.write(0);
}

// ---------------------------------------------------------------- multi-codebook sampling (stub)
// Contract (phase-3, Magpie): per generated audio frame, n_codebooks logit vectors of
// codebook_size stream through; for each codebook run top-k multinomial sampling
// (generalizing dec_Logits_Max_K_Layer + dec_Sampling_Embedding_Layer, Logits.h, to
// n_codebooks sequential heads) and emit n_codebooks token ids. The ids loop back into
// dec_MultiCodebook_Embedding_Layer (Embedding.h) for the next frame.
// TODO(phase-3): implement by looping the Logits.h reduction n_codebooks times; per-
// codebook temperature/top-k as runtime args.

template <typename T, int block_parallel, int top_k, int max_codebook_size = 1024, int n_codebooks = 8>
void dec_MultiCodebook_Sampling_Layer(
    tapa::istream<hls::vector<T, block_parallel>>& logits_stream,  // n_codebooks x codebook_size/block_parallel packs
    tapa::ostream<int>& token_idx_stream,                          // n_codebooks ids
    T rand_seed,
    int codebook_size = max_codebook_size
){
    // ---- shape-correct STUB: drains logits, emits id 0 per codebook. ----
    codebook_loop: for (int c = 0; c < n_codebooks; c++){
        drain_loop: for (int k = 0; k < codebook_size/block_parallel; k++) {
        #pragma HLS loop_tripcount min=1 max=max_codebook_size/block_parallel
        #pragma HLS pipeline II=1
            logits_stream.read();
        }
        token_idx_stream.write(0);
    }
}

// ---------------------------------------------------------------- MaskGit controller (reserved)
// Phase-5: iterative parallel decoding for the Magpie local transformer's MaskGit mode
// (mask-predict-commit rounds over the codebook grid). Name reserved so project graphs
// can wire it; no contract fixed yet.

template <int n_codebooks = 8, int max_rounds = 8>
void maskgit_controller_template(
    tapa::istream<int>& sampled_idx_stream,
    tapa::ostream<int>& committed_idx_stream
){
    // ---- STUB: passes one round of n_codebooks ids straight through. ----
    pass_loop: for (int c = 0; c < n_codebooks; c++){
    #pragma HLS pipeline II=1
        committed_idx_stream.write(sampled_idx_stream.read());
    }
}

#endif
