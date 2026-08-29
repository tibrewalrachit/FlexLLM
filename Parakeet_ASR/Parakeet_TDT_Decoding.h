#ifndef _PARAKEET_TDT_DECODING_H_
#define _PARAKEET_TDT_DECODING_H_

#include "config_u280.h"
#include "data_io.h"
#include "Linear_fp32_ref.h"
#include "LSTM.h"
#include "Activations.h"
#include "Decode_Control.h"

// ============================================================================
// Parakeet TDT (Token-and-Duration Transducer) greedy decoding - phase-2 STUB.
//
// Target dataflow (per emitted symbol; the controller decides frame advances):
//
//   tdt_greedy_controller_template ---- frame_request ----> [host / enc reader]
//        ^        |                                              |
//        |        +-- token id ------ dec_Embedding_Layer        v
//        |                                 |            enc[f] (HIDDEN, from io_mmap
//        |                                 v                     region L+1)
//        |    [x_t ++ h_{t-1}] -> dec_Linear_Layer (4*PRED_HIDDEN gates)
//        |                                 |     (reuses the library GEMM + its
//        |                                 v      weight loaders - LSTM.h note)
//        |                          dec_LSTM_Gates  <-> dec_lstm_state_buffer
//        |                                 |
//        |                                 v
//        |    joint: dec_Linear(enc[f] -> J) + dec_Linear(h_t -> J) -> add
//        |           -> dec_ReLU -> vocab head (VOCAB_SIZE) + duration head
//        |              (TDT_DURATIONS) - all dec_Linear_Layer_fp32xfp32_ref
//        |                                 |
//        +---- vocab argmax + duration argmax
//
// Contract fixed now (Decode_Control.h): the controller's loop is bounded by
// enc_len * MAX_SYMBOLS_PER_FRAME and every variable-length output carries a
// count side-stream. The kernel below wires ONLY the controller + drainer so
// the graph is invocable end-to-end today; the pred-net/joint tasks land in
// phase-2 by filling in the stubs (module signatures already exist).
// ============================================================================

// token_mmap layout: [0] = emitted symbol count, [1..count] = token ids.
void tdt_token_drainer(
    tapa::istream<int>& frame_request_stream,
    tapa::istream<int>& token_stream,
    tapa::istream<int>& count_stream,
    tapa::mmap<int> token_mmap
){
    // Drain frame requests until the controller signals done (-1).
    int req = frame_request_stream.read();
    request_drain_loop: while (req != -1) {
    #pragma HLS loop_tripcount min=1 max=MAX_PRE_SEQ_LEN*MAX_SYMBOLS_PER_FRAME
        req = frame_request_stream.read();
    }
    int count = count_stream.read();
    token_mmap[0] = count;
    token_write_loop: for (int t = 0; t < count; t++) {
    #pragma HLS loop_tripcount min=0 max=MAX_DEC_SEQ_LEN
    #pragma HLS pipeline II=1
        token_mmap[1 + t] = token_stream.read();
    }
}

void tdt_controller(
    tapa::istream<int>& vocab_argmax_stream,
    tapa::istream<int>& duration_argmax_stream,
    tapa::ostream<int>& frame_request_stream,
    tapa::ostream<int>& token_stream,
    tapa::ostream<int>& count_stream,
    int enc_len
){
    tdt_greedy_controller_template<MAX_PRE_SEQ_LEN, MAX_SYMBOLS_PER_FRAME>(
        vocab_argmax_stream, duration_argmax_stream, frame_request_stream,
        token_stream, count_stream, enc_len, CTC_BLANK_ID);
}

void Parakeet_TDT_Decoding(
    tapa::mmap<int> token_mmap,
    int enc_len
){
    tapa::stream<int, 16> vocab_argmax("tdt_vocab_argmax");       // phase-2: from joint vocab head
    tapa::stream<int, 16> duration_argmax("tdt_duration_argmax"); // phase-2: from joint duration head
    tapa::stream<int, 16> frame_request("tdt_frame_request");
    tapa::stream<int, MAX_DEC_SEQ_LEN> tokens("tdt_tokens");
    tapa::stream<int, 4> count("tdt_count");

    tapa::task()
        .invoke(tdt_controller, vocab_argmax, duration_argmax, frame_request, tokens, count, enc_len)
        .invoke(tdt_token_drainer, frame_request, tokens, count, token_mmap)
    ;
}

#endif
