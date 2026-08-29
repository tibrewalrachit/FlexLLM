#ifndef _EMBEDDING_H_
#define _EMBEDDING_H_
#include "config.h"

// Standalone embedding-table modules for the speech extension.
// Generalizes the fused gather inside dec_Sampling_Embedding_Layer (Logits.h) so that
// text/token embeddings can be looked up without a sampling head in front:
//   - Magpie text encoder: token ids -> embeddings
//   - Magpie AR decoder: per-frame multi-codebook audio-token ids -> summed embedding
//   - Absolute positional-encoding add (Magpie/generic transformer; RoPE stays in RoPE.h)
// Table layout matches Logits.h: row-major [vocab][hidden_dim], each row stored as
// hidden_dim/embed_parallel packs of hls::vector<T, embed_parallel>.

#ifndef N_CODEBOOKS
#define N_CODEBOOKS 8
#endif

// ---------------------------------------------------------------- sequence gather (prefill side)
// Token ids arrive on a stream, one int per sequence position; each id fans out to
// seq-major output: for each block of io_parallel tokens, emits io_hidden_dim packs
// (same [tile][k][lane] order as pref_input_loader expects downstream).

template <typename T, int io_parallel, int embed_parallel, int max_hidden_dim = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_Embedding_Layer(
    tapa::istream<int>& token_idx_stream,
    tapa::mmap<hls::vector<T, embed_parallel>> vocab_lib,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int io_hidden_dim = max_hidden_dim
){
    T A[io_parallel][max_hidden_dim];
    #pragma HLS ARRAY_PARTITION variable=A dim=1 complete
    #pragma HLS bind_storage variable=A type=ram_2p impl=uram

    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        token_gather_loop: for (int i = 0; i < io_parallel; i++){
            int token_idx = token_idx_stream.read();
            int bias = token_idx * io_hidden_dim/embed_parallel;
            embed_read_loop: for (int k = 0; k < io_hidden_dim/embed_parallel; k++){
            #pragma HLS pipeline II=1
                hls::vector<T, embed_parallel> embed_pack = vocab_lib[bias + k];
                for(int e = 0; e < embed_parallel; e++){
                    A[i][k * embed_parallel + e] = embed_pack[e];
                }
            }
        }
        output_loop: for (int k = 0; k < io_hidden_dim; k++){
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> out_pack;
            for(int i = 0; i < io_parallel; i++){
                out_pack[i] = A[i][k];
            }
            output_stream.write(out_pack);
        }
    }
}

// ---------------------------------------------------------------- single-token gather (decode side)

template <typename T, int block_parallel, int max_hidden_dim = HIDDEN_DIM>
void dec_Embedding_Layer(
    tapa::istream<int>& token_idx_stream,
    tapa::mmap<hls::vector<T, block_parallel>> vocab_lib,
    tapa::ostream<hls::vector<T, block_parallel>>& output_stream,
    int io_hidden_dim = max_hidden_dim
){
    int token_idx = token_idx_stream.read();
    int bias = token_idx * io_hidden_dim/block_parallel;
    embed_read_loop: for (int k = 0; k < io_hidden_dim/block_parallel; k++){
    #pragma HLS pipeline II=1
        output_stream.write(vocab_lib[bias + k]);
    }
}

// ---------------------------------------------------------------- multi-codebook gather + sum (Magpie AR decoder)
// One audio frame = n_codebooks token ids (one per codebook). Each codebook has its own
// vocab_size x hidden_dim sub-table stacked in one mmap: codebook c's row v lives at
// (c * vocab_size + v) * hidden_dim/block_parallel. The n_codebooks embeddings are summed
// into a single hidden_dim vector, which is the decoder input for that frame.

template <typename T, int block_parallel, int max_hidden_dim = HIDDEN_DIM, int n_codebooks = N_CODEBOOKS>
void dec_MultiCodebook_Embedding_Layer(
    tapa::istream<int>& token_idx_stream,   // n_codebooks ids per frame
    tapa::mmap<hls::vector<T, block_parallel>> codebook_lib,
    tapa::ostream<hls::vector<T, block_parallel>>& output_stream,
    int io_hidden_dim = max_hidden_dim,
    int vocab_size = VOCAB_SIZE
){
    hls::vector<T, block_parallel> acc[max_hidden_dim/block_parallel];

    init_acc_loop: for (int k = 0; k < io_hidden_dim/block_parallel; k++){
    #pragma HLS pipeline II=1
        hls::vector<T, block_parallel> zero_pack;
        for(int i = 0; i < block_parallel; i++){
            zero_pack[i] = 0;
        }
        acc[k] = zero_pack;
    }

    codebook_loop: for (int c = 0; c < n_codebooks; c++){
        int token_idx = token_idx_stream.read();
        int bias = (c * vocab_size + token_idx) * io_hidden_dim/block_parallel;
        embed_acc_loop: for (int k = 0; k < io_hidden_dim/block_parallel; k++){
        #pragma HLS pipeline II=1
            hls::vector<T, block_parallel> embed_pack = codebook_lib[bias + k];
            hls::vector<T, block_parallel> acc_pack = acc[k];
            for(int i = 0; i < block_parallel; i++){
                acc_pack[i] += embed_pack[i];
            }
            acc[k] = acc_pack;
        }
    }

    output_loop: for (int k = 0; k < io_hidden_dim/block_parallel; k++){
    #pragma HLS pipeline II=1
        output_stream.write(acc[k]);
    }
}

// ---------------------------------------------------------------- absolute positional encoding add
// Adds a precomputed position table (sinusoidal or learned - the host precomputes either,
// following the parameters/RoPE_sin_cos.h precedent of shipping tables, but read from HBM
// at runtime like pref_RoPE_layer_memory) to the embedding stream:
//   out[n][k] = in[n][k] + pos_table[pos_bias + n][k]
// pos_bias supports chunked/incremental calls (decode step t passes pos_bias = t).

template <typename T, int io_parallel, int max_hidden_dim = HIDDEN_DIM, int max_seq_len = MAX_PRE_SEQ_LEN>
void pref_Pos_Encoding_Add(
    tapa::istream<hls::vector<T, io_parallel>>& input_stream,
    tapa::mmap<T> pos_table,
    tapa::ostream<hls::vector<T, io_parallel>>& output_stream,
    int seq_len = max_seq_len,
    int io_hidden_dim = max_hidden_dim,
    int pos_bias = 0
){
    io_block_loop: for (int M = 0; M < seq_len/io_parallel; M++){
    #pragma HLS loop_tripcount min=1 max=max_seq_len/io_parallel
        in_buf_loop: for (int k = 0; k < io_hidden_dim; k++) {
        #pragma HLS pipeline II=1
            hls::vector<T, io_parallel> temp_pack = input_stream.read();
            hls::vector<T, io_parallel> out_pack;
            for(int i = 0; i < io_parallel; i++){
                int pos = pos_bias + M * io_parallel + i;
                out_pack[i] = temp_pack[i] + pos_table[pos * io_hidden_dim + k];
            }
            output_stream.write(out_pack);
        }
    }
}

template <typename T, int block_parallel, int max_hidden_dim = HIDDEN_DIM>
void dec_Pos_Encoding_Add(
    tapa::istream<hls::vector<T, block_parallel>>& input_stream,
    tapa::mmap<hls::vector<T, block_parallel>> pos_table,
    tapa::ostream<hls::vector<T, block_parallel>>& output_stream,
    int io_hidden_dim = max_hidden_dim,
    int pos = 0
){
    int bias = pos * io_hidden_dim/block_parallel;
    in_buf_loop: for (int k = 0; k < io_hidden_dim/block_parallel; k++) {
    #pragma HLS pipeline II=1
        hls::vector<T, block_parallel> temp_pack = input_stream.read();
        hls::vector<T, block_parallel> pos_pack = pos_table[bias + k];
        hls::vector<T, block_parallel> out_pack;
        for(int i = 0; i < block_parallel; i++){
            out_pack[i] = temp_pack[i] + pos_pack[i];
        }
        output_stream.write(out_pack);
    }
}

#endif
