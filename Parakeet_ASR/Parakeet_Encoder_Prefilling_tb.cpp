// Parakeet encoder skeleton host - stream-accounting csim run.
//
//   tapa g++  : tapa g++ -- Parakeet_Encoder_Prefilling_tb.cpp -o tb -I$FLEXLLM_HOME/Modules -I.
//   stubs     : g++ -std=c++17 -I. -I../Modules -I../tools/sim_stubs \
//                   Parakeet_Encoder_Prefilling_tb.cpp -o tb && ./tb
//
// Runs frontend -> NUM_TB_BLOCKS conformer blocks -> CTC head on random data and asserts
// completion + output-count sanity (the wiring/rate-change check, per the design doc's
// verification gate 3). Numeric parity vs a NeMo export is the phase-1 milestone and needs
// real exported weights (parameters/ download, not in the repo).

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <gflags/gflags.h>

DEFINE_string(bitstream, "", "path to bitstream file, run csim if empty");

#include "Parakeet_Encoder_Prefilling.h"

// Keep the csim run small: 64 subsampled frames, 2 conformer layers.
constexpr int TB_SEQ_LEN = 64;
constexpr int NUM_TB_BLOCKS = 2;

template <int N>
void fill_random(std::vector<hls::vector<float, N>>& v, float scale, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (auto& pack : v)
        for (int i = 0; i < N; i++)
            pack[i] = dist(rng);
}

int main(int argc, char* argv[]) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);

    // io: regions 0 .. DECODER_LAYER_NUM+1
    std::vector<hls::vector<float, TOKEN_PARALLEL>> io_mmap((DECODER_LAYER_NUM + 2) * REGION_SIZE);
    fill_random(io_mmap, 0.5f, 1234);   // region 0 = fake log-mels

    // weights sized for the layers this tb actually runs (block-major layouts)
    std::vector<hls::vector<float, PRE_W_PARALLEL>> w_sub((HIDDEN_DIM/PRE_W_PARALLEL) * SUB_FLAT_DIM);
    std::vector<hls::vector<float, PRE_W_PARALLEL>> w_qkvo(NUM_TB_BLOCKS * 4 * QKVO_W_SIZE);
    std::vector<hls::vector<float, PRE_W_PARALLEL>> w_ffn(NUM_TB_BLOCKS * 4 * FFN_W_SIZE);
    std::vector<hls::vector<float, PRE_W_PARALLEL>> w_convpw(NUM_TB_BLOCKS * 3 * PW2_W_SIZE);
    std::vector<float> w_dw(NUM_TB_BLOCKS * HIDDEN_DIM * (CONV_KERNEL + 1));
    std::vector<hls::vector<float, 2>> w_bn(NUM_TB_BLOCKS * HIDDEN_DIM);
    std::vector<float> gamma(2 * TOTAL_NORM_SLOTS * HIDDEN_DIM);   // gammas then betas
    std::vector<hls::vector<float, PRE_K_PARALLEL>> k_cache(
        (long)DECODER_LAYER_NUM * KV_HEAD_NUM * MAX_PRE_SEQ_LEN/PRE_K_PARALLEL * HEAD_DIM);
    std::vector<hls::vector<float, PRE_V_PARALLEL>> v_cache(
        (long)DECODER_LAYER_NUM * KV_HEAD_NUM * HEAD_DIM/PRE_V_PARALLEL * MAX_PRE_SEQ_LEN);
    std::vector<hls::vector<float, PRE_W_PARALLEL>> w_ctc(
        ((VOCAB_SIZE + PRE_W_PARALLEL - 1)/PRE_W_PARALLEL) * HIDDEN_DIM);
    std::vector<int> tokens(1 + MAX_CTC_TOKENS, -7);

    float wscale = 1.0f / 64.0f;
    fill_random(w_sub, wscale, 1);
    fill_random(w_qkvo, wscale, 2);
    fill_random(w_ffn, wscale, 3);
    fill_random(w_convpw, wscale, 4);
    fill_random(w_bn, 1.0f, 5);
    fill_random(w_ctc, wscale, 6);
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
        for (auto& x : w_dw) x = dist(rng);
        for (int i = 0; i < TOTAL_NORM_SLOTS * HIDDEN_DIM; i++) gamma[i] = 1.0f + dist(rng);
        for (int i = TOTAL_NORM_SLOTS * HIDDEN_DIM; i < (int)gamma.size(); i++) gamma[i] = dist(rng);
    }

    tapa::invoke(Parakeet_Frontend, FLAGS_bitstream,
                 tapa::read_write_mmap<hls::vector<float, TOKEN_PARALLEL>>(io_mmap),
                 tapa::read_only_mmap<hls::vector<float, PRE_W_PARALLEL>>(w_sub),
                 TB_SEQ_LEN);
    printf("[tb] frontend done\n");

    for (int b = 0; b < NUM_TB_BLOCKS; b++) {
        tapa::invoke(Parakeet_Encoder_Block, FLAGS_bitstream,
                     tapa::read_write_mmap<hls::vector<float, TOKEN_PARALLEL>>(io_mmap),
                     tapa::read_only_mmap<hls::vector<float, PRE_W_PARALLEL>>(w_qkvo),
                     tapa::read_only_mmap<hls::vector<float, PRE_W_PARALLEL>>(w_ffn),
                     tapa::read_only_mmap<hls::vector<float, PRE_W_PARALLEL>>(w_convpw),
                     tapa::read_only_mmap<float>(w_dw),
                     tapa::read_only_mmap<hls::vector<float, 2>>(w_bn),
                     tapa::read_only_mmap<float>(gamma),
                     tapa::read_write_mmap<hls::vector<float, PRE_K_PARALLEL>>(k_cache),
                     tapa::read_write_mmap<hls::vector<float, PRE_V_PARALLEL>>(v_cache),
                     TB_SEQ_LEN, b);
        printf("[tb] conformer block %d done\n", b);
    }

    // The CTC head reads region DECODER_LAYER_NUM+1; this tb only ran NUM_TB_BLOCKS
    // layers, so copy the last computed region there.
    std::memcpy(&io_mmap[(long)(DECODER_LAYER_NUM + 1) * REGION_SIZE],
                &io_mmap[(long)(NUM_TB_BLOCKS + 1) * REGION_SIZE],
                (size_t)TB_SEQ_LEN/TOKEN_PARALLEL * HIDDEN_DIM * sizeof(io_mmap[0]));

    tapa::invoke(Parakeet_CTC_Head, FLAGS_bitstream,
                 tapa::read_write_mmap<hls::vector<float, TOKEN_PARALLEL>>(io_mmap),
                 tapa::read_only_mmap<hls::vector<float, PRE_W_PARALLEL>>(w_ctc),
                 tapa::read_write_mmap<int>(tokens),
                 TB_SEQ_LEN);

    int count = tokens[0];
    printf("[tb] CTC head done: %d collapsed tokens from %d frames\n", count, TB_SEQ_LEN);
    if (count < 0 || count > TB_SEQ_LEN) {
        printf("[tb] FAIL: token count out of range\n");
        return 1;
    }
    for (int t = 0; t < count; t++) {
        if (tokens[1 + t] < 0 || tokens[1 + t] >= VOCAB_SIZE || tokens[1 + t] == CTC_BLANK_ID) {
            printf("[tb] FAIL: invalid token id %d at %d\n", tokens[1 + t], t);
            return 1;
        }
    }
    printf("[tb] PASS: stream accounting + CTC output sanity\n");
    return 0;
}
