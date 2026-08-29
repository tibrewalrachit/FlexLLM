// Magpie-TTS skeleton host - stream-accounting csim run over the whole pipeline:
// text embed -> encoder block(s) -> cross-KV build -> per-frame AR loop
// (embed -> decoder layer(s) -> sampling) -> codec decoder.
//
//   tapa g++  : tapa g++ -- Magpie_TTS_tb.cpp -o tb -I$FLEXLLM_HOME/Modules -I.
//   stubs     : g++ -std=c++17 -I. -I../Modules -I../tools/sim_stubs Magpie_TTS_tb.cpp -o tb && ./tb

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <gflags/gflags.h>

DEFINE_string(bitstream, "", "path to bitstream file, run csim if empty");

#include "Magpie_Text_Encoder_Prefilling.h"
#include "Magpie_AR_Decoding.h"
#include "Magpie_Codec_Decoder.h"

constexpr int TB_TEXT_LEN = 64;        // padded text length (multiple of CROSS_K_PARALLEL)
constexpr int TB_VALID_LEN = 50;       // real text length (exercises MASK_PADDING)
constexpr int TB_ENC_BLOCKS = 1;
constexpr int TB_DEC_LAYERS = 2;
constexpr int TB_FRAMES = 2;           // AR steps
constexpr int TB_CODEC_FRAMES = 16;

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
    float wscale = 1.0f / 48.0f;

    // ---- text encoder side ----
    std::vector<int> text_tokens(TB_TEXT_LEN);
    for (int n = 0; n < TB_TEXT_LEN; n++) text_tokens[n] = (n * 37) % VOCAB_SIZE;
    std::vector<hls::vector<float, EMBED_PARALLEL>> text_vocab((long)VOCAB_SIZE * HIDDEN_DIM/EMBED_PARALLEL);
    std::vector<float> pos_table((long)MAX_PRE_SEQ_LEN * HIDDEN_DIM);
    std::vector<hls::vector<float, TOKEN_PARALLEL>> io_mmap((ENCODER_LAYER_NUM + 1) * TXT_REGION_SIZE);
    std::vector<hls::vector<float, PRE_W_PARALLEL>> w_enc_qkvo(TB_ENC_BLOCKS * 4 * ENC_QKVO_W_SIZE);
    std::vector<hls::vector<float, PRE_W_PARALLEL>> w_enc_ffn(TB_ENC_BLOCKS * 2 * ENC_FFN_W_SIZE);
    std::vector<float> enc_gamma(2 * ENC_TOTAL_NORM_SLOTS * HIDDEN_DIM, 1.0f);
    std::vector<hls::vector<float, PRE_K_PARALLEL>> enc_k_cache(
        (long)ENCODER_LAYER_NUM * KV_HEAD_NUM * MAX_PRE_SEQ_LEN/PRE_K_PARALLEL * HEAD_DIM);
    std::vector<hls::vector<float, PRE_V_PARALLEL>> enc_v_cache(
        (long)ENCODER_LAYER_NUM * KV_HEAD_NUM * HEAD_DIM/PRE_V_PARALLEL * MAX_PRE_SEQ_LEN);
    fill_random(text_vocab, 0.5f, 11);
    fill_random(w_enc_qkvo, wscale, 12);
    fill_random(w_enc_ffn, wscale, 13);
    for (int i = ENC_TOTAL_NORM_SLOTS * HIDDEN_DIM; i < (int)enc_gamma.size(); i++) enc_gamma[i] = 0.01f;
    {
        std::mt19937 rng(14);
        std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
        for (auto& x : pos_table) x = dist(rng);
    }

    tapa::invoke(Magpie_Text_Embed, FLAGS_bitstream,
                 tapa::read_only_mmap<int>(text_tokens),
                 tapa::read_only_mmap<hls::vector<float, EMBED_PARALLEL>>(text_vocab),
                 tapa::read_only_mmap<float>(pos_table),
                 tapa::read_write_mmap<hls::vector<float, TOKEN_PARALLEL>>(io_mmap),
                 TB_TEXT_LEN);
    printf("[tb] text embed done\n");

    for (int b = 0; b < TB_ENC_BLOCKS; b++) {
        tapa::invoke(Magpie_Text_Encoder_Block, FLAGS_bitstream,
                     tapa::read_write_mmap<hls::vector<float, TOKEN_PARALLEL>>(io_mmap),
                     tapa::read_only_mmap<hls::vector<float, PRE_W_PARALLEL>>(w_enc_qkvo),
                     tapa::read_only_mmap<hls::vector<float, PRE_W_PARALLEL>>(w_enc_ffn),
                     tapa::read_only_mmap<float>(enc_gamma),
                     tapa::read_write_mmap<hls::vector<float, PRE_K_PARALLEL>>(enc_k_cache),
                     tapa::read_write_mmap<hls::vector<float, PRE_V_PARALLEL>>(enc_v_cache),
                     TB_TEXT_LEN, TB_VALID_LEN, b);
        printf("[tb] encoder block %d done\n", b);
    }
    // the cross-KV builder reads region ENCODER_LAYER_NUM; copy the last computed region there
    std::memcpy(&io_mmap[(long)ENCODER_LAYER_NUM * TXT_REGION_SIZE],
                &io_mmap[(long)TB_ENC_BLOCKS * TXT_REGION_SIZE],
                (size_t)TB_TEXT_LEN/TOKEN_PARALLEL * HIDDEN_DIM * sizeof(io_mmap[0]));

    // ---- cross KV ----
    std::vector<hls::vector<float, PRE_W_PARALLEL>> w_xk(DECODER_LAYER_NUM * ENC_QKVO_W_SIZE);
    std::vector<hls::vector<float, PRE_W_PARALLEL>> w_xv(DECODER_LAYER_NUM * ENC_QKVO_W_SIZE);
    std::vector<hls::vector<float, CROSS_K_PARALLEL>> k_mem(
        (long)DECODER_LAYER_NUM * KV_HEAD_NUM * MAX_PRE_SEQ_LEN/CROSS_K_PARALLEL * HEAD_DIM);
    std::vector<hls::vector<float, CROSS_V_PARALLEL>> v_mem(
        (long)DECODER_LAYER_NUM * KV_HEAD_NUM * HEAD_DIM * MAX_PRE_SEQ_LEN/CROSS_V_PARALLEL);
    fill_random(w_xk, wscale, 15);
    fill_random(w_xv, wscale, 16);

    tapa::invoke(Magpie_Cross_KV_Builder, FLAGS_bitstream,
                 tapa::read_write_mmap<hls::vector<float, TOKEN_PARALLEL>>(io_mmap),
                 tapa::read_only_mmap<hls::vector<float, PRE_W_PARALLEL>>(w_xk),
                 tapa::read_only_mmap<hls::vector<float, PRE_W_PARALLEL>>(w_xv),
                 tapa::read_write_mmap<hls::vector<float, CROSS_K_PARALLEL>>(k_mem),
                 tapa::read_write_mmap<hls::vector<float, CROSS_V_PARALLEL>>(v_mem),
                 TB_TEXT_LEN);
    printf("[tb] cross-KV build done (all %d decoder layers)\n", DECODER_LAYER_NUM);

    // ---- AR decode ----
    std::vector<int> frame_ids(N_CODEBOOKS, 0);
    std::vector<hls::vector<float, T_BLOCK_PARALLEL>> codebook_lib(
        (long)N_CODEBOOKS * CODEBOOK_SIZE * HIDDEN_DIM/T_BLOCK_PARALLEL);
    std::vector<hls::vector<float, T_BLOCK_PARALLEL>> dec_pos_table(
        (long)MAX_DEC_SEQ_LEN * HIDDEN_DIM/T_BLOCK_PARALLEL);
    std::vector<hls::vector<float, T_BLOCK_PARALLEL>> io_step_mmap(
        (long)(DECODER_LAYER_NUM + 1) * MAX_DEC_SEQ_LEN * HIDDEN_DIM/T_BLOCK_PARALLEL);
    std::vector<hls::vector<float, DEC_W_PARALLEL>> w_self(TB_DEC_LAYERS * 4 * (HIDDEN_DIM/DEC_W_PARALLEL) * HIDDEN_DIM);
    std::vector<hls::vector<float, DEC_W_PARALLEL>> w_xqo(TB_DEC_LAYERS * 2 * (HIDDEN_DIM/DEC_W_PARALLEL) * HIDDEN_DIM);
    std::vector<hls::vector<float, DEC_W_PARALLEL>> w_dec_ffn(TB_DEC_LAYERS * 2 * (INTER_DIM/DEC_W_PARALLEL) * HIDDEN_DIM);
    std::vector<hls::vector<float, T_BLOCK_PARALLEL>> dec_gamma(
        (long)2 * DEC_TOTAL_NORM_SLOTS * HIDDEN_DIM/T_BLOCK_PARALLEL);
    std::vector<hls::vector<float, 1>> self_k_cache(
        (long)TB_DEC_LAYERS * KV_HEAD_NUM * MAX_SUM_SEQ_LEN * HEAD_DIM);
    std::vector<hls::vector<float, 1>> self_v_cache(
        (long)TB_DEC_LAYERS * KV_HEAD_NUM * HEAD_DIM * MAX_SUM_SEQ_LEN);
    std::vector<hls::vector<float, DEC_W_PARALLEL>> w_logits(
        (long)(N_CODEBOOKS*CODEBOOK_SIZE/DEC_W_PARALLEL) * HIDDEN_DIM);
    fill_random(codebook_lib, 0.5f, 17);
    fill_random(dec_pos_table, 0.1f, 18);
    fill_random(w_self, wscale, 19);
    fill_random(w_xqo, wscale, 20);
    fill_random(w_dec_ffn, wscale, 21);
    fill_random(w_logits, wscale, 22);
    for (long i = 0; i < (long)DEC_TOTAL_NORM_SLOTS * HIDDEN_DIM/T_BLOCK_PARALLEL; i++)
        for (int j = 0; j < T_BLOCK_PARALLEL; j++) dec_gamma[i][j] = 1.0f;

    for (int step = 0; step < TB_FRAMES; step++) {
        tapa::invoke(Magpie_AR_Embed, FLAGS_bitstream,
                     tapa::read_only_mmap<int>(frame_ids),
                     tapa::read_only_mmap<hls::vector<float, T_BLOCK_PARALLEL>>(codebook_lib),
                     tapa::read_only_mmap<hls::vector<float, T_BLOCK_PARALLEL>>(dec_pos_table),
                     tapa::read_write_mmap<hls::vector<float, T_BLOCK_PARALLEL>>(io_step_mmap),
                     step);
        for (int b = 0; b < TB_DEC_LAYERS; b++) {
            tapa::invoke(Magpie_AR_Decoder_Layer, FLAGS_bitstream,
                         tapa::read_write_mmap<hls::vector<float, T_BLOCK_PARALLEL>>(io_step_mmap),
                         tapa::read_only_mmap<hls::vector<float, DEC_W_PARALLEL>>(w_self),
                         tapa::read_only_mmap<hls::vector<float, DEC_W_PARALLEL>>(w_xqo),
                         tapa::read_only_mmap<hls::vector<float, DEC_W_PARALLEL>>(w_dec_ffn),
                         tapa::read_only_mmap<hls::vector<float, T_BLOCK_PARALLEL>>(dec_gamma),
                         tapa::read_write_mmap<hls::vector<float, 1>>(self_k_cache),
                         tapa::read_write_mmap<hls::vector<float, 1>>(self_v_cache),
                         tapa::read_only_mmap<hls::vector<float, CROSS_K_PARALLEL>>(k_mem),
                         tapa::read_only_mmap<hls::vector<float, CROSS_V_PARALLEL>>(v_mem),
                         step, b, TB_TEXT_LEN, TB_VALID_LEN);
        }
        // the sampler reads region DECODER_LAYER_NUM; copy the last computed layer there
        std::memcpy(&io_step_mmap[((long)DECODER_LAYER_NUM * MAX_DEC_SEQ_LEN + step) * HIDDEN_DIM/T_BLOCK_PARALLEL],
                    &io_step_mmap[((long)TB_DEC_LAYERS * MAX_DEC_SEQ_LEN + step) * HIDDEN_DIM/T_BLOCK_PARALLEL],
                    (size_t)HIDDEN_DIM/T_BLOCK_PARALLEL * sizeof(io_step_mmap[0]));
        tapa::invoke(Magpie_AR_Sampling, FLAGS_bitstream,
                     tapa::read_write_mmap<hls::vector<float, T_BLOCK_PARALLEL>>(io_step_mmap),
                     tapa::read_only_mmap<hls::vector<float, DEC_W_PARALLEL>>(w_logits),
                     tapa::read_write_mmap<int>(frame_ids),
                     step, 0.42f);
        printf("[tb] AR frame %d done (ids:", step);
        for (int c = 0; c < N_CODEBOOKS; c++) printf(" %d", frame_ids[c]);
        printf(")\n");
        for (int c = 0; c < N_CODEBOOKS; c++) {
            if (frame_ids[c] < 0 || frame_ids[c] >= CODEBOOK_SIZE) {
                printf("[tb] FAIL: codebook id out of range\n");
                return 1;
            }
        }
    }

    // ---- codec decoder ----
    std::vector<hls::vector<float, TOKEN_PARALLEL>> codec_io_mmap(
        MAX_CODEC_FRAMES/TOKEN_PARALLEL * CODEC_EMB_DIM + CODEC_T2/TOKEN_PARALLEL * 1);
    std::vector<float> w_codec(CODEC_W0_SIZE + 3*CODEC_WCC_SIZE + CODEC_WOUT_SIZE);
    std::vector<float> alpha(4 * CODEC_CH, 0.7f);
    fill_random(codec_io_mmap, 0.5f, 23);
    {
        std::mt19937 rng(24);
        std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
        for (auto& x : w_codec) x = dist(rng);
    }

    tapa::invoke(Magpie_Codec_Decoder, FLAGS_bitstream,
                 tapa::read_write_mmap<hls::vector<float, TOKEN_PARALLEL>>(codec_io_mmap),
                 tapa::read_only_mmap<float>(w_codec),
                 tapa::read_only_mmap<float>(alpha),
                 TB_CODEC_FRAMES);
    int wave_base = MAX_CODEC_FRAMES/TOKEN_PARALLEL * CODEC_EMB_DIM;
    int n_samples = TB_CODEC_FRAMES * CODEC_UP_0 * CODEC_UP_1;
    for (int n = 0; n < n_samples/TOKEN_PARALLEL; n++) {
        for (int i = 0; i < TOKEN_PARALLEL; i++) {
            float s = codec_io_mmap[wave_base + n][i];
            if (!(s >= -1.0f && s <= 1.0f)) {
                printf("[tb] FAIL: waveform sample out of [-1,1]: %f\n", s);
                return 1;
            }
        }
    }
    printf("[tb] codec decoder done: %d waveform samples in [-1,1]\n", n_samples);
    printf("[tb] PASS: Magpie pipeline stream accounting\n");
    return 0;
}
