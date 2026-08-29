// Unit test: the Conformer conv-module chain (Conformer_Conv_test.h) vs a CPU gold.
//   tapa g++ : tapa g++ -- Conformer_Conv_tb.cpp -o tb -I$FLEXLLM_HOME/Modules -I.
//   stubs    : g++ -std=c++17 -I. -I../Modules -I../tools/sim_stubs Conformer_Conv_tb.cpp -o tb && ./tb

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <gflags/gflags.h>

DEFINE_string(bitstream, "", "path to bitstream file, run csim if empty");

#include "Conformer_Conv_test.h"

constexpr float TOL = 5e-4f;   // fp32 vs double reduction tolerance across 7 stages

int main(int argc, char* argv[]) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> x((size_t)CCT_SEQ * CCT_CH);
    std::vector<float> gamma(2 * CCT_CH);                     // gamma then beta
    std::vector<float> w_pw1((size_t)2*CCT_CH * CCT_CH);      // [out][in]
    std::vector<float> w_dw((size_t)CCT_CH * (CCT_K + 1));    // per channel taps + bias
    std::vector<float> sb(2 * CCT_CH);
    std::vector<float> w_pw2((size_t)CCT_CH * CCT_CH);
    for (auto& v : x) v = dist(rng);
    for (int k = 0; k < CCT_CH; k++) { gamma[k] = 1.0f + 0.1f*dist(rng); gamma[CCT_CH + k] = 0.1f*dist(rng); }
    for (auto& v : w_pw1) v = dist(rng) / CCT_CH;
    for (auto& v : w_dw) v = 0.3f * dist(rng);
    for (int k = 0; k < CCT_CH; k++) { sb[2*k] = 1.0f + 0.1f*dist(rng); sb[2*k+1] = 0.1f*dist(rng); }
    for (auto& v : w_pw2) v = dist(rng) / CCT_CH;

    // ---- pack into the kernel's mmap layouts ----
    std::vector<hls::vector<float, CCT_P>> x_mmap((size_t)CCT_SEQ/CCT_P * CCT_CH);
    for (int M = 0; M < CCT_SEQ/CCT_P; M++)
        for (int k = 0; k < CCT_CH; k++)
            for (int i = 0; i < CCT_P; i++)
                x_mmap[M*CCT_CH + k][i] = x[(M*CCT_P + i)*CCT_CH + k];
    std::vector<float> gamma_mmap = gamma;   // loader reads gamma[0..C) then beta at [C..2C)
    // pref_weight_loader layout: [out_block N][in k] packs of CCT_WP out-channels
    auto pack_w = [&](const std::vector<float>& w, int in_dim, int out_dim) {
        std::vector<hls::vector<float, CCT_WP>> m((size_t)out_dim/CCT_WP * in_dim);
        for (int N = 0; N < out_dim/CCT_WP; N++)
            for (int k = 0; k < in_dim; k++)
                for (int j = 0; j < CCT_WP; j++)
                    m[N*in_dim + k][j] = w[(N*CCT_WP + j)*in_dim + k];
        return m;
    };
    auto w_pw1_mmap = pack_w(w_pw1, CCT_CH, 2*CCT_CH);
    auto w_pw2_mmap = pack_w(w_pw2, CCT_CH, CCT_CH);
    std::vector<float> w_dw_mmap = w_dw;
    std::vector<hls::vector<float, 2>> sb_mmap(CCT_CH);
    for (int k = 0; k < CCT_CH; k++) { sb_mmap[k][0] = sb[2*k]; sb_mmap[k][1] = sb[2*k+1]; }
    std::vector<hls::vector<float, CCT_P>> out_mmap((size_t)CCT_SEQ/CCT_P * CCT_CH);

    tapa::invoke(Conformer_Conv_Module_tb, FLAGS_bitstream,
                 tapa::read_only_mmap<hls::vector<float, CCT_P>>(x_mmap),
                 tapa::read_only_mmap<float>(gamma_mmap),
                 tapa::read_only_mmap<hls::vector<float, CCT_WP>>(w_pw1_mmap),
                 tapa::read_only_mmap<float>(w_dw_mmap),
                 tapa::read_only_mmap<hls::vector<float, 2>>(sb_mmap),
                 tapa::read_only_mmap<hls::vector<float, CCT_WP>>(w_pw2_mmap),
                 tapa::read_write_mmap<hls::vector<float, CCT_P>>(out_mmap));

    // ---- CPU gold in double ----
    std::vector<double> ln((size_t)CCT_SEQ * CCT_CH), glu((size_t)CCT_SEQ * CCT_CH),
        dwc((size_t)CCT_SEQ * CCT_CH), want((size_t)CCT_SEQ * CCT_CH);
    for (int n = 0; n < CCT_SEQ; n++) {
        double sum = 0, sq = 0;
        for (int k = 0; k < CCT_CH; k++) { sum += x[n*CCT_CH+k]; sq += (double)x[n*CCT_CH+k]*x[n*CCT_CH+k]; }
        double mean = sum / CCT_CH;
        double denom = 1.0 / std::sqrt(sq/CCT_CH - mean*mean + 1e-5);
        for (int k = 0; k < CCT_CH; k++)
            ln[n*CCT_CH+k] = ((double)x[n*CCT_CH+k] - mean) * denom * gamma[k] + gamma[CCT_CH+k];
    }
    for (int n = 0; n < CCT_SEQ; n++) {
        std::vector<double> pw1(2*CCT_CH, 0.0);
        for (int o = 0; o < 2*CCT_CH; o++)
            for (int k = 0; k < CCT_CH; k++)
                pw1[o] += (double)w_pw1[o*CCT_CH+k] * ln[n*CCT_CH+k];
        for (int k = 0; k < CCT_CH; k++)
            glu[n*CCT_CH+k] = pw1[k] / (1.0 + std::exp(-pw1[CCT_CH+k]));
    }
    for (int k = 0; k < CCT_CH; k++)       // causal depthwise conv
        for (int n = 0; n < CCT_SEQ; n++) {
            double acc = w_dw[k*(CCT_K+1) + CCT_K];   // bias
            for (int j = 0; j < CCT_K; j++) {
                int src = n - (CCT_K - 1 - j);
                if (src >= 0) acc += (double)w_dw[k*(CCT_K+1) + j] * glu[src*CCT_CH+k];
            }
            dwc[n*CCT_CH+k] = acc;
        }
    for (int n = 0; n < CCT_SEQ; n++) {
        std::vector<double> sw(CCT_CH);
        for (int k = 0; k < CCT_CH; k++) {
            double bn = dwc[n*CCT_CH+k] * sb[2*k] + sb[2*k+1];
            sw[k] = bn / (1.0 + std::exp(-bn));
        }
        for (int o = 0; o < CCT_CH; o++) {
            double acc = 0;
            for (int k = 0; k < CCT_CH; k++) acc += (double)w_pw2[o*CCT_CH+k] * sw[k];
            want[n*CCT_CH+o] = acc;
        }
    }

    float max_err = 0;
    for (int M = 0; M < CCT_SEQ/CCT_P; M++)
        for (int k = 0; k < CCT_CH; k++)
            for (int i = 0; i < CCT_P; i++)
                max_err = std::max(max_err,
                    (float)std::fabs(out_mmap[M*CCT_CH + k][i] - want[(M*CCT_P + i)*CCT_CH + k]));

    printf("[Conformer_Conv_tb] max_err = %g %s\n", max_err, max_err <= TOL ? "PASS" : "FAIL");
    return max_err <= TOL ? 0 : 1;
}
