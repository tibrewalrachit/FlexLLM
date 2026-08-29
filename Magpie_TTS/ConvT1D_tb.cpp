// Unit test: ConvTranspose1D composite (zero-stuff expander + 'same' Conv1D) vs CPU gold
// computed from the same definition. Also covers pref_stream_expander and the generic
// tile Conv1D reference body with a multi-channel case.
//   tapa g++ : tapa g++ -- ConvT1D_tb.cpp -o tb -I$FLEXLLM_HOME/Modules -I.
//   stubs    : g++ -std=c++17 -I. -I../Modules -I../tools/sim_stubs ConvT1D_tb.cpp -o tb && ./tb

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <gflags/gflags.h>

DEFINE_string(bitstream, "", "unused - pure csim unit test");

#include "config_u280.h"
#include "ConvTranspose1D.h"

constexpr int P = 4;        // io_parallel
constexpr int CIN = 6;
constexpr int COUT = 5;
constexpr int K = 7;
constexpr int STRIDE = 2;
constexpr int SEQ = 16;     // input frames; output = SEQ*STRIDE
constexpr float TOL = 1e-5f;

int main(int argc, char* argv[]) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    std::mt19937 rng(55);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> x((size_t)SEQ * CIN), w((size_t)COUT * CIN * K), bias(COUT);
    for (auto& v : x) v = dist(rng);
    for (auto& v : w) v = dist(rng) / (CIN * K);
    for (auto& v : bias) v = 0.1f * dist(rng);

    // feed [M][ch] packs (lanes = frames), weights in loader order [co][ci][k] + biases
    tapa::stream<hls::vector<float, P>, 8192> s_in, s_out;
    tapa::stream<float, COUT*CIN*K + COUT> s_w;
    for (int M = 0; M < SEQ/P; M++)
        for (int c = 0; c < CIN; c++) {
            hls::vector<float, P> p;
            for (int i = 0; i < P; i++) p[i] = x[(M*P + i)*CIN + c];
            s_in.write(p);
        }
    for (int co = 0; co < COUT; co++)
        for (int ci = 0; ci < CIN; ci++)
            for (int j = 0; j < K; j++) s_w.write(w[(co*CIN + ci)*K + j]);
    for (int co = 0; co < COUT; co++) s_w.write(bias[co]);

    pref_ConvT1D_fp32xfp32<float, P, K, STRIDE, CIN, COUT, SEQ>(s_in, s_w, s_out, SEQ, CIN, COUT);

    // CPU gold from the composite's definition: zero-stuff then 'same' conv
    int out_seq = SEQ * STRIDE;
    std::vector<double> stuffed((size_t)out_seq * CIN, 0.0);
    for (int n = 0; n < SEQ; n++)
        for (int c = 0; c < CIN; c++)
            stuffed[(n*STRIDE)*CIN + c] = x[n*CIN + c];
    const int left = ((K - 1) / 2);
    float max_err = 0;
    std::vector<float> got((size_t)out_seq * COUT);
    for (int M = 0; M < out_seq/P; M++)
        for (int co = 0; co < COUT; co++) {
            hls::vector<float, P> p = s_out.read();
            for (int i = 0; i < P; i++) got[(M*P + i)*COUT + co] = p[i];
        }
    for (int f = 0; f < out_seq; f++)
        for (int co = 0; co < COUT; co++) {
            double acc = bias[co];
            for (int ci = 0; ci < CIN; ci++)
                for (int j = 0; j < K; j++) {
                    int src = f - left + j;
                    if (src >= 0 && src < out_seq)
                        acc += (double)w[(co*CIN + ci)*K + j] * stuffed[src*CIN + ci];
                }
            max_err = std::max(max_err, (float)std::fabs(got[f*COUT + co] - acc));
        }

    printf("[ConvT1D_tb] max_err = %g %s\n", max_err, max_err <= TOL ? "PASS" : "FAIL");
    return max_err <= TOL ? 0 : 1;
}
