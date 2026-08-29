// Unit test: LayerNorm.h enable_mean extension.
//   enable_mean=true  -> true LayerNorm vs CPU gold
//   enable_mean=false -> legacy RMSNorm vs CPU gold (backward-compat check)
//   tapa g++ : tapa g++ -- LayerNorm_mean_tb.cpp -o tb -I$FLEXLLM_HOME/Modules -I.
//   stubs    : g++ -std=c++17 -I. -I../Modules -I../tools/sim_stubs LayerNorm_mean_tb.cpp -o tb && ./tb

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <gflags/gflags.h>

DEFINE_string(bitstream, "", "unused - pure csim unit test");

#include "config_u280.h"
#include "LayerNorm.h"

constexpr int P = 4;
constexpr int DIM = 64;
constexpr int SEQ = 8;
constexpr float EPS = 1e-5f;
constexpr float TOL = 2e-4f;   // fp32 reduction-order tolerance

using Pack = hls::vector<float, P>;

template <bool ENABLE_MEAN, bool ENABLE_BETA>
int run_case(const char* name) {
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> x((size_t)SEQ * DIM), gamma(DIM), beta(DIM, 0.0f);
    for (auto& v : x) v = dist(rng);
    for (auto& v : gamma) v = 1.0f + 0.1f * dist(rng);
    if (ENABLE_BETA) for (auto& v : beta) v = 0.1f * dist(rng);

    tapa::stream<Pack, 4096> s_in, s_out;
    tapa::stream<float, 2*DIM> s_gamma;
    for (int k = 0; k < DIM; k++) s_gamma.write(gamma[k]);
    if (ENABLE_BETA) for (int k = 0; k < DIM; k++) s_gamma.write(beta[k]);
    for (int M = 0; M < SEQ/P; M++)
        for (int k = 0; k < DIM; k++) {
            Pack p;
            for (int i = 0; i < P; i++) p[i] = x[(M*P + i)*DIM + k];
            s_in.write(p);
        }

    pref_Layer_Norm<float, P, DIM, SEQ, ENABLE_BETA, false, ENABLE_MEAN>(
        s_in, s_gamma, s_out, SEQ, DIM, EPS);

    float max_err = 0;
    for (int M = 0; M < SEQ/P; M++) {
        // CPU gold per row
        std::vector<std::vector<float>> want(P, std::vector<float>(DIM));
        for (int i = 0; i < P; i++) {
            int n = M*P + i;
            double sum = 0, sq = 0;
            for (int k = 0; k < DIM; k++) { sum += x[n*DIM + k]; sq += (double)x[n*DIM + k] * x[n*DIM + k]; }
            double mean = ENABLE_MEAN ? sum / DIM : 0.0;
            double denom = 1.0 / std::sqrt(sq / DIM - mean * mean + EPS);
            for (int k = 0; k < DIM; k++)
                want[i][k] = (float)(((double)x[n*DIM + k] - mean) * denom * gamma[k] + beta[k]);
        }
        for (int k = 0; k < DIM; k++) {
            Pack p = s_out.read();
            for (int i = 0; i < P; i++)
                max_err = std::max(max_err, std::fabs(p[i] - want[i][k]));
        }
    }
    printf("[%-28s] max_err = %g %s\n", name, max_err, max_err <= TOL ? "PASS" : "FAIL");
    return max_err <= TOL ? 0 : 1;
}

int main(int argc, char* argv[]) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    int fails = 0;
    fails += run_case<true, true>("LayerNorm mean+beta");
    fails += run_case<true, false>("LayerNorm mean, no beta");
    fails += run_case<false, false>("RMSNorm legacy parity");
    printf(fails ? "[LayerNorm_mean_tb] FAIL (%d)\n" : "[LayerNorm_mean_tb] ALL PASS\n", fails);
    return fails ? 1 : 0;
}
