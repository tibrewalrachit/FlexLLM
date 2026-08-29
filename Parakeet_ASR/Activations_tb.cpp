// Unit test: Activations.h reference bodies vs CPU gold (random inputs).
//   tapa g++ : tapa g++ -- Activations_tb.cpp -o tb -I$FLEXLLM_HOME/Modules -I.
//   stubs    : g++ -std=c++17 -I. -I../Modules -I../tools/sim_stubs Activations_tb.cpp -o tb && ./tb

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <gflags/gflags.h>

DEFINE_string(bitstream, "", "unused - pure csim unit test");

#include "config_u280.h"
#include "Activations.h"
#include "Swish.h"

constexpr int P = 4;      // io_parallel
constexpr int DIM = 32;   // channels
constexpr int SEQ = 8;    // frames
constexpr float TOL = 1e-5f;

using Pack = hls::vector<float, P>;

static std::vector<float> random_tile(unsigned seed, int n, float scale = 2.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

// stream a [SEQ][dim] tile in library order; returns what the module wrote
template <typename Fn>
static std::vector<float> run_elementwise(const std::vector<float>& in, int dim, Fn&& invoke_module) {
    tapa::stream<Pack, 4096> s_in, s_out;
    for (int M = 0; M < SEQ/P; M++)
        for (int k = 0; k < dim; k++) {
            Pack p;
            for (int i = 0; i < P; i++) p[i] = in[(M*P + i)*dim + k];
            s_in.write(p);
        }
    invoke_module(s_in, s_out);
    std::vector<float> out((size_t)SEQ * dim);
    for (int M = 0; M < SEQ/P; M++)
        for (int k = 0; k < dim; k++) {
            Pack p = s_out.read();
            for (int i = 0; i < P; i++) out[(M*P + i)*dim + k] = p[i];
        }
    return out;
}

static int check(const char* name, const std::vector<float>& got, const std::vector<float>& want) {
    float max_err = 0;
    for (size_t i = 0; i < want.size(); i++) max_err = std::max(max_err, std::fabs(got[i] - want[i]));
    printf("[%-12s] max_err = %g %s\n", name, max_err, max_err <= TOL ? "PASS" : "FAIL");
    return max_err <= TOL ? 0 : 1;
}

int main(int argc, char* argv[]) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    int fails = 0;
    auto x = random_tile(42, SEQ * DIM);

    { // Sigmoid
        auto got = run_elementwise(x, DIM, [](tapa::istream<Pack>& i, tapa::ostream<Pack>& o){
            pref_Sigmoid<float, P, DIM, SEQ>(i, o, SEQ, DIM); });
        std::vector<float> want(x.size());
        for (size_t i = 0; i < x.size(); i++) want[i] = 1.0f / (1.0f + std::exp(-x[i]));
        fails += check("Sigmoid", got, want);
    }
    { // Tanh
        auto got = run_elementwise(x, DIM, [](tapa::istream<Pack>& i, tapa::ostream<Pack>& o){
            pref_Tanh<float, P, DIM, SEQ>(i, o, SEQ, DIM); });
        std::vector<float> want(x.size());
        for (size_t i = 0; i < x.size(); i++) want[i] = std::tanh(x[i]);
        fails += check("Tanh", got, want);
    }
    { // GELU (tanh approx)
        auto got = run_elementwise(x, DIM, [](tapa::istream<Pack>& i, tapa::ostream<Pack>& o){
            pref_GELU<float, P, DIM, SEQ>(i, o, SEQ, DIM); });
        std::vector<float> want(x.size());
        for (size_t i = 0; i < x.size(); i++) {
            float v = x[i];
            want[i] = 0.5f * v * (1.0f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        }
        fails += check("GELU", got, want);
    }
    { // LeakyReLU
        auto got = run_elementwise(x, DIM, [](tapa::istream<Pack>& i, tapa::ostream<Pack>& o){
            pref_LeakyReLU<float, P, DIM, SEQ>(i, o, SEQ, DIM, 0.1f); });
        std::vector<float> want(x.size());
        for (size_t i = 0; i < x.size(); i++) want[i] = x[i] > 0 ? x[i] : 0.1f * x[i];
        fails += check("LeakyReLU", got, want);
    }
    { // Snake with per-channel alpha
        auto alpha = random_tile(7, DIM, 1.0f);
        for (auto& a : alpha) a = 0.2f + std::fabs(a);   // keep alpha positive
        tapa::stream<float, DIM> alpha_stream;
        for (int k = 0; k < DIM; k++) alpha_stream.write(alpha[k]);
        auto got = run_elementwise(x, DIM, [&](tapa::istream<Pack>& i, tapa::ostream<Pack>& o){
            pref_Snake<float, P, DIM, SEQ>(i, alpha_stream, o, SEQ, DIM); });
        std::vector<float> want(x.size());
        for (int n = 0; n < SEQ; n++)
            for (int k = 0; k < DIM; k++) {
                float s = std::sin(alpha[k] * x[n*DIM + k]);
                want[n*DIM + k] = x[n*DIM + k] + s * s / alpha[k];
            }
        fails += check("Snake", got, want);
    }
    { // Scale_Bias (folded BatchNorm)
        auto sb = random_tile(9, 2 * DIM, 1.0f);
        tapa::stream<hls::vector<float, 2>, DIM> sb_stream;
        for (int k = 0; k < DIM; k++) {
            hls::vector<float, 2> p; p[0] = sb[2*k]; p[1] = sb[2*k+1];
            sb_stream.write(p);
        }
        auto got = run_elementwise(x, DIM, [&](tapa::istream<Pack>& i, tapa::ostream<Pack>& o){
            pref_Scale_Bias<float, P, DIM, SEQ>(i, sb_stream, o, SEQ, DIM); });
        std::vector<float> want(x.size());
        for (int n = 0; n < SEQ; n++)
            for (int k = 0; k < DIM; k++)
                want[n*DIM + k] = x[n*DIM + k] * sb[2*k] + sb[2*k+1];
        fails += check("Scale_Bias", got, want);
    }
    { // GLU: input has 2*DIM channels (value half then gate half), output DIM channels
        auto x2 = random_tile(21, SEQ * 2 * DIM);
        tapa::stream<Pack, 4096> s_in, s_out;
        for (int M = 0; M < SEQ/P; M++)
            for (int k = 0; k < 2*DIM; k++) {
                Pack p;
                for (int i = 0; i < P; i++) p[i] = x2[(M*P + i)*2*DIM + k];
                s_in.write(p);
            }
        pref_GLU<float, P, DIM, SEQ>(s_in, s_out, SEQ, DIM);
        std::vector<float> got((size_t)SEQ * DIM), want((size_t)SEQ * DIM);
        for (int M = 0; M < SEQ/P; M++)
            for (int k = 0; k < DIM; k++) {
                Pack p = s_out.read();
                for (int i = 0; i < P; i++) got[(M*P + i)*DIM + k] = p[i];
            }
        for (int n = 0; n < SEQ; n++)
            for (int k = 0; k < DIM; k++) {
                float a = x2[n*2*DIM + k];
                float g = x2[n*2*DIM + DIM + k];
                want[n*DIM + k] = a / (1.0f + std::exp(-g));
            }
        fails += check("GLU", got, want);
    }

    printf(fails ? "[Activations_tb] FAIL (%d)\n" : "[Activations_tb] ALL PASS\n", fails);
    return fails ? 1 : 0;
}
