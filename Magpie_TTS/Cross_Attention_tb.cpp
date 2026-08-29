// Unit test: cross-attention (writers + load-only replay + fp32 engines + padding mask
// + softmax) vs a CPU gold. See Cross_Attention_test.h for the graph.
//   tapa g++ : tapa g++ -- Cross_Attention_tb.cpp -o tb -I$FLEXLLM_HOME/Modules -I.
//   stubs    : g++ -std=c++17 -I. -I../Modules -I../tools/sim_stubs Cross_Attention_tb.cpp -o tb && ./tb

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <gflags/gflags.h>

DEFINE_string(bitstream, "", "path to bitstream file, run csim if empty");

#include "Cross_Attention_test.h"

constexpr int VALID = 13;      // padding mask boundary (< XAT_MEM)
constexpr float SCALE = 2.828427f;   // sqrt(head_dim)
constexpr float TOL = 1e-4f;

int main(int argc, char* argv[]) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // logical tensors: q[h][d], k[h][m][d], v[h][m][d]
    std::vector<float> q((size_t)XAT_HEADS * XAT_HD), k((size_t)XAT_HEADS * XAT_MEM * XAT_HD),
                       v((size_t)XAT_HEADS * XAT_MEM * XAT_HD);
    for (auto& x : q) x = dist(rng);
    for (auto& x : k) x = dist(rng);
    for (auto& x : v) x = dist(rng);

    // q_mmap: head-major channel packs of XAT_BP
    std::vector<hls::vector<float, XAT_BP>> q_mmap(XAT_HEADS * XAT_HD/XAT_BP);
    for (int c = 0; c < XAT_HEADS * XAT_HD; c++) q_mmap[c/XAT_BP][c % XAT_BP] = q[c];
    // feed layout: [M pos-block][channel(head-major)] packs, lanes = XAT_KP positions
    std::vector<hls::vector<float, XAT_KP>> k_in(XAT_MEM/XAT_KP * XAT_HEADS * XAT_HD),
                                            v_in(XAT_MEM/XAT_KP * XAT_HEADS * XAT_HD);
    for (int M = 0; M < XAT_MEM/XAT_KP; M++)
        for (int c = 0; c < XAT_HEADS * XAT_HD; c++)
            for (int j = 0; j < XAT_KP; j++) {
                int h = c / XAT_HD, d = c % XAT_HD, m = M*XAT_KP + j;
                k_in[M*XAT_HEADS*XAT_HD + c][j] = k[(h*XAT_MEM + m)*XAT_HD + d];
                v_in[M*XAT_HEADS*XAT_HD + c][j] = v[(h*XAT_MEM + m)*XAT_HD + d];
            }
    std::vector<hls::vector<float, XAT_KP>> k_mem(XAT_HEADS * XAT_MEM/XAT_KP * XAT_HD);
    std::vector<hls::vector<float, XAT_KP>> v_mem(XAT_HEADS * XAT_HD * XAT_MEM/XAT_KP);
    std::vector<hls::vector<float, XAT_BP>> out_mmap(XAT_HEADS * XAT_HD/XAT_BP);

    tapa::invoke(Cross_Attention_Module_tb, FLAGS_bitstream,
                 tapa::read_only_mmap<hls::vector<float, XAT_BP>>(q_mmap),
                 tapa::read_only_mmap<hls::vector<float, XAT_KP>>(k_in),
                 tapa::read_only_mmap<hls::vector<float, XAT_KP>>(v_in),
                 tapa::read_write_mmap<hls::vector<float, XAT_KP>>(k_mem),
                 tapa::read_write_mmap<hls::vector<float, XAT_KP>>(v_mem),
                 tapa::read_write_mmap<hls::vector<float, XAT_BP>>(out_mmap),
                 VALID, SCALE);

    // CPU gold
    float max_err = 0;
    for (int h = 0; h < XAT_HEADS; h++) {
        std::vector<double> score(XAT_MEM);
        double smax = -1e300;
        for (int m = 0; m < XAT_MEM; m++) {
            double s = 0;
            for (int d = 0; d < XAT_HD; d++) s += (double)q[h*XAT_HD + d] * k[(h*XAT_MEM + m)*XAT_HD + d];
            s /= SCALE;
            if (m >= VALID) s = -1e32;
            score[m] = s;
            smax = std::max(smax, s);
        }
        double denom = 0;
        for (int m = 0; m < XAT_MEM; m++) { score[m] = std::exp(score[m] - smax); denom += score[m]; }
        for (int d = 0; d < XAT_HD; d++) {
            double ctx = 0;
            for (int m = 0; m < XAT_MEM; m++) ctx += score[m]/denom * v[(h*XAT_MEM + m)*XAT_HD + d];
            int c = h * XAT_HD + d;
            max_err = std::max(max_err, (float)std::fabs(out_mmap[c/XAT_BP][c % XAT_BP] - ctx));
        }
    }
    printf("[Cross_Attention_tb] max_err = %g %s\n", max_err, max_err <= TOL ? "PASS" : "FAIL");
    return max_err <= TOL ? 0 : 1;
}
