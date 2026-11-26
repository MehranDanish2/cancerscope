// C-simulation testbench: real block-0 GEMMs from pack_for_fpga.py (bit-exact) + random cases.
//   vitis_hls csim, or on any PC:  g++ -O2 -I<ap_int include> cs_gemm.cpp tb_cs_gemm.cpp -o tb && ./tb ../test_vectors
#include "cs_gemm.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include <cstdarg>

static FILE *g_log = nullptr;                 // results are also written to <test_vectors>/csim_result.txt
static void say(const char *fmt, ...)
{
    va_list a; va_start(a, fmt); vprintf(fmt, a); va_end(a); fflush(stdout);
    if (g_log) { va_start(a, fmt); vfprintf(g_log, fmt, a); va_end(a); fflush(g_log); }
}

static int run(int M, int N, int K, const int8_t *A, const int8_t *W, const int32_t *ref, const char *name)
{
    std::vector<word_t> a(M * K / 8), w(N * K / 8), c(M * N / 2);
    for (int i = 0; i < M * K / 8; i++) { uint64_t v; memcpy(&v, A + 8 * i, 8); a[i] = v; }
    for (int i = 0; i < N * K / 8; i++) { uint64_t v; memcpy(&v, W + 8 * i, 8); w[i] = v; }
    cs_gemm(a.data(), w.data(), c.data(), M, N, K);
    long bad = 0;
    for (int i = 0; i < M * N / 2; i++) {
        int32_t lo = (int32_t)(uint32_t)c[i].range(31, 0), hi = (int32_t)(uint32_t)c[i].range(63, 32);
        if (lo != ref[2 * i]) bad++;
        if (hi != ref[2 * i + 1]) bad++;
    }
    say("%-28s M=%3d N=%5d K=%5d : %s (%ld mismatches)\n", name, M, N, K, bad ? "FAIL" : "PASS", bad);
    return bad != 0;
}

static int file_case(const std::string &path)
{
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { say("%-28s NOT FOUND (wrong test_vectors path?)\n", path.c_str()); return 1; }
    char mg[8]; uint32_t d[4];
    if (fread(mg, 1, 8, f) != 8 || fread(d, 4, 4, f) != 4 || memcmp(mg, "CSGEMM01", 8)) { say("bad file %s\n", path.c_str()); return 1; }
    int M = d[0], N = d[1], K = d[2];
    std::vector<int8_t> A((size_t)M * K), W((size_t)N * K); std::vector<int32_t> C((size_t)M * N);
    size_t ok = fread(A.data(), 1, A.size(), f) + fread(W.data(), 1, W.size(), f) + fread(C.data(), 4, C.size(), f);
    fclose(f);
    if (ok != A.size() + W.size() + C.size()) { say("short file %s\n", path.c_str()); return 1; }
    // real data, first CS_TN output channels only (all 264 rows, full K): same arithmetic, ~8x less simulation time
    int Ns = N < CS_TN ? N : CS_TN;
    std::vector<int32_t> Cs((size_t)M * Ns);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < Ns; n++) Cs[(size_t)m * Ns + n] = C[(size_t)m * N + n];
    std::string nm = path.substr(path.find_last_of("/\\") + 1) + " (real data)";
    return run(M, Ns, K, A.data(), W.data(), Cs.data(), nm.c_str());
}

int main(int argc, char **argv)
{
    std::string dir = argc > 1 ? argv[1] : "../test_vectors";
    for (int i = 2; i < argc; i++) dir += std::string(" ") + argv[i];   // folder names with spaces arrive split
    g_log = fopen((dir + "/csim_result.txt").c_str(), "w");
    say("CancerScope GEMM C simulation, test data in %s\n", dir.c_str());
    int fails = file_case(dir + "/gemm_qkv.bin") + file_case(dir + "/gemm_fc2.bin");
    srand(1);
    const int cases[][3] = {{8, 128, 64}, {264, 256, 128}, {64, 384, 192}};
    for (auto &cs : cases) {                                  // random, including the -127/127 extremes
        int M = cs[0], N = cs[1], K = cs[2];
        std::vector<int8_t> A(M * K), W(N * K); std::vector<int32_t> R(M * N);
        for (auto &v : A) v = (int8_t)(rand() % 255 - 127);
        for (auto &v : W) v = (int8_t)(rand() % 255 - 127);
        for (int i = 0; i < K; i++) { A[i] = 127; W[i] = -127; }
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) { int32_t s = 0; for (int k = 0; k < K; k++) s += A[m * K + k] * W[n * K + k]; R[m * N + n] = s; }
        fails += run(M, N, K, A.data(), W.data(), R.data(), "random");
    }
    say(fails ? "\n*** TEST FAILED ***\n" : "\nALL TESTS PASSED\n");
    if (g_log) fclose(g_log);
    return fails;
}
