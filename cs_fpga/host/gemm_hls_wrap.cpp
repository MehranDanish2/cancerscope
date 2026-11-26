// Lets cs_host run the network through the HLS kernel source (C simulation of the PL) instead of the
// software GEMM:  g++ -O2 -DCS_HLS_GEMM ... (see Makefile target cs_host_hls)
#include "../hls/cs_gemm.h"
#include <cstdint>
#include <cstring>
#include <vector>
extern "C" void cs_gemm_hls(const int8_t *A, const int8_t *W, int32_t *C, int M, int N, int K)
{
    std::vector<word_t> a((size_t)M * K / 8), w((size_t)N * K / 8), c((size_t)M * N / 2);
    for (size_t i = 0; i < a.size(); i++) { uint64_t v; memcpy(&v, A + 8 * i, 8); a[i] = v; }
    for (size_t i = 0; i < w.size(); i++) { uint64_t v; memcpy(&v, W + 8 * i, 8); w[i] = v; }
    cs_gemm(a.data(), w.data(), c.data(), M, N, K);
    for (size_t i = 0; i < c.size(); i++) { uint64_t v = c[i].to_uint64(); memcpy(C + 2 * i, &v, 8); }
}
