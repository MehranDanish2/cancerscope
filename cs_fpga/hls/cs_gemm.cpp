#include "cs_gemm.h"

void cs_gemm(const word_t *A, const word_t *W, word_t *C, int M, int N, int K)
{
#pragma HLS INTERFACE m_axi port=A offset=slave bundle=gmem0 max_read_burst_length=64 num_read_outstanding=8 depth=1024
#pragma HLS INTERFACE m_axi port=W offset=slave bundle=gmem1 max_read_burst_length=64 num_read_outstanding=8 depth=1024
#pragma HLS INTERFACE m_axi port=C offset=slave bundle=gmem2 max_write_burst_length=64 num_write_outstanding=8 depth=1024
#pragma HLS INTERFACE s_axilite port=M bundle=control
#pragma HLS INTERFACE s_axilite port=N bundle=control
#pragma HLS INTERFACE s_axilite port=K bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    static word_t At[CS_MAXM][CS_KW];          // activation tile: all rows x CS_TK bytes
    static word_t Wt[CS_TN][CS_KW];            // weight tile: CS_TN rows x CS_TK bytes
#pragma HLS ARRAY_PARTITION variable=Wt dim=1 complete
    static int acc[CS_MAXM][CS_TN];            // INT32 accumulators
#pragma HLS ARRAY_PARTITION variable=acc dim=2 complete

    const int K8 = K / 8, N2 = N / 2;

N_TILES:
    for (int nt = 0; nt < N; nt += CS_TN) {
K_TILES:
        for (int kt = 0; kt < K8; kt += CS_KW) {
LOAD_W:
            for (int n = 0; n < CS_TN; n++)
                for (int kw = 0; kw < CS_KW; kw++) {
#pragma HLS PIPELINE II=1
                    Wt[n][kw] = W[(nt + n) * K8 + kt + kw];
                }
LOAD_A:
            for (int m = 0; m < M; m++)
                for (int kw = 0; kw < CS_KW; kw++) {
#pragma HLS PIPELINE II=1
                    At[m][kw] = A[m * K8 + kt + kw];
                }
COMPUTE:
            for (int kw = 0; kw < CS_KW; kw++)
                for (int kk = 0; kk < 8 / CS_PK; kk++)
                    for (int m = 0; m < M; m++) {
#pragma HLS LOOP_TRIPCOUNT min=264 max=264 avg=264
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=acc inter false
                        const bool first = (kt == 0) && (kw == 0) && (kk == 0);
                        ap_uint<8 * CS_PK> a = At[m][kw] >> (8 * CS_PK * kk);
                        for (int n = 0; n < CS_TN; n++) {
#pragma HLS UNROLL
                            ap_uint<8 * CS_PK> w = Wt[n][kw] >> (8 * CS_PK * kk);
                            ap_int<8> a0 = a.range(7, 0), w0 = w.range(7, 0);
                            ap_int<8> a1 = a.range(15, 8), w1 = w.range(15, 8);
                            ap_int<16> p0 = a0 * w0;                 // both multipliers on DSP48 (128 of 220)
#pragma HLS BIND_OP variable=p0 op=mul impl=dsp
                            ap_int<16> p1 = a1 * w1;
#pragma HLS BIND_OP variable=p1 op=mul impl=dsp
                            int prev = first ? 0 : acc[m][n];
                            acc[m][n] = prev + (int)p0 + (int)p1;
                        }
                    }
        }
STORE:
        for (int m = 0; m < M; m++) {
#pragma HLS LOOP_TRIPCOUNT min=264 max=264 avg=264
#pragma HLS PIPELINE II=32
            for (int nb = 0; nb < CS_TN / 2; nb++) {
#pragma HLS UNROLL
                word_t v;
                v.range(31, 0) = (ap_uint<32>)acc[m][2 * nb];
                v.range(63, 32) = (ap_uint<32>)acc[m][2 * nb + 1];
                C[m * N2 + nt / 2 + nb] = v;
            }
        }
    }
}
