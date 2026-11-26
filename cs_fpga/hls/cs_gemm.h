// CancerScope INT8 GEMM accelerator for Zynq-7020 (PL side)
//   C[m][n] = sum_k A[m][k] * W[n][k]      A int8 [M][K], W int8 [N][K], C int32 [M][N]   (all row-major)
// Constraints (pack_for_fpga.py pads the weights to meet them):
//   M <= CS_MAXM, M % 8 == 0;  N % CS_TN == 0 (packer pads N to 128, also a multiple of 64);  K % CS_TK == 0;  buffers 64-byte aligned
#ifndef CS_GEMM_H
#define CS_GEMM_H
#include <ap_int.h>

#define CS_MAXM 264      // 261 tokens padded to a multiple of 8
#define CS_TN   64       // output channels computed in parallel (128 does not fit the 7020: 137% LUT)
#define CS_TK   64       // K tile (bytes per row held on chip)
#define CS_PK   2        // K elements per cycle  ->  CS_TN * CS_PK = 128 MACs per clock, all on DSP48
#define CS_KW   (CS_TK / 8)

typedef ap_uint<64> word_t;

void cs_gemm(const word_t *A, const word_t *W, word_t *C, int M, int N, int K);
#endif
