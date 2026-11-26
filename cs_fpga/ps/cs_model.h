/* CancerScope INT8 W8A8 - portable C model of Virchow2 + heads.
 * Same code runs on the PC (host test) and on the Zynq ARM (PS). The only thing that differs is the
 * GEMM callback: software on the PC, the PL accelerator on the board.
 *
 *   INT8 GEMM (PL):  C[m][n] = sum_k A[m][k] * W[n][k]     A: int8 [MPAD][K], W: int8 [N][K], C: int32 [MPAD][N]
 *   everything else (PS, FP32): patch embedding, LayerNorm, attention softmax, SwiGLU, residuals,
 *   re-scaling y = acc * (act_scale*weight_scale[n]) + bias[n], classifier, segmentation heads.
 */
#ifndef CS_MODEL_H
#define CS_MODEL_H
#include <stdint.h>
#include <stddef.h>
#include "cs_layout.h"

typedef void (*cs_gemm_fn)(const int8_t *A, const int8_t *W, int32_t *C, int M, int N, int K, void *ctx);

typedef struct {
    uint32_t h[H_COUNT];          /* header words */
    int dim, heads, hd, blocks, fc1, hid, T, prefix, grid, patch, img, mpad, kpd, kph;
    int npq, npp, np1, np2, taps[3], seg_hid, nused, used[4], nseeds, npatch, pdim;
    float eps, attn_scale, temp, cls_thr, seg_thr;
} cs_cfg;

typedef struct {                  /* scratch memory, sizes from cs_ws_bytes() */
    float   *h;                   /* [T][dim]      LayerNorm output / attention output          */
    int8_t  *aq;                  /* [MPAD][kmax]  INT8 activations for the PL (64-byte aligned) */
    int32_t *acc;                 /* [MPAD][nmax]  INT32 results from the PL; re-used as float   */
    float   *g;                   /* [T][hid]      SwiGLU output                                  */
    float   *row;                 /* [T]           attention scores of one query                 */
    float   *seg_a;               /* [256][nused*seg_hid]                                         */
    float   *seg_b;               /* [256][seg_hid]                                               */
    float   *tok;                 /* [256][dim]    one tap as float                               */
} cs_ws;

int    cs_parse(cs_cfg *c, const void *header4096);       /* 0 = ok */
size_t cs_ws_bytes(const cs_cfg *c);
void   cs_ws_init(const cs_cfg *c, cs_ws *w, void *mem);  /* mem: 64-byte aligned, cs_ws_bytes() long */

/* glob/blk/seed point at the section loaded from CSMODEL.BIN */
void cs_embed(const cs_cfg *c, const uint8_t *glob, const float *img /*[3][IMG][IMG]*/, float *x /*[T][dim]*/);
void cs_block(const cs_cfg *c, const uint8_t *blk, float *x, cs_ws *w, cs_gemm_fn gemm, void *ctx);
/* final LayerNorm (in place), classifier. feat: [2*dim] (fp16-rounded like training) */
void cs_final(const cs_cfg *c, const uint8_t *glob, float *x, float *feat, double *logit, double *prob);
void cs_store_tap(const cs_cfg *c, const float *x, uint16_t *tap /*[256][dim] fp16*/);
/* taps: [4][256][dim] fp16 = block taps 0..2 + final output. out: [grid*grid] probabilities */
void cs_seg(const cs_cfg *c, const uint8_t *seed, const uint16_t *taps, float *out, cs_ws *w);

void cs_gemm_ref(const int8_t *A, const int8_t *W, int32_t *C, int M, int N, int K, void *ctx);

uint16_t cs_f2h(float f);
float    cs_h2f(uint16_t h);
#endif
