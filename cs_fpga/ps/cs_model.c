/* CancerScope INT8 W8A8 - portable C model (see cs_model.h). Pure C99 + libm. */
#include "cs_model.h"
#include <math.h>
#include <string.h>

#define F32(p, off) ((const float *)((p) + (off)))

static float bits2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static size_t al64(size_t n) { return (n + 63) & ~(size_t)63; }

int cs_parse(cs_cfg *c, const void *hdr)
{
    memcpy(c->h, hdr, sizeof(c->h));
    const uint32_t *h = c->h;
    if (h[H_MAGIC0] != CS_MAGIC0 || h[H_MAGIC1] != CS_MAGIC1) return -1;
    if (h[H_VERSION] != CS_VERSION) return -2;
    if (h[H_CHECK] != 0xC0FFEE01u) return -3;
    c->dim = h[H_DIM]; c->heads = h[H_HEADS]; c->hd = h[H_HEAD_DIM]; c->blocks = h[H_BLOCKS];
    c->fc1 = h[H_FC1_OUT]; c->hid = h[H_HIDDEN]; c->T = h[H_TOKENS]; c->prefix = h[H_PREFIX];
    c->grid = h[H_GRID]; c->patch = h[H_PATCH]; c->img = h[H_IMG]; c->mpad = h[H_MPAD];
    c->kpd = h[H_KP_DIM]; c->kph = h[H_KP_HID];
    c->npq = h[H_NP_QKV]; c->npp = h[H_NP_PROJ]; c->np1 = h[H_NP_FC1]; c->np2 = h[H_NP_FC2];
    for (int i = 0; i < 3; i++) c->taps[i] = h[H_TAP0 + i];
    c->seg_hid = h[H_SEG_HID]; c->nused = h[H_SEG_NUSED];
    for (int i = 0; i < 4; i++) c->used[i] = h[H_SEG_USED0 + i];
    c->nseeds = h[H_NSEEDS];
    c->eps = bits2f(h[H_F_LN_EPS]); c->attn_scale = bits2f(h[H_F_ATTN_SCALE]);
    c->temp = bits2f(h[H_F_TEMP]); c->cls_thr = bits2f(h[H_F_CLS_THR]); c->seg_thr = bits2f(h[H_F_SEG_THR]);
    c->npatch = c->grid * c->grid; c->pdim = 3 * c->patch * c->patch;
    if (c->T != c->prefix + c->npatch || c->T > c->mpad || c->heads * c->hd != c->dim || c->fc1 != 2 * c->hid) return -4;
    return 0;
}

static int kmax(const cs_cfg *c) { return c->kpd > c->kph ? c->kpd : c->kph; }
static int nmax(const cs_cfg *c)
{
    int n = c->npq;
    if (c->npp > n) n = c->npp;
    if (c->np1 > n) n = c->np1;
    if (c->np2 > n) n = c->np2;
    return n;
}

size_t cs_ws_bytes(const cs_cfg *c)
{
    return al64((size_t)c->T * c->dim * 4) + al64((size_t)c->mpad * kmax(c)) + al64((size_t)c->mpad * nmax(c) * 4) +
           al64((size_t)c->T * c->hid * 4) + al64((size_t)c->T * 4) + al64((size_t)c->npatch * c->nused * c->seg_hid * 4) +
           al64((size_t)c->npatch * c->seg_hid * 4) + al64((size_t)c->npatch * c->dim * 4);
}

void cs_ws_init(const cs_cfg *c, cs_ws *w, void *mem)
{
    uint8_t *p = (uint8_t *)mem;
#define TAKE(dst, type, n) do { dst = (type *)p; p += al64((size_t)(n)); } while (0)
    TAKE(w->h, float, (size_t)c->T * c->dim * 4);
    TAKE(w->aq, int8_t, (size_t)c->mpad * kmax(c));
    TAKE(w->acc, int32_t, (size_t)c->mpad * nmax(c) * 4);
    TAKE(w->g, float, (size_t)c->T * c->hid * 4);
    TAKE(w->row, float, (size_t)c->T * 4);
    TAKE(w->seg_a, float, (size_t)c->npatch * c->nused * c->seg_hid * 4);
    TAKE(w->seg_b, float, (size_t)c->npatch * c->seg_hid * 4);
    TAKE(w->tok, float, (size_t)c->npatch * c->dim * 4);
#undef TAKE
}

/* ------------------------------------------------------------------ fp16 (round to nearest even) */
uint16_t cs_f2h(float f)
{
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u, ax = x & 0x7FFFFFFFu;
    if (ax >= 0x7F800000u) return (uint16_t)(sign | (ax > 0x7F800000u ? 0x7E00u : 0x7C00u));
    if (ax >= 0x477FF000u) return (uint16_t)(sign | 0x7C00u);                 /* overflow -> inf */
    if (ax < 0x38800000u) {                                                    /* subnormal half */
        if (ax < 0x33000000u) return (uint16_t)sign;
        uint32_t m = (ax & 0x7FFFFFu) | 0x800000u; int e = (int)(ax >> 23);
        int shift = 126 - e;                                                   /* 14..24 */
        uint32_t r = m >> shift, rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1u))) r++;
        return (uint16_t)(sign | r);
    }
    uint32_t r = ((ax - 0x38000000u) >> 13), rem = ax & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) r++;
    return (uint16_t)(sign | r);
}

float cs_h2f(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, x;
    if (e == 0) {
        if (m == 0) x = sign;
        else { e = 113; while (!(m & 0x400u)) { m <<= 1; e--; } x = sign | (e << 23) | ((m & 0x3FFu) << 13); }
    } else if (e == 31) x = sign | 0x7F800000u | (m << 13);
    else x = sign | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &x, 4); return f;
}

/* ------------------------------------------------------------------ helpers */
static void layernorm(const float *x, float *y, int rows, int dim, const float *wt, const float *b, float eps)
{
    for (int t = 0; t < rows; t++) {
        const float *xr = x + (size_t)t * dim; float *yr = y + (size_t)t * dim;
        double s = 0, s2 = 0;
        for (int i = 0; i < dim; i++) s += xr[i];
        double mean = s / dim;
        for (int i = 0; i < dim; i++) { double d = xr[i] - mean; s2 += d * d; }
        float m = (float)mean, rstd = 1.0f / sqrtf((float)(s2 / dim) + eps);
        for (int i = 0; i < dim; i++) yr[i] = (xr[i] - m) * rstd * wt[i] + b[i];
    }
}

/* INT8 activations: q = round_half_even(x / sx) clamped to [-127,127]; padding rows/cols = 0 */
static void quantize(const cs_cfg *c, const float *x, int rows, int k, int ldx, int kp, float sx, int8_t *aq)
{
    memset(aq, 0, (size_t)c->mpad * kp);
    for (int t = 0; t < rows; t++) {
        const float *xr = x + (size_t)t * ldx; int8_t *q = aq + (size_t)t * kp;
        for (int i = 0; i < k; i++) {
            float v = rintf(xr[i] / sx);
            q[i] = (int8_t)(v > 127.f ? 127 : (v < -127.f ? -127 : (int)v));
        }
    }
}

/* y = acc * scale[n] + bias[n], written back as float into the same buffer (row stride np) */
static void dequant(int32_t *acc, int rows, int n, int np, const float *s, const float *b)
{
    for (int t = 0; t < rows; t++) {
        int32_t *a = acc + (size_t)t * np;
        for (int o = 0; o < n; o++) { float v = (float)a[o] * s[o] + b[o]; memcpy(&a[o], &v, 4); }
    }
}

static float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f)); }
static float silu(float x) { return x / (1.0f + expf(-x)); }

static void linear_int8(const cs_cfg *c, const uint8_t *blk, uint32_t ow, uint32_t os, uint32_t ob, uint32_t osx,
                        const float *x, int ldx, int k, int kp, int n, int np, cs_ws *w, cs_gemm_fn gemm, void *ctx)
{
    quantize(c, x, c->T, k, ldx, kp, *F32(blk, osx), w->aq);
    gemm(w->aq, (const int8_t *)(blk + ow), w->acc, c->mpad, np, kp, ctx);
    dequant(w->acc, c->T, n, np, F32(blk, os), F32(blk, ob));
}

/* ------------------------------------------------------------------ model */
void cs_embed(const cs_cfg *c, const uint8_t *glob, const float *img, float *x)
{
    const uint32_t *h = c->h;
    const float *W = F32(glob, h[H_G_PATCH_W]), *B = F32(glob, h[H_G_PATCH_B]), *x0 = F32(glob, h[H_G_X0]);
    int P = c->patch, D = c->dim, S = c->img;
    static float v[3 * 32 * 32];                 /* static: keeps the bare-metal stack small */
    memcpy(x, x0, (size_t)c->prefix * D * 4);
    for (int p = 0; p < c->npatch; p++) {
        int pr = p / c->grid, pc = p % c->grid, n = 0;
        for (int ch = 0; ch < 3; ch++)
            for (int ky = 0; ky < P; ky++)
                for (int kx = 0; kx < P; kx++)
                    v[n++] = img[((size_t)ch * S + pr * P + ky) * S + pc * P + kx];
        float *xr = x + (size_t)(c->prefix + p) * D; const float *pos = x0 + (size_t)(c->prefix + p) * D;
        for (int o = 0; o < D; o++) {
            const float *wr = W + (size_t)o * n; float s = 0;
            for (int i = 0; i < n; i++) s += wr[i] * v[i];
            xr[o] = (s + B[o]) + pos[o];
        }
    }
}

void cs_block(const cs_cfg *c, const uint8_t *blk, float *x, cs_ws *w, cs_gemm_fn gemm, void *ctx)
{
    const uint32_t *h = c->h;
    int T = c->T, D = c->dim, H = c->heads, hd = c->hd;

    /* ---- attention */
    layernorm(x, w->h, T, D, F32(blk, h[H_B_LN1_W]), F32(blk, h[H_B_LN1_B]), c->eps);
    linear_int8(c, blk, h[H_B_QKV_W], h[H_B_QKV_S], h[H_B_QKV_B], h[H_B_QKV_SX], w->h, D, D, c->kpd, 3 * D, c->npq, w, gemm, ctx);
    const float *qkv = (const float *)w->acc; int ld = c->npq;
    for (int hh = 0; hh < H; hh++) {
        for (int i = 0; i < T; i++) {
            const float *q = qkv + (size_t)i * ld + hh * hd;
            float mx = -INFINITY;
            for (int j = 0; j < T; j++) {
                const float *k = qkv + (size_t)j * ld + D + hh * hd; float s = 0;
                for (int d = 0; d < hd; d++) s += q[d] * k[d];
                s *= c->attn_scale; w->row[j] = s; if (s > mx) mx = s;
            }
            float sum = 0;
            for (int j = 0; j < T; j++) { float e = expf(w->row[j] - mx); w->row[j] = e; sum += e; }
            float inv = 1.0f / sum, *o = w->h + (size_t)i * D + hh * hd;
            for (int d = 0; d < hd; d++) o[d] = 0;
            for (int j = 0; j < T; j++) {
                const float *v = qkv + (size_t)j * ld + 2 * D + hh * hd; float p = w->row[j] * inv;
                for (int d = 0; d < hd; d++) o[d] += p * v[d];
            }
        }
    }
    linear_int8(c, blk, h[H_B_PROJ_W], h[H_B_PROJ_S], h[H_B_PROJ_B], h[H_B_PROJ_SX], w->h, D, D, c->kpd, D, c->npp, w, gemm, ctx);
    const float *ls1 = F32(blk, h[H_B_LS1]), *y = (const float *)w->acc;
    for (int t = 0; t < T; t++)
        for (int o = 0; o < D; o++) x[(size_t)t * D + o] += y[(size_t)t * c->npp + o] * ls1[o];

    /* ---- SwiGLU MLP */
    layernorm(x, w->h, T, D, F32(blk, h[H_B_LN2_W]), F32(blk, h[H_B_LN2_B]), c->eps);
    linear_int8(c, blk, h[H_B_FC1_W], h[H_B_FC1_S], h[H_B_FC1_B], h[H_B_FC1_SX], w->h, D, D, c->kpd, c->fc1, c->np1, w, gemm, ctx);
    const float *f = (const float *)w->acc;
    for (int t = 0; t < T; t++) {
        const float *fr = f + (size_t)t * c->np1; float *gr = w->g + (size_t)t * c->hid;
        for (int j = 0; j < c->hid; j++) gr[j] = silu(fr[j]) * fr[c->hid + j];
    }
    linear_int8(c, blk, h[H_B_FC2_W], h[H_B_FC2_S], h[H_B_FC2_B], h[H_B_FC2_SX], w->g, c->hid, c->hid, c->kph, D, c->np2, w, gemm, ctx);
    const float *ls2 = F32(blk, h[H_B_LS2]);
    y = (const float *)w->acc;
    for (int t = 0; t < T; t++)
        for (int o = 0; o < D; o++) x[(size_t)t * D + o] += y[(size_t)t * c->np2 + o] * ls2[o];
}

void cs_store_tap(const cs_cfg *c, const float *x, uint16_t *tap)
{
    size_t n = (size_t)c->npatch * c->dim; const float *src = x + (size_t)c->prefix * c->dim;
    for (size_t i = 0; i < n; i++) tap[i] = cs_f2h(src[i]);
}

void cs_final(const cs_cfg *c, const uint8_t *glob, float *x, float *feat, double *logit, double *prob)
{
    const uint32_t *h = c->h; int D = c->dim;
    layernorm(x, x, c->T, D, F32(glob, h[H_G_NORM_W]), F32(glob, h[H_G_NORM_B]), c->eps);
    for (int i = 0; i < D; i++) {
        double s = 0;
        for (int t = c->prefix; t < c->T; t++) s += x[(size_t)t * D + i];
        feat[i] = cs_h2f(cs_f2h(x[i]));
        feat[D + i] = cs_h2f(cs_f2h((float)(s / c->npatch)));
    }
    const double *mean = (const double *)(glob + h[H_G_CLS_MEAN]), *scale = (const double *)(glob + h[H_G_CLS_SCALE]);
    const double *coef = (const double *)(glob + h[H_G_CLS_COEF]), *icpt = (const double *)(glob + h[H_G_CLS_ICPT]);
    double z = 0;
    for (int i = 0; i < 2 * D; i++) z += (((double)feat[i] - mean[i]) / scale[i]) * coef[i];
    z += icpt[0];
    *logit = z;
    *prob = 1.0 / (1.0 + exp(-z / (double)c->temp));
}

void cs_seg(const cs_cfg *c, const uint8_t *seed, const uint16_t *taps, float *out, cs_ws *w)
{
    const uint32_t *h = c->h;
    int D = c->dim, Hs = c->seg_hid, G = c->grid, NP = c->npatch, CIN = c->nused * Hs;
    for (int u = 0; u < c->nused; u++) {                             /* 1x1 conv + GELU per tap */
        const uint16_t *tp = taps + (size_t)c->used[u] * NP * D;
        for (size_t i = 0; i < (size_t)NP * D; i++) w->tok[i] = cs_h2f(tp[i]);
        const float *W = F32(seed, h[H_S_PW0 + u]), *B = F32(seed, h[H_S_PB0 + u]);
        for (int p = 0; p < NP; p++) {
            const float *tr = w->tok + (size_t)p * D; float *ar = w->seg_a + (size_t)p * CIN + u * Hs;
            for (int o = 0; o < Hs; o++) {
                const float *wr = W + (size_t)o * D; float s = 0;
                for (int i = 0; i < D; i++) s += tr[i] * wr[i];
                ar[o] = gelu(s + B[o]);
            }
        }
    }
    const float *FW = F32(seed, h[H_S_FW]), *FB = F32(seed, h[H_S_FB]);    /* FW: [3][3][Hs][CIN] */
    for (int p = 0; p < NP; p++) {
        int r = p / G, cc = p % G; float *br = w->seg_b + (size_t)p * Hs;
        for (int o = 0; o < Hs; o++) br[o] = 0;
        for (int ky = 0; ky < 3; ky++) {
            int rr = r + ky - 1; if (rr < 0 || rr >= G) continue;
            for (int kx = 0; kx < 3; kx++) {
                int c2 = cc + kx - 1; if (c2 < 0 || c2 >= G) continue;
                const float *ar = w->seg_a + (size_t)(rr * G + c2) * CIN, *wk = FW + (size_t)(ky * 3 + kx) * Hs * CIN;
                for (int o = 0; o < Hs; o++) {
                    const float *wr = wk + (size_t)o * CIN; float s = 0;
                    for (int i = 0; i < CIN; i++) s += ar[i] * wr[i];
                    br[o] += s;
                }
            }
        }
        for (int o = 0; o < Hs; o++) br[o] = gelu(br[o] + FB[o]);
    }
    const float *OW = F32(seed, h[H_S_OW]), *OB = F32(seed, h[H_S_OB]);
    for (int p = 0; p < NP; p++) {
        const float *br = w->seg_b + (size_t)p * Hs; float s = 0;
        for (int o = 0; o < Hs; o++) s += br[o] * OW[o];
        out[p] = 1.0f / (1.0f + expf(-(s + OB[0])));
    }
}

/* software INT8 GEMM - the reference the PL kernel must match bit for bit */
void cs_gemm_ref(const int8_t *A, const int8_t *W, int32_t *C, int M, int N, int K, void *ctx)
{
    (void)ctx;
    for (int m = 0; m < M; m++) {
        const int8_t *a = A + (size_t)m * K;
        for (int n = 0; n < N; n++) {
            const int8_t *b = W + (size_t)n * K; int32_t s = 0;
            for (int k = 0; k < K; k++) s += (int32_t)a[k] * (int32_t)b[k];
            C[(size_t)m * N + n] = s;
        }
    }
}
