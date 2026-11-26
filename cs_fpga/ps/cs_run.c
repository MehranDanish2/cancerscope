/* CancerScope engine + SD-card front end - see cs_run.h.
 * Input  (FOLD3IN.BIN):  "CSINPUT1" u32 n, ch, h, w, pad to 64 bytes, then n x float32[ch][h][w] (preprocessed tiles)
 * Output (RESULTS.BIN):  "CSRESLT1" u32 n, nseeds, grid, version, pad to 64 bytes, then one record per tile */
#include "cs_run.h"
#include <string.h>

typedef struct { char magic[8]; uint32_t n, ch, h, w; uint8_t pad[40]; } in_hdr;
typedef struct { char magic[8]; uint32_t n, nseeds, grid, version; uint8_t pad[40]; } out_hdr;

int cs_engine_open(cs_engine *e, const char *model_path, int batch, int do_seg)
{
    memset(e, 0, sizeof *e);
    e->fm = plat_open(model_path, 0);
    if (!e->fm) { plat_log("cannot open %s\n", model_path); return -1; }
    uint8_t *hdr = plat_alloc(CS_HEADER_BYTES);
    if (!hdr || plat_pread(e->fm, hdr, CS_HEADER_BYTES, 0)) { plat_log("read error (header)\n"); return -1; }
    int r = cs_parse(&e->c, hdr);
    if (r) { plat_log("%s: bad header (%d)\n", model_path, r); return -1; }
    cs_cfg *c = &e->c;
    e->B = batch > 0 ? batch : 16; e->do_seg = do_seg;
    e->blk_n = c->h[H_BLK_STRIDE]; e->seed_n = c->h[H_SEED_STRIDE];
    e->xs = (size_t)c->T * c->dim; e->ts = (size_t)4 * c->npatch * c->dim; e->img_n = (size_t)3 * c->img * c->img;
    e->rec_n = 16 + (size_t)(do_seg ? c->nseeds : 0) * c->npatch * 4;
    size_t glob_n = c->h[H_GLOB_SIZE];
    e->glob = plat_alloc(glob_n); e->blk = plat_alloc(e->blk_n); e->seed = plat_alloc(e->seed_n);
    void *wsm = plat_alloc(cs_ws_bytes(c));
    e->X = plat_alloc(e->xs * 4 * e->B); e->img = plat_alloc(e->img_n * 4); e->feat = plat_alloc((size_t)2 * c->dim * 4);
    e->TAPS = plat_alloc(e->ts * 2 * e->B); e->rec = plat_alloc(e->rec_n * e->B); e->segm = plat_alloc((size_t)c->npatch * 4);
    if (!e->glob || !e->blk || !e->seed || !wsm || !e->X || !e->img || !e->feat || !e->TAPS || !e->rec || !e->segm) {
        plat_log("out of memory (batch %d)\n", e->B); return -1;
    }
    cs_ws_init(c, &e->w, wsm);
    if (plat_pread(e->fm, e->glob, glob_n, c->h[H_GLOB_OFF])) { plat_log("read error (global)\n"); return -1; }
    plat_log("model: %d blocks, dim %d, %d tokens | batch %d | weights per block %.1f MB\n",
             c->blocks, c->dim, c->T, e->B, e->blk_n / 1e6);
    return 0;
}

void cs_engine_embed(cs_engine *e, int slot) { cs_embed(&e->c, e->glob, e->img, e->X + (size_t)slot * e->xs); }

int cs_engine_run(cs_engine *e, int nb, const uint32_t *index, int verbose)
{
    cs_cfg *c = &e->c; double tb = plat_time();
    for (int k = 0; k < c->blocks; k++) {
        double tl = plat_time();
        if (plat_pread(e->fm, e->blk, e->blk_n, c->h[H_BLK_OFF] + (uint64_t)k * e->blk_n)) { plat_log("read error (block %d)\n", k); return -1; }
        plat_after_load(e->blk, e->blk_n);
        e->tload += plat_time() - tl;
        for (int i = 0; i < nb; i++) {
            float *x = e->X + (size_t)i * e->xs;
            cs_block(c, e->blk, x, &e->w, plat_gemm, NULL);
            for (int t = 0; t < 3; t++)
                if (c->taps[t] == k) cs_store_tap(c, x, e->TAPS + (size_t)i * e->ts + (size_t)t * c->npatch * c->dim);
        }
        if (verbose) plat_log("  block %2d/%d done (%.0f s)\n", k + 1, c->blocks, plat_time() - tb);
    }
    for (int i = 0; i < nb; i++) {
        double lg, pr; float *x = e->X + (size_t)i * e->xs;
        cs_final(c, e->glob, x, e->feat, &lg, &pr);
        cs_store_tap(c, x, e->TAPS + (size_t)i * e->ts + (size_t)3 * c->npatch * c->dim);
        uint8_t *r = cs_engine_record(e, i); uint32_t pred = pr >= c->cls_thr;
        float lf = (float)lg, pf = (float)pr;
        memcpy(r, &index[i], 4); memcpy(r + 4, &lf, 4); memcpy(r + 8, &pf, 4); memcpy(r + 12, &pred, 4);
    }
    if (e->do_seg)
        for (int s = 0; s < c->nseeds; s++) {
            double tl = plat_time();
            if (plat_pread(e->fm, e->seed, e->seed_n, c->h[H_SEED_OFF] + (uint64_t)s * e->seed_n)) { plat_log("read error (seg head)\n"); return -1; }
            e->tload += plat_time() - tl;
            for (int i = 0; i < nb; i++) {
                cs_seg(c, e->seed, e->TAPS + (size_t)i * e->ts, e->segm, &e->w);
                memcpy(cs_engine_record(e, i) + 16 + (size_t)s * c->npatch * 4, e->segm, (size_t)c->npatch * 4);
            }
            if (verbose) plat_log("  segmentation head %d/%d done (%.0f s)\n", s + 1, c->nseeds, plat_time() - tb);
        }
    return 0;
}

/* ---------------------------------------------------------------- SD-card front end */
int cs_run(const cs_run_args *a)
{
    cs_engine e;
    cs_file *fi = plat_open(a->input, 0);
    if (!fi) { plat_log("cannot open %s\n", a->input); return -1; }
    in_hdr ih;
    if (plat_pread(fi, &ih, sizeof ih, 0) || memcmp(ih.magic, "CSINPUT1", 8) || ih.ch != 3) { plat_log("input file: bad header\n"); return -1; }
    int start = a->start < 0 ? 0 : a->start, count = a->count;
    if (count <= 0 || start + count > (int)ih.n) count = (int)ih.n - start;
    if (cs_engine_open(&e, a->model, a->batch > count ? count : a->batch, a->do_seg)) return -1;
    if ((int)ih.h != e.c.img || (int)ih.w != e.c.img) { plat_log("input tiles are %ux%u, model wants %d\n", ih.h, ih.w, e.c.img); return -1; }
    cs_file *fo = plat_open(a->output, 1);
    if (!fo) { plat_log("cannot create %s\n", a->output); return -1; }
    out_hdr oh; memset(&oh, 0, sizeof oh); memcpy(oh.magic, "CSRESLT1", 8);
    oh.n = count; oh.nseeds = a->do_seg ? e.c.nseeds : 0; oh.grid = e.c.grid; oh.version = 1;
    plat_write(fo, &oh, sizeof oh);
    plat_log("tiles %d..%d from %s\n", start, start + count - 1, a->input);

    static uint32_t idx[1024];
    double t0 = plat_time();
    for (int b0 = 0; b0 < count; b0 += e.B) {
        int nb = count - b0 < e.B ? count - b0 : e.B;
        for (int i = 0; i < nb; i++) {
            idx[i] = start + b0 + i;
            if (plat_pread(fi, e.img, e.img_n * 4, sizeof(in_hdr) + (uint64_t)idx[i] * e.img_n * 4)) { plat_log("read error (tile)\n"); return -1; }
            cs_engine_embed(&e, i);
        }
        plat_log("batch %d: %d tiles\n", b0 / e.B + 1, nb);
        if (cs_engine_run(&e, nb, idx, 1)) return -1;
        for (int i = 0; i < nb; i++) {
            uint8_t *r = cs_engine_record(&e, i); float p; memcpy(&p, r + 8, 4);
            if (plat_write(fo, r, e.rec_n)) { plat_log("write error\n"); return -1; }
            plat_log("tile %4u  p=%.4f  %s\n", idx[i], p, p >= e.c.cls_thr ? "CANCER" : "normal");
        }
        double el = plat_time() - t0; int done = b0 + nb;
        plat_log("[%d/%d] %.1f s/tile (SD loading %.0f s total), ETA %.0f min\n", done, count, el / done, e.tload,
                 el / done * (count - done) / 60.0);
    }
    plat_close(fo); plat_close(fi);
    plat_log("DONE: %d tiles in %.0f s (%.2f s/tile)\n", count, plat_time() - t0, (plat_time() - t0) / count);
    return 0;
}

/* ---------------------------------------------------------------- CRC-32 (same as Python zlib.crc32) */
uint32_t cs_crc32(uint32_t crc, const void *p, size_t n)
{
    static uint32_t tab[256]; static int init = 0;
    if (!init) {
        for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1; tab[i] = c; }
        init = 1;
    }
    const uint8_t *b = p; crc = ~crc;
    while (n--) crc = tab[(crc ^ *b++) & 0xFF] ^ (crc >> 8);
    return ~crc;
}
