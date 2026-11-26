/* CancerScope runner.
 * The engine streams CSMODEL.BIN block by block and pushes a batch of tiles through each block,
 * so the 637 MB of INT8 weights never need to be in memory at once (fits a 512 MB board).
 * Two front ends use it:
 *   cs_run()        - tiles from FOLD3IN.BIN on the SD card, results to RESULTS.BIN
 *   cs_uart_serve() - tiles sent from the PC over the UART, results sent back over the UART
 * The platform (PC or Zynq bare-metal) supplies the plat_* functions. */
#ifndef CS_RUN_H
#define CS_RUN_H
#include <stdint.h>
#include <stddef.h>
#include "cs_model.h"

/* ---------------------------------------------------------------- platform */
typedef struct cs_file cs_file;
cs_file *plat_open(const char *path, int write);
int      plat_pread(cs_file *f, void *buf, size_t n, uint64_t off);   /* 0 = ok */
int      plat_write(cs_file *f, const void *buf, size_t n);           /* 0 = ok, appends */
void     plat_close(cs_file *f);
void    *plat_alloc(size_t n);                                         /* 64-byte aligned, never freed */
void     plat_after_load(const void *p, size_t n);                    /* weights written by CPU/SD -> visible to PL */
double   plat_time(void);                                              /* seconds */
void     plat_log(const char *fmt, ...);
void     plat_gemm(const int8_t *A, const int8_t *W, int32_t *C, int M, int N, int K, void *ctx);
/* UART (only needed for cs_uart_serve): read up to n bytes, waiting at most timeout_ms for each byte;
 * returns the number of bytes read. write sends all n bytes. */
size_t   plat_uart_read(void *buf, size_t n, int timeout_ms);
void     plat_uart_write(const void *buf, size_t n);

/* ---------------------------------------------------------------- engine */
typedef struct {
    cs_cfg c;
    cs_file *fm;
    int B, do_seg;
    uint8_t *glob, *blk, *seed, *rec;
    float *X, *img, *feat, *segm;
    uint16_t *TAPS;
    size_t xs, ts, img_n, rec_n, blk_n, seed_n;
    cs_ws w;
    double tload;
} cs_engine;

int  cs_engine_open(cs_engine *e, const char *model_path, int batch, int do_seg);
/* put one preprocessed tile (float32 [3][IMG][IMG]) in e->img, then embed it into batch slot i */
void cs_engine_embed(cs_engine *e, int slot);
/* run the nb embedded tiles through all blocks, classifier and seg heads; results in record(slot) */
int  cs_engine_run(cs_engine *e, int nb, const uint32_t *index, int verbose);
static inline uint8_t *cs_engine_record(cs_engine *e, int slot) { return e->rec + (size_t)slot * e->rec_n; }
/* record layout: u32 index, f32 logit, f32 prob, u32 decision, f32 seg[nseeds][grid*grid] (if seg on) */

/* ---------------------------------------------------------------- front ends */
typedef struct {
    const char *model, *input, *output;
    int start, count, batch, do_seg;
} cs_run_args;

int cs_run(const cs_run_args *a);                       /* SD-card files in, RESULTS.BIN out */
int cs_uart_serve(const char *model, int batch, int do_seg);   /* never returns unless the model fails to open */
uint32_t cs_crc32(uint32_t crc, const void *p, size_t n);
#endif
