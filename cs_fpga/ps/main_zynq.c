/* CancerScope on the ALINX AX7Z020B (Zynq-7020) - bare-metal program for the ARM (PS).
 *
 * Two modes (CS_MODE below):
 *   UART (default): images come from the PC over the USB-UART (fpga/tools/uart_client.py) and the results go
 *                   back the same way. SD card needs only CSMODEL.BIN (+ GEMMQKV.BIN, GEMMFC2.BIN self-test).
 *   SD:             images from FOLD3IN.BIN on the SD card, results to RESULTS.BIN on the card.
 * Console + data: USB-UART (MINI USB, CP2102) at CS_UART_BAUD (921600 by default), 8N1.
 *
 * Vitis BSP: standalone, library xilffs.  Linker script: stack >= 0x100000 (1 MB).
 */
#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include "xparameters.h"
#include "xil_cache.h"
#include "xil_types.h"
#include "xtime_l.h"
#include "ff.h"
#include "xcs_gemm.h"
#include "xuartps.h"
#include "cs_run.h"

/* ------------------------------------------------------------- settings */
#define CS_MODE_UART 1
#define CS_MODE_SD   2
#ifndef CS_MODE
#define CS_MODE    CS_MODE_UART
#endif
#ifndef CS_UART_BAUD
#define CS_UART_BAUD 921600    /* the PC client must use the same (--baud). 115200 also works, 8x slower */
#endif
#ifndef CS_BATCH
#define CS_BATCH   64          /* tiles per batch: ~4 MB each. 64 fits 512 MB; use 160 on a 1 GB board */
#endif
#ifndef CS_START
#define CS_START   0
#endif
#ifndef CS_COUNT
#define CS_COUNT   0           /* 0 = all tiles in FOLD3IN.BIN */
#endif
#ifndef CS_DO_SEG
#define CS_DO_SEG  1           /* 0 = classification only (faster) */
#endif
#define MEM_START  0x01000000u /* bump allocator: 16 MB .. end of DDR (program lives below 16 MB) */
#ifdef XPAR_PS7_DDR_0_S_AXI_HIGHADDR
#define MEM_END    (XPAR_PS7_DDR_0_S_AXI_HIGHADDR + 1u - 0x00100000u)
#else
#define MEM_END    0x1FF00000u
#endif

static FATFS fs;
static XUartPs uart;
static XCs_gemm gemm;
static UINTPTR mem_next = MEM_START;

/* ------------------------------------------------------------- platform functions for cs_run.c */
struct cs_file { FIL f; int used; };
static struct cs_file files[4];

cs_file *plat_open(const char *path, int write)
{
    for (int i = 0; i < 4; i++)
        if (!files[i].used) {
            if (f_open(&files[i].f, path, write ? (FA_CREATE_ALWAYS | FA_WRITE) : FA_READ) != FR_OK) return NULL;
            files[i].used = 1; return &files[i];
        }
    return NULL;
}

int plat_pread(cs_file *f, void *buf, size_t n, uint64_t off)
{
    if (f_lseek(&f->f, (FSIZE_t)off) != FR_OK) return -1;
    uint8_t *p = buf;
    while (n) {                                   /* 8 MB chunks */
        UINT want = n > (8u << 20) ? (8u << 20) : (UINT)n, got = 0;
        if (f_read(&f->f, p, want, &got) != FR_OK || got != want) return -1;
        p += got; n -= got;
    }
    return 0;
}

int plat_write(cs_file *f, const void *buf, size_t n)
{
    UINT wr = 0;
    if (f_write(&f->f, buf, (UINT)n, &wr) != FR_OK || wr != n) return -1;
    return f_sync(&f->f) == FR_OK ? 0 : -1;       /* results survive a reset / power-off */
}

void plat_close(cs_file *f) { f_close(&f->f); f->used = 0; }

void *plat_alloc(size_t n)
{
    UINTPTR p = (mem_next + 63u) & ~(UINTPTR)63u;
    if (p + n > MEM_END) return NULL;
    mem_next = p + ((n + 63u) & ~(size_t)63u);
    return (void *)p;
}

void plat_after_load(const void *p, size_t n) { Xil_DCacheFlushRange((INTPTR)p, n); }

double plat_time(void) { XTime t; XTime_GetTime(&t); return (double)t / COUNTS_PER_SECOND; }

void plat_log(const char *fmt, ...) { va_list ap; va_start(ap, fmt); vprintf(fmt, ap); va_end(ap); fflush(stdout); }

/* ------------------------------------------------------------- UART (polling) */
size_t plat_uart_read(void *buf, size_t n, int timeout_ms)
{
    uint8_t *p = buf; size_t got = 0;
    XTime t0, t; XTime_GetTime(&t0);
    const XTime limit = (XTime)timeout_ms * (COUNTS_PER_SECOND / 1000);
    while (got < n) {
        if (XUartPs_IsReceiveData(uart.Config.BaseAddress)) {
            p[got++] = XUartPs_ReadReg(uart.Config.BaseAddress, XUARTPS_FIFO_OFFSET);
            XTime_GetTime(&t0);                    /* the timeout is per byte */
        } else {
            XTime_GetTime(&t);
            if (t - t0 > limit) break;
        }
    }
    return got;
}

void plat_uart_write(const void *buf, size_t n)
{
    const uint8_t *p = buf;
    for (size_t i = 0; i < n; i++) XUartPs_SendByte(uart.Config.BaseAddress, p[i]);
}

static int uart_init(void)
{
#ifdef SDT
    XUartPs_Config *cfg = XUartPs_LookupConfig(STDOUT_BASEADDRESS);
#else
    XUartPs_Config *cfg = XUartPs_LookupConfig(XPAR_XUARTPS_0_DEVICE_ID);
#endif
    if (!cfg || XUartPs_CfgInitialize(&uart, cfg, cfg->BaseAddress) != XST_SUCCESS) return -1;
    return XUartPs_SetBaudRate(&uart, CS_UART_BAUD) == XST_SUCCESS ? 0 : -1;
}

/* INT8 GEMM on the PL. The HP ports are not cache-coherent: flush what the CPU wrote, invalidate what the PL wrote. */
void plat_gemm(const int8_t *A, const int8_t *W, int32_t *C, int M, int N, int K, void *ctx)
{
    (void)ctx;
    Xil_DCacheFlushRange((INTPTR)A, (unsigned)(M * K));
    Xil_DCacheFlushRange((INTPTR)C, (unsigned)(M * N * 4));
    XCs_gemm_Set_A(&gemm, (UINTPTR)A);
    XCs_gemm_Set_W(&gemm, (UINTPTR)W);
    XCs_gemm_Set_C(&gemm, (UINTPTR)C);
    XCs_gemm_Set_M(&gemm, M);
    XCs_gemm_Set_N(&gemm, N);
    XCs_gemm_Set_K(&gemm, K);
    XCs_gemm_Start(&gemm);
    while (!XCs_gemm_IsDone(&gemm)) { }
    Xil_DCacheInvalidateRange((INTPTR)C, (unsigned)(M * N * 4));
}

/* ------------------------------------------------------------- PL self-tests */
static int test_random(void)
{
    const int M = 264, N = 256, K = 128;
    int8_t *A = plat_alloc(M * K), *W = plat_alloc(N * K);
    int32_t *C = plat_alloc(M * N * 4), *R = plat_alloc(M * N * 4);
    uint32_t s = 12345;
    for (int i = 0; i < M * K; i++) { s = s * 1103515245u + 12345u; A[i] = (int8_t)((s >> 16) % 255 - 127); }
    for (int i = 0; i < N * K; i++) { s = s * 1103515245u + 12345u; W[i] = (int8_t)((s >> 16) % 255 - 127); }
    Xil_DCacheFlushRange((INTPTR)W, N * K);
    double t0 = plat_time();
    plat_gemm(A, W, C, M, N, K, NULL);
    double t1 = plat_time();
    cs_gemm_ref(A, W, R, M, N, K, NULL);
    double t2 = plat_time();
    int bad = 0;
    for (int i = 0; i < M * N; i++) bad += C[i] != R[i];
    printf("PL self-test (random %dx%dx%d): %s - PL %.2f ms (%.2f GMAC/s), ARM %.1f ms\n", M, N, K,
           bad ? "FAIL" : "PASS", (t1 - t0) * 1e3, (double)M * N * K / (t1 - t0) / 1e9, (t2 - t1) * 1e3);
    mem_next = (UINTPTR)A;                        /* give the memory back */
    return bad;
}

static int test_file(const char *path)
{
    cs_file *f = plat_open(path, 0);
    if (!f) return 0;                             /* optional */
    uint32_t h[6];
    if (plat_pread(f, h, 24, 0) || memcmp(h, "CSGEMM01", 8)) { plat_close(f); printf("%s: bad file\n", path); return 1; }
    int M = h[2], N = h[3], K = h[4];
    UINTPTR keep = mem_next;
    int8_t *A = plat_alloc((size_t)M * K), *W = plat_alloc((size_t)N * K);
    int32_t *C = plat_alloc((size_t)M * N * 4), *R = plat_alloc((size_t)M * N * 4);
    int err = !A || !W || !C || !R || plat_pread(f, A, (size_t)M * K, 24) || plat_pread(f, W, (size_t)N * K, 24 + (uint64_t)M * K) ||
              plat_pread(f, R, (size_t)M * N * 4, 24 + (uint64_t)M * K + (uint64_t)N * K);
    plat_close(f);
    if (err) { printf("%s: read error\n", path); return 1; }
    Xil_DCacheFlushRange((INTPTR)W, (size_t)N * K);
    double t0 = plat_time();
    plat_gemm(A, W, C, M, N, K, NULL);
    double t = plat_time() - t0;
    long bad = 0;
    for (long i = 0; i < (long)M * N; i++) bad += C[i] != R[i];
    printf("PL golden test %s (M=%d N=%d K=%d): %s (%ld mismatches), %.1f ms = %.2f GMAC/s\n", path, M, N, K,
           bad ? "FAIL" : "PASS - bit exact", bad, t * 1e3, (double)M * N * K / t / 1e9);
    mem_next = keep;
    return bad != 0;
}

int main(void)
{
    if (uart_init()) return 1;                    /* from here on the console runs at CS_UART_BAUD */
    printf("\r\n=== CancerScope INT8 on Zynq-7020 (AX7Z020B), UART %d baud ===\r\n", CS_UART_BAUD);
#if defined(SDT) && defined(XPAR_XCS_GEMM_0_BASEADDR)          /* Vitis Unified (system device tree) */
    int st = XCs_gemm_Initialize(&gemm, XPAR_XCS_GEMM_0_BASEADDR);
#elif defined(SDT)
    int st = XCs_gemm_Initialize(&gemm, XPAR_CS_GEMM_0_BASEADDR);
#else
    int st = XCs_gemm_Initialize(&gemm, XPAR_CS_GEMM_0_DEVICE_ID);
#endif
    if (st != XST_SUCCESS) { printf("accelerator not found (check the bitstream)\n"); return 1; }
    if (test_random()) { printf("STOP: the PL GEMM does not match the ARM result\n"); return 1; }
    if (f_mount(&fs, "0:/", 1) != FR_OK) { printf("SD card: mount failed (FAT32 card in the slot?)\n"); return 1; }
    if (test_file("0:/GEMMQKV.BIN") | test_file("0:/GEMMFC2.BIN")) { printf("STOP: golden GEMM mismatch\n"); return 1; }
    printf("memory for the model: %u MB free, batch %d\n", (unsigned)((MEM_END - mem_next) >> 20), CS_BATCH);

#if CS_MODE == CS_MODE_UART
    printf("mode: images from the PC over the UART (run fpga/tools/uart_client.py on the PC)\n");
    return cs_uart_serve("0:/CSMODEL.BIN", CS_BATCH, CS_DO_SEG);
#else
    cs_run_args a = { "0:/CSMODEL.BIN", "0:/FOLD3IN.BIN", "0:/RESULTS.BIN", CS_START, CS_COUNT, CS_BATCH, CS_DO_SEG };
    int r = cs_run(&a);
    printf(r ? "FAILED (%d)\n" : "finished - copy RESULTS.BIN to the PC\n", r);
    return r;
#endif
}
