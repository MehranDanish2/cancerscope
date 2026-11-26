/* PC version of the board program: same runner, same model code, software INT8 GEMM.
 * Build:  gcc -O3 -std=c99 -ffp-contract=off -I../ps plat_host.c ../ps/cs_model.c ../ps/cs_run.c -lm -o cs_host
 * Run:    ./cs_host CSMODEL.BIN FOLD3IN.BIN RESULTS.BIN [start] [count] [batch] [seg 0/1]
 *         ./cs_host --uart 5555 CSMODEL.BIN [batch] [seg]   (UART mode, PC client connects to socket://localhost:5555)
 *  Windows (MinGW): add -lws2_32 */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "cs_run.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <time.h>
#include <string.h>
#ifdef _WIN32
#include <winsock2.h>
typedef SOCKET sock_t;
#define SOCK_BAD INVALID_SOCKET
#else
#include <sys/socket.h>
#include <sys/select.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
typedef int sock_t;
#define SOCK_BAD (-1)
#endif

struct cs_file { FILE *f; };

cs_file *plat_open(const char *path, int write)
{
    FILE *f = fopen(path, write ? "wb" : "rb");
    if (!f) return NULL;
    cs_file *r = malloc(sizeof *r); r->f = f; return r;
}
int plat_pread(cs_file *f, void *buf, size_t n, uint64_t off)
{
#ifdef _WIN32
    if (_fseeki64(f->f, (long long)off, SEEK_SET)) return -1;
#else
    if (fseeko(f->f, (off_t)off, SEEK_SET)) return -1;
#endif
    return fread(buf, 1, n, f->f) == n ? 0 : -1;
}
int plat_write(cs_file *f, const void *buf, size_t n) { return fwrite(buf, 1, n, f->f) == n ? 0 : -1; }
void plat_close(cs_file *f) { fclose(f->f); free(f); }
void *plat_alloc(size_t n)
{
    void *p = NULL;
#ifdef _WIN32
    p = _aligned_malloc((n + 63) & ~(size_t)63, 64);
#else
    if (posix_memalign(&p, 64, (n + 63) & ~(size_t)63)) p = NULL;
#endif
    return p;
}
void plat_after_load(const void *p, size_t n) { (void)p; (void)n; }
double plat_time(void) { return (double)clock() / CLOCKS_PER_SEC; }
void plat_log(const char *fmt, ...) { va_list ap; va_start(ap, fmt); vprintf(fmt, ap); va_end(ap); fflush(stdout); }
#ifdef CS_HLS_GEMM
void cs_gemm_hls(const int8_t *A, const int8_t *W, int32_t *C, int M, int N, int K);
void plat_gemm(const int8_t *A, const int8_t *W, int32_t *C, int M, int N, int K, void *ctx) { (void)ctx; cs_gemm_hls(A, W, C, M, N, K); }
#else
void plat_gemm(const int8_t *A, const int8_t *W, int32_t *C, int M, int N, int K, void *ctx) { cs_gemm_ref(A, W, C, M, N, K, ctx); }
#endif

/* ---- UART emulated by a TCP socket (PC client: --port socket://localhost:PORT). Works on Linux and Windows. */
static sock_t uart_fd = SOCK_BAD;
size_t plat_uart_read(void *buf, size_t n, int timeout_ms)
{
    size_t got = 0;
    while (got < n) {
        fd_set rs; FD_ZERO(&rs); FD_SET(uart_fd, &rs);
        struct timeval tv = { timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
        if (select((int)uart_fd + 1, &rs, NULL, NULL, &tv) <= 0) break;   /* timeout: no byte within timeout_ms */
        int r = recv(uart_fd, (char *)buf + got, (int)(n - got), 0);
        if (r <= 0) { plat_log("PC client disconnected - virtual board stops\n"); exit(0); }
        got += (size_t)r;
    }
    return got;
}
void plat_uart_write(const void *buf, size_t n)
{
    const char *p = buf;
    while (n) { int w = send(uart_fd, p, (int)n, 0); if (w <= 0) exit(0); p += w; n -= (size_t)w; }
}

static int serve_tcp(int port, const char *model, int batch, int seg)
{
#ifdef _WIN32
    WSADATA wd; if (WSAStartup(MAKEWORD(2, 2), &wd)) { printf("WSAStartup failed\n"); return 1; }
#endif
    sock_t s = socket(AF_INET, SOCK_STREAM, 0); int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, sizeof one);
    struct sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_port = htons((unsigned short)port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 1)) { printf("cannot open port %d\n", port); return 1; }
    plat_log("VIRTUAL BOARD ready: emulated UART on socket://localhost:%d - start uart_client.py now\n", port);
    uart_fd = accept(s, NULL, NULL);
    plat_log("PC client connected\n");
    return cs_uart_serve(model, batch, seg) ? 2 : 0;
}

int main(int argc, char **argv)
{
    if (argc >= 4 && !strcmp(argv[1], "--uart"))
        return serve_tcp(atoi(argv[2]), argv[3], argc > 4 ? atoi(argv[4]) : 8, argc > 5 ? atoi(argv[5]) : 1);
    if (argc < 4) {
        printf("usage: %s CSMODEL.BIN FOLD3IN.BIN RESULTS.BIN [start] [count] [batch] [seg]\n"
               "       %s --uart PORT CSMODEL.BIN [batch] [seg]     (board UART emulated on a TCP socket)\n", argv[0], argv[0]);
        return 1;
    }
    cs_run_args a = { argv[1], argv[2], argv[3], argc > 4 ? atoi(argv[4]) : 0, argc > 5 ? atoi(argv[5]) : 0,
                      argc > 6 ? atoi(argv[6]) : 8, argc > 7 ? atoi(argv[7]) : 1 };
    return cs_run(&a) ? 2 : 0;
}
