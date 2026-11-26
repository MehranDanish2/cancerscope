/* CancerScope UART front end: the PC sends preprocessed tiles over the serial port, the board runs them in a
 * batch and sends the results back. The model stays on the SD card (CSMODEL.BIN), only images and results travel.
 *
 * Every packet (both directions):  0xA5 0x5A | type u8 | length u32 | payload | crc32(payload) u32   (little-endian)
 * Text written by plat_log() is sent as plain ASCII between packets (it never contains the byte 0xA5).
 *
 *   PC -> board                           board -> PC
 *   'H' hello                             'I' info: "CSUART01", version, img, nseeds, grid, max batch, rec bytes,
 *                                             cutoff, seg threshold, temperature
 *   'B' begin batch: u32 n                'A' ack: u32 index (0xFFFFFFFF = none), u32 status
 *   'M' image: u32 index + f32[3][img][img]   'A' ack (status 0 ok, 1 bad crc, 2 timeout, 3 bad size, 4 batch full)
 *   'R' run the batch                     'O' one result per image (same record as RESULTS.BIN), then
 *                                         'D' done: u32 n, f32 seconds
 *                                         'E' error: text
 */
#include "cs_run.h"
#include <string.h>

#define PKT_TIMEOUT_MS 1500

static void send_packet(uint8_t type, const void *payload, uint32_t len)
{
    uint8_t h[7] = {0xA5, 0x5A, type, (uint8_t)len, (uint8_t)(len >> 8), (uint8_t)(len >> 16), (uint8_t)(len >> 24)};
    uint32_t crc = cs_crc32(0, payload, len);
    plat_uart_write(h, 7);
    if (len) plat_uart_write(payload, len);
    plat_uart_write(&crc, 4);
}

static void send_ack(uint32_t index, uint32_t status) { uint32_t p[2] = {index, status}; send_packet('A', p, 8); }
static void send_err(const char *msg) { send_packet('E', msg, (uint32_t)strlen(msg)); }

/* 0 ok, -1 bad crc, -2 timeout, -3 too large (payload skipped) */
static int recv_packet(uint8_t *type, uint8_t *buf, uint32_t cap, uint32_t *len)
{
    uint8_t b = 0, prev = 0, h[5];
    for (;;) {                                                      /* hunt for the sync bytes, wait forever */
        if (plat_uart_read(&b, 1, 1000) != 1) continue;
        if (prev == 0xA5 && b == 0x5A) break;
        prev = b;
    }
    if (plat_uart_read(h, 5, PKT_TIMEOUT_MS) != 5) return -2;
    *type = h[0];
    *len = (uint32_t)h[1] | ((uint32_t)h[2] << 8) | ((uint32_t)h[3] << 16) | ((uint32_t)h[4] << 24);
    if (*len > cap) return -3;
    if (*len && plat_uart_read(buf, *len, PKT_TIMEOUT_MS) != *len) return -2;
    uint32_t crc;
    if (plat_uart_read(&crc, 4, PKT_TIMEOUT_MS) != 4) return -2;
    return crc == cs_crc32(0, buf, *len) ? 0 : -1;
}

int cs_uart_serve(const char *model, int batch, int do_seg)
{
    static cs_engine e;
    static uint32_t idx[1024];
    if (cs_engine_open(&e, model, batch, do_seg)) { send_err("model could not be opened (CSMODEL.BIN on the SD card?)"); return -1; }
    uint32_t cap = 8 + (uint32_t)e.img_n * 4;
    uint8_t *rx = plat_alloc(cap);
    if (!rx) { send_err("out of memory"); return -1; }
    int expected = 0, got = 0;
    plat_log("READY - waiting for images on the UART (max %d per batch)\n", e.B);

    for (;;) {
        uint8_t type = 0; uint32_t len = 0;
        int r = recv_packet(&type, rx, cap, &len);
        if (r == -2) { send_ack(0xFFFFFFFFu, 2); continue; }
        if (r == -3) { send_ack(0xFFFFFFFFu, 3); continue; }
        if (r == -1) { send_ack(0xFFFFFFFFu, 1); continue; }
        switch (type) {
        case 'H': {
            uint32_t info[12]; float f;
            memcpy(info, "CSUART01", 8);
            info[2] = 1; info[3] = e.c.img; info[4] = e.do_seg ? e.c.nseeds : 0; info[5] = e.c.grid;
            info[6] = e.B; info[7] = (uint32_t)e.rec_n;
            f = e.c.cls_thr; memcpy(&info[8], &f, 4);
            f = e.c.seg_thr; memcpy(&info[9], &f, 4);
            f = e.c.temp; memcpy(&info[10], &f, 4);
            info[11] = 0;
            send_packet('I', info, sizeof info);
            break;
        }
        case 'B': {
            uint32_t n = 0;
            if (len == 4) memcpy(&n, rx, 4);
            if (len != 4 || n < 1 || (int)n > e.B) { send_err("batch size out of range"); break; }
            expected = (int)n; got = 0;
            send_ack(0xFFFFFFFFu, 0);
            break;
        }
        case 'M': {
            uint32_t i; memcpy(&i, rx, 4);
            if (len != 4 + e.img_n * 4) { send_ack(i, 3); break; }
            if (got >= expected) { send_ack(i, 4); break; }
            memcpy(e.img, rx + 4, e.img_n * 4);
            idx[got] = i;
            cs_engine_embed(&e, got);
            got++;
            send_ack(i, 0);
            break;
        }
        case 'R': {
            if (got == 0) { send_err("no images in the batch"); break; }
            double t0 = plat_time();
            plat_log("running %d image(s)\n", got);
            if (cs_engine_run(&e, got, idx, 1)) { send_err("run failed (SD card read error?)"); got = expected = 0; break; }
            for (int s = 0; s < got; s++) send_packet('O', cs_engine_record(&e, s), (uint32_t)e.rec_n);
            uint32_t d[2]; float sec = (float)(plat_time() - t0);
            d[0] = (uint32_t)got; memcpy(&d[1], &sec, 4);
            send_packet('D', d, 8);
            plat_log("batch done: %d image(s) in %.0f s\n", got, sec);
            got = expected = 0;
            break;
        }
        default:
            send_err("unknown packet");
        }
    }
}
