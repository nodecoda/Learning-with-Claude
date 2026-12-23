/*
 * 14_dma_pingpong.c — host 模拟 DMA ping-pong、cache clean/invalidate 与伪共享
 * 编译: gcc -std=c11 -O2 -Wall -Wextra -o 14_dma_pingpong 14_dma_pingpong.c
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define HALF_SAMPLES 8u
#define HALF_BYTES   (HALF_SAMPLES * sizeof(uint16_t)) /* 16 B */
#define CACHE_LINE   32u
#define CACHE_LINES  8u

/* ================= 一个极简直接映射 cache 模型 ================= */
typedef struct {
    int valid;
    int dirty;
    uintptr_t tag;                 /* cache line 基址 */
    uint8_t data[CACHE_LINE];
} CacheLine;

static CacheLine g_cache[CACHE_LINES];
static unsigned g_cache_clean_ops;
static unsigned g_cache_inv_ops;

static void cache_reset(void) {
    memset(g_cache, 0, sizeof(g_cache));
    g_cache_clean_ops = 0;
    g_cache_inv_ops = 0;
}

static CacheLine *cache_line_for(uintptr_t addr) {
    uintptr_t base = addr & ~(uintptr_t)(CACHE_LINE - 1u);
    size_t idx = (base / CACHE_LINE) % CACHE_LINES;
    CacheLine *l = &g_cache[idx];
    if (!l->valid || l->tag != base) {
        if (l->valid && l->dirty) {
            memcpy((void *)l->tag, l->data, CACHE_LINE); /* 驱逐时写回 */
        }
        memcpy(l->data, (const void *)base, CACHE_LINE);
        l->tag = base;
        l->valid = 1;
        l->dirty = 0;
    }
    return l;
}

static uint16_t cpu_read16(volatile uint16_t *p) {
    uintptr_t addr = (uintptr_t)p;
    CacheLine *l = cache_line_for(addr);
    uint16_t v;
    memcpy(&v, l->data + (addr & (CACHE_LINE - 1u)), sizeof(v));
    return v;
}

static void cpu_write16(volatile uint16_t *p, uint16_t v) {
    uintptr_t addr = (uintptr_t)p;
    CacheLine *l = cache_line_for(addr);
    memcpy(l->data + (addr & (CACHE_LINE - 1u)), &v, sizeof(v));
    l->dirty = 1;
}

static void cache_clean_range(void *p, size_t bytes) {
    uintptr_t start = (uintptr_t)p & ~(uintptr_t)(CACHE_LINE - 1u);
    uintptr_t end = (uintptr_t)p + bytes;
    for (uintptr_t a = start; a < end; a += CACHE_LINE) {
        size_t idx = (a / CACHE_LINE) % CACHE_LINES;
        CacheLine *l = &g_cache[idx];
        if (l->valid && l->tag == a && l->dirty) {
            memcpy((void *)l->tag, l->data, CACHE_LINE);
            l->dirty = 0;
            g_cache_clean_ops++;
        }
    }
}

static void cache_invalidate_range(void *p, size_t bytes) {
    uintptr_t start = (uintptr_t)p & ~(uintptr_t)(CACHE_LINE - 1u);
    uintptr_t end = (uintptr_t)p + bytes;
    for (uintptr_t a = start; a < end; a += CACHE_LINE) {
        size_t idx = (a / CACHE_LINE) % CACHE_LINES;
        CacheLine *l = &g_cache[idx];
        if (l->valid && l->tag == a) {
            l->valid = 0;
            l->dirty = 0;
            g_cache_inv_ops++;
        }
    }
}

/* ================= DMA 模型：绕过 cache 直接读写内存 ================= */
static uint32_t g_adc_reg = 0x40012340u; /* 假想 ADC 数据寄存器 */

typedef struct {
    uintptr_t src;
    uintptr_t dst;
    uint32_t count;  /* 传输次数（半缓冲） */
    uint32_t ctrl;   /* CIRC | HTIE | TCIE | 16-bit */
} DmaDesc;

static void dma_write_mem(volatile uint16_t *p, uint16_t v) {
    *p = v; /* DMA 总线主控访问 SRAM，不经过 CPU cache */
}

static uint16_t dma_read_mem(volatile uint16_t *p) {
    return *p;
}

/* ================= ping-pong ================= */
typedef struct {
    volatile uint16_t *half[2];
    uint16_t next_sample;
    unsigned pos;
    int active;
    int laps;
} DmaPP;

typedef void (*half_cb)(int half, int lap, void *ctx);

static void dma_desc_print(const DmaDesc *d) {
    printf("descriptor: src=0x%08llX dst=0x%08llX count=%u ctrl=0x%X\n",
           (unsigned long long)d->src, (unsigned long long)d->dst,
           d->count, d->ctrl);
}

static void dma_run(DmaPP *d, unsigned samples, half_cb cb, void *ctx) {
    for (unsigned i = 0; i < samples; i++) {
        d->half[d->active][d->pos++] = d->next_sample++;
        if (d->pos == HALF_SAMPLES) {
            int done = d->active;
            d->pos = 0;
            d->active ^= 1;
            int lap = d->laps;
            if (d->active == 0) d->laps++;
            cb(done, lap, ctx);
        }
    }
}

static void print_half(const char *tag, int half, int lap, volatile uint16_t *buf) {
    printf("%s lap=%d half=%d:", tag, lap, half);
    for (unsigned i = 0; i < HALF_SAMPLES; i++) {
        printf(" %u", cpu_read16(&buf[i]));
    }
    printf("\n");
}

struct pp_ctx {
    int events;
};

static _Alignas(64) uint16_t g_pp_half0[HALF_SAMPLES];
static _Alignas(64) uint16_t g_pp_half1[HALF_SAMPLES];
static _Alignas(32) uint16_t g_rx_buf[HALF_SAMPLES];
static _Alignas(32) uint16_t g_tx_buf[HALF_SAMPLES];
static _Alignas(32) uint16_t g_shared[2 * HALF_SAMPLES];

struct split_bufs {
    _Alignas(64) uint16_t h0[HALF_SAMPLES];
    uint8_t pad[64 - HALF_BYTES];
    _Alignas(64) uint16_t h1[HALF_SAMPLES];
};
static struct split_bufs g_split;


/* 正确的 RX 处理：DMA 完成半缓冲后先 invalidate，再让 CPU 读 */
static void on_half_ready(int half, int lap, void *arg) {
    struct pp_ctx *ctx = (struct pp_ctx *)arg;
    volatile uint16_t *buf = (half == 0) ? &g_pp_half0[0] : &g_pp_half1[0];
    cache_invalidate_range((void *)buf, HALF_BYTES);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    print_half((half == 0) ? "HT" : "TC", half, lap, buf);
    ctx->events++;
}

static void fill_mem(volatile uint16_t *p, unsigned n, uint16_t start) {
    for (unsigned i = 0; i < n; i++) p[i] = (uint16_t)(start + i);
}

int main(void) {
    printf("== alignment / descriptor ==\n");
    printf("half0 addr mod 64 = %llu, half1 addr mod 64 = %llu\n",
           (unsigned long long)((uintptr_t)g_pp_half0 % 64),
           (unsigned long long)((uintptr_t)g_pp_half1 % 64));
    DmaDesc desc = {
        .src = (uintptr_t)&g_adc_reg,
        .dst = (uintptr_t)g_pp_half0,
        .count = HALF_SAMPLES,
        .ctrl = 0x00001013u, /* 示意：CIRC | HTIE | TCIE | 16-bit */
    };
    dma_desc_print(&desc);

    printf("\n== ping-pong: DMA fills one half while CPU processes the other ==\n");
    cache_reset();
    fill_mem(g_pp_half0, HALF_SAMPLES, 0);
    fill_mem(g_pp_half1, HALF_SAMPLES, 0);
    DmaPP pp = {
        .half = {g_pp_half0, g_pp_half1},
        .next_sample = 0,
        .pos = 0,
        .active = 0,
        .laps = 0,
    };
    struct pp_ctx ctx = {0};
    dma_run(&pp, HALF_SAMPLES, on_half_ready, &ctx); /* HT */
    dma_run(&pp, HALF_SAMPLES, on_half_ready, &ctx); /* TC */
    dma_run(&pp, HALF_SAMPLES, on_half_ready, &ctx); /* HT, lap 1 */
    dma_run(&pp, HALF_SAMPLES, on_half_ready, &ctx); /* TC, lap 1 */
    printf("events=%d cache_inval_ops=%u\n", ctx.events, g_cache_inv_ops);

    printf("\n== RX: cache warm from old frame, DMA writes new frame ==\n");
    cache_reset();
    fill_mem(g_rx_buf, HALF_SAMPLES, 100);      /* 旧帧 100..107 */
    uint16_t cpu_view[HALF_SAMPLES];
    for (unsigned i = 0; i < HALF_SAMPLES; i++) {
        cpu_view[i] = cpu_read16(&g_rx_buf[i]); /* 预热 cache */
    }
    printf("CPU cached old frame: %u %u ... %u\n",
           cpu_view[0], cpu_view[1], cpu_view[HALF_SAMPLES - 1]);
    for (unsigned i = 0; i < HALF_SAMPLES; i++) {
        dma_write_mem(&g_rx_buf[i], (uint16_t)i); /* DMA 写 0..7 */
    }
    printf("after DMA, CPU read w/o invalidate: %u %u ... %u (stale)\n",
           cpu_read16(&g_rx_buf[0]), cpu_read16(&g_rx_buf[1]),
           cpu_read16(&g_rx_buf[HALF_SAMPLES - 1]));
    cache_invalidate_range(g_rx_buf, HALF_BYTES);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    printf("after invalidate, CPU read: %u %u ... %u (fresh)\n",
           cpu_read16(&g_rx_buf[0]), cpu_read16(&g_rx_buf[1]),
           cpu_read16(&g_rx_buf[HALF_SAMPLES - 1]));

    printf("\n== TX: CPU writes through cache, DMA reads memory ==\n");
    cache_reset();
    fill_mem(g_tx_buf, HALF_SAMPLES, 0); /* 内存里还是旧值 0..7 */
    for (unsigned i = 0; i < HALF_SAMPLES; i++) {
        cpu_write16(&g_tx_buf[i], (uint16_t)(0x100 + i)); /* 只进 cache，dirty */
    }
    printf("DMA read before clean: %u %u (stale)\n",
           dma_read_mem(&g_tx_buf[0]), dma_read_mem(&g_tx_buf[1]));
    cache_clean_range(g_tx_buf, HALF_BYTES);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    printf("DMA read after clean : 0x%X 0x%X (fresh)\n",
           dma_read_mem(&g_tx_buf[0]), dma_read_mem(&g_tx_buf[1]));

    printf("\n== false sharing: two halves in one 32 B cache line ==\n");
    cache_reset();
    fill_mem(g_shared, 2 * HALF_SAMPLES, 0);
    for (unsigned i = 0; i < HALF_SAMPLES; i++) {
        cpu_write16(&g_shared[i], 0xAAAA); /* CPU 写 half0 -> 整行 dirty */
    }
    for (unsigned i = 0; i < HALF_SAMPLES; i++) {
        dma_write_mem(&g_shared[HALF_SAMPLES + i], 0xBEEF); /* DMA 写 half1 */
    }
    printf("before clean: memory half1[0]=0x%X\n", dma_read_mem(&g_shared[HALF_SAMPLES]));
    cache_clean_range(g_shared, 2 * HALF_BYTES); /* 冲刷整行，覆盖 half1 */
    printf("after clean : memory half1[0]=0x%X (stale cache line overwrote DMA 0xBEEF)\n",
           dma_read_mem(&g_shared[HALF_SAMPLES]));

    printf("\n== fixed: each half on its own cache line ==\n");
    cache_reset();
    fill_mem(g_split.h0, HALF_SAMPLES, 0);
    fill_mem(g_split.h1, HALF_SAMPLES, 0);
    printf("h0 mod 64 = %llu, h1 mod 64 = %llu, distance = %lld B\n",
           (unsigned long long)((uintptr_t)g_split.h0 % 64),
           (unsigned long long)((uintptr_t)g_split.h1 % 64),
           (long long)((uintptr_t)g_split.h1 - (uintptr_t)g_split.h0));
    for (unsigned i = 0; i < HALF_SAMPLES; i++) {
        cpu_write16(&g_split.h0[i], 0xAAAA);
    }
    for (unsigned i = 0; i < HALF_SAMPLES; i++) {
        dma_write_mem(&g_split.h1[i], 0xBEEF);
    }
    cache_clean_range(g_split.h0, HALF_BYTES);
    printf("after clean h0: memory h1[0]=0x%X (intact)\n",
           dma_read_mem(&g_split.h1[0]));

    printf("\n== misaligned DMA buffer check ==\n");
    uint8_t raw[64];
    uint8_t *mis = raw + 1;
    uint8_t *ok = raw + 4;
    printf("misaligned addr mod 4 = %llu, aligned addr mod 4 = %llu\n",
           (unsigned long long)((uintptr_t)mis % 4),
           (unsigned long long)((uintptr_t)ok % 4));
    printf("dma_transfer_size=2B requires addr mod 2 == 0; 4B burst requires mod 4 == 0\n");
    return 0;
}
