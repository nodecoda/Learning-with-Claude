/*
 * 13_irq_sim.c — host 模拟 NVIC 优先级抢占、SPSC 环形缓冲、延迟统计与栈高水位
 * 编译: gcc -std=c11 -O2 -Wall -Wextra -o 13_irq_sim 13_irq_sim.c
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define RB_SIZE 8u
#define RB_MASK (RB_SIZE - 1u)

typedef struct {
    uint16_t data[RB_SIZE];
    volatile uint32_t head; /* ISR 写 */
    volatile uint32_t tail; /* main 读 */
    uint32_t dropped;
} RingBuf;

static void rb_init(RingBuf *rb) {
    memset(rb, 0, sizeof(*rb));
}

/* 只有一个生产者(ISR)和一个消费者(main)时，release/acquire 足以发布数据 */
static int rb_push(RingBuf *rb, uint16_t v) {
    uint32_t head = rb->head;
    uint32_t next = (head + 1u) & RB_MASK;
    if (next == rb->tail) {
        rb->dropped++;
        return 0;
    }
    rb->data[head] = v;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    rb->head = next;
    return 1;
}

static int rb_pop(RingBuf *rb, uint16_t *out) {
    uint32_t tail = rb->tail;
    if (tail == rb->head) {
        return 0;
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    *out = rb->data[tail];
    rb->tail = (tail + 1u) & RB_MASK;
    return 1;
}

/* ---------------- NVIC / 抢占模拟 ---------------- */
enum { IRQ_DMA = 0, IRQ_UART = 1, IRQ_CAN = 2, IRQ_SYSTICK = 3, NUM_IRQ = 4 };

typedef struct {
    const char *name;
    int prio;    /* 数字越小越高，0 最高 */
    int service; /* 本次 ISR 需要执行的周期数 */
    char glyph;
} IrqInfo;

static const IrqInfo IRQS[NUM_IRQ] = {
    {"DMA",     2, 4, 'D'},
    {"UART",    5, 6, 'U'},
    {"CAN",     8, 5, 'C'},
    {"SYSTICK",15, 2, 'S'},
};

#define MAX_CYCLES 64
#define MAX_EVENTS 16
#define MAX_JOBS   24
#define QDEPTH     8

typedef struct {
    int irq;
    int arrival;
    int started;
    int start;
    int finish;
    int remaining;
} Job;

typedef struct {
    int time;
    int irq;
    int service; /* 0 = 用 IRQS 默认 service */
} Arrival;

static const Arrival ARRIVALS[] = {
    {5,  IRQ_UART, 6},
    {8,  IRQ_DMA,  4},
    {10, IRQ_CAN,  5},
    {20, IRQ_UART, 6},
    {22, IRQ_DMA,  4},
    {28, IRQ_CAN,  5},
    {35, IRQ_UART, 2},
    {36, IRQ_DMA,  3},
    {46, IRQ_CAN,  2},
    {56, IRQ_SYSTICK, 2},
};
#define N_ARRIVALS ((int)(sizeof(ARRIVALS) / sizeof(ARRIVALS[0])))

int main(void) {
    /* ---------------- 1. 环形缓冲 ---------------- */
    printf("== SPSC ring buffer (size=%u, usable=%u) ==\n", RB_SIZE, RB_SIZE - 1u);
    RingBuf rb;
    rb_init(&rb);
    for (uint16_t i = 0; i < 10; i++) {
        rb_push(&rb, i);
    }
    printf("burst 10 with no drain: dropped=%u (capacity reserves one slot)\n",
           rb.dropped);
    uint16_t v;
    printf("drained:");
    while (rb_pop(&rb, &v)) {
        printf(" %u", v);
    }
    printf("\n");

    rb_init(&rb);
    for (int burst = 0; burst < 2; burst++) {
        for (uint16_t i = 0; i < 4; i++) {
            rb_push(&rb, (uint16_t)(burst * 4 + i));
        }
        while (rb_pop(&rb, &v)) {
            /* deferred work: 主循环把 ISR 收进队列的数据处理掉 */
        }
    }
    printf("two bursts of 4 with drain between: dropped=%u\n\n", rb.dropped);

    /* ---------------- 2. 抢占与延迟模拟 ---------------- */
    Job jobs[MAX_JOBS];
    int njobs = 0;
    int q[NUM_IRQ][QDEPTH];
    int qhead[NUM_IRQ] = {0}, qtail[NUM_IRQ] = {0};
    int active[NUM_IRQ];
    int depth = 0;
    int primask = 0;
    char timeline[MAX_CYCLES + 1];
    int next_arrival = 0;

    for (int t = 0; t < MAX_CYCLES; t++) {
        /* 主循环在 t=34 关中断、t=44 开中断（模拟临界区过长） */
        if (t == 34) primask = 1;
        if (t == 44) primask = 0;

        /* 新中断到来 */
        while (next_arrival < N_ARRIVALS && ARRIVALS[next_arrival].time == t) {
            const Arrival *a = &ARRIVALS[next_arrival++];
            int id = njobs++;
            jobs[id].irq = a->irq;
            jobs[id].arrival = a->time;
            jobs[id].started = 0;
            jobs[id].start = -1;
            jobs[id].finish = -1;
            jobs[id].remaining = a->service;
            q[a->irq][qtail[a->irq]++] = id;
        }

        /* 选择可抢占的最高优先级就绪 ISR */
        int current_prio = depth ? IRQS[jobs[active[depth - 1]].irq].prio : 99;
        if (!primask) {
            int best = -1;
            int best_prio = 99;
            for (int i = 0; i < NUM_IRQ; i++) {
                if (qhead[i] != qtail[i]) {
                    int jid = q[i][qhead[i]];
                    if (!jobs[jid].started && IRQS[i].prio < current_prio &&
                        IRQS[i].prio < best_prio) {
                        best = i;
                        best_prio = IRQS[i].prio;
                    }
                }
            }
            if (best >= 0) {
                int jid = q[best][qhead[best]++];
                jobs[jid].started = 1;
                jobs[jid].start = t;
                active[depth++] = jid;
            }
        }

        /* 执行当前最高优先级上下文 1 个周期 */
        if (depth == 0) {
            timeline[t] = '.';
        } else {
            int jid = active[depth - 1];
            timeline[t] = IRQS[jobs[jid].irq].glyph;
            if (--jobs[jid].remaining == 0) {
                jobs[jid].finish = t + 1;
                depth--;
            }
        }
    }
    timeline[MAX_CYCLES] = '\0';

    printf("== preemptive timeline ('.'=main, D/U/C/S=ISR), mask=34..43 ==\n");
    printf("t:      ");
    for (int t = 0; t < MAX_CYCLES; t += 10) printf("%-10d", t);
    printf("\n        %s\n\n", timeline);

    printf("job irq      arr  start  finish  lat  resp\n");
    int lat_min[NUM_IRQ], lat_max[NUM_IRQ], lat_sum[NUM_IRQ], lat_n[NUM_IRQ];
    int rsp_max[NUM_IRQ];
    for (int i = 0; i < NUM_IRQ; i++) {
        lat_min[i] = 1000000;
        lat_max[i] = -1;
        lat_sum[i] = 0;
        lat_n[i] = 0;
        rsp_max[i] = -1;
    }
    for (int i = 0; i < njobs; i++) {
        const Job *j = &jobs[i];
        int lat = j->start - j->arrival;
        int resp = j->finish - j->arrival;
        printf("%3d %-7s %4d  %4d  %5d  %3d  %3d\n",
               i + 1, IRQS[j->irq].name, j->arrival, j->start, j->finish,
               lat, resp);
        int k = j->irq;
        if (lat < lat_min[k]) lat_min[k] = lat;
        if (lat > lat_max[k]) lat_max[k] = lat;
        lat_sum[k] += lat;
        lat_n[k]++;
        if (resp > rsp_max[k]) rsp_max[k] = resp;
    }
    printf("\nper-IRQ latency (cycles): irq  n  min  avg  max  jitter  worst_resp\n");
    for (int i = 0; i < NUM_IRQ; i++) {
        if (!lat_n[i]) continue;
        printf("  %-7s %2d  %3d  %4.1f  %3d  %3d     %3d\n",
               IRQS[i].name, lat_n[i], lat_min[i],
               (double)lat_sum[i] / lat_n[i], lat_max[i],
               lat_max[i] - lat_min[i], rsp_max[i]);
    }

    /* ---------------- 3. 栈高水位（painting） ---------------- */
    printf("\n== stack painting (1024 B, 0xA5 = untouched) ==\n");
    unsigned char stack[1024];
    memset(stack, 0xA5, sizeof(stack));
    size_t sp = sizeof(stack);
    struct { const char *what; size_t bytes; } frames[] = {
        {"main locals", 96},
        {"UART exception frame", 32},
        {"UART ISR locals", 48},
        {"DMA exception frame", 32},
        {"DMA ISR locals", 80},
        {"FPU lazy frame", 104},
    };
    for (size_t i = 0; i < sizeof(frames) / sizeof(frames[0]); i++) {
        printf("  push %-22s %3zu B\n", frames[i].what, frames[i].bytes);
        sp -= frames[i].bytes;
        memset(stack + sp, 0x11, frames[i].bytes);
    }
    size_t first_used = 0;
    while (first_used < sizeof(stack) && stack[first_used] == 0xA5) {
        first_used++;
    }
    printf("high-water = %zu B, headroom = %zu B\n",
           sizeof(stack) - first_used, first_used);
    return 0;
}
