/* 14_dma_ring.c — 单生产者/单消费者环形缓冲：DMA 半满/全满中断模型。 */
#include <stdint.h>
#include <stdio.h>

#define RING_CAP 16u
typedef struct {
    int16_t buf[RING_CAP];
    volatile uint32_t head; /* 生产者写 */
    volatile uint32_t tail; /* 消费者读 */
    volatile uint32_t drops;
} Ring;

static uint32_t used(const Ring *r) { return (r->head - r->tail) & (RING_CAP - 1u); }
static int push(Ring *r, int16_t v) {
    uint32_t next = (r->head + 1u) & (RING_CAP - 1u);
    if (next == r->tail) { r->drops++; return 0; }
    r->buf[r->head] = v;
    r->head = next;
    return 1;
}
static int pop(Ring *r, int16_t *out) {
    if (r->head == r->tail) return 0;
    *out = r->buf[r->tail];
    r->tail = (r->tail + 1u) & (RING_CAP - 1u);
    return 1;
}

int main(void) {
    Ring r = {0};
    int16_t sum = 0, v;
    for (int i = 0; i < 20; i++) {
        (void)push(&r, (int16_t)i);
    }
    printf("burst20: drops=%u used=%u (容量 16，留 1 个哨兵位)\n", r.drops, used(&r));
    while (pop(&r, &v)) sum = (int16_t)(sum + v);
    printf("drained_sum=%d empty=%s\n", sum, used(&r) ? "no" : "yes");

    r.drops = 0;
    for (int i = 0; i < 40; i++) {
        (void)push(&r, (int16_t)i);
        if (i % 3 == 2) {
            while (pop(&r, &v)) { /* 稳态消费 */ }
        }
    }
    printf("steady40: drops=%u final_used=%u\n", r.drops, used(&r));
    printf("rule=head/tail 单调无符号差取模，容量为 2 的幂；SPSC 仍需 volatile + 内存屏障\n");
    return 0;
}
