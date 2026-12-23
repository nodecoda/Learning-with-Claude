/*
 * 10_cortex_m_regs.c — Cortex-M 寄存器/异常帧演示
 * host: gcc 编译运行（读 x86_64 RSP、验证异常帧布局、模拟 NVIC 优先级抢占）
 * ARM : clang --target=armv7m-none-eabi 编译，验证 MRS/PRIMASK 内联汇编可汇编
 */
#include <stdint.h>
#include <stddef.h>

/* Cortex-M 硬件异常帧（无 FPU）：8 个字 = 32 字节 */
struct hw_frame {
    uint32_t r0, r1, r2, r3;
    uint32_t r12, lr, pc, xpsr;
};
_Static_assert(sizeof(struct hw_frame) == 32, "core exception frame is 8 words");
_Static_assert(offsetof(struct hw_frame, pc) == 24, "PC slot at offset 24");
_Static_assert(offsetof(struct hw_frame, xpsr) == 28, "xPSR slot at offset 28");

/* 带 FPU（惰性压栈）时：8 + 16(S0-S15) + FPSCR + reserved = 26 个字 = 104 字节 */
struct hw_frame_fpu {
    struct hw_frame core;
    uint32_t s0_s15[16];
    uint32_t fpscr;
    uint32_t reserved;
};
_Static_assert(sizeof(struct hw_frame_fpu) == 104, "FPU exception frame is 26 words");

#if defined(__arm__)
/* 这些函数在 Cortex-M 上才有意义；clang 交叉编译只验证能汇编成 Thumb-2。 */
__attribute__((used, noinline))
uint32_t cm_read_msp(void) {
    uint32_t v;
    __asm volatile ("mrs %0, msp" : "=r"(v));
    return v;
}

__attribute__((used, noinline))
uint32_t cm_read_psp(void) {
    uint32_t v;
    __asm volatile ("mrs %0, psp" : "=r"(v));
    return v;
}

__attribute__((used, noinline))
uint32_t cm_read_primask(void) {
    uint32_t v;
    __asm volatile ("mrs %0, primask" : "=r"(v));
    return v;
}

__attribute__((used, noinline))
void cm_disable_irq(void) {
    __asm volatile ("cpsid i" ::: "memory");
}

__attribute__((used, noinline))
void cm_enable_irq(void) {
    __asm volatile ("cpsie i" ::: "memory");
}

__attribute__((used, noinline))
void cm_write_primask(uint32_t v) {
    __asm volatile ("msr primask, %0" :: "r"(v) : "memory");
}
#else
#include <stdio.h>

static inline uintptr_t host_read_sp(void) {
    uintptr_t sp;
    __asm volatile ("mov %%rsp, %0" : "=r"(sp));
    return sp;
}

__attribute__((noinline))
static uintptr_t probe_callee_sp(void) {
    volatile uintptr_t local = 0x5a5a;
    return (uintptr_t)&local;
}

/* 模拟 NVIC：8 位优先字段里只有高 prio_bits 位由硬件实现 */
static uint8_t encode_prio(unsigned level, unsigned prio_bits) {
    return (uint8_t)(level << (8 - prio_bits));
}
static unsigned decode_prio(uint8_t field, unsigned prio_bits) {
    return field >> (8 - prio_bits);
}

struct irq_ctx {
    unsigned active_prio;
    int primask; /* 1 = 屏蔽所有可配置中断 */
};

static int nvic_would_preempt(const struct irq_ctx *ctx, uint8_t field,
                              unsigned prio_bits) {
    if (ctx->primask) return 0;
    unsigned incoming = decode_prio(field, prio_bits);
    return incoming < ctx->active_prio; /* 数字越小优先级越高 */
}

int main(void) {
    uintptr_t sp_main = host_read_sp();
    uintptr_t sp_callee = probe_callee_sp();

    printf("== host stack pointer ==\n");
    printf("main   SP = 0x%llx  (mod 16 = %llu)\n",
           (unsigned long long)sp_main, (unsigned long long)(sp_main % 16));
    printf("callee SP = 0x%llx  (mod 16 = %llu)\n",
           (unsigned long long)sp_callee, (unsigned long long)(sp_callee % 16));
    printf("delta = %lld bytes (stack grows down)\n",
           (long long)sp_callee - (long long)sp_main);

    printf("\n== Cortex-M exception frame layout ==\n");
    printf("core frame: %zu bytes (R0-R3,R12,LR,PC,xPSR)\n", sizeof(struct hw_frame));
    printf("  PC  offset=%zu  xPSR offset=%zu\n",
           offsetof(struct hw_frame, pc), offsetof(struct hw_frame, xpsr));
    printf("FPU frame : %zu bytes (26 words, 8-byte aligned)\n",
           sizeof(struct hw_frame_fpu));

    printf("\n== NVIC priority field (prio_bits=4, 16 levels, 0 = highest) ==\n");
    uint8_t a = encode_prio(10, 4);
    uint8_t b = encode_prio(4, 4);
    uint8_t c = encode_prio(10, 4);
    struct irq_ctx active = { .active_prio = 10, .primask = 0 };
    printf("active A: level=10 field=0x%02X\n", a);
    printf("B level=4  field=0x%02X -> preempt=%d\n", b,
           nvic_would_preempt(&active, b, 4));
    printf("C level=10 field=0x%02X -> preempt=%d (same priority does not preempt)\n",
           c, nvic_would_preempt(&active, c, 4));
    active.primask = 1;
    printf("B with PRIMASK=1 -> preempt=%d\n",
           nvic_would_preempt(&active, b, 4));
    printf("decode B field=0x%02X -> level=%u\n", b, decode_prio(b, 4));
    return 0;
}
#endif
