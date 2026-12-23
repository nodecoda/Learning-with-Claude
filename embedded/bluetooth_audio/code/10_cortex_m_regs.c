/* 10_cortex_m_regs.c — Cortex-M 异常号、NVIC、SysTick 与位带地址计算示例。
 * host 编译：gcc -Wall -Wextra -std=c11 10_cortex_m_regs.c -o /tmp/m_regs
 * 交叉编译：arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -c 10_cortex_m_regs.c
 */
#include <stdint.h>
#include <stdio.h>

static uint32_t systick_reload(uint32_t cpu_hz, uint32_t tick_hz) {
    if (tick_hz == 0u || cpu_hz < tick_hz) return 0u;
    return (cpu_hz / tick_hz) - 1u;
}

static uint32_t bitband_alias(uint32_t base, uint32_t byte_offset, uint32_t bit) {
    /* Cortex-M3/M4 SRAM 0x20000000、peripheral 0x40000000 位带别名区。 */
    return 0x42000000u + (base - 0x40000000u + byte_offset) * 32u + bit * 4u;
}

static uint32_t encode_priority(uint8_t prio, uint8_t priority_bits) {
    /* 实现只用高 N bit，低 8-N bit 读回 0；优先级数值越小越高。 */
    uint8_t mask = (uint8_t)(0xFFu << (8u - priority_bits));
    return (uint8_t)(prio << (8u - priority_bits)) & mask;
}

static const char *exception_name(uint32_t n) {
    static const char *names[] = {
        "Thread", "Reset", "NMI", "HardFault", "MemManage", "BusFault",
        "UsageFault", "Reserved7", "Reserved8", "Reserved9", "Reserved10",
        "SVC", "DebugMon", "Reserved13", "PendSV", "SysTick"
    };
    return n < 16u ? names[n] : "ExternalIRQ";
}

int main(void) {
    printf("exceptions:\n");
    for (uint32_t n = 0; n < 16u; n++) {
        printf("  %2u %-12s vector=0x%02X\n", n, exception_name(n), n * 4u);
    }
    uint64_t hz = 64000000ULL;
    printf("systick 64MHz/1kHz reload=%u (counts 1000, 1ms)\n",
           systick_reload((uint32_t)hz, 1000u));
    printf("systick 64MHz/20kHz reload=%u (50us audio tick)\n",
           systick_reload((uint32_t)hz, 20000u));
    printf("nvic priority bits=4: raw prio 5 -> 0x%02X; raw 0x50 -> implemented bits 0x%02X\n",
           encode_priority(5u, 4u), encode_priority(0x50u, 4u));
    printf("bitband peripheral 0x40020014 bit5 -> alias 0x%08X\n",
           bitband_alias(0x40020000u, 0x14u, 5u));
    printf("msp=0x%08X psp=0x%08X control.SPSEL selects Thread stack\n",
           0x20020000u, 0x20010000u);
    return 0;
}
