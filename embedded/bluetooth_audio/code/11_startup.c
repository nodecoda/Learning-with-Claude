/* 11_startup.c — 最小 Cortex-M3 启动文件：向量表、.data/.bss 与 main。 */
#include <stdint.h>

extern uint32_t _estack, _sidata, _sdata, _edata, _sbss, _ebss;
void Reset_Handler(void);
void Default_Handler(void);
int main(void);

void NMI_Handler(void)        __attribute__((weak, alias("Default_Handler")));
void HardFault_Handler(void)  __attribute__((weak, alias("Default_Handler")));
void SVC_Handler(void)        __attribute__((weak, alias("Default_Handler")));
void PendSV_Handler(void)     __attribute__((weak, alias("Default_Handler")));
void SysTick_Handler(void)    __attribute__((weak, alias("Default_Handler")));

typedef void (*vector_fn)(void);
__attribute__((section(".isr_vector"), used, aligned(128)))
const vector_fn vectors[16] = {
    (vector_fn)&_estack, Reset_Handler, NMI_Handler, HardFault_Handler,
    Default_Handler, Default_Handler, Default_Handler, (vector_fn)0,
    (vector_fn)0, (vector_fn)0, (vector_fn)0, SVC_Handler,
    Default_Handler, (vector_fn)0, PendSV_Handler, SysTick_Handler,
};

void Reset_Handler(void) {
    uint32_t *src = &_sidata;
    uint32_t *dst = &_sdata;
    while (dst < &_edata) *dst++ = *src++;
    dst = &_sbss;
    while (dst < &_ebss) *dst++ = 0u;
    main();
    for (;;) __asm volatile("wfi");
}

__attribute__((weak)) void Default_Handler(void) {
    for (;;) __asm volatile("wfi");
}

static volatile uint32_t g_counter = 7u;
int main(void) {
    /* 仅证明启动后进入 C 环境；QEMU 可观察 PC 停在此循环。 */
    for (;;) {
        g_counter++;
        __asm volatile("wfi");
    }
}
