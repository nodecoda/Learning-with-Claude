/* startup.c — MPS2-AN385 Cortex-M3 minimal startup */
#include <stdint.h>
extern uint32_t _estack, _sidata, _sdata, _edata, _sbss, _ebss;
void Reset_Handler(void);
void Default_Handler(void);
void main(void);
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
    uint32_t *src = &_sidata, *dst = &_sdata;
    while (dst < &_edata) *dst++ = *src++;
    dst = &_sbss;
    while (dst < &_ebss) *dst++ = 0u;
    main();
    for (;;) __asm volatile("wfi");
}
__attribute__((weak)) void Default_Handler(void) { for (;;) __asm volatile("wfi"); }
