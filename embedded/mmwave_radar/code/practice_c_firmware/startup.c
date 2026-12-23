/* startup.c — 最小 Cortex-M3 启动：向量表、.data 拷贝、.bss 清零、进入 main */
#include <stdint.h>

extern uint32_t _estack;                  /* 链接脚本给出：RAM 顶端 */
extern uint32_t _sidata, _sdata, _edata;  /* .data 的加载地址与运行区间 */
extern uint32_t _sbss, _ebss;             /* .bss 的运行区间 */

void Reset_Handler(void);
void Default_Handler(void);
void SystemInit(void);
void main(void);

/* 未实现的异常/中断统一落到 Default_Handler；业务代码定义强符号即可覆盖 */
void NMI_Handler(void)        __attribute__((weak, alias("Default_Handler")));
void HardFault_Handler(void)  __attribute__((weak, alias("Default_Handler")));
void MemManage_Handler(void)  __attribute__((weak, alias("Default_Handler")));
void BusFault_Handler(void)   __attribute__((weak, alias("Default_Handler")));
void UsageFault_Handler(void) __attribute__((weak, alias("Default_Handler")));
void SVC_Handler(void)        __attribute__((weak, alias("Default_Handler")));
void DebugMon_Handler(void)   __attribute__((weak, alias("Default_Handler")));
void PendSV_Handler(void)     __attribute__((weak, alias("Default_Handler")));
void SysTick_Handler(void)    __attribute__((weak, alias("Default_Handler")));

typedef void (*vector_fn)(void);

/* 第 0 项是初始 MSP（数据不是函数）；第 1 项起是 Thumb 函数地址（bit0=1） */
__attribute__((section(".isr_vector"), used, aligned(128)))
const vector_fn g_pfnVectors[16] = {
    (vector_fn)&_estack,   /* 0x00  初始 MSP */
    Reset_Handler,         /* 0x04  Reset   */
    NMI_Handler,           /* 0x08          */
    HardFault_Handler,     /* 0x0C          */
    MemManage_Handler,     /* 0x10          */
    BusFault_Handler,      /* 0x14          */
    UsageFault_Handler,    /* 0x18          */
    (vector_fn)0,          /* 0x1C  reserved */
    (vector_fn)0,          /* 0x20  reserved */
    (vector_fn)0,          /* 0x24  reserved */
    (vector_fn)0,          /* 0x28  reserved */
    SVC_Handler,           /* 0x2C          */
    DebugMon_Handler,      /* 0x30          */
    (vector_fn)0,          /* 0x34  reserved */
    PendSV_Handler,        /* 0x38          */
    SysTick_Handler,       /* 0x3C  exception 15 */
};

void Reset_Handler(void) {
    /* 1) .data: code SRAM 的 LMA -> data SRAM 的 VMA */
    uint32_t *src = &_sidata;
    uint32_t *dst = &_sdata;
    while (dst < &_edata) {
        *dst++ = *src++;
    }
    /* 2) .bss: 未初始化全局变量必须为 0 */
    dst = &_sbss;
    while (dst < &_ebss) {
        *dst++ = 0;
    }
    /* 3) 芯片级初始化（QEMU AN385 时钟固定，这里留空桩） */
    SystemInit();
    /* 4) 进入应用；正常不返回 */
    main();
    for (;;) {
        __asm volatile ("wfi");
    }
}

__attribute__((weak)) void SystemInit(void) { }

void Default_Handler(void) {
    for (;;) {
        __asm volatile ("wfi");
    }
}
