/* 11_startup.c — 最小 Cortex-M 启动代码：向量表、.data 拷贝、.bss 清零、进入 main */
#include <stdint.h>

extern uint32_t _estack;                          /* 链接脚本给出：RAM 顶端 */
extern uint32_t _sidata, _sdata, _edata;          /* .data 的 LMA 与 VMA 范围 */
extern uint32_t _sbss, _ebss;                     /* .bss 的 VMA 范围     */

void Reset_Handler(void);
void Default_Handler(void);
void SystemInit(void);
void main(void);

/* 未实现的异常/中断统一落到 Default_Handler；业务代码定义同名函数即可覆盖 */
void NMI_Handler(void)       __attribute__((weak, alias("Default_Handler")));
void HardFault_Handler(void) __attribute__((weak, alias("Default_Handler")));
void MemManage_Handler(void) __attribute__((weak, alias("Default_Handler")));
void BusFault_Handler(void)  __attribute__((weak, alias("Default_Handler")));
void UsageFault_Handler(void)__attribute__((weak, alias("Default_Handler")));
void SVC_Handler(void)       __attribute__((weak, alias("Default_Handler")));
void DebugMon_Handler(void)  __attribute__((weak, alias("Default_Handler")));
void PendSV_Handler(void)    __attribute__((weak, alias("Default_Handler")));
void SysTick_Handler(void)   __attribute__((weak, alias("Default_Handler")));

typedef void (*vector_fn)(void);

/* 第 0 项是初始 MSP，不是函数；其余项是 Thumb 函数地址（bit0=1 由编译器生成） */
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
    SysTick_Handler,       /* 0x3C          */
};

void Reset_Handler(void) {
    /* 1) .data: 从 FLASH 的 LMA 拷贝到 RAM 的 VMA */
    uint32_t *src = &_sidata;
    uint32_t *dst = &_sdata;
    while (dst < &_edata) {
        *dst++ = *src++;
    }
    /* 2) .bss: C 标准保证未初始化全局变量为 0 */
    dst = &_sbss;
    while (dst < &_ebss) {
        *dst++ = 0;
    }
    /* 3) 芯片级初始化：开 FPU、设 VTOR、配 PLL（由 SoC 覆盖） */
    SystemInit();
    /* 4) 进入应用；正常不返回 */
    main();
    for (;;) {
        __asm volatile ("wfi");
    }
}

/* 默认空实现；工程里同名强符号会覆盖它 */
__attribute__((weak)) void SystemInit(void) { }

void Default_Handler(void) {
    for (;;) {
        __asm volatile ("wfi");
    }
}

/* 示例应用：验证 .data 初值存在、.bss 为 0 */
volatile uint32_t g_initialized = 0x12345678u;  /* .data */
volatile uint32_t g_zeroed;                     /* .bss  */
volatile uint32_t g_result;                     /* .bss  */

void main(void) {
    g_result = g_initialized + g_zeroed;
    for (;;) {
        __asm volatile ("wfi");
    }
}
