#define _POSIX_C_SOURCE 200809L
/*
 * 12_mmio_sim.c — host 端模拟 MMIO 寄存器文件，演示 UART/GPIO 驱动写法
 * 编译: gcc -std=c11 -O2 -Wall -Wextra -pthread -o 12_mmio_sim 12_mmio_sim.c
 */
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <pthread.h>

/* ---------------- UART 寄存器映射 ---------------- */
typedef struct {
    volatile uint32_t CTRL;        /* 0x00 RW   */
    volatile uint32_t STATUS;      /* 0x04 RW1C + RO */
    volatile uint32_t TXDATA;      /* 0x08 WO   */
    volatile uint32_t RXDATA;      /* 0x0C RO   */
    volatile uint32_t BAUD;        /* 0x10 RW   */
    volatile uint32_t RESERVED[3]; /* 0x14..0x1C 保留 */
} UartRegs;

_Static_assert(sizeof(UartRegs) == 32, "UART register block is 32 bytes");
_Static_assert(offsetof(UartRegs, STATUS) == 0x04, "STATUS offset");
_Static_assert(offsetof(UartRegs, TXDATA) == 0x08, "TXDATA offset");
_Static_assert(offsetof(UartRegs, BAUD) == 0x10, "BAUD offset");
_Static_assert(_Alignof(UartRegs) == 4, "MMIO block must be 4-byte aligned");

#define UART_CTRL_EN          (1u << 0)
#define UART_CTRL_TXEN        (1u << 1)
#define UART_CTRL_RXEN        (1u << 2)
#define UART_CTRL_PARITY_EVEN (1u << 3)

#define UART_STATUS_TXE  (1u << 0)
#define UART_STATUS_RXNE (1u << 1)
#define UART_STATUS_ORE  (1u << 2)
#define UART_STATUS_BUSY (1u << 7)

#define UART_W1C_MASK (UART_STATUS_RXNE | UART_STATUS_ORE)
#define UART_RO_MASK  (UART_STATUS_TXE | UART_STATUS_BUSY)

/* ---------------- GPIO 寄存器映射 ---------------- */
typedef struct {
    volatile uint32_t DIR;         /* 0x00 RW: 1=输出, 低 16 位有效 */
    volatile uint32_t OUT;         /* 0x04 RW */
    volatile uint32_t SET;         /* 0x08 W1S: 写 1 置位 OUT */
    volatile uint32_t CLR;         /* 0x0C W1C: 写 1 清除 OUT */
    volatile uint32_t RESERVED[4]; /* 0x10..0x1C */
} GpioRegs;

_Static_assert(offsetof(GpioRegs, SET) == 0x08, "GPIO SET offset");
_Static_assert(offsetof(GpioRegs, CLR) == 0x0C, "GPIO CLR offset");

/* host 上用普通对象假装外设寄存器；真机上是 (UartRegs *)0x40001000UL 这种固定地址 */
static UartRegs g_uart;
static GpioRegs g_gpio;

static uint8_t  g_tx_log[64];
static size_t   g_tx_len;
static uint32_t g_hw_pending;   /* W1C 锁存：RXNE/ORE 是否待处理 */
static uint32_t g_hw_busy;      /* RO BUSY */

/* 把模型里的 pending/RO 位同步回寄存器数组，让驱动可以像真机一样直接读 STATUS */
static void uart_sync_status(UartRegs *u) {
    u->STATUS = (g_hw_pending & UART_W1C_MASK) |
                (g_hw_busy ? UART_STATUS_BUSY : 0u) |
                UART_STATUS_TXE; /* 模型简化为发送器始终就绪 */
}

/* 模拟“硬件在收到一个字节后置 RXNE”，该函数相当于外设行为 */
static void uart_hw_push_rx(UartRegs *u, uint8_t byte) {
    (void)byte;
    g_hw_pending |= UART_STATUS_RXNE;
    uart_sync_status(u);
}

/* 真机上 drivers 只需写 u->STATUS = mask; 这里补做硬件副作用 */
static void uart_clear_irq(UartRegs *u, uint32_t w1c_mask) {
    u->STATUS = w1c_mask & UART_W1C_MASK; /* 写 1 清除，写 0 不变（W1C） */
    g_hw_pending &= ~w1c_mask;
    uart_sync_status(u);
}

/* 驱动：只碰已定义的位，保留位原样保持 */
static void uart_init(UartRegs *u, uint32_t baud_div) {
    uint32_t ctrl = u->CTRL;
    ctrl &= ~(UART_CTRL_EN | UART_CTRL_TXEN | UART_CTRL_RXEN | UART_CTRL_PARITY_EVEN);
    ctrl |= UART_CTRL_EN | UART_CTRL_TXEN | UART_CTRL_RXEN;
    u->CTRL = ctrl;

    uint32_t baud = u->BAUD;
    baud &= ~0xFFFFu;
    baud |= baud_div & 0xFFFFu;
    u->BAUD = baud;

    uart_sync_status(u);

    /* 配置完外设后再使能，需要 DSB/DMB；host 上用编译器屏障代替 */
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

static void uart_putc(UartRegs *u, uint8_t c) {
    while (!(u->STATUS & UART_STATUS_TXE)) {
        /* 等 TX FIFO 空；真机上应带超时，不能无限忙等 */
    }
    u->TXDATA = c;
    /* host 模拟：硬件把字节移入移位寄存器 */
    if (g_tx_len < sizeof(g_tx_log)) {
        g_tx_log[g_tx_len++] = c;
    }
}

static void uart_write(UartRegs *u, const char *s) {
    while (*s) {
        uart_putc(u, (uint8_t)*s++);
    }
}

/* ---------------- GPIO 驱动 ---------------- */
static void gpio_set_dir(GpioRegs *g, unsigned pin, int is_output) {
    uint32_t dir = g->DIR;              /* 读-改-写 */
    uint32_t bit = 1u << pin;
    dir &= ~bit;
    if (is_output) dir |= bit;
    g->DIR = dir;                       /* 保留位不动 */
}

/* 写 1 置位/清零别名寄存器：硬件保证单次写是原子的，不需要 RMW */
static void gpio_set(GpioRegs *g, uint32_t mask) {
    g->SET = mask;                      /* 真机只需要这一行 */
    g->OUT |= mask;                     /* host 模拟硬件副作用 */
    g->SET = 0;                         /* 命令寄存器一般读回 0 */
}

static void gpio_clear(GpioRegs *g, uint32_t mask) {
    g->CLR = mask;                      /* 真机只需要这一行 */
    g->OUT &= ~mask;                    /* host 模拟硬件副作用 */
    g->CLR = 0;
}

/* ---------------- volatile != atomic ---------------- */
#define RACE_ITERS 200000
static volatile unsigned g_race_counter;
static _Atomic unsigned g_atomic_counter;
static pthread_barrier_t g_barrier;

static void *race_volatile(void *arg) {
    (void)arg;
    pthread_barrier_wait(&g_barrier);
    for (int i = 0; i < RACE_ITERS; i++) {
        g_race_counter++;               /* load; add; store，三步不是原子 */
    }
    return NULL;
}

static void *race_atomic(void *arg) {
    (void)arg;
    pthread_barrier_wait(&g_barrier);
    for (int i = 0; i < RACE_ITERS; i++) {
        g_atomic_counter++;             /* 原子 fetch-add */
    }
    return NULL;
}

int main(void) {
    printf("== register map offsets ==\n");
    printf("UartRegs: size=%zu STATUS=0x%zX TXDATA=0x%zX BAUD=0x%zX\n",
           sizeof(UartRegs), offsetof(UartRegs, STATUS),
           offsetof(UartRegs, TXDATA), offsetof(UartRegs, BAUD));
    printf("GpioRegs: size=%zu SET=0x%zX CLR=0x%zX\n",
           sizeof(GpioRegs), offsetof(GpioRegs, SET), offsetof(GpioRegs, CLR));

    printf("\n== UART init + polling TX + W1C ==\n");
    memset(&g_uart, 0, sizeof(g_uart));
    g_uart.CTRL = 0xA5000000u;  /* 假设复位后保留位读回这些值 */
    g_uart.BAUD = 0xDEAD0000u;  /* 高 16 位为保留位 */
    g_hw_pending = 0;
    uart_init(&g_uart, 0x0022);
    printf("CTRL after init = 0x%08X (reserved bits preserved)\n", g_uart.CTRL);
    printf("BAUD after init = 0x%08X\n", g_uart.BAUD);

    uart_write(&g_uart, "radar");
    printf("TX log = '%.*s' (%zu bytes)\n", (int)g_tx_len, (const char *)g_tx_log, g_tx_len);

    /* 模拟硬件收到数据并置 ORE（溢出） */
    uart_hw_push_rx(&g_uart, 'A');
    g_hw_pending |= UART_STATUS_ORE;
    uart_sync_status(&g_uart);
    printf("STATUS before clear = 0x%02X (TXE|RXNE|ORE)\n", g_uart.STATUS);

    /* 错误做法：RMW 去清 RXNE。读回 0x07，清掉 bit1 得 0x05，再写回。
       对 W1C 寄存器，写 1 是清、写 0 是不动：结果 ORE(bit2) 被清掉，
       真正想清的 RXNE(bit1) 因为写了 0 反而还在。 */
    uint32_t st = g_uart.STATUS;
    st &= ~UART_STATUS_RXNE;
    g_uart.STATUS = st;
    g_hw_pending &= ~(st & UART_W1C_MASK);
    uart_sync_status(&g_uart);
    printf("after wrong RMW clear (wrote 0x%02X) = 0x%02X (RXNE left set, ORE cleared!)\n",
           st, g_uart.STATUS);

    /* 正确做法：只写要清的位，写 0 的位不受影响 */
    g_hw_pending = UART_STATUS_RXNE | UART_STATUS_ORE;
    uart_sync_status(&g_uart);
    printf("STATUS before clear = 0x%02X\n", g_uart.STATUS);
    uart_clear_irq(&g_uart, UART_STATUS_RXNE);
    printf("after W1C write of RXNE only = 0x%02X (ORE remains)\n", g_uart.STATUS);
    uart_clear_irq(&g_uart, UART_STATUS_ORE);
    printf("after W1C write of ORE = 0x%02X\n", g_uart.STATUS);

    printf("\n== GPIO RMW and W1S/W1C aliases ==\n");
    memset(&g_gpio, 0, sizeof(g_gpio));
    g_gpio.DIR = 0x00FF0000u; /* 高 16 位：保留/只读位 */
    gpio_set_dir(&g_gpio, 3, 1);
    gpio_set_dir(&g_gpio, 4, 1);
    printf("DIR after setting pin3+pin4 output = 0x%08X\n", g_gpio.DIR);

    /* 模拟两个执行流各自 RMW 不同 pin：后写者覆盖前者 */
    uint32_t dir_a = g_gpio.DIR;
    uint32_t dir_b = g_gpio.DIR;
    dir_a |= (1u << 5);
    dir_b |= (1u << 6);
    g_gpio.DIR = dir_a;
    g_gpio.DIR = dir_b;
    printf("naive concurrent RMW DIR = 0x%08X (pin5 lost)\n", g_gpio.DIR);

    g_gpio.OUT = 0;
    gpio_set(&g_gpio, (1u << 3) | (1u << 4));
    printf("OUT after W1S set pin3|pin4 = 0x%08X\n", g_gpio.OUT);
    gpio_clear(&g_gpio, (1u << 3));
    printf("OUT after W1C clear pin3 = 0x%08X\n", g_gpio.OUT);

    printf("\n== volatile != atomic (2 threads x %d increments) ==\n", RACE_ITERS);
    for (int run = 0; run < 3; run++) {
        g_race_counter = 0;
        g_atomic_counter = 0;
        pthread_barrier_init(&g_barrier, NULL, 2);
        pthread_t t1, t2;
        pthread_create(&t1, NULL, race_volatile, NULL);
        pthread_create(&t2, NULL, race_volatile, NULL);
        pthread_join(t1, NULL);
        pthread_join(t2, NULL);
        pthread_barrier_destroy(&g_barrier);

        pthread_barrier_init(&g_barrier, NULL, 2);
        pthread_create(&t1, NULL, race_atomic, NULL);
        pthread_create(&t2, NULL, race_atomic, NULL);
        pthread_join(t1, NULL);
        pthread_join(t2, NULL);
        pthread_barrier_destroy(&g_barrier);

        printf("run %d: volatile=%u (expected %d)  atomic=%u (expected %d)\n",
               run + 1, g_race_counter, 2 * RACE_ITERS,
               (unsigned)g_atomic_counter, 2 * RACE_ITERS);
    }
    return 0;
}
