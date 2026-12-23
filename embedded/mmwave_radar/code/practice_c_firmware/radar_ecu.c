/* radar_ecu.c — MPS2-AN385 裸机雷达采集：POST、SPI 配置、SysTick、DMA ping-pong、
 * 定点 range 峰值检测、UART0 输出、mock 看门狗与 DTC/安全状态。
 *
 * 编译：
 *   make            -> build/radar_fw.elf       正常固件
 *   make fault      -> build/radar_fw_fault.elf RF PLL 故障注入（-DFAULT_RF_PLL=1）
 */
#include <stddef.h>
#include <stdint.h>

#include "mock_radar.h"

/* ---------------- 板级参数（MPS2-AN385，QEMU 10.2.1 实测） ---------------- */
#define UART0_BASE       0x40004000UL
#define SYSTICK_BASE     0xE000E010UL
#define CPU_CLOCK_HZ     25000000u
#define SYSTICK_HZ       1000u
#define SYSTICK_RELOAD   ((CPU_CLOCK_HZ / SYSTICK_HZ) - 1u) /* 1 ms tick */

/* ---------------- 雷达采集与定时规格 ---------------- */
#define RANGE_BINS         64u
#define CHIRPS_PER_FRAME   8u
#define CHIRPS_PER_HALF    (CHIRPS_PER_FRAME / 2u)
#define HALF_SAMPLES       (RANGE_BINS * CHIRPS_PER_HALF)   /* 256 */
#define FRAME_SAMPLES      (RANGE_BINS * CHIRPS_PER_FRAME)  /* 512 */
#define FRAME_PERIOD_MS    20u                              /* 50 Hz 帧率 */
#define TARGET_FRAMES      3u
#define DMA_SAMPLES_PER_TICK 64u
#define DMA_TICKS_PER_HALF   (HALF_SAMPLES / DMA_SAMPLES_PER_TICK) /* 4 ms */
#define RANGE_RES_MM       234u                             /* 0.234 m/bin（Ch 04） */
#define PEAK_THRESHOLD_Q24 9000000u                         /* 本场景标定的定点门限 */
#define WDG_TIMEOUT_MS     100u

/* 配置字：PROFILE = [range_bins:16][chirps:8][rev:8]；FRAME_CFG = [period:16][half_samples:16] */
#define PROFILE_VALUE   (((uint32_t)RANGE_BINS << 16) | ((uint32_t)CHIRPS_PER_FRAME << 8) | 0x01u)
#define FRAME_CFG_VALUE (((uint32_t)FRAME_PERIOD_MS << 16) | (uint32_t)HALF_SAMPLES)

/* DTC 码与 ISO 14229 风格状态字节（bit0 testFailed + bit3 confirmedDTC = 0x09） */
#define DTC_RF_PLL_LOCK_TIMEOUT 0x0001u
#define DTC_SPI_CONFIG_MISMATCH 0x0002u
#define DTC_WATCHDOG_TIMEOUT    0x0003u
#define DTC_POST_FAILED         0x0004u
#define DTC_STATUS_CONFIRMED_TEST_FAILED 0x09u

/* ---------------- UART0（CMSDK APB UART） ---------------- */
typedef struct {
    volatile uint32_t DATA;       /* 0x00 WO */
    volatile uint32_t STATE;      /* 0x04 RO bit0=TX full */
    volatile uint32_t CTRL;       /* 0x08 RW bit0=TX enable */
    volatile uint32_t INTSTATUS;  /* 0x0C */
    volatile uint32_t BAUDDIV;    /* 0x10 RW */
} UartRegs;

_Static_assert(offsetof(UartRegs, DATA) == 0x00u, "UART DATA offset");
_Static_assert(offsetof(UartRegs, STATE) == 0x04u, "UART STATE offset");
_Static_assert(offsetof(UartRegs, CTRL) == 0x08u, "UART CTRL offset");
_Static_assert(offsetof(UartRegs, BAUDDIV) == 0x10u, "UART BAUDDIV offset");

static UartRegs *const UART0 = (UartRegs *)(uintptr_t)UART0_BASE;

/* ---------------- SysTick（ARMv7-M 系统定时器） ---------------- */
typedef struct {
    volatile uint32_t CTRL;   /* 0x00 bit0 ENABLE bit1 TICKINT bit2 CLKSOURCE */
    volatile uint32_t LOAD;   /* 0x04 */
    volatile uint32_t VAL;    /* 0x08 */
    volatile uint32_t CALIB;  /* 0x0C */
} SysTickRegs;

_Static_assert(offsetof(SysTickRegs, LOAD) == 0x04u, "SysTick LOAD offset");
_Static_assert(offsetof(SysTickRegs, VAL) == 0x08u, "SysTick VAL offset");

static SysTickRegs *const SYSTICK = (SysTickRegs *)(uintptr_t)SYSTICK_BASE;

/* ---------------- 共享状态：ISR 与主循环之间必须 volatile ---------------- */
static volatile uint32_t g_tick_ms;
static volatile uint32_t g_next_frame_ms;
static volatile uint8_t  g_acq_enabled;
static volatile uint8_t  g_frame_due;

static volatile uint16_t g_dma_buf[2][HALF_SAMPLES] __attribute__((aligned(32)));
static volatile uint8_t  g_dma_ready[2];
static volatile uint8_t  g_dma_active;
static volatile uint8_t  g_dma_half;
static volatile uint32_t g_dma_pos;
static volatile uint32_t g_ht_events;
static volatile uint32_t g_tc_events;
static volatile uint32_t g_dma_drops;

static volatile uint32_t g_wdg_ticks;
static volatile uint32_t g_wdg_services;
static volatile uint32_t g_wdg_fault;
static volatile uint8_t  g_wdg_enabled;

/* 主循环私有状态 */
static uint8_t  g_frame_active;
static uint32_t g_current_frame;
static uint32_t g_total_peaks;
static uint32_t g_range_power[RANGE_BINS];

/* POST 用：.data 哨兵与 .bss 暂存区 */
volatile uint32_t g_boot_clock_sentinel = 0x5A5A0001u;
static volatile uint32_t g_post_sram[4];

/* ---------------- UART 输出（无 printf / 无 libc） ---------------- */
static void uart_init(void) {
    UART0->BAUDDIV = 16u;  /* 示例分频；QEMU 不据此限速 */
    UART0->CTRL = 0x1u;    /* bit0 TX enable */
}

static void uart_putc(char c) {
    while ((UART0->STATE & 0x1u) != 0u) {
        /* 等 TX FIFO 不忙 */
    }
    UART0->DATA = (uint32_t)(uint8_t)c;
}

static void uart_puts(const char *s) {
    while (*s != '\0') {
        uart_putc(*s++);
    }
}

static void uart_put_u32(uint32_t v) {
    char buf[12];
    unsigned n = 0u;
    if (v == 0u) {
        uart_putc('0');
        return;
    }
    while (v > 0u) {
        buf[n++] = (char)('0' + (v % 10u));
        v /= 10u;
    }
    while (n > 0u) {
        uart_putc(buf[--n]);
    }
}

static void uart_put_hex32(uint32_t v) {
    static const char hex[] = "0123456789ABCDEF";
    uart_puts("0x");
    for (int i = 7; i >= 0; i--) {
        uart_putc(hex[(v >> (unsigned)(4 * i)) & 0xFu]);
    }
}

static void uart_put_ok(int ok) {
    uart_puts(ok ? "OK" : "FAIL");
}

/* ---------------- SysTick 与 watchdog ---------------- */
static void systick_init(void) {
    g_tick_ms = 0u;
    SYSTICK->LOAD = SYSTICK_RELOAD;
    SYSTICK->VAL = 0u;
    SYSTICK->CTRL = 0x7u; /* CLKSOURCE | TICKINT | ENABLE */
}

static void systick_disable(void) {
    SYSTICK->CTRL = 0u;
}

static void wdg_enable(void) {
    g_wdg_ticks = 0u;
    g_wdg_fault = 0u;
    g_wdg_enabled = 1u;
}

static void wdg_disable(void) {
    g_wdg_enabled = 0u;
}

static void wdg_service(void) {
    g_wdg_ticks = 0u;
    g_wdg_services++;
}

/* ---------------- mock DMA ping-pong ----------------
 * 真实芯片由 DMA 通道在 HT/TC 时置中断；这里 SysTick 每 ms 驱动 64 个样本，
 * 4 ms 填满一半。ISR 只搬数据并置 volatile ready 标志，主循环做处理。
 */
static void mock_dma_start_frame(void) {
    g_dma_ready[0] = 0u;
    g_dma_ready[1] = 0u;
    g_dma_half = 0u;
    g_dma_pos = 0u;
    g_dma_active = 1u;
    mock_radar_reset_sample_stream();
}

static void mock_dma_stop(void) {
    g_dma_active = 0u;
}

static void mock_dma_tick(void) {
    if (!g_dma_active) {
        return;
    }
    for (uint32_t i = 0u; i < DMA_SAMPLES_PER_TICK; i++) {
        if (g_dma_pos < HALF_SAMPLES) {
            g_dma_buf[g_dma_half][g_dma_pos] = mock_radar_next_sample();
            g_dma_pos++;
        }
    }
    if (g_dma_pos >= HALF_SAMPLES) {
        if (g_dma_half == 0u) {
            g_dma_ready[0] = 1u;   /* 半满：DMA 去填 half1，CPU 处理 half0 */
            g_ht_events++;
            g_dma_half = 1u;
            g_dma_pos = 0u;
        } else {
            g_dma_ready[1] = 1u;   /* 全满：本帧两半都完成 */
            g_tc_events++;
            g_dma_active = 0u;
        }
    }
}

/* ---------------- DTC / 安全状态 ---------------- */
static void __attribute__((noreturn))
enter_safe_state(uint32_t dtc, const char *name, const char *reason) {
    (void)mock_spi_write(RADAR_REG_RF_CTRL, 0u); /* 关闭 RF，禁止 TX */
    g_acq_enabled = 0u;
    mock_dma_stop();
    g_frame_active = 0u;
    wdg_disable();
    systick_disable();

    uart_puts("[DTC] code="); uart_put_hex32(dtc);
    uart_puts(" name="); uart_puts(name);
    uart_puts(" status="); uart_put_hex32(DTC_STATUS_CONFIRMED_TEST_FAILED);
    uart_puts("\n");
    uart_puts("[SAFE_STATE] rf_en=0 tx_inhibit=1 dma=0 reason=");
    uart_puts(reason);
    uart_puts("\n");

    for (;;) {
        __asm volatile ("wfi");
    }
}

/* ---------------- POST（上电自检桩） ---------------- */
static int post_clock_stub(void) {
    /* QEMU AN385 时钟固定；先用 .data 哨兵验证启动拷贝，真机换成读 PLL lock */
    return g_boot_clock_sentinel == 0x5A5A0001u;
}

static int post_sram_check(void) {
    for (unsigned i = 0u; i < 4u; i++) {
        if (g_post_sram[i] != 0u) {
            return 0; /* .bss 清零失败 */
        }
    }
    for (unsigned i = 0u; i < 4u; i++) {
        g_post_sram[i] = 0xA5A50000u ^ (i * 0x1111u);
    }
    for (unsigned i = 0u; i < 4u; i++) {
        if (g_post_sram[i] != (0xA5A50000u ^ (i * 0x1111u))) {
            return 0;
        }
    }
    for (unsigned i = 0u; i < 4u; i++) {
        g_post_sram[i] = 0x5A5A0000u | i;
    }
    for (unsigned i = 0u; i < 4u; i++) {
        if (g_post_sram[i] != (0x5A5A0000u | i)) {
            return 0;
        }
    }
    for (unsigned i = 0u; i < 4u; i++) {
        g_post_sram[i] = 0u;
    }
    return 1;
}

static int post_spi_check(int *badcrc_nack) {
    uint32_t v = 0u;
    *badcrc_nack = 0;
    if (!mock_spi_write(RADAR_REG_PROFILE, 0x12345678u)) {
        return 0;
    }
    if (!mock_spi_read(RADAR_REG_PROFILE, &v) || v != 0x12345678u) {
        return 0;
    }
    /* 故意坏 CRC：必须 NACK，且不能改写寄存器 */
    if (mock_spi_write_bad_crc(RADAR_REG_PROFILE, 0xDEADBEEFu)) {
        return 0;
    }
    *badcrc_nack = mock_spi_last_nack();
    if (!*badcrc_nack) {
        return 0;
    }
    if (!mock_spi_read(RADAR_REG_PROFILE, &v) || v != 0x12345678u) {
        return 0;
    }
    if (!mock_spi_write(RADAR_REG_PROFILE, 0u)) {
        return 0;
    }
    return 1;
}

static void post_run(void) {
    int clock_ok = post_clock_stub();
    int sram_ok = post_sram_check();
    int badcrc_nack = 0;
    int spi_ok = post_spi_check(&badcrc_nack);

    uart_puts("[POST] clock="); uart_put_ok(clock_ok);
    uart_puts(" sram="); uart_put_ok(sram_ok);
    uart_puts(" spi_crc="); uart_put_ok(spi_ok);
    uart_puts(" spi_badcrc="); uart_puts(badcrc_nack ? "NACK" : "UNEXPECTED_ACK");
    uart_puts("\n");

    if (!(clock_ok && sram_ok && spi_ok && badcrc_nack)) {
        enter_safe_state(DTC_POST_FAILED, "POST_FAILED", "POST_FAILED");
    }
}

/* ---------------- SPI 配置雷达与 PLL 等待 ---------------- */
static int radar_configure(void) {
    uint32_t chip = 0u;
    uint32_t rb = 0u;

    if (!mock_spi_read(RADAR_REG_CHIP_ID, &chip) || chip != RADAR_CHIP_ID_VALUE) {
        return 0;
    }
    if (!mock_spi_write(RADAR_REG_RF_INIT, RADAR_RF_INIT_MAGIC)) {
        return 0;
    }
    if (!mock_spi_write(RADAR_REG_PROFILE, PROFILE_VALUE)) {
        return 0;
    }
    if (!mock_spi_write(RADAR_REG_FRAME_CFG, FRAME_CFG_VALUE)) {
        return 0;
    }
    if (!mock_spi_read(RADAR_REG_PROFILE, &rb) || rb != PROFILE_VALUE) {
        return 0;
    }
    if (!mock_spi_read(RADAR_REG_FRAME_CFG, &rb) || rb != FRAME_CFG_VALUE) {
        return 0;
    }
    if (!mock_spi_write(RADAR_REG_RF_CTRL, RADAR_RF_CTRL_RF_EN)) {
        return 0;
    }

    uart_puts("[SPI] chip_id="); uart_put_hex32(chip);
    uart_puts(" profile="); uart_put_hex32(PROFILE_VALUE);
    uart_puts(" frame_cfg="); uart_put_hex32(FRAME_CFG_VALUE);
    uart_puts(" readback=OK\n");
    return 1;
}

static int radar_wait_pll(void) {
    uint32_t start = mock_radar_now_ms();
    for (;;) {
        uint32_t status = 0u;
        if (mock_spi_read(RADAR_REG_RF_STATUS, &status)
            && (status & RADAR_RF_STATUS_PLL_LOCK) != 0u) {
            uart_puts("[RF] init=OK pll_lock=OK\n");
            return 1;
        }
        wdg_service();
        uint32_t now = mock_radar_now_ms();
        if ((now - start) >= RADAR_PLL_TIMEOUT_MS) {
            break;
        }
        __asm volatile ("wfi");
    }
    uart_puts("[FAULT] code="); uart_put_hex32(DTC_RF_PLL_LOCK_TIMEOUT);
    uart_puts(" name=RF_PLL_LOCK_TIMEOUT waited_ms=");
    uart_put_u32(RADAR_PLL_TIMEOUT_MS);
    uart_puts("\n");
    return 0;
}

/* ---------------- 定点 range 处理：平方和 + 局部峰值 ---------------- */
static void process_half(uint32_t half) {
    const volatile uint16_t *buf = &g_dma_buf[half][0];
    for (uint32_t c = 0u; c < CHIRPS_PER_HALF; c++) {
        const volatile uint16_t *row = buf + (c * RANGE_BINS);
        for (uint32_t b = 0u; b < RANGE_BINS; b++) {
            uint32_t s = (uint32_t)row[b];
            g_range_power[b] += s * s; /* Q12 × Q12 = Q24，8 chirp 累加仍在 uint32 内 */
        }
    }
}

static void finish_frame(void) {
    uint32_t peaks = 0u;
    for (uint32_t b = 1u; b + 1u < RANGE_BINS; b++) {
        uint32_t p = g_range_power[b];
        if (p >= PEAK_THRESHOLD_Q24
            && p > g_range_power[b - 1u]
            && p >= g_range_power[b + 1u]) {
            peaks++;
            uart_puts("[DET] frame="); uart_put_u32(g_current_frame);
            uart_puts(" bin="); uart_put_u32(b);
            uart_puts(" range_mm="); uart_put_u32(b * RANGE_RES_MM);
            uart_puts(" power_q24="); uart_put_u32(p);
            uart_puts("\n");
        }
    }
    g_total_peaks += peaks;
    uart_puts("[FRAME] frame="); uart_put_u32(g_current_frame);
    uart_puts(" peaks="); uart_put_u32(peaks);
    uart_puts(" halves=2 dma_drops="); uart_put_u32(g_dma_drops);
    uart_puts(" wdg_fault="); uart_put_u32(g_wdg_fault);
    uart_puts("\n");
}

/* ---------------- SysTick 中断：时间基准、DMA 节拍、帧触发 ---------------- */
void SysTick_Handler(void) {
    g_tick_ms++;
    mock_radar_tick();

    if (g_wdg_enabled) {
        g_wdg_ticks++;
        if (g_wdg_ticks > WDG_TIMEOUT_MS) {
            g_wdg_fault = 1u;
        }
    }

    if (g_acq_enabled && (int32_t)(g_tick_ms - g_next_frame_ms) >= 0) {
        g_frame_due = 1u;
        g_next_frame_ms = g_tick_ms + FRAME_PERIOD_MS;
    }

    if (g_dma_active) {
        mock_dma_tick();
    }
}

/* ---------------- main ---------------- */
void main(void) {
    uart_init();
    mock_radar_init();

    uart_puts("[BOOT] mps2-an385 reset ok mock_regs=");
    uart_put_hex32((uint32_t)(uintptr_t)mock_radar_regs());
    uart_puts("\n");

    post_run();

    systick_init();
    wdg_enable();

    if (!radar_configure()) {
        enter_safe_state(DTC_SPI_CONFIG_MISMATCH, "SPI_CONFIG_MISMATCH", "SPI_CONFIG_MISMATCH");
    }
    if (!radar_wait_pll()) {
        enter_safe_state(DTC_RF_PLL_LOCK_TIMEOUT, "RF_PLL_LOCK_TIMEOUT", "RF_PLL_LOCK_TIMEOUT");
    }

    /* 先给下一次帧边界，再打开帧调度，避免 SysTick 在配置期间提前触发 */
    g_next_frame_ms = g_tick_ms + FRAME_PERIOD_MS;
    g_acq_enabled = 1u;

    uint32_t frames_done = 0u;
    for (;;) {
        wdg_service();
        if (g_wdg_fault) {
            uart_puts("[FAULT] code="); uart_put_hex32(DTC_WATCHDOG_TIMEOUT);
            uart_puts(" name=WATCHDOG_TIMEOUT\n");
            enter_safe_state(DTC_WATCHDOG_TIMEOUT, "WATCHDOG_TIMEOUT", "WATCHDOG_TIMEOUT");
        }

        if (g_frame_due) {
            g_frame_due = 0u;
            if (g_frame_active) {
                g_dma_drops++; /* 上一帧还没处理完，丢这一帧并计数 */
            } else {
                g_frame_active = 1u;
                g_current_frame = frames_done + 1u;
                for (uint32_t b = 0u; b < RANGE_BINS; b++) {
                    g_range_power[b] = 0u;
                }
                mock_dma_start_frame();
                uart_puts("[ACQ] frame="); uart_put_u32(g_current_frame);
                uart_puts(" samples="); uart_put_u32(FRAME_SAMPLES);
                uart_puts(" halves=2\n");
            }
        }

        if (g_dma_ready[0]) {
            g_dma_ready[0] = 0u;
            __asm volatile ("" ::: "memory");
            process_half(0u);
        }
        if (g_dma_ready[1]) {
            g_dma_ready[1] = 0u;
            __asm volatile ("" ::: "memory");
            process_half(1u);
            if (g_frame_active) {
                finish_frame();
                g_frame_active = 0u;
                frames_done++;
                if (frames_done >= TARGET_FRAMES) {
                    break;
                }
            }
        }

        __asm volatile ("wfi");
    }

    uart_puts("[DONE] frames="); uart_put_u32(frames_done);
    uart_puts(" peaks="); uart_put_u32(g_total_peaks);
    uart_puts(" ht_events="); uart_put_u32(g_ht_events);
    uart_puts(" tc_events="); uart_put_u32(g_tc_events);
    uart_puts(" dma_drops="); uart_put_u32(g_dma_drops);
    uart_puts(" wdg_fault="); uart_put_u32(g_wdg_fault);
    uart_puts(" wdg_services="); uart_put_u32(g_wdg_services);
    uart_puts(" dtc=0\n");

    for (;;) {
        __asm volatile ("wfi");
    }
}
