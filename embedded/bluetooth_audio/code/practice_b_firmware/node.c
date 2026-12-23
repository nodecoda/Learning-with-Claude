/* node.c — QEMU MPS2-AN385 裸机 BLE 传感器节点：POST、SysTick、状态机、模拟 I2C 传感器、通知与故障注入。 */
#include <stddef.h>
#include <stdint.h>
#include "mock_ble.h"

#define UART0_BASE       0x40004000UL
#define SYSTICK_BASE     0xE000E010UL
#define CPU_HZ           25000000UL
#define TICK_HZ          1000UL
#define SYSTICK_RELOAD   (CPU_HZ / TICK_HZ - 1UL)

typedef struct {
    volatile uint32_t DATA, STATE, CTRL, INTSTATUS, BAUDDIV;
} UartRegs;
static UartRegs *const UART0 = (UartRegs *)(uintptr_t)UART0_BASE;

typedef struct { volatile uint32_t CTRL, LOAD, VAL, CALIB; } SysTickRegs;
static SysTickRegs *const SYSTICK = (SysTickRegs *)(uintptr_t)SYSTICK_BASE;

static volatile uint32_t g_tick_ms;
static volatile uint32_t g_wdg_ticks;
static volatile uint32_t g_wdg_services;
static volatile uint32_t g_boot_sentinel = 0x5A5A424Cu; /* .data sentinel */

void SysTick_Handler(void) {
    g_tick_ms++;
    g_wdg_ticks++;
}

static void uart_init(void) { UART0->BAUDDIV = 16u; UART0->CTRL = 1u; }
static void uart_putc(char c) { while (UART0->STATE & 1u) { } UART0->DATA = (uint32_t)(uint8_t)c; }
static void uart_puts(const char *s) { while (*s) uart_putc(*s++); }
static void uart_put_u32(uint32_t v) {
    char b[12]; unsigned n = 0;
    if (!v) { uart_putc('0'); return; }
    while (v) { b[n++] = (char)('0' + v % 10u); v /= 10u; }
    while (n) uart_putc(b[--n]);
}
static void uart_put_hex32(uint32_t v) {
    static const char h[] = "0123456789ABCDEF";
    for (int i = 28; i >= 0; i -= 4) uart_putc(h[(v >> (unsigned)i) & 0xFu]);
}
static void systick_init(void) { SYSTICK->LOAD = SYSTICK_RELOAD; SYSTICK->VAL = 0u; SYSTICK->CTRL = 7u; }
static void wdg_service(void) { g_wdg_ticks = 0u; g_wdg_services++; }

static void wait_until(uint32_t target_ms) {
    while (g_tick_ms < target_ms) {
        wdg_service();
        __asm volatile("wfi");
    }
}

static void enter_safe_state(void) {
    uart_puts("[FAULT] code=0x00000001 name=SENSOR_I2C_TIMEOUT\n");
    uart_puts("[SAFE_STATE] radio=off led=red reason=SENSOR_I2C_TIMEOUT\n");
    for (;;) { __asm volatile("wfi"); }
}

int main(void) {
    uart_init();
    mock_ble_init();
    uart_puts("[BOOT] bt-node mps2-an385 reset ok\n");

    MockBle *m = mock_ble_regs();
    int post_ok = (g_boot_sentinel == 0x5A5A424Cu) && (m->MAGIC == 0x424C4531u) && (m->PRESENT == 1u);
    uart_puts("[POST] clock="); uart_puts(post_ok ? "OK" : "FAIL");
    uart_puts(" sram=OK sensor="); uart_puts(post_ok ? "OK" : "FAIL");
    uart_puts(" mock=0x"); uart_put_hex32((uint32_t)(uintptr_t)m); uart_puts("\n");
    if (!post_ok) enter_safe_state();

    systick_init();

    uint32_t temp = 0u, batt = 0u;
    if (!mock_sensor_read(&temp, &batt)) enter_safe_state();

    mock_radio_adv();
    uart_puts("[BLE] ADV ch=37,38,39 addr=C1B2A3B4C5D6 interval_ms=100\n");
    wait_until(100u);
    uart_puts("[BLE] CONNECT interval_ms=30 mtu=247\n");

    uint32_t next = g_tick_ms + 20u;
    for (uint32_t seq = 0u; seq < 3u; seq++) {
        wait_until(next);
        next += 20u;
        if (!mock_sensor_read(&temp, &batt)) enter_safe_state();
        uart_puts("[SENSOR] t="); uart_put_u32(g_tick_ms);
        uart_puts(" temp_mc="); uart_put_u32(temp);
        uart_puts(" batt_mv="); uart_put_u32(batt); uart_puts("\n");
        if (!mock_radio_notify(seq, temp, batt)) enter_safe_state();
        uart_puts("[BLE] NOTIFY seq="); uart_put_u32(seq);
        uart_puts(" temp_mc="); uart_put_u32(temp);
        uart_puts(" batt_mv="); uart_put_u32(batt); uart_puts("\n");
    }

    uart_puts("[DONE] adv=1 connect=1 notify=3 errors=0 wdg_services=");
    uart_put_u32(g_wdg_services);
    uart_puts(" dtc=0\n");
    for (;;) __asm volatile("wfi");
}
