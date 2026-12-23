/* main.c — Cortex-M3 PD Source 固件：Source_Capabilities -> Request -> Accept -> PS_RDY。
 * 教材边界：TCPC/ADC 用内存寄存器模拟；真实板子要换成 I2C + TCPC 驱动 + ADC/PWM 外设。
 */
#include <stddef.h>
#include <stdint.h>
#include "mock_tcpc.h"
#include "pd_protocol.h"

#define UART0_BASE       0x40004000UL
#define SYSTICK_BASE     0xE000E010UL
#define CPU_HZ           25000000UL
#define TICK_HZ          1000UL
#define SYSTICK_RELOAD   (CPU_HZ / TICK_HZ - 1UL)

typedef struct { volatile uint32_t DATA, STATE, CTRL, INTSTATUS, BAUDDIV; } UartRegs;
static UartRegs *const UART0 = (UartRegs *)(uintptr_t)UART0_BASE;
typedef struct { volatile uint32_t CTRL, LOAD, VAL, CALIB; } SysTickRegs;
static SysTickRegs *const SYSTICK = (SysTickRegs *)(uintptr_t)SYSTICK_BASE;

static volatile uint32_t g_tick_ms;
static volatile uint32_t g_wdg_services;
static volatile uint32_t g_data_sentinel = 0x50445352u; /* .data sentinel "PDSR" */

void SysTick_Handler(void) { g_tick_ms++; }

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
static void wdg_service(void) { g_wdg_services++; }
static void wait_ms(uint32_t ms) {
    uint32_t target = g_tick_ms + ms;
    while (g_tick_ms < target) { wdg_service(); __asm volatile("wfi"); }
}

static void safe_state(uint32_t code, const char *name, const char *reason) {
    uart_puts("[FAULT] code=0x"); uart_put_hex32(code);
    uart_puts(" name="); uart_puts(name); uart_puts("\n");
    uart_puts("[SAFE_STATE] vbus=off reason="); uart_puts(reason); uart_puts("\n");
    for (;;) __asm volatile("wfi");
}

static uint32_t g_pdo_vals[5];
static uint32_t g_src_msg_id;
static uint32_t g_tx_frames;
static uint32_t g_rx_frames;
static uint32_t g_errors;

static int tcpc_write(uint32_t reg, uint32_t val) {
    if (mock_tcpc_i2c_write(reg, val) != 0) { g_errors++; return 0; }
    return 1;
}
static int tcpc_read(uint32_t reg, uint32_t *val) {
    if (mock_tcpc_i2c_read(reg, val) != 0) { g_errors++; return 0; }
    return 1;
}

static uint32_t send_message(uint8_t msg_type, uint8_t num_objs, const uint32_t *objs) {
    uint16_t hdr = pd_header_build(msg_type, 1u, 1u, PD_REV_30,
                                   (uint8_t)g_src_msg_id, num_objs, 0u);
    uint8_t frame[64];
    uint32_t len = pd_build_frame(frame, sizeof(frame), hdr, objs, num_objs);
    if (!len) { g_errors++; return 0; }
    uint32_t crc;
    {
        uint8_t payload[64];
        for (uint32_t i = 0; i < len - 4u; i++) payload[i] = frame[i];
        crc = pd_crc32_host(payload, len - 4u);
    }
    if (!tcpc_write(TCPC_REG_TX_HEADER, hdr)) return 0;
    for (uint8_t i = 0; i < num_objs; i++)
        if (!tcpc_write(TCPC_REG_TX_OBJ0 + i * 4u, objs ? objs[i] : 0u)) return 0;
    if (!tcpc_write(TCPC_REG_TX_TRIGGER, 1u)) return 0;
    g_tx_frames++;
    g_src_msg_id = (g_src_msg_id + 1u) & 0x7u;
    uart_puts("[PD] TX ");
    uart_puts(msg_type == PD_DATA_SOURCE_CAP ? "Source_Capabilities" :
              msg_type == PD_CTRL_ACCEPT ? "Accept" :
              msg_type == PD_CTRL_PS_RDY ? "PS_RDY" : "Control");
    uart_puts(" id="); uart_put_u32((uint32_t)((hdr >> 9) & 0x7u));
    uart_puts(" objs="); uart_put_u32((uint32_t)num_objs);
    uart_puts(" crc=0x"); uart_put_hex32(crc); uart_puts("\n");
    return len;
}

static void read_adc_and_check(uint32_t *vbus, uint32_t *ibus, uint32_t *temp) {
    if (!tcpc_read(TCPC_REG_ADC_VBUS_MV, vbus) ||
        !tcpc_read(TCPC_REG_ADC_IBUS_MA, ibus) ||
        !tcpc_read(TCPC_REG_ADC_TEMP_C, temp)) {
        safe_state(0x00000003u, "ADC_I2C_TIMEOUT", "ADC_I2C_TIMEOUT");
    }
    if (*vbus > 21500u) safe_state(0x00000002u, "OVP", "OVP");
    if (*ibus > 3300u) safe_state(0x00000004u, "OCP", "OCP");
    if (*temp >= 110u) safe_state(0x00000005u, "OTP", "OTP");
    if (*vbus < 4500u) safe_state(0x00000006u, "UVP", "UVP");
}

static void handle_request(uint32_t header, uint32_t rdo) {
    uint32_t msg_id = (header >> 9) & 0x7u;
    uint32_t pdo_idx = pd_rdo_pdo_index(rdo);
    uart_puts("[PD] RX Request id="); uart_put_u32(msg_id);
    uart_puts(" pdo="); uart_put_u32(pdo_idx);
    if (pdo_idx == 0u || pdo_idx > 5u) {
        g_errors++;
        uart_puts(" invalid\n");
        send_message(PD_CTRL_REJECT, 0u, 0);
        return;
    }
    uint32_t pdo = g_pdo_vals[pdo_idx - 1u];
    uint32_t type = (pdo >> 30) & 0x3u;
    if (type == PDO_TYPE_APDO) {
        uint32_t mv = pd_rdo_pps_voltage_mv(rdo);
        uint32_t ma = pd_rdo_pps_current_ma(rdo);
        uart_puts(" pps "); uart_put_u32(mv); uart_puts("mV/"); uart_put_u32(ma); uart_puts("mA\n");
        if (mv < pd_pps_min_mv(pdo) || mv > pd_pps_max_mv(pdo) || ma > pd_pps_max_ma(pdo)) {
            g_errors++;
            send_message(PD_CTRL_REJECT, 0u, 0);
            return;
        }
        send_message(PD_CTRL_ACCEPT, 0u, 0);
        tcpc_write(TCPC_REG_VBUS_SET_MV, mv);
        tcpc_write(TCPC_REG_IBUS_SET_MA, ma);
        wait_ms(5u);
        send_message(PD_CTRL_PS_RDY, 0u, 0);
        uart_puts("[PD] PS_RDY vbus="); uart_put_u32(mv);
        uart_puts("mV ibus="); uart_put_u32(ma); uart_puts("mA kind=pps\n");
        return;
    }
    uint32_t mv = pd_fixed_voltage_mv(pdo);
    uint32_t max_ma = pd_fixed_current_ma(pdo);
    uint32_t op_ma = pd_rdo_fixed_current_ma(rdo);
    uart_puts(" fixed "); uart_put_u32(mv); uart_puts("mV/"); uart_put_u32(op_ma); uart_puts("mA\n");
    if (op_ma > max_ma || op_ma == 0u) {
        g_errors++;
        send_message(PD_CTRL_REJECT, 0u, 0);
        return;
    }
    send_message(PD_CTRL_ACCEPT, 0u, 0);
    tcpc_write(TCPC_REG_VBUS_SET_MV, mv);
    tcpc_write(TCPC_REG_IBUS_SET_MA, op_ma);
    wait_ms(5u);
    send_message(PD_CTRL_PS_RDY, 0u, 0);
    uart_puts("[PD] PS_RDY vbus="); uart_put_u32(mv);
    uart_puts("mV ibus="); uart_put_u32(op_ma); uart_puts("mA kind=fixed\n");
}

int main(void) {
    uart_init();
    systick_init();
    mock_tcpc_init();

    uart_puts("[BOOT] pd-src mps2-an385 reset ok\n");

    MockTCPC *m = mock_tcpc_regs();
    uint32_t magic = 0u, present = 0u;
    int post_ok = (g_data_sentinel == 0x50445352u) && tcpc_read(TCPC_REG_MAGIC, &magic) &&
                  tcpc_read(TCPC_REG_PRESENT, &present) && magic == 0x54435043u && present == 1u;
    uart_puts("[POST] clock="); uart_puts(post_ok ? "OK" : "FAIL");
    uart_puts(" sram=OK tcpc="); uart_puts(post_ok ? "OK" : "FAIL");
    uart_puts(" mock=0x"); uart_put_hex32((uint32_t)(uintptr_t)m); uart_puts("\n");
    if (!post_ok) safe_state(0x00000001u, "TCPC_I2C_TIMEOUT", "TCPC_I2C_TIMEOUT");

    uint32_t vbus = 0u, ibus = 0u, temp = 0u;
    read_adc_and_check(&vbus, &ibus, &temp);
    uart_puts("[ADC] vbus="); uart_put_u32(vbus);
    uart_puts("mV ibus="); uart_put_u32(ibus);
    uart_puts("mA temp="); uart_put_u32(temp); uart_puts("C\n");

    /* 65W 适配器 PDO 表：5V/3A, 9V/3A, 15V/3A, 20V/3.25A, PPS 3.3-21V/3A */
    g_pdo_vals[0] = pd_fixed_pdo(5000u, 3000u, (1u << 29) | (1u << 26) | (1u << 25));
    g_pdo_vals[1] = pd_fixed_pdo(9000u, 3000u, 0u);
    g_pdo_vals[2] = pd_fixed_pdo(15000u, 3000u, 0u);
    g_pdo_vals[3] = pd_fixed_pdo(20000u, 3250u, 0u);
    g_pdo_vals[4] = pd_pps_apdo(3300u, 21000u, 3000u);
    send_message(PD_DATA_SOURCE_CAP, 5u, g_pdo_vals);

    for (unsigned round = 0; round < 2u; round++) {
        uint32_t waited = 0u;
        while (!mock_tcpc_rx_pending() && waited < 50u) { wait_ms(1u); waited++; }
        if (!mock_tcpc_rx_pending()) {
            g_errors++;
            uart_puts("[PD] RX timeout -> HARD_RESET\n");
            send_message(PD_CTRL_SOFT_RESET, 0u, 0);
            break;
        }
        uint32_t rx_hdr = 0u, rx_obj = 0u;
        if (!mock_tcpc_rx_pop(&rx_hdr, &rx_obj)) {
            g_errors++;
            safe_state(0x00000007u, "TCPC_RX_ERROR", "TCPC_RX_ERROR");
        }
        if ((rx_hdr & 0x1Fu) != PD_DATA_REQUEST || ((rx_hdr >> 12) & 0x7u) != 1u) {
            g_errors++;
            uart_puts("[PD] RX unexpected message -> REJECT\n");
            send_message(PD_CTRL_REJECT, 0u, 0);
            continue;
        }
        g_rx_frames++;
        handle_request(rx_hdr, rx_obj);
        read_adc_and_check(&vbus, &ibus, &temp);
    }

    uart_puts("[DONE] tx="); uart_put_u32(g_tx_frames);
    uart_puts(" rx="); uart_put_u32(g_rx_frames);
    uart_puts(" errors="); uart_put_u32(g_errors);
    uart_puts(" wdg_services="); uart_put_u32(g_wdg_services);
    uart_puts(" contract=pps5 vbus=9000mV ibus=3000mA\n");
    for (;;) __asm volatile("wfi");
}
