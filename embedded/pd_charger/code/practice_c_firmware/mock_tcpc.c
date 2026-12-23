#include "mock_tcpc.h"
#include "pd_protocol.h"

/* 0x54435043 = "TCPC" */
static MockTCPC g_tcpc;

MockTCPC *mock_tcpc_regs(void) { return &g_tcpc; }

void mock_tcpc_init(void) {
    for (unsigned i = 0; i < (sizeof(g_tcpc.regs) / sizeof(g_tcpc.regs[0])); i++)
        g_tcpc.regs[i] = 0u;
    g_tcpc.regs[TCPC_REG_MAGIC / 4] = 0x54435043u;
    g_tcpc.regs[TCPC_REG_PRESENT / 4] = 1u;
    g_tcpc.regs[TCPC_REG_INT_STATUS / 4] = 1u;
    g_tcpc.regs[TCPC_REG_CC_STATUS / 4] = 0x1u; /* attached, CC1 */
    uint32_t vbus = 20000u, ibus = 3250u, temp = 45u;
#ifdef FAULT_OVP
    vbus = 22500u;
#endif
#ifdef FAULT_TCPC_I2C
    /* 读取时返回错误，POST 会进入安全态 */
#endif
    g_tcpc.regs[TCPC_REG_ADC_VBUS_MV / 4] = vbus;
    g_tcpc.regs[TCPC_REG_ADC_IBUS_MA / 4] = ibus;
    g_tcpc.regs[TCPC_REG_ADC_TEMP_C / 4] = temp;

    /* 预置 2 个 Sink 请求：先固定 20V/3.25A，再 PPS 9V/3A。
     * 请求 pdo#4 是 20V/3.25A；pdo#5 是 PPS APDO。 */
    g_tcpc.rx_headers[0] = pd_header_build(PD_DATA_REQUEST, 0u, 0u, PD_REV_30, 0u, 1u, 0u);
    g_tcpc.rx_objs[0] = pd_rdo_fixed(4u, 3250u, 3250u);
    g_tcpc.rx_headers[1] = pd_header_build(PD_DATA_REQUEST, 0u, 0u, PD_REV_30, 1u, 1u, 0u);
    g_tcpc.rx_objs[1] = pd_rdo_pps(5u, 9000u, 3000u);
    g_tcpc.rx_pos = 0u;
}

int mock_tcpc_i2c_read(uint32_t reg, uint32_t *val) {
#ifdef FAULT_TCPC_I2C
    (void)reg; (void)val;
    return -1;
#else
    if (reg >= 0x60u || val == 0) return -1;
    g_tcpc.i2c_reads++;
    *val = g_tcpc.regs[reg / 4];
    return 0;
#endif
}

int mock_tcpc_i2c_write(uint32_t reg, uint32_t val) {
    if (reg >= 0x60u) return -1;
    g_tcpc.i2c_writes++;
    g_tcpc.regs[reg / 4] = val;
    if (reg == TCPC_REG_TX_TRIGGER) g_tcpc.regs[TCPC_REG_TX_COUNT / 4]++;
    return 0;
}

int mock_tcpc_rx_pending(void) { return g_tcpc.rx_pos < 2u; }

int mock_tcpc_rx_pop(uint32_t *header, uint32_t *obj) {
    if (g_tcpc.rx_pos >= 2u) return 0;
    *header = g_tcpc.rx_headers[g_tcpc.rx_pos];
    *obj = g_tcpc.rx_objs[g_tcpc.rx_pos];
    g_tcpc.rx_pos++;
    g_tcpc.regs[TCPC_REG_RX_COUNT / 4]++;
    return 1;
}
