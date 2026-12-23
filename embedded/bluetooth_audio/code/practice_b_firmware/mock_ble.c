#include "mock_ble.h"

#define MOCK_MAGIC 0x424C4531u /* "BLE1" */

static MockBle g_mock;

MockBle *mock_ble_regs(void) { return &g_mock; }

void mock_ble_init(void) {
    g_mock.MAGIC = MOCK_MAGIC;
    g_mock.PRESENT = 1u;
#ifdef FAULT_SENSOR_I2C
    g_mock.FAULT_I2C = 1u;
#else
    g_mock.FAULT_I2C = 0u;
#endif
    g_mock.TEMP_MC = 25000u;
    g_mock.BATT_MV = 3900u;
    g_mock.RADIO_TX = 0u;
    g_mock.NOTIFY_COUNT = 0u;
}

int mock_sensor_read(uint32_t *temp_mc, uint32_t *batt_mv) {
    if (!g_mock.PRESENT || g_mock.FAULT_I2C) return 0;
    /* 每次读温度 +100mC，电量 -5mV，模拟缓慢变化且可重复 */
    *temp_mc = g_mock.TEMP_MC + g_mock.NOTIFY_COUNT * 100u;
    *batt_mv = g_mock.BATT_MV - g_mock.NOTIFY_COUNT * 5u;
    return 1;
}

void mock_radio_adv(void) { g_mock.RADIO_TX++; }

int mock_radio_notify(uint32_t seq, uint32_t temp_mc, uint32_t batt_mv) {
    if (!g_mock.PRESENT) return 0;
    (void)seq; (void)temp_mc; (void)batt_mv;
    g_mock.RADIO_TX++;
    g_mock.NOTIFY_COUNT++;
    return 1;
}
