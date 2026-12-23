#ifndef MOCK_BLE_H
#define MOCK_BLE_H
#include <stdint.h>

typedef struct {
    volatile uint32_t MAGIC;
    volatile uint32_t PRESENT;
    volatile uint32_t FAULT_I2C;
    volatile uint32_t TEMP_MC;
    volatile uint32_t BATT_MV;
    volatile uint32_t RADIO_TX;
    volatile uint32_t NOTIFY_COUNT;
} MockBle;

MockBle *mock_ble_regs(void);
void mock_ble_init(void);
int mock_sensor_read(uint32_t *temp_mc, uint32_t *batt_mv);
void mock_radio_adv(void);
int mock_radio_notify(uint32_t seq, uint32_t temp_mc, uint32_t batt_mv);
#endif
