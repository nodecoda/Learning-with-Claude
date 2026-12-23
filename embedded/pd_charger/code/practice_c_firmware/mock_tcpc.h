#ifndef MOCK_TCPC_H
#define MOCK_TCPC_H
#include <stdint.h>

#define TCPC_REG_MAGIC        0x00u
#define TCPC_REG_PRESENT      0x04u
#define TCPC_REG_INT_STATUS   0x08u
#define TCPC_REG_CC_STATUS    0x0Cu
#define TCPC_REG_RX_HEADER    0x10u
#define TCPC_REG_RX_OBJ0      0x14u
#define TCPC_REG_TX_HEADER    0x20u
#define TCPC_REG_TX_OBJ0      0x24u
#define TCPC_REG_TX_TRIGGER   0x28u
#define TCPC_REG_VBUS_SET_MV  0x30u
#define TCPC_REG_IBUS_SET_MA  0x34u
#define TCPC_REG_ADC_VBUS_MV  0x40u
#define TCPC_REG_ADC_IBUS_MA  0x44u
#define TCPC_REG_ADC_TEMP_C   0x48u
#define TCPC_REG_TX_COUNT     0x50u
#define TCPC_REG_RX_COUNT     0x54u

typedef struct {
    volatile uint32_t regs[0x60 / 4];
    volatile uint32_t i2c_reads;
    volatile uint32_t i2c_writes;
    volatile uint32_t rx_pos;
    volatile uint32_t rx_headers[2];
    volatile uint32_t rx_objs[2];
} MockTCPC;

void mock_tcpc_init(void);
MockTCPC *mock_tcpc_regs(void);
int mock_tcpc_i2c_read(uint32_t reg, uint32_t *val);
int mock_tcpc_i2c_write(uint32_t reg, uint32_t val);
int mock_tcpc_rx_pending(void);
int mock_tcpc_rx_pop(uint32_t *header, uint32_t *obj);
#endif
