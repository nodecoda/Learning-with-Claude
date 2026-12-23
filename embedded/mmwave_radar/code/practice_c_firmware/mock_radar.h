/* mock_radar.h — RAM 里的 mock 毫米波雷达寄存器块与 SPI/DMA 采样源 */
#ifndef MOCK_RADAR_H
#define MOCK_RADAR_H

#include <stdint.h>

#define RADAR_CHIP_ID_VALUE        0x00001630u
#define RADAR_RF_INIT_MAGIC        0x5A5A0001u
#define RADAR_RF_CTRL_RF_EN        0x00000001u
#define RADAR_RF_STATUS_PLL_LOCK   0x00000001u
#define RADAR_RF_STATUS_PLL_FAULT  0x00000002u
#define RADAR_SPI_STATUS_NACK      0x00000001u
#define RADAR_SPI_STATUS_CRC_ERR   0x00000002u

/* 寄存器偏移：真实芯片由 SPI/MMIO 暴露；本练习放在 data SRAM 的 .mock_regs 段 */
#define RADAR_REG_CHIP_ID     0x00u
#define RADAR_REG_RF_CTRL     0x04u
#define RADAR_REG_RF_STATUS   0x08u
#define RADAR_REG_RF_INIT     0x0Cu
#define RADAR_REG_PROFILE     0x10u
#define RADAR_REG_FRAME_CFG   0x14u
#define RADAR_REG_SPI_STATUS  0x18u
#define RADAR_REG_SPI_CMD     0x1Cu
#define RADAR_REG_SPI_DATA    0x20u
#define RADAR_REG_DMA_CFG     0x24u
#define RADAR_REG_DMA_STATUS  0x28u

#define RADAR_PLL_LOCK_DELAY_MS 3u
#define RADAR_PLL_TIMEOUT_MS    50u

typedef struct {
    volatile uint32_t CHIP_ID;      /* 0x00 RO */
    volatile uint32_t RF_CTRL;      /* 0x04 RW bit0=RF_EN */
    volatile uint32_t RF_STATUS;    /* 0x08 RO bit0=PLL_LOCK bit1=PLL_FAULT */
    volatile uint32_t RF_INIT;      /* 0x0C RW 写 MAGIC 后才允许 RF_EN */
    volatile uint32_t PROFILE;      /* 0x10 RW chirp profile */
    volatile uint32_t FRAME_CFG;    /* 0x14 RW frame config */
    volatile uint32_t SPI_STATUS;   /* 0x18 RO bit0=NACK bit1=CRC_ERR */
    volatile uint32_t SPI_CMD;      /* 0x1C RW 最近一次地址 */
    volatile uint32_t SPI_DATA;     /* 0x20 RW 最近一次数据/读回 */
    volatile uint32_t DMA_CFG;      /* 0x24 RW */
    volatile uint32_t DMA_STATUS;   /* 0x28 RO */
    volatile uint32_t RESERVED[5];  /* 0x2C..0x3C 保留，补齐 64 B */
} MockRadarRegs;

void mock_radar_init(void);
volatile MockRadarRegs *mock_radar_regs(void);
void mock_radar_tick(void);
uint32_t mock_radar_now_ms(void);

/* 带 CRC-8 的 SPI 事务：成功返回 1；CRC 错或 NACK 返回 0 */
int mock_spi_write(uint32_t addr, uint32_t data);
int mock_spi_read(uint32_t addr, uint32_t *out);
int mock_spi_write_bad_crc(uint32_t addr, uint32_t data); /* 故意坏 CRC，用于 POST */
int mock_spi_last_nack(void);

/* mock DMA 的采样源：按 chirp × range bin 顺序生成 Q12 样本 */
void mock_radar_reset_sample_stream(void);
uint16_t mock_radar_next_sample(void);

#endif
