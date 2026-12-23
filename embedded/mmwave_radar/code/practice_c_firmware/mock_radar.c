/* mock_radar.c — RAM mock 雷达寄存器、CRC/NACK SPI 桩、PLL 状态机、合成 ADC 样本 */
#include "mock_radar.h"

#include <stddef.h>

_Static_assert(sizeof(MockRadarRegs) == 64u, "mock radar register block must be 64 bytes");
_Static_assert(offsetof(MockRadarRegs, RF_CTRL) == 0x04u, "RF_CTRL offset");
_Static_assert(offsetof(MockRadarRegs, RF_STATUS) == 0x08u, "RF_STATUS offset");
_Static_assert(offsetof(MockRadarRegs, SPI_STATUS) == 0x18u, "SPI_STATUS offset");
_Static_assert(offsetof(MockRadarRegs, DMA_STATUS) == 0x28u, "DMA_STATUS offset");

/* 由 linker.ld 放进 data SRAM 的 .mock_regs 段；不是真实外设地址 */
__attribute__((section(".mock_regs"), used, aligned(32)))
volatile MockRadarRegs g_mock_radar;

static uint32_t s_now_ms;
static uint32_t s_rf_enable_ms;
static int s_rf_init_done;
static uint32_t s_chirp;
static uint32_t s_bin;

#define MOCK_RANGE_BINS 64u
#define MOCK_CHIRPS     8u

static const struct {
    uint16_t bin;
    uint16_t amp;
} k_targets[2] = {
    {10u, 1800u},   /* 2.34 m，强目标 */
    {27u, 1200u},   /* 6.318 m，次强目标 */
};

static uint8_t crc8_step(uint8_t crc, uint8_t byte) {
    uint8_t c = (uint8_t)(crc ^ byte);
    for (unsigned i = 0; i < 8u; i++) {
        if ((c & 0x80u) != 0u) {
            c = (uint8_t)((uint8_t)(c << 1) ^ 0x07u);
        } else {
            c = (uint8_t)(c << 1);
        }
    }
    return c;
}

/* 帧格式：1B write 标志 + 4B 小端地址 + 4B 小端数据，poly=0x07，init=0x00 */
static uint8_t spi_frame_crc(uint32_t addr, uint32_t data, uint32_t is_write) {
    uint8_t crc = 0u;
    crc = crc8_step(crc, (uint8_t)is_write);
    for (unsigned i = 0; i < 4u; i++) {
        crc = crc8_step(crc, (uint8_t)((addr >> (8u * i)) & 0xFFu));
    }
    for (unsigned i = 0; i < 4u; i++) {
        crc = crc8_step(crc, (uint8_t)((data >> (8u * i)) & 0xFFu));
    }
    return crc;
}

static int radar_apply_write(uint32_t addr, uint32_t data) {
    volatile MockRadarRegs *r = &g_mock_radar;
    switch (addr) {
    case RADAR_REG_RF_INIT:
        r->RF_INIT = data;
        if (data == RADAR_RF_INIT_MAGIC) {
            s_rf_init_done = 1;
        }
        return 1;
    case RADAR_REG_PROFILE:
        r->PROFILE = data;
        return 1;
    case RADAR_REG_FRAME_CFG:
        r->FRAME_CFG = data;
        return 1;
    case RADAR_REG_DMA_CFG:
        r->DMA_CFG = data;
        return 1;
    case RADAR_REG_RF_CTRL:
        if ((data & RADAR_RF_CTRL_RF_EN) != 0u && !s_rf_init_done) {
            return 0; /* 未完成 RF_INIT 就使能 RF：NACK */
        }
        r->RF_CTRL = data;
        if ((data & RADAR_RF_CTRL_RF_EN) != 0u) {
            s_rf_enable_ms = s_now_ms;
            r->RF_STATUS = 0u;
        } else {
            r->RF_STATUS = 0u;
        }
        return 1;
    default:
        return 0; /* 只读或未知地址：NACK */
    }
}

static int radar_apply_read(uint32_t addr, uint32_t *out) {
    volatile MockRadarRegs *r = &g_mock_radar;
    switch (addr) {
    case RADAR_REG_CHIP_ID:    *out = RADAR_CHIP_ID_VALUE; return 1;
    case RADAR_REG_RF_CTRL:    *out = r->RF_CTRL;          return 1;
    case RADAR_REG_RF_STATUS:  *out = r->RF_STATUS;        return 1;
    case RADAR_REG_RF_INIT:    *out = r->RF_INIT;          return 1;
    case RADAR_REG_PROFILE:    *out = r->PROFILE;          return 1;
    case RADAR_REG_FRAME_CFG:  *out = r->FRAME_CFG;        return 1;
    case RADAR_REG_SPI_STATUS: *out = r->SPI_STATUS;       return 1;
    case RADAR_REG_SPI_CMD:    *out = r->SPI_CMD;          return 1;
    case RADAR_REG_SPI_DATA:   *out = r->SPI_DATA;         return 1;
    case RADAR_REG_DMA_CFG:    *out = r->DMA_CFG;          return 1;
    case RADAR_REG_DMA_STATUS: *out = r->DMA_STATUS;       return 1;
    default: return 0;
    }
}

static int mock_spi_transfer(uint32_t addr, uint32_t data, uint32_t is_write,
                             uint8_t crc, uint32_t *rdata) {
    volatile MockRadarRegs *r = &g_mock_radar;
    r->SPI_CMD = addr;
    r->SPI_DATA = data;

    if (crc != spi_frame_crc(addr, data, is_write)) {
        r->SPI_STATUS = RADAR_SPI_STATUS_NACK | RADAR_SPI_STATUS_CRC_ERR;
        if (rdata != NULL) {
            *rdata = 0u;
        }
        return 0;
    }

    if (is_write != 0u) {
        if (!radar_apply_write(addr, data)) {
            r->SPI_STATUS = RADAR_SPI_STATUS_NACK;
            if (rdata != NULL) {
                *rdata = 0u;
            }
            return 0;
        }
        r->SPI_STATUS = 0u;
        if (rdata != NULL) {
            *rdata = 0u;
        }
        return 1;
    }

    uint32_t value = 0u;
    if (!radar_apply_read(addr, &value)) {
        r->SPI_STATUS = RADAR_SPI_STATUS_NACK;
        if (rdata != NULL) {
            *rdata = 0u;
        }
        return 0;
    }
    r->SPI_DATA = value;
    r->SPI_STATUS = 0u;
    if (rdata != NULL) {
        *rdata = value;
    }
    return 1;
}

void mock_radar_init(void) {
    volatile MockRadarRegs *r = &g_mock_radar;
    /* .mock_regs 是 NOLOAD，必须显式初始化，不能假设上电为 0 */
    r->CHIP_ID = RADAR_CHIP_ID_VALUE;
    r->RF_CTRL = 0u;
    r->RF_STATUS = 0u;
    r->RF_INIT = 0u;
    r->PROFILE = 0u;
    r->FRAME_CFG = 0u;
    r->SPI_STATUS = 0u;
    r->SPI_CMD = 0u;
    r->SPI_DATA = 0u;
    r->DMA_CFG = 0u;
    r->DMA_STATUS = 0u;
    for (unsigned i = 0; i < 5u; i++) {
        r->RESERVED[i] = 0u;
    }
    s_now_ms = 0u;
    s_rf_enable_ms = 0u;
    s_rf_init_done = 0;
    s_chirp = 0u;
    s_bin = 0u;
}

volatile MockRadarRegs *mock_radar_regs(void) {
    return &g_mock_radar;
}

void mock_radar_tick(void) {
    volatile MockRadarRegs *r = &g_mock_radar;
    s_now_ms++;
    if ((r->RF_CTRL & RADAR_RF_CTRL_RF_EN) == 0u) {
        return;
    }
#if defined(FAULT_RF_PLL) && (FAULT_RF_PLL != 0)
    r->RF_STATUS &= ~RADAR_RF_STATUS_PLL_LOCK;
    if ((s_now_ms - s_rf_enable_ms) >= RADAR_PLL_TIMEOUT_MS) {
        r->RF_STATUS |= RADAR_RF_STATUS_PLL_FAULT;
    }
#else
    if ((s_now_ms - s_rf_enable_ms) >= RADAR_PLL_LOCK_DELAY_MS) {
        r->RF_STATUS |= RADAR_RF_STATUS_PLL_LOCK;
    }
#endif
}

uint32_t mock_radar_now_ms(void) {
    return s_now_ms;
}

int mock_spi_write(uint32_t addr, uint32_t data) {
    return mock_spi_transfer(addr, data, 1u, spi_frame_crc(addr, data, 1u), NULL);
}

int mock_spi_read(uint32_t addr, uint32_t *out) {
    return mock_spi_transfer(addr, 0u, 0u, spi_frame_crc(addr, 0u, 0u), out);
}

int mock_spi_write_bad_crc(uint32_t addr, uint32_t data) {
    uint8_t bad = (uint8_t)(spi_frame_crc(addr, data, 1u) ^ 0xFFu);
    return mock_spi_transfer(addr, data, 1u, bad, NULL);
}

int mock_spi_last_nack(void) {
    return (g_mock_radar.SPI_STATUS & RADAR_SPI_STATUS_NACK) != 0u;
}

void mock_radar_reset_sample_stream(void) {
    s_chirp = 0u;
    s_bin = 0u;
}

uint16_t mock_radar_next_sample(void) {
    uint32_t v = 64u; /* 噪声底：64 LSB */
    for (unsigned t = 0; t < 2u; t++) {
        int32_t d = (int32_t)s_bin - (int32_t)k_targets[t].bin;
        if (d == 0) {
            v += k_targets[t].amp;
        } else if (d == 1 || d == -1) {
            v += (uint32_t)k_targets[t].amp / 2u;
        } else if (d == 2 || d == -2) {
            v += (uint32_t)k_targets[t].amp / 4u;
        }
    }
    v += (s_chirp * 37u + s_bin * 13u) % 17u; /* 确定性斑点，避免全帧常量 */
    if (v > 4095u) {
        v = 4095u; /* 12-bit ADC 饱和 */
    }

    uint16_t sample = (uint16_t)v;
    s_bin++;
    if (s_bin == MOCK_RANGE_BINS) {
        s_bin = 0u;
        s_chirp++;
        if (s_chirp == MOCK_CHIRPS) {
            s_chirp = 0u;
        }
    }
    return sample;
}
