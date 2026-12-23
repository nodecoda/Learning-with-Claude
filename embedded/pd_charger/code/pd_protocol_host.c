/* pd_protocol_host.c — Ch 20 host-side C reference for PD header/PDO/RDO/CRC.
 * Build: gcc -std=c11 -O2 -Wall -Wextra -Werror pd_protocol_host.c -o out
 * Outputs key=value lines compared against Python pd_core by 20_protocol_c_impl.py.
 * Bitfield layout is implementation-defined in C; the runtime check shows it
 * matches on this toolchain, while firmware (practice_c_firmware/pd_protocol.c)
 * uses explicit shifts for portability.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define PD_DATA_REQUEST 2u
#define PD_REV_30       2u

static uint32_t crc32_pd(const uint8_t *data, uint32_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (unsigned b = 0; b < 8u; b++) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

static uint16_t header_build(uint8_t msg_type, uint8_t power_role, uint8_t data_role,
                             uint8_t rev, uint8_t msg_id, uint8_t num_objs, uint8_t ext)
{
    uint16_t h = (uint16_t)(msg_type & 0x1Fu);
    if (power_role) h |= (uint16_t)(1u << 8);
    if (data_role)  h |= (uint16_t)(1u << 5);
    h |= (uint16_t)((rev & 0x3u) << 6);
    h |= (uint16_t)((msg_id & 0x7u) << 9);
    h |= (uint16_t)((num_objs & 0x7u) << 12);
    if (ext) h |= (uint16_t)(1u << 15);
    return h;
}

static uint32_t fixed_pdo(uint32_t mv, uint32_t ma, uint32_t flags)
{
    return flags | (((mv / 50u) & 0x3FFu) << 10) | (((ma / 10u) & 0x3FFu) << 0);
}

static uint32_t pps_apdo(uint32_t min_mv, uint32_t max_mv, uint32_t max_ma)
{
    return (3u << 30) | (0u << 28) | (((max_mv / 100u) & 0xFFu) << 17) |
           (((min_mv / 100u) & 0xFFu) << 8) | (((max_ma / 50u) & 0x7Fu) << 0);
}

static uint32_t rdo_fixed(uint32_t idx, uint32_t op_ma, uint32_t max_ma)
{
    return ((idx & 0x7u) << 28) | (((op_ma / 10u) & 0x3FFu) << 10) |
           (((max_ma / 10u) & 0x3FFu) << 0);
}

static uint32_t rdo_pps(uint32_t idx, uint32_t mv, uint32_t ma)
{
    return ((idx & 0x7u) << 28) | (((mv / 20u) & 0x7FFu) << 9) |
           (((ma / 50u) & 0x7Fu) << 0);
}

static uint32_t build_frame(uint8_t *buf, uint32_t cap, uint16_t header,
                            const uint32_t *objs, uint8_t n_objs)
{
    uint32_t pos = 0;
    if (cap < (uint32_t)(2u + 4u * n_objs + 4u)) return 0;
    buf[pos++] = (uint8_t)(header & 0xFFu);
    buf[pos++] = (uint8_t)((header >> 8) & 0xFFu);
    for (uint8_t i = 0; i < n_objs; i++) {
        uint32_t o = objs[i];
        buf[pos++] = (uint8_t)(o & 0xFFu);
        buf[pos++] = (uint8_t)((o >> 8) & 0xFFu);
        buf[pos++] = (uint8_t)((o >> 16) & 0xFFu);
        buf[pos++] = (uint8_t)((o >> 24) & 0xFFu);
    }
    uint32_t crc = crc32_pd(buf, pos);
    buf[pos++] = (uint8_t)(crc & 0xFFu);
    buf[pos++] = (uint8_t)((crc >> 8) & 0xFFu);
    buf[pos++] = (uint8_t)((crc >> 16) & 0xFFu);
    buf[pos++] = (uint8_t)((crc >> 24) & 0xFFu);
    return pos;
}

struct pd_header_bits {
    uint16_t msg_type : 5;
    uint16_t data_role : 1;
    uint16_t rev : 2;
    uint16_t power_role : 1;
    uint16_t msg_id : 3;
    uint16_t num_objects : 3;
    uint16_t extended : 1;
};

static int bitfield_matches(uint16_t raw)
{
    union { uint16_t raw; struct pd_header_bits bits; } u;
    u.raw = raw;
    return u.bits.msg_type == PD_DATA_REQUEST && u.bits.data_role == 0 &&
           u.bits.rev == PD_REV_30 && u.bits.power_role == 0 &&
           u.bits.msg_id == 3 && u.bits.num_objects == 1 && u.bits.extended == 0;
}

/* 模拟发送端在 GoodCRC 丢失时重发同一条消息：同一 msg_id，最多 2 次重试。 */
static unsigned retry_sim(unsigned drop_count, unsigned *next_msg_id, int *acked)
{
    for (unsigned attempt = 1; attempt <= 3; attempt++) {
        if (attempt > drop_count) {
            *next_msg_id = (3u + 1u) & 0x7u;
            *acked = 1;
            return attempt;
        }
    }
    *next_msg_id = 3u;
    *acked = 0;
    return 3u;
}

int main(void)
{
    const uint8_t vec[] = "123456789";
    printf("crc32_123456789=0x%08X\n", crc32_pd(vec, 9));

    uint16_t hdr = header_build(PD_DATA_REQUEST, 0, 0, PD_REV_30, 3, 1, 0);
    uint32_t f = fixed_pdo(20000u, 3250u, 0u);
    uint32_t p = pps_apdo(3300u, 21000u, 3000u);
    uint32_t rf = rdo_fixed(4u, 3250u, 3250u);
    uint32_t rp = rdo_pps(5u, 9000u, 3000u);
    printf("header=0x%04X\n", hdr);
    printf("fixed_pdo=0x%08X\n", f);
    printf("pps_apdo=0x%08X\n", p);
    printf("rdo_fixed=0x%08X\n", rf);
    printf("rdo_pps=0x%08X\n", rp);

    uint8_t frame[32];
    uint32_t len = build_frame(frame, sizeof(frame), hdr, &rf, 1u);
    printf("frame_len=%u\n", len);
    printf("frame=");
    for (uint32_t i = 0; i < len; i++) printf("%02X", frame[i]);
    printf("\n");
    printf("frame_crc=0x%08X\n", crc32_pd(frame, len - 4u));

    uint8_t bad[32];
    memcpy(bad, frame, len);
    bad[2] ^= 0x01u;
    uint32_t stored = (uint32_t)bad[len - 4u] | ((uint32_t)bad[len - 3u] << 8) |
                      ((uint32_t)bad[len - 2u] << 16) | ((uint32_t)bad[len - 1u] << 24);
    uint32_t calc = crc32_pd(bad, len - 4u);
    printf("bad_crc_result=%s\n", calc == stored ? "OK" : "DROP");

    unsigned next_id = 0;
    int acked = 0;
    unsigned attempts = retry_sim(2u, &next_id, &acked);
    printf("retry_attempts=%u\n", attempts);
    printf("retry_result=%s\n", acked ? "OK" : "DROP");
    printf("retry_next_msg_id=%u\n", next_id);
    printf("bitfield_match=%d\n", bitfield_matches(hdr));
    return 0;
}
