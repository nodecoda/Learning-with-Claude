#include "pd_protocol.h"

uint32_t pd_crc32(const uint8_t *data, uint32_t len) {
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

uint32_t pd_crc32_host(const uint8_t *data, uint32_t len) { return pd_crc32(data, len); }

uint16_t pd_header_build(uint8_t msg_type, uint8_t power_role, uint8_t data_role,
                         uint8_t rev, uint8_t msg_id, uint8_t num_objs, uint8_t ext) {
    uint16_t h = (uint16_t)(msg_type & 0x1Fu);
    if (power_role) h |= (uint16_t)(1u << 8);
    if (data_role) h |= (uint16_t)(1u << 5);
    h |= (uint16_t)((rev & 0x3u) << 6);
    h |= (uint16_t)((msg_id & 0x7u) << 9);
    h |= (uint16_t)((num_objs & 0x7u) << 12);
    if (ext) h |= (uint16_t)(1u << 15);
    return h;
}

uint32_t pd_fixed_pdo(uint32_t mv, uint32_t ma, uint32_t flags) {
    return (0u << 30) | flags | (((mv / 50u) & 0x3FFu) << 10) | (((ma / 10u) & 0x3FFu) << 0);
}

uint32_t pd_pps_apdo(uint32_t min_mv, uint32_t max_mv, uint32_t max_ma) {
    return (PDO_TYPE_APDO << 30) | (APDO_TYPE_PPS << 28) |
           (((max_mv / 100u) & 0xFFu) << 17) |
           (((min_mv / 100u) & 0xFFu) << 8) |
           (((max_ma / 50u) & 0x7Fu) << 0);
}

uint32_t pd_rdo_fixed(uint32_t pdo_idx, uint32_t op_ma, uint32_t max_ma) {
    return ((pdo_idx & 0x7u) << 28) | (((op_ma / 10u) & 0x3FFu) << 10) |
           (((max_ma / 10u) & 0x3FFu) << 0);
}

uint32_t pd_rdo_pps(uint32_t pdo_idx, uint32_t mv, uint32_t ma) {
    return ((pdo_idx & 0x7u) << 28) | (((mv / 20u) & 0x7FFu) << 9) |
           (((ma / 50u) & 0x7Fu) << 0);
}

uint32_t pd_build_frame(uint8_t *buf, uint32_t cap, uint16_t header,
                        const uint32_t *objs, uint8_t n_objs) {
    uint32_t pos = 0;
    if (cap < (uint32_t)(2u + 4u * n_objs + 4u)) return 0;
    buf[pos++] = (uint8_t)(header & 0xFFu);
    buf[pos++] = (uint8_t)((header >> 8) & 0xFFu);
    for (uint8_t i = 0; i < n_objs; i++) {
        uint32_t o = objs ? objs[i] : 0u;
        buf[pos++] = (uint8_t)(o & 0xFFu);
        buf[pos++] = (uint8_t)((o >> 8) & 0xFFu);
        buf[pos++] = (uint8_t)((o >> 16) & 0xFFu);
        buf[pos++] = (uint8_t)((o >> 24) & 0xFFu);
    }
    uint32_t crc = pd_crc32(buf, pos);
    buf[pos++] = (uint8_t)(crc & 0xFFu);
    buf[pos++] = (uint8_t)((crc >> 8) & 0xFFu);
    buf[pos++] = (uint8_t)((crc >> 16) & 0xFFu);
    buf[pos++] = (uint8_t)((crc >> 24) & 0xFFu);
    return pos;
}

uint32_t pd_fixed_voltage_mv(uint32_t pdo) { return ((pdo >> 10) & 0x3FFu) * 50u; }
uint32_t pd_fixed_current_ma(uint32_t pdo) { return ((pdo >> 0) & 0x3FFu) * 10u; }
uint32_t pd_pps_min_mv(uint32_t pdo) { return ((pdo >> 8) & 0xFFu) * 100u; }
uint32_t pd_pps_max_mv(uint32_t pdo) { return ((pdo >> 17) & 0xFFu) * 100u; }
uint32_t pd_pps_max_ma(uint32_t pdo) { return ((pdo >> 0) & 0x7Fu) * 50u; }
uint32_t pd_rdo_pdo_index(uint32_t rdo) { return (rdo >> 28) & 0x7u; }
uint32_t pd_rdo_fixed_current_ma(uint32_t rdo) { return ((rdo >> 10) & 0x3FFu) * 10u; }
uint32_t pd_rdo_pps_voltage_mv(uint32_t rdo) { return ((rdo >> 9) & 0x7FFu) * 20u; }
uint32_t pd_rdo_pps_current_ma(uint32_t rdo) { return ((rdo >> 0) & 0x7Fu) * 50u; }
