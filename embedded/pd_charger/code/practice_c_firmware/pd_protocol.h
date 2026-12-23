#ifndef PD_PROTOCOL_H
#define PD_PROTOCOL_H
#include <stdint.h>

#define PD_CTRL_GOOD_CRC  1u
#define PD_CTRL_ACCEPT    3u
#define PD_CTRL_REJECT    4u
#define PD_CTRL_PS_RDY    6u
#define PD_CTRL_SOFT_RESET 13u
#define PD_DATA_SOURCE_CAP 1u
#define PD_DATA_REQUEST    2u
#define PD_REV_30          2u

#define PDO_TYPE_FIXED 0u
#define PDO_TYPE_APDO  3u
#define APDO_TYPE_PPS  0u

uint32_t pd_crc32(const uint8_t *data, uint32_t len);
uint16_t pd_header_build(uint8_t msg_type, uint8_t power_role, uint8_t data_role,
                         uint8_t rev, uint8_t msg_id, uint8_t num_objs, uint8_t ext);
uint32_t pd_fixed_pdo(uint32_t mv, uint32_t ma, uint32_t flags);
uint32_t pd_pps_apdo(uint32_t min_mv, uint32_t max_mv, uint32_t max_ma);
uint32_t pd_rdo_fixed(uint32_t pdo_idx, uint32_t op_ma, uint32_t max_ma);
uint32_t pd_rdo_pps(uint32_t pdo_idx, uint32_t mv, uint32_t ma);

uint32_t pd_build_frame(uint8_t *buf, uint32_t cap, uint16_t header,
                        const uint32_t *objs, uint8_t n_objs);
uint32_t pd_crc32_host(const uint8_t *data, uint32_t len);
uint32_t pd_fixed_voltage_mv(uint32_t pdo);
uint32_t pd_fixed_current_ma(uint32_t pdo);
uint32_t pd_pps_min_mv(uint32_t pdo);
uint32_t pd_pps_max_mv(uint32_t pdo);
uint32_t pd_pps_max_ma(uint32_t pdo);
uint32_t pd_rdo_pdo_index(uint32_t rdo);
uint32_t pd_rdo_fixed_current_ma(uint32_t rdo);
uint32_t pd_rdo_pps_voltage_mv(uint32_t rdo);
uint32_t pd_rdo_pps_current_ma(uint32_t rdo);
#endif
