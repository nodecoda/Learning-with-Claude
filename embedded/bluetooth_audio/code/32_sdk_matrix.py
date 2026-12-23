#!/usr/bin/env python3
"""Ch 32：BLE/音频 SDK 选型评分模板（分数是教学示例，不是厂商排名）。"""
from __future__ import annotations

WEIGHTS = {
    "ble_stack": 0.2,
    "audio": 0.2,
    "toolchain": 0.1,
    "ecosystem": 0.15,
    "bom_cost": 0.15,
    "docs": 0.1,
    "china_supply": 0.1,
}
PLATFORMS = {
    "Nordic nRF52/53": {"ble_stack": 5, "audio": 2, "toolchain": 4, "ecosystem": 5, "bom_cost": 3, "docs": 5, "china_supply": 4},
    "TI CC26xx": {"ble_stack": 4, "audio": 2, "toolchain": 4, "ecosystem": 4, "bom_cost": 3, "docs": 4, "china_supply": 4},
    "FRECHIP": {"ble_stack": 3, "audio": 3, "toolchain": 3, "ecosystem": 2, "bom_cost": 5, "docs": 3, "china_supply": 5},
    "STM32WB": {"ble_stack": 3, "audio": 2, "toolchain": 4, "ecosystem": 4, "bom_cost": 4, "docs": 4, "china_supply": 4},
    "BES": {"ble_stack": 3, "audio": 5, "toolchain": 2, "ecosystem": 2, "bom_cost": 4, "docs": 2, "china_supply": 5},
    "Airoha": {"ble_stack": 3, "audio": 5, "toolchain": 2, "ecosystem": 2, "bom_cost": 4, "docs": 2, "china_supply": 5},
    "CSR BlueLab": {"ble_stack": 4, "audio": 4, "toolchain": 2, "ecosystem": 3, "bom_cost": 3, "docs": 3, "china_supply": 2},
}


def score(row: dict[str, int]) -> float:
    return sum(row[k] * WEIGHTS[k] for k in WEIGHTS)


def main() -> None:
    print("teaching template: scores 1-5 are illustrative; validate with SDK/FAE/quote")
    print("platform           score  ble audio tool eco cost docs cn")
    for name, row in sorted(PLATFORMS.items(), key=lambda kv: -score(kv[1])):
        print(f"{name:<18} {score(row):5.2f}  {row['ble_stack']:>3} {row['audio']:>5} {row['toolchain']:>4} {row['ecosystem']:>3} {row['bom_cost']:>4} {row['docs']:>4} {row['china_supply']:>2}")
    print("选型先定产品：纯 BLE 传感器/穿戴 -> Nordic/TI/FRECHIP；TWS/耳机/音箱 -> BES/Airoha/CSR；STM32 生态教学/工业网关 -> STM32WB+Cube")


if __name__ == "__main__":
    main()
