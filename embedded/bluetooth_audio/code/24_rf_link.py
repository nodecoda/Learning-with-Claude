#!/usr/bin/env python3
"""Ch 24：2.4GHz 链路预算、距离、VSWR/回波损耗与 Wi-Fi 共存。"""
from __future__ import annotations

import math


def fspl_db(d_m: float, f_mhz: float) -> float:
    return 20 * math.log10(d_m / 1000.0) + 20 * math.log10(f_mhz) + 32.44


def range_for_rx_power(tx_dbm: float, rx_dbm: float, f_mhz: float, gains_db: float, losses_db: float) -> float:
    # rx = tx + gains - losses - fspl -> fspl = tx + gains - losses - rx
    allowed_fspl = tx_dbm + gains_db - losses_db - rx_dbm
    # fspl = 20log10(d_km)+20log10(f)+32.44
    d_km = 10 ** ((allowed_fspl - 20 * math.log10(f_mhz) - 32.44) / 20.0)
    return d_km * 1000.0


def vswr_from_gamma(gamma: float) -> float:
    return (1 + abs(gamma)) / (1 - abs(gamma))


def return_loss_db(gamma: float) -> float:
    return -20 * math.log10(max(abs(gamma), 1e-12))


def main() -> None:
    f = 2440.0
    print("link budget 0dBm TX, 0dBi antennas, 6dB extra loss, -95dBm sensitivity:")
    for d in (1, 10, 30, 100):
        rx = 0 + 0 + 0 - 6 - fspl_db(d, f)
        print(f"  d={d:>3}m fspl={fspl_db(d,f):5.1f}dB rx={rx:6.1f}dBm margin={rx+95:+.1f}dB")
    print(f"range at -95dBm limit ~ {range_for_rx_power(0, -95, f, 0, 6):.0f} m (free-space, 无遮挡)")
    for gamma in (0.1, 0.2, 0.33, 0.5):
        print(f"reflection |Γ|={gamma:.2f} -> return_loss={return_loss_db(gamma):4.1f}dB VSWR={vswr_from_gamma(gamma):.2f}:1")
    print("Wi-Fi 20MHz channels: ch1 2401-2423, ch6 2426-2448, ch11 2451-2473 MHz")
    adv = {37: 2402, 38: 2426, 39: 2480}
    for ch, freq in adv.items():
        overlaps = [w for w, (lo, hi) in {"1": (2401, 2423), "6": (2426, 2448), "11": (2451, 2473)}.items() if lo <= freq <= hi]
        print(f"BLE adv ch{ch}={freq}MHz overlaps Wi-Fi channels={overlaps}")
    print("coexistence: 2.4GHz 与 Wi-Fi/微波炉共享频段；BLE 跳频 + 信道映射 + Wi-Fi/BT 仲裁/PTA；PCB 天线净空与地平面同样关键")


if __name__ == "__main__":
    main()
