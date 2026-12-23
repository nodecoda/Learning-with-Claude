#!/usr/bin/env python3
"""Ch 03/04/05：BLE 信道频率、链路预算与空中时间。"""
from __future__ import annotations

import math

SPEED_OF_LIGHT_MPS = 299_792_458.0


def adv_channel_freq_mhz(index: int) -> int:
    """BLE 广播信道 37/38/39 -> 2402/2426/2480 MHz。"""
    return {37: 2402, 38: 2426, 39: 2480}[index]


def data_channel_freq_mhz(index: int) -> int:
    """BLE 数据信道 0..36 -> 2404..2478 MHz，跳过 2426 MHz。"""
    if not 0 <= index <= 36:
        raise ValueError("data channel must be 0..36")
    freq = 2404 + 2 * index
    if freq >= 2426:
        freq += 2
    return freq


def fspl_db(distance_m: float, freq_mhz: float) -> float:
    """自由空间路径损耗：20log10(d_km)+20log10(f_MHz)+32.44。"""
    if distance_m <= 0:
        raise ValueError("distance must be positive")
    return 20.0 * math.log10(distance_m / 1000.0) + 20.0 * math.log10(freq_mhz) + 32.44


def link_margin_db(
    tx_dbm: float,
    tx_gain_dbi: float,
    rx_gain_dbi: float,
    distance_m: float,
    freq_mhz: float,
    extra_loss_db: float,
    rx_sensitivity_dbm: float,
) -> float:
    return (
        tx_dbm
        + tx_gain_dbi
        + rx_gain_dbi
        - fspl_db(distance_m, freq_mhz)
        - extra_loss_db
        - rx_sensitivity_dbm
    )


def airtime_us(pdu_bytes: int, phy: str = "1M") -> float:
    """近似空中时间：前导+AA+PDU+CRC；未含 IFS。

    广播 PDU 最长 37 字节 payload（总 PDU 39B），连接 PDU 最长 251B payload
    （总 PDU 253B）。1M/2M 每符号 1/0.5 us；Coded S=8 按 8 倍符号时间估算。
    """
    total_bytes = 1 + 4 + pdu_bytes + 3  # preamble + access address + PDU + CRC
    bits = total_bytes * 8
    if phy == "1M":
        return bits * 1.0
    if phy == "2M":
        return bits * 0.5
    if phy == "CODED_S8":
        return bits * 8.0
    raise ValueError("phy must be 1M, 2M, or CODED_S8")


def main() -> None:
    print("adv_channels=" + ", ".join(f"{i}:{adv_channel_freq_mhz(i)}MHz" for i in (37, 38, 39)))
    print(
        "data_channels_edge="
        f"ch0:{data_channel_freq_mhz(0)}MHz "
        f"ch10:{data_channel_freq_mhz(10)}MHz "
        f"ch11:{data_channel_freq_mhz(11)}MHz "
        f"ch36:{data_channel_freq_mhz(36)}MHz"
    )
    print(f"fspl_1m_2440MHz={fspl_db(1.0, 2440):.1f} dB")
    print(f"fspl_10m_2440MHz={fspl_db(10.0, 2440):.1f} dB")
    for d in (1.0, 10.0, 30.0):
        margin = link_margin_db(
            tx_dbm=0.0,
            tx_gain_dbi=0.0,
            rx_gain_dbi=0.0,
            distance_m=d,
            freq_mhz=2440.0,
            extra_loss_db=6.0,
            rx_sensitivity_dbm=-95.0,
        )
        print(f"link_margin d={d:>4.0f}m extra_loss=6dB sens=-95dBm -> {margin:+.1f} dB")
    print("airtime_us: adv_39B_PDU / conn_253B_PDU")
    for phy in ("1M", "2M", "CODED_S8"):
        print(f"  {phy:<8} adv={airtime_us(39, phy):.1f} us  conn={airtime_us(253, phy):.1f} us")


if __name__ == "__main__":
    main()
