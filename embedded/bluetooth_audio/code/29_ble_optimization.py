#!/usr/bin/env python3
"""Ch 29：MTU/连接间隔/PHY 对吞吐与每 MB 能耗的影响（模型估算）。"""
from __future__ import annotations


def airtime_us(payload_bytes: int, phy: str) -> float:
    total = 1 + 4 + 2 + payload_bytes + 3  # preamble+AA+LL header+payload+CRC
    return total * 8 * (1.0 if phy == "1M" else 0.5)


def scenario(mtu: int, interval_ms: float, phy: str) -> dict[str, float]:
    att = mtu - 3
    l2cap = 4
    pdu_payload = att + l2cap
    packet_us = airtime_us(pdu_payload, phy) + 150.0  # 加 IFS 近似
    packets = max(1, int(interval_ms * 1000 / packet_us))
    throughput_kbps = packets * att * 8 / interval_ms
    # TX 8mA @3.3V, 每包耗时含 IFS；简化能耗
    energy_uj_per_packet = 8e-3 * 3.3 * (packet_us * 1e-6) * 1e6
    energy_per_mb = energy_uj_per_packet * (1_000_000 / max(1, att)) / 1e6  # J
    return {"packets": packets, "kbps": throughput_kbps, "J_per_MB": energy_per_mb}


def main() -> None:
    print("MTU interval PHY  pkt/event  kbps   J/MB(simple)")
    for mtu in (23, 247):
        for interval in (7.5, 15.0, 30.0):
            for phy in ("1M", "2M"):
                r = scenario(mtu, interval, phy)
                print(f"{mtu:>3} {interval:>6.1f}ms {phy:<2}  {r['packets']:>9.0f} {r['kbps']:7.1f} {r['J_per_MB']:9.2f}")
    print("结论：大 MTU + 2M PHY 降低包头/空口占比；连接间隔决定延迟与功耗权衡；吞吐受限于每事件包数、IFS 与协议栈调度")


if __name__ == "__main__":
    main()
