#!/usr/bin/env python3
"""Ch 05：BLE 连接事件、监督超时、有效延迟与吞吐。"""
from __future__ import annotations


def effective_interval_ms(interval_ms: float, latency: int) -> float:
    return interval_ms * (1 + latency)


def supervision_timeout_ok(interval_ms: float, latency: int, timeout_ms: float) -> bool:
    """Core 要求 supervision timeout > (1+latency)*interval*2 且 <= 32s。"""
    return timeout_ms > 2 * effective_interval_ms(interval_ms, latency) and timeout_ms <= 32_000


def payload_throughput_kbps(
    att_mtu: int, phy: str, interval_ms: float, packets_per_event: int | None = None
) -> float:
    """粗算应用层吞吐；每个 ATT 通知净荷 = MTU-3，固定开销按 LL/L2CAP 近似。

    packets_per_event=None 表示填满该连接事件可容纳的包数（不含 IFS，偏乐观）。
    """
    if att_mtu < 23:
        raise ValueError("ATT MTU >= 23")
    if phy not in ("1M", "2M"):
        raise ValueError("phy 1M/2M")
    att_payload = att_mtu - 3  # ATT opcode(1)+handle(2)
    l2cap_overhead = 4
    ll_overhead = 4  # preamble+AA? 这里只放 LL 头/CRC 近似，用于对比趋势
    pdu_bytes = 2 + att_payload + l2cap_overhead + ll_overhead
    bit_time_us = 1.0 if phy == "1M" else 0.5
    packet_us = pdu_bytes * 8 * bit_time_us
    max_packets = max(1, int(interval_ms * 1000.0 // packet_us))
    if packets_per_event is not None:
        max_packets = min(max_packets, packets_per_event)
    return max_packets * att_payload * 8 / interval_ms


def main() -> None:
    print("interval_ms latency eff_interval_ms timeout_ok")
    for interval, latency, timeout in [
        (7.5, 0, 2000),
        (7.5, 4, 2000),
        (15.0, 4, 2000),
        (30.0, 4, 2000),
        (30.0, 4, 500),
        (30.0, 4, 250),
    ]:
        eff = effective_interval_ms(interval, latency)
        print(f"{interval:>10.1f} {latency:>7d} {eff:>15.1f} {str(supervision_timeout_ok(interval, latency, timeout)):>10}")
    print("throughput_kbps: MTU x interval x PHY (填满连接事件, 不含 IFS)")
    for mtu in (23, 247):
        for interval in (7.5, 15.0, 30.0):
            vals = [payload_throughput_kbps(mtu, phy, interval) for phy in ("1M", "2M")]
            print(f"  mtu={mtu:>3} interval={interval:>4.1f}ms  1M={vals[0]:7.1f}  2M={vals[1]:7.1f}")


if __name__ == "__main__":
    main()
