#!/usr/bin/env python3
"""Ch 23：CC 线 PD 消息流解析器与错误统计（教学模型）。

输入简化 trace：每行 `<ts_ms> <SOP> <header_hex> <payload_hex> <crc_hex>`，
payload 为 header(2B)+data objects，CRC 为 PD CRC-32（zlib.crc32）。
解析：时间戳、SOP、Header、Type、MessageID、CRC ok/bad、GoodCRC 缺失、
tSenderResponse 超时；输出事件表与错误统计。

边界：内置样本用 pd_core 构造真实编码帧，所以 CRC 校验是实算；
不模拟真实 BMC 波形/SOP*/EOP，也不替代协议分析仪抓包（硬件实验为 guided）。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pd_core import (
    CTRL_ACCEPT, CTRL_GOOD_CRC, CTRL_PS_RDY, DATA_REQUEST, DATA_SOURCE_CAP,
    FixedPDO, PD_TIMING_MS, PDHeader, crc32_pd, make_control, make_data,
    message_name,
)

@dataclass
class TraceEvent:
    idx: int
    ts_ms: float
    sop: str
    header_raw: int
    msg_type: int
    name: str
    msg_id: int
    is_goodcrc: bool
    crc_ok: bool
    goodcrc_ok: bool | None = None
    t_response_ms: float | None = None
    flags: list[str] = field(default_factory=list)

def _frame_line(ts_ms: float, msg, *, corrupt_crc: bool = False) -> str:
    payload = msg.payload_bytes()
    crc = crc32_pd(payload) ^ (0x1 if corrupt_crc else 0)
    return (f"{ts_ms:.3f} {msg.sop} 0x{msg.header.encode():04x} "
            f"{payload.hex()} {crc:08x}")

def builtin_samples() -> dict[str, list[str]]:
    """三组内置样本：健康握手 / GoodCRC 丢失重试 / CRC 坏 + 响应超时。"""
    src_cap = make_data(DATA_SOURCE_CAP, [FixedPDO(5000, 3000).encode(),
                                          FixedPDO(20000, 3250).encode()],
                        power_role="source", data_role="dfp", msg_id=0)
    req = make_data(DATA_REQUEST, [0x00000000], power_role="sink",
                    data_role="ufp", msg_id=0)
    gc0 = make_control(CTRL_GOOD_CRC, power_role="sink", data_role="ufp", msg_id=0)
    accept = make_control(CTRL_ACCEPT, power_role="source", data_role="dfp", msg_id=1)
    gc1 = make_control(CTRL_GOOD_CRC, power_role="sink", data_role="ufp", msg_id=1)
    ps_rdy = make_control(CTRL_PS_RDY, power_role="source", data_role="dfp", msg_id=2)
    gc2 = make_control(CTRL_GOOD_CRC, power_role="sink", data_role="ufp", msg_id=2)

    healthy = [
        _frame_line(0.000, src_cap), _frame_line(22.000, gc0),
        _frame_line(1000.000, req), _frame_line(1024.000, gc0),
        _frame_line(1050.000, accept), _frame_line(1074.000, gc1),
        _frame_line(1100.000, ps_rdy), _frame_line(1126.000, gc2),
    ]
    lost_goodcrc = [
        _frame_line(2000.000, src_cap), _frame_line(2020.000, gc0),
        _frame_line(2050.000, req), _frame_line(2072.000, req),  # 第一次无 GoodCRC，立即重试
        _frame_line(2096.000, gc0),
        _frame_line(2120.000, accept), _frame_line(2144.000, gc1),
        _frame_line(2170.000, ps_rdy), _frame_line(2194.000, gc2),
    ]
    bad_crc_timeout = [
        _frame_line(3000.000, src_cap, corrupt_crc=True), _frame_line(3040.000, src_cap),
        _frame_line(3064.000, gc0),
        _frame_line(3090.000, req), _frame_line(3116.000, gc0),
        _frame_line(3140.000, accept), _frame_line(3170.000, gc1),  # 30ms > 27ms
        _frame_line(3200.000, ps_rdy), _frame_line(3224.000, gc2),
    ]
    return {"healthy_20v_fixed": healthy,
            "goodcrc_lost_retry": lost_goodcrc,
            "bad_crc_and_timeout": bad_crc_timeout}

def parse_line(line: str, idx: int) -> TraceEvent:
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(f"line {idx}: expected 5 fields, got {line!r}")
    ts_ms = float(parts[0])
    sop = parts[1]
    header_raw = int(parts[2], 16)
    payload = bytes.fromhex(parts[3])
    crc_wire = int(parts[4], 16)
    header = PDHeader.decode(header_raw)
    crc_ok = crc32_pd(payload) == crc_wire
    is_goodcrc = (not header.extended and header.msg_type == CTRL_GOOD_CRC
                  and header.num_objects == 0)
    ev = TraceEvent(idx=idx, ts_ms=ts_ms, sop=sop, header_raw=header_raw,
                    msg_type=header.msg_type, name=message_name(header),
                    msg_id=header.msg_id, is_goodcrc=is_goodcrc, crc_ok=crc_ok)
    if len(payload) < 2 or int.from_bytes(payload[:2], "little") != header_raw:
        ev.flags.append("header_mismatch")
    if not crc_ok:
        ev.flags.append("CRC_bad")
    return ev

def analyze(lines: list[str], limit_ms: float | None = None) -> tuple[list[TraceEvent], dict]:
    limit = float(PD_TIMING_MS["tSenderResponse"] if limit_ms is None else limit_ms)
    events = [parse_line(line, i) for i, line in enumerate(lines, 1)
              if line.strip() and not line.lstrip().startswith("#")]
    for i, ev in enumerate(events):
        if ev.is_goodcrc:
            continue
        nxt = events[i + 1] if i + 1 < len(events) else None
        if nxt is None:
            ev.goodcrc_ok = False
            ev.flags.extend(["GoodCRC_missing", "tSenderResponse_timeout"])
            continue
        dt = round(nxt.ts_ms - ev.ts_ms, 3)
        ev.t_response_ms = dt
        matched = (nxt.is_goodcrc and nxt.sop == ev.sop and nxt.msg_id == ev.msg_id)
        ev.goodcrc_ok = matched
        if not matched:
            ev.flags.append("GoodCRC_missing")
        if dt > limit:
            ev.flags.append("tSenderResponse_timeout")
    msgs = [e for e in events if not e.is_goodcrc]
    stats = {
        "frames": len(events),
        "messages": len(msgs),
        "goodcrc_frames": len(events) - len(msgs),
        "crc_bad": sum(not e.crc_ok for e in events),
        "goodcrc_missing": sum(e.goodcrc_ok is False for e in msgs),
        "t_sender_response_timeouts": sum("tSenderResponse_timeout" in e.flags for e in msgs),
        "retries": sum(1 for a, b in zip(msgs, msgs[1:])
                       if a.sop == b.sop and a.msg_id == b.msg_id and a.goodcrc_ok is False),
        "limit_ms": limit,
    }
    return events, stats

def print_report(name: str, events: list[TraceEvent], stats: dict) -> None:
    print(f"== 样本 {name} ==")
    print(f"{'#':>2} {'ts_ms':>8} {'dt_ms':>7} {'SOP':<4} {'hdr':>6} "
          f"{'type':<21} {'id':>2} {'crc':<4} {'GoodCRC':<7} {'tResp':>6}  flags")
    prev = None
    for e in events:
        dt_s = f"{e.ts_ms - prev:7.3f}" if prev is not None else f"{'-':>7}"
        gc_s = "n/a" if e.is_goodcrc else ("ok" if e.goodcrc_ok else "MISS")
        tr_s = "-" if e.t_response_ms is None else f"{e.t_response_ms:.1f}"
        flags = ",".join(e.flags) if e.flags else "-"
        print(f"{e.idx:>2} {e.ts_ms:>8.3f} {dt_s} {e.sop:<4} 0x{e.header_raw:04X} "
              f"{e.name:<21} {e.msg_id:>2} {'ok' if e.crc_ok else 'BAD':<4} "
              f"{gc_s:<7} {tr_s:>6}  {flags}")
        prev = e.ts_ms
    print(f"  error stats: frames={stats['frames']} messages={stats['messages']} "
          f"goodcrc_frames={stats['goodcrc_frames']} crc_bad={stats['crc_bad']} "
          f"goodcrc_missing={stats['goodcrc_missing']} "
          f"tSenderResponse_timeout={stats['t_sender_response_timeouts']} "
          f"retries={stats['retries']} limit={stats['limit_ms']:.0f}ms")

def main() -> None:
    totals = {"frames": 0, "crc_bad": 0, "goodcrc_missing": 0, "timeouts": 0, "retries": 0}
    for name, lines in builtin_samples().items():
        events, stats = analyze(lines)
        print_report(name, events, stats)
        print()
        totals["frames"] += stats["frames"]
        totals["crc_bad"] += stats["crc_bad"]
        totals["goodcrc_missing"] += stats["goodcrc_missing"]
        totals["timeouts"] += stats["t_sender_response_timeouts"]
        totals["retries"] += stats["retries"]
    print("== 汇总 ==")
    print(f"内置样本帧数={totals['frames']} crc_bad={totals['crc_bad']} "
          f"goodcrc_missing={totals['goodcrc_missing']} "
          f"tSenderResponse_timeout={totals['timeouts']} retries={totals['retries']}")
    print("说明：CRC 用 pd_core.crc32_pd 对 header+objects 实算；"
          "tSenderResponse 阈值取 PD_TIMING_MS=27ms（教学中间值，认证需按规范核对）。")
    print("限制：不解析真实 BMC 波形/SOP*/EOP；真实 CC 抓包需协议分析仪，属 guided 实验。")

if __name__ == "__main__":
    main()
