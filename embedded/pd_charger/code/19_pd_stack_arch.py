#!/usr/bin/env python3
"""Ch 19：PD 协议栈分层（PHY/Protocol/Policy/DPM）、固定容量事件队列、
消息 ID、静态内存预算与单线程事件循环（复用 pd_core + charger_power）。"""
from __future__ import annotations
import heapq
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pd_core import (CTRL_ACCEPT, CTRL_PS_RDY, CTRL_REJECT, DATA_REQUEST,
                     DATA_SOURCE_CAP, FixedPDO, PDMessage, crc32_pd,
                     decode_rdo_fixed, decode_rdo_pps, encode_rdo_fixed,
                     encode_rdo_pps, make_control, make_data, standard_source_pdos)
from charger_power import PowerStage

@dataclass
class Event:
    t_ms: int
    layer: str
    kind: str
    payload: object = None

class EventQueue:
    """按 (t_ms, seq) 排序的固定容量队列；满时计数丢弃，不阻塞、不 malloc。"""
    def __init__(self, cap: int = 16):
        self.heap, self.cap, self.seq, self.dropped, self.high_water = [], cap, 0, 0, 0
    def push(self, ev: Event) -> bool:
        if len(self.heap) >= self.cap:
            self.dropped += 1; return False
        heapq.heappush(self.heap, (ev.t_ms, self.seq, ev)); self.seq += 1
        self.high_water = max(self.high_water, len(self.heap)); return True
    def pop(self) -> Event | None:
        return heapq.heappop(self.heap)[2] if self.heap else None

class PHY:
    """CC 附着 + frame/CRC + GoodCRC 故障注入（不做 bit-exact BMC）。"""
    def __init__(self, drop_at=()):
        self.drop_at, self.attempt, self.goodcrc, self.frames = set(drop_at), 0, 0, 0
    def send(self, raw: bytes) -> bool:
        self.attempt += 1; self.frames += 1
        if crc32_pd(raw[:-4]) != int.from_bytes(raw[-4:], "little"): return False
        if self.attempt in self.drop_at: return False
        self.goodcrc += 1; return True
class ProtocolLayer:
    def __init__(self, phy: PHY, events: EventQueue):
        self.phy, self.events, self.tx_msg_id, self.retries = phy, events, 0, 0
    def send(self, msg_type: int, objects: list[int], *, power_role: str,
             data_role: str, t_ms: int) -> int | None:
        for attempt in range(1, 4):
            msg = (make_data(msg_type, objects, power_role=power_role, data_role=data_role,
                             msg_id=self.tx_msg_id) if objects else
                   make_control(msg_type, power_role=power_role, data_role=data_role,
                                msg_id=self.tx_msg_id))
            raw = msg.encode(); ok = self.phy.send(raw)
            self.events.push(Event(t_ms, "Protocol", "TX",
                f"type={msg_type} id={self.tx_msg_id} attempt={attempt} "
                f"crc=0x{crc32_pd(raw[:-4]):08X} goodcrc={ok}"))
            if ok:
                used = self.tx_msg_id; self.tx_msg_id = (self.tx_msg_id + 1) & 0x7
                return used
            self.retries += 1
        self.events.push(Event(t_ms, "Protocol", "HARD_RESET", "GoodCRC exhausted -> id=0"))
        self.tx_msg_id = 0
        return None
    def rx(self, raw: bytes, t_ms: int) -> PDMessage:
        msg = PDMessage.decode(raw)
        self.phy.goodcrc += 1
        self.events.push(Event(t_ms, "Protocol", "RX",
                               f"{msg.describe()} crc_ok=True goodcrc_sent"))
        return msg

class DPM:
    """Device Policy Manager：PDO 范围、功耗与热约束。"""
    def __init__(self, pdos, max_w: float = 65.0):
        self.pdos, self.max_w, self.stage = pdos, max_w, PowerStage()
    def evaluate(self, rdo: int) -> tuple[bool, dict, str]:
        idx = (rdo >> 28) & 0x7
        if not 1 <= idx <= len(self.pdos):
            return False, {}, f"pdo_index={idx} out of range"
        pdo = self.pdos[idx - 1]
        if isinstance(pdo, FixedPDO):
            v, i = pdo.voltage_mv, decode_rdo_fixed(rdo)["op_current_ma"]
            if i == 0 or i > pdo.max_current_ma:
                return False, {}, f"fixed {i}mA > {pdo.max_current_ma}mA"
        else:
            d = decode_rdo_pps(rdo); v, i = d["voltage_mv"], d["op_current_ma"]
            if not (pdo.min_voltage_mv <= v <= pdo.max_voltage_mv) or i > pdo.max_current_ma:
                return False, {}, f"PPS {v}mV/{i}mA out of APDO range"
        op = self.stage.operate(v, i)
        info = {"v_mv": v, "i_ma": i, "p_w": round(v * i / 1e6, 2),
                "tj_c": op["tj_c"], "derate": op["derate"]}
        if info["p_w"] > self.max_w:
            return False, info, f"power {info['p_w']}W > {self.max_w}W"
        if op["derate"] <= 0.0:
            return False, info, f"thermal derate exhausted Tj={op['tj_c']}C"
        return True, info, "accepted"

class PolicyEngine:
    def __init__(self, proto: ProtocolLayer, events: EventQueue, pdos, dpm: DPM):
        self.proto, self.events, self.pdos, self.dpm = proto, events, pdos, dpm
        self.state, self.contract = "SRC_UNATTACHED", "none"
    def on_attach(self, t_ms: int) -> None:
        self.state = "SRC_SEND_CAPS"
        objs = [p.encode() for p in self.pdos]
        mid = self.proto.send(DATA_SOURCE_CAP, objs, power_role="source",
                              data_role="dfp", t_ms=t_ms)
        self.state = "SRC_CAPABILITY" if mid is not None else "SRC_HARD_RESET"
        self.events.push(Event(t_ms, "Policy", "STATE", self.state))
    def _send(self, msg_type: int, t_ms: int) -> None:
        self.proto.send(msg_type, [], power_role="source", data_role="dfp", t_ms=t_ms)
    def on_request(self, frame: bytes, t_ms: int) -> None:
        msg = self.proto.rx(frame, t_ms)
        if msg.header.msg_type != DATA_REQUEST or not msg.data_objects:
            self._send(CTRL_REJECT, t_ms); return
        ok, info, why = self.dpm.evaluate(msg.data_objects[0])
        self.events.push(Event(t_ms, "DPM", "DECISION",
            f"{why} V={info.get('v_mv', 0)}mV I={info.get('i_ma', 0)}mA P={info.get('p_w', 0)}W "
            f"Tj={info.get('tj_c', 0)}C derate={info.get('derate', 0)}"))
        if not ok:
            self.state = "SRC_CAPABILITY"; self._send(CTRL_REJECT, t_ms); return
        self.state = "SRC_NEGOTIATE"; self._send(CTRL_ACCEPT, t_ms)
        self.state = "SRC_TRANSITION"; self._send(CTRL_PS_RDY, t_ms)
        self.state = "SRC_READY"; self.contract = f"{info['v_mv']}mV/{info['i_ma']}mA"
        self.events.push(Event(t_ms, "Policy", "CONTRACT", self.contract))

MEMORY_BUDGET = [
    ("PHY tx/rx buf + BMC", 2 * 64 + 2 * 64 + 32),
    ("Protocol tx/rx msg + retry ctx", 128 + 128 + 32),
    ("Policy PDO table(7) + state", 7 * 4 + 64 + 64),
    ("DPM policy + thermal", 64 + 48),
    ("TCPC driver context", 96),
    ("EventQueue 16 x 16B", 16 * 16),
    ("Calibration / params", 128),
]

def main() -> None:
    pdos = standard_source_pdos("65w")
    queue = EventQueue(16)
    phy = PHY(drop_at={2})                    # 全局第 2 次 TX 丢 GoodCRC，演示重试
    proto = ProtocolLayer(phy, queue)
    dpm = DPM(pdos, max_w=65.0)
    policy = PolicyEngine(proto, queue, pdos, dpm)
    fixed_rdo = encode_rdo_fixed(4, 3250, 3250)       # 20V/3.25A
    pps_rdo = encode_rdo_pps(5, 9000, 3000)           # 9V/3A
    req_fixed = make_data(DATA_REQUEST, [fixed_rdo], power_role="sink",
                          data_role="ufp", msg_id=0).encode()
    req_pps = make_data(DATA_REQUEST, [pps_rdo], power_role="sink",
                        data_role="ufp", msg_id=1).encode()
    queue.push(Event(0, "PHY", "ATTACH", "CC1 Rp=3A, VBUS valid"))
    queue.push(Event(10, "PHY", "RX_REQUEST", req_fixed))
    queue.push(Event(20, "PHY", "RX_REQUEST", req_pps))
    queue.push(Event(30, "SYS", "TICK", "1ms tick / watchdog service"))
    print("== 1. 单线程事件循环（PHY -> Protocol -> Policy -> DPM）==")
    processed = 0
    while processed < 64 and (ev := queue.pop()) is not None:
        processed += 1
        payload = f"frame({len(ev.payload)}B)" if isinstance(ev.payload, bytes) else ev.payload
        print(f"t={ev.t_ms:>3}ms [{ev.layer:<8}] {ev.kind:<10} {payload}")
        if ev.kind == "ATTACH":
            policy.on_attach(ev.t_ms)
        elif ev.kind == "RX_REQUEST":
            policy.on_request(ev.payload, ev.t_ms)
    print(f"processed={processed} high_water={queue.high_water}/{queue.cap} "
          f"dropped={queue.dropped} state={policy.state} contract={policy.contract}")
    print("\n== 2. 消息 ID（3-bit，0..7 回绕；重试保持原 ID）==")
    print("next ids:", " -> ".join(str(i & 0x7) for i in range(10)))
    print(f"tx_msg_id={proto.tx_msg_id} retries={proto.retries} "
          f"tx_frames={phy.frames} goodcrc={phy.goodcrc}")
    print("\n== 3. 静态内存预算（无 malloc 固定池）==")
    total = sum(size for _, size in MEMORY_BUDGET)
    for name, size in MEMORY_BUDGET:
        print(f"  {name:<32} {size:>5} B")
    print(f"  合计 {total} B / 预算 4096 B，剩余 {4096 - total} B；另需主栈/中断栈与 DMA 缓冲")
    print("分层边界：PHY 管 CC/BMC/CRC，Protocol 管 msg_id/重试/GoodCRC，"
          "Policy 管状态机，DPM 管功率/热策略；单线程循环无竞态，但 handler 必须有 WCET 预算。")

if __name__ == "__main__":
    main()
