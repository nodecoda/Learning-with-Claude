#!/usr/bin/env python3
"""Ch 30：EPR 48V/240W、EPR AVS / SPR AVS、e-marker 与 Enter_EPR / EPR_KeepAlive。

覆盖：EPR/AVS PDO/RDO、e-marker EPR 门槛、Enter_EPR/KeepAlive、安全与降级。
边界：EPR 消息类型码、AVS 步进、定时器与保护阈值为教学假设，需核对 PD 3.1 规范与 datasheet（guided）。
"""
from __future__ import annotations
import os, sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from charger_power import PowerStage, quantize_avs, quantize_pps  # noqa: E402
from pd_core import (EPRAVSAPDO, SPR_AVSAPDO, PD_TIMING_MS, decode_pdo,  # noqa: E402
                     decode_rdo_avs, encode_rdo_avs, standard_source_pdos)

EPR_MAX_W, EPR_MIN_MV, EPR_MAX_MV, EPR_MAX_MA = 240, 15000, 48000, 5000
# 概念控制消息（类型码以 PD 3.1 规范 / Linux include/linux/usb/pd.h 为准，guided）
MSG_ENTER_EPR, MSG_KEEPALIVE, MSG_KEEPALIVE_ACK = "Enter_EPR", "EPR_KeepAlive", "EPR_KeepAlive_Ack"

def quantize_epr_avs_rdo(v_mv: int, i_ma: int) -> tuple[int, int]:
    """EPR AVS RDO 字段：25mV / 50mA 步进（APDO 的 100mV 是通告范围，不是 RDO 步进）。"""
    v = max(EPR_MIN_MV, min(EPR_MAX_MV, v_mv)) // 25 * 25
    i = max(0, min(EPR_MAX_MA, i_ma)) // 50 * 50
    return v, i
@dataclass
class EprCable:
    name: str
    e_marked: bool = False
    rated_current_ma: int = 3000
    epr_capable: bool = False

    def check(self, voltage_mv: int, current_ma: int) -> tuple[bool, list[str]]:
        errs = []
        if voltage_mv > 20000:
            if not self.e_marked:
                errs.append("no e-marker")
            if not self.epr_capable:
                errs.append("not EPR-capable")
            if self.rated_current_ma < 5000:
                errs.append(f"rated {self.rated_current_ma}mA < 5A")
        elif current_ma > 3000 and not (self.e_marked and self.rated_current_ma >= current_ma):
            errs.append(f"current {current_ma}mA > 3A without matching e-marker")
        return not errs, errs

@dataclass
class EprSession:
    """Enter_EPR / EPR_KeepAlive 概念状态机（从 20V SPR 合同进入 EPR）。"""
    source_epr: bool = True
    sink_epr: bool = True
    cable: EprCable = field(default_factory=lambda: EprCable("epr-5a", True, 5000, True))
    state: str = "SPR_20V"
    vbus_mv: int = 20000
    current_ma: int = 5000
    last_keepalive_ms: int = 0
    events: list[str] = field(default_factory=list)

    def _log(self, t_ms: int, text: str) -> None:
        self.events.append(f"t={t_ms:4d}ms {text}")

    def enter_epr(self, target_v_mv: int, target_i_ma: int, at_ms: int = 0) -> bool:
        if self.state == "EPR_ACTIVE":
            self._log(at_ms, "Enter_EPR ignored: already EPR_ACTIVE")
            return True
        if not (self.source_epr and self.sink_epr):
            self._log(at_ms, "Enter_EPR REJECT: source/sink not EPR capable -> stay SPR 20V/5A")
            return False
        ok, errs = self.cable.check(target_v_mv, target_i_ma)
        if not ok:
            self._log(at_ms, f"Enter_EPR REJECT: cable {errs} -> degrade SPR 20V/5A")
            return False
        if self.vbus_mv != 20000:  # 教学规则：以 20V 合同为 EPR 入口（条款以 PD 3.1 为准）
            self._log(at_ms, f"Enter_EPR REJECT: current VBUS {self.vbus_mv}mV != 20V")
            return False
        t_enter = PD_TIMING_MS["tEnterEPR"]
        self._log(at_ms, f"{MSG_ENTER_EPR} -> Accept -> PS_RDY (tEnterEPR={t_enter}ms)")
        self.state, self.vbus_mv, self.current_ma = "EPR_ACTIVE", target_v_mv, target_i_ma
        self.last_keepalive_ms = at_ms + t_enter  # 合同生效时刻开始计 KeepAlive 窗口
        self._log(self.last_keepalive_ms, f"CONTRACT EPR {self.vbus_mv}mV/{self.current_ma}mA "
                  f"{self.vbus_mv * self.current_ma / 1e6:.0f}W")
        return True

    def keepalive(self, at_ms: int, ack: bool = True) -> bool:
        if self.state != "EPR_ACTIVE":
            self._log(at_ms, f"{MSG_KEEPALIVE} ignored: state={self.state}")
            return False
        window = PD_TIMING_MS["tSinkEPRKeepAlive"]
        if at_ms - self.last_keepalive_ms > window:
            return self.timeout(at_ms, f"gap>{window}ms")
        if not ack:
            self._log(at_ms, f"{MSG_KEEPALIVE} sent, no {MSG_KEEPALIVE_ACK}")
            return self.timeout(at_ms + window, "no Ack")
        self._log(at_ms, f"{MSG_KEEPALIVE} -> {MSG_KEEPALIVE_ACK} (window={window}ms)")
        self.last_keepalive_ms = at_ms
        return True

    def timeout(self, at_ms: int, why: str) -> bool:
        self._log(at_ms, f"EPR KeepAlive timeout ({why}) -> exit EPR")
        self.state = "SPR_FALLBACK"
        self.vbus_mv, self.current_ma = 20000, 5000
        self._log(at_ms, "VBUS 48V -> 20V, renegotiate 20V/5A (100W, degraded)")
        return False

def main() -> None:
    print("== 1. 240W Source_Capabilities（标准 240W 档位） ==")
    pdos = standard_source_pdos("240w")
    for idx, pdo in enumerate(pdos, 1):
        dec = decode_pdo(pdo.encode())
        print(f"PDO#{idx} 0x{pdo.encode():08X} {dec.describe()}")
    print(f"总功率上限 {240}W，EPR 电压上限 {EPR_MAX_MV / 1000:.0f}V")
    print("\n== 2. EPR AVS / SPR AVS / PPS 对比 ==")
    epr_avs = EPRAVSAPDO(15000, 48000, EPR_MAX_W)
    spr_avs = SPR_AVSAPDO(3000, 5000)
    print(f"EPR AVS: {decode_pdo(epr_avs.encode()).describe()} raw=0x{epr_avs.encode():08X}")
    sp = decode_pdo(spr_avs.encode())
    print(f"SPR AVS: 9-15V {sp.max_current_9_15_ma}mA / 15-20V {sp.max_current_15_20_ma}mA raw=0x{spr_avs.encode():08X}")
    print("PPS/AVS 步进对照：PPS APDO 20mV/50mA；EPR AVS APDO 100mV 范围 + RDO 25mV/50mA；")
    print("charger_power.quantize_avs() 采用 100mV 教学简化，RDO 编码用 25mV 对齐 pd_core。")
    for req_v, req_i in [(9003, 3010), (28003, 5010), (48013, 5010), (52000, 6000)]:
        pps_v, pps_i = quantize_pps(min(req_v, 21000), min(req_i, 3000))
        avs100_v, avs100_i = quantize_avs(req_v, req_i)
        rdo_v, rdo_i = quantize_epr_avs_rdo(req_v, req_i)
        rdo = encode_rdo_avs(1, rdo_v, rdo_i)
        dec = decode_rdo_avs(rdo)
        print(f"req {req_v}mV/{req_i}mA: PPS(clamp 21V)={pps_v}/{pps_i} AVS(100mV)={avs100_v}/{avs100_i} "
              f"AVS RDO={dec['voltage_mv']}/{dec['op_current_ma']} "
              f"P={dec['voltage_mv'] * dec['op_current_ma'] / 1e6:.2f}W")
    print("\n== 3. e-marker EPR 门槛（48V/5A 需 5A EPR e-marker 线缆） ==")
    cables = [EprCable("passive-3a", False, 3000, False),
              EprCable("e-marker-5a-spr", True, 5000, False),
              EprCable("e-marker-5a-epr", True, 5000, True),
              EprCable("active-5a-epr", True, 5000, True)]
    for c in cables:
        ok, errs = c.check(48000, 5000)
        ok3, errs3 = c.check(20000, 3000)
        print(f"{c.name:<18} 48V/5A={'ALLOW' if ok else 'REJECT ' + str(errs):<46} 20V/3A={'ALLOW' if ok3 else 'REJECT'}")
    print("\n== 4. Enter_EPR + KeepAlive 正常流程 ==")
    sess = EprSession()
    sess.enter_epr(48000, 5000, 0)
    for t in (875, 1250, 1625):
        sess.keepalive(t, ack=True)
    for e in sess.events:
        print(" ", e)
    ps = PowerStage(vin_mv=54000, rth_c_per_w=4.0, ambient_c=25.0)
    op = ps.operate(sess.vbus_mv, sess.current_ma)
    print(f"  48V/5A 功率级：out={op['p_out_w']}W in={op['p_in_w']}W eff={op['eff']} Tj={op['tj_c']}C derate={op['derate']}")
    print("\n== 5. KeepAlive 丢失 -> 超时降级 ==")
    sess2 = EprSession()
    sess2.enter_epr(48000, 5000, 0)
    sess2.keepalive(875, ack=True)
    sess2.keepalive(1250, ack=False)
    print(f"final state={sess2.state} vbus={sess2.vbus_mv}mV i={sess2.current_ma}mA "
          f"P={sess2.vbus_mv * sess2.current_ma / 1e6:.0f}W")
    for e in sess2.events:
        print(" ", e)
    print("\n== 6. 拒绝进入 EPR 的场景（安全降级） ==")
    cases = [
        ("no e-marker", EprSession(cable=EprCable("passive-3a", False, 3000, False))),
        ("3A non-EPR cable", EprSession(cable=EprCable("3a", True, 3000, False))),
        ("sink not EPR", EprSession(sink_epr=False)),
        ("not at 20V", EprSession(vbus_mv=15000)),
    ]
    for label, s in cases:
        ok = s.enter_epr(48000, 5000, 0)
        print(f"{label:<18} enter_ok={ok} state={s.state} -> {s.events[-1].split(' ', 1)[1].strip()}")
    print("\n== 7. 故障与安全动作（教学阈值，需按规范/器件核实） ==")
    faults = [
        ("OVP > 51.8V (+8%)", "SAFE_STATE", 0, "关断栅极并锁存，VBUS 放电"),
        ("OCP > 5.5A (+10%)", "SPR_FALLBACK", 5000, "限流并重新协商 20V/5A"),
        ("OTP > 100C", "SPR_FALLBACK", 3000, "退出 EPR，降额到 20V/3A；仍热则 5V/3A"),
        ("KeepAlive 超时", "SPR_FALLBACK", 5000, "退出 EPR，20V/5A 100W"),
        ("Cable unplug", "SAFE_STATE", 0, "VBUS 关断 + 放电 + Hard Reset"),
    ]
    for fault, state, ma, action in faults:
        print(f"{fault:<20} -> {state:<12} I<={ma}mA : {action}")

    print("\n== 8. 结论 ==")
    print("EPR 240W = 48V/5A + EPR e-marker 线 + Enter_EPR/KeepAlive；任一条件失败都降级到 SPR 20V/5A。")
    print("AVS 负责细分调压，PPS 仍是 SPR 主流；真实 EPR 需协议分析仪、电子负载与温升验证（guided）。")
if __name__ == "__main__":
    main()
