#!/usr/bin/env python3
"""Ch 29：多口充电器 + DRP（Source/Sink 角色切换）教学模型。

覆盖：共享功率级、端口优先级、热折返/OTP、功率重新协商、DRP 翻转/角色仲裁/PR_Swap。
功率分配与热曲线为教学假设；真实实现需对齐 PD 规范时序、线缆与功率级实测（guided）。
"""
from __future__ import annotations
import os, sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from charger_power import PortRequest, allocate_power  # noqa: E402

FIXED_PDOS = [(5000, 3000, "5V/3A"), (9000, 3000, "9V/3A"),
              (15000, 3000, "15V/3A"), (20000, 3250, "20V/3.25A")]

def select_contract(power_w: float) -> tuple[int, int, str]:
    """把功率预算映射为固定 PDO 合同（电流按 10mA 向下取整）。"""
    if power_w < 5.0:
        return 0, 0, "OFF"
    for v_mv, max_i, _ in FIXED_PDOS:
        i_ma = int((power_w * 1_000_000 / v_mv) // 10 * 10)
        if 500 <= i_ma <= max_i:
            return v_mv, i_ma, f"{v_mv / 1000:.0f}V/{i_ma / 1000:.2f}A"
    return 0, 0, "OFF"
@dataclass
class Port:
    name: str; priority: int; max_single_w: float; max_shared_w: float
    min_w: float = 5.0; attached: bool = False; device: str = ""
    requested_w: float = 0.0; contract: tuple[int, int, str] = (0, 0, "OFF")

    @property
    def contract_w(self) -> float:
        return round(self.contract[0] * self.contract[1] / 1e6, 2)

@dataclass
class SharedPowerStage:
    ports: list[Port]
    total_w: float = 65.0
    otp_latched: bool = False
    events: list[str] = field(default_factory=list)

    def thermal_factor(self, tj_c: float) -> float:
        if tj_c <= 80:
            return 1.0
        if tj_c <= 105:
            return round(1.0 - (tj_c - 80) / 25 * 0.4, 3)   # 80C:100% -> 105C:60%
        if tj_c < 115:
            return round(0.6 - (tj_c - 105) / 10 * 0.3, 3)   # 105C:60% -> 115C:30%
        return 0.0                                           # OTP 教学阈值 115C

    def _allocate(self, budget_w: float) -> dict[str, float]:
        active = sorted((p for p in self.ports if p.attached), key=lambda p: p.priority)
        grants, remaining, n = {p.name: 0.0 for p in self.ports}, budget_w, len(active)
        cap = lambda p: p.max_single_w if n == 1 else p.max_shared_w  # noqa: E731
        for idx, p in enumerate(active):  # 第一轮：按优先级保 min
            reserve = sum(min(q.min_w, cap(q)) for q in active[idx + 1:])
            give = min(p.min_w, cap(p), max(0.0, remaining - reserve))
            grants[p.name], remaining = round(give, 1), round(remaining - give, 2)
        for p in active:  # 第二轮：剩余功率按优先级补足需求
            extra = max(0.0, min(p.requested_w, cap(p)) - grants[p.name])
            give = min(extra, remaining)
            grants[p.name], remaining = round(grants[p.name] + give, 1), round(remaining - give, 2)
        return grants

    def rebalance(self, reason: str, tj_c: float) -> float:
        self.otp_latched = self.otp_latched or tj_c >= 115.0
        factor = 0.0 if self.otp_latched else self.thermal_factor(tj_c)
        budget = round(self.total_w * factor, 2)
        grants = ({p.name: 0.0 for p in self.ports} if self.otp_latched
                  else self._allocate(budget))
        for p in self.ports:
            new = select_contract(grants.get(p.name, 0.0))
            if p.attached and new != p.contract:
                self.events.append(
                    f"[{reason}] {p.name}({p.device}) renegotiate "
                    f"{p.contract[2]} -> {new[2]} (grant={grants.get(p.name, 0.0)}W)")
            p.contract = new
        return budget

    def attach(self, name: str, device: str, requested_w: float, tj_c: float) -> None:
        p = next(p for p in self.ports if p.name == name)
        p.attached, p.device, p.requested_w = True, device, requested_w
        self.events.append(f"ATTACH {name} {device} request={requested_w}W")
        self.rebalance("plug", tj_c)

    def detach(self, name: str, tj_c: float) -> None:
        p = next(p for p in self.ports if p.name == name)
        old, p.attached, p.device, p.requested_w = p.contract[2], False, "", 0.0
        p.contract = (0, 0, "OFF")
        self.events.append(f"DETACH {name} (was {old})")
        self.rebalance("unplug", tj_c)

    def snapshot(self) -> str:
        return " | ".join(f"{p.name}[{p.device or '-'}]={p.contract[2]}/{p.contract_w}W"
                          for p in sorted(self.ports, key=lambda x: x.priority))

@dataclass
class DrpRoleModel:
    """DRP 角色解析：固定角色 / DRP-DRP Try.SRC 偏好 / PR_Swap。"""
    name: str; mode: str = "DRP"; preferred: str = "source"
    try_src: bool = True; role: str = "UNATTACHED"

    def idle_toggle(self, cycles: int = 4) -> list[str]:
        if self.mode != "DRP":
            return [f"{self.name}: fixed {self.mode}, no CC toggle"]
        seq, state = [], "Rp(advertise Source)"
        for _ in range(cycles):
            seq.append(state)
            state = "Rd(advertise Sink)" if state.startswith("Rp") else "Rp(advertise Source)"
        return seq

    def attach(self, peer_mode: str, peer_try_src: bool = False) -> str:
        if self.mode in ("SOURCE", "SINK"):
            role = self.mode
        elif peer_mode == "SINK":
            role = "SOURCE"
        elif peer_mode == "SOURCE":
            role = "SINK"
        elif self.try_src != peer_try_src:  # DRP vs DRP：确定性 Try.SRC 仲裁
            role = "SOURCE" if self.try_src else "SINK"
        else:
            role = "SOURCE" if self.preferred == "source" else "SINK"
        self.role = role
        return role

    def pr_swap(self) -> str:
        if self.role == "UNATTACHED":
            raise RuntimeError("PR_Swap before attach")
        self.role = "SINK" if self.role == "SOURCE" else "SOURCE"
        return self.role

def _stage() -> SharedPowerStage:
    return SharedPowerStage(ports=[
        Port("A", priority=1, max_single_w=65.0, max_shared_w=45.0, min_w=15.0),
        Port("B", priority=2, max_single_w=45.0, max_shared_w=20.0, min_w=5.0)])

def main() -> None:
    stage = _stage()
    print("== 1. 共享功率级（65W 双口：A=笔记本 prio1 65/45W，B=手机 prio2 45/20W） ==")
    print("  策略：先保 min -> 按优先级补足 -> 超温折返重协商 -> OTP 锁存关断")
    print("\n== 2. DRP 空闲翻转与角色解析 ==")
    print("idle toggle:", " -> ".join(DrpRoleModel("PORT-A").idle_toggle(4)))
    scenarios = [
        ("fixed SOURCE vs SINK", "SOURCE", "source", True, "SINK", False),
        ("fixed SINK vs DRP", "SINK", "sink", False, "DRP", False),
        ("DRP vs SOURCE", "DRP", "source", True, "SOURCE", False),
        ("DRP vs DRP (this try_src)", "DRP", "source", True, "DRP", False),
        ("DRP vs DRP (peer try_src)", "DRP", "sink", False, "DRP", True),
        ("DRP vs DRP (both try_src, pref)", "DRP", "source", True, "DRP", True)]
    for label, mode, pref, try_src, peer, peer_try in scenarios:
        m = DrpRoleModel("P", mode=mode, preferred=pref, try_src=try_src)
        print(f"{label:<34} -> {m.attach(peer, peer_try)}")
    drp = DrpRoleModel("PORT-A"); drp.attach("SINK")
    print(f"PR_Swap: PORT-A SOURCE -> {drp.pr_swap()} (对端 Source<->Sink 同步交换)")
    print("\n== 3. 分配策略对比：比例基线 vs 优先级分配 ==")
    print("charger_power.allocate_power(65W):",
          allocate_power(65.0, [PortRequest("A", 65.0, min_w=15.0), PortRequest("B", 20.0, min_w=5.0)]))
    stage.attach("A", "laptop-65W", 65.0, 25.0)
    print(f"single port: budget={stage.total_w}W -> {stage.snapshot()}")
    stage.attach("B", "phone-20W", 20.0, 25.0)
    print(f"dual port  : {stage.snapshot()} (45W+20W 共享上限)")
    for e in stage.events:
        print("EVT", e)
    print("说明：Source_Capabilities 变化后 Sink 重新 Request，Source Accept -> PS_RDY")
    print("\n== 4. 热折返与 OTP ==")
    for tj in (85.0, 95.0, 105.0, 112.0, 118.0):
        budget = stage.rebalance(f"foldback@{tj:g}C", tj)
        print(f"Tj={tj:5.1f}C budget={budget:5.2f}W -> {stage.snapshot()}")
    print("OTP latched:", stage.otp_latched)
    print("\n== 5. 拔掉手机后的功率恢复 ==")
    st2 = _stage()
    st2.attach("A", "laptop-65W", 65.0, 25.0); st2.attach("B", "phone-20W", 20.0, 25.0)
    st2.detach("B", 25.0)
    print("after detach:", st2.snapshot(), "| EVT:", st2.events[-1])
    print("\n== 6. 结论 ==")
    print("多口核心：共享预算 + 端口优先级 + 合同重协商；DRP 核心：CC 翻转 + 角色仲裁 + PR_Swap。")
    print("真实实现需与 PD 规范时序、线缆 e-marker、功率级瞬态和认证测试对齐（guided）。")
if __name__ == "__main__":
    main()
