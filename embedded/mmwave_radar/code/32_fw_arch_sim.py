"""Ch 32 玩具雷达 ECU 固件架构仿真：启动状态机、模块交互、NVM/诊断/安全状态。

不是 AUTOSAR 实现，只用来把“启动到出点”的时序、故障路径和写放大跑出来看。
跑法：
    .scratch/radar-env/bin/python embedded/mmwave_radar/code/32_fw_arch_sim.py
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable


# ---------------------------------------------------------------- 基础组件
@dataclass
class Event:
    tick_ms: int
    module: str
    message: str


class Log:
    def __init__(self) -> None:
        self.events: list[Event] = []

    def add(self, tick_ms: int, module: str, message: str) -> None:
        self.events.append(Event(tick_ms, module, message))

    def dump(self) -> None:
        for e in self.events:
            print(f"{e.tick_ms:5d} ms  {e.module:<9} {e.message}")


@dataclass
class CalRecord:
    version: int = 7
    range_offset: float = 0.012
    angle_offset: float = -0.35
    tx_power: float = 12.5

    def bytes(self) -> bytes:
        return repr(self.__dict__).encode()


def crc32(data: bytes) -> int:
    import zlib
    return zlib.crc32(data) & 0xFFFFFFFF


class Nvm:
    """A/B 双 bank 模拟：写不覆盖活动区；带 CRC 与磨损计数。"""
    PAGE_WRITE_COST = 1

    def __init__(self, log: Log) -> None:
        self.log = log
        self.banks = {"A": (CalRecord(), crc32(CalRecord().bytes())),
                      "B": (CalRecord(), crc32(CalRecord().bytes()))}
        self.active = "A"
        self.writes = 0
        self.corrupt_active = False

    def read_cal(self, tick_ms: int) -> tuple[CalRecord, str]:
        order = [self.active, "B" if self.active == "A" else "A"]
        for bank in order:
            rec, tag = self.banks[bank]
            ok = (crc32(rec.bytes()) == tag) and not (self.corrupt_active and bank == self.active)
            if ok:
                if bank != self.active:
                    self.log.add(tick_ms, "NvM",
                                 f"active bank {self.active} CRC bad, fallback -> bank {bank}")
                    self.active = bank
                return rec, bank
        raise RuntimeError("no valid calibration bank")

    def write_cal(self, rec: CalRecord, tick_ms: int) -> None:
        target = "B" if self.active == "A" else "A"
        self.banks[target] = (rec, crc32(rec.bytes()))
        self.active = target
        self.writes += 1
        self.log.add(tick_ms, "NvM", f"write bank {target} v{rec.version} (total page writes={self.writes})")


class SpiRadar:
    """雷达前端 SPI：probe -> patch -> rf_init -> start。"""
    SEQ = ["reset", "device_id", "patch_load", "rf_init", "cal_load", "start"]

    def __init__(self, log: Log, nacks: int = 0) -> None:
        self.log = log
        self.nacks = nacks
        self.attempts = 0

    def configure(self, tick_ms: int) -> tuple[bool, int]:
        for step in self.SEQ:
            ok = False
            for attempt in range(1, 4):
                self.attempts += 1
                if step == "patch_load" and attempt <= self.nacks:
                    self.log.add(tick_ms, "RadarDrv", f"SPI {step} NACK (attempt {attempt})")
                    tick_ms += 2
                    if attempt == 3:
                        return False, tick_ms
                    continue
                self.log.add(tick_ms, "RadarDrv", f"SPI {step} ok")
                tick_ms += 2
                ok = True
                break
            if not ok:
                return False, tick_ms
        return True, tick_ms


class Dem:
    def __init__(self, log: Log) -> None:
        self.log = log
        self.dtcs: dict[str, str] = {}

    def set_dtc(self, tick_ms: int, code: str, desc: str) -> None:
        if code not in self.dtcs:
            self.log.add(tick_ms, "DEM", f"set DTC {code} ({desc})")
        self.dtcs[code] = desc

    def clear(self, tick_ms: int, code: str) -> None:
        if code in self.dtcs:
            del self.dtcs[code]
            self.log.add(tick_ms, "DEM", f"clear DTC {code}")


class Can:
    def __init__(self, log: Log) -> None:
        self.log = log
        self.tx: list[tuple[int, int, bytes]] = []

    def send(self, tick_ms: int, can_id: int, payload: bytes) -> None:
        self.tx.append((tick_ms, can_id, payload))
        self.log.add(tick_ms, "CAN", f"tx 0x{can_id:X} {payload.hex()}")


class Watchdog:
    def __init__(self, log: Log, timeout_ms: int = 20) -> None:
        self.log = log
        self.timeout_ms = timeout_ms
        self.last_feed = 0
        self.stalled = False

    def feed(self, tick_ms: int) -> None:
        self.last_feed = tick_ms

    def check(self, tick_ms: int) -> bool:
        if tick_ms - self.last_feed >= self.timeout_ms:
            self.log.add(tick_ms, "WDT", f"timeout: no feed for {tick_ms - self.last_feed} ms -> reset")
            return False
        return True


# ---------------------------------------------------------------- ECU 固件
@dataclass
class Scenario:
    nvm_corrupt: bool = False
    spi_nacks: int = 0
    rf_fault_at_frame: int | None = None
    wdt_stall_at_frame: int | None = None


@dataclass
class Ecu:
    scenario: Scenario
    log: Log = field(default_factory=Log)
    state: str = "POWER_ON"
    nvm: Nvm | None = None
    spi: SpiRadar | None = None
    dem: Dem | None = None
    can: Can | None = None
    wdt: Watchdog | None = None
    tick: int = 0
    frames_out: int = 0
    can_status: list[str] = field(default_factory=list)

    def transition(self, to: str, why: str) -> None:
        self.log.add(self.tick, "ECU", f"{self.state} -> {to} ({why})")
        self.state = to

    def boot(self) -> bool:
        self.nvm = Nvm(self.log)
        self.nvm.corrupt_active = self.scenario.nvm_corrupt
        self.spi = SpiRadar(self.log, nacks=self.scenario.spi_nacks)
        self.dem = Dem(self.log)
        self.can = Can(self.log)
        self.wdt = Watchdog(self.log, timeout_ms=30)

        self.tick = 0
        self.log.add(self.tick, "BSP", "power-on, clock/PLL init")
        self.transition("POST", "reset vector -> SBL")
        self.tick = 2
        self.log.add(self.tick, "POST", "memory/reg/ADC/loopback quick self-test PASS")
        self.wdt.feed(self.tick)

        self.tick = 4
        self.transition("NVM_LOAD", "self-test passed")
        try:
            cal, bank = self.nvm.read_cal(self.tick)
        except RuntimeError:
            self.dem.set_dtc(self.tick, "U0301", "calibration NVM both banks invalid")
            self.transition("SAFE_STATE", "no calibration")
            return False
        self.log.add(self.tick, "NvM", f"loaded cal v{cal.version} from bank {bank}")
        self.wdt.feed(self.tick)

        self.tick = 8
        self.transition("RF_INIT", "calibration ready")
        ok, self.tick = self.spi.configure(self.tick)
        self.wdt.feed(self.tick)
        if not ok:
            self.dem.set_dtc(self.tick, "C1002", "radar front-end SPI init failed")
            self.can.send(self.tick, 0x7FF, bytes([0x00, 0x01, 0x00]))  # radar unavailable
            self.transition("SAFE_STATE", "RF init failed, TX disabled")
            return False

        self.tick += 4
        self.transition("RADAR_START", "chirps enabled")
        self.can.send(self.tick, 0x7FF, bytes([0x01, 0x00, 0x00]))      # radar available
        self.wdt.feed(self.tick)
        self.transition("RUN", "first frame scheduled")
        return True

    def run_frames(self, n_frames: int = 5) -> None:
        if self.state != "RUN":
            return
        for frame in range(n_frames):
            self.tick += 20          # 50 Hz 帧率
            if self.scenario.wdt_stall_at_frame == frame:
                self.log.add(self.tick, "Task", "signal chain busy-loop (no WDT feed)")
                # 模拟卡死：时间推进到看门狗超时
                self.tick += self.wdt.timeout_ms
                if not self.wdt.check(self.tick):
                    self.transition("RESET_BY_WDT", "watchdog expired")
                    self.log.add(self.tick + 1, "BSP", "reboot; save reset reason WDT")
                    return
            if self.scenario.rf_fault_at_frame == frame:
                self.log.add(self.tick, "RadarDrv", "RF PLL unlock IRQ")
                self.dem.set_dtc(self.tick, "C1003", "RF PLL unlock during frame")
                self.can.send(self.tick, 0x7FF, bytes([0x00, 0x02, 0x00]))  # degraded/unavailable
                self.transition("SAFE_STATE", "runtime RF fault, stop TX")
                return
            self.wdt.feed(self.tick)
            points = 8 + 3 * frame   # 合成点云：仅表示帧内有 N 个检测
            self.frames_out += 1
            self.log.add(self.tick, "Chain", f"frame {frame}: range/doppler/CFAR -> {points} pts")
            self.can.send(self.tick, 0x210, bytes([0x02, frame, points]))
            self.log.add(self.tick, "CanIf", "point cloud fragmented into CAN-FD frames (sim)")

    def stop(self) -> None:
        if self.state in ("SAFE_STATE", "RESET_BY_WDT"):
            return
        self.tick += 10
        self.transition("SHUTDOWN", "key-off / power down")
        self.can.send(self.tick, 0x7FF, bytes([0x00, 0x00, 0x00]))


def run_scenario(title: str, sc: Scenario, frames: int = 3) -> None:
    print(f"===== {title} =====")
    ecu = Ecu(sc)
    if ecu.boot():
        ecu.run_frames(frames)
        ecu.stop()
    print(f"-- final state={ecu.state} frames_out={ecu.frames_out} "
          f"dtcs={sorted(ecu.dem.dtcs) if ecu.dem else []} "
          f"can_tx={len(ecu.can.tx) if ecu.can else 0}")
    ecu.log.dump()
    print()


def nvm_wear_demo() -> None:
    print("===== NVM 写放大：逐次写 vs 批量合并 =====")
    log = Log()
    nvm = Nvm(log)
    # 模拟 100 次小幅标定微调，每次立即写
    for i in range(100):
        rec = CalRecord(version=8 + i)
        nvm.write_cal(rec, tick_ms=i)
    immediate = nvm.writes
    # 批量：每 20 次合并成一次物理页写
    nvm2 = Nvm(log)
    pending = 0
    for i in range(100):
        pending += 1
        if pending == 20:
            nvm2.write_cal(CalRecord(version=8 + i), tick_ms=1000 + i)
            pending = 0
    print(f"100 次参数更新：立即写={immediate} 次页写，20 条合并={nvm2.writes} 次页写，"
          f"减少 {immediate - nvm2.writes} 次擦写")
    print("真实 NVM 还要考虑：掉电窗口、A/B bank 切换、坏块/磨损均衡、写周期寿命（如 10k~100k 次）。")


def main() -> None:
    print("玩具雷达 ECU 固件：模块 = BSP / POST / NvM / RadarDrv / DEM / CAN / WDT，时间单位 ms")
    print()
    run_scenario("场景 1：正常启动到出点", Scenario())
    run_scenario("场景 2：活动 NVM bank CRC 损坏，自动切备份", Scenario(nvm_corrupt=True))
    run_scenario("场景 3：SPI patch_load 连续 NACK 3 次 -> 安全状态",
                 Scenario(spi_nacks=3))
    run_scenario("场景 4：运行期 RF PLL 失锁 -> 安全状态 + DTC",
                 Scenario(rf_fault_at_frame=1))
    run_scenario("场景 5：任务卡死未喂狗 -> 看门狗复位",
                 Scenario(wdt_stall_at_frame=1))
    nvm_wear_demo()


if __name__ == "__main__":
    main()
