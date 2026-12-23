#!/usr/bin/env python3
"""Ch 18：TCPCI / FUSB302 风格 TCPC 寄存器模型（教学）。

7-bit 地址 0x22（write=0x44, read=0x45），寄存器模仿 FUSB302B；演示 I2C 读写、
CC 状态、GoodCRC、中断、超时与错误恢复。真实芯片位定义须核对 datasheet；
本模型不模拟 BMC 波形与模拟前端。
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pd_core import (DATA_REQUEST, DATA_SOURCE_CAP, PDMessage, crc32_pd,
                     encode_rdo_fixed, make_data, standard_source_pdos)

I2C_ADDR7 = 0x22
I2C_WRITE, I2C_READ = I2C_ADDR7 << 1, (I2C_ADDR7 << 1) | 1
REG_DEVICE_ID, REG_SWITCHES0, REG_POWER = 0x00, 0x01, 0x09
REG_RESET, REG_STATUS0, REG_STATUS1, REG_INTERRUPT, REG_FIFOS = 0x0A, 0x13, 0x14, 0x15, 0x16
INT_ATTACH, INT_GOODCRC, INT_RX, INT_TX_ERR, INT_CC_CHANGE, INT_VBUS_OK = 1, 2, 4, 8, 0x10, 0x20
INT_NAMES = [(INT_ATTACH, "ATTACH"), (INT_GOODCRC, "GOODCRC"), (INT_RX, "RX"),
             (INT_TX_ERR, "TX_ERR"), (INT_CC_CHANGE, "CC_CHANGE"), (INT_VBUS_OK, "VBUS_OK")]
BC_LVL_MA = {0: 0, 1: 900, 2: 1500, 3: 3000}
ORIENT_NAMES = {0: "NONE", 1: "CC1", 2: "CC2", 3: "BOTH"}
REG_DEFAULTS = {REG_DEVICE_ID: 0x81, REG_SWITCHES0: 0, REG_POWER: 0x07,
                REG_RESET: 0, REG_STATUS0: 0, REG_STATUS1: 0, REG_INTERRUPT: 0}


def decode_irq(bits: int) -> str:
    return "|".join(name for bit, name in INT_NAMES if bits & bit) or "NONE"


class I2CBus:
    def __init__(self, freq_khz: int = 400, timeout_us: int = 1000):
        self.freq_khz, self.timeout_us = freq_khz, timeout_us
        self.nack_left = self.stall_us = self.txns = 0
        self.time_us = 0.0
    def access(self, nbytes: int) -> None:
        self.txns += 1
        self.time_us += (nbytes * 9 + 2) * 1000.0 / self.freq_khz
        if self.stall_us > self.timeout_us:
            raise TimeoutError(f"I2C timeout {self.stall_us}us > {self.timeout_us}us")
        if self.nack_left > 0:
            self.nack_left -= 1
            raise OSError("I2C NACK")
    def clear_faults(self) -> None:
        self.nack_left = self.stall_us = 0


class FUSB302:
    def __init__(self):
        self.regs = dict(REG_DEFAULTS)
        self.goodcrc = self.tx_frames = self.tx_errors = self.goodcrc_drops = 0
        self.drop_goodcrc = self.resets = 0
        self.rx_fifo, self.cc_mv = bytearray(), (5000, 5000)
    def reset(self, bus: I2CBus) -> None:
        bus.access(2); self.regs = dict(REG_DEFAULTS)
        self.rx_fifo.clear(); self.resets += 1
    def attach(self, cc1_mv: int, cc2_mv: int) -> None:
        self.cc_mv = (cc1_mv, cc2_mv)
        low1, low2 = cc1_mv < 3000, cc2_mv < 3000
        orient, v = ((1, cc1_mv) if low1 and not low2 else (2, cc2_mv) if low2 and not low1
                     else (3, min(cc1_mv, cc2_mv)) if low1 else (0, 5000))
        bc = 3 if v > 1230 else 2 if v > 660 else 1 if v > 200 else 0
        self.regs[REG_STATUS0] = 0x80 | (bc << 5)   # VBUSOK + BC_LVL[6:5]
        self.regs[REG_STATUS1] = orient             # 模型定义 bits1:0 方向
        if orient:
            self.regs[REG_INTERRUPT] |= INT_ATTACH | INT_CC_CHANGE | INT_VBUS_OK
    def read(self, bus: I2CBus, reg: int, n: int = 1):
        bus.access(1 + n)
        if reg == REG_FIFOS:
            return bytes([0xE0, len(self.rx_fifo)]) if n == 2 else bytes(self.rx_fifo)
        val = self.regs.get(reg, 0)
        if reg == REG_INTERRUPT:
            self.regs[reg] = 0                      # clear-on-read
        return val
    def write(self, bus: I2CBus, reg: int, val) -> None:
        if reg == REG_RESET:
            return self.reset(bus)
        if reg == REG_FIFOS:
            return self._tx(bus, bytes(val))
        bus.access(2); self.regs[reg] = int(val) & 0xFF
    def _tx(self, bus: I2CBus, frame: bytes) -> None:
        bus.access(len(frame) + 1)
        if len(frame) < 6 or crc32_pd(frame[:-4]) != int.from_bytes(frame[-4:], "little"):
            self.tx_errors += 1; self.regs[REG_INTERRUPT] |= INT_TX_ERR; return
        self.tx_frames += 1
        if self.drop_goodcrc > 0:
            self.drop_goodcrc -= 1; self.goodcrc_drops += 1; return   # GoodCRC 丢失
        self.goodcrc += 1; self.regs[REG_INTERRUPT] |= INT_GOODCRC
    def inject_rx(self, frame: bytes) -> None:
        self.rx_fifo = bytearray(frame); self.regs[REG_INTERRUPT] |= INT_RX


class TcpcHost:
    def __init__(self, bus: I2CBus, dev: FUSB302, retries: int = 3, tx_retries: int = 2):
        self.bus, self.dev, self.retries, self.tx_retries = bus, dev, retries, tx_retries
        self.errors = self.recoveries = self.hard_resets = 0
    def _retry(self, fn):
        for attempt in range(1, self.retries + 1):
            try:
                return fn()
            except (OSError, TimeoutError) as exc:
                self.errors += 1; print(f"  [I2C] try {attempt}/{self.retries} FAIL: {exc}")
        self.recover(); return fn()
    def read_reg(self, reg: int, n: int = 1):
        return self._retry(lambda: self.dev.read(self.bus, reg, n))
    def write_reg(self, reg: int, val) -> None:
        self._retry(lambda: self.dev.write(self.bus, reg, val))
    def recover(self) -> None:
        self.recoveries += 1
        print("  [RECOVER] 9 SCL clocks + STOP -> RESET=0x01 -> verify DEVICE_ID")
        self.bus.clear_faults(); self.dev.reset(self.bus)
        dev_id = self.dev.read(self.bus, REG_DEVICE_ID)
        self.dev.write(self.bus, REG_POWER, 0x07); self.dev.attach(*self.dev.cc_mv)
        print(f"  [RECOVER] DEVICE_ID=0x{dev_id:02X} ok, CC re-read")
    def send_frame(self, frame: bytes, label: str) -> int | None:
        for attempt in range(1, self.tx_retries + 1):
            before = self.dev.goodcrc; self.write_reg(REG_FIFOS, frame)
            if self.dev.goodcrc > before:
                print(f"[TX] {label} attempt={attempt} GoodCRC ok"); return attempt
            print(f"[TX] {label} attempt={attempt}: no GoodCRC (timeout 310us)")
        self.hard_resets += 1
        print(f"[TX] {label} retries exhausted -> PD hard reset / TCPC recover")
        self.recover(); return None


def main() -> None:
    print("== 1. I2C 地址与寄存器访问 ==")
    print(f"addr7=0x{I2C_ADDR7:02X} write=0x{I2C_WRITE:02X} read=0x{I2C_READ:02X}; "
          f"2B@400kHz 约 {(2 * 9 + 2) * 1000 / 400:.1f}us")
    bus, dev = I2CBus(), FUSB302(); host = TcpcHost(bus, dev)
    print(f"DEVICE_ID=0x{host.read_reg(REG_DEVICE_ID):02X} (期望 0x81)")
    print("\n== 2. CC 附着与状态译码 ==")
    dev.attach(1688, 5000)                          # CC1=1.688V(3A Rp), CC2 悬空
    irq = host.read_reg(REG_INTERRUPT)
    print(f"INTERRUPT=0x{irq:02X} -> {decode_irq(irq)}")
    s0, s1 = host.read_reg(REG_STATUS0), host.read_reg(REG_STATUS1)
    bc_lvl = (s0 >> 5) & 0x3
    print(f"STATUS0=0x{s0:02X} VBUSOK={bool(s0 & 0x80)} BC_LVL={bc_lvl}->{BC_LVL_MA[bc_lvl]}mA; "
          f"STATUS1=0x{s1:02X} orientation={ORIENT_NAMES[s1 & 0x3]}")
    print("\n== 3. TX Source_Capabilities 与 GoodCRC ==")
    pdos = [p.encode() for p in standard_source_pdos("65w")]
    frame = make_data(DATA_SOURCE_CAP, pdos, power_role="source", data_role="dfp", msg_id=0).encode()
    host.send_frame(frame, f"Source_Capabilities({len(pdos)} PDO)")
    irq = host.read_reg(REG_INTERRUPT)
    print(f"INTERRUPT=0x{irq:02X} -> {decode_irq(irq)} (GoodCRC 由 TCPC 自动回)")
    print("\n== 4. RX Request 与 FIFO 解析 ==")
    rdo = encode_rdo_fixed(4, 3250, 3250)
    dev.inject_rx(make_data(DATA_REQUEST, [rdo], power_role="sink",
                            data_role="ufp", msg_id=0).encode())
    print(f"INTERRUPT=0x{host.read_reg(REG_INTERRUPT):02X} -> RX")
    token, length = host.read_reg(REG_FIFOS, 2)
    rx_frame = host.read_reg(REG_FIFOS, length); msg = PDMessage.decode(rx_frame)
    print(f"FIFO token=0x{token:02X} len={length} crc=0x{crc32_pd(rx_frame[:-4]):08X}")
    print(f"decoded: {msg.describe()} pdo_index={(rdo >> 28) & 0x7} "
          f"op_current={((rdo >> 10) & 0x3FF) * 10}mA")
    print("\n== 5. 错误恢复：NACK / 超时 / GoodCRC 丢失 ==")
    bus.nack_left = 2; v = host.read_reg(REG_STATUS0)
    print(f"NACK 注入重试成功: STATUS0=0x{v:02X} (recoveries={host.recoveries})")
    bus.stall_us = 2000; v = host.read_reg(REG_STATUS0)   # > 1000us timeout
    print(f"超时后总线恢复成功: STATUS0=0x{v:02X} (recoveries={host.recoveries})")
    dev.drop_goodcrc = 1
    attempts = host.send_frame(frame, "Source_Capabilities(retry)")
    print(f"GoodCRC 丢 1 次 -> attempt={attempts}；重试期间 msg_id 保持不变")
    dev.drop_goodcrc = 5
    host.send_frame(frame, "Source_Capabilities(fail)")
    print(f"重试耗尽 -> hard_resets={host.hard_resets}, recoveries={host.recoveries}")
    print("\n== 6. 统计 ==")
    print(f"i2c_txns={bus.txns} i2c_time={bus.time_us:.0f}us errors={host.errors} "
          f"tx_frames={dev.tx_frames} goodcrc={dev.goodcrc} drops={dev.goodcrc_drops} "
          f"tx_errors={dev.tx_errors} resets={dev.resets}")
    print("边界：不模拟 BMC 波形、GoodCRC 的 30us 硬实时要求与模拟前端；真实驱动还需处理 "
          "FIFO 溢出、VBUS 检测与 TCPC alert。")


if __name__ == "__main__":
    main()
