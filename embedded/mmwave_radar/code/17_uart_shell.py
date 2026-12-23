"""Ch 17 I2C / UART 调试链路：NACK、时钟拉伸、9-clock 总线恢复、环形缓冲与命令 shell。"""
from __future__ import annotations

from dataclasses import dataclass


# ---------------- I2C 简化模型 ----------------
class I2CBus:
    def __init__(self, timeout_us: int = 500) -> None:
        self.now_us = 0
        self.timeout_us = timeout_us
        self.devices: dict[int, "I2CDevice"] = {}

    def add(self, dev: "I2CDevice") -> None:
        self.devices[dev.addr] = dev

    def write(self, addr: int, data: bytes) -> tuple[bool, str]:
        dev = self.devices.get(addr)
        if dev is None or not dev.present:
            return False, f"START 0x{addr:02X}(W) NACK"
        if self.now_us < dev.busy_until:
            stretch = dev.busy_until - self.now_us
            if stretch > self.timeout_us:
                self.now_us += self.timeout_us
                return False, f"START 0x{addr:02X}(W) SCL stretch {stretch} us > timeout {self.timeout_us} us -> TIMEOUT"
            self.now_us = dev.busy_until
        parts = [f"START 0x{addr:02X}(W)", "ACK"]
        if dev.kind == "eeprom" and len(data) >= 1:
            mem_addr = data[0]
            parts.append(f"0x{mem_addr:02X} ACK")
            pos = mem_addr % len(dev.mem)
            for i, b in enumerate(data[1:]):
                dev.mem[pos] = b
                parts.append(f"0x{b:02X} ACK")
                page_base = (pos // dev.page) * dev.page
                pos = page_base + ((pos + 1) % dev.page)
            dev.busy_until = self.now_us + dev.write_cycle_us
        else:
            parts.append(f"{len(data)}B ACK")
        parts.append("STOP")
        return True, " ".join(parts)

    def read(self, addr: int, mem_addr: int, n: int) -> tuple[bool, bytes, str]:
        dev = self.devices.get(addr)
        if dev is None:
            return False, b"", f"START 0x{addr:02X}(W) NACK"
        data = bytes(dev.mem[(mem_addr + i) % len(dev.mem)] for i in range(n))
        hexs = " ".join(f"0x{b:02X}" for b in data)
        return True, data, f"START 0x{addr:02X}(W) 0x{mem_addr:02X} ACK Sr 0x{addr:02X}(R) ACK {hexs} NACK STOP"


@dataclass
class I2CDevice:
    addr: int
    kind: str = "sensor"
    page: int = 8
    write_cycle_us: int = 5000
    present: bool = True

    def __post_init__(self) -> None:
        self.mem = bytearray([0xFF] * 256)
        self.busy_until = 0


def bus_recovery(stuck_clocks: int = 9) -> tuple[int, bool, list[str]]:
    sda_low = True
    log: list[str] = []
    used = 0
    for i in range(1, 10):
        if sda_low:
            used = i
            stuck_clocks -= 1
            if stuck_clocks == 0:
                sda_low = False
                log.append(f"clock {i}: SDA released (high)")
                break
    log.append("STOP condition")
    return used, not sda_low, log


# ---------------- UART 环形缓冲 ----------------
class RingBuffer:
    def __init__(self, cap: int, policy: str = "drop_oldest") -> None:
        self.cap = cap
        self.policy = policy
        self.buf = bytearray()
        self.dropped = 0
        self.rejected = 0

    def push(self, data: bytes) -> None:
        for b in data:
            if len(self.buf) < self.cap:
                self.buf.append(b)
            elif self.policy == "drop_oldest":
                self.buf.pop(0)
                self.buf.append(b)
                self.dropped += 1
            else:
                self.rejected += 1

    def pop(self, n: int = 1) -> bytes:
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out


# ---------------- 命令 shell ----------------
LEVELS = {"DEBUG": 0, "INFO": 1, "WARN": 2, "ERROR": 3}


class Shell:
    def __init__(self) -> None:
        self.level = LEVELS["INFO"]
        self.state = {"frame_period_us": 50000, "chirp_us": 50, "tx_enable": 1}
        self.logs: list[str] = []
        self.time_us = 0

    def log(self, lvl: str, tag: str, msg: str) -> None:
        self.time_us += 37
        if LEVELS[lvl] >= self.level:
            self.logs.append(f"[{self.time_us:6d} us] {lvl:<5} {tag}: {msg}")

    def execute(self, line: str) -> list[str]:
        parts = line.strip().split()
        if not parts:
            return []
        cmd = parts[0]
        if cmd == "help":
            return ["commands: help | radar status | radar set <k> <v> | log level <L> | log test | i2c scan"]
        if cmd == "radar" and len(parts) == 2 and parts[1] == "status":
            fps = 1e6 / self.state["frame_period_us"]
            return [f"radar: frame_period_us={self.state['frame_period_us']} ({fps:.1f} fps) chirp_us={self.state['chirp_us']} tx_enable={self.state['tx_enable']}"]
        if cmd == "radar" and len(parts) == 4 and parts[1] == "set":
            key, val = parts[2], int(parts[3])
            if key == "frame_period_us" and val < 64 * self.state["chirp_us"]:
                return [f"ERR {key}={val} < 64*chirp_us ({64 * self.state['chirp_us']})"]
            self.state[key] = val
            return [f"OK {key}={val}"]
        if cmd == "log" and len(parts) == 3 and parts[1] == "level":
            name = parts[2].upper()
            if name not in LEVELS:
                return [f"ERR unknown level {name}"]
            self.level = LEVELS[name]
            return [f"log level={name}"]
        if cmd == "log" and len(parts) == 2 and parts[1] == "test":
            self.log("DEBUG", "dsp", "range bin 17 raw")
            self.log("INFO", "radar", "frame 42 captured")
            self.log("WARN", "i2c", "clock stretch 820 us")
            self.log("ERROR", "dma", "descriptor overrun")
            return ["log test emitted 4 records"]
        if cmd == "i2c" and len(parts) == 2 and parts[1] == "scan":
            return ["i2c: 0x50 (EEPROM) 0x68 (IMU)"]
        return [f"ERR unknown command: {cmd}"]


def main() -> None:
    print("== 1. I2C normal write/read + NACK ==")
    bus = I2CBus(timeout_us=500)
    eeprom = I2CDevice(0x50, kind="eeprom", page=8, write_cycle_us=5000)
    bus.add(eeprom)
    ok, trace = bus.write(0x50, bytes([0x00, 0xAA, 0x55]))
    print(f"write 0x50[0..1] ack={ok}: {trace}")
    bus.now_us += 5000
    ok, data, trace = bus.read(0x50, 0x00, 2)
    print(f"read  0x50[0..1] ack={ok} data={data.hex()}: {trace}")
    ok, trace = bus.write(0x51, bytes([0x00, 0x01]))
    print(f"write 0x51 (absent) ack={ok}: {trace}")

    print("\n== 2. EEPROM page wrap + clock stretching ==")
    ok, trace = bus.write(0x50, bytes([0x05, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66]))
    page0 = [f"0x{b:02X}" for b in eeprom.mem[0:8]]
    print(f"6B from 0x05 crosses page: {page0}  (offset 0..2 overwritten)")
    # 立即再写：设备仍在 5 ms write cycle 内，SCL 被拉低 5000 us
    ok, trace = bus.write(0x50, bytes([0x20, 0x77]))
    print(f"immediate next write (timeout 500 us): ack={ok}: {trace}")
    bus.now_us += 5000
    ok, trace = bus.write(0x50, bytes([0x05, 0x31, 0x32, 0x33]))
    bus.now_us += 5000
    ok2, trace2 = bus.write(0x50, bytes([0x08, 0x34, 0x35, 0x36]))
    ok3, _, _ = bus.read(0x50, 0x05, 6)
    print(f"split at page boundary: write1={ok} write2={ok2} read_ok={ok3} mem[5..10]={bytes(eeprom.mem[5:11]).hex()}")

    print("\n== 3. I2C bus recovery (SDA stuck low) ==")
    used, released, events = bus_recovery(stuck_clocks=9)
    print(f"before: SDA=low; pulse SCL {used}x -> released={released}; events={events}")
    used2, released2, events2 = bus_recovery(stuck_clocks=3)
    print(f"partial stuck (3 clocks needed): pulse {used2}x -> released={released2}")

    print("\n== 4. UART ring buffer policy ==")
    payload = b"0123456789ABCDEFGHIJKLMN"
    for policy in ("drop_oldest", "drop_newest"):
        rb = RingBuffer(16, policy=policy)
        rb.push(payload)
        print(f"cap=16 policy={policy:<11} kept={rb.buf.decode()} dropped={rb.dropped} rejected={rb.rejected}")

    print("\n== 5. ISR: direct printf vs ring push (model) ==")
    line_len = 64
    uart_bps = 115200
    block_us = line_len * 10 / uart_bps * 1e6
    print(f"115200 8N1, {line_len}B line: blocking TX={block_us:.0f} us; ISR push 2 us (model assume)")
    print(f"1 kHz timer tick=1000 us -> direct printf misses ~{block_us/1000:.1f} ticks; ring push keeps ISR < 5 us")
    rb = RingBuffer(128, policy="drop_oldest")
    rb.push(bytes([0x41] * 200))
    print(f"ISR burst 200B into cap=128: dropped={rb.dropped} (deferred task must drain)")

    print("\n== 6. command shell over chunked UART input ==")
    shell = Shell()
    script = "help\nradar status\nradar set frame_period_us 20000\nradar set frame_period_us 1000\nlog level warn\nlog test\nlog level debug\nlog test\ni2c scan\nfoo bar\n"
    buffer = ""
    for i in range(0, len(script), 7):
        chunk = script[i:i + 7]
        buffer += chunk
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            outs = shell.execute(line)
            if outs:
                print(f"> {line}")
                for out in outs:
                    print(f"  {out}")
    print("filtered log records at final level DEBUG:")
    for rec in shell.logs:
        print("  " + rec)


if __name__ == "__main__":
    main()
