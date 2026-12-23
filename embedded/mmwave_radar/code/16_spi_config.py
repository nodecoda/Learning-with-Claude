"""Ch 16 雷达 MMIC SPI 配置：寄存器模型、CRC-8、批量写/读回、时序预算与故障恢复。"""
from __future__ import annotations

from dataclasses import dataclass

# 16-bit address / 16-bit data，每字 4 字节 + 1 字节 CRC-8，共 40 bit。
# 假设 MMIC：SPI Mode 0，SCLK <= 10 MHz，CS setup/hold >= 50 ns。
CHIP_ID = 0x1630
REG_CHIP_ID = 0x0000
REG_RF_CTRL = 0x0004
REG_RF_STATUS = 0x0008
RF_INIT_START = 0x0100
RF_INIT_COUNT = 6
PROFILE_START = 0x0200
PROFILE_COUNT = 8          # 2 个 chirp profile x 4 个寄存器
FRAME_START = 0x0300
FRAME_COUNT = 4
RF_STABLE_US = 2000
BURST_WORDS = 8
SCLK_HZ = 10_000_000
CS_SETUP_NS = 50
CS_HOLD_NS = 50
FRAME_CFG_BUDGET_US = 100


class ConfigError(RuntimeError):
    pass


def crc8(data: bytes) -> int:
    """CRC-8 poly=0x07, init=0x00, 不反射、无最终异或。"""
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


@dataclass
class WordResult:
    addr: int
    data: int
    crc_calc: int
    crc_rx: int
    ok: bool


class Mmic:
    """最小 MMIC 寄存器模型：带状态约束、CRC 校验和 RF 稳定时间。"""

    def __init__(self) -> None:
        self.regs: dict[int, int] = {REG_CHIP_ID: CHIP_ID}
        self.rf_enabled = False
        self.rf_ready_at_us = 0
        self.rf_init_done = False
        self.profile_done = False
        self.reset_count = 0

    def _valid_range(self, addr: int) -> bool:
        return (
            addr == REG_RF_CTRL
            or addr == REG_RF_STATUS
            or RF_INIT_START <= addr < RF_INIT_START + RF_INIT_COUNT
            or PROFILE_START <= addr < PROFILE_START + PROFILE_COUNT
            or FRAME_START <= addr < FRAME_START + FRAME_COUNT
        )

    def _commit(self, addr: int, data: int, now_us: int) -> None:
        if not self._valid_range(addr):
            raise ConfigError(f"write to reserved address 0x{addr:04X}")
        if PROFILE_START <= addr < PROFILE_START + PROFILE_COUNT:
            if not self.rf_enabled or now_us < self.rf_ready_at_us:
                raise ConfigError("chirp profile write before RF stable")
        if FRAME_START <= addr < FRAME_START + FRAME_COUNT and not self.profile_done:
            raise ConfigError("frame config before chirp profile")
        if addr == REG_RF_CTRL:
            if data & 0x1 and not self.rf_init_done:
                raise ConfigError("RF_EN before RF init")
            if data & 0x1:
                self.rf_enabled = True
                self.rf_ready_at_us = now_us + RF_STABLE_US
            else:
                self.rf_enabled = False
        self.regs[addr] = data & 0xFFFF
        if RF_INIT_START <= addr < RF_INIT_START + RF_INIT_COUNT:
            self.rf_init_done = all(
                (RF_INIT_START + i) in self.regs for i in range(RF_INIT_COUNT)
            )
        if PROFILE_START <= addr < PROFILE_START + PROFILE_COUNT:
            self.profile_done = all(
                (PROFILE_START + i) in self.regs for i in range(PROFILE_COUNT)
            )

    def spi_write(self, addr: int, data: int, now_us: int = 0, corrupt: bool = False) -> WordResult:
        wire = addr.to_bytes(2, "big") + data.to_bytes(2, "big")
        tx_crc = crc8(wire)
        rx_crc = tx_crc
        if corrupt:
            wire = bytes([wire[0], wire[1], wire[2] ^ 0x01, wire[3]])
            rx_crc = crc8(wire + bytes([tx_crc]))
            return WordResult(addr, data, tx_crc, rx_crc, False)
        self._commit(addr, data, now_us)
        return WordResult(addr, data, tx_crc, rx_crc, True)

    def spi_read(self, addr: int) -> int:
        if addr not in self.regs:
            raise ConfigError(f"read of unwritten register 0x{addr:04X}")
        return self.regs[addr]


class SpiService:
    def __init__(self, mmic: Mmic, sclk_hz: int = SCLK_HZ, max_retry: int = 3) -> None:
        self.mmic = mmic
        self.sclk_hz = sclk_hz
        self.max_retry = max_retry
        self.frames_sent = 0
        self.retries = 0
        self.now_us = 0

    def burst_time_us(self, n_words: int) -> float:
        bits = n_words * 40
        return (bits * 1e9 / self.sclk_hz + CS_SETUP_NS + CS_HOLD_NS) / 1000.0

    def burst_write(self, words: list[tuple[int, int]], corrupt_at: int | None = None) -> tuple[bool, int, int]:
        """返回 (ok, 成功写入字数, 失败字下标)。失败后只重试剩余部分。"""
        done = 0
        self.frames_sent += 1
        self.now_us = int(self.now_us + self.burst_time_us(len(words)))
        for i, (addr, data) in enumerate(words):
            res = self.mmic.spi_write(addr, data, self.now_us, corrupt=(i == corrupt_at))
            if not res.ok:
                return False, done, i
            done += 1
        return True, done, -1

    def write_with_retry(
        self,
        words: list[tuple[int, int]],
        corrupt_at: int | None = None,
        persistent: bool = False,
    ) -> int:
        pending = list(words)
        attempts = 0
        while pending:
            attempts += 1
            fault = corrupt_at if (persistent or attempts == 1) else None
            ok, done, failed = self.burst_write(pending, corrupt_at=fault)
            pending = pending[done:]
            if ok:
                return attempts
            self.retries += 1
            if attempts >= self.max_retry:
                raise ConfigError(f"burst failed after {attempts} attempts at word {failed}")
        return attempts


def timing_check(setup_ns: int, hold_ns: int) -> list[str]:
    errs = []
    if setup_ns < CS_SETUP_NS:
        errs.append(f"CS setup {setup_ns} ns < {CS_SETUP_NS} ns")
    if hold_ns < CS_HOLD_NS:
        errs.append(f"CS hold {hold_ns} ns < {CS_HOLD_NS} ns")
    return errs


def power_on_sequence(mmic: Mmic, svc: SpiService, corrupt_at: int | None = None) -> list[str]:
    trace = []
    svc.now_us += 100  # 上电复位释放后的最小等待
    trace.append(f"SPI check CHIP_ID=0x{mmic.spi_read(REG_CHIP_ID):04X} (Mode 0, {svc.sclk_hz/1e6:.0f} MHz)")

    rf_init = [(RF_INIT_START + i, 0x1000 + i * 0x0111) for i in range(RF_INIT_COUNT)]
    attempts = svc.write_with_retry(rf_init, corrupt_at=corrupt_at)
    trace.append(f"RF init: {RF_INIT_COUNT} regs, attempts={attempts}, t={svc.now_us} us")

    svc.now_us += 10
    svc.mmic.spi_write(REG_RF_CTRL, 0x0001, svc.now_us)  # RF_EN=1
    svc.now_us += RF_STABLE_US
    # 模型用时间戳约束 RF 稳定；稳定后硬件状态寄存器置 PLL_LOCK | RF_STABLE。
    svc.mmic.regs[REG_RF_STATUS] = 0x0003
    status = svc.mmic.spi_read(REG_RF_STATUS)
    trace.append(f"RF_EN=1, wait {RF_STABLE_US} us, RF_STATUS=0x{status:04X} (PLL_LOCK|RF_STABLE)")

    profiles = [(PROFILE_START + i, 0x0100 + i) for i in range(PROFILE_COUNT)]
    svc.write_with_retry(profiles)
    trace.append(f"chirp profiles: {len(profiles)} regs, t={svc.now_us} us")

    frame = [(FRAME_START + i, 0x0040 + i) for i in range(FRAME_COUNT)]
    svc.write_with_retry(frame)
    trace.append(f"frame config: {len(frame)} regs, t={svc.now_us} us")
    return trace


def main() -> None:
    print("== 1. register write / readback / CRC-8 ==")
    mmic = Mmic()
    svc = SpiService(mmic)
    ok = svc.mmic.spi_write(0x0100, 0x1234)
    print(f"write 0x0100=0x1234  crc_calc=0x{ok.crc_calc:02X}  ack={ok.ok}")
    bad = svc.mmic.spi_write(0x0100, 0x1234, corrupt=True)
    print(f"corrupt 1 bit        crc_rx=0x{bad.crc_rx:02X}  crc_calc=0x{bad.crc_calc:02X}  ack={bad.ok}")
    print(f"read back 0x0100=0x{mmic.spi_read(0x0100):04X}  match={mmic.spi_read(0x0100) == 0x1234}")
    mmic.regs[0x0100] ^= 0x0001
    print(f"silent reg flip      readback=0x{mmic.spi_read(0x0100):04X}  mismatch detected={mmic.spi_read(0x0100) != 0x1234}")

    print("\n== 2. timing budget ==")
    for n_words in (8, 17):
        t10 = SpiService(mmic, sclk_hz=10_000_000).burst_time_us(n_words)
        t1 = SpiService(mmic, sclk_hz=1_000_000).burst_time_us(n_words)
        print(f"burst {n_words:2d} words ({n_words*40} bits): 10 MHz={t10:6.1f} us, 1 MHz={t1:7.1f} us")
    print(f"frame config budget={FRAME_CFG_BUDGET_US} us -> 10 MHz ok={SpiService(mmic, 10_000_000).burst_time_us(FRAME_COUNT) < FRAME_CFG_BUDGET_US}, 1 MHz ok={SpiService(mmic, 1_000_000).burst_time_us(FRAME_COUNT) < FRAME_CFG_BUDGET_US}")
    print(f"CS timing check (20 ns setup, 30 ns hold): {timing_check(20, 30)}")

    print("\n== 3. power-on sequence (10 MHz, no fault) ==")
    mmic = Mmic()
    svc = SpiService(mmic)
    for line in power_on_sequence(mmic, svc):
        print("  " + line)
    print(f"  frames={svc.frames_sent} retries={svc.retries} final_rf_ctrl=0x{mmic.spi_read(REG_RF_CTRL):04X}")

    print("\n== 4. fault injection: CRC error -> retry -> recovery ==")
    mmic = Mmic()
    svc = SpiService(mmic)
    t = power_on_sequence(mmic, svc, corrupt_at=2)
    print(f"  transient: retries={svc.retries} frames={svc.frames_sent} ok={mmic.rf_enabled}")
    mmic = Mmic()
    svc = SpiService(mmic, max_retry=3)
    try:
        svc.write_with_retry([(RF_INIT_START + i, i) for i in range(4)], corrupt_at=0, persistent=True)
    except ConfigError as exc:
        print(f"  persistent error: {exc}")
    print(f"  recovery: reset model, replay sequence -> retries={svc.retries}, frames={svc.frames_sent}")
    mmic = Mmic()
    svc = SpiService(mmic)
    for line in power_on_sequence(mmic, svc):
        print("    " + line)
    print(f"  recovered ok={mmic.rf_enabled and mmic.rf_ready_at_us <= svc.now_us}")

    print("\n== 5. DMA burst buffer ==")
    words = 6 + 1 + 8 + FRAME_COUNT
    print(f"config words={words} payload={words*5} B burst={BURST_WORDS} words ({BURST_WORDS*5} B) chunks={(words+BURST_WORDS-1)//BURST_WORDS} align=8B")


if __name__ == "__main__":
    main()
