"""Ch 27 BIST/POST 仿真：上电自检顺序、看门狗喂狗、失败分支与诊断覆盖率。

纯软件模型，不依赖硬件。跑法：
    .scratch/radar-env/bin/python embedded/mmwave_radar/code/27_bist.py
"""
from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------- 故障注入
@dataclass
class Faults:
    """每项对应一个可注入的硬件故障。"""
    mem_stuck_bit: bool = False          # SRAM 某 bit 固定为 0
    reg_stuck_bit: bool = False          # 配置寄存器某 bit 读回恒 0
    adc_stuck_code: bool = False         # ADC 输出卡死在 0x7F0
    adc_inl_drift: bool = False          # ADC 小幅度 INL 漂移（低于 BIST 门限）
    loopback_gain_drop: bool = False     # 回环链路增益掉 12 dB
    pll_no_lock: bool = False            # RF PLL 不锁定
    tx_power_low: bool = False           # TX 功率检测低于门限
    antenna_gain_drift: bool = False     # 天线增益慢漂（BIST 看不见）


# ---------------------------------------------------------------- 硬件模型
class Memory:
    SIZE = 64

    def __init__(self, faults: Faults) -> None:
        self.faults = faults
        self.cells = [0] * self.SIZE

    def write(self, addr: int, value: int) -> None:
        if self.faults.mem_stuck_bit and addr == 0x1B:
            value &= ~(1 << 5)          # bit5 永远写不进去
            self.cells[addr] = value
            return
        self.cells[addr] = value & 0xFFFF

    def read(self, addr: int) -> int:
        v = self.cells[addr]
        if self.faults.mem_stuck_bit and addr == 0x1B:
            return v & ~(1 << 5)
        return v


class Registers:
    def __init__(self, faults: Faults) -> None:
        self.faults = faults
        self.regs = {0x00: 0x0, 0x04: 0x0, 0x08: 0x0}

    def write(self, addr: int, value: int) -> None:
        self.regs[addr] = value & 0xFFFFFFFF

    def read(self, addr: int) -> int:
        v = self.regs[addr]
        if self.faults.reg_stuck_bit and addr == 0x04:
            v &= ~(1 << 9)              # bit9 读回恒 0
        return v


class Adc:
    """12-bit ADC：输入归一化电压 [0,1]，返回 0..4095。"""
    FULL_SCALE = 4095

    def __init__(self, faults: Faults) -> None:
        self.faults = faults

    def convert(self, v: float) -> int:
        if self.faults.adc_stuck_code:
            return 0x7F0
        ideal = int(round(max(0.0, min(1.0, v)) * self.FULL_SCALE))
        if self.faults.adc_inl_drift:
            # 轻微 INL：中段偏 3 LSB，BIST 的 ±8 LSB 门限看不出来
            ideal += 3 if 0.35 < v < 0.65 else 0
        return max(0, min(self.FULL_SCALE, ideal))


class Loopback:
    def __init__(self, faults: Faults) -> None:
        self.faults = faults

    def receive_amp(self, tx_amp: float) -> float:
        gain = 0.03 if self.faults.loopback_gain_drop else 0.5
        return tx_amp * gain


class RfFrontend:
    def __init__(self, faults: Faults) -> None:
        self.faults = faults

    def pll_locked(self) -> bool:
        return not self.faults.pll_no_lock

    def chirp_count(self, ticks: int) -> int:
        return 0 if self.faults.pll_no_lock else 4 * ticks

    def tx_power_dbm(self) -> float:
        if self.faults.tx_power_low:
            return 2.0
        return 12.5


@dataclass
class Board:
    faults: Faults = field(default_factory=Faults)
    mem: Memory = field(init=False)
    regs: Registers = field(init=False)
    adc: Adc = field(init=False)
    loop: Loopback = field(init=False)
    rf: RfFrontend = field(init=False)

    def __post_init__(self) -> None:
        self.mem = Memory(self.faults)
        self.regs = Registers(self.faults)
        self.adc = Adc(self.faults)
        self.loop = Loopback(self.faults)
        self.rf = RfFrontend(self.faults)


# ---------------------------------------------------------------- 看门狗
class Watchdog:
    def __init__(self, timeout_ticks: int = 8) -> None:
        self.timeout_ticks = timeout_ticks
        self.elapsed = 0
        self.expired = False
        self.feeds = 0

    def tick(self, n: int = 1) -> None:
        self.elapsed += n
        if self.elapsed >= self.timeout_ticks:
            self.expired = True

    def feed(self) -> None:
        self.elapsed = 0
        self.feeds += 1


# ---------------------------------------------------------------- POST 项
@dataclass
class TestResult:
    name: str
    passed: bool
    detail: str
    ticks: int


# 每项：名称、分配时间片(ms 等效 tick)、超时 tick
POST_PLAN = [
    ("memory", 2, 4),
    ("registers", 1, 3),
    ("adc", 5, 6),
    ("loopback", 12, 15),   # 故意长于看门狗 8 tick，必须中途喂狗
    ("rf", 6, 10),
]


def test_memory(board: Board) -> TestResult:
    patterns = (0x0000, 0xFFFF, 0xA5A5, 0x5A5A)
    for i in range(Memory.SIZE):
        addr = i
        for pat in patterns:
            v = pat ^ (addr * 0x0101) & 0xFFFF
            board.mem.write(addr, v)
            got = board.mem.read(addr)
            if got != v:
                return TestResult("memory", False,
                                  f"addr=0x{addr:02x} wrote=0x{v:04x} read=0x{got:04x}", 2)
    return TestResult("memory", True, f"{Memory.SIZE} words x 4 patterns ok", 2)


def test_registers(board: Board) -> TestResult:
    for bit in range(32):
        pat = 1 << bit
        board.regs.write(0x04, pat)
        got = board.regs.read(0x04)
        if got != pat:
            return TestResult("registers", False,
                              f"bit{bit} wrote=0x{pat:08x} read=0x{got:08x}", 1)
    board.regs.write(0x04, 0x0)
    return TestResult("registers", True, "walking-1 over 32 bits ok", 1)


def test_adc(board: Board) -> TestResult:
    last = -1
    max_err = 0
    for i in range(0, 101):
        v = i / 100.0
        code = board.adc.convert(v)
        if code < last:
            return TestResult("adc", False, f"non-monotonic at v={v:.2f}: {code} < {last}", 5)
        last = code
        ideal = round(v * Adc.FULL_SCALE)
        err = abs(code - ideal)
        max_err = max(max_err, err)
        if err > 8:
            return TestResult("adc", False,
                              f"code error {err} LSB > 8 at v={v:.2f} code={code}", 5)
    return TestResult("adc", True, f"ramp monotonic, max_err={max_err} LSB <= 8", 5)


def test_loopback(board: Board) -> TestResult:
    tx_amp = 1.0
    expected = 0.5
    got = board.loop.receive_amp(tx_amp)
    if got < 0.25:
        return TestResult("loopback", False,
                          f"rx_amp={got:.3f} below 0.25 (gain drop)", 12)
    return TestResult("loopback", True, f"rx_amp={got:.3f} within [0.25, 0.75]", 12)


def test_rf(board: Board) -> TestResult:
    if not board.rf.pll_locked():
        return TestResult("rf", False, "PLL lock timeout", 6)
    chirps = board.rf.chirp_count(6)
    if chirps < 20:
        return TestResult("rf", False, f"chirp counter={chirps} < 20", 6)
    p = board.rf.tx_power_dbm()
    if not (9.0 <= p <= 15.0):
        return TestResult("rf", False, f"tx_power={p:.1f} dBm outside [9,15]", 6)
    return TestResult("rf", True, f"pll=locked chirps={chirps} tx_power={p:.1f} dBm", 6)


TEST_FUNCS = {
    "memory": test_memory,
    "registers": test_registers,
    "adc": test_adc,
    "loopback": test_loopback,
    "rf": test_rf,
}


# ---------------------------------------------------------------- POST 调度
@dataclass
class PostOutcome:
    results: list[TestResult]
    safety_state: str
    first_fail: str | None
    watchdog_reset: bool
    wdt_feeds: int


def run_post(board: Board, *, feed_watchdog: bool = True,
             feed_interval: int = 4) -> PostOutcome:
    wdt = Watchdog(timeout_ticks=8)
    results: list[TestResult] = []
    first_fail: str | None = None

    for name, ticks, timeout in POST_PLAN:
        if ticks > timeout:
            results.append(TestResult(name, False, "timeout budget exceeded", timeout))
            first_fail = first_fail or name
            break
        # 模拟执行期间按 tick 推进；正确实现必须周期性喂狗
        done = 0
        while done < ticks:
            step = min(feed_interval - wdt.elapsed, ticks - done)
            if step <= 0:
                wdt.tick(1)
                if feed_watchdog:
                    wdt.feed()
                done += 1
                continue
            wdt.tick(step)
            done += step
            if wdt.expired:
                break
            if feed_watchdog and wdt.elapsed >= feed_interval:
                wdt.feed()
        if wdt.expired:
            return PostOutcome(results, "RESET_BY_WDT", first_fail or name, True, wdt.feeds)

        res = TEST_FUNCS[name](board)
        res.ticks = ticks
        results.append(res)
        if not res.passed:
            first_fail = name
            break

    if first_fail:
        return PostOutcome(results, "SAFE_STATE", first_fail, False, wdt.feeds)
    return PostOutcome(results, "RUN", None, False, wdt.feeds)


def show_post(title: str, outcome: PostOutcome) -> None:
    print(f"== {title} ==")
    print(f"{'test':<10} {'ticks':>5} {'result':<6} detail")
    for r in outcome.results:
        print(f"{r.name:<10} {r.ticks:>5} {'PASS' if r.passed else 'FAIL':<6} {r.detail}")
    print(f"-> safety_state={outcome.safety_state} first_fail={outcome.first_fail} "
          f"wdt_reset={outcome.watchdog_reset} wdt_feeds={outcome.wdt_feeds}")


# ---------------------------------------------------------------- 覆盖率
def fault_coverage() -> None:
    print("== 故障注入：诊断覆盖率（POST 能否发现）==")
    cases = [
        ("SRAM stuck-at bit", Faults(mem_stuck_bit=True), "memory"),
        ("config reg stuck-at bit", Faults(reg_stuck_bit=True), "registers"),
        ("ADC stuck code", Faults(adc_stuck_code=True), "adc"),
        ("ADC small INL drift", Faults(adc_inl_drift=True), None),
        ("loopback gain -12 dB", Faults(loopback_gain_drop=True), "loopback"),
        ("RF PLL no lock", Faults(pll_no_lock=True), "rf"),
        ("TX power low", Faults(tx_power_low=True), "rf"),
        ("antenna gain slow drift", Faults(antenna_gain_drift=True), None),
    ]
    detected = 0
    print(f"{'injected fault':<26} {'POST result':<12} {'detected by'}")
    for label, faults, expected in cases:
        out = run_post(Board(faults=faults))
        hit = out.first_fail
        ok = expected is not None and hit == expected
        detected += ok
        print(f"{label:<26} {'SAFE_STATE' if out.safety_state == 'SAFE_STATE' else out.safety_state:<12} "
              f"{hit or '-'} {'<-- expected' if ok else ''}")
    print(f"coverage = {detected}/{len(cases)} = {detected/len(cases)*100:.1f}% "
          f"(未覆盖项在 POST 之后只能靠周期自检/在线监控发现)")


def bist_pass_but_wrong() -> None:
    """BIST 全过，但天线增益慢掉 6 dB：功能指标已经劣化。"""
    print("== BIST pass != 功能正确（合成示例）==")
    snr_clean_db = 30.0
    gain_drop_db = 6.0
    snr_now_db = snr_clean_db - gain_drop_db
    # R_max 与 SNR^(1/4) 成正比（噪声受限近似）
    range_factor = 10 ** ((snr_now_db - snr_clean_db) / 40.0)
    print(f"POST: PASS (loopback/RF 都在门限内)")
    print(f"SNR {snr_clean_db:.1f} dB -> {snr_now_db:.1f} dB, "
          f"R_max 估计变为原来的 {range_factor:.3f} (约 -{(1-range_factor)*100:.1f}%)")


def main() -> None:
    show_post("正常上电 POST", run_post(Board()))
    print()
    show_post("故障分支：SRAM stuck-at",
          run_post(Board(faults=Faults(mem_stuck_bit=True))))
    print()
    show_post("故障分支：RF PLL 不锁",
          run_post(Board(faults=Faults(pll_no_lock=True))))
    print()
    print("== 看门狗：长测试期间不喂狗 ==")
    buggy = run_post(Board(), feed_watchdog=False)
    print(f"buggy : safety_state={buggy.safety_state} wdt_reset={buggy.watchdog_reset} "
          f"results_done={len(buggy.results)}")
    fixed = run_post(Board(), feed_watchdog=True)
    print(f"fixed : safety_state={fixed.safety_state} wdt_reset={fixed.watchdog_reset} "
          f"wdt_feeds={fixed.wdt_feeds}")
    print()
    fault_coverage()
    print()
    bist_pass_but_wrong()


if __name__ == "__main__":
    main()
