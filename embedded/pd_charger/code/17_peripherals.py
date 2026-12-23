#!/usr/bin/env python3
"""Ch 17：SysTick / PWM / ADC / DMA / 中断优先级 / 环形缓冲 / tick 抖动仿真。

所有数值是教学假设：换 MCU 时把 timer_clk、ADC 时钟、分流器与增益替换成
数据手册参数即可复算。目标是把"为什么这样配"量化，而不是背寄存器。
"""
from __future__ import annotations

import math


def systick_table() -> None:
    print("== 1. SysTick 重装值（24-bit LOAD 最大 0xFFFFFF=%d）==" % 0xFFFFFF)
    for cpu_hz in (64_000_000, 120_000_000, 170_000_000):
        for tick_hz in (1_000, 10_000):
            reload = cpu_hz // tick_hz - 1
            period_us = (reload + 1) / cpu_hz * 1e6
            print(f"CPU={cpu_hz / 1e6:5.0f}MHz tick={tick_hz:>6}Hz LOAD={reload:>9} "
                  f"fits24={reload <= 0xFFFFFF} 实际周期={period_us:7.3f}us")
    print("提醒：LOAD 越大定时越长；需要 >~16ms@170MHz 时改用定时器或分频计数。")


def pwm_resolution_table() -> None:
    print("\n== 2. PWM 频率与占空比分辨率（timer_clk=170MHz，边沿对齐）==")
    clk = 170_000_000
    print(f"{'f_pwm':>8}{'周期计数':>12}{'分辨率bit':>12}{'占空比步进':>14}  "
          f"可分辨20mV@20V?")
    for f_khz in (100, 150, 200, 300, 500):
        counts = clk / (f_khz * 1000)
        bits = math.log2(counts)
        step_pct = 100.0 / counts
        print(f"{f_khz:>6}kHz{counts:>12.1f}{bits:>12.2f}{step_pct:>13.3f}%  "
              f"{'是' if step_pct <= 0.1 else '否'}")
    print("300kHz（PD 电源常见）/170MHz 只有 566 计数 -> 9.15bit，占空步进 0.176%，"
          "低于 0.1% 的 PPS 20mV 调节需求。")
    print("对策：降 f_pwm、提高 timer 时钟或专用高分辨率定时器；中心对齐降低纹波，"
          "但计数减半、分辨率不增加。")


def adc_and_dma() -> None:
    print("\n== 3. ADC 电流采样与 DMA 节奏 ==")
    vref, bits, shunt_ohm, gain = 3.3, 12, 0.010, 50.0
    codes = 1 << bits
    lsb_ma = vref / codes / (shunt_ohm * gain) * 1000.0
    full_scale_ma = vref / (shunt_ohm * gain) * 1000.0
    print(f"Vref={vref}V {bits}bit 分流器={shunt_ohm * 1000:.0f}mΩ 增益={gain:.0f}x")
    print(f"LSB={vref / codes * 1e6:.1f}uV -> {lsb_ma:.2f}mA；满量程≈{full_scale_ma:.0f}mA")
    for ma in (500, 1500, 3250, 5000):
        v = ma / 1000.0 * shunt_ohm * gain
        code = min(codes - 1, int(v / vref * codes))
        print(f"  I={ma:>4}mA -> {v:6.3f}V -> code={code:>4} 反算={code * lsb_ma / 1000:.3f}A")
    adc_clk, cycles = 42_000_000, 15 + 12.5
    conv_us = cycles / adc_clk * 1e6
    pwm_period_us = 1e6 / 300_000
    print(f"ADC clk={adc_clk / 1e6:.0f}MHz，{cycles:.1f} cycles/次 -> {conv_us:.3f}us/次")
    print(f"300kHz PWM 周期={pwm_period_us:.3f}us，每周期采 2 次间隔={pwm_period_us / 2:.3f}us；"
          f"单次 {conv_us:.3f}us 足够，4x 过采样后约 {conv_us * 4:.3f}us")
    dma_buf = 4 * 8
    print(f"DMA 环形缓冲：4 通道 × 8 = {dma_buf} 个半字({dma_buf * 2}B)，"
          f"半满中断在 {dma_buf // 2} 个转换后触发")


class RingBuffer:
    def __init__(self, capacity: int):
        if capacity <= 0 or capacity & (capacity - 1):
            raise ValueError("capacity 必须是 2 的幂")
        self.mask = capacity - 1
        self.buf = [0] * capacity
        self.head = self.tail = self.count = self.overruns = 0

    def push(self, value: int) -> None:
        if self.count == len(self.buf):
            self.overruns += 1
            self.tail = (self.tail + 1) & self.mask  # 丢弃最旧样本
            self.count -= 1
        self.buf[self.head] = value
        self.head = (self.head + 1) & self.mask
        self.count += 1

    def pop(self) -> int | None:
        if self.count == 0:
            return None
        value = self.buf[self.tail]
        self.tail = (self.tail + 1) & self.mask
        self.count -= 1
        return value


def ring_buffer_demo() -> None:
    print("\n== 4. 环形缓冲：4kHz 生产 vs 3kHz 消费 ==")
    for cap in (8, 16):
        rb = RingBuffer(cap)
        occupancy = []
        for tick in range(1, 9):
            for sample in range(4):          # 1ms 内 4 个 ADC 样本
                rb.push(tick * 100 + sample)
            for _ in range(3):               # 1ms 消费 3 个
                rb.pop()
            occupancy.append(rb.count)
        verdict = "需加大缓冲/降采样" if rb.overruns else "可吸收突发与抖动"
        print(f"cap={cap:>2} 占用轨迹={occupancy} overruns={rb.overruns} 结论={verdict}")


def simulate_irq(events: list[tuple[int, int, int, str]]) -> None:
    """events: (到达us, 优先级值(越小越高), 执行us, 名称)。"""
    events = sorted(events)
    ready: list[list] = []
    current: list | None = None
    i, now = 0, 0
    print("优先级数值越小越高；同优先级不抢占：")
    while i < len(events) or ready or current:
        if current is None:
            if not ready:
                now = events[i][0]
                _, p, dur, name = events[i]
                i += 1
                ready.append([p, dur, name])
            ready.sort(key=lambda x: x[0])
            p, rem, name = ready.pop(0)
            current = [p, rem, name]
            print(f"  t={now:>3}us start   {name:<8} p={p}")
        if i < len(events) and events[i][0] <= now + current[1]:
            current[1] -= events[i][0] - now
            now = events[i][0]
            _, p, dur, name = events[i]
            i += 1
            ready.append([p, dur, name])
            if p < current[0]:
                print(f"  t={now:>3}us preempt {current[2]} <- {name} p={p}")
                ready.append([current[0], current[1], current[2]])
                current = None
            else:
                print(f"  t={now:>3}us pending {name} p={p}（不抢占 {current[2]}）")
        else:
            now += current[1]
            print(f"  t={now:>3}us end     {current[2]}")
            current = None


def irq_demo() -> None:
    print("\n== 5. NVIC 抢占仿真（普通 UART 不能挡住 GoodCRC 时限）==")
    simulate_irq([
        (0, 15, 20, "SysTick"), (5, 2, 15, "ADC"), (10, 1, 5, "DMA"),
        (38, 3, 30, "TCPC_I2C"), (50, 4, 10, "PWM"), (55, 6, 8, "UART"),
    ])
    print("配置建议：DMA/ADC/PWM 高优先级；TCPC I2C 次之；UART/日志最低。"
          "长临界区会直接拉长 GoodCRC 响应。")


def tick_jitter_demo() -> None:
    print("\n== 6. SysTick 抖动与漂移 ==")
    nominal_us = 1000.0
    latencies = [1, 2, 1, 4, 2, 3, 1, 2, 5, 2]  # ISR 进入延迟样本(us)
    intervals = [nominal_us + latencies[k] - latencies[k - 1]
                 for k in range(1, len(latencies))]
    jitter = [x - nominal_us for x in intervals]
    mean = sum(jitter) / len(jitter)
    rms = math.sqrt(sum(j * j for j in jitter) / len(jitter))
    print(f"名义周期={nominal_us:.0f}us 捕获区间={intervals}")
    print(f"抖动(us)={jitter} mean={mean:.2f} max|j|={max(abs(j) for j in jitter):.0f} "
          f"rms={rms:.2f}")
    for label, ppm in (("HSE +20ppm", 20), ("LSI 32kHz ±1%", 10_000)):
        print(f"{label:<16} -> 1 小时漂移 {3_600_000 * ppm / 1_000_000:8.1f}ms")
    print("结论：SysTick 应由晶振驱动，PD 协议计时按 ms 级有充足裕量；"
          "但日志/UART 长 ISR 会造成 tick 抖动，影响 1us 级采样同步。")


def main() -> None:
    systick_table()
    pwm_resolution_table()
    adc_and_dma()
    ring_buffer_demo()
    irq_demo()
    tick_jitter_demo()


if __name__ == "__main__":
    main()
