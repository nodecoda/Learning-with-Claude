#!/usr/bin/env python3
"""Ch 21：superloop vs RTOS、任务优先级、优先级反转、队列、看门狗喂狗、
sleep/wake 与栈高水位（确定性仿真，不依赖真实 RTOS）。

所有时间/电流/栈帧大小都是教学假设；换 MCU/RTOS 后替换为实测值。
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass

TASKS = [  # (任务, 优先级, 单次 WCET us, 周期 ms)
    ("pd_goodcrc", 1, 12, 1),
    ("adc_dma", 2, 60, 1),
    ("power_ctrl", 3, 200, 1),
    ("comms", 4, 500, 10),
    ("ui_log", 5, 2000, 100),
]


def superloop_vs_rtos() -> None:
    print("== 1. Superloop vs RTOS：GoodCRC 响应延迟 ==")
    total = sum(wcet for _, _, wcet, _ in TASKS)
    print(f"任务表: {[(n, f'p{p}', f'{w}us') for n, p, w, _ in TASKS]}")
    print(f"superloop 一轮 WCET 总和={total}us；PD 任务最坏等待≈{total}us "
          f"(平均≈{total // 2}us)")
    print(f"RTOS 抢占：同优先级/更高优先级到达时立即抢占，PD 延迟≈{TASKS[0][2]}us")
    print("教学窗口 30us（GoodCRC 级）: superloop 无法满足，RTOS 也需要把长任务拆小并控 ISR")
    print(f"改进：把 ui_log 2000us 拆成 10x200us 或用 DMA/UART 中断分批；"
          f"superloop 仅在拆分后仍可能错过 {total // 2}us 级事件")


@dataclass
class RTTask:
    name: str
    prio: int
    arrival: int
    remaining: int
    needs_mutex: bool = False
    holds_mutex: bool = False
    blocked: bool = False
    done: bool = False
    boost: int | None = None


def inversion_run(inherit: bool) -> tuple[list[str], int]:
    tasks = [RTTask("L(p5)", 5, 0, 3, holds_mutex=True),
             RTTask("H(p1)", 1, 1, 1, needs_mutex=True),
             RTTask("M(p3)", 3, 1, 4)]
    holder: RTTask | None = None
    trace: list[str] = []
    h_finish = None
    for t in range(12):
        for task in tasks:
            if task.arrival == t:
                task.blocked = False
        high = next((x for x in tasks if x.needs_mutex and not x.done), None)
        if high and high.arrival <= t and holder is not None and holder is not high:
            high.blocked = True
            if inherit:
                holder.boost = high.prio
        elig = [x for x in tasks if x.arrival <= t and not x.done and not x.blocked]
        if not elig:
            trace.append("-")
            continue
        elig.sort(key=lambda x: (x.boost if x.boost is not None else x.prio, x.name))
        cur = elig[0]
        trace.append(cur.name)
        cur.remaining -= 1
        if cur.holds_mutex and holder is None:
            holder = cur
        if cur.remaining == 0:
            cur.done = True
            if cur is high:
                h_finish = t
            if cur.holds_mutex:
                holder = None
                if high:
                    high.blocked = False
            cur.boost = None
        if all(x.done for x in tasks):
            break
    return trace, (h_finish - 1 + 1) if h_finish is not None else -1


def priority_inversion() -> None:
    print("\n== 2. 优先级反转：L 持 I2C 锁，H 等锁，M 抢占 CPU ==")
    for inherit in (False, True):
        trace, latency = inversion_run(inherit)
        print(f"inherit={str(inherit):<5} 时间线(每 tick 运行任务)={trace} "
              f"H 延迟={latency} ticks")
    print("无继承：H 等 L，L 被 M 抢占 -> H 延迟 6 ticks；有优先级继承：L 临时提升到 H 的"
          "优先级 -> H 只需 2 ticks。真实 RTOS 用 mutex priority inheritance；ISR 内禁止拿 mutex。")


def queue_demo() -> None:
    print("\n== 3. 定长队列：ISR 生产 vs 任务消费 ==")
    for cap in (4, 8):
        q: deque[int] = deque()
        dropped, depth_log = 0, []
        for t in range(6):
            for msg in range(3):          # 每 tick 3 条事件（如 PD RX + 状态）
                if len(q) >= cap:
                    dropped += 1
                else:
                    q.append(t * 10 + msg)
            for _ in range(2):            # 任务每 tick 消费 2 条
                if q:
                    q.popleft()
            depth_log.append(len(q))
        print(f"cap={cap} 深度轨迹={depth_log} dropped={dropped} "
              f"结论={'修复：增大队列/合并事件' if dropped else '可吸收突发'}")
    print("队列满时必须显式计数/合并（例如 alert 事件合并为 1 bit），不能静默覆盖。")


def watchdog_demo() -> None:
    print("\n== 4. 看门狗：独立任务喂狗 vs 被长任务饿死 ==")
    window_ms, timeout_ms = 20, 100
    last = 0
    for t in (50, 100, 150, 260, 310):
        gap = t - last
        if gap >= timeout_ms:
            print(f"  t={t:3d}ms gap={gap}ms >= timeout {timeout_ms}ms -> RESET")
            break
        if gap <= window_ms:
            print(f"  t={t:3d}ms gap={gap}ms <= window {window_ms}ms -> RESET(过早)")
            break
        print(f"  t={t:3d}ms gap={gap}ms -> feed OK")
        last = t
    print("因此看门狗刷新应放在独立最高/次高优先级任务（或由定时器/窗口外设），"
          "并由运行态检查表确认各任务心跳都在推进。")


def sleep_wake_demo() -> None:
    print("\n== 5. Sleep / Wake：低功耗与唤醒延迟 ==")
    modes = [("RUN", 12.0, "0us"), ("SLEEP(WFI)", 3.0, "2us"),
             ("STOP", 0.8, "10us"), ("STANDBY", 0.015, "1ms")]
    for name, ma, wake in modes:
        print(f"  {name:<10} {ma:>6.3f}mA  wake_latency={wake}")
    avg_ma = 0.20 * 12.0 + 0.80 * 0.8
    print(f"占空比 20% RUN + 80% STOP -> 平均 {avg_ma:.2f}mA（纯 RUN 12mA，"
          f"静态功耗降 {12.0 / avg_ma:.1f}x）")
    print("注意：CC attach / VBUS / ADC 过流比较器唤醒需在 STOP 下保持；"
          "唤醒后 100ms tCCDebounce 内完成去抖，GoodCRC 路径不能被低功耗延迟拖慢。")


def stack_high_water() -> None:
    print("\n== 6. 栈高水位（颜料法 0xA5）==")
    stack_size = 1024
    stack = bytearray([0xA5]) * stack_size
    frames = [("main", 48), ("pd_task", 96), ("protocol_send", 128),
              ("crc32_loop", 64), ("isr_nested", 72)]
    depth = 0
    for name, size in frames:
        stack[depth:depth + size] = bytes([0x5A]) * size
        depth += size
        print(f"  call {name:<14} frame={size:>3}B SP_depth={depth:>3}B")
    # 模拟返回：只保留高水位记录，然后检查未用区域是否仍为 0xA5
    used = depth
    untouched = stack.count(0xA5)
    print(f"峰值使用={used}B 剩余={stack_size - used}B "
          f"({(stack_size - used) / stack_size * 100:.0f}%) 未涂改字节={untouched}B")
    print(f"安全规则：高水位应保留 >=20% 余量（本栈需 <= {int(stack_size * 0.8)}B）；"
          f"若再嵌套 1 层 ISR 72B -> {used + 72}B，仍 OK；多核/回调需单独算。")


def main() -> None:
    superloop_vs_rtos()
    priority_inversion()
    queue_demo()
    watchdog_demo()
    sleep_wake_demo()
    stack_high_water()


if __name__ == "__main__":
    main()
