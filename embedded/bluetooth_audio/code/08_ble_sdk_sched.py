#!/usr/bin/env python3
"""Ch 08/28：SDK 事件循环、延迟回调与协作式调度模拟。"""
from __future__ import annotations

import heapq
import re
from dataclasses import dataclass, field


@dataclass(order=True)
class Event:
    due_ms: int
    seq: int
    name: str = field(compare=False)
    duration_ms: int = field(compare=False, default=1)


class EventLoop:
    def __init__(self) -> None:
        self.now = 0
        self._q: list[Event] = []
        self._seq = 0
        self.log: list[str] = []

    def post(self, due_ms: int, name: str, duration_ms: int = 1) -> None:
        if due_ms < self.now:
            due_ms = self.now
        self._seq += 1
        heapq.heappush(self._q, Event(due_ms, self._seq, name, duration_ms))

    def run_until(self, end_ms: int) -> None:
        while self._q and self._q[0].due_ms <= end_ms:
            ev = heapq.heappop(self._q)
            if ev.due_ms > self.now:
                self.now = ev.due_ms
            start = self.now
            # 阻塞型回调：整个 duration 期间别的任务都动不了
            self.now += ev.duration_ms
            self.log.append(f"t={start:>4} {ev.name:<18} dur={ev.duration_ms}ms end={self.now}")


def deferred_version() -> tuple[list[str], int]:
    loop = EventLoop()
    loop.post(0, "radio_irq_short", 1)
    loop.post(1, "audio_frame_due", 1)
    loop.post(1, "deferred_adv_process", 1)
    loop.post(3, "sensor_poll", 1)
    loop.run_until(20)
    return loop.log, 0


def blocking_version() -> tuple[list[str], int]:
    loop = EventLoop()
    loop.post(0, "radio_irq_long_work", 6)
    loop.post(1, "audio_frame_due", 1)
    loop.post(3, "sensor_poll", 1)
    loop.run_until(20)
    # 统计 audio_frame 从到期到执行前的延迟
    audio_line = next(line for line in loop.log if "audio_frame_due" in line)
    start = int(re.search(r"t=\s*(\d+)", audio_line).group(1))
    return loop.log, start - 1


def main() -> None:
    good, _ = deferred_version()
    bad, late = blocking_version()
    print("== deferred (ISR 只置标志，重活交给调度器) ==")
    for line in good:
        print(line)
    print("== blocking (ISR/回调里做长活) ==")
    for line in bad:
        print(line)
    print(f"audio_late_ms={late} (到期 t=1, 实际执行 t={late + 1})")
    print("rule=ISR/radio callback <= 几十 us；重活 defer；audio 20ms 周期要留 jitter 预算")


if __name__ == "__main__":
    main()
