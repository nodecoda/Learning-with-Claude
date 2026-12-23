#!/usr/bin/env python3
"""Ch 31：共享计数 lost update、缓冲区覆盖、ISR 标志与音频 underrun 的确定性复现。"""
from __future__ import annotations


class InterleavingCounter:
    def __init__(self) -> None:
        self.value = 0

    def read(self) -> int:
        return self.value

    def write(self, v: int) -> None:
        self.value = v


def lost_update() -> tuple[int, int]:
    c = InterleavingCounter()
    # 两个任务都读 0，然后各自写回 +1；顺序由调度器注入
    a = c.read()
    b = c.read()
    c.write(a + 1)
    c.write(b + 1)
    return c.value, 2


def atomic_increment() -> tuple[int, int]:
    c = InterleavingCounter()
    # 临界区/原子 RMW：读-改-写不可分割
    a = c.read()
    c.write(a + 1)
    b = c.read()
    c.write(b + 1)
    return c.value, 2


def audio_underrun(buffer_frames: int, consumption_frames: int) -> int:
    return max(0, consumption_frames - buffer_frames)


def main() -> None:
    lost, expected = lost_update()
    fixed, _ = atomic_increment()
    print(f"race: expected={expected} actual={lost} lost={expected-lost}")
    print(f"fixed: expected={expected} actual={fixed} lost={expected-fixed}")
    print(f"audio underrun: buffer=3 frames consume=5 -> {audio_underrun(3, 5)} frames dropped/glitch")
    print("bug patterns:")
    print("  1) ISR 与主循环共享变量未 volatile/未关中断 -> 编译器缓存或撕裂；用临界区/原子/队列")
    print("  2) 栈溢出/HardFault -> 先看 CFSR/BFAR/栈帧，再量 map 栈余量")
    print("  3) DMA/cache 一致性 -> M7 上 DMA 缓冲要对齐、clean/invalidate、屏障")
    print("  4) I2C 死锁/音频 pop -> 总线互斥、超时重试、先 mute 再切路由")
    print("  5) BLE 断连 -> 查 supervision timeout、连接参数、2.4GHz 干扰/天线、看门狗复位")


if __name__ == "__main__":
    main()
