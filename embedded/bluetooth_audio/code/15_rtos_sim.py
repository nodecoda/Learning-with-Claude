#!/usr/bin/env python3
"""Ch 15/31：优先级抢占与优先级反转（有/无优先级继承）时间线。"""
from __future__ import annotations


def timeline(priority_inheritance: bool) -> tuple[str, int]:
    # t=0 L 持锁运行到 t=10；t=2 M 抢占；t=4 H 到达并等待 L 的锁
    # 无 PI：M 抢占 L，直到 t=24；L 跑 24..30 释放；H 30..32 才执行
    # 有 PI：H 阻塞后 L 继承 H 优先级，抢占 M；L 10..? 继续...
    if not priority_inheritance:
        return "L[0-2] M[2-24] L[24-30] H[30-32] M[32-52]", 28
    # 有 PI：t=0..10 L 持锁（t=2..4 M 曾短暂运行，t=4 H 到达后 L 提到 H 优先级）
    return "L[0-2] M[2-4] L[4-10, acquires PI] H[10-12] M[12-32]", 8


def main() -> None:
    bad, lat_bad = timeline(False)
    good, lat_good = timeline(True)
    print("no PI :", bad)
    print(f"        H 到达->完成 = {lat_bad} ms (t=4 -> t=32)")
    print("with PI:", good)
    print(f"        H 到达->完成 = {lat_good} ms (t=4 -> t=12，继承后 L 先释放锁)")
    print("RTOS rules: ISR 不做阻塞/长拷贝；互斥量用带优先级继承的 mutex；队列/信号量不动态分配；栈按最坏调用链+中断帧留余量")


if __name__ == "__main__":
    main()
