#!/usr/bin/env python3
"""Ch 15 离散事件/逐 tick 调度模拟：RMS、优先级反转、抖动、看门狗。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Task:
    name: str
    period: int          # ms
    wcet: int            # ms
    priority: int        # 数字越大优先级越高（仅本模拟约定）
    deadline: int = 0

    def __post_init__(self):
        if self.deadline == 0:
            self.deadline = self.period

    @property
    def utilization(self) -> float:
        return self.wcet / self.period


@dataclass
class Job:
    task: Task
    release: int
    remaining: int
    finish: int | None = None
    missed: bool = False


def rms_priorities(tasks: list[Task]) -> list[Task]:
    """Rate-Monotonic：周期越短优先级越高；返回带 priority 的副本。"""
    n = len(tasks)
    order = sorted(range(n), key=lambda i: tasks[i].period)
    for rank, i in enumerate(order):
        tasks[i].priority = n - rank   # 最大 priority 给最短周期
    return tasks


def simulate_fp(tasks: list[Task]) -> dict:
    horizon = math.lcm(*(t.period for t in tasks))
    # 只统计 [0, horizon) 内释放的 job，再仿真到 2*horizon 让尾部的 job 跑完
    end = horizon * 2
    queues: list[list[Job]] = [[] for _ in tasks]
    released: list[list[Job]] = [[] for _ in tasks]
    for t in range(end):
        for i, task in enumerate(tasks):
            if t % task.period == 0 and t < horizon:
                job = Job(task=task, release=t, remaining=task.wcet)
                queues[i].append(job)
                released[i].append(job)
        # 超期检查（只看 release < horizon 的 job）
        for i in range(len(tasks)):
            for j in queues[i]:
                if j.remaining > 0 and t >= j.release + j.task.deadline and not j.missed:
                    j.missed = True
        # 选择最高优先级且有就绪 job 的任务
        ready = [i for i in range(len(tasks)) if queues[i]]
        if ready:
            i = max(ready, key=lambda k: tasks[k].priority)
            job = queues[i][0]
            job.remaining -= 1
            if job.remaining == 0:
                job.finish = t + 1
                queues[i].pop(0)
    return {"horizon": horizon, "released": released, "end": end}


def response_time_analysis(tasks: list[Task]) -> list[tuple[Task, int | None]]:
    """固定优先级抢占式调度的精确响应时间分析（deadline = period）。"""
    order = sorted(tasks, key=lambda x: -x.priority)  # 高 -> 低
    result = []
    for idx, task in enumerate(order):
        higher = order[:idx]
        r = task.wcet
        while True:
            nxt = task.wcet + sum(math.ceil(r / h.period) * h.wcet for h in higher)
            if nxt == r:
                break
            if nxt > task.deadline or nxt > 10000:
                r = nxt
                break
            r = nxt
        result.append((task, r if r <= task.deadline else None))
    return result


def show_task_set(title: str, specs: list[tuple[str, int, int]]) -> None:
    tasks = [Task(name, period, wcet, 0) for name, period, wcet in specs]
    rms_priorities(tasks)
    sim = simulate_fp(tasks)
    n = len(tasks)
    u_total = sum(t.utilization for t in tasks)
    bound = n * (2 ** (1 / n) - 1)
    print(f"\n== {title} ==")
    print(f"hyperperiod={sim['horizon']} ms, n={n}, U={u_total:.3f}, "
          f"RM bound={bound:.3f}, U<=bound: {u_total <= bound + 1e-12}")
    print("task      T    C  D  prio    U   jobs  min  avg  max  jitter misses")
    for i, task in enumerate(tasks):
        jobs = sim["released"][i]
        done = [j for j in jobs if j.finish is not None]
        resps = [j.finish - j.release for j in done]
        misses = sum(j.missed for j in jobs)
        lo = min(resps) if resps else 0
        hi = max(resps) if resps else 0
        avg = sum(resps) / len(resps) if resps else 0.0
        print(f"{task.name:<8} {task.period:>4} {task.wcet:>4} {task.deadline:>2} "
              f"{task.priority:>4}  {task.utilization:.3f} {len(jobs):>5} "
              f"{lo:>4} {avg:>4.1f} {hi:>4} {hi-lo:>5} {misses:>5}")
    print("exact RTA:")
    for task, r in response_time_analysis(tasks):
        verdict = f"R={r} <= D={task.deadline}" if r is not None else "MISS (R > D)"
        print(f"  {task.name:<8} {verdict}")


def simulate_inversion(inheritance: bool) -> tuple[list[str], int]:
    """L 持锁(prio 1) -> M(prio 2) 抢占 -> H(prio 3) 等锁。
    返回 timeline 字符列表与 H 从 release 到完成的响应时间。"""
    L_rem, M_rem, H_rem = 6, 10, 2
    L_holds_lock = True
    H_done_at = None
    timeline: list[str] = []
    t = 0
    while (L_rem or M_rem or H_rem) and t < 100:
        L_ready = L_rem > 0
        M_ready = M_rem > 0 and t >= 1
        H_arrived = t >= 2
        H_ready = H_arrived and H_rem > 0 and not L_holds_lock

        # 优先级继承：H 阻塞在 L 持有的锁上时，L 临时提升到 H 的优先级
        eff_L = 3 if (inheritance and H_arrived and L_holds_lock) else 1
        candidates = []
        if L_ready:
            candidates.append((eff_L, "L"))
        if M_ready:
            candidates.append((2, "M"))
        if H_ready:
            candidates.append((3, "H"))
        if not candidates:
            timeline.append(".")
        else:
            _, who = max(candidates)
            timeline.append(who)
            if who == "L":
                L_rem -= 1
                if L_rem == 0:
                    L_holds_lock = False
            elif who == "M":
                M_rem -= 1
            else:
                H_rem -= 1
                if H_rem == 0:
                    H_done_at = t + 1
        t += 1
    return timeline, (H_done_at - 2 if H_done_at is not None else -1)


def gantt(chars: list[str]) -> str:
    out = []
    for i, c in enumerate(chars):
        if i % 10 == 0:
            out.append("|")
        out.append(c)
    return "".join(out)


def show_inversion() -> None:
    print("\n== priority inversion: L holds lock, M preempts, H waits ==")
    for inh in (False, True):
        tl, resp = simulate_inversion(inh)
        label = "priority inheritance ON " if inh else "priority inheritance OFF"
        print(f"{label}: H response={resp:>2} ms")
        print(f"  {gantt(tl)}")
    print("  L=low, M=medium, H=high; digits/ticks are 1 ms steps")


def show_watchdog() -> None:
    print("\n== watchdog: kicked by a low-priority task vs a monitor task ==")
    wdt_timeout = 100
    # 场景 A：kick 任务 prio 1 被 prio 5 的忙任务饿住 150 ms
    hog_end = 150
    kick_at = 20
    if kick_at < hog_end:
        print(f"low-prio kick scheduled at {kick_at} ms, CPU hogged until {hog_end} ms")
        print(f"  -> no kick before {wdt_timeout} ms; watchdog resets at {wdt_timeout} ms")
    # 场景 B：高优先级 monitor 任务每 20 ms 检查心跳，心跳超时 80 ms
    hb_timeout = 80
    last_hb = 0
    reset_at = None
    for t in range(20, 200, 20):
        age = t - last_hb
        if age >= hb_timeout:
            reset_at = t
            break
    print(f"high-prio monitor checks every 20 ms, heartbeat timeout={hb_timeout} ms")
    print(f"  -> heartbeat last updated at 0 ms; monitor stops kicking at {reset_at} ms")
    print(f"  -> watchdog reset at {wdt_timeout} ms (bounded detection)")


def show_tickless() -> None:
    print("\n== ticker vs tickless (1 s window) ==")
    hz = 1000
    print(f"periodic tick @ {hz} Hz: {hz} timer interrupts/s")
    events = [10, 20, 30, 1000]
    print(f"tickless with next events at {events[:-1]} ms: "
          f"{len(events)} wakeups/s (last one wraps to 1000 ms)")


if __name__ == "__main__":
    show_task_set("Set A: schedulable radar tasks", [("chirp", 10, 2), ("frame", 20, 3), ("can", 40, 6)])
    show_task_set("Set B: low U, non-zero jitter", [("chirp", 10, 1), ("frame", 15, 1), ("can", 25, 1)])
    show_task_set("Set C: U<1 but non-harmonic deadline miss", [("chirp", 6, 2), ("frame", 8, 2), ("can", 10, 3)])
    show_inversion()
    show_watchdog()
    show_tickless()
