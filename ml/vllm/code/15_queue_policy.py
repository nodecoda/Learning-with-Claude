"""Ch 15 队列策略模拟：FCFS vs priority、abort 资源释放、缓存感知重排。

纯 Python，不加载模型、不启动 EngineCore。模型对象与队列语义尽量贴近
vLLM 0.35.0 的 `vllm/v1/core/sched/request_queue.py` 与 `scheduler.py`：

- FCFS：`deque`，按到达顺序 append/popleft（request_queue.py:76-101）。
- priority：`heapq`，按 `Request.__lt__` 排序：priority 小者优先，
  再按 arrival_time，再按 request_id（request.py:414-424）。
- 请求被 abort 时，`finish_requests` 会把它从 waiting/running 移除并调用
  `_free_request` -> `_free_blocks` -> `kv_cache_manager.free`（scheduler.py:3242-3371）。

运行：
  .scratch/vllm-env/bin/python ml/vllm/code/15_queue_policy.py
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field

BLOCK_SIZE = 16


# ---------------------------------------------------------------- 请求与队列
@dataclass
class SimRequest:
    req_id: str
    arrival: int
    priority: int
    prompt_tokens: int
    max_tokens: int
    seq: int = 0
    status: str = "NEW"  # NEW / WAITING / RUNNING / FINISHED / ABORTED
    num_output: int = 0
    blocks: int = 0
    admit_step: int | None = None
    finish_step: int | None = None

    def __lt__(self, other: "SimRequest") -> bool:
        """对应 vllm/v1/request.py:414-424 的 Request.__lt__。"""
        if self.priority != other.priority:
            return self.priority < other.priority
        if self.arrival != other.arrival:
            return self.arrival < other.arrival
        if self.req_id != other.req_id:
            return self.req_id < other.req_id
        return id(self) < id(other)

    def blocks_for_output(self, num_output: int) -> int:
        """KV 需要为已进入前向的 token 分配块。

        prefill 后 KV 覆盖 prompt，输出第 1 个 token 尚未回灌；
        之后每 decode 一个 token，前一个输出 token 的 KV 才落盘。
        因此 stored = prompt + max(num_output - 1, 0)。
        """
        stored = self.prompt_tokens + max(num_output - 1, 0)
        return (stored + BLOCK_SIZE - 1) // BLOCK_SIZE


class FCFSQueue:
    """对应 FCFSRequestQueue（request_queue.py:76-125）。"""

    def __init__(self) -> None:
        self._deque: deque[SimRequest] = deque()

    def add(self, req: SimRequest) -> None:
        self._deque.append(req)

    def pop(self) -> SimRequest:
        if not self._deque:
            raise IndexError("pop from empty queue")
        return self._deque.popleft()

    def peek(self) -> SimRequest:
        if not self._deque:
            raise IndexError("peek from an empty queue")
        return self._deque[0]

    def remove(self, req: SimRequest) -> None:
        self._deque.remove(req)

    def __len__(self) -> int:
        return len(self._deque)

    def __iter__(self):
        return iter(self._deque)


class PriorityQueue:
    """对应 PriorityRequestQueue（request_queue.py:132-198）。"""

    def __init__(self) -> None:
        self._heap: list[SimRequest] = []

    def add(self, req: SimRequest) -> None:
        heapq.heappush(self._heap, req)

    def pop(self) -> SimRequest:
        if not self._heap:
            raise IndexError("pop from empty heap")
        return heapq.heappop(self._heap)

    def peek(self) -> SimRequest:
        if not self._heap:
            raise IndexError("peek from empty heap")
        return self._heap[0]

    def remove(self, req: SimRequest) -> None:
        self._heap.remove(req)
        heapq.heapify(self._heap)

    def __len__(self) -> int:
        return len(self._heap)

    def __iter__(self):
        copy = self._heap[:]
        while copy:
            yield heapq.heappop(copy)


# ---------------------------------------------------------------- 服务器模拟
@dataclass
class SimResult:
    policy: str
    admit_order: list[str] = field(default_factory=list)
    finish_order: list[str] = field(default_factory=list)
    abort_order: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    steps_run: int = 0


class SimServer:
    """极简 V1 调度器：running 先占槽，waiting 按策略准入；KV 块容量硬上限。

    没有建模 chunked prefill、抢占与显存碎片；一次 prefill 处理整段 prompt。
    """

    def __init__(
        self,
        policy: str,
        max_num_active: int,
        block_capacity: int,
    ) -> None:
        assert policy in ("fcfs", "priority")
        self.policy = policy
        self.max_num_active = max_num_active
        self.block_capacity = block_capacity
        self.queue = FCFSQueue() if policy == "fcfs" else PriorityQueue()
        self.running: list[SimRequest] = []
        self.blocks_used = 0
        self.by_id: dict[str, SimRequest] = {}
        self.result = SimResult(policy=policy)

    # ---- 资源 ----
    def free_blocks(self, req: SimRequest) -> int:
        freed = req.blocks
        self.blocks_used -= freed
        req.blocks = 0
        return freed

    def _finish(self, req: SimRequest, step: int) -> None:
        req.status = "FINISHED"
        req.finish_step = step
        freed = self.free_blocks(req)
        self.result.finish_order.append(req.req_id)
        self.result.events.append(
            f"step {step:>2}: 完成 {req.req_id}，释放 {freed} blocks"
            f"（used={self.blocks_used}/{self.block_capacity}）"
        )

    # ---- 对外动作 ----
    def abort_request(self, req_id: str, step: int) -> bool:
        req = self.by_id.get(req_id)
        if req is None or req.status in ("FINISHED", "ABORTED"):
            # 对应 finish_requests 对未知/已结束 request_id 的跳过（scheduler.py:3277-3280）
            self.result.events.append(
                f"step {step:>2}: abort {req_id} -> 忽略（不存在或已结束）"
            )
            return False
        if req.status == "WAITING":
            self.queue.remove(req)
            req.status = "ABORTED"
            self.result.abort_order.append(req.req_id)
            self.result.events.append(f"step {step:>2}: abort {req_id}（在 waiting，无块可释放）")
            return True
        # RUNNING：从 running 移除并立即释放全部 KV 块
        self.running.remove(req)
        freed = self.free_blocks(req)
        req.status = "ABORTED"
        self.result.abort_order.append(req.req_id)
        self.result.events.append(
            f"step {step:>2}: abort {req_id}（在 running），释放 {freed} blocks"
            f"（used={self.blocks_used}/{self.block_capacity}）"
        )
        return True

    def run(
        self,
        requests: list[SimRequest],
        aborts_at: dict[int, list[str]] | None = None,
        max_steps: int = 200,
    ) -> SimResult:
        aborts_at = aborts_at or {}
        for i, req in enumerate(requests):
            req.seq = i
            self.by_id[req.req_id] = req
        arrivals: dict[int, list[SimRequest]] = {}
        for req in requests:
            arrivals.setdefault(req.arrival, []).append(req)

        last_block_key: tuple[str, int] | None = None
        for step in range(max_steps):
            self.result.steps_run = step
            # 0) 本 step 到达的请求入队
            for req in arrivals.get(step, []):
                req.status = "WAITING"
                self.queue.add(req)

            # 1) 处理中间到达的 abort（在 schedule 前生效）
            for req_id in aborts_at.get(step, []):
                self.abort_request(req_id, step)

            # 2) 准入 waiting：受 max_num_active 与 KV block 容量双重限制
            admitted: list[SimRequest] = []
            while self.queue and len(self.running) < self.max_num_active:
                head = self.queue.peek()
                need = head.blocks_for_output(1)  # prefill 后 KV = prompt tokens
                if self.blocks_used + need > self.block_capacity:
                    # 对应 scheduler.py:1540-1547：new_blocks is None -> break
                    key = (head.req_id, self.block_capacity - self.blocks_used)
                    if key != last_block_key:
                        self.result.events.append(
                            f"step {step:>2}: 队头 {head.req_id} 需要 {need} blocks，"
                            f"剩余 {key[1]}，队头阻塞"
                        )
                        last_block_key = key
                    break
                req = self.queue.pop()
                req.status = "RUNNING"
                req.admit_step = step
                req.num_output = 1  # prefill 结束采样第 1 个 token
                req.blocks = need
                self.blocks_used += need
                self.running.append(req)
                admitted.append(req)
                self.result.admit_order.append(req.req_id)
                self.result.events.append(
                    f"step {step:>2}: 准入 {req.req_id} (priority={req.priority},"
                    f" blocks={need}, used={self.blocks_used}/{self.block_capacity})"
                )

            # 3) decode 已在 running 的请求（不含本 step 刚准入的）
            newly_admitted = set(id(r) for r in admitted)
            for req in list(self.running):
                if id(req) in newly_admitted:
                    continue
                next_output = req.num_output + 1
                need = req.blocks_for_output(next_output) - req.blocks
                if need > 0:
                    if self.blocks_used + need > self.block_capacity:
                        # 本模拟不做抢占（Ch 14 的内容）；标记阻塞便于观察
                        self.result.events.append(
                            f"step {step:>2}: decode {req.req_id} 缺 {need} blocks，停止模拟"
                        )
                        return self.result
                    req.blocks += need
                    self.blocks_used += need
                req.num_output = next_output

            # 4) 检查完成（本 step 准入且 max_tokens==1 的也在这里结束）
            for req in list(self.running):
                if req.num_output >= req.max_tokens:
                    self.running.remove(req)
                    self._finish(req, step)

            if not self.running and not self.queue and step >= max(arrivals):
                break

        return self.result


# ---------------------------------------------------------------- 场景
def make_requests(specs: list[tuple[str, int, int, int, int]]) -> list[SimRequest]:
    return [
        SimRequest(req_id=rid, arrival=arr, priority=prio, prompt_tokens=p, max_tokens=m)
        for rid, arr, prio, p, m in specs
    ]


def print_result(title: str, res: SimResult) -> None:
    print(f"--- {title} ---")
    print("准入顺序:", " -> ".join(res.admit_order))
    print("完成顺序:", " -> ".join(res.finish_order))
    if res.abort_order:
        print("abort 顺序:", " -> ".join(res.abort_order))
    for line in res.events:
        print(" ", line)


def scenario_a_admission() -> None:
    """同一组请求，FCFS 与 priority 的准入/完成顺序差异。"""
    specs = [
        # id, arrival, priority, prompt, max_tokens
        ("A", 0, 5, 48, 6),
        ("B", 0, 1, 32, 4),
        ("C", 0, 3, 16, 8),
        ("D", 2, 0, 16, 4),
    ]
    print("=" * 72)
    print("A. 队列策略：FCFS vs priority（max_num_active=2, block_capacity=200）")
    print("请求: A(arr=0,prio=5,6 tok) B(arr=0,prio=1,4) C(arr=0,prio=3,8) D(arr=2,prio=0,4)")
    for policy in ("fcfs", "priority"):
        srv = SimServer(policy, max_num_active=2, block_capacity=200)
        res = srv.run(make_requests(specs))
        print_result(f"policy={policy}", res)
        print()


def scenario_b_non_preemptive() -> None:
    """priority 只影响 waiting 准入，不抢占已经 RUNNING 的低优先级请求。"""
    print("=" * 72)
    print("B. priority 不是抢占式：已有 RUNNING 请求不会被后来高优先级挤掉")
    specs = [
        ("L", 0, 10, 16, 6),  # 低优先级（数值大），先到并进入 running
        ("H", 1, 0, 16, 2),   # 高优先级（数值小），step 1 到达
    ]
    srv = SimServer("priority", max_num_active=1, block_capacity=200)
    res = srv.run(make_requests(specs))
    print_result("max_num_active=1, policy=priority", res)
    print()


def scenario_c_abort() -> None:
    """abort 立即释放 running 槽位 + KV blocks；对照不 abort 的等待时间。"""
    print("=" * 72)
    print("C. abort 释放资源：block_capacity=12 时 R4 要等 R1-R3 释放 4 个块")
    specs = [
        ("R1", 0, 0, 48, 16),
        ("R2", 0, 0, 48, 16),
        ("R3", 0, 0, 48, 16),
        ("R4", 0, 0, 64, 1),
    ]
    srv_no_abort = SimServer("fcfs", max_num_active=4, block_capacity=12)
    res_no_abort = srv_no_abort.run(make_requests(specs))
    print_result("不 abort", res_no_abort)
    print()

    srv_abort = SimServer("fcfs", max_num_active=4, block_capacity=12)
    res_abort = srv_abort.run(
        make_requests(specs),
        aborts_at={5: ["R1", "R1", "NOPE"]},  # 同 step 重复 abort + 未知 ID
    )
    print_result("step 5 abort R1（并重复 abort R1、abort 未知 ID）", res_abort)
    # 已经完成的请求再 abort 是 no-op
    srv_abort.abort_request("R4", step=6)
    print(" ", srv_abort.result.events[-1])
    r4 = srv_abort.by_id["R4"]
    print(f"R4: admit_step={r4.admit_step}, finish_step={r4.finish_step}")
    print()


def scenario_d_cache_aware_reorder() -> None:
    """对应 scheduler.py:2934-2971 的 _reorder_waiting_by_cached_prefix。"""
    print("=" * 72)
    print("D. 缓存感知准入重排（仅 FCFS + 前缀缓存；窗口内按命中长度降序）")

    # (req_id, cached_tokens, eligible)
    waiting = [
        ("q1", 0, True),
        ("q2", 32, True),
        ("q3", 16, True),
        ("q4", 0, False),  # 已部分计算/阻塞状态，不参与重排
        ("q5", 48, True),
    ]
    window = 5
    threshold = 0.5

    def reorder(queue, usage, window):
        if len(queue) < 2 or usage < threshold:
            return list(queue)
        head = queue[:window]
        slots = [i for i, (_, _, ok) in enumerate(head) if ok]
        if len(slots) < 2:
            return list(queue)
        order = sorted(slots, key=lambda i: (-head[i][1], i))
        reordered = list(head)
        for slot, source in zip(slots, order):
            reordered[slot] = head[source]
        return reordered + queue[window:]

    print("原始 waiting:", [r[0] for r in waiting])
    print("usage=0.80, window=5:", [r[0] for r in reorder(waiting, 0.80, window)])
    print("usage=0.40 < threshold=0.5:", [r[0] for r in reorder(waiting, 0.40, window)])
    print("window=0（默认关闭）:", [r[0] for r in reorder(waiting, 0.80, 0)])
    print("说明: q4 处于 blocked/部分计算状态，位置固定在 index 3，不被越过。")
    print()


def scenario_e_deliberate_errors() -> None:
    """故意改错看真实异常：缺少 __lt__ 的请求进 heap；空队列 peek。"""
    print("=" * 72)
    print("E. 故意改错：真实异常输出")

    class NoOrderRequest:
        def __init__(self, req_id: str):
            self.req_id = req_id

    # 错误 1：PriorityRequestQueue 直接 heapq.heappush(Request)；若对象没有 __lt__
    # Python 在第二次 push 比较时会抛 TypeError。
    heap: list[NoOrderRequest] = []
    try:
        heapq.heappush(heap, NoOrderRequest("a"))
        heapq.heappush(heap, NoOrderRequest("b"))
    except TypeError as exc:
        print(f"  TypeError: {exc}")

    # 错误 2：空 FCFS 队列 peek，对应 request_queue.py:108-109
    q = FCFSQueue()
    try:
        q.peek()
    except IndexError as exc:
        print(f"  IndexError: {exc}")


def main() -> None:
    scenario_a_admission()
    scenario_b_non_preemptive()
    scenario_c_abort()
    scenario_d_cache_aware_reorder()
    scenario_e_deliberate_errors()
    print("=" * 72)
    print("done")


if __name__ == "__main__":
    main()
