# 练习 C — mini-vLLM 调度器

> **目标**：实现一个 `MiniScheduler`，用 token 预算（token budget）驱动 running/waiting 请求，支持分块预填充（chunked prefill）、`max_num_seqs`、FCFS/priority 队列、重算（recompute）式抢占（preemption）与中止（abort），并输出每个 step 的 `SchedulerOutput` 风格计划。

## 背景与动机

vLLM V1 调度器（scheduler）把预填充（prefill）与解码（decode）统一成“补差额”：每个 step 的预算来自 `max_num_batched_tokens`（`vllm/v1/core/sched/scheduler.py:764` 的 `input_budget`），请求还差多少 token 就补多少，差额来自 `num_tokens - num_computed_tokens`。这解释了分块预填充（chunked prefill）为什么不特殊：预算不足时先算一部分，下个 step 接着算。`max_num_seqs` 限制同时在跑的请求数（`scheduler.py:149`），配置层还要求 `max_num_batched_tokens >= max_num_seqs`（`vllm/config/scheduler.py:415-419`）。

调度顺序是 `running`（运行中）先于 `waiting`（等待中）；如果本 step 发生抢占，就跳过 waiting（`scheduler.py:1072-1073`）。容量不足时，V1 不交换键值缓存（KV cache）到 CPU，而是抢占（preemption）：`_preempt_request`（`scheduler.py:1877-1922`）释放块、把状态设为 `PREEMPTED`、将 `num_computed_tokens` 清零、`num_preemptions += 1`，再 `waiting.prepend_request(request)`。请求回来后要从头重算，这就是重算（recompute）式抢占。`PriorityRequestQueue`（`vllm/v1/core/sched/request_queue.py:132`）按 `(priority, arrival_time)` 取小者优先（priority 数值越小越优先）；priority 模式下 `prepend_request` 没有“队首”概念，只是重新按 key 入堆（`request_queue.py:160-165`）。

## 任务规格

实现 `ml/vllm/code/practice_c_mini_vllm_scheduler.py` 与测试 `ml/vllm/code/practice_c_tests.py`。自带的 `SimpleBlockPool` 只做容量约束（不做前缀缓存，也不 import 练习 B），这样练习 C 可独立运行。必须包含：

1. **请求状态**：`RequestStatus` 取 `WAITING`、`RUNNING`、`PREEMPTED`、`FINISHED_LENGTH_CAPPED`、`FINISHED_ABORTED` 子集；`is_finished` 为 `status > PREEMPTED`，与 `vllm/v1/request.py:427-450` 的语义一致。
2. **队列策略**：`fcfs`（First-Come-First-Served，先到先服务）用 `deque`；`priority`（优先级）用小顶堆（min-heap），key 为 `(priority, arrival_seq, request_id)`，数值小的 priority 先准入，同级按到达先后。`prepend` 在 FCFS 下放队首，在 priority 下按 key 重新入堆。
3. **调度循环**：`schedule()` 先按 running 顺序扫描并按预算切分；容量不足时选 victim（被抢占者；FCFS 选 `running[-1]`，priority 选 `(priority, arrival_seq)` 最大者，即最低优先级、同级后到者），释放其块、回滚本 step 已分给它的预算、回 waiting；若被抢占者就是当前请求则本步不再准入它。只有本步没有发生抢占时，waiting 才能消耗剩余预算并受 `max_num_seqs` 限制。`enable_chunked_prefill=False` 时，长于剩余预算的请求不被切分，本 step 不调度；若它位于队头，后面的 waiting 请求本步也不能越过它。
4. **输出与更新**：`SchedulerOutput` 至少包含 `step`、`scheduled`、`num_scheduled_tokens`、`total_num_scheduled_tokens`、`preempted_reqs`、`finished_req_ids`、`num_running`、`num_waiting`、`num_free_blocks`、`token_budget_remaining`。`num_computed_tokens` 在调度决定定稿后统一推进（镜像 `scheduler.py:1925-1945` 的 `_update_after_schedule`）；`update_from_output` 只对算完 `num_tokens` 的请求采样，达到 `max_tokens` 时结束并释放块。结束请求的 id 通过下一拍 `finished_req_ids` 带出（对照 `vllm/v1/core/sched/output.py:273`）。
5. **中止与校验**：`abort_request` 可中止 running 或 waiting 中的未结束请求，释放块、移出队列并记录结束；未知 id 抛 `KeyError`，已结束请求抛 `ValueError`。构造参数、预算与并发上限冲突、非法 policy、重复 id、非正 prompt/max_tokens 都要抛出清晰异常。

## 期望输出范例

运行 `.scratch/vllm-env/bin/python ml/vllm/code/practice_c_mini_vllm_scheduler.py`（真实输出，节选；脚本会打印逐步计划、抢占统计与故意改错的异常）：

```text
== 1. chunked prefill：预算 5 切 12 token 的 prompt ==
step  0: sched[P:5(new,chunk)] total=5 budget_left=0 running=1 waiting=0 free_blocks=4 sampled={} finished_now=[]
step  1: sched[P:5(run,chunk)] total=5 budget_left=0 running=1 waiting=0 free_blocks=3 sampled={} finished_now=[]
step  2: sched[P:2(run)] total=2 budget_left=3 running=1 waiting=0 free_blocks=3 sampled={'P': 1000} finished_now=[]
step  3: sched[P:1(run)] total=1 budget_left=4 running=1 waiting=0 free_blocks=2 sampled={'P': 1001} finished_now=['P']
P 的切分=[5, 5, 2], output_tokens=[1000, 1001], finish_step=3

== 2. 准入顺序：FCFS vs priority ==
policy=fcfs     准入顺序=['A', 'B', 'C']
policy=priority 准入顺序=['C', 'B', 'A']

== 3. 抢占重算：A 需要第 3 块，FCFS 抢走 B ==
step  5: sched[A:1(run)] total=1 budget_left=7 running=1 waiting=2 free_blocks=1 preempt=['B'] sampled={'A': 1005} finished_now=[]
  -> 抢占后: B.status=PREEMPTED, computed=0, lost=8, recompute_target=9, waiting=['B', 'C']
step  8: sched[B:8(new,chunk)] total=8 budget_left=0 running=1 waiting=1 free_blocks=2 finished_prev=['A'] sampled={} finished_now=[]
结果: A finish_step=7, B finish_step=11 preemptions=1 recomputed=9, C finish_step=18 preemptions=1 recomputed=5, total_steps=19

== 4. priority 抢占：抢占最低优先级，而不是 running[-1] ==
step  2: sched[H:1(run)] total=1 budget_left=7 running=1 waiting=1 free_blocks=1 preempt=['L']
  -> step 2: running 抢占前=['L','H']，priority 选中 ['L']；抢占后 running=['H']

== 5. abort：释放块、移出队列、下一拍 finished_req_ids 带出 ==
abort X -> status=FINISHED_ABORTED, free_blocks=3, running=['Y']
step  1: sched[Y:1(run)] total=1 budget_left=7 running=1 waiting=0 free_blocks=2 finished_prev=['X'] sampled={'Y': 1011} finished_now=['Y']

== 6. 故意改错：真实异常 ==
[预算与并发上限冲突] ValueError: max_num_batched_tokens (2) must be >= max_num_seqs (4)
[非法 policy] ValueError: policy must be 'fcfs' or 'priority', got 'lifo'
[容量不足时的自抢占循环] RuntimeError: scheduler did not finish within 6 steps
```

## 如果你卡住了

- 先单独写 `WaitingQueue`，用三条不同 priority 的请求测 `ids()`，确认 FCFS 与 priority 的准入顺序，再接入调度器。
- 把一次 `schedule()` 拆成“running → waiting → 构造输出 → 推进 `num_computed_tokens`”，不要在扫描 running 时提前改计数，否则抢占回滚会算错预算。
- 抢占后检查三件事：块是否已释放、预算是否加回、请求是否回到 waiting 队首；再确认 `num_computed_tokens=0` 且 `recompute_target` 保留了原长度。
- chunked prefill 的采样条件是 `num_computed_tokens == num_tokens`；未吃完 chunk 的请求在本 step 不产生 token，也不应计入 `finished_now`。
- 若测试卡在死循环，打印 `running`/`waiting` 和 `free_blocks`：容量不足以再容纳一个最小块时，重复抢占自身会触发 `run_until_idle` 的步数上限。

## 实作步骤建议

- **Step 1**：实现 `MiniRequest`、`RequestStatus`、`WaitingQueue`、`SimpleBlockPool`，跑队列顺序与池容量的小断言。
- **Step 2**：实现 `schedule()` 的 running 阶段与 token budget 切分，先用 `chunked prefill` 单请求跑多步完成。
- **Step 3**：加入 waiting 准入、`max_num_seqs` 与 `enable_chunked_prefill=False` 的阻塞语义。
- **Step 4**：加入容量不足时的抢占、victim 选择、预算回滚与 `waiting.prepend`，再实现 `update_from_output` 与 abort。
- **Step 5**：补全 demo 与 pytest，检查 `finished_req_ids` 的跨拍延迟、priority 抢占差异及全部非法参数。

## 完整参考解答

以下代码与 `ml/vllm/code/practice_c_mini_vllm_scheduler.py` 一致；测试文件位于 `ml/vllm/code/practice_c_tests.py`。实现刻意保留与真实 V1 调度器的差异：没有 speculative decode、encoder cache、KV connector 与 pause state，块池不做前缀缓存。

<details><summary>点开参考实作</summary>

```python
"""练习 C 参考实现：MiniScheduler（预算 / chunked prefill / 抢占重算 / abort）。

运行：.scratch/vllm-env/bin/python ml/vllm/code/practice_c_mini_vllm_scheduler.py

语义对照 vLLM 0.35.0 的 vllm/v1/core/sched/scheduler.py：running 循环先于 waiting；
分配失败时抢占最低优先级请求并清零 num_computed_tokens；本步有抢占则跳过 waiting；
num_computed_tokens 在 _update_after_schedule 里统一推进。
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Literal

Policy = Literal["fcfs", "priority"]


def cdiv(a: int, b: int) -> int:
    if b <= 0 or a < 0:
        raise ValueError(f"cdiv requires a>=0, b>0, got a={a}, b={b}")
    return (a + b - 1) // b if a > 0 else 0


class RequestStatus(IntEnum):
    """vllm/v1/request.py:427-443 的子集（数值相同）。"""

    WAITING = 1
    RUNNING = 5
    PREEMPTED = 6
    FINISHED_LENGTH_CAPPED = 8
    FINISHED_ABORTED = 9

    @staticmethod
    def is_finished(status): return status > RequestStatus.PREEMPTED


@dataclass(eq=False)
class MiniRequest:
    request_id: str; prompt_len: int; max_tokens: int
    priority: int = 0; arrival_time: float = 0.0; arrival_seq: int = 0; index: int = 0
    status: RequestStatus = RequestStatus.WAITING
    num_computed_tokens: int = 0
    output_tokens: list[int] = field(default_factory=list)
    block_ids: list[int] = field(default_factory=list)
    num_preemptions: int = 0; lost_computed_tokens: int = 0
    recompute_target: int = 0; recomputed_tokens: int = 0
    finish_step: int | None = None

    @property
    def num_tokens(self): return self.prompt_len + len(self.output_tokens)
    @property
    def gap(self): return self.num_tokens - self.num_computed_tokens
    @property
    def is_finished(self): return RequestStatus.is_finished(self.status)
    @property
    def is_prefill_chunk(self): return self.num_computed_tokens < self.num_tokens


class WaitingQueue:
    """FCFS 用 deque，priority 用小顶堆（priority 小者先、arrival 早者先）。"""

    def __init__(self, policy: Policy):
        self.policy = policy
        self._deque: deque[MiniRequest] = deque()
        self._heap: list[tuple[int, int, str, MiniRequest]] = []

    @staticmethod
    def _key(req): return (req.priority, req.arrival_seq, req.request_id)

    def add(self, req):
        if self.policy == "priority": heapq.heappush(self._heap, (*self._key(req), req))
        else: self._deque.append(req)

    def prepend(self, req):
        # priority 下 prepend 只是按 key 重新入堆（vLLM request_queue.py:160-165）
        if self.policy == "priority": heapq.heappush(self._heap, (*self._key(req), req))
        else: self._deque.appendleft(req)

    def peek(self):
        if self.policy == "priority":
            if not self._heap: raise IndexError("waiting queue is empty")
            return self._heap[0][3]
        if not self._deque: raise IndexError("waiting queue is empty")
        return self._deque[0]

    def pop(self):
        if self.policy == "priority":
            if not self._heap: raise IndexError("waiting queue is empty")
            return heapq.heappop(self._heap)[3]
        if not self._deque: raise IndexError("waiting queue is empty")
        return self._deque.popleft()

    def remove(self, req):
        if self.policy == "priority":
            for i, item in enumerate(self._heap):
                if item[3] is req:
                    del self._heap[i]; heapq.heapify(self._heap); return
        elif req in self._deque:
            self._deque.remove(req); return
        raise ValueError(f"request {req.request_id} not in waiting queue")

    def ids(self):
        if self.policy == "priority": return [item[3].request_id for item in sorted(self._heap)]
        return [req.request_id for req in self._deque]

    def __len__(self):
        return len(self._heap) if self.policy == "priority" else len(self._deque)


class SimpleBlockPool:
    """只做容量约束的最小块池（无前缀缓存；前缀命中在练习 B）。"""

    def __init__(self, num_blocks):
        if num_blocks <= 0: raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        self.num_blocks = num_blocks
        self._free = list(range(num_blocks - 1, -1, -1))
        self._in_use: set[int] = set()

    @property
    def free_blocks(self): return len(self._free)
    @property
    def used_blocks(self): return len(self._in_use)

    def allocate(self, n):
        if n < 0: raise ValueError(f"n must be non-negative, got {n}")
        if n > len(self._free): return None
        out = [self._free.pop() for _ in range(n)]
        self._in_use.update(out)
        return out

    def free(self, block_ids):
        for block_id in block_ids:
            if not 0 <= block_id < self.num_blocks:
                raise IndexError(f"block {block_id} outside [0, {self.num_blocks})")
            if block_id not in self._in_use:
                raise RuntimeError(f"double free of block {block_id}")
            self._in_use.remove(block_id); self._free.append(block_id)


@dataclass
class ScheduledRequest:
    request_id: str; num_scheduled_tokens: int; num_computed_tokens_before: int
    is_new: bool; is_prefill_chunk: bool


@dataclass
class SchedulerOutput:
    step: int; scheduled: list[ScheduledRequest]; num_scheduled_tokens: dict[str, int]
    total_num_scheduled_tokens: int; preempted_reqs: list[str]; finished_req_ids: set[str]
    num_running: int; num_waiting: int; num_free_blocks: int; token_budget_remaining: int


@dataclass
class UpdateResult:
    sampled_tokens: dict[str, int]; finished_now: list[str]


class MiniScheduler:
    """教学版 V1 调度器：预算、chunked prefill、抢占重算、abort。"""

    def __init__(self, *, max_num_batched_tokens=8, max_num_seqs=4, block_size=4,
                 num_blocks=16, policy: Policy = "fcfs", enable_chunked_prefill=True):
        if max_num_batched_tokens <= 0: raise ValueError(f"max_num_batched_tokens must be positive, got {max_num_batched_tokens}")
        if max_num_seqs <= 0: raise ValueError(f"max_num_seqs must be positive, got {max_num_seqs}")
        if block_size <= 0: raise ValueError(f"block_size must be positive, got {block_size}")
        if policy not in ("fcfs", "priority"): raise ValueError(f"policy must be 'fcfs' or 'priority', got {policy!r}")
        if max_num_batched_tokens < max_num_seqs:  # 镜像 vllm/config/scheduler.py:415-419
            raise ValueError(f"max_num_batched_tokens ({max_num_batched_tokens}) must be >= max_num_seqs ({max_num_seqs})")
        self.max_num_batched_tokens, self.max_num_seqs = max_num_batched_tokens, max_num_seqs
        self.block_size, self.policy = block_size, policy
        self.enable_chunked_prefill = enable_chunked_prefill
        self.block_pool = SimpleBlockPool(num_blocks)
        self.waiting = WaitingQueue(policy)
        self.running: list[MiniRequest] = []
        self.requests: dict[str, MiniRequest] = {}
        self.step = 0
        self.finished_req_ids: set[str] = set()
        self.total_preemptions = 0
        self._next_index = 0

    def add_request(self, request_id, prompt_len, max_tokens, *, priority=0, arrival_time=None):
        if not isinstance(request_id, str) or not request_id: raise ValueError("request_id must be a non-empty string")
        if request_id in self.requests: raise ValueError(f"duplicate request_id: {request_id}")
        if prompt_len <= 0: raise ValueError(f"prompt_len must be positive, got {prompt_len}")
        if max_tokens <= 0: raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        idx = self._next_index; self._next_index += 1
        req = MiniRequest(
            request_id=request_id, prompt_len=prompt_len, max_tokens=max_tokens, priority=priority,
            arrival_time=float(idx) if arrival_time is None else float(arrival_time),
            arrival_seq=idx, index=idx,
        )
        self.requests[request_id] = req
        self.waiting.add(req)
        return req

    def abort_request(self, request_id):
        """在两次 schedule 之间中止未结束请求：释放块、移出队列、记入 finished_req_ids。"""
        req = self.requests.get(request_id)
        if req is None: raise KeyError(f"unknown request_id: {request_id}")
        if req.is_finished: raise ValueError(f"request {request_id} is already finished ({req.status.name})")
        (self.running if req.status == RequestStatus.RUNNING else self.waiting).remove(req)
        self._free_request_blocks(req)
        req.status = RequestStatus.FINISHED_ABORTED
        req.finish_step = self.step
        self.finished_req_ids.add(request_id)
        return req

    @property
    def has_unfinished_requests(self):
        return bool(self.running) or len(self.waiting) > 0

    def _free_request_blocks(self, req):
        if req.block_ids:
            self.block_pool.free(req.block_ids)
            req.block_ids = []

    def _allocate_slots(self, req, num_new_tokens):
        if num_new_tokens <= 0: raise ValueError(f"num_new_tokens must be positive, got {num_new_tokens}")
        extra = cdiv(req.num_computed_tokens + num_new_tokens, self.block_size) - len(req.block_ids)
        if extra <= 0: return []
        blocks = self.block_pool.allocate(extra)
        if blocks is not None: req.block_ids.extend(blocks)
        return blocks

    def _select_victim(self, current):
        # FCFS：running 最后一个；priority：优先级数值最大（最低），同级到达最晚
        if self.policy == "priority": return max(self.running, key=lambda r: (r.priority, r.arrival_seq))
        return self.running[-1]

    def _preempt_request(self, req):
        if req.status != RequestStatus.RUNNING: raise AssertionError("only RUNNING requests can be preempted")
        self._free_request_blocks(req)
        req.status = RequestStatus.PREEMPTED
        req.num_preemptions += 1
        req.lost_computed_tokens += req.num_computed_tokens
        req.recompute_target = req.num_tokens
        req.num_computed_tokens = 0
        self.waiting.prepend(req)
        self.total_preemptions += 1

    def _update_after_schedule(self, output):
        """决策定稿后统一推进 num_computed_tokens（镜像 scheduler.py:1935）。"""
        for s in output.scheduled:
            req = self.requests[s.request_id]
            before = req.num_computed_tokens
            req.num_computed_tokens += s.num_scheduled_tokens
            if req.num_preemptions > 0 and before < req.recompute_target:
                req.recomputed_tokens += min(s.num_scheduled_tokens, req.recompute_target - before)
            s.is_prefill_chunk = req.num_computed_tokens < req.num_tokens
        self.finished_req_ids = set()
        self.step += 1

    def schedule(self) -> SchedulerOutput:
        step, token_budget = self.step, self.max_num_batched_tokens
        scheduled: list[ScheduledRequest] = []
        num_scheduled: dict[str, int] = {}
        preempted: list[str] = []
        finished_snapshot = set(self.finished_req_ids)  # 上一拍结束的请求，本拍带出

        def unschedule(req_id):
            nonlocal token_budget
            token_budget += num_scheduled.pop(req_id)
            for i, s in enumerate(scheduled):
                if s.request_id == req_id:
                    del scheduled[i]; break

        # 1) running 循环
        req_index = 0
        while req_index < len(self.running):
            if token_budget <= 0: break
            req = self.running[req_index]
            gap = req.num_tokens - req.num_computed_tokens
            if gap <= 0: raise RuntimeError(f"running request {req.request_id} has gap<=0")
            if not self.enable_chunked_prefill and gap > token_budget: break
            num_new_tokens = min(gap, token_budget)
            admit = True
            while True:
                if self._allocate_slots(req, num_new_tokens) is not None: break
                victim = self._select_victim(req)
                if victim.request_id in num_scheduled:
                    unschedule(victim.request_id)
                v_index = self.running.index(victim)
                del self.running[v_index]
                if v_index < req_index: req_index -= 1
                self._preempt_request(victim)
                preempted.append(victim.request_id)
                if victim is req:
                    admit = False; break  # 自抢占：req 已回 waiting
            if not admit: continue
            scheduled.append(ScheduledRequest(req.request_id, num_new_tokens, req.num_computed_tokens, False, False))
            num_scheduled[req.request_id] = num_new_tokens
            token_budget -= num_new_tokens
            req_index += 1

        # 2) waiting 循环：本步发生过抢占就跳过（scheduler.py:1071）
        if not preempted:
            while len(self.waiting) > 0 and token_budget > 0 and len(self.running) < self.max_num_seqs:
                req = self.waiting.peek()
                gap = req.num_tokens - req.num_computed_tokens
                if not self.enable_chunked_prefill and gap > token_budget: break
                num_new_tokens = min(gap, token_budget)
                if self._allocate_slots(req, num_new_tokens) is None: break  # waiting 不抢占 running
                self.waiting.pop()
                req.status = RequestStatus.RUNNING
                self.running.append(req)
                scheduled.append(ScheduledRequest(req.request_id, num_new_tokens, req.num_computed_tokens, True, False))
                num_scheduled[req.request_id] = num_new_tokens
                token_budget -= num_new_tokens

        output = SchedulerOutput(
            step=step, scheduled=scheduled, num_scheduled_tokens=num_scheduled,
            total_num_scheduled_tokens=sum(num_scheduled.values()), preempted_reqs=preempted,
            finished_req_ids=finished_snapshot, num_running=len(self.running),
            num_waiting=len(self.waiting), num_free_blocks=self.block_pool.free_blocks,
            token_budget_remaining=token_budget,
        )
        self._update_after_schedule(output)
        return output

    def update_from_output(self, output, sampled_tokens=None):
        """模拟模型执行完本步：算完的请求采样一个 token，达到 max_tokens 则结束。"""
        sampled, finished_now = {}, []
        for s in output.scheduled:
            req = self.requests[s.request_id]
            if req.is_finished or req.num_computed_tokens != req.num_tokens:
                continue  # chunked prefill 未完成，本步不产生 token
            token = sampled_tokens[s.request_id] if sampled_tokens and s.request_id in sampled_tokens else 1000 + req.index * 10 + len(req.output_tokens)
            req.output_tokens.append(token); sampled[req.request_id] = token
            if len(req.output_tokens) >= req.max_tokens:
                req.status = RequestStatus.FINISHED_LENGTH_CAPPED
                req.finish_step = output.step
                self._free_request_blocks(req)
                self.running.remove(req)
                finished_now.append(req.request_id)
                self.finished_req_ids.add(req.request_id)
        return UpdateResult(sampled, finished_now)

    def run_until_idle(self, max_steps=200, sampled_tokens=None):
        records = []
        while self.has_unfinished_requests:
            if len(records) >= max_steps: raise RuntimeError(f"scheduler did not finish within {max_steps} steps")
            out = self.schedule()
            records.append((out, self.update_from_output(out, sampled_tokens)))
        return records


def format_schedule(output: SchedulerOutput) -> str:
    parts = [f"{s.request_id}:{s.num_scheduled_tokens}({'new' if s.is_new else 'run'}{',chunk' if s.is_prefill_chunk else ''})" for s in output.scheduled]
    preempt = f" preempt={output.preempted_reqs}" if output.preempted_reqs else ""
    finished = f" finished_prev={sorted(output.finished_req_ids)}" if output.finished_req_ids else ""
    return (f"step {output.step:>2}: sched[{' '.join(parts) or '-'}] total={output.total_num_scheduled_tokens} "
            f"budget_left={output.token_budget_remaining} running={output.num_running} waiting={output.num_waiting} "
            f"free_blocks={output.num_free_blocks}{preempt}{finished}")


def demo_chunked_prefill():
    print("== 1. chunked prefill：预算 5 切 12 token 的 prompt ==")
    sched = MiniScheduler(max_num_batched_tokens=5, max_num_seqs=2, block_size=4, num_blocks=6)
    sched.add_request("P", prompt_len=12, max_tokens=2)
    records = sched.run_until_idle()
    for out, upd in records:
        print(format_schedule(out) + f" sampled={upd.sampled_tokens} finished_now={upd.finished_now}")
    req = sched.requests["P"]
    print(f"P 的切分={[out.num_scheduled_tokens.get('P') for out, _ in records[:3]]}, output_tokens={req.output_tokens}, finish_step={req.finish_step}")
    assert [out.num_scheduled_tokens.get("P") for out, _ in records[:3]] == [5, 5, 2]
    assert len(req.output_tokens) == 2 and req.finish_step == 3


def demo_priority_vs_fcfs():
    print("\n== 2. 准入顺序：FCFS vs priority ==")
    for policy in ("fcfs", "priority"):
        sched = MiniScheduler(max_num_batched_tokens=8, max_num_seqs=2, block_size=4, num_blocks=8, policy=policy)
        sched.add_request("A", 4, 1, priority=5); sched.add_request("B", 4, 1, priority=1); sched.add_request("C", 4, 1, priority=0)
        records = sched.run_until_idle()
        admit = [s.request_id for out, _ in records for s in out.scheduled if s.is_new]
        print(f"policy={policy:<8} 准入顺序={admit}")
        assert admit == (["A", "B", "C"] if policy == "fcfs" else ["C", "B", "A"])


def demo_preemption_recompute():
    print("\n== 3. 抢占重算：A 需要第 3 块，FCFS 抢走 B ==")
    sched = MiniScheduler(max_num_batched_tokens=8, max_num_seqs=4, block_size=4, num_blocks=4, policy="fcfs")
    for rid in ("A", "B", "C"): sched.add_request(rid, prompt_len=4, max_tokens=8)
    preempt_printed = False
    while sched.has_unfinished_requests:
        out = sched.schedule(); upd = sched.update_from_output(out)
        print(format_schedule(out) + f" sampled={upd.sampled_tokens} finished_now={upd.finished_now}")
        if out.preempted_reqs and not preempt_printed:
            preempt_printed = True; b = sched.requests["B"]
            print(f"  -> 抢占后: B.status={b.status.name}, computed={b.num_computed_tokens}, lost={b.lost_computed_tokens}, "
                  f"recompute_target={b.recompute_target}, waiting={sched.waiting.ids()}")
    a, b, c = (sched.requests[k] for k in ("A", "B", "C"))
    print(f"结果: A finish_step={a.finish_step}, B finish_step={b.finish_step} preemptions={b.num_preemptions} "
          f"recomputed={b.recomputed_tokens}, C finish_step={c.finish_step} preemptions={c.num_preemptions} "
          f"recomputed={c.recomputed_tokens}, total_steps={sched.step}")
    assert a.finish_step < b.finish_step < c.finish_step
    assert b.num_preemptions == 1 and b.lost_computed_tokens == 8 and b.recomputed_tokens == 9
    assert c.num_preemptions == 1 and c.recomputed_tokens == 5 and sched.total_preemptions == 2


def demo_priority_preemption_victim():
    print("\n== 4. priority 抢占：抢占最低优先级，而不是 running[-1] ==")
    sched = MiniScheduler(max_num_batched_tokens=8, max_num_seqs=4, block_size=4, num_blocks=3, policy="priority")
    sched.add_request("L", 4, 8, priority=5)
    out0 = sched.schedule(); sched.update_from_output(out0); print(format_schedule(out0))
    sched.add_request("H", 4, 8, priority=0)
    first = None
    while sched.has_unfinished_requests:
        out = sched.schedule(); sched.update_from_output(out); print(format_schedule(out))
        if out.preempted_reqs and first is None:
            first = out
            print(f"  -> step {out.step}: running 抢占前=['L','H']，priority 选中 {out.preempted_reqs}；抢占后 running={[r.request_id for r in sched.running]}")
    assert first is not None and first.preempted_reqs == ["L"]
    assert sched.requests["L"].num_preemptions == 1 and len(sched.requests["L"].output_tokens) == 8
    assert len(sched.requests["H"].output_tokens) == 8


def demo_abort():
    print("\n== 5. abort：释放块、移出队列、下一拍 finished_req_ids 带出 ==")
    sched = MiniScheduler(max_num_batched_tokens=8, max_num_seqs=2, block_size=4, num_blocks=4)
    sched.add_request("X", 4, 4); sched.add_request("Y", 4, 2)
    out = sched.schedule(); sched.update_from_output(out)
    print(format_schedule(out) + f" free_after_init={sched.block_pool.free_blocks}")
    sched.abort_request("X")
    print(f"abort X -> status={sched.requests['X'].status.name}, free_blocks={sched.block_pool.free_blocks}, running={[r.request_id for r in sched.running]}")
    out2 = sched.schedule(); upd2 = sched.update_from_output(out2)
    print(format_schedule(out2) + f" sampled={upd2.sampled_tokens} finished_now={upd2.finished_now}")
    assert out2.finished_req_ids == {"X"} and sched.requests["Y"].finish_step == 1


def expect_error(label, fn, exc_type):
    try:
        fn()
    except exc_type as e:
        print(f"[{label}] {type(e).__name__}: {e}")
    else:
        raise AssertionError(f"{label}: expected {exc_type.__name__}")


def demo_errors():
    print("\n== 6. 故意改错：真实异常 ==")
    expect_error("预算与并发上限冲突", lambda: MiniScheduler(max_num_batched_tokens=2, max_num_seqs=4), ValueError)
    expect_error("非法 policy", lambda: MiniScheduler(policy="lifo"), ValueError)
    expect_error("block_size=0", lambda: MiniScheduler(block_size=0), ValueError)
    expect_error("num_blocks=0", lambda: MiniScheduler(num_blocks=0), ValueError)
    sched = MiniScheduler(max_num_batched_tokens=8, max_num_seqs=2, block_size=4, num_blocks=4)
    sched.add_request("A", 4, 1)
    expect_error("重复 request_id", lambda: sched.add_request("A", 4, 1), ValueError)
    expect_error("max_tokens<=0", lambda: sched.add_request("B", 4, 0), ValueError)
    expect_error("prompt_len<=0", lambda: sched.add_request("C", 0, 1), ValueError)
    expect_error("abort 未知请求", lambda: sched.abort_request("NOPE"), KeyError)
    sched.run_until_idle()
    expect_error("abort 已结束请求", lambda: sched.abort_request("A"), ValueError)
    dead = MiniScheduler(max_num_batched_tokens=4, max_num_seqs=2, block_size=4, num_blocks=1)
    dead.add_request("BIG", 10, 1)
    expect_error("容量不足时的自抢占循环", lambda: dead.run_until_idle(max_steps=6), RuntimeError)


if __name__ == "__main__":
    demo_chunked_prefill()
    demo_priority_vs_fcfs()
    demo_preemption_recompute()
    demo_priority_preemption_victim()
    demo_abort()
    demo_errors()
    print("\n全部断言通过。")
```

</details>

## 测试用例

运行 `.scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/practice_c_tests.py`，本机结果：`15 passed in 0.03s`（共享机器上耗时可变）。

| 类别 | 测试点 | 期望 |
| --- | --- | --- |
| 正常 | chunked prefill 多步完成、预算切分、running 先消耗预算、`max_num_seqs`、priority 准入与同级先到先得 | 每步计划与 `num_computed_tokens` 推进一致，完成时释放块 |
| 正常 | FCFS 抢占后回 waiting 队首并重算；priority 抢占最低优先级而非 `running[-1]`；abort running/waiting | 抢占计数、丢失 token、`recompute_target`、`finished_prev` 与预期一致 |
| 边界 | 关闭 chunked prefill、刚好耗尽预算、达到 `max_num_seqs`、abort 尚未调度的请求、自定义采样 token、容量不足自抢占 | 阻塞或抛 `RuntimeError`，不产生越界块或错误采样 |
| 非法输入 | 预算小于 `max_num_seqs`、非法 policy、非正 `block_size`/`num_blocks`/`prompt_len`/`max_tokens`、重复 id、abort 未知或已结束请求 | 分别抛 `ValueError`、`KeyError`，消息包含冲突参数 |

## 延伸挑战（加分）

- 给 `MiniScheduler` 加优先级老化（aging），比较长时间等待的低优先级请求与高优先级请求的公平性。
- 实现 `num_computed_tokens` 命中前缀缓存后的“跳过重算”，把练习 B 的 `lookup_prefix` 结果接入 `_allocate_slots`。
- 加入投机 token（speculative token）占位与回退，观察 `num_tokens` 与 `num_computed_tokens` 的差额如何影响预算。
- 输出 JSONL 调度轨迹（trace）（每步 running/waiting/块数/抢占者），并画一张抢占次数随 `num_blocks` 变化的曲线。

## 自我检核

- [ ] 能解释 V1 为什么把 prefill 与 decode 统一为“补差额”，以及这怎样自然支持 chunked prefill。
- [ ] 能写出 running 与 waiting 的扫描顺序，并说明为什么本步发生抢占时跳过 waiting。
- [ ] 能对照源码说清 `_preempt_request` 的状态变化：释放块、`PREEMPTED`、`num_computed_tokens=0`、`waiting.prepend_request`。
- [ ] 能解释 priority 队列下 `prepend_request` 为什么没有字面上的队首，以及 victim 的 `(priority, arrival_seq)` 选择规则。
- [ ] 能说明 `finished_req_ids` 为什么在下一拍带出，以及 `max_num_batched_tokens >= max_num_seqs` 约束的来源。

## 延伸阅读

- **[vLLM v0.35.0 `scheduler.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py)** — 读 running/waiting 循环、`_preempt_request` 与 `_update_after_schedule`；对照本练习的预算、抢占和计数推进。前提：读完练习 B 的块生命周期。
- **[vLLM v0.35.0 `request_queue.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/request_queue.py)** — 读 `PriorityRequestQueue` 的堆操作与 `prepend_request` 语义；理解 priority 调度与 FCFS 的差异。前提：知道 Python 小顶堆。
- **[vLLM v0.35.0 V1 用户指南](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/usage/v1_guide.md)** — 读 V1 引擎的行为变化、调度配置与已知限制；把本练习的简化模型放回真实系统。前提：已读过 V1 架构总览。
- **[Orca 论文（OSDI 2022）](https://www.usenix.org/conference/osdi22/presentation/yu)** — 读 iteration-level scheduling 的动机；理解连续批处理为何需要按 step 重排请求。前提：了解静态批处理。

→ [Ch 18 — ModelRunner 与输入张量：从 SchedulerOutput 到 batch 张量](./18-model-runner-inputs.md)
