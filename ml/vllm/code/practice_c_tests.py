"""练习 C 的 pytest 测试：预算切分、chunked prefill、抢占重算、priority/FCFS、abort、非法参数。

运行（仓库根目录）：
  .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/practice_c_tests.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mini = _load("practice_c_mini", "practice_c_mini_vllm_scheduler.py")


def _step(sched, sampled_tokens=None):
    out = sched.schedule()
    upd = sched.update_from_output(out, sampled_tokens)
    return out, upd


# ---------- 预算切分与 chunked prefill ----------
def test_chunked_prefill_multi_step():
    sched = mini.MiniScheduler(
        max_num_batched_tokens=5, max_num_seqs=2, block_size=4, num_blocks=6
    )
    sched.add_request("P", prompt_len=12, max_tokens=2)
    records = sched.run_until_idle()
    assert len(records) == 4
    sizes = [out.num_scheduled_tokens["P"] for out, _ in records]
    assert sizes == [5, 5, 2, 1]
    chunks = [out.scheduled[0].is_prefill_chunk for out, _ in records]
    assert chunks == [True, True, False, False]
    assert [upd.sampled_tokens for _, upd in records] == [{}, {}, {"P": 1000}, {"P": 1001}]
    assert [out.total_num_scheduled_tokens for out, _ in records] == [5, 5, 2, 1]
    assert all(out.token_budget_remaining >= 0 for out, _ in records)
    req = sched.requests["P"]
    assert req.num_computed_tokens == 13  # 12 prompt + 最后被采样的 1 个 token 已算
    assert len(req.output_tokens) == 2 and req.finish_step == 3
    # 最大占用：12 token → 3 块；第 13 token 落进第 4 块；完成后全部释放
    assert req.block_ids == []
    assert sched.block_pool.free_blocks == 6 and sched.block_pool.used_blocks == 0


def test_budget_split_across_waiting_requests():
    sched = mini.MiniScheduler(
        max_num_batched_tokens=8, max_num_seqs=2, block_size=4, num_blocks=10
    )
    sched.add_request("P1", prompt_len=6, max_tokens=1)
    sched.add_request("P2", prompt_len=6, max_tokens=1)
    out0, upd0 = _step(sched)
    assert out0.num_scheduled_tokens == {"P1": 6, "P2": 2}
    assert out0.total_num_scheduled_tokens == 8 and out0.token_budget_remaining == 0
    by_id = {s.request_id: s for s in out0.scheduled}
    assert by_id["P1"].is_new and not by_id["P1"].is_prefill_chunk
    assert by_id["P2"].is_new and by_id["P2"].is_prefill_chunk
    assert upd0.sampled_tokens == {"P1": 1000}
    assert upd0.finished_now == ["P1"]

    out1, upd1 = _step(sched)
    assert out1.num_scheduled_tokens == {"P2": 4}
    assert out1.finished_req_ids == {"P1"}  # 一拍延迟带出
    assert upd1.sampled_tokens == {"P2": 1010}
    assert upd1.finished_now == ["P2"]
    # step 0 结束时 P1 占 2 块、P2 占 1 块；step 1 结束 P2 占 2 块后立即释放
    assert out0.num_free_blocks == 7
    assert sched.block_pool.free_blocks == 10 and sched.block_pool.used_blocks == 0


def test_running_loop_consumes_budget_before_waiting():
    sched = mini.MiniScheduler(
        max_num_batched_tokens=5, max_num_seqs=2, block_size=4, num_blocks=8
    )
    sched.add_request("A", prompt_len=4, max_tokens=2)
    sched.add_request("B", prompt_len=4, max_tokens=2)
    out0, _ = _step(sched)
    assert out0.num_scheduled_tokens == {"A": 4, "B": 1}
    out1, _ = _step(sched)
    # running 里 A 先 decode 1，B 继续补齐剩余 3
    assert out1.num_scheduled_tokens == {"A": 1, "B": 3}
    assert [s.request_id for s in out1.scheduled] == ["A", "B"]


def test_max_num_seqs_limit():
    sched = mini.MiniScheduler(
        max_num_batched_tokens=8,
        max_num_seqs=1,
        block_size=4,
        num_blocks=6,
    )
    sched.add_request("A", prompt_len=1, max_tokens=2)
    sched.add_request("B", prompt_len=1, max_tokens=2)
    records = sched.run_until_idle()
    assert all(out.num_running <= 1 for out, _ in records)
    admit_steps = {
        s.request_id: out.step
        for out, _ in records
        for s in out.scheduled
        if s.is_new
    }
    assert admit_steps == {"A": 0, "B": 2}
    assert sched.requests["A"].finish_step == 1
    assert sched.requests["B"].finish_step == 3


def test_chunked_prefill_disabled_blocks_long_head():
    sched = mini.MiniScheduler(
        max_num_batched_tokens=5,
        max_num_seqs=2,
        block_size=4,
        num_blocks=8,
        enable_chunked_prefill=False,
    )
    sched.add_request("LONG", prompt_len=8, max_tokens=1)
    sched.add_request("SMALL", prompt_len=2, max_tokens=1)
    out0 = sched.schedule()
    assert out0.scheduled == [] and out0.total_num_scheduled_tokens == 0
    assert sched.waiting.ids() == ["LONG", "SMALL"]  # 队头太长，后面也不放行

    # 预算足够时一次准入并完整 prefill
    sched2 = mini.MiniScheduler(
        max_num_batched_tokens=8,
        max_num_seqs=2,
        block_size=4,
        num_blocks=8,
        enable_chunked_prefill=False,
    )
    sched2.add_request("LONG", prompt_len=8, max_tokens=1)
    sched2.add_request("SMALL", prompt_len=2, max_tokens=1)
    records = sched2.run_until_idle()
    out0 = records[0][0]
    assert out0.num_scheduled_tokens == {"LONG": 8}
    assert out0.scheduled[0].is_prefill_chunk is False
    assert records[1][0].num_scheduled_tokens == {"SMALL": 2}


# ---------- 抢占与重算 ----------
def test_preemption_recompute_and_waiting_head():
    sched = mini.MiniScheduler(
        max_num_batched_tokens=8,
        max_num_seqs=4,
        block_size=4,
        num_blocks=4,
        policy="fcfs",
    )
    sched.add_request("A", prompt_len=4, max_tokens=8)
    sched.add_request("B", prompt_len=4, max_tokens=8)
    sched.add_request("C", prompt_len=4, max_tokens=8)

    outs = []
    for _ in range(5):
        out, _ = _step(sched)
        outs.append(out)
    out5, upd5 = _step(sched)
    outs.append(out5)
    assert out5.preempted_reqs == ["B"]
    assert out5.num_scheduled_tokens == {"A": 1}
    assert out5.token_budget_remaining == 7
    # 抢占请求回到 waiting 队首，排在更早到达的 C 前面
    assert sched.waiting.ids() == ["B", "C"]
    b = sched.requests["B"]
    assert b.status == mini.RequestStatus.PREEMPTED
    assert b.num_computed_tokens == 0 and b.block_ids == []
    assert b.num_preemptions == 1 and b.lost_computed_tokens == 8
    assert b.recompute_target == 9 and len(b.output_tokens) == 5
    assert sched.block_pool.free_blocks == 1  # 释放 B 的 2 块，A 又拿走 1 块
    assert upd5.finished_now == []

    rest = sched.run_until_idle()
    records = list(zip(outs, [None] * len(outs))) + rest  # 仅用于长度检查
    a_out, b_out, c_out = (sched.requests[k] for k in ("A", "B", "C"))
    assert b_out.recomputed_tokens == 9
    assert b_out.num_computed_tokens == 9 + (8 - 5) - 1  # 重算 9 后继续 decode
    assert a_out.finish_step == 7
    assert b_out.finish_step == 11
    assert c_out.finish_step == 18
    assert a_out.finish_step < b_out.finish_step < c_out.finish_step
    assert sched.total_preemptions == 2  # B 被抢后，C 也因容量被抢一次
    assert c_out.num_preemptions == 1 and c_out.recomputed_tokens == 5

    all_outs = list(outs) + [o for o, _ in rest]
    # 抢占后 B 的重算：step 8 用 8 token 的 chunk，step 9 补 1 token 并重新采样
    out8 = all_outs[8]
    out9 = all_outs[9]
    assert out8.num_scheduled_tokens == {"B": 8}
    assert out8.scheduled[0].is_new and out8.scheduled[0].is_prefill_chunk
    assert out8.finished_req_ids == {"A"}
    assert out9.num_scheduled_tokens == {"B": 1, "C": 4}
    assert len(b_out.output_tokens) == 8


def test_priority_admission_order_and_tiebreak():
    sched = mini.MiniScheduler(
        max_num_batched_tokens=8,
        max_num_seqs=2,
        block_size=4,
        num_blocks=8,
        policy="priority",
    )
    sched.add_request("A", prompt_len=4, max_tokens=1, priority=5)
    sched.add_request("B", prompt_len=4, max_tokens=1, priority=1)
    sched.add_request("C", prompt_len=4, max_tokens=1, priority=0)
    assert sched.waiting.ids() == ["C", "B", "A"]  # priority 数值小者先
    records = sched.run_until_idle()
    admit = [
        s.request_id for out, _ in records for s in out.scheduled if s.is_new
    ]
    assert admit == ["C", "B", "A"]

    # 同 priority：先到达者先（arrival_seq 作为确定性 tie-break）
    sched2 = mini.MiniScheduler(
        max_num_batched_tokens=8,
        max_num_seqs=2,
        block_size=4,
        num_blocks=8,
        policy="priority",
    )
    sched2.add_request("A", prompt_len=4, max_tokens=1, priority=2)
    sched2.add_request("B", prompt_len=4, max_tokens=1, priority=1)
    sched2.add_request("C", prompt_len=4, max_tokens=1, priority=2)
    sched2.add_request("D", prompt_len=4, max_tokens=1, priority=1)
    assert sched2.waiting.ids() == ["B", "D", "A", "C"]


def test_priority_victim_is_lowest_priority_not_running_last():
    sched = mini.MiniScheduler(
        max_num_batched_tokens=8,
        max_num_seqs=4,
        block_size=4,
        num_blocks=3,
        policy="priority",
    )
    sched.add_request("L", prompt_len=4, max_tokens=8, priority=5)
    _step(sched)
    sched.add_request("H", prompt_len=4, max_tokens=8, priority=0)
    out1, _ = _step(sched)
    assert sched.waiting.ids() == [] and [r.request_id for r in sched.running] == ["L", "H"]
    out2, _ = _step(sched)
    # L 已在本步被排进计划，但 H 的分块更靠后；priority 抢占最低优先级 L 并回滚 L 的预算
    assert out2.preempted_reqs == ["L"]
    assert out2.num_scheduled_tokens == {"H": 1}
    assert out2.total_num_scheduled_tokens == 1
    assert out2.token_budget_remaining == 7
    assert [r.request_id for r in sched.running] == ["H"]
    sched.run_until_idle()
    assert len(sched.requests["L"].output_tokens) == 8
    assert len(sched.requests["H"].output_tokens) == 8
    assert sched.requests["L"].num_preemptions == 1

    # 同样配置换成 FCFS：victim 是 running[-1]（后到达的 H）
    fcfs = mini.MiniScheduler(
        max_num_batched_tokens=8,
        max_num_seqs=4,
        block_size=4,
        num_blocks=3,
        policy="fcfs",
    )
    fcfs.add_request("L", prompt_len=4, max_tokens=8)
    _step(fcfs)
    fcfs.add_request("H", prompt_len=4, max_tokens=8)
    _step(fcfs)
    out2_fcfs, _ = _step(fcfs)
    assert out2_fcfs.preempted_reqs == ["H"]


def test_priority_tie_break_on_victim_is_later_arrival():
    sched = mini.MiniScheduler(
        max_num_batched_tokens=8,
        max_num_seqs=2,
        block_size=4,
        num_blocks=2,
        policy="priority",
    )
    sched.add_request("A", prompt_len=4, max_tokens=8, priority=0)
    sched.add_request("B", prompt_len=4, max_tokens=8, priority=0)
    _step(sched)
    out1, _ = _step(sched)
    assert out1.preempted_reqs == ["B"]  # 同优先级，到达更晚的 B 先被抢
    assert sched.requests["A"].num_preemptions == 0
    assert sched.requests["B"].num_preemptions == 1


def test_capacity_deadlock_raises():
    sched = mini.MiniScheduler(
        max_num_batched_tokens=4, max_num_seqs=2, block_size=4, num_blocks=1
    )
    sched.add_request("BIG", prompt_len=10, max_tokens=1)
    with pytest.raises(RuntimeError, match="did not finish"):
        sched.run_until_idle(max_steps=6)
    assert sched.requests["BIG"].num_preemptions >= 1


# ---------- abort 与 finish ----------
def test_abort_running_and_waiting():
    sched = mini.MiniScheduler(
        max_num_batched_tokens=8, max_num_seqs=2, block_size=4, num_blocks=4
    )
    sched.add_request("A", prompt_len=4, max_tokens=3)
    sched.add_request("B", prompt_len=4, max_tokens=3)
    sched.add_request("C", prompt_len=4, max_tokens=1)
    out0, _ = _step(sched)
    assert out0.num_scheduled_tokens == {"A": 4, "B": 4}
    assert sched.waiting.ids() == ["C"]
    assert sched.block_pool.free_blocks == 2

    b = sched.abort_request("B")
    assert b.status == mini.RequestStatus.FINISHED_ABORTED
    assert [r.request_id for r in sched.running] == ["A"]
    assert sched.block_pool.free_blocks == 3 and b.block_ids == []
    c = sched.abort_request("C")
    assert c.status == mini.RequestStatus.FINISHED_ABORTED and sched.waiting.ids() == []
    assert sched.finished_req_ids == {"B", "C"}

    out1, upd1 = _step(sched)
    assert out1.finished_req_ids == {"B", "C"}
    assert out1.num_scheduled_tokens == {"A": 1}
    assert sched.waiting.ids() == []
    rest = sched.run_until_idle()
    assert len(sched.requests["A"].output_tokens) == 3
    assert sched.requests["A"].finish_step == 2

    with pytest.raises(KeyError, match="unknown request_id"):
        sched.abort_request("NOPE")
    with pytest.raises(ValueError, match="already finished"):
        sched.abort_request("A")
    with pytest.raises(ValueError, match="already finished"):
        sched.abort_request("B")


def test_abort_before_first_schedule():
    sched = mini.MiniScheduler(max_num_batched_tokens=8, max_num_seqs=2)
    sched.add_request("D", prompt_len=4, max_tokens=1)
    sched.abort_request("D")
    out = sched.schedule()
    assert out.scheduled == [] and out.finished_req_ids == {"D"}
    assert not sched.has_unfinished_requests


def test_sampled_token_override_and_finish_id_delay():
    sched = mini.MiniScheduler(
        max_num_batched_tokens=8, max_num_seqs=2, block_size=4, num_blocks=6
    )
    sched.add_request("A", prompt_len=4, max_tokens=1)
    sched.add_request("B", prompt_len=4, max_tokens=2)
    out0, upd0 = _step(sched, sampled_tokens={"A": 42, "B": 43})
    assert upd0.sampled_tokens == {"A": 42, "B": 43}
    assert upd0.finished_now == ["A"]
    assert out0.finished_req_ids == set()  # 本拍还没结束任何请求
    out1, upd1 = _step(sched, sampled_tokens={"B": 44})
    assert out1.finished_req_ids == {"A"}  # 下一拍才带出
    assert upd1.sampled_tokens == {"B": 44}
    assert upd1.finished_now == ["B"]
    assert sched.requests["A"].output_tokens == [42]
    assert sched.requests["B"].output_tokens == [43, 44]


# ---------- 非法参数与内部队列边界 ----------
def test_constructor_and_request_validation():
    with pytest.raises(ValueError, match="max_num_batched_tokens"):
        mini.MiniScheduler(max_num_batched_tokens=0)
    with pytest.raises(ValueError, match="max_num_seqs"):
        mini.MiniScheduler(max_num_seqs=0)
    with pytest.raises(ValueError, match="block_size"):
        mini.MiniScheduler(block_size=0)
    with pytest.raises(ValueError, match="num_blocks"):
        mini.MiniScheduler(num_blocks=0)
    with pytest.raises(ValueError, match="policy"):
        mini.MiniScheduler(policy="lifo")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be >="):
        mini.MiniScheduler(max_num_batched_tokens=2, max_num_seqs=4)

    sched = mini.MiniScheduler()
    with pytest.raises(ValueError, match="non-empty"):
        sched.add_request("", prompt_len=4, max_tokens=1)
    with pytest.raises(ValueError, match="prompt_len"):
        sched.add_request("A", prompt_len=0, max_tokens=1)
    with pytest.raises(ValueError, match="max_tokens"):
        sched.add_request("A", prompt_len=4, max_tokens=0)
    sched.add_request("A", prompt_len=4, max_tokens=1)
    with pytest.raises(ValueError, match="duplicate"):
        sched.add_request("A", prompt_len=4, max_tokens=1)


def test_block_pool_and_queue_edges():
    pool = mini.SimpleBlockPool(num_blocks=2)
    assert pool.allocate(0) == []
    with pytest.raises(ValueError, match="non-negative"):
        pool.allocate(-1)
    blocks = pool.allocate(2)
    assert blocks == [0, 1] and pool.free_blocks == 0
    assert pool.allocate(1) is None
    pool.free(blocks[:1])
    assert pool.allocate(1) == [0]
    pool.free([0])
    with pytest.raises(RuntimeError, match="double free"):
        pool.free([0])
    with pytest.raises(IndexError, match="outside"):
        pool.free([9])
    with pytest.raises(ValueError, match="positive"):
        mini.SimpleBlockPool(0)

    for policy in ("fcfs", "priority"):
        q = mini.WaitingQueue(policy)
        with pytest.raises(IndexError, match="empty"):
            q.peek()
        with pytest.raises(IndexError, match="empty"):
            q.pop()
        req = mini.MiniRequest("R", 1, 1)
        with pytest.raises(ValueError, match="not in waiting"):
            q.remove(req)
