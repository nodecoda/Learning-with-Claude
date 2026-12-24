# 练习 D — mini-VLLM III：把分页 KV 与调度器接到小模型

> **目标**：在 CPU 上把前几章的零件接成一个可复用的 `mini_vllm` 包：分页 KV 池、带 refcount 与前缀缓存的 `BlockManager`、支持 chunked prefill 与 recompute 抢占的 `MiniScheduler`、使用 block table 读写 KV 的 `PagedAttention`、小 GPT `ModelRunner`，以及流式输出引擎；并用无 KV cache 的朴素贪心实现逐 token 对拍。

## 背景与动机

前面的章节分别讲了账本、分页、调度、抢占、ModelRunner 与采样，但单独看每一块都容易停在「概念懂了」。真正读懂 V1 引擎，关键在接口之间的契约：调度器只决定「这一步哪些请求各算多少个 token」，它不碰 K/V；ModelRunner 把 `SchedulerOutput` 翻译成 `input_ids / positions / block_table / slot_mapping / seq_len`；分页 attention 把新 K/V 写进物理槽位，再按 block table 拼出历史 K/V；采样器在 prefill 追平后才拿到 logits，把 token 交给调度器更新状态。

本练习把这套链路压缩成一个自包含的 `mini_vllm` 包，只依赖 `torch` 与标准库，不启动真实 vLLM 引擎，也不加载 `facebook/opt-125m`。模型是固定 seed 随机初始化的 2 层 GQA 小 GPT（`d_model=64`、4 个 query head、2 个 KV head、`head_dim=16`、词表 97、float32），在 CPU 上快速跑完。真实小模型权重只在延伸挑战中作为可选 `guided` 路径出现。

本练习与章节的对应关系如下：

| 章节 | 真实 vLLM 概念 | `mini_vllm` 对应实现 |
|---|---|---|
| Ch 06 paged memory model | 逻辑块到物理块的映射 | `attention.py` 的 `build_slot_mapping`、`PagedKVCache` |
| Ch 07 block lifecycle | refcount、空闲队列、block 生命周期 | `block_manager.py` 的 `BlockManager.allocate/free` |
| Ch 08 prefix caching | 链式 hash、完整块复用 | `BlockManager.find_prefix/cache_full_blocks` |
| Ch 09 paged attention | 按 block table gather K/V、因果 mask | `causal_attention`、`MiniGPT.forward_paged` |
| Ch 12 continuous batching | 每步重新组 batch | `MiniScheduler.schedule` 的 running/waiting 两段扫描 |
| Ch 13 V1 scheduler | FCFS、token budget、`max_num_seqs` | `scheduler.py` 的 `MiniScheduler` |
| Ch 14 preemption | recompute 式抢占与恢复 | `_preempt_request`、`PREEMPTED` 回 waiting 队首 |
| Ch 18 model runner inputs | 调度结果翻译为分页输入张量 | `model_runner.py` 的 `ForwardSpec` 与 `MiniModelRunner` |
| Ch 21 sampling and output | greedy argmax、流式 token 事件 | `engine.py` 的 `step/generate` 与 `TokenEvent` |

整条数据流为：

```text
add_request
    -> MiniScheduler.schedule() -> SchedulerOutput
    -> MiniModelRunner.build_forward_specs() -> ForwardSpec*
    -> MiniGPT.forward_paged() <-> PagedKVCache / block_table
    -> argmax logits -> MiniScheduler.update_from_output()
    -> TokenEvent* -> MiniVLLMEngine.generate()
```

需要如实说明两处教学简化。第一，`MiniModelRunner.execute` 在 Python 循环里逐请求执行分页 forward，没有把 batch 拼成 padded 张量，也没有 CUDA graph；它保留了调度输出到分页输入的翻译边界，这正是读者最该看清的接口。第二，本练习不做温度、top-p 或随机采样，所有路径都用 `argmax`，这样引擎输出才能与朴素实现做精确对拍。

## 任务规格

实作写成以下文件，`mini_vllm/` 是可在 Final Project 中继续复用的包，后面的两个脚本是演示与验收测试：

```text
ml/vllm/code/
  mini_vllm/
    __init__.py        公共 API 导出
    attention.py       slot mapping、因果 attention、PagedKVCache
    block_manager.py   物理块池、refcount、空闲队列、前缀 hash
    scheduler.py       Request、running/waiting、预算、抢占
    model_runner.py    MiniGPT、ForwardSpec、MiniModelRunner、naive_greedy
    engine.py          MiniVLLMEngine、TokenEvent、统计
  practice_d_mini_vllm.py
  practice_d_tests.py
```

### 模块契约

1. **`attention.py`**：实现 `cdiv`、`build_slot_mapping`、`causal_attention`、`PagedKVCache`。槽位公式固定为 `slot = block_table[pos // block_size] * block_size + pos % block_size`。KV 池形状为 `[layers, num_blocks * block_size, kv_heads, head_dim]`，新池用 NaN 填充；写入时拒绝重复槽位，读取遇到未写 NaN 槽位直接报错。`causal_attention` 支持 GQA 与空 query，query 位置为 `p` 时只能看见 `key_pos <= p`。
2. **`block_manager.py`**：实现 `BlockManager`。`allocate(n)` 从空闲队列取块，返回 `None` 表示不够；`free` 递减 refcount，未缓存块回队头，缓存块回队尾；前缀探测只匹配完整块，且遵循真实 V1 的保守规则，长度为 `L` 的序列最多命中 `(L - 1) // block_size` 个块，至少留一个 token 重算以取得 logits。已缓存块不可再写，写前由 `assert_writable` 守卫。
3. **`scheduler.py`**：实现 `RequestStatus`、`Request`、`ScheduledRequest`、`SchedulerOutput`、`UpdateResult`、`MiniScheduler`。调度顺序先是 running，再是 waiting；预算耗尽即停；running 分配失败时按 FCFS 抢占 `running[-1]`，把 victim 的块全部释放、`num_computed_tokens` 归零、状态置为 `PREEMPTED` 并放到 waiting 队首；本步发生抢占则跳过 waiting。只有 `num_computed_tokens == num_tokens` 的 chunk 才接受采样 token。
4. **`model_runner.py`**：实现 `MiniGPTConfig`、`MiniGPT`、`ForwardSpec`、`MiniModelRunner`、`naive_greedy`。`forward_full` 与 `forward_paged` 使用同一组权重，前者无 KV cache 重算整段，后者写当前 chunk 的 K/V 再按 block table gather 整段历史 K/V。`naive_greedy` 每步调用 `forward_full` 并 argmax，作为对拍基线。
5. **`engine.py`**：实现 `MiniVLLMEngine`、`TokenEvent`、`GenerationResult`、`EngineStats`、`StepResult`。`step()` 完成一轮调度、执行、采样与状态更新；`generate()` 用生成器在采样后立即 yield；`run()` 收集所有完成结果。`add_request` 须拒绝空 prompt、越界 token、非正整数 `max_tokens`、重复 id，以及 `len(prompt) + max_tokens - 1 > max_model_len`。

### 验收标准

- 单请求生成 5 个 token，输出与 `naive_greedy` 完全一致，流式事件 `token_index` 从 0 递增，最后一个事件 `finished=True`。
- 分页 forward 与 full forward 在同一 prompt 上最后一个位置的 logits 最大绝对误差小于 `1e-6`，argmax 一致。
- 三请求批量在 `max_num_batched_tokens=8`、`max_num_seqs=4`、`block_size=4` 下与朴素贪心逐 token 一致，统计显示 `max_batch_size=3`。
- chunked prefill 在预算 4、prompt 长度 10 时分成 `4 + 4 + 2` 三段；前两段不产 token，第三段结束才采样。
- 两个请求共享 8 token 前缀时，第二个请求 `prefix_cached_tokens=8`、`num_hits=2`，生成结果仍与朴素贪心一致。
- 三请求在 6 个块、预算 3 的小池中触发抢占，victim 的 `num_computed_tokens` 为 0 且 `block_table` 为空；恢复重算后三个请求都生成 10 个正确 token，各请求抢占次数之和等于引擎统计。
- pytest 覆盖正常路径、边界条件与非法输入；非法输入必须抛异常，不能静默产出错误 token。

## 期望输出范例

以下是本机真实运行的演示脚本输出（仅省去空行，数值原样保留；依赖 `seed=11`、`torch 2.14.0+cpu` 与 `block_size=4`）：

```text
$ .scratch/vllm-env/bin/python ml/vllm/code/practice_d_mini_vllm.py
torch=2.14.0+cpu
model: layers=2 d_model=64 heads=4 kv_heads=2 head_dim=16 vocab=97
== 1. 单请求流式生成、logits 对拍与朴素贪心对拍 ==
prompt=[3, 1, 4, 1, 5, 9, 2, 6]
stream (step, index, token, finished)=[(1, 0, 83, False), (2, 1, 71, False), (3, 2, 86, False), (4, 3, 71, False), (5, 4, 33, True)]
engine_tokens=[83, 71, 86, 71, 33]
naive_tokens =[83, 71, 86, 71, 33] exact=True
single_request_stats=EngineStats(steps=5, total_preemptions=0, prefix_hit_tokens=0, scheduled_tokens=12, max_batch_size=1)
paged_vs_full max_abs_diff=8.941e-08 argmax=83/83 same=True
== 2. 批量请求：连续批处理与逐 token 对拍 ==
A: prompt_len=8 tokens=[83, 71, 86, 71] exact=True finish=length
B: prompt_len=3 tokens=[41, 82, 0, 39] exact=True finish=length
C: prompt_len=7 tokens=[85, 83, 71, 86] exact=True finish=length
batch_stats steps=6 max_batch_size=3 scheduled_tokens=27
== 3. 前缀共享：共享 2 个完整块（8 token） ==
P1 tokens=[86, 71, 33] prefix_cached_tokens=0
P2 tokens=[5, 41, 82] prefix_cached_tokens=8 exact=True
stats prefix_hit_tokens=8 block_hits=2 block_size=4
== 4. 抢占与 recompute 后继续生成（6 块，block_size=4，预算=3） ==
preemption_steps=[(8, ('C',)), (10, ('B',))]
A: preemptions=0 tokens=[41, 11, 11, 83, 41, 5, 41, 11, 33, 41] exact=True
B: preemptions=1 tokens=[72, 86, 11, 83, 71, 86, 71, 82, 24, 96] exact=True
C: preemptions=1 tokens=[72, 86, 81, 0, 71, 86, 73, 46, 49, 60] exact=True
preempt_stats total_preemptions=2 steps=26 scheduled_tokens=55
== 5. 非法输入：真实异常 ==
empty prompt -> ValueError: prompt_token_ids must be non-empty
token out of vocab -> ValueError: prompt token id outside vocab_size=97
budget < max_num_seqs -> ValueError: max_num_batched_tokens must be >= max_num_seqs
short block_table -> IndexError: logical block 1 not mapped by block_table
```

怎么读这份输出：

- 第 1 节中 prefill 一次处理 8 个 prompt token 并采出第 0 个输出，随后 4 步 decode 每步只算 1 个新位置，因此 `scheduled_tokens = 8 + 4 = 12`。分页路径与 full 路径的 logits 误差 `8.941e-08` 只是浮点求和顺序差异。
- 第 2 节三个请求的 prompt 长度分别为 8、3、7，生成 4 个 token 共需调度 `8+3+7 + 3*(4-1) = 27` 个输入位置，6 步内完成，说明新请求能在旧请求 decode 的同时进入 batch。
- 第 3 节第一个请求跑完后，两个完整块被缓存；第二个请求命中 8 个 token，因此 `num_hits=2`。注意它仍会重算未命中部分，而不是直接复用 partial block。
- 第 4 节小池只有 6 个块，3 个请求各 5 token 起步就需要 3 个块，继续 decode 到需要更多块时触发两次抢占；victim 被清空进度后重新 prefill，最终 token 仍逐个一致。
- 第 5 节给出真实异常文本，说明错误在入口被拦截，而不是在 attention 里产生 NaN。

验收测试的真实结果：

```text
$ .scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/practice_d_tests.py
...................                                                      [100%]
19 passed in 1.15s
```

## 如果你卡住了

- 先把分页前向单独跑通：一个短 prompt 走 `forward_paged`，和 `forward_full` 比较最后位置 logits；若误差大，先查 slot mapping 与 `block_table` 长度，不要急着接调度器。
- 用 `cdiv(seq_len, block_size)` 核对每个请求应持有的块数，逐位置写出 `logical = pos // block_size` 与 `physical = block_table[logical]`，确认未写槽位在 gather 时会被 NaN 守卫抓住。
- 调度器按两段写：先遍历 running，再尝试 waiting；记住「本步发生过抢占就不接纳 waiting」，否则容易在同一步把刚释放的块又分出去。
- chunked prefill 的判据不是「本步是否是第一步」，而是 `num_computed_tokens == num_tokens`；没追平就不应该返回 logits，更不应该采样。
- 前缀命中后，该请求的 `block_table` 里既有共享块又有新分配块；共享块 refcount 上升且绝不能写，只有新块能接收本 chunk 的 K/V。若命中数不符合预期，检查是否保留了最后一个 token 重算。

## 实作步骤建议

### Step 1：先写 `attention.py`

实现 `cdiv` 与 `build_slot_mapping`，用一个 3 块、`block_size=4` 的手算例子核对 `[3, 4, 7, 8] -> [11, 0, 3, 4]`。然后实现 `PagedKVCache`：构造时全填 NaN，`write_layer` 写入当前 chunk，`slots_for_request` 按逻辑顺序展开物理槽位，`gather_layer` 读取后做 NaN 检查。最后写 `causal_attention`，确认 `q_len=0` 返回空张量，且 GQA 中每个 KV head 对应一组 query head。

### Step 2：写 `block_manager.py`

先实现 `allocate/free` 与 `assert_invariants`，再实现链式 hash、`find_prefix`、`acquire_prefix_blocks`、`cache_full_blocks`。时刻维持三条不变式：空闲块不在任何请求的 block table 中；refcount 为 0 的块必在空闲队列；有 `block_hash` 的块才能被 `find_prefix` 返回。写 `cache_full_blocks` 时要处理「同内容已有缓存」的情况，不能重复登记。

### Step 3：写 `scheduler.py`

先把 `Request`、`ScheduledRequest`、`SchedulerOutput` 定义清楚，再实现 `schedule` 的 running 段、waiting 段。预算是硬上限，`scheduled` 中 token 总数不能超过 `max_num_batched_tokens`。抢占后把 victim 放回 waiting 队首并把 `num_computed_tokens` 归零；恢复时它需要从 0 重新 prefill。最后实现 `update_from_output`，只在追平 `num_tokens` 时追加采样 token，达到 `max_tokens` 时释放块并标记完成。

### Step 4：写 `model_runner.py` 与 `engine.py`

用 `torch.nn` 搭 2 层 GQA 小 GPT，固定 seed 初始化并关闭梯度。`forward_full` 用于对拍，`forward_paged` 在每个 layer 先写新 K/V 再 gather。`MiniModelRunner.build_forward_specs` 把每个 `ScheduledRequest` 翻译成 `ForwardSpec`；`MiniVLLMEngine.step` 串起调度、写前检查、执行、缓存满块、argmax、更新与事件生成。事件要在采样后立即产生，`generate()` 才能做到流式。

### Step 5：写演示与测试

演示脚本至少包含单请求、批量、前缀共享、抢占恢复与非法输入五节；每节输出可与朴素贪心比较。测试文件把各节变成断言：正常路径检查 token 一致，边界检查 chunk 切分、`max_num_seqs`、前缀保留最后 token 与 NaN 守卫，非法路径检查异常类型与消息关键词。全部通过后再写正文结论。

## 完整参考解答

<details>
<summary>点开参考实作</summary>

完整可跑参考实现已经写入仓库，包本身共 900 行，演示 202 行，测试 380 行，未依赖 vLLM、transformers 或 GPU：

```text
ml/vllm/code/mini_vllm/__init__.py           10 行
ml/vllm/code/mini_vllm/attention.py         132 行
ml/vllm/code/mini_vllm/block_manager.py     175 行
ml/vllm/code/mini_vllm/scheduler.py         234 行
ml/vllm/code/mini_vllm/model_runner.py      205 行
ml/vllm/code/mini_vllm/engine.py            144 行
ml/vllm/code/practice_d_mini_vllm.py        202 行
ml/vllm/code/practice_d_tests.py            380 行
```

可从此仓库根目录直接运行：

```bash
.scratch/vllm-env/bin/python -m py_compile \
  ml/vllm/code/mini_vllm/*.py \
  ml/vllm/code/practice_d_mini_vllm.py \
  ml/vllm/code/practice_d_tests.py
.scratch/vllm-env/bin/python ml/vllm/code/practice_d_mini_vllm.py
.scratch/vllm-env/bin/python -m pytest -q ml/vllm/code/practice_d_tests.py
```

下面是决定行为的核心代码段（均为对应文件的节选，省略部分入口校验与统计更新），完整文件可直接对照阅读。

**1. 槽位公式与分页 KV 池**（[`attention.py`](./code/mini_vllm/attention.py)）：

```python
def build_slot_mapping(
    positions: Sequence[int], block_table: Sequence[int], block_size: int, num_blocks: int
) -> list[int]:
    if block_size <= 0 or num_blocks <= 0:
        raise ValueError("block_size and num_blocks must be positive")
    slots: list[int] = []
    for pos in positions:
        if pos < 0:
            raise ValueError(f"position must be non-negative, got {pos}")
        logical = pos // block_size
        if logical >= len(block_table):
            raise IndexError(f"logical block {logical} not mapped by block_table")
        phys = block_table[logical]
        if phys < 0 or phys >= num_blocks:
            raise IndexError(f"physical block {phys} outside [0, {num_blocks})")
        slots.append(phys * block_size + pos % block_size)
    if len(set(slots)) != len(slots):
        raise ValueError(f"duplicate physical slot in mapping: {slots}")
    return slots
```

`PagedKVCache` 以 NaN 初始化 `k/v`，`gather_layer` 在返回前执行：

```python
k, v = self.k[layer, idx], self.v[layer, idx]
if torch.isnan(k).any() or torch.isnan(v).any():
    raise RuntimeError("gather read an unwritten slot (NaN guard)")
return k, v
```

**2. 前缀探测与共享块获取**（[`block_manager.py`](./code/mini_vllm/block_manager.py)）：

```python
def find_prefix(self, token_ids: Sequence[int]) -> tuple[list[int], int]:
    if not self.enable_prefix_cache:
        return [], 0
    token_tuple = tuple(token_ids)
    n_full = (len(token_tuple) - 1) // self.block_size
    matched: list[int] = []
    parent: BlockHash | None = None
    for i in range(max(0, n_full)):
        chunk = token_tuple[i * self.block_size : (i + 1) * self.block_size]
        h = self.hash_fn(parent, chunk)
        block_id = self.hash_to_block_id.get(h)
        if block_id is None:
            break
        block = self._get(block_id)
        if block.block_hash != h or block.tokens != chunk:
            break
        matched.append(block_id)
        parent = h
    return matched, len(matched) * self.block_size

def acquire_prefix_blocks(self, block_ids: Sequence[int]) -> None:
    for block_id in block_ids:
        block = self._get(block_id)
        if block.block_hash is None:
            raise ValueError(f"block {block_id} is not cached")
        if block.ref_cnt == 0:
            self.free_queue.remove(block_id)
            block.in_free_queue = False
        block.ref_cnt += 1
        self.num_hits += 1
```

**3. 抢占与 waiting 接纳**（[`scheduler.py`](./code/mini_vllm/scheduler.py)）：

```python
def _preempt_request(self, req: Request) -> None:
    self._release_blocks(req)
    req.num_computed_tokens = 0
    req.status = RequestStatus.PREEMPTED
    req.num_preemptions += 1
    self.total_preemptions += 1
    self.waiting.appendleft(req)
```

running 段分配失败时，弹出 `running[-1]` 作为 victim；若 victim 就是当前请求，则本步跳过它。调度末尾只有在 `not preempted` 时才扫描 waiting，并处理前缀命中：

```python
# 第二段：本步有抢占则跳过 waiting；waiting 分配失败不抢占 running。
if not preempted:
    while self.waiting and token_budget > 0 and len(self.running) < self.max_num_seqs:
        req = self.waiting[0]
        if req.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
            raise RuntimeError(f"bad waiting request {req.request_id}")
        old_hit = req.prefix_cached_tokens
        if not req.block_table and req.num_computed_tokens == 0:
            cand_blocks, cand_tokens = self.block_manager.find_prefix(req.all_token_ids)
        else:
            cand_blocks, cand_tokens = [], req.num_computed_tokens
        projected = cand_tokens if not req.block_table else req.num_computed_tokens
        gap = req.num_tokens - projected
        if gap <= 0:
            raise RuntimeError(f"waiting request {req.request_id} has gap <= 0")
        if not self.enable_chunked_prefill and gap > token_budget:
            break
        n = min(gap, token_budget)
        acquired: list[int] = []
        if not req.block_table and cand_blocks:
            self.block_manager.acquire_prefix_blocks(cand_blocks)
            acquired, req.block_table = list(cand_blocks), list(cand_blocks)
            req.num_computed_tokens = cand_tokens
            req.prefix_cached_tokens += cand_tokens
        if self._allocate_for(req, req.num_computed_tokens + n) is None:
            if acquired:
                self.block_manager.free(acquired)
                req.block_table.clear()
                req.num_computed_tokens, req.prefix_cached_tokens = 0, old_hit
            break
        self.waiting.popleft()
        req.status = RequestStatus.RUNNING
        self.running.append(req)
        scheduled.append(ScheduledRequest(req.request_id, n, req.num_computed_tokens, True))
        token_budget -= n
```

`schedule()` 在返回前统一执行 `req.num_computed_tokens += s.num_scheduled_tokens`；`update_from_output` 只在 `num_computed_tokens == num_tokens` 时接受采样结果。

**4. 调度输出到分页输入**（[`model_runner.py`](./code/mini_vllm/model_runner.py)）：

```python
for s in scheduler_output.scheduled:
    req = requests[s.request_id]
    start, end = s.num_computed_before, s.num_computed_before + s.num_scheduled_tokens
    positions = tuple(range(start, end))
    block_table = tuple(req.block_table[: cdiv(end, self.block_size)])
    slot_mapping = tuple(build_slot_mapping(
        positions, block_table, self.block_size, self.kv_cache.num_blocks
    ))
    specs.append(ForwardSpec(
        req.request_id, req.all_token_ids[start:end], positions, slot_mapping,
        block_table, end, end == req.num_tokens,
    ))
```

`MiniBlock.forward_paged` 对每一层先写当前 chunk，再 gather 全序列历史：

```python
def forward_paged(self, layer, x, positions, slot_mapping, block_table, kv_cache, seq_len):
    h = self.norm1(x)
    q = self._split(self.q_proj(h), self.cfg.n_heads)
    k_new = self._split(self.k_proj(h), self.cfg.n_kv_heads)
    v_new = self._split(self.v_proj(h), self.cfg.n_kv_heads)
    kv_cache.write_layer(layer, slot_mapping, k_new, v_new)
    k_all, v_all = kv_cache.gather_layer(layer, block_table, seq_len)
    attn = causal_attention(q, k_all, v_all, positions)
    x = x + self.o_proj(attn.reshape(x.shape[0], -1))
    return x + self._mlp(x)
```

**5. 引擎单步与流式生成**（[`engine.py`](./code/mini_vllm/engine.py)）：

```python
def step(self) -> StepResult:
    if not self.scheduler.has_unfinished_requests:
        raise RuntimeError("step() called with no unfinished requests")
    sched_out = self.scheduler.schedule()
    self._validate_writable(sched_out)
    runner_out = self.runner.execute(sched_out, self.scheduler.requests)
    for s in sched_out.scheduled:
        req = self.scheduler.requests[s.request_id]
        self.scheduler.block_manager.cache_full_blocks(
            req.block_table, req.all_token_ids, req.num_computed_tokens
        )
    sampled = {
        req_id: int(torch.argmax(logits).item())
        for req_id, logits in runner_out.logits.items()
    }
    update = self.scheduler.update_from_output(sched_out, sampled)
    events = []
    for req_id, token in update.sampled_tokens.items():
        req = self.scheduler.requests[req_id]
        events.append(TokenEvent(
            req_id, token, len(req.output_token_ids) - 1, sched_out.step,
            req.status == RequestStatus.FINISHED_LENGTH_CAPPED, req.finish_reason,
        ))
    # 更新 EngineStats 后返回 StepResult
```

写前守卫若被故意绕过，会得到真实异常。下面把已缓存块当可写块调用：

```text
$ PYTHONPATH=ml/vllm/code .scratch/vllm-env/bin/python - <<'PY'
from mini_vllm import BlockManager
m = BlockManager(4, 4)
b = m.allocate(1)
m.cache_full_blocks(b, [1, 2, 3, 4], 4)
try:
    m.assert_writable(b)
except Exception as exc:
    print(f'{type(exc).__name__}: {exc}')
PY
RuntimeError: block 0 not writable (ref_cnt=1, cached=True)
```

这个错误对应 Ch 07 的边界：共享块可能同时属于多个请求，写入会污染其他请求的 K/V，所以必须在执行前拦截。

</details>

## 测试用例

测试文件为 [`practice_d_tests.py`](./code/practice_d_tests.py)，19 项全部通过。覆盖结构如下：

| 类别 | 用例 | 输入或触发 | 预期 |
|---|---|---|---|
| 正常 | 单请求流式 | prompt 8 token，生成 5 个 | 与 `naive_greedy` 一致；事件 index 0..4；末事件完成 |
| 正常 | 分页与 full 对拍 | 同一 prompt 走两条 forward | logits `allclose(atol=1e-6)`，argmax 相同 |
| 正常 | 批量连续批处理 | A/B/C 三请求，预算 8 | 三份 token 全对；`steps=6`、`max_batch_size=3` |
| 正常 | 前缀共享 | 两请求共享 8 token 前缀 | 第二请求命中 8 token、`num_hits=2`、token 全对 |
| 正常 | 抢占后恢复 | 6 块、预算 3、三请求生成 10 token | 抢占者进度清零；恢复后 token 全对；总抢占数一致 |
| 边界 | chunked prefill | prompt 10、预算 4 | 分 `4+4+2`；前两段无事件，第三段才采样 |
| 边界 | 关闭 chunked prefill | prompt 7、预算 5 | 本步不调度，请求保持 WAITING |
| 边界 | `max_num_seqs` 限流 | 3 个 1-token 请求、上限 2 | 只调度 A/B，C 留在 waiting |
| 边界 | 前缀保留最后 token | 已缓存 8 token，分别探测长度 8/9 | 命中 4/8，探测只读不增 `num_hits` |
| 边界 | 块生命周期 | 分配、释放、重复释放 | 队列与 refcount 一致，二次释放抛 `DoubleFreeError` |
| 边界 | 非整除 slot 映射 | positions `[3,4,7,8]`，block table `[2,0,1]` | 得到 `[11,0,3,4]` |
| 边界 | GQA 与空 query | 构造 4 query head、2 KV head | 因果 mask 生效，空 query 返回零长度张量 |
| 边界 | NaN 守卫与短表 | 未写槽位 gather、重复物理块、短 block table | 分别抛 `RuntimeError`、`ValueError`、`IndexError` |
| 边界 | 长度上限临界 | `max_model_len=6`，prompt 5 | `max_tokens=3` 拒绝，`max_tokens=2` 接受 |
| 非法 | 非法 prompt | 空、负数、越界、bool | 抛 `ValueError` 或 `TypeError` |
| 非法 | 非法生成参数 | `max_tokens` 为 0、-1、bool | 抛 `ValueError` 或 `TypeError` |
| 非法 | 重复请求 id | 同一 id 添加两次 | `ValueError: duplicate request_id` |
| 非法 | 预算与并发非法 | `budget=2 < max_num_seqs=4` | `ValueError: ... >= max_num_seqs` |
| 非法 | 无请求空步 | 空引擎调用 `step()` | `RuntimeError: ... no unfinished requests` |
| 非法 | 分页输入非法 | 槽位越界、重复、负位置、非法 KV 形状 | 对应异常，不静默执行 |
| 非法 | 采样契约破坏 | chunk 未追平却提交采样 | `ValueError: unexpected sampled token` |
| 非法 | 配置或模型输入非法 | 维度不整除、空 token、非连续 positions | 构造或前向阶段直接报错 |

测试不依赖耗时阈值，也不启动服务；在同一 CPU 环境下结果确定性可复现。

## 延伸挑战（加分）

1. **采样策略与可复现性**：给 `MiniVLLMEngine` 增加 temperature、top-k、top-p 与 per-request seed；继续保持 greedy 模式走独立快路径，确保现有对拍测试不变。
2. **copy-on-write 与更细的前缀统计**：记录每步命中的物理块、节省的 prefill token 与 cache eviction 次数；尝试在 partial block 上实现 COW，并写测试证明共享块不会互相污染。
3. **更接近 V1 的 batch 执行**：把 `MiniModelRunner.execute` 的逐请求循环改成按 token 维拼接的 padded batch，输出位置用 mask 对齐，并验证与现有实现逐 token 一致。
4. **真实 `facebook/opt-125m` smoke（`guided`，本机未实测）**：本练习只用随机小 GPT 验证机制；若要在 CPU 上接真实权重，需要额外安装对应 `transformers` 版本、加载 tokenizer 与 OPT 配置，把 `forward_full` 换成模型的单步 logits 接口并复用同一调度器与 block table。不要在课程测试中长时间占用引擎，也不要在没有 `transformers` 权重缓存时伪造结果。
5. **zero-copy 诊断与故障注入**：故意让 victim 的 `block_table` 未清空、或让 `find_prefix` 匹配 partial block，观察哪一个不变量或测试先失败；把失败模式补成回归测试。

## 自我检核

- [ ] 我能解释为什么 `slot = block_table[pos // block_size] * block_size + pos % block_size`，并用一个非整除例手算验证。
- [ ] 我能说清 `block_table` 的逻辑索引与物理块号为何不能混淆，以及 `slots_for_request` 为什么要检查重复物理块。
- [ ] 我能画出 `MiniScheduler.schedule` 的两段扫描，并解释抢占发生在 running 段时为何本步跳过 waiting。
- [ ] 我能解释 chunked prefill 下为什么只有 `num_computed_tokens == num_tokens` 的请求才产生 logits 和 token。
- [ ] 我能说明 preemption 为什么选择释放块并 `num_computed_tokens=0`，而不是把 K/V 换出到别处；恢复时如何继续生成。
- [ ] 我能解释前缀命中为什么至少保留最后一个 token 重算，以及共享块为什么不能写。
- [ ] 我跑通了演示与 19 项 pytest，能贴出单请求、批量、前缀共享、抢占恢复与非法输入的真实输出。
- [ ] 我能指出本实现与真实 V1 的差异：逐请求 forward、无 GPU batch、无随机采样、无异步引擎。

## 延伸阅读

- **[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)** — Kwon et al., SOSP 2023
  - **读哪里**：第 3、4 节与 Figure 4–8，重点看 logical block table、physical block 与 copy-on-write 的图。
  - **学什么**：分页 KV、内部/外部碎片与共享前缀的原始动机。
  - **前提**：读完 Ch 06–09，理解 attention 中 K/V 的 shape。
  - **与本练习关系**：解释 `build_slot_mapping`、`PagedKVCache` 与 block table gather 的出处。
- **[vLLM v0.35.0 `vllm/v1/core/sched/scheduler.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py)**
  - **读哪里**：`schedule()` 中 running 队列扫描、waiting 队列接纳、preempt 分支与 `update_from_output()`。
  - **学什么**：真实 V1 如何把 token budget、`max_num_seqs`、chunked prefill 与抢占组合在一起。
  - **前提**：能分清 `SchedulerOutput` 与 `ModelRunnerOutput` 的字段。
  - **与本练习关系**：`MiniScheduler` 按同一控制流压缩实现，便于逐行映射。
- **[vLLM v0.35.0 `vllm/v1/worker/gpu/model_runner.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/model_runner.py)**
  - **读哪里**：从 scheduler metadata 生成 input batch 的部分，以及 KV cache slot mapping 的处理。
  - **学什么**：真实 ModelRunner 怎样把请求级调度结果转成设备端张量与元数据。
  - **前提**：先读 Ch 18 的 `ForwardSpec` 概念；GPU 路径本身为 `guided`。
  - **与本练习关系**：`MiniModelRunner.build_forward_specs` 是这套翻译的 CPU 教学版。
- **[vLLM v0.35.0 `vllm/v1/attention/backend.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/backend.py)**
  - **读哪里**：`AttentionBackend` 抽象与 `AttentionMetadata` 相关定义，关注 block table 与 slot mapping 如何传入 backend。
  - **学什么**：attention 后端与 KV cache 管理的边界。
  - **前提**：了解 Ch 09、Ch 20 的 attention backend 分类。
  - **与本练习关系**：对照 `PagedKVCache` 与 `causal_attention` 之间的接口。
- **[vLLM V1 用户指南（v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/usage/v1_guide.md)**
  - **读哪里**：V1 默认行为、prefix caching、chunked prefill 与已知限制。
  - **学什么**：这些机制在真实服务中的开关与默认值，避免把教学简化当成生产行为。
  - **前提**：完成 Ch 12–14 与 Ch 18。
  - **与本练习关系**：解释为什么小实现要保留 chunked prefill 与完整块前缀缓存，但可以省略采样与并行。

→ [Ch 25 — 服务栈与 OpenAI 兼容 API](./25-serving-stack.md)
