# Ch 18 — ModelRunner 与输入张量：从 SchedulerOutput 到 batch 张量

> **目标**：看懂 V1 调度器交出的 `SchedulerOutput` 如何被 `GPUModelRunner` 翻译成模型前向需要的 `input_ids`、`positions`、`seq_lens`、`query_start_loc`、`block_table`、`slot_mapping` 与 `CommonAttentionMetadata`；能画出 `prepare_inputs`、`prepare_attn`、`initialize_kv_cache`、`execute_model` 之间的调用关系，并亲手模拟两个请求的 batch 组装。

> **环境**：vLLM 0.35.0（V1 引擎，V0 已弃用），Linux x86_64 CPU 后端（`vllm 0.35.0+cpu`、`torch 2.14.0+cpu`、`TRITON_DEFAULT_BACKEND=cpu`）。本章的 CPU 实测来自 `ml/vllm/code/18_inputs_sim.py`；GPU 专属的 CUDA graph 与 Triton kernel 路径标 `guided`。

> 如果你对 `SchedulerOutput` 里每个字段怎么被调度器填出来还不熟，先回看 [Ch 13 — V1 Scheduler 源码](./13-v1-scheduler-source.md) 的「调度输出」相关小节；对 `block_table` 与 `slot_mapping` 的分页直觉不熟，先回看 [Ch 06 — 分页内存模型](./06-paged-memory-model.md)。

## 为什么需要这个？

调度器（Scheduler）与模型（Model）之间隔着一层翻译，这层翻译由 ModelRunner 完成。

调度器看到的是**请求、本步各跑几个 token、这些 token 落在哪些逻辑块上**：`SchedulerOutput` 的 `num_scheduled_tokens` 是 `dict[str, int]`；其 `scheduled_new_reqs` 里的 `NewRequestData` 再携带 `block_ids` 与每个请求的 `num_computed_tokens`（`vllm/v1/core/sched/output.py:245-283`、`:42-51`）。这些适合做账，不适合直接送进 GPU kernel。

模型看到的是**一维连续 token、每个 token 的位置与 KV 物理槽位、每个请求的块表行**；PyTorch 与 attention kernel 需要形状固定、dtype 明确的张量，CUDA graph 还要求缓冲地址稳定。ModelRunner 把前者摊平、补齐、搬到设备上，再把输出收回来。

读这章前先钉住两个边界：ModelRunner **不关心**“为什么这个请求被调度了”，只处理已经调度好的这一步；它 **不会** 生成 token 文本，也 **不会** 决定采样温度，采样与输出在 [Ch 21 — 采样与输出处理](./21-sampling-and-output.md)。

历史背景能解释 0.35.0 的代码为什么长这样。V1 早期使用「持久化 batch（persistent batch）」：把请求状态直接放进持久张量，靠增量更新减少 CPU 开销，但请求进出时需要重排整张表，还要维护一份 `CachedRequestState` 备份。0.35.0 的 `vllm/v1/worker/gpu/model_runner.py` 实现的是官方设计文档所说的 **Model Runner V2（MRV2）**：把持久请求状态与每步输入张量解耦，每步从持久状态里 `gather` 出当前 batch 的临时张量（`docs/design/model_runner_v2.md:11-41`）。所以你会看到 `req_states`、`input_buffers`、`idx_mapping` 这些对象分工明确。

## 先建立直觉

把一步前向想成一条装配线：

```
SchedulerOutput                      ModelRunner 内部                    模型 / Attention
┌──────────────────────┐      ┌────────────────────────────┐      ┌────────────────────┐
│ num_scheduled_tokens │      │ 1. gather_batch_req_state  │      │ input_ids          │
│ scheduled_new_reqs   │─────►│    req_ids / idx_mapping   │      │ positions          │
│ scheduled_cached_reqs│      │ 2. prepare_inputs          │─────►│ query_start_loc    │
│ finished_req_ids     │      │    InputBatch              │      │ seq_lens           │
└──────────────────────┘      │ 3. prepare_attn            │      │ block_table        │
                              │    block_tables            │─────►│ slot_mapping       │
                              │    slot_mappings           │      │ AttentionMetadata  │
                              │ 4. model_state.prepare_attn│─────►│ model.forward(...) │
                              └────────────────────────────┘      └────────────────────┘
```

`prepare_inputs` 产出一个 `InputBatch`（`vllm/v1/worker/gpu/input_batch.py:43`），负责 token 层面的信息；随后 `prepare_attn` 再补出分页寻址的两张表：

| 张量 | 形状（示意） | 含义 | 产出 / 消费 |
|---|---|---|---|
| `input_ids` | `[num_tokens_after_padding]` | 本步要喂给 embedding 的 token id | `prepare_inputs` / `embed_input_ids` |
| `positions` | `[num_tokens_after_padding]` | 每个 token 在其请求内的绝对位置 | `prepare_inputs` / RoPE 等层 |
| `query_start_loc` | `[num_reqs_padded + 1]` | 第 i 个请求的 token 在扁平 batch 中的起止下标 | `prepare_inputs` / attention、builder |
| `seq_lens` | `[num_reqs_padded]` | 每个请求本步结束后的总长度 | `prepare_inputs` / attention、mask |
| `block_table` | `[num_reqs_padded, max_num_blocks]` | 每个请求的逻辑块号 → 物理块号 | `prepare_attn` / PagedAttention kernel |
| `slot_mapping` | `[num_tokens_after_padding]` | 每个 token 的 KV 写入物理槽位 | `prepare_attn` / KV cache 写入 |

`seq_lens` 与 `query_start_loc` 一起才能还原“每个请求本步新增了多长”：新增查询长度是 `query_start_loc[i+1] - query_start_loc[i]`，之前已算过的长度是 `seq_lens[i] - query_len`。这个关系在 `CommonAttentionMetadata.compute_num_computed_tokens()` 里就是一行代码（`vllm/v1/attention/backend.py:500`）。

我们用一个具体例子贯穿全章，并让它和脚本里的数字一一对应：

- 块大小（block size）取 64，来自 `CacheConfig.DEFAULT_BLOCK_SIZE`（`vllm/config/cache.py:185`）；这是 vLLM 0.35.0 的默认块大小，不是 16。
- 请求 A：本步调度 70 个 token，之前已计算 0 个，块表是 `(5, 8)`。因为 70 个 token 需要 `ceil(70/64)=2` 个块。
- 请求 B：本步调度 5 个 token，之前已计算 0 个，块表是 `(3,)`。5 个 token 需要 `ceil(5/64)=1` 个块。
- 模型最大长度设为 256，所以块表每行宽度是 `ceil(256/64)=4`；实际只用了前 2 列或 1 列，其余列用 `0` 补齐（`0` 是 `NULL_BLOCK_ID`，见 `vllm/v1/attention/backends/utils.py:56`）。

> 注意：64、256、4 都是示例参数；真实块大小可能被 `--block-size` 或平台默认覆盖，块表宽度由每个 KV cache group 的 `block_table_width(...)` 计算（`vllm/v1/worker/gpu/model_runner.py:727-730`）。

## 两份数据：请求状态与每步输入

MRV2 的第一条设计是把「持久状态」和「每步输入」分开。持久状态 `RequestState` 保存每个请求在整个生命周期里的信息：已计算的 token 数、预备 token 的池子、上次采样的 token、draft token 等；每步输入则从持久状态里按当前 batch 顺序取出来。

请求进入和离开时，Worker 做的是增量更新。`execute_model` 开头依次做这些动作（`vllm/v1/worker/gpu/model_runner.py:1880-1905`）：

1. `draft_tokens_handler.begin_step(scheduler_output)`：投机解码的草稿 token 状态。
2. `finish_requests(scheduler_output)` / `free_states(scheduler_output)`：释放已完成请求的槽位。
3. `add_requests(scheduler_output)`：把 `scheduled_new_reqs` 里的新请求挂进 `req_states`，记录 `block_ids`、`num_computed_tokens`。
4. `update_requests(scheduler_output)`：用 `scheduled_cached_reqs` 的增量更新已有请求的块表与长度。
5. `block_tables.apply_staged_writes()`：把本步暂存的块表修改一次性提交到 GPU 侧块表。

`SchedulerOutput` 的字段服务这个增量协议（`vllm/v1/core/sched/output.py:245-283`）：

- `scheduled_new_reqs`：首次调度的请求，带完整 `block_ids` 与 `num_computed_tokens`（`output.py:43-50`）。
- `scheduled_cached_reqs`：已存在的请求，只发差分（`output.py:141`）。
- `num_scheduled_tokens`：本步每个请求要算几个 token；`total_num_scheduled_tokens` 是它们的和。
- `finished_req_ids`：刚结束的请求，让 Worker 释放缓存状态。

Worker 不重发请求全部历史：调度器与 Worker 跨进程通信，发差分让每步通信量只与本步变化的请求数相关（见 Ch 04、Ch 13）。

接下来做 batch 级汇总的是 `gather_batch_req_state`（`vllm/v1/worker/gpu/model_runner.py:1412`）。它做三件事：

- 根据 `num_scheduled_tokens` 与 draft token 重新排列请求顺序（`sort_batch_req_ids`），使同一规格的请求靠近，便于 CUDA graph 复用；
- 用 `req_id_to_index` 查表得到 `idx_mapping_np`：第 i 个 batch 行对应持久状态表的哪一行；
- 计算 `is_prefilling_np`、`has_prefill`、`decode_graph_eligible` 等布尔/分数信息，供 `dispatch_cg_and_sync_dp` 选择 eager / piecewise / full graph 模式。

这里要特别注意一个反直觉的点：**batch 行的顺序不一定等于 `num_scheduled_tokens` 字典的插入顺序**。`gather_batch_req_state` 会把请求重排；从那一刻起，`idx_mapping` 就是“batch 行 → 持久状态行”的唯一映射。后续所有 gather（`positions`、`seq_lens`、`block_table`）都靠它取数。如果你在自己改代码时忘了同步 `idx_mapping`，症状通常是张量形状都对、数值却串到别的请求上。

## `prepare_inputs`：把 token 摊平

`prepare_inputs` 定义在 `vllm/v1/worker/gpu/model_runner.py:1494`，签名是：

```python
def prepare_inputs(
    self,
    scheduler_output: SchedulerOutput,
    batch_req_state: "BatchReqState",
    batch_desc: BatchExecutionDescriptor,
    num_active_loras: int,
) -> InputBatch:
```

它不再返回完整的 attention 输入；这是 0.35.0 与早期文档/示例容易混淆的地方。`block_tables` 与 `slot_mappings` 被拆到下一步 `prepare_attn`（`model_runner.py:1701`）。拆分之后，`prepare_inputs` 只负责 token 级张量与 logits 索引，`prepare_attn` 负责分页寻址，二者都能单独为 CUDA graph 捕获或重放准备。

按执行顺序看 `prepare_inputs` 的关键计算：

### 1. 确定本次实际 token 数与 graph 填充后的 token 数

```python
num_tokens = batch_req_state.num_tokens
num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
assert num_tokens > 0
```

`num_tokens` 来自 `batch_req_state`，它是由 `num_scheduled_tokens` 汇总出来的实际 token 数。`batch_desc` 是 `dispatch_cg_and_sync_dp` 给出的执行描述，里面带着 CUDA graph 需要的 bucket 大小；为了重放已捕获的图，实际 token 数会被向上补到 `batch_desc.num_tokens`，于是得到 `num_tokens_after_padding`。

这也解释了为什么 `InputBatch` 里同时存在 `num_tokens` 与 `num_tokens_after_padding`（`input_batch.py:62-67`）：前者是真实工作量，后者是张量分配与 kernel 处理的宽度。推理侧的很多计数器要读前者，kernel 的 launch 形状看后者。

### 2. 计算 `query_start_loc`

```python
num_reqs_padded = batch_desc.num_reqs or num_reqs
query_start_loc_np = np.empty(self.max_num_reqs + 1, dtype=np.int32)
query_start_loc_np[0] = 0
np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1])
query_start_loc_np[num_reqs + 1 :] = num_tokens
```

前 `num_reqs + 1` 项是标准的累加和：`[0, n0, n0+n1, ...]`。后面的填充项统一写成 `num_tokens`，而不是 0，原因写在源码注释里：有些 attention backend（例如 FlashAttention 3）要求 `query_start_loc` 非递减。写成 `num_tokens` 保持了单调性，同时让填充请求的查询长度变成 0（`num_tokens - num_tokens`）。

### 3. 填 `input_ids`：prefill 从历史 token 池复制

```python
if batch_req_state.has_prefill:
    prepare_prefill_inputs(
        self.input_buffers.input_ids, self.req_states.next_prefill_tokens,
        idx_mapping, query_start_loc, self.req_states.all_token_ids.gpu,
        self.req_states.prefill_len.gpu, self.req_states.num_computed_tokens.gpu,
    )
```

`prepare_prefill_inputs`（`vllm/v1/worker/gpu/input_batch.py:329`）按每个请求的 `num_computed_tokens` 到 `prefill_len` 区间，从 `all_token_ids` 把本步 token 复制到扁平 `input_ids`，同时可把 lookahead token 写进 `next_prefill_tokens`。kernel 在 `input_batch.py:280`，CPU wheel 上靠 `TRITON_DEFAULT_BACKEND=cpu` 运行。

如果请求是 decode（没有新 prompt token），这一步不会覆盖 `input_ids`；`combine_sampled_and_draft_tokens` 会把“上一步采样出的 token”写进对应位置。两个来源合起来，才是本步完整的 `input_ids`。

### 4. 计算 `positions` 与 `seq_lens`

```python
prepare_pos_seq_lens(
    idx_mapping,
    query_start_loc,
    self.req_states.num_computed_tokens.gpu,
    self.input_buffers.positions,
    self.input_buffers.seq_lens,
)
seq_lens = self.input_buffers.seq_lens[:num_reqs_padded]
```

这是全章最值得背下来的公式，kernel 在 `input_batch.py:357`：

```python
req_state_idx = tl.load(idx_mapping_ptr + req_id)
num_computed_tokens = tl.load(num_computed_tokens_ptr + req_state_idx)
start = tl.load(query_start_loc_ptr + req_id)
end = tl.load(query_start_loc_ptr + req_id + 1)
query_len = end - start
seq_len = num_computed_tokens + query_len
tl.store(seq_lens_ptr + req_id, seq_len)
# 对 query_len 内的第 i 个 token：
pos = num_computed_tokens + i
tl.store(pos_ptr + start + i, pos)
```

用文字写就是：

- 请求的总长度 `seq_len = num_computed_tokens + query_len`；
- 请求内第 i 个新 token 的位置 `position = num_computed_tokens + i`。

对于请求 A：`num_computed=0`、`query_len=70`，所以 `seq_len=70`，`positions=0..69`。
对于请求 B：`num_computed=0`、`query_len=5`，所以 `seq_len=5`，`positions=0..4`。

如果换成 decode 一步：请求 A 已算 70 个 token，本步新采 1 个（`query_len=1`），那么 `seq_len=71`，新 token 的 `position=70`，`query_start_loc` 相应只增加 1。这就是 Ch 01 里“decode 每步只算一个位置”在 runner 里的具体表示。

### 5. 处理 sampling 与 draft token 的行号

`combine_sampled_and_draft_tokens`（`input_batch.py:475`）把两类 token 写进批量输入：

- 普通 decode：把 `last_sampled_tokens` 填到该请求的 query 区间；
- 投机解码（speculative decoding）：把 draft token 也填入 query 区间，并算出需要取 logits 的行号 `logits_indices`。

这个函数的返回值 `logits_indices` 与 `cu_num_logits` 被放进 `InputBatch`，后面在采样阶段用。投机解码的具体语义在 [Ch 16 — 投机解码](./16-speculative-decoding.md)，这里记住结论：**`prepare_inputs` 不仅拼 token，还决定“哪些位置的 hidden state 要拿去做 logits”**。

最后，`prepare_inputs` 把上述结果与 `num_computed_tokens_np`、`is_prefilling_np`、`decode_graph_eligible` 等装进 `InputBatch`（`model_runner.py:1635-1685`）。它是纯数据结构（`input_batch.py:43-140`），供 `prepare_attn` 与 `model_state.prepare_inputs` 读取。

## `prepare_attn`：块表与 `slot_mapping`

`prepare_attn` 在 `vllm/v1/worker/gpu/model_runner.py:1701`，返回两个东西：

```python
block_tables = self.block_tables.gather_block_tables(
    input_batch.idx_mapping,
    num_reqs_padded=input_batch.num_reqs_after_padding,
    num_computed_tokens=self.req_states.num_computed_tokens.gpu,
)
slot_mappings = self.block_tables.compute_slot_mappings(
    input_batch.idx_mapping,
    input_batch.query_start_loc,
    input_batch.positions,
    num_tokens_padded=input_batch.num_tokens_after_padding,
)
return block_tables, slot_mappings
```

这里有两个不同的 gather：

- `gather_block_tables`（`vllm/v1/worker/gpu/block_table.py:173`）做的是“行搬运”：从持久块表里按 `idx_mapping` 取出本 batch 的请求行，再复制到前向用的块表缓冲区。填充行（`batch_idx >= num_reqs`）会被写成 0（`block_table.py:293-310` 的 `_gather_block_tables_kernel`），这样 graph 重放时填充请求不会读到上一轮的脏块号。
- `compute_slot_mappings`（`block_table.py:247`）做的是“逐 token 寻址”：对 query 区间内每个位置，查出它属于哪个逻辑块、在该块内的偏移，再根据块表查到物理块号，最后算出唯一物理槽位。

`_compute_slot_mappings_kernel`（`block_table.py:352`）的核心公式是（省略 CP 分支与 mask 细节）：

```python
block_indices = local_positions // kv_block_size
block_offsets = local_positions % kv_block_size
block_numbers = tl.load(
    block_table_ptr + req_state_idx * block_table_stride + block_indices,
    mask=is_local & is_real_req, other=0,
)
slot_ids = block_numbers * kv_block_size + block_offsets
slot_ids = tl.where(mapping_enabled & is_real_req, slot_ids, PAD_ID)
```

无上下文并行时 `local_positions` 就是 `positions`。写成一行：

```
slot(pos) = block_table[req][pos // block_size] * block_size + (pos % block_size)
```

这正是 Ch 06 的分页公式。现在把示例数字代进去：

- 请求 A 位置 0..63：`block_index=0`，查块表得 `block_table[A][0] = 5`，所以 `slot = 5*64 + (pos % 64)`，即 320..383。
- 请求 A 位置 64..69：`block_index=1`，查表得 `block_table[A][1] = 8`，所以 `slot = 8*64 + (pos-64)`，即 512..517。
- 请求 B 位置 0..4：`block_index=0`，查表得 `block_table[B][0] = 3`，所以 `slot = 3*64 + pos`，即 192..196。

注意 `slot_mapping` 的每个元素是一个**全局物理槽位编号**，不是块号，也不是 token id。如果把它当成块号，就会低估 KV cache 的地址空间，或者覆盖别的请求的 KV。

另外，kernel 末尾把 `query_start_loc[last]`（实际 token 数）到 `max_num_tokens` 之间的槽位全部填成 `PAD_SLOT_ID = -1`（`block_table.py:379-386`）。`PAD_SLOT_ID` 定义在 `vllm/v1/attention/backends/utils.py:55`。写成 `-1` 而不是 `0` 是有意的：`0` 可能是合法的物理槽位（特别是 null block 的槽位），`-1` 让 KV 写入 kernel 能明确跳过填充位置，避免污染真实缓存。

### `initialize_kv_cache`：这些块表从哪来

每步的 `block_tables` 是临时视图，真正的块表缓冲区在 `initialize_kv_cache` 里一次性建好（`vllm/v1/worker/gpu/model_runner.py:691`）。它做的是模型启动时与 KV cache 布局相关的初始化：

1. 深拷贝 `kv_cache_config`，按 KV cache group 计算 `max_num_blocks_per_group`；宽度是 `g.block_table_width(...)`（`model_runner.py:726-730`）。
2. 调用 `init_attn_backend(...)` 构建 `attn_groups`（`model_runner.py:751-759`），它是 `AttentionMetadataBuilder` 的宿主，选择逻辑见 [Ch 20](./20-attention-backends.md)。
3. 构造 `BlockTables(...)`（`model_runner.py:778`），传入每组 block size、`max_num_reqs`、`max_num_batched_tokens`、`max_num_blocks_per_group` 与设备。
4. 构造 `ModelCudaGraphManager`（`model_runner.py:826`），准备 CUDA graph 捕获与重放（`guided`；CPU 不跑真 CUDA graph）。
5. 调用 `init_kv_cache(...)` 分配 KV cache 张量（`model_runner.py:863`），过滤后存进 `self.kv_caches`（`:880-882`），再调用 `model_state.initialize_kv_cache`（`:883`）。

`BlockTables` 的构造（`block_table.py:34-110`）为每组建一个 `[max_num_reqs, max_num_blocks]` 的暂存块表，前向使用 `input_block_tables` 缓冲区，并把 `slot_mappings` 开成 `[num_kv_cache_groups, max_num_batched_tokens]`。`max_num_reqs` 与 `max_num_batched_tokens` 来自 `SchedulerConfig`（`model_runner.py:247-249`），是静态边界：超限 batch 在调度器侧就被拒绝，runner 不动态扩容。

## `CommonAttentionMetadata`：后端 builder 的共同语言

到 `prepare_attn` 为止，我们有了每个 KV cache group 的 `block_tables` 与 `slot_mappings`；但 attention backend 需要的不止这些。它还要知道请求数、token 数、最大 query 长度、最大序列长度、因果性等。这些跨层共享的信息放在 `CommonAttentionMetadata` 里。

`vllm/v1/attention/backend.py` 里有两个类型：

- `AttentionMetadata`（`backend.py:402`）：空基类，只作为类型标记。
- `CommonAttentionMetadata`（`backend.py:410`）：dataclass，带 `slots=True`，是所有 layer 与 backend 共享的 batch 级元数据。

`CommonAttentionMetadata` 的字段按用途分组（`backend.py:410-490`）：

| 字段 | 形状 / 类型 | 含义 |
|---|---|---|
| `query_start_loc` / `query_start_loc_cpu` | `(batch_size + 1,)` | 每个请求在 query 张量里的起止位置；CPU 副本供 CPU 规划用 |
| `seq_lens` | `(batch_size,)` | 每个请求的已计算总长度 |
| `num_reqs` / `num_actual_tokens` | `int` | 请求数与 token 数（是否含填充取决于 graph 模式） |
| `max_query_len` / `max_seq_len` | `int` | 本批最长 query 与上下文长度（可能为上界） |
| `block_table_tensor` | `(num_reqs, max_num_blocks)` | 本 group 的块表 |
| `slot_mapping` | `(num_actual_tokens,)` | 本 group 的槽位映射 |
| `causal` | `bool` 或 `Tensor` | 是否因果；混合模型可按 group 不同 |
| `positions` / `is_prefilling` | 可选 | 位置与 prefill 标记，供部分 backend 预计算 |
| `dcp_local_seq_lens` 等 | 可选 | 上下文并行相关，本课只提边界 |

它还提供几个小工具：`batch_size()`（`backend.py:494`）；`compute_num_computed_tokens()`，用 `seq_lens - (query_start_loc[1:] - query_start_loc[:-1])` 算已计算长度（`:500`）；`token_to_req_indices(buffer)` 生成每 token 所属请求下标（`:507`）；`unpadded(...)` 把填充 metadata 裁回真实大小（`:531`）。

`CommonAttentionMetadata` 在 `vllm/v1/worker/gpu/attn_utils.py:540` 的 `build_attn_metadata` 里组装。它按 KV cache group 循环：对每个 group 取 `block_table`、`slot_mapping`，构造一份 `CommonAttentionMetadata`，再交给该 group 的各个 `AttentionMetadataBuilder.build(...)`，得到 backend 专属的 metadata（例如 `CPUAttentionMetadata`、`FlashAttentionMetadata`）。这就是从「通用 batch 描述」到「具体 kernel 元数据」的桥梁。

有一个 `graph` 相关的细节必须说清：在 `vllm/v1/worker/gpu/model_states/default.py:237-244`：

```python
if cudagraph_mode == CUDAGraphMode.FULL:
    # Use padded sizes - padding is handled by model_runner.prepare_attn.
    num_reqs = input_batch.num_reqs_after_padding
    num_tokens = input_batch.num_tokens_after_padding
else:
    # For piecewise cudagraphs and eager, use unpadded sizes.
    num_reqs = input_batch.num_reqs
    num_tokens = input_batch.num_tokens
```

也就是说：**eager 或 piecewise graph 下，`CommonAttentionMetadata.num_actual_tokens` 是实际 token 数；FULL CUDA graph 下，它变成填充后的 token 数**。本章脚本里的 `CommonAttentionMetadata` 展示的是 FULL graph 风格的填充视图，所以 75 个实际 token 会打印成 `num_actual_tokens=80`。读到其他文档里 `num_actual_tokens=75` 时，先确认它描述的是哪种 graph 模式，这不是矛盾。

## `execute_model`：这些调用在何时发生

把前面的函数放回 `execute_model`（`vllm/v1/worker/gpu/model_runner.py:1865`），主干顺序如下：

1. 请求状态增量更新：`finish_requests` / `free_states` / `add_requests` / `update_requests` 与 `block_tables.apply_staged_writes()`（`:1880-1895`）。
2. 若 `total_num_scheduled_tokens == 0`，返回空输出（`:1894-1899`）。
3. `gather_batch_req_state`（`:1905-1907`）得到 `batch_req_state`。
4. `dispatch_cg_and_sync_dp(...)` 得到 `batch_desc`，决定 eager、piecewise 或 full graph（`:1933-1949`）。
5. `prepare_inputs`（`:1963`）→ `InputBatch`；`prepare_attn`（`:1966`）→ `block_tables, slot_mappings`。
6. `model_state.prepare_attn(...)`（`:2080`）构建各 backend 的 attention metadata。
7. 组装 `model_inputs`（`:2126-2135`）。非 FULL 路径在 `set_forward_context`（`:2188`）下进入模型：eager 走 `self.model(**model_inputs)`（`:2219`），piecewise 走 `run_pw_graph`；FULL 路径直接 `cudagraph_manager.run_fullgraph(batch_desc)`（`:2172-2180`）。

如果只看一条线，就是：

```
execute_model
  ├─ 请求状态增量更新（req_states）
  ├─ dispatch_cg_and_sync_dp → batch_desc（选 eager / piecewise / full graph）
  ├─ prepare_inputs → InputBatch（token 级）
  ├─ prepare_attn → block_tables, slot_mappings（分页级）
  ├─ model_state.prepare_attn → AttentionMetadata（kernel 级）
  ├─ model_inputs → set_forward_context → model(**model_inputs)
  └─ 采样（sample_tokens）/ 输出
```

`sample_tokens` 在 `model_runner.py:2279`，它负责从模型输出里取 logits、跑 sampler、把采样结果写回 `req_states` 并返回 `ModelRunnerOutput`。采样细节留给 Ch 21；这里建立“`execute_model` 负责前向，`sample_tokens` 负责采样”的边界。

## 动手实测：两个请求的 batch

脚本 `ml/vllm/code/18_inputs_sim.py` 把上面的公式实现成纯 Python/torch 模拟，不加载任何模型权重，也不启动引擎。运行命令：

```bash
cd /data/Learning-with-Claude
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/18_inputs_sim.py
```

本机真实输出（节选）如下。第一段确认环境与 runner 继承关系：

```text
== environment ==
vllm: 0.35.0
platform: CpuPlatform device_type=cpu
arch: X86
HAS_TRITON: True
uses_standalone_cpu_model_runner: False
CPUModelRunner subclasses GPUModelRunner: True
```

第二段是 2 请求 batch 的核心张量。`req-A` 调度 70 个 token（id 1000..1069），块表 `(5,8)`；`req-B` 调度 5 个 token（id 2000..2004），块表 `(3,)`；块大小 64；填充方式见脚本的 `graph_token_align=16` 说明：

```text
== two-request batch ==
num_tokens=75 padded_num_tokens=80
input_ids[:6]=[1000, 1001, 1002, 1003, 1004, 1005]
positions[:6]=[0, 1, 2, 3, 4, 5]
seq_lens=[70, 5]
query_start_loc=[0, 70, 75]
block_table=[[5, 8, 0, 0], [3, 0, 0, 0]]
slot_mapping[:4]=[320, 321, 322, 323]
slot_mapping[62:70]=[382, 383, 512, 513, 514, 515, 516, 517]
slot_mapping[70:75]=[192, 193, 194, 195, 196]
```

逐项对照公式：

- `input_ids[:6]` 是请求 A 的前 6 个 token；总 token 数 `75=70+5`，`padded_num_tokens=80` 是把 75 向上对齐到 16 的倍数（脚本的 `TOKEN_PAD_ALIGN=16`，用来演示 graph padding；真实 bucket 由 `batch_desc` 决定，不是固定 16 对齐）。
- `positions[:6]=[0..5]`；请求 B 的 5 个 token 在扁平批里的下标是 70..74，位置是 0..4。
- `seq_lens=[70,5]`；`query_start_loc=[0,70,75]`：第 0 个请求占 `[0,70)`，第 1 个占 `[70,75)`。
- `block_table` 每行宽 `4=ceil(256/64)`；A 行 `[5,8,0,0]`，B 行 `[3,0,0,0]`；多余的 0 是 `NULL_BLOCK_ID`。
- `slot_mapping[:4]=[320..323]` 是 `5*64+0..3`；`slot_mapping[62:70]=[382,383,512..517]` 显示 A 在物理块 5 的尾部（382、383）跳到物理块 8（512..517）；`slot_mapping[70:75]=[192..196]` 是 B 的物理块 3。

第三段展示 graph 填充视图：

```text
== graph-padded view ==
padded_seq_lens=[70, 5, 0, 0]
padded_query_start_loc=[0, 70, 75, 75, 75]
padded_block_table=[[5, 8, 0, 0], [3, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
padded_input_ids[-5:]=[0, 0, 0, 0, 0]
padded_positions[-5:]=[0, 0, 0, 0, 0]
padded_slot_mapping[-5:]=[-1, -1, -1, -1, -1]
CommonAttentionMetadata: num_reqs=4 num_actual_tokens=80 max_query_len=70 max_seq_len=70 block_table_shape=(4, 4) slot_mapping_shape=(80,)
```

这里有两类“填充”：

- **请求槽位填充**：2 个请求补到 4 行；`seq_lens` 填充行是 0，`query_start_loc` 尾部重复 75 让填充请求 query 长度为 0，`block_table` 填充行全 0。
- **token 槽位填充**：75 个 token 补到 80 个槽位，`slot_mapping` 填充位置是 `-1`。脚本把 `padded_input_ids`/`padded_positions` 的填充位也写成 0，这是模拟脚本的确定性选择；真实 runner 里它们来自 `InputBuffers`，关键是填充位置不会通过 `slot_mapping` 写 KV。

`CommonAttentionMetadata` 的 `num_actual_tokens=80` 对应 FULL graph 填充风格；eager 模式下同一 batch 会是 75。`max_query_len=70`、`max_seq_len=70` 由真实请求算出。

第四段是两个真实失败例子。脚本故意让 `bad` 请求只有 1 个块，但需要 `ceil((60+9)/64)=2` 个块：

```text
== failure example: insufficient block table ==
ValueError: request bad needs 2 blocks (num_computed=60 + query_len=9 over block_size=64), got 1
```

第二个例子把同一个请求复制 5 份，超过示例的 `max_num_reqs=4`：

```text
== failure example: duplicate/invalid request count ==
ValueError: too many requests: 5 > max_num_reqs=4
```

这两个错误都是装配阶段的前置校验；真实 vLLM 在调度器侧也会做容量检查，但 runner 与模拟器保留这些断言，目的是让错误在张量形状失真之前暴露。

## 底层机制：为什么是这些布局

### 结构数组（SoA）而不是对象数组（AoS）

按请求存 Python 对象会让前向变成大量小张量与动态循环，GPU 利用率低，CUDA graph 也无法稳定捕获。vLLM 把同类字段摊平成连续张量：所有 token 的 id 连成 `input_ids`，位置连成 `positions`，KV 槽位连成 `slot_mapping`，请求边界用 `query_start_loc` 的 `[0, n0, n0+n1, ...]` 表达。一次 kernel launch 处理整个 batch，代价是调试时必须配合 `query_start_loc` 才能知道某个下标属于哪个请求。

### 块表按 KV cache group 组织，而不是按层

`BlockTables` 的第一维是 `num_kv_cache_groups`，每个 group 有自己的块大小与块表宽度（`block_table.py:34-110`）：混合模型可能同时有滑动窗口层与全注意力层，块大小或布局不同。同 group 内多层共享同一套块表视图，各层读写自己的 KV cache 片段。

### `slot_mapping`、`block_table` 与填充常量

两者用途不同：`block_table` 给 attention kernel 读 K/V，用请求号与逻辑块号查物理块；`slot_mapping` 给 KV 写入 kernel，用扁平 token 下标直接得到物理槽位。写入不用先查块表，读取需要完整块表，因为 attention 要访问该请求前面所有块（kernel 侧见 Ch 09）。

填充常量也分开：`NULL_BLOCK_ID = 0`（`utils.py:56`）表示块表中的 null block（`block_pool.py:161-165` 把 `block_id=0` 的块保留为共享占位，其 KV 保持全零）；`PAD_SLOT_ID = -1`（`utils.py:55`）表示无效写入，KV kernel 看到负数会直接返回（例如 `triton_reshape_and_cache_flash.py:63-66`）。二者不能互换：槽位 0 落在 null block 上，写入会破坏共享占位；块表填 -1 会让索引变负，读到越界内存。

### GPU 侧 kernel 与 CPU 侧执行

GPU 上，`prepare_prefill_inputs`、`prepare_pos_seq_lens`、`gather_block_tables`、`compute_slot_mappings` 都用 Triton kernel 批量完成，避免 Python 逐 token 循环。CPU 用同一套代码，`TRITON_DEFAULT_BACKEND=cpu` 让 Triton 在 CPU 执行；同时避免在只有 CPU 版 torch 的机器上误选 NVIDIA driver（见 Ch 00）。CUDA graph 路径在 CPU 上不可用，属于 `guided` 内容。

## CPU 上的 ModelRunner 分岔

本机是 x86_64 CPU，但 `CPUModelRunner` 的代码非常短（`vllm/v1/worker/cpu/model_runner.py:10-16`）：

```python
class CPUModelRunner(GPUModelRunner):
    def warming_up_model(self) -> None:
        logger.info("Warming up model for the compilation...")
        self.profile_run()
        logger.info("Warming up done.")
```

它直接继承 `GPUModelRunner`，只额外提供 `warming_up_model`。本章讨论的输入装配逻辑在 CPU 上走同一套 `GPUModelRunner` 路径；差异在设备、kernel 实现与 CUDA graph 不可用。

平台层有一个开关决定是否使用独立的 CPU runner（`vllm/platforms/cpu.py:678-682`）：

```python
@classmethod
def uses_standalone_cpu_model_runner(cls) -> bool:
    # Only non-x86 CPUs have a standalone no-Triton MRV2 runner.
    from vllm.triton_utils import HAS_TRITON

    return not HAS_TRITON and cls.get_cpu_architecture() != CpuArchEnum.X86
```

本机实测 `HAS_TRITON=True`，架构 `X86`，所以 `uses_standalone_cpu_model_runner()` 返回 `False`。`CPUWorker` 因此走 `CPUModelRunner` 分支（`vllm/v1/worker/cpu_worker.py:149-158`）：

```python
if current_platform.uses_standalone_cpu_model_runner():
    from vllm.v1.worker.cpu.standalone_model_runner import StandaloneCPUModelRunner
    self.model_runner = StandaloneCPUModelRunner(self.vllm_config, self.device)
else:
    self.model_runner = CPUModelRunner(self.vllm_config, self.device)
```

只有在「没有 Triton 且 CPU 架构不是 x86」时，才会使用 `StandaloneCPUModelRunner`。这个边界在写 CPU 性能补丁时很重要：在 x86 + Triton 环境上改 `StandaloneCPUModelRunner` 不会生效。

## 对比与取舍

| 设计选择 | 选了什么 | 为什么 | 代价 / 什么时候不适用 |
|---|---|---|---|
| 持久状态 vs 每步重建 | 持久请求状态 + 每步 gather | 避免每步重建大块表与 Python 开销；异步调度下可把 gather 放设备侧 | 需要 `idx_mapping` 维护双向映射；调试时要分清持久行与 batch 行 |
| 填充 vs 动态形状 | graph 模式下填充到固定 bucket | CUDA graph 要求地址与形状稳定，填充换取重放与低 launch 开销 | 填充 token 浪费少量计算；eager 模式与 CPU 不必承担 |
| `prepare_inputs` vs `prepare_attn` 分离 | 0.35.0 拆成两个方法 | token 输入与分页寻址可分别准备，便于 graph 捕获与复用 | 读旧文档时会误以为 `prepare_inputs` 返回全部 |
| 统一 runner vs 独立 CPU runner | x86 + Triton 复用 `GPUModelRunner`；非 x86 无 Triton 用 standalone | 复用输入装配与 attention 抽象，减少分叉 | x86 以外的 CPU 架构走不同实现；排查问题时要先确认平台开关 |

## 踩雷集锦

1. **错误直觉**：`prepare_inputs` 会一次性产出 `block_tables` 和 `slot_mapping`。**正确认识**：在 vLLM 0.35.0 中，`prepare_inputs` 只返回 `InputBatch`；`block_tables` 与 `slot_mappings` 由 `prepare_attn`（`vllm/v1/worker/gpu/model_runner.py:1701`）生成。遇到旧文章或旧版代码时先看版本号。

2. **错误直觉**：`slot_mapping` 里存的是块号。**正确认识**：`slot_mapping` 存的是物理 KV 槽位 `block_id * block_size + offset`；块号要查 `block_table`。用示例验证：A 的 token 64 对应槽位 `8*64+0=512`，不是块号 8。

3. **错误直觉**：填充 token 的 `slot_mapping` 写成 0 也无妨。**正确认识**：槽位 0 对应共享的 null block（块 0），写入会破坏全零占位约定；vLLM 用 `PAD_SLOT_ID=-1` 让 KV kernel 跳过，块表中的 `0` 则是允许读取的 null block。

4. **错误直觉**：块表每行只存当前序列用到的块数。**正确认识**：块表是「每请求固定宽度」的 2D 张量，宽度由 `max_model_len` 与块大小（或 group 的 `block_table_width`）决定；示例中 `256/64=4` 列，请求 A 只用 2 列，其余补 0。固定宽度是为了 graph 重放时形状稳定。

5. **错误直觉**：块大小是 16。**正确认识**：`CacheConfig.DEFAULT_BLOCK_SIZE = 64`（`vllm/config/cache.py:185`）。某些 backend 或显式 `--block-size` 可能要求别的值；读到一个块大小时，先确认它是默认值、配置值还是某 group 的覆盖值。

6. **错误直觉**：`num_actual_tokens` 在任何模式下都等于真实 token 数。**正确认识**：FULL CUDA graph 下，`model_state.prepare_attn` 传的是填充后的 `num_reqs` 与 `num_tokens`（`default.py:237-244`），`num_actual_tokens` 会变成填充宽度；eager/piecewise 才是真实值。读数字前先问“这是哪种 graph 模式”。

## 进阶：再往深一层

- **请求重排与 graph 复用**：`sort_batch_req_ids` 把相同查询长度的请求排在一起，`dispatch_cg_and_sync_dp` 据此选择 `BatchDescriptor`。同批既有 prefill 又有 decode 时通常不走 full graph；读 `gather_batch_req_state`（`model_runner.py:1412-1492`）可看完整判定。
- **异步调度（async scheduling）**：MRV2 文档（`docs/design/model_runner_v2.md:43-82`）解释如何消除 CPU/GPU 共享缓冲区的竞态：持久状态在 GPU 侧，每步输入缓冲由 runner 管理，gather 在设备完成，减少同步点。`guided`。
- **混合模型的多 group block table**：`BlockTables.__init__` 支持多个 KV cache group，每组独立的 `block_sizes`、`max_num_blocks_per_group`、`slot_mapping_enabled`（见 Ch 10）。日志里出现多个 block table 形状时，先确认模型是不是 hybrid。
- **块表宽度与容量**：对本课基线 `opt-125m`、`max_model_len=256`、块大小 64，宽度是 `256/64=4`；`max_model_len=2048` 时宽度变成 32，块表显存与 gather 成本都会上升。
- **attention metadata 到 kernel**：`build_attn_metadata`（`vllm/v1/worker/gpu/attn_utils.py:464`）把 `CommonAttentionMetadata` 变成各 backend 的 metadata，能力约束见 Ch 20。

## 动手练习

1. 修改 `18_inputs_sim.py` 的请求 A 为 128 个 token、块表 `(5, 8, 9)`，请求 B 保持 5 个 token。运行并在纸上算出位置 63、64、127 对应的 `slot`，再和脚本输出核对。
2. 把 `BLOCK_SIZE` 改为 32，保持 `MAX_MODEL_LEN=256`。预测块表列数与每个请求所需块数，运行脚本验证。解释块大小变化对 `slot_mapping` 数值的影响。
3. 增加第三个请求：`num_computed_tokens=60`、`query_len=5`、块表 `(7, 11)`。确认 `positions` 从 60 开始、`seq_lens=65`，以及位置 60..63 落在物理块 7、位置 64..64 落在物理块 11。
4. 故意把请求 A 的块表改成 `(5,)`（少一个块），运行并记录完整异常消息。再把它改回 `(5, 8)`，确认通过。
5. 在 `execute_model`（`vllm/v1/worker/gpu/model_runner.py:1865`）里标出“状态更新 → 选 graph 模式 → prepare_inputs → prepare_attn → metadata → model 调用”的行号，写成 8 步清单。
6. `guided`：在 NVIDIA GPU（CC ≥ 7.5）上跑一次短生成，观察 full graph 与 eager 模式下 `CommonAttentionMetadata` 字段差异。

## 本章重点整理

- `SchedulerOutput`（`vllm/v1/core/sched/output.py:245`）是调度账本：新请求完整信息、已有请求差分、每个请求本步 token 数、结束请求集合。
- `GPUModelRunner`（`vllm/v1/worker/gpu/model_runner.py:209`）维护持久请求状态；`gather_batch_req_state`（`:1412`）把请求重排并生成 `idx_mapping`。
- `prepare_inputs`（`:1494`）产出 `InputBatch`：`input_ids`、`positions`、`query_start_loc`、`seq_lens`、logits 索引；**不** 产出块表与槽位映射。
- `prepare_attn`（`:1701`）产出 `block_tables` 与 `slot_mappings`：块表按 group 存 `[num_reqs_padded, max_num_blocks]`，槽位按 token 存 `block_id * block_size + offset`。
- 核心公式：`query_start_loc = cumsum(query_lens)`；`seq_len = num_computed_tokens + query_len`；`position = num_computed_tokens + i`；`slot = block_table[pos // block_size] * block_size + pos % block_size`。
- 填充常量：`NULL_BLOCK_ID=0` 表示块表中的 null block 占位，`PAD_SLOT_ID=-1` 表示 token 槽位中无效的写入；二者语义不同。
- `initialize_kv_cache`（`:691`）一次性建 `BlockTables`、attn groups、CUDA graph 管理器和 KV cache 张量；每步不会重建。
- x86 + Triton 环境下 `uses_standalone_cpu_model_runner()` 为 `False`，`CPUModelRunner` 继承 `GPUModelRunner`，只多出 `warming_up_model`。

## 自我检核

- [ ] 不看笔记，能否画出从 `SchedulerOutput` 到 `input_ids / positions / seq_lens / query_start_loc / block_table / slot_mapping` 的数据流，并说出每一步由哪个函数完成？
- [ ] 给定块大小 64、两个请求分别 70 与 5 个 token、块表 `(5,8)` 与 `(3,)`，能否手算出位置 63、64、69、74 的 `slot_mapping`？
- [ ] 为什么 `seq_lens` 的填充行是 0，而 `query_start_loc` 的尾部要重复 `num_tokens`？如果尾部也写 0，FlashAttention 3 这类 kernel 会遇到什么问题？
- [ ] 为什么 `slot_mapping` 的填充值是 `-1`，而块表的填充值是 `0`？把两者互换会发生什么？
- [ ] 面试式问题：`prepare_inputs` 和 `prepare_attn` 为什么在 0.35.0 被拆开？如果把它们合成一个函数，会牺牲什么灵活性？
- [ ] 在 x86 + Triton 的 CPU 环境里，`CPUModelRunner` 与 `GPUModelRunner` 是什么关系？`uses_standalone_cpu_model_runner()` 的判断条件是什么？

## 延伸阅读

- **[vLLM v0.35.0 — Model Runner V2 Design](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/model_runner_v2.md)**
  - **读哪里**：第 1 节「Persistent Batch」的 `MRV2's Solution`（约 31–41 行）与第 2、3 节。
  - **能学到什么 / 关联**：持久状态与每步输入解耦的设计动机，以及 V1 `CachedRequestState` 为何被移除。
  - **前提**：读过本章 `gather_batch_req_state` 与 `idx_mapping`。
- **[vLLM v0.35.0 — `vllm/v1/worker/gpu/model_runner.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/model_runner.py)**
  - **读哪里**：`__init__`（约 210 行）、`initialize_kv_cache`（691）、`prepare_inputs`（1494）、`prepare_attn`（1701）、`execute_model`（1865）。
  - **能学到什么 / 关联**：对照真实调用链；重点看 `execute_model` 的 `batch_desc` 分支与 `model_inputs` 组装。
  - **前提**：本机有 `.scratch/vllm-env`，能跑 `18_inputs_sim.py`。
- **[vLLM v0.35.0 — PagedAttention Design](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/paged_attention.md)**
  - **读哪里**：块表、`slot_mapping` 与 KV cache 布局的段落。
  - **能学到什么 / 关联**：把输入装配侧的 `block_table`/`slot_mapping` 与 attention kernel 的读取方式对上。
  - **前提**：读过 [Ch 06 — 分页内存模型](./06-paged-memory-model.md)。
- **[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)** — Kwon et al., SOSP 2023
  - **读哪里**：第 3–4 节（逻辑块、物理块、块表与 KV 分页）与第 5 节实验设置。
  - **能学到什么 / 关联**：本章 `slot` 公式的论文出处；理解不连续块上的 attention 为何需要块表。
  - **前提**：知道 attention 的 Q/K/V 基本流程；读过 Ch 03。

下一章把视角从「输入张量怎么拼」转到「模型实现怎么接入」：同一个 `input_ids/positions` 约定，Llama、Qwen3 与 OPT 的适配代码各自怎么满足，注册表和权重名映射又如何把它们接进 runner。

→ [Ch 19 — 模型适配层](./19-model-adaptation.md)
