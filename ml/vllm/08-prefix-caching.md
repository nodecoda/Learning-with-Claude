# Ch 08 — 前缀缓存（APC）：哈希链、命中与淘汰

> **目标**：理解自动前缀缓存（Automatic Prefix Caching，APC）在 vLLM V1 里怎么工作：块哈希如何沿着前缀链计算、为什么只缓存满块、一次请求怎么找到最长命中前缀、命中如何减少 prefill 计算、命中率指标怎么读，以及哈希碰撞、缓存盐（cache salt）和哈希算法选择的取舍。读完后你能手算任意 token 序列的块哈希、预测命中 token 数，并解释真实 opt-125m 探针里的 `delta_hits=128` 从哪来。

> **环境**：vLLM 0.35.0（V1 引擎，CPU wheel），Python 3.14.4，`torch 2.14.0+cpu`，Linux x86_64。纯模拟脚本 `ml/vllm/code/08_prefix_cache_sim.py` 不需要 GPU 或模型；可选实测脚本 `ml/vllm/code/08_apc_opt125m_probe.py` 会在 CPU 上加载 `facebook/opt-125m`，耗时约 80 秒（共享机器实测，仅作功能观察）。

## 为什么需要这个？

很多线上请求共享同一段前缀：

- 同一个系统提示（system prompt）被成千上万条请求复用；
- few-shot 示例、RAG 拼接的固定文档、多轮对话里越来越长的 history；
- 同一用户连续追问时，上一轮 prompt 是下一轮 prompt 的前缀。

如果没有前缀缓存，每条请求都要把这些前缀 token 重新做一遍 prefill。[Ch 02 — KV cache 显存账本与推理指标](./02-kv-cache-and-metrics.md) 说过，prefill 阶段要计算整段 prompt 的 Q/K/V 与 attention，计算量随 prompt 长度增长；[Ch 07 — BlockPool 与引用计数](./07-block-pool-and-refcount.md) 又告诉我们，KV cache 本来就是按块存、按 refcount 管理的。两件事合起来就很自然：**既然块能共享，为什么不让相同前缀的请求直接复用已经算好的 KV 块？**

APC 的收益有多大？做一个纯推导的玩具估算。设 prompt 长 `P` 个 token，命中 `H` 个 token，只计算尾部 `P-H` 个 token：

- 对线性层（Q/K/V 投影、MLP），计算量与 token 数成正比：节省比例是 `H / P`。
- 对因果自注意力（causal attention），prompt 内需要算的 query-key 对数量约为 `P(P+1)/2`（含每个 query 对自身的对角项）。命中前缀 `H` 后，省下的是前 `H` 个 token 作为 query 的 attention 对，数量为 `H(H+1)/2`；新 token 仍然要 attend 到包括前缀在内的全部历史。节省比例是 `H(H+1) / (P(P+1))`，约 `(H/P)²`。

`08_prefix_cache_sim.py` 按这个模型输出了三个例子（推导值，不是实测）：

```text
prompt=1024, hit=512: 线性层计算量省 50.0%, causal attention pair 省 25.0%
prompt=1024, hit=960: 线性层计算量省 93.8%, causal attention pair 省 87.9%
prompt=256, hit=192: 线性层计算量省 75.0%, causal attention pair 省 56.3%
```

所以在长共享前缀（如 1024 token 命中 960）下，APC 的收益非常可观；短前缀（命中 10 token）只省一点线性层。收益不是线性的，而是和命中长度、注意力占比有关。此外，APC 复用同一份 KV 张量，**不改变模型前向的数学语义**：这是文档说它「won't change model outputs」的原因。工程上仍需保证 key 里包含所有影响 KV 的因素（LoRA、多模态输入、prefix 位置等），否则会错误复用；这正是哈希链与 extra keys 要解决的问题。

## 先建立直觉

前缀缓存的核心问题是：**给定一个逻辑块，怎么判断它和缓存里的某个块“算的是同一份 KV”？**

仅凭块内 token 不够。假设块大小 4，下面两条序列的第 2 块 token 都是 `[E, F, G, H]`：

```
序列 1: [A, B, C, D] [E, F, G, H] [I, J, ...]
序列 2: [X, Y, Z, W] [E, F, G, H] [I, J, ...]
```

在因果注意力下，`[E, F, G, H]` 的 KV 不仅取决于这 4 个 token，还取决于它们前面 attend 到的 `[A..D]` 或 `[X..W]`。如果只按块内 token 查缓存，序列 2 会错误复用序列 1 第 2 块的 KV。

所以哈希必须把**父块哈希**串进来，形成一条链：

```
Block 0: hash0 = hash(NONE,      tokens[0:4],  extra0)
Block 1: hash1 = hash(hash0,     tokens[4:8],  extra1)
Block 2: hash2 = hash(hash1,     tokens[8:12], extra2)
```

只要前缀有一个 token 不同，从那个块开始的所有哈希都不同，后续块自然无法命中。`docs/design/prefix_caching.md` 开头的图与文字就是这条链的定义：

```
                    Block 1                  Block 2                  Block 3
         [A gentle breeze stirred] [the leaves as children] [laughed in the distance]
Block 1: |<--- block tokens ---->|
Block 2: |<------- prefix ------>| |<--- block tokens --->|
Block 3: |<------------------ prefix -------------------->| |<--- block tokens ---->|
```

文档明确三条规则：

- 每个块的哈希是 `hash(tuple(parent_hash, block_tokens, extra_hashes))`；`extra_hashes` 可以包含 LoRA ID、多模态输入哈希、cache salt 等。
- **只缓存满块**（full block）。最后一个不足 `block_size` 的块不算哈希、不入缓存。
- 自 v0.11 起默认哈希算法是 `sha256`（此前版本不保证无碰撞），`vllm serve` 用 `--prefix-caching-hash-algo` 选择 `sha256` / `sha256_cbor` / `xxhash` / `xxhash_cbor`。

注意「只缓存满块」的原因：块内的 KV 在块被填满前是逐步写入的，部分块的 KV 只对已经存在的那几个 token 有定义；而哈希链是按固定块边界切片的，只有满块的 KV 才能作为稳定前缀被复用。Ch 06 的 `slot_mapping` 里最后一块可能空着几十个槽位，这些槽位不参与前缀缓存。

## 底层机制：哈希链的增量计算

### `hash_block_tokens`：单块哈希函数

`vllm/v1/core/kv_cache_utils.py:747` 定义了单块哈希：

```python
# vllm/v1/core/kv_cache_utils.py:747-778（节选）
def hash_block_tokens(
    hash_function: Callable[[Any], bytes],
    parent_block_hash: BlockHash | None,
    curr_block_token_ids: Sequence[int],
    extra_keys: tuple[Any, ...] | None = None,
) -> BlockHash:
    if not parent_block_hash:
        parent_block_hash = NONE_HASH

    curr_block_token_ids_tuple = tuple(curr_block_token_ids)
    return BlockHash(
        hash_function((parent_block_hash, curr_block_token_ids_tuple, extra_keys))
    )
```

三点值得细看：

- `parent_block_hash` 为 `None` 时用全局 `NONE_HASH`。`NONE_HASH` 在 `EngineCore` 启动时通过 `init_none_hash(caching_hash_fn)` 初始化（`vllm/v1/engine/core.py:257-260`），默认种子是 `"vllm-none-hash"`（`kv_cache_utils.py:106`）；对非加密 hash（如 xxhash），若没有共享种子会随机生成提示不可复现（`:150-156`）。这就是为什么纯模拟脚本要先调用 `kv_utils.init_none_hash(sha256)`，否则 `NONE_HASH` 还没被赋值。
- 哈希函数的输入是一个三元组 `(parent_hash, block_tokens_tuple, extra_keys)`，不是拼接字符串。`curr_block_token_ids` 先转成 `tuple`，避免 list 可变导致哈希不稳定。
- 返回类型是 `BlockHash`（`NewType`，底层是 `bytes`）。真正存进缓存表时还会拼上 group id（Ch 07 的 `BlockHashWithGroupId`）。

### `get_request_block_hasher`：逐块串链

`get_request_block_hasher()`（`vllm/v1/core/kv_cache_utils.py:1013`）返回一个函数，对 `Request` 计算「尚未计算的新满块哈希」。核心逻辑：

```python
# vllm/v1/core/kv_cache_utils.py:1033-1093（节选）
def request_block_hasher(request: Request) -> list[BlockHash]:
    start_token_idx = len(request.block_hashes) * hash_block_size
    num_tokens = request.num_tokens - num_hash_lookahead_tokens
    ...
    prev_block_hash_value = (
        request.block_hashes[-1] if request.block_hashes else None
    )
    new_block_hashes: list[BlockHash] = []
    while True:
        end_token_idx = start_token_idx + hash_block_size
        if end_token_idx > num_tokens:
            break  # 只哈希满块
        extra_keys, curr_mm_idx = generate_block_hash_extra_keys(
            request, start_token_idx, end_token_idx, curr_mm_idx
        )
        block_tokens = token_slice(
            request._all_token_ids, start_token_idx, end_token_idx
        )
        block_hash = hash_block_tokens(
            caching_hash_fn, prev_block_hash_value, block_tokens, extra_keys
        )
        new_block_hashes.append(block_hash)
        start_token_idx += hash_block_size
        prev_block_hash_value = block_hash
    return new_block_hashes
```

这段代码解释了为什么哈希是「增量」的：`request.block_hashes` 保存已经算过的块哈希，下次只从 `len(request.block_hashes)*hash_block_size` 开始算新块，前一哈希作为 `prev_block_hash_value`。decode 每生成一个 token，只有凑满一个新块时才追加一个哈希；未满块不产生哈希（`end_token_idx > num_tokens` 就 break）。

### extra keys：LoRA、多模态、cache salt 与 prompt embeds

`generate_block_hash_extra_keys()`（`vllm/v1/core/kv_cache_utils.py:677`）把四类额外信息拼进 extra keys：

| 来源 | 生成函数 | 值的形状 | 何时加入 |
| --- | --- | --- | --- |
| LoRA | `_gen_lora_extra_hash_keys`（`:630`） | `("lora", lora_name, lora_path)` | 请求带 `lora_request` 时 |
| 多模态输入 | `_gen_mm_extra_hash_keys`（`:562`） | `("mm", identifier, offset_in_block)` | 块覆盖多模态 placeholder 时 |
| cache salt | 内联在 `:699-703` | `("cache_salt", request.cache_salt)` | **仅当 `start_token_idx == 0`** 且请求带 salt |
| prompt embeds | `_gen_prompt_embeds_extra_hash_keys`（`:650`） | `("prompt_embeds", sha256_digest)` | 请求带 `prompt_embeds` 时 |

有 extra keys 就返回一个 tuple；全为空时返回 `None`（`:712-715`）。注意 cache salt 只加在第一个块（`start_token_idx == 0`）。这足以让不同 salt 的两条请求从块 0 起整条哈希链分叉，因为后续块的父哈希已经不同；同时不额外改变块 1 之后 extra keys 的形状，便于同租户内复用。

脚本 `08_prefix_cache_sim.py` 调用了真实的 `generate_block_hash_extra_keys` 和 `hash_block_tokens`，真实输出：

```text
block 0 extra keys: ((('cache_salt', 'tenant-a'),), 0)
block 1 extra keys: (None, 0) （salt 只加在第一个块）
无 salt : 89358a652d2543cd
tenant-a: 3ebe99e5f5dc88ee
tenant-b: 10684efc05c3205a
```

同一个 4-token 块，没有 salt、tenant-a、tenant-b 产生三个不同的哈希；不同 tenant 之间不能复用，同 tenant 的请求共享前缀时可以复用。多模态与 LoRA 的逻辑类似：如果同一段文本用了不同 LoRA，它们的 KV 本来就不一样，哈希必须不同（`_gen_lora_extra_hash_keys` 连 `lora_path` 都放进 key，注释说明改名的 LoRA 指向不同 adapter 时不能复用旧 KV）。

## 命中查找：get_computed_blocks 与最长前缀

块哈希在请求创建/追加 token 时就算好存进 `request.block_hashes`。真正查缓存发生在 `KVCacheManager.get_computed_blocks()`（`vllm/v1/core/kv_cache_manager.py:315`）：

```python
# vllm/v1/core/kv_cache_manager.py:338-356（节选）
if not self.prefix_cache_lookup_enabled(request):
    return self.empty_kv_cache_blocks, 0, 0

# NOTE: When all tokens hit the cache, we must recompute the last token
# to obtain logits. Thus, set max_cache_hit_length to prompt length - 1.
# This can trigger recomputation of an entire block because
# allocate_slots() requires num_computed_tokens to be block-size aligned. ...
max_cache_hit_length = request.get_max_cache_hit_length(max_cache_hit_length)
computed_blocks, num_new_computed_tokens, num_uncached = (
    self.coordinator.find_longest_cache_hit(
        request.block_hashes, max_cache_hit_length, request.num_tokens
    )
)
```

三个返回值的含义：

1. `computed_blocks`：命中的物理块（按 KV cache group 分组，`KVCacheBlocks`）；调用方会用它们构造该请求的块表（Ch 06）。
2. `num_new_computed_tokens`：命中前缀覆盖的 token 数（`命中块数 × block_size`，或更细粒度匹配的 token 数）；`get_computed_blocks` 只查找、不占引用，随后调度器把它传给 `allocate_slots`，在 `allocate_new_computed_blocks` 中 `block_pool.touch` 这些块（`vllm/v1/core/single_type_kv_cache_manager.py:417-419`），避免块在请求真正使用前被驱逐；`request.num_computed_tokens` 则在调度完成后由 `_update_after_schedule` 按本次调度的 token 数递增（`vllm/v1/core/sched/scheduler.py:1935-1938`）。
3. `shared_prefix_boundary`：混合/稀疏保留组（Mamba、滑动窗口）场景下未缓存的共享前缀边界；普通 Transformer 为 0。这是 v0.35.0 新加的细节，Ch 10 会展开，本章可以暂时忽略。

### 为什么总是少一个 token？

`request.get_max_cache_hit_length()`（`vllm/v1/request.py:357-361`）是理解命中数的关键：

```python
def get_max_cache_hit_length(self, bound: int | None = None) -> int:
    """Longest prefix cache hit allowed, optionally tightened by bound."""
    # The last token is always recomputed to produce logits.
    limits = (self.num_tokens - 1, self.prefix_cache_hit_limit, bound)
    return min(limit for limit in limits if limit is not None)
```

模型要对最后一个 token 输出 logits 才能采样第一个生成 token；如果整段 prompt 的 KV 都从缓存读，最后一个位置就没有经过本请求的前向计算，也没有 logits。所以 vLLM 固定把命中上限设为 `num_tokens - 1`。而 `allocate_slots` 要求 `num_computed_tokens` 按 `block_size` 对齐（注释 `:348-350`），于是：

```
最大可命中块数 = (num_tokens - 1) // block_size
命中 token 数  = 最大可命中块数 × block_size
```

这就出现一个反直觉的边界：**当 prompt 长度恰好是 block_size 的整数倍时，最后一个满块不能命中**。例如 `block_size=4`、prompt 长 8（两个满块）：`(8-1)//4 = 1`，只命中第一个块（4 token），第二个块必须重算。源码 `FullAttentionManager.find_longest_cache_hit()`（`vllm/v1/core/single_type_kv_cache_manager.py:883`）里的 `islice(full_block_hashes, max_length // block_size)` 正是这个截断：

```python
# vllm/v1/core/single_type_kv_cache_manager.py:925-933（节选）
# Phase 1: longest run of cached full blocks from the start. A missing
# block implies every later block misses too (chained hashes).
for block_hash in itertools.islice(full_block_hashes, max_length // block_size):
    cached_block = block_pool.get_cached_block(block_hash, kv_cache_group_ids)
    if not cached_block:
        break
    for computed, cached in zip(computed_blocks, cached_block):
        computed.append(cached)
```

注意 `if not cached_block: break`：因为哈希是链式的，第一块没命中，后面所有块的父哈希都不同，不可能命中，直接停止。这让查找复杂度是 O(命中块数)，而不是 O(总块数)。

### 用脚本的五个例子建立手感

`08_prefix_cache_sim.py` 用 block_size=4 跑了五个场景（真实输出）：

```text
A (12 token, 冷启动): hit_tokens=0 computed_tokens=12 ... table=[0,1,2]
B (12 token, 前 10 相同): hit_tokens=8 computed_tokens=4 hit_rate=66.7% ... hits=[0,1]
C (13 token, A + 1): hit_tokens=12 computed_tokens=1 hit_rate=92.3% ... hits=[0,1,2]
D (8 token，全部 hash 都已缓存): hit_tokens=4 computed_tokens=4 hit_rate=50.0%
E (3 token): hit_tokens=0 computed_tokens=3
```

逐个解释：

- **A**：冷启动，3 个满块被缓存（`table=[0,1,2]`）。
- **B**：前 10 个 token 与 A 相同，但第 3 个满块（token 8..11）不同；命中前两块（8 token），第 3 块重算 4 token。即使共享到第 10 个 token，块粒度决定只能命中到块边界 8。命中率按 token 计是 `8/12 = 66.7%`。
- **C**：在 A 的 12 token 后追加 1 个 token，长度 13。命中上限 12，恰好等于 A 的三个满块总长，因此 3 块全命中，只算 1 个 token；命中率 `12/13 = 92.3%`。这是多轮对话、继续生成时最典型的收益。
- **D**：长度 8（恰好两个满块）。虽然两个块的哈希都在缓存里，但命中上限是 7，只能命中 1 块（4 token），重算第 2 块；命中率 50%。这不是 bug，而是「最后 token 必须算 logits」+「块对齐」共同造成的。
- **E**：3 token 不足一块，不产生满块哈希，完全不能命中；也不会把它塞进缓存（`hash 键数` 保持 4，因为 A 的 3 个 + B 独有的 1 个）。

还有一个细节：如果同一请求的某个满块被缓存时，缓存里已经有相同哈希的块，vLLM 会保留两个（Ch 07 的 `BlockHashToBlockMap` 支持重复项）。脚本输出里出现了：

```text
重复 hash: 7067919812d6 -> block ids [1, 4]
```

这是 D 在命中块 0 后分配了块 4，并把它缓存成 A 的块 1 的副本（A 的块 1 也还在），与 `docs/design/prefix_caching.md` 的 Duplicated blocks 一致：append-only 块表不回头改指向，等请求释放时重复块自然回到池子。

## 动手跑 1：纯 Python 模拟命中、未命中、淘汰

运行：

```bash
cd /data/Learning-with-Claude
.scratch/vllm-env/bin/python ml/vllm/code/08_prefix_cache_sim.py
```

脚本分六段：命中与未命中、LRU 淘汰、extra keys（salt）、弱哈希碰撞、prefill 节省推导、真实 `CacheConfig` 默认值。前面已经引用了命中/salt 的输出，下面是 LRU 与碰撞段：

### 块池耗尽与 LRU 淘汰

```text
== 2. LRU 淘汰（3 块池）==
X cached, queue: [2, 1, 0]
X 第 0 块在缓存中: True
Y (3 块新前缀): hit_tokens=0 computed_tokens=12 hit_rate=0.0 ... evictions= 3
X 再次到达: hit_tokens=0 computed_tokens=12 hit_rate=0.0 ... evictions= 6

-- 仍在使用的块不会被淘汰：块池耗尽直接报错 --
新请求需要 3 块但空闲 0 -> ValueError : Cannot get 3 free blocks from the pool
```

解释：

- X 的 3 个块填满 3 块池并释放（`ref_cnt=0`，在空闲队列里）。Y 的前缀完全不同，需要 3 个新块；`get_new_blocks` 依次弹出队头，发现它们都带着旧 hash，先驱逐（`evictions=3`）再分配，于是 X 的缓存全部消失。X 再次到达时全 miss，再驱逐 Y 的 3 块（`evictions=6`）。
- 当 X 的 3 块仍在使用（`ref_cnt>0`，不在空闲队列）时，池里空闲块数为 0。Y 需要 3 块时，块池不会抢占正在使用的块，而是抛出 `ValueError: Cannot get 3 free blocks from the pool`。真实系统里这对应调度器判断「KV 空间不足」后不调度或触发抢占（Ch 14），块池本身不做抢占决策。这是「空闲块才可淘汰」边界的直接演示。

### 弱哈希碰撞：为什么默认是 sha256

脚本第 4 段故意把哈希换成 8-bit（只取 MD5 的第一个字节）来制造碰撞：

```text
== 4. 故意把哈希弱化成 8-bit：碰撞如何破坏缓存 ==
碰撞块 1: (0, 0, 3, 1) -> fc
碰撞块 2: (0, 0, 3, 2) -> fc
两者 hash 相同但 token 不同: True | 候选数: 14
请求 a 后: 0 token 命中；请求 b 得到: 4 token 命中
20 个随机块的 8-bit 生日碰撞概率 ≈ 53.3%
sha256: 256-bit 输出，生日界 ~2^128 个块（量级估算，不可实际达到）
```

两组不同 token 的块产生了相同哈希 `fc`；请求 b 的前缀与 a 不同，却被缓存误判命中 4 个 token。真实场景下，这会让模型读到别的请求的 KV，轻则输出错误，重则造成信息泄露。8-bit 输出只有 256 个取值，20 个随机块的生日碰撞概率按 `1 - ∏(1 - i/256)` 计算约 53.3%；256-bit 的 sha256 生日界约 `2^128` 个块，工程上可忽略。

vLLM 在 v0.11 起把默认哈希改为 `sha256`（`vllm/config/cache.py:273`），正是为了避免这类碰撞。`--prefix-caching-hash-algo` 的四个选项（`vllm/config/cache.py:276-293` 的文档说明）：

| 选项 | 序列化 | 哈希 | 特点/适用 |
| --- | --- | --- | --- |
| `sha256`（默认） | Python `pickle` | SHA-256 | 最安全；不同 Python/vLLM 版本的 pickle 字节可能不同，跨版本不保证可复现 |
| `sha256_cbor` | canonical CBOR（需 `cbor2`） | SHA-256 | 跨语言/跨版本可复现，适合多环境共享缓存 |
| `xxhash` | `pickle` | xxHash 128-bit | 更快，非加密；需安装 `xxhash`；文档强调多租户环境要评估碰撞/泄露风险 |
| `xxhash_cbor` | canonical CBOR | xxHash 128-bit | 可复现 + 快，仍需 `xxhash`，安全取舍同上 |

如果只是单机、单版本、低对抗环境，xxhash 的速度可能有吸引力；多租户或跨版本共享缓存时，`sha256` / `sha256_cbor` 更稳。安全性不是「xxhash 一定会被攻击」这种绝对话，而是「文档明确要求评估风险容忍度」；课程里按官方文档的措辞理解即可。

## 动手跑 2（可选）：在 opt-125m 上观察 APC

`ml/vllm/code/08_apc_opt125m_probe.py` 会在 CPU 上加载 `facebook/opt-125m` 两次生成同一 prompt，用 Prometheus 计数器观察命中。运行前必须满足本机 vLLM CPU 的以下前置（Ch 05 详细解释过）：

```bash
cd /data/Learning-with-Claude
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/08_apc_opt125m_probe.py
```

脚本关键设置：`model="facebook/opt-125m"`、`max_model_len=256`、`enforce_eager=True`、`gpu_memory_utilization=0.4`、`disable_log_stats=False`、顶层 `if __name__ == "__main__":`。为什么需要这些：

- `LD_PRELOAD`：CPU wheel 需要 Intel OpenMP 运行时；
- `TRITON_DEFAULT_BACKEND=cpu`：规避本机可见 NVIDIA 驱动但 torch 为 CPU 版时，Triton 选 CUDA driver 导致的 `AssertionError: Torch not compiled with CUDA enabled`；
- `gpu_memory_utilization=0.4`：在 CPU 上控制保留的 host 内存比例；默认 0.9 在本机 15 GiB 内存下会因 KV 预留过大报内存不足；
- `if __name__ == "__main__"`：V1 用 multiprocessing spawn 起 `EngineCore`，没有 main guard 会递归 re-import；
- `disable_log_stats=False`：**离线 `LLM` 默认把 `disable_log_stats` 设为 `True`**（`vllm/entrypoints/llm.py:236-237`），此时 `llm.get_metrics()` 会直接 `AssertionError: Stat logging disabled`（我们第一次运行就撞上了这个错误，脚本已修正）。

本次在共享机器（i7-7700，4 物理核 / 8 逻辑核，15.02 GiB RAM，其他进程同时运行）上的真实输出摘录：

```text
CacheConfig().block_size (config 默认) = 64
...
(EngineCore pid=968751) INFO ... CPU KV cache size: 135,552 tokens, Maximum concurrency for 256 tokens per request: 529.50x
load_seconds=80.19
enable_prefix_caching= True | resolved block_size= 128 | prefix_caching_hash_algo= sha256
prompt_tokens=154, full_blocks=1, predicted_hit_tokens_for_repeat=128
round=1 elapsed_s=2.02 prompt_tokens=154 output_token_ids=[22, 133] delta_queries=154 delta_hits=0 round_hit_rate=0.000
round=2 elapsed_s=0.76 prompt_tokens=154 output_token_ids=[22, 133] delta_queries=154 delta_hits=128 round_hit_rate=0.831
metrics_snapshot: {'vllm:prefix_cache_queries': 308.0, 'vllm:prefix_cache_hits': 128.0}
```

怎么读这段输出：

- **`enable_prefix_caching=True`**：V1 对支持前缀缓存的生成模型默认开启。`CacheConfig.enable_prefix_caching` 默认 `True`（`vllm/config/cache.py:271`）；CLI 的 `--enable-prefix-caching` 默认 `None`，在 `vllm/engine/arg_utils.py:3107-3147` 里按 `model_config.is_prefix_caching_supported` 决定（`vllm/config/model.py:2503`）。decoder-only 的 OPT 支持，所以开着。
- **`resolved block_size=128` 而不是 64**：配置默认 64（`vllm/config/cache.py:185`），但 CPU 平台通过 `vllm/platforms/cpu.py:575-589` 把未显式指定的 block_size 设为 128。这直接影响命中数预测：prompt 154 token，满块数 `154 // 128 = 1`，命中上限 `(154-1) // 128 = 1` 块，所以重复请求命中的是 128 token，而不是 154 或 64。
- **第一轮** `delta_queries=154, delta_hits=0`：冷启动，前缀缓存表为空，所有 154 token 都算 prefill。**第二轮** `delta_hits=128`，命中率 `128/154 = 0.831`，输出 token 相同（`[22, 133]`，greedy 下符合预期）。
- **`elapsed_s` 2.02 → 0.76**：这个耗时下降与「少算 128 token」方向一致，但它是共享机器上单次测量，受 CPU 负载、调度、warm-up 影响，不能当性能基准。课程里只用它说明「命中确实省了 prefill」，不要引用为吞吐数字。
- **`135,552 tokens`**：与 Ch 05 基线一致（`135552 / 128 = 1059` 个 block），说明本机 CPU 的 KV 容量可以容纳足够多的缓存块；如果容量更小，第二轮前可能已经发生 LRU 淘汰，命中会变差。

如果你不想等 80 秒加载模型，本章的纯 Python 模拟已经覆盖哈希链、命中、淘汰与碰撞；实测脚本只作为「在真实引擎里看到这些数字」的补充。

## 命中率指标：日志与 Prometheus 怎么读

vLLM 把前缀缓存统计分成两层：每个请求的统计（`PrefixCacheStats`）与按最近 N 个请求聚合的指标（`CachingMetrics`）。

### 每请求记录

调度器在请求被准入（admission）时调用 `KVCacheManager.record_prefix_cache_stats(request, num_hits)`（`vllm/v1/core/kv_cache_manager.py:304-313`）；内部调用 `PrefixCacheStats.record()`（`vllm/v1/metrics/stats.py:139-171`）：

```python
def record(self, num_tokens, num_hits, preempted, hits_by_source=None):
    if preempted:
        self.preempted_requests += 1
        self.preempted_queries += num_tokens
        self.preempted_hits += num_hits
        return
    self.requests += 1
    self.queries += num_tokens
    self.hits += num_hits
    ...
```

注意 `queries` 记的是 `request.num_tokens`（准入时的 prompt token 数，此时还没有 output token），`hits` 是 `num_new_local_computed_tokens`（本地命中 token 数）。被抢占过的请求单独统计到 `preempted_*`，不与新请求混在一起，避免重调度把命中率算花。

`CachingMetrics`（`vllm/v1/metrics/stats.py:40-120`）维护最近 `max_recent_requests=1000` 个请求的滚动窗口，`hit_rate` 属性返回 `aggregated_query_hit / aggregated_query_total`（分母为 0 时返回 0）。默认 1000 来自 `CachingMetrics.__init__` 的默认参数。这段日志行的格式来自 `vllm/v1/metrics/loggers.py:333-335` 的 `log_parts.append("Prefix cache hit rate: %.1f%%")`，仅当 `prefix_caching_metrics` 非空时打印（即至少有过一次前缀缓存查询）；按本次两轮指标（128/308）计算，若打印会是：

```text
Prefix cache hit rate: 41.6%
```

离线 `LLM.generate` 这次探针没有打印统计行（统计日志的触发时机与 interval 有关），但计数器本身可用 `llm.get_metrics()` 读到。

### Prometheus 计数器

Prometheus 侧有两个计数器（`vllm/v1/metrics/loggers.py:675-692` 定义，`:1184-1189` 更新）：

- `vllm:prefix_cache_queries`：查询的 token 总数；
- `vllm:prefix_cache_hits`：命中的 token 总数。

它们记录的是 token 数，不是请求数；`hit_rate = hits / queries`。用实测数字核对：两轮请求后 `queries=308`（`154 + 154`）、`hits=128`，总命中率 `128/308 = 41.6%`；只看第二轮增量是 `128/154 = 83.1%`。这个差异说明：**冷启动请求会拉低滚动指标，看指标要结合批次与时间窗口**。如果业务上大部分请求共享长系统提示，稳态命中率会接近系统提示占 prompt 的比例；如果请求前缀随机，命中率会很低。

还有一个边界：`prefix_cache_lookup_enabled(request)`（`vllm/v1/core/kv_cache_manager.py:260-262`）在 `enable_caching=False` 或 `request.prefix_cache_hit_limit == 0` 时返回 `False`，这次请求根本不进入查询统计（`record_prefix_cache_stats` 第一行就检查它），因此这类请求不会出现在 `queries` 里。比如要求 prompt logprobs 的请求可能设置 `prefix_cache_hit_limit=0` 跳过缓存读取，避免统计被污染。

## 对比与取舍

| 方案 | 复用单位 | 命中判定 | 优点 | 代价/边界 |
| --- | --- | --- | --- | --- |
| 无前缀缓存 | 无 | 无 | 实现简单，内存全部留给活跃请求 | 共享前缀重复算 prefill；长 few-shot 场景 TTFT 高 |
| vLLM APC（哈希链 + 块表） | 满块（block_size 个 token） | 链式哈希命中，前缀必须逐块一致 | 实现与分页块池天然结合；块可共享、可 LRU 淘汰 | 只有满块可命中；块粒度导致块内差异浪费；哈希计算/内存开销 |
| Radix tree（如 SGLang 的思路） | 树节点/块 | 按 token 前缀沿树走 | 自然表示共享前缀的分叉，查找可能更细 | 实现与并发/淘汰策略不同；本课不展开，只作设计对比 |
| 输出缓存 / 请求级缓存 | 整条请求输出 | prompt 完全相等 | 命中直接返回全部输出，收益最大 | 只能处理完全相同的 prompt + sampling 参数；不覆盖前缀部分复用 |

具体到 APC 的几个取舍：

- **只缓存满块**：换来实现简洁、哈希稳定、KV 张量不可变；代价是部分块无法共享，且「prompt 长度恰好是 block_size 整数倍」时会损失最后一个块（D 例）。v0.35.0 已有更细粒度的 `prefix_match_unit` / `hash_block_size` 与混合组匹配（`vllm/config/cache.py:210-218` 的 `prefix_match_unit` 文档），但默认路径仍是块对齐；Ch 10 会讲混合管理的边界。
- **块大小**：块越大，元数据和哈希条目越少，但命中粒度越粗、内部碎片越多；块越小，共享更细，但块表与哈希条目更多。Ch 06 讲过 `block_size` 还受 backend 约束，CPU 默认 128、MLA 默认 16/256。
- **哈希算法**：`sha256` 安全但序列化/哈希有成本；`xxhash` 快但非加密；`sha256_cbor` 可复现。取舍取决于部署环境（多租户？跨版本共享？性能压力？）和威胁模型。
- **开关**：`--enable-prefix-caching` 在支持的前缀模型上默认开。若请求前缀完全不重复，APC 的哈希计算与缓存表占用换不来命中；但通常哈希开销远小于一次 prefill，且占用的块本来也是池的一部分，所以默认开是合理的。只有在安全隔离（多租户且无法用 salt）或内存极度紧张且没有复用场景时，才考虑关闭。
- **LRU 淘汰**：缓存块在空闲队列里按 LRU 淘汰（Ch 07 的队列规则），不需要额外维护优先队列；代价是它不能区分「哪些前缀未来更可能被复用」，只是近似。LRU 在请求局部性强的场景表现好；若访问模式循环扫描大于缓存的集合，会抖动，这是所有 LRU 的共性。

## 踩雷集锦

1. **「一模一样的 prompt 第二次应该 100% 命中」→ 错。**
   命中上限是 `num_tokens - 1`（`vllm/v1/request.py:357-361`），最后一个 token 必须重算以得到 logits；而且对齐到块后会丢掉整块。8 token、block_size=4 的第二个请求只命中 4 token；154 token、block_size=128 的 opt-125m 探针只命中 128 token。算命中率时要按块算，不要按 token 直觉算。

2. **「前 10 个 token 相同就该命中 10 个 token」→ 错。**
   命中以块为单位：前 10 个相同但块边界在 4、8，只能命中到 8；第 3 块内只要有 token 不同（或该块未满），整块不命中。脚本 B 例的 `hit_tokens=8` 就是直接证据。

3. **「block_size 是 64，所以 154 token 会命中 128」→ 碰巧对但理由可能错。**
   配置默认 64，CPU 平台会用 128（`vllm/platforms/cpu.py:575-589`）。154 token 在 block_size=128 时满块数为 1、命中 128；在 block_size=64 时满块数为 2、命中上限 `(154-1)//64*64 = 128`，数值碰巧一样，但块数完全不同（1 块 vs 2 块），哈希条目、块表长度、淘汰粒度都不同。先确认 `resolved block_size` 再算。

4. **「命中率 = 命中的请求数 / 总请求数」→ 不准确。**
   `vllm:prefix_cache_queries` 与 `vllm:prefix_cache_hits` 都是 **token 数**；`CachingMetrics.hit_rate = hits/queries` 是 token 级命中率。第一轮冷启动 154 queries/0 hits 会把两轮平均拉到 41.6%，而稳态单看第二轮是 83.1%。汇报命中率时写清窗口（最近 1000 请求）与是否包含冷启动。

5. **「哈希只看块内 token 就够了」→ 错，会跨前缀误复用。**
   `hash_block_tokens` 把 `parent_block_hash` 放进哈希输入（`vllm/v1/core/kv_cache_utils.py:747-778`），链式结构保证前缀变化会传播到后面所有块。另外 LoRA、多模态、cache salt、prompt embeds 都进入 extra keys（`generate_block_hash_extra_keys`，`:677`）；少了任何一项都可能让不同语义的 KV 撞到同一个 key。

6. **「cache_salt 每个块都加，越安全」→ 误解实现。**
   源码只在 `start_token_idx == 0` 时加入 `("cache_salt", request.cache_salt)`（`:699-703`）。因为哈希是链式的，第一块差异会让后续所有块哈希分叉；只在第一块加可以保持 extra keys 形状稳定、减少每块序列化字符串的开销。你自己的实现当然可以每块加，但要理解 vLLM 的选择与脚本实测输出（block 1 的 extra keys 为 `None`）。

7. **「xxhash 一定比 sha256 好」→ 取决于威胁模型与可复现性。**
   文档明确：`xxhash` 更快但非加密，理论上增加碰撞风险，多租户环境需要评估泄露风险；`sha256` 的 pickle 序列化在不同 Python/vLLM 版本下可能不可复现，跨环境共享缓存要配合 `sha256_cbor`。没有脱离部署条件的「最佳算法」。

8. **「离线 LLM 随时能读 `llm.get_metrics()`」→ 错。**
   离线 `LLM` 默认 `disable_log_stats=True`（`vllm/entrypoints/llm.py:236-237`），此时 `get_metrics()` 会断言失败：`AssertionError: Stat logging disabled`（实测第一次探针就撞到）。想用 Prometheus 计数器观察命中，传 `disable_log_stats=False`；或者直接看引擎日志/自己调用 `VllmConfig` 配置。

## 进阶：再往深一层

- **更细粒度的 prefix 匹配**：v0.35.0 的 `CacheConfig.prefix_match_unit`（`vllm/config/cache.py:210-218`）允许命中边界小于物理 `block_size`（例如 block_size=1024 的混合模型里按 32 token 匹配），`hash_block_size` 与 `scheduler_block_size` 分开（`vllm/v1/core/kv_cache_utils.py:859-985` 的 `resolve_kv_cache_block_sizes`）。这进入混合 KV（Ch 10）的领域；基础单组 full-attention 模型仍是一次一块。
- **lookahead 哈希**：投机解码（Ch 16）中，草稿模型在块末尾的 KV 依赖后面几个 token；`num_hash_lookahead_tokens`（`get_request_block_hasher` 参数）让每个块哈希额外覆盖 L 个后续 token，并变成 `(extra_keys, *lookahead_token_ids)`（`kv_cache_utils.py:1026-1030` 注释）。默认 0，普通生成路径不受影响。
- **`shared_prefix_boundary` 与稀疏保留**：`get_computed_blocks` 的第三个返回值（`kv_cache_manager.py:331-335`、`:368-374`）是给 Mamba/滑动窗口这类稀疏保留组用的：它们可能只缓存了共享前缀的一部分，vLLM 要「钉住」这个边界，避免跨请求复用被丢掉。普通 full-attention 场景该值为 0。
- **KV cache 事件**：当 `enable_kv_cache_events=True` 时，`cache_full_blocks` 会生成 `BlockStored`/`BlockRemoved` 事件（`vllm/v1/core/block_pool.py` 的 `kv_event_queue`），用于 KV connector、P/D 分离（Ch 30）同步前缀缓存。事件里包含 block hash、parent hash、token 范围与 extra keys；默认关闭，不影响本地推理。
- **跳过缓存的请求类型**：带 prompt logprobs 的请求、部分 pooling 模型、`prefix_cache_hit_limit=0`、`skip_reading_prefix_cache` 等会跳过本地前缀查询（`kv_cache_manager.py:260-262`、`:338-343`；request 侧 `:369-377`）。读性能问题时若发现某类请求命中率恒为 0，先查这些开关。
- **`cache_salt` 的反计时攻击用途**：`docs/design/prefix_caching.md` 的 Security 一节说明，salt 用于多租户隔离，防止攻击者通过响应延迟差异探测其他用户是否缓存了某段内容；它不加密 KV，只是让不同 salt 的哈希链不重合。

## 动手练习

1. **手算哈希链与命中**：用 `hash_block_tokens`（先 `init_none_hash(sha256)`）给序列 `[10, 11, 12, 13, 14, 15, 16, 17, 18]`（9 token）、block_size=4 算哈希。再给另一条前 7 个 token 相同、第 8 个 token 不同的 9 token 序列算哈希。问：
   - 两条序列各有几个满块哈希？
   - 哪些块哈希相同？命中多少 token？
   - 若第二条序列长度是 8，命中数会不会变？为什么？
2. **改块大小重跑命中表**：把 `08_prefix_cache_sim.py` 的 `block_size=4` 改成 8，重跑 A–E。记录每个场景的 `hit_tokens`、`computed_tokens`、`hit_rate`，并解释 D 例（8 token）为什么变成「0 token 命中」（提示：`(8-1)//8 = 0`）。
3. **实现一个带 LRU 的简化 APC**：在 `PrefixCacheSim` 基础上加 `max_blocks` 限制，写一个测试：依次请求前缀 `X`、`Y`、`Z`（各 2 块，容量 4 块），再请求 `X`，断言 `X` 的第一个块已经 miss。检查你的实现是否遵循 Ch 07 的「命中时 `touch` 移出空闲队列、释放时有 hash 放队尾」。
4. **salt 隔离实验**：用 `08_prefix_cache_sim.py` 里的 `compute_block_hashes(..., salt=...)`，给同一 prompt 分别用 `delta` `None`、`tenant-a`、`tenant-b` 跑两次请求。记录 miss/hit，并验证：同 salt 第二次命中，不同 salt 每次都 miss。
5. **可选真实观察**：在能跑 CPU vLLM 的机器上修改 `08_apc_opt125m_probe.py` 的 prompt，使 `prompt_tokens` 落在 130–250 之间、尝试先发 prompt A 再发「A + 一个额外 token」，对比 `delta_hits` 是否增加。注意共享机器上只看计数，不把耗时当结论；同时记录 `resolved block_size`。

## 本章重点整理

- APC 让共享前缀的请求复用已计算好的 KV 块；只缓存满块，命中以块为粒度。
- 块哈希是链式的：`hash_block_tokens(hash_fn, parent_hash, block_tokens, extra_keys)`（`vllm/v1/core/kv_cache_utils.py:747`），父哈希为 `None` 时使用 `NONE_HASH`；`get_request_block_hasher`（`:1013`）增量计算每个新满块的哈希。
- extra keys 来自 LoRA、多模态输入、cache salt（仅块 0）、prompt embeds（`generate_block_hash_extra_keys`，`:677`），保证不同语义的 KV 不会共用 key。
- `KVCacheManager.get_computed_blocks`（`vllm/v1/core/kv_cache_manager.py:315`）按 `max_cache_hit_length = min(num_tokens - 1, ...)` 查最长前缀；`FullAttentionManager.find_longest_cache_hit`（`vllm/v1/core/single_type_kv_cache_manager.py:883`）逐块查表，遇 miss 即停。
- 命中上限少一个 token，所以 prompt 长度恰为 block_size 整数倍时会重算最后一块；`get_computed_blocks` 的注释（`kv_cache_manager.py:345-350`）明确说明这是为得到 logits 且保持块对齐。
- 命中率指标：`PrefixCacheStats`（每请求）与 `CachingMetrics`（最近 1000 请求滚动）；Prometheus 计数器 `vllm:prefix_cache_queries` / `vllm:prefix_cache_hits` 统计 token 数；日志行在 `vllm/v1/metrics/loggers.py:334`。
- 哈希算法默认 `sha256`（v0.11 起，`vllm/config/cache.py:273`），可用 `--prefix-caching-hash-algo` 切换 `sha256_cbor` / `xxhash` / `xxhash_cbor`；非加密 hash 有碰撞与多租户泄露风险，跨版本可复现性选 CBOR 变体。
- 本机 CPU 实测（opt-125m，共享机器）：`resolved block_size=128`，154 token prompt 重复请求第二轮 `delta_hits=128`（83.1%），总指标 `queries=308, hits=128`；耗时 2.02s→0.76s 仅作功能示例，不作性能结论。

## 自我检核

- [ ] 不看笔记，解释为什么哈希链必须包含父块哈希，并用两条「块内 token 相同但前缀不同」的序列举反例。
- [ ] 两条 prompt 共享前 512 token（block_size=64），第二条总长 1024。最多命中多少 token？如果两条 prompt 完全相同（总长仍为 1024），命中会变成 1024 吗？写出计算式。
- [ ] `generate_block_hash_extra_keys` 的四个来源分别是什么？cache salt 为什么只加在第一个块？
- [ ] `get_computed_blocks` 返回的三个值分别是什么？调度器拿到 `num_new_computed_tokens` 后会对块做什么（`touch` 在哪一步）？
- [ ] `vllm:prefix_cache_queries` 和 `vllm:prefix_cache_hits` 统计的是什么单位？为什么两轮请求的总命中率（41.6%）和第二轮命中率（83.1%）不同？
- [ ] 什么情况下应该考虑从 `sha256` 切到 `sha256_cbor` 或 `xxhash`？分别承担什么风险？
- [ ] 为什么 APC 不会改变模型的数学输出？如果 LoRA 权重或模型权重更新了，前缀缓存要做什么处理？
- [ ] 面试问「vLLM 前缀缓存怎么实现、命中率怎么算、有哪些坑」，用 60 秒给出结构化回答。

## 延伸阅读

1. **vLLM 设计文档：Automatic Prefix Caching（v0.35.0）** — <https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/prefix_caching.md>
   - 读哪里：开头的哈希链定义、Data Structure、Block Allocation / Free / Duplicated blocks / Eviction，以及 Security（cache salt）一节。
   - 能学到什么：官方对哈希输入、extra keys、只缓存满块、LRU 淘汰与重复块的设计说明；本章的规则几乎逐条对应这份文档，读它能确认哪些是官方契约、哪些是实现细节。
   - 前提：读完本章前半与 Ch 07 的块池状态机。
2. **vLLM 源码：`vllm/v1/core/kv_cache_utils.py` 与 `vllm/v1/core/kv_cache_manager.py`（v0.35.0）** — <https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_utils.py>、<https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_manager.py>
   - 读哪里：`kv_cache_utils.py:677-778`（extra keys 与 `hash_block_tokens`）、`:1013-1097`（`get_request_block_hasher`）；`kv_cache_manager.py:315-377`（`get_computed_blocks`）、`:304-313`（统计记录）。
   - 能学到什么：链式哈希的增量计算、`max_cache_hit_length` 的来源、`shared_prefix_boundary` 的含义、统计记录时机；比本章伪代码更完整。
   - 前提：知道 `Request.block_hashes` 与 `BlockPool.get_cached_block`；学过 Ch 06/07。
3. **vLLM 源码：`vllm/v1/core/single_type_kv_cache_manager.py` 的 `FullAttentionManager.find_longest_cache_hit`（v0.35.0）** — <https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/single_type_kv_cache_manager.py>
   - 读哪里：`:879-1019` 的 `FullAttentionManager`，重点是 `:883-960` 的 Phase 1 / Phase 2 匹配逻辑。
   - 能学到什么：`max_length // block_size` 截断、遇 miss 即 break 的链式依据、fine-grained 模式下如何探测块内边界；这也是 Ch 10 混合 KV 的基础。
   - 前提：理解块对齐与 `block_hashes` 的顺序；知道 `KVCacheSpec` 的整体概念即可。
4. **vLLM V1 发布博客（2025-01-27）** — <https://blog.vllm.ai/2025/01/27/v1-alpha-release.html>
   - 读哪里：V1 对 KV cache manager 与 prefix caching 的重写动机、块管理和调度器解耦的设计段落。
   - 能学到什么：为什么 V1 选择哈希链 + 块表 + 引用计数的组合，以及它与 V0 的差异；作为本章设计决策的历史背景。
   - 前提：读过 Ch 03 的 V1 背景与 Ch 06/07 的块管理基础。
5. **vLLM 官方文档：Automatic Prefix Caching 功能页（v0.35.0）** — <https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/automatic_prefix_caching.md>（渲染版：<https://docs.vllm.ai/en/v0.35.0/design/prefix_caching.html>）
   - 读哪里：功能开关（`--enable-prefix-caching`）、哈希算法选择、缓存盐与多租户说明。
   - 能学到什么：面向使用者的配置建议与安全注意事项；和本章源码视角互补，适合部署前对照。
   - 前提：不需要读源码；知道 `--prefix-caching-hash-algo` 的四个取值即可。

→ [Ch 09 PagedAttention 计算与 backend 接口](./09-paged-attention.md)
