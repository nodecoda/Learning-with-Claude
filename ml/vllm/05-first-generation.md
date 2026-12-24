# Ch 05 — 跑通第一条生成链路：CPU 上的 opt-125m 与离线 LLM.generate

> **目标**：在本机 CPU wheel 上加载 `facebook/opt-125m`，只启动一个 `LLM` 实例，完成 greedy、`max_tokens`、多 prompt 与 `temperature` 四组生成；能逐段读懂 V1 启动日志，能解释 `RequestOutput` / `CompletionOutput` 每个字段，并分清 `SamplingParams` 中控制长度、随机性与停止条件的参数。

> **环境**：vLLM 0.35.0+cpu（V1 引擎）、`torch 2.14.0+cpu`、`transformers 5.25.1`、Python 3.14.4、Linux x86_64（i7-7700，AVX2，无 AVX512，15.02 GiB RAM）。本章命令与输出均为本机实测；GPU 路径不在本章执行，全部标 `guided`。

## 为什么需要这个？

前面四章给了你三张地图：Ch 01 的自回归生成循环、Ch 02 的 KV cache 账本、Ch 04 的 V1 进程与模块划分。现在需要把三张图落到一次真实运行上，否则读源码时常会把“配置字段”“日志文字”和“运行时对象”混在一起。

第一次跑 vLLM 会看到几十行日志、三个不同的进程前缀，以及一个看似普通但持续 50 多秒的 `LLM(...)` 构造。这里至少有四个问题必须回答：

1. **启动到底做了什么**：为什么日志里会依次出现 `OPTForCausalLM`、`Chunked prefill`、`oneDNN` 回退、`CPU_ATTN`、`LBHNC`、`Warmup` 和 `CPU KV cache size`？
2. **返回对象是什么**：`llm.generate(...)` 返回的是字符串列表吗？`prompt_token_ids`、`outputs[0].token_ids`、`finish_reason` 分别在哪里？
3. **参数如何影响结果**：`max_tokens`、`temperature`、`seed`、`top_p` 分别控制长度、随机性和候选集，还是都在改模型本身？
4. **哪些数字可以拿来做基线**：`load_seconds=51.43` 能当性能基准吗？`135,552 tokens` 为什么每次可能略有波动？

这一章只做“把第一次真实生成跑通并读懂证据”，不展开调度与分页细节。调度预算交给 Ch 12–15，分页内存交给 Ch 06–11，服务层交给 Ch 25–30。

> 本章实测与 [Ch 00 — 环境搭建与证据基线](./00-environment-setup.md) 是**不同次运行**。共享机器上模型加载耗时、KV cache 容量会随可用内存与其他进程波动；Ch 00 曾记录 `Model loading took 0.47 / 0.86 GiB`、KV `135,552 tokens`，其他运行也出现过 `137,344 tokens`。请用你当前那次日志做基线，不要拿别人的耗时做硬指标。

## 先建立直觉

先把一次 `LLM(...)` 构造想成一条“配置进入、进程展开、资源落地”的流水线：

```text
用户参数                     进程与资源                         可观察结果
─────────                   ────────────                       ──────────
LLM(model=...,            MainProcess                         non-default args
    max_model_len=256,  ──► LLMEngine ──► EngineCoreClient    LLMEngine 对象
    enforce_eager=True,          │             │
    gpu_memory_utilization=.4)   │             ├─► EngineCore 进程
                                 │             │      ├─ Scheduler
                                 │             │      ├─ KVCacheManager
                                 │             │      └─ Executor
                                 │             └─► Worker 进程
                                 │                    ├─ 加载 opt-125m
                                 │                    ├─ 选 CPU_ATTN/linear
                                 │                    ├─ warmup
                                 │                    └─ profile 内存
                                 ▼
                          Auto set KV 预算 → 切 blocks → CPU KV cache size
                                 │
llm.generate(prompts,   ─────────┘
             params)   ──► 请求进入 EngineCore → 返回 RequestOutput 列表
```

三个关键直觉：

- **`LLM` 是同步门面，不是单进程执行器**：`LLM.__init__` 在当前进程构造 `LLMEngine`，`LLMEngine` 又通过 `EngineCoreClient.make_client` 拉起 EngineCore 与 Worker。日志前缀 `(MainProcess pid=...)`、`(EngineCore pid=...)`、`(Worker pid=...)` 就是进程地图。
- **启动耗时的大头不是权重读写**：本章实测 `Model loading took 0.41 GiB memory and 4.490699 seconds`，而整个 `load_seconds=51.43`。差额主要花在子进程启动、Python/模型初始化、warmup、内存测量与 KV cache 分配；耗时只能标注条件后比较。
- **一次加载，多组实验**：启动一次约 50 秒，生成 8 个 token 不到 0.3 秒。把 greedy、`max_tokens`、多 prompt、temperature 放进同一个 `LLM` 实例，既省时间，也避免把“重新启动的波动”误读成“参数带来的差异”。

## 最小可跑脚本与四组实验

完整脚本在 [`ml/vllm/code/05_first_generation.py`](./code/05_first_generation.py)。运行前确认没有别的 vLLM 引擎在占用共享机器，然后执行：

```bash
cd /data/Learning-with-Claude
ps -eo pid,cmd | grep -E 'vllm|EngineCore' | grep -v grep || true
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/05_first_generation.py
```

脚本的核心骨架如下（完整脚本还会打印配置字段与完整输出对象）：

```python
from vllm import LLM, SamplingParams

def main() -> None:
    llm = LLM(
        model="facebook/opt-125m",
        max_model_len=256,
        enforce_eager=True,
        gpu_memory_utilization=0.4,
    )
    # 1) greedy, 8 tokens
    out = llm.generate(
        "Hello, my name is",
        SamplingParams(temperature=0.0, max_tokens=8),
        use_tqdm=False,
    )[0]
    print(out.prompt_token_ids)
    print(out.outputs[0].token_ids, repr(out.outputs[0].text))
    print(out.outputs[0].finish_reason)

    # 2) max_tokens=4, 3) 多 prompt, 4) temperature+seed
    # 全部复用同一个 llm，避免重复启动

if __name__ == "__main__":
    main()
```

这里有三个必须保留的工程细节：

- **`if __name__ == "__main__":`**：V1 会用 multiprocessing spawn 启动子进程；没有 main guard 时，子进程重新 import 主模块会再次执行顶层代码，报 bootstrapping/spawn 错误（Ch 00 坑 3）。
- **`TRITON_DEFAULT_BACKEND=cpu`**：本机有 NVIDIA 驱动但 torch 是 CPU 版，Triton 会误选 NVIDIA driver，在 `gumbel_sample` 调用 `torch.cuda.current_device()` 时报 `AssertionError: Torch not compiled with CUDA enabled`（vLLM issue #62484）。`LD_PRELOAD` 则加载 CPU wheel 需要的 `libiomp5.so`。
- **`gpu_memory_utilization=0.4`**：CPU 后端上这个参数按 host RAM 比例预留 worker 内存，默认 0.92 会在可用内存不足时直接报 `Available memory ... less than requested memory for kv`。

脚本用同一个 `llm` 顺序跑四组：

| 组别 | 输入 | `SamplingParams` | 观察点 |
|---|---|---|---|
| 1 | `"Hello, my name is"` | `temperature=0.0, max_tokens=8` | 与 Ch 00 的确定性基线对拍；打印完整对象字段 |
| 2 | 同一 prompt | `temperature=0.0, max_tokens=4` | `finish_reason` 与截断长度 |
| 3 | 三条 prompt | `temperature=0.0, max_tokens=8` | 输入/输出顺序与批处理返回 |
| 4 | 同一 prompt 两次 | `temperature=0.8, top_p=0.9, seed=0/1` | 随机采样与 seed 的差异 |

## 启动日志逐段解读

下面是本章真实运行输出的节选（共享机器，仅作示例；省略了部分重复的加载与关闭日志）：

```text
(MainProcess pid=1052973) INFO 12-24 16:16:21 [startup.py:96] non-default args: {'max_model_len': 256, 'gpu_memory_utilization': 0.4, 'disable_log_stats': True, 'enforce_eager': True, 'renderer_num_workers': 1, 'model': 'facebook/opt-125m'}
(MainProcess pid=1052973) INFO 12-24 16:16:23 [model.py:788] Resolved architecture: OPTForCausalLM
(MainProcess pid=1052973) INFO 12-24 16:16:23 [model.py:2434] Using max model len 256
(MainProcess pid=1052973) INFO 12-24 16:16:24 [scheduler.py:394] Chunked prefill is enabled with max_num_batched_tokens=4096.
(MainProcess pid=1052973) WARNING 12-24 16:16:24 [vllm.py:1912] Enforce eager set, disabling torch.compile, CUDAGraphs, and JIT kernel warmup. This is equivalent to setting -cc.mode=none -cc.cudagraph_mode=none and --kernel_config.enable_jit_warmup=False
(EngineCore pid=1053187) INFO 12-24 16:16:30 [core.py:156] Initializing a V1 LLM engine (v0.35.0) with config: model='facebook/opt-125m', ..., dtype=torch.float16, max_seq_len=256, ..., device_config=cpu, ..., seed=0, ..., enable_prefix_caching=True, enable_chunked_prefill=True, ...
(Worker pid=1053279) WARNING 12-24 16:16:39 [utils.py:909] Failed to create oneDNN linear, fallback to torch linear. Exception: could not create a primitive descriptor for the matmul primitive. Run workload with environment variable ONEDNN_VERBOSE=all to get additional diagnostic information.
(Worker pid=1053279) INFO 12-24 16:16:39 [utils.py:415] Backends selected for OPTForCausalLM (facebook/opt-125m):
(Worker pid=1053279) INFO 12-24 16:16:39 [utils.py:415]   layer     | count | backend                 | modules
(Worker pid=1053279) INFO 12-24 16:16:39 [utils.py:415]   attention |    12 | CPU_ATTN                | model.decoder.layers.[0-11].self_attn.attn
(Worker pid=1053279) INFO 12-24 16:16:39 [utils.py:415]   linear    |    50 | unquantized [w=float16] | model.decoder.embed_tokens, model.decoder.layers.[0-11].self_attn.{qkv_proj,out_proj}, model.decoder.layers.[0-11].{fc1,fc2}, lm_head
(Worker pid=1053279) INFO 12-24 16:16:40 [model_runner.py:461] Model loading took 0.41 GiB memory and 4.490699 seconds
(EngineCore pid=1053187) INFO 12-24 16:16:40 [utils.py:428] Using LBHNC KV cache layout.
(Worker pid=1053279) INFO 12-24 16:16:40 [model_runner.py:13] Warming up model for the compilation...
(Worker pid=1053279) INFO 12-24 16:17:07 [model_runner.py:16] Warming up done.
(Worker pid=1053279) INFO 12-24 16:17:07 [cpu_worker.py:255] Auto set (4.66/15.02) GiB for KV cache on node 0, with 6.01 GiB requested memory for the worker. 1.35 GiB memory was consumed by non-kv usages.
(EngineCore pid=1053187) INFO 12-24 16:17:07 [kv_cache_utils.py:1218] CPU KV cache size: 135,552 tokens, Maximum concurrency for 256 tokens per request: 529.50x
(EngineCore pid=1053187) INFO 12-24 16:17:08 [core.py:452] init engine (profile, create kv cache, warmup model) took 28.51 s
```

> 节选说明：保留了原始日志前缀与时间戳；超长的 EngineCore 配置行只保留与本章相关的字段，已用 `...` 标出省略部分。

把日志分成七段，逐段回答“它在说什么”：

1. **入口参数**：`non-default args` 是用户覆盖项；`LLM` 在 `vllm/entrypoints/llm.py:236-237` 默认把 `disable_log_stats=True`，所以本章输出对象的 `metrics` 为 `None`。`max_model_len=256` 由 `ModelConfig` 解析并在 `vllm/config/model.py:2434` 打印。`dtype=torch.float16` 来自 opt-125m 的 HF config。
2. **调度默认**：`Chunked prefill is enabled with max_num_batched_tokens=4096.` 由 `vllm/config/scheduler.py:395` 打印。`4096` 不是 `SchedulerConfig.DEFAULT_MAX_NUM_BATCHED_TOKENS=2048` 的直接默认值，而是 CPU 上 `LLM` 上下文的默认覆盖（`vllm/engine/arg_utils.py:3094-3102`）；同处也把 CPU 的 `max_num_seqs` 默认设为 `256`，与脚本对象摘要里的值一致。
3. **eager 与进程**：`enforce_eager=True` 禁用 torch.compile、CUDAGraphs 与 JIT warmup（日志原文如此）；因此 `compilation_mode: 0 NONE`。随后日志前缀换成 `(EngineCore pid=...)` 与 `(Worker pid=...)`，说明 V1 的 EngineCore 和 Worker 已经在独立进程中；OpenMP、NUMA 与 rank 日志来自进程初始化。
4. **模型加载与算子选择**：`oneDNN linear` 创建失败后回退到 torch linear（本机为 AVX2、无 AVX512；异常是 `could not create a primitive descriptor for the matmul primitive`，可用 `ONEDNN_VERBOSE=all` 进一步诊断）；这是性能路径回退，**不影响模型权重与生成结果**。`Backends selected` 显示 12 层注意力全部选择 `CPU_ATTN`，50 个 linear 模块为 `unquantized [w=float16]`；选择逻辑在 `vllm/model_executor/model_loader/utils.py:416`，回退日志在 `vllm/model_executor/layers/utils.py:910`。
5. **加载耗时与 KV 布局**：`Model loading took 0.41 GiB memory and 4.490699 seconds` 是加载权重与初始化模型的耗时，不是总启动时间。`Using LBHNC KV cache layout.` 由 `vllm/v1/attention/backends/utils.py:428` 打印；布局决定 KV 张量的物理维序，Ch 09 会回到它。
6. **warmup 与内存预算**：`Warming up model for the compilation...` 在 CPU worker 里先跑一次 forward，使 RSS 接近稳态；随后 `CPUWorker.determine_available_memory()`（`vllm/v1/worker/cpu_worker.py:185-257`）读取节点内存、RSS 与预留比例。`Auto set (4.66/15.02) GiB ... 6.01 GiB requested ... 1.35 GiB consumed` 的含义是：`15.02 × 0.4 ≈ 6.01 GiB`，减去 worker 非 KV 的 `1.35 GiB`，余下约 `4.66 GiB` 给 KV cache。
7. **KV 容量与并发**：`CPU KV cache size: 135,552 tokens, Maximum concurrency for 256 tokens per request: 529.50x` 由 `vllm/v1/core/kv_cache_utils.py:1207-1225` 的 `update_kv_cache_capacity()` 打印，同时把结果写入 `cache_config.kv_cache_size_tokens` 与 `kv_cache_max_concurrency`。脚本打印的运行时字段证明了这一点：

```text
block_size: 128
kv_cache_size_tokens: 135552
kv_cache_max_concurrency: 529.5
enable_prefix_caching: True
enable_chunked_prefill: True
max_num_batched_tokens: 4096
max_num_seqs: 256
compilation_mode: 0 NONE
```

`block_size=128` 不是凭空来的：`CacheConfig.DEFAULT_BLOCK_SIZE=64`（`vllm/config/cache.py:185`），但 CPU 平台在用户未显式指定时把它改成 `128`（`vllm/platforms/cpu.py:586-589` 调用 `_preferred_block_size_for_backends`，`vllm/platforms/interface.py:722`），因为 `CPU_ATTN` 接受 32 的倍数。于是：

```text
每 token KV = 2 × 12 层 × 12 KV 头 × 64 维 × 2 字节 = 36,864 B
每 block     = 128 × 36,864 B = 4,718,592 B = 4.50 MiB
1,059 blocks = 1,059 × 4,718,592 B = 4,996,988,928 B ≈ 4.65 GiB
135,552 tokens = 1,059 × 128；529.50x = 1,059 / ceil(256 / 128)
```

> `4.66 GiB` 是日志对预算的四舍五入显示，不是精确到字节的块数乘数。实际可用预算略高于 1,059 个 block 的占用，但低于 1,060 个 block；练习 A 会专门对拍这个舍入边界。

## 离线 LLM.generate 的返回对象与字段

`llm.generate(...)` 的签名在 `vllm/entrypoints/llm.py:442`，返回 `list[RequestOutput]`；每个请求里有 `list[CompletionOutput]`。下面是本章 greedy 组的真实打印（`max_tokens=8, temperature=0.0`）：

```text
[greedy / max_tokens=8]
RequestOutput type: vllm.outputs.RequestOutput
  request_id: 0
  prompt: 'Hello, my name is'
  prompt_token_ids: [2, 31414, 6, 127, 766, 16]
  finished: True
  num_cached_tokens: 0
  metrics: None
CompletionOutput type: vllm.outputs.CompletionOutput
  index: 0
  token_ids: [344, 4, 347, 4, 8, 38, 524, 10]
  text: ' J.C. and I am a'
  finish_reason: length
  stop_reason: None
  cumulative_logprob: None
  logprobs: None
```

逐字段读：

- **`RequestOutput`**（`vllm/outputs.py:137`）：`request_id` 是引擎内请求标识；`prompt` 是原始文本；`prompt_token_ids` 是 tokenizer 加 BOS 后的输入 token 序列（`2` 是 OPT 的 BOS）；`outputs` 是一个列表，长度取决于 `SamplingParams.n`；`finished` 表示整个请求是否结束；`num_cached_tokens` 是本次请求命中前缀缓存的 token 数，首次请求为 0；`metrics` 因为 `LLM` 默认 `disable_log_stats=True` 而为 `None`。
- **`CompletionOutput`**（`vllm/outputs.py:59`）：`index` 对应第几个候选输出；`token_ids` 是本次返回的输出 token（不包含 prompt）；`text` 是 detokenize 后的文本；`finish_reason` 解释为什么停止，`length` 表示达到 `max_tokens`，`stop` 表示命中停止串或 EOS；`stop_reason` 是触发停止的具体字符串/token id，这里没有触发所以是 `None`；`cumulative_logprob` 与 `logprobs` 在未请求 `logprobs` 时为 `None`。

注意 `prompt_token_ids` 的长度是 6，而 `token_ids` 是 8：前者包含 BOS，后者只统计生成 token。`text` 保留了 OPT 常见的空格风格；不要用表面文本的长度推断 token 数，也不要用 `text` 比较确定性，直接比较 `token_ids` 更稳。

## SamplingParams 关键字段与边界实验

`SamplingParams` 定义在 `vllm/sampling_params.py:271`。下表列出本章会用到的字段及源码默认值：

| 字段 | 默认值 | 作用 | 本章观察 |
|---|---:|---|---|
| `max_tokens` | `16` | 最多生成多少个 token | 改成 4 后 `finish_reason` 仍是 `length` |
| `min_tokens` | `0` | 在允许 EOS/stop 之前至少生成多少 token | 本章不设置 |
| `temperature` | `1.0` | 采样温度；`0.0` 表示 greedy | 0.0 复现基线，0.8 产生不同样本 |
| `top_p` | `1.0` | nucleus sampling 的累计概率阈值 | 0.8 时配合 `0.9` |
| `top_k` | `0` | 只保留概率最高的 k 个 token；0 表示不限 | 本章不设置 |
| `min_p` | `0.0` | 相对最高概率的最小保留阈值 | 本章不设置 |
| `seed` | `None` | 随机采样种子 | seed=0/1 得到不同输出 |
| `stop` / `stop_token_ids` | `None` | 字符串或 token id 停止条件 | 本章不设置 |
| `ignore_eos` | `False` | 是否忽略 EOS 继续生成 | 本章不设置 |
| `n` | `1` | 每条 prompt 返回几个候选 | 本章不用 >1 |
| `logprobs` | `None` | 返回每步 top-k logprob | 本章不设置 |

### 边界实验 1：`max_tokens=4`

```text
=== max_tokens=4 ===
[greedy4] prompt_token_ids=[2, 31414, 6, 127, 766, 16]
  token_ids=[344, 4, 347, 4] finish_reason='length' text=' J.C.'
```

`max_tokens` 是硬上限；前 4 个 token 正好是 8-token 输出的前缀，说明 greedy 下生成过程是逐步确定的。`finish_reason='length'` 不是错误，只是告诉调用方“预算是被长度用完的”。只有当模型采样到 EOS 或命中 stop 条件时，`finish_reason` 才会变成 `stop`（或相应停止类型）。

### 边界实验 2：多 prompt 一次批处理

```text
=== 多 prompt / temperature=0.0 / max_tokens=8 ===
prompt='Hello, my name is'
  token_ids=[344, 4, 347, 4, 8, 38, 524, 10] finish_reason='length' text=' J.C. and I am a'
prompt='The capital of France is'
  token_ids=[5, 812, 9, 5, 1515, 3497, 4, 50118] finish_reason='length' text=' the capital of the French Republic.\n'
prompt='1 + 1 ='
  token_ids=[111, 176, 3226, 1178, 111, 132, 3226, 1178] finish_reason='length' text=' -2*x - 2*x'
```

返回列表与输入顺序一一对应。离线 `generate()` 接收的是 prompt 列表或单个 prompt，不会自动把三条 prompt 拼成一条；V1 调度器在内部按 token 预算组织批处理（Ch 12–15 展开）。同一个 `SamplingParams` 可以广播给所有 prompt，也可以传与 prompt 等长的 `SamplingParams` 列表。

### 边界实验 3：`temperature` 与 `seed`

```text
=== temperature=0.8 / top_p=0.9 / seed=0 与 seed=1 ===
[seed=0] prompt_token_ids=[2, 31414, 6, 127, 766, 16]
  token_ids=[234, 3644, 8, 38, 524, 546, 13, 10] finish_reason='length' text=' Nali and I am looking for a'
[seed=1] prompt_token_ids=[2, 31414, 6, 127, 766, 16]
  token_ids=[2060, 5605, 6, 8, 38, 437, 855, 447] finish_reason='length' text=" Abbi, and I'm currently working"
```

`temperature=0.8` 把 logits 除以温度后再采样，`top_p=0.9` 只在累计概率覆盖 90% 的候选集合中采样；`seed` 固定该请求的随机数流，所以可复现实验。不同 seed 得到不同 token 序列，说明这不是模型“记错了答案”，而是采样分布被改变了。`temperature=0.0` 走 greedy，与 seed 无关。

### 故意改错：把温度设成负数

对 `SamplingParams` 传入非法温度不需要启动引擎，校验会立即失败。真实运行：

```python
from vllm import SamplingParams

SamplingParams(temperature=-0.5, max_tokens=8)
```

实际输出：

```text
VLLMValidationError
temperature must be non-negative, got -0.5. (parameter=temperature, value=-0.5)
```

这类错误发生在构造 `SamplingParams` 时，不会进入 EngineCore；与其盲目加日志，不如先检查参数模型给出的 `parameter` 字段。

## 底层机制：从 LLM 到 EngineCore 的最小调用链

把本章的运行链路压缩成五步：

```text
LLM.__init__ (main)
  ├─ EngineArgs(...)                        把 Python 参数整理成配置
  ├─ configure_logging_if_needed / log_non_default_args
  └─ LLMEngine.from_engine_args(...)
       └─ LLMEngine.__init__
            ├─ VllmConfig / InputProcessor / OutputProcessor
            ├─ EngineCoreClient.make_client(multiprocess_mode=True)
            │    └─ EngineCore 子进程（进程前缀 EngineCore）
            │         ├─ Scheduler / KVCacheManager / Executor
            │         └─ Worker 子进程（进程前缀 Worker）
            │              ├─ ModelRunner: 加载模型、warmup、profile
            │              └─ Attention backends / sampler
            └─ 返回 LLMEngine 给 LLM
LLM.generate(...)
  ├─ tokenizer 编码 prompt
  ├─ 交给 EngineCore 调度与执行
  └─ OutputProcessor 组装成 RequestOutput / CompletionOutput
```

源码锚点与对应关系：

- `vllm/entrypoints/llm.py:236-237` 给 `LLM` 注入 `disable_log_stats=True`；`:362-365` 创建 `LLMEngine` 并保存 `model_config`；`:442` 是 `generate()` 的签名。
- `vllm/v1/engine/llm_engine.py:54` 定义 `LLMEngine`，`:120` 调用 `EngineCoreClient.make_client`；EngineCore 在 `vllm/v1/engine/core.py:154-160` 打印 V1 初始化配置。日志里的 `init engine (profile, create kv cache, warmup model) took 28.51 s` 对应 EngineCore 启动时的 profile、KV 分配与 warmup 阶段。
- `vllm/config/scheduler.py:395` 打印 `Chunked prefill ...`；`vllm/config/cache.py:185-186` 给出 `DEFAULT_BLOCK_SIZE=64` 与 `DEFAULT_GPU_MEMORY_UTILIZATION=0.92`；CPU 覆盖为 `128` 的逻辑在 `vllm/platforms/cpu.py:586-589`。
- KV 容量日志在 `vllm/v1/core/kv_cache_utils.py:1207-1225`：

```python
# vllm/v1/core/kv_cache_utils.py:1207-1225（节选）
def update_kv_cache_capacity(vllm_config, kv_cache_config) -> None:
    num_tokens, max_concurrency = get_kv_cache_capacity(vllm_config, kv_cache_config)
    vllm_config.cache_config.kv_cache_size_tokens = num_tokens
    vllm_config.cache_config.kv_cache_max_concurrency = max_concurrency
    max_model_len = vllm_config.model_config.max_model_len
    pools = _kv_cache_device_name(vllm_config)
    logger.info_once(
        "%s KV cache size: %s tokens, "
        "Maximum concurrency for %s tokens per request: %.2fx",
        pools, f"{num_tokens:,}", f"{max_model_len:,}", max_concurrency,
    )
```

- CPU 内存预算逻辑在 `vllm/v1/worker/cpu_worker.py:185-257`：`gpu_memory_utilization` 先乘以总内存得到 `requested_cpu_memory`，再用当前 worker 的 RSS 减去非 KV 占用，剩余部分才是 KV budget。`enforce_eager=True` 时 warmup 仍会运行，用来让 RSS 接近稳态；如果显式传了 `kv_cache_memory_bytes` / `VLLM_CPU_KVCACHE_SPACE`，会跳过 auto 计算路径。
- `CPUSampler` 和采样路径在 `vllm/v1/worker/cpu/` 下；本章只需知道 `temperature`/`seed`/`top_p` 最终作用在 logits 采样阶段，具体实现留给 Ch 21。

## 对比与取舍

| 选择 | 适合场景 | 代价 / 边界 |
|---|---|---|
| `LLM(...)` + `LLM.generate(...)` | 离线批处理、脚本实验、快速验证模型输出 | 启动一次 50 秒量级；不负责 HTTP 并发与流式协议 |
| `vllm serve` + OpenAI 兼容接口 | 线上一对多服务、流式返回、监控与取消 | 需要服务栈知识，见 Ch 25–30 |
| 复用同一个 `LLM` 跑多组参数 | 本章的参数对比实验 | 内存中保留一个引擎；参数要逐请求传，不能改模型结构 |
| 每次实验新建 `LLM` | 只适合验证“全新启动”行为 | 启动成本高，且共享机器上耗时噪声大 |
| `temperature=0.0` | 回归测试、token 级对拍 | 输出确定但不代表模型质量 |
| `temperature>0` + `seed` | 观察采样分布与复现实验 | seed 只固定随机源；更换版本/后端后仍应重新对拍 |
| `enforce_eager=True` | CPU 调试、避免编译路径干扰 | 放弃部分图优化；GPU 上通常不这样选 |
| `gpu_memory_utilization=0.4` | 共享 CPU 机器、给系统留内存 | 限制了 KV cache 容量；生产环境按主机内存与并发重新计算 |

本章的“性能数字”只作运行记录。`load_seconds=51.43`、`total_seconds=57.46`、`first_generate_seconds=0.29` 都属于**共享机器、单次采样**；要比较优化收益，应固定进程数、并发、输入长度和采样参数，并多次测量。`guided` 的 GPU 路径还需要 CUDA 版 torch 与 compute capability ≥ 7.5，本机 GTX 1050（CC 6.1）不满足条件。

## 踩雷集锦

1. **错误直觉：装好 `vllm` 包就能直接运行 CPU 脚本。** → **正确认识**：CPU wheel 还需要 `LD_PRELOAD=libiomp5.so`、`TRITON_DEFAULT_BACKEND=cpu`、合适的 `gpu_memory_utilization` 与 main guard；四个条件分别解决 OpenMP、Triton 驱动误选、host RAM 预算和 multiprocessing spawn。
2. **错误直觉：日志里出现 NVIDIA 驱动就说明能用 GPU。** → **正确认识**：本机 `torch.cuda.is_available()==False` 且 GTX 1050 只有 CC 6.1；vLLM 0.35.0 要求 CC ≥ 7.5。日志中的 `TRITON` 误选只是可见驱动导致的 bug，不是 GPU 可用证据。
3. **错误直觉：`load_seconds` 是模型加载耗时，能直接比较两个模型谁更轻。** → **正确认识**：本章 `Model loading took ... 4.49 s`，而 `load_seconds=51.43` 包含进程启动、初始化、warmup、profile 与 KV 分配；共享机器上还会受并发进程影响。比较模型应拆日志、固定条件并多次运行。
4. **错误直觉：`max_tokens=8` 时输出 8 个 token，`finish_reason` 一定是 `stop`。** → **正确认识**：达到 `max_tokens` 时 `finish_reason='length'`；`stop` 表示命中停止串/EOS。`stop_reason` 在 length 停止时为 `None`。
5. **错误直觉：`temperature` 控制输出长度，`max_tokens` 控制随机性。** → **正确认识**：`max_tokens` 是长度上限；`temperature`（配合 `top_p`/`top_k`/`seed`）控制下一个 token 的分布与采样随机性。`temperature=0.0` 是 greedy，`seed` 不改变 greedy 的结果。
6. **错误直觉：日志中的 `4.66 GiB` 可以直接除以 `4.5 MiB/block` 得精确块数。** → **正确认识**：日志显示值经过四舍五入；`4.66 GiB` 直接换算会高估到 1,060 blocks，而真实日志是 1,059 blocks（`135,552 tokens`）。要精确对拍请用 `15.02 × 0.4`、`1.35 GiB` 或 `memory_bytes` 级别的字节数。

## 进阶：再往深一层

- **跟着日志看进程树**：运行时另开终端执行 `ps -ef --forest | grep -E 'vllm|EngineCore'`，对应日志前缀 `(MainProcess/EngineCore/Worker)`，再回看 [Ch 04 — vLLM V1 全景架构](./04-v1-architecture-map.md) 的 EngineCore/Worker 图。注意共享机器一次只跑一个引擎实例，查看完正常退出。
- **把 `metrics` 打开**：本章 `LLM` 默认 `disable_log_stats=True`，所以 `RequestOutput.metrics` 是 `None`。如果想观察请求耗时，可显式传 `disable_log_stats=False`（或改用 `LLMEngine`/指标接口），再对照 Ch 27；不要拿 `None` 当“没有采集能力”。
- **观察 `n` 与 `logprobs`**：用 `SamplingParams(n=2, temperature=0.8, seed=0, logprobs=2)`，观察 `RequestOutput.outputs` 的两个候选如何共享 prompt token、`CompletionOutput.logprobs` 的结构，以及 `RequestOutput` 在 `output_kind=RequestOutputKind.FINAL_ONLY` 下的行为（Ch 21 会展开）。
- **换 `max_model_len` 做对照（需确认内存）**：把 `max_model_len` 从 256 调到 512，观察 `CPU KV cache size` 与 `blocks_per_request` 如何变化；TVM 公式不变，变的是 `ceil(max_model_len / block_size)`。共享机器上先检查可用内存，避免再次触发 `Available memory ... less than requested`。
- **GPU 路径（guided）**：在满足 CC ≥ 7.5 的机器上使用 CUDA 版 torch 与 vLLM wheel，去掉 CPU 专用环境变量，比较 `enforce_eager=True/False`、启动时间、编译缓存与 `gpu_memory_utilization`。本机没有执行；不要把 CPU 的运行日志当成 GPU 日志。

## 动手练习

1. **读日志填表**：运行 `ml/vllm/code/05_first_generation.py`，把你本次的 `load_seconds`、`Model loading took`、`Auto set`、`CPU KV cache size`、`Maximum concurrency`、`block_size` 填入一张表，并与 Ch 00 的旧值比较；至少解释两处波动来源。
2. **验证 `max_tokens` 与 `finish_reason`**：把第 1 组改成 `max_tokens=16`，确认输出是否恰好等于两条 8-token 结果拼接；再把 prompt 换成会导致 EOS 的短句（或设置 `ignore_eos=True`），记录 `finish_reason`/`stop_reason` 的差异。
3. **复现非法参数**：运行 `SamplingParams(temperature=-0.5, max_tokens=8)`，记录异常类型、`parameter` 字段，并把它改成合法值后重新构造；说明错误发生在哪一层。
4. **两 seed 对比**：对同一 prompt 用 `temperature=0.8, top_p=0.9, seed=0/1` 各生成 8 个 token，记录 `token_ids` 与 `text`，再改成 `temperature=0.0` 验证 seed 不再影响结果。
5. **对象字段追踪**：在 `main()` 中打印 `type(llm.llm_engine)`、`llm.llm_engine.vllm_config.cache_config.block_size`、`out.outputs[0].finish_reason`，并把结果和 `vllm/entrypoints/llm.py`、`vllm/outputs.py` 的类定义对上。

## 本章重点整理

- 本章在本机 CPU 上实测了 `facebook/opt-125m`：一次 `LLM` 加载后完成 greedy、`max_tokens=4`、三 prompt 批处理与两个 seed 的 temperature 采样；基线 token id 与文本与 Ch 00 一致。
- 启动链路是 `LLM → LLMEngine → EngineCoreClient → EngineCore + Worker`；日志中的进程前缀和 `init engine ...` 时间能帮助区分各阶段。
- `CPU KV cache size: 135,552 tokens / 529.50x` 来自 `block_size=128`（CPU 覆盖值）、36,864 B/token、1,059 blocks；`Auto set` 的 4.66 GiB 是预算显示值。
- `LLM.generate` 返回 `list[RequestOutput]`，每个 `RequestOutput` 含 `outputs: list[CompletionOutput]`；比较结果优先看 `token_ids`，不要只看 `text`。
- `SamplingParams` 的 `max_tokens` 管长度，`temperature`/`top_p`/`top_k`/`seed` 管采样；`finish_reason='length'` 是达到预算，`stop` 才是停止条件触发。
- 三个本机坑是 `LD_PRELOAD`、`TRITON_DEFAULT_BACKEND=cpu` 与 `if __name__ == "__main__"`；共享机器上时间数字必须带条件和波动说明。

## 自我检核

- [ ] 能不看笔记画出 `LLM → LLMEngine → EngineCoreClient → EngineCore/Worker` 的调用链，并说出每个进程在日志中的前缀。
- [ ] 能解释为什么 `Model loading took 4.49 s` 与 `load_seconds=51.43` 不矛盾。
- [ ] 能说出 `Chunked prefill is enabled`、`CPU_ATTN`、`LBHNC`、`Auto set`、`CPU KV cache size` 分别对应哪一层或哪个配置。
- [ ] 给定 `block_size=128` 与 opt-125m 的几何，能复算 36,864 B/token、4.50 MiB/block、135,552 tokens 与 529.50x。
- [ ] 能区分 `RequestOutput` 与 `CompletionOutput` 的字段，并解释 `metrics=None`、`cumulative_logprob=None` 的原因。
- [ ] 能预测 `max_tokens=4` 与 `temperature=0.0` 的输出前缀关系，并区分 `finish_reason='length'` 和 `'stop'`。
- [ ] 能复现并解释 `SamplingParams(temperature=-0.5)` 的报错路径。
- [ ] 如果面试官问“启动日志里 4.66 GiB 为什么不能直接除以 4.5 MiB 得到 1,059 blocks”，你能说出舍入边界与精确对拍方式。

## 延伸阅读

- **[vLLM v0.35.0 — Offline Inference](https://docs.vllm.ai/en/v0.35.0/serving/offline_inference.html)**
  - **读哪里**：`LLM` 类的构造示例、`generate()` 批量输入、`SamplingParams` 基本用法，以及官方对离线推理的说明。
  - **能学到什么 / 关联**：把本章的最小脚本放回官方 API 上下文，确认 `LLM.generate(prompts, sampling_params)` 的返回形态与多 prompt 用法。
  - **前提**：读完 Ch 04，知道 `LLM` 只是 V1 引擎的同步门面。
- **[vLLM v0.35.0 — V1 User Guide](https://docs.vllm.ai/en/v0.35.0/usage/v1_guide.html)**
  - **读哪里**：开头的 V0 弃用公告与 “Differences from V0” 小节，重点看 Chunked Prefill 默认值、状态与 API 差异。
  - **能学到什么 / 关联**：解释日志里 `enable_chunked_prefill=True` 与 `enable_prefix_caching=True` 的来历，也为 Ch 03/12 的历史背景提供出处。
  - **前提**：知道 V0/V1 的名称，或直接接受“当前只学 V1”。
- **[vLLM v0.35.0 — Conserving Memory](https://docs.vllm.ai/en/v0.35.0/configuration/conserving_memory.html)**
  - **读哪里**：`gpu_memory_utilization`、KV cache 大小相关选项与 CPU/非 GPU 环境的说明，以及为何要留内存给权重与运行时。
  - **能学到什么 / 关联**：理解本章 `gpu_memory_utilization=0.4` 的必要性；面试时能区分“模型不够小”和“KV cache 预算不够”。
  - **前提**：读完 [Ch 02 — KV cache 显存账本与推理指标](./02-kv-cache-and-metrics.md) 的公式。
- **[vLLM v0.35.0 — CPU x86 installation notes](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/getting_started/installation/cpu.x86.inc.md)**
  - **读哪里**：CPU wheel 的 `LD_PRELOAD`、AVX2/AVX512 要求与安装命令；同时对照 issue #62484 的 `TRITON_DEFAULT_BACKEND=cpu` workaround。
  - **能学到什么 / 关联**：把本章三个本机坑与官方安装约束对上，知道为什么 CPU wheel 与 CUDA wheel 的启动环境不同。
  - **前提**：已经在本机 venv 跑过一次本章脚本；否则先看 Ch 00 的环境步骤。
- **[vLLM v0.35.0 — Environment Variables](https://docs.vllm.ai/en/v0.35.0/configuration/env_vars.html)**
  - **读哪里**：`VLLM_CPU_KVCACHE_SPACE`、`VLLM_CPU_OMP_THREADS_BIND`、`VLLM_ATTENTION_BACKEND`、日志级别等条目，以及它们与命令行参数的优先级说明。
  - **能学到什么 / 关联**：把本章的 `gpu_memory_utilization` 与 CPU 专用 KV 预算变量对上；也能解释为什么共享机器上调线程绑定和日志级别会改变启动行为。
  - **前提**：已经读完本章的日志七段拆解，知道每个变量作用于哪一层。

→ [练习 A — CPU 基线、KV cache 账本计算器与 padding 浪费](./practice-a-cpu-baseline-and-kv-calculator.md)
