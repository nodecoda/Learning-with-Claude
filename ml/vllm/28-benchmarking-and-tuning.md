# Ch 28 — 基准与调优旋钮

> **目标**：分清 `vllm bench latency`、`vllm bench throughput` 与 `vllm bench serve` 各测什么；能在共享 CPU 机器上跑一次可复现的小基准并正确解读结果；把 `max_num_batched_tokens`、`max_num_seqs`、`gpu_memory_utilization`、KV cache dtype、chunked prefill、前缀缓存与 `enforce_eager` 对应到容量、延迟和吞吐三本账；最终能用一张决策表定位调优方向，而不是盲调参数。

> **环境**：vLLM `0.35.0+cpu`，Python `3.14.4`，`torch 2.14.0+cpu`，CPU 后端；模型 `facebook/opt-125m`，`max_model_len=256`、`enforce_eager=True`、`gpu_memory_utilization=0.4`。本机为 i7-7700（AVX2，无 AVX512）、15.02 GiB RAM，且是共享机器；GPU 与多卡调优段落均标 `guided`，没有伪造 GPU 输出。

## 为什么需要这个？

调优最常见的失败不是「参数没调」，而是**测错了对象**：

- 用离线 `LLM.generate()` 的单批延迟，推断在线服务的首 token 延迟（TTFT，Time to First Token）。
- 看到平均延迟下降，就宣布吞吐提高，却没检查并发数和请求是否被排队。
- 把日志里的 KV cache token 容量当成请求并发数。
- 在一台共享 CPU 机器上测到 0.22 秒，就把它写成「OPT-125M 的固定延迟」。

基准（benchmark）是一组受控实验：先声明对象、负载、硬件和测量点，再读数字。调优（tuning）则是在约束下改变旋钮：显存/内存预算、并发上限、每步 token 预算、KV 精度、编译方式与调度策略。没有基准，调优只能靠感觉；没有容量账本，基准结果换了模型或长度就会失效。

本章把两件事拆开：

1. **读数**：vLLM 0.35.0 自带哪些基准工具；它们的输入、测量点与输出分别是什么。
2. **改数**：哪些参数影响 KV cache 容量、TTFT、ITL、吞吐与启动时间；它们之间如何互相制约。

## 先建立直觉

把推理系统想成一家有固定桌位的餐厅：

```text
KV cache 容量 = 餐厅座位数（能同时容纳多少 token）
max_num_seqs = 同时入座的客人上限
max_num_batched_tokens = 每轮厨房最多处理多少口菜
并发请求数 = 已经在吃和排队的客人
TTFT = 从点单到第一口菜上桌
ITL / TPOT = 两道菜之间的间隔 / 每道菜摊到的平均间隔
吞吐 = 每小时端出多少道菜
```

几个结论从这个类比直接出来：

- **座位多不等于上菜快**：KV 容量只决定「能放多少」，不决定每步计算多快。
- **厨房每轮处理量有限**：`max_num_batched_tokens` 是每步的 token 预算，预算越大，单步 prefill 越多，但同一批里的 decode 请求也要等待更久。
- **客人上限与预算互相约束**：`max_num_batched_tokens` 不能小于 `max_num_seqs`（`vllm/config/scheduler.py:415-420`），否则每个序列连一个 token 都分不到。
- **排队与抢占是容量告急的信号**：座位不够时，V1 会优先抢占低优先级或最新进入的 running 请求并重算（`docs/configuration/optimization.md:65-85`），表现为延迟上升与 preemption 计数增加，而不是单纯的「算得慢」。

在线基准的指标需要先统一口径。`docs/benchmarking/cli.md:200-237` 明确说明了 vLLM 的术语：

- **TTFT**：从发出请求到收到第一个流式输出。
- **ITL**（Inter-Token Latency）：相邻两次流式输出之间的间隔；投机解码（speculative decoding）一次输出多个 token 时，ITL 只记录块与块之间的间隔。
- **TPOT**（Time Per Output Token）：按请求计算 `TPOT = (端到端延迟 - TTFT) / (输出 token 数 - 1)`，再在请求间聚合。
- **请求吞吐**（req/s）与 **输出/总 token 吞吐**（tok/s）是两种不同分母，不能混写。

## 基准工具地图：先分清测什么

先看本机 `vllm bench` 暴露的子命令（真实运行输出）：

```text
vllm bench --help
usage: vllm bench <bench_type> [options]

positional arguments:
  {forward,latency,mm-processor,serve,startup,sweep,throughput}
    forward             Benchmark the model forward of exact batches as CUDA
                        graphs.
    latency             Benchmark the latency of a single batch of requests.
    mm-processor        Benchmark multimodal processor latency across
                        different configurations.
    serve               Benchmark the online serving throughput.
    startup             Benchmark the startup time of vLLM models.
    sweep               Benchmark for a parameter sweep.
    throughput          Benchmark offline inference throughput.
```

按测量对象可以分成四组：

| 工具 | 测量点 | 输入形状 | 适合回答的问题 |
| --- | --- | --- | --- |
| `vllm bench latency` | 单批离线生成 | `input_len`、`output_len`、`batch_size` | 这批请求从进入 `generate()` 到返回的延迟分布 |
| `vllm bench throughput` | 离线多请求生成 | 数据集或合成 prompt，`num_prompts` | 离线批处理的 token/s 与请求/s |
| `vllm bench serve` | 在线 HTTP 客户端 | 数据集、请求速率、endpoint | 服务端的 TTFT、ITL、TPOT、P99 与请求吞吐 |
| `vllm bench forward` / `startup` / `sweep` | 单次前向 / 启动 / 参数扫描 | 受控形状或配置网格 | 内核/图捕获开销、启动耗时、参数敏感性 |

作为课程基线，先固定 `latency`：它最简单、可重复，而且能把「配置与 KV 容量」与「单批延迟」分开观察。生产容量评估应使用 `vllm bench serve` 或文档推荐的 [GuideLLM](https://github.com/vllm-project/guidellm)，因为 `latency` 不模拟真实到达率、排队和流式输出。

`docs/benchmarking/cli.md:896-916` 给出 `vllm bench throughput` 的示例输出结构：

```text
Throughput: 7.15 requests/s, 4647.50 total tokens/s, 1072.50 output tokens/s
Total num prompt tokens:  5000
Total num output tokens:  1500
```

注意三列分母不同：`requests/s` 按请求数、`total tokens/s` 包含输入与输出、`output tokens/s` 只算生成 token。比较报告时必须写清采用哪一列。

## 跑一次最小的 CPU latency 基准

`ml/vllm/code/28_benchmark_cpu.py` 默认执行一次很小的 `vllm bench latency`。先确认命令与参数（`--mode dry-run`，无需加载模型）：

```bash
cd /data/Learning-with-Claude
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/28_benchmark_cpu.py --mode dry-run
```

本机真实输出：

```text
/data/Learning-with-Claude/.scratch/vllm-env/bin/vllm bench latency --model facebook/opt-125m --max-model-len 256 --enforce-eager --gpu-memory-utilization 0.4 --input-len 8 --output-len 4 --batch-size 1 --num-iters-warmup 1 --num-iters 3 --disable-detokenize
```

这些参数不是随意凑的：

- `facebook/opt-125m` 已在本机缓存，大小和层数适合 CPU 探索，避免把下载时间混进结论。
- `max_model_len=256` 与课程其他章节一致，保证 `input_len + output_len = 12 <= 256`，满足 `vllm/benchmarks/latency.py:89-94` 的断言。
- `enforce_eager=True` 关闭 `torch.compile` 与 CUDA graph 路径（`vllm/config/model.py:298-305`），CPU 上用来减少启动变数；代价是失去编译优化。
- `gpu_memory_utilization=0.4` 在 CPU 后端控制的是 **host RAM 预留比例**，不是显存。本机 15.02 GiB × 0.4 ≈ 6.01 GiB 留给 worker（权重、运行时与 KV cache）。
- `--num-iters-warmup 1 --num-iters 3` 把启动后的正式测量压到很小，用来演示流程，不足以做统计结论。官方默认值是 warmup 10 次、正式 30 次（`vllm/benchmarks/latency.py:46-53`）。
- `--disable-detokenize` 让采样器不把 token 转回字符串，避免把 detokenization 时间算进延迟（`vllm/benchmarks/latency.py:66-72`、`:102`）。

再运行正式基准（需加载模型，一次一个实例）：

```bash
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/28_benchmark_cpu.py --mode bench
```

本机一次真实运行的关键输出（节选；完整日志在当时的 `/tmp/ch28_bench.log`，省略启动日志、进度条和 25%/75% 分位）：

```text
Auto set (4.69/15.02) GiB for KV cache on node 0, with 6.01 GiB requested memory for the worker. 1.32 GiB memory was consumed by non-kv usages.
CPU KV cache size: 136,576 tokens, Maximum concurrency for 256 tokens per request: 533.50x
init engine (profile, create kv cache, warmup model) took 31.15 s
Avg latency: 0.22445500032335985 seconds
10% percentile latency: 0.1694011225888971 seconds
50% percentile latency: 0.19234257299103774 seconds
90% percentile latency: 0.29235384899075145 seconds
99% percentile latency: 0.314856386090687 seconds
```

如何读这组数字：

1. **`136,576 tokens / 533.50x` 与 Ch 00 的 `135,552 / 529.50x` 不同，是共享机器的内存波动。** `Auto set (4.69/15.02)` 里的 `4.69 GiB` 取决于运行瞬间的 available memory 与 worker RSS；Ch 25 在线服务实测为 `137,344 / 536.50x`，Ch 00 为 `135,552 / 529.50x`。同一模型、同一参数在不同时刻可以有三个数字，说明 KV 容量不是模型常量，而是「节点状态 + 配置」的函数。报告中必须记录运行条件，不能把某个数字当恒定基线。
2. **`init engine ... 31.15 s` 是本机 CPU 启动成本**，包括 profile、KV 分配与 warmup；它不是单请求延迟。启动时间和正式测量是两本账。
3. **`Avg latency` 与分位数**：本次 3 次测量得到平均 0.224455 s，中位数 0.192343 s，P99 0.314856 s。样本只有 3 个，分位数非常不稳定；这里只用于演示字段含义。正式测量应增大 `num-iters`，并避免把共享机器抖动解释为版本回归。
4. **输出 token 吞吐的换算**：当前 `batch_size=1`、`output_len=4`，平均每批生成 4 个输出 token，因此可粗算 `4 / 0.224455 ≈ 17.8 output tokens/s`。这是由真实延迟推算的派生值，不是 vLLM 日志直接打印的字段；它也不包含并发排队，不能代表在线吞吐。
5. **本机同时出现 oneDNN 回退**：日志中有 `Failed to create oneDNN linear, fallback to torch linear. Exception: could not create a primitive descriptor for the matmul primitive.` 这是 AVX2 机器上的 CPU 线性层回退（见 Ch 29 与 Ch 00），模型仍能跑，但延迟不能当成 AVX512 或 GPU 的性能。

`vllm bench latency` 内部并没有做任何特殊预处理来「专门测模型前向」：它构造 `batch_size × input_len` 的随机 token id，生成 `output_len` 个 token，并给整个 `llm.generate()` 计时。源码摘录（`vllm/benchmarks/latency.py:96-107`）：

```python
    sampling_params = SamplingParams(
        n=args.n,
        temperature=1.0,
        top_p=1.0,
        ignore_eos=True,
        max_tokens=args.output_len,
        detokenize=not args.disable_detokenize,
    )
    dummy_prompt_token_ids = np.random.randint(
        10000, size=(args.batch_size, args.input_len)
    )
```

几个后果：

- **固定输出长度**：`ignore_eos=True` 强制生成到 `max_tokens`，避免短输出污染延迟比较。
- **随机 prompt**：没有跨迭代的固定前缀可复用，但工具仍在 `:74-77` 把 `enable_prefix_caching` 默认设为 `False`，注释说明 V1 默认开启前缀缓存会扭曲延迟数字。这是「测基准时隔离缓存效应」的刻意选择，不代表生产建议关闭前缀缓存。
- **包含输入处理与调度开销**：计时包住一次完整 `llm.generate()`，不只是 attention kernel；`--disable-detokenize` 只去掉 detokenization 这一段。
- **单批 vs 连续批处理**：`latency.py` 的 `batch_size` 是一次放入的请求数；代码注释提示，若请求不能在一个批里处理完，引擎会自动分多个批。因此大批量时，所谓的「latency」包含引擎内部多步调度与 prefill chunking，不只是单个 kernel 时间。

## 确定性审计：容量、分块与非法配置

在讨论调优之前，先跑一个不加载模型的确定性审计：

```bash
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/28_benchmark_cpu.py --mode audit
```

真实输出：

```text
kv_bytes_per_token=36864
capacity_tokens=135552 block_size=128 total_blocks=1059
request_len=256 blocks_per_request=2 whole_requests=529
prompt=640 max_num_batched_tokens=128 chunked_prefill_steps=5
prompt=640 max_num_batched_tokens=256 chunked_prefill_steps=3
prompt=640 max_num_batched_tokens=512 chunked_prefill_steps=2
deliberate_invalid_config: gpu_memory_utilization=1.2
exception_type=ValidationError
1 validation error for CacheConfig
gpu_memory_utilization
  Input should be less than or equal to 1 [type=less_than_equal, input_value=1.2, input_type=float]
    For further information visit https://errors.pydantic.dev/2.14/v/less_than_equal
```

逐项拆解：

- **每 token KV 字节数**：OPT-125M 为 12 层、12 个 KV head、head_dim 64、FP16（2 字节），K 和 V 各一份，所以
  `2 × 12 × 12 × 64 × 2 = 36,864 B/token`。推导见 Ch 02 与 Ch 11。
- **block 大小**：`CacheConfig.DEFAULT_BLOCK_SIZE` 是 64（`vllm/config/cache.py:185`），但 CPU 平台在用户未显式指定时把默认改成 128（`vllm/platforms/cpu.py:575-589`）。所以审计用 `block_size=128`。
- **block 数与取整**：135,552 tokens × 36,864 B/token ≈ 4.996 GB，按 128 token/block 切分得到 `1059` 个完整 block（余数不足以再切一块）。
- **请求数与余数**：每条 256-token 请求需要 `ceil(256/128)=2` 个 block，`1059 // 2 = 529` 条完整请求；日志中的并发 `529.50x` 是把剩余 1 个 block 也算成 0.5 条满请求后的抽象容量，不是 529.5 条真实请求。
- **chunked prefill 步数**：prompt=640 时，预算 128 需要 `ceil(640/128)=5` 步；预算 256 需要 3 步；预算 512 需要 2 步。预算是「每步 token 上限」，步数由 `ceil(prompt_tokens / budget)` 决定。
- **故意越界的配置**：`CacheConfig(gpu_memory_utilization=1.2)` 被 Pydantic 校验直接拒绝；字段定义是 `gt=0, le=1`（`vllm/config/cache.py:220`）。这比等到分配 KV cache 时再失败更早，也更容易定位。

## 调优旋钮总账：每个参数改哪本账

先把旋钮分成四类：**容量账**（KV 能放多少 token）、**调度账**（每步处理多少 token、多少序列）、**精度/复用账**（KV 存多小、能否复用前缀）、**执行账**（编译、图捕获、启动与通信）。

| 旋钮 | v0.35.0 默认 / 本机值 | 主要影响 | 调大/开启的方向 | 代价与约束 |
| --- | --- | --- | --- | --- |
| `max_num_batched_tokens` | 配置默认 2048；CPU offline `4096 × world_size`，server `2048 × world_size`（`arg_utils.py:3095-3103`） | 每步 token 预算、prefill 分块、TTFT/ITL | 更大：prefill 更完整、TTFT 更低、吞吐更高 | 单步更重，ITL 可能变差；不能小于 `max_num_seqs`；关闭 chunked prefill 时必须 `>= max_model_len` |
| `max_num_seqs` | 默认 128；CPU offline `256 × world_size`，server `128 × world_size`（`arg_utils.py:3100-3103`） | 同批最大序列数、并发、KV 压力 | 更大：并发与吞吐潜力更高 | 每序列要占 KV 与调度槽；超过 KV 容量会触发抢占或拒绝；DP 下按 rank 计 |
| `gpu_memory_utilization` | 非 GPU 默认 0.92（`cache.py:186`）；CPU 本机 0.4 | 设备/宿主内存预留比例 → KV 预算 | CPU 上调：KV 更大；GPU 上调：需谨慎 | CPU 过大直接启动失败；GPU 上 extensible KV cache 默认 1.0，留 headroom 才下调 |
| `enforce_eager` | 默认 `False`；本机 `True` | 关闭 `torch.compile` 与 CUDA graph | CPU/调试可开 | 稳态吞吐下降、失去图/编译优化；启动更快、内存占用可能更低 |
| `enable_chunked_prefill` | 默认 `True`（`scheduler.py:165-170`） | 把长 prefill 切成块，优先 decode | 保持开启通常更利于 ITL | 关闭后 `max_num_batched_tokens` 必须大于 `max_model_len`（`scheduler.py:403-413`） |
| `enable_prefix_caching` | 默认 `True`（`cache.py:271-272`）；`bench latency` 强制 `False` | 重复前缀跳过 prefill | 重复前缀多时开启 | 缓存哈希/元数据开销；容量需要容纳可复用块；基准中会扭曲结果 |
| `cache_dtype`（KV dtype） | 默认 `auto`；文档支持 CPU/GPU 特定 dtype | KV 每 token 字节数、带宽与容量 | 量化 dtype 省空间 | 需要正确 scaling；可能掉精度；非法名字直接校验失败（`cache.py:501-524`）；GPU FP8 等为 `guided` |
| `kv_cache_memory_bytes` / `VLLM_CPU_KVCACHE_SPACE` | 默认 `None` / 0 | 显式指定 KV 字节数，绕过比例估算 | 明确预算时使用 | 显式值会忽略 `gpu_memory_utilization`（`cache.py:382-389`）；CPU 环境变量单位为 GiB（`platforms/cpu.py:358-361`） |
| `long_prefill_token_threshold` | 默认 0（关闭） | 限制单个长 prefill 每步可占 token | 长 prompt 控制 ITL 时设置 | 不能大于 `max_model_len`（`scheduler.py:439-444`） |
| 投机解码（speculative decoding） | 默认关闭 | 用草稿 token 减少 decode 延迟 | 低/中 QPS、内存受限且接受率高的场景 | 需要草稿模型/额外验证；高 QPS 时收益下降；本机未测量，`guided` |

### `max_num_batched_tokens` 与 `max_num_seqs` 的联动

源码在 `vllm/config/scheduler.py:401-445` 给出几条不能越过的边界：

- `max_num_batched_tokens < max_model_len` 且关闭 chunked prefill：启动时报错；因为一个完整长序列都无法放进单步预算。
- `max_num_batched_tokens < max_num_seqs`：启动时报错；每个序列至少需要一个 token。
- `max_num_batched_tokens > max_num_seqs * max_model_len`：记 warning；预算超过所有序列理论上能消耗的最大 token 数，可能意味着配置不匹配。
- `long_prefill_token_threshold > max_model_len`：启动时报错。

一个实用估算：若平均每条活跃请求占 `L` 个 token，`max_num_seqs` 约等于 `S`，则 KV 池至少需要接近 `S × L` 个 token 的容量；如果 `S × L` 超过日志中的 `CPU/GPU KV cache size`，调度器迟早会在 running 循环里触发抢占（`scheduler.py:918-1001`）。这也是为什么「只调大并发」经常把延迟变差：请求并没有消失，而是从 running 被挤到 waiting，再从零重算。

### 预算怎么映射到 TTFT 与 ITL

`docs/configuration/optimization.md:87-116` 给出的经验方向：

- **较小的 `max_num_batched_tokens`**（例如 2048）：单步 prefill 更小，decode 请求更容易插入，ITL 更好，但长 prompt 需要更多步，TTFT 更高。
- **较大的 `max_num_batched_tokens`**（例如 8192 以上）：长 prompt 的 prefill 更快完成，TTFT 更好，吞吐潜力更高；但一个请求的长 prefill 可能拖慢同批 decode，ITL 变差。
- 若把 `max_num_batched_tokens` 设成接近 `max_model_len`，接近旧版「不切块」的调度行为，但 chunked prefill 仍会优先 decode。

这就是调优的核心取舍：**TTFT 与 ITL 常常朝相反方向移动**。没有「所有指标一起变好」的万能预算值；应先用 `vllm bench serve` 明确 SLO（例如 P95 TTFT、P95 ITL），再选预算。

### `gpu_memory_utilization` 的 CPU/GPU 同名不同义

`CacheConfig.gpu_memory_utilization` 的文档写明：在非 GPU 安装上，它控制对应的「device memory」利用率（`vllm/config/cache.py:227-228`）。到了 CPU worker，它被乘上节点总内存得到 `requested_cpu_memory`（`vllm/v1/worker/cpu_worker.py:72-78`），然后在 `determine_available_memory()` 里减去 worker RSS，剩余部分才分给 KV cache（`cpu_worker.py:185-255`）。

本机 0.4 的结果是：`6.01 GiB` 预算 − 约 `1.32~1.35 GiB` 非 KV 占用 ≈ `4.66~4.69 GiB` KV。若调高到 0.92，预算变成 13.82 GiB；在共享 15 GiB 机器上，available memory 往往低于 `requested_memory_for_kv`，启动直接抛 `ValueError`（Ch 29 案例 5）。因此：

- CPU 上调 `gpu_memory_utilization` 之前，先看 `free -h` 和其他进程占用；共享机器要留余量。
- 想固定 KV 大小而不是按比例猜，可用 `VLLM_CPU_KVCACHE_SPACE=<GiB>`（`platforms/cpu.py:358-361`）或 `--kv-cache-memory-bytes`。
- 在 GPU 上，v0.35.0 的 extensible KV cache（CUDA/ROCm 默认）按实测空闲内存定尺寸，`gpu_memory_utilization` 默认解析为 1.0；只有需要给未测量内存留头寸时才下调（`vllm/config/cache.py:493-499`、`docs/configuration/optimization.md:27-63`）。这部分本机无法实测，`guided`。

## 旋钮之间的制约关系

四个预算互相拉扯：`gpu_memory_utilization` 决定设备/宿主内存预算，减掉权重与运行时后得到 KV token 容量；`max_num_seqs` 与平均请求长度决定需要多少 KV；容量不够时会抢占或排队；`max_num_batched_tokens` 决定每步 prefill/decode 的 token 分配；前缀缓存与投机解码则分别改变 prefill 复用与 decode 步数。几条硬约束与软取舍：

1. **容量约束**：`KV token 容量 ≈ KV 预算 / bytes_per_token`。`cache_dtype` 变窄会直接减少 `bytes_per_token`，但可能影响数值精度与缩放。
2. **调度约束**：`max_num_seqs <= max_num_batched_tokens`；关闭 chunked prefill 时还要求 `max_num_batched_tokens >= max_model_len`。
3. **延迟权衡**：预算变大 → 单步更长 → TTFT 可能下降、ITL 可能上升；预算变小 → 相反。
4. **并发权衡**：`max_num_seqs` 变大 → 更多请求共享同一模型权重前向 → 吞吐上升；但 KV 与排队压力上升，可能触发抢占。
5. **缓存权衡**：前缀缓存能减少重复 prefill 的 token 消耗，但缓存元数据与 block 命中粒度会影响内存和结果；在基准测试里要明确是否启用。
6. **执行权衡**：`enforce_eager=True` 降低启动与调试复杂度、可能降低内存峰值，但关闭 `torch.compile`/CUDA graph 会损失稳态性能（`vllm/config/model.py:298-305`）。不要把调试配置当成生产调优终点。

## 一张调优决策表

| 观察到的症状 | 先看什么 | 优先尝试 | 风险 / 反向效应 |
| --- | --- | --- | --- |
| 吞吐低、GPU/CPU 利用率不高 | `num_requests_running`、`max_num_seqs`、batch 形状 | 提高 `max_num_seqs` 或并发客户端数；检查 CPU 核数是否够进程使用 | KV/内存压力增大，抢占与 P99 上升 |
| TTFT 高，但 decode 正常 | 排队长度、prompt 长度、`max_num_batched_tokens` | 提高 `max_num_batched_tokens`；启用/调整 chunked prefill；检查前缀缓存命中 | ITL 变差；长 prefill 可能挤占 decode |
| ITL/TPOT 高，TTFT 尚可 | 每步 token 预算、并发、preemption | 降低 `max_num_batched_tokens`；降低 `max_num_seqs`；调 `long_prefill_token_threshold` | 长 prompt 的 TTFT 上升；吞吐下降 |
| 启动时报 KV/内存不足 | available memory、`gpu_memory_utilization`、`VLLM_CPU_KVCACHE_SPACE` | CPU 降比例（0.4）或设显式 KV 大小；释放其他进程；降低 `max_model_len`/`max_num_seqs` | 降比例会减小 KV 缓存，可能降低并发 |
| 频繁 preemption / KV 使用率高 | `kv_cache_usage_perc`、`num_requests_waiting`、`num_preemptions` | 降 `max_num_seqs`/预算；提高 KV 预算；GPU 上考虑 TP/PP（`guided`） | 降并发可能降吞吐；加卡有通信成本 |
| 重复前缀请求的 prefill 很慢 | `vllm:prefix_cache_queries/hits`（见 Ch 27）、输入是否共享前缀 | 确认 `enable_prefix_caching=True`；按 block 对齐共享前缀 | 缓存元数据开销；基准中开缓存会扭曲对比 |
| 显存/KV 容量不足但精度要求不高 | KV dtype 支持、模型精度、缩放配置 | `cache_dtype` 用受支持的量化 dtype（`guided`） | 精度下降、可能需要 scaling；本机 CPU 未验证量化 kernel |
| 启动时间很长 | log 时间戳、编译/capture、模型加载 | 开发期 `enforce_eager=True`；固定 KV 大小；缓存编译产物（`guided`） | 生产稳态性能可能下降；缓存失效需重编译 |
| 单批测试延迟低但在线延迟高 | 来自客户端的 TTFT/ITL 分布、排队指标 | 改用 `vllm bench serve`；检查请求到达率与队列；不要把 `latency` 结果当 SLO | 在线基准要控制数据集、缓存、请求速率与客户端瓶颈 |

## CPU 与 GPU 调优差异（GPU 路径 `guided`）

本机能实测的只有 CPU；下面 GPU 部分是依据 v0.35.0 文档与源码的 `guided` 说明，**不代表本机运行结果**。

### CPU 后端

- **`gpu_memory_utilization` 是 host RAM 比例**，本机 15.02 GiB 下 0.4 给约 6.01 GiB；读到的是 `CPU KV cache size`，不是显存。
- **默认 block_size 被平台改为 128**（`vllm/platforms/cpu.py:575-589`），不同于配置类常量 64；容量计算必须用实际生效值。
- **线程与绑定**：日志显示 vLLM 会把 Torch 线程数从 4 降到 1 用于 serving（本次 bench 日志），CPU 线程相关环境变量有 `VLLM_CPU_OMP_THREADS_BIND`、`VLLM_CPU_NUM_OF_RESERVED_CPU`（`vllm/envs.py:919-924`）。在共享机器上，CPU 竞争会让延迟和 KV 可用内存同时波动。
- **AVX2 vs AVX512**：本机只有 AVX2，oneDNN linear 创建失败后回退到 torch linear（`vllm/model_executor/layers/utils.py:906-920`）。这影响性能，不影响模型正确性。
- **共享主机噪声**：别的进程占用内存、CPU 节流、页面缓存都会影响 `available_memory` 与 latency。每次报告都要记录可用内存与是否有其他负载。

### GPU 后端（`guided`）

- CUDA/ROCm 上 extensible KV cache 默认按 warmup/捕获后的实际空闲显存定尺寸，`gpu_memory_utilization` 默认解析为 1.0；只有为未测量内存留空间时才下调（`docs/configuration/optimization.md:27-63`）。这与 CPU 的「乘总内存」模型不同。
- CUDA graph 与 `torch.compile` 通常是稳态吞吐的重要来源；`enforce_eager=True` 会禁用两者（`model.py:298-305`），适合调试、定位 kernel 或降低显存峰值。
- `cache_dtype` 支持 FP8 等量化 KV（CUDA 11.8+ 支持 `fp8_e4m3`/`fp8_e5m2`，文档见 `vllm/config/cache.py:249-261`），可减少 KV 占用与带宽，但需要评估精度和 scale；量化 kernel 路径本机未实测。
- 多卡 TP/PP/DP 的容量与通信取舍见 [Ch 30 — 分布式部署与扩展](./30-distributed-serving.md)；本机 GTX 1050（CC 6.1）低于 vLLM 0.35.0 要求，不能伪造 GPU 调优数据。

一个带 `guided` 标签的 GPU 调优命令形状（仅示意，未在本机执行）：

```bash
# guided: 需可用 CUDA GPU（CC >= 7.5），本机未运行
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --tensor-parallel-size 2 \
  --max-model-len 4096 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 4096 \
  --kv-cache-dtype fp8
```

在真实 GPU 上应先用 `vllm bench serve` 建立基线，再每次只改一个旋钮；否则无法区分 TP 通信、KV dtype 与预算变化各自贡献了多少。

## 底层机制：bench latency 与预算在源码中落地

把一次 `vllm bench latency` 拆成启动与测量两段：

1. **CLI 解析**：`vllm bench latency` 通过 `vllm/entrypoints/cli/benchmark/latency.py` 调用 `vllm.benchmarks.latency.add_cli_args` 与 `main`。`add_cli_args` 添加 `--num-iters-warmup`（默认 10）、`--num-iters`（默认 30）、`--profile`、`--output-json`、`--disable-detokenize`，并复用 `EngineArgs.add_cli_args`（`latency.py:40-77`）。
2. **禁用默认前缀缓存**：`parser.set_defaults(enable_prefix_caching=False)`（`latency.py:74-77`），注释写明 V1 默认开启 prefix caching 会 skew latency numbers。
3. **构造引擎**：`EngineArgs.from_cli_args(args)` → `LLM.from_engine_args(engine_args)`（`latency.py:81-88`）。`max_model_len`、`enforce_eager`、`gpu_memory_utilization` 等都在这一层进入 `VllmConfig`；随后 CPU worker 调 `determine_available_memory()` 分配 KV cache（`cpu_worker.py:185-255`）。
4. **校验请求长度**：断言 `max_model_len >= input_len + output_len`（`latency.py:89-94`），否则直接报错而不是生成截断结果。
5. **构造采样与 prompt**：固定 `temperature=1.0`、`top_p=1.0`、`ignore_eos=True`、`max_tokens=output_len`，用 `np.random.randint(10000, ...)` 生成随机 token id（`latency.py:96-108`）。
6. **warmup 与计时**：先跑 warmup 次 `run_to_completion()`，再在循环里用 `time.perf_counter()` 包住每次 `llm.generate()`（`latency.py:132-140`、`:159-163`）。
7. **汇总输出**：计算百分位 `[10, 25, 50, 75, 90, 99]`，打印 `Avg latency` 与各百分位；若给 `--output-json` 还会保存 `latencies`、`avg_latency` 与 `percentiles`（`latency.py:163-179`）。

预算与配置的落点主要有三处：

- **调度预算**：`SchedulerConfig` 定义 `max_num_batched_tokens` 默认 2048、`max_num_seqs` 默认 128、`enable_chunked_prefill` 默认 True（`vllm/config/scheduler.py:40-61`、`:165-170`），并在 `verify_max_model_len()` 检查约束（`:401-445`）。
- **CPU 默认值**：`EngineArgs.get_batch_defaults()` 在 CPU 上按 `world_size` 放大 offline 与 server 的默认 batch token 与 seq 数（`vllm/engine/arg_utils.py:3095-3103`），随后 `_set_default_max_num_seqs_and_batched_tokens_args()` 统一应用（`:3217-3304`）；若设置 `performance_mode="throughput"`，默认值还会翻倍（`:3249-3254`）。
- **KV 预算**：`CacheConfig` 的 `gpu_memory_utilization`、`kv_cache_memory_bytes`、`cache_dtype` 与 `enable_prefix_caching`（`vllm/config/cache.py:220-272`、`:382-389`）进入 worker，由 CPU worker 或 GPU worker 转换成实际 KV pool；CPU 的 `VLLM_CPU_KVCACHE_SPACE` 在平台初始化时写入 `kv_cache_memory_bytes`（`vllm/platforms/cpu.py:358-361`）。

## 对比与取舍

**1. `bench latency` vs `bench serve` vs `bench throughput`**

| 维度 | `bench latency` | `bench throughput` | `bench serve` |
| --- | --- | --- | --- |
| 环境 | 进程内离线 | 进程内离线 | 真实 HTTP 服务 + 客户端 |
| 是否包含排队 | 基本没有（批内可能分批） | 有固定请求集合，但不是到达率驱动 | 有，取决于请求速率与并发 |
| 主要输出 | 批延迟与分位数 | 请求/s、总 token/s、输出 token/s | TTFT、ITL、TPOT、吞吐与分位数 |
| 适合 | 快速回归、单批延迟 | 离线吞吐、数据集吞吐 | 在线 SLO、容量规划 |
| 常见误用 | 当成在线 TTFT | 忽略输入/输出 token 比例 | 不控制数据集与缓存导致不可比 |

**2. 容量 vs 吞吐 vs 延迟**

三者不是同一个目标。增加 KV 容量与并发能提高吞吐潜力，但可能抬高排队和 ITL；降低预算改善 ITL，却可能拉长 TTFT；量化 KV 省容量却引入精度风险。调优要先选主目标（SLO），再定次要目标，最后用单个旋钮做 A/B 对比。

**3. 调试配置 vs 生产配置**

`enforce_eager=True`、小 `max_num_seqs`、`gpu_memory_utilization=0.4` 适合调试、共享机器与课程复现，但不等于生产推荐。GPU 上正式容量规划应遵循官方关于 extensible KV cache 与内存占用说明，并在目标硬件上用在线基准验证。CPU 课程基线的价值在于把机制与报错看清楚，而非给出通用性能排名。

**4. 合成负载 vs 真实负载**

`latency` 用固定长度随机 token；真实请求的 prompt/输出长度分布、前缀共享、到达速率与取消行为都不同。生产中应按业务分布采样；文档推荐 GuideLLM 作为更灵活的生产基准框架（`docs/benchmarking/cli.md:1-18`）。本课后续章节的模拟与指标（Ch 27）可以作为分析真实负载的辅助工具。

## 踩雷集锦

1. **错误直觉：一次基准测到的 `0.224 s` 或 `136,576 tokens` 是模型的固定属性。→ 正确认识：在共享 CPU 机器上，KV 容量取决于运行时 available memory 与 worker RSS，延迟取决于其他进程、线程与缓存状态；Ch 00/25/28 的 `135,552 / 137,344 / 136,576` 已经展示了漂移。报告必须带上条件，并比较相对变化而不是跨时刻硬比。
2. **错误直觉：`max_num_batched_tokens` 越大越好（或越小越快）。→ 正确认识：它同时影响 TTFT 与 ITL。更大的预算让 prefill 更快完成、TTFT 更低、吞吐更高，但可能拖慢同批 decode；更小的预算有利于 ITL、却让长 prompt 需要更多步。先明确 SLO 再选预算。
3. **错误直觉：CPU 上 `gpu_memory_utilization` 是显存参数，可以不管。→ 正确认识：在 CPU 后端它决定 host RAM 预留比例，再减去 worker RSS 得到 KV 预算（`cpu_worker.py:72-78`、`:185-255`）。本机 0.4 给约 6.01 GiB 预算；调到 0.92 可能直接启动失败。
4. **错误直觉：`vllm bench latency` 默认开启前缀缓存，输出包含 detokenization。→ 正确认识：`latency.py` 在 `:74-77` 强制把 `enable_prefix_caching` 设为 `False`，并只有在未传 `--disable-detokenize` 时才计入 detokenization（`:102`）。要测重复前缀收益，应另行设计负载。
5. **错误直觉：关闭 chunked prefill 只会改变调度风格，参数可以照旧。→ 正确认识：关闭后若 `max_num_batched_tokens < max_model_len`，`SchedulerConfig.verify_max_model_len()` 会报错（`scheduler.py:403-413`），因为完整 prefill 都放不进单步预算。
6. **错误直觉：KV dtype 量化只有收益，没有代价。→ 正确认识：量化 KV 能减少 bytes/token 与带宽，但需要正确的 scaling 与精度评估；非法 dtype 名称会在启动时直接校验失败（`cache.py:501-524`），GPU 量化 kernel 本机未实测，相关结论标 `guided`。

## 进阶：再往深一层

### 分位数、样本量与「稳定回归」

本次只跑 1 次 warmup、3 次正式迭代，得到 `Avg 0.224 s`、`P50 0.192 s`、`P99 0.315 s`。样本太少时，P99 基本由最大值决定，不能用来做容量结论。正式回归应固定硬件、模型、参数与并发形状，增加 warmup 与迭代次数，报告中位数与 P90/P95/P99，并同时记录 KV 容量、可用内存、线程设置与 oneDNN fallback；同一配置重复多轮，若波动大于预期收益，结论不成立。

### 服务级基准的细节

`vllm bench serve` 是客户端视角：它通过 HTTP 发送请求并按流式到达时间计算 TTFT、ITL 与 TPOT。`docs/benchmarking/cli.md:200-237` 的两个要点值得记住：

- **投机解码下 ITL 与 TPOT 不同**：多个 token 在一个流式输出块中到达时，ITL 只观察块间隔，TPOT 仍按全部输出 token 摊平。
- **请求缓存会污染结果**：文档提醒重复运行可能复用前缀缓存；需要隔离时改变 seed/重启或使用 `vllm bench sweep serve` 重置缓存（`docs/benchmarking/cli.md:190-198`）。

### 容量、吞吐与排队论的直觉

没有额外并发时，`单批输出 token / 单批延迟` 可以粗略表示小规模输出吞吐；进入在线服务后，吞吐大致受 `min(预算/每 token 计算时间, KV 容量/平均请求 token, max_num_seqs/平均停留时间, CPU 与通信带宽)` 约束。这只是直觉式上界，不是精确公式；它解释了为什么单独拉高某个旋钮常常无效：真正的瓶颈可能是 KV 容量、序列槽、调度预算或前端 CPU。

### 投机解码（`guided`）

`docs/features/speculative_decoding/README.md:1-40` 把投机解码定位为**中低 QPS、内存受限**场景下降低 ITL 的方法；常见路线包括 draft model、EAGLE、MTP、n-gram/suffix 等。它用草稿 token 换取更少的 target 前向步数，但会引入验证、草稿模型显存与额外计算；高 QPS 时收益下降。本机 CPU wheel 不具备可用 GPU，也没有在本课中实测投机解码，因此此处仅作为调优旋钮的边界说明。

## 动手练习

1. **跑通并解释审计输出**：执行 `28_benchmark_cpu.py --mode audit`，改脚本里的 `request_len` 为 200、300、384，手算每个请求需要的 block 数（block_size=128）与 `whole_requests`，再改回 256 与实际输出核对。说明 529.50x 中的 0.5 来自哪里。
2. **改变分块预算**：用审计脚本或手算，计算 prompt=1024 时 `max_num_batched_tokens` 分别为 128、256、512、1024 的 chunked prefill 步数；再对照 `docs/configuration/optimization.md:87-116`，写出「更小预算利于 ITL、更大预算利于 TTFT」的因果链。
3. **一次受控的小基准**：在机器空闲时运行 `28_benchmark_cpu.py --mode bench --batch-size 1` 与 `--batch-size 2`，记录日志中的 available memory、KV 容量、平均延迟与分位数。只改变 batch size，其他条件保持一致；解释为什么 `batch_size=2` 的「单批延迟」不能直接当作单请求延迟。
4. **故意越界并修复**：用 `CacheConfig(gpu_memory_utilization=1.2)` 复现 `ValidationError`，再把 `max_num_seqs=300`、`max_num_batched_tokens=256` 传给合法的 `SchedulerConfig`（`max_model_len=256, is_encoder_decoder=False`）观察边界校验，最后给出使两者都合法的参数组合。
5. **写一张自己的决策表**：给定场景「新闻摘要服务，prompt 长 1000–3000 token，输出 200 token，要求 P95 TTFT < 2 s、P95 ITL < 100 ms」，列出你会先测哪些指标、先调哪两个旋钮、如何判断是 KV 不足还是 token budget 过小。

## 本章重点整理

- 基准先定对象：离线单批延迟、offline 吞吐与在线 serving 是三种不同实验；TTFT、ITL、TPOT、req/s、tok/s 的分母不同。
- `vllm bench latency` 用随机 prompt、固定输出长度、默认禁用前缀缓存、可关闭 detokenization；默认 warmup 10 次、正式 30 次，本课为演示缩小到 1/3。
- 本机真实一次基准：`136,576 tokens / 533.50x`、`init engine 31.15 s`、`Avg latency 0.224455 s`；与 Ch 00/25 的容量差异来自共享机器状态，不是模型变化。
- 审计输出验证：36,864 B/token、CPU block_size=128、1059 blocks、256-token 请求 529 条整请求；`gpu_memory_utilization=1.2` 被校验拒绝。
- 调优旋钮分容量、调度、精度/复用、执行四类；核心制约是 `KV 容量 ↔ max_num_seqs ↔ max_num_batched_tokens ↔ TTFT/ITL`。
- `gpu_memory_utilization` 在 CPU 上是 host RAM 比例；在 GPU extensible KV cache 上默认 1.0、用于留未测量内存头寸。
- 决策顺序：先确认瓶颈是排队、KV、预算、CPU 还是执行路径，再单变量调整并用在线基准复测；GPU 结论在本课均为 `guided`。

## 自我检核

- [ ] 我能说出 `vllm bench latency`、`throughput`、`serve` 各自测量点和一个常见误用。
- [ ] 我能解释为什么 `bench latency` 默认关闭前缀缓存，以及为什么用随机 token id。
- [ ] 我能由 `Avg latency` 与 `output_len` 推算单批输出 token 吞吐，并说明它为什么不等于在线吞吐。
- [ ] 我能从日志中区分 `init engine` 时间、KV 容量、并发估计与单批延迟。
- [ ] 我能用 `max_num_batched_tokens`、`max_num_seqs`、KV 容量解释 TTFT 与 ITL 的反向变化。
- [ ] 我知道 CPU 上 `gpu_memory_utilization` 与 GPU 上的语义差异，以及 `VLLM_CPU_KVCACHE_SPACE` 如何绕过比例估算。
- [ ] 我能指出关闭 chunked prefill 后预算必须满足的约束，以及违反时源码会抛什么错。
- [ ] 我能设计一个单变量基准，并说明为什么共享机器上的单次数字不能当通用基线。

## 延伸阅读

- **[vLLM v0.35.0 优化配置文档](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/configuration/optimization.md)**
  - **读哪里**：`GPU Memory Utilization`（27–63 行）、`Preemption`（65–86 行）、`Chunked Prefill`（87–116 行）、`CPU Resources for GPU Deployments`（510–555 行）。
  - **能学到什么**：预算、抢占、TTFT/ITL 取舍与 CPU 核数公式的官方口径；本章决策表的依据。
  - **前提**：已读 Ch 02/11 的 KV 容量与 Ch 12 的连续批处理。
- **[vLLM v0.35.0 Benchmark CLI 文档](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/benchmarking/cli.md)**
  - **读哪里**：`Understanding the Latency Metrics`（200–237 行）、`Online Benchmark`（138–198 行）、`Offline Throughput Benchmark`（896–916 行）。
  - **能学到什么**：TTFT/ITL/TPOT 公式、投机解码下的统计差异、`bench serve` 与 `bench throughput` 的输出字段。
  - **前提**：能读懂 Ch 25 的 HTTP 服务基本流程。
- **[vLLM v0.35.0 Conserving Memory 文档](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/configuration/conserving_memory.md)**
  - **读哪里**：TP、量化、上下文长度与 batch 限制、CUDA graph 与 CPU 端缓存大小设置。
  - **能学到什么**：内存不足时的官方缓解顺序，以及 `enforce_eager`、`max_model_len`、`max_num_seqs`、`VLLM_CPU_KVCACHE_SPACE` 的角色。
  - **前提**：已理解 Ch 11 的 KV 账本。
- **[GuideLLM](https://github.com/vllm-project/guidellm)**
  - **读哪里**：README 与 benchmark profile 配置示例。
  - **能学到什么**：生产级负载生成、请求速率控制、自动报告与实时进度；用于替代或补充 `vllm bench serve`。
  - **前提**：具备可访问的在线 vLLM 服务与目标数据集。
- **[Speculative Decoding 文档（v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/speculative_decoding/README.md)**
  - **读哪里**：开头的适用场景与 `Method Selection at a Glance`。
  - **能学到什么**：投机解码为何偏向中低 QPS、内存受限负载，以及不同草稿方法的取舍；本章只把它作为 `guided` 旋钮提及。
  - **前提**：已读 Ch 12 的调度与 Ch 27 的指标口径。
- **[Sarathi-Serve 论文（arXiv 2401.08671）](https://arxiv.org/abs/2401.08671)**
  - **读哪里**：chunked prefill 与 decode 混合调度部分（对照 `optimization.md:87-116` 的引用）。
  - **能学到什么**：为什么 chunked prefill 能在吞吐与延迟间取折中，以及 decode 优先级对 ITL 的影响。
  - **前提**：了解 prefill 与 decode 的计算/访存差异（Ch 01–02）。

→ [Ch 29 — 故障诊断手册](./29-troubleshooting.md)
