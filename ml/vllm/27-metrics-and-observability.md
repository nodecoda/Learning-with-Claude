# Ch 27 — 指标与可观测性

> **目标**：读懂 vLLM 的日志统计行（`LoggingStatLogger`）、Prometheus 指标（`PrometheusStatLogger`）与请求级统计来源，能区分计数器、仪表和直方图，会用真实前缀缓存实验解释命中率，并知道 Prometheus/Grafana 与 per-request metrics 的 guided 边界。

> **环境**：vLLM `0.35.0+cpu`、`facebook/opt-125m`、CPU 后端、`enforce_eager=True`、`max_model_len=256`、`gpu_memory_utilization=0.4`、`disable_log_stats=False`。服务实验使用端口 `18000`，已结束进程。

## 为什么需要这个？

单请求追踪回答「这一条为什么慢」；可观测性还要回答「整个系统现在怎么样」。

两类问题需要不同的数据形态：

- **请求级**：这个请求排队多久、首 token 延迟多久、生成多少 token、是否被抢占？
- **聚合级**：当前有多少 running/waiting 请求、KV cache 使用率多少、前缀缓存命中率多少、过去一分钟 TTFT 分布如何？

如果只看日志尾部，你无法知道队列正在增长还是已经排空；如果只看平均吞吐，你无法知道慢请求是排队还是 decode 慢。可观测性把这些拆成时间序列和分布，让容量判断、回归验证与故障定位有量化依据。

vLLM 0.35.0 同时提供几条通道：

```text
请求生命周期事件
   ├─ LoggingStatLogger：周期性日志统计行
   ├─ PrometheusStatLogger：/metrics 文本指标
   ├─ 请求级 stats：RequestOutput.metrics / per-request metrics
   └─ OpenTelemetry tracing：单请求 span 时间轴（本机 guided）
```

这一章的重点是分清三件事：

1. **指标在哪里定义**：v0.35.0 的指标名在 `vllm/v1/metrics/loggers.py`，不在 `prometheus.py`；`prometheus.py` 负责 registry、multiprocess 与清理。
2. **统计对象有哪些**：`stats.py` 里没有名为 `EngineStats` 的类；核心是 `CachingMetrics`、`SchedulerStats`、`RequestStateStats`、`IterationStats` 等。
3. **数字如何产生**：前缀缓存命中率、吞吐、TTFT、TPOT 各有自己的统计窗口与分母，不能只看一个百分数做跨场景比较。

## 先建立直觉

先看一个请求在统计系统中的位置：

```text
Request arrives
   │
   ▼
RequestStateStats（按请求）
   ├─ arrival_time（wall-clock）
   ├─ queued_ts / scheduled_ts / first_token_ts / last_token_ts（monotonic）
   ├─ num_generation_tokens / num_preemptions
   │
   ├─► IterationStats（按调度迭代）
   │      └─ 本轮 token、TTFT、ITL、finished request
   │
   ├─► SchedulerStats（按调度器快照）
   │      └─ running / waiting / kv_cache_usage / prefix cache
   │
   └─► 完成时：FinishedRequestStats
          └─ e2e、queue、prefill、decode、TPOT

两类输出：
   LoggingStatLogger  ──► 周期日志行
   PrometheusStatLogger ──► /metrics 时间序列
```

这里有两个时间尺度：

- **按点采样**：运行中的 `num_requests_running`、`kv_cache_usage_perc` 是 gauge（仪表，可升可降）；
- **按事件累计或观察**：`request_success_total` 是 counter（计数器，单调增），TTFT 是 histogram（直方图，记录分布）。

还有一个容易混淆的命名事实：同一条 `RequestStateStats` 既服务请求级统计，也贡献到全局直方图与日志。你在 `RequestOutput.metrics` 里看到的单个请求 `first_token_latency`，与 Prometheus 里 `time_to_first_token_seconds` 的样本来自同一套语义，但一个是单点，一个是聚合分布。

## 统计对象：先核对 `stats.py` 的真实类

先牢记一个版本事实：**vLLM 0.35.0 没有 `EngineStats` 类**。任务常提到的「`EngineStats` 在 `stats.py`」是旧名或概括说法；直接读源码时应使用实际类名。

`vllm/v1/metrics/stats.py` 中的主要统计类：

| 类 | 位置 | 用途 |
| --- | --- | --- |
| `BaseCacheStats` | `stats.py:24` | 缓存命中统计的基础字段 `requests/queries/hits` |
| `CachingMetrics` | `stats.py:40` | 最近 N 个请求的前缀缓存命中率滑动窗口 |
| `PrefixCacheStats` | `stats.py:122` | 单次前缀缓存查询的 token 数、命中数与抢占信息 |
| `SchedulerStats` | `stats.py:227` | 调度器快照：running/waiting、KV 使用、缓存与抢占等 |
| `RequestStateStats` | `stats.py:271` | 单请求跨 step 的生成 token 数、时间戳、抢占次数 |
| `FinishedRequestStats` | `stats.py:300` | 完成请求的端到端与分阶段时长 |
| `PrefillStats` | `stats.py:320` | prefill 阶段的 prompt/computed/cached token 细分 |
| `IterationStats` | `stats.py:500` | 一次调度迭代的 token、TTFT、ITL、完成请求集合 |
| `LoRAStats` / `LoRARequestStates` | `stats.py:676`、`:700` | LoRA 适配器的运行与等待统计 |

这组类的层次很清楚：

- `RequestStateStats` 解决「一个请求走到哪一步」；
- `IterationStats` 解决「这一轮调度发生了什么」；
- `SchedulerStats` 解决「此刻引擎状态如何」；
- `FinishedRequestStats` 解决「请求结束时如何汇总延迟」。

读指标前先找到对应类，能避免把「请求级快照」当成「全局聚合」。

## 日志统计与 Prometheus 的分工

### `LoggingStatLogger`

`vllm/v1/metrics/loggers.py:113` 定义 `LoggingStatLogger`。它的 `log()` 在 `:284` 附近拼装一行文本，核心格式是：

```text
Avg prompt throughput: %.1f tokens/s, Avg generation throughput: %.1f tokens/s,
Running: %d reqs, Waiting: %d reqs, Finished: %d reqs,
CPU/GPU KV cache usage: %.1f%, Prefix cache hit rate: %.1f%
```

源码里有几个值得注意的条件：

- `:288` 附近用 `logger.debug if self.engine_is_idle else logger.info`：系统空闲时周期日志会降到 debug，避免安静环境刷屏。短测试即使打开了 `disable_log_stats=False`，也不一定在 10 秒内等到一行。
- `:322` 附近只有 `num_preemptions > 0` 才追加 `Preemptions: %d`；没有抢占时字段缺失不等于统计失败。
- `Waiting` 会把普通等待与 `num_skipped_waiting_reqs` 相加；后者非零时才追加 `Deferred`。
- `Prefix cache hit rate` 只有在 `prefix_caching_metrics` 非空时才输出，分母来自缓存统计的 queries。

### `PrometheusStatLogger`

`loggers.py:487` 定义 `PrometheusStatLogger`。它把同一批统计映射为 Prometheus 指标对象，并暴露：

- gauge：`num_requests_running`、`num_requests_waiting`、`kv_cache_usage_perc`；
- counter：`prefix_cache_queries`、`prefix_cache_hits`、`num_preemptions`、`request_success`、`prompt_tokens`、`generation_tokens`；
- histogram：`time_to_first_token_seconds`、`inter_token_latency_seconds`、`request_time_per_output_token_seconds`、`e2e_request_latency_seconds`、`request_num_preemptions`。

`:1372` 的 `StatLoggerManager` 负责组织 logger；默认同时挂上日志与 Prometheus 两类输出，并在统计周期调用 `log()`。因此 `disable_log_stats=False` 不只是「打开日志」，也决定统计是否被收集，进而影响请求级 metrics。

### 为什么指标名不在 `prometheus.py`

`vllm/v1/metrics/prometheus.py` 只负责进程级设置：

- `:17` `setup_multiprocess_prometheus`：配置多进程指标共享目录；
- `:39` `get_prometheus_registry`：获取 registry；
- `:56` `unregister_vllm_metrics`：注销指标；
- `:72` `shutdown_prometheus`：关闭清理。

真正的 `name="vllm:..."` 定义在 `loggers.py` 中。例如：

- `:542` `vllm:num_requests_running`
- `:634` `vllm:kv_cache_usage_perc`
- `:676` `vllm:prefix_cache_queries`
- `:687` `vllm:prefix_cache_hits`
- `:753` `vllm:num_preemptions`
- `:762` `vllm:prompt_tokens`
- `:813` `vllm:generation_tokens`
- `:823` `vllm:request_success`
- `:945` `vllm:time_to_first_token_seconds`
- `:955` `vllm:inter_token_latency_seconds`
- `:965` `vllm:request_time_per_output_token_seconds`
- `:975` `vllm:e2e_request_latency_seconds`
- `:1025` `vllm:request_num_preemptions`

还有一个命名纠正：实际 counter 名是 `vllm:num_preemptions`（Prometheus 文本曝光时带 `_total`，见后文），直方图名是 `vllm:request_num_preemptions`；不是 `vllm:request_preemptions_total`。

## 实测一：`CachingMetrics` 与前缀缓存命中率

先看一个不加载模型的纯统计例子。`CachingMetrics` 用滑动窗口累积最近请求：

```python
metrics = CachingMetrics()
metrics.observe(PrefixCacheStats(requests=1, queries=100, hits=60))
metrics.observe(PrefixCacheStats(requests=1, queries=50, hits=40))
print(metrics.aggregated_query_total, metrics.aggregated_query_hit, metrics.hit_rate)
metrics.reset()
print(metrics.empty, metrics.hit_rate)
```

运行配套脚本时，下面这段输出出现在模型加载之前：

```text
caching_demo: queries=150 hits=100 hit_rate=0.6667 (=100/150)
caching_demo_after_reset: empty=True hit_rate=0.0
```

`hit_rate` 的公式是 `aggregated_query_hit / aggregated_query_total`；在这个例子中是 `(60 + 40) / (100 + 50) = 100 / 150 = 0.6667`。`reset()` 后 `empty=True`、`hit_rate=0.0`，说明分母为零时不会抛异常，也不会返回 `NaN`。

### 用真实模型触发前缀缓存

脚本接着用 `facebook/opt-125m` 对同一条 prompt 连续生成两遍：

```python
llm = LLM(
    model="facebook/opt-125m",
    max_model_len=256,
    enforce_eager=True,
    gpu_memory_utilization=0.4,
    disable_log_stats=False,
)
print(llm.llm_engine.vllm_config.cache_config.block_size)
prompt = "Hello, my name is " * 32
params = SamplingParams(temperature=0.0, max_tokens=8)
first = llm.generate([prompt], params, use_tqdm=False)[0]
second = llm.generate([prompt], params, use_tqdm=False)[0]
```

运行命令：

```bash
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/27_metrics_run.py
```

本机真实输出节选如下。加载耗时来自共享机器，只作本次运行记录：

```text
load_seconds=51.7 (shared machine, example only)
block_size=128
first: prompt_tokens=162 cached_tokens=0 cache_creation_tokens=128 output_tokens=8
second: prompt_tokens=162 cached_tokens=128 cache_creation_tokens=0 output_tokens=8 request_id=1
second.metrics: generation_tokens=8 first_token_latency_s=0.142143 preemptions=0
```

三个数字可以相互推导：

1. **`block_size=128`**：`vllm/config/cache.py:185` 的 `CacheConfig.DEFAULT_BLOCK_SIZE` 是 64，但 CPU 平台的 `vllm/platforms/cpu.py:575` 在 `update_block_size_for_backend` 中把它改为 128。因此本机 CPU 实验要使用超过 128 token 的 prompt 才能观察到完整 block 级前缀命中；用常见的「block size 16」或默认 64 推导会与实际不符。
2. **为什么 prompt 162 token 只创建 128 个 cache token**：162 = 一个完整 128-token block + 34-token 尾部。第一次运行观察到 `cache_creation_tokens=128`，说明完整 block 被写入缓存；第二次运行 `cached_tokens=128`，说明只命中了可复用的完整 block。
3. **为什么第二次新算 34 token**：162 - 128 = 34；第二次 `cache_creation_tokens=0`，因为这个 prompt 的完整 block 已存在，尾部未命中部分不产生新的完整 cache block。两次的 `local_compute` 合计 162 + 34 = 196 token，与下面快照中的 `prompt_tokens_by_source{source=local_compute} = 196` 一致。

### 指标快照：`llm.get_metrics()`

脚本在两次生成后打印筛选出的快照。`llm.get_metrics()` 的入口在 `vllm/entrypoints/llm.py:926`，底层 `LLMEngine.get_metrics` 在 `vllm/v1/engine/llm_engine.py:472`，并要求 `log_stats` 已打开。

本机真实快照节选：

```text
vllm:num_requests_running{engine=0,model_name=facebook/opt-125m} = 0.0000
vllm:num_requests_waiting{engine=0,model_name=facebook/opt-125m} = 0.0000
vllm:kv_cache_usage_perc{engine=0,model_name=facebook/opt-125m} = 0.0000
vllm:prefix_cache_queries{engine=0,model_name=facebook/opt-125m} = 324
vllm:prefix_cache_hits{engine=0,model_name=facebook/opt-125m} = 128
vllm:prompt_tokens{engine=0,model_name=facebook/opt-125m} = 324
vllm:prompt_tokens_by_source{...,source=local_compute} = 196
vllm:prompt_tokens_by_source{...,source=local_cache_hit} = 128
vllm:generation_tokens{engine=0,model_name=facebook/opt-125m} = 16
vllm:request_success{...,finished_reason=length} = 2
vllm:time_to_first_token_seconds{engine=0,model_name=facebook/opt-125m} count=2 sum=0.921969
vllm:request_num_preemptions{engine=0,model_name=facebook/opt-125m} count=2 sum=0.000000
```

快照里的命名有一个重要差异：`llm.get_metrics()` 直接显示收集器对象名，如 `vllm:prefix_cache_queries` 与 `vllm:request_success`；通过 HTTP `/metrics` 曝光时，Prometheus counter 会加上 `_total` 后缀。两者对应同一计数器，做脚本断言与看板查询时要用各自实际的文本名。

对前缀缓存的推演完整闭环：

- 两次 prompt 各 162 token，所以 `prefix_cache_queries = 162 + 162 = 324`；
- 第二次命中 128 token，所以 `prefix_cache_hits = 128`；
- 命中率 = `128 / 324 ≈ 0.39506`，即约 `39.5%`；
- 两次共生成 16 token，`request_success{finished_reason=length}=2` 因为 `max_tokens=8` 在两次请求上都触发长度上限；
- `time_to_first_token_seconds count=2` 与两个请求一一对应，sum=0.921969 秒约 922 毫秒；由于 `sum` 是共享机器实测，不可当性能承诺。

## 实测二：周期日志统计行

短脚本很难自然等满 10 秒统计周期，因此 `27_metrics_run.py` 在末尾显式调用：

```python
llm.llm_engine.do_log_stats()
```

`vllm/v1/engine/llm_engine.py:483` 的 `do_log_stats` 与 `:472` 的 `get_metrics` 都在统计路径上；周期调用在 `:488` 的 `do_log_stats_with_interval`。日志间隔由 `vllm/envs.py:891` 的 `VLLM_LOG_STATS_INTERVAL` 控制，默认 10 秒（`:48` 声明默认 `10.0`）。在线服务侧在 `vllm/entrypoints/launchers/utils/server_utils.py` 的生命周期任务中按该间隔调用 `engine_client.do_log_stats()`。

本机强制触发后真实输出（节选）：

```text
(MainProcess pid=976986) INFO 12-24 15:40:38 [loggers.py:347] Engine 000: Avg prompt throughput: 45.4 tokens/s, Avg generation throughput: 3.7 tokens/s, Running: 0 reqs, Waiting: 0 reqs, Finished: 2 reqs, CPU KV cache usage: 0.0%, Prefix cache hit rate: 39.5%
```

逐项读法：

- `Finished: 2 reqs`：本次 engine 从启动到此刻共完成 2 个请求。是累计完成数，不是当前运行数。
- `Running: 0 / Waiting: 0`：打印时刻没有在运行或排队的请求，因为两次生成已经结束。
- `CPU KV cache usage: 0.0%`：空闲时没有活跃请求占用，KV cache 使用率为零；这并不表示缓存内容被清空，前缀缓存命中率仍保留。
- `Prefix cache hit rate: 39.5%`：正是 `128 / 324` 的百分数，保留一位小数四舍五入。
- `Avg prompt throughput: 45.4 tokens/s` 与 `Avg generation throughput: 3.7 tokens/s`：来自 `LoggingStatLogger` 对两个统计间隔之间 token 增量的计算，反映这段短运行；共享机器负载不同会改变结果，不能当作模型稳态吞吐。

在在线服务实验里，为让短请求也能出现统计行，曾设置环境变量：

```text
VLLM_LOG_STATS_INTERVAL=1
```

同时打开 `--enable-log-requests` 与 `--enable-request-id-headers`。服务日志同样观察到 `Finished` 与 `Prefix cache hit rate` 行。周期日志行的字段长度会随条件变化：例如有 `Deferred` 或 `Preemptions` 时才追加对应片段。

### 请求级字段的读取边界

打开 `disable_log_stats=False` 后，`RequestOutput.metrics` 非空，类型是 `RequestStateStats`。在两次生成中可见：

```text
second.metrics: generation_tokens=8 first_token_latency_s=0.142143 preemptions=0
```

这是第二个请求自身的值，不是两次聚合。对比 Prometheus 直方图 `time_to_first_token_seconds` 的 `count=2`，就知道「单请求对象」和「聚合直方图」的换算关系：每个完成的请求向直方图贡献一次观察。

## 实测三：`/metrics` 的 Prometheus 文本

在一次本机 CPU 服务请求完成后，抓取 `/metrics` 的原始文本。下面是保留下来的真实指标片段（节选）：

```text
vllm:num_requests_running{engine="0",model_name="facebook/opt-125m"} 0.0
vllm:num_requests_waiting{engine="0",model_name="facebook/opt-125m"} 0.0
vllm:kv_cache_usage_perc{engine="0",model_name="facebook/opt-125m"} 0.0
vllm:prefix_cache_queries_total{engine="0",model_name="facebook/opt-125m"} 6.0
vllm:prefix_cache_hits_total{engine="0",model_name="facebook/opt-125m"} 0.0
vllm:num_preemptions_total{engine="0",model_name="facebook/opt-125m"} 0.0
vllm:request_success_total{engine="0",finished_reason="length",model_name="facebook/opt-125m"} 1.0
vllm:request_prompt_tokens_count{engine="0",model_name="facebook/opt-125m"} 1.0
vllm:request_prompt_tokens_sum{engine="0",model_name="facebook/opt-125m"} 6.0
vllm:request_generation_tokens_count{engine="0",model_name="facebook/opt-125m"} 1.0
vllm:request_generation_tokens_sum{engine="0",model_name="facebook/opt-125m"} 8.0
vllm:time_to_first_token_seconds_count{engine="0",model_name="facebook/opt-125m"} 1.0
vllm:time_to_first_token_seconds_sum{engine="0",model_name="facebook/opt-125m"} 0.14147281646728516
vllm:inter_token_latency_seconds_count{engine="0",model_name="facebook/opt-125m"} 7.0
vllm:inter_token_latency_seconds_sum{engine="0",model_name="facebook/opt-125m"} 0.11616661101288628
vllm:e2e_request_latency_seconds_count{engine="0",model_name="facebook/opt-125m"} 1.0
vllm:e2e_request_latency_seconds_sum{engine="0",model_name="facebook/opt-125m"} 0.2574915885925293
vllm:request_time_per_output_token_seconds_count{engine="0",model_name="facebook/opt-125m"} 1.0
vllm:request_time_per_output_token_seconds_sum{engine="0",model_name="facebook/opt-125m"} 0.01659523014469804
```

这是一条 `"Hello, my name is"`、`max_tokens=8` 的 completion 请求的统计。它可以逐项验证语义：

- prompt 有 6 个 token，所以 `request_prompt_tokens_count=1`、`sum=6`；
- 生成 8 个 token，所以 `request_generation_tokens_count=1`、`sum=8`；
- `request_success_total{finished_reason="length"}=1`，因为达到 8 token 上限；
- `time_to_first_token_seconds_count=1`，样本值约 `0.14147 s`；
- 8 个输出 token 之间有 `8 - 1 = 7` 个 token 间隔，因此 `inter_token_latency_seconds_count=7`；
- `e2e_request_latency_seconds_sum ≈ 0.25749 s` 与 `request_time_per_output_token_seconds_sum ≈ 0.016595 s` 是共享机器单次样本；
- 对应这次请求的前缀缓存查询量少且未命中，`prefix_cache_queries_total=6`、`prefix_cache_hits_total=0`。

如果你把 `vllm:prefix_cache_queries` 当成 `/metrics` 中的精确名字搜索，会搜不到带 `_total` 的 counter 行。Prometheus 客户端库对 counter 的文本导出名追加 `_total`，这是命名层差异，不是两套计数器。

## 实测四：故意错误——参数互斥

per-request metrics 与日志统计有依赖关系。故意同时传入互斥参数：

```bash
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/vllm serve facebook/opt-125m \
  --disable-log-stats \
  --enable-per-request-metrics
```

本机真实结果（exit 1，在模型加载前的参数校验阶段退出）：

```text
ValueError: Error: --enable-per-request-metrics requires engine statistics logging; remove --disable-log-stats to enable per-request metrics.
```

源码依据在 `vllm/entrypoints/common/cli_args.py:600-606`：校验到 `enable_per_request_metrics` 为真且 `disable_log_stats` 为真时抛出 `ValueError`。因此正确组合是去掉 `--disable-log-stats`，保留统计收集；本机没有继续跑该组合的成功响应字段，不伪造响应 JSON。

这个错误例子的意义在于：**统计开关不是纯展示选项**。关闭统计会切断 `RequestStateStats` / `IterationStats` 的采集，依赖这些数据的请求级暴露与部分观测能力就无法同时工作。

## 底层机制：从事件到指标

### 统计采集路径

`vllm/v1/engine/llm_engine.py:337` 的 `step` 主循环会：

1. 从 `EngineCore` 获取本步输出；
2. 交给 `OutputProcessor` 更新请求状态并生成 `RequestOutput`；
3. 记录 `IterationStats` 与 `SchedulerStats`；
4. 在 `:380-388` 附近把结果交给统计记录与 logger 管理；
5. 按间隔调用 `do_log_stats_with_interval`（`:488`）。

在异步服务路径，`AsyncLLM` 的 output handler 也会把 `EngineCoreOutputs` 送入 logger manager（`async_llm.py` 约 `:951-960`）。所以日志行和 `/metrics` 不是从客户端响应反推出来的，而是引擎 step 后事件流的副产物。

### `SchedulerStats` 与 KV cache

`SchedulerStats`（`stats.py:227`）包含：

- `num_running_reqs`、`num_waiting_reqs`、`num_skipped_waiting_reqs`、`num_preempted_reqs`；
- `kv_cache_usage`；
- `prefix_cache_stats` 与外部缓存统计；
- 投机解码（speculative decoding）与性能统计等可选字段。

`kv_cache_usage_perc` 的源码定义在 `loggers.py:634`，说明为「1 表示 100%」。它在 `SchedulerStats` 中是 0 到 1 的比例，Prometheus 文本里常见 `0.0` 到 `1.0`，不是 0 到 100。日志行则乘 100 后加 `%`。同一个物理量在两种展示里单位不同，比较阈值时要先核对。

### 请求时间与直方图

TTFT 的计算点是 `IterationStats.update_from_output`（`stats.py:530` 起）中首次看到请求输出时：

- 使用 `_time_since(req_stats.arrival_time)` 得到首 token 延迟；
- 把值追加到 `time_to_first_tokens_iter`；
- 后续 token 计算相邻时间差，追加到 `inter_token_latencies_iter`。

`FinishedRequestStats` 在完成时计算：

- 端到端时间：从请求到达到完成；
- 排队时间：`scheduled_ts - queued_ts`；
- prefill 时间：`first_token_ts - scheduled_ts`；
- decode 时间：`last_token_ts - first_token_ts`；
- 平均每输出 token 时间（TPOT）：decode 时间 / 输出 token 数（具体除法边界见 `stats.py:596-640` 的事件处理）。

这些时间区间依赖 Ch 26 讲过的时钟域：`queued_ts` 等是 engine core monotonic 时间戳，`arrival_time` 是前端 wall-clock。做跨进程比较前先确认来源。

### `CachingMetrics` 的滑动窗口

`CachingMetrics` 默认保留最近 `max_recent_requests=1000` 个请求的 `(requests, queries, hits)`。当累计请求数超过上限时，它从队首移除最老记录；因此日志中的 `Prefix cache hit rate` 是**最近窗口的 token 命中率**，不是进程启动以来所有流量的加权平均值。

当缓存被重置时，`PrefixCacheStats.reset` 为真，`CachingMetrics.observe` 先调用 `reset()` 再纳入新统计。重置事件会清空历史窗口，看板上可能出现命中率突降，这不一定是缓存性能退化。

## guided：Prometheus 抓取与 Grafana

本节没有在本机安装或启动 Prometheus、Grafana，属于部署与展示层面的 `guided` 内容。没有任何真实 Prometheus 抓取截图或 Grafana 查询结果。

Prometheus 的基本配置可以写成（示例，未在本机运行）：

```yaml
scrape_configs:
  - job_name: vllm
    metrics_path: /metrics
    static_configs:
      - targets: ["127.0.0.1:18000"]
```

若在 GPU 多进程模式运行，通常按 vLLM 文档设置 `PROMETHEUS_MULTIPROC_DIR` 并保证目录干净后再启动；具体服务启动与指标暴露方式以 `docs/usage/metrics.md` 和部署环境为准。

Grafana 上常用的 PromQL 方向（均未在真实 Grafana 验证）：

```promql
vllm:num_requests_running
rate(vllm:prefix_cache_hits_total[5m]) / clamp_min(rate(vllm:prefix_cache_queries_total[5m]), 1)
histogram_quantile(0.95, sum by (le, engine) (rate(vllm:time_to_first_token_seconds_bucket[5m])))
```

看板设计的原则：

- 把 **gauge 与 counter 区分**：`num_requests_running` 直接看瞬时值，`request_success_total` 用 `rate()` 或 `increase()`；
- 把 **延迟看分布**：用 `histogram_quantile` 看 p50/p95/p99，不只看平均；
- 把 **标签保留在聚合中**：多 engine、多 model 部署要保留 `engine` / `model_name`，否则聚合会掩盖某个引擎的异常；
- 把 **共享资源噪声** 标注在实验报告中：本机实测的绝对延迟受 CPU 负载影响，不能直接拿来做容量 SLA。

## 对比与取舍

| 观测面 | 代表指标/对象 | 强项 | 局限 |
| --- | --- | --- | --- |
| 日志统计行 | `LoggingStatLogger` | 一眼看 running/waiting、KV 使用、吞吐、命中率 | 只按周期汇总；空闲时降为 debug；难做历史查询 |
| Prometheus 指标 | `PrometheusStatLogger` | 时间序列、标签聚合、告警、Grafana | 需要抓取与存储；高基数标签要控制 |
| 请求级 stats | `RequestOutput.metrics`、per-request metrics | 能定位单个请求阶段 | 需要统计开关；响应字段依版本与选项变化 |
| 事件/候选统计 | `IterationStats`、`SchedulerStats` | 贴近引擎每一步 | 需要读源码或 exporter，面向开发者 |
| OTel tracing | `ObservabilityConfig` | 跨阶段 span 与上下文传播 | 需要 collector；本机未实测 |

取舍建议：

- **排障单请求**：先看请求级 stats 与日志，必要时开 OTel；
- **监控系统健康**：看 `/metrics` 与日志周期行，告警用 Prometheus；
- **容量规划**：结合 `SchedulerStats` 的 waiting/running 与 KV 使用，而不是只看吞吐；

不要因为 CPU 实验能看到 `Prefix cache hit rate`，就认为所有模型与部署都会出现同样比例的缓存命中。缓存命中取决于 prompt 重复、block 大小、缓存容量、抢占与重置，边界条件必须记录。

## 踩雷集锦

**错误直觉：`vllm/v1/metrics/prometheus.py` 定义了所有 Prometheus 指标名。**
正确认识：它负责 registry、多进程目录与清理函数；指标名定义在 `vllm/v1/metrics/loggers.py`，例如 `:542`、`:634`、`:676`、`:687`、`:753`。

**错误直觉：`stats.py` 里有一个 `EngineStats` 类。**
正确认识：v0.35.0 没有该类；主要统计类是 `CachingMetrics`（`:40`）、`SchedulerStats`（`:227`）、`RequestStateStats`（`:271`）、`IterationStats`（`:500`）等。

**错误直觉：抢占指标名是 `vllm:request_preemptions_total`。**
正确认识：源码定义 counter `vllm:num_preemptions`（`loggers.py:753`，曝光为 `vllm:num_preemptions_total`）与直方图 `vllm:request_num_preemptions`（`:1025`）。混淆两者会把「次数计数器」和「每请求抢占分布」当成一个指标。

**错误直觉：`llm.get_metrics()` 中看到的 `vllm:prefix_cache_queries` 与 `/metrics` 里的 `vllm:prefix_cache_queries_total` 是两个不同计数器。**
正确认识：这是同名 counter 在不同暴露层的写法差异（`/metrics` 给 counter 追加 `_total`）；对 PromQL 与脚本断言要按实际名称查询。

**错误直觉：CPU 上 block size 默认是 64。**
正确认识：`CacheConfig.DEFAULT_BLOCK_SIZE` 在 `vllm/config/cache.py:185` 是 64，但 CPU 平台 `vllm/platforms/cpu.py:575` 会改成 128。本机实测 `block_size=128`，因此 128 token 以下的 prompt 不会产生完整 block 的前缀缓存观察。

**错误直觉：日志里 `Prefix cache hit rate` 是自进程启动以来的总命中率。**
正确认识：`CachingMetrics` 是最近请求滑动窗口（默认 1000 请求）；前缀统计按 token 计。实测 128/324≈39.5% 是两次请求窗口的 token 命中率，不是请求命中率，也不是无限历史平均。

**错误直觉：关闭统计日志不会影响其他指标。**
正确认识：`cli_args.py:600-606` 明确要求 `--enable-per-request-metrics` 不能与 `--disable-log-stats` 同时使用；本机实测触发 `ValueError`。统计采集是多个观测能力的前置条件。

## 进阶：再往深一层

### 为什么直方图比平均值更有用

延迟分布常是长尾的：一个 p99 很高的系统，平均值可能仍然看起来正常。`time_to_first_token_seconds` 与 `inter_token_latency_seconds` 使用直方图，而不是单一 gauge，正是为了保留分位数信息。

`loggers.py:845-855` 附近为 TTFT、ITL 与 per-request preemption 构造 bucket。实际桶边界取决于 vLLM 的默认配置与自定义 histogram buckets。用 `histogram_quantile` 时要注意：

- 需要聚合 `_bucket` 系列并保留 `le`；
- 桶边界外推有误差；
- 没有流量时不要从零计数计算假分位数。

### `request_time_per_output_token_seconds` 与 ITL 的区别

`inter_token_latency_seconds` 是相邻 token 之间的间隔样本；`request_time_per_output_token_seconds` 是每个请求结束时的每输出 token 平均时间。前者用于观察 decode 步间抖动，后者更接近用户感知的生成速度。

从 `/metrics` 实测可以看到：

- 8 个输出 token 的请求产生 7 个 inter-token 样本（`count=7`）；
- `request_time_per_output_token_seconds` 按请求计一次（`count=1`）。

分母不同，不能把两个指标的 `_sum / _count` 直接当成同一统计量比较。

## 动手练习

### 练习 1：手动算一次命中率与 token 来源

已知 CPU 环境 `block_size=128`，prompt 长度 300 token，连续相同 prompt 跑两遍，假设两遍都完整写入一个 block 的缓存且第二遍命中 256 token。请计算：

- 两次 `prefix_cache_queries` 总量；
- 第二次 `cached_tokens` 与 `cache_creation_tokens`；
- 总命中率；
- `prompt_tokens_by_source` 的 `local_compute` 与 `local_cache_hit`。

写完后运行类似 `27_metrics_run.py` 的脚本验证你的公式；注意把 max_model_len 调大或缩短 prompt，以满足设备上下文限制。

### 练习 2：故意改错——统计关闭与 per-request metrics 冲突

复现本章失败命令：

```bash
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/vllm serve facebook/opt-125m \
  --disable-log-stats --enable-per-request-metrics
```

记录退出码与完整异常消息，再在 `vllm/entrypoints/common/cli_args.py` 找到对应校验。然后写出两种修正方式中哪种符合「需要 per-request metrics」的目标，并说明另一种为什么只是掩盖冲突。

## 本章重点整理

- v0.35.0 没有 `EngineStats` 类；核心对象是 `CachingMetrics`、`SchedulerStats`、`RequestStateStats`、`FinishedRequestStats`、`IterationStats`。
- 指标名定义在 `vllm/v1/metrics/loggers.py`，`prometheus.py` 只管理 registry、多进程目录和注销/关闭。
- 日志统计行由 `LoggingStatLogger` 生成，空闲时用 debug 级别；默认统计间隔由 `VLLM_LOG_STATS_INTERVAL` 控制为 10 秒。
- `disable_log_stats=False` 才收集统计；`--enable-per-request-metrics` 与 `--disable-log-stats` 互斥，冲突时 `cli_args.py:600-606` 抛 `ValueError`。
- CPU 平台 `block_size=128`；本章 prompt 162 token，第一次创建 128 token 缓存，第二次命中 128 token；`128 / 324 ≈ 39.5%`。
- `/metrics` 中 counter 带 `_total`（如 `vllm:prefix_cache_queries_total`、`vllm:num_preemptions_total`、`vllm:request_success_total`）；`llm.get_metrics()` 快照不带 `_total`。
- 抢占相关有 counter `vllm:num_preemptions` 与直方图 `vllm:request_num_preemptions`；没有 `vllm:request_preemptions_total` 这个指标。
- `kv_cache_usage_perc` 的范围是 0 到 1（1 表示 100%），日志行乘 100 后显示百分数。
- TTFT、ITL、TPOT、E2E 各有定义与分母；8 个输出 token 对应 7 个 inter-token 样本，而每请求 TPOT 样本为 1。
- Prometheus/Grafana 抓取、查询与多进程目录管理、OTel 追踪在本章是 guided，本机没有运行完整监控栈。

## 自我检核

- [ ] 能否不看源码说出 `LoggingStatLogger` 与 `PrometheusStatLogger` 的分工，以及 `prometheus.py` 为什么没有指标名？
- [ ] 解释 `vllm:num_preemptions`、`vllm:num_preemptions_total`、`vllm:request_num_preemptions` 的关系与区别。
- [ ] 为什么 `llm.get_metrics()` 的 `vllm:prefix_cache_queries` 和 `/metrics` 的 `vllm:prefix_cache_queries_total` 是同一指标的不同文本形态？
- [ ] 能否从 162-token prompt、block size 128 推导出 196 / 128 / 324 / 39.5%？
- [ ] 日志中的 `Finished: 2`、`Running: 0`、`Prefix cache hit rate: 39.5%` 是否矛盾？为什么？
- [ ] `--enable-per-request-metrics` 为什么不能搭配 `--disable-log-stats`？

## 延伸阅读

1. **vLLM Metrics 设计文档**：读 `https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/metrics.md`。重点看 Metrics Overview（`:20`）、Metrics Collection（`:151`）、Interval Calculations（`:169`）、Scheduler Stats（`:184`）与 Engine Core Events（`:191`），能把本章的类名与时间戳公式对应到设计说明。前提：已了解 Ch 26 的 `RequestStateStats` 与单调时钟。
2. **vLLM 使用文档：Metrics**：读 `https://github.com/vllm-project/vllm/blob/v0.35.0/docs/usage/metrics.md`。它说明如何启用与访问 Prometheus 指标，适合把本章的 `/metrics` 样本接到实际抓取；前提：能运行 `vllm serve` 并开放仅本机的端口。
3. **Per-request metrics**：读 `https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/per_request_metrics.md`。它讲 `--enable-per-request-metrics` 与响应中的请求级指标字段；本章只验证了参数依赖，成功响应格式需按文档与自己的运行版本确认。前提：已理解 `RequestStateStats` 和统计开关。
4. **Prometheus 直方图实践**：读 `https://prometheus.io/docs/practices/histograms/`。它解释 bucket、`histogram_quantile`、平均值与分位数的区别；适合在写告警规则前阅读。前提：知道 counter、gauge 与直方图的基本概念。
5. **Prometheus + Grafana 示例**：读 `https://github.com/vllm-project/vllm/blob/v0.35.0/examples/observability/prometheus_grafana/README.md`。它给出本地演示栈的搭建方式，属于本章 guided 部分的延伸；前提：有 Docker 或能在本机运行 Prometheus/Grafana，不要在共享实验机上随意启动长期服务。
6. **OpenTelemetry 示例**：读 `https://github.com/vllm-project/vllm/blob/v0.35.0/examples/observability/opentelemetry/README.md`。如果要把指标扩展到单请求 span 链路，可结合 `ObservabilityConfig` 与 `SpanAttributes` 阅读；前提：准备 OTLP collector 环境。

→ [Ch 28 基准与调优旋钮](./28-benchmarking-and-tuning.md)
