# Ch 04 — vLLM V1 全景架构

> **目标**：在脑中建立一张从 `LLM(...)` 到 token 输出的完整对象与进程地图：哪个类负责入口、哪个进程跑调度、KV cache 归谁管、模型在哪个对象里前向、输出怎么回到调用方；并能对照 `vllm/v1/` 的目录说出一个功能大概落在哪里。

> **环境**：vLLM 0.35.0（V1 引擎，V0 已弃用），Linux x86_64，CPU 后端。本章的类位置来自本机 wheel 实测（`code/04_architecture_probe.py`），进程模型来自官方 `docs/design/arch_overview.md`（v0.35.0）。

## 为什么需要这个？

读 vLLM 源码最先遇到的困难不是某个函数难，而是**对象太多、层次太深**。一个 `llm.generate([...])` 调用串起：

- `LLM`（离线入口）→ `LLMEngine` → `EngineCoreClient` → 另一个进程里的 `EngineCore`；
- `EngineCore` 里的 `Scheduler`、`KVCacheManager`、`BlockPool`、`Executor`；
- `Executor` 拉到另一个进程（或本进程）里的 `Worker`，Worker 里才是 `ModelRunner`；
- `ModelRunner` 再把调度结果拼成 TMA 张量、调用 attention backend 和 sampler；
- 输出再一路反向穿过 `Scheduler.update_from_output` → `EngineCoreOutputs` → `OutputProcessor` → `Detokenizer` → `RequestOutput`。

不知道这张地图，读 Ch 13（Scheduler）时会在 `SchedulerOutput` 和 `ModelRunnerInput` 之间迷路；读 Ch 25（服务栈）时会以为 API server 直接调用模型。先有地图，后面每章只是往地图上填一个房间。

历史背景也有助于理解为什么是“多进程 + 多个对象”。vLLM 的 V0 引擎在 2024 年被大量使用，但功能越加越多之后，调度器、KV 管理、worker、sampler 的边界纠缠不清（官方 `docs/usage/v1_guide.md` 说 “the system grew increasingly complex ... introduced technical debt”）。2025 年 1 月 vLLM 发布 V1 重写（博客 *vLLM V1: A Major Upgrade to vLLM's Core Architecture*，2025-01-27），把核心系统重新分层，目标写得很直白：简单模块化、近零 CPU 开销、默认开启优化。到 0.35.0，`docs/usage/v1_guide.md` 顶部已经写明 **V0 已完全弃用**（RFC #18571）。所以本课只讲 V1，不花篇幅比较双引擎。

先建立一个直觉，再看真实的类清单。

## 先建立直觉

把 vLLM 想成一家流水线餐厅：

```
 顾客点单                 前台                    后厨调度                      厨师                   出餐
┌──────────┐      ┌─────────────────┐      ┌───────────────────┐      ┌────────────────┐      ┌──────────┐
│ HTTP 请求│─────►│ API Server 进程 │─────►│ EngineCore 进程   │─────►│ Worker 进程    │─────►│ SSE/JSON │
│ 或 LLM() │      │ (tokenize、校验)│ ZMQ  │ Scheduler         │ RPC  │ ModelRunner    │      │          │
└──────────┘      └─────────────────┘      │ KVCacheManager    │      │ Attention      │      └──────────┘
                                          │ BlockPool         │      │ Sampler        │
                                          │ Executor ─────────┼─────►│ (每 GPU 一个)  │
                                          └───────────────────┘      └────────────────┘
```

- **前台（API server / LLMEngine 所在进程）**只做“接单”：解析请求、tokenize、做参数校验、把 `EngineCoreRequest` 发给后厨、把后厨交回的 token 变成文字并流式送回。
- **后厨调度（EngineCore 进程）**是单向循环：看谁在等、谁能算（`Scheduler.schedule()`），把这一步要算的 token 名单交给 `Executor`，等厨师算完，再更新每个请求的状态（`Scheduler.update_from_output()`）。
- **厨师（Worker 进程，每人一口锅 = 一张 GPU；CPU 上是一个 Worker）**只负责“按单做菜”：ModelRunner 把调度结果拼成张量，跑一遍模型前向，采样出 token。
- **KV cache 的账本**（`KVCacheManager`/`BlockPool`）在 EngineCore 进程里，但**数据本身**在 Worker 持有的张量里（CPU 上是 host 内存里的 `torch.Tensor`，GPU 上是显存）。调度器改的是“账本”（哪块分给谁），Worker 改的是“数据”（往块里写 K/V）。这个“账本与数据分离”是后面理解 PagedAttention 的关键。

这个餐厅类比有两个边界要说清：

1. **不是异步消息队列**：EngineCore 与 Worker 是同步/半同步的 RPC + 共享内存/共享内存式传输，`execute_model(... non_block=True)` 返回 future，EngineCore 在同一轮里等它（见 `EngineCore.step` 源码）；不是 Kafka 那种完全解耦。
2. **CPU 后端没有“每 GPU 一个 worker”**：本机 `VLLM_ENABLE_V1_MULTIPROCESSING=1`（默认）时，CPU 平台把 executor 从 `uni` 改成 `mp`（`vllm/platforms/cpu.py:368-378`），于是仍然是 EngineCore 进程 + 1 个 CPU Worker 进程；只是 Worker 里的 `ModelRunner` 是 `CPUWorker` 包着的 `GPUModelRunner` 子类（Ch 18 会拆）。

## 入口层：三个门

vLLM 对外有三个主要入口，它们最终都通向同一个 EngineCore：

| 入口 | 代码位置 | 谁在用 | 特点 |
|---|---|---|---|
| `LLM`（离线） | `vllm/entrypoints/llm.py:63` | 脚本、评测 | 同步、批量 `generate`，内部用 `LLMEngine` |
| `vllm serve`（在线） | `vllm/entrypoints/cli/serve.py` → `vllm/entrypoints/openai/api_server.py` | 服务化部署 | OpenAI 兼容 HTTP，内部用 `AsyncLLM` |
| `vllm` 其它 CLI | `vllm/entrypoints/cli/main.py` | 运维、benchmark、collect-env | 子命令壳 |

`LLM` 不是“绕过引擎的简化版”。它在 `vllm/entrypoints/llm.py:406` 的 `from_engine_args` 里构造 `LLMEngine`（`vllm/v1/engine/llm_engine.py:54`），`LLMEngine` 再通过 `EngineCoreClient.make_client(...)`（`vllm/v1/engine/core_client.py:112`）拿到一个客户端对象。在线路径的 `AsyncLLM`（`vllm/v1/engine/async_llm.py:104`）是同一个后端的异步包装。

为什么离线也要走 EngineCore、而不是在 `LLM` 里直接调调度器和模型？因为离线 `LLM.generate` 往往批量喂几十个 prompt；让它和在线服务走同一套调度、KV 管理与多进程结构，代码只有一份，也避免了“离线路径和在线路径行为不一致”的经典坑。

## 进程模型：几口锅，几个调度员

`docs/design/arch_overview.md` 的 “V1 Process Architecture” 一节给出了一张进程计数表。设 `N` 张 GPU、`TP` 张量并行度、`DP` 数据并行度、`A` API server 数：

| 进程类型 | 数量 | 职责 |
|---|---|---|
| API Server | `A`（默认等于 DP） | HTTP、输入处理（tokenize/多模态）、流式返回；经 ZMQ 连着所有 EngineCore |
| EngineCore | `DP`（默认 1） | 调度、KV 管理、向 Worker 分发 |
| Worker | `N`（= DP × PP × TP） | 每个 GPU 一个；加载模型、前向、管理设备内存 |
| DP Coordinator | `DP > 1` 时 1 个 | 负载均衡与 DP 同步 |

文档的例子：单机 4 卡 `vllm serve -tp=4` → 1 API server + 1 EngineCore + 4 Worker = **6 个进程**。

本机（CPU、1 个 Worker）的实际运行日志里正好能看到三个 PID 家族：`MainProcess`（跑 `LLM`/API server 的进程）、`EngineCore`、`Worker`：

```text
(MainProcess pid=928672) INFO [startup.py:96] non-default args: {...}
(EngineCore pid=928973) INFO [core.py:156] Initializing a V1 LLM engine (v0.35.0) with config: ...
(Worker pid=929032) INFO [parallel_state.py:1981] world_size=1 rank=0 ... backend=gloo
(Worker pid=929032) INFO [model_runner.py:421] Loading model from scratch...
```

为什么要把 EngineCore 拆成独立进程？三个直接好处：

1. **GIL**：调度是 Python 代码，模型前向的 Python 侧也在 worker；拆进程后调度循环不会被前台 HTTP 请求的 Python 代码堵住，反之亦然。
2. **CPU 开销隔离**：V1 的一个设计目标是 “near-zero CPU overhead”（`docs/usage/v1_guide.md`）。把 EngineCore 的 busy loop 和 API server 的 FastAPI 事件循环分开，能减少线程竞争。
3. **多 DP 扩展**：每个 DP rank 一个 EngineCore，API server 与它们是多对多 ZMQ 拓扑；DP 改变进程数时前台不用重写。

代价是进程间通信与序列化开销，所以设计上要把每次 step 的传输压到最小（`EngineCoreOutputs`、`SchedulerOutput` 都是精心扁平化的数据结构，Ch 13/26 会拆）。

## 模块地图：从左到右读代码

现在把“餐厅”落到真实文件。下面这张表是 `vllm/` 源码的骨架（位置以 v0.35.0 为准）：

| 层 | 关键文件 | 关键对象 | 一句话职责 |
|---|---|---|---|
| 入口 | `vllm/entrypoints/llm.py` | `LLM` | 离线同步 API |
| 入口 | `vllm/entrypoints/openai/api_server.py` | FastAPI app | HTTP → 内部请求 |
| 前端引擎 | `vllm/v1/engine/llm_engine.py` | `LLMEngine` | 离线 step 循环、输出处理 |
| 前端引擎 | `vllm/v1/engine/async_llm.py` | `AsyncLLM` | 在线异步生成、流式 |
| 输入/输出 | `vllm/v1/engine/input_processor.py` | `InputProcessor` | 校验、tokenize、组装 `EngineCoreRequest` |
| 输入/输出 | `vllm/v1/engine/output_processor.py` | `OutputProcessor` / `RequestState` | 把 `EngineCoreOutputs` 变 `RequestOutput` |
| 输入/输出 | `vllm/v1/engine/detokenizer.py` | `BaseIncrementalDetokenizer` | 增量 detokenize（处理 UTF-8 边界） |
| 客户端 | `vllm/v1/engine/core_client.py` | `EngineCoreClient`、`MPClient`、`SyncMPClient`、`AsyncMPClient` | 发请求/收输出，ZMQ + 进程管理 |
| 核心进程 | `vllm/v1/engine/core.py` | `EngineCore` | `step()`：schedule → execute → update |
| 调度 | `vllm/v1/core/sched/scheduler.py` | `Scheduler` | 选请求、分预算、抢占、更新 |
| KV 账本 | `vllm/v1/core/kv_cache_manager.py` | `KVCacheManager` | 给请求分配/回收块、前缀缓存查询 |
| KV 账本 | `vllm/v1/core/block_pool.py` | `BlockPool` | 物理块池、引用计数、缓存与逐出 |
| 执行器 | `vllm/v1/executor/multiproc_executor.py` | `MultiprocExecutor` | 拉起 Worker 进程、分发 RPC |
| 执行器 | `vllm/v1/executor/uniproc_executor.py` | `UniProcExecutor` | 同进程执行（CPU 默认不用） |
| Worker | `vllm/v1/worker/cpu_worker.py` | `CPUWorker` | CPU 设备管理、内存估算、`determine_available_memory` |
| Worker | `vllm/v1/worker/gpu_worker.py` | `Worker` | GPU 设备管理、显存估算、GC |
| 模型执行 | `vllm/v1/worker/gpu/model_runner.py` | `GPUModelRunner` | 拼输入张量、跑前向、采样、输出 |
| Attention | `vllm/v1/attention/backend.py` | `AttentionBackend` / `AttentionMetadata` | attention 后端接口与元数据 |
| 采样 | `vllm/v1/worker/gpu/sample/sampler.py` | `Sampler` | logits 处理与采样（CPU 另有 `cpu/sampler.py`） |

一个反直觉的点：**`LLM` 与 `LLMEngine` 都在“前台”，但 `OutputProcessor` 在前台，`Scheduler.update_from_output` 在后厨**。也就是“这个请求结束了没有、该不该 stop”有两层处理：后厨先按 token 规则更新状态并决定 finish，前台再用 `OutputProcessor` 把 token 变成文本、检查 stop strings 并生成最终 `RequestOutput`。Ch 26 会沿着一个请求把这条线串起来。

## 一次 `generate` 的往返

把 Ch 00 脚本里的 `llm.generate(["Hello, my name is"], SamplingParams(max_tokens=8))` 拆成步骤：

```
LLM.generate (前台进程)
  │ 1. 把 prompt / SamplingParams 打包
  ▼
LLMEngine.add_request + LLMEngine.step 循环 (前台)
  │ 2. InputProcessor.process_inputs -> EngineCoreRequest
  ▼  EngineCoreClient.add_request (SyncMPClient)
  │ ZMQ / 管道
  ▼
EngineCore.add_request (后厨进程)        core.py:561
  │
  ▼
EngineCore.step (后厨)                    core.py:710
  ├─ scheduler.schedule()                 scheduler.py:735   ──► SchedulerOutput
  ├─ model_executor.execute_model(...)    non_block=True     ──► future
  ├─ scheduler.get_grammar_bitmask(...)   scheduler.py:2373
  ├─ model_executor.sample_tokens(...)    （若模型前向没直接采样）
  ├─ scheduler.update_from_output(...)    scheduler.py:2397  ──► EngineCoreOutputs
  └─ return (outputs, model_executed)
  │
  ▼  经 ZMQ 回到前台
LLMEngine.step (前台)
  ├─ output_processor.process_outputs(...) 输出 Processor
  └─ 检查 stop / 生成 RequestOutput
  │
  ▼
LLM.generate 返回 [RequestOutput]
```

`EngineCore.step` 的源码（`vllm/v1/engine/core.py:710-740`）值得对照着看：每轮它先问 `scheduler.has_requests()`，没有就 `return {}, False`；有就 `schedule()` → `execute_model(non_block=True)` → 处理 abort → `update_from_output()`。注意 `step()` 的 docstring 写的是 “Schedule, execute, and make output.”，真正把这三步粘在一起的只有二十来行，后面所有复杂度都藏在这四个对象里。

## 动手看一眼：不启动引擎也能定位类

读源码时，用 `inspect.getsourcefile` 给类“定位”比翻目录快。本课提供 [`code/04_architecture_probe.py`](./code/04_architecture_probe.py)，只 import 类、不启动引擎：

```bash
cd /data/Learning-with-Claude
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/04_architecture_probe.py
```

本机实测输出（节选，列宽略调）：

```text
vllm package root: /data/Learning-with-Claude/.scratch/vllm-env/lib/python3.14/site-packages/vllm
------------------------------------------------------------------------------
vllm.entrypoints.llm.LLM                          -> vllm/entrypoints/llm.py:63
vllm.v1.engine.llm_engine.LLMEngine                -> vllm/v1/engine/llm_engine.py:54
vllm.v1.engine.async_llm.AsyncLLM                  -> vllm/v1/engine/async_llm.py:104
vllm.v1.engine.core.EngineCore                     -> vllm/v1/engine/core.py:132
vllm.v1.engine.core_client.EngineCoreClient        -> vllm/v1/engine/core_client.py:97
vllm.v1.engine.core_client.MPClient                -> vllm/v1/engine/core_client.py:637
vllm.v1.engine.core_client.SyncMPClient            -> vllm/v1/engine/core_client.py:995
vllm.v1.engine.core_client.AsyncMPClient           -> vllm/v1/engine/core_client.py:1191
vllm.v1.core.sched.scheduler.Scheduler             -> vllm/v1/core/sched/scheduler.py:103
vllm.v1.core.kv_cache_manager.KVCacheManager       -> vllm/v1/core/kv_cache_manager.py:132
vllm.v1.core.block_pool.BlockPool                  -> vllm/v1/core/block_pool.py:107
vllm.v1.executor.abstract.Executor                 -> vllm/v1/executor/abstract.py:56
vllm.v1.executor.multiproc_executor.MultiprocExecutor -> vllm/v1/executor/multiproc_executor.py:150
vllm.v1.worker.worker_base.WorkerBase              -> vllm/v1/worker/worker_base.py:51
vllm.v1.worker.cpu_worker.CPUWorker                -> vllm/v1/worker/cpu_worker.py:32
vllm.v1.worker.gpu.model_runner.GPUModelRunner     -> vllm/v1/worker/gpu/model_runner.py:209
vllm.v1.engine.input_processor.InputProcessor      -> vllm/v1/engine/input_processor.py:54
vllm.v1.engine.output_processor.OutputProcessor    -> vllm/v1/engine/output_processor.py:587
vllm.v1.engine.detokenizer.BaseIncrementalDetokenizer -> vllm/v1/engine/detokenizer.py:115
```

拿着这张表再看混淆点：`EngineCore` 与 `LLMEngine` 名字只差一个词，但一个在后厨进程、一个在前台进程；`Executor` 是抽象类，具体用的是 `MultiprocExecutor`（本机）或 `UniProcExecutor`（`VLLM_ENABLE_V1_MULTIPROCESSING=0` 时）。每条 `file:line` 都可以直接在 `.scratch/vllm-src-v0.35.0/` 里打开核对（源码与 wheel 同版本）。


## 对象接力：同一个请求在不同层的名字

读源码时最容易被“每层换一个名字”搞晕。一次生成请求在链路上的主要形态如下（都在 v0.35.0 里）：

| 阶段 | 对象 | 定义位置 | 关键字段（挑几个） |
|---|---|---|---|
| 用户输入 | `prompt` / `SamplingParams` | `vllm/entrypoints/llm.py`、`vllm/sampling_params.py` | prompt、max_tokens、temperature |
| 前台 → 后厨 | `EngineCoreRequest` | `vllm/v1/engine/__init__.py:186` | request_id、prompt_token_ids、sampling_params、arrival_time |
| 调度器内的状态 | `Request` | `vllm/v1/request.py:63` | num_computed_tokens、block_ids、status、priority |
| 调度输出 | `SchedulerOutput` | `vllm/v1/core/sched/output.py:245` | scheduled_new_reqs、scheduled_cached_reqs、num_scheduled_tokens |
| Worker 输入 | `prepare_inputs` 产出的张量/元数据 | `vllm/v1/worker/gpu/model_runner.py:1494` | input_ids、positions、seq_lens、block_tables、slot_mapping |
| Worker 输出 | `ModelRunnerOutput` | `vllm/v1/outputs.py:274` | req_ids、sampled_token_ids、logprobs |
| 引擎输出 | `EngineCoreOutputs` | `vllm/v1/engine/__init__.py:354` | outputs（`EngineCoreOutput` 列表）、scheduler_stats |
| 前台输出 | `RequestOutput` | `vllm/outputs.py:137` | prompt、outputs（`CompletionOutput`）、finished |

把这张表横着读，就是一次请求的“换装路线”：

```
prompt ──► EngineCoreRequest ──► Request ──► SchedulerOutput ──► 张量输入
                                                             │
RequestOutput ◄── EngineCoreOutputs ◄── ModelRunnerOutput ◄──┘
```

为什么每一层都要换名字，而不是用一个 `Request` 贯穿？三个原因：

- **进程边界**：`EngineCoreRequest`/`EngineCoreOutputs` 要跨 ZMQ 传输，字段要扁平、可序列化；`Request` 是调度器内部的可变状态，不需要跨进程。
- **可测试性**：`SchedulerOutput` 是一个纯数据结构，Ch 13 的测试可以直接构造它，不必起模型；Ch 18 的 `prepare_inputs` 也能只拿 `SchedulerOutput` 做单测。
- **职责隔离**：`ModelRunnerOutput` 只有 token id 与 logprobs，`RequestOutput` 才有文本与 finish reason；文本转换在 `OutputProcessor`（前台）而不是 Worker 里做，避免 Worker 持有 tokenizer 的额外开销。

> 一个常见误解是把 `Request` 当成“用户的请求对象”。它其实是调度器的内部状态机：`Request` 的 `status` 在 `RequestStatus`（`vllm/v1/request.py:427`）里演化，`block_ids` 由 KV 管理器写入，用户从头到尾看不到它。

## 对比与取舍：为什么不是一个进程

| 方案 | 优点 | 缺点 | vLLM V1 的选择 |
|---|---|---|---|
| 单进程（API server 直接调度 + 前向） | 无 IPC，调试简单 | GIL 抖动、CPU 开销争抢、多卡难扩展、调度 busy loop 阻塞 HTTP | 只在 debug（`InprocClient`）用 |
| 多进程 + ZMQ（EngineCore 独立） | 调度与前向隔离、可多 DP、CPU 开销低 | 序列化/传输成本、进程生命周期管理复杂 | 默认方案（本课主线） |
| Ray 分布式执行器 | 天然跨节点 | 启动重、调试链路长 | 可选（`RayExecutorV2`，Ch 30 guided） |
| 多引擎单进程（V0 式） | 复用简单 | 模块耦合、优化难组合 | 已被 V1 替代 |

> 如果单看 `LLM` 离线场景，一个进程里干活似乎更省事。V1 仍坚持多进程，是因为它同时承担在线服务与多卡扩展；让离线/在线共享同一套进程模型，比维护两条执行路径更划算。

## 底层机制：`EngineCore.step` 里的“同步错觉”

上面说 EngineCore 与 Worker 是同步/半同步。看 `EngineCore.step` 的实际调用顺序（`vllm/v1/engine/core.py:710`）：

1. `scheduler_output = self.scheduler.schedule(...)` —— 只改账本，很快。
2. `future = self.model_executor.execute_model(scheduler_output, non_block=True)` —— 把任务发给 Worker（或同进程执行），立即返回 future。
3. `grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)` —— 在等 Worker 的同时算 grammar mask（如果开了 structured output）。
4. `model_output = self._wait_for_output(future)` —— 等 Worker 前向结果；如果模型前向没直接采样（`model_output is None`），再调 `sample_tokens(grammar_output)`。
5. `self._process_aborts_queue()` —— 处理前向期间到达的 abort。
6. `engine_core_outputs = self.scheduler.update_from_output(scheduler_output, model_output)` —— 更新每个请求的 token 计数/状态。

所以“调度 step”与“模型 step”其实有一次重叠：**在 GPU/CPU 跑前向的时候，EngineCore 可以处理 grammar，甚至处理请求入队/abort**。这也是为什么 V1 有 `step_with_batch_queue`（`core.py:772`）与异步调度（Ch 13/15 会看）——把“发送下一批”与“等待上一批输出”流水起来。

## 踩雷集锦

1. **错误直觉：`LLMEngine` 跑在 EngineCore 进程里。** 正确认识：`LLMEngine`/`AsyncLLM` 都是“前台客户端 + 输出处理”，真正跑调度的是 `EngineCore`（独立进程，`core.py:132`）。调试调度时看到两个进程栈，各读各的。
2. **错误直觉：`Scheduler` 管 KV cache 数据。** 正确认识：Scheduler 通过 `KVCacheManager` 改**账本**（哪些 block id 归谁），真正的 K/V 张量在 Worker 里，由 ModelRunner 的 `slot_mapping` 写入。
3. **错误直觉：`LLM` 是个同步函数，内部单线程。** 正确认识：`LLM` 启动时已经拉起 EngineCore 与 Worker 进程；`LLM.generate` 只是前台同步调用，后台有 busy 循环在跑。
4. **错误直觉：on CPU 就没有多进程。** 正确认识：`vllm/platforms/cpu.py:368-378` 在 `VLLM_ENABLE_V1_MULTIPROCESSING=1`（默认）时把 executor 改为 `mp`，本机日志有独立 `EngineCore` 与 `Worker` PID。
5. **错误直觉：看架构文档的 `A + DP + N` 就能算出任意部署的进程数。** 正确认识：那是 GPU 服务部署公式（文档明确写 `N = DP × PP × TP`、`A` 默认等于 DP）；CPU 或 `VLLM_ENABLE_V1_MULTIPROCESSING=0` 时拓扑不同，要按实际日志/平台代码判断。

## 进阶：再往深一层

- **客户端多态**：`EngineCoreClient.make_client`（`core_client.py:112`）按 `multiprocess_mode` 与 `asyncio_mode` 选实现：离线同步 → `SyncMPClient`；在线 → `AsyncMPClient`；同进程调试 → `InprocClient`。三个实现暴露同一套 `add_request`/`get_output`/`abort_requests` 接口。
- **DP 下的客户端**：`DPAsyncMPClient`/`DPLBAsyncMPClient`（`core_client.py:1557`/`:1796`）在多 DP rank 间做路由与负载均衡；`vllm/v1/engine/coordinator.py` 是 DP coordinator 进程的入口（Ch 22/30）。
- **`VLLM_ENABLE_V1_MULTIPROCESSING=0` 的边界**：CPU 平台代码说明 UniProc 不支持（“OMP requires the MP executor to function correctly, UniProc is not supported”，`platforms/cpu.py:371-374`），所以 CPU 上不能简单关多进程；GPU 调试时可考虑。
- **渲染层（renderer）**：0.35.0 的 `EngineCoreClient.make_client` 带 `renderer` 参数（`core_client.py:118`），在线 API server 在 fork EngineCore 后再启动多模态 warmup；这是 0.32+ 的新分层，Ch 25 细看。

## 动手练习

1. 跑 `code/04_architecture_probe.py`，把 19 个类的位置抄成一张自己的表；对每个类，在 `.scratch/vllm-src-v0.35.0/` 里用 `grep -n "^class "` 核对一次。
2. 修改探测脚本，加上 `vllm.v1.core.sched.interface.SchedulerInterface`、`vllm.v1.worker.gpu.sample.sampler.Sampler`、`vllm.entrypoints.openai.api_server`，看它们分别落在哪个文件。
3. 打开 `vllm/v1/engine/core.py`，从 `step` 开始追 `scheduler.schedule` 与 `scheduler.update_from_output` 各做什么（不用全读懂，标出调用行号）。
4. 画出你自己的“请求路径图”：从 `LLM.generate` 的一个 prompt 到 `RequestOutput.text`，标出至少 6 个对象和 2 个进程边界。
5. 思考：如果把 `Scheduler` 也放进 Worker 进程（取消 EngineCore），会破坏哪三个性质？（提示：多 DP、GIL、GPU 前向期间的空闲时间）

## 本章重点整理

- vLLM 0.35.0 只有 V1 引擎；入口 `LLM`/`vllm serve` → 前台 `LLMEngine`/`AsyncLLM` → `EngineCoreClient` → 后厨 `EngineCore` → `Scheduler` + `KVCacheManager` + `Executor` → Worker 里的 `ModelRunner`。
- 进程计数（GPU 部署）：API server `A`（默认 DP）+ EngineCore `DP` + Worker `N = DP × PP × TP`，`DP > 1` 再加 1 个 DP coordinator；本机 CPU 是 MainProcess + EngineCore + Worker。
- “账本与数据分离”：EngineCore 里的 `KVCacheManager`/`BlockPool` 记账，Worker 里的 `slot_mapping`/block table 写 K/V 数据。
- `EngineCore.step`（`core.py:710`）五步：`schedule` → `execute_model(non_block=True)` → grammar → 等输出/采样 → `update_from_output`。

## 自我检核

- [ ] 不看笔记，能否说出一个 `LLM.generate` 请求经过的 3 个进程（或 2 个进程 + 客户端）与至少 8 个类？
- [ ] 为什么 Scheduler 不能和 ModelRunner 放在同一把锁里？用 V1 的进程结构解释。
- [ ] `EngineCore.step` 里哪一步是“等待”，等待期间 EngineCore 还能做什么？
- [ ] 给定 `DP=2, PP=1, TP=4`，按架构文档公式算出 API server（默认）、EngineCore、Worker、DP Coordinator 各几个进程？
- [ ] 面试式问题：如果要定位“请求为什么没被调度”，你会先看 EngineCore 的哪个方法、哪两个对象？

## 延伸阅读

- **[vLLM v0.35.0 — Architecture Overview](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/arch_overview.md)**
  - **读哪里**：`Entrypoints`、`V1 Process Architecture`、`Process Count Summary` 三节；本章进程计数表的原始出处。
  - **能学到什么 / 关联**：官方对入口与进程职责的定义，以及 `A + DP + N (+1)` 公式；读完再对照本章“账本 vs 数据”的说法，确认没有把 Scheduler 与 Worker 的职责搞混。
  - **前提**：知道进程、ZMQ 是什么；读过本章的餐厅类比。
- **[vLLM v0.35.0 — V1 User Guide](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/usage/v1_guide.md)**
  - **读哪里**：顶部 V0 弃用公告与 “Differences from V0”（Chunked Prefill、CUDA Graphs、logprobs 语义）。
  - **能学到什么 / 关联**：解释为什么本课只讲 V1；也给出后面 Ch 12/17/24 会碰到的行为差异。
  - **前提**：读过 Ch 00 的环境基线；知道 V0/V1 是引擎版本而非 API 版本。
- **[vLLM V1: A Major Upgrade to vLLM's Core Architecture](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)** — vLLM 团队（2025-01-27）
  - **读哪里**：开头“Why V1”与架构对比图；重点看模块化目标与 CPU 开销的论述。
  - **能学到什么 / 关联**：本章“为什么拆进程”“为什么要统一调度与 KV 管理”的背景；写设计文档或面试答题时可以直接引用其动机。
  - **前提**：了解 V0 大致长什么样（或只需知道它已被取代）。
- **[vLLM RFC #18571 — V0 Engine deprecation](https://github.com/vllm-project/vllm/issues/18571)**
  - **读哪里**：开头的 deprecation 时间线与“迁移路径”评论；不需要逐条读评论。
  - **能学到什么 / 关联**：确认“0.35.0 里没有 V0 引擎”的权威依据；避免在面试或 issue 里把 V0 的行为当现状。
  - **前提**：读过 V1 guide 顶部公告。
- **[vLLM v0.35.0 — `vllm/v1/engine/core.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core.py)**
  - **读哪里**：`EngineCore.__init__`（约 135 行）、`step`（约 710 行）、`step_with_batch_queue`（约 772 行）。
  - **能学到什么 / 关联**：把本章“五步往返”对照到真实代码；注意 `non_block=True` 与 `_wait_for_output` 的组合。
  - **前提**：装有本机 `.scratch/vllm-env`，能跑 `code/04_architecture_probe.py`。

地图已经铺开。下一章先不急着钻内部，而是站在用户角度把 vLLM 跑一遍：加载、生成、看日志，把 Ch 00 的环境基线变成对“一个真实请求发生了什么”的第一次体感。

→ [Ch 05 跑通第一条生成链路](./05-first-generation.md)
