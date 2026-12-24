# Ch 31 — 源码阅读路线

> **目标**：拿到 vLLM v0.35.0 源码后，能在 10 分钟内定位一个请求经过的三层入口、按问题类型找到对应文件与接口，并能用脚本和 `grep` 复核符号行号。

> **环境**：本章对照 vLLM v0.35.0（commit `4cc0dd4`）源码；本地克隆目录为 `.scratch/vllm-src-v0.35.0`，Python 3.14.4，`vllm 0.35.0+cpu`。所有 `file:line` 都以这个 tag 为准；换版本后行号会漂移。

## 为什么需要这个？

前面 30 章把 vLLM 的主要机制拆开讲完了：KV cache 怎么分页、连续批处理怎么调度、`ModelRunner` 怎么拼张量、Attention backend 怎么接内核、服务栈怎么把 HTTP 变成 `EngineCore` 的循环。但真打开源码目录时，你面对的是 3,745 个 Python 文件、约 148 万行 Python 代码；`vllm/v1` 一个有 500 个文件、约 20.9 万行。按字母序翻目录会迷路，按报错栈一层层跳又容易只见树木。

源码阅读需要的不是“从第一行读到第一万行”，而是一张可导航的地图：**先知道一个请求走哪三层，再知道某类问题落在哪个文件，最后知道接口之间的契约是什么。** 这张地图还能反过来用：读到某个 issue，能顺着数据流定位到该改哪一段，而不是从 150 万行里碰运气。

历史地看，V1 重写的一个目标就是让这张地图更直。V0 时代引擎、调度、worker、cache manager 的边界更缠绕；2025-01 的 V1 把请求状态、调度输出、模型执行和 KV 管理拆成更清晰的接口。V0 已经弃用（见 `docs/usage/v1_guide.md` 顶部公告），所以今天读源码，读 V1 这一条主线就够。

## 先建立直觉

把一次推理想成一家餐厅，**入口层是前台，EngineCore 是店长，Scheduler 是排班表，ModelRunner 是后厨，AttentionBackend 是灶台，KV cache 是冰箱。**

```
L1 入口层（前台）
  LLM.generate                             vllm/entrypoints/llm.py
  vllm serve → HTTP router → AsyncLLM       vllm/entrypoints/cli/serve.py
                                            vllm/entrypoints/openai/.../api_router.py
                                            vllm/v1/engine/async_llm.py
        │  请求变成 EngineCoreRequest / Request，交给 EngineCoreClient
        ▼
L2 引擎核心（店长 + 排班）
  EngineCore.step()                        vllm/v1/engine/core.py:710
        ├─ Scheduler.schedule()            vllm/v1/core/sched/scheduler.py:735
        │      └─ KVCacheManager.allocate_slots()
        │         BlockPool.get_new_blocks()
        │      → SchedulerOutput（谁做多少 token，用哪些 block）
        ├─ Executor.execute_model()        vllm/v1/executor/abstract.py:280
        │      └─ Worker → ModelRunner.prepare_inputs()
        │                  ModelRunner.execute_model()
        │                  AttentionBackend → model.forward() → Sampler
        │      → ModelRunnerOutput（采样出的 token、logprob 等）
        └─ Scheduler.update_from_output()  vllm/v1/core/sched/scheduler.py:2397
               → EngineCoreOutputs（增量 token、finish 状态、KV connector 事件）
        │
L2.5 输出层
  OutputProcessor → Detokenizer → HTTP SSE / RequestOutput
  vllm/v1/engine/output_processor.py:587
  vllm/v1/engine/detokenizer.py:76
```

注意两层边界：

- **调度器不执行模型**。`Scheduler.schedule()` 产出的是元数据 `SchedulerOutput`（`vllm/v1/core/sched/output.py:245`），描述“这一 step 每个请求处理多少 token、读写哪些 KV block”，不是 token 文本。
- **模型执行不决定下一个请求是谁**。`ModelRunner` 收到已经排好的 batch，准备输入张量并算 logits/采样；它把控制权交回 `Scheduler.update_from_output()`，由调度器决定请求继续 running、finish 还是回到 waiting。

理解这两条边界，后面按问题找文件时就不会把“为什么这个请求没被调度”查到采样器里，也不会把“为什么生成错 token”查到调度器里。

## 先拿到一份可检索的源码

课程仓库本身不放 vLLM 全量源码；`.scratch/` 是被 gitignore 的本地工作区。先确认你的源码副本和版本：

```bash
cd /data/Learning-with-Claude
git clone --depth 1 --branch v0.35.0 \
  https://github.com/vllm-project/vllm .scratch/vllm-src-v0.35.0

git -C .scratch/vllm-src-v0.35.0 rev-parse HEAD
git -C .scratch/vllm-src-v0.35.0 status --porcelain
```

本机已有克隆，核验结果（实测）：

```text
4cc0dd4cb95e7cbe783e2532778520cfda95b914
（status 输出为空，status_lines=0）
```

你机器上如果装的是 pip wheel，也可以用 `pip show` 找到 site-packages 里的 `.py` 文件：

```bash
.scratch/vllm-env/bin/pip show vllm | sed -n '1,10p'
```

```text
Name: vllm
Version: 0.35.0+cpu
Summary: A high-throughput and memory-efficient inference and serving engine for LLMs
Home-page: https://github.com/vllm-project/vllm
Author: vLLM Team
License-Expression: Apache-2.0
Location: /data/Learning-with-Claude/.scratch/vllm-env/lib/python3.14/site-packages
```

两个副本的用途不同：

| 副本 | 位置 | 适合做什么 | 不要做什么 |
|---|---|---|---|
| 源码克隆 | `.scratch/vllm-src-v0.35.0` | 全文检索、逐行阅读、看测试、做 patch | 直接把它当成当前 `import vllm` 的来源（除非设置 `PYTHONPATH` 或 editable 安装） |
| 安装 wheel | `site-packages/vllm` | 实际运行脚本时 import 的包 | 把它当上游源码改；下次装包/升级会被覆盖 |

> 如果你对 `LD_PRELOAD` / `TRITON_DEFAULT_BACKEND` 这些本机运行前置不熟，回看 [Ch 00 环境搭建与证据基线](./00-environment-setup.md) 的“vLLM 0.35.0 CPU wheel”一节。本章脚本只做静态分析，不启动引擎，不需要这些环境变量。

## 三层入口：从用户调用走到一个 step

### L1：离线 `LLM` 与服务入口

离线路径从 `vllm/entrypoints/llm.py:63` 的 `LLM` 开始；`LLM.generate` 在 `:442`，`enqueue` 在 `:508`，`chat` 在 `:641`。`LLM` 构造时会建一个 `LLMEngine`，之后每次 `generate` 把请求交给引擎并消费 `RequestOutput`。

服务路径则多几步：

```
vllm serve
  vllm/entrypoints/cli/serve.py:49  ServeSubcommand
    :55 cmd() → run_server(args)
  vllm/entrypoints/launchers/api_server/entry.py:164 run_server
    :179 run_server_worker → build_async_engine_client
  vllm/entrypoints/launchers/api_server/routers.py:12 register_api_routers
  vllm/entrypoints/openai/completion/api_router.py:52 create_completion
  vllm/entrypoints/openai/completion/serving.py:193 OpenAIServingCompletion.create_completion
  vllm/v1/engine/async_llm.py:753 AsyncLLM.generate
```

v0.35.0 里 `vllm.entrypoints.openai.api_server` 已被标记为 deprecated（`vllm/entrypoints/openai/api_server.py:24` 起的导入和告警），启动逻辑搬到了 `vllm/entrypoints/launchers/`。读源码时别继续沿着旧文档里的 `api_server.py` 找主流程，它是一个兼容 re-export。

LLM / AsyncLLM 的 `generate` 都会把文本、token 或 `EngineInput` 交给 `InputProcessor`（`vllm/v1/engine/input_processor.py:394 process_inputs`），校验长度、token 化、处理多模态缓存与结构化输出参数，最终得到 `Request` 对象交给 EngineCore。

### L2：EngineCore 与 EngineCoreClient

`EngineCoreClient`（`vllm/v1/engine/core_client.py:97`）决定引擎核心是在当前进程还是子进程里：

- `InprocClient`（`:399`）：同进程直接持有 `EngineCore`，适合调试。
- `SyncMPClient` / 异步多进程客户端：通过消息队列/ZMQ 与 EngineCore 进程通信；`make_client()` 在 `:112` 做选择。

`EngineCore`（`vllm/v1/engine/core.py:132`）的 `step()` 是主循环的心脏，`add_request` 在 `:561`。这段代码短，直接读一遍价值很高（源码依据 `vllm/v1/engine/core.py:710`，节选）：

```python
    def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
        """Schedule, execute, and make output."""
        if not self.scheduler.has_requests():
            return {}, False
        scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
        if scheduler_output.total_num_scheduled_tokens > 0:
            self.num_executed_steps += 1
        future = self.model_executor.execute_model(scheduler_output, non_block=True)
        grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
        with self.log_error_detail(scheduler_output):
            model_output = self._wait_for_output(future)
            if model_output is None:
                model_output = self.model_executor.sample_tokens(grammar_output)
        iteration_details = self._untimed_iteration_details(scheduler_output)
        self._process_aborts_queue()
        engine_core_outputs = self.scheduler.update_from_output(
            scheduler_output, model_output
        )
        self._attach_iteration_details(engine_core_outputs, iteration_details)
        self._attach_weight_version(engine_core_outputs)
        return engine_core_outputs, scheduler_output.total_num_scheduled_tokens > 0
```

这 20 行把控制流讲完了：

1. 调度器生成 `SchedulerOutput`。
2. Executor 异步提交模型执行，返回 future；同时可以处理 grammar bitmask。
3. 等待 `ModelRunnerOutput`；如果模型 runner 没有在同一次调用里采样（例如 async scheduling），再调用 `sample_tokens`。
4. 处理等待期间到达的 abort；把 model output 交回调度器更新请求状态。
5. 返回 `EngineCoreOutputs` 给前端，附带 iteration details 与权重版本。

`EngineCoreProc`（`vllm/v1/engine/core.py:1372`）在这个循环外套了消息循环、启动握手和健康检查；它不是新的调度逻辑，而是进程通信外壳。

### L3：Scheduler + ModelRunner 的分工

`SchedulerInterface`（`vllm/v1/core/sched/interface.py:38`）定义了调度器的契约，其中关键方法只有两个：

- `schedule(throttle_prefills=False) -> SchedulerOutput`（`:54`）
- `update_from_output(scheduler_output, model_runner_output) -> dict[int, EngineCoreOutputs]`（`:93`）

`Scheduler`（`vllm/v1/core/sched/scheduler.py:103`）实现这些接口。`schedule()` 在 `:735`，`_preempt_request()` 在 `:1877`，`update_from_output()` 在 `:2397`。需要留意 `schedule()` 开头的注释（源码依据 `vllm/v1/core/sched/scheduler.py:739-745`，中间省略两行）：

```python
        # There's no "decoding phase" nor "prefill phase" in the scheduler.
        # ...
        # num_tokens_with_spec =
        # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
        # At each step, the scheduler tries to assign tokens to the requests
        # so that each request's num_computed_tokens can catch up its
        # num_tokens_with_spec.
```

所以 V1 调度不是“两套队列、两种阶段”，而是统一的“计算进度追赶”：一个请求已算 `num_computed_tokens`，目标要算 `num_tokens_with_spec`；差多少，就尝试给它分配多少 token，受 `max_num_batched_tokens`、`max_num_seqs` 和 KV block 用量约束。

执行侧，`Executor`（`vllm/v1/executor/abstract.py:56`）负责把 `SchedulerOutput` 送到一个或多个 Worker。`MultiprocExecutor` 在 `vllm/v1/executor/multiproc_executor.py:150`，`execute_model` 在 `:431`；单进程场景是 `UniProcExecutor`（`vllm/v1/executor/uniproc_executor.py:51`）。

Worker 内部的 `ModelRunner` 因平台而异，这是本机 CPU 读者最容易踩的坑：

| 路径 | 文件/行号 | 说明 |
|---|---|---|
| GPU x86 通用 | `vllm/v1/worker/gpu/model_runner.py:209` | `GPUModelRunner`；`prepare_inputs` 在 `:1494`，`execute_model` 在 `:1865` |
| CPU x86（本机） | `vllm/v1/worker/cpu/model_runner.py:10` | `CPUModelRunner(GPUModelRunner)`，只有 16 行，继承 GPU runner 的 Python 逻辑 |
| CPU 非 x86 / 无 Triton | `vllm/v1/worker/cpu/standalone_model_runner.py:110` | `StandaloneCPUModelRunner`；`prepare_inputs` 在 `:783`，`execute_model` 在 `:996` |
| Worker 选择逻辑 | `vllm/v1/worker/cpu_worker.py:149` | `uses_standalone_cpu_model_runner()` 决定用哪条 CPU runner |

本机是 x86_64，所以运行 `vllm` 时走的是 `CPUModelRunner(GPUModelRunner)`；读 `cpu/model_runner.py` 看到只有 16 行不是缺失，而是继承。要读 `prepare_inputs` / `execute_model` 的真实实现，去 `gpu/model_runner.py`；只有非 x86 平台才看 `standalone_model_runner.py`。

## 按问题类型找文件

下面这张表是“报错/症状 → 第一批要打开的文件”。先打开表里的 1–2 个文件，再用 `grep` 顺藤摸瓜，比全目录搜索快得多。

| 你遇到的问题 | 先看这里（v0.35.0 路径与行号） | 找什么 | 关联章节 |
|---|---|---|---|
| 请求一直 waiting、不被调度 | `vllm/v1/core/sched/scheduler.py:735`、`interface.py:54`、`output.py:245` | `schedule()` 的 token budget、admission、队列顺序、`SchedulerOutput` | Ch 12/13/15 |
| 出现抢占、恢复后重算 | `scheduler.py:1877`（`_preempt_request`）、`:2397`（`update_from_output`） | `RequestStatus.PREEMPTED`、`num_computed_tokens=0`、`waiting.prepend_request` | Ch 14 |
| chunked prefill 行为异常、TTFT/ITL 抖动 | `vllm/config/scheduler.py:165`；`scheduler.py:735` 里的 `token_budget` | `enable_chunked_prefill`、`max_num_batched_tokens`、decode 优先策略 | Ch 13/28 |
| KV cache 不够、OOM、block 数不对 | `vllm/v1/core/kv_cache_manager.py:132`、`:428`；`block_pool.py:107`、`:681`、`:812` | `allocate_slots`、`get_computed_blocks`、free queue、`gpu_memory_utilization` | Ch 6/7/11/29 |
| 前缀缓存命中率低 / hash 不对 | `vllm/v1/core/kv_cache_utils.py:747`；`kv_cache_manager.py:315`；`vllm/config/cache.py:271` | `hash_block_tokens`、parent hash 链、`enable_prefix_caching` | Ch 8 |
| 模型前向输入 shape/positions/slot 错 | `gpu/model_runner.py:1494`（`prepare_inputs`）；`vllm/v1/attention/selector.py:111` | `input_batch` 字段、`positions`、`block_tables`、`slot_mapping`、attention metadata | Ch 9/18/19 |
| Attention kernel 选错 / 不支持某 dtype | `vllm/v1/attention/backend.py:57`、`:402`、`:603`；`selector.py:111` | `AttentionBackend` 能力校验、`CommonAttentionMetadata`、`AttentionMetadataBuilder` | Ch 9/20 |
| 采样结果不对、结构化输出不生效 | `vllm/v1/worker/gpu/sample/sampler.py:42`、`:275`；`worker/cpu/sampler.py:292`；`scheduler.py:2373` | `Sampler.sample`、`SamplingParams`、`get_grammar_bitmask`、logits processors | Ch 17/21 |
| 服务报错、HTTP 4xx/5xx、请求卡住 | `openai/completion/serving.py:193`；`vllm/v1/engine/input_processor.py:394`；`launchers/api_server/entry.py:164` | 请求校验、tokenize 失败、engine client 异常、SSE 生成器 | Ch 25/26/29 |
| 指标/日志不出现或数值异常 | `vllm/v1/metrics/loggers.py:542`（running）、`:634`（KV usage）、`:753`（preemptions）、`:945`（TTFT） | `LoggingStatLogger` / `PrometheusStatLogger`、`SchedulerStats` | Ch 27 |
| 配置参数没生效 | `vllm/config/scheduler.py`、`vllm/config/cache.py`、`vllm/engine/arg_utils.py:2283` | `EngineArgs.create_engine_config()`、参数默认值与校验 | Ch 11/28 |

表里没有“模型文件解析失败”的行？那类问题优先看 `vllm/model_executor/models/` 和 `vllm/model_executor/model_loader/`，以及 `vllm/model_executor/models/registry.py`（模型注册表）。本文的脚本也把 `ModelRegistry` 相关入口留作扩展练习。

## 关键接口 checklist

读 vLLM 源码最容易犯的错误，是打开一个 4,000 行的文件从第一行读。更有效的做法是：**先读接口，再读实现；先读契约，再看字段。** 下面五个接口按“请求在系统中流动的顺序”排列：

| 接口 | 定义位置（v0.35.0） | 它负责什么 | 它 **不关心** 什么 | 读完后应该能回答 |
|---|---|---|---|---|
| `SchedulerInterface` | `vllm/v1/core/sched/interface.py:38` | 每次 step 决定每个请求分配多少 token、分配哪些 KV block，并消化模型输出 | 模型层数、attention kernel、HTTP 协议 | `schedule()` 的返回值包含哪些字段？`update_from_output()` 如何决定 finish/preempt？ |
| KV cache 管理（`KVCacheManager` + `BlockPool`） | `kv_cache_manager.py:132`；`block_pool.py:107`；`kv_cache_utils.py:160` | logical block → physical block、引用计数、free queue、prefix hash 命中与回收 | 调度策略、token 采样、模型权重 | `allocate_slots()` 失败返回什么？一个请求的 block 何时能进入 prefix cache？ |
| `ModelRunner` | `gpu/model_runner.py:209`（CPU 继承或 standalone 见上表） | 把 `SchedulerOutput` 变成输入张量，执行模型前向/attention/采样，返回 `ModelRunnerOutput` | 请求排队、抢占决策、HTTP 状态码 | `prepare_inputs()` 产出哪些字段？`execute_model()` 在何时调用模型与 sampler？ |
| `AttentionBackend` | `vllm/v1/attention/backend.py:57`；metadata `:402`；builder `:603` | 声明支持哪些 dtype/head size/block size，构建 attention metadata，执行 attention impl | 调度与请求生命周期 | `AttentionMetadataBuilder.build()` 需要哪些输入？后端能力校验在哪个阶段失败？ |
| `Executor` | `vllm/v1/executor/abstract.py:56`；`multiproc_executor.py:150` | 把 `SchedulerOutput` 分发到一个/多个 worker，收集 `ModelRunnerOutput`，管理进程与分布式通信 | 具体 attention 算法、KV block 分配细节 | 单进程 vs 多进程执行器的边界在哪里？失败/健康检查如何上报？ |

配套但同样重要的两个接口：

- `EngineCoreClient`（`core_client.py:97`）：前端和 EngineCore 之间的进程/消息边界。看“请求为什么没进引擎”或“响应为什么没回来”时从这里切。
- `OutputProcessor`（`output_processor.py:587`）：把 `EngineCoreOutputs` 转成 `RequestOutput`，处理增量 token、stop string、streaming 与 detokenizer。

### 一条建议的阅读顺序

不要按目录读，按“一条请求的生命周期”读一遍：

1. `llm.py:442` / `async_llm.py:753`：入口如何产生 `Request`。
2. `core.py:710`：`step()` 的 5 个动作。
3. `sched/interface.py:38` 与 `scheduler.py:735`：调度契约与 token budget。
4. `kv_cache_manager.py:315` 与 `:428`：前缀查询与 block 分配。
5. `sched/output.py:245`：调度器到底交给 runner 什么。
6. `gpu/model_runner.py:1494` 与 `:1865`：输入张量怎么拼、模型怎么跑。
7. `attention/backend.py:57`、`selector.py:111`：attention 怎么被选中和调用。
8. `events` 回到 `scheduler.py:2397` 和 `output_processor.py:764`：输出怎么回前端。

读完第 1 轮会留下很多“细节没懂”；第 2 轮只读接口与字段，就能把 34 章的概念挂到具体对象上。

## 底层机制：静态索引脚本怎么工作

正文里写了那么多 `file:line`，如果只靠手打，版本一换就会写错。仓库里有两个可复核的工具，本章先看第一个：`ml/vllm/code/31_source_index.py`。它做三件事：

1. 用 `ast` 解析 `MANIFEST` 里的关键文件，打印顶层类/函数和指定方法的真实行号。
2. 统计 `vllm`、`vllm/v1`、`tests/v1` 的 Python 文件数与行数。
3. 用正则扫描 `vllm/v1` 下匹配 `def schedule(` / `def prepare_inputs(` 的符号，等价于 `grep -rn`，但额外打印 AST 目录。

运行（仓库根目录，实测）：

```bash
cd /data/Learning-with-Claude
.scratch/vllm-env/bin/python ml/vllm/code/31_source_index.py
```

输出节选（真实运行结果）：

```text
== 入口清单（ast 解析，行号来自当前源码）==
[定位] L1 离线入口        vllm/entrypoints/llm.py:948 lines
       class    LLM :63
       method   LLM.generate :442
       method   LLM.enqueue :508
       method   LLM.chat :641
[定位] L1 服务入口        vllm/entrypoints/cli/serve.py:430 lines
       class    ServeSubcommand :49
       method   ServeSubcommand.cmd :55
[定位] L2 引擎核心        vllm/v1/engine/core.py:3242 lines
       class    EngineCore :132
       method   EngineCore.add_request :561
       method   EngineCore.step :710
[定位] L3 调度实现        vllm/v1/core/sched/scheduler.py:4127 lines
       class    Scheduler :103
       method   Scheduler.schedule :735
       method   Scheduler._preempt_request :1877
       method   Scheduler.update_from_output :2397
[定位] L3 CPU Runner  vllm/v1/worker/cpu/model_runner.py:16 lines
       class    CPUModelRunner :10
...
== 目录规模 ==
vllm       files=3745 lines=1480301
vllm/v1    files= 500 lines= 209130
tests/v1   files= 641 lines= 310486
```

符号扫描部分节选：

```text
== 符号扫描 pattern='^\\s*(?:async\\s+)?def (?:schedule|prepare_inputs)\\(' roots=['vllm/v1'] ==
vllm/v1/core/sched/diffusion_scheduler.py:106: def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
vllm/v1/core/sched/interface.py:54: def schedule(self, throttle_prefills: bool = False) -> "SchedulerOutput":
vllm/v1/core/sched/scheduler.py:735: def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
vllm/v1/worker/cpu/model_states/default.py:86: def prepare_inputs(
vllm/v1/worker/cpu/model_states/encoder_decoder.py:98: def prepare_inputs(
...
vllm/v1/worker/gpu/model_runner.py:1494: def prepare_inputs(
...
matches=13
```

同一个查询也可以用 shell 直接跑（实测 `count=13`）：

```bash
cd .scratch/vllm-src-v0.35.0
grep -rn --include='*.py' -E 'def (schedule|prepare_inputs)\(' vllm/v1 | head -6
```

```text
vllm/v1/core/sched/scheduler.py:735:    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
vllm/v1/core/sched/interface.py:54:    def schedule(self, throttle_prefills: bool = False) -> "SchedulerOutput":
vllm/v1/core/sched/diffusion_scheduler.py:106: def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
vllm/v1/worker/cpu/model_states/encoder_only.py:115:    def prepare_inputs(
vllm/v1/worker/cpu/model_states/default.py:86: def prepare_inputs(
vllm/v1/worker/cpu/model_states/interface.py:164: def prepare_inputs(
```

脚本也包含一个故意传错路径的边界例子，用来确认它会失败而不是默默跑空：

```bash
.scratch/vllm-env/bin/python ml/vllm/code/31_source_index.py --src /tmp/no-such-vllm
```

```text
[error] 源码目录不存在: /tmp/no-such-vllm
先执行: git clone --depth 1 --branch v0.35.0 https://github.com/vllm-project/vllm .scratch/vllm-src-v0.35.0
exit=2
```

脚本不启动 vLLM，不加载 torch，运行时间在 1 秒内（本机实测约 0.6 秒），适合每次改完文档后重跑核对行号。

## 从 issue 反推改动点：5 步法

看到 GitHub issue 或自己遇到 bug 时，最危险的冲动是“先猜一个文件，改两行试试”。更可靠的做法是下面的 5 步，每一步都有可留下的证据：

1. **固定复现条件**。记录 vLLM 版本、commit、模型、关键参数（`max_model_len`、`max_num_batched_tokens`、`gpu_memory_utilization`、`enable_prefix_caching`、chunked prefill）、prompt 与输出长度、是否 streaming。本机请用能复现的最小配置（见 Ch 00/05），不要拿完整生产日志当唯一证据。
2. **从症状找到第一处“写下错误值”的代码**。错误消息通常有原文，直接 `grep -rn "错误消息片段" vllm/`；没有错误消息就用 `git log -S "字段名" -- vllm/v1` 找引入/修改该字段的 commit，再看 issue/PR 链接。源码里的注释（例如 `scheduler.py:739` 关于调度统一模型的注释、`scheduler.py:1880` 的 `_preempt_request` docstring）经常直接说明设计意图。
3. **沿数据流画最小路径**。把 issue 的症状落到五层之一：入口校验 → 调度决策 → KV 分配 → **runner 输入/模型前向** → 输出/采样。例如“请求被抢占后前缀缓存没命中”，路径是 `_preempt_request`（释放/保留 block）→ `BlockPool` 的 cached block 状态 → 下一 step 的 `get_computed_blocks()` → `hash_block_tokens()`，不是采样器。
4. **找最接近的现有测试**。先在 `tests/` 搜同一函数名、同类型请求、同一状态机。`tests/v1/core/test_scheduler.py` 的 `pytestmark = pytest.mark.cpu_test`（`:116`）说明它可以在 CPU 上跑；先从其中挑一个测试读它的 `create_scheduler()` / `create_requests()` 辅助，理解如何构造最小场景。此时才写一个在旧代码上失败的测试。
5. **最小改动 + 同阶验证**。改一个行为点后，至少跑相关单测、`python -m py_compile`，再看是否影响默认行为；如果改动涉及 scheduler 的默认策略或公共配置，先评估“所有默认用户是否都受影响”，并检查 docs/config 注释是否需要同步。没有验证证据的改动不算完成。

把第 5 步再展开一点：一个 issue 如果只是某个模型/后端/参数组合下的问题，优先把改动限制在该条件分支内；如果影响公共接口（例如 `SchedulerInterface` 增加方法），要同时改所有实现（`Scheduler`、`AsyncScheduler`、可能的 `DiffusionScheduler`）和对应测试。判断“影响面”的方法不是感觉，而是 `grep` 所有实现与调用点，并跑相关测试。

## 对比与取舍

**按问题找文件 vs 从入口通读**：通读适合第一次建立全局图，之后维护和修 bug 应按问题找文件。两者不是对立关系：先用本章的地图做一次“一条请求走到底”的通读，遇到新问题再按表查，效率比每次从头读高得多。

**源码克隆 vs pip wheel**：阅读 fork/PR 需要源码克隆；运行验证可以用 wheel 或 editable install。wheel 里 `.py` 与源码基本相同，但可能缺少 `_version.py`（本机源码树运行测试时出现过 `No module named 'vllm._version'` 的 warning）且没有源码树的 `tests/`。不要把两者混在同一个 `PYTHONPATH` 里调试，除非你明确知道哪个 `vllm` 会被先 import。

**脚本 AST 索引 vs `grep`**：`grep` 快、直接、适合临时查一行；AST 脚本能显示类/方法层级和准确行号，适合章节、文档、二次工具。两者都依赖版本；换到 v0.36+ 必须重跑并核对。

**接口优先 vs 实现优先**：接口优先能快速建立调用关系，但只看接口会错过“边界条件怎么处理”（例如 `allocate_slots()` 返回 `None`、`_preempt_request` 清空状态、prefix hash 的 parent 链）。正确的顺序是接口 → 实现里的失败路径 → 测试。

## 踩雷集锦

1. **错误直觉：“vLLM 源码就在 `site-packages`，我改两行就行。”**
   **正确认识**：`pip show vllm` 指向的是安装目录，wheel 里的扩展是编译好的二进制；直接改安装目录不仅可能被重装覆盖，也无法验证源码构建路径。学习/改动用 `.scratch/vllm-src-v0.35.0`，运行用 wheel，需要 conflated 时用 editable install（见 Ch 32）。

2. **错误直觉：“调度器里一定有 prefill 队列和 decode 队列两套代码。”**
   **正确认识**：V1 的注释明确写着 no “decoding phase” nor “prefill phase”（`vllm/v1/core/sched/scheduler.py:739-745`）；请求用 `num_computed_tokens` 与 `num_tokens_with_spec` 的差值统一描述，chunked prefill、prefix cache、speculative decoding 都落在这个统一模型里。找“为什么它先被调度”要看 token budget 与 waiting 顺序，不是找两个独立函数。

3. **错误直觉：“`Scheduler.schedule()` 返回这一 step 的 token ids。”**
   **正确认识**：它返回 `SchedulerOutput`（`vllm/v1/core/sched/output.py:245`），是元数据字典（请求 id → 分配 token 数、block ids、spec tokens 等）。真正的 token 由模型执行与采样产生，再由 `update_from_output()` 消化。

4. **错误直觉：“CPU 机器上直接读 `gpu/model_runner.py` 没意义，应该读 `cpu/model_runner.py`。”**
   **正确认识**：本机 x86 的 `CPUModelRunner` 只有 16 行（`vllm/v1/worker/cpu/model_runner.py:10`），继承自 `GPUModelRunner`；`prepare_inputs` 和 `execute_model` 的主要 Python 逻辑在 `vllm/v1/worker/gpu/model_runner.py:1494` 与 `:1865`。非 x86 才走 `StandaloneCPUModelRunner`（`cpu/standalone_model_runner.py:110`）。先看 `cpu_worker.py:149` 的选择逻辑，不要凭目录名猜。

5. **错误直觉：“`vllm serve` 的入口当然在 `vllm/entrypoints/openai/api_server.py`。”**
   **正确认识**：v0.35.0 里 `api_server.py` 已经是 deprecated 的兼容导出（`vllm/entrypoints/openai/api_server.py:24` 附近有告警），真正的启动链路在 `vllm/entrypoints/cli/serve.py:55` → `vllm/entrypoints/launchers/api_server/entry.py:164` → `routers.py:12`。版本更新后入口路径会迁移，遇到旧教程要以源码为准。

6. **错误直觉：“source tree 里 `vllm/v1` 有 500 个文件，阅读一次肯定要全部看完。”**
   **正确认识**：本机脚本统计的 500 个文件只是 v1 目录规模；核心主线在 `engine/core.py`、`core/sched/`、`core/kv_cache_*`、`executor/`、`worker/`、`attention/`、`sample/` 几组文件里。用“一条请求 + 接口契约”限制阅读范围，剩下的文件按问题再打开。

## 进阶：再往深一层

- **用 `git log -L` 理解设计演化**：例如 `git log -L 735,760:vllm/v1/core/sched/scheduler.py` 可看到 `schedule()` 注释和 token budget 逻辑的修改历史；遇到“为什么这里要 reset `num_computed_tokens`”时，比读当前代码更容易得到动机。
- **沿着类型定义读，而不是沿着实现读**：`SchedulerOutput`、`ModelRunnerOutput`、`EngineCoreOutputs`、`Request`、`KVCacheBlock` 这些 dataclass/NamedTuple 是跨模块的“合同”。把它们打印成字段表，再和调用方对照，能快速发现不一致。
- **读失败路径**：正常路径通常只有几行；价值更高的是 `allocate_slots()` 返回 `None`、`_preempt_request()` 的断言、`reset_prefix_cache()` 的锁、`Executor` 的 `check_health()`。每条失败路径都对应一个运维场景（Ch 29）。
- **把 CPU 当“无 GPU 的参照系”**：CPU runner 的 `prepare_inputs` / `execute_model` 和 GPU runner 共享大量 Python 逻辑；但 attention 后端、编译图、CUDA graph 是平台差异（Ch 20/24，GPU 段标 `guided`）。在 CPU 上读通控制流，再看 GPU 专属实现，理解成本更低。
- **生成自己的符号索引**：把本章 `MANIFEST` 扩成 YAML/JSON，每次升级版本时自动生成 README 的 appendix；或者用 `ast` 输出调用图（把函数调用/属性访问抽取成边），用来回答“谁调用了 `_preempt_request`”这类问题。

## 动手练习

1. 运行 `31_source_index.py`，把自己的关注点改成 `--pattern 'def (update_from_output|preempt)'`，观察 `scheduler.py` 和 `interface.py` 的匹配结果；再用 `grep -rn` 复核行号。
2. 打开 `vllm/v1/core/sched/scheduler.py:735` 到 `:1060`，用纸笔标出 `token_budget` 在哪些分支被扣减、`preempted_reqs` 在哪里出现。把结果和 Ch 13 的调度图对照。
3. 从 `vllm/v1/engine/core.py:710` 的 `step()` 出发，找出 `sample_tokens` 在什么条件下被调用（提示：看 `model_output is None` 和 `non_block`）。写下你的答案和依据行号。
4. 找一条你认为可能的调度 bug（例如“抢占后 prefix cache 未命中”），用 5 步法写出一份 10 行以内的定位计划：复现条件、搜索关键字、怀疑路径、现有测试、验证命令。不要改源码。
5. 运行一个失败边界：把 `31_source_index.py --src` 指向一个不存在的目录，记录退出码与错误文本；再思考为什么脚本要在找不到源码根时立即退出，而不是返回空索引。
6. 选一个你正在用的模型（不需要本机下载），查它在 `vllm/model_executor/models/` 里的模型类；在该文件里找 `forward` 和 `load_weights`，记录它如何与 `ModelRunner` 对接。

## 本章重点整理

- vLLM v0.35.0 源码阅读主线是三层：L1 入口（`LLM` / `vllm serve` / `AsyncLLM`）→ L2 `EngineCore.step()`（`Scheduler` + `Executor`）→ L3 `ModelRunner` / `AttentionBackend` / `Sampler`。
- 调度器输出的是 `SchedulerOutput` 元数据；模型输出由 `Scheduler.update_from_output()` 消化。两条边界决定你该去哪类文件找问题。
- 按问题找文件：调度看 `vllm/v1/core/sched/`；KV / prefix cache 看 `kv_cache_manager.py`、`block_pool.py`、`kv_cache_utils.py`；输入前向看 `worker/gpu/model_runner.py`（x86 CPU 继承它）；attention 看 `attention/backend.py` 与 `selector.py`；服务错误看 `entrypoints/` 与 `input_processor.py`。
- 源码克隆 `.scratch/vllm-src-v0.35.0` 与安装 wheel `site-packages/vllm` 是两套副本；`git rev-parse HEAD` 和 `pip show vllm` 是可重复的版本证据。
- 从 issue 反推改动点：固定复现 → 找报错/字段出处 → 画数据流 → 找相邻测试并先写失败用例 → 最小改动与同阶验证。
- 行号会漂移；本章脚本 `31_source_index.py` 用 AST 与正则复核符号，运行成本低于 1 秒，只做静态分析。

## 自我检核

- [ ] 不看笔记，能否用一张纸画出 L1 → L2 → L3 的调用链，并标出 `Scheduler.schedule()`、`ModelRunner.execute_model()`、`Scheduler.update_from_output()` 的位置？
- [ ] 如果线上出现“请求一直被抢占”，你会先打开哪三个文件、看哪些字段？为什么不会先看采样器？
- [ ] 解释 `SchedulerOutput` 和 `ModelRunnerOutput` 的职责差异；如果两者字段不匹配，应该在哪一侧查？
- [ ] 本机 CPU 的 `ModelRunner` 为什么指向 `gpu/model_runner.py`？`StandaloneCPUModelRunner` 在什么条件下才会被选中？
- [ ] 如果要在本地验证一个私有 fork 的源码，怎样确认 `import vllm` 实际加载的是哪个目录？请写出两条命令。
- [ ] 用一个 issue 演示 5 步法：每一步你产出了什么证据？哪一步最容易偷懒跳过？
- [ ] 为什么 `vllm.entrypoints.openai.api_server` 在本版本不是首选入口？v0.35.0 的 `vllm serve` 走哪条路径？
- [ ] 源码注释 `scheduler.py:739` 的“no decoding phase nor prefill phase”对理解 chunked prefill 和 speculative decoding 有什么帮助？
- [ ] 如果 `31_source_index.py` 输出某方法行号与你的记忆不符，应该相信哪一个？怎样复核？
- [ ] 选择一个你没接触过的模块，说明如何用接口、失败路径、现有测试三层来读它。

## 延伸阅读

1. **[vLLM v0.35.0 源码树（GitHub tag）](https://github.com/vllm-project/vllm/tree/v0.35.0)**
   - **读哪里**：从根目录进入 `vllm/v1/`，再按本章表读 `engine/core.py`、`core/sched/`、`core/kv_cache_manager.py`、`worker/gpu/model_runner.py`；把 tag 锁定为 v0.35.0。
   - **能学到什么**：真实行号、接口签名和实现细节，验证本章所有 `file:line`。
   - **前提知识**：Python 类/装饰器/异步基础；知道 `Request`、`SchedulerOutput` 的基本含义（Ch 04/13/18）。

2. **[vLLM 架构总览（v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/arch_overview.md)**
   - **读哪里**：`Architecture Overview` 与进程架构部分，对照本章 L1/L2 的进程边界和 `EngineCoreProc`。
   - **能学到什么**：为什么 EngineCore / API server / worker 要分进程，以及 `EngineCore` 主循环在整个系统中的位置。
   - **前提知识**：了解模型推理的基本流程（Ch 01/04）；不要求会写 ZMQ 服务。

3. **[vLLM V1 用户指南（v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/usage/v1_guide.md)**
   - **读哪里**：顶部的 V0 弃用公告、V1 行为差异、已知限制。
   - **能学到什么**：为什么现在只读 V1、哪些旧教程/旧开关已经过时；避免把历史 V0 当成现状。
   - **前提知识**：用过一次 `LLM.generate` 或 `vllm serve`（Ch 05/25）。

4. **[vLLM V1: A Major Upgrade to vLLM's Core Architecture（vLLM Blog, 2025-01-27）](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)**
   - **读哪里**：重写动机、模块化目标、性能与调度相关段落。
   - **能学到什么**：V1 为什么把调度/执行/KV 管理拆成当前这些接口，帮助理解源码布局的“为什么”。
   - **前提知识**：读过 Ch 03/04，知道 continuous batching 与 PagedAttention 的基本概念。

5. **[Issue #62484: Triton backend 与 CPU torch 的兼容问题](https://github.com/vllm-project/vllm/issues/62484)**
   - **读哪里**：issue 描述与复现/规避讨论，结合 Ch 00 的 `TRITON_DEFAULT_BACKEND=cpu` 设置。
   - **能学到什么**：一个真实的环境相关 bug 如何从报错追溯到 Triton/平台选择；同时练习“看 issue 反推代码路径”。
   - **前提知识**：在本机跑过 CPU `LLM` 或读过 Ch 00 的踩雷记录；了解 torch CPU wheel 与 CUDA 的区别。

→ [Ch 32 改动实战：从定位到提交](./32-contribution-workflow.md)
