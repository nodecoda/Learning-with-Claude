# Ch 26 — 请求全链路追踪

> **目标**：沿着一条生成请求穿过 HTTP、输入处理、`AsyncLLM`、`EngineCore`、调度器、输出处理与 detokenizer，学会用 `request_id`、`RequestState` 和时间戳把整条链路串起来。

> **环境**：vLLM `0.35.0+cpu`、`facebook/opt-125m`、CPU 后端、`enforce_eager=True`、`max_model_len=256`、`gpu_memory_utilization=0.4`。离线实验打开 `disable_log_stats=False`，以便 `RequestOutput.metrics` 非空。

## 为什么需要这个？

模型能生成文字，只能说明最短路径跑通了。真实服务中的一次请求会跨越多种对象：

- HTTP 层的请求体与响应体；
- API Serving 层的模板渲染与采样参数；
- 异步引擎层的请求注册、流式队列与取消；
- 引擎核心层的排队、调度、prefill、decode、采样；
- 输出处理层的增量 token 拼装与 detokenize；
- 最后才是 JSON 或 SSE 响应。

没有统一追踪时，同一个故障现象会有很多互不相干的猜测：「首 token 慢」可能是排队久，也可能是 prompt 很长导致 prefill 久，还可能是模板渲染或网络层迟迟没有写出；「输出少一个 token」可能是停止条件、detokenizer 缓冲，也可能是流式增量语义理解错。

追踪的目标不是给每条日志加一堆装饰，而是回答四个可验证的问题：

1. 这条请求在每一层叫什么名字？
2. 它何时被接收、入队、调度、产出首 token、产出末 token？
3. 每一层的增量数据如何被累积成最终输出？
4. 请求完成后，哪些状态还存在，哪些已经被清理？

如果只会搜 `request_id` 却不知道 ID 会变形，或者不知道 `RequestOutput` 在流式与非流式下的差别，日志会出现「看起来有两条请求」或「后半段查不到」的假象。这一章用真实离线运行与源码锚点把这些边界钉死。

## 先建立直觉

先看一条短生成的时间轴。离线实验用 `RequestOutputKind.DELTA`，所以每一步只返回该步新增的 token：

```text
HTTP / add_request
   │
   ├─ 分配 external request id：ch26-trace-001
   ├─ 分配 internal request id：ch26-trace-001-<8位hex>
   ├─ tokenize prompt：6 个 token
   ├─ OutputProcessor 建立 RequestState
   │
   ▼
第一次 step：预填充 / 产生 no-output 或首输出
   │
   ├─ Scheduler 给请求分配 KV block
   ├─ ModelRunner 前向 + Sampler 采样
   ├─ Scheduler.update_from_output 生成 EngineCoreOutput
   │
   ▼
每步输出一个增量 token
   │
   ├─ AsyncLLM output handler 收到 EngineCoreOutputs
   ├─ OutputProcessor 更新 RequestState 和 detokenizer
   ├─ 生成 RequestOutput（request_id 使用 external id）
   │
   ▼
最后一步 finished=True
   ├─ 完成统计写入 RequestOutput.metrics
   ├─ OutputProcessor 删除 RequestState
   └─ 上层看到 request_states 为空，再查该 key 会 KeyError
```

时间轴上有两套容易混淆的东西：

- **ID 边界**：外部请求 ID、引擎内部请求 ID、OpenAI completion 响应 ID；
- **时间边界**：前端 wall-clock 接收时间与引擎单调时钟时间戳。

理解这两个边界，后面的实测输出就不会显得「数字对不上」。

关键对象可以先记成一句话：

```text
EngineCoreRequest：跨进程送进引擎的请求
EngineCoreOutput：引擎每一步吐出的增量结果
RequestState：输出处理器维护的每请求状态
RequestOutput：暴露给异步/离线调用者的累积或增量结果
```

## 先走一遍源码主链

从 HTTP 到输出，主链可以按职责拆解：

| 阶段 | 入口 | 主要职责 |
| --- | --- | --- |
| HTTP 路由 | `vllm/entrypoints/openai/completion/api_router.py:38` | 注册 `POST /v1/completions`，选择流式或非流式响应 |
| 协议适配 | `vllm/entrypoints/openai/completion/serving.py:135`、`:193` | 校验字段、构造引擎请求、调用生成器、拼装响应 |
| 异步引擎 | `vllm/v1/engine/async_llm.py:104`、`:424`、`:753` | 注册请求、调用客户端、异步产出 `RequestOutput` |
| 进程间通信 | `vllm/v1/engine/core_client.py:1191` | 用 ZMQ 发送 `EngineCoreRequest`、接收 `EngineCoreOutputs` |
| 输入处理 | `vllm/v1/engine/input_processor.py:394` `process_inputs` | tokenize、分配内部 ID、构造 `EngineCoreRequest` |
| 引擎核心 | `vllm/v1/engine/core.py:561` `add_request`、`:710` `step` | 把请求交给调度器，执行一步并汇总输出 |
| 调度器 | `vllm/v1/core/sched/scheduler.py:2397` `update_from_output` | 从采样结果更新请求状态、决定完成并构造输出 |
| 输出处理 | `vllm/v1/engine/output_processor.py:764` `process_outputs` | 管理 `RequestState`、更新 detokenizer、生成 `RequestOutput` |
| detokenizer | `vllm/v1/engine/detokenizer.py:76` | 把新 token 增量解码为文本片段 |
| 响应编码 | `completion/api_router.py:76` | 流式写 `text/event-stream` 或返回 JSON |

注意这张表不是「每一列各干各的」。同一阶段的误差来源不同：

- `input_processor.py:394` 的 `process_inputs` 决定 prompt token 数与内部请求 ID；
- `core.py:710` 的 `step` 决定一次调度周期；
- `scheduler.py:2397` 的 `update_from_output` 决定哪些 token 属于哪个请求、什么时候 finish；
- `output_processor.py:764` 决定增量如何变成文本，以及何时删除状态。

### 输入端：`InputProcessor.process_inputs`

`vllm/v1/engine/input_processor.py:54` 定义 `InputProcessor`，`:394` 是 `process_inputs`。它处理的不只是 tokenizer：

- 把 prompt 转成 token id；
- 处理多模态占位与缓存相关信息；
- 调用 `:375` 附近的 `assign_request_id` 生成内部 ID；
- 组装 `EngineCoreRequest`，其中包含外部 ID、prompt token ids、采样参数、优先级与追踪头等。

在实验输出中，外部 ID 是 `ch26-trace-001`，内部 ID 是 `ch26-trace-001-858632bc`。`:433` 附近还会发出警告：直接把 raw prompt 传给 `InputProcessor` 已弃用，未来应传 `Renderer.render_cmpl()` 或 `Renderer.render_chat()` 的结果。这不是本章实验失败，而是 v0.35.0 的迁移提示，正好证明请求确实经过了真实输入处理路径。

### 引擎侧：`EngineCore.add_request` 与 `step`

`vllm/v1/engine/core.py:132` 定义 `EngineCore`。`:561` 的 `add_request` 把请求登记进调度器的等待结构；`:710` 的 `step` 执行一次：

1. 调度器选出本轮运行的请求；
2. 构造批处理输入；
3. 调用模型执行与采样；
4. 把采样结果交给调度器更新；
5. 汇总 `EngineCoreOutput`，附上调度统计与事件后交给客户端。

`vllm/v1/engine/__init__.py` 中几个关键结构体位置是：

- `:186` `EngineCoreRequest`
- `:259` `EngineCoreEventType`，包含入队、调度、抢占等事件类型
- `:286` `EngineCoreOutput`
- `:354` `EngineCoreOutputs`

调度器在 `scheduler.py:2397` 更新输出时，会构造 `EngineCoreOutput`，其中带有新 token、finish reason、preemption 信息等；输出处理层收到后再决定如何输出给调用者。

### 输出端：`OutputProcessor` 与 `RequestState`

`vllm/v1/engine/output_processor.py:185` 定义 `RequestState`，保存一个未完成请求的输出侧状态，例如：

- `external_req_id`：调用者看到的请求 ID；
- `prompt_len`：prompt 的 token 数；
- `detokenizer`：当前请求的增量 detokenizer；
- `stats`：收集中的请求统计；
- `is_prefilling`：当前是否仍处于预填充阶段；
- `stream_interval`：流式输出节流间隔。

`:699` 的 `add_request` 在输出处理器中创建状态，`:764` 的 `process_outputs` 处理每个 `EngineCoreOutputs`，`:378` 的 `make_request_output` 生成 `RequestOutput`，`:945` 的 `_finish_request` 删除状态。`vllm/v1/engine/detokenizer.py:76` 的 `IncrementalDetokenizer` 及 `:142` 的 `update` 负责把新 token 变成文本；本机实际运行到的子类是 `FastIncrementalDetokenizer`。

`vllm/outputs.py:137` 的 `RequestOutput` 是调用者最常接触的对象。至少关注这些字段：

- `request_id`：外部请求 ID；
- `prompt` 与 `prompt_token_ids`：原始 prompt 与 token；
- `outputs`：一次或多次 `CompletionOutput`，含 `text`、`token_ids`、`finish_reason`；
- `finished`：是否终止；
- `metrics`：请求级统计，打开统计时非空。

## 实测：用一个短生成打印整条链

配套脚本 `ml/vllm/code/26_request_trace.py` 走 offline `LLMEngine` 路径。这样可以直接访问 `add_request`、`step` 与 `output_processor`，不会把 HTTP 和 ZMQ 噪声混进来；它们的主链逻辑与在线路径共享。

核心代码节选如下，包含 main guard：

```python
llm = LLM(
    model="facebook/opt-125m",
    max_model_len=256,
    enforce_eager=True,
    gpu_memory_utilization=0.4,
    disable_log_stats=False,
)
engine = llm.llm_engine
external_id = "ch26-trace-001"
params = SamplingParams(
    temperature=0.0,
    max_tokens=8,
    output_kind=RequestOutputKind.DELTA,
)
internal_id = engine.add_request(external_id, "Hello, my name is", params)
state = engine.output_processor.request_states[internal_id]
while final is None or not final.finished:
    outputs = engine.step()
    # 收集 delta 文本与 RequestOutput
```

运行命令：

```bash
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/26_request_trace.py
```

本机真实输出节选如下。耗时数字来自共享机器，只表示这次运行的条件：

```text
load_seconds=51.4 (shared machine, example only)
external_request_id=ch26-trace-001
internal_request_id=ch26-trace-001-858632bc
state.external_req_id=ch26-trace-001
state.prompt_len=6
state.detokenizer_type=FastIncrementalDetokenizer
state.stats_is_none=False
request_states_keys=['ch26-trace-001-858632bc']
step=2 request_id=ch26-trace-001 delta_token_ids=[344] finished=False metrics_is_none=False
step=3 request_id=ch26-trace-001 delta_token_ids=[4] finished=False metrics_is_none=False
step=4 request_id=ch26-trace-001 delta_token_ids=[347] finished=False metrics_is_none=False
step=5 request_id=ch26-trace-001 delta_token_ids=[4] finished=False metrics_is_none=False
step=6 request_id=ch26-trace-001 delta_token_ids=[8] finished=False metrics_is_none=False
step=7 request_id=ch26-trace-001 delta_token_ids=[38] finished=False metrics_is_none=False
step=8 request_id=ch26-trace-001 delta_token_ids=[524] finished=False metrics_is_none=False
step=9 request_id=ch26-trace-001 delta_token_ids=[10] finished=True metrics_is_none=False
--- final RequestOutput ---
request_id=ch26-trace-001
prompt='Hello, my name is'
prompt_token_ids=[2, 31414, 6, 127, 766, 16]
last_delta_text=' a'
accumulated_delta_text=' J.C. and I am a'
finish_reason=length stop_reason=None
num_cached_tokens=0
num_cache_creation_tokens=0
--- RequestStateStats (monotonic timestamps) ---
arrival_time=1798127321.823276 queued_ts=98227.720285 scheduled_ts=98227.720307 first_token_ts=98227.876539 last_token_ts=98228.009977
num_generation_tokens=8 num_preemptions=0
queue_ms=0.022 prefill_ms=156.231 decode_ms=133.438 first_token_latency_ms=158.309
request_states_after_finish=[]
lookup_after_finish -> KeyError: 'ch26-trace-001-858632bc'
```

这段输出的解释比记住数字更重要。

### 1. 外部 ID 与内部 ID 同时存在

`internal_request_id` 保留了外部 ID 作为前缀，再追加 8 位随机十六进制。源码在 `vllm/v1/engine/input_processor.py:375` 附近：`assign_request_id` 用外部 ID 加随机后缀，避免同一外部 ID 重试或并发时碰撞。

`RequestState.external_req_id` 保存原始值，因此 `RequestOutput.request_id` 对外仍然显示 `ch26-trace-001`。这体现了一个层次化设计：**引擎内唯一性与 API 外部可见性分开**。

### 2. `step=2` 才出现第一个 token

`prompt_token_ids` 有 6 个 token。第一步 `engine.step()` 用于调度与预填充，输出列表可能为空，所以循环从第 2 次调用开始看到首个 token。不要把「循环次数」直接当作「生成 token 数」；在带 chunked prefill 与批处理的引擎中，一个 step 可能执行预填充而不产出 token，也可能产出多个请求的输出。

8 个增量 token id 依次是 `344, 4, 347, 4, 8, 38, 524, 10`。把它们交给同一个 detokenizer 累积后才得到 `' J.C. and I am a'`；最后一步的 `last_delta_text` 只是 `' a'`。这就是为什么只看最后一条流式 chunk 会误以为模型只生成了一个空格加字母。

### 3. `finished=True` 与 `finish_reason=length`

`max_tokens=8` 对应生成 8 个 token，最后一步因为长度上限结束，所以 `finish_reason=length`、`stop_reason=None`。第 9 步同时包含第 8 个 token 与 `finished=True`，上层只需在收到 `finished` 时关闭流，不需要额外等待一个空结束包。

### 4. `RequestState` 在完成后被删除

`output_processor.py:945` 的 `_finish_request` 执行 `self.request_states.pop(req_id)`。因此完成输出之后，`request_states_after_finish=[]`，再访问同一个 `internal_id` 得到真实异常：

```text
lookup_after_finish -> KeyError: 'ch26-trace-001-858632bc'
```

这是本章的故意错误示例：它提醒我们，**请求完成后再去输出处理器里查 `RequestState` 不是合法调试手段**。需要事后检查请求状态，应在 `finished=False` 时抓取，或从保存下来的 `RequestOutput` 与日志读取。

### 5. 时间字段不属于同一时钟域

`RequestStateStats` 在 `vllm/v1/metrics/stats.py:271` 定义。字段注释写得很清楚：

- `arrival_time` 是 engine frontend 的 wall-clock 时间；
- `queued_ts`、`scheduled_ts`、`first_token_ts`、`last_token_ts` 是 engine core 的 monotonic 时间。

实验里的 `arrival_time=1798127321.82` 与 `queued_ts=98227.72` 数值量级完全不同，不能直接相减。脚本只计算同一 clock 域内的区间：

```text
queue_ms  = (scheduled_ts - queued_ts) * 1000
prefill_ms = (first_token_ts - scheduled_ts) * 1000
decode_ms = (last_token_ts - first_token_ts) * 1000
```

本次实测分别是 `0.022 ms`、`156.231 ms`、`133.438 ms`。`first_token_latency` 则由 `IterationStats` 结合该步 `iteration_timestamp` 与 `arrival_time` 算出，源码在 `stats.py:530` 附近的 `_time_since` 与 `:596-640` 的事件处理。跨进程比较 monotonic 值没有意义，`docs/design/metrics.md:169` 也提醒了 monotonic 时钟的适用范围。

## 怎么用一个 `request_id` 在日志里串起来

离线实验能直接抓到对象，但在线服务的排障靠日志与响应头。先分清楚一次 HTTP 请求会产生哪些 ID。

### OpenAI 响应 ID 的形成

在 OpenAI serving 层，`vllm/entrypoints/serve/engine/serving.py:136` 的 `_base_request_id` 读取请求头 `X-Request-Id`；`:141` 附近从 `raw_request.headers.get("X-Request-Id")` 取值。如果客户端传入 `X-Request-Id: ch26-trace-001`，completion 响应体中的 `id` 会变成带前缀的形式，例如 `cmpl-ch26-trace-001`。

请求日志处理在 `vllm/entrypoints/serve/utils/request_logger.py:66`：它会把基础 ID 加上 prompt 序号，形成类似 `cmpl-ch26-trace-001-0` 的标识。随后 `AsyncLLM.add_request` 在 `vllm/v1/engine/async_llm.py:614` 记录 `Added request ...`，内部 InputProcessor 再追加随机后缀。

所以在一次在线请求中，看到的是三行不同但可关联的 ID：

```text
HTTP 请求头：        X-Request-Id: ch26-trace-001
响应体 id：           cmpl-ch26-trace-001
响应头：             x-request-id: ch26-trace-001
请求日志对象：        cmpl-ch26-trace-001-0
AsyncLLM 内部 id：   cmpl-ch26-trace-001-0-be678edb
```

### 实测：起服务抓一条带 ID 的请求

本机用 `facebook/opt-125m`、端口 `18000` 起过一次服务，参数包含：

```text
--enable-request-id-headers --enable-log-requests
```

并设置 `VLLM_LOG_STATS_INTERVAL=1` 让短实验也能看到周期统计行。客户端发送：

```bash
curl -sS http://127.0.0.1:18000/v1/completions \
  -H 'Authorization: Bearer local-key' \
  -H 'Content-Type: application/json' \
  -H 'X-Request-Id: ch26-trace-001' \
  -d '{"model":"facebook/opt-125m","prompt":"Hello, my name is","max_tokens":8,"temperature":0}'
```

响应的关键字段为：

```text
id: "cmpl-ch26-trace-001"
x-request-id: ch26-trace-001
```

服务日志中可读到的对应行（节选，省略时间与行号前缀）：

```text
Received request cmpl-ch26-trace-001-0: params: SamplingParams(... max_tokens=8 ...)
Added request cmpl-ch26-trace-001-0-be678edb.
```

这条链路里，搜索 `ch26-trace-001` 可以覆盖：

- 请求头与响应头；
- 响应体 ID 的前缀；
- 请求日志的 `cmpl-...-0`；
- `AsyncLLM` 的内部 ID `cmpl-...-0-<8hex>`。

若无法看到原始 `X-Request-Id`，响应体中的 `cmpl-<base>` 仍可以作为 base 去搜索；若日志开启了 prompt/输出记录，`request_logger.py` 同时会记录请求参数与输出，排障时能连起「客户端发了什么」与「服务返回了什么」。但保存 prompt 与生成内容涉及数据隐私，生产环境是否开启需要独立的数据治理决策，不能因为调试方便就默认长期开启。

### 容易搞错的匹配方式

- 不要拿 `ch26-trace-001` 去精确匹配 `AsyncLLM` 的内部请求 ID：内部多了 `cmpl-`、prompt 序号和 8 位后缀。
- 不要把响应头 `x-request-id` 与 JSON 的 `id` 当作同一个字符串：前者更接近客户端传入值，后者是 OpenAI 风格的 completion 标识。
- 不要把日志中的 `Received request` 与 `Added request` 视为重复请求：它们是同一请求在不同层的日志。
- 多 prompt 请求会有 `-0`、`-1` 等子请求，搜索时先定位基础 ID，再追子请求。

## 底层机制：从 `EngineCoreOutputs` 到文本

### `EngineCoreOutput` 与 `EngineCoreOutputs`

`vllm/v1/engine/__init__.py:286` 的 `EngineCoreOutput` 描述单个请求在一个 step 的结果；`:354` 的 `EngineCoreOutputs` 则打包一轮引擎输出，可能包含多个请求、调度器统计与时间戳。

这个分层有实际意义：

- 调度器按请求产出 `EngineCoreOutput`，因为一个请求可能完成、被抢占、带 grammar bitmask、带 logprob、带 speculative decoding 结果；
- 客户端按轮收发 `EngineCoreOutputs`，减少跨进程消息次数，并附带本轮调度统计。

AsyncLLM 输出循环在 `async_llm.py:903-978` 附近消费 `EngineCoreOutputs`，其中 `record` 与 logger manager 调用也在这一带（约 `:951-960`）。这使得指标记录与输出分发同处一个异步循环，后续 Ch 27 的日志周期与统计能对上。

### 增量解码：`FastIncrementalDetokenizer`

`vllm/v1/engine/detokenizer.py:76` 定义 `IncrementalDetokenizer`，`:96` 的 `from_new_request` 创建实例，`:142` 的 `update` 追加 token，`:207` 的 `get_next_output_text` 返回可用于本次输出的新文本片段。

本机状态打印出 `state.detokenizer_type=FastIncrementalDetokenizer`。这与离线输出的行为一致：

- 每步 token ids 是增量；
- 每步 `choice.text` 也是该步新产生的文本；
- 把所有 delta 文本拼接后才得到完整字符串。

增量 detokenizer 要处理 tokenizer 边界与多字节字符：一个完整字符可能由多个 token 或字节片段组成，不能假设「一个 token 恰好对应一个可见字符」。这也是服务端要维护 per-request detokenizer 状态的原因，不能把每个 token 独立解码后直接拼接。

### `RequestOutputKind.DELTA` 与流式响应

实验将 `SamplingParams.output_kind` 设为 `RequestOutputKind.DELTA`，因此每次 `RequestOutput.outputs[0].token_ids` 只含新增 token。实际服务中，非流式端点会在内部累积所有增量后回一次完整响应；SSE 端点则按 chunk 发送。

理解这一点的排障价值在于：

- 若客户端自己累加流式 chunk 时重复或漏字，先检查客户端是否正确拼接 delta；
- 若日志显示 `finish_reason=length` 但文本长度看起来不同，先核对 tokenizer 与 detokenizer，而不是直接怀疑 sampler；
- 若 `RequestOutput.metrics` 为 `None`，检查是否关闭了统计，或是否在未启用统计的路径上读取。

## OpenTelemetry 追踪：配置入口与未实测边界

除日志与指标外，vLLM 提供 OpenTelemetry（OTel，开放遥测）追踪钩子。

配置类在 `vllm/config/observability.py:22` 的 `ObservabilityConfig`：

- `:40` `otlp_traces_endpoint`：OTLP traces 导出地址；
- `:43` `collect_detailed_traces`：是否收集模型、worker 等细粒度追踪；
- `:158` 附近校验 endpoint，`collect_detailed_traces` 需要先设置 endpoint，否则报配置错误（`:223` 附近）。

语义属性定义在 `vllm/tracing/utils.py:15` 的 `SpanAttributes`，其中 `:31` 是 `GEN_AI_REQUEST_ID = "gen_ai.request.id"`。输出侧在 `vllm/v1/engine/output_processor.py:980` 附近调用 `extract_trace_context(engine_core_output.trace_headers)`，并在 `:991-1024` 附近把 TTFT、端到端时间、请求 ID、采样参数等写入 span 属性。`vllm/entrypoints/serve/engine/serving.py:42` 的 `_get_trace_headers` 负责从入站 HTTP 请求提取需要传播的 header。

一条 OTel span 通常能补齐日志缺失的层级关系：

```text
llm_request（含 request id、queue/prefill/decode 时长与采样参数）
  └─ 模型执行与 worker 细粒度子 span（开启 detailed traces 时）
```
本机没有部署 Jaeger、Tempo 或 OTLP collector，也没有运行 `examples/observability/opentelemetry/` 示例。因此上述 span 结构属于**源码与官方示例预期，未在本机实测**；实测过的只有日志与 `RequestOutput` 字段。要上机验证，可阅读 `docs/design/metrics.md:664` 的 Tracing 小节与 `https://github.com/vllm-project/vllm/blob/v0.35.0/examples/observability/opentelemetry/README.md`，再启动一个 OTLP 接收端。

## 对比与取舍

| 手段 | 能回答的问题 | 优点 | 局限 |
| --- | --- | --- | --- |
| `request_id` 日志 | 某请求在哪些层出现、何时报错 | 部署简单、可与现有日志系统整合 | 多 ID 变形，需要匹配规则；高并发下日志量大 |
| `RequestOutput` 字段 | 离线或客户端侧看到的结果与统计 | 直接验证输出、finish reason、metrics | 需要拿到输出对象；服务端外部只能看到响应 |
| `RequestState` 检查 | 完成前每请求的 detokenize/统计状态 | 贴近输出处理内部 | 完成后会被删除；不适合作为长期存储 |
| OTel traces | 分布式调用链与阶段耗时 | 层级清晰、可跨服务传播 | 需要 collector 与埋点基础设施；本章未实测 |
| Prometheus metrics | 聚合吞吐、队列、缓存、延迟分布 | 适合告警与大盘 | 聚合指标不携带单请求文本；Ch 27 展开 |

课程里推荐组合使用，而不是二选一：

- 单请求排障：先用请求 ID 串日志，再对照 `RequestOutput.metrics` 或 OTel 时间轴；
- 系统级异常：先看聚合指标确认是否普遍，再抽单请求日志；
- 性能优化：不要把某个请求的 `queue_ms` 当作全局队列平均；周期指标与请求分布更有统计意义。

## 踩雷集锦

**错误直觉：响应体的 `id`、`X-Request-Id` 和引擎内部 ID 是同一个东西。**
正确认识：OpenAI serving 层会加 `cmpl-` 等前缀，请求日志加 prompt 序号，`InputProcessor.assign_request_id` 再追加 8 位后缀。离线实测是 `ch26-trace-001` → `ch26-trace-001-858632bc`；在线实测还出现 `cmpl-ch26-trace-001-0` → `cmpl-ch26-trace-001-0-be678edb`。

**错误直觉：请求完成后还能从 `output_processor.request_states` 查到它的状态。**
正确认识：`output_processor.py:945` 的 `_finish_request` 会执行 `pop(req_id)`。本机实测完成后 `request_states=[]`，再查得到 `KeyError`。保留所需信息应在完成前抓取，或使用 `RequestOutput` 与日志。

**错误直觉：`arrival_time` 和 `queued_ts` 可以直接相减，得到排队时间。**
正确认识：`stats.py:271` 注释明确区分 wall-clock 与 monotonic 两个时钟域；本机数值一个是 Unix 时间量级，一个是进程运行秒数。排队时间必须用同一 clock 域的 `scheduled_ts - queued_ts` 计算。

**错误直觉：`step=2` 表示已经生成了 2 个 token。**
正确认识：step 是引擎迭代次数，不等于输出 token 数。预填充、chunked prefill 或批处理都会让计数与 token 数不同；本机第一次 step 没有输出，第 2 至 9 次 step 才产出 8 个 delta token。

**错误直觉：只要 log 里搜不到完整 ID，日志就没记录。**
正确认识：先找基础 ID 或 `cmpl-` 前缀，再对照 `Received request`、`Added request` 与内部后缀。日志是否开启请求参数记录也受 `--enable-log-requests` 控制，不开启时不会出现完整参数行。

**错误直觉：`requests` 的 raw prompt deprecation warning 是模型报错。**
正确认识：`input_processor.py:433` 附近的警告说明输入接口迁移方向，请求仍成功生成。把警告当失败会误判整条链路的健康状态。

**错误直觉：OpenTelemetry span 时间线与日志里算出的时间必然能逐项对上毫秒值。**
正确认识：两者采集点、时钟与时钟偏移可能不同；没有 OTel collector 的本机也没有近似的实测数据。应先按阶段事件对齐，再分析差异。

## 进阶：再往深一层

### 请求生命周期与输出处理器

`OutputProcessor` 承担了一个容易被低估的任务：请求什么时候从「进行中」变为「完成」，以及完成时如何保证输出不丢。

从 `ProcessOutputs` 的输入结构就能看出，它不只是把 token 转成文本：

- 需要按请求 ID 找到 `RequestState`；
- 需要判断这是首个输出还是后续输出，以决定 prefill/decode 分类；
- 需要维护 detokenizer 的增量文本；
- 需要记录 stop reason 与 finish reason；
- 需要在最后一轮把 `finished=True` 与 `metrics` 一起打包；
- 最后删除 `RequestState` 与外部 ID 映射，防止状态无限增长。

当你跟踪流式断连或客户端中途取消时，这套状态尤为重要：如果 API Server 收到取消，必须通知引擎停止生成，并在输出处理器侧清理请求。本章的脚本让请求正常完成，验证了正常路径的清理；取消与超时的竞态路径没有在本机主动注入，属于需要结合 `abort` 路径继续阅读的 `guided` 内容。

### 输入渲染器与追踪头

v0.35.0 的输入处理开始从旧的 raw prompt 入口迁移到 `Renderer`。课程前面的章节更多使用 `LLM.generate(prompt)`，这里看到的警告是版本边界的信号：以后复现实验时，若行为变化，要检查是否经过 `Renderer.render_cmpl()` / `render_chat()`，而不是只看最终文本。

追踪头则由 HTTP 层一路带入：
`serving.py:42` `_get_trace_headers` → `EngineCoreRequest` → 调度器 `scheduler.py:2711` 与 `:2757` 附近把 `trace_headers` 写入 `EngineCoreOutput` → `output_processor.py:980` 提取。这样从 API 层的 traceparent 到引擎输出 span 才能关联。本章只核对了源码锚点，未在本机发送 W3C traceparent 做端到端实测。

### 如何读日志才不误事

如果服务日志格式可配置，优先用结构化字段；如果只能用 vLLM 原生日志，就按已知前缀 `Received request`、`Added request`、`Finished` 匹配。共享环境中的吞吐与耗时还受其他进程影响，需要与同一时间窗口的指标和同一请求的统计一起解释。

## 动手练习

### 练习 1：复跑离线追踪，逐项解释输出

运行：

```bash
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/26_request_trace.py
```

不看正文，独立写出：

- external ID、internal ID、`RequestState.external_req_id` 三者关系；
- `step` 数与生成 token 数为何不同；
- `queue_ms`、`prefill_ms`、`decode_ms` 各用了哪两个时间戳；
- 为什么完成后再查状态会抛 `KeyError`。

### 练习 2：故意改错——用带前缀的外部 ID 查内部状态

把脚本中 `engine.output_processor.request_states[internal_id]` 改成 `engine.output_processor.request_states[external_id]`，在请求进行中运行。记录实际异常，并回到 `input_processor.py:375` 附近解释为何不匹配。

进一步的对照：请求完成后再用 `internal_id` 查询，预期得到 `KeyError`；脚本已经实际展示了后一个错误，前者要求你亲手改动并观察。

### 练习 3：在线请求用 `X-Request-Id` 串日志

在一个已停止服务后重新启动服务（先确认端口无残留进程）：

```bash
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/vllm serve facebook/opt-125m \
  --host 127.0.0.1 --port 18000 --api-key local-key \
  --enable-request-id-headers --enable-log-requests \
  --enforce-eager --max-model-len 256 --gpu-memory-utilization 0.4
```

另开终端发一条带 `X-Request-Id` 的 `/v1/completions` 请求，抓取服务日志并填表：

| 层 | 看到的 ID |
| --- | --- |
| 请求头 |  |
| 响应体 `id` |  |
| 响应头 `x-request-id` |  |
| `Received request` |  |
| `Added request` |  |

完成后结束服务进程，确认无残留。要求解释每个后缀的来源，并说明为什么不能拿完整字符串逐一全等匹配。

### 练习 4：读 `RequestOutput` 字段与源码映射

在 `vllm/outputs.py` 中找到 `RequestOutput` 与 `CompletionOutput` 的定义，把输出中的：

```text
request_id, prompt_token_ids, outputs[0].token_ids,
outputs[0].text, outputs[0].finish_reason, finished, metrics
```

逐一映射到字段定义位置。再解释 `RequestOutputKind.DELTA` 下 `text` 与累计文本的关系。

## 本章重点整理

- 一条请求的主链是：HTTP router → `OpenAIServing*` → `AsyncLLM` → `EngineCoreClient` → `EngineCore.add_request/step` → Scheduler → ModelRunner/Sampler → `Scheduler.update_from_output` → `OutputProcessor` → detokenizer → JSON/SSE。
- `InputProcessor.process_inputs` 在 `input_processor.py:394`，内部 ID 由 `:375` 附近的 `assign_request_id` 在外部 ID 后追加 8 位随机后缀。
- `RequestState` 在 `output_processor.py:185` 定义，完成时由 `:945` 的 `_finish_request` 删除；完成后查询会得到 `KeyError`。
- `RequestOutput` 的对外 `request_id` 是外部 ID；离线实测 8 个增量 token 累积为 `' J.C. and I am a'`，`finish_reason=length`。
- `arrival_time` 是 wall-clock，`queued_ts/scheduled_ts/first_token_ts/last_token_ts` 是 monotonic；排队、prefill、decode 区间只能用同一时钟域相减。
- 在线请求的日志链常见为 `X-Request-Id: ch26-trace-001` → `id: cmpl-ch26-trace-001` → `Received request cmpl-ch26-trace-001-0` → `Added request cmpl-ch26-trace-001-0-<8hex>`。
- OTel 追踪配置在 `ObservabilityConfig`，请求 ID 语义属性在 `vllm/tracing/utils.py:31`，但本机未部署 collector，端到端 tracing 属于 guided 内容。

## 自我检核

- [ ] 能否不看源码画出从 HTTP 到 SSE 的主链，并标出至少 6 个 `file:line` 锚点？
- [ ] 为什么 internal request ID 要追加随机后缀，而 `RequestOutput.request_id` 仍显示外部值？
- [ ] 解释 `RequestState` 什么时候创建、什么时候删除；为什么完成后再查会 `KeyError`？
- [ ] `arrival_time` 与 `queued_ts` 为什么不能跨时钟域相减？三类延迟公式分别是什么？
- [ ] `RequestOutputKind.DELTA` 下，`last_delta_text` 与 `accumulated_delta_text` 为什么不同？
- [ ] 在线链路里 `cmpl-`、`-0`、`-be678edb` 这些后缀各自来自哪一层？
- [ ] 如果一个请求完成前需要抓取内部状态，有哪些不修改核心代码的做法？
- [ ] 本章哪些实验在本机实测，哪些内容属于 OTel/取消路径的 guided 未实测？

## 延伸阅读

1. **vLLM 指标与设计文档**：读 `https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/metrics.md`，重点看 `:151` 的 Metrics Collection、`:169` 的 Interval Calculations 与 `:664` 的 Tracing 小节。它能解释本章区间统计与 OpenTelemetry 的边界；前提是已读完 Ch 25 或理解服务进程结构。
2. **OpenTelemetry 示例**：读 `https://github.com/vllm-project/vllm/blob/v0.35.0/examples/observability/opentelemetry/README.md`，查看如何把 traces 发到本地 collector。与本章 `ObservabilityConfig` 的 endpoint 和 SpanAttributes 对应；前提是准备独立的 collector 环境，不要把本机 CPU 实验当作已实测 OTel。
3. **vLLM V1 架构公告**：读 `https://blog.vllm.ai/2025/01/27/v1-alpha-release.html`。它帮助理解 V1 为何把 `EngineCore`、调度与输出处理解耦；适合在看源码前建立分层背景。前提：知道 vLLM 0.35.0 只保留 V1 主线。
4. **架构总览**：读 `https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/arch_overview.md`。它把 API Server、EngineCore、Scheduler 与 Worker 放到全局架构里，适合对照本章的链路段落；前提：知道一次生成请求的基本概念。
5. **在线服务文档**：读 `https://github.com/vllm-project/vllm/blob/v0.35.0/docs/serving/online_serving/README.md`。如果要从离线 `LLM` 追踪扩展到 HTTP/SSE，它提供端点与运行方式；前提：能启动 `vllm serve` 并发出 curl 请求。

→ [Ch 27 指标与可观测性](./27-metrics-and-observability.md)
