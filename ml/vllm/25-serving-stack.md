# Ch 25 — OpenAI 兼容服务栈

> **目标**：理解 `vllm serve` 从 HTTP 入口到引擎进程的完整分层，能读懂 OpenAI 兼容路由、`AsyncLLM`、`EngineCoreClient` 与进程间通信，并会用真实请求验证认证、补全、聊天模板三条边界。

> **环境**：vLLM `0.35.0+cpu`、Python `3.14.4`、CPU 后端，模型 `facebook/opt-125m`；端口 `18000`，参数 `enforce_eager`、`max_model_len=256`、`gpu_memory_utilization=0.4`。运行前需要加载 Intel OpenMP 并切换 Triton 后端。

## 为什么需要这个？

离线调用 `LLM.generate()` 只覆盖「代码里已经有提示词、结果直接回 Python 对象」的路径。生产服务多出四层现实问题：

1. **协议层**：客户端发送的是 HTTP、JSON 和认证头，不是 Python `SamplingParams`；响应也可能是 Server-Sent Events（SSE，服务器推送事件）流。
2. **进程层**：HTTP 服务如果与模型执行绑在同一进程，一个长请求或一次同步阻塞会拖住接收连接；vLLM 把 API Server 与 `EngineCore` 拆开。
3. **并发层**：多个 HTTP 请求汇入同一个异步引擎，再通过批处理与连续批处理（continuous batching）共享执行机会。
4. **兼容层**：所谓「OpenAI 兼容」，指端点形状、请求字段与响应格式兼容，不表示模型能力、采样参数或聊天模板行为自动与云端服务一致。

如果只把 `vllm serve` 当作黑盒命令，遇到 401、400、SSE 卡住、进程退出或吞吐异常时，很难判断问题在 API 校验、模板解析、引擎队列还是进程间通信。读清这四层后，你可以把一条报错精确映射到源码位置。

这一章围绕一个心智模型展开：**HTTP 入口负责协议翻译，`AsyncLLM` 负责异步请求生命周期，`EngineCoreClient` 负责跨进程搬运，`EngineCore` 才负责调度与执行**。上一层不拥有 KV cache，下一层也不解析 HTTP。

## 先建立直觉

先看一条非流式请求经过的主要对象：

```text
curl / HTTP client
      │  POST /v1/completions + Authorization
      ▼
FastAPI / Uvicorn（API Server 进程）
      │  JSON 校验、认证、模板与采样参数整理
      ▼
OpenAIServingCompletion / OpenAIServingChat
      │  AsyncLLM.generate() / add_request()
      ▼
AsyncLLM
      │  EngineCoreRequest
      ▼
EngineCoreClient（AsyncMPClient）
      │  ZMQ 消息 + msgpack 序列化
      ▼
EngineCore 进程 ──► Scheduler ──► Worker / ModelRunner ──► Sampler
      │
      │  EngineCoreOutputs
      ▼
AsyncLLM.output_handler ──► OutputProcessor ──► RequestOutput
      │
      ▼
HTTP JSONResponse（非流式）或 StreamingResponse / SSE（流式）
```

这里最有价值的边界是 **API Server 不理解 KV cache**，而 **EngineCore 不理解 HTTP**。

API Server 接收 `model`、`prompt`、`messages`、`max_tokens`、`stream` 等字段，把输入整理成引擎请求；它关心认证、模板、响应编码和流式输出。`EngineCore` 关心 token、block、调度、采样和 KV cache。两者通过 `EngineCoreRequest` 与 `EngineCoreOutputs` 这类数据结构通信。

另一个直觉是「一层 ID 变一次」：

```text
客户端看不到的请求 ──► OpenAI 侧 request id ──► 引擎内部 request id
        └──────────── 日志里通过这些字段关联 ────────────┘
```

ID 的具体后缀在 Ch 26 展开。这里先记住：**HTTP 响应里的 `id` 不是 `EngineCore` 内部使用的唯一键**，追踪时不能拿一个字符串硬套所有日志。

## 入口与路由：先确认 v0.35.0 的真实结构

很多旧文章说「`vllm/entrypoints/openai/api_server.py` 是服务主文件」。在 vLLM 0.35.0 中，这个描述已经过时。

`vllm/entrypoints/openai/api_server.py:1-46` 现在主要是一个兼容转发层，导入 `vllm.entrypoints.launchers` 下的实现，并发出弃用警告：该文件将在 v0.37.0 移除，建议使用 `vllm serve` 或对应的 `vllm.entrypoints.launchers` 函数。读源码时要从启动链进入，而不是从这个旧文件猜全局结构。

真实启动入口可以按三层定位：

| 层次 | 源码位置 | 职责 |
| --- | --- | --- |
| 应用组装 | `vllm/entrypoints/launchers/app.py:19` `build_app` | 构造 FastAPI 应用与 lifespan |
| 服务启动 | `vllm/entrypoints/launchers/api_server/entry.py:115` `build_and_serve`、`:164` `run_server` | 创建套接字、启动 Uvicorn、管理引擎客户端 |
| 路由注册 | `vllm/entrypoints/launchers/api_server/routers.py:12` `register_api_routers` | 汇总原生生成 API 与 OpenAI 兼容 API 的路由 |

路由不是一整个大文件全部手写，而是按职责拆分：

- `vllm/entrypoints/generate/api_router.py:21` 的 `register_generate_api_routers` 注册生成接口。
- `vllm/entrypoints/openai/completion/api_router.py:38` 注册 `POST /v1/completions`。
- `vllm/entrypoints/openai/chat_completion/api_router.py:44` 注册 `POST /v1/chat/completions`，`:89` 注册批量端点 `/v1/chat/completions/batch`。
- 流式分支在 completion 路由的 `:76`、chat 路由的 `:84` 返回 `StreamingResponse`，媒体类型是 `text/event-stream`。

对应到业务处理对象：

- 补全请求由 `vllm/entrypoints/openai/completion/serving.py:135` 的 `OpenAIServingCompletion` 处理，入口方法是 `:193` 的 `create_completion`。
- 聊天请求由 `vllm/entrypoints/openai/chat_completion/serving.py:127` 的 `OpenAIServingChat` 处理，入口方法是 `:290` 的 `create_chat_completion`。

这两个类做的是「协议适配」，不是采样器本身。它们负责把 OpenAI 风格的字段转换为引擎请求、处理聊天模板、收集输出并组装响应。

### 服务暴露了哪些端点

官方文档 `docs/serving/online_serving/README.md` 给出总览：

- `:5` 标出 OpenAI-Compatible Server。
- `:9` 记录 `/v1/completions`。
- `:12` 明确 `/v1/chat/completions` 依赖 tokenizer 的 chat template，没有模板的模型不能直接做聊天补全。
- `:95` 记录 `/health`。
- `:121` 附近列出 Metrics APIs，`:190` 附近列出 Tokenize APIs。

`docs/serving/online_serving/openai_compatible_server.md` 补充了兼容边界。几个值得先记住的点：

- `:7-13` 说明 `--api-key` 对带 `/v1`、`/v2`、`/inference`、`/cohere` 前缀的路径做认证，不能把它理解成「整个进程所有路径一律鉴权」。
- `:105` 附近说明 `X-Request-Id` 请求头的使用方式。
- `:133` 附近说明 `X-Vllm-Priority` 这类扩展头。
- `:45` 与 `:149` 附近分别介绍 Completions API 与 Chat API，后者再次强调聊天模板要求。

所以，兼容服务不是「任何模型都自动变成 ChatGPT」。兼容的是 API 表面，模型必须满足该端点的输入约定。

## 用 `vllm serve` 起一个可验证的 CPU 服务

先看启动参数的准确来源。参数由 `vllm/engine/arg_utils.py` 与 OpenAI 入口公共参数定义：

- `vllm/engine/arg_utils.py:991` 附近的 `--max-model-len` 控制模型允许的最大上下文长度。
- `:1000` 附近的 `--enforce-eager` 关闭 CUDA graph 捕获，CPU 环境与调试场景常用。
- `:1402` 附近的 `--gpu-memory-utilization` 控制 KV cache 可用内存占目标内存的比例。在 CPU 后端，它约束的是 host 内存预算，不是显存。
- `vllm/entrypoints/common/cli_args.py:350` 附近是 `--api-key`。
- `cli_args.py:382` 附近是 `--enable-request-id-headers`，默认关闭；打开后中间件才会写入响应头。
- `vllm/entrypoints/serve/middleware/x_request_id.py:10` 的 `XRequestIdMiddleware` 读取请求头 `X-Request-Id`，缺省时生成 `uuid4().hex`；注册开关在 `vllm/entrypoints/serve/middleware/register.py:38`。

本机启动命令如下。它不是单行幻想命令，而是实际跑过的脚本内部参数：

```bash
cd /data/Learning-with-Claude
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/vllm serve facebook/opt-125m \
  --host 127.0.0.1 \
  --port 18000 \
  --api-key local-key \
  --enable-request-id-headers \
  --enforce-eager \
  --max-model-len 256 \
  --gpu-memory-utilization 0.4
```

为什么每个参数都在这里：

- `LD_PRELOAD` 指向 CPU wheel 随附的 `libiomp5.so`，避免 Intel OpenMP 动态库缺失。
- `TRITON_DEFAULT_BACKEND=cpu` 防止装有 NVIDIA 驱动但 torch 是 CPU 版时，Triton 选中错误后端。
- `--host 127.0.0.1` 只监听本机回环地址，适合验证，不暴露到局域网。
- `--port 18000` 避开常见开发端口。
- `--api-key local-key` 打开 Bearer 认证路径，便于观测 401。
- `--enable-request-id-headers` 让响应回显请求追踪头。
- `--enforce-eager` 与 CPU 无 CUDA graph 的现实一致，也减少启动变量。
- `--max-model-len 256` 把上下文限制在短序列，控制 CPU 实验规模。
- `--gpu-memory-utilization 0.4` 缩小 KV cache 预留，避免共享机器内存不足。

### 验证脚本

配套脚本 `ml/vllm/code/25_serving_smoke.py` 自己设置子进程环境、启动服务、等待 `/health`、依次请求端点，并在 `finally` 中结束整个进程组。它包含 main guard，避免多进程启动时递归重入。

关键启动与请求代码节选：

```python
cmd = [
    str(vllm_bin), "serve", MODEL,
    "--host", HOST, "--port", str(PORT),
    "--api-key", API_KEY,
    "--enable-request-id-headers",
    "--enforce-eager",
    "--max-model-len", "256",
    "--gpu-memory-utilization", "0.4",
]
proc = subprocess.Popen(
    cmd, cwd=repo_root, env=env,
    stdout=log_file, stderr=subprocess.STDOUT,
    start_new_session=True,
)
try:
    ready_s = wait_health(proc, timeout_s=180)
    code, _, body = request_json("GET", "/v1/models", auth=False)
    code, hdrs, body = request_json(
        "POST", "/v1/completions",
        {"model": MODEL, "prompt": "Hello, my name is",
         "max_tokens": 8, "temperature": 0},
    )
finally:
    stop_group(proc)
```

运行命令：

```bash
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/25_serving_smoke.py
```

本机真实输出如下。启动耗时来自共享机器，只作为本次条件记录：

```text
server_ready_seconds=48.0 (shared machine, example only)
[no auth] GET /v1/models -> 401 {"error":"Unauthorized"}
[auth] GET /v1/models -> 200 id=facebook/opt-125m max_model_len=256 echoed_x_request_id=ch25-demo
[completions] -> 200 id=cmpl-a2539812349927f8 text=' J.C. and I am a' finish_reason=length usage={'prompt_tokens': 6, 'total_tokens': 14, 'completion_tokens': 8, 'completion_tokens_details': None} x_request_id=0d9b4be737af45569ecb485a91151f00
[chat] -> 400 type=BadRequestError message='As of transformers v4.44, default chat template is no longer allowed, so you must provide a chat template if the tokenizer does not define one.'
--- server log excerpt ---
(EngineCore pid=960227) INFO ... [kv_cache_utils.py:1218] CPU KV cache size: 137,344 tokens, Maximum concurrency for 256 tokens per request: 536.50x
(APIServer pid=959857) INFO ... [entry.py:135] Supported tasks: ['generate']
(APIServer pid=959857) INFO ... [entry.py:139] Starting vLLM server on http://127.0.0.1:18000
server_stopped=true
```

这段输出包含四个可解释事实：

1. **无认证请求被拒绝**：`GET /v1/models` 不带 Bearer key 返回 401。若你不加 `--api-key`，端点默认不启用这项检查。
2. **认证通过后模型可见**：`id=facebook/opt-125m`，`max_model_len=256` 与启动参数一致，`echoed_x_request_id=ch25-demo` 说明追踪头已回显。
3. **`/v1/completions` 正常完成**：`prompt_tokens=6`、`completion_tokens=8`、`total_tokens=14`，`finish_reason=length` 表示达到 8 token 预算；确定性采样得到文本 `' J.C. and I am a'`。这一结果与 Ch 05 的离线基线一致，说明 HTTP 外壳没有改变模型输出。
4. **`/v1/chat/completions` 对 opt-125m 返回 400**：不是路由不存在，而是 tokenizer 没有 chat template。源码依据是 `vllm/renderers/hf.py:910`：`chat_template is None` 时抛出 `ChatTemplateResolutionError`，提示 transformers v4.44 起不再允许默认聊天模板。

CPU KV cache 的 `137,344 tokens` 是本次服务的真实观察值。它与离线短跑的 `135,552 tokens` 不同，因为共享机器可用内存变化会影响预留计算。`Maximum concurrency for 256 tokens per request: 536.50x` 的推导是 `137,344 / 256 = 536.50`，含义是若每个请求都占满 256 token 上下文，KV 空间理论可容纳约 536 个请求的 token 块；它不是吞吐保证，也没有扣除调度碎片和额外缓冲。

修复 chat 400 的做法是给模型提供聊天模板，例如启动时传 `--chat-template` 指向模板文件，或在请求阶段由服务配置正确模板。本机没有为 opt-125m 配置模板，因此该校验后的成功路径属于**源码与文档预期，未在本机实测**。

## 从路由到异步引擎

### `OpenAIServingCompletion` 与 `OpenAIServingChat`

补全路由命中 `OpenAIServingCompletion.create_completion`。它要完成这些转换：

- 读取 `model`，确认请求模型与当前服务模型匹配；
- 把字符串或 token 数组形式的 `prompt` 整理为引擎输入；
- 把 `max_tokens`、`temperature`、`top_p` 等字段映射到 `SamplingParams`；
- 决定返回单个 JSON 还是生成 SSE 事件流；
- 捕获生成错误并转换成 OpenAI 风格的错误体，例如刚才的 `BadRequestError`。

聊天路由命中 `OpenAIServingChat.create_chat_completion`。它多出一步模板渲染：把 `messages` 按 chat template 转成单个 token 序列。`opt-125m` 没有模板，所以模板解析在进入 `AsyncLLM` 之前就失败，返回 400 而不是 500。这个先后顺序对排障很重要：**400 通常说明请求契约不满足；如果请求已进入引擎后才失败，通常看到的是生成阶段错误或服务端异常**。

### `AsyncLLM`：协议层与引擎核心的桥

`vllm/v1/engine/async_llm.py:104` 定义 `AsyncLLM`。它不是「同步 `LLM` 加几个 async 关键字」：

- `AsyncLLM` 持有 `EngineCoreClient`，通过它向独立 `EngineCore` 发请求。
- `:424` 的 `add_request` 把请求注册进异步请求表，并把请求发送给引擎客户端。
- `:753` 的 `generate` 提供一个异步生成器：每收到一个 `RequestOutput`，就产出一次，路由层据此写 JSON 或 SSE。
- `:883` 附近的 `_run_output_handler` 与 `:903-978` 的主循环持续读取 `EngineCore` 输出，按请求分发到等待队列。
- `:614` 会记录 `Added request ...`，这是后面 Ch 26 串日志的重要锚点。

在 `:206` 附近，`AsyncLLM` 通过 `EngineCoreClient.make_async_mp_client(...)` 构造多进程客户端。因此当你看到服务日志同时出现 `APIServer`、`EngineCore`、`Worker` 三个角色时，不是日志重复打印，而是三个进程在协作。

## 底层机制：`EngineCoreClient` 与 ZMQ IPC

### 三种客户端形态

`vllm/v1/engine/core_client.py:97` 定义抽象基类 `EngineCoreClient`。类注释在 `:103-106` 附近概括了不同实现：

| 实现 | 源码位置 | 使用场景 | 通信方式 |
| --- | --- | --- | --- |
| `InprocClient` | `core_client.py:399` | 同进程、同步调用 | 直接调用 `EngineCore` 方法 |
| `SyncMPClient` | `core_client.py:637` 附近的 `MPClient` 与 `:995` 的 `SyncMPClient` | 同步 `LLM` 多进程路径 | ZMQ + 后台输出线程 |
| `AsyncMPClient` | `core_client.py:1191` | `AsyncLLM` 服务路径 | ZMQ + asyncio 输出任务 |
| `DPAsyncMPClient` | `core_client.py:1557` | 数据并行（data parallel）服务 | 多引擎协调 |

`core_client.py:112` 的 `make_client` 负责按配置选择实现；`:154` 的 `make_async_mp_client` 是异步多进程入口。不要把所有模式都当成同一条实现：同一套 `EngineCoreRequest` / `EngineCoreOutputs` 接口之下，进程边界和调度方式不同。

### 为什么用 ZMQ，而不是普通 HTTP 或共享内存队列

API Server 与 `EngineCore` 之间需要高频、低开销、双向的消息传递：

- 每个生成 step 会产生一批 `EngineCoreOutput`，流式请求要求这些输出尽快到达 API Server；
- 请求输入可能包含 token id 数组、采样参数、多模态数据与追踪头；
- 两个进程生命周期独立，API Server 要能启动、探测和关闭引擎进程。

ZMQ 在这条内部链路上承担消息传输。`core_client.py:663-740` 附近可以看到 Socket 初始化：输入链路用 `zmq.ROUTER` 绑定，输出链路用 `zmq.PULL` 绑定，并生成 `EngineZmqAddresses`。`:774` 附近使用 `MsgpackEncoder`，`:775` 附近使用 `MsgpackDecoder(EngineCoreOutputs)`，把结构体编码为紧凑消息。

地址选择在 `vllm/v1/utils.py:159` 附近有注释说明：可以是 `ipc://` 的 Unix domain socket 路径，也可以是 TCP 地址。`vllm/utils/network_utils.py:175` 的 `get_open_zmq_ipc_path` 返回形如 `ipc://{base_rpc_path}/{uuid4()}` 的路径。

你不必在第一次阅读时背下每个 Socket 参数，但要能回答三个问题的答案：

1. **谁绑定、谁连接**：引擎侧与客户端侧使用成对的输入/输出地址，客户端通过 `ROUTER` 发送请求，通过 `PULL` 接收输出。
2. **消息是什么**：不是原始 HTTP 文本，而是 msgpack 序列化后的引擎结构。
3. **为什么分开**：HTTP 负责多客户端连接与流式响应，ZMQ 负责内部异步控制面；HTTP 侧不必持有 GIL 去执行模型。

### 输出如何回到 HTTP

生成路径可以压缩成四步：

```text
EngineCore.step()
  -> EngineCoreOutputs
  -> AsyncLLM output_handler
  -> OutputProcessor 生成 RequestOutput
  -> OpenAIServing* 转成 JSON chunk 或 SSE event
```

非流式请求也会走这条异步路径，只是 serving 层在收集完整输出后才返回一个 JSON 响应。流式请求则把每个 `RequestOutput` 编码成事件，常见形式是 `data: {...}\n\n`。本机验证脚本覆盖了非流式 JSON；真实 SSE 抓包未在 Ch 25 脚本中录制，流式分支的媒体类型与路由源码见上述行号，**SSE 事件逐条内容未在本机实测**。

## 对比与取舍

| 选择 | 好处 | 成本 | 适用场景 |
| --- | --- | --- | --- |
| `AsyncLLM` + `AsyncMPClient` | API 与模型执行隔离；支持大量并发连接与流式输出 | 多进程、ZMQ、序列化与生命周期管理 | `vllm serve` 服务 |
| `InprocClient` / 同步离线路径 | 部署简单、调试直接、没有跨进程复制 | 长请求会阻塞调用线程；难以承载高并发 HTTP | 脚本、批量评测、排障 |
| 非流式 JSON | 客户端实现简单；一次收到完整结果 | 首 token 可见延迟高；长生成期间连接空闲 | 短生成、批处理 |
| 流式 SSE | 用户能更早看到 token；便于交互产品 | 需要处理分块、断连与 OpenAI 流格式 | 聊天、长文本生成 |
| 直接绑定 `EngineCore` 接口 | 最少协议转换 | 要自己实现认证、参数兼容、错误格式 | 内部研究工具 |

这里有一个经常被忽略的取舍：**兼容性越完整，协议层与引擎的数据模型差异越大**。例如 OpenAI 的 `messages` 是角色加内容数组，而引擎需要 token；OpenAI 的 `usage` 是响应末尾统计，而引擎输出是按增量流式到达。Serving 层必须维护聚合状态，这也是它需要 `OutputProcessor` 和 `RequestState` 的原因。

选择 `--api-key` 时也要理解安全边界。文档明确列出它保护的前缀；`/health` 在本章脚本中未带认证就能访问，否则 readiness 探测无法工作。把管理端口直接暴露到公网，再期待单个 `--api-key` 解决全部安全需求，会超出该机制的设计范围。更完整的部署隔离、TLS 与网络访问控制属于部署文档范围，本章未做安全渗透实测。

## 踩雷集锦

**错误直觉：`vllm/entrypoints/openai/api_server.py` 就是服务主入口，所有实现都在这个文件里。**
正确认识：v0.35.0 中该文件已是弃用转发壳，警告会在 v0.37.0 删除；真实启动入口在 `vllm/entrypoints/launchers/`，OpenAI 业务逻辑在 `vllm/entrypoints/openai/*/serving.py`。

**错误直觉：`--enable-request-id-headers` 默认就打开，响应总会带 `X-Request-Id`。**
正确认识：`vllm/entrypoints/common/cli_args.py:382` 附近定义的开关默认关闭；只有显式传入并经过 `middleware/register.py:38` 注册后，中间件才生效。本章实测是在显式打开后看到回显。

**错误直觉：opt-125m 的 `/v1/chat/completions` 返回 500 是服务坏了。**
正确认识：返回 400 且错误消息指向 chat template 缺失，说明请求在模板解析阶段被正确拒绝。`docs/serving/online_serving/README.md:12` 与 `vllm/renderers/hf.py:910` 都给出依据；需要配置模板才能走通。

**错误直觉：`--api-key` 会保护服务所有 URL。**
正确认识：文档只列出 `/v1`、`/v2`、`/inference`、`/cohere` 等前缀；`/health` 仍需无认证供探活。认证要求应按路径核对，而不是按进程整体假设。

**错误直觉：CPU 上 `--gpu-memory-utilization` 没有意义，可以忽略。**
正确认识：CPU 后端下该参数约束 host 内存中的 KV cache 预算。共享机器设成默认高比例时，可能因可用内存不足启动失败；本章用 `0.4` 才稳定起服务。

**错误直觉：OpenAI 兼容就是模型行为也兼容。**
正确认识：接口形状兼容与模型能力是两件事。prompt 的 token 化、chat template、`max_tokens` 停止行为、tokenizer 的 BOS/EOS 处理都会影响最终文本；本章的 completion 输出与 Ch 05 离线基线一致，是因为底层模型、提示词和采样参数一致，而不是因为 HTTP 外壳改了模型。

## 进阶：再往深一层

### 多进程拓扑与日志来源

本章服务日志出现三个角色：

```text
APIServer pid=959857
EngineCore pid=960227
Worker
```

`APIServer` 运行 FastAPI/Uvicorn 和 `AsyncLLM`；`EngineCore` 运行调度循环；`Worker` 负责模型执行。源码中的入口关系是：

- `vllm/entrypoints/launchers/api_server/entry.py:115` `build_and_serve`
- 同文件 `:164` `run_server`
- 同文件 `:179` `run_server_worker`

在 GPU 或多卡环境中，还会出现更多 Worker 以及张量并行（tensor parallel）协调。本机只有 CPU，且 `--enforce-eager`，因此 GPU 的 CUDA graph、NCCL 初始化、多 Worker 端口分配都没有实测。上述拓扑是源码与进程日志层面的结论，GPU 部署行为标为 `guided`。

### 认证与开头的细节

- 请求认证头采用 `Authorization: Bearer <api-key>` 形式。OpenAI 兼容文档还提到 `--api-key` 与环境变量配置方式；本章脚本只验证了命令行参数和 HTTP 行为。
- 请求 ID 中间件只负责生成/回显 header，并不代替业务请求 ID。Ch 26 会看到 completion 响应 `id` 是 `cmpl-...`，与 `X-Request-Id` 并非同一个字符串。
- 流式响应的 SSE 断开连接会通过请求取消机制传给引擎，这条路径值得在 Ch 26 的输出生命周期里理解。本章未主动模拟半途断连，因此取消时延与清理行为标为源码预期、未实测。

### 关于 CPU KV cache 数字

服务日志中的 `CPU KV cache size: 137,344 tokens` 是启动时按可用内存预算估算出来的容量。可容纳多少 token 与每个 token 的 KV 大小、层数、KV head 数、dtype 和 block 管理有关。Ch 27 会看到 CPU 平台的 block size 实际是 `128`，而不是 `CacheConfig` 的默认 `64`。两个数字结合，能解释为什么后续前缀缓存实验要使用超过 128 token 的 prompt：**容量数字描述空间总量，block 大小描述分配粒度**，它们不是同一个概念。

### 失败路径观察

本章的故意错误例子有两个：

1. 去掉 `Authorization` 请求 `/v1/models`，实测返回 401。
2. 对没有 chat template 的 opt-125m 请求 `/v1/chat/completions`，实测返回 400 与 `BadRequestError`。

两种错误都发生在 HTTP 请求处理前半段，尚未消耗一次模型前向计算。生产中如果看到模型已经执行却返回错误，应转而检查生成阶段、采样参数约束、引擎健康状态或输出转换，而不是继续在认证和模板层排查。

## 动手练习

### 练习 1：只改一个条件，观察认证边界

在 `25_serving_smoke.py` 的副本里，把 `request_json("GET", "/v1/models", auth=False)` 改为 `auth=True`，再单独请求 `/health` 不带认证。记录：

- `/v1/models` 的状态码从 401 变成什么；
- `/health` 是否仍然无需认证；
- 若传错 `Authorization` 值，错误体是什么。

这能验证「认证是路径策略」而不是「启动后所有连接一视同仁」。

### 练习 2：故意打开请求头回显开关的对照

复制启动命令，去掉 `--enable-request-id-headers`，带 `X-Request-Id: demo-123` 请求 `/v1/models`。比较响应头：

- 打开时，是否回显 `x-request-id: demo-123`；
- 关闭时，是否不再回显该头。

注意：不传 `--enable-request-id-headers` 时，服务仍可工作，只是中间件没有注册。这个实验不需要改引擎源码。

### 练习 3：从报错反推源码位置

针对下面的报错：

```text
[chat] -> 400 type=BadRequestError message='As of transformers v4.44, default chat template is no longer allowed...'
```

在 `.scratch/vllm-src-v0.35.0/` 中找到：

1. 抛出 `ChatTemplateResolutionError` 的行；
2. `OpenAIServingChat.create_chat_completion` 的行；
3. 把异常转成 OpenAI `BadRequestError` 响应的位置。

要求写出 `vllm/...:line`，并解释为什么请求没有进入 `EngineCore.step()`。

### 练习 4：把 HTTP 字段映射到引擎请求

选一条 `/v1/completions` 请求，记录：

```json
{"model": "facebook/opt-125m", "prompt": "Hello, my name is", "max_tokens": 8, "temperature": 0}
```

然后在 `input_processor.py` 与 `serving.py` 中找到：

- `prompt` 何时变成 `prompt_token_ids`；
- `max_tokens` 与 `temperature` 进入哪个对象；
- 响应的 `usage` 由哪一层组装。

这道题的目标不是背诵字段，而是能在日志或调试器里指出「一个 HTTP 字段现在变成了哪个引擎对象的哪个属性」。

## 本章重点整理

- `vllm/entrypoints/openai/api_server.py` 在 v0.35.0 只是弃用转发壳；服务入口是 `vllm/entrypoints/launchers/`，路由由 `register_api_routers` 汇总。
- OpenAI 兼容层由 `OpenAIServingCompletion` 与 `OpenAIServingChat` 承担协议转换，模型执行仍走 V1 引擎。
- `AsyncLLM` 通过 `EngineCoreClient` 与独立 `EngineCore` 通信；异步服务默认走 `AsyncMPClient`，内部传输是 ZMQ + msgpack。
- `EngineCore` 输出经过 `EngineCoreOutputs` 回到 `AsyncLLM.output_handler`，再由 `OutputProcessor` 变成 `RequestOutput`，最后被编码成 JSON 或 SSE。
- CPU 运行必须注意 `LD_PRELOAD`、`TRITON_DEFAULT_BACKEND=cpu`、`enforce_eager`、`max_model_len` 和 `gpu_memory_utilization=0.4`。
- 实测中无认证 `/v1/models` 返回 401，认证后返回 200；`/v1/completions` 返回 8 token 与 `finish_reason=length`；`/v1/chat/completions` 因 opt-125m 无 chat template 返回 400。
- `--api-key` 是按路径前缀保护，不是进程级全覆盖；`/health` 仍需无认证可访问。
- 启动日志中的 `CPU KV cache size` 和 `Maximum concurrency` 受共享机器内存影响，只作为本次条件记录；`137,344 / 256 = 536.50`。

## 自我检核

- [ ] 不看源码，能否画出 `curl → FastAPI → OpenAIServing* → AsyncLLM → EngineCoreClient → EngineCore → OutputProcessor → HTTP` 的主链？
- [ ] 能否说出 v0.35.0 中 `vllm/entrypoints/openai/api_server.py` 的真实角色，以及为什么不能按旧文章读它？
- [ ] 能否解释 `--api-key` 的路径范围与 `/health` 的关系？
- [ ] opt-125m 请求 `/v1/chat/completions` 返回 400 的根源是什么？修复需要什么条件？
- [ ] 为什么 `--gpu-memory-utilization=0.4` 在 CPU 上依然有意义？
- [ ] 能否说清 `AsyncLLM`、`EngineCoreClient`、`EngineCore` 各自负责什么，不把 HTTP 与调度混在一起？
- [ ] ZMQ 在引擎通信里解决什么问题？输入和输出为什么使用不同的 Socket 类型？
- [ ] 能否解释 `CPU KV cache size: 137,344` 与 `Maximum concurrency for 256 tokens per request: 536.50x` 的数学关系？
- [ ] 是否知道本章哪些结论来自实测，哪些属于源码预期或 guided？
- [ ] 面对「请求已经进入引擎后失败」与「请求在模板解析阶段失败」，排查入口分别是什么？能否定位到源码？

## 延伸阅读

1. **vLLM 官方在线服务总览**：读 `https://github.com/vllm-project/vllm/blob/v0.35.0/docs/serving/online_serving/README.md`。它给出 OpenAI 兼容服务、健康检查、metrics 与 tokenize 端点的官方入口；与本章的 HTTP 路由表对应。前提：先能运行一个最小 `vllm serve` 实例。
2. **OpenAI 兼容服务器边界**：读 `https://github.com/vllm-project/vllm/blob/v0.35.0/docs/serving/online_serving/openai_compatible_server.md`。重点看认证前缀、`X-Request-Id`、`X-Vllm-Priority` 与 Chat API 的模板要求；能解释为什么「兼容」不是「所有能力等价」。前提：理解 JSON 请求与 HTTP 状态码。
3. **服务启动参数参考**：读 `https://github.com/vllm-project/vllm/blob/v0.35.0/docs/configuration/serve_args.md`。它按类别列出 `vllm serve` 的参数，适合对照本章的 `--host`、`--port`、`--api-key`、`--max-model-len`、`--gpu-memory-utilization`；GPU 参数需结合自己的硬件条件阅读。前提：知道自己的设备是 CPU 还是 GPU。
4. **架构总览**：读 `https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/arch_overview.md`。它能帮助把 API Server、EngineCore、Scheduler、Worker 的职责放回全局架构；适合在读完本章后确认进程边界的总体位置。前提：已了解基本的分页 KV cache 与请求概念。
5. **vLLM V1 架构公告**：读 `https://blog.vllm.ai/2025/01/27/v1-alpha-release.html`。它解释 V1 引擎为什么把调度、KV 管理与输出处理重新组织；可把本章的客户端/进程结构与 V1 的设计背景连起来。前提：知道 vLLM 的历史版本与 V0/V1 更替，避免把公告当成本机 0.35.0 的完整规范。

→ [Ch 26 请求全链路追踪](./26-request-trace.md)
