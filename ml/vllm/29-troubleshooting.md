# Ch 29 — 故障诊断手册

> **目标**：把 vLLM 启动、模型加载、配置校验、内存分配与运行时调度中的常见故障，按「症状 → 根因 → 诊断字段/命令 → 修复」整理成可复现的诊断顺序；本机真实复现 `max_model_len` 超限、缺少 chat template、不支持的模型架构、spawn 缺 main guard、CPU 内存预算不足、`Torch not compiled with CUDA enabled` 与 oneDNN 回退，并说明多卡/分布式错误的 `guided` 边界。

> **环境**：vLLM `0.35.0+cpu`、Python `3.14.4`、`torch 2.14.0+cpu`、Linux x86_64、i7-7700（AVX2，无 AVX512）、15.02 GiB RAM；模型 `facebook/opt-125m`。所有对引擎的复现都由 `ml/vllm/code/29_repro_errors.py` 在独立子进程组中运行，带超时并在结束时清理；共享机器上的可用内存会漂移，涉及数值的输出注明「节选」与运行条件。GPU、多卡、NCCL、sleep mode 等无法在本机验证的部分标 `guided`。

## 为什么需要这个？

报错文本不等于根因。vLLM 的一条失败链通常跨过五层，每层只负责把错误往上抛：

```text
环境层  LD_PRELOAD / TRITON_DEFAULT_BACKEND / 可见设备 / 宿主内存
   ↓
配置层  ModelConfig → CacheConfig → SchedulerConfig → ParallelConfig
   ↓
输入层  tokenizer、chat template、prompt 长度、采样参数
   ↓
模型层  architecture 注册表、权重加载、oneDNN/后端选择
   ↓
运行时  多进程 spawn、KV cache 分配、调度/抢占、分布式通信
```

如果只看最外层的一句话，常常会修错地方：

- 看到 `Torch not compiled with CUDA enabled`，以为缺少 GPU，实际是 CPU torch 与可见 NVIDIA 驱动让 Triton 选错后端（issue #62484）。
- 看到 `Engine core initialization failed`，以为调度器坏了，真正原因可能是主模块在 spawn 时被重复导入。
- 看到 `Available memory ... less than requested memory for kv`，以为机器内存不够，实际是 `gpu_memory_utilization` 在 CPU 上被当成了 host RAM 预留比例。
- 看到 `ValueError: ... failed to be inspected` 和 `... not supported for now`，以为两者是同一类，实际前者是「架构存在但导入失败」，后者是「架构没有注册」。

这一章的方法是把错误放回分层流水线：先确定是哪一层抛出，再看最小复现、源码位置和修复代价。可安全复现的错误尽量真跑；有 OOM 风险的错误用受控参数、超时与子进程组隔离，不伪造输出。

## 先建立直觉

把一次启动想成五道闸门，错误会在第一道过不去的闸门处停住：

```text
闸门 1  环境与依赖      LD_PRELOAD、TRITON_DEFAULT_BACKEND、torch/vllm 版本
   ↓
闸门 2  配置校验        ModelConfig / CacheConfig / SchedulerConfig / ParallelConfig
   ↓
闸门 3  输入与模型      tokenizer、chat template、模型架构、权重与后端
   ↓
闸门 4  进程与内存      spawn 子进程、CPU/GPU memory profile、KV blocks
   ↓
闸门 5  运行时          调度、抢占、采样、KV 传输、NCCL
```

故障诊断可以按四个动作循环：

1. **复现**：固定模型、参数、环境变量，记录完整命令；脚本必须有 `if __name__ == "__main__":`。
2. **定位阶段**：从 traceback 的最后一个业务帧和紧邻的包装错误判断闸门；包装错误（如 `Engine core initialization failed`）要回到它上面的 root cause。
3. **读取证据**：配置字段、异常类型、日志前缀（`MainProcess`/`EngineCore`/`Worker`）、`CPU KV cache size`、可用内存、指标名。
4. **最小修复**：优先改一个条件并复测；不要用环境变量掩盖根因，尤其是 `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` 与关闭 KV 校验这类危险开关。

两个容易混淆的名字先钉住：

- **CPU 上的 `gpu_memory_utilization`**：是 host RAM 预留比例，不是显存比例（`vllm/v1/worker/cpu_worker.py:72-78`）。
- **`vllm:num_preemptions`**：Prometheus 指标名；通过 HTTP `/metrics` 暴露计数器时常带 `_total` 后缀，阅读时不要把它当成另一个指标。

## 复现实验台：`29_repro_errors.py`

脚本把每个错误做成独立 case，用 `subprocess.Popen(..., start_new_session=True)` 启动子进程组，超时后发信号清理；默认 case 是最快、无引擎的 `max-len`。先在当前 shell 固定环境，再查看清单（不加载模型）：

```bash
cd /data/Learning-with-Claude
export LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so
export TRITON_DEFAULT_BACKEND=cpu
.scratch/vllm-env/bin/python ml/vllm/code/29_repro_errors.py --list
```

本机真实输出：

```text
max-len: default_timeout=90s
chat-template: default_timeout=60s
unsupported-arch: default_timeout=90s
spawn: default_timeout=75s
memory: default_timeout=180s
cuda: default_timeout=180s
```

后续命令都假设上面两个环境变量已导出；`cuda` case 会在自己的子进程里移除 `TRITON_DEFAULT_BACKEND`，以复现 issue #62484 的故障条件。

正常配置的对照（不加载引擎，只验证配置对象；本机真实输出如下）：

```bash
.scratch/vllm-env/bin/python -c "from vllm.config import CacheConfig, SchedulerConfig; c=CacheConfig(gpu_memory_utilization=0.4); s=SchedulerConfig(max_num_batched_tokens=256, max_num_seqs=4, max_model_len=256, is_encoder_decoder=False); print('valid_cache_util:', c.gpu_memory_utilization); print('valid_scheduler:', s.max_num_batched_tokens, s.max_num_seqs, s.enable_chunked_prefill)"
```

本机真实输出：

```text
valid_cache_util: 0.4
valid_scheduler: 256 4 True
```

一组较快的失败复现（前三类，不启动重引擎）：

```bash
.scratch/vllm-env/bin/python ml/vllm/code/29_repro_errors.py --case fast
```

本机真实汇总：

```text
summary: {'max-len': 'ok', 'chat-template': 'ok', 'unsupported-arch': 'ok'}
```

脚本里的 `result ... reproduced=True` 是复现成功的判据，不是「程序正常退出」；子进程的 `exit_code` 是 `1`，因为错误本来就预期发生。排查真实问题时不要把预期的非零退出码误认为脚本坏了。

## 案例 1：`max_model_len` 超过模型上限

**症状**：给 `facebook/opt-125m` 传 `max_model_len=4096`，引擎尚未分配 KV cache 就在 `ModelConfig` 校验阶段失败：

```bash
.scratch/vllm-env/bin/python ml/vllm/code/29_repro_errors.py --case max-len
```

真实报错（节选，省略 Pydantic 的完整调用栈与字段尾部）：

```text
pydantic_core._pydantic_core.ValidationError: 1 validation error for ModelConfig
  Value error, User-specified max_model_len (4096) is greater than the derived max_model_len (max_position_embeddings=2048.0 or model_max_length=None in model's config.json). To allow overriding this maximum, set the env var VLLM_ALLOW_LONG_MAX_MODEL_LEN=1. VLLM_ALLOW_LONG_MAX_MODEL_LEN must be used with extreme caution. ...
```

**根因**：OPT-125M 的 `max_position_embeddings` 是 2048，vLLM 从 HF config 推导出上限；用户指定 4096 时，`ModelConfig` 在 `vllm/config/model.py:2928-2948` 抛出错误。`VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` 只跳过校验，不改变模型位置编码或注意力实现；源码的警告明确写出：对 RoPE 模型，超长位置可能产生 `nan`；对绝对位置编码模型，可能造成 CUDA 数组越界（GPU 路径 `guided`）。

**诊断**：看错误中的 `derived max_model_len` 和 `max_position_embeddings`，而不是先改参数；用下面命令核对 HF config（本机真实输出 `['OPTForCausalLM'] 2048`）：

```bash
.scratch/vllm-env/bin/python -c "from transformers import AutoConfig; c = AutoConfig.from_pretrained('facebook/opt-125m'); print(c.architectures, c.max_position_embeddings)"
```

**修复**：

- 课程统一用 `max_model_len=256`；若需更长，最多不超过模型支持的 2048。
- 只有在确认模型/位置编码确实支持更长上下文时才考虑 `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`，并注意它是调试/高级开关，不是普通容量旋钮。
- 若用 `vllm bench latency`，还需满足 `max_model_len >= input_len + output_len`（`vllm/benchmarks/latency.py:89-94`），否则会在另一条断言处失败。

## 案例 2：tokenizer 缺少 chat template

**症状**：`--case chat-template` 先打印 `chat_template: None`，随后调用 `apply_chat_template` 报错：

```text
chat_template: None
...
ValueError: Cannot use chat template functions because tokenizer.chat_template is not set and no template argument was passed! For information about writing templates and setting the tokenizer.chat_template attribute, please see the documentation at https://huggingface.co/docs/transformers/main/en/chat_templating
```

**根因**：`facebook/opt-125m` 是基础语言模型，tokenizer 没有定义聊天模板。vLLM 的聊天请求路径在 `vllm/renderers/hf.py:894-915` 先解析 `chat_template`，若为 `None` 会抛 `ChatTemplateResolutionError`；随后调用 `tokenizer.apply_chat_template` 的异常被包装成 `VLLMValidationError`（`hf.py:939-954`）。此外，请求级 `chat_template` 默认不被信任，`vllm/renderers/online_renderer.py:773-791` 会检查 `--trust-request-chat-template`。

**诊断**：在加载引擎前直接检查 tokenizer：

```bash
.scratch/vllm-env/bin/python -c "from transformers import AutoTokenizer; print(AutoTokenizer.from_pretrained('facebook/opt-125m').chat_template)"
```

本机真实输出：

```text
None
```

也可看服务端是否走的 `/v1/chat/completions`（需要聊天模板）而不是 `/v1/completions`（接收原始 prompt）。本机复现的是 transformers 的原始错误；完整服务会把同类原因包装为请求校验错误，错误文本可能不同但根因相同。

**修复**：

- 生产使用带 chat template 的 instruct/chat 模型；或启动服务时通过 `--chat-template` 指定模板（路径或内置模板名称）。
- 若确实要让请求携带模板，了解并显式配置信任选项，不要让任意用户模板绕过校验。
- 若只需原始文本补全，改用 `/v1/completions`，不要强行给基础模型套聊天接口。

## 案例 3：模型架构不受支持

**症状**：`--case unsupported-arch` 把 `hf_overrides={"architectures": ["NoSuchForCausalLM"]}` 传给 `ModelConfig`，真实输出（节选，Supported architectures 的 `dict_keys([...])` 列表很长，已截断）：

```text
pydantic_core._pydantic_core.ValidationError: 1 validation error for ModelConfig
  Value error, Model architectures ['NoSuchForCausalLM'] are not supported for now. Supported architectures: dict_keys([...])
```

**根因**：`vllm/model_executor/models/registry.py:1347-1378` 的 `_raise_for_unsupported` 会抛出下列 `ValueError` 之一，再由 Pydantic 包成 `ValidationError`；它区分四种情况：

1. 架构在支持列表里但导入失败：`Model architectures [...] failed to be inspected. Please check the logs for more details.`（`:1350-1354`）。
2. 架构以前支持过、现在移除：`Model architecture ... was supported in vLLM until ...`（`:1357-1365`）。
3. 架构在 out-of-tree 列表：`Model architecture ... is not supported in-tree anymore. Please install the plugin ...`（`:1366-1373`）。
4. 完全未知：`Model architectures [...] are not supported for now.`（`:1375-1378`）。

**诊断**：先验证 HF config 中的 `architectures` 字段是否拼写正确、是否与 vLLM 支持列表匹配；再查看启动日志里的模型解析行（如 `Resolved architecture: OPTForCausalLM`）和导入异常。`failed to be inspected` 要看上层 ImportError/共享库错误，不要把它当成「换模型名」即可解决。

**修复**：

- 使用支持列表中的模型；若模型来自新架构，安装对应 vLLM 版本或 out-of-tree 插件。
- 若推理的是自定义/修改后模型，需实现或注册模型类，并保证配置/权重映射正确；这不是 `max_model_len` 之类的参数能修复的。
- 在评测/改写模型时，保留原始 config 并核对 `architectures`，避免 `hf_overrides` 写错导致伪「不支持」。

## 案例 4：spawn 子进程与缺少 main guard

**症状**：`--case spawn` 故意在模块顶层创建 `LLM(...)`，没有 `if __name__ == "__main__":`。真实错误核心（节选；脚本会截断长 stderr）为：

```text
RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase.
...
RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): ...
```

**根因**：V1 用多进程执行器。API server 进程管理显式使用 `multiprocessing.get_context("spawn")`（`vllm/v1/utils.py:205`），引擎子进程通过 `get_mp_context()` 按 `VLLM_WORKER_MULTIPROC_METHOD` 选择上下文（`vllm/utils/system_utils.py:196-211`）。`spawn` 会重新导入主模块；如果模块顶层直接执行 `LLM(...)`，子进程导入时会再次创建引擎，Python 的 bootstrapping 保护因此拒绝启动。`docs/usage/troubleshooting.md:231-285` 给出了同样的错误说明与写法修复。

**诊断**：

- traceback 最上方出现 `bootstrapping phase`、`freeze_support`、`if __name__`；最外层有 `Engine core initialization failed. See root cause above.`（包装位置 `vllm/v1/engine/utils.py:1494-1503`）。
- 检查脚本中 `LLM(...)`、`vllm serve` 或任何会启动子进程的调用是否位于模块顶层；入口应放进 `if __name__ == "__main__":` 调用的函数里（`29_repro_errors.py` 的 `CASE_SCRIPTS["max-len"]` 就是这种结构）。

**修复**：把入口包进 `if __name__ == "__main__":`，并只在该分支调用函数；不要在模块顶层直接创建 `LLM`。在 Linux 上 `freeze_support()` 对普通脚本不是关键，关键是 main guard；Jupyter/交互式环境中不要把多进程引擎的创建放在会被重复导入的模块顶层。

## 案例 5：CPU 内存预算不足（OOM 路径）

**症状**：`--case memory` 用 `gpu_memory_utilization=0.92` 启动，真实报错（节选；可用内存随共享机器状态漂移）：

```text
RuntimeError: Worker failed with error 'Available memory on node 0 (10.3/15.02 GiB) on kv cache allocation is less than requested memory for kv (12.47/13.82 GiB). Reduce CPU memory used by other processes.'
```

**根因**：CPU worker 在 `vllm/v1/worker/cpu_worker.py:72-78` 计算 `requested_cpu_memory = ceil(total_memory × memory_fraction)`；随后 `determine_available_memory()`（`:185-255`）读取节点 `available_memory`，并令 `requested_memory_for_kv = requested_cpu_memory - 当前 worker RSS`。当 `requested_memory_for_kv > available_memory` 时，`:235-244` 抛出这条错误。若 worker 自身 RSS 已经超过预算，则走另一条分支，提示 `The worker already uses ...` 并建议提高 `--gpu-memory-utilization` 或显式设置 KV 大小（`:218-234`）。这里的 `gpu_memory_utilization` 在 CPU 上控制的是 host RAM 预留比例，不是 CUDA 显存。

**诊断**：

- 日志中的 `Auto set (a/total) GiB for KV cache ... b GiB requested ... c GiB non-kv`：先比较 `requested` 与当前 available memory，再看非 KV 占用（权重、运行时、其他进程）。
- 在宿主机执行 `free -h`、`ps`，检查是否还有别的 vLLM worker；`gpu_memory_utilization` 越大，要求的预留越接近总内存，越容易失败。
- 若报错说 `worker already uses ... more than ... reserved`，说明不是外部内存不足，而是预算本身太小；此时应提高比例或改用显式 KV 大小，而非继续释放其他进程。

**修复**：

- 课程默认：`gpu_memory_utilization=0.4`，本机一次真实启动约 `6.01 GiB` worker 预算、KV 约 `4.69 GiB` 对应 `136,576 tokens`（随机器状态变化）。
- 显式控制：`--kv-cache-memory-bytes` 或 CPU 环境变量 `VLLM_CPU_KVCACHE_SPACE=<GiB>`；平台层会把该环境变量写入 `cache_config.kv_cache_memory_bytes`（`vllm/platforms/cpu.py:358-361`），从而绕过比例估算（`vllm/config/cache.py:382-389`）。
- 同时缩小 `max_model_len`、`max_num_seqs` 或 `max_num_batched_tokens`，从需求侧降低 KV 占用；细节见 [Ch 11 — KV cache 初始化与容量规划](./11-kv-capacity-planning.md)。
- 真正的 GPU OOM（`torch.OutOfMemoryError`、CUDA allocation failure）是另一条路径；本机无可用 GPU，相关修复标 `guided`，见 `docs/configuration/conserving_memory.md`。

## 案例 6：`Torch not compiled with CUDA enabled`（issue #62484）

**症状**：本机不设置 `TRITON_DEFAULT_BACKEND=cpu` 时，CPU 引擎在随机采样路径里出现：

```text
RuntimeError: Worker failed with error 'Torch not compiled with CUDA enabled'
```

复现命令（脚本的 `cuda` case 会主动移除 `TRITON_DEFAULT_BACKEND`，保留可见 NVIDIA 驱动）：

```bash
.scratch/vllm-env/bin/python ml/vllm/code/29_repro_errors.py --case cuda
```

**根因**：本机安装了 `torch 2.14.0+cpu`（`torch.cuda.is_available()` 为 `False`），但操作系统能看到 NVIDIA 驱动。未设置 CPU Triton 后端时，Triton 会从 NVIDIA 驱动推断后端；CPU 随机采样路径在 `vllm/v1/worker/cpu/sampler.py:260-274` 调用 `gumbel_sample`（`vllm/v1/worker/cpu/gumbel.py:9-31`），而 `vllm/_cpu_ops.py:240-250` 的 CPU ops 路径会进入需要 CUDA 的 Triton 环境，于是报出「Torch 未编译 CUDA」。这是 vLLM issue #62484 描述的环境交互问题，不是「需要安装 GPU 版 torch」的提示，也不是模型或采样参数错误。

**诊断**：

- 检查环境变量 `TRITON_DEFAULT_BACKEND` 是否等于 `cpu`、`CUDA_VISIBLE_DEVICES` 是否为空；
- 检查 `torch.__version__` 与 `torch.cuda.is_available()` 应为 `2.14.0+cpu False`；
- traceback 若包含 `gumbel_sample` 与 `_cpu_ops`，而机器没有可用 CUDA，基本可判定此问题。本复现使用 `temperature=0.7`，会进入 `CPURandomSampler` 的 `gumbel_sample` 路径。

**修复**：按课程命令同时设置两个环境变量（`TRITON_DEFAULT_BACKEND=cpu` 已在实验台命令中导出）。也可以临时设置 `CUDA_VISIBLE_DEVICES=""` 隐藏驱动，让 Triton 不选择 NVIDIA 后端；不要把 CPU wheel 换成 CUDA 版 torch 来「修复」它。Ch 00/28 的所有 CPU 运行都把 `TRITON_DEFAULT_BACKEND=cpu` 作为前置条件。

## 案例 7：CPU 的 oneDNN linear 回退警告

**症状**：CPU 启动日志出现（来自 Ch 28 基准运行的真实日志）：

```text
WARNING ... [utils.py:909] Failed to create oneDNN linear, fallback to torch linear. Exception: could not create a primitive descriptor for the matmul primitive. Run workload with environment variable ONEDNN_VERBOSE=all to get additional diagnostic information.
```

这条是 **warning 而不是 fatal error**，模型仍会继续加载并生成。

**根因**：CPU 线性层尝试用 oneDNN 构造 matmul primitive，当前 CPU/后端组合无法创建 descriptor 时捕获 `RuntimeError`，打印 warning 并把 `layer.cpu_linear` 设为 `torch.nn.functional.linear` 回退（`vllm/model_executor/layers/utils.py:906-920`）。本机是 i7-7700（AVX2，无 AVX512），属于能力受限路径，因此这类回退不奇怪。

**诊断**：看 `lscpu` 的 `avx512f`/`avx2` 标志；设置 `ONEDNN_VERBOSE=all` 可按提示查看 oneDNN 细节；检查后续是否打印模型成功生成，以及后续所选 backend 表。若只是吞吐低于预期，回退是性能解释之一；若进程退出，则应看真正的错误行，而不是这条 warning。

**修复**：学习与调试时可忽略；若要在支持 AVX512 的机器上获得 oneDNN 加速，换到支持硬件/构建环境并重新测。不要为了消除 warning 而修改 vLLM 源码或安装不匹配的依赖；调试结束后关闭 `ONEDNN_VERBOSE`，避免生产日志膨胀。

## 案例 8：KV block 耗尽、抢占与排队（源码与指标诊断）

这一条 **没有在本机 opt-125m 小流量中复现**：本机 135k+ token KV 容量、`max_model_len=256`、单请求运行，远未逼近抢占；因此以下依据 v0.35.0 源码、官方文档与 Ch 27 的指标口径，GPU 端实际观测属于 `guided`。

**症状**：日志出现类似 `Sequence group ... is preempted by PreemptionMode.RECOMPUTE mode because there is not enough KV cache space` 的 warning；在线指标表现为 `vllm:kv_cache_usage_perc` 接近 1、`vllm:num_requests_waiting` 上升、`vllm:num_preemptions`（HTTP 暴露常带 `_total`）持续增长，单请求 `vllm:request_num_preemptions` 出现非零桶。

**根因**：调度器在 running 循环里调用 `kv_cache_manager.allocate_slots`，失败后选出 victim（priority 策略按优先级/到达时间，FCFS 取 `running[-1]`）并抢占，交给 `_preempt_request`（调用在 `vllm/v1/core/sched/scheduler.py:918-1001`，函数定义在 `:1877`）。V1 默认 `PreemptionMode.RECOMPUTE`，恢复时从零重算，而不是 V0 的 swap（`docs/configuration/optimization.md:65-85`）。被抢占的请求从 running 移到 waiting，因此用户侧看到延迟上升和排队。

**诊断**：

1. 先看指标组合：`kv_cache_usage_perc` 高 + `num_requests_waiting` 高 + preemption 计数增长 → KV 容量/准入压力；若 `kv_cache_usage_perc` 不高但 waiting 高，检查 `max_num_seqs`、`max_num_batched_tokens` 或 CPU/前端阻塞，不要盲目加显存。
2. 看日志中的 `PreemptionMode.RECOMPUTE` 与 `total_cumulative_preemption_cnt`，并开启 `vllm:num_requests_running`、`vllm:num_requests_waiting`、`vllm:num_preemptions` 的监控（指标定义见 `vllm/v1/metrics/loggers.py:542,552,634,753,1024`）。
3. 对照容量日志：`CPU KV cache size` 或 `GPU KV cache size` 与 `Maximum concurrency`；检查 `max_model_len` 是否拉高导致每条请求占用更多 block。

**修复**（按优先级）：

- 降低并发需求：减小 `max_num_seqs`、`max_num_batched_tokens`，或限制 `long_prefill_token_threshold`；
- 增加 KV 容量：CPU 用合适的 `gpu_memory_utilization` 或显式 KV 大小；GPU 上按官方文档留足内存或增加卡/TP/PP（`guided`）；
- 缩短请求上下文（`max_model_len`）或避免把大 batch 与超长 prompt 同时压入；
- 调参后用 [Ch 27 — 指标与可观测性](./27-metrics-and-observability.md) 的指标和 [Ch 14 — 抢占与恢复](./14-preemption-and-recovery.md) 的状态机复测，确认 preemption 归零而不是只看平均延迟。

## 启动 hang、模型加载失败与分布式故障（`guided`）

### 下载或加载 hang

`docs/usage/troubleshooting.md:8-19` 给出排查顺序：若模型未缓存，网络下载可能很慢；先用 `hf` CLI 下载并传本地路径，隔离下载问题。若模型已在本地但加载慢，检查磁盘/网络文件系统、CPU RAM 与 swap；临时用 `--load-format dummy` 跳过真实权重，判断瓶颈是否在权重加载或后续图/内存初始化。本机模型已缓存，未运行 dummy 实验，这部分为 `guided`。

### 模型 failed to be inspected 与 not supported 的区别

`docs/usage/troubleshooting.md:310-344` 列出两种不同错误：

- `Model architectures [...] failed to be inspected`：架构理论上支持，但导入/加载失败；常见于缺依赖、二进制不匹配或损坏安装。先看上方 root cause 的 ImportError 或动态库错误。
- `Model architectures [...] are not supported for now`：注册表没有这个架构（或已废弃/迁移到插件）。检查模型名、架构拼写、vLLM 版本与模型解析配置。

若模型在官方支持列表中却报 not supported，可检查 model resolution（`docs/configuration/model_resolution.md`）并显式指定实现；仍无法解决时收集完整启动日志、配置与版本信息。

### 多卡/分布式（`guided`）

本机没有满足 CC ≥ 7.5 的可用 GPU，也没有多卡环境，不能真实复现以下错误：

- **NCCL 初始化/通信失败**：如 `ncclCommInitRank` 或跨节点通信错误；检查 `NCCL_DEBUG=TRACE`、网络接口、`NCCL_P2P_DISABLE` 等临时诊断变量（见 `docs/usage/troubleshooting.md:219-229` 与 `docs/serving/distributed_troubleshooting.md:5-11`）。
- **Ray 资源不匹配**：`Error: No available node types can fulfill resource request` 常与多 IP 节点选错地址有关；用 `VLLM_HOST_IP`、`ray status`、`ray list nodes` 核对（`docs/serving/distributed_troubleshooting.md:9-11`）。
- **多卡启动 hang / NCCL 通信**：确认所有节点环境一致、容器镜像一致、端口/网络可达；先跑单机单卡基线，再逐级增加 TP/PP/DP，定位是模型加载、进程启动还是集合通信问题。
- **sleep mode 在不支持平台报错**：`ModelConfig` 检查 `current_platform.is_sleep_mode_available()`，不支持时抛 `ValueError: Sleep mode is not supported on current platform.`（`vllm/config/model.py:704-718`）；当前 CPU 平台应视为不支持，详见 [Ch 30 — 分布式部署与扩展](./30-distributed-serving.md)。

## 底层机制：错误按启动顺序抛出

下面是一条真实 CPU 启动链上的错误发生顺序（本机可复现的部分用实测，GPU/分布式用 `guided`）：

| 阶段 | 典型错误 | 抛出位置/证据 | 诊断入口 |
| --- | --- | --- | --- |
| 环境 | `Torch not compiled with CUDA enabled` | CPU torch + NVIDIA 驱动 + 未设 Triton CPU 后端 | `TRITON_DEFAULT_BACKEND`、`torch.cuda.is_available()`、traceback |
| 配置 | `max_model_len ... greater than derived` | `vllm/config/model.py:2928-2948` | HF `max_position_embeddings`、`ModelConfig` |
| 配置 | `CacheConfig` `gpu_memory_utilization` 越界 | `vllm/config/cache.py:220` | 传入值范围 `(0, 1]` |
| 输入 | chat template 缺失 | `vllm/renderers/hf.py:894-954` | tokenizer `chat_template`、请求端点 |
| 模型 | 架构不支持 / 导入失败 | `vllm/model_executor/models/registry.py:1347-1378` | `architectures`、启动日志、ImportError |
| 进程 | spawn bootstrapping / main guard | `vllm/v1/utils.py:205`、`vllm/utils/system_utils.py:196-211` | 顶层代码、`if __name__ == "__main__"` |
| 内存 | `Available memory ... less than requested` | `vllm/v1/worker/cpu_worker.py:235-244` | available memory、RSS、`gpu_memory_utilization` |
| 运行时 | KV 不足导致 preemption | `vllm/v1/core/sched/scheduler.py:918-1001` | preemption 日志、KV/等待指标（Ch 27） |
| 分布式 | NCCL/Ray 初始化失败 | `docs/usage/troubleshooting.md`、`docs/serving/distributed_troubleshooting.md` | `NCCL_DEBUG`、`VLLM_HOST_IP`、节点资源（`guided`） |

这里最关键的是「**先校验，后启动；先子进程，后内存 profiling；先 running，后 waiting**」：

- 配置类错误通常在加载权重前就失败，例如 `max_model_len` 与 `CacheConfig`；这类错误信息明确，优先按字段修复。
- `spawn` 错误发生在 EngineCore/Worker 启动阶段，外层 `Engine core initialization failed`（`vllm/v1/engine/utils.py:1494-1503`）只是包装；真正的 bootstrapping 原因在它上面。
- CPU 内存错误发生在 worker warmup 之后，因为此时 RSS 已包含权重和运行时；所以日志里会同时看到 `Auto set` 与 `requested` 数字。
- 运行时抢占不是启动错误，而是 KV 容量与调度需求不匹配；需要结合指标与配置一起看。

一段真实的 CPU 内存判断逻辑（`vllm/v1/worker/cpu_worker.py:235-244`，源码摘录）：

```python
            if requested_memory_for_kv > available_memory:
                raise ValueError(
                    f"Available memory on node {cpu_core.numa_node} "
                    f"({format_gib(available_memory)}/"
                    f"{format_gib(memory_status.total_memory)} GiB) on kv cache"
                    f" allocation is less than requested memory for kv "
                    f"({format_gib(requested_memory_for_kv)}/"
                    f"{format_gib(self.requested_cpu_memory)} GiB). "
                    "Reduce CPU memory used by other processes."
                )
```

## 对比与取舍

| 故障 | 快速绕过 | 根治方向 | 风险 |
| --- | --- | --- | --- |
| `max_model_len` 超限 | 降低长度 | 换支持长上下文的模型/训练目标 | 设 `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` 可能 NaN/越界 |
| 无 chat template | 改用 `/v1/completions` | 用 instruct 模型或显式模板 | 直接信任请求模板有安全风险 |
| 不支持的架构 | 换模型 | 安装插件/实现模型类/升级版本 | 伪造 `architectures` 不能生成正确权重 |
| spawn 错误 | 每次改 terminal 运行方式无效 | 加 main guard，封装 `main()` | 只在 notebook/命令行碰运气不可复现 |
| CPU 内存不足 | 降 `gpu_memory_utilization` | 设显式 KV 大小、清理共驻进程、减小需求 | 降太多导致 KV 容量不足，影响并发 |
| CUDA-enabled 报错 | 加 `TRITON_DEFAULT_BACKEND=cpu` | 修正环境交互，避免误装 CUDA torch | 忘记环境变量会重新出现 |
| oneDNN 回退 | 忽略 warning | 换支持硬件/正确构建 | 误把 warning 当致命错误，浪费排查 |
| KV 抢占 | 降并发 | 增加容量或优化负载形状 | 盲目加卡/加预算可能引入通信或 OOM |

诊断的取舍原则是：**先消除误报和分类错误，再改参数**。如果一个错误能由配置校验提前发现（如 `max_model_len`、`CacheConfig`），就不要等运行到内存分配；如果它是环境交互问题（如 #62484），就固定环境，不要改模型；如果它是容量/调度问题（抢占），就先看指标和容量账本，再决定加资源还是减需求。

## 踩雷集锦

1. **错误直觉：`Torch not compiled with CUDA enabled` 说明需要安装 CUDA 版 torch 或 GPU。→ 正确认识：本机是 CPU wheel + 可见 NVIDIA 驱动导致的 Triton 后端选择问题（issue #62484）；设置 `TRITON_DEFAULT_BACKEND=cpu`（或隐藏设备）即可，换 torch 反而破坏课程环境。
2. **错误直觉：模型不支持 4096 上下文，设 `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` 就能安全扩长。→ 正确认识：该变量跳过校验，不改变位置编码/注意力实现；RoPE 超长可能 NaN，绝对位置编码可能数组越界。先看模型真实 `max_position_embeddings`。
3. **错误直觉：`LLM(...)` 写在脚本顶层也能跑，报错时换输命令即可。→ 正确认识：V1 的 spawn 会重新导入主模块；必须把入口放进 `if __name__ == "__main__":`，否则子进程会递归启动。`Engine core initialization failed` 只是外层包装。
4. **错误直觉：CPU 上的 `gpu_memory_utilization` 管显存，调大能解决内存不足。→ 正确认识：它控制 CPU 上的 host RAM 预留比例（`cpu_worker.py:72-78`）；0.92 会要求约 13.82 GiB，超过共享机器可用内存时直接报 KV 内存不足。应改用 0.4 或显式 KV 大小。
5. **错误直觉：看到 `Failed to create oneDNN linear` 就认为环境坏了。→ 正确认识：这是可回退的 warning（`layers/utils.py:906-920`），模型会改用 `torch.nn.functional.linear`；只会影响 CPU 性能，不是启动失败原因。
6. **错误直觉：`kv_cache_usage_perc` 高或 `num_requests_waiting` 高，只要加显存就行。→ 正确认识：先看 `num_preemptions`、running/waiting 与 `max_num_seqs`/预算；等待可能来自并发上限或 token budget，不是 KV 不足。抢占是运行中容量不足的信号，需要结合 Ch 14/27 的状态与指标。

## 进阶：再往深一层

### 诊断环境变量与日志

`docs/usage/troubleshooting.md:54-62` 建议按需使用：

- `VLLM_LOGGING_LEVEL=DEBUG`：打印详细解析与调度日志；**解决后关闭**，否则日志/性能受影响。
- `VLLM_LOG_STATS_INTERVAL=1`：更频繁打印 running/waiting 与 cache 状态，用来判断卡在队列还是执行。
- `VLLM_TRACE_FUNCTION=1`：记录函数调用轨迹，文档明确警告会显著拖慢 token 生成，只在必要时短时使用。
- `CUDA_LAUNCH_BLOCKING=1`：GPU 路径下定位哪个 kernel 出错；本机 CPU，`guided`。
- `VLLM_GPU_SYNC_CHECK=error`：检查意外 GPU-CPU 同步（`troubleshooting.md:66-74`），`guided`。

日志前缀同样重要：`MainProcess` 对应前端/LLM 入口，`EngineCore` 对应调度与 KV 管理，`Worker` 对应模型执行与内存 profile。看到 `Worker` 的 `gpu_memory_utilization` 报错，不应先去改 HTTP server 配置。

### 子进程隔离与可重复复现

`29_repro_errors.py` 的做法值得复用：每个 case 用临时脚本或 `-c` 运行避免污染当前进程；`Popen(..., start_new_session=True)` 创建新进程组，超时后 `os.killpg` 清理整个子进程树，避免残留 `EngineCore`/`Worker`；合并 `stdout`/`stderr` 后搜索预期错误标记，超时与非零退出分别记录；长输出只留尾部并明确标记节选。

### 指标与日志交叉验证

遇到「服务变慢」而不是「启动失败」时，回到 [Ch 27 — 指标与可观测性](./27-metrics-and-observability.md)：`vllm:num_requests_running` 与 `vllm:num_requests_waiting` 区分执行与排队；`vllm:kv_cache_usage_perc` 看 KV 压力；`vllm:num_preemptions`（HTTP `_total`）与 `vllm:request_num_preemptions` 区分累计计数与单请求次数；TTFT/TPOT histogram 与日志中的 `preemption` warning 一起判断是队列、prefill 还是 decode 问题。若只有单个请求慢、没有排队与抢占，优先检查 CPU 竞争、oneDNN 回退、模型长度与采样参数；若多个请求同时变慢且 waiting 持续上升，检查预算、KV 容量和前端 CPU。

### `guided` 边界说明

本机可真实复现并写入本章的只有：配置校验（`max-len`、`unsupported-arch`）、tokenizer 模板缺失、spawn 错误、CPU 内存不足、Triton CUDA 错误、oneDNN 回退；以及不加载重引擎的 `--list`/正常配置校验。以下内容未在本机实测，只依据 v0.35.0 文档/源码：GPU OOM 与显存调优、多卡 TP/PP/DP/EP、NCCL/Ray 分布式故障、KV connector/offload、sleep mode、真实抢占场景（opt-125m 未触发）。

## 动手练习

1. 运行 `29_repro_errors.py --case fast` 与分别的 `--case max-len`、`--case chat-template`、`--case unsupported-arch`，把每个错误归类到「配置校验 / 输入 / 模型注册表」三层，并写出对应的最小修复。
2. 运行 `--case spawn` 一次，观察 traceback 中的 bootstrapping 文本与 `Engine core initialization failed` 包装；把临时生成的脚本改成带 `if __name__ == "__main__":` 的结构（只做静态对照也可），说明为什么嵌套函数的 `main()` 调用能避免递归。
3. 运行 `--case memory`，记录本次日志中的 available memory、requested memory 与 KV 预算；然后只用环境变量 `VLLM_CPU_KVCACHE_SPACE=2` 或 `gpu_memory_utilization=0.4` 提出一个修复方案，并估计 KV 容量会怎样变化（可用 `28_benchmark_cpu.py --mode audit` 验算）。
4. 在自己的机器上对比「设置 `TRITON_DEFAULT_BACKEND=cpu`」与「不设置」的差异（注意先确保没有其他 vLLM 引擎在运行）；记录环境变量、`torch.__version__`、`torch.cuda.is_available()` 与错误是否复现。
5. 阅读 Ch 27/14 的指标与状态机，写出一个只依赖 Prometheus 指标的诊断流程，区分以下两种现象：A. `num_requests_waiting` 高但 `kv_cache_usage_perc` 低；B. `kv_cache_usage_perc` 高且 `num_preemptions_total` 持续增长。

## 本章重点整理

- 诊断顺序按「环境 → 配置 → 输入/模型 → 进程/内存 → 运行时/分布式」分层；先看 root cause，再看外层包装错误。
- `max_model_len` 超限由 `ModelConfig` 在启动前拦截；`VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` 不是安全的通用解法。
- OPT-125m 没有 chat template；聊天端点需要模板或 instruct 模型，原始补全可用 `/v1/completions`。
- 架构错误分「failed to be inspected（导入失败）」与「not supported for now（未注册）」；修复方向不同。
- V1 使用 spawn，脚本必须有 main guard；`Engine core initialization failed` 常只是包装。
- CPU 上的 `gpu_memory_utilization` 是 host RAM 预留比例；0.92 在共享 15 GiB 机器上可能直接导致 `Available memory ... less than requested memory for kv`。
- CPU wheel + 可见 NVIDIA 驱动会让 Triton 选错后端，出现 `Torch not compiled with CUDA enabled`；用 `TRITON_DEFAULT_BACKEND=cpu` 规避（issue #62484）。
- oneDNN 回退是可恢复的 warning，不是模型损坏；KV 抢占是运行时容量问题，应结合指标与预算修复。
- 本章可实测的是本地 CPU 错误复现与配置校验；GPU、多卡、分布式、真实抢占与 sleep mode 为 `guided`。

## 自我检核

- [ ] 我能把一条报错映射到环境、配置、输入、模型、进程/内存或运行时中的一层。
- [ ] 我能解释 `Engine core initialization failed` 为什么不能直接当成根因。
- [ ] 我知道 `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` 跳过了什么，以及它不改变什么。
- [ ] 我能写出带 `if __name__ == "__main__":` 的最小 vLLM 脚本，并说明 spawn 为何需要它。
- [ ] 我能根据 `Auto set ... requested ...` 与 `CPU KV cache size` 判断 CPU 内存预算问题。
- [ ] 我能说明 issue #62484 的触发条件、修复环境变量，以及为什么不是要装 GPU 版 torch。
- [ ] 我能区分 oneDNN 回退 warning 与真正的启动失败。
- [ ] 我能用 running/waiting、KV 使用率与 preemption 指标区分排队、预算不足与 KV 抢占。

## 延伸阅读

- **[vLLM v0.35.0 Troubleshooting 文档](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/usage/troubleshooting.md)** — 读哪里：`Hangs downloading/loading a model`（8–19 行）、`Enable more logging`（54–74 行）、`Python multiprocessing`（231–285 行）、`Model failed to be inspected` / `Model not supported`（310–344 行）；能学到什么：官方故障隔离顺序、spawn 的 main guard 写法、日志调试变量与模型注册错误的区分；前提：Ch 25 的服务栈与 Ch 04 的 V1 进程模型。
- **[vLLM issue #62484](https://github.com/vllm-project/vllm/issues/62484)** — 读哪里：问题描述、环境信息与讨论中的规避方式；能学到什么：为什么 CPU wheel 与可见 NVIDIA 驱动组合会让 Triton 选错后端，以及 `TRITON_DEFAULT_BACKEND=cpu` 的作用边界；前提：了解本机 `torch` 是 CPU 构建、`nvidia-smi` 仍可见（Ch 00）。
- **[vLLM v0.35.0 FAQ](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/usage/faq.md)** — 读哪里：多模型单端口、embedding 模型、输出变化与缓解策略；能学到什么：区分「报错」与「行为差异」（例如同一请求不同 batching 下的 logprobs/输出波动），以及 `float32`/`float16` 的取舍；前提：已理解 Ch 27 的统计与批处理差异。
- **[vLLM v0.35.0 Conserving Memory 文档](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/configuration/conserving_memory.md)** — 读哪里：TP、量化、`max_model_len`/`max_num_seqs`、CUDA graph 与 CPU 缓存设置；能学到什么：OOM 时的官方缓解顺序，并与本章 CPU 内存错误修复和 Ch 28 调优旋钮相互印证；前提：已读 Ch 11 的 KV 容量账本。
- **[vLLM v0.35.0 分布式故障排查](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/serving/distributed_troubleshooting.md)** — 读哪里：跨节点 GPU 通信检查、Ray `No available node types`、多 IP 与 `VLLM_HOST_IP`、可观测性工具；能学到什么：多卡/多节点下的网络、Ray 与 NCCL 排查入口（本章因无 GPU 环境标 `guided`）；前提：已读 [Ch 30 — 分布式部署与扩展](./30-distributed-serving.md) 的拓扑与进程模型。

→ [Ch 30 — 分布式部署与扩展](./30-distributed-serving.md)
