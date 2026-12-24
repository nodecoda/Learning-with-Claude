# Ch 24 — 编译与图捕获：torch.compile、piecewise graph 与 V1 的编译边界

> **目标**：看懂 vLLM 0.35.0（V1）如何在模型前向上叠加两层优化：`torch.compile`（Dynamo 捕图 + 后端编译）与 CUDA Graph（固定形状的 kernel 序列捕获与重放）。能读懂 `CompilationConfig`/`CompilationMode`、`splitting_ops`、`PiecewiseBackend`、`CUDAGraphWrapper`、`CUDAGraphMode` 与 `@support_torch_compile`，理解为什么 V1 默认 `VLLM_COMPILE` 与 `FULL_AND_PIECEWISE`、为什么 attention 被切出 CUDA Graph、以及 `enforce_eager=True` 与 CPU 平台分别改了什么。

> **环境**：vLLM 0.35.0（V1 引擎，V0 已弃用），Linux x86_64 CPU 后端（`vllm 0.35.0+cpu`、`torch 2.14.0+cpu`，Python 3.14.4；i7-7700 AVX2、无 AVX-512；可见 GTX 1050 但 compute capability 6.1 < vLLM 要求的 7.5）。本章实测来自 `ml/vllm/code/24_compile_demo.py`，在 CPU 上运行 Dynamo/`torch.compile`；没有启动 vLLM 引擎，也没有 CUDA。所有 CUDA Graph 捕获/重放、GPU Inductor 性能、attention backend 的 CUDA Graph 能力与多卡编译行为标 `guided`，依据源码与官方设计文档说明，不伪造 GPU 输出。

> 如果对 V1 的 `EngineCore`/`ModelRunner` 结构不熟，先回看 [Ch 04 — vLLM V1 全景架构](./04-v1-architecture-map.md) 与 [Ch 18 — ModelRunner 与输入张量](./18-model-runner-inputs.md)；对 attention backend 的接口与能力声明不熟，回看 [Ch 20 — Attention Backend 体系](./20-attention-backends.md)；对量化 kernel 与自定义 op 的交互不熟，回看 [Ch 23 — MoE、量化与低精度](./23-moe-and-quantization.md)。

## 为什么需要这个？

LLM 推理的前向是一个由几十到上千个小算子组成的 Python 程序：embedding、LayerNorm/RMSNorm、QKV 投影、RoPE、KV cache 写入、attention、输出投影、MLP 的 gate/up/down、残差、采样前 logits 变换。在 eager 模式下，每生成一个 token 或每处理一个 prefill batch，PyTorch 都要：

- 在 Python 层遍历模型模块，执行控制流与 shape 计算；
- 为每个算子单独做 dispatcher 查找与 kernel launch；
- 在 GPU 上产生大量小的 kernel launch，CPU 端的发射开销可能远大于 kernel 自身执行时间。

两种互补的优化针对这两个瓶颈：

1. **`torch.compile`（编译）**：用 TorchDynamo 把 Python 前向捕获成 FX 计算图，在图上做算子融合、常量折叠、内存规划与代码生成（默认 Inductor 后端）。它减少的是「Python 开销 + 小算子数量 + 中间张量读写」。
2. **CUDA Graph（图捕获）**：把一段连续 GPU kernel 发射序列捕获成一个可重放的图，重放时由 CUDA runtime 一次性提交，绕过逐个 kernel 的 CPU 发射。它减少的是「kernel launch 的 CPU 开销」，但要求输入/输出地址与形状稳定。

把两者用在 LLM 上有一个核心矛盾：**LLM 推理的形状是动态的**。 

- prefill 的 token 数随 prompt 长度变化，可以是 10、137、4096；
- decode 的 batch 大小随调度变化，可以是 1、8、64；
- chunked prefill 会把 prefill 与 decode 混在同一批（[Ch 12](./12-continuous-batching.md)、[Ch 13](./13-v1-scheduler-source.md)）；
- attention 需要读取 `block_table`、`slot_mapping` 与 KV cache，形状和寻址依赖后端与批次组成（[Ch 18](./18-model-runner-inputs.md)、[Ch 20](./20-attention-backends.md)）。

如果对整个模型做一次「固定形状」的 CUDA Graph，几乎不可行：每个新 batch 形状都要重新捕获，或者被迫 padding 到巨大的统一形状。V1 的解法是 **piecewise compilation + piecewise CUDA graph**：

```text
完整模型前向
  │
  ├─ 注意力之前的 token-wise 段（embedding/norm/QKV 投影/RoPE 等）
  ├─ attention（形状与 KV 寻址复杂，切出图，按 backend 能力决定是否也捕获）
  ├─ 注意力之间的 token-wise 段（MLP、残差、norm 等）
  ├─ attention
  └─ ... 直到 LM head / logits
```

由 `splitting_ops` 在 attention 处把 FX 图切成多段，每段用 Inductor 编译；再用 `CUDAGraphMode` 对每段（或对 uniform decode 的整图）做 CUDA Graph 捕获。attention 留在图外按 eager/后端 kernel 执行，从而保留对动态形状与各种 attention backend 的兼容性。`docs/design/torch_compile.md:250-252` 把这一思路写得很直接：attention 操作通常不是 CUDA Graph 兼容的，而 attention 之间的计算是 token-wise、适合 graph；所以让 attention 在 eager 下运行，其余部分放进 CUDA Graph。

这章还要回答一个常见困惑：**为什么 CPU 环境里 `enforce_eager=True` 会打印一条「禁用 compile、CUDA Graph 与 JIT warmup」的日志，而 CPU 默认配置里又写着 `DYNAMO_TRACE_ONCE`？** 这是两个不同的配置层：V1 的默认编译模式是 `VLLM_COMPILE`，CPU 平台会把它改写成 `DYNAMO_TRACE_ONCE` 并清空 CUDA Graph 捕获尺寸；如果用户显式传 `enforce_eager=True`，`VllmConfig` 在后处理阶段直接把 mode 与 cudagraph mode 置为 `NONE`。本章会把这两条路径对齐。

本章的边界：它 **不深入** TorchDynamo/Inductor 的编译器实现（想读编译器栈可去 `compilers/inductor_deep_dive` 与 `compilers/triton_source_deep_dive`）；**不解释** CUDA Graph 的驱动层 API 细节（见 `parallel/gpu_cuda`）；**不负责** 服务层进程与部署（见 [Ch 25](./25-serving-stack.md)）。它聚焦 vLLM 0.35.0 的配置语义、图切分、捕获/重放流程、失败边界与 CPU/GPU 差异。

## 先建立直觉

把一次模型前向从 Python 代码到 GPU 执行的路径画成四层，先分清各自的作用：

```text
第 0 层：eager PyTorch
  Python 模块调用 → 每个 op 单独 dispatch → 每个 kernel 单独 launch

第 1 层：torch.compile / Dynamo 捕获
  Python bytecode → TorchDynamo → FX Graph
  ├─ 图断点（graph break）：Python 控制流/不支持的操作 → 拆成多个子图
  └─ fullgraph=True：任何断点都报错

第 2 层：backend 编译（Inductor 等）
  FX Graph → 融合/调度/代码生成 → compiled callable
  （vLLM 的 VLLM_COMPILE 模式还加入自定义 passes、splitting_ops、piecewise）

第 3 层：CUDA Graph 捕获与重放（仅 GPU）
  固定 shapes/地址的 kernel 序列 → torch.cuda.graph 捕获 → cudaGraphLaunch replay
  ├─ 捕获尺寸（capture sizes）/ BatchDescriptor
  └─ 不匹配时回退到 eager
```

V1 的默认路径在 GPU 上基本是：

```text
@support_torch_compile 模型
  → fullgraph=True 的 torch.compile（无断点）
  → VllmBackend 切分成 piecewise 子图（按 splitting_ops，通常是 attention）
  → 每个 piece 交给 PiecewiseBackend 编译（compile ranges）
  → CUDAGraphWrapper 按 (mode, BatchDescriptor) 捕获/重放
  → attention 等不在图内的操作由 attention backend 执行
```

几个关键术语先给出定义与出处：

| 术语 | 含义 | 源码/文档锚点 |
|---|---|---|
| `CompilationMode` | 编译策略：`NONE=0`、`STOCK_TORCH_COMPILE=1`、`DYNAMO_TRACE_ONCE=2`、`VLLM_COMPILE=3` | `vllm/config/compilation.py:36-47`、`:570-580` |
| `CompilationConfig` | 编译配置：mode、backend、`splitting_ops`、`cudagraph_mode`、cache、Inductor 选项等 | `vllm/config/compilation.py:508` 起 |
| `splitting_ops` | 在哪些 op 边界把 FX 图切开（V1 默认是 attention ops） | `compilation.py:633`、`:1335-1358` |
| `PiecewiseBackend` | 负责一个子图的编译产物选择与调用（按运行时 shape 选 compile range） | `vllm/compilation/piecewise_backend.py:86`、`:357` |
| `CUDAGraphMode` | `NONE`、`PIECEWISE`、`FULL`、`FULL_DECODE_ONLY`、`FULL_AND_PIECEWISE` | `compilation.py:163-180`、`:750-785` |
| `CUDAGraphWrapper` | 包裹一个 runnable，按 runtime mode/BatchDescriptor 捕获或重放 CUDA Graph | `vllm/compilation/cuda_graph.py:144`、`:234`、`:357` |
| `@support_torch_compile` | 模型类装饰器，启用无守卫编译包装；默认 `fullgraph=True` | `vllm/compilation/decorators.py:83`、`:347`；`vllm/compilation/wrapper.py:162-168` |
| `enforce_eager` | 强制关闭编译与 CUDA Graph（并关闭 JIT kernel warmup） | `vllm/config/vllm.py:1900-1916` |

一个很重要的观察：**`torch.compile` 与 CUDA Graph 是正交的两层**。`CompilationConfig.cudagraph_mode` 的文档（`compilation.py:778-781`）明确说明二者相互正交：piecewise CUDA Graph 需要 piecewise compilation（`mode=VLLM_COMPILE` 且 `splitting_ops` 非空），但 full CUDA Graph 可以在有或没有编译的情况下使用。这意味着你可能会看到以下组合：

- `mode=VLLM_COMPILE`, `cudagraph_mode=FULL_AND_PIECEWISE`：GPU V1 默认，最完整的组合；
- `mode=VLLM_COMPILE`, `cudagraph_mode=NONE`：只编译，不捕获图，适合调试或省显存；
- `mode=NONE`, `cudagraph_mode=NONE`：全 eager（`enforce_eager=True`）；
- `mode=NONE`, `cudagraph_mode=FULL`：不编译但捕获图（理论组合，具体后端支持而定，`guided`）。

## `CompilationMode` 与 V1 默认配置

### 四种编译模式

`CompilationMode` 定义在 `vllm/config/compilation.py:36-47`，其字段说明在 `:570-580`：

```text
# 源码节选：vllm/config/compilation.py:563-580（节选）
mode: CompilationMode = None  # type: ignore[assignment]
"""The compilation approach used for torch.compile-based compilation of the
model.

- None: If None, we will select the default compilation mode.
  For V1 engine this is 3.
- 0: NONE: No torch.compile compilation is applied, model runs in fully
     eager pytorch mode. The model runs as-is.
- 1: STOCK_TORCH_COMPILE: The standard `torch.compile` compilation pipeline.
- 2: DYNAMO_TRACE_ONCE: Single Dynamo trace through the model, avoiding
     recompilation by removing guards.
     Requires no dynamic-shape-dependent control-flow.
- 3: VLLM_COMPILE: Custom vLLM Inductor-based backend with caching,
     piecewise compilation, shape specialization, and custom passes."""
```

逐个看：

- **NONE（0）**：完全不调用 `torch.compile`，模型按 eager 执行。`enforce_eager=True` 会落到这个模式；调试、快速排除编译问题时先选它。
- **STOCK_TORCH_COMPILE（1）**：标准 `torch.compile` 管线，不使用 vLLM 的自定义 backend、piecewise 切分与 shape 特化。在这个模式下，`@support_torch_compile` 装饰器的 `do_not_compile` 为真，实际编译由上层 model runner 处理（`vllm/compilation/decorators.py:413-420` 的注释与条件）。
- **DYNAMO_TRACE_ONCE（2）**：只做一次 Dynamo trace，通过去掉 guards 避免重编译；要求模型没有依赖动态 shape 的控制流。CPU 平台会把默认的 `VLLM_COMPILE` 改写成这个模式（`vllm/platforms/cpu.py:398-401`），所以 CPU 上的 vLLM 默认不是完整的 VLLM Inductor piecewise，而是「一次 Dynamo trace」路径（后端仍可能是 inductor，视 `VLLM_CPU_CI_ENV` 而定）。
- **VLLM_COMPILE（3）**：vLLM 自定义的 Inductor-based 编译后端，带缓存、piecewise 编译、shape 特化与自定义 passes。V1 在 `optimization_level > O0` 时默认选它。

### V1 默认为什么是 VLLM_COMPILE

`VllmConfig` 的默认 `optimization_level` 是 `OptimizationLevel.O2`（`vllm/config/vllm.py:536`）。在 `VllmConfig.__post_init__` / `_apply_optimization_level_defaults` 一带，如果 `compilation_config.mode is None` 且 `optimization_level > O0`，就把 mode 设为 `CompilationMode.VLLM_COMPILE`（`vllm/config/vllm.py:1959-1963`），否则设为 `NONE`。

同时，默认的优化级别决定 `cudagraph_mode`：`OPTIMIZATION_LEVEL_02`（`vllm/config/vllm.py:347` 起）设置 `"cudagraph_mode": CUDAGraphMode.FULL_AND_PIECEWISE`（约 `:361`，同见 `:382` 的 O3 配置）；O0 使用 `NONE`，O1 使用 `PIECEWISE`。因此，**V1 默认配置（O2）是 `mode=VLLM_COMPILE` + `cudagraph_mode=FULL_AND_PIECEWISE`**，这就是官方 `docs/design/torch_compile.md:3` 说的「在 V1 架构下 `torch.compile` 默认启用且是框架的关键部分」，以及 `docs/design/cuda_graphs.md:46-48` 说的默认 `FULL_AND_PIECEWISE`。

这个默认值可以在配置里覆盖，常见方式包括：

- `enforce_eager=True`（Python API）或对应配置：直接关掉编译与图；
- `--compilation-config '{"mode": 0}'` / `{"cudagraph_mode": "NONE"}`：只关其中一层；
- `--optimization-level O0/O1/O2/O3` 或对应配置：整套切换压缩/融合/pass 默认值；
- `VLLM_DISABLE_COMPILE_CACHE=1`：保留编译但禁用磁盘缓存（用于排查缓存问题）。

具体 CLI 形式以 `vllm serve --help` 与 `vllm/config/compilation.py` 的字段为准；本章重点在语义，不在穷举 flag。

### `enforce_eager=True` 的真实效果

`vllm/config/vllm.py:1900-1916` 是 `enforce_eager` 的落点：

```text
# 源码节选：vllm/config/vllm.py:1900-1916（节选）
if self.model_config is not None and self.model_config.enforce_eager:
    self.compilation_config.mode = CompilationMode.NONE
    self.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    if self.parallel_config.enable_fault_tolerance:
        logger.warning_once(
            "Enforce eager set, disabling torch.compile and CUDAGraphs. "
            "This is equivalent to setting -cc.mode=none "
            "-cc.cudagraph_mode=none"
        )
    else:
        logger.warning_once(
            "Enforce eager set, disabling torch.compile, CUDAGraphs, and "
            "JIT kernel warmup. This is equivalent to setting "
            "-cc.mode=none -cc.cudagraph_mode=none and "
            "--kernel_config.enable_jit_warmup=False"
        )
        self.kernel_config.enable_jit_warmup = False
```

课程在 CPU 上跑 `facebook/opt-125m` 时固定使用 `enforce_eager=True, max_model_len=256, gpu_memory_utilization=0.4`（见 [Ch 00](./00-environment-setup.md) 与 [Ch 05](./05-first-generation.md)）。因此你会看到真实日志：

```text
Enforce eager set, disabling torch.compile, CUDAGraphs, and JIT kernel warmup...
```

（该日志来自课程 CPU 基线运行；源码字符串在 `vllm/config/vllm.py:1913-1915`。）这也解释了 Ch 18/20 中 CPU 实测的模型前向没有 compile/CUDA graph 参与：这是用户显式 `enforce_eager=True` 的结果，同时 CPU 平台本来也没有 CUDA Graph 捕获尺寸（`vllm/platforms/cpu.py:387` 把 `cudagraph_capture_sizes` 设为 `[]`）。

### CPU 平台对编译模式的改写

在 `vllm/platforms/cpu.py:384-401`，CPU 平台的 `check_and_update_config` 做了三件事：

```text
# 源码节选：vllm/platforms/cpu.py:384-401（节选）
# CPU doesn't capture CUDA graphs. compile_sizes can expand these sizes.
from vllm.config import CompilationMode

vllm_config.compilation_config.cudagraph_capture_sizes = []

compilation_config = vllm_config.compilation_config
if vllm_config.compilation_config.mode == CompilationMode.VLLM_COMPILE:
    backend = "eager" if envs.VLLM_CPU_CI_ENV else "inductor"
    compilation_config.mode = CompilationMode.DYNAMO_TRACE_ONCE
    compilation_config.backend = backend
    ...（继续设置 inductor dce、size_asserts 等）
```

这段代码有两个要点：

1. **CPU 不捕获 CUDA Graph**：`cudagraph_capture_sizes` 被清空；即使上游 `cudagraph_mode` 仍写着 `FULL_AND_PIECEWISE`，GPU 的图捕获在 CPU 上也执行不了，实际是 eager/编译执行。
2. **CPU 把 `VLLM_COMPILE` 降为 `DYNAMO_TRACE_ONCE`**：在 `enforce_eager=True` 时，模式已在 `VllmConfig` 的 `enforce_eager` 分支被改成 `NONE`，不会再进入这个 `VLLM_COMPILE` 分支；若用户不传 `enforce_eager`，CPU 平台会避免走完整的 vLLM piecewise Inductor 编译，改成单次 Dynamo trace（`backend` 在正常环境是 `inductor`，在 CPU CI 环境下是 `eager`）。这是 CPU 与 GPU 默认编译策略的关键差异。

Bash 运行 vLLM CPU 时还要求 `LD_PRELOAD` 指向 Intel OpenMP、`TRITON_DEFAULT_BACKEND=cpu`、`gpu_memory_utilization=0.4` 等（见 Ch 00 的踩雷）；这些是环境前置，不是编译模式本身，但它们会影响 Inductor/Triton 的行为，下一节的真实报错就是例子。

## 实测：Dynamo 捕获、图断点与 `fullgraph=True`

`24_compile_demo.py` 在 CPU 上定义了两个函数：

```python
# 节选：ml/vllm/code/24_compile_demo.py
def stable_block(x, y):
    return torch.tanh(x @ y) + x.sum(dim=-1, keepdim=True)

def branch_block(x):
    y = x + 1.0
    if y.sum().item() > 0:
        y = y * 2.0
    return y
```

`stable_block` 没有数据依赖的控制流，Dynamo 可以捕获成一张图；`branch_block` 通过 `y.sum().item()` 取出 Python 标量做 `if`，Dynamo 默认无法把 Python 分支纳入图，会在该处断图。默认运行 `24_compile_demo.py` 的真实输出（节选）：

```text
torch=2.14.0+cpu cuda_available=False
== eager vs torch.compile(backend='eager') ==
shape=(4, 6) max_abs=0.000e+00 allclose=True

== dynamo explain: stable_block ==
graph_count=1 graph_break_count=0 break_reasons=0

== dynamo explain: branch_block (.item() 导致断图) ==
graph_count=2 graph_break_count=1 break_reasons=1
first_break_reason=Unsupported Tensor.item() call with capture_scalar_outputs=False

== branch_block 在 fullgraph=False 仍可运行 ==
compiled_out_max=0.000e+00 allclose=True

== failure: fullgraph=True 拒绝图断点 ==
fullgraph=True -> UserError: Consider annotating your code using torch._check*(). Could not guard on data-dependent expression zuf0 > 0.0 (unhinted: zuf0 > 0.0).  (Size-like symbols: none)
```

逐条解释：

1. **eager vs `torch.compile(backend='eager')`**：这里用 `backend="eager"` 只走 Dynamo 前端捕获，不做 Inductor codegen。输出 `max_abs=0.000e+00`、`allclose=True` 表明捕获前后的数值一致；这只是「Dynamo 能正确捕获」的验证，不是 Inductor 性能或 codegen 成功的证明（下节会看到它们的区别）。
2. **`stable_block`**：`graph_count=1`、`graph_break_count=0`、`break_reasons=0`，整段是一个 FX 图。`torch.compile` 在这种函数上可以正常工作。
3. **`branch_block`**：`graph_count=2`、`graph_break_count=1`，第一个断图原因是 `Unsupported Tensor.item() call with capture_scalar_outputs=False`。`y.sum().item()` 把 GPU/CPU 张量值同步到 Python 标量，再参与 Python `if`，Dynamo 默认不捕获 scalar outputs（`capture_scalar_outputs=False`），于是断成「前半段图 + Python 分支 + 后半段图」。
4. **`fullgraph=False` 仍可运行**：Dynamo 自动把图拆成多段，各段执行、Python 负责中间的分支；`compiled_out_max=0.000e+00`、`allclose=True`，功能正确，代价是重新引入多段图与 Python 开销，并且可能因形状/值变化触发重编译。
5. **`fullgraph=True` 直接报错**：`UserError`，提示用 `torch._check*()` 标注，或避免数据依赖分支；错误消息指出 `Could not guard on data-dependent expression zuf0 > 0.0`。vLLM 的 `@support_torch_compile` 包装默认用 `fullgraph=True`（`vllm/compilation/wrapper.py:162-168`），所以模型 forward 中存在类似 `.item()` 的断点时，VLLM_COMPILE 会失败，而不是静默分段。

这就引出了 vLLM 模型适配的硬约束：**模型 forward 要能被单图捕获**。数据依赖的控制流、动态 shape 的 Python `if`、在 forward 中调用 `.item()`/`.cpu()` 做分支判断，都是潜在的图断点。模型实现若必须表达动态逻辑，需要使用 `torch._check`/`torch._check_is_size`/dynamic dimensions 标注，或把该逻辑放在图外（如调度器/ModelRunner 层）。`@support_torch_compile` 的 `dynamic_arg_dims` 参数（`vllm/compilation/decorators.py:118` 起）就是用来告诉编译器哪些输入维是动态的；`Intel`/`CUDA` 上 Inductor 对这些符号形状做特化与 range 编译。

### 为什么 `backend='eager'` 不是 Inductor 验证

demo 的末尾还测试了默认的 Inductor 后端。真实运行结果如下（第一次默认环境）：

```text
== default Backend: inductor on CPU ==
env: CUDA_VISIBLE_DEVICES=None TRITON_DEFAULT_BACKEND=None
inductor status=error type=InductorError first_line=AssertionError: Torch not compiled with CUDA enabled
hint: run with CUDA_VISIBLE_DEVICES='' TRITON_DEFAULT_BACKEND=cpu
```

再把环境变量设为 `CUDA_VISIBLE_DEVICES='' TRITON_DEFAULT_BACKEND=cpu` 后重跑，同一段输出变为：

```text
== default Backend: inductor on CPU ==
env: CUDA_VISIBLE_DEVICES='' TRITON_DEFAULT_BACKEND='cpu'
inductor status=ok max_abs=4.768e-07 allclose=True
```

这里必须把边界说清楚：

- 本机装的是 **CPU 版 PyTorch**（`torch 2.14.0+cpu`，`torch.cuda.is_available() == False`），但机器上能看到 NVIDIA 驱动（GTX 1050）。在这种「CPU torch + 可见 NVIDIA 驱动」的环境里，Triton 可能误选 CUDA 后端，并在 Inductor 路径里报 `Torch not compiled with CUDA enabled`。这是环境/依赖组合问题（课程 Ch 00 的 `TRITON_DEFAULT_BACKEND=cpu` 与 `CUDA_VISIBLE_DEVICES=''` 就是为此），**不是 vLLM 的模型 bug，也不是所有 CPU 环境都会发生**。
- 设置环境变量后，CPU Inductor 成功编译，`max_abs=4.768e-07`、`allclose=True`，与 eager 数值一致（浮点误差来自编译后的融合/重排）。这证明 demo 里的 Inductor 路径本身能在该环境工作；但它仍不等于「在 vLLM 中跑 VLLM_COMPILE 模式」——vLLM 的编译还涉及 `VllmBackend`、`splitting_ops`、自定义 passes、缓存与模型 wrapper，需要 GPU 或完整 CPU 配置才能验证。
- 在 CPU 上跑 vLLM 时课程固定用 `enforce_eager=True`，因此 vLLM 的真实运行不会触发 Inductor；想研究 CPU 编译路径，应先理解上述环境坑，并明确哪些结果只是 `torch.compile` 单函数实验，不是 vLLM 引擎输出。

### 失败边界的两种处理方式

demo 展示了同一个 `branch_block` 的两种行为：

| 配置 | 行为 | 适用场景 | 代价 |
|---|---|---|---|
| `fullgraph=False`（默认） | 图断点处拆分，Python 控制流在段间执行，输出仍正确 | 调试、非关键模型或开发期兼容 | 多段图、Python 开销、可能重复编译、无法整体做跨段融合 |
| `fullgraph=True` | 遇到任何断点直接抛 `UserError` | vLLM `@support_torch_compile` 的默认策略 | 要求模型 forward 干净可捕获；不满足就启动/编译失败，迫使开发者修复 |

vLLM 选择 `fullgraph=True` 是合理的：推理引擎追求稳定可预测的性能，不能允许请求过程中因图断点或重编译出现延迟尖峰；而且 vLLM 的 compile 优化（passes、piecewise、CUDA graph）都建立在完整捕获的图上。代价是模型适配者必须遵守「无 Python 控制流/无数据依赖断点」的约束；这也解释了为什么某些手工实现的自定义模型在 eager 下能跑，一开 VLLM_COMPILE 就报 Dynamo 错误。

## 源码机制：`@support_torch_compile`、`splitting_ops` 与 `PiecewiseBackend`

### 模型装饰器与 `fullgraph=True`

`@support_torch_compile` 定义在 `vllm/compilation/decorators.py:83`（有多个 overload，实际实现是 `:347` 的 `_support_torch_compile`）。它被用于 `LlamaForCausalLM`（`vllm/model_executor/models/llama.py:337`）与 `OPTForCausalLM`（`vllm/model_executor/models/opt.py:300`）等模型类。装饰器在模型初始化时：

- 若 `CompilationMode` 是 `NONE` 或 `STOCK_TORCH_COMPILE`，或模型类被忽略（`_should_ignore_torch_compile`），或 `enable_if(vllm_config)` 为假，则设置 `do_not_compile=True` 并返回（`decorators.py:413-422`）。
- 否则把 `TorchCompileWithNoGuardsWrapper` 混入基类，包装 `forward` 的编译；在 `TorchCompileWithNoGuardsWrapper` 内调用 `torch.compile(compiled_ptr, fullgraph=True, dynamic=False, backend=backend, options=options)`（`vllm/compilation/wrapper.py:162-168`）。

这里有三个值得记住的细节：

1. **`dynamic=False` 与 guard 处理**：vLLM 不希望 Dynamo 按 shape 生成大量 guard 并反复重编译，因此在非 STOCK 模式下使用 `guard_filter_fn`/`skip_all_guards_unsafe` 丢弃不必要的 guards（`wrapper.py:133-146`）。这也是 `DYNAMO_TRACE_ONCE` 的说明「avoiding recompilation by removing guards」的来源。
2. **`fullgraph=True`**：任何图断点都会导致编译失败；因此 VLLM_COMPILE 对模型代码有「无数据依赖控制流」的硬要求。
3. **动态维度声明**：`@support_torch_compile(dynamic_arg_dims=...)` 用来告知哪些输入维度是动态的；`_mark_dynamic_inputs`（`decorators.py:446` 起）会把这些维标为动态符号。没有标注的动态形状可能被当作特异化常量，导致不必要的重编译或错误的编译范围。`PiecewiseBackend` 用 `sym_shape_indices` 找出用于选择编译范围的符号维度。

### `splitting_ops`：在 attention 处切图

`CompilationConfig.splitting_ops` 字段在 `vllm/config/compilation.py:633`。V1 的默认设置在 `set_splitting_ops_for_v1`（`:1335-1358`）：

```text
# 源码节选：vllm/config/compilation.py:1335-1349（节选）
def set_splitting_ops_for_v1(self, all2all_backend: str, data_parallel_size: int = 1):
    # To compatible with OOT hardware plugin platform ...
    if self.mode != CompilationMode.VLLM_COMPILE:
        if self.splitting_ops is None:
            self.splitting_ops = []
        return

    if self.pass_config.fuse_attn_quant and not self.use_inductor_graph_partition:
        self.set_splitting_ops_for_attn_fusion()
    else:
        if self.splitting_ops is None:
            self.splitting_ops = list(self._attention_ops)
```

要点：

- 只有 `mode == VLLM_COMPILE` 时才会按 attention ops 设置默认 `splitting_ops`；其他模式（`DYNAMO_TRACE_ONCE`、`STOCK_TORCH_COMPILE`、`NONE`）下，`splitting_ops` 为空（或保持用户显式配置），这意味着没有 piecewise 切分，也不会有 piecewise CUDA Graph。
- `splitting_ops` 的默认值是 `self._attention_ops`（通常是 attention 相关的 op 名，如 `vllm::unified_attention` 等，具体随版本与后端变化；读源码时可 grep `_attention_ops`）。它代表「在 attention 处把图切开」，而不是「不要编译 attention」；attention 本身可能仍由单独的 kernel/op 执行，只是不被包含在 piecewise 编译段的 CUDA Graph 中。
- 结合上一节，若你设置 `mode=DYNAMO_TRACE_ONCE`（或 CPU 平台自动降级），则 `splitting_ops=[]`，piecewise 不生效；若同时期望 piecewise CUDA Graph，系统会报错或降级（`CUDAGraphMode.requires_piecewise_compilation()`，`compilation.py:185-186`；`_normalize_piecewise_cudagraph_mode`，`vllm/config/vllm.py:1246` 附近）。实际行为以启动日志与 `CompilationConfig` 校验为准。

### `PiecewiseBackend`：按 shape 选择编译产物

图被 `splitting_ops` 切成多段后，每段对应一个 `PiecewiseBackend`（`vllm/compilation/piecewise_backend.py:86`）。它的构造参数与模式：

```text
# 源码节选：vllm/compilation/piecewise_backend.py:108-119
1. Compilation (graph is set, compiled_runnables is None):
   Used during initial compilation when we have the FX graph
   and need to compile it for each shape range.
2. Precompilation (graph is None, compiled_runnables is set):
   Used when loading from cache/AOT artifacts where we already
   have pre-compiled callables and don't need the original graph.

Exactly one of graph or compiled_runnables must be provided.
```

（构造器在 `:117-119` 用 assert 保证二者异或。）`PiecewiseBackend` 的关键方法是 `__call__`（`:357`）：它根据 `sym_shape_indices` 取运行时 shape，在 `compile_ranges` 中找到对应 `range_entry`，断言该范围已被编译/加载，然后调用 `range_entry.runnable(*args)`；若所有输入都是静态 shape，则要求恰好一个已编译范围。它把「不同 token 数的 batch 使用不同编译产物」这件事封装在运行时，配合 `compilation_config.compile_sizes` 与平台默认 shape 范围工作。

这里也能解释为什么「编译发生在启动/首次编译阶段，而不是请求中」：`docs/design/torch_compile.md:28` 明确写道 vLLM 保证所有编译在服务任何请求之前完成，否则请求会因编译阻塞并产生不可预期的响应时间尖峰。`PiecewiseBackend.__call__` 断言 `range_entry.compiled` 也体现了这一点：如果运行时 shape 落在未编译范围，说明配置或 warmup 有缺口，会直接断言失败，而不是在请求中悄悄编译。

### 编译缓存：Copy 什么、何时失效

`docs/design/torch_compile.md:10-28` 说明了 vLLM 的编译缓存目录（`~/.cache/vllm/torch_compile_cache/...`）与复用方式：

- 目录由一组 factors（模型/并行/编译/PyTorch 配置、模型 forward 及相关函数）哈希得到；相同配置可直接复用缓存，减少启动编译时间。
- 缓存默认开启；若怀疑缓存导致问题，设置 `VLLM_DISABLE_COMPILE_CACHE=1` 禁用（源码 `vllm/envs.py:179`、`:405`，`vllm/compilation/compiler_interface.py:219` 等）。
- 默认保存格式是 binary；想检查生成的代码，设置 `compile_cache_save_format="unpacked"` 或环境变量 `VLLM_COMPILE_CACHE_SAVE_FORMAT=unpacked`（`compilation.py:582-596`）。
- 若显式设置了 `TRITON_CACHE_DIR`，可跨进程/模型配置复用 Triton 产物；拷贝缓存时不要漏掉它；冷缓存测试应设一个干净目录。
- 编译缓存不是「结果缓存」：它缓存的是编译产物（kernel/图），不缓存请求输出或 KV；cache miss 只影响启动时间，不影响推理结果。

在 GPU 多卡/多 worker 场景，每个 worker/rank 可能有自己的缓存目录或共享目录，取决于 `VLLM_CACHE_ROOT` 等设置；实际部署时应把整个 `torch_compile_cache` 与 `TRITON_CACHE_DIR` 一并打包，标 `guided`。

## CUDA Graph：`CUDAGraphMode`、`CUDAGraphWrapper` 与 attention 兼容性

这一节的核心内容在 GPU 上才能实际执行，全部标 `guided`。但配置语义与设计可以在 CPU 上对照源码理解。

### 五种 `CUDAGraphMode`

`CUDAGraphMode` 定义在 `vllm/config/compilation.py:163-180`：

| 模式 | 枚举值（示意） | 含义 | 适用场景 |
|---|---|---|---|
| `NONE` | 0 | 不捕获 CUDA Graph | 调试、省显存、后端不支持 |
| `PIECEWISE` | 1 | 只在 piecewise 编译段上捕获图，attention 等留在图外 | 最灵活；需要 piecewise compilation |
| `FULL` | 2 | 对所有 batch 捕获完整图（或非 uniform batch 的整图，uniform decode 复用兼容图） | 小模型、小 prompt、后端支持完整图 |
| `FULL_DECODE_ONLY` | `(FULL, NONE)` | 仅对 uniform decode 捕获完整图；prefill/混合 batch 不用图 | P/D 分离的 decode 实例、省去 piecewise 图显存 |
| `FULL_AND_PIECEWISE` | `(FULL, PIECEWISE)` | uniform decode 用完整图，其余（prefill/混合）用 piecewise 图 | V1 默认，综合性能最好，显存与捕获时间成本最高 |

官方 `docs/design/cuda_graphs.md:40-48` 对每种模式的描述与上表一致；该文档还指出：

- 默认在 V1 且支持 piecewise compilation 时用 `FULL_AND_PIECEWISE`（pooling 模型仍用 `PIECEWISE`），否则用 `NONE`。
- 不是所有 attention backend 都兼容所有模式。vLLM 会根据 backend 的 `AttentionCGSupport` 能力自动 **downgrade** 到最近的兼容模式（`docs/design/cuda_graphs.md:56`；`vllm/config/vllm.py:2071-2117` 附近有运行时覆盖/降级逻辑）。例如 backend 只支持 uniform decode batch 时，`FULL` 可能被降为 `FULL_AND_PIECEWISE`（若 piecewise 可用）或 `FULL_DECODE_ONLY`。
- 双模式（`FULL_DECODE_ONLY`、`FULL_AND_PIECEWISE`）意味着运行时需要根据 batch 组成动态分发到其中一种具体模式；这正是 `CUDAGraphWrapper` 与 `BatchDescriptor` 的职责。

`AttentionCGSupport`（`vllm/v1/attention/backend.py:567-583`）给出后端支持等级：

| 等级 | 含义 |
|---|---|
| `ALWAYS` | 总是支持 CUDA Graph，包括 mixed prefill-decode |
| `UNIFORM_BATCH` | 只支持 query length 相同的 batch（例如 spec-decode 的验证批） |
| `UNIFORM_SINGLE_TOKEN_DECODE` | 只支持 query length == 1 的纯 decode |
| `NEVER` | 不支持 |

`AttentionBackend._cudagraph_support` 默认是 `NEVER`（`backend.py:606`），由 `get_cudagraph_support()`（`:637-643`）读取；例如 Triton attention 声明 `ALWAYS`（`triton_attn.py:97`），FlashAttention 有更细的条件判断（`flash_attn.py:715-728`）。CPU 的 `CPU_ATTN` 没有覆盖该默认值，叠加 CPU 清空 capture sizes，因此 CPU 上不存在 CUDA Graph 捕获（本机实测日志也从未出现 CUDA Graph capture）。具体后端在 GPU 上的降级结果，标 `guided`。

### `CUDAGraphWrapper` 与 `BatchDescriptor`

`CUDAGraphWrapper`（`vllm/compilation/cuda_graph.py:144`）包裹一个可调用对象，运行时逻辑在 `__call__`（`:234`）：

```text
# 源码节选：vllm/compilation/cuda_graph.py:234-250（节选）
def __call__(self, *args, **kwargs):
    if not is_forward_context_available():
        return self.runnable(*args, **kwargs)

    forward_context = get_forward_context()
    batch_descriptor = forward_context.batch_descriptor
    cudagraph_runtime_mode = forward_context.cudagraph_runtime_mode

    if (cudagraph_runtime_mode == CUDAGraphMode.NONE
            or cudagraph_runtime_mode != self.runtime_mode):
        # ... run the runnable directly
```

即：

1. 从 `ForwardContext` 中读取当前 batch 的 `BatchDescriptor`（`num_tokens`、`num_reqs`、`uniform`；`docs/design/cuda_graphs.md:79-89`）与运行时 `cudagraph_runtime_mode`。
2. 若运行时模式是 `NONE` 或与 wrapper 绑定的 `runtime_mode` 不匹配，直接调用底层 `runnable`（eager/编译产物）。
3. 否则按 `BatchDescriptor` 查找已捕获的 entry；若没有，则捕获（`torch.cuda.graph`，`cuda_graph.py:310`）并缓存；若已有，则 `entry.cudagraph.replay()`（`:357`）并返回缓存的输出。
4. 调试模式会检查输入张量的 `data_ptr()` 与捕获时一致（`:343-352`）；若地址变了，python 侧断言失败，说明调用方没有把输入写入固定的捕获缓冲区。

为什么输出用 weak ref？源码注释（`cuda_graph.py:320-330`）说明 output 由 CUDA Graph 的内存池管理，`weak_ref_output` 在只对最后一段图/UP 使用；返回给上层时再恢复为正常张量，避免 PyTorch 在 capture 期间错误管理内存。这些是 GPU 侧细节，标 `guided`。

`CudaGraphManager`（`vllm/v1/worker/gpu/cudagraph_utils.py`，文档 `docs/design/cuda_graphs.md:62-66`）是捕获与分发的控制器：它捕获 runner 的图并按 batch 形状分发。uniform decode batch 按请求数（`decode_cudagraph_capture_request_sizes`）建 key，其他 batch 按 token 数建 key；`dispatch()` 返回最小可用图，若无合适图则回退 `CUDAGraphMode.NONE` 走 eager（`docs/design/cuda_graphs.md:101`）。0.35.0 的 Model Runner V2 已用 `prefill_cudagraph_capture_token_sizes` / `decode_cudagraph_capture_request_sizes` 取代旧的 `cudagraph_capture_sizes`（`compilation.py:802-850` 的 deprecated 说明），配置这些尺寸时要按当前版本字段理解，不要照搬旧教程。实际捕获/重放/显存占用在 GPU 上验证，`guided`。

### 为什么 attention 不放进 piecewise CUDA Graph

把 attention 切出图的原因可以归纳为：

- **形状与寻址动态**：每个请求的 sequence length、block table、slot mapping 不同，chunked prefill 还会混合不同 query 长度（[Ch 12](./12-continuous-batching.md)、[Ch 18](./18-model-runner-inputs.md)）。CUDA Graph 要求捕获时固定形状与地址，attention 的 KV 寻址难以统一成少量静态 bucket。
- **后端差异大**：不同 attention backend（FlashAttention、FlashInfer、Triton、MLA、CPU_ATTN）对 CUDA Graph 的支持等级不同（`AttentionCGSupport`），有的只支持 uniform decode，有的完全不支持；attention 留在图外，piecewise graph 仍可在所有后端上工作。
- **显存与灵活性**：`docs/design/torch_compile.md:250-252` 指出，attention 之间的计算是 token-wise、适合图捕获；attention 本身不是 CUDA Graph 友好的。把 attention 留在 eager，其余（norm、投影、MLP、残差）进图，既保住大部分收益，又保留 attention 的灵活性。
- **全图模式的条件**：只有在后端支持且 batch 形状均匀（如纯 decode）时，才用 `FULL` 把整图捕获；混合/prefill batch 用 piecewise，或在 `FULL_DECODE_ONLY` 下直接 eager。`FULL_AND_PIECEWISE` 是二者的调度组合。

## 对比与取舍

### 编译模式对比

| 模式 | 是否 Dynamo 捕获 | 是否 Inductor/自定义后端编译 | 是否支持 piecewise | 主要用途 | 风险/代价 |
|---|---|---|---|---|---|
| `NONE` | 否 | 否 | 否 | 调试、排除编译/图问题、极简环境 | 性能最低，Python/launch 开销大 |
| `STOCK_TORCH_COMPILE` | 是（标准 torch.compile） | 标准管线 | 否（`splitting_ops=[]`） | 兼容性/对照实验 | 无 vLLM 自定义 passes 与 piecewise；可能按 shape 重编译 |
| `DYNAMO_TRACE_ONCE` | 是，一次 | 视 `backend`（CPU 默认 inductor/eager） | 否 | CPU 默认降级路径、避免重编译 | 要求无动态 shape 控制流；无 piecewise CUDA Graph |
| `VLLM_COMPILE` | 是，`fullgraph=True` | vLLM custom Inductor backend + passes + cache | 是（`splitting_ops`） | GPU V1 默认，性能最优路径 | 编译时间长/占显存；模型必须可全图捕获；cache 需管理 |

### CUDA Graph 模式对比（GPU，`guided`）

| 模式 | 捕获范围 | 显存/捕获成本 | 性能 | 前提 |
|---|---|---|---|---|
| `NONE` | 无 | 无 | 最低（launch 开销高） | 无 |
| `PIECEWISE` | attention 之间的各段分别捕获 | 中 | 高（保住 token-wise 段） | `VLLM_COMPILE` + 非空 `splitting_ops` |
| `FULL` | 整图/非 uniform 图 | 较高 | 高（小模型/小 prompt） | attention backend 支持全图 |
| `FULL_DECODE_ONLY` | 只捕获 uniform decode 全图 | 较低（不捕获 prefill 图） | decode 高，prefill 无图 | 纯 decode / P-D 分离场景 |
| `FULL_AND_PIECEWISE` | decode 全图 + 其余 piecewise | 最高、捕获最久 | 综合最优（V1 默认） | backend 与编译支持，显存足够 |

要点：

- **`FULL` 不一定比 `PIECEWISE` 快**：它要捕获整图、占用更多显存、对形状更敏感；在 mixed prefill/decode 或 backend 只支持 uniform batch 时，`FULL` 会被降级，甚至不如 `PIECEWISE`。
- **`FULL_DECODE_ONLY` 适合 P/D 分离的 decode 实例**：prefill 由其他实例负责，decode 仅需 uniform decode 全图，省去 piecewise 的显存与捕获时间（`docs/design/cuda_graphs.md:44`）。
- **显存是硬约束**：`docs/usage/v1_guide.md:41` 明确提示 V1 的 CUDA Graph 捕获比 V0 占用更多内存；因为 V1 捕获了更多形状与完整图。显存紧张时，降低 `cudagraph_mode`（如 `PIECEWISE`/`NONE`）、减少捕获尺寸或先关 `FULL`，再看是否仍受需。
- **调试优先关掉优化**：`enforce_eager=True` 或 `mode=NONE`/`cudagraph_mode=NONE` 是定位「是不是编译/图导致的问题」的最短路径；确认问题不在优化层后，再逐层打开 compile 与 graph。

### 调试与生产取舍

| 场景 | 建议 | 理由 |
|---|---|---|
| 首次跑通某个模型/修改模型 forward | `enforce_eager=True` 或 `mode=0` | 排除 Dynamo 图断点/编译范围问题，先验证数值与调度 |
| 出现 `UserError`/Dynamo 断点 | 先修模型代码（避免 `.item()`/数据依赖 `if`），用 `fullgraph=True` 定位 | vLLM 默认 `fullgraph=True`，不能依赖自动分段 |
| CPU 上运行 vLLM | 固定 `enforce_eager=True`（课程基线），并设置 `TRITON_DEFAULT_BACKEND=cpu` 等环境 | CPU 无 CUDA Graph；避免 Inductor/Triton 环境坑 |
| GPU 上启动慢 | 复用 `~/.cache/vllm/torch_compile_cache` 与 `TRITON_CACHE_DIR`，检查 `VLLM_DISABLE_COMPILE_CACHE` | 编译与捕获都在服务前完成，cache 命中直接影响启动时间 |
| GPU 上请求延迟尖峰 | 检查是否在请求中触发了未覆盖 shape 的编译/重编译，或 CUDA Graph 回退到 eager | 编译应在启动前完成；图不匹配时 fallback 到 eager 会变慢 |
| GPU 显存不足 | 先降 `cudagraph_mode`（`FULL_AND_PIECEWISE`→`PIECEWISE`/`FULL_DECODE_ONLY`），再考虑 `mode`/capture sizes | CUDA Graph 占显存；V1 比 V0 更明显 |
| 排查精度差异 | 对照 eager vs compiled 数值，检查 fusion/quant/custom op | 编译可能引入融合与数值顺序变化；demo 中 eager vs compile max_abs 0，Inductor 4.77e-7 |

## 踩雷集锦

1. **错误直觉**：CPU 上 vLLM 默认就会启用 `VLLM_COMPILE` 并尝试 CUDA Graph，和 GPU 一样。**正确认识**：CPU 平台在 `vllm/platforms/cpu.py:384-401` 把 `cudagraph_capture_sizes` 清空，并把 `VLLM_COMPILE` 改写为 `DYNAMO_TRACE_ONCE`；课程在 CPU 上又显式设置 `enforce_eager=True`，于是 `VllmConfig` 直接把 mode 和 cudagraph_mode 都置为 `NONE`（`vllm/config/vllm.py:1900-1916`）。CPU 上根本没有 CUDA Graph 捕获，默认也不是完整 VLLM piecewise 编译。

2. **错误直觉**：`torch.compile` 能自动处理任何 Python 控制流，`if y.sum().item() > 0` 只是多花一点时间。**正确认识**：`Tensor.item()` 在 `capture_scalar_outputs=False` 时会造成 graph break；demo 中 `branch_block` 的 `graph_break_count=1`、`first_break_reason=Unsupported Tensor.item() call...`。在 `fullgraph=True` 下（vLLM wrapper 的默认，`vllm/compilation/wrapper.py:162-168`）直接抛 `UserError`，而不是自动分段；因此模型 forward 必须避免数据依赖控制流或使用 `torch._check` 显式标注。

3. **错误直觉**：`torch.compile(backend='eager')` 数值一致就说明 Inductor 编译没问题。**正确认识**：`backend='eager'` 只走 Dynamo 前端捕获，不触发 Inductor/Triton codegen。本机默认 Inductor 在「CPU torch + 可见 NVIDIA 驱动」下报 `AssertionError: Torch not compiled with CUDA enabled`，设置 `CUDA_VISIBLE_DEVICES='' TRITON_DEFAULT_BACKEND=cpu` 后才成功（`max_abs=4.768e-07`）。验证编译路径必须明确用的是哪个 backend、哪些环境变量；eager backend 成功不代表 Inductor 成功。

4. **错误直觉**：`cudagraph_mode=FULL` 总是比 `PIECEWISE`/`FULL_AND_PIECEWISE` 快，应该一律开 FULL。**正确认识**：`FULL` 需要 attention backend 支持整图、对 batch 形状更敏感、捕获更多图并占用更多显存；V1 默认是 `FULL_AND_PIECEWISE`，本身会把 uniform decode 用 FULL、其余用 PIECEWISE（`docs/design/cuda_graphs.md:40-48`）。当 backend 只支持 uniform batch 或显存不足时，`FULL` 还会被降级（`docs/design/cuda_graphs.md:56`）。选模式要看模型、batch 组成与后端能力，而不是「越大越好」。

5. **错误直觉**：只要开了 `VLLM_COMPILE`，piecewise CUDA Graph 就会自动工作；`splitting_ops` 是内部细节。**正确认识**：`set_splitting_ops_for_v1`（`vllm/config/compilation.py:1335-1358`）只在 `mode == VLLM_COMPILE` 时把 `splitting_ops` 默认设为 attention ops；其他模式设为空。`CUDAGraphMode.requires_piecewise_compilation()`（`:185-186`）要求 piecewise 模式有 piecewise compilation，否则会报错或降级。改 `mode`/`splitting_ops` 时要连带检查 `cudagraph_mode` 是否仍成立。

6. **错误直觉**：CUDA Graph 会「自动处理」每次输入的新张量与新形状，调用方不需要关心地址。**正确认识**：CUDA Graph 捕获的是固定地址与形状的 kernel 序列；`CUDAGraphWrapper` 调试模式会断言输入的 `data_ptr()` 与捕获时一致（`vllm/compilation/cuda_graph.py:343-352`），否则报 address mismatch。V1 通过 `BatchDescriptor`、捕获尺寸与输入 padding/复制来满足这一要求；动态形状或未覆盖的尺寸会回退 eager，或需要按新 shape 重新捕获（`guided`）。在 GPU 上调优时，观察图命中/回退比只看「图模式」开关更有意义。

7. **错误直觉**：编译缓存可以随便混用，或者缓存命中意味着推理结果被缓存。**正确认识**：vLLM 的 compile cache 目录由模型/并行/编译/PyTorch/forward 等 factors 计算（`docs/design/torch_compile.md:10-28`），不同 factors 对应不同目录；拷贝整个 `~/.cache/vllm/torch_compile_cache` 与 `TRITON_CACHE_DIR` 时需保持配套。缓存只保存编译产物，不缓存推理结果或 KV；cache miss 影响启动时间，不影响正确性。怀疑缓存损坏时用 `VLLM_DISABLE_COMPILE_CACHE=1` 对照。

8. **错误直觉**：`enforce_eager=True` 只是禁用 CUDA Graph，compile 仍在跑。**正确认识**：源码 `vllm/config/vllm.py:1900-1916` 同时设置 `mode=CompilationMode.NONE` 与 `cudagraph_mode=CUDAGraphMode.NONE`；在没有 `enable_fault_tolerance` 时还会关闭 `kernel_config.enable_jit_warmup`，日志明确说「disabling torch.compile, CUDAGraphs, and JIT kernel warmup」。它是「全 eager」的总开关，不只是关图。

## 进阶：再往深一层

### 为什么 `DYNAMO_TRACE_ONCE` 与 `VLLM_COMPILE` 的差别不仅是「开关」

从名字看，二者都调用 Dynamo；差别在于后端与编译产物复用方式：

- `DYNAMO_TRACE_ONCE` 的 `init_backend` 分支（`vllm/config/compilation.py:1285-1289`）在 `STOCK_TORCH_COMPILE` 或 `DYNAMO_TRACE_ONCE` 时，直接从 `torch._dynamo.backends.registry.list_backends()` 里返回 `self.backend`（如 `inductor` 或 `eager`）或解析出的 qualname，不构造 `VllmBackend`。它依赖 `TorchCompileWithNoGuardsWrapper` 去掉 guards、只 trace 一次（`wrapper.py:133-146`），不做 vLLM 的自定义图切分、passes 与 piecewise。
- `VLLM_COMPILE` 走 `VllmBackend`（`compilation.py:1296` 起），在此基础上做 `splitting_ops` 切分、自定义 pass、`PiecewiseBackend` 与 `compile_ranges` 管理、shape 特化、cache 与 AOT 等。它追求 GPU 上的推理性能，但也更严格地要求模型 forward 可被 `fullgraph=True` 捕获，并对配置/编译/capture 组合做校验与降级。

所以 CPU 平台把 `VLLM_COMPILE` 改成 `DYNAMO_TRACE_ONCE` 是一个务实的折中：避免 CPU 上耗时且收益有限的完整 Inductor piecewise 编译，但仍利用 Dynamo 一次 trace 去掉部分 Python/dispatch 开销（在 CPU CI 中甚至改用 `backend=eager` 只做 trace，见 `cpu.py:398`）。在 `enforce_eager=True` 时，这层也被跳过，回到纯 eager。

### 动态形状、compile ranges 与 padding 的相互作用

LLM 的 token 数不是固定常量，vLLM 用三层机制应对：

1. **dynamic dimensions**：模型装饰器声明 `dynamic_arg_dims`，把 batch/token 维标为动态符号（`decorators.py:118`、`_mark_dynamic_inputs`）；Inductor 对这些符号形状生成动态代码或按范围特化。
2. **compile ranges**：`PiecewiseBackend` 有 `compile_ranges`（`piecewise_backend.py:357` 附近的选择逻辑），不同运行时 shape 映射到不同编译范围；`CompilationConfig.compile_sizes`/`cudagraph_capture_sizes` 决定要预编译/捕获哪些尺寸。若运行时 shape 落在未编译范围之外，`__call__` 的 assert 会失败，提示你调整 compile sizes 或 padding。
3. **padding 到 bucket**：CUDA Graph 需要固定形状，V1 把 batch 的 token 数向上补到 `BatchDescriptor` 的捕获尺寸（Ch 18 的 `num_tokens` vs `num_tokens_after_padding` 就是这一机制的体现）。padding 会浪费部分计算，但能让图命中；DP 场景下 `sync_cudagraph_and_dp_padding`（`vllm/v1/worker/gpu/dp_utils.py:49`，见 [Ch 22](./22-parallelism.md)）还会跨 rank 对齐 batch descriptor 与 padding，避免各 rank 选到不同的图。

这三层的组合解释了为什么「同样的模型，改一个 `max_num_batched_tokens` 或并发值后启动时间变长/变短」：你可用的 capture/compile sizes 与图命中率变了。实际调参要在 GPU 上观察编译/捕获日志、启动时间、显存与图回退比例，`guided`。

### `enforce_eager` 与 JIT warmup 的关系

源码中有两个「eager/编译」相关的点：

- `enforce_eager=True` 关掉 `torch.compile` 与 CUDA Graph，并在非 fault-tolerance 情况下关闭 `kernel_config.enable_jit_warmup`（`vllm/config/vllm.py:1915`）。JIT warmup 是启动时预编译/预热某些 kernel（例如 Triton/自定义 op）以减少请求期首次调用的延迟；关掉它会降低启动预热开销，但请求期可能有首次 kernel JIT 编译的抖动。对 CPU 快速实验和确定性测试，这种取舍是值得的。
- 在故障容忍（fault tolerance）启用时，`enforce_eager` 仍关闭 compile/cudagraph，但保留 JIT warmup（`vllm/config/vllm.py:1903-1910` 的 warning 不同），因为请求期 JIT 编译尖峰可能让 peer fault 检测超过时限。这是一个「性能优化 vs 容错时限」的显式权衡。

### 与 MoE/量化/并行的交叉点

- **MoE + 编译**：router 的 top-k、expert dispatch、dynamic token 分组会增加图捕获难度；`FusedMoE` 的 modular kernel、`intermediate_pad`、`max_capture_size` 与 CUDA Graph 形状相关（`vllm/model_executor/layers/fused_moe/config.py:1347` 起）。`guided`：哪些 MoE kernel 在给定后端下可进 CUDA Graph，需要实测与看 backend 能力。
- **量化 + 编译**：量化 kernel（FP8/INT8）可能以自定义 op 形式注册（例如 `compilation_config.enable_custom_op_by_default("quant_fp8")`，源码 `vllm/config/vllm.py` 中相关逻辑），让编译图能识别并融合/捕获；但某些量化路径会以 `torch._dynamo.disable` 或 fallback 形式跳出图，导致 graph break 或 `enforce_eager`。`guided`：排查「量化后 compile 失败/变慢」要区分是量化 kernel 不支持，还是 fallback 导致断图。
- **并行 + 编译**：`GroupCoordinator.all_reduce` 通过 `torch.ops.vllm.all_reduce` 自定义 op（`vllm/distributed/parallel_state.py:748-750`）让通信成为 FX 图节点，参与编译与图捕获；但通信/图捕获的复杂交互（如 DP 同步、PP broadcast、EP all-to-all）在多卡 GPU 上验证，`guided`。`world_size == 1` 时 all_reduce/all_gather 直接返回（`:745-746`、`:775-776`），所以单卡/TP=1 的 CPU 实验不会测到通信路径。
- **KV cache + 编译**：attention 的 KV 读写被切在 `splitting_ops` 之外，piecewise CUDA Graph 不包含 attention kernel；这与 Ch 20 的 backend 能力、Ch 23 的 KV dtype 共同决定 attention 部分能否用 `FULL` 图。`docs/design/torch_compile.md:250-252` 指出 attention 的输出作为后续段的输入设计，正是为了图切分的边界清晰。

### 排查编译/CUDA Graph 问题的顺序

给出一套可以照着做的检查顺序（GPU 部分 `guided`）：

1. **先确认是不是优化层**：设置 `enforce_eager=True`（或 `mode=0`、`cudagraph_mode=NONE`）复跑；如果问题消失，问题在编译/图或相关 kernel 选择，而不是调度/KV/正确性。
2. **确认模型是否可全图捕获**：检查日志中的 Dynamo 错误/`UserError`/graph break；对照 `@support_torch_compile` 与 `fullgraph=True`，修复数据依赖控制流（`.item()`、Python 分支、动态 shape 的 `if`）或补充 `dynamic_arg_dims`。
3. **确认编译后端与环境**：检查 `CompilationConfig.mode`、`backend`、`splitting_ops`、`cudagraph_mode` 的实际值（可通过配置对象/启动日志）；CPU 上注意 `TRITON_DEFAULT_BACKEND`、`CUDA_VISIBLE_DEVICES`、`LD_PRELOAD`；GPU 上注意 CUDA/驱动/Triton 版本。
4. **确认缓存与编译阶段**：清空/隔离 `~/.cache/vllm/torch_compile_cache` 或 `VLLM_DISABLE_COMPILE_CACHE=1` 对照；确认所有编译在服务前完成，没有请求触发的临时编译。
5. **确认 CUDA Graph 命中与显存**：观察图捕获完成日志、回退到 eager 的比例、`cudagraph_mode` 是否被 backend 降级（`AttentionCGSupport`）、显存是否充足；必要时降级 `FULL_AND_PIECEWISE`→`PIECEWISE`/`FULL_DECODE_ONLY`/`NONE` 或减少捕获尺寸。
6. **确认并行/量化交叉影响**：多卡时检查 DP padding 同步、EP/TP 通信 op 是否入图；量化时检查 kernel 是否支持编译/图捕获，是否有 fallback 或 graph break。

## 动手练习

1. **复现 Dynamo 图断点并修复**：运行 `.scratch/vllm-env/bin/python ml/vllm/code/24_compile_demo.py`，记录 `stable_block` 与 `branch_block` 的 `graph_count`/`graph_break_count` 与 `fullgraph=True` 的 `UserError`。然后把 `branch_block` 改写成无数据依赖的写法，例如 `y = torch.where(y.sum(dim=-1, keepdim=True) > 0, y * 2.0, y)`，重新运行 `torch._dynamo.explain` 与 `fullgraph=True`，确认 `graph_count=1`、无断点，且数值与原分支版本在相同输入下一致（注意阈值附近边界）。
2. **区分 Dynamo 捕获与 Inductor 编译**：分别在默认环境和 `CUDA_VISIBLE_DEVICES='' TRITON_DEFAULT_BACKEND=cpu` 下运行 demo，记录 Inductor 的 `error`/`ok` 输出。解释为什么 `backend='eager'` 的成功不能证明 Inductor 成功，以及 `TRITON_DEFAULT_BACKEND=cpu` 在这个环境里解决的是什么问题。
3. **构造你自己的 piecewise 小例子（纯 CPU）**：写三个函数 `pre_attn(x)`、`fake_attn(x)`、`post_attn(x)`，用 `torch.compile` 分别编译 `pre_attn` 与 `post_attn`，中间 `fake_attn` 保持 eager；验证三段组合的数值与未分段 eager 一致。再用 `torch._dynamo.explain` 对比「整段一起编译」时的图数量，体会 `splitting_ops` 把 attention 切出去的效果（注意这只是模拟，不是 vLLM 的 `VllmBackend`）。
4. **读配置字段并推演**：从 `vllm/config/compilation.py` 找出 `CompilationConfig` 的 `mode`、`splitting_ops`、`cudagraph_mode`、`compile_sizes`、`cudagraph_capture_sizes`、`max_cudagraph_capture_size` 的默认值与约束；回答：如果把 `mode` 设为 `DYNAMO_TRACE_ONCE`，同时 `cudagraph_mode` 保持 `FULL_AND_PIECEWISE`，会发生什么？（提示：`requires_piecewise_compilation` 与 `_normalize_piecewise_cudagraph_mode`。）
5. **写一个「故意让它断图」的实验**：在 `stable_block` 中加入 `if x.sum().item() > 0:` 分支，观察 `THRESHOLD`/`call_method` 导致的新断点；再尝试用 `torch._check(x.sum() > 0)` 或 `torch.cond`（如果当前 torch 版本支持）替代，记录 `explain` 结果。说明为什么 vLLM 模型作者更愿意把分支放在图外或使用可被 Dynamo 理解的原语。
6. **模拟 `enforce_eager` 的配置影响（只读源码/打印类字段）**：阅读 `vllm/config/vllm.py:1900-1916` 与 `vllm/platforms/cpu.py:384-401`，列出「CPU 默认（不传 enforce_eager）」与「CPU + enforce_eager=True」两种情况下 `mode`、`cudagraph_mode`、`cudagraph_capture_sizes`、`backend` 四条配置各是什么；如果能在不启动引擎的情况下实例化配置类，打印确认（注意不要启动 vLLM 引擎）。

## 本章重点整理

- `torch.compile` 与 CUDA Graph 是两层正交优化：前者用 Dynamo 捕获 FX 图并交由后端编译/融合；后者用 `torch.cuda.graph` 捕获固定形状与地址的 kernel 序列并重放，降低 CPU launch 开销。
- `CompilationMode`：`NONE=0`、`STOCK_TORCH_COMPILE=1`、`DYNAMO_TRACE_ONCE=2`、`VLLM_COMPILE=3`（`vllm/config/compilation.py:36-47`、`:570-580`）。V1 默认 `optimization_level=O2`（`vllm/config/vllm.py:536`），据此选 `VLLM_COMPILE`（`:1959-1963`）与 `FULL_AND_PIECEWISE`（`OPTIMIZATION_LEVEL_02`，约 `:347-365`）。
- `@support_torch_compile`（`vllm/compilation/decorators.py:83`、`:347`）把模型 forward 包装为 `fullgraph=True, dynamic=False` 的 `torch.compile`（`vllm/compilation/wrapper.py:162-168`）；模型 forward 不能有数据依赖的 Python 控制流/`.item()`，否则图断点会让 Dynamo 分段（`fullgraph=False`）或在 `fullgraph=True` 下抛 `UserError`（demo 真实输出已验证）。
- CPU 平台：`vllm/platforms/cpu.py:384-401` 清空 `cudagraph_capture_sizes`，若 mode 为 `VLLM_COMPILE` 则改成 `DYNAMO_TRACE_ONCE`，backend 依 `VLLM_CPU_CI_ENV` 选 `eager`/`inductor`；CPU 上不捕获 CUDA Graph。
- `enforce_eager=True`：`vllm/config/vllm.py:1900-1916` 同时设置 `mode=NONE`、`cudagraph_mode=NONE`，非 fault-tolerance 时关闭 `enable_jit_warmup`；日志「Enforce eager set, disabling torch.compile, CUDAGraphs, and JIT kernel warmup」。
- `splitting_ops`（`compilation.py:633`、`:1335-1358`）：V1 在 `VLLM_COMPILE` 下默认设为 attention ops，把注意力切出 piecewise 图；非 VLLM_COMPILE 模式下为空。attention 留在图外是为了兼容动态 KV 寻址与不同 backend；attention 之间的 token-wise 段适合编译/图捕获。
- `PiecewiseBackend`（`vllm/compilation/piecewise_backend.py:86`）：构造时 `graph` 与 `compiled_runnables` 二选一（`:108-119`），`__call__`（`:357`）按运行时 shape 选 compile range 并断言已编译；所有编译必须在服务请求前完成（`docs/design/torch_compile.md:28`）。
- `CUDAGraphMode` 五种：`NONE`、`PIECEWISE`、`FULL`、`FULL_DECODE_ONLY`、`FULL_AND_PIECEWISE`（`compilation.py:163-180`、`:750-785`）；V1 默认 `FULL_AND_PIECEWISE`，backend 能力不足时自动降级（`docs/design/cuda_graphs.md:56`）；`AttentionCGSupport`（`v1/attention/backend.py:567-583`）声明 `ALWAYS`/`UNIFORM_BATCH`/`UNIFORM_SINGLE_TOKEN_DECODE`/`NEVER`。
- `CUDAGraphWrapper`（`vllm/compilation/cuda_graph.py:144`）在 `__call__`（`:234`）按 `cudagraph_runtime_mode` 与 `BatchDescriptor` 决定直接调用、捕获（`torch.cuda.graph`，`:310`）或 `replay()`（`:357`）；调试模式检查输入地址一致（`:343-352`）。`BatchDescriptor` 的 `num_tokens`/`num_reqs`/`uniform` 是分发 key（`docs/design/cuda_graphs.md:79-105`）。
- 编译缓存：`~/.cache/vllm/torch_compile_cache` 由模型/配置/forward 等 factors 决定；`VLLM_DISABLE_COMPILE_CACHE=1` 禁用；`VLLM_COMPILE_CACHE_SAVE_FORMAT=unpacked` 便于查看生成代码；`TRITON_CACHE_DIR` 可跨进程复用（`docs/design/torch_compile.md:10-28`）。
- 本机实测：`stable_block` 1 图 0 断点；`branch_block` 2 图 1 断点（`.item()`）；`fullgraph=True` → `UserError`；默认 Inductor 因 Triton 误选 CUDA 报 `Torch not compiled with CUDA enabled`，设置 `CUDA_VISIBLE_DEVICES='' TRITON_DEFAULT_BACKEND=cpu` 后成功（`max_abs=4.768e-07`）。

## 自我检核

- [ ] 不看源码，能否说出 `CompilationMode` 四个值的名称、编号与核心差异？V1 在默认 `optimization_level` 下选哪个？CPU 平台又如何改写？
- [ ] `enforce_eager=True` 具体修改了哪些配置（mode、cudagraph_mode、jit warmup）？为什么在没有 fault tolerance 时会关闭 JIT warmup，而在 fault tolerance 下保留？
- [ ] 为什么 `@support_torch_compile` 使用 `fullgraph=True`？`branch_block` 中的 `.item()` 在 `fullgraph=False` 与 `True` 下分别产生什么行为与输出？
- [ ] `torch.compile(backend='eager')` 与 `backend='inductor'` 的区别是什么？本机 Inductor 失败的报错是什么？`CUDA_VISIBLE_DEVICES='' TRITON_DEFAULT_BACKEND=cpu` 为什么能解决？
- [ ] `splitting_ops` 默认在什么模式下被设为 attention ops？如果 `mode=DYNAMO_TRACE_ONCE` 且 `cudagraph_mode=FULL_AND_PIECEWISE`，系统会怎样（`requires_piecewise_compilation`/降级）？
- [ ] 为什么 V1 要把 attention 切出 piecewise CUDA Graph？`AttentionCGSupport` 的四个等级各表示什么？`CPU_ATTN` 默认哪一级？
- [ ] `CUDAGraphMode` 五种模式各自捕获什么、显存/捕获成本如何？为什么 `FULL` 不一定比 `PIECEWISE` 快？`FULL_DECODE_ONLY` 适合什么部署？
- [ ] `CUDAGraphWrapper` 在 `__call__` 中如何决定 eager 还是捕获/重放？`BatchDescriptor` 包含哪些字段，为什么 `CUDAGraphWrapper` 调试模式要检查输入张量的 `data_ptr()`？
- [ ] `PiecewiseBackend` 如何根据运行时 shape 选择编译产物？如果 shape 落在未编译范围会怎样？`docs/design/torch_compile.md` 为什么强调所有编译必须在服务前完成？
- [ ] 编译缓存由哪些 factors 决定？`VLLM_DISABLE_COMPILE_CACHE=1` 与 `VLLM_COMPILE_CACHE_SAVE_FORMAT=unpacked` 分别用于什么场景？缓存会加速请求延迟还是启动时间？
- [ ] 面试题：一个新模型在 eager 下正确，但开启 V1 默认配置后启动失败，报 `UserError: Could not guard on data-dependent expression`。你会按什么顺序定位与修复？如果修复后 GPU 显存不足，又该如何调整 `cudagraph_mode` 与 capture sizes？

## 延伸阅读

- **[vLLM v0.35.0 — `torch.compile` integration](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/design/torch_compile.md)**
  - **读哪里**：开头默认启用说明（第 3 行）、`Compilation Cache`（10-28 行，含 `VLLM_DISABLE_COMPILE_CACHE` 与 `TRITON_CACHE_DIR`）、`Dynamic shapes and vllm guard dropping`、约 181 行 `splitting_ops` 与约 250-252 行 piecewise cudagraph 说明。
  - **能学到什么 / 关联**：V1 为什么默认启用编译、编译缓存与 factors、为何所有编译必须在服务前完成、piecewise 图与 attention 切分的设计理由；与本章缓存、`splitting_ops`、piecewise CUDA Graph 小节一一对应。
  - **前提**：读过本章 `CompilationMode` 与 `PiecewiseBackend`；了解 Dynamo 图断点概念（本章 demo）。

- **[vLLM v0.35.0 — CUDA Graphs](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/design/cuda_graphs.md)**
  - **读哪里**：`CudagraphModes`（约 38-56 行，五种模式与默认/降级）、`BatchDescriptor`（约 79-105 行）、`CUDAGraphWrapper`（约 103 行起）、backend 能力表（约 157-159 行）与 CLI 示例（约 173-190 行）。
  - **能学到什么 / 关联**：V1 的 CUDA Graph 为什么与编译解耦、`CUDAGraphWrapper` 如何按 `BatchDescriptor` 分发、哪些 attention backend 支持哪种模式；本章 CUDA Graph 小节的全部设计依据（实际捕获/重放为 `guided`）。
  - **前提**：知道 CUDA Graph 的基本概念（固定形状/kernel 序列捕获与重放）；读过本章 `AttentionCGSupport` 与 `BatchDescriptor` 小节。

- **[vLLM v0.35.0 — `vllm/config/compilation.py`](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/config/compilation.py)**
  - **读哪里**：`CompilationMode`（36 行起）、`CUDAGraphMode`（163 行起）、`CompilationConfig`（508 行起，重点 563-580 的模式说明、633 的 `splitting_ops`、750-785 的 `cudagraph_mode`）、`init_backend`（1257 行起）与 `set_splitting_ops_for_v1`（1335-1358 行）。
  - **能学到什么 / 关联**：所有编译/图配置字段的默认值、模式语义、backend 选择与 `splitting_ops` 规则；排查配置问题时可直接对照的单一事实来源。
  - **前提**：会读 pydantic/Field 风格配置类；读过本章配置与 `splitting_ops` 小节。

- **[vLLM v0.35.0 — `vllm/compilation/cuda_graph.py`](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/compilation/cuda_graph.py)**
  - **读哪里**：`CUDAGraphWrapper`（144 行起）、`__call__`（234 行起，含 runtime mode 判断）、捕获 `torch.cuda.graph`（约 310 行）、输入地址断言（343-352 行）与 `cudagraph.replay()`（357 行）。
  - **能学到什么 / 关联**：CUDA Graph 捕获/重放的包装器实现、为什么输入地址必须稳定、`NONE`/`mode mismatch` 时如何回退；结合本章正文可理解 `guided` 部分的真实控制流。
  - **前提**：了解 `torch.cuda.graph` 的基本 API；能读 Python 上下文管理器与 `weak_ref` 用法；没有 GPU 时仅作源码阅读（不要伪造运行结果）。

- **[vLLM v0.35.0 — `vllm/platforms/cpu.py`](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/platforms/cpu.py)**
  - **读哪里**：`check_and_update_config` 的编译/CUDA Graph 分支（约 384-405 行）、block size 设置（约 586-589 行）与 `get_compile_backend`/CPU 特性开关。
  - **能学到什么 / 关联**：CPU 平台为什么清空 CUDA Graph 捕获尺寸、把 `VLLM_COMPILE` 改为 `DYNAMO_TRACE_ONCE`、在 CI 下改用 `eager`；与本章「CPU 与 GPU 默认策略差异」直接对应。
  - **前提**：读过 Ch 00 的环境说明与本章 `CompilationMode`；知道本机 CPU wheel + 可见 NVIDIA 驱动的特殊情况。

- **[vLLM 官方博客 — Optimizing vLLM with `torch.compile`](https://blog.vllm.ai/2025/08/20/torch-compile.html)**
  - **读哪里**：V1 `torch.compile` 集成、piecewise compilation 与 CUDA Graph 的动机、性能与兼容性讨论。
  - **能学到什么 / 关联**：官方维护者视角下为什么选择 piecewise、如何权衡编译时间/显存/性能；补足本章源码之外的设计背景。
  - **前提**：已读本章 `PiecewiseBackend`/`CUDAGraphWrapper` 小节；了解 LLM 推理的 prefill/decode 与 KV cache 基础（Ch 01、Ch 02）。

→ [练习 D — mini-VLLM 端到端](./practice-d-mini-vllm-end-to-end.md)
