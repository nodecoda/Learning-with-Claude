# Ch 20 — Attention Backend 体系：能力表、选择器与主后端地图

> **目标**：看懂 vLLM 0.35.0 如何把模型里的 `Attention` 层接到具体 attention kernel：`AttentionBackendEnum` 如何登记后端、`AttentionBackend` 用哪些能力方法描述自己、`validate_configuration()` 如何给出不兼容原因、`selector.py` 与平台层如何选出后端；并能在本机 CPU 上解释为什么选中 `CPU_ATTN`、为什么本机 FP8 KV 失败、为什么布局是 `LBHNC`。

> **环境**：vLLM 0.35.0（V1 引擎，V0 已弃用），Linux x86_64 CPU 后端（Intel i7-7700，AVX2，无 AVX512/AMX）。本章实测来自 `ml/vllm/code/20_attention_backends_probe.py`。GPU 专属的 FlashAttention / FlashInfer / FlashMLA 选择与 CUDA graph 能力标 `guided`，不伪造 GPU 输出。

> 前置：先读 [Ch 18 — ModelRunner 与输入张量](./18-model-runner-inputs.md) 的 `CommonAttentionMetadata` 小节，以及 [Ch 09 — PagedAttention](./09-paged-attention.md) 的块表与 KV 槽位；对 KV cache 布局（layout）概念不熟，回看 [Ch 06 — 分页内存模型](./06-paged-memory-model.md)。

## 为什么需要这个？

Attention 是 LLM 前向里最依赖硬件与数据布局的一步。同样是“给定 Q/K/V 与 KV cache 做注意力”，不同环境会选完全不同的 kernel：

- 在 NVIDIA Hopper（SM90）上，FlashAttention 3/4 的 TMA 与 warp-specialization 是主力；在 Blackwell（SM100）上，FlashInfer 的 TRT-LLM 路径可能优先级更高。
- 在 AMD ROCm、Intel XPU、CPU 上，又有各自的 kernel。
- KV cache 的 dtype 可能是 `auto`、FP16/BF16、FP8/E4M3、NVFP4，head size 可能是 64、128、256、576；不同 kernel 支持的组合不同。
- 有些模型（DeepSeek 系列）使用 MLA（multi-head latent attention），KV cache 只存一个 latent 向量而不是分头 K/V；有些模型要 sliding window、attention sink、非因果注意力、前缀缓存对齐。
- KV cache 的物理布局（`LBHNC`、`BLHNC` 等）必须与 kernel 的访存方式匹配；布局错了，kernel 要么无法加载，要么读到错误的元素。

如果把“选哪个 kernel”写死在模型层，每加一个后端就要改所有模型，且用户无法覆盖。vLLM 的做法是抽出一层 **attention backend（注意力后端）**：

1. 后端用枚举 `AttentionBackendEnum` 登记，名字到类路径的映射在 `vllm/v1/attention/backends/registry.py`。
2. 每个后端用类方法与类变量声明能力（`AttentionBackend`，`vllm/v1/attention/backend.py:57`），并配一个元数据构建器（`AttentionMetadataBuilder`）与一个执行实现（`AttentionImpl`）。
3. 选择器（`vllm/v1/attention/selector.py`）把模型/缓存配置收成 `AttentionSelectorConfig`，再交给当前平台（`current_platform.get_attn_backend_cls`）做校验与选择。
4. 选中的后端在运行时用 `CommonAttentionMetadata` 构建各层 metadata，再执行 `AttentionImpl.forward`。

这一层与哪些内容划清边界：

- 它 **不关心** 模型是 Llama 还是 Qwen，模型只调用统一的 `Attention` 层；模型适配见 Ch 19。
- 它 **不负责** 解释 attention 的数学定义；那是 Ch 01 与 Ch 09。
- 它 **不负责** 调度与块分配；`block_tables` 与 `slot_mapping` 的来源见 Ch 06、Ch 07 与 Ch 18。
- 它 **不深入** Triton/CUDA kernel 的逐行实现；想读编译器侧可转去 `compilers/triton_source_deep_dive`。

历史线索有助于理解为什么有这么多枚举成员：FlashAttention（Dao 等，2022，arXiv:2205.14135）证明了 IO-aware 分块 attention 能减少 HBM 读写；PagedAttention（Kwon 等，SOSP 2023，arXiv:2309.06180）把 KV cache 按页组织以支持非连续块；随后 FlashInfer、FlashMLA、Triton 实现等分别针对不同硬件/形状/稀疏模式优化。vLLM 把“同一接口、多种实现”的代价放进能力表与选择器，而不是放进模型代码。

## 先建立直觉

把 attention backend 想成一个“由四位角色组成的施工队”：

```
AttentionSelectorConfig（模型/缓存/特性）
        │
        ▼
selector.get_attn_backend / platform.get_attn_backend_cls
        │  校验：dtype / kv_dtype / head_size / block_size / capability / feature
        ▼
AttentionBackendEnum（名字 → 类路径）
        │
        ▼
AttentionBackend（能力表 + builder + impl 的入口）
   ├─ AttentionMetadataBuilder（把 CommonAttentionMetadata → 后端专属 metadata）
   └─ AttentionImpl.forward(q, k, v, kv_cache, attn_metadata, output, ...)
```

四个角色分别回答不同问题：

| 角色 | 回答的问题 | 典型方法与位置 |
|---|---|---|
| `AttentionBackend` | “这个后端支持什么配置？” | `supported_dtypes`、`supports_head_size`、`supports_block_size`、`validate_configuration()`（`backend.py:57`） |
| `AttentionMetadataBuilder` | “这批请求的 metadata 怎么变成 kernel 参数？” | `build(...)`、`_cudagraph_support`（`backend.py:603`） |
| `AttentionImpl` | “给定 Q/K/V 与 KV cache，怎么算输出？” | `forward(...)`（`backend.py:885`） |
| `CommonAttentionMetadata` | “所有后端共享的 batch 描述” | `query_start_loc`、`seq_lens`、`block_table_tensor`、`slot_mapping`（`backend.py:410`） |

注意这里的类和方法大多是“类级别的静态能力声明”，不是每步新建的对象。`AttentionBackend` 的 `supported_dtypes` 是 `ClassVar`，`get_supported_head_sizes` 是类方法，`validate_configuration` 也是类方法。运行时真正持有状态的是 `AttentionMetadataBuilder` 和 `AttentionImpl` 实例，它们由模型里的 `Attention` 层按层（或按 KV cache group）创建并复用。

一个容易混淆的地方：`AttentionMetadata`（`backend.py:402`）在这个版本里只是一个空基类，没有字段；真正带字段的是 `CommonAttentionMetadata`（共享 batch 信息）与后端自己的 dataclass，例如 `CPUAttentionMetadata`（`cpu_attn.py:118`）或 `FlashAttentionMetadata`（`flash_attn.py:614`）。所以“`AttentionMetadata` 有哪些字段”这个问题的答案取决于具体后端；共同部分在 `CommonAttentionMetadata`。

## 枚举：后端名字与类路径

`AttentionBackendEnum` 定义在 `vllm/v1/attention/backends/registry.py:34`。每个枚举成员的值是一个默认类路径字符串：

```python
CPU_ATTN = "vllm.v1.attention.backends.cpu_attn.CPUAttentionBackend"
CPU_MLA = "vllm.v1.attention.backends.mla.cpu_mla.CPUMLABackend"
AMX_MLA = "vllm.v1.attention.backends.mla.amx_mla.AMXMLABackend"
FLASH_ATTN = "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"
FLASHINFER = "vllm.v1.attention.backends.flashinfer.FlashInferBackend"
TRITON_ATTN = "vllm.v1.attention.backends.triton_attn.TritonAttentionBackend"
FLASHMLA = "vllm.v1.attention.backends.mla.flashmla.FlashMLABackend"
```

`get_path()` 返回实际路径，默认就是枚举值，但可以被 `register_backend` 覆盖；`get_class()` 调用 `resolve_obj_by_qualname` 导入类（`registry.py:218-236`）。覆盖表是模块级的 `_ATTN_OVERRIDES`，`register_backend` 定义在 `registry.py:360`。`CUSTOM` 的枚举值是 `None`，所以未注册时 `get_path()` 会报错（`registry.py:222-230`）。

`_AttentionBackendEnumMeta.__getitem__` 还定制了错误消息（`registry.py:20-32`）：用不存在的名字索引枚举时，抛 `ValueError` 并列出所有合法成员，而不是裸 `KeyError`。本章探针的真实输出：

```text
== AttentionBackendEnum representative paths ==
CPU_ATTN -> vllm.v1.attention.backends.cpu_attn.CPUAttentionBackend
CPU_MLA -> vllm.v1.attention.backends.mla.cpu_mla.CPUMLABackend
AMX_MLA -> vllm.v1.attention.backends.mla.amx_mla.AMXMLABackend
FLASH_ATTN -> vllm.v1.attention.backends.flash_attn.FlashAttentionBackend
FLASHINFER -> vllm.v1.attention.backends.flashinfer.FlashInferBackend
TRITON_ATTN -> vllm.v1.attention.backends.triton_attn.TritonAttentionBackend
FLASHMLA -> vllm.v1.attention.backends.mla.flashmla.FlashMLABackend

== enum lookup failures ==
unknown member -> ValueError: Unknown attention backend: 'NO_SUCH_BACKEND'. Valid options are ...
CUSTOM without registration -> ValueError: Backend CUSTOM must be registered before use. Use register_backend(Backend.CUSTOM, 'your.module.YourClass')
```

这里有两点值得注意：

- 枚举成员比上面列出的多得多，覆盖 CUDA、ROCm、XPU、CPU、Mamba、稀疏 MLA、量化等。读源码时按“类别”记，不必背完整列表；`registry.py` 的枚举区从 `:34` 到 `:~190`，后面还有大量具体后端。
- `CUSTOM` 的“未注册报错”是设计行为，不是 bug。插件注册时用 `register_backend(AttentionBackendEnum.CUSTOM, path)` 或 `AttentionBackendEnum.register(name, path)`；注册顺序必须在任何查询之前。`guided`：第三方后端还可能要满足与当前平台/版本一致的接口，先用 `get_class()` 验证可导入。

## 能力表与 `validate_configuration()`

`AttentionBackend`（`backend.py:57`）定义了一组类级别的能力查询。读完本章最重要的是这几类：

- **dtype 与 KV dtype**：`supported_dtypes`、`supported_kv_cache_dtypes`、`supports_dtype()`、`supports_kv_cache_dtype()`（`backend.py:59-68`、`:122-132`）。
- **head size**：`get_supported_head_sizes()` 返回列表；为空表示不限制；`supports_head_size()` 检查 membership（`backend.py:105-119`）。
- **block size**：`get_supported_kernel_block_sizes()` 返回 `int | MultipleOf` 的列表；`supports_block_size()` 对 `MultipleOf(base)` 检查 `block_size % base == 0`（`backend.py:74-78`、`:134-153`）。
- **硬件能力**：`supports_compute_capability(DeviceCapability)`，例如 FlashAttention 要求 `>= (8,0)`，FlashInfer 限制在 `(8,0)` 到 `(12,1)`（`flashinfer.py:835-845`）。
- **特性开关**：`is_mla()`、`supports_sink()`、`supports_mm_prefix()`、`is_sparse()`、`supports_sliding_window()`、`supports_non_causal()`、`supports_rswa()`、`supports_batch_invariance()`、`supports_kv_connector()`、`supports_pcp()`、`supports_dcp()` 等（`backend.py:167-283`）。
- **布局与组合约束**：`supported_kv_cache_layouts()`（`backend.py:392`）返回该后端能消费的 KV 布局；`supports_combination(...)`（`backend.py:268-293`）处理跨字段组合限制，例如某个 head size 只在特定 dtype + block size 下可用。

`validate_configuration()` 在 `backend.py:296-389`，它接收一组参数（head size、dtype、KV dtype、block size、是否 MLA、是否有 sink、是否 sparse、是否 mm prefix、per-head quant scales、device capability、attention type 与一系列特性布尔值），逐项检查并把**不兼容原因**收集成 `list[str]`，而不是立刻抛异常。核心开头：

```python
invalid_reasons = []
if not cls.supports_head_size(head_size):
    invalid_reasons.append("head_size not supported")
if not cls.supports_dtype(dtype):
    invalid_reasons.append("dtype not supported")
if not cls.supports_kv_cache_dtype(kv_cache_dtype):
    invalid_reasons.append("kv_cache_dtype not supported")
if not cls.supports_block_size(block_size):
    invalid_reasons.append("block_size not supported")
...
if not cls.supports_compute_capability(device_capability):
    invalid_reasons.append("compute capability not supported")
...
combination_reason = cls.supports_combination(...)
if combination_reason is not None:
    invalid_reasons.append(combination_reason)
return invalid_reasons
```

为什么返回列表而不是抛异常？因为选择器需要同时校验多个候选后端：把每个后端的失败原因收齐，才能在自动选择失败时给出完整的“哪些后端为什么不行”；手动选择时，也可以把具体原因一起放进异常信息（官方文档 `docs/design/attention_backends.md:108-123` 给出了 `Selected backend FLASHMLA is not valid ... Reason: ['compute capability not supported']` 的示例）。这套设计让“不兼容”变成可聚合的数据，而不是控制流中的异常。

对 CPU_ATTN 实测 `validate_configuration()`，真实输出：

```text
== CPUAttentionBackend.validate_configuration ==
supported: []
fp8_kv: ['kv_cache_dtype not supported']
head48: ['head_size not supported']
block48: ['block_size not supported']
mla: ['MLA not supported']
sink: ['attention sinks not supported']
sparse: ['sparse not supported']
```

这些结果可以逐项对照 `CPUAttentionBackend` 的能力声明（`cpu_attn.py:48-116`）：

- `supported_dtypes = [torch.float16, torch.bfloat16, torch.float32]`（`:54-58`）；
- `supported_kv_cache_dtypes = ["auto", "fp8", "fp8_e4m3", "fp8_e5m2"]`（`:59-64`），但 `supports_kv_cache_dtype("fp8")` 在**本机**为 `False`，因为需要 `torch.cpu._is_amx_tile_supported() or torch.cpu._is_avx512_supported()`（`:66-75`），而本机两者都是 `False`；
- `get_supported_kernel_block_sizes()` 返回 `[MultipleOf(32)]`（`:63-65`），所以 block size 48 不满足 48 % 32 == 0；
- `get_supported_head_sizes()` 返回 `[32, 64, 80, 96, 112, 128, 160, 192, 224, 256, 512]`（`:77-79`），48 不在表里；
- `supported_kv_cache_layouts()` 返回 `(KVCacheLayout.LBHNC,)`（`:81-84`）；
- `supports_non_causal()` 与 `supports_sliding_window()` 都为 `True`（`:90-95`）；
- `supports_attn_type()` 支持 decoder、encoder、encoder-only、encoder-decoder（`:99-106`）。

本机探针还打印了能力表：

```text
== CPU_ATTN capability table ==
name=CPU_ATTN
supported_dtypes=[torch.float16, torch.bfloat16, torch.float32]
supported_kv_cache_dtypes=['auto', 'fp8', 'fp8_e4m3', 'fp8_e5m2']
kernel_block_sizes=[MultipleOf(32)]
head_sizes=[32, 64, 80, 96, 112, 128, 160, 192, 224, 256, 512]
kv_cache_layouts=(<KVCacheLayout.LBHNC: (0, 1, 2, 3, 4)>,)
supports_non_causal=True supports_sliding_window=True
supports_kv_cache_dtype(None)=True
supports_kv_cache_dtype('auto')=True
supports_kv_cache_dtype('fp8')=False
supports_block_size(32)=True
supports_block_size(48)=False
supports_block_size(64)=True
```

这里有一个重点：**“出现在 `supported_kv_cache_dtypes` 里”不等于“本机支持”**。列表是后端声称可处理的范围，`supports_kv_cache_dtype` 还叠加了硬件能力检查。CPU_ATTN 把 fp8 列在表里，是因为带 AMX 或 AVX512 的 x86 CPU 可以走 FP8；本机 i7-7700 只有 AVX2，所以 `supports_kv_cache_dtype('fp8')=False`，在 CPU 上使用 `--kv-cache-dtype fp8` 会被拒绝。不要把源码里的能力列表当成当前机器的实际能力。

### CPU_ATTN 的 ISA 选择

CPUAttentionBackend 的 builder 在构造时（`cpu_attn.py:165-170`）调用私有函数 `_get_attn_isa(...)`（`:528-566`），根据 dtype、block size、head size、KV dtype 选出实际的内核变体：`"amx"`、`"vec"`、`"vec16"`、`"neon"`、`"rvv"`、`"vxe"`、`"vsx"`。规则的关键分支：

- 如果 `head_size % 32 != 0` 但 `head_size % 16 == 0`：非 FP8 时选 `vec16`；FP8 直接 `NotImplementedError("FP8 KV cache requires head_size divisible by 32 on CPU.")`（`:535-540`）。
- FP8 KV 且既无 AMX 也无 AVX512：`NotImplementedError("FP8 KV cache on CPU requires x86 with AVX-512 or AMX.")`（`:548-551`）。
- 有 AMX、dtype 是 BF16、block size 是 32 的倍数：选 `"amx"`（`:552-553`）；否则按架构选 `neon`/`rvv`/`vxe`/`vsx`，x86 且 block size 是 32 的倍数走 `"vec"`，其余走 `"vec16"`。

脚本实测（`_get_attn_isa` 是私有函数，用来展示真实分支）：

```text
== CPU_ATTN ISA decision (private helper) ==
dtype=torch.bfloat16 block=64 head=64 kv=auto -> vec
dtype=torch.float16 block=48 head=64 kv=auto -> vec16
dtype=torch.bfloat16 block=64 head=64 kv=fp8 -> NotImplementedError: FP8 KV cache on CPU requires x86 with AVX-512 or AMX.
dtype=torch.bfloat16 block=64 head=80 kv=fp8 -> NotImplementedError: FP8 KV cache requires head_size divisible by 32 on CPU.
```

本机 `avx512=False amx=False`（见下节环境输出），所以 BF16 + block 64 走 `vec`；block 48 不是 32 的倍数，走 `vec16`；FP8 在两条路径上都会失败。注意 `supports_block_size(48)=False` 与 `_get_attn_isa(block=48) -> vec16` 并不矛盾：后者是 kernel 层的降级实现，前者是后端能力表对框架层的声明。是否允许这样的配置进入，取决于选择/校验流程是否被调用（下一节会看到 CPU 选择路径没有走完整 `validate_configuration`）。

## 选择器与平台选择

### 配置对象：`AttentionSelectorConfig`

`vllm/v1/attention/selector.py:25-68` 定义了 `AttentionSelectorConfig`（`NamedTuple`），字段就是校验所需的一整套输入：

- 几何：`head_size`、`dtype`、`block_size`；
- 缓存：`kv_cache_dtype`；
- 注意力类型：`attn_type`（默认 `AttentionType.DECODER`）、`has_sliding_window`、`use_non_causal`；
- 结构特性：`use_mla`、`has_sink`、`use_sparse`、`use_mm_prefix`、`use_per_head_quant_scales`；
- 运行时特性：`use_batch_invariant`、`use_kv_connector`、`use_pcp`、`use_dcp`、`use_adaptive_verification`、`use_rswa`、`use_hisparse`。

把它收成一个不可变对象的好处是：选择结果可以按这个配置缓存（`_cached_get_attn_backend` 带 `@cache`，`selector.py:212`），避免每个模型层重复做同一套判断。

### `get_attn_backend` 的流程

`get_attn_backend(...)`（`selector.py:111-210`）不是直接选 enum，而是把调用方的零散参数与当前 `VllmConfig` 合成 `AttentionSelectorConfig`，再交给平台：

1. 校验 `kv_cache_dtype` 是已知值（`is_known_kv_cache_dtype`）；
2. 从 `get_current_vllm_config()` 读取 `cache_config`、`kv_transfer_config`、`speculative_config`、`parallel_config`、`attention_config`；
3. 计算 `block_size`：只有显式配置了 `user_specified_block_size` 才传入，否则为 `None`（让后端用默认/偏好值）；
4. 计算 `use_kv_connector`、`use_adaptive_verification`、`use_pcp`、`use_dcp`、`use_rswa`、`use_hisparse` 等布尔值；
5. 构造 `AttentionSelectorConfig`；
6. 处理 `attention_config.backend_per_kind`：按 `get_attn_spec_kind(use_mla, has_sliding_window, attn_type)` 得到 KV cache 类型，若该类型在覆盖表里，就用对应后端，否则用全局 `attention_config.backend`；
7. 调用 `_cached_get_attn_backend(backend, attn_selector_config, num_heads, _run_kv_cache_dtype=...)`；
8. `_cached_get_attn_backend` 调用 `current_platform.get_attn_backend_cls(backend, attn_selector_config=..., num_heads=...)`，再 `resolve_obj_by_qualname` 得到类。

`backend_per_kind` 是 0.35.0 的一个布局类特性：混合模型里滑动窗口层与全注意力层可以配不同后端；`get_attn_spec_kind`（`selector.py:70`）把 `use_mla`、`has_sliding_window`、`attn_type` 映射到 `KVCacheSpecKind`（例如 `MLA_ATTENTION`、`SLIDING_WINDOW`、`FULL_ATTENTION`）。`SINK_FULL_ATTENTION` 特意不由这个函数推导，源码注释解释了它只由 `StaticSinkAttention` 层产生。读混合模型配置时，先看 `backend_per_kind` 是否有覆盖，再看全局 `backend`。

### CPU 平台的选择规则

本机 `current_platform` 是 `CpuPlatform`，它的 `get_attn_backend_cls` 在 `vllm/platforms/cpu.py:164-215`。规则比 GPU 优先级列表短得多：

1. **sparse**：`use_sparse=True` 直接 `NotImplementedError("Sparse Attention is not supported on CPU.")`（`:170-171`）。
2. **MLA**：若 `use_mla=True`：
   - 先检查 `kv_cache_dtype` 只能是 `None`、`"auto"`、`"bfloat16"`、`"float16"`，否则 `ValueError`（`:174-178`）；
   - 如果架构是 x86 且 `torch.cpu._is_amx_tile_supported()`，在未显式要求 `CPU_MLA` 时优先 `AMX_MLA`（`:179-193`）；
   - 否则返回 `CPU_MLA`（`:199-205`），并在用户显式指定其他后端时通过 `logger.info` 记录“Cannot use ... on CPU”，再回退。
3. **普通 attention**：如果用户显式选了非 `CPU_ATTN`，记录 info 日志并继续；然后用 `CPU_ATTN.get_class().supports_kv_cache_dtype(kv_cache_dtype)` 检查 KV dtype，不支持就抛 `ValueError("--kv-cache-dtype ... is not supported by the CPU attention backend on this host.")`（`:206-214`）；支持则返回 `CPU_ATTN`（`:215`）。

注意 CPU 路径与 GPU 路径的一个重要差异：CPU 的 `get_attn_backend_cls` 对普通 attention **没有调用完整的 `validate_configuration()`**，只检查 KV dtype（并对 sparse/MLA 做了专门分支）。这意味着一个 `block_size=48` 的配置通过 `get_attn_backend_cls` 仍然会返回 `CPU_ATTN`，尽管 `CPUAttentionBackend.validate_configuration` 会给出 `['block_size not supported']`。本章探针的真实输出同时展示了这两件事：

```text
== CpuPlatform.get_attn_backend_cls selection ==
auto -> vllm.v1.attention.backends.cpu_attn.CPUAttentionBackend
explicit FLASH_ATTN -> vllm.v1.attention.backends.cpu_attn.CPUAttentionBackend
mla auto -> vllm.v1.attention.backends.mla.cpu_mla.CPUMLABackend
explicit CPU_MLA + mla -> vllm.v1.attention.backends.mla.cpu_mla.CPUMLABackend
sparse -> NotImplementedError: Sparse Attention is not supported on CPU.
fp8 kv -> ValueError: --kv-cache-dtype fp8 is not supported by the CPU attention backend on this host.
block_size=48 (selection only) -> vllm.v1.attention.backends.cpu_attn.CPUAttentionBackend
```

逐行解释：

- `auto` 与 `explicit FLASH_ATTN` 都返回 `CPUAttentionBackend`：CPU 上没有 FlashAttention，显式传 `FLASH_ATTN` 会被记录并回退到 `CPU_ATTN`（源码 `cpu.py:206-215`）。这是平台选择层的行为，不是 `validate_configuration` 的通用规则。
- `mla auto` 与 `explicit CPU_MLA + mla` 返回 `CPUMLABackend`：本机没有 AMX，所以不会走 `AMX_MLA`。
- `sparse` 与 `fp8 kv` 分别触发 `NotImplementedError` 与 `ValueError`，异常文本与源码一致。
- `block_size=48 (selection only)` 仍返回 `CPU_ATTN`：如前面所说，CPU 选择路径没有跑完整能力校验；在真实引擎的初始化/配置校验阶段，这类组合会在别处被拦截（读配置校验逻辑时要区分两层）。

### GPU 平台的自动/手动选择（guided）

GPU 平台的规则在 `vllm/platforms/cuda.py:82-190` 的 `_get_backend_priorities(...)` 与 `:420-520` 的 `get_valid_backends` / `get_attn_backend_cls`。结构与 CPU 同类，但多了优先级遍历：

- **手动选择**：如果传入了 `selected_backend`，先只校验它；`validate_configuration` 返回非空则 `ValueError("Selected backend ... is not valid for this configuration. Reason: [...]")`。这对应官方文档 `docs/design/attention_backends.md:108-123` 的行为。
- **自动选择**：按硬件/MLA/KV dtype/head size/feature 生成一个优先级列表（例如 SM90 普通 attention 的列表以 `FLASH_ATTN` 开头，再 `FLASHINFER`、`TRITON_ATTN` 等；SM100 非因果场景优先 FlashAttention；MLA 在 SM90/SM100 有不同顺序），对每个候选调用 `validate_configuration`，跳过 import 失败或返回原因的后端，取第一个通过者。全部失败时抛 `ValueError`，附带每个候选的原因集合。
- **组合/特殊能力**：例如 `AttentionBackendEnum.TRITON_FLASH_ATTN` / `TRITON_FLASHINFER` 这类复合后端（文档 `docs/design/attention_backends.md:46-87`），用于多模态前缀场景；具体规则属于 GPU、多卡与多模态实验路径，标 `guided`。

`guided` 的验证方式：在有 NVIDIA GPU（compute capability ≥ 7.5）的机器上设 `VLLM_LOGGING_LEVEL=DEBUG`，运行 `vllm serve <model>`，观察 `Using <BACKEND> backend.` 与各后端 invalid reasons 日志；再显式传 `--attention-backend FLASH_ATTN` 观察是否被 `validate_configuration` 拒绝。本机 GTX 1050（Pascal, CC 6.1）低于 vLLM 0.35.0 的 CC 7.5 要求，且 torch 为 CPU 版，不能产生真实 GPU 选择输出，所以这里不贴任何伪造日志。

### 布局选择：为什么本机是 `LBHNC`

`KVCacheLayout` 定义在 `vllm/v1/kv_cache_layout.py:15`。逻辑形状固定为 `[L, B, H, N, C]`（L=层、B=块、H=head、N=块内 token 槽、C=内容维度），枚举值是一个 stride 置换：

- `LBHNC = (0, 1, 2, 3, 4)`：物理顺序就是 `L, B, H, N, C`，`is_block_contiguous` 为真，块内 `H, N, C` 连续；
- `LBNHC = (0, 1, 3, 2, 4)`：块内 `N, H, C`；
- `BLHNC = (1, 0, 2, 3, 4)`：块在层外；
- 其他还有 `BLNHC`、`LHBNC`、`BHLNC`。

CPU_ATTN 声明 `supported_kv_cache_layouts() -> (KVCacheLayout.LBHNC,)`，源码注释写明“The CPU backend only reads head-major block interiors.”（`cpu_attn.py:81-84`）。所以在本机 CPU 上，KV cache 的物理布局必须是 `LBHNC`；如果配置成 `LBNHC` 或 `BLHNC`，CPU backend 无法按它预期的 stride 读取。这个约束不是“CPU 喜欢 LBHNC 所以选它”，而是“kernel 的访存实现要求块内 head 在外、token 在内”。在 GPU 上，FlashInfer 会声明它支持的布局集合（`flashinfer.py:868-877`），SM100 上可以是 `(LBHNC, BLHNC)`；引擎层会在各层的 `supported_kv_cache_layouts` 之间取交集，选出所有后端都兼容的布局。具体交集选择逻辑属于引擎启动与混合模型配置路径，`guided`。

## 主后端地图

把后端按“主要运行环境”与“关键约束”列成地图。以下数字全部来自 0.35.0 源码，GPU 侧的可用性受硬件限制，标 `guided`。

| 后端 | 文件与类 | dtype / KV dtype | block size | head size | 关键约束与特性 |
|---|---|---|---|---|---|
| `CPU_ATTN` | `vllm/v1/attention/backends/cpu_attn.py:48` `CPUAttentionBackend` | 计算 fp16/bf16/fp32；KV auto/fp8/fp8_e4m3/fp8_e5m2 | `MultipleOf(32)` | `[32,64,80,96,112,128,160,192,224,256,512]` | 本机 FP8 需 AVX512 或 AMX 才可用；`LBHNC`；支持非因果、sliding window、多种 attention type；`forward_includes_kv_cache_update=False` |
| `FLASH_ATTN` | `vllm/v1/attention/backends/flash_attn.py:396` `FlashAttentionBackend` | 计算 fp16/bf16；KV auto/fp16/bf16/fp8/fp8_e4m3 | 默认 `MultipleOf(16)`；XPU 默认 `MultipleOf(64)`；SM90 FA4 FP8 d512 固定 64 | 需 `head_size % 8 == 0`；一般 ≤256，XPU 或支持 FA4 时 ≤512 | 要求 CC ≥ 8.0；支持 sliding window、非因果、batch invariance、R-SWA、sink、mm prefix（FA4）；SM90 d512 FP8 有 block 64 组合约束 |
| `FLASHINFER` | `vllm/v1/attention/backends/flashinfer.py:666` `FlashInferBackend` | 计算 fp16/bf16；KV auto/fp16/bf16/fp8/fp8_e4m3/fp8_e5m2/nvfp4/nvfp4_4over6 | 按 `_kernel_block_sizes` 与平台/头数计算（`get_supported_kernel_block_sizes`） | `[64,128,256,512]` | CC 8.0–12.1；SM100 布局 `(LBHNC, BLHNC)`，其他走 `get_flashinfer_kv_cache_layouts()`；NVFP4 与 sink/mm_prefix 有组合限制（`:801-828`） |
| `TRITON_ATTN` | `vllm/v1/attention/backends/triton_attn.py:306` `TritonAttentionBackend` | 计算 fp16/bf16/fp32；KV auto/fp16/bf16/fp8/fp8_e4m3/fp8_e5m2/int4_per_token_head/int8_per_token_head/fp8_per_token_head | `MultipleOf(16)`（`supports_block_size` 检查 `%16==0`） | `head_size >= 32` | `supports_compute_capability` 返回 True（不限 CC）；支持非因果、sliding window、sink、mm_prefix、R-SWA、batch invariance；`forward_includes_kv_cache_update=False` |
| `MLA` 家族 | `vllm/model_executor/layers/attention/mla_attention.py:1992` `MLACommonBackend` | 由子类决定 | 由子类决定 | `[320, 512, 576]` | `is_mla=True`；`FlashMLABackend`（`vllm/v1/attention/backends/mla/flashmla.py:46`）：fp16/bf16，KV auto/fp16/bf16/fp8/fp8_e4m3，固定 block 64，CC major 9/10，名字 `FLASHMLA`；`CPUMLABackend`（`vllm/v1/attention/backends/mla/cpu_mla.py:50`）：fp16/bf16/fp32，KV 仅 auto，block 16，head 仅 576；`AMXMLABackend`（`vllm/v1/attention/backends/mla/amx_mla.py:124`）：仅 bf16，block `MultipleOf(32)`，head 576 |

几个容易忽略的细节：

- `CPU_ATTN` 与 `FLASH_ATTN`/`TRITON_ATTN` 的 `forward_includes_kv_cache_update` 都是 `False`（CPU:49、FA:464、Triton:348）。这意味着 KV cache 的写入由单独的 reshape/cache 更新路径完成，不包含在 attention forward 内部；不同后端的这个标志会影响调用方是否需要在 attention 前后单独做 KV 更新。
- `FlashAttentionBackend` 的 `supports_mm_prefix()` 只有在 FA4 下为真（`flash_attn.py:538-541`），`supports_sink()` 还依赖 `flash_attn_supports_sinks()`（`:543-548`）。能力表不是静态常量，有些方法会运行时查询已安装的 FA 版本。
- `FlashInferBackend.supports_compute_capability` 的注释明确解释：FlashInfer 原本支持 SM75+，但当前在 SM75（Turing）上有问题（issue #3620），所以临时把下限抬到 SM80，待修复后再降回 7.5（`flashinfer.py:835-845`）。这说明能力表也会随版本与已知 bug 调整；读能力表时带上版本号。
- `MLACommonBackend` 的 `get_name()` 返回 `"TRITON_MLA"`（`vllm/model_executor/layers/attention/mla_attention.py:2009`），但具体子类会覆盖成 `FLASHMLA`、`CPU_MLA`、`AMX_MLA` 等。不要看到 `MLACommonBackend` 就以为它就是 Triton 实现；它是共享基类。
- `CPUMLABackend` 只支持 block size 16 与 head size 576（`cpu_mla.py:61-73`），因为 DeepSeek V2/V3 的 latent 维是 `kv_lora_rank(512) + qk_rope(64) = 576`（源码注释）。这说明 MLA 的 head size 不是“注意力头维度”，而是 latent cache 的拼接维度；与普通 MHA/GQA 的 head size 不可直接类比。

## 底层机制：校验、优先级与回退如何配合

### 校验结果为何是“原因列表”

`validate_configuration` 把每个条件写成独立的字符串，而不是遇到第一个错误就 `return`。原因有三：

1. 用户一次配置可能同时触发多个不兼容（例如 FP8 KV + head 48 + 不支持的 block size），一次报告全部原因比修一个再撞下一个高效；
2. 自动选择需要汇总所有候选后端的失败原因，便于在“没有合适后端”时列出完整矩阵；
3. 不同平台的选择器可以在不改变 `AttentionBackend` 实现的情况下决定“失败即拒绝”还是“记录并回退”（CPU 的 `get_attn_backend_cls` 对非 MLA 后端就是记录后回退）。

这也是为什么本章要区分 `validate_configuration` 与 `supports_*`：前者是汇总入口，后者是可以单独在代码里调用的小判断。在写自定义后端时，先实现 `supported_*` 类属性与 `supports_*` 方法，再靠 `validate_configuration` 自动覆盖大部分检查；只有跨字段组合（比如“SM90 + FP8 + head 512 必须 block 64”）才需要覆写 `supports_combination`。

### 选择优先级是“在合法集合里的排序”

GPU 的 `_get_backend_priorities` 返回的是一个有序列表，但只有通过 `validate_configuration` 的后端才会进入 `valid_backends_priorities`；最终选择是在**合法集合**里取优先级最高的。这意味着“优先级最高”不等于“永远选它”：

- 如果最高优先级的 FlashAttention 因为 head size/CC/dtype 校验失败，会自动落到下一个合法的 FlashInfer 或 Triton；
- 如果用户显式指定一个不合法的后端，手动选择路径会直接报错，而不是悄悄换一个；
- 如果所有候选都失败，错误信息会带上每个后端的 `invalid_reasons`。

CPU 平台没有这套排序列表，而是硬编码分支（sparse 报错、MLA 选 AMX_MLA 或 CPU_MLA、其余选 CPU_ATTN）。所以在 CPU 上“显式选 FLASH_ATTN 却跑出 CPU_ATTN”是平台逻辑；在 GPU 上显式选不兼容后端则会得到 `ValueError`。跨平台对比时不要假设两者行为一致。

### 能力、布局与缓存的三角关系

后端的选择不是孤立于 KV cache 的。一个配置要能跑起来，需要同时满足：

1. **计算能力**：dtype 在 `supported_dtypes`，head size 在允许范围，block size 满足 `MultipleOf` 或固定值；
2. **缓存能力**：KV dtype 在 `supported_kv_cache_dtypes`，且满足组合限制（例如 FP8 + head/block 的约束）；
3. **物理布局**：所有被选中的后端都支持引擎选出的 `KVCacheLayout`（CPU 是 `LBHNC`；FlashInfer 在 SM100 可接受 `LBHNC`/`BLHNC`，其他情况走 `get_flashinfer_kv_cache_layouts()`）。

在这三者之外，还要看特性开关：sliding window、非因果、sink、mm prefix、R-SWA、context parallelism（PCP/DCP）、batch invariance、KV connector。每一个不加支持就会在 `validate_configuration` 里多出一条原因。这个“能力矩阵”是 vLLM 能同时支持几十种后端而不让模型层爆炸的根源，也是排查“为什么我的配置选了奇怪后端/启动失败”时首先要看的地方。

### 与 `CommonAttentionMetadata` 的接合

选择出后端后，运行期的数据流是（结合 Ch 18）：

1. `ModelRunner` 的 `prepare_attn` 产出 `block_tables` 与 `slot_mappings`；
2. `build_attn_metadata`（`vllm/v1/worker/gpu/attn_utils.py:464`）按 KV cache group 构造 `CommonAttentionMetadata`；
3. 每个 group 的 `AttentionMetadataBuilder.build(common_attn_metadata, ...)` 把它转换为后端专属 metadata（例如 `CPUAttentionMetadata`、`FlashAttentionMetadata`）；
4. 模型里的 `Attention` 层拿到对应层的 `AttentionImpl`，调用 `forward(layer, query, key, value, kv_cache, attn_metadata, output, ...)`。

`AttentionMetadataBuilder` 还声明 `_cudagraph_support`（`AttentionCGSupport`，`backend.py:567-590`）与 `reorder_batch_threshold` 等属性，影响 `ModelRunner` 是否能用 CUDA graph、是否需要重排 batch。对 CPU 后端而言，CUDA graph 不可用（`guided` 的 GPU 路径）；但 metadata builder 的接口形状在两边一致，所以 CPU 的 `CPUAttentionMetadataBuilder` 也继承 `AttentionMetadataBuilder`（`cpu_attn.py:139`）。

## 对比与取舍

| 维度 | CPU_ATTN（本机） | FlashAttention（GPU，guided） | FlashInfer（GPU，guided） | Triton（GPU/CPU Triton，guided） | MLA 家族（guided） |
|---|---|---|---|---|---|
| 主要目标 | x86/ARM 等 CPU 上可运行 | NVIDIA 高吞吐 attention | NVIDIA 多 dtype/多布局 + TRTLLM decode | 可移植、易改的 Triton 实现 | DeepSeek 式 latent KV |
| dtype 覆盖 | fp16/bf16/fp32 | fp16/bf16（f32 不在 supported_dtypes） | fp16/bf16 | fp16/bf16/fp32 | 子类各异 |
| KV dtype 覆盖 | auto/fp8*，本机 fp8 受 ISA 限制 | auto/fp16/bf16/fp8/fp8_e4m3 | 更广（含 nvfp4） | 很广（含 per-token-head 量化） | 视子类 |
| block 约束 | `MultipleOf(32)` | `MultipleOf(16)` 等 | 动态/按平台 | `MultipleOf(16)` | FlashMLA 固定 64；CPU_MLA 16 |
| 选择方式 | 平台硬编码分支 | 优先级 + 校验 | 优先级 + 校验 | 优先级 + 校验 | MLA 优先级分支 |
| 主要风险 | ISA 特性缺失（FP8）、block 约束与选择路径不一致 | CC 与 head/block 组合限制 | CC 范围、布局与 NVFP4 组合限制 | 性能与 kernel 形状覆盖不如专用实现 | latent 维/块大小绑定，跨模型不可混用 |

取舍的本质是：

- **专用后端**（FlashAttention、FlashInfer、FlashMLA）在目标硬件上性能好，但能力边界窄：CC、head size、block size、layout 都有具体要求；升级硬件或模型形状时需要回到能力表重新确认。
- **可移植后端**（Triton、CPU_ATTN）覆盖广、可读性强，但性能上限和算子覆盖（例如某些量化/稀疏特性）不如专用 kernel。Triton 还承担“在 GPU 上支持 FP32 与 per-token-head 量化”的通用角色。
- **CPU_ATTN** 在本机是唯一可用后端，核心约束不是性能而是“能否在本机 ISA 与布局下正确执行”；FP8 KV 失败属于预期行为，不是配置错误或库坏了。

## 踩雷集锦

1. **错误直觉**：`AttentionBackend` 是运行时对象，每个请求会实例化一个后端。**正确认识**：`AttentionBackend` 是类级别的能力描述（大量 `ClassVar` 与类方法）；真正按层持有状态的是 `AttentionMetadataBuilder` 与 `AttentionImpl` 实例。`AttentionBackendEnum` 只是名字到类路径的登记表。

2. **错误直觉**：`CPU_ATTN` 的 `supported_kv_cache_dtypes` 里有 `fp8`，所以本机可以用 FP8 KV。**正确认识**：列表只是后端的潜在能力范围；`supports_kv_cache_dtype` 还检查 `torch.cpu._is_amx_tile_supported() or _is_avx512_supported()`（`cpu_attn.py:66-75`）。本机两者都是 False，实测 `fp8` 被拒绝，`--kv-cache-dtype fp8` 抛 `ValueError`。

3. **错误直觉**：`get_attn_backend_cls` 返回了 `CPU_ATTN`，就说明配置通过了完整校验。**正确认识**：CPU 平台选择路径对普通 attention 只检查 KV dtype（`cpu.py:206-215`），没有调用 `CPUAttentionBackend.validate_configuration()`；`block_size=48` 在选择函数下仍返回 `CPU_ATTN`，但 `validate_configuration` 会返回 `['block_size not supported']`。区分“选择函数”与“完整能力校验”。

4. **错误直觉**：手动指定 `--attention-backend FLASH_ATTN` 在任何平台都会报错或使用它。**正确认识**：GPU 的手动路径会用 `validate_configuration` 拒绝不合法后端并抛 `ValueError`（`cuda.py:462-490`）；CPU 的路径则对非 MLA 的显式后端记录 info 日志后回退到 `CPU_ATTN`（`cpu.py:206-215`）。本章探针在 CPU 上实测 `explicit FLASH_ATTN -> CPUAttentionBackend`。

5. **错误直觉**：`MLACommonBackend.get_name()` 返回 `"TRITON_MLA"`，所以所有 MLA 后端都是 Triton。**正确认识**：`MLACommonBackend` 是共享基类（`vllm/model_executor/layers/attention/mla_attention.py:1992`），`FlashMLABackend`、`CPUMLABackend`、`AMXMLABackend` 各自覆盖 `get_name` 与能力；`FlashMLA` 还固定 block 64、限制 CC major 9/10（`flashmla.py:57-76`）。

6. **错误直觉**：`AttentionMetadata` 有一套固定字段，所有后端都一样。**正确认识**：`AttentionMetadata` 是空基类（`backend.py:402`）；共享字段在 `CommonAttentionMetadata`（`backend.py:410`），各后端再定义自己的 dataclass（如 `CPUAttentionMetadata` 在 `cpu_attn.py:118`、`FlashAttentionMetadata` 在 `flash_attn.py:614`）。读 kernel 参数时看具体后端类型。

7. **错误直觉**：CPU 上 `block_size=48` 的 ISA 选择 `vec16` 说明 block 48 被后端支持。**正确认识**：`_get_attn_isa` 是对 kernel 实现的降级选择（当 block 不是 32 倍数时用 `vec16`），而能力表的 `get_supported_kernel_block_sizes()` 声明 `[MultipleOf(32)]`，两者处于不同层；框架配置校验应依据能力表，直接调用私有 ISA 函数只是理解分支，不是配置入口。

## 进阶：再往深一层

- **动态注册与覆盖**：`AttentionBackendEnum.register(name, path)` 可以在运行期新增枚举成员，`register_backend` 可以改名/覆盖已有成员（`registry.py:190-220`、`:360-430`）。`CUSTOM` 必须注册后才能 `get_path()`。第三方插件若要在不修改 vLLM 的情况下加后端，通常从这条路径入手；`guided`：确认自定义类继承 `AttentionBackend`、提供 `get_name`/`get_impl_cls`/`get_builder_cls` 并实现 `validate_configuration` 依赖的方法。
- **布局交集**：`supported_kv_cache_layouts` 是 0.35.0 的新能力（`backend.py:392-398`），`KVCacheLayout` 用 stride 置换描述 5D 物理布局（`kv_cache_layout.py:15-50`）。当模型有多个 KV cache group 或多个后端（例如 MLP/注意力混合、滑块窗口与全注意力混合）时，引擎需要在这些集合里找共同布局；这部分算法不在本章展开，读 `vllm/v1/core/` 与 KV cache 初始化相关代码时注意 `supported_kv_cache_layouts` 的返回 `None` 语义（`None` 表示任意布局，空元组不是“无布局”而是需要具体检查）。
- **复合后端**：文档 `docs/design/attention_backends.md:46-87` 介绍了 Hopper 上的 `TRITON_FLASH_ATTN` 与 Blackwell 上的 `TRITON_FLASHINFER`：当 batch 当前 query 需要双向图像注意力时用 Triton，因果文本 prefill/decode 用 FlashAttention/FlashInfer，共享 KV cache。这是“一个 backend 名字、内部按 batch 路由到多个子实现”的例子；实现细节与多模态前缀校验属于高级主题。
- **CUDA graph 与重排**：`AttentionMetadataBuilder._cudagraph_support`（`AttentionCGSupport` 的四个级别：`ALWAYS`、`UNIFORM_BATCH`、`UNIFORM_SINGLE_TOKEN_DECODE`、`NEVER`，`backend.py:567-590`）与 `reorder_batch_threshold` 会影响 `ModelRunner` 的 `dispatch_cg_and_sync_dp` 与 `sort_batch_req_ids`。CPU 上不会走真 CUDA graph；这属于 `guided` 的 GPU 调优与调试内容。
- **CPU_ATTN 的 builder 与 ISA**：`CPUAttentionMetadataBuilder.__init__`（`cpu_attn.py:139-170`）会在构造时算 `self.isa = _get_attn_isa(...)`，把 ISA 选择固化到 builder；之后同层的 kernel 走同一个 ISA。若你在改 CPU 后端，改 `_get_attn_isa` 的分支后要确认 builder 在配置校验通过后才会构造，否则会出现“选择器允许、builder 抛 NotImplementedError”的路径差异。

## 动手练习

1. 运行 `20_attention_backends_probe.py`，然后修改脚本在 `validate_configuration` 用例中增加 `dtype=torch.float32` 与 `dtype=torch.int8`。预测 CPU_ATTN 对两者的 `invalid_reasons`，运行核对。
2. 在 `_get_attn_isa` 调用列表里增加 `(torch.bfloat16, 32, 64, "auto")`、`(torch.float32, 64, 64, "auto")` 与 `(torch.bfloat16, 64, 48, "auto")`。预测返回值（提示：block 32 是 32 的倍数；head 48 满足 `%16 == 0` 且 `%32 != 0`），运行核对。
3. 打开 `vllm/v1/attention/backends/cpu_attn.py:48-116`，把每个 `supports_*` 方法与本章表格逐项对照；找出一个“表里没写但源码有”的能力（例如支持的 attention type 或 layout 约束），补充到自己的笔记。
4. 在脚本中增加一个 `kv_cache_dtype="fp8_e4m3"` 的 `validate_configuration` 用例与一个 `block_size=32` 的合法用例。预测结果，运行核对。再思考：为什么 `fp8_e4m3` 在 `supported_kv_cache_dtypes` 里但本机仍不通过？
5. 阅读 `vllm/platforms/cpu.py:164-215`，写出 CPU 选择 `CPU_ATTN`、`CPU_MLA`、`AMX_MLA` 的完整分支条件；再用本章“选择函数没有调用完整校验”的事实，解释“为什么 `block_size=48` 能返回路径但不能保证 kernel 能跑”。
6. `guided`：在有 NVIDIA GPU（CC ≥ 7.5）的环境里，打开 `VLLM_LOGGING_LEVEL=DEBUG`，运行一个短请求并记录日志中的后端选择与 invalid reasons；再显式传 `--attention-backend FLASH_ATTN`/`--attention-backend FLASHMLA`，对比手动校验与自动优先级的行为。CPU 上不要伪造日志。

## 本章重点整理

- `AttentionBackend`（`backend.py:57`）是类级别能力描述：dtype、KV dtype、head size、block size、compute capability、特性开关、KV 布局组合约束。
- `validate_configuration()`（`backend.py:296`）把不兼容原因收成 `list[str]`，汇总所有失败条件，供选择器聚合与错误报告；它不直接抛异常。
- `AttentionBackendEnum`（`registry.py:34`）登记名字到类路径；`get_path()`/`get_class()` 支持运行期覆盖；`CUSTOM` 未注册会 `ValueError`。
- `AttentionSelectorConfig`（`selector.py:25`）汇总模型/缓存/特性参数；`get_attn_backend`（`:111`）从当前 `VllmConfig` 构造它，并交给平台 `get_attn_backend_cls`；结果按配置缓存（`_cached_get_attn_backend`，`:212`）。
- CPU 平台（`platforms/cpu.py:164`）：sparse 直接拒绝；MLA 可选 `AMX_MLA`/`CPU_MLA`；普通 attention 用 `CPU_ATTN` 并检查 KV dtype；显式指定其他后端会记录并回退。它**不** 对普通 attention 跑完整 `validate_configuration`。
- 本机选中 `CPU_ATTN`，因为 `CpuPlatform` 只提供 CPU 后端；`avx512=False`、`amx=False`，所以 FP8 失败、BF16/FP16 走 `vec`、非 32 倍数 block 走 `vec16`。CPU_ATTN 只接受 `LBHNC` 布局（`cpu_attn.py:81-84`）。
- 主后端：CPU_ATTN（本机可测）、FlashAttention（FP16/BF16，CC ≥ 8，默认 block `MultipleOf(16)`）、FlashInfer（KV dtype 更广，CC 8.0–12.1，NVFP4 组合约束）、Triton（FP32 与 per-token-head 量化，block 16 倍数，head ≥ 32）、MLA 家族（latent head size 320/512/576；FlashMLA 固定 block 64；CPU_MLA 仅 auto KV、block 16、head 576）。

## 自我检核

- [ ] 不看源码，能否说出 `AttentionBackend`、`AttentionMetadataBuilder`、`AttentionImpl`、`AttentionMetadata` 四者各自负责什么？为什么 `AttentionMetadata` 是空基类而 `CommonAttentionMetadata` 有字段？
- [ ] `validate_configuration()` 为什么返回原因列表而不是抛异常？请用一个“同时触发三个不兼容”的假设配置说明它在自动选择与手动选择下分别怎样被使用。
- [ ] 本机 `CPU_ATTN` 的 `supported_kv_cache_dtypes` 包含 `fp8`，为什么实际 `supports_kv_cache_dtype("fp8")` 是 `False`？如果换到一颗支持 AMX 的 x86 CPU，哪个分支会改变？
- [ ] 为什么 CPU 平台对 `block_size=48` 仍返回 `CPUAttentionBackend`，而 `validate_configuration` 却报 `block_size not supported`？你在排障时应该看哪一层？
- [ ] 给定 `head_size=512`、SM90、FP8 KV，FlashAttention 的 block size 约束与普通情况有什么不同？这类跨字段约束写在哪个方法里？
- [ ] 面试式问题：请设计一个“CPU 上跑 DeepSeek 风格 MLA 模型”的后端选择方案，说明你会选 `CPU_MLA` 还是 `AMX_MLA`、为什么，以及 KV dtype、block size、head size 各受什么限制。

## 延伸阅读

- **[vLLM v0.35.0 — Attention Backend Feature Support](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/attention_backends.md)**
  - **读哪里**：`Setting the Attention Backend`、`Backend Selection Behavior`（Manual/Automatic Selection，约 108-134 行）、`Backend Priority (CUDA)` 与 `Legend`。
  - **能学到什么 / 关联**：官方对命令行/Python API 指定后端的方式、手动校验报错示例与自动优先级含义；读完后能解释本章“优先级只是合法集合内的排序”。
  - **前提**：读过本章的 `validate_configuration` 与平台选择流程；知道 MHA/GQA/MLA 的区别。
- **[vLLM v0.35.0 — `vllm/v1/attention/backends/cpu_attn.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/backends/cpu_attn.py)**
  - **读哪里**：`CPUAttentionBackend`（约 48 行）、`CPUAttentionMetadata`（约 118 行）、`CPUAttentionMetadataBuilder.__init__`（约 139 行）、`_get_attn_isa`（约 528 行）。
  - **能学到什么 / 关联**：本机所有实测结论的源码依据；重点看 `supports_kv_cache_dtype` 的 ISA 判断、`supported_kv_cache_layouts` 与 builder 里 `self.isa` 的固化。
  - **前提**：本机有 `.scratch/vllm-env`，能运行 `20_attention_backends_probe.py`；知道 `torch.cpu._is_avx512_supported` 等查询会随机器变化。
- **[vLLM v0.35.0 — `vllm/v1/attention/backends/registry.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/backends/registry.py)**
  - **读哪里**：`AttentionBackendEnum`（约 34 行）、`get_path`/`get_class`（约 218-236 行）、`register_backend`（约 360 行起）、`_ATTN_OVERRIDES`（约 356 行）。
  - **能学到什么 / 关联**：枚举覆盖、`CUSTOM` 注册、未知名字的友好报错；写自定义/插件后端时的入口。
  - **前提**：读过本章枚举部分；知道 Python `Enum` 与模块导入的基本机制。
- **[vLLM v0.35.0 — `vllm/v1/attention/selector.py`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/selector.py)**
  - **读哪里**：`AttentionSelectorConfig`（约 25 行）、`get_attn_spec_kind`（约 70 行）、`get_attn_backend`（约 111 行）、`_cached_get_attn_backend`（约 212 行）。
  - **能学到什么 / 关联**：运行时如何从 `VllmConfig` 合成选择配置、`backend_per_kind` 如何覆盖、缓存键如何设计。
  - **前提**：知道 `NamedTuple` 与 `functools.cache`；读过本章 CPU/GPU 选择流程。
- **[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)** — Dao et al., NeurIPS 2022
  - **读哪里**：第 3 节（IO-aware 分块算法与 HBM 访问分析）与第 4 节（实现与实验设置）。
  - **能学到什么 / 关联**：为什么 FlashAttention 会对 head size、dtype、硬件代际有约束；理解本章能力表背后的性能与内存层次原因，而不是死记数字。
  - **前提**：知道 attention 的 Q/K/V 与 softmax；读过 Ch 01/Ch 09 的分块直觉。

下一章进入模型前向之后的阶段：`ModelRunner` 拿到 hidden states 后如何算 logits、应用采样策略，并把 token 变成可流式返回的文本。

→ [Ch 21 — 采样与输出处理](./21-sampling-and-output.md)
