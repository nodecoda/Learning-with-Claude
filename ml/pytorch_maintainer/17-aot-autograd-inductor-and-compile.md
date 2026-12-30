# Ch 17 — AOTAutograd、Functionalization、Decomposition 与 Inductor 接口

> **目标**：把 `torch.compile` 后端侧的主干拆成四个可维护的接口：AOTAutograd 的 `aot_function`/`aot_module_simplified`、Functionalization 的 mutation/aliasing 处理、Decomposition 表的选择与注册、以及 Inductor 的 `compile_fx` 入口与 debug 产物。读完后，你能判断一个编译器问题该落在抓图、函数化、分解、AOT 分区还是 Inductor 后端，并能用 `TORCH_LOGS`/`TORCH_COMPILE_DEBUG` 取证。
> **环境/基线**：源码依据为 `/data/pytorch`（`version.txt = 2.17.0a0`，HEAD `fd9446a5b80`，2026-12-22）；运行环境为 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665`，无 GPU）。源码行号按 `/data/pytorch` 核对；CPU 实验来自 runtime wheel 2.16，CUDA/Triton/AOTInductor 相关段落标 `guided`。
> **前置**：[Ch 16 Dynamo、FX、FakeTensor 与 Export](./16-dynamo-fx-fake-tensor-and-export.md)、[Ch 09 Autograd 图模型](./09-autograd-graph-model.md)；Inductor 六段细节请读 [`compilers/inductor_deep_dive/01-inductor-architecture-map.md`](../../compilers/inductor_deep_dive/01-inductor-architecture-map.md)、[`02-three-graphs-and-boundaries.md`](../../compilers/inductor_deep_dive/02-three-graphs-and-boundaries.md)、[`06-post-grad-pass-pipeline.md`](../../compilers/inductor_deep_dive/06-post-grad-pass-pipeline.md)、[`20-dynamic-shapes-and-guards.md`](../../compilers/inductor_deep_dive/20-dynamic-shapes-and-guards.md)。本章只讲接口、边界与 debug，不重复那六段。

## 17.1 为什么维护者关心

Dynamo 抓到的是一张 FX 图，但把 FX 图变成可执行的高性能代码，中间还有一条很长的契约链：

- 前向可能有 in-place 修改、view/alias、输入 mutation；后端通常不希望处理这些 Python 语义，需要 Functionalization 把计算转换成纯函数形式，并在边界处修复输入输出。
- 前向和反向需要一起分析：AOTAutograd 先抓 joint forward/backward 图，再用 partitioner 拆成 forward 与 backward，分别交给 backend compiler。
- 高级算子（如 `silu`、`layer_norm`、`scaled_dot_product_attention`）需要按后端能力分解（decomposition）；分解表选错会导致后端不支持、性能退化或语义差异。
- Inductor 的入口 `compile_fx` 不只做 codegen，还负责选择 decomposition、设置 config、调用 AOTAutograd、构造 forward/backward/inference compiler，并把 FX 图交给内部 lowering。
- 用户看到的错误经常来自某一层：缺少 decomposition、functionalization 不支持某个 alias、AOTAutograd 的 saved tensor/metadata 不匹配、Inductor lowering 失败、或 debug 日志里根本看不到预期图。

维护者首先要能做“层级定位”：同一个 `AssertionError` 可能来自分解表缺项，也可能来自 functionalization 的别名断言，还可能来自 Inductor 的 scheduler。直接改后端 kernel 往往治标不治本；先确认错误在 AOTAutograd 之前、之中还是之后，再决定改哪一层。

## 17.2 先建立直觉：从 FX 图到可执行后端

```text
Dynamo / FX GraphModule + FakeTensor example inputs
        │
        ▼
torch/_inductor/compile_fx.py::compile_fx
  ├─ 选择 decomposition 表：显式传入 / select_decomp_table()
  ├─ 应用 config_patches
  └─ 调 _compile_fx_main
        │
        ▼
torch/_functorch/aot_autograd.py::aot_module_simplified
  ├─ create_aot_state：flatten 输入、FakeTensor、AOTConfig
  ├─ aot_stage1_graph_capture
  │    ├─ FunctionalTensorMode + make_fx
  │    ├─ 需要 autograd 时 trace joint fw/bw
  │    └─ 收集 ViewAndMutationMeta（哪些输入被修改、哪些输出存给 backward）
  └─ aot_stage2_compile
       ├─ needs_autograd == True → partition_fn → fw_compiler/bw_compiler
       └─ 推理/无需 autograd → inference_compiler
        │
        ▼
Inductor 内部 compile_fx_inner（六段流水线：
  GraphLowering → Scheduler/融合 → 代码生成 → wrapper/缓存）
  [本章不展开，见 compilers/inductor_deep_dive]
```

这里有两个容易混淆的“前向/反向”概念：

1. **任务级 forward/backward**：用户函数里可能显式调用 `y.backward()`，或由 `torch.compile` 包装的模块在训练时自动触发 autograd。
2. **AOTAutograd 的 joint graph**：AOTAutograd 为了分析梯度，先把 forward 与 backward 的数学关系写进一张 joint FX 图（利用 `torch.fx` + functionalization 构造），再 partition 成两张独立图交给编译器。

还要区分三个变换：

| 变换 | 输入 | 输出 | 解决的问题 | 常见落点 |
|---|---|---|---|---|
| Functionalization | 含 mutation/alias 的 ATen 图 | 纯函数式原语图 + 边界 fix-up | 后端难以表示原地修改与别名 | `functional_tensor.py`、`eager_transforms.py` |
| Decomposition | 高级算子（如 `silu`） | 更基础算子的组合 | 后端支持集有限、需要 canonical form | `torch/_decomp/`、`torch/_inductor/decomposition.py` |
| Partition | joint fw/bw 图 | forward 图 + backward 图 | 分离 fw/bw 编译与保存张量 | `torch/_functorch/partitioners.py` |

## 17.3 主线：AOTAutograd 接口、Functionalization、Decomposition 与 compile_fx

### 17.3.1 AOTAutograd 的四个入口

`torch/_functorch/aot_autograd.py:739` 的 `aot_function` 是最基础的函数式入口：给定 `fn`、`fw_compiler`、`bw_compiler`、`partition_fn`、`decompositions` 等，返回一个保留 eager 语义的 callable。docstring（`:755-805`）说明它用 torch dispatch 机制追踪 forward/backward，生成 joint graph，用 partitioner 拆分，再分别调用 `fw_compiler`/`bw_compiler`；`inference_compiler` 在不需要 autograd 时使用。

实现流程在 `torch/_functorch/aot_autograd.py:807` 创建 `AOTConfig`；在返回函数（`:827`）里 flatten 参数；首次调用时在 `:846` 调 `create_aot_state`，`:856` 调 `aot_stage1_graph_capture`，`:857` 调 `aot_stage2_compile`。之后命中缓存直接调用编译结果。

`torch/_functorch/aot_autograd.py:874` 的 `aot_module` 是模块级包装；`torch/_functorch/aot_autograd.py:1169` 的 `aot_module_simplified` 是低开销版本，docstring（`:1190-1199`）说明它面向 Dynamo 这类前端：输入/输出已经 flatten、函数/模块静态，因此可以省掉 pytree 解析、AOTAutograd cache、每次 forward 读取 params/buffers 的开销。它的 `prepare_aot_module_simplified` 在 `:1224`，`create_aot_state` 在 `:1266`，stage1/stage2 在 `:1276-1277`，最后 `:1310` 用 `simple_wraps` 包装 forward。

`torch/_functorch/aot_autograd.py:1599` 的 `aot_export_module` 是导出路径：返回 FX 图与 `GraphSignature`，图输入输出经 pytree flatten，模块参数与 buffer 被 lift 成图输入，图 fully functionalized，输入 mutation 变成额外输出，`trace_joint=True` 时返回 joint 图与梯度。理解这四个入口，能避免把 `torch.compile` 的后端接错层：Dynamo 接 `aot_module_simplified`，独立实验用 `aot_function`，export 用 `aot_export_module`。

`AOTConfig` 的关键字段在 `torch/_functorch/_aot_autograd/schemas.py:1236`：`decompositions`（`:1244`）、`pre_dispatch`（`:1256`，注释写明只在 export 中为真）、`disable_functionalization`（`:1269`）。这些字段决定后面阶段走哪条路径；调试时先确认这些布尔值，而不是猜图为什么少了一层变换。

### 17.3.2 Stage 1：joint 抓图与 metadata

`torch/_functorch/_aot_autograd/graph_compile.py:270` 的 `aot_stage1_graph_capture` 是 stage1 入口。它准备 `AOTDedupeWrapper`、`AOTSyntheticBaseWrapper` 等 wrapper（`:317-320`），并根据 `aot_config.disable_functionalization` 选择是否启用 token/effect 处理。`aot_stage2_compile`（`:554`）负责第二阶段：当 `aot_state.needs_autograd and not aot_state.aot_config.pre_dispatch` 时走 `aot_stage2_autograd`（`:575`），否则走 `aot_stage2_inference`（`:584`），并使用 `inference_compiler`。

真正的图构造在 `torch/_functorch/_aot_autograd/graph_capture.py:95` 的 `_create_graph`：

- 若 `disable_functionalization` 为真，上下文是 `nullcontext`（`:119`）；否则创建 `FunctionalTensorMode`（`:122-128`）；
- 在 `enable_python_dispatcher()` 与模式上下文中调用 `make_fx`（`:138`），并传入 `decomposition_table=aot_config.decompositions`、`pre_dispatch=aot_config.pre_dispatch`；
- `make_fx` 在无真实数据的情况下用 FakeTensor + Proxy 追踪，把 Python/ATen 调用变成 FX 图。

需要 autograd 时，`torch/_functorch/_aot_autograd/graph_capture.py:485` 的 `aot_dispatch_autograd_graph` 构造 joint 输入 `(flat_args, traced_tangents)`（`:504`），在 `:513` 调 `create_joint` 得到 joint 函数，在 `:544` 调 `_create_graph_and_save_traced_inputs` 生成最终 joint FX 图。`:584-586` 在开启 functionalization 时断言图中没有 mutating ops（`assert_functional_graph`）。这一步保证交给 partitioner 的 joint 图是函数式的。

`torch/_functorch/partitioners.py:1630` 的 `default_partition` 负责拆图。docstring（`:1638-1649`）说明默认行为尽量贴近原始 `.forward()`/`.backward()`：前向图收集从 forward 输入到 forward 输出之间的算子，并把需要给 backward 用的张量作为 forward 输出“存起来”；剩余算子进入 backward 图。这个约定决定了 backward 编译器看到的额外输入是“保存张量 + grad_outputs”，也是重计算（recomputation）优化可以介入的位置。

注意 `_create_graph` 与 `FunctionalTensorMode` 的注释（`torch/_subclasses/functional_tensor.py:452-458`）：在 AOTAutograd 中 functionalization 会运行两次——一次用于 metadata 收集（`run_functionalized_fw_and_collect_metadata`，看哪些张量需要函数化、发现需要多少 token），一次在 `make_fx` 中真正追踪。理解这一点，就不会把“为什么日志里两次看到 functionalization”误判成 bug。

### 17.3.3 Functionalization：把 mutation 与 alias 变成纯函数

`torch/_functorch/eager_transforms.py:1604` 的 `functionalize` 是面向用户/测试的变换入口，docstring（`:1607-1643`）说明它移除函数中的中间 mutation 与 alias：`intermediate.foo_()` 被替换成 `intermediate_updated = intermediate.foo()`，同时保留语义；对函数输入的 mutation，会在变换结束后做 fix-up，把“本应修改”的数据写回输入。

在编译器内部，`torch/_subclasses/functional_tensor.py:119` 的 `FunctionalTensor` 与 `torch/_subclasses/functional_tensor.py:427` 的 `FunctionalTensorMode` 是具体实现。mode 的 `_mode_key` 设置为 infra 模式的 `FUNCTIONAL`（`:441`），`pre_dispatch` 决定走 `DispatchKey.PreDispatch`（`:444`）。`FunctionalTensor` 包装原始张量与更新表，读操作看到最新值，写操作生成新值并记录“原始张量应由哪个新值更新”；最终在边界把更新写回或作为额外输出返回。

这一层维护不好，常见后果是：

- 图中残留 `aten.add_`/`aten.mul_` 等 mutating 算子，后端拒绝或给出错误代码；
- view/alias 关系丢失，反向保存的错误张量被覆盖；
- 输入 mutation 没有变成输出，调用方看到的值与 eager 不一致；
- effectful op 的 token 顺序错乱，side effect 在前反向之间乱序。

维护者修 functionalization 问题时，要先判断这个算子是否已有 functional variant、是否需要 `return_and_correct_aliasing`、是否存在 effect token；再用 Ch 16 的 `torch._dynamo.explain` 与 `torch.fx` 查看图里是否已经函数化。

### 17.3.4 Decomposition：选哪张表、注册到哪里

`torch/_decomp/__init__.py:38` 定义 `global_decomposition_table`，按用途分三张表：`decomposition_table`（`:42`，post_autograd）、`pre_autograd_decomposition_table`（`:43`）、`meta_table`（`:44`）。`:235` 的 `register_decomposition` 只接受 `post_autograd`、`pre_autograd`、`meta` 三种类型，并把 op 注册进对应表；`:259` 的 `get_decompositions` 从指定表按 op 列表取出分解函数；`:330` 的 `core_aten_decompositions` 返回核心 ATen 分解集合，是后端常用基线。

Inductor 的默认表选择在 `torch/_inductor/decomposition.py:1330` 的 `select_decomp_table`：它根据 `config.fallback_random`、`config.fallback_embedding_bag_byte_unpack` 等配置决定返回哪张表（`:1332-1339`）。`compile_fx` 如果收到显式 `decompositions`，就使用 `_ConstantDecompTable`（`torch/_inductor/compile_fx.py:3316-3321`）；否则使用 `select_decomp_table`。因此“为什么我的 `silu` 在 AOT 图里还在，而 Inductor 里没了”要用两层来看：AOTAutograd 抓图时用传入的 `decompositions`，Inductor 入口又可能再做自己的选择。

一个最小分解对照：

```python
import torch
from torch._functorch.aot_autograd import aot_function
from torch._functorch._aot_autograd.utils import make_boxed_func
from torch._decomp import get_decompositions

def f(x):
    return torch.nn.functional.silu(x)

def cap(store):
    def compiler(gm, inputs):
        store.append(gm)
        return make_boxed_func(gm.forward)
    return compiler

plain, dec = [], []
x = torch.tensor([1.0, 2.0])
aot_function(f, fw_compiler=cap(plain))(x)
aot_function(
    f,
    fw_compiler=cap(dec),
    decompositions=get_decompositions([torch.ops.aten.silu.default]),
)(x)

ops = lambda gm: [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
print("without_decomp:", ops(plain[0]))
print("with_silu_decomp:", ops(dec[0]))
```

实跑输出：

```text
without_decomp: ['aten.silu.default']
with_silu_decomp: ['aten.sigmoid.default', 'aten.mul.Tensor']
```

这说明 decomposition 直接改变后端看到的算子集。维护者新增/修改 decomposition 时必须同时检查：分解前后数值与梯度是否一致、dtype/device/广播是否保持、是否引入后端不支持的 op、是否改变 `torch.export`/AOT 图稳定性、以及测试是否覆盖动态 shape 与空张量。只把 `silu` 展开成 `sigmoid * x` 不够；要验证 `silu` 的边界与梯度公式。

### 17.3.5 `compile_fx`：Inductor 的总入口与 AOTAutograd 的接线

`torch/_inductor/compile_fx.py:3292` 的 `compile_fx` 是 Inductor 后端的主入口。docstring（`:3301-3315`）明确：虽然它住在 `torch._inductor`，但它负责调用 AOTAutograd，最终再把内部编译工作交给 `inner_compile`；调用方使用 `torch.compile(..., backend="inductor")` 时的端到端调度从 `compile_fx` 开始。docstring 还警告：`compile_fx` 接管传入 `model_` 的所有权，可能修改它，需要保留原图时先复制。

接口层的关键动作：

1. **Decomposition 选择**：显式 `decompositions` 用 `_ConstantDecompTable`，否则 `select_decomp_table`（`:3316-3321`）。
2. **Config patches**：`:3336-3346` 用 `patch_compile_options(config_patches)` 包裹递归调用，保证 backward 编译也在相同的 config 下进行。
3. **进入主流程**：`:3411` 调 `_maybe_wrap_and_compile_fx_main`，再到 `_compile_fx_main`（`:3455`、`:3505`）。`_compile_fx_main` 的 docstring（`:3517-3524`）概述步骤：pre-grad passes → 创建 `fw_compiler`/`bw_compiler` → 调 AOTAutograd（joint graph + decompositions → partition → 调 fw/bw compiler → 组装）→ 完成。
4. **构造编译器**：`:3553` 附近构造 `fw_compiler_base`/backward compiler；`:3608` 检测或创建 `FakeTensorMode`；`:3616` 起是 AOT export 分支（`V.aot_compilation and not config.enable_autograd_for_aot` 时走 export 路径）；`:3704` 调用 `dynamo_common.aot_autograd(...)`，把 `fw_compiler`、`bw_compiler`、`inference_compiler`、`decompositions`、`partition_fn`、`pre_grad_passes` 等交给 AOTAutograd，最后对 `(model_, example_inputs_)` 执行。

换句话说，Inductor 的入口不是“直接 lower FX 图”，而是：

```text
compile_fx(model_, example_inputs_)
  → 选 decomp / patch config
  → 创建 fw/bw/inference compiler（内部最终调 compile_fx_inner）
  → aot_autograd(model_, example_inputs_)  [AOTAutograd 负责 joint/partition]
  → compile_fx_inner 在 post-grad 图上做 GraphLowering/Scheduler/codegen
```

这也解释了为什么很多 Inductor 问题要在 AOT 图而不是 Inductor IR 里查：如果算子没有在 decomposition 阶段展开，或者 functionalization 没把 mutation 消掉，Inductor 看到的已经是“错误的图”，后面再改 codegen 只能补丁式绕过。反之，如果 AOT 图正确而 `output_code.py` 里的 kernel 不对，才应该进入 Inductor lowering/调度/codegen 的六段细节。

`torch/_inductor/compile_fx.py:3292` 还体现了 Inductor 与 `torch.export`/AOT export 的接线：`_compile_fx_main` 里存在 AOT export 分支（`:3616` 起），说明“导出的图”与“训练/推理编译图”共享一部分编译器基础设施，但输入契约与 IR 版本不同。维护者改动 `compile_fx` 签名、`config_patches` 或 AOT 调用参数时，要同时检查 `torch.compile`、`torch.export`、AOTInductor 与测试入口。

### 17.3.6 Debug 入口：先看哪张图，再看哪份日志

Inductor/AOTAutograd 的调试入口有三类，分别回答不同问题：

1. **`TORCH_LOGS` 结构化日志**：`torch/_logging/_internal.py:50` 定义环境变量 `TORCH_LOGS`，`:226`/`:227` 有 `aot_graphs`/`aot_joint_graph`，`:241` 有 `output_code`。用 `TORCH_LOGS="aot_graphs"` 看 AOT 分区前后的 FX 图，用 `TORCH_LOGS="output_code"` 看 Inductor 生成的 wrapper/kernel 源码。`TORCH_LOGS` 适合“图里有什么算子”“生成代码长什么样”。
2. **`TORCH_COMPILE_DEBUG=1` 工件目录**：`torch/_inductor/config.py:3715` 的 `trace.enabled` 读取该变量，`:3722` 的 `debug_dir` 与 `:3731` 的 `fx_graph`/`fx_graph_transformed` 控制产物。`torch/_inductor/debug.py:312` 的 `enable_aot_logging` 在 debug 模式写 AOT 日志；`:507` 的 `DebugContext`、`:511` 的 `create_debug_dir` 为每次编译建目录，`:593`/`:608` 根据 `config.debug` 建目录，`:680`/`:713`/`:721`/`:725`/`:760` 分别输出 `fx_graph`、`fx_graph_transformed`、`ir_pre_fusion`、`ir_post_fusion`、`output_code`。适合“在哪里分叉、transformed 图与融合前后 IR 有什么区别”。
3. **Python 级 `torch._inductor.debug` / `config.trace` API**：在脚本里设置 `torch._dynamo.config.debug_dir_root`（避免污染仓库）或用 `torch._inductor.config.trace.*` 打开子开关；适合复现实验与自动化测试。

**（guided）** CUDA/Triton 下的 kernel 调试、AOTInductor 打包、远程编译缓存与性能数字，本机 CPU 无法实测；相关路径只可按源码与官方文档学习，不能把 CPU 输出外推到 GPU。

## 17.4 源码落点：后端主线的锚点

| 关注点 | 源码锚点 | 读什么 |
|---|---|---|
| `aot_function` | `torch/_functorch/aot_autograd.py:739`、`:807`、`:827`、`:846`、`:856`、`:857` | 签名与 docstring、AOTConfig、flatten、stage1/stage2 |
| `aot_module`/`aot_module_simplified` | `torch/_functorch/aot_autograd.py:874`、`:1169`、`:1224`、`:1266`、`:1276`、`:1277` | 模块包装、低开销前提、prepare/state/stage1/stage2 |
| `aot_export_module` | `torch/_functorch/aot_autograd.py:1599` | 导出图契约、lift 参数、functionalization、输入 mutation 输出 |
| AOTConfig | `torch/_functorch/_aot_autograd/schemas.py:1236`、`:1244`、`:1256`、`:1269` | decompositions、pre_dispatch、disable_functionalization |
| Stage1/Stage2 | `torch/_functorch/_aot_autograd/graph_compile.py:270`、`:317`、`:360`、`:554`、`:575` | wrappers、joint tracing 条件、autograd/inference 分支 |
| 抓图与 joint | `torch/_functorch/_aot_autograd/graph_capture.py:95`、`:119`、`:122`、`:138`、`:485`、`:504`、`:513`、`:544`、`:584` | FunctionalTensorMode、make_fx、joint input、create_joint、functional 断言 |
| 分区 | `torch/_functorch/partitioners.py:1630`、`:1638` | 默认 fw/bw 分区与保存张量约定 |
| Functionalization | `torch/_functorch/eager_transforms.py:1604`、`:1607`；`torch/_subclasses/functional_tensor.py:119`、`:427`、`:441`、`:452` | 去 mutation/alias、输入 fix-up、mode 与两次运行注释 |
| Decomposition 表 | `torch/_decomp/__init__.py:38`、`:42`、`:43`、`:44`、`:235`、`:259`、`:330` | 三张全局表、注册、查询、core ATen 集合 |
| Inductor 分解选择 | `torch/_inductor/decomposition.py:1330`、`:1332` | fallback 配置与默认表选择 |
| `compile_fx` 接口 | `torch/_inductor/compile_fx.py:3292`、`:3316`、`:3336`、`:3411`、`:3455`、`:3505`、`:3517` | 入口、decomp、config patch、主流程与 docstring |
| AOT 接线 | `torch/_inductor/compile_fx.py:3553`、`:3608`、`:3616`、`:3704` | fw/bw compiler、FakeTensorMode、export 分支、`aot_autograd` 调用 |
| Debug 日志 | `torch/_inductor/debug.py:312`、`:507`、`:511`、`:593`、`:608`、`:680`、`:713`、`:721`、`:725`、`:760` | AOT 日志、DebugContext、各阶段 artifact |
| Debug 配置 | `torch/_inductor/config.py:3715`、`:3722`、`:3731`；`torch/_logging/_internal.py:50`、`:226`、`:227`、`:241` | `TORCH_COMPILE_DEBUG`、`trace` 开关、`TORCH_LOGS` tag |

读源码时建议按 `compile_fx` → `aot_module_simplified` → `aot_stage1_graph_capture` → `_create_graph`/`aot_dispatch_autograd_graph` → `default_partition` → `aot_stage2_compile` 的顺序，最后再跳进 `compile_fx_inner`（六段细节在 `compilers/inductor_deep_dive`）。不要一上来钻进 GraphLowering 的几百行，先把“哪张图、哪种变换、哪个 compiler 被调用”固定下来。

## 17.5 可跑实验：functionalize、AOT 抓图、decomposition 与 Inductor debug

### 17.5.1 Functionalization：输入 mutation 的 fix-up

下面的函数对输入执行 `x.add_(1)`，再返回 `x * 2`：

```python
import torch
from torch.func import functionalize

def input_mut(x):
    x.add_(1)
    return x * 2

xi = torch.zeros(2)
yi = functionalize(input_mut)(xi)
print("input_after:", xi.tolist(), "output:", yi.tolist())
```

实跑输出：

```text
input_after: [1.0, 1.0] output: [2.0, 2.0]
```

`functionalize` 把图内的 `add_` 变成非原地计算，但语义要求调用方看到的输入仍然被修改；所以在函数末尾做 fix-up，把“本应写入输入”的值写回 `xi`，同时返回 `yi`。这与 Ch 17 的 AOTAutograd 契约一致：AOT 会把输入 mutation 转成额外输出，调用方负责应用；`functionalize` 独立使用时则在边界内部完成 fix-up。

### 17.5.2 AOTAutograd：抓 forward/backward 图

用 `aot_function` 配合自定义 compiler 捕获 fw/bw 图。注意 compiler 必须返回一个 callable；为了让 AOTAutograd 的 boxed calling convention 正常工作，这里用 `make_boxed_func(gm.forward)`：

```python
import torch
from torch._functorch.aot_autograd import aot_function
from torch._functorch._aot_autograd.utils import make_boxed_func

fw_graphs, bw_graphs = [], []

def capture(store):
    def compiler(gm, inputs):
        store.append(gm)
        return make_boxed_func(gm.forward)
    return compiler

def f(x):
    y = x + 1
    y.mul_(2)
    return y.sin().sum()

aot_f = aot_function(f, fw_compiler=capture(fw_graphs), bw_compiler=capture(bw_graphs))
x = torch.tensor([0.25, -0.5, 1.0], requires_grad=True)
out = aot_f(x)
out.backward()

print("out:", round(out.item(), 6))
print("x_grad:", [round(v, 6) for v in x.grad.tolist()])
print("fw_ops:", [str(n.target) for n in fw_graphs[0].graph.nodes if n.op == "call_function"])
print("bw_ops:", [str(n.target) for n in bw_graphs[0].graph.nodes if n.op == "call_function"])
print("fw_has_mutation:", any("mul_" in str(n.target) for n in fw_graphs[0].graph.nodes))
```

实跑输出：

```text
out: 0.683141
x_grad: [-1.602287, 1.080605, -1.307287]
fw_ops: ['aten.add.Tensor', 'aten.mul.Tensor', 'aten.sin.default', 'aten.sum.default']
bw_ops: ['aten.expand.default', 'aten.cos.default', 'aten.mul.Tensor', 'aten.mul.Tensor']
fw_has_mutation: False
```

可以看到：

- 前向图包含 `add`、`mul`、`sin`、`sum`；原始代码中的 `y.mul_(2)` 没有以 mutating op 出现在 forward 图里，`fw_has_mutation=False`。
- 反向图包含 `expand`、`cos`、乘法节点；`default_partition` 把 fw 中为 backward 保存的张量与 grad_outputs 作为 backward 输入。
- `make_boxed_func` 保证返回的 callable 接受 boxed 参数列表；如果直接返回 `gm.forward`，runtime 可能发出“doesn't take boxed arguments”的 warning，虽然某些场景还能运行，但不符合 AOTAutograd 的调用约定。这只是调用约定问题，不是图正确性问题，却会让测试与后端插件出现难查的不一致。

### 17.5.3 Decomposition 对照

17.3.4 的 `silu` 对照实验输出为：

```text
without_decomp: ['aten.silu.default']
with_silu_decomp: ['aten.sigmoid.default', 'aten.mul.Tensor']
```

它证明 `decompositions` 参数是一条直接改变图的契约。读者可以再加一个 `torch.nn.functional.gelu` 或 `layer_norm`，分别用空表、`get_decompositions([op])`、`core_aten_decompositions()` 观察图算子集合；预期是会看到更基础算子，但具体拆法必须记录真实输出，不能背公式。

### 17.5.4 Inductor `output_code` 与 `TORCH_COMPILE_DEBUG`

最小 Inductor 输出代码实验：

```bash
TORCH_LOGS="output_code" .scratch/pytorch-env/bin/python - <<'PY'
import torch

def f(x):
    return (x * 2 + 1).relu()

x = torch.tensor([-1.0, 0.5, 2.0])
print("RESULT", torch.compile(f, backend="inductor")(x).tolist())
PY
```

真实输出末尾节选为（省略号代表未贴出的代码行）：

```text
# AOT ID: ['0_inference']
...
cpp_fused_add_mul_relu_0 = async_compile.cpp_pybind(['const float*', 'float*'], r'''
...
def call(self, args):
    arg0_1, = args
    ...
    assert_size_stride(arg0_1, (3, ), (1, ), 'input')
    buf0 = empty_strided_cpu((3, ), (1, ), torch.float32)
    cpp_fused_add_mul_relu_0(arg0_1, buf0)
    return (buf0, )
...
RESULT [0.0, 2.0, 5.0]
```

这是 runtime wheel 2.16 在 CPU 上生成的 C++ 小 kernel，名字包含融合后的 `add_mul_relu`；日志同时写出完整 `output_code` 路径。它证明 `torch.compile(..., backend="inductor")` 走过了 AOT 图、decomposition、scheduling/codegen 与 wrapper 生成。这里只展示足以定位的片段，完整的六段流水线请读 `compilers/inductor_deep_dive`。

再用 `TORCH_COMPILE_DEBUG=1` 看工件目录。为避免污染仓库，把 debug 根目录与 Inductor cache 指向 `/tmp`，并让每次运行使用新目录：

```bash
TORCHINDUCTOR_CACHE_DIR=/tmp/pytorch_cache_ch17_debug_v3 \
TORCH_COMPILE_DEBUG=1 \
.scratch/pytorch-env/bin/python - <<'PY'
import torch

torch._dynamo.config.debug_dir_root = "/tmp/pytorch_compile_debug_ch17_v3"

def f(x):
    return (x * 2 + 1).relu()

x = torch.tensor([-1.0, 0.5, 2.0])
print("RESULT", torch.compile(f, backend="inductor")(x).tolist())
PY
```

实跑输出（时间与 PID 会变化）：

```text
RESULT [0.0, 2.0, 5.0]
model__0_inference_0 debug trace: /tmp/pytorch_compile_debug_ch17_v3/run_2026_12_30_06_19_03_193169-pid_1676452/torchinductor/model__0_inference_0.0
```

`find /tmp/pytorch_compile_debug_ch17_v3 -type f` 列出的真实产物（相对 debug 根目录）为：

```text
run_2026_12_30_06_19_03_193169-pid_1676452/torchdynamo/debug.log
run_2026_12_30_06_19_03_193169-pid_1676452/torchinductor/aot_model___0_debug.log
run_2026_12_30_06_19_03_193169-pid_1676452/torchinductor/model__0_inference_0.0/fx_graph_readable.py
run_2026_12_30_06_19_03_193169-pid_1676452/torchinductor/model__0_inference_0.0/fx_graph_runnable.py
run_2026_12_30_06_19_03_193169-pid_1676452/torchinductor/model__0_inference_0.0/fx_graph_transformed.py
run_2026_12_30_06_19_03_193169-pid_1676452/torchinductor/model__0_inference_0.0/inductor_provenance_tracking_node_mappings.json
run_2026_12_30_06_19_03_193169-pid_1676452/torchinductor/model__0_inference_0.0/ir_post_fusion.txt
run_2026_12_30_06_19_03_193169-pid_1676452/torchinductor/model__0_inference_0.0/ir_pre_fusion.txt
run_2026_12_30_06_19_03_193169-pid_1676452/torchinductor/model__0_inference_0.0/output_code.py
```

如果目录里只有 `debug.log` 而缺少 `fx_graph_*`/`ir_*`，常见原因是 Inductor cache 命中、没有重新编译；设置新的 `TORCHINDUCTOR_CACHE_DIR` 或修改输入/配置可以强制重新编译。调试命令中显式设置 `debug_dir_root` 也是维护者习惯：默认的临时目录可能混杂多个实验，工件难以对应。

## 17.6 Review / 贡献视角：层级定位与 BC

### 17.6.1 改动该落在哪一层

编译器 review 常见的错误是“在后端打补丁，掩盖前端的语义问题”。可以先按现象定位：

- **图里还有 mutating op / alias 丢失**：先看 Functionalization（`functional_tensor.py`、`eager_transforms.py`），确认是否需要 functional variant、`return_and_correct_aliasing` 或 effect token；不要直接让 Inductor codegen 支持所有 mutation。
- **后端不支持某个高级 op**：看 Decomposition（`torch/_decomp/` 与 `torch/_inductor/decomposition.py`），确认算子是否有正确分解、是否应加入 `core_aten_decompositions` 或 Inductor 默认表；同时评估分解后的数值/梯度/性能。
- **Saving tensor / 梯度不对 / joint 图异常**：看 AOTAutograd（`graph_capture.py`、`graph_compile.py`、`partitioners.py`），检查 `traced_tangents`、ViewAndMutationMeta、输入 mutation 与 backward 输出；不要从 Inductor kernel 反推梯度语义。
- **AOT 图正确但生成代码慢/错**：进入 Inductor 内部（GraphLowering/Scheduler/codegen），这属于 `compilers/inductor_deep_dive` 的六段范围；用 `output_code` 与 `ir_pre_fusion`/`ir_post_fusion` 对比。
- **配置/开关组合失败**：看 `compile_fx` 的 `config_patches`、`select_decomp_table` 与 `AOTConfig`；测试要覆盖默认 config、显式 decomposition、fallback 开关与 `torch.compile`/`torch.export` 两条入口。

### 17.6.2 Decomposition 与 Functionalization 的 review 清单

- **数学等价**：分解前后的数值（含 dtype、广播、空张量、NaN/Inf、稀疏/量化如有）与梯度是否等价；是否需要 reference 实现与 OpInfo 测试。
- **形状与符号**：动态 shape、0 维、0 长度、非连续 stride、符号维度约束是否正确；是否引入新的 unbacked symint 或 guard。
- **别名与 mutation**：分解是否保持 view/alias 关系；是否需要返回更新后的输入或调用 `return_and_correct_aliasing`；是否残留 mutating op。
- **后端支持**：分解后的算子是否被目标后端支持；是否会导致更多 fusion 机会或更差性能；CPU/CUDA/ROCm/MPS 是否需要不同分解。
- **Export 与序列化**：`torch.export` 图、`run_decompositions()` 结果、`range_constraints` 是否稳定；改动算子名或签名会破坏下游，需要 BC 评估。
- **测试矩阵**：eager reference、`torch.compile(backend="eager")`、`torch.compile(backend="inductor")`（本机 CPU 可测）、`torch.export`、负例（旧代码失败/缺少实现时报错清晰）。GPU/Triton 用 `guided` 明确标注。

### 17.6.3 AOTAutograd / `compile_fx` 接口变更

- `aot_function`/`aot_module_simplified`/`AOTConfig` 是实验性 API，但已被大量内部路径与第三方后端使用；改签名、默认值或返回值要评估兼容性。
- `compile_fx` 会接管 `model_` 并可能修改它；新增参数、config patch 作用域与递归调用行为要保证 backward 编译同样生效。
- Boxed calling convention 是 AOTAutograd 与后端 compiler 的契约；`make_boxed_func` 的使用、参数顺序（params/buffers/user inputs）与返回 tuple 结构不能随意变化。
- Debug 产物是维护者排障入口；修改 artifact 文件名/目录结构会影响工具与测试，至少保持旧字段可读或在文档中更新。

## 17.7 踩雷集锦

- **错误直觉**：`torch.compile` 的 Inductor 后端直接接收 Dynamo 的 FX 图并 lower。  
  **正确认识**：`compile_fx` 会先调 AOTAutograd，生成/功能区化/分解/分区 fw/bw 图，再交给 Inductor 内部 `compile_fx_inner`；多数算子问题要在 AOT 图里先看。

- **错误直觉**：Functionalization 只是把 `foo_` 改成 `foo`。  
  **正确认识**：它还要跟踪更新表、处理 view/alias、修复输入 mutation、维护 effect token，并在 AOTAutograd 中运行两次（metadata 收集 + `make_fx` 追踪，`torch/_subclasses/functional_tensor.py:452`）。

- **错误直觉**：`decompositions` 只是性能优化，不影响正确性。  
  **正确认识**：它改变后端看到的算子集与保存张量，可能影响数值、梯度、dtype/广播、alias 与图 BC；错误分解会让 `torch.export` 或 AOTAutograd 产出语义不一致的图。

- **错误直觉**：给 `fw_compiler` 返回 `gm.forward` 就够了。  
  **正确认识**：AOTAutograd 编译器约定是 boxed callable；`make_boxed_func` 保证参数列表约定，直接返回 `gm.forward` 可能产生 warning 或与后端插件不兼容。

- **错误直觉**：`TORCH_COMPILE_DEBUG=1` 一定会生成全部 artifact。  
  **正确认识**：Inductor cache 命中时可能只写日志或复用旧工件；应设置新的 `TORCHINDUCTOR_CACHE_DIR`/`debug_dir_root`，并确认 `config.trace.*` 开关确实开启。

- **错误直觉**：`TORCH_LOGS="output_code"` 的代码就是最终可移植的模型。  
  **正确认识**：`output_code` 是 Inductor 为目标设备/缓存生成的 wrapper 与 kernel 源码，含运行时假设（stride、dtype、设备、AOT ID）；它不是跨平台/跨版本的导出格式。可移植导出应看 `torch.export` 或 AOTInductor 的产物契约。

- **错误直觉**：`aot_export_module` 与 `torch.export.export` 是同一层 API。  
  **正确认识**：`aot_export_module` 位于 AOTAutograd，返回 FX 图与 `GraphSignature`，偏内部导出契约；`torch.export.export` 是面向用户的 `ExportedProgram` 入口，包含前端抓图、规范化与约束验证。二者可互相配合，但职责不同。

- **错误直觉**：CPU 上生成 C++ kernel 失败，说明 CUDA/Triton 也一样。  
  **正确认识**：后端能力、scheduler、codegen、decomposition 选择与设备特性相关；GPU/Triton/AOTInductor 必须分别验证，未实测要标 `guided`。

## 17.8 进阶层：分区、重计算与 Inductor 六段导航

1. **Partitioner 与重计算**：`default_partition` 只是默认策略，`aot_function` 接受自定义 `partition_fn`。上游优化可以在 joint 图中选择“重新计算”而非“保存”某些前向激活，以空间换时间；这会改变 backward 图的输入与算子，必须严格验证数值与内存收益。理解 partitioner 是读 AOTAutograd 高级优化的入口。

2. **Pre-dispatch 与训练 IR**：`AOTConfig.pre_dispatch` 在 `torch/_functorch/_aot_autograd/schemas.py:1256` 的注释写明“export 之外总是 false”；启用时 functionalization 走 `DispatchKey.PreDispatch`（`torch/_subclasses/functional_tensor.py:444`），并在 graph capture 中用 `make_fx(..., pre_dispatch=True)`。这条路径与 `torch.export` 的 training IR 相关，修改时要同时看导出契约，不能只按推理图验证。

3. **Inductor 六段不要在本章重复**：本章的 `compile_fx` 是“入口与接线”，真正决定性能/正确性的六段在 [`compilers/inductor_deep_dive`](../../compilers/inductor_deep_dive/README.md)：
   - [架构地图](../../compilers/inductor_deep_dive/01-inductor-architecture-map.md)：目录与流水线总览；
   - [三张图与边界](../../compilers/inductor_deep_dive/02-three-graphs-and-boundaries.md)：FX、IR、Scheduler 的边界；
   - [post-grad pass pipeline](../../compilers/inductor_deep_dive/06-post-grad-pass-pipeline.md)：AOT 后到 Inductor 前的 pass；
   - [动态 shape 与 guards](../../compilers/inductor_deep_dive/20-dynamic-shapes-and-guards.md)：符号化与 guard。
   把本章当作“进入 Inductor 前一公里”的导航图即可。

4. **AOTInductor 与打包（guided）**：AOTInductor 会把编译产物打包成可部署的 `.so`/包，涉及目标架构、CUDA 运行时、编译器工具链与 ABI；CPU 上无法验证 CUDA/Triton 打包产物。维护者 review 这类 PR 时，要特别关注跨平台构建、版本探测、错误信息与 CI 覆盖；标 `guided` 的验证计划要具体到环境，而不是只写“CI 通过”。

5. **Debug 工件的最小流程**：先 `TORCH_LOGS="aot_graphs,output_code"` 看图和代码，再 `TORCH_COMPILE_DEBUG=1` + 新 cache 目录落盘；如果还需要看 Dynamo 的 guard/graph break，回 Ch 16 的 `explain`。三层证据不要混在一起读：Dynamo 图、AOT 图、Inductor IR/code 各有自己的 IR 与版本假设。

## 动手练习

1. **复现 `functionalize` 的输入 fix-up**：把 `input_mut` 改成“对输入 `add_` 两次并返回 view”，确认最终输入值与输出、以及 functionalize 是否保留 alias；再尝试 `remove="mutations_and_views"`，比较行为。
2. **捕获 joint graph**：在 17.5.2 的 `aot_function` 中设置 `torch._functorch.config.debug_partitioner = True` 或使用 `TORCH_LOGS="aot_graphs"`，打印 forward/backward 图节点；标出哪些节点是保存张量、哪些是梯度计算。
3. **分解表实验**：对 `torch.nn.functional.silu`、`gelu`、`layer_norm` 分别用空 decomposition、`get_decompositions` 与 `core_aten_decompositions()` 抓 AOT forward 图，记录算子集合与形状；检查是否有后端不支持的算子。
4. **Inductor debug 工件**：在 `/tmp` 下用不同 `debug_dir_root` 运行 17.5.4 两次，一次新 cache、一次复用 cache，比较生成的 artifact；解释为什么第二次可能少了 `fx_graph_*`。
5. **review 模拟**：假设有人给 Inductor 新增一个 decomposition，把 `foo` 展开成三个低精度算子。按 17.6.2 的清单写出至少 5 条 review 问题，覆盖数值、dtype、动态 shape、alias、export BC 与测试矩阵。

## 本章重点整理

- `aot_function`（`torch/_functorch/aot_autograd.py:739`）是函数式入口：`AOTConfig` → flatten → `create_aot_state` → stage1 抓 joint → partition → stage2 调 fw/bw/inference compiler；`aot_module_simplified`（`:1169`）为 Dynamo 提供低开销模块路径；`aot_export_module`（`:1599`）提供导出图与 `GraphSignature`。
- `AOTConfig` 的 `decompositions`、`pre_dispatch`、`disable_functionalization`（`torch/_functorch/_aot_autograd/schemas.py:1244`、`:1256`、`:1269`）决定变换路径，调试时先确认这三个开关。
- Stage1 通过 `FunctionalTensorMode` + `make_fx` 构造函数式 joint 图（`torch/_functorch/_aot_autograd/graph_capture.py:95`、`:485`），`default_partition`（`torch/_functorch/partitioners.py:1630`）把它拆成 forward/backward；stage2 根据 `needs_autograd` 与 `pre_dispatch` 选择 autograd/inference 分支。
- Functionalization 移除中间 mutation/alias 并修复输入 mutation，在 AOTAutograd 中运行两次（metadata 收集 + `make_fx`，`torch/_subclasses/functional_tensor.py:452`）；不能把它简化成“把 `_` 去掉”。
- Decomposition 分 `post_autograd`/`pre_autograd`/`meta` 三张全局表（`torch/_decomp/__init__.py:38-44`），Inductor 的 `select_decomp_table`（`torch/_inductor/decomposition.py:1330`）再按配置选择；分解直接影响后端算子集与语义。
- `compile_fx`（`torch/_inductor/compile_fx.py:3292`）是 Inductor 入口：选 decomposition、patch config、创建 compiler、调用 `aot_autograd`，最终才进入 Inductor 内部；六段流水线细节见 `compilers/inductor_deep_dive`。
- Debug 入口：`TORCH_LOGS="aot_graphs,output_code"` 看结构化日志，`TORCH_COMPILE_DEBUG=1` + `debug_dir_root`/新 `TORCHINDUCTOR_CACHE_DIR` 落盘 `fx_graph_*`、`ir_*`、`output_code.py`；`output_code` 是本机生成物，不是可移植导出格式。
- 本机仅实测 CPU wheel 2.16 的 functionalize/AOT/decomposition/Inductor C++ 输出；CUDA/Triton/AOTInductor 与 GPU 性能标 `guided`。

## 自我检核

- [ ] 能画出 `compile_fx → aot_module_simplified → stage1 → partition → stage2 → compile_fx_inner` 的接线，并指出 AOTAutograd 在 Inductor 之外还是之内。
- [ ] 能解释 `aot_function`、`aot_module_simplified`、`aot_export_module` 各自面向的场景与调用约定，知道 boxed callable 为什么重要。
- [ ] 能说出 Functionalization 解决的 mutation/alias 问题、输入 mutation 的 fix-up，以及它在 AOTAutograd 中为什么运行两次。
- [ ] 能说明 `decomposition_table`、`pre_autograd_decomposition_table`、`meta_table` 的区别，以及 Inductor 的 `select_decomp_table` 如何选表。
- [ ] 能定位一次分解错误、一次 functionalization 错误与一次 Inductor codegen 错误分别该看哪层源码，不把三者混为一谈。
- [ ] 能独立跑出 `output_code` 与 `TORCH_COMPILE_DEBUG=1` 工件，解释 `fx_graph_*`/`ir_*`/`output_code.py` 各自来自哪一层。
- [ ] 能明确区分本章 CPU 实测与 `guided` 的 CUDA/Triton/AOTInductor 结论，并知道六段细节去 `compilers/inductor_deep_dive` 学习。

## 延伸阅读

- **本地 `torch/_functorch/aot_autograd.py:739-870`、`:1169-1320`、`:1599-1635`**：三个入口的签名、docstring 与 stage1/stage2 调用；重点看 `aot_module_simplified` 为什么移除 pytree/cache 开销，以及 `aot_export_module` 的图输入输出契约。
- **本地 `torch/_functorch/_aot_autograd/graph_capture.py:95-150`、`:485-590`**：FunctionalTensorMode + `make_fx` 抓图与 joint graph 构造；配合 `torch/_functorch/_aot_autograd/graph_compile.py:270-590` 看两阶段边界与 functional 断言。
- **本地 `torch/_functorch/eager_transforms.py:1604-1643` 与 `torch/_subclasses/functional_tensor.py:119-150`、`:427-468`**：Functionalization 的公开语义与内部 mode；重点读“两次运行”的注释与 token 发现。
- **本地 `torch/_decomp/__init__.py:38-44`、`:235-330` 与 `torch/_inductor/decomposition.py:1330-1340`**：三张 decomposition 表、注册/查询 API 与 Inductor 表选择；新增分解前先读这里的类型限制与 core 集合。
- **本地 `torch/_inductor/compile_fx.py:3292-3346`、`:3505-3720` 与 `torch/_inductor/debug.py:312-760`**：`compile_fx` 的入口文档、AOT 接线与 debug artifact；配合 `torch/_logging/_internal.py:50`、`:226`、`:227`、`:241` 理解日志 tag。
- **`compilers/inductor_deep_dive`（本地课程）**：先读 [README](../../compilers/inductor_deep_dive/README.md) 与 [01 架构地图](../../compilers/inductor_deep_dive/01-inductor-architecture-map.md)，再按需进入 [02 三张图](../../compilers/inductor_deep_dive/02-three-graphs-and-boundaries.md)、[06 post-grad pass](../../compilers/inductor_deep_dive/06-post-grad-pass-pipeline.md)、[20 动态 shape](../../compilers/inductor_deep_dive/20-dynamic-shapes-and-guards.md)。本章负责“进入 Inductor 前”的接口，那里负责六段内部细节。

→ 下一章：[Ch 18 — 分布式源码：c10d、DDP、FSDP2 与 DTensor](./18-distributed-c10d-ddp-fsdp-dtensor.md)
