# Ch 04 — native_functions.yaml 与 torchgen 流水线

> **目标**：把 `aten/src/ATen/native/native_functions.yaml` 当成 ATen 的算子契约来读：理解一条声明如何变成 `NativeFunction`、`BackendIndex`、函数/方法变体和 dispatch 条目，再被 `torchgen` 生成到 C++ 头文件、注册表与实现模板中；能分清哪些文件手改、哪些文件由生成器产出。
> **环境/基线**：源码树 `/data/pytorch` 为 `2.17.0a0`，HEAD `fd9446a5b80c`；解析 YAML 用 `PYTHONPATH=/data/pytorch /usr/bin/python3`，运行验证用 `.scratch/pytorch-env` 的 `torch 2.16.0+cpu`（wheel `git_version 3136e671b665`）。两者不是同一快照，所有 `file:line` 以 `/data/pytorch` 为准。
> **前置**：[Ch 03 构建、代码生成与测试入口](./03-build-codegen-and-test-entrypoints.md)。

## 4.1 为什么维护者关心

维护者接到的任务经常只是“给 `add` 加一个后端”或“让一个新算子出现在 `torch.ops.aten` 里”，但真正要改的往往不是 C++ 实现本身，而是声明层：

- 改 `func:` 的签名会改变 C++ 函数签名、Python 绑定、JIT schema、别名分析与 autograd 生成逻辑。
- 改 `variants:` 会改变是否生成 `at::foo()` 函数、`Tensor::foo()` 方法，还是两者都有。
- 改 `dispatch:` 会改变后端分派、Composite 语义与 fallback 选择。
- 加 `structured:` 或 `structured_delegate:` 会触发整套 structured kernel 代码生成，而不是给一个已有 kernel 打标签。
- 改 `tags:` 会影响 `core`/`pointwise` 集合、`torch.compile`/export 的算子分类，以及是否被当成 `out`/`inplace` 变体。

因此，PR 里出现 `native_functions.yaml` 时，reviewer 的第一反应不是“这行 YAML 看起来对不对”，而是问：这条声明会让 `torchgen` 生成什么？影响哪些 C++ API、Python API 和后端？有没有解析期断言被绕过？只看生成的 `RegisterCPU_*.cpp` 或 `ATen/ops/add.h`，无法回答这些问题。

本课程用真实统计建立尺度。`PYTHONPATH=/data/pytorch /usr/bin/python3` 解析源码树 YAML，得到：

```text
native_functions: 3129
backend_indices: 30
structured: 280 with_delegate: 391 manual_kernel_registration: 0
variants: {'function': 2892, 'method': 728}
```

这组数字说明三件事：

1. `native_functions.yaml` 有 3,129 条 `NativeFunction`，不是 3,129 个手写 CPU kernel；大量条目通过 Composite、structured delegate、自动生成或后端索引共享实现。
2. 解析器为 30 个 backend/dispatch key 建立了 `BackendIndex`。`DispatchKey` 枚举里的功能键、别名键、autograd 派生键远多于 30；YAML 的 `dispatch:` 只能使用受支持的那部分 key。
3. `structured: 280` 与 `with_delegate: 391` 说明 structured kernel 是一组多入口算子：一个结构化 `out` 实现会被 functional、inplace、Meta、Composite 等多个入口复用。

## 4.2 先建立直觉

先把“声明、解析、生成、构建、运行”五件事放在一张图里：

```text
源文件（提交进 git）                        生成阶段（build 时）                     生成物（通常不提交）
+--------------------------------+        +-------------------------------+       +---------------------------+
| native_functions.yaml          |        | torchgen/gen.py               |       | RegisterCPU_*.cpp         |
| tags.yaml                      | -----> | parse_native_yaml()           | ----> | RegisterMeta_*.cpp        |
| aten/src/ATen/native/*.cpp     |        |  - NativeFunction.from_yaml   |       | UfuncCPU_add.cpp          |
| aten/src/ATen/native/*.h       |        |  - BackendIndex.grow_index    |       | UfuncCPUKernel_add.cpp    |
+--------------------------------+        |  - error_check_native_functions|      | ops/add.h, ops/add_meta.h |
                                          +-------------------------------+       +---------------------------+
                                                      |                                      |
                                                      | 生成头文件/注册/声明                  | 编译进 libtorch
                                                      v                                      v
                                          +-----------------------------------------------+--------+
                                          | Dispatcher 注册表 + ATen C++ API + Python 绑定         |
                                          +--------------------------------------------------------+
```

维护者要始终区分两类文件：

- **声明源**：`native_functions.yaml`、`tags.yaml`、`torchgen/*.py`、`torchgen` 模板、`aten/src/ATen/native/` 下手写实现、`torch/csrc/` 下手写绑定。
- **生成物**：`RegisterCPU_*.cpp`、`UfuncCPU_*.cpp`、`UfuncCPUKernel_*.cpp`、`ops/*.h`、`TensorMethods.cpp`、`Functions.cpp` 等。它们通常在 `build/` 下生成，不在源码树中手改。

判断一份代码能不能改，先看它是否有生成路径。`torchgen/gen.py:2177` 的 `gen_headers` 和 `torchgen/gen.py:2347` 的 `gen_source_files` 是两条主入口：前者产出接口头文件和 per-operator 头文件，后者产出注册、wrapper 与聚合实现。`torchgen/gen.py:3188` 和 `:3214` 分别根据 `options.generate` 调度 sources 与 headers。

## 4.3 主线：从一条 YAML 到多套 C++ 接口

### 4.3.1 先读一条真实声明：`add.Tensor`

`aten/src/ATen/native/native_functions.yaml:540-551` 是 `add.Tensor`：

```yaml
- func: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  device_check: NoCheck   # TensorIterator
  structured_delegate: add.out
  variants: function, method
  dispatch:
    SparseCPU, SparseCUDA, SparseMPS, SparseMeta, SparseXPU: add_sparse
    SparseCsrCPU, SparseCsrCUDA, SparseCsrMeta, SparseCsrXPU: add_sparse_csr
    MkldnnCPU: mkldnn_add
    ZeroTensor: add_zerotensor
    Meta: add_Tensor_meta
    NestedTensorCPU, NestedTensorHPU, NestedTensorCUDA, NestedTensorXPU: NestedTensor_add_Tensor
  tags: [core, pointwise]
```

这一条声明同时表达了四层信息：

- **schema**：`add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor`。`*` 表示后面的参数只能按关键字传入；`alpha=1` 是默认值。
- **结构化关系**：`add.Tensor` 自己不是 `structured: True`，它通过 `structured_delegate: add.out` 委托给 `add.out`。它的实际 CPU/CUDA wrapper 会在生成期从 `add.out` 的 structured meta/impl 构造，而不是在运行时再走一次 disaptcher。
- **后端特化**：`Meta`、Sparse、Mkldnn、NestedTensor、ZeroTensor 有显式 kernel 名；CPU/CUDA 等 structured 入口没有写在 `add.Tensor` 的 `dispatch:` 里，因为它们在 structured group 中由 `add.out` 提供。
- **外部元数据**：`device_check: NoCheck` 告诉生成的 device check 逻辑放宽检查（由 `TensorIterator` 负责），`tags` 把算子标记为 `core`、`pointwise`，生成器还会自动补 `pt2_compliant_tag`。

这里最容易误读的是 `structured_delegate`。它不是运行时的一个字段，不会出现在 `aten::add.Tensor` 的 dispatch table 里；它是 `torchgen` 解析时的指令。`torchgen/model.py:1282-1291` 会检查组内 delegate 必须指向实际的 `out` 变体，`:1055-1101` 还检查 unstructured/delegate 组合，并禁止在 `structured_delegate` 上同时写 `structured: True`。`torchgen/model.py:1009-1015` 还禁止在 delegate 的 `dispatch:` 中显式写 `STRUCTURED_DISPATCH_KEYS`（如 CPU/CUDA/MPS/XPU/MTIA），因为那些入口是委托生成的。

### 4.3.2 structured 的“主入口”是 `add.out`

`aten/src/ATen/native/native_functions.yaml:565-584` 是 `add.out`：

```yaml
- func: add.out(Tensor self, Tensor other, *, Scalar alpha=1, Tensor(a!) out) -> Tensor(a!)
  device_check: NoCheck   # TensorIterator
  structured: True
  structured_inherits: TensorIteratorBase
  ufunc_inner_loop:
    Generic: add (AllAndComplex, BFloat16, Half, ComplexHalf)
    ScalarOnly: add (Bool)
  dispatch:
    SparseCPU, SparseMeta: add_out_sparse_cpu
    SparseCUDA: add_out_sparse_cuda
    SparseMPS: add_out_sparse_mps
    SparseXPU: add_out_sparse_xpu
    SparseCsrCPU, SparseCsrMeta: add_out_sparse_compressed_cpu
    SparseCsrCUDA: add_out_sparse_compressed_cuda
    SparseCsrXPU: add_out_sparse_compressed_xpu
    MkldnnCPU: mkldnn_add_out
    MPS: add_out_mps
    MTIA: add_out_mtia
    XPU: add_out_xpu
  tags: pointwise
```

`add.out` 有三个关键字段：

- `structured: True`：这个算子使用 structured kernel。`torchgen` 会生成一个 `structured_add_Tensor` 类，继承 `TensorIteratorBase`，把“输出如何创建/调整大小”与“真正计算”拆开。
- `structured_inherits: TensorIteratorBase`：生成的 meta 类直接继承 `TensorIteratorBase`，从而获得 `build_borrowing_binary_op`、`compute_types`、`allocate_or_resize_outputs` 等能力。
- `ufunc_inner_loop:`：告诉 `torchgen` 为指定 dtype 生成统一的一元/二元循环代码。这里的 `Generic` 行对应 `ufunc::add` 的标量/向量实现，`ScalarOnly` 对应 Bool 的标量路径。

给它做一次真实解析，可直接看到隐式生成的 CPU/CUDA 条目：

```text
== add.out ==
structured= True delegate= None inherits= TensorIteratorBase ufunc= True variants= ['function'] tags= ['out', 'pointwise', 'pt2_compliant_tag']
  CPU: kernel=ufunc_add_CPU structured=True ns=at::native
  CUDA: kernel=ufunc_add_CUDA structured=True ns=at::native
  MPS: kernel=add_out_mps structured=True ns=at::native
  MTIA: kernel=add_out_mtia structured=True ns=at::native
  MkldnnCPU: kernel=mkldnn_add_out structured=False ns=at::native
  SparseCPU: kernel=add_out_sparse_cpu structured=False ns=at::native
  SparseCUDA: kernel=add_out_sparse_cuda structured=False ns=at::native
  SparseCsrCPU: kernel=add_out_sparse_compressed_cpu structured=False ns=at::native
  SparseCsrCUDA: kernel=add_out_sparse_compressed_cuda structured=False ns=at::native
  SparseCsrMeta: kernel=add_out_sparse_compressed_cpu structured=False ns=at::native
  SparseCsrXPU: kernel=add_out_sparse_compressed_xpu structured=False ns=at::native
  SparseMPS: kernel=add_out_sparse_mps structured=False ns=at::native
  SparseMeta: kernel=add_out_sparse_cpu structured=False ns=at::native
  SparseXPU: kernel=add_out_sparse_xpu structured=False ns=at::native
  XPU: kernel=add_out_xpu structured=True ns=at::native
```

注意 YAML 的 `dispatch:` 里没有写 CPU 和 CUDA，但解析结果有 `ufunc_add_CPU` 与 `ufunc_add_CUDA`。原因在 `torchgen/model.py:948-966`：当存在 `ufunc_inner_loop` 时，解析器会把 `UFUNC_DISPATCH_KEYS`（`CPU`、`CUDA`，定义在 `torchgen/model.py:294`）自动写入 `dispatch`，并断言用户不能显式再写这两个 key。这不是手写注册，也不是“忘了写 CPU 所以没有 CPU kernel”；它是一条自动代码生成路径。

### 4.3.3 `sub` 提供了另一条可对照路径

`aten/src/ATen/native/native_functions.yaml:6961-6988` 的 `sub.out`、`sub.Tensor`、`sub_.Tensor` 展示了“没有 ufunc 自动生成”的 structured 写法：

```yaml
- func: sub.out(Tensor self, Tensor other, *, Scalar alpha=1, Tensor(a!) out) -> Tensor(a!)
  structured: True
  structured_inherits: TensorIteratorBase
  dispatch:
    CPU, CUDA, MPS, XPU: sub_out
    MTIA: sub_out_mtia
    SparseCPU, SparseCUDA, SparseMPS, SparseXPU: sub_out_sparse
  tags: pointwise
```

`sub.out` 把 CPU/CUDA/MPS/XPU 显式指向 `sub_out`，`sub.Tensor` 和 `sub_.Tensor` 则通过 `structured_delegate: sub.out` 复用这个结构化主入口。对比 `add.out` 与 `sub.out` 可以得出一个重要维护判断：

- `add.out` 的 CPU 实现来自 `ufunc_inner_loop` 的自动生成，所以源码里不需要写 `TORCH_IMPL_FUNC(add_out)`；
- `sub.out` 的 CPU 实现来自手写 `TORCH_IMPL_FUNC(sub_out)`（见 Ch 05 的 `aten/src/ATen/native/BinaryOps.cpp:435`），因此需要把 CPU 等后端显式列出来。

同一套 structured 语法，可以由两种不同的实现来源驱动。这是 YAML 阅读时最值得先确认的分叉点。

### 4.3.4 variants、dispatch、tags 各管什么

**variants**：`torchgen/model.py:681-691` 解析 `variants`，只接受 `function` 与 `method`；默认值是 `function`（`torchgen/model.py:550-552` 的注释与 `:681` 的 `e.pop("variants", "function")` 都能证明）。`function` 生成类似 `at::add(...)` 的命名空间函数；`method` 生成 `Tensor::add(...)` 方法。`aten/src/ATen/native/README.md:207-228` 明确说明：默认只生成 function；核心张量操作（如 `add`、`sub`）通常同时生成 method；复杂层如 `conv2d`、内部绑定函数通常只要 function。

真实统计里 `variants: {'function': 2892, 'method': 728}` 说明 method 是显式选择，不是自动给每条声明都加。`add.Tensor` 同时有 `function, method`；`add.out` 没有写 `variants:`，所以只有 `function`，默认值生效后解析结果就是 `['function']`。`sub_.Tensor` 是 inplace 变体，只写 `variants: method`。

**dispatch**：`torchgen/model.py:792-917` 解析 `dispatch:`。没有 `dispatch:` 且不是 structured/delegate 时，`torchgen/model.py:868-887` 会自动补 `CompositeImplicitAutograd`（工厂类函数例外，见 `:870-880` 的断言）；显式写 `CompositeImplicitAutograd`、`CompositeExplicitAutograd`、`CompositeExplicitAutogradNonFunctional` 时，`torchgen/model.py:889-917` 会检查不能同时声明多个互相覆盖的 composite key。`aten/src/ATen/native/README.md:279-356` 对三种 composite key 的语义有完整解释：

- `CompositeExplicitAutograd`：所有后端通用的实现，但 autograd 必须通过 `derivatives.yaml` 显式定义；
- `CompositeExplicitAutogradNonFunctional`：适合不产生 alias 的算子，但内部会调用 aliasing 算子的情况，供不希望引入 alias 的后端（如 Lazy/XLA）覆盖；
- `CompositeImplicitAutograd`：实现调用本身支持 autograd 的算子，从而隐式获得 autograd；无 `dispatch:` 时默认落到这里。

**tags**：`tags.yaml` 是标签的单一登记表（`aten/src/ATen/native/tags.yaml:3` 的 `inplace_view`、`:70` 的 `core`、`:80` 的 `pointwise`、`:100` 的 `inplace`、`:106` 的 `out`）。`torchgen/model.py:762-778` 会做三件事：

1. 把所有 `aten` 命名空间的算子自动加上 `pt2_compliant_tag`（若 `tags.yaml` 中登记了它）；
2. 对 `out` 函数自动加 `out` 标签；
3. 对 inplace 函数自动加 `inplace` 标签。

所以 `add.Tensor` 的 YAML 只写 `[core, pointwise]`，解析后变成 `['core', 'pointwise', 'pt2_compliant_tag']`；`add.out` 只写 `pointwise`，解析后变成 `['out', 'pointwise', 'pt2_compliant_tag']`。`core` 的语义见 `aten/src/ATen/native/tags.yaml:70-78`：它是 aten-to-aten decomposition 和 functionalization 后保留的 SSA 子集；`pointwise` 的语义见 `:80-84`：每个输出元素只依赖对应位置（广播后）的输入元素。这不是文档注释，而是 `torch.compile`/export/Inductor 会消费的机器可读元数据。

### 4.3.5 解析流水线：`parse_native_yaml_struct` 与 `parse_native_yaml`

解析入口在 `torchgen/gen.py:262` 的 `parse_native_yaml`。它读取 `valid_tags`（来自 `tags.yaml`），用 `LineLoader` 加载 YAML，然后调用 `parse_native_yaml_struct`（`torchgen/gen.py:177`）。`LineLoader` 把每条 YAML 记录的起始行写进 `__line__`，这样解析错误能指回 `aten/src/ATen/native/native_functions.yaml:540` 这类位置，而不是只有一个模糊的 schema 名。

`parse_native_yaml_struct` 的主流程（`torchgen/gen.py:177-228`）：

```text
for e in es:
    func, m = NativeFunction.from_yaml(e, loc, valid_tags, ignore_keys)   # gen.py:198
    rs.append(func)
    BackendIndex.grow_index(bs, m)                                        # gen.py:200
error_check_native_functions(rs)                                          # gen.py:201
add_generated_native_functions(rs, bs)                                    # gen.py:215
for k, v in bs.items():
    indices[k] = BackendIndex(..., use_out_as_primary=True, index=v)      # gen.py:218-227
return ParsedYaml(rs, indices)
```

几个控制流细节值得记住：

- `NativeFunction.from_yaml` 的返回值是 `(NativeFunction, dict[DispatchKey, dict[OperatorName, BackendMetadata]])`（`torchgen/model.py:1017-1030` 附近）。也就是说，解析一条 YAML 同时产出“算子本体”和“每个 dispatch key 的 backend 索引片段”。
- `BackendIndex.grow_index`（`torchgen/model.py:1432-1443`）负责把索引片段合并进全局 `bs`，并检测重复的 `(dispatch_key, op_name)`。
- `error_check_native_functions`（`torchgen/gen.py:294`）检查跨函数关系，例如 `structured_delegate` 指向的算子是否存在、是否也是 structured、function/inplace 是否与 out 同组（`torchgen/gen.py:301-315` 附近）。
- `add_generated_native_functions`（`torchgen/gen.py:215`）是在所有用户声明解析完后追加自动生成算子（例如批量生成的 view/复合算子）的钩子。
- `use_out_as_primary=True`（`torchgen/gen.py:217-228`）对**树内**后端固定为 true：structured group 的主实现是 `out`。这也解释了 `BackendIndex.primary`（`torchgen/model.py:1445-1449`）为什么总是返回 `g.out` 而不是 functional。注释里也保留了外部后端可能使用 functional 作为 primary 的历史背景（`torchgen/model.py:1420-1426`）。

`BackendIndex` 本身定义在 `torchgen/model.py:1418`，包含 `dispatch_key`、`use_out_as_primary`、`device_guard`、`external` 与 `index`。在 `parse_native_yaml_struct` 构造它时，只有 CUDA 类、XPU 类、MPS 类后端启用 `device_guard`（`torchgen/gen.py:222-225`），CPU 不需要生成统一的 device guard。

### 4.3.6 从解析结果到生成文件

`torchgen/gen.py:3100` 取到 `parsed_yaml` 后：

- `native_functions` 与 `backend_indices` 被拆开（`torchgen/gen.py:3101-3105` 附近）；
- `get_grouped_native_functions`（`torchgen/gen.py:3108`，定义在 `:1476`）把同名的 functional/out/inplace 变体组织成 `NativeFunctionsGroup`，供 structured 生成使用；
- `structured_native_functions` 只保留有 structured group 的项（`torchgen/gen.py:3110-3113` 附近）；
- 如果命令行包含 `sources`，调用 `gen_source_files`（`torchgen/gen.py:3188`）；包含 `headers`，调用 `gen_headers`（`torchgen/gen.py:3214`）；包含 `declarations_yaml`，调用 `gen_declarations_yaml`（`torchgen/gen.py:3235`）。

生成文件不是一套，而是多套接口，各自对应不同消费者：

| 生成物 | 生成入口 | 消费者/用途 |
|---|---|---|
| `Functions.h`、`Functions.cpp` | `gen_headers`、`gen_source_files` 中的 `Functions.cpp`（`torchgen/gen.py:2658`） | `at::` 命名空间函数 API |
| `TensorMethods.cpp` | `torchgen/gen.py:2660` | `Tensor` 方法 API（对应 `variants: method`） |
| `Operators.cpp`、`Operators_*.cpp` | `torchgen/gen.py:2632-2655` | `torch.ops.aten.*`/operator 对象与元信息 |
| `RegisterCPU_*.cpp`、`RegisterMeta_*.cpp` 等 | `torchgen/gen.py:2502-2511`，CPU 分 4 shard（`:2508`） | 真正调用 `m.impl(...)` 的运行时注册 |
| `UfuncCPU_*.cpp`、`UfuncCPUKernel_*.cpp` | `torchgen/gen.py:2513-2542` | `ufunc_inner_loop` 的 structured wrapper 与 CPU kernel |
| `ops/add.h`、`ops/add_meta.h`、`ops/add_native.h` | per-operator headers，`torchgen/gen.py:2010-2047` | C++ 调用方/实现方按 root name 取声明 |
| `RegisterFunctionalization.cpp` | `torchgen/gen.py:2748` | functionalization/alias 规则注册 |
| `CompositeViewCopyKernels.cpp` | `torchgen/gen.py:2818` | view_copy 的 Composite 实现 |
| `Declarations.yaml` | `torchgen/gen.py:2872` | 下游工具/文档/元数据消费 |

`RegisterCPU_*.cpp` 的来源是 `torchgen/gen.py:2502` 的 `write_sharded_with_template`，模板是 `RegisterDispatchKey.cpp`；CPU 分 4 片以降低单文件编译成本。`UfuncCPU_add.cpp` 的来源是 `torchgen/gen.py:2513-2528`，模板是 `UfuncCPU.cpp`；`UfuncCPUKernel_add.cpp` 对应 `:2529-2537`，模板是 `UfuncCPUKernel.cpp`。这些模板和 `torchgen/dest/ufunc.py`（CPU wrapper 在 `:388`，CPU kernel 在 `:502`）才是真正需要阅读的“源”。

## 4.4 源码落点

下面这张表把本章的控制流固定到源码树中的真实位置。引用格式均为 `file:line`，全部在 `/data/pytorch` 下核对过：

| 主题 | 源码位置 | 读什么 |
|---|---|---|
| 解析结构化入口 | `torchgen/gen.py:177` | `parse_native_yaml_struct` 如何逐条调用 `NativeFunction.from_yaml`、合并 `BackendIndex` |
| 解析总入口与缓存 | `torchgen/gen.py:262`、`torchgen/gen.py:281` | 读 `tags.yaml`、`LineLoader`、`_GLOBAL_PARSE_NATIVE_YAML_CACHE` |
| 跨函数检查 | `torchgen/gen.py:294` | `structured_delegate` 与同名组的一致性检查 |
| backend index 构造 | `torchgen/gen.py:203-227` | `use_out_as_primary=True` 与 device guard 的选择 |
| 主流程 | `torchgen/gen.py:3100`、`:3108`、`:3188`、`:3214`、`:3235` | 解析、分组、生成 sources/headers/declarations |
| CPU/Meta 注册生成 | `torchgen/gen.py:2502`、`:2508` | `write_sharded_with_template` 与 CPU 4 shards |
| ufunc 生成 | `torchgen/gen.py:2513-2542` | 何时写出 `UfuncCPU_*.cpp`/`UfuncCPUKernel_*.cpp` |
| 聚合头/实现 | `torchgen/gen.py:2632`、`:2658`、`:2660` | `Operators.cpp`、`Functions.cpp`、`TensorMethods.cpp` |
| `DispatchKey` 枚举 | `torchgen/model.py:99` | 功能键、别名键、后端键与 autogenerated 段 |
| 支持的 dispatch key 列表 | `torchgen/model.py:297`、`:321` | 为什么解析脚本看到 30 个 backend index，以及 Meta 的“magic key”注释 |
| `Variant` 与默认内核命名空间 | `torchgen/model.py:53`、`:59` | function/method 的选择与 `at::native` 默认命名空间 |
| `NativeFunction` 字段 | `torchgen/model.py:520`、`:550`、`:557`、`:563`、`:588`、`:592`、`:598` | variants 默认值、manual registration、structured 三件套 |
| `from_yaml` 解析 | `torchgen/model.py:638`、`:658`、`:681`、`:693`、`:718`、`:762`、`:792` | schema、variants、manual 标志、structured、tags、dispatch |
| dispatch 默认值与互斥 | `torchgen/model.py:848`、`:868`、`:889` | CompositeImplicitAutograd 默认、工厂函数例外、composite 互斥 |
| ufunc 自动索引 | `torchgen/model.py:928`、`:948` | 读取 `ufunc_inner_loop` 并自动注入 CPU/CUDA backend 条目 |
| structured delegate 限制 | `torchgen/model.py:1009` | delegate 不可显式拥有 CPU/CUDA/MPS/XPU/MTIA 条目 |
| group 与 backend 索引 | `torchgen/model.py:1211`、`:1361`、`:1418`、`:1432`、`:1445`、`:1451` | `NativeFunctionsGroup`、`BackendMetadata`、`BackendIndex` 的合并/查询 |
| 真实 YAML 条目 | `aten/src/ATen/native/native_functions.yaml:540`、`:565`、`:6961`、`:6971` | `add.Tensor`、`add.out`、`sub.out`、`sub.Tensor` |
| 标签语义 | `aten/src/ATen/native/tags.yaml:70`、`:80`、`:100`、`:106` | `core`、`pointwise`、`inplace`、`out` 的机器语义 |
| 官方实现指南 | `aten/src/ATen/native/README.md:16`、`:207`、`:279` | native function、variants、dispatch 的手册说明 |

其中 `torchgen/model.py:520-638` 的 `NativeFunction` 是本章的核心数据结构。它把一条 YAML 拆成 `FunctionSchema`、`variants`、`structured`、`structured_delegate`、`structured_inherits`、`ufunc_inner_loop`、`device_check`、`device_guard`、`manual_kernel_registration`、`tags` 等字段；`torchgen/model.py:1017-1044` 返回 `(NativeFunction, backend_metadata)`，把“算子语义”和“每个后端的 kernel 名”分开存放。这样后面才能为同一算子同时生成 C++ API、Python 绑定和不同后端的注册代码，而不必把后端细节塞进 `FunctionSchema`。

## 4.5 可跑实验

### 实验 A：用 torchgen 解析源码树的真实 YAML

命令：

```bash
PYTHONPATH=/data/pytorch /usr/bin/python3 \
  ml/pytorch_maintainer/code/02_probe_native_functions.py
```

真实输出（由本机 `/data/pytorch` 解析，不是 wheel 内置的 YAML）：

```text
native_functions: 3129
backend_indices: 30
dispatch_keys: CPU, CUDA, CompositeExplicitAutograd, CompositeExplicitAutogradNonFunctional, CompositeImplicitAutograd, CompositeImplicitAutogradNestedTensor, MPS, MTIA, Meta, MkldnnCPU, NestedTensorCPU, NestedTensorCUDA, NestedTensorHPU, NestedTensorMeta, NestedTensorXPU, QuantizedCPU, QuantizedCUDA, QuantizedMeta, SparseCPU, SparseCUDA, SparseCsrCPU, SparseCsrCUDA, SparseCsrMPS, SparseCsrMeta, SparseCsrXPU, SparseMPS, SparseMeta, SparseXPU, XPU, ZeroTensor
structured: 280 with_delegate: 391 manual_kernel_registration: 0
variants: {'function': 2892, 'method': 728}

== example: add.Tensor ==
schema: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
structured: False structured_delegate: add.out
variants: ['function', 'method']
tags: ['core', 'pointwise', 'pt2_compliant_tag']

== example: structured entries ==
- sgn.out delegate= None
- acos.out delegate= None
- add.out delegate= None
- addmv.out delegate= None
- all.out delegate= None
- any.out delegate= None
- any.dims_out delegate= None
```

这段输出同时验证了：`native_functions.yaml` 总行数为 16,368，`tags.yaml` 为 114（可用 `wc -l` 复核）；`add.Tensor` 的 `structured` 为 False、`structured_delegate` 为 `add.out`；`add.Tensor` 的 tags 自动包含 `pt2_compliant_tag`。

### 实验 B：查看 `add.out` 的隐式 CPU/CUDA 元数据

下面这段脚本直接查询 `BackendIndex.get_kernel`，输出被截取为关键行：

```python
from torchgen.gen import parse_native_yaml

p = parse_native_yaml(
    "/data/pytorch/aten/src/ATen/native/native_functions.yaml",
    "/data/pytorch/aten/src/ATen/native/tags.yaml",
)
for target in ("add.Tensor", "add.out", "sub.out"):
    f = next(x for x in p.native_functions if str(x.func.name) == target)
    print(target, "structured=", f.structured, "delegate=", f.structured_delegate,
          "ufunc=", bool(f.ufunc_inner_loop))
    for key in sorted(p.backend_indices, key=lambda k: k.name):
        m = p.backend_indices[key].get_kernel(f)
        if m is not None:
            print(" ", key.name, m.kernel, "structured=", m.structured)
```

真实结果中的关键行：

```text
add.out structured= True delegate= None ufunc= True
  CPU ufunc_add_CPU structured= True
  CUDA ufunc_add_CUDA structured= True
  MPS add_out_mps structured= True
  MTIA add_out_mtia structured= True
  XPU add_out_xpu structured= True
add.Tensor structured= False delegate= add.out ufunc= False
  Meta add_Tensor_meta structured= False
  SparseCPU add_sparse structured= False
sub.out structured= True delegate= None ufunc= False
  CPU sub_out structured= True
  CUDA sub_out structured= True
  MTIA sub_out_mtia structured= True
```

`add.out` 的 CPU/CUDA kernel 名是 `ufunc_add_CPU`/`ufunc_add_CUDA`，不是 `add_out_cpu`；`sub.out` 才是显式的 `sub_out`。这直接对应下一章的两种实现来源。

### 实验 C：生成一套临时产物

下面的命令在临时目录生成了 7,219 个文件（本机未重编 PyTorch，只运行生成器）：

```bash
out=$(mktemp -d /tmp/pytorch-torchgen-probe.XXXXXX)
PYTHONPATH=/data/pytorch /usr/bin/python3 torchgen/gen.py \
  -s /data/pytorch/aten/src/ATen \
  -d "$out" \
  --aoti-install-dir "$out/aoti" \
  --headeronly-install-dir "$out/headeronly" \
  --per-operator-headers \
  --native-aot-ops-dir '' \
  --generate headers sources
find "$out" -type f | wc -l
```

输出：`7219`。生成目录里可以看到 `RegisterCPU_0.cpp` 到 `RegisterCPU_3.cpp`、`UfuncCPU_add.cpp`、`UfuncCPUKernel_add.cpp`、`ops/add.h`、`ops/add_meta.h` 等文件。这些是**本机临时生成物**，不是 `/data/pytorch` 的 git 跟踪源文件；把它们当作理解生成逻辑的样本，不要把其中的临时路径当成源码 `file:line` 锚点。

生成物中 `RegisterCPU_0.cpp` 的关键内容是（临时生成，仅作示意）：

```cpp
TORCH_LIBRARY_IMPL(aten, CPU, m) {
  m.impl("add.Tensor", TORCH_FN(wrapper_CPU_add_Tensor));
  m.impl("add.out", TORCH_FN(wrapper_CPU_add_out_out));
  m.impl("add_.Tensor", TORCH_FN(wrapper_CPU_add__Tensor));
}
```

`UfuncCPU_add.cpp` 则生成 `structured_ufunc_add_CPU`，其 `TORCH_IMPL_FUNC(ufunc_add_CPU)` 调用 `add_stub(device_type(), *this, alpha)`。这两段代码正好把 YAML 的 `structured_delegate`、`ufunc_inner_loop` 与下一章的 C++ 实现连接起来。

## 4.6 Review / 贡献视角

如果 PR 改 `native_functions.yaml`，reviewer 通常会按以下顺序问问题：

1. **schema 是否改变公共 API？** 参数名、默认值、`*` 位置、返回别名标注 `(a!)` 都可能改变 C++/Python/JIT 调用方。参数重命名尤其危险，`aten/src/ATen/native/README.md:102-108` 明确提醒参数名会进入下游绑定，属于 BC 风险。
2. **variants 是否有意为之？** 新增 `method` 会增加 `Tensor` 方法，影响 Python 自动补全和绑定；只写 `function` 则可能让 `t.add_()` 一类调用方式不存在。不要用“多生成一个没坏处”来判断，检查是否有 `variants` 相关测试和 `.pyi` 生成结果。
3. **dispatch 选对了吗？** 如果实现是通用分解，可能是 `CompositeImplicitAutograd`；如果需要显式 autograd，可能是 `CompositeExplicitAutograd`；如果实现只适用于特定后端，写具体 key。structured delegate 不应再写 CPU/CUDA 等 structured key，否则 `torchgen/model.py:1009-1015` 会在构建期断言。
4. **是否需要 structured？** 默认情况下，`out`/functional/inplace 可以手工写各入口；structured 适合共享 shape/dtype/stride 计算与分配逻辑。引入 structured 需要检查 `structured_inherits`、`precomputed`、Meta 行为和所有 structured 后端。
5. **tags 是否准确？** `core`、`pointwise`、`pt2_compliant_tag` 等不是装饰。`core` 影响 export/decomposition 后的 opset；`pointwise` 影响编译器对逐元素语义的判断；错误标签可能让 downstream 优化/分解作出错误假设。
6. **测试放哪？** 解析与生成逻辑的单元测试在 `tools/test/test_codegen.py`（例如 `TestGenSchemaRegistration` 从 `:339` 开始）；end-to-end 的 native function 行为测试在 `test/test_native_functions.py`（文件开头 `:6` 明确写着“End-to-end tests of features in native_functions.yaml”）。修改生成器时，应优先补代码生成断言；修改单个算子语义时，应补算子行为测试与必要的 OpInfo/设备测试。

一个常见的 review 结论是“改错文件”：PR 直接修改了 `build/aten/src/ATen/RegisterCPU_*.cpp` 或 `ops/add.h`。这些文件是 `torchgen/gen.py` 的输出，重新构建会覆盖；正确的改动应落在 `native_functions.yaml`、`torchgen/model.py`、`torchgen/gen.py`、`torchgen/dest/*.py` 或手写实现源文件。如果确实需要修改生成模板，PR 描述应说明生成器影响面、是否重新生成所有后端、是否影响 mobile/selective build。

## 4.7 踩雷集锦

**雷 1：把 `structured_delegate` 当成运行时 dispatcher 调用。**
错误直觉是“`add.Tensor` 运行时会再 dispatch 到 `add.out`”。实际是 `torchgen` 在生成阶段用 `add.out` 的 meta/impl 生成 `add.Tensor` 的 wrapper；`structured_delegate` 是解析/代码生成指令，不是 `DispatchKey`。这会影响你读 dispatch trace：不显式传 `out=` 时，`TorchDispatchMode` 只看到一个 `aten.add.Tensor`，而不是 `add.Tensor` 再进 `add.out`。

**雷 2：看到 `add.out` 的 YAML 没写 CPU，就认为它没有 CPU kernel。**
`ufunc_inner_loop` 会触发 `torchgen/model.py:948-966` 的自动注入；解析结果明确给出 `CPU: ufunc_add_CPU` 和 `CUDA: ufunc_add_CUDA`。真正的 CPU kernel 也是生成出来的，源码里找不到手写 `add_kernel`。

**雷 3：没有 `dispatch:` 就认为会注册成 `CompositeExplicitAutograd`。**
默认是 `CompositeImplicitAutograd`（`torchgen/model.py:868-887`），且工厂函数必须显式提供 dispatch（同处有断言）。`CompositeExplicitAutograd` 需要你在 `derivatives.yaml` 显式定义 backward；两者语义不同，不能互换。

**雷 4：把 `tags` 当注释。**
`tags.yaml` 里每个 tag 都有 desc，但 `torchgen/model.py:762-778` 会把非法 tag 当解析错误，并自动追加 `pt2_compliant_tag`/`out`/`inplace`。`core`/`pointwise` 会被编译器与 export 流程消费。删掉或写错一个 tag，可能不会让单测立刻失败，却会改变 decomposition 与编译行为。

**雷 5：修改生成文件而不改源。**
看到 `RegisterCPU_0.cpp` 里的 `m.impl("add.Tensor", ...)` 很直观，但它是从 YAML + `torchgen/dest/register_dispatch_key.py` + `torchgen/gen.py` 生成的。正确做法是先找到它由哪段 `register` 模板产生，再改生成逻辑或 YAML；否则本地构建产物与提交的 diff 不一致，CI 重建后行为消失。

**雷 6：把 30 个 `backend_indices` 当成 `DispatchKey` 全集。**
`torchgen/model.py:99-263` 的 `DispatchKey` 枚举包含功能键（如 `Python`、`Autograd`、`Functionalize`）、后端键（`CPU`、`CUDA`、`XLA` 等）和 per-backend 功能键；`torchgen/model.py:297-330` 的 `dispatch_keys` 只是 YAML `dispatch:` 可索引的受支持子集。`Meta` 在 `:321-323` 被注释为 structured kernel 自动生成的“magic key”。不要把 `_dispatch_dump_table` 里出现的所有 key 都当成 YAML 可写的 dispatch key。

**雷 7：忽略 wheel 与源码树的版本差异。**
本机运行时是 `torch 2.16.0+cpu`、wheel `git_version 3136e671b665`；源码树是 `2.17.0a0`、HEAD `fd9446a5b80c`。解析实验读的是 `/data/pytorch`，运行时实验加载的是 wheel。两者行为接近但不能互相证明；在章内看到 `/__w/pytorch/...` 这类路径时，它是 wheel 构建时的记录路径，不是本机源码树路径。

## 4.8 进阶层

第一层是理解“一个 YAML 条目如何变成 `NativeFunction`”。再往上一层，要理解**为什么要拆成 `NativeFunction` + `BackendIndex`**。`NativeFunction` 描述的是算子语义与跨后端共享字段；`BackendIndex` 描述的是某一后端对这个算子的实现名和 structured 标志（`torchgen/model.py:1361`）。这样设计后：

- 外部后端（如 XLA）可以在不修改 `NativeFunction` 核心字段的情况下，通过自己的 `BackendIndex` 选择 structured 或非 structured 实现；`BackendIndex.external` 与 `native_function_class_name()`（`torchgen/model.py:1468-1476`）就是为外部后端准备的。
- `get_grouped_native_functions` 可以把 functional/out/inplace 三个 schema 聚成一个 `NativeFunctionsGroup`（`torchgen/model.py:1211`），让 structured 生成器一次看到三种入口。
- `NativeFunction.from_yaml` 在最后才把 `dispatch` 的每个 key 拆成 `BackendMetadata`，并在 `torchgen/model.py:1017-1044` 返回二元组。这保证了“schema 解析”和“后端索引”可以独立演化，也让 `add_generated_native_functions` 能在解析后继续向 `bs` 追加条目。

第二层是看 `torchgen` 如何把不同来源的 kernel 合并进同一个 generated registration 文件。`torchgen/gen.py:2386` 起遍历 `dispatch_keys`，对每个 key 调用 `file_manager_from_dispatch_key`；`torchgen/gen.py:2502` 用 `RegisterDispatchKey.cpp` 模板写出 `Register{dispatch_key}.cpp`。对 structured group，`torchgen/gen.py:2408-2412` 的注释说明生成器会额外生成 `Meta` 与 `CompositeExplicitAutogradNonFunctional` 条目；`torchgen/dest/register_dispatch_key.py:810-826` 的注释进一步说明 functional/inplace 可以基于 out 生成，但 out 本身必须由后端实现者提供，不会在这里凭空生成。

第三层是与真实维护任务的映射。遇到“新算子没有出现在 CPU 上”时，不要直接跳到 `BinaryOpsKernel.cpp` 搜索名字，而应依次检查：

```text
1. YAML 中 func 是否存在，schema 是否被某个 override 覆盖？
2. dispatch 是否有 CPU（或 ufunc_inner_loop 是否生成 CPU）？
3. BackendIndex has_kernel/get_kernel 是否返回条目？
4. RegisterCPU_*.cpp（临时生成物）是否出现 m.impl？
5. 手写实现或生成模板是否真的注册了 DispatchStub？
6. 运行时 _dispatch_dump_table / _dispatch_has_kernel_for_dispatch_key 是否看到该 key？
```

这条检查顺序能避免大量“只看 C++ 源文件、忽略 YAML 生成条件”的误判。它也是 Ch 05 和 Ch 06 的接口：Ch 05 解释生成的 kernel 落到哪里，Ch 06 解释运行时如何选中它。

## 动手练习

1. **列出所有 `structured_delegate` 指向 `add.out` 的条目**。用一个脚本读取 `parse_native_yaml` 结果，筛选 `str(f.structured_delegate) == "add.out"`，并打印每条 `f.func.name`、`f.variants` 与 `f.func.kind()`。验收：应能看到 functional、inplace 等不同 kind，且每条都不应显式包含 CPU/CUDA 等 structured key。
2. **复现一次解析期断言**。复制 `native_functions.yaml` 中 `add.out` 的 YAML 条目到内存，在 `dispatch:` 中手动加一行 `CPU: add_out_cpu`，再调用 `parse_native_yaml_struct`。验收：得到 `AssertionError: ufunc should not have explicit dispatch entry for CPU`，且错误定位在 `aten/src/ATen/native/native_functions.yaml:565`。
3. **对比 `add.out` 与 `sub.out` 的生成结果**。用本章的命令生成一次临时产物，检查 `UfuncCPU_add.cpp`、`RegisterCPU_0.cpp` 是否包含 `add` 的 wrapper，`RegisterCPU_1.cpp` 是否包含 `sub` 的 wrapper。记录哪些文件是 ufunc 生成、哪些来自手写 `sub_out`。
4. **给一个假想算子写最小 YAML**。只写 `func` 与 `variants: function, method`，不写 `dispatch:`；用 `NativeFunction.from_yaml` 解析，观察自动补出的 `CompositeImplicitAutograd` 条目与自动追加的 `pt2_compliant_tag`。验收：你的脚本能解释每个自动字段来自哪一行代码。

## 本章重点整理

- `native_functions.yaml` 是 ATen 的声明源；`torchgen` 是构建期生成器。修改生成文件、`RegisterCPU_*.cpp` 或 `ops/*.h` 通常不是正确入口。
- 一条 YAML 解析为 `NativeFunction` + `BackendMetadata` 索引；`parse_native_yaml_struct` 在 `torchgen/gen.py:177` 逐条处理并调用 `error_check_native_functions`。
- `structured_delegate` 是代码生成期的委托；`add.Tensor` 委托到 `add.out`，不是运行时多跳一次 dispatcher。
- `add.out` 的 CPU/CUDA 条目来自 `ufunc_inner_loop` 自动注入，不能显式写 `CPU`/`CUDA`；`sub.out` 则显式写 `CPU, CUDA, MPS, XPU: sub_out`。
- `variants` 决定生成 function/method 入口；缺省是 function。`dispatch` 缺省是 `CompositeImplicitAutograd`（工厂函数例外）。
- `tags` 是机器可读元数据，自动补 `pt2_compliant_tag`、`out`、`inplace`；`core`/`pointwise` 影响下游编译与 decomposition。
- 运行时 wheel 与源码树快照不同，所有源码行号以 `/data/pytorch` 为准；解析与生成用源码树，Python dispatch 验证用 venv wheel。

## 自我检核

- [ ] 我能解释 `add.Tensor` 的 `structured_delegate: add.out` 为什么不会在 `TorchDispatchMode` 里产生一次额外的 `aten.add.out` 调用。
- [ ] 我能说出 `torchgen/model.py:948-966` 为什么让 `add.out` 的 CPU 条目自动出现，却禁止手写 `CPU:`。
- [ ] 我能区分 `variants: function`、`variants: function, method` 与 `variants: method` 对生成 API 的影响。
- [ ] 我能说明 `CompositeImplicitAutograd`、`CompositeExplicitAutograd` 与 `CompositeExplicitAutogradNonFunctional` 的语义差异。
- [ ] 我能从 `torchgen/gen.py:2502`、`:2513-2542` 说出 `RegisterCPU_*.cpp` 与 `UfuncCPU_*.cpp` 的不同来源。
- [ ] 我知道 `Meta` 在 `torchgen/model.py:321-323` 的“magic key”注释，以及它为什么出现在 structured 生成里。
- [ ] 我能复现 `/data/pytorch` 与 wheel 版本差异带来的证据边界，并明确标注哪些结论来自源码、哪些来自运行时。

## 延伸阅读

1. **`/data/pytorch/aten/src/ATen/native/native_functions.yaml`**：从 `:540` 的 `add.Tensor` 读到 `:584` 的 `add.out`，再跳到 `:6971` 的 `sub.Tensor`。重点看 schema 的 alias 标注 `(a!)`、`structured_delegate`、`dispatch` 和 tags 的相对位置。读完后应能自己指出“functional/out/inplace 三入口”为什么经常成组出现。
2. **`/data/pytorch/torchgen/model.py` 与 `/data/pytorch/torchgen/gen.py`**：先读 `torchgen/model.py:520-780` 的 `NativeFunction.from_yaml`，再对照 `torchgen/gen.py:177-228` 的 `parse_native_yaml_struct`。重点学 `BackendMetadata` 如何从一条 `dispatch:` 拆出来，以及 `BackendIndex.grow_index` 如何拒绝重复条目。
3. **`/data/pytorch/torchgen/dest/ufunc.py` 与 `torchgen/api/ufunc.py`**：`torchgen/dest/ufunc.py:388` 和 `:502` 分别产出 CPU wrapper 与 CPU kernel；`torchgen/api/ufunc.py:28` 的 `schema_kernel_name` 决定 `ufunc_add_CPU` 这类名字。读这里能把 Ch 04 的 YAML 字段连接到 Ch 05 的生成源码。
4. **`/data/pytorch/aten/src/ATen/native/README.md`**：`:207-228` 的 variants、`:279-356` 的 dispatch 与 composite key 说明、`:346-388` 的 backend fallback 注意点。它是维护者写的“原生算子实现手册”，适合在写新 YAML 条目时逐段对照。
5. **`/data/pytorch/tools/test/test_codegen.py` 与 `/data/pytorch/test/test_native_functions.py`**：前者看生成器单测如何构造最小 `NativeFunction` 与 schema 注册（如 `:339` 的 `TestGenSchemaRegistration`），后者看 YAML 特性如何做端到端行为验证。它们告诉你“改 YAML/改生成器后应该补什么测试”，也让你理解为什么当前有 3,129 条声明仍能保持生成一致性。

→ [Ch 05 ATen 算子实现路径：structured kernel、TensorIterator 与 CPU kernel](./05-aten-operator-implementation-path.md)
