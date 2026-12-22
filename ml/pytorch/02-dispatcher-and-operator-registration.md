# Ch 02 — Dispatcher 与算子注册

> **目标**：把「一次 Python 调用怎么选中实现」拆成可验证的机制：`OpOverload` 的 schema、张量 key set 与 TLS 过滤、分派表的优先级、`BackendSelect`、`CompositeImplicitAutograd` / `CompositeExplicitAutograd` 的差别，以及 `TORCH_LIBRARY` / `torch.library` 两套注册入口。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，无 GPU。本章所有 Python 输出均在 `.scratch/pytorch-env/bin/python` 实测；CUDA/MPS 后端只按源码与 key 定义说明，标 `guided`。

## 为什么需要这个？

Ch 01 把调用路径画成「Python 表面 → Dispatcher → backend kernel」。到了 `x + 1.0` 这样的普通表达式，真正要回答的问题不是「有没有一个 add 函数」，而是：

- CPU、CUDA、Meta、MkldnnCPU、SparseCPU 都可能提供 `add` 的实现；
- autograd 需要在真正算数之前包一层反向图逻辑；
- autocast、functionalization、`torch.compile` 的 tracing、`TorchDispatchMode`、Tensor subclass 都可能在同一次调用上插入语义；
- `linear`、`conv2d`、`sum` 这类复合算子不是单一 kernel，而是由更小的算子拼出来；
- 工厂函数 `torch.zeros(2)` 没有输入张量可以用来猜设备，设备在参数里。

如果在每个算子里手写 `if device == "cpu" ... elif device == "cuda" ...`，再把 autograd、autocast、meta、tracing 全塞进去，组合数会按「设备 × 语义 × 模式」爆炸。早期 Torch7 和许多手写框架就受困于这种分支：增加一个后端或一种变换，要改所有算子；Python 层也无法拦住所有 C++ 调用。

PyTorch 的做法是把「实现是什么」与「什么时候用它」拆开：每个算子先登记一份带类型的 schema，再把不同实现注册到不同的分派键（dispatch key）上；运行时根据输入张量的 key set 和线程局部状态算出一组 key，按优先级查分派表。这样，CPU kernel、autograd 包装、Meta shape 推导、Python mode 各自注册自己的槽位，不必互相知道对方写得怎样。

本章不把 `aten` 当成公共 API，而是把它当作观察调度器行为的窗口。`torch.ops.aten` 的 schema 和注册表会随版本变化；产品代码应使用公开的 `torch.*` API，或注册自己的命名空间（Ch 23 展开自定义算子）。

## 先建立直觉

把 Dispatcher 想成一张总机交换台。电话（Python 调用）先报出「我要找哪个分机」（算子 schema），交换台再看来电线路（张量）上挂了哪些标签（dispatch key）：

```
Python: x + 1.0 / torch.add(x, 1.0)
   │
   ▼
OpOverload: aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
   │
   ├─ 从所有张量参数收集 key_set
   ├─ 合并 TLS included / 排除 TLS excluded
   ├─ 去掉该算子声明为 fallthrough 的 key
   ▼
最高优先级 key ──► 查该算子的 runtime dispatch table
   │
   ├─ 直接注册的 kernel（例如 CPU）
   ├─ 别名 key 填充的 kernel（CompositeImplicitAutograd / Autograd ...）
   └─ 都没有 ──► backend fallback（Python、Meta 等也可能走 fallback）
   │
   ▼
kernel 执行；如果 kernel 自己 redispatch，再回到交换台
```

这里的「标签」并不只有设备。Ch 01 在本机看到的 CPU 张量 key set 是 `(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)`：`CPU` 是后端，`ADInplaceOrView`、`AutogradCPU`、`AutocastCPU` 是语义。不同标签有优先级；但**某个 key 出现在张量上，不代表这次调用一定由它执行**——TLS 可能排除它，或者该算子在该 key 上没有注册、最终落到 fallback。

> 如果你对 `TensorImpl`、Storage 和「Python wrapper 只是壳」还不熟，先回看 [Ch 01 — PyTorch 全景](./01-pytorch-architecture-map.md) 的三层栈与 `_dispatch_keys` 小节；Ch 03 会把张量对象本身拆开。

## 核心概念：OpOverloadPacket、OpOverload 与 schema

Python 侧看到的名字有三层，容易混在一起：

| 名字 | 本机类型 | 例子 | 说明 |
|---|---|---|---|
| `torch.add` | `builtin_function_or_method` | `_VariableFunctionsClass.add` | Python 公共函数，绑定到 C++ `at::add` |
| `torch.ops.aten.add` | `OpOverloadPacket` | `aten.add` | 一个算子的**重载包**，包含同一 aten 名的多个 overload |
| `torch.ops.aten.add.Tensor` | `OpOverload` | `aten::add.Tensor` | 一个具体 overload；schema 和分派表都挂在它身上 |
| `schema` | `FunctionSchema` | `aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor` | 参数类型、默认值、返回值、别名约束 |

脚本 `ml/pytorch/code/02_01_schema_and_overloads.py`：

```python
import torch


def main() -> None:
    packet = torch.ops.aten.add
    print("packet:", packet, "| class:", type(packet).__name__)
    print("qualified:", packet._qualified_op_name)
    print("overloads:", packet.overloads()[:5], "... total:", len(packet.overloads()))

    for name in ("Tensor", "Scalar", "out"):
        op = getattr(packet, name)
        print(f"{name}: class={type(op).__name__} name={op._name}")
        print(f"  schema={op._schema}")

    x = torch.tensor([1.0, 2.0])
    print("packet call x, 1.0 ->", packet(x, 1.0).tolist())
    print("Tensor overload ->", packet.Tensor(x, 1.0).tolist())
    print("Scalar overload ->", packet.Scalar(x, 1.0).tolist())

    print("torch.add:", type(torch.add).__name__, torch.add.__module__, torch.add.__qualname__)
    print("Tensor.__add__:", torch.Tensor.__add__)
    print("linear.default schema:", torch.ops.aten.linear.default._schema)


if __name__ == "__main__":
    main()
```

运行 `.scratch/pytorch-env/bin/python ml/pytorch/code/02_01_schema_and_overloads.py`，本机输出：

```text
packet: aten.add | class: OpOverloadPacket
qualified: aten::add
overloads: ['Tensor', 'Scalar', 'out', 'Scalar_out', 't'] ... total: 16
Tensor: class=OpOverload name=aten::add.Tensor
  schema=aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
Scalar: class=OpOverload name=aten::add.Scalar
  schema=aten::add.Scalar(Tensor self, Scalar other, Scalar alpha=1) -> Tensor
out: class=OpOverload name=aten::add.out
  schema=aten::add.out(Tensor self, Tensor other, *, Scalar alpha=1, Tensor(a!) out) -> Tensor(a!)
packet call x, 1.0 -> [2.0, 3.0]
Tensor overload -> [2.0, 3.0]
Scalar overload -> [2.0, 3.0]
torch.add: builtin_function_or_method torch _VariableFunctionsClass.add
Tensor.__add__: <method '__add__' of 'torch._C.TensorBase' objects>
linear.default schema: aten::linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor
```

看输出时抓住四个边界：

1. **`torch.add`、`Tensor.__add__` 和 `aten.add.Tensor` 不是同一种对象。** `torch.add` 是 Python 绑定；`Tensor.__add__` 是 C 扩展里的方法；只有当它们进入调度器时才落到某个 `aten` overload。`packet(x, 1.0)` 会根据实参自动挑一个 overload，`packet.Tensor(x, 1.0)` 则显式指定。
2. **schema 的 `*` 表示 keyword-only。** `aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor` 中，`alpha` 只能按关键字传；`self`、`other` 是位置参数。`Scalar` 是 PyTorch schema 的标量类型，不是 Python 的 `float`。
3. **`out` 重载带别名标注。** `aten::add.out` 的 `Tensor(a!) out` 和返回值 `Tensor(a!)` 表示输出与 `out` 参数别名同一块存储；`a!` 里的 `!` 还标出可变。分派之外，alias analysis 和 functionalization 也会读这些标注，所以 overload 不是可随便互换的名字。
4. **`aten` 是内部命名空间。** 它能调用、能观察，但 schema 和注册表在不同版本间会调整；业务代码应使用 `torch.*`，自定义算子应注册到自己的 `namespace::op`（Ch 23）。

## 底层机制：key set、TLS 与分派表

### key 从哪里来

`TensorImpl` 自带一个 `key_set_`（Ch 03 会看它的字段）。一次调用开始时，`DispatchKeyExtractor` 从所有张量类参数（含 `Tensor?`、`Tensor[]`、`Tensor?[]` 等）收集 key set，再做三件事：

1. 合并线程局部的 `included_` key（例如进入 `TorchDispatchMode` 时加入的 `Python` / `PythonTLSSnapshot`）；
2. 减去线程局部的 `excluded_` key（默认会排除所有 `Autocast*`，因为当前没有启用 autocast）；
3. 与算子自己的 `nonFallthroughKeys` 掩码相交，跳过该算子的 fallthrough key。

源码入口是 `aten/src/ATen/core/dispatch/DispatchKeyExtractor.h` 的 `computeDispatchKeySet`；Python 侧的 `_dispatch_keys(tensor)` 返回的是**张量自己的 key set**，不是合并 TLS 后的最终集合。`c10/core/DispatchKeySet.h` 的位布局说明：功能 key 与后端 key 放在同一个 64 位位图里，索引越高优先级越高；`highestPriorityTypeId()` 取最高位。`c10/core/DispatchKey.h` 则按类别列出后端 key、功能 key 和别名 key。

脚本 `ml/pytorch/code/02_02_dispatch_keys_and_tables.py` 把原始 key set、TLS 和几个算子的注册表放在一起对比。运行 `.scratch/pytorch-env/bin/python ml/pytorch/code/02_02_dispatch_keys_and_tables.py`，节选：

```text
cpu float32: DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)
  highest in tensor key set: DispatchKey.AutocastCPU
cpu int64: DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)
  highest in tensor key set: DispatchKey.AutocastCPU
meta: DispatchKeySet(Meta, ADInplaceOrView, AutogradMeta)
  highest in tensor key set: DispatchKey.AutogradMeta

effective keyset = (tensor_keys | include) - exclude
  include: DispatchKeySet(BackendSelect, ADInplaceOrView)
  exclude: DispatchKeySet(AutocastCPU, AutocastMTIA, AutocastMAIA, AutocastXPU, AutocastIPU, AutocastHPU, AutocastXLA, AutocastMPS, AutocastCUDA, AutocastPrivateUse1)
  effective: DispatchKeySet(CPU, BackendSelect, ADInplaceOrView, AutogradCPU)
  highest: DispatchKey.AutogradCPU
```

第一段输出暴露了一个容易误读的点：CPU 张量的原始 key set 里 `AutocastCPU` 排在最高位，但默认 TLS 的 `exclude` 把它排除了；真正参与查表的是 `effective` 集合，最高位变成 `AutogradCPU`。所以「`highestPriorityTypeId()` 返回什么」取决于你传入的是原始 key set 还是 TLS 过滤后的集合；不能把 `_dispatch_keys(x)` 的最高位直接当成本次调用的 kernel。

### 注册表与分派表

`_dispatch_dump(op_name)` 打印的是**显式注册项**：谁在哪个 key 上注册了 kernel，以及注册位置。输出里的 `[ boxed unboxed ]` 来自 `KernelFunction::dumpState()`：表示这个 `KernelFunction` 同时有 boxed 和 unboxed 调用入口；`[ boxed ]` 则只有 boxed 入口（Python 注册的可调用对象通常是这种）。boxed 入口接收 `Stack*`（`IValue` 栈），unboxed 入口接收带类型的 C++ 参数；`aten/src/ATen/core/boxing/KernelFunction.h` 会在两者不匹配时包装转换。直接调用 unboxed 可以免去 `IValue` 打包。

同一脚本的注册表节选：

```text
[aten::add.Tensor]
  name: aten::add.Tensor
  schema: aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  CPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCPU_0.cpp:1312
  Meta: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterMeta_0.cpp:1134
  Autograd[alias]: registered at /__w/pytorch/pytorch/torch/csrc/autograd/generated/VariableType_2.cpp:11000
  CompositeExplicitAutogradNonFunctional[alias]: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCompositeExplicitAutogradNonFunctional_0.cpp:1358

[aten::linear]
  name: aten::linear
  schema: aten::linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor
  Autograd[alias]: registered at /__w/pytorch/pytorch/torch/csrc/autograd/generated/VariableType_5.cpp:8931
  CompositeImplicitAutograd[alias]: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCompositeImplicitAutograd_0.cpp:5219

[aten::conv2d]
  name: aten::conv2d
  schema: aten::conv2d(Tensor input, Tensor weight, Tensor? bias=None, SymInt[2] stride=[1, 1], SymInt[2] padding=[0, 0], SymInt[2] dilation=[1, 1], SymInt groups=1) -> Tensor
  CompositeImplicitAutograd[alias]: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCompositeImplicitAutograd_0.cpp:3205

[aten::sum]
  name: aten::sum
  schema: aten::sum(Tensor self, *, ScalarType? dtype=None) -> Tensor
  Meta: registered at /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/_meta_registrations.py:61
  Autograd[alias]: registered at /__w/pytorch/pytorch/torch/csrc/autograd/generated/VariableType_7.cpp:10607
  CompositeExplicitAutograd[alias]: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCompositeExplicitAutograd_0.cpp:10723

[aten::zeros]
  name: aten::zeros
  schema: aten::zeros(SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
  BackendSelect: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterBackendSelect.cpp:728
```

`_dispatch_dump` 回答「这个 op 在哪些 key 上登记过什么」，但它不是运行时选中的结果。要区分三张表：

| 视图 | 回答的问题 | 本机 API |
|---|---|---|
| 注册表 | 哪些 key 显式注册了 kernel？是 boxed 还是 unboxed？ | `_dispatch_dump(op)` |
| 计算后分派表 | 某个 runtime key 最终会落到哪个 kernel 或 fallback？ | `_dispatch_dump_table(op)` / `_dispatch_get_computed_kernel_for_dispatch_key(op, key)` |
| 一次调用的 key set | 这次工具有哪些 key？TLS 过滤后最高位是谁？ | `_dispatch_keys(t)` + TLS include/exclude |

脚本后半段验证了 has-kernel 和 computed-kernel 的差别：

```text
has explicit registration for key:
  aten::add.Tensor: CPU=True CIA=False CEA=False
  aten::linear: CPU=False CIA=True CEA=False
  aten::conv2d: CPU=False CIA=True CEA=False
  aten::sum: CPU=False CIA=False CEA=True

computed kernel for aten::linear at CPU:
  SafeKernelFunction(debug='registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCompositeImplicitAutograd_0.cpp:5219')
computed kernel for aten::sum at CPU:
  SafeKernelFunction(debug='registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCompositeExplicitAutograd_0.cpp:10723')

boxed/unboxed flags (from dump lines):
  aten::add.Tensor: CPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCPU_0.cpp:1312 [ boxed unboxed ]
  aten::zeros: BackendSelect: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterBackendSelect.cpp:728 [ boxed ]
```

注意 `aten::linear` 和 `aten::sum` 都没有显式 `CPU` kernel，但计算后的 CPU 分派表项分别指向 `CompositeImplicitAutograd` 与 `CompositeExplicitAutograd` 的注册位置。`aten::zeros` 比较特殊：schema 带 `dtype` / `layout` / `device` 这些 `TensorOptions` 字段，却没有 `Tensor` 参数可供收集后端 key；`torchgen/gen.py` 的 `needs_backend_select` 会为这类函数生成专门的 `BackendSelect` kernel，由它从 tensor options 计算后端 key 再 redispatch。`aten/src/ATen/core/BackendSelectFallbackKernel.cpp` 只注册通用的 `makeFallthrough()`，并不读取 `Device` 参数。这就是为什么工厂函数也能走统一的 `aten::zeros` 入口。

### 分派表怎么算优先级

`aten/src/ATen/core/dispatch/OperatorEntry.cpp` 的 `computeDispatchTableEntryWithDebug` 给出了 runtime 表的查找顺序（注释编号 1、2.1–2.5、3）：

1. 该 key 直接注册的 kernel；
2. 别名 key 的 kernel，按别名优先级取：`CompositeExplicitAutogradNonFunctional` > `CompositeExplicitAutograd` > `CompositeImplicitAutograd` > `Autograd`（`FuncTorchBatchedDecomposition` 列在 2.5）；
3. 都没有时，使用 backend fallback；fallthrough 则跳过该 key 继续往下找。

别名 key（alias key）不是运行时直接命中的 key。比如 `CompositeImplicitAutograd[alias]` 会在表计算时被填到 CPU、Meta、AutogradCPU 等 runtime key 的槽位；`_dispatch_get_computed_kernel_for_dispatch_key("aten::linear", "CPU")` 返回的 `RegisterCompositeImplicitAutograd` 就是这层填充的结果。相反，`Autograd` 是别名 key，`AutogradCPU` 才是按后端具体化的 runtime key；`c10/core/DispatchKey.h` 对这两类有明确注释。

## CompositeImplicitAutograd 与 CompositeExplicitAutograd

这两个名字经常被简写成「复合算子」，但它们的 autograd 合约不同：

| 注册方式 | 含义 | 典型例子（本机 dump） | 需要单独注册 autograd 吗？ |
|---|---|---|---|
| `CompositeImplicitAutograd` | 算子实现写成对其他可微算子的调用；调度器可以把这份实现直接填到后端/autograd 槽位，反向图由内部算子建立 | `aten::linear`、`aten::conv2d`、`aten::matmul` | 不需要；CIA 本身是 autograd-transparent 的 |
| `CompositeExplicitAutograd` | 为各后端提供一份复合实现，但 autograd 不由调度器自动推导；需要另注册 `Autograd` kernel | `aten::sum`、`aten::mean` | 需要；`aten::sum` 同时有 `Autograd[alias]` 与 `CEA[alias]` |
| 直接后端 kernel | 在具体 runtime key（如 `CPU`）上注册实现 | `aten::add.Tensor` 的 `CPU` | 若要反向，通常还需 `Autograd` 包装 |

`aten/src/ATen/core/dispatch/OperatorEntry.cpp` 的注释说明了这条约束：对 autograd key，只有在没有对应后端直接 kernel 或 `CompositeExplicitAutograd` 时才会采用 `CompositeImplicitAutograd` 的 math kernel；`CompositeExplicitAutograd` 与 `CompositeImplicitAutograd` 不应同时出现在一个算子下。

这份差别会直接改变 `TorchDispatchMode` 看到什么。脚本 `ml/pytorch/code/02_03_mode_redispatch.py`：

```python
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class LogOps(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        schema_name = str(func._schema).split("(")[0]
        print(f"  saw {func} | {schema_name}")
        return func(*args, **(kwargs or {}))


def run(label, fn) -> None:
    print(label)
    with LogOps():
        out = fn()
    grad_fn = type(out.grad_fn).__name__ if out.grad_fn is not None else None
    print(f"  out shape={tuple(out.shape)} grad_fn={grad_fn}")


def main() -> None:
    x = torch.arange(6.0).reshape(2, 3)
    w = torch.ones(4, 3)
    b = torch.zeros(4)
    conv_x = torch.ones(1, 1, 3, 3)
    conv_w = torch.ones(1, 1, 2, 2)

    run("x + 1.0", lambda: x + 1.0)
    run("aten.linear.default", lambda: torch.ops.aten.linear.default(x, w, b))
    run("aten.conv2d.default", lambda: torch.ops.aten.conv2d.default(conv_x, conv_w))

    print("aten.linear.default with AutogradCPU excluded from TLS:")
    with LogOps():
        torch._C._dispatch_tls_set_dispatch_key_excluded(torch._C.DispatchKey.AutogradCPU, True)
        try:
            out = torch.ops.aten.linear.default(x, w, b)
        finally:
            torch._C._dispatch_tls_set_dispatch_key_excluded(torch._C.DispatchKey.AutogradCPU, False)
    print(f"  out shape={tuple(out.shape)}")


if __name__ == "__main__":
    main()
```

运行 `.scratch/pytorch-env/bin/python ml/pytorch/code/02_03_mode_redispatch.py`，本机输出：

```text
x + 1.0
  saw aten.add.Tensor | aten::add.Tensor
  out shape=(2, 3) grad_fn=None
aten.linear.default
  saw aten.t.default | aten::t
  saw aten.addmm.default | aten::addmm
  out shape=(2, 4) grad_fn=None
aten.conv2d.default
  saw aten.convolution.default | aten::convolution
  out shape=(1, 1, 2, 2) grad_fn=None
aten.linear.default with AutogradCPU excluded from TLS:
  saw aten.linear.default | aten::linear
  out shape=(2, 4)
```

`x + 1.0` 被 mode 直接看到 `aten.add.Tensor`，因为 `add` 有直接 CPU kernel，autograd 包装完成后 redispatch 会到 Python key。`linear` 和 `conv2d` 没有直接 CPU kernel：它们的 `AutogradCPU` 槽位在分派表计算时拿到 CIA 的 math kernel，于是复合实现先展开成 `aten.t` / `aten.addmm`、`aten.convolution`，Python mode 收到的是展开后的 op。把 `AutogradCPU` 从 TLS 暂时排除后，Python fallback 才直接看到 `aten.linear.default` 本身。这个实验说明两件事：

- `TorchDispatchMode` 观察的是**调度层收到的 op**，不是「源码里写的那个 API 名」；复合算子可能出现在展开之后；
- 同一个逻辑调用在不同 TLS 状态下会看到不同的拦截点，这正是 dispatcher 表按 key 计算的直接后果。

`aten/src/ATen/core/PythonFallbackKernel.cpp` 的 `pythonFallback` 是模式与 Tensor subclass 进入调度链的入口：它把 op 和栈交给 Python 解释器；没有 mode 时再查找带 `Python` key 的 Tensor 子类；`torch/utils/_python_dispatch.py` 则提供 `TorchDispatchMode` 的栈管理。进入回调时，运行时把当前 mode 暂存（stash）并排除高于 Python 的功能 key，所以回调里的 `func(*args, **kwargs)` 会转给下一层 mode 或 backend，而不会递归回同一个 mode。

## 注册算子：从 TORCH_LIBRARY 到 torch.library

C++ 侧有两条宏（定义在 `torch/library.h`）：`TORCH_LIBRARY` 声明 namespace 和 schema，`TORCH_LIBRARY_IMPL` 按 dispatch key 挂实现。上游源码注释里的形态如下（源码形态示意，`guided`；本机没有编译 C++ 扩展，不产生运行输出）：

```cpp
// 源码形态示意（guided），未在本机编译；宏定义见 torch/library.h
TORCH_LIBRARY(myops, m) {
  m.def("add(Tensor self, Tensor other) -> Tensor");
}

TORCH_LIBRARY_IMPL(myops, CPU, m) {
  m.impl("add", my_add_cpu);
}
```

Python 侧有两级入口：低层的 `torch.library.Library(namespace, kind)` 对应 `define` / `impl`，高层的 `torch.library.custom_op` 把 schema 推断、实现和基本检查包在一起。脚本 `ml/pytorch/code/02_04_register_custom_ops.py` 同时注册三种形态并观察 dump：

```python
import torch


def selected_dump(op_name: str) -> None:
    prefixes = (
        "name:",
        "schema:",
        "CPU:",
        "Meta:",
        "Autograd[alias]",
        "CompositeImplicitAutograd",
        "CompositeExplicitAutograd",
    )
    print(f"dump({op_name}):")
    for line in torch._C._dispatch_dump(op_name).splitlines():
        if line.startswith(prefixes):
            head = line.split(" :: ")[0]
            flags = line[line.rfind("["):] if "[" in line else ""
            print(" ", head, flags) if flags else print(" ", head)


def main() -> None:
    @torch.library.custom_op("ch02demo::scale_shift", mutates_args=())
    def scale_shift(x: torch.Tensor, scale: float, shift: float) -> torch.Tensor:
        return x * scale + shift

    op = torch.ops.ch02demo.scale_shift
    print("custom_op packet:", op, "overloads:", op.overloads())
    print("schema:", op.default._schema)
    selected_dump("ch02demo::scale_shift")
    out = op(torch.tensor([1.0, 2.0]), 2.0, 1.0)
    print("out:", out.tolist())
    print("has explicit CPU kernel:", torch._C._dispatch_has_kernel_for_dispatch_key("ch02demo::scale_shift", "CPU"))
    table = torch._C._dispatch_dump_table("ch02demo::scale_shift")
    cpu_line = next(line for line in table.splitlines() if line.startswith("CPU:"))
    print("computed CPU table entry:", cpu_line.split(" [", 1)[1].rstrip("]"))

    lib = torch.library.Library("ch02lib", "DEF")
    lib.define("axis_sum(Tensor x, int dim) -> Tensor")
    lib.impl("axis_sum", lambda x, dim: x.sum(dim=dim), "CPU")
    x = torch.arange(6.0).reshape(2, 3)
    print("\nLibrary CPU impl:")
    print("schema:", torch.ops.ch02lib.axis_sum.default._schema)
    selected_dump("ch02lib::axis_sum")
    got = torch.ops.ch02lib.axis_sum(x, 1)
    print("out:", got.tolist(), "ref:", x.sum(dim=1).tolist())
    print("has explicit CPU kernel:", torch._C._dispatch_has_kernel_for_dispatch_key("ch02lib::axis_sum", "CPU"))

    cia_lib = torch.library.Library("ch02cia", "DEF")
    cia_lib.define("double_plus_one(Tensor x) -> Tensor")
    cia_lib.impl("double_plus_one", lambda t: t * 2 + 1, "CompositeImplicitAutograd")
    print("\nCompositeImplicitAutograd registration:")
    selected_dump("ch02cia::double_plus_one")
    z = torch.tensor([1.0, 2.0], requires_grad=True)
    y = torch.ops.ch02cia.double_plus_one(z)
    print("out:", y.tolist(), "grad_fn:", type(y.grad_fn).__name__)
    y.sum().backward()
    print("input grad:", z.grad.tolist())


if __name__ == "__main__":
    main()
```

运行 `.scratch/pytorch-env/bin/python ml/pytorch/code/02_04_register_custom_ops.py`，本机输出（节选）：

```text
custom_op packet: ch02demo.scale_shift overloads: ['default']
schema: ch02demo::scale_shift(Tensor x, float scale, float shift) -> Tensor
dump(ch02demo::scale_shift):
  name: ch02demo::scale_shift
  schema: ch02demo::scale_shift(Tensor x, float scale, float shift) -> Tensor
  Meta: registered at /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/_library/custom_ops.py:1134 [ boxed ]
  Autograd[alias]: registered at /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/_library/custom_ops.py:1134 [ boxed ]
  CompositeExplicitAutograd[alias]: registered at /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/_library/custom_ops.py:1134 [ boxed ]
out: [3.0, 5.0]
has explicit CPU kernel: False
computed CPU table entry: default backend kernel

Library CPU impl:
schema: ch02lib::axis_sum(Tensor x, int dim) -> Tensor
dump(ch02lib::axis_sum):
  name: ch02lib::axis_sum
  schema: ch02lib::axis_sum(Tensor x, int dim) -> Tensor
  CPU: registered at /data/Learning-with-Claude/ml/pytorch/code/02_04_register_custom_ops.py:38 [ boxed ]
out: [3.0, 12.0] ref: [3.0, 12.0]
has explicit CPU kernel: True

CompositeImplicitAutograd registration:
dump(ch02cia::double_plus_one):
  name: ch02cia::double_plus_one
  schema: ch02cia::double_plus_one(Tensor x) -> Tensor
  CompositeImplicitAutograd[alias]: registered at /data/Learning-with-Claude/ml/pytorch/code/02_04_register_custom_ops.py:49 [ boxed ]
out: [3.0, 5.0] grad_fn: AddBackward0
input grad: [2.0, 2.0]
```

这里有几个值得记住的细节：

- `custom_op` 的 `mutates_args=()` 是显式承诺「不修改输入」；返回值不能与输入别名。这个合约让 functionalization、编译和导出能安全地把它当成函数。实现里如果原地改输入，会得到明确错误（可自己试，别把 `mutates_args` 当注释）。
- `custom_op` 的 dump 里看不到显式 `CPU:` 行，`has explicit CPU kernel` 也是 `False`；但 `_dispatch_dump_table` 的 CPU 项是 `default backend kernel`。高层 API 注册的是所有后端的默认实现，低层 `Library.impl(..., "CPU")` 才写具体 key。判断「有没有 kernel」时，先确认自己问的是注册表还是计算后表。
- `Library.impl(..., "CompositeImplicitAutograd")` 只登记一个别名 key，却让输出自动带 `AddBackward0`、输入梯度 `[2.0, 2.0]`；这正是 CIA 在表计算时被填到 CPU/Autograd 槽位的结果。`custom_op` 更严格，适合需要显式 fake/autograd 注册的自定义算子（Ch 23 与练习 D）。

失败路径也有助于建立直觉。脚本 `ml/pytorch/code/02_05_schema_errors.py` 收集了三种真实错误：

```text
--- schema return type is not a known type
RuntimeError : unknown type specifier. Common valid schema types include Tensor, SymInt, int, float, bool, Scalar; for a full list, please see https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md#func :
f(Tensor x) -> Nope
               ~~~~ <--- HERE
--- dispatch key string cannot be parsed
RuntimeError : could not parse dispatch key: NotAKey
--- custom_op name lacks namespace::
ValueError : not enough values to unpack (expected 2, got 1)
```

第一条是 schema 解析器给出的 caret 定位；第三条说明 `custom_op("scale_only", ...)` 为什么不行——名字必须是 `namespace::op`，解析器按 `::` 切分后只拿到一段。另外，同一 namespace 反复创建 `Library(ns, "DEF")` 也会报「Only a single TORCH_LIBRARY can be used to register the namespace ...」；需要追加定义时用 `FRAGMENT` 或把定义放在同一个 `DEF` 块里（细节见 `torch/library.h` 与 `torch/library.py`）。

## 对比与取舍

| 机制 | 你得到什么 | 代价 / 边界 | 适合什么时候用 |
|---|---|---|---|
| `torch.*` 公共 API | 语义稳定、覆盖完整 | 看不到每个 overload 的内部细节 | 业务代码、模型代码 |
| `torch.ops.aten.*` | 直接访问 aten schema，便于观察调度 | 内部命名空间，跨版本可变 | 教学、调试、编译/导出研究 |
| `torch.library.custom_op` | schema 推断、mutation 检查、便于接入 compile/export | 需要正确声明 `mutates_args`，并补 fake/autograd 注册 | 自定义算子（Ch 23） |
| `torch.library.Library` | 精确控制 namespace / schema / dispatch key | 注册错了不会自动告诉你业务语义 | 需要按后端或复合 key 注册实现 |
| `CompositeImplicitAutograd` | 写复合公式就能保留 autograd | 依赖内部使用的算子都可微；展开会改变 mode/compile 看到的 op | 用已有可微算子拼新算子 |
| `CompositeExplicitAutograd` | 后端可共享复合实现，autograd 合约明确 | 必须另注册 autograd kernel | 复合实现与反向分离、非可微算子 |
| `TorchDispatchMode` | 动态拦截所有调度层 op，便于教学/诊断 | 每次 op 都有 Python 回调开销；看到的是展开后 op | 调试、shape/log 检查、原型 |

## 踩雷集锦

1. **把 `CompositeImplicitAutograd` 当成会直接走 backend key 的普通 kernel。** `aten::linear` 的 `_dispatch_dump` 只有 `CompositeImplicitAutograd[alias]` 和 `Autograd[alias]`，`has_kernel_for_dispatch_key("aten::linear", "CPU")` 是 `False`；调度表计算时才会把 CIA 填进 CPU/AutogradCPU 槽位。调试时应该用 `_dispatch_dump_table` 或 `_dispatch_get_computed_kernel_for_dispatch_key`，不能只看显式 dump。
2. **把 `torch.ops.aten` 当稳定 API。** `aten::add` 有 16 个 overload，overload 名字和 schema 会随版本变化；`torch.ops.aten.linear.default` 是观察工具，不是产品接口。自定义算子应放到自己的 `namespace::`，不要往 `aten` 塞东西。
3. **忽略 TLS，把 `_dispatch_keys(x)` 的最高位当 kernel。** 本机 CPU 张量原始 key set 最高位是 `AutocastCPU`，但默认 TLS 排除了所有 `Autocast*`；实际的 effective key set 最高位是 `AutogradCPU`。`_dispatch_keys` 只返回 `TensorImpl` 的 key set（`torch/csrc/utils/python_dispatch.cpp` 的 `_dispatch_keys` 实现），不包含线程局部 include/exclude。
4. **以为 `TorchDispatchMode` 一定看到源码里的那个 op。** `aten::linear` 在默认 TLS 下展开成 `aten.t` + `aten.addmm`，`aten::conv2d` 展开成 `aten.convolution`；复合算子的 CIA 实现可能在 Python mode 之前就展开。想要按 op 精确拦截全部调用，必须知道 CIA/CEA 和 autograd 槽位的边界。
5. **用 `TorchDispatchMode` 的次数给性能下结论。** mode 的回调是 Python 执行，每个 op 都有额外开销，而且只看到调度层调用，不包含 kernel 内部时间和设备异步执行时间。性能问题用 `torch.profiler` / 基准脚本（Ch 19、Ch 29），mode 只用来确认「经过了哪些 op」。
6. **schema 名字和 namespace 写错。** `custom_op("scale_shift", ...)` 会被 `::` 切分逻辑拒绝；schema 返回类型写成 `Nope` 会有 caret 错误；同一 namespace 重复 `DEF` 会触发 TORCH_LIBRARY 冲突。注册前先把 schema 当成接口契约写清楚，再确认 dump 里出现的 key 和注册位置。

## 进阶：再往深一层

### 注册表不是调用路径

`_dispatch_dump("aten::add.Tensor")` 里能同时看到 `MkldnnCPU`、`CPU`、`Meta`、`SparseCPU`、`Autograd[alias]` 等很多行，但这不表示一次 CPU 调用会依次执行它们。`Dispatcher::call` 只做一次 lookup：把算出来的 key set 交给 `OperatorEntry::lookup`，取最高优先级且未被 fallthrough 的槽位，然后调用一个 `KernelFunction`。如果这个 kernel 需要更多语义（例如 autograd 包装后 redispatch），它自己决定把哪些 key 传给 `redispatchBoxed`；没有这条显式 redispatch，调度器不会自行“叠罗汉”。

### 为什么有 `BackendSelect`

`aten::zeros(...)` 的参数中有 `dtype` / `layout` / `device`（`TensorOptions`），但没有任何 `Tensor`。按张量收集 key set 的规则，没有输入张量可供判断后端；这时需要由算子自己把「目标选项」翻译成一个后端 key。

`torchgen/gen.py` 的 `needs_backend_select` 专门挑出带 `tensor_options` 的函数（排除 `*_like` 与 `new_*`），`ComputeBackendSelect` 再把实现写进 `aten/src/ATen/templates/RegisterBackendSelect.cpp` 的 `TORCH_LIBRARY_IMPL(aten, BackendSelect, m)`。对 `zeros` 这类无张量参数签名，生成代码从 `dtype` / `layout` / `device` 调用 `c10::computeDispatchKey` 得到 `DispatchKeySet`，然后以该 key `redispatch`。`computeDispatchKey` 定义在 `c10/core/TensorOptions.h`：`layout` 缺省为 `Strided`，`device` 缺省为 `CPU`，`dtype` 缺省使用全局默认 dtype，再据此返回 CPU/Meta 等后端 key。

这里容易记错的一点：`BackendSelect` 不是「读 `Device` 参数的 fallback」。`aten/src/ATen/core/BackendSelectFallbackKernel.cpp` 只有 `m.fallback(torch::CppFunction::makeFallthrough())`，负责没有专属 `BackendSelect` kernel 的算子直接 fallthrough；真正处理 `aten::zeros` 的是 codegen 生成的逐算子 kernel，因此本机 dump 里的 `BackendSelect` 行指向 `RegisterBackendSelect.cpp`。普通二元算子则不同：`add` 直接从张量参数收集 `CPU` / `CUDA` 等 key，不需要这一层。

### 源文件怎么读

想核对本章断言的读者，按顺序打开这些 GitHub `v2.16.0` 路径（路径已在本机用 `curl` 核实存在）：

1. `c10/core/DispatchKey.h`：枚举顺序、功能 key / 后端 key / 别名 key 的分类注释；
2. `c10/core/DispatchKeySet.h`：位布局、`highestPriorityTypeId()`、`FullAfter`；
3. `aten/src/ATen/core/dispatch/DispatchKeyExtractor.h`：从参数收集 key set、合并 TLS、处理 fallthrough；
4. `aten/src/ATen/core/dispatch/OperatorEntry.cpp`：`computeDispatchTableEntryWithDebug` 的查表顺序与别名优先级；
5. `aten/src/ATen/core/PythonFallbackKernel.cpp`：Python fallback、`TorchDispatchMode` 和 TLS 快照；
6. `torchgen/gen.py`、`aten/src/ATen/templates/RegisterBackendSelect.cpp`、`aten/src/ATen/core/BackendSelectFallbackKernel.cpp`：`BackendSelect` kernel 的生成、注册与 fallthrough；
7. `torch/library.h`、`torch/library.py`、`torch/_library/custom_ops.py`：C++ 宏与 Python 注册入口。

CUDA/MPS 的真实 kernel 选择需要对应设备和构建；本机是 CPU-only wheel，无法实测 CUDA key 的实际执行路径，相关结论只按 `DispatchKey.h` / 源码注释理解（guided）。不要把 CPU 上看到的 `AutogradCPU` 结果直接外推到 GPU 上的 stream/allocator 行为，那部分在 Ch 07 与 Ch 20。

## 动手练习

1. 运行本章 5 个 `02_*.py` 脚本，把每个输出中的 `OpOverload`、`DispatchKeySet`、`CPU` 注册行和 `TorchDispatchMode` 观察行对应到「对象层 / key 层 / 表项层 / 回调层」。
2. 修改 `02_03_mode_redispatch.py`，让 `torch.ops.aten.add.Scalar` 或 `torch.add(x, 1.0, alpha=2.0)` 经过 `LogOps`，记录它打印的是 `aten::add.Scalar` 还是 `aten::add.Tensor`，并解释为什么和 `x + 1.0` 在 schema 上不同。
3. 把 `02_02` 中 `aten::sum` 换成 `aten::mean`，重复 `has_kernel` 和 computed kernel 查询；比较两者的 alias 行是否一致，再用 `OperatorEntry.cpp` 的优先级注释解释。
4. 在 `02_04` 里给 `ch02cia::double_plus_one` 加一个 `torch.autograd.grad` 检查，证明 CIA 注册的算子能直接反传；然后把注册 key 改成 `CPU`，观察 `grad_fn` 是否还在，并写下你能确认的边界。
5. 故意把 `02_05` 的 schema 返回类型改成拼错的类型，或把 namespace 去掉 `::`，保存真实错误消息；再查 `torch/library.h` 里 `TORCH_LIBRARY` / `TORCH_LIBRARY_IMPL` 的注释，说明为什么这两类错误发生在 schema 解析而不是 kernel 执行。

## 本章重点整理

- Dispatcher 把「op 的 schema」与「按 key 注册的实现」分开；一次调用先收集张量 key set，再合入 TLS 并减去 excluded，按优先级查表。
- `torch.ops.aten.add` 是 `OpOverloadPacket`，`aten::add.Tensor` 是 `OpOverload`；`torch.add` 与 `Tensor.__add__` 只是 Python 入口，不能和 kernel 画等号。
- `_dispatch_keys(x)` 只打印 `TensorImpl` 的原始 key set；默认 TLS 会排除 `Autocast*`，所以原始最高位不等于实际选中项。
- 分派表有「直接注册 → 别名 key → fallback」的固定顺序；`CompositeImplicitAutograd` 可自动提供 autograd 透明实现，`CompositeExplicitAutograd` 需要显式 autograd 合约。
- `CompositeImplicitAutograd` 可能让 `TorchDispatchMode` 看到分解后的 op（如 `linear → t + addmm`）；观察分派层不能替代观察 kernel 时间。
- `torch.library.custom_op` 与 `torch.library.Library` 把 `TORCH_LIBRARY` / `TORCH_LIBRARY_IMPL` 带到 Python；注册后要同时看 `_dispatch_dump` 的显式登记与 `_dispatch_dump_table` 的计算结果。

## 自我检核

- [ ] 不看笔记，画出一次 `x + 1.0` 从 key set 收集到 `KernelFunction` 调用的流程，并标出 TLS include/exclude 插在哪一步。
- [ ] 解释为什么本机 CPU 张量原始 key set 的最高位是 `AutocastCPU`，但 `add` 不会走 autocast kernel；你会用哪两个 API 验证？
- [ ] 说出 `aten::linear` 为什么在 `TorchDispatchMode` 里显示为 `aten.t` + `aten.addmm`；在什么 TLS 操作下会直接显示 `aten::linear`？
- [ ] 区分 `CompositeImplicitAutograd` 与 `CompositeExplicitAutograd`，并各举一个本机 dump 里能查到的 `aten` 算子。
- [ ] 解释 `aten::zeros` 为什么需要 `BackendSelect`，以及它和普通二元算子的 key 来源有何不同。
- [ ] 你在 `_dispatch_dump("aten::add.Tensor")` 看到 `CPU` 和 `Autograd[alias]` 两行，为什么不能据此说一次 `x + 1.0` 会执行两个 kernel？
- [ ] 自定义算子注册后，`_dispatch_has_kernel_for_dispatch_key` 返回 `False`，但 `_dispatch_dump_table` 的 CPU 项有 `default backend kernel`；这说明什么？
- [ ] 说出至少一个不应该用 `TorchDispatchMode` 做性能结论的理由。

## 延伸阅读

- **[Let's Talk About the PyTorch Dispatcher](https://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/)** — Edward Yang（2020）
  - **读哪里**：从开头「What is a dispatcher」读到 dispatch key、operator table、redispatch 和 boxed/unboxed 部分；作者是 PyTorch 核心维护者。
  - **能学到什么 / 关联**：把本章的 `OpOverload`、key set 和分派表放回设计动机；读完再回看 `OperatorEntry.cpp` 的查表顺序会顺很多。

- **[torch.library — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/library.html)**
  - **读哪里**：`torch.library.custom_op`、`torch.library.Library` 的 `define` / `impl` 小节，以及 `register_fake`、`register_autograd` 的接口说明。
  - **能学到什么 / 关联**：本章只演示了 schema/impl 的最小注册；这里的合约检查、fake/meta 和 autograd 注册是 Ch 23 的前置知识。

- **[What and why is torch.dispatch? — PyTorch dev-discuss](https://dev-discuss.pytorch.org/t/what-and-why-is-torch-dispatch/557)**
  - **读哪里**：主帖对 dispatch key、backend select、CompositeImplicitAutograd 的问答，以及后面关于 Python dispatcher / wrapper 的回复。
  - **能学到什么 / 关联**：这是维护者解释「为什么需要 dispatcher」的原始讨论，适合对照本章的 key 分类和 `BackendSelect`。

- **[PyTorch v2.16.0 — `aten/src/ATen/core/dispatch/OperatorEntry.cpp`](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/core/dispatch/OperatorEntry.cpp)**
  - **读哪里**：`computeDispatchTableEntryWithDebug` 函数上方 330–460 行的注释与 2.1–2.5 分支；再对照 `DispatchKeySet.h` 的 `highestPriorityTypeId`。
  - **能学到什么 / 关联**：本章说 CIA/CEA 和别名优先级的地方都能在这段源码找到依据；不需要读懂全部模板代码，按注释编号读即可。

下一章把 Dispatcher 反复读取的 `key_set_` 放回对象本身：Tensor 到底由哪些 C++ 对象组成、Storage 如何被多个视图共享、stride 和 storage_offset 如何定位元素。

→ [Ch 03 Tensor 模型：Storage、TensorImpl、dtype 与 stride](./03-tensor-model.md)
