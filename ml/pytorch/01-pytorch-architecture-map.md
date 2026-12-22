# Ch 01 — PyTorch 全景：从 Python 调用到 kernel 的三层栈

> **目标**：在脑中建立一条可追踪的调用路径：`x + 1.0` 如何从 Python 对象进入 C++ 运行时，经调度器（dispatcher）选中后端 kernel，再把结果包装成新的 Python `Tensor`；同时分清 eager、`torch.compile`、`torch.export` 与 TorchScript 四条路径的边界。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，无 GPU。GPU 路径以 Ch 07/20 的 `guided` 标注为准。

## 为什么需要这个？

只写模型时，`y = x + 1.0` 看起来是一行 Python。排查运行时问题时，这一行至少跨着四个可出错的边界：

- Python 层：`__add__`、`__torch_function__`、`torch.add` 的绑定；
- C++ 运行时：`TensorImpl`、`StorageImpl`、autograd 包装；
- 调度器：选择哪个重载、哪个 dispatch key、哪个后端；
- kernel：ATen native CPU、oneDNN/MKLDNN、CUDA，或者编译后的融合 kernel。

如果把这几层混成「Python 调了一个 C++ 函数」，就会问错问题：为什么 `torch.compile` 之后多了一个图？为什么 CUDA 和 CPU 的输出偶尔最后几位不同？为什么 `torch.ops.aten` 能调用，却不该写进业务代码？为什么一个 `Tensor.item()` 会让编译图断开？这些问题都不在 API 名称里，而在层次边界上。

历史背景也解释了这套形状。早期深度学习框架常把计算先定义成静态数据流图，再交给运行时执行；这便于全局优化，但动态控制流、调试和 Python 生态集成都要绕路。PyTorch 选择「定义即运行」（define-by-run）的急切执行（eager execution）模型，把 Python 程序本身当成模型，反向传播则在执行时动态记录。代价是每个 op 都要穿过 Python 与调度器；为了守住性能，PyTorch 把张量数据结构和算子放进 C++ 核心，把 Python 保留为薄前端。后来加入的 `torch.compile` 与 `torch.export` 不是推翻这条路径，而是在 eager 语义之上补图捕获与编译能力。

因此，这一章不背 API，只建立一张地图：以后再看到任何 PyTorch 异常、性能数字或编译日志，都能先把问题放回某一层。

## 先建立直觉

把一次 `x + 1.0` 想成一张「取餐单」：

```
Python 代码            x + 1.0
                         │  __add__ / torch.add
                         ▼
Layer 1  Python 表面    torch.Tensor / torch.__init__ / torch._C 绑定
                         │  把 Python 对象和参数交给 C++
                         ▼
Layer 2  C++ 运行时     autograd 包装 ──► Dispatcher
                         │                  │ schema + dispatch key
                         │                  ▼
                         │           选 CPU / MkldnnCPU / CUDA / Meta ...
                         ▼
Layer 3  backend kernel aten/src/ATen/native/...（CPU / oneDNN / CUDA）
                         │  写入输出 Storage
                         ▼
返回新的 Python Tensor（内部指向 TensorImpl + StorageImpl，可能带 grad_fn）
```

这个类比有一个限制：真实边界不是三个独立进程，也没有序列化开销。`Tensor` 对象、C++ 对象和 Python 属性在同一个进程里共享状态；`torch.Tensor` 只是 C++ 张量的 Python 包装（wrapper），数据本身在 C++ 的 `TensorImpl` 和 `StorageImpl` 里。所谓「三层栈」是理解调用责任的模型，不是源码目录的严格分层。

对编译器/GPU 背景的读者，可以这样对应：

| PyTorch 概念 | 编译器/运行时类比 |
|---|---|
| Python 表面 | 前端语言与 API |
| Dispatcher | 重载解析、lowering 前的分发与多版本选择 |
| backend kernel | 后端代码生成结果或运行时库函数 |
| dispatch key | 按设备、语义和模式选择实现的分派标签 |
| `TensorImpl` / `StorageImpl` | 张量描述符 + 底层缓冲区 |

看懂这张图后，再读源码时就不会从第一行往下翻：先找入口，再找分派，最后找实现。

## 核心机制：三层栈如何接起来

### Layer 1：Python 表面只是入口

先看 Python 侧实际看到的对象。脚本 `ml/pytorch/code/01_01_python_surface.py`：

```python
import torch


def main() -> None:
    mro = " -> ".join(
        f"{cls.__module__}.{cls.__qualname__}" for cls in torch.Tensor.__mro__
    )
    print("Tensor MRO:", mro)
    print("torch.add:", type(torch.add).__name__, torch.add.__qualname__)
    print("Tensor.__add__:", torch.Tensor.__add__)

    x = torch.tensor([1.0, 2.0], requires_grad=True)
    y = x + 1.0
    print("x type:", type(x).__name__)
    print("isinstance TensorBase:", isinstance(x, torch._C.TensorBase))
    print("y values:", y.detach().tolist(), "grad_fn:", type(y.grad_fn).__name__)

    op = torch.ops.aten.add.Tensor
    print("op:", op, "class:", type(op).__name__)
    print("schema:", op._schema)
    print("dispatch keys:", torch._C._dispatch_keys(x))
    print("_C file:", torch._C.__file__.split("site-packages/")[-1])


if __name__ == "__main__":
    main()
```

运行：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/01_01_python_surface.py
```

本机实测输出：

```text
Tensor MRO: torch.Tensor -> torch._C.TensorBase -> builtins.object
torch.add: builtin_function_or_method _VariableFunctionsClass.add
Tensor.__add__: <method '__add__' of 'torch._C.TensorBase' objects>
x type: Tensor
isinstance TensorBase: True
y values: [2.0, 3.0] grad_fn: AddBackward0
op: aten.add.Tensor class: OpOverload
schema: aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
dispatch keys: DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)
_C file: torch/_C.cpython-314-x86_64-linux-gnu.so
```

逐项读：

- `torch.Tensor` 的 MRO 是 `torch.Tensor -> torch._C.TensorBase -> object`。`Tensor` 类没有在 Python 里保存业务数据，实际存储结构由 C 扩展提供。
- `torch.add` 是 `builtin_function_or_method`，`__qualname__` 为 `_VariableFunctionsClass.add`；`torch/__init__.py` 把 `torch._C._VariableFunctions` 中的函数导出到 `torch` 命名空间。`x + 1.0` 走的是 `TensorBase.__add__`，同样落在 C 扩展。
- `torch.ops.aten.add.Tensor` 是 `torch._ops.OpOverload`，不是普通 Python 函数。它带 schema：`aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor`。
- `torch._C` 是编译好的扩展模块（这里是 `torch/_C.cpython-314-x86_64-linux-gnu.so`）。Python 文件与 C++ 实现之间没有 Python 源码可以继续单步进入；需要到 `torch/_ops.py`、`torch/csrc/` 和 `c10/` 里找对应入口。
- `dispatch keys` 显示张量当前的 key set：`CPU`、`ADInplaceOrView`、`AutogradCPU`、`AutocastCPU`。它们描述「这个张量需要哪些语义」，不是「输出已经算什么」。Ch 02 会拆 key 的优先级和组合规则。

这里要划清一个边界：`torch.Tensor` 是 Python 对象，`torch._C.TensorBase` 是 C++ 绑定基类，`TensorImpl` 是 C++ 运行时对象。三者常被口语化地都叫 Tensor，但调试时要分清自己在说哪一层。

### Layer 2：C++ 运行时、autograd 与 Dispatcher

张量进入 C++ 后，有两个关键对象：

- `TensorImpl`：描述 size、stride、storage offset、dtype、device、layout、dispatch key set 和 autograd meta；
- `StorageImpl`：持有实际数据指针、字节数和分配器信息。

`TensorImpl` 通过 `StorageImpl` 间接持有内存，所以切片、转置或 `detach()` 可以共享同一块 storage，而 `clone()` 才会创建新存储。这是 Ch 03 和 Ch 06 的主题；这一章需要知道 Python 对象并不等于数据本身。

再来看看 `x + 1.0` 在调度器眼里是什么。`torch/_ops.py` 里的 `OpOverload.__call__` 会把实参交给 C++ 算子句柄；真正选择实现的是 Dispatcher。用 `torch._C._dispatch_dump("aten::add.Tensor")` 可以查看这个 overload 注册了哪些 key。脚本 `ml/pytorch/code/01_02_dispatch_trace.py`：

```python
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class LogMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        print(f"mode: {func} | {func._schema}")
        return func(*args, **kwargs)


def main() -> None:
    dump = torch._C._dispatch_dump("aten::add.Tensor")
    prefixes = (
        "name:",
        "schema:",
        "MkldnnCPU:",
        "CPU:",
        "Meta:",
        "Autograd[alias]:",
    )
    print("dispatch dump (selected):")
    for line in dump.splitlines():
        if line.startswith(prefixes):
            print(" ", line)

    x = torch.tensor([1.0, 2.0], requires_grad=True)
    print("x + 1.0:")
    with LogMode():
        y = x + 1.0
    print("  result:", y.detach().tolist(), "grad_fn:", type(y.grad_fn).__name__)

    print("torch.add(x, 1.0):")
    with LogMode():
        z = torch.add(x, 1.0)
    print("  result:", z.detach().tolist(), "grad_fn:", type(z.grad_fn).__name__)


if __name__ == "__main__":
    main()
```

运行：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/01_02_dispatch_trace.py
```

本机实测输出（节选）：

```text
dispatch dump (selected):
  name: aten::add.Tensor
  schema: aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  MkldnnCPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterMkldnnCPU_0.cpp:161 :: (Tensor _0, Tensor _1, Scalar _2) -> Tensor _0 [ boxed unboxed ]
  CPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCPU_0.cpp:1312 :: (Tensor _0, Tensor _1, Scalar _2) -> Tensor _0 [ boxed unboxed ]
  Meta: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterMeta_0.cpp:1134 :: (Tensor _0, Tensor _1, Scalar _2) -> Tensor _0 [ boxed unboxed ]
  Autograd[alias]: registered at /__w/pytorch/pytorch/torch/csrc/autograd/generated/VariableType_2.cpp:11000 :: (Tensor _0, Tensor _1, Scalar _2) -> Tensor _0 [ boxed unboxed ]
x + 1.0:
mode: aten.add.Tensor | aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  result: [2.0, 3.0] grad_fn: AddBackward0
torch.add(x, 1.0):
mode: aten.add.Tensor | aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  result: [2.0, 3.0] grad_fn: AddBackward0
```

这段输出同时验证了三件事：

1. **注册表不是执行路径。** `_dispatch_dump` 列出了 `MkldnnCPU`、`CPU`、`Meta`、`Autograd[alias]` 等实现。它们表示「这个 key 下有候选实现」，不代表本次调用会依次执行这些实现，也不代表本机普通 `add` 一定走 `MkldnnCPU`。真正选谁取决于张量的 key set 和 key 优先级，Ch 02 展开。
2. **`TorchDispatchMode` 看到的是 aten overload。** `x + 1.0` 和 `torch.add(x, 1.0)` 两种写法在调度器边界上都是 `aten.add.Tensor`。mode 里的 `func(*args, **kwargs)` 把操作继续 redispatch 给下一层，因此它既能观察，也能拦截或改写；它不自动统计 kernel 时间。
3. **autograd 是运行时的一部分。** `Autograd[alias]` 的注册项来自生成的 `VariableType` 代码；带有 `requires_grad=True` 的输入经过这条路径时，结果挂上 `AddBackward0`。反向图不是 Python 预先写好的静态结构，而是在前向执行时记录下来的。

### Layer 3：backend kernel 与返回对象

调度器选中的实现最终落在后端 kernel。以 `aten/src/ATen/native/` 为例：

- `aten/src/ATen/native/BinaryOps.cpp` 定义部分 native 入口与结构化实现；
- `aten/src/ATen/native/ufunc/add.h` 给出标量和向量化的 `add` 数学实现；
- `aten/src/ATen/native/cpu/` 放置按 CPU 指令集编译的 kernel；
- `aten/src/ATen/native/mkldnn/BinaryOps.cpp` 是可以接入 oneDNN/MKLDNN key 的另一条实现；
- CUDA 对应实现位于 `aten/src/ATen/native/cuda/`，本机 CPU-only build 无法实测，标 `guided`。

后端要处理的不只是「两个 float 相加」。它还要根据 `TensorIterator` 处理广播、dtype、stride 和输出分配。这就是为什么一个 `aten.add.Tensor` 可以覆盖不同 shape、不同 dtype、不同内存布局；也是为什么「Python 一行」不等于「一个 kernel 一行」。

kernel 写完成输出后，C++ 侧把它包装成新的 `TensorImpl`/`StorageImpl`，Python 绑定再返回一个 `torch.Tensor` 对象。如果这次调用需要梯度，返回对象还带 `grad_fn`。所以 `y = x + 1.0` 的 `y` 不是原地的 `x`，而是一个新的 Python 包装，指向新的输出存储和（可能的）反向节点。

## 底层机制：一次 `x + 1.0` 的运行时回放

把这章的主线压缩成一次可检查的回放：

```
1. Python: x + 1.0
   └─ TensorBase.__add__（C 扩展）
2. C++ 绑定/autograd
   ├─ 从 TensorImpl 读取 sizes / strides / device / dtype / dispatch keys
   └─ AutogradCPU 路径记录 AddBackward0（requires_grad=True 时）
3. Dispatcher
   ├─ 查 schema: aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1)
   ├─ 从 key set 选择最高优先级实现
   └─ redispatch / boxed 或 unboxed 调用
4. Backend kernel
   ├─ TensorIterator 处理广播与 dtype 提升
   ├─ CPU / MkldnnCPU / CUDA 等 kernel 写输出 Storage
   └─ 分配新的 TensorImpl（或复用 out 张量）
5. 返回 Python Tensor
   └─ 包装新的 TensorImpl/Storage；可能暴露 grad_fn
```

注意两个容易忽略的分叉：

- **`requires_grad=False` 时**，autograd 不会为这次操作建立可反传的节点；但 `dispatch keys` 仍可能包含 `AutogradCPU` 等语义 key。key 在张量上，是否记录图还受 grad mode 和其他条件影响，不能只看一个 key 的名字下结论。
- **调度器不等于后端选择**。`device` 只是 key 的一部分；同一个设备上还有 `ADInplaceOrView`、`AutogradCPU`、`AutocastCPU`、`MkldnnCPU` 等语义 key。Ch 02 会把「key 从哪里来、按什么顺序查、复合算子如何展开」讲清楚。

源码地图先记这几个入口：

| 位置（GitHub `v2.16.0` 或本机 wheel） | 看什么 |
|---|---|
| `torch/_tensor.py` | Python `Tensor` 类、`__torch_function__` 等表面逻辑 |
| `torch/__init__.py` | 把 `_C._VariableFunctions` 导出为 `torch.*` 函数 |
| `torch/_ops.py` | `OpOverload`、`OpOverloadPacket`、`torch.ops` |
| `torch/utils/_python_dispatch.py` | `TorchDispatchMode` 与 Python 调度模式 |
| `c10/core/TensorImpl.h`、`c10/core/StorageImpl.h` | 张量描述与底层存储 |
| `torch/csrc/autograd/variable.h`、`torch/csrc/autograd/engine.cpp` | autograd 元数据与反向引擎 |
| `aten/src/ATen/core/dispatch/Dispatcher.h` | C++ dispatcher |
| `aten/src/ATen/native/BinaryOps.cpp`、`aten/src/ATen/native/ufunc/add.h` | native 入口与 add 数学实现 |

## 四条路径：eager、`torch.compile`、`torch.export`、TorchScript

同样一个 `ScaleAdd`，在不同路径里停留在不同层。脚本 `ml/pytorch/code/01_03_execution_paths.py`：

```python
import tempfile
from pathlib import Path

import torch


class ScaleAdd(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2.0 + 1.0


def main() -> None:
    x = torch.tensor([1.0, 2.0, 3.0])
    model = ScaleAdd()

    eager = model(x)
    compiled = torch.compile(model)(x)
    print("eager:", eager.tolist())
    print("compiled:", compiled.tolist())
    print("equal:", torch.equal(eager, compiled))

    ep = torch.export.export(model, (x,))
    print("exported type:", type(ep).__name__)
    print("graph nodes:", [node.op for node in ep.graph.nodes])
    print(
        "call targets:",
        [str(node.target) for node in ep.graph.nodes if node.op == "call_function"],
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "scale_add.pt2"
        torch.export.save(ep, path)
        loaded = torch.export.load(path)
        print("reloaded type:", type(loaded).__name__)
        print("reloaded output:", loaded.module()(x).tolist())

    print(
        "jit trace/script exposed:",
        hasattr(torch.jit, "trace"),
        hasattr(torch.jit, "script"),
    )


if __name__ == "__main__":
    main()
```

运行：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/01_03_execution_paths.py
```

本机实测输出：

```text
eager: [3.0, 5.0, 7.0]
compiled: [3.0, 5.0, 7.0]
equal: True
exported type: ExportedProgram
graph nodes: ['placeholder', 'call_function', 'call_function', 'output']
call targets: ['aten.mul.Tensor', 'aten.add.Tensor']
reloaded type: ExportedProgram
reloaded output: [3.0, 5.0, 7.0]
jit trace/script exposed: False False
```

读法：

- **eager**：`model(x)` 立即执行 `mul`、`add` 两次调度与 kernel。Python 控制流天然可用，调试直接；代价是每个 op 都有 Python/调度开销，后端也无法跨 op 融合。
- **`torch.compile`**：第一次调用时 Dynamo 尝试捕获 Python 字节码，生成 FX 图，再交给后端（默认 Inductor）；调用仍从 Python 进入，编译后的函数可以在下一次调用时复用。适合训练/推理热路径，前提是图和 shape 假设稳定。
- **`torch.export`**：把模块捕获成 `ExportedProgram`，图里显式出现 `aten.mul.Tensor`、`aten.add.Tensor`。这个产物可以保存为 `.pt2` 再加载，也可以交给下游编译器或运行时；它不是「已经在 Python 外运行」的证明，而是可交付的中间表示。
- **TorchScript**：历史上承担脚本化、序列化和移动端部署；本机 `torch.jit` 存在，但 `torch.jit.trace`、`torch.jit.script` 两个属性都没有暴露（输出 `False False`）。Python 3.14 环境下不宜再以 TorchScript 作为新项目入口；源码里也标有 deprecated / Python 3.14+ 不支持提示。新代码转向 `torch.compile` 与 `torch.export`。

### `torch.compile` 什么时候会退回 eager

`torch.compile` 不是把整个 Python 程序变成静态图。遇到 Dynamo 无法捕获的 Python 语义时，它会插入 graph break，把图分成多段，图与图之间回到 eager。看一个数据相关分支。脚本 `ml/pytorch/code/01_04_graph_boundary.py`：

```python
import contextlib
import io

import torch


class DataBranch(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.sum().item() > 0:
            return x + 1.0
        return x - 1.0


def main() -> None:
    x = torch.tensor([-1.0, 2.0])
    model = DataBranch()

    with contextlib.redirect_stderr(io.StringIO()):
        explanation = torch._dynamo.explain(model)(x)
    print("eager:", model(x).tolist())
    print("explain graphs:", explanation.graph_count)
    print("explain graph breaks:", explanation.graph_break_count)
    print("break reason:", explanation.break_reasons[0].reason.splitlines()[0])

    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            torch.export.export(model, (x,))
    except Exception as exc:
        first_line = str(exc).splitlines()[0] if str(exc) else ""
        print("export error:", type(exc).__name__)
        print("export message:", first_line)


if __name__ == "__main__":
    main()
```

运行：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/01_04_graph_boundary.py
```

本机实测输出：

```text
eager: [0.0, 3.0]
explain graphs: 2
explain graph breaks: 1
break reason: Unsupported Tensor.item() call with capture_scalar_outputs=False
export error: GuardOnDataDependentSymNode
export message: Could not guard on data-dependent expression zuf0 > 0.0 (unhinted: zuf0 > 0.0).
```

脚本把 Dynamo 的 stderr 日志和 export 的内部打印重定向掉了，只留结构化摘要；去掉 `redirect_stderr` 可以看到完整 graph break 报告。结论很具体：`x.sum().item()` 把张量值带回 Python，Dynamo 默认没有捕获这个标量输出，于是分成 2 段图；`torch.export` 更严格，不能为一个数据相关的 Python `if` 建立静态 guard，于是抛出 `GuardOnDataDependentSymNode`。可以设置 `torch._dynamo.config.capture_scalar_outputs = True` 让 compile 捕获标量，但 export 仍需要把条件表达成符号化的控制流或拆成多个可导出的函数。

## 对比与取舍

| 路径 | 图在哪里形成 | 谁执行 | 典型用途 | 主要边界 |
|---|---|---|---|---|
| Eager | 不形成显式图 | Python → dispatcher → kernel | 调试、动态控制流、研究原型 | 逐 op 开销；跨 op 融合能力有限 |
| `torch.compile` | 首次调用捕获 FX 图 | 后端编译后的代码，由 Python 调用 | 训练/推理热路径加速 | graph break、重编译、guard 维护成本 |
| `torch.export` | 捕获为 `ExportedProgram` | 下游运行时/编译器消费 | AOT 编译、跨框架互操作、部署 | 数据相关控制流、动态 shape 约束、算子覆盖 |
| TorchScript | script/trace 成 ScriptModule | TorchScript JIT | 旧项目与历史部署 | 已弃用；本机 Python 3.14 不暴露入口 |

「编译后在 Python 外运行」是第四条路径的延续，不是 `torch.compile` 的默认行为：`torch.compile` 仍在 Python 进程里被调用；要走 Python 外的运行时，需要 `torch.export` 产出图，再交给 AOTInductor、ExecuTorch 或其它后端。本机实测了导出与重新加载；真正脱离 Python 的 AOT 运行需要额外工具链或设备，标 `guided`，在 Ch 27/28 展开。

## 踩雷集锦

1. **把 Python 方法、aten op、kernel 当成一一对应。** `x + 1.0`、`torch.add(x, 1.0)`、`torch.ops.aten.add.Tensor` 在某一层可以落到同一个 op；但同一个 op 可能有多个 overload（Tensor/Scalar），一个复合算子还可能展开成多个底层 op，编译后又可能融合成不同 kernel。定位问题时先问「我在哪一层看」。

2. **以为 `torch.compile` 会改变数值语义，或会无条件捕获整段 Python。** `torch.compile` 以保持 eager 语义为目标，但浮点归约顺序、后端实现和精度设置仍可能让最后几位不同；同时 graph break 会让一部分代码退回 eager。用 `torch._dynamo.explain` 看分段，用数值断言验证边界，不要用「编译过」代替测试。

3. **把 `torch.ops.aten` 当公共稳定 API。** 本课用 `torch.ops.aten.add.Tensor` 观察 schema 和 dispatch，这是很好的诊断工具；业务代码应优先使用公开的 `torch.*` API。需要自定义算子时用 `torch.library` 等正式扩展接口（Ch 23），并固定 PyTorch 版本做回归测试。

4. **把 `_dispatch_dump` 里的路径当成 wheel 里的源码。** 输出里的 `/__w/pytorch/pytorch/build/aten/src/ATen/RegisterCPU_0.cpp` 是构建机路径；wheel 里是编译后的 `.so`，不是完整 C++ 源码和生成文件。查实现要到 GitHub 的 `v2.16.0` tag 或源码树，别在 site-packages 里找不存在的生成文件。

5. **继续把 TorchScript 当默认部署方案。** 本机 `hasattr(torch.jit, "trace")` 与 `hasattr(torch.jit, "script")` 都是 `False`；源码也标注 Python 3.14+ 不支持。新项目用 `torch.compile` / `torch.export`，遇到旧 TorchScript 代码先确认迁移路径。

6. **用 `TorchDispatchMode` 当性能分析器。** 它观察的是调度层调用，不包含每个 kernel 的设备执行时间，还会引入 Python 回调开销。要看时间线用 `torch.profiler`（Ch 29）；要理解分派路径用 `TorchDispatchMode` 和 `_dispatch_dump`（Ch 02）。

## 进阶：再往深一层

### 从 key set 看 dispatcher 的输入

本机 `torch._C._dispatch_keys(torch.tensor([1.0], requires_grad=True))` 返回 `DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)`；换成 `torch.empty(2, device="meta")` 则返回 `DispatchKeySet(Meta, ADInplaceOrView, AutogradMeta)`。key set 里既有设备（`CPU`/`Meta`），也有语义（`Autograd...`、`ADInplaceOrView`）。Ch 02 会解释为什么 Autograd 包装可以多一次 redispatch、`CompositeImplicitAutograd` 为什么不走普通 backend key、Python dispatch mode 又挂在哪个优先级。这里先记住：`_dispatch_keys(tensor)` 看到的是调度器拿来查表的输入，不是 kernel 执行结果。

### 从 Python 到 C++ 源码的阅读顺序

读源码时按调用方向前进，比从目录树随机翻高效：

1. 在 `torch/_tensor.py` 找 Python 方法或 `__torch_function__`；
2. 在 `torch/_ops.py` 找 `OpOverload.__call__` 和 schema；
3. 在 `aten/src/ATen/native/` 找同名 native 实现；
4. 搜索 `DECLARE_DISPATCH` / `DEFINE_DISPATCH` / `REGISTER_DISPATCH`，看后端注册；
5. 遇到 `TensorImpl` 字段再跳 `c10/core/TensorImpl.h`，不要一开始就陷入模板。

本机 wheel 路径可以由 `torch.__file__` 定位；C++ 源码和生成前文件要用 GitHub `v2.16.0` tag 对照。记住 `_dispatch_dump` 里的生成文件路径是构建产物，未必存在于源码树。

### 为什么「编译后在 Python 外运行」不能只看 `torch.export`

`ExportedProgram` 只描述计算图和输入约束，还没有决定由哪个运行时执行。`torch.export.save` 生成 `.pt2` 后，下游可以选择 AOTInductor（把图编译成可加载的原生代码）、ExecuTorch（移动端运行时）或其它后端。每个后端都有自己的算子覆盖和内存约定，所以「导出成功」不等于「任意运行时都能跑」。Ch 27 会按目标运行时逐段验证；本机没有 GPU 与移动端工具链，这部分不会伪造执行输出。

## 动手练习

1. 运行 4 个 `01_*.py` 脚本，把每个输出和正文对比；特别确认 `torch.add`、`aten.add.Tensor`、`TorchDispatchMode` 三行分别属于哪一层。
2. 修改 `01_02_dispatch_trace.py`，让 `torch.add(x, 1.0, alpha=2.0)` 经过 `LogMode`。记录 schema 中 `alpha` 的位置和结果值，再解释为什么 `x + 1.0` 和 `torch.add(x, 1.0)` 在调度器层是同名 op。
3. 在 `01_04_graph_boundary.py` 中加入 `torch._dynamo.config.capture_scalar_outputs = True`，重新运行 `explain`。观察 graph break 数量如何变化，并确认 `torch.export` 仍会因为数据相关 guard 失败。
4. 用 `torch._C._dispatch_keys` 比较 `torch.tensor([1.0])`、`torch.empty(1, device="meta")` 和一个 CPU `int64` 张量；把不同的 key 抄下来，猜测 Ch 02 中哪些 key 会影响实现选择。
5. 故意把 `LogMode.__torch_dispatch__` 里的 `return func(*args, **kwargs)` 改成 `return args[0]`，观察结果类型和后续操作；然后改回。这个练习用来验证 mode 确实在调度层拦截，不是在 kernel 之后。

## 本章重点整理

- PyTorch 的 `Tensor` 是 Python wrapper，真实描述和存储在 C++ 的 `TensorImpl` 与 `StorageImpl` 中。
- 一次普通调用经过三层：Python 表面 → C++ 绑定/autograd/dispatcher → backend kernel；`_C` 是编译扩展，是 Python 与 C++ 的边界。
- `aten.add.Tensor` 是 dispatcher 看到的算子 overload；`torch.add` 和 `x + 1.0` 是 Python 表面的入口，不等价于具体 kernel。
- dispatch key 同时编入设备和语义（如 `CPU`、`Meta`、`AutogradCPU`、`AutocastCPU`）；注册表里有某个 key 不等于本次一定走它。
- eager 逐 op 分派；`torch.compile` 在图捕获后仍由 Python 调用；`torch.export` 产出可交付的 `ExportedProgram`；TorchScript 是历史路径。
- graph break 是 compile 的正常边界，数据相关 `.item()` 会让 export 报 `GuardOnDataDependentSymNode`；需要设计可捕获的计算或显式处理控制流。
- 诊断分派路径用 `_dispatch_dump`、`_dispatch_keys`、`TorchDispatchMode`；性能分析用 profiler，不用 mode 的调用次数冒充耗时。

## 自我检核

- [ ] 不看笔记，画出 `x + 1.0` 从 `TensorBase.__add__` 到 backend kernel 的 4 个节点，并标出哪些对象在 C++ 侧。
- [ ] 解释为什么 `torch.add`、`aten.add.Tensor` 和 CPU kernel 不能简单画等号；至少举出一个「同名 op 对应多个实现」的线索。
- [ ] 说清 `_dispatch_dump` 的注册表与 `_dispatch_keys(tensor)` 的 key set 各自回答什么问题，为什么两者都不等于「执行时间」。
- [ ] 区分 `torch.compile` 与 `torch.export`：谁仍然从 Python 调用？谁产出 `ExportedProgram`？谁可能被下游运行时消费？
- [ ] 遇到 `Tensor.item()` 的 graph break 和 export 失败，能说出原因、一个修改方向，以及为什么「编译通过」不能替代数值验证。
- [ ] 能说明什么时候不该用 `TorchDispatchMode` 做性能结论，以及 TorchScript 在本机环境中的状态。

## 延伸阅读

- **[PyTorch Internals](https://blog.ezyang.com/2019/05/pytorch-internals/)** — Edward Yang（2019）
  - **读哪里**：从 Tensor 开始，读到 `TensorImpl`、Storage 和 dispatcher 相关段落。
  - **能学到什么 / 关联**：把本章的「Python wrapper → C++ 对象」具体化，理解 view、storage offset 和 stride；Ch 03/06 的内存布局都建立在这篇的对象图上。

- **[PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703)** — Paszke et al., NeurIPS 2019
  - **读哪里**：Section 3（Design principles）、4.1 节（模型就是 Python 程序）、5.1（An efficient C++ core）。
  - **能学到什么 / 关联**：为什么 PyTorch 把 Python 当成模型描述语言，却把张量和算子放进 C++ 核心，以及「三层栈」的历史取舍；Section 6 的 benchmark 表格可以后读。

- **[torch.compiler — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/torch.compiler.html)**
  - **读哪里**：开头的 overview、TorchDynamo / TorchInductor / AOT Autograd 分工，以及链接到的 torch.compile programming model。
  - **能学到什么 / 关联**：`torch.compile` 的捕获与后端接口，以及图为什么会被分段；本章只建立地图，Ch 22 会拆 Dynamo、AOTAutograd 与 Inductor 的接缝。

- **[torch.export — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/export.html)**
  - **读哪里**：export 的工作流、导出输入约束，以及数据相关控制流和动态 shape 的限制。
  - **能学到什么 / 关联**：`ExportedProgram` 与 `torch.compile` 的职责差异，以及 export 为什么更像可交付的中间表示；对应 Ch 27 的导出与互操作。

- **[PyTorch v2.16.0 — `aten/src/ATen/native/`](https://github.com/pytorch/pytorch/tree/v2.16.0/aten/src/ATen/native)**
  - **读哪里**：`BinaryOps.cpp`、`BinaryOps.h`、`ufunc/add.h`、`mkldnn/BinaryOps.cpp` 和 `cpu/README.md`。
  - **能学到什么 / 关联**：native 入口如何调用 dispatch stub、后端如何注册、向量化 kernel 为什么有 CPU capability 变体；把 dispatcher 表项落到真实源码，读前先熟 Ch 02。

下一章把本章只点到为止的 Dispatcher 展开：dispatch key 从哪里来、注册表如何建立、复合算子怎样 redispatch。

→ [Ch 02 Dispatcher 与算子注册](./02-dispatcher-and-operator-registration.md)
