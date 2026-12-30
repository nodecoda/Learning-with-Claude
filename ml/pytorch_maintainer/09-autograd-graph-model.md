# Ch 09 — Autograd 图模型

> **目标**：把 `grad_fn`、Node、Edge、SavedVariable、version counter 与图的生命周期放在同一张图里理解；能从 Python 侧看到的节点和保存张量，回到 C++ 的 `Edge`/`Node`/`SavedVariable` 实现，并能解释 `retain_graph`、in-place 修改和第二遍 backward 的错误。
> **环境/基线**：源码依据为 `/data/pytorch`（`2.17.0a0`，HEAD `fd9446a5b80`，2026-12-22）；行为输出来自 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665`，无 GPU）。源码行号按 `/data/pytorch` 核对，运行输出明确来自 wheel 2.16。
> **前置**：[Ch 07](./07-tensor-tensorimpl-and-python-bridge.md)、[Ch 08](./08-operator-registration-and-custom-ops.md)。

## 9.1 为什么维护者关心

Autograd 的 bug 往往不是“公式少了一个系数”，而是图的连接、版本计数或生命周期出了偏差：

- 一个 in-place 修改没有 bump version，SavedVariable 在 backward 时解包到被改写的数据；
- 一个 custom op 把内部节点暴露出来或错误复用 leaf 的 `grad_accumulator`，导致梯度重复累加或断图；
- `retain_graph` 的语义被写反，第一遍 backward 释放了 SavedVariable，第二遍触发隐藏错误；
- 一个 view/in-place 操作没有正确建立 `DifferentiableViewMeta`，导致输出的 `grad_fn` 指向过期节点；
- 自定义 backward 或 hook 修改了不该修改的输入，造成 SavedVariable 与正向值不一致。

要定位这些问题，必须能回答四个具体问题：

1. 这个 Tensor 的 `grad_fn` 是哪个 `Node`？它指向哪些上游输入 `Edge`？
2. 每个 `Edge` 的 `input_nr` 为什么是这个值？fan-out 到同一 leaf 时谁负责求和？
3. 反向计算需要的前向值保存在哪里？它保存的是原始 Tensor、`tensor_data()` 还是 pack hook 的结果？
4. 什么时候这些保存值会被释放？第二遍 backward 为什么失败？

本章先把前三问的静态模型建立起来；动态的 `GraphTask`、ReadyQueue 和 worker 调度留给 [Ch 10](./10-autograd-engine.md)。

## 9.2 先建立直觉

先画一个最小计算图：

```text
x (leaf, requires_grad=True)
   │  x * 2
   ▼
MulBackward0 ──saved x──┐
   │                    │
   │  + 1               │
   ▼                    │
AddBackward0            │
   │  relu              │
   ▼                    │
ReluBackward0 ──saved y─┤
   │                    │
   │  sum               │
   ▼                    │
SumBackward0            │
                        │
backward() 从 SumBackward0 出发，沿 next_edges 反向走：
SumBackward0 → ReluBackward0 → AddBackward0 → MulBackward0
                                                 │
                                                 ▼
                                          AccumulateGrad (leaf)
```

更准确地说，PyTorch 的图不是“Tensor 节点 + 算子节点”的显式计算图，而是：

- **`Node`**：反向函数，也就是 `grad_fn`。`Node` 有 `next_edges_`，每条 `Edge` 指向一个上游 `Node` 以及该上游的输出槽位 `input_nr`。
- **`Edge`**：写作 `(function, input_nr)`。它回答“当我这个反向节点需要第 i 个输入的梯度时，应该把结果送给哪个上游 Node 的哪个输入槽”。
- **`SavedVariable`**：挂在 `Node` 上的前向数据。反向需要前向值时，它负责保存、版本检查、hook 与释放。
- **`AccumulateGrad`**：leaf 的汇聚节点。它没有 `grad_fn`，而是每个 leaf 一个 accumulator，把多条路径送来的梯度累加到 `.grad`。

在 Python 里看到的 `y.grad_fn` 是 `PyNode` 包装后的对象（`torch/csrc/autograd/python_function.h:33`），底层仍然是 C++ `Node`。`Tensor.grad_fn` 属性由 `torch/csrc/autograd/python_variable.cpp:2787` 的 `THPVariable_get_grad_fn` 返回；它通过 `functionToPyObject(var.grad_fn())` 把 C++ Node 包装成 Python 对象。

## 9.3 Node 与 Edge：图的两个基本类型

### 9.3.1 `Edge`：指向哪个 Node 的哪个输入

`torch/csrc/autograd/edge.h:14` 的 `Edge` 只有两个字段：

```cpp
struct Edge {
  c10::intrusive_ptr<Node> function;
  uint32_t input_nr;
};
```

- `function` 是目标上游节点；
- `input_nr` 是该节点接收梯度的输入槽编号（从 0 开始）；
- 一个 `Edge` 不是 Tensor，也不持有梯度值；它只描述反向传播的拓扑连接。

为什么 `input_nr` 重要？考虑 `add(a, b)`：`AddBackward0` 有两个输入槽，但 `add` 的 backward 是把上游梯度分别送给 `a` 对应的 Edge 和 `b` 对应的 Edge。对 multi-output 算子，一个 `Node` 也可能有多个输出槽 `output_nr`，`Edge` 的 `input_nr` 避免把“节点的第几个输出”和“节点的第几个输入”混为一谈。

`Edge` 的前向声明位于 `torch/csrc/autograd/node.h:30`，真正的 `struct Node` 在 `torch/csrc/autograd/node.h:126`；前一区域还声明了 `FunctionPostHook`、`FunctionPreHook`、`SavedVariable`。`Node` 通过 `next_edges_` 保存上游连接：

- `next_edge(i)` 返回第 i 个输出对应的 Edge；
- `next_edges()` 返回整个 `edge_list`；
- `add_next_edge()` / `set_next_edge()` 在构图时写入，并更新 `topological_nr`（`torch/csrc/autograd/node.h:304`）；
- `num_outputs()` 等于 `next_edges_.size()`（`torch/csrc/autograd/node.h:348`）。

`Node` 的核心接口是 `operator()`（`torch/csrc/autograd/node.h:172`）：它接收一组输入梯度，调用子类实现的 `apply()`，返回输出梯度列表。`apply()` 是虚函数，`MulBackward0`、`ReluBackward0`、`PyNode` 等各自实现自己的反向公式。

### 9.3.2 从 `04_autograd.txt` 看真实连接

仓库中的 `ml/pytorch_maintainer/code/04_probe_autograd.py` 构造了 `(x * 2 + 1).relu()`，并把 `saved_tensors_hooks` 与 Python 侧 `grad_fn` 打出来。实际输出在 `.scratch/pytorch_maintainer_outputs/04_autograd.txt`：

```text
x version: 0 is_leaf: True requires_grad: True
y.grad_fn: ReluBackward0
y.grad_fn.next_functions: [('AddBackward0', 0)]
saved during forward: [((2,), 0, True)]
z.grad_fn: SumBackward0
x.grad after backward: tensor([0., 2.])
grad_fn after backward: <ReluBackward0 object at 0x741778bbc070>
x2 version before add_: 0
leaf in-place error: a leaf Variable that requires grad is being used in an in-place operation.
x2 version after no_grad add_: 1
```

逐行解释：

- `x` 是 leaf，`version = 0`，`requires_grad = True`。leaf 没有 `grad_fn`，但拥有（或可懒创建）`grad_accumulator`。
- `y.grad_fn` 是 `ReluBackward0`。它表示 `y` 由 `relu` 产生，`relu` 的反向节点是 `ReluBackward0`。
- `y.grad_fn.next_functions` 是 `[('AddBackward0', 0)]`：`relu` 只有一个输入，`Edge` 指向 `add` 的 `AddBackward0`，`input_nr = 0`。
- `saved during forward` 是 `saved_tensors_hooks` 的 `pack` 记录：这里保存的是 `ReluBackward0._saved_result`（shape `(2,)`、version `0`、`requires_grad=True`）。`x * 2` 的 `MulBackward0` 对乘标量不需要保存 `x`（`_saved_self` 为 `None`），所以列表中只有一条；`pack` 看到的正是进入 SavedVariable 的那次保存。
- `z.grad_fn` 是 `SumBackward0`，说明 `sum` 也在反向图中占了真实节点，而不是被 Python 侧特殊跳过。
- `x.grad after backward` 为 `[0., 2.]`：输入 `x = [-1, 2]`，经过 `x*2+1` 变成 `[-1, 5]`，`relu` 后 `[0, 5]`，`sum` 对 `relu` 的梯度在正区间为 1，再乘 `x*2` 的 2，得到 `x` 的梯度 `[0, 2]`。
- `grad_fn after backward` 仍然打印出 `ReluBackward0` 对象：图结构本身不会在 backward 后自动从 Tensor 上消失，释放的是节点持有的 SavedVariable 数据（下一节验证）。
- 对 leaf 直接 `x2.add_(1)` 会报错，因为 leaf 的 in-place 操作会破坏 autograd 依赖；`torch.no_grad()` 下执行 `x2.add_(1)` 成功，但 `_version` 从 0 变成 1，解决“允许改写但反向必须发现”的矛盾靠的就是 version counter。

### 9.3.3 fan-out：同一个 leaf 被多条路径使用

把图改成 `a * a + a`，其中 `a` 是 leaf：

```python
import torch

a = torch.tensor([2.0], requires_grad=True)
b = a * a
c = b + a
print("b.grad_fn:", type(b.grad_fn).__name__)
print("b.next_functions:", [
    (type(n).__name__ if n else None, i) for n, i in b.grad_fn.next_functions
])
print("c.grad_fn:", type(c.grad_fn).__name__)
print("c.next_functions:", [
    (type(n).__name__ if n else None, i) for n, i in c.grad_fn.next_functions
])
c.sum().backward()
print("a.grad:", a.grad)
```

本机输出：

```text
b.grad_fn: MulBackward0
b.next_functions: [('AccumulateGrad', 0), ('AccumulateGrad', 0)]
c.grad_fn: AddBackward0
c.next_functions: [('MulBackward0', 0), ('AccumulateGrad', 0)]
a.grad: tensor([5.])
```

`b = a * a` 的两个输入都是 `a`，因此 `b.next_functions` 出现两个 `AccumulateGrad`（两个输入槽都指向 leaf 的同一个 accumulator）。`c = b + a` 则把 `MulBackward0` 与 `AccumulateGrad` 作为两个上游。反向时：

```text
dL/da = dL/db * (2a) + dL/da (来自 +a) = 2*2 + 1 = 5
```

两个梯度值不是直接相加后写个普通 Tensor，而是由引擎通过 `InputBuffer` 在 `AccumulateGrad` 的输入槽上相加（Ch 10 会看到 `InputBuffer::add` 的源码）。这也解释了为什么 leaf 需要 `grad_accumulator`：如果直接把两条路径都写成同一个 `grad_fn` 的普通输出，图就无法表示“先求和再进入 leaf”。

## 9.4 SavedVariable：前向保存什么，何时检查

### 9.4.1 SavedVariable 保存的内容

`torch/csrc/autograd/saved_variable.h:82` 的注释说明，`SavedVariable` 内部可能保存：

1. 原始 `Variable`；
2. 或者它的 `tensor_data()`（非 leaf 中间值会拆出 data 和 metadata，避免与创建它的 `grad_fn` 形成引用环）；
3. 或者 `pack_hook` 返回的结果（启用 `saved_tensors_hooks` 时）。

构造函数在 `torch/csrc/autograd/saved_variable.cpp:47` 记录了 `saved_version_ = variable._version()`、`is_leaf_`、`is_output_`、`is_inplace_on_view_`。如果变量是 leaf 或不是当前正在构造的 Node 的输出，它可以安全保存原始变量；否则（`!is_output || is_leaf_` 不成立）会保存 metadata 与 `tensor_data()`，并可能在需要时把 `grad_fn`/`grad_accumulator` 放入 `SavedVariable`，以便反向重建。

为什么不能把所有情况都简单保存原始 Tensor？因为中间 Tensor 的 `grad_fn` 可能反过来持有这个 SavedVariable，形成 Python/C++ 引用环；源码在 `torch/csrc/autograd/saved_variable.cpp:68` 的注释中明确解释了 leaf 与非输出的特例。维护者改 `SavedVariable` 时必须同时考虑：

- 是否引入环；
- 是否能在 in-place/view 场景下恢复正确的 metadata；
- pack/unpack hook 是否改变 version；
- 是否保留 forward AD 的 `fw_grad_`。

### 9.4.2 version counter：in-place 的检测合同

Autograd 的 version counter 是 TensorImpl 上的版本号。`Variable` 的 in-place 操作会调用 `bump_version`（`torch/csrc/autograd/variable.cpp:381`）；SavedVariable 在构造时记下 `saved_version_`，在反向 unpack 时检查当前版本。`torch/csrc/autograd/saved_variable.cpp:166` 是这个检查的核心：

```cpp
auto current_version = impl::version_counter(data_).current_version();

if (saved_version_ != current_version) {
  ...
  TORCH_CHECK(false, std::move(message).str());
}
```

实际触发（本机 wheel 2.16）：

```python
import torch

a = torch.tensor([2.0], requires_grad=True)
b = a * a
with torch.no_grad():
    a.add_(1)
try:
    b.sum().backward()
except Exception as exc:
    print(type(exc).__name__ + ":", str(exc).splitlines()[0])
```

输出：

```text
RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [1]] is at version 1; expected version 0 instead. Hint: enable anomaly detection to find the operation that failed to compute its gradient, with torch.autograd.set_detect_anomaly(True, check_nan=False).
```

这段错误信息来自 `torch/csrc/autograd/saved_variable.cpp:168-195`。它做的事情不是“在 backward 前扫描一遍所有 in-place 操作”，而是**在反向真正解包某个 SavedVariable 时才比较版本**。因此：

- 不是所有 in-place 都会立即报错；如果该 SavedVariable 没有被反向用到，可能不会触发；
- 如果用户用 `saved_tensors_hooks` 提供了 `pack_hook`，版本跟踪逻辑改变（`torch/csrc/autograd/saved_variable.cpp:163` 注释：有 hooks 时无法通过 hook 追踪版本），解包时不会走同一个 `saved_version_` 检查；
- `no_grad` 不会阻止 version bump；它只阻止构建新图；
- anomaly detection 只是在报错里补充前向栈，不改变版本检查本身。

这也是自定义 `autograd.Function` 的常见坑：在 `forward` 中保存输入后，backward 前又在 no-grad 下修改了它；正确做法是保存副本，或者明确重算，不能依赖“反正 backward 会报错”。更严重的是，如果错误地保存了 `tensor_data()` 且绕过 SavedVariable，autograd 没有机会发现版本变化，维护者通常不会接受这种绕过。

### 9.4.3 自定义 `autograd.Function` 也落到同一模型

Python 的 `torch.autograd.Function` 不是另一套图模型：`apply` 会创建一个 `PyNode`（`torch/csrc/autograd/python_function.h:33`）作为 `grad_fn`，`save_for_backward` 的数据进入 SavedVariable，`backward` 在引擎调度到该节点时执行。用 `x * x` 验证：

```python
import torch

class ScaleSquare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * x

    @staticmethod
    def backward(ctx, grad_out):
        x, = ctx.saved_tensors
        return grad_out * 2 * x

x = torch.tensor([2.0, -3.0], requires_grad=True)
y = ScaleSquare.apply(x)
print("y.grad_fn:", type(y.grad_fn).__name__)
print("next_functions:", [
    (type(n).__name__ if n else None, i) for n, i in y.grad_fn.next_functions
])
print("saved:", y.grad_fn.saved_tensors)
y.sum().backward()
print("x.grad:", x.grad)
try:
    print(y.grad_fn.saved_tensors)
except Exception as exc:
    print("saved after backward:", type(exc).__name__ + ":", str(exc).splitlines()[0])
```

本机输出：

```text
y.grad_fn: ScaleSquareBackward
next_functions: [('AccumulateGrad', 0)]
saved: (tensor([ 2., -3.], requires_grad=True),)
x.grad: tensor([ 4., -6.])
saved after backward: RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the graph a second time or if you need to access saved tensors after calling backward.
```

这里 `ScaleSquareBackward` 是 `BackwardCFunction` 的 Python 子类，背后由 `PyNode` 持有；它的 `next_functions` 直接指向 leaf `x` 的 `AccumulateGrad`，因为自定义节点只有一个输入。`saved` 中的 Tensor 来自 `save_for_backward`，默认 backward 后和 C++ 内置节点一样被释放；如果自定义 backward 需要跨多次 backward 复用数据，也必须显式 `retain_graph=True`，或在前向保存副本/重算。

## 9.5 图的生命周期：释放、保留与重建

### 9.5.1 默认 backward 会释放 SavedVariable

`SavedVariable::reset_data()` 位于 `torch/csrc/autograd/saved_variable.cpp:113`，会清空 hooks、`grad_fn_` 与 `data_`。默认 `backward()` 的 `keep_graph=False`，引擎在调用每个 Node 后执行 `fn.release_variables()`；源码在 `torch/csrc/autograd/engine.cpp:1303` 附近：

```cpp
if (!graph_task->keep_graph_) {
  fn.release_variables();
}
```

用一个中间值 `b = a * a` 验证：

```python
import torch

a = torch.tensor([2.0], requires_grad=True)
b = a * a
print("before backward, saved_self:", b.grad_fn._saved_self)
b.sum().backward()
try:
    print("after backward, saved_self:", b.grad_fn._saved_self)
except Exception as exc:
    print("after backward saved_self error:", str(exc).splitlines()[0])
```

本机输出：

```text
before backward, saved_self: tensor([2.], requires_grad=True)
after backward saved_self error: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the graph a second time or if you need to access saved tensors after calling backward.
```

注意：`b.grad_fn` 对象仍然存在，所以 `b.grad_fn._saved_self` 能触发“属性访问”；但内部 SavedVariable 已经 `reset_data()`，于是抛出 `ERR_BACKWARD_TWICE`（`torch/csrc/autograd/saved_variable.cpp:289` 的常量）。第二遍 `b.sum().backward()` 也会触发同样的错误，因为 `MulBackward0` 需要的 `a` 已经释放。

### 9.5.2 `retain_graph=True` 保留 SavedVariable

```python
a3 = torch.tensor([2.0], requires_grad=True)
b3 = a3 * a3
b3.sum().backward(retain_graph=True)
print("after retain_graph, saved_self:", b3.grad_fn._saved_self)
b3.sum().backward()
print("a3.grad:", a3.grad)
```

本机输出：

```text
after retain_graph, saved_self: tensor([2.], requires_grad=True)
a3.grad: tensor([8.])
```

`retain_graph=True` 让第一次 backward 结束后 SavedVariable 仍可解包，第二次 backward 再次计算 `2a = 4`；默认 `AccumulateGrad` 把两次梯度累加为 `8`。这也解释了为什么 `retain_graph=True` 不是“重复计算同一个结果”：它保留图，但**梯度仍然累加到 leaf 的 `.grad`**；若只想取梯度而不污染 `.grad`，应使用 `torch.autograd.grad`。

### 9.5.3 图什么时候真正被回收？

- 输出 Tensor 的 `grad_fn` 持有 Node 的强引用；Node 的 `next_edges_` 持有上游 Node，SavedVariable 持有前向 Tensor/hook 数据；因此只要输出 Tensor 还活着，整个反向图通常仍可达。
- 默认 backward 释放 SavedVariable 后，图拓扑对象可能还在，但保存的大 Tensor 会被释放；如果输出 Tensor 被 Python 变量删除，Node 引用链才会被回收。
- `AccumulateGrad` 对 leaf 的引用关系经过特殊设计：Tensor 对 `grad_accumulator` 是弱引用，`AccumulateGrad` 在反向时通过 `grad_accumulator(variable)` 懒创建/获取；这避免 leaf Tensor 与 accumulator 之间形成永久环（`torch/csrc/autograd/variable.h:122` 的 API 注释与 `torch/csrc/autograd/functions/accumulate_grad.h:55` 的弱引用说明）。
- `create_graph=True` 会为反向过程继续构图；如果还调用 `backward(..., create_graph=True)` 并保留 `.grad`，可能制造参数与梯度之间的引用环，源码在 `torch/csrc/autograd/engine.cpp:1508` 给出警告，建议用 `autograd.grad` 并在必要时清空 `.grad`。这不是理论洁癖，长期训练/评估循环里确实会积累内存。

## 9.6 源码落点

按“从 Python 到 C++ 再到生命周期”的顺序读：

1. `torch/csrc/autograd/python_variable.cpp:2787` — `Tensor.grad_fn` 的 Python 属性；`:2793` 判空，`:2796` 调用 `functionToPyObject`。
2. `torch/csrc/autograd/edge.h:14` — `Edge` 的 `function` 与 `input_nr`。
3. `torch/csrc/autograd/node.h:30` — `Edge`/`Node` 的前向声明区；`:126` 是 `Node` 类定义；`:172` 的 `operator()`；`:204` 的输入元数据；`:302` 的 next_edges 接口。
4. `torch/csrc/autograd/variable.h:70` — Gradient Edges 文档（leaf 的 `grad_accumulator` vs 内部 Tensor 的 `grad_fn`）；`:84` 的 Versioning 文档；`:614` 讨论 view 的 grad_fn 与 version counter。
5. `torch/csrc/autograd/saved_variable.h:82` — SavedVariable 保存的三类数据；`torch/csrc/autograd/saved_variable.cpp:47` — 保存版本/leaf 标记；`:113` — `reset_data`；`:128` — `unpack`；`:166` — 版本比较；`:289` — `ERR_BACKWARD_TWICE`。
6. `torch/csrc/autograd/engine.cpp:1303` — `keep_graph_` 为假时释放变量；这是 Ch 09 与 Ch 10 的交界。
7. `torch/csrc/autograd/variable.cpp:381` — `bump_version`；`torch/csrc/autograd/functions/accumulate_grad.cpp:86` — `AccumulateGrad` 的 `sequence_nr = UINT64_MAX` 与 leaf 累加器。

## 9.7 Review / 贡献视角

**改动该放哪一层？**

- 修正某个算子的反向数学：优先看 `tools/autograd/derivatives.yaml` 或对应 `torch/csrc/autograd/FunctionsManual.cpp`；不要在图引擎里打补丁。
- 修正图连接/遍历：定位到 `Node::next_edges` 的构造处或 `torchgen` 生成的 backward 节点；不要改 `Edge` 的序列化布局。
- 修正 SavedVariable/版本检测：必须提供“旧代码失败、新代码通过”的负例；涉及 hooks 时还要覆盖 `saved_tensors_hooks`。
- 新增一个自定义 `autograd.Function`：优先检查 `setup_context`、`save_for_backward`、返回梯度数量、non-differentiable 标记；这些是 Python 侧问题，不应当改成 C++ Node。

**Reviewer 会问什么？**

- `grad_fn` 的连接和 `next_functions` 是否符合语义？fan-out、multi-output、view/in-place 是否覆盖？
- SavedVariable 是否保存了不必要的 Tensor，导致内存峰值或循环引用？
- 版本检查是否在正确的时机进行？`no_grad` 下的 in-place 是否仍能检测？
- `retain_graph` 与 `autograd.grad` 的差异是否写进测试？
- 修改是否影响 `SavedVariable` 的 `is_output`/`is_leaf`/`is_inplace_on_view` 分支？
- 是否需要更新 `test/test_autograd.py` 或 `test/test_custom_ops.py` 的回归用例？

## 9.8 踩雷集锦

- **错误直觉**：`grad_fn` 是 Tensor 的永久字段，backward 后仍能拿到所有前向值。  
  **正确认识**：`grad_fn` 对象可以继续存在，但默认 backward 会释放 SavedVariable；访问 `_saved_*` 或再次 backward 会抛出 `ERR_BACKWARD_TWICE`。需要保留时用 `retain_graph=True`，并承担额外内存。

- **错误直觉**：在 `torch.no_grad()` 下修改 Tensor 不会影响 autograd。  
  **正确认识**：`no_grad` 只关闭新图构建，in-place 仍然 bump version；SavedVariable 在反向解包时就会发现版本不匹配并报错。

- **错误直觉**：`x.grad_fn` 为 `None` 就表示这个 Tensor 不参与 autograd。  
  **正确认识**：leaf Tensor 的 `grad_fn` 是 `None`，但它有 `grad_accumulator`，反向梯度会汇总到 `.grad`；判断是否追踪要看 `requires_grad`、`is_leaf` 与图是否有输出。

- **错误直觉**：`retain_graph=True` 会重置 `.grad` 或返回独立副本。  
  **正确认识**：它只阻止 SavedVariable 释放；多次 backward 仍会累加 leaf 的 `.grad`，想拿独立梯度用 `torch.autograd.grad`。

- **错误直觉**：SavedVariable 只影响内存，不影响正确性。  
  **正确认识**：它同时承担版本检查、hook、in-place/view 重建和 forward AD metadata 保存；写错一个分支就可能得到错误梯度或内存泄漏。

## 9.9 进阶层

1. **View 与 in-place 的相互影响**：view Tensor 的 `DifferentiableViewMeta` 会跟踪 base 的版本号（`torch/csrc/autograd/variable.h:614`）。修改 base 后，旧 view 的 `grad_fn` 可能需要重建；这是 view/in-place 组合 bug 的根源。
2. **saved_tensors_hooks**：`pack_hook` 可以在前向把张量转成压缩/序列化形式，`unpack_hook` 在反向恢复；但 pack 过程中修改 Tensor 会被 `torch/csrc/autograd/saved_variable.cpp:250` 的 version 检查拒绝。调试 OOM 或跨设备 offload 时，这是首要观察点。
3. **forward AD**：SavedVariable 还会保存 `fw_grad_`（`torch/csrc/autograd/saved_variable.cpp:102`）；如果维护 forward-mode 相关 bug，必须同时检查 forward grad 是否在 unpack 时恢复。
4. **Compiled Autograd**：它把 `Node` 与 SavedVariable 的参数打包成可编译形式；Ch 17 会看到 `compiled_args`、`apply_with_saved` 等接口，但图模型仍然是本章的 Node/Edge/SavedVariable。

> **guided（设备与分布式）**：本章实测均在 CPU wheel 上完成。CUDA stream/event 对 SavedVariable 释放和 backward 同步的影响、以及分布式 autograd 对大图生命周期的扩展，需要对应硬件/构建环境；本段未实测，不伪造结果。

## 动手练习

1. 构造 `y = (x * 2 + 1).relu()`，打印 `y.grad_fn` 的 `next_functions` 链，标出每个 `input_nr`。
2. 对同一个 leaf 构造三条路径（例如 `a + a * a + a.detach()`），验证 `AccumulateGrad` 只收到前两条路径的梯度。
3. 用 `retain_graph=True` 连续 backward 两次，分别用 `backward()` 和 `autograd.grad` 比较 `.grad` 的行为。
4. 复现本章的版本错误，并改用 `clone()` 或重新计算输入，确认错误消失。
5. 在 `saved_tensors_hooks` 的 `pack` 中打印 `t._version`，观察默认 backward 与 `retain_graph=True` 的差别。

## 本章重点整理

- `Node` 是反向算子，`Edge = (Node, input_nr)` 把 Node 连接成反向图；`grad_fn` 是 Node 的 Python 包装。
- leaf 没有 `grad_fn`，但靠 `AccumulateGrad` 汇聚梯度；fan-in 要经过输入缓冲区和累加器。
- `SavedVariable` 保存前向值或 hook 结果；版本检查在反向 unpack 时发生，in-place 在 `no_grad` 下也会 bump version。
- 默认 backward 释放 SavedVariable；`retain_graph=True` 保留数据但不会阻止 `.grad` 累加。
- 图的生命周期由 Tensor → `grad_fn` → `next_edges`/SavedVariable 的引用关系决定，`create_graph=True` 需要额外处理参数与梯度的环。

## 自我检核

- [ ] 能画出 `(x * 2 + 1).relu()` 的 Node/Edge 图，并解释 `next_functions` 输出。
- [ ] 能解释 `AccumulateGrad` 如何同时对应 leaf 与 fan-out 的两个输入槽。
- [ ] 能说出 SavedVariable 在什么时机做 version 检查，以及为什么 `no_grad` 下的 in-place 仍会报错。
- [ ] 能区分 `retain_graph=True` 与 `torch.autograd.grad` 对 `.grad` 的影响。
- [ ] 能指出 `torch/csrc/autograd/saved_variable.cpp:166` 与 `torch/csrc/autograd/engine.cpp:1303` 在生命周期中的不同职责。

## 延伸阅读

- **PyTorch Docs — Autograd Mechanics**（https://pytorch.org/docs/stable/notes/autograd.html）：从使用者角度解释 `requires_grad`、leaf、in-place、view 与 `retain_graph`；读完再回看本章源码锚点。
- **本地 `torch/csrc/autograd/edge.h:14` 与 `torch/csrc/autograd/node.h:126`**：最短的图模型定义；关注 `Edge::input_nr` 与 `Node::next_edges` 的语义。
- **本地 `torch/csrc/autograd/saved_variable.cpp:15-196`**：SavedVariable 构造、metadata 保存、`reset_data`、unpack 和版本检查的完整控制流；是定位 in-place 梯度错误的核心文件。
- **本地 `torch/csrc/autograd/variable.h:70-99`**：Gradient Edges 与 Versioning 的设计注释；比零散调用点更能解释为什么 leaf 需要 accumulator。
- **Edward Yang — PyTorch Internals**（http://blog.ezyang.com/2019/05/pytorch-internals/）：Tensor/Node 对象布局与 autograd 图的历史背景；适合与 Ch 07、Ch 09 对照阅读。

→ 下一章：[Ch 10 — Autograd 引擎](./10-autograd-engine.md)
