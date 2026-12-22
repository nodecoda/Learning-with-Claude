# Ch 10 — hooks、高阶梯度与自定义 autograd.Function

> **目标**：能在不修改模型源码的前提下观察或改写反向梯度；理解 module hooks、tensor hooks、`saved_tensors_hooks` 与 multi-grad hook 的触发边界；能用 `create_graph=True` 求高阶导；能写出可被 `gradcheck` / `gradgradcheck` 验证的 `torch.autograd.Function`。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，无 GPU。本章全部脚本在 CPU 上实测；源码依据为 GitHub `v2.16.0` tag。

## 为什么需要这个？

Ch 08 和 Ch 09 讲的是 autograd 怎么建图、怎么调度。真实工作中，下一个问题通常是：**怎么在不改模型代码的前提下插进计算图？** 例如：

- 训练时打印某层梯度范数，判断梯度爆炸还是消失；
- 抽取中间层激活做可视化或特征复用；
- 对某些梯度做裁剪、缩放或 mask；
- 统计前向保存了多少张量，或把保存张量卸载到 CPU/磁盘（Ch 11 的 checkpoint 会用这个边界）；
- 定义一个 PyTorch 没有原生导数公式的算子，并让它像 `torch.mul` 一样接入 autograd；
- 对梯度再求导，做 Hessian-vector product、梯度惩罚或二阶优化。

硬改 `nn.Module.forward` 或复制一份算子实现，会污染模型代码，也无法覆盖「调用方在外部组合算子的场景」。PyTorch 提供三组扩展点：**hooks** 观察/替换梯度和前向结果；**`create_graph`** 让导数本身可微；**`autograd.Function`** 把一段前向/反向公式注册成图中的节点。它们分别对应「观察图」「展开图」「新增节点」。

本章先讲 hooks 的触发时机和返回值语义，再讲高阶导，最后实现并验证自定义 `Function`。所有例子都从可运行的行为差异出发，而不是只背 API 名称。

## 先建立直觉

把一次 `model(x)` 和随后的 `loss.backward()` 看成一条时间线：

```
前向：
  forward_pre_hook ──► module.forward() ──► forward_hook
                          │
                          ├─ 运行算子，创建 Node（如 MulBackward0）
                          ├─ 需要保存张量时调用 saved_tensors_hooks.pack(t)
                          └─ 输出 Tensor（可能挂 grad_fn）

反向：
  loss.backward()
      │
      ├─ 从根节点开始执行 Node
      │    ├─ unpack saved tensors
      │    ├─ 计算局部 VJP
      │    └─ 梯度沿边传给下游
      ├─ 某个 Tensor 的 grad 到达时触发 register_hook(tensor)
      ├─ module 的输入梯度算好时触发 full_backward_hook
      └─ 多条支路都到达后触发 register_multi_grad_hook
```

几个 hook 的边界要分清：

- **Tensor hook** 绑在一个张量上；只要这个张量的梯度被计算出来，就会按注册顺序调用。返回 `None` 表示不改梯度，返回新张量表示替换。
- **Module forward hook** 只看前向输入/输出；**module full backward hook** 看模块输入和输出的梯度，适合做层级别统计。
- **`saved_tensors_hooks`** 不直接看梯度，它拦截的是「前向保存张量」和「反向读取张量」。
- **`register_multi_grad_hook`** 不是给单个张量注册，而是等一组张量中的梯度按规则到齐后统一回调。
- **`autograd.Function`** 不是 hook，而是你提供的完整节点：`forward` 算数值、`backward` 算 VJP，`gradcheck` 用数值差分验证你的公式。

## Tensor hooks：在梯度到达时插入逻辑

先看 Tensor hook 的返回值与顺序。下面的片段来自 [`code/10_01_hooks.py`](./code/10_01_hooks.py) 的核心路径：

```python
import torch

x = torch.tensor([2.0], requires_grad=True)
events = []
x.register_hook(lambda g: events.append(("first", g.item())) or None)
x.register_hook(lambda g: events.append(("second", g.item())) or g * 2)
(x * x).sum().backward()
print("tensor hooks:", events, "x.grad:", x.grad.tolist())

a = torch.tensor([2.0], requires_grad=True)
b = a * 3.0
c = a * 4.0
seen = []
torch.autograd.graph.register_multi_grad_hook(
    [b, c], lambda grads: seen.append([g.item() for g in grads])
)
(b.sum() + c.sum()).backward()
print("multi-grad:", seen, "a.grad:", a.grad.tolist())
```

本机实测输出：

```text
tensor hooks: [('first', 4.0), ('second', 4.0)] x.grad: [8.0]
multi-grad: [[1.0, 1.0]] a.grad: [7.0]
```

读法：

1. `x` 的梯度来自 `(x * x).sum()`，原本是 `2x = 4.0`。第一个 hook 只记录、返回 `None`，所以第二个 hook 收到的仍是 `4.0`；第二个 hook 返回 `g * 2`，最终 `x.grad` 变成 `[8.0]`。若第一个 hook 返回了 `g * 3`，第二个 hook 收到的是 `12.0`，说明 hook 是**链式替换**的。
2. `register_hook` 返回一个 `RemovableHandle`，调用 `.remove()` 后不再触发；完整脚本里实测 `removed hook called: False`。
3. `register_multi_grad_hook([b, c], fn)` 在 `mode="all"`（默认）下，等 `b`、`c` 的梯度都到齐后才调用一次 `fn([grad_b, grad_c])`；`b`、`c` 的梯度都是 `1.0`，所以输出 `[[1.0, 1.0]]`。`mode="any"` 下首次到达就触发，回调收到单个梯度张量而不是列表。
4. 不要依赖不同张量 hook 的跨分支先后顺序；在 Ch 09 的 CPU 实测中，同层分支按 `sequence_nr` 弹出，并不是按注册时间。hook 应写成局部、可重入且不依赖全局顺序的统计或变换。

Tensor hook 的典型用途是诊断：记录每层梯度范数、检查 NaN/Inf、做梯度 mask、在调试时放大某条路径的梯度。返回值语义要求你明确区分「观察」（返回 `None`）与「改写」（返回新张量）；修改参数张量或共享缓冲区可能影响其他引用，诊断代码优先只读。

## Module hooks：前向与完整反向 hook

Module hook 与 Tensor hook 的区别在于作用域：它绑在 `nn.Module` 的调用边界上，而不是某一个张量。PyTorch 提供 `register_forward_pre_hook`、`register_forward_hook` 与两代反向 hook。下面比较当前推荐的 `register_full_backward_hook` 与已弃用的 `register_backward_hook`：

```python
import warnings
import torch
from torch import nn

class TwoStep(nn.Module):
    def forward(self, x):
        return x * 2.0 + 1.0

m = TwoStep()
events = []
m.register_forward_pre_hook(lambda mod, inp: events.append(("pre", inp[0].tolist())))
m.register_forward_hook(lambda mod, inp, out: events.append(("forward", out.tolist())))
m.register_full_backward_hook(
    lambda mod, gi, go: events.append(("full_backward", gi[0].tolist(), go[0].tolist()))
)
x = torch.tensor([3.0], requires_grad=True)
m(x).sum().backward()
print("full:", events, "x.grad:", x.grad.tolist())

m2 = TwoStep()
x2 = torch.tensor([3.0], requires_grad=True)
legacy = []
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    m2.register_backward_hook(
        lambda mod, gi, go: legacy.append((gi[0].tolist(), go[0].tolist()))
    )
    m2(x2).sum().backward()
print("legacy:", legacy, "x.grad:", x2.grad.tolist())
print("warning:", caught[0].category.__name__, str(caught[0].message).splitlines()[0])
```

本机实测输出：

```text
full: [('pre', [3.0]), ('forward', [7.0]), ('full_backward', [2.0], [1.0])] x.grad: [2.0]
legacy: [([1.0], [1.0])] x.grad: [2.0]
warning: FutureWarning Using a non-full backward hook when the forward contains multiple autograd Nodes is deprecated and will be removed in future versions. This hook will be missing some grad_input. Please use register_full_backward_hook to get the documented behavior.
```

`TwoStep` 的前向 `2x + 1` 包含乘法与加法两个 autograd 节点。在 `x=3` 时：

- `forward_pre_hook` 收到输入 `[3]`，`forward_hook` 收到输出 `[7]`，`full_backward_hook` 收到 `grad_input=[2]`（对输入的梯度）和 `grad_output=[1]`（对输出的梯度）。最终 `x.grad=[2]`，三者一致。
- 旧的 `register_backward_hook` 在同一模块上报了 `FutureWarning`，并且 `grad_input` 只给出 `[1.0]`，丢掉了链中一部分贡献（正确值是 2）。它记录的是模块内部某个节点的梯度视图，不是模块输入端的完整梯度；因此 PyTorch 推荐 `register_full_backward_hook`，并且同一模块不能同时混用两种反向 hook（混用会直接抛 `RuntimeError`）。
- `register_full_backward_hook` 的签名是 `hook(module, grad_input, grad_output) -> tuple(Tensor) | None`：返回 `None` 不替换梯度，返回新 tuple 可以替换模块输入端梯度。官方文档还说明：如果模块输入都不需要梯度，hook 会在输出梯度计算时触发并给出警告；hook 期间不要原地修改输入/输出。
- 直接调用 `model.forward(x)` 会绕过 `Module._call_impl` 中的 hook 调度；应当通过 `model(x)` 或 `model.__call__(x)` 调用。这也解释了为什么 hook 调试对 `model.forward` 无效。

## saved_tensors_hooks 与 multi-grad hook

`saved_tensors_hooks` 在 Ch 09 已经出现过。它不挂在某个 tensor 或 module 上，而是临时接管「保存供反向使用的张量」生命周期：

```python
import torch

s = torch.tensor([2.0, 3.0], requires_grad=True)
log = []

def pack(t):
    log.append("pack")
    return t.detach().clone()

def unpack(t):
    log.append("unpack")
    return t

with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
    y = (s * s).sum()
print("after forward:", log)
y.backward()
print("after backward:", log, "s.grad:", s.grad.tolist())
```

本机实测输出：

```text
after forward: ['pack', 'pack']
after backward: ['pack', 'pack', 'unpack', 'unpack'] s.grad: [4.0, 6.0]
```

`pack` 在前向时每保存一个张量调用一次，本例 `s * s` 的两个输入都被保存，所以两次 `pack`；反向需要时调用 `unpack` 两次。官方语义要求 `unpack(pack(t))` 在值、形状、dtype、device 上等价于原张量；`pack` 的返回值可以是任意对象（不必是张量），因此它适合做：
- 统计每层保存张量数量/字节数（Ch 11 用它验证 checkpoint 是否真的少存了激活）；
- 将保存张量移到 CPU/磁盘或压缩，反向再取回；
- 在调试中包装保存值以检测提前释放或版本变化（Ch 09）。

代价是每次保存/读取都多一层 Python 回调，不适合在生产热路径无条件开启。

`register_multi_grad_hook` 在模式上有两种契约：

| 模式 | 触发时机 | 回调参数 | 适用场景 |
|---|---|---|---|
| `mode="all"`（默认） | 所有仍在图中的目标张量梯度到齐 | `Sequence[Tensor | None]` | 联合诊断、把多个分支梯度一起裁剪 |
| `mode="any"` | 第一个目标张量梯度到达 | 单个 `Tensor` | 早停式观察、只关心最先到的分支 |

官方文档特别提醒：`multi_grad_hook` 的回调不应修改参数。需要改写梯度时用单个 `register_hook` 并返回新张量，或使用自定义 `autograd.Function`。

## 高阶导：`create_graph=True` 与 `autograd.functional`

默认反向会关闭 grad mode，所以算出的一阶梯度是普通张量，不再挂 `grad_fn`。`create_graph=True` 让反向过程本身也被记录，从而可以对梯度继续求导：

```python
import warnings
import torch

def scalar_fn(z):
    return (z * z).sum()

def vector_fn(z):
    return torch.stack([z[0] * z[1], z[1] * z[2]])

x = torch.tensor(2.0, requires_grad=True)
y = x**3
(first,) = torch.autograd.grad(y, x, create_graph=True)
(second,) = torch.autograd.grad(first, x)
print("first/second:", first.item(), second.item(), "first.requires_grad:", first.requires_grad)

x2 = torch.tensor(2.0, requires_grad=True)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    (x2**3).backward(create_graph=True)
print("backward warning:", caught[0].category.__name__, str(caught[0].message).splitlines()[0])
x2.grad = None

v = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
jac = torch.autograd.functional.jacobian(vector_fn, v)
hess = torch.autograd.functional.hessian(scalar_fn, v)
vjp_out, vjp_vec = torch.autograd.functional.vjp(vector_fn, v, v=torch.tensor([1.0, 1.0]))
jvp_out, jvp_vec = torch.autograd.functional.jvp(vector_fn, v, v=torch.tensor([1.0, 0.0, 0.0]))
print("jacobian:", tuple(jac.shape), jac.tolist())
print("hessian:", hess.tolist())
print("vjp:", vjp_out.tolist(), vjp_vec.tolist())
print("jvp:", jvp_out.tolist(), jvp_vec.tolist())
```

本机实测输出：

```text
first/second: 12.0 12.0 first.requires_grad: True
backward warning: UserWarning Using backward() with create_graph=True will create a reference cycle between the parameter and its gradient which can cause a memory leak. We recommend using autograd.grad when creating the graph to avoid this. If you have to use this function, make sure to reset the .grad fields of your parameters to None after use to break the cycle and avoid the leak. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/engine.cpp:1490.)
jacobian: (2, 3) [[2.0, 1.0, 0.0], [0.0, 3.0, 2.0]]
hessian: [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]
vjp: [2.0, 6.0] [2.0, 4.0, 2.0]
jvp: [2.0, 6.0] [2.0, 0.0]
```

读法：

- `y = x^3` 的一阶导是 `3x^2 = 12`，`create_graph=True` 让 `first.requires_grad=True`；再对 `first` 求导得到 `6x = 12`。
- `(x2**3).backward(create_graph=True)` 能工作，但会触发 `UserWarning`：它把参数和 `.grad` 连成引用环，容易造成内存泄漏。官方建议高阶导优先用 `torch.autograd.grad(..., create_graph=True)`；如果确实用了 `.backward(create_graph=True)`，用完把 `.grad` 置 `None` 断环（片段中的 `x2.grad = None`）。
- `autograd.functional` 是常用组合的封装：`jacobian` 返回形状 `(输出元素数, 输入元素数)` 的雅可比矩阵；`hessian` 对标量函数返回 `(n, n)` 黑塞矩阵；`vjp` 返回 `(函数输出, J^T v)`；`jvp` 返回 `(函数输出, J v)`。本例 `vector_fn` 的雅可比是 `[[2,1,0],[0,3,2]]`，与手算一致。
- 高阶导的代价是计算图成倍扩张，且 `jacobian`/`hessian` 往往要多次反向。使用 `vectorize=True`、HVP/VJP 组合或自定义 `Function` 的 `jvp`/`vjp` 之前，先确认输入规模和精度要求。

## 自定义 `autograd.Function`

当一个操作无法用现有可微算子组合表达，或需要手写更省内存的反向时，用 `torch.autograd.Function`。PyTorch 2.16 推荐把 `forward` 与 `setup_context` 分开写：`forward` 只做数值计算，`setup_context` 保存反向需要的张量，`backward` 接收输出梯度、返回与输入一一对应的梯度：

```python
import torch

class Cube(torch.autograd.Function):
    @staticmethod
    def forward(x):
        return x**3

    @staticmethod
    def setup_context(ctx, inputs, output):
        (x,) = inputs
        ctx.save_for_backward(x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output * 3.0 * x * x

class ScaleAux(torch.autograd.Function):
    @staticmethod
    def forward(x, scale):
        return x * scale, x.detach().clone()

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, scale = inputs
        ctx.save_for_backward(x, scale)
        ctx.mark_non_differentiable(output[1])
        ctx.set_materialize_grads(False)

    @staticmethod
    def backward(ctx, grad_out, grad_aux):
        x, scale = ctx.saved_tensors
        print("needs_input_grad:", tuple(ctx.needs_input_grad), "grad_aux is None:", grad_aux is None)
        return (
            grad_out * scale if ctx.needs_input_grad[0] else None,
            grad_out * x if ctx.needs_input_grad[1] else None,
        )

x = torch.tensor([2.0, -1.0], requires_grad=True)
y = Cube.apply(x)
y.sum().backward()
print("Cube grad:", x.grad.tolist())
xd = torch.tensor([0.5, -1.2], dtype=torch.double, requires_grad=True)
print("gradcheck:", torch.autograd.gradcheck(Cube.apply, (xd,)))
print("gradgradcheck:", torch.autograd.gradgradcheck(Cube.apply, (xd,)))

sx = torch.tensor([2.0], requires_grad=True)
scale = torch.tensor([3.0])
out, aux = ScaleAux.apply(sx, scale)
print("outputs:", out.tolist(), "aux req/grad_fn:", aux.requires_grad, aux.grad_fn)
out.sum().backward()
print("grads:", sx.grad.tolist(), scale.grad)
```

本机实测输出：

```text
Cube grad: [12.0, 3.0]
gradcheck: True
gradgradcheck: True
outputs: [6.0] aux req/grad_fn: False None
needs_input_grad: (True, False) grad_aux is None: True
grads: [3.0] None
```

关键点逐条解释：

- **`forward`/`setup_context`**：`forward` 不接收 `ctx`，只做数值运算；`setup_context` 从 `inputs`/`output` 里取需要的东西保存到 `ctx`。旧式写法把 `ctx` 作为 `forward` 第一个参数也仍被文档支持，但新代码用分离式写法更清晰。
- **入口是 `.apply`**：调用 `Cube.apply(x)`，不要直接构造 `Cube()(x)` 或调用 `Cube.forward(x)`，否则不会走 autograd 包装。
- **`save_for_backward` 只接受 tensor**：它把张量交给保存/恢复机制，并参与版本计数与 `saved_tensors_hooks`；非张量数据放 Python 属性可以，但不会得到版本检查。下面的错误表会显示传入 `float` 的真实 `TypeError`。
- **`needs_input_grad`**：`ctx.needs_input_grad` 是与 `forward` 输入等长的布尔元组；`scale` 未设 `requires_grad` 时，`backward` 可直接返回 `None` 跳过无用计算。注意返回值的数量仍要与输入数量一致（哪怕某些槽为 `None`）。
- **`mark_non_differentiable`**：`aux` 是辅助输出，标成不可微后 `aux.requires_grad=False`、`aux.grad_fn=None`；配合 `ctx.set_materialize_grads(False)`，未使用的 `grad_aux` 不会被自动填成零张量，而直接是 `None`（默认 materialize 行为会填一个零张量）。
- **`gradcheck`/`gradgradcheck`**：`gradcheck` 用数值差分对比解析梯度，`gradgradcheck` 再验证二阶导。两者要求浮点输入通常是 `float64`；本例 `Cube` 用 `double` 输入时两项均为 `True`。

## 失败路径：真实错误长什么样

`no_grad` 里产生的结果没有图，调用 `.backward()` 会失败：

```python
import torch

x = torch.tensor([1.0], requires_grad=True)
with torch.no_grad():
    y = x * x
print("no_grad output:", y.requires_grad, y.grad_fn)
try:
    y.sum().backward()
except RuntimeError as exc:
    print("no_grad backward:", type(exc).__name__, str(exc))
```

本机实测输出：

```text
no_grad output: False None
no_grad backward: RuntimeError element 0 of tensors does not require grad and does not have a grad_fn
```

其余常见失败由仓库脚本 [`code/10_04_function_errors.py`](./code/10_04_function_errors.py) 实测，摘录如下：

| 错误写法 | 本机真实错误（节选） | 修正方向 |
|---|---|---|
| `ctx.save_for_backward(2.0)` | `TypeError save_for_backward can only save variables, but argument 0 is of type float` | 只保存 tensor；标量放 `ctx.scale = 2.0` |
| `forward(x, y)` 返回一个输出，`backward` 只返回一个梯度 | `RuntimeError function WrongArityBackward returned an incorrect number of gradients (expected 2, got 1)` | `backward` 返回与 `forward` 输入数等长的 tuple |
| `forward`/`backward` 忘记 `@staticmethod` | `TypeError BadStatic.forward() takes 1 positional argument but 2 were given` | 两个方法都加 `@staticmethod` |
| `gradcheck` 用 `float32` 输入 | `UserWarning` 后抛 `GradcheckError Jacobian mismatch for output 0 with respect to input 0,` | 用 `torch.double` 输入，或明确理解容差限制 |

模块 hook 也有一条实测失败：对同一 `nn.Module` 同时注册 `register_backward_hook` 与 `register_full_backward_hook` 会抛 `RuntimeError: Cannot use both regular backward hooks and full backward hooks on a single Module. Please use only one of them.`。旧的 `register_backward_hook` 本身还会报 `FutureWarning`，且如上一节所示可能漏掉 `grad_input`；新代码统一用 `register_full_backward_hook`。

## 底层机制：hook 挂在谁身上

- **Tensor hook** 挂在 `Node` 的 hook 列表上。`torch/csrc/autograd/engine.cpp:900` 的 `call_pre_hooks`、`:907` 的 `call_tensor_pre_hooks`、`:917` 的 `call_post_hooks` 会在节点执行前后串接输入/输出 hook；`call_function`（`:1115`）负责调用用户 `apply` 与大框架 hook 的先后顺序。因此 Tensor hook 看到的是梯度张量，返回值可以直接替代传给下游的梯度。
- **Module hook** 由 `torch/nn/modules/module.py:1792` 的 `_call_impl` 驱动：`forward_pre_hook` 在 `forward()` 之前，`forward_hook` 在返回后；完整反向 hook 通过包装输出梯度实现，挂在模块边界而不是单个算子。`register_full_backward_hook` 在 `module.py:1470`，旧的 `register_backward_hook` 在 `:1444`。
- **`saved_tensors_hooks`** 在 `torch/autograd/graph.py:297` 定义，是前向保存/反向 `unpack` 的统一入口。`ctx.save_for_backward` 的底层也走这个保存机制，所以卸载/压缩 hook 能覆盖 torch 原生算子与自己的 `Function`。
- **`autograd.Function`** 的入口是 `Function.apply`（`torch/autograd/function.py:440`）；`setup_context` 在 `:543`；`FunctionCtx.save_for_backward` 在 `:127`，`mark_non_differentiable` 在 `:290`。`gradcheck` 在 `torch/autograd/gradcheck.py:2014`，`gradgradcheck` 在 `:2182`。
- **multi-grad hook** 的实现位于 `torch/autograd/graph.py:712`：`mode="all"` 实际是给每个目标 tensor 注册内部 hook，等当前 `GraphTask` 中所有将被执行的节点都到齐后调用一次；`mode="any"` 则用每个 `GraphTask` 的首次调用守卫，只回调最先到达的那次。

## 对比与取舍

| 扩展点 | 绑定对象 | 触发时机 | 能否替换/改写 | 典型用途 |
|---|---|---|---|---|
| `Tensor.register_hook` | 单个张量/节点输出 | 该张量梯度算好后，按注册顺序 | 返回 Tensor 可替换，`None` 不变 | 梯度裁剪、诊断、mask |
| `register_forward_pre_hook` / `forward_hook` | `nn.Module` 调用边界 | 前向进入/返回时 | 可修改输入/输出（注意副作用） | 特征提取、输入校验 |
| `register_full_backward_hook` | `nn.Module` 输入/输出边界 | 输入梯度算好时（或无输入梯度时的输出） | 可返回替换 `grad_input` 的 tuple | 层级梯度范数、可解释性 |
| `saved_tensors_hooks` | 全局上下文内所有保存张量 | 前向保存 / 反向读取 | `pack` 任意对象，`unpack` 还原 Tensor | 统计、卸载、重算（Ch 11） |
| `register_multi_grad_hook` | 一组张量 | `all` 全部到齐 / `any` 首次到达 | 不应修改参数 | 联合统计、联合裁剪 |
| `autograd.Function` | 自定义算子节点 | 前向 `apply` / 反向节点 | 自定义局部 VJP | 新算子、节省保存、二阶导 |

**为什么用 `autograd.Function` 而不是把算子拆成多个基础 op？** 有时数学上可以拆（例如 `Cube` 可写成 `x * x * x`），但拆开会保留更多中间图或保存张量；自定义 Function 可以把前向知识压缩进一个 `backward` 公式，也可以为外部 kernel 提供精确反向。代价是你要自己保证 `backward` 的数学正确性、形状、dtype 和设备匹配，靠 `gradcheck`/`gradgradcheck` 验证。

**为什么 hook 不适合承载核心业务逻辑？** hook 注册顺序、模块是否被 `model(x)` 调用、是否存在多个分支、是否在 `torch.compile` 图中被捕获，都会影响行为。hook 适合诊断、实验和边界适配；生产路径的核心微分语义放在 `autograd.Function` 或已有可微算子中更可控（Ch 22/23 会讨论编译与自定义算子边界）。

## 踩雷集锦

1. **把 hook 返回值当成“顺手改一下”**：错误直觉是「只要在 hook 里修改 `grad` 就行，返回值无所谓」。实测两个 Tensor hook 中，第一个返回 `None`，第二个看到原始 `4.0` 并返回 `g * 2`，最终 `x.grad` 是 `8.0`；若第一个返回 `g * 3`，第二个会收到 `12.0`。正确认识：`None` 表示不变，返回 Tensor 表示替换；要明确写出返回值，且不要把 hook 当全局可变状态。
2. **`ctx.save_for_backward` 保存非 Tensor**：错误直觉是「任何值都可以丢给 `ctx` 保存」。实测保存 `float` 抛 `TypeError: save_for_backward can only save variables, but argument 0 is of type float`。张量走 `save_for_backward` 才有版本检查和 `saved_tensors_hooks` 支持；元数据（步数、bool、int）可挂普通 `ctx` 属性。
3. **`backward` 返回梯度个数与输入不匹配**：错误直觉是「只给需要梯度的输入返回就行」。实测 `forward(x, y)` 两个输入但 `backward` 返回一个梯度时抛 `RuntimeError ... expected 2, got 1`。正确认识：`backward` 必须返回与 `forward` 位置输入数量相同的 tuple，未用项填 `None`。
4. **忘记给 `forward`/`backward` 加 `@staticmethod`**：错误直觉是「类方法自动绑定 `self`」。实测 `BadStatic.apply(x)` 报 `TypeError BadStatic.forward() takes 1 positional argument but 2 were given`。两个方法都是静态入口，必须显式加装饰器；调用入口是 `Function.apply(...)`。
5. **在 `no_grad` 输出上调用 `.backward()`**：错误直觉是「`no_grad` 只是跳过保存，输出仍可反传」。实测 `y = x * x` 在 `no_grad` 中 `requires_grad=False`、`grad_fn=None`，随后 `y.sum().backward()` 报 `RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn`。要么在 `no_grad` 外建图，要么使用 `Function` 重新接入图。
6. **继续使用 deprecated `register_backward_hook`**：错误直觉是「旧 hook 和 full backward hook 一样，只是名字不同」。实测 `TwoStep` 上旧 hook 只给 `grad_input=[1.0]`，正确值是 2，并报 `FutureWarning`；同一模块混用两种 hook 还会直接抛 `RuntimeError`。正确认识：用 `register_full_backward_hook`，不要依赖旧 hook 的残缺梯度视图。

## 进阶：再往深一层

### `set_materialize_grads(False)` 的意义

默认情况下，若某个输出没有被后续使用，`backward` 仍会收到一个全零张量（materialized grad）。在 `ScaleAux` 中显式调用 `ctx.set_materialize_grads(False)` 后，被 `mark_non_differentiable` 的辅助输出对应的 `grad_aux` 直接是 `None`，如输出 `grad_aux is None: True`。对多输出 Function 来说，这可以减少无意义的零张量分配，也能让 `backward` 用一个 `if grad is None` 快速跳过分支。反过来，依赖「每个输出都有 tensor」的旧代码在打开这个开关前要检查 `None`。

### `saved_tensors_hooks` 与自定义 Function 的配合

`ctx.save_for_backward` 保存的 tensor 会经过全局 `saved_tensors_hooks`，所以可以在不改 `Function` 代码的情况下统计或替换它的保存行为。一个常见模式是 `pack` 把张量从加速器移到 CPU，`unpack` 再移回；或 `pack` 只存引用并由 Ch 11 的重算路径重新产生。由于 `pack` 的返回值可以是任意 Python 对象，调试时也可以返回一个带 id 的包装对象，确认某个 tensor 被保存几次。注意 `unpack` 必须恢复出与原始 tensor 值/形状/dtype/device 等价的张量，且 hook 本身不要在反向中意外建立新图。

### `gradcheck` 为什么要用 `float64`

数值差分对精度很敏感：`float32` 的舍入误差在有限差分步长下容易超过解析梯度与数值梯度之间的容差，导致 `gradcheck` 给出误报或直接抛 `GradcheckError`。因此 `torch.autograd.gradcheck` 文档建议用双精度输入；本机 `10_04_function_errors.py` 用 `float32` 实测得到 `UserWarning` + `GradcheckError: Jacobian mismatch ...`，不是因为 `Cube` 的公式错，而是输入精度不足。做二阶检查时，`gradgradcheck` 还要求反向本身可微，所以 `backward` 内尽量使用可微算子而不是 `.data` 或原地改写。

### 模块 hook 的输入梯度警告

若模块的所有输入都不需要梯度而参数需要梯度，`register_full_backward_hook` 仍会在输出梯度计算时触发，并给出 `UserWarning`（文档说明这是 fallback 行为）；如果输入和输出都不需要梯度，hook 不会触发。写 hook 时不要假设 `grad_input` 的每个元素都非 `None`：非张量参数对应 `None`，部分路径可能没有梯度。

## 动手练习

1. 把 Tensor hook 的第一个返回值从 `None` 改为 `g * 3`，预测第二个 hook 收到的数值和最终 `x.grad`，再运行验证；然后加一个 `.remove()` 的 hook，确认它确实不被调用。
2. 在 `TwoStep` 上注册 `forward_pre_hook`，把输入乘以 2，观察输出和 `x.grad` 如何变化；再在 `forward_hook` 中把输出乘以 2，比较两种情况对梯度的影响。
3. 修改 `10_02_higher_order.py`，对 `y = x**4` 求一阶、二阶、三阶导；比较 `autograd.grad` 与 `autograd.functional.hessian` 在输入为向量时的返回形状。
4. 实现一个自定义 `Clip` Function：前向 `clamp(x, -1, 1)`，反向在 `|x| <= 1` 时通过梯度、否则返回 0；用 `gradcheck` 验证边界附近，再检查 `|x|==1` 处的导数到底怎么定义。
5. 把 `ScaleAux` 的 `set_materialize_grads(False)` 删掉，观察 `grad_aux` 从 `None` 变成什么；再把 `scale` 的 `requires_grad` 改为 `True`，比较 `needs_input_grad` 和 `scale.grad`。
6. 在 `10_01_hooks.py` 的 `legacy_model` 上改注册 `register_full_backward_hook`，比较 `grad_input`；再故意同时注册两种 hook，抄下真实 `RuntimeError`。

## 本章重点整理

- Tensor hook 在梯度到达时按注册顺序链式调用：返回 `None` 不改，返回新张量替换；适合渐进式统计或改写，不要依赖跨分支顺序。
- Module 前向 hook 在 `Module._call_impl` 中驱动；反向应使用 `register_full_backward_hook`，旧的 `register_backward_hook` 会警告并可能漏 `grad_input`，同一模块不能混用两者。
- `saved_tensors_hooks` 拦截前向保存/反向读取，`pack` 可返回任意对象、`unpack` 必须还原等价 Tensor；它是 Ch 11 重算和内存诊断的接口。
- `register_multi_grad_hook` 的 `all` 模式等待所有目标梯度到齐后一次性回调，`any` 模式在首次到达时回调单个梯度；回调不应修改参数。
- `create_graph=True` 让梯度继续挂在图上；高阶导优先用 `autograd.grad`，避免 `backward(create_graph=True)` 的引用环警告和内存泄漏。
- 自定义 `Function` 用 `forward` + `setup_context` + `backward`，通过 `.apply` 调用；`save_for_backward` 只存 tensor，`needs_input_grad` 剪枝，`mark_non_differentiable` 标记辅助输出，最后用 `gradcheck`/`gradgradcheck`（double）验证。

## 自我检核

- [ ] 能说清 Tensor hook 返回 `None` 与返回新 Tensor 的差异，并解释多个 hook 的调用顺序与梯度传递链。
- [ ] 能区分 `register_forward_hook`、`register_full_backward_hook` 与 `register_backward_hook` 的作用域、触发时机和风险。
- [ ] 能画出 `saved_tensors_hooks` 中 `pack`/`unpack` 的调用时点，并解释为什么 `pack` 的返回值可以不是 Tensor。
- [ ] 能解释 `create_graph=True` 后 `first.requires_grad` 为什么是 `True`，以及什么情况下应避免 `.backward(create_graph=True)`。
- [ ] 能不看代码写出一个自定义 `Function`：`forward` 不接 `ctx`、`setup_context` 保存张量、`backward` 返回与输入等长的 tuple，并说明 `needs_input_grad` 和 `mark_non_differentiable` 的作用。
- [ ] 遇到 `save_for_backward` 的 TypeError、backward 数量不匹配、non-static Function 或 no_grad 输出反传错误时，能分别指出修复方式。

## 延伸阅读

- **[Extending PyTorch — PyTorch 2.16 文档](https://docs.pytorch.org/docs/2.16/notes/extending.html)**
  - **读哪里**：开头的「When to use」「When not to use」以及 `torch.autograd.Function` 相关示例；结合 `forward`/`setup_context` 的官方示例看本章的 `Cube` 与 `ScaleAux`。
  - **能学到什么**：什么时候适合自定义 Function、什么时候应先组合现有算子；自定义 Function 的输入输出约束和测试建议。
  - **前提知识**：Ch 08 的反向图与 Ch 10 的 `gradcheck`。

- **[`torch.autograd.Function` 文档 — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/autograd.html#torch.autograd.Function)**
  - **读哪里**：`forward`、`setup_context`、`backward` 的方法签名，`FunctionCtx.save_for_backward`、`mark_non_differentiable`、`set_materialize_grads` 和 `needs_input_grad` 条目。
  - **能学到什么**：两种 `forward` 写法的兼容性、上下文对象 `ctx` 的生命周期、哪些值该保存、输出梯度何时被 materialize；把本章实测的 `grad_aux is None` 放回官方语义。
  - **注意**：文档中的 `jvp`/`vmap` 扩展方法本章未实测，属于后续自定义算子/编译章节的范围。

- **[`torch.autograd.gradcheck` 文档 — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/generated/torch.autograd.gradcheck.gradcheck.html)**
  - **读哪里**：参数说明中的 `eps`、`atol`、`rtol`、`raise_exception`，以及关于 `float64` 输入和有限差分的说明；再读同页链接的 `gradgradcheck`。
  - **能学到什么**：为什么数值检查需要高精度输入、如何调整容差、`gradcheck` 失败时怎样区分公式错误与数值误差；对照本章 `float32` 的真实 `GradcheckError`。
  - **前提知识**：能读懂雅可比矩阵和有限差分近似。

- **[Autograd mechanics — Hooks for saved tensors / Backward Hooks execution — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/notes/autograd.html#hooks-for-saved-tensors)**
  - **读哪里**：`Hooks for saved tensors`、`Registering hooks for a saved tensor` 与 `Backward Hooks execution` 小节；把 `pack`/`unpack` 的顺序、Tensor hooks 与 Module hooks 的触发关系对照本章的时序图。
  - **能学到什么**：官方对 hook 触发顺序、被修改的 Tensor、特殊 hook 和 saved tensor 默认 hook 的说明；决定哪些逻辑能放在 hook 里、哪些应放进 `autograd.Function`。
  - **注意**：该页还有多线程与 CUDA stream 相关条目；本机无 GPU，涉及加速器执行顺序的部分标 `guided`（Ch 09/20 再展开）。

下一章把 `saved_tensors_hooks` 和反向图的释放机制组合起来，讲激活重算（checkpoint）以及如何用 autograd 调试工具定位 NaN 与 in-place 错误。

→ [Ch 11 激活重算与 autograd 调试](./11-checkpointing-and-autograd-debugging.md)
