# Ch 11 — Python Autograd、hooks 与 functorch

> **目标**：读懂 `torch.autograd.Function`（自定义自动微分函数）从 Python 调用到 C++ 自动微分引擎（autograd engine）的完整桥接；理解 `PyNode`/`THPFunction`、hooks（钩子）时序、`torch.func` 的 `vmap`/`jvp`/`vjp` 与 AOTAutograd（提前追踪前向与反向图）边界。
> **环境/基线**：源码树 `/data/pytorch`，`version.txt = 2.17.0a0`，HEAD `fd9446a5b80c`（2026-12-22）；运行环境 `.scratch/pytorch-env/bin/python`，Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version = 3136e671b665`；无 GPU。两者不是同一快照，运行输出只代表 wheel。
> **前置**：Ch 04–06 的 Dispatcher（调度器）与 Autograd 引擎、Ch 08 的复合算子与 `torch.compile` 入口；会写 Python 装饰器与属性描述符。

## 11.1 为什么维护者关心

自定义 `autograd.Function` 是用户扩展 PyTorch 最常见、也最容易踩穿层边界的入口。它同时跨了四个系统：Python 对象模型、C++ `Node` 图、ATen 调度（dispatch）、以及 Functorch/AOTAutograd 的变换栈。一个看起来“只是自定义 backward”的实现，在 `vmap`、`jvp`、`torch.compile`、view/in-place 组合下可能走完全不同的路径。

维护者关心它有三个直接原因。

第一，**语义责任**。`forward` 在关闭梯度记录的模式下执行，`backward` 返回的梯度数量、形状、dtype、device 与 `None` 都必须和输入严格对齐。C++ 侧 `PyNode::apply` 会检查返回梯度数量（`torch/csrc/autograd/python_function.cpp:239-247`），但无法替用户检查数学公式，`torch.autograd.gradcheck` 才是常规保险。

第二，**观察与改写**。hooks 不只是调试工具：模块级 backward hook、tensor hook、`register_prehook`、`saved_tensors_hooks` 都能改变梯度或存储生命周期。社区真实 bug 里，hook 在迭代中删除自己曾导致 C++ 段错误（issue #58354），修复就在 `torch/csrc/autograd/python_hook.cpp:52-61` 的引用保持逻辑里。

第三，**编译一致性**。eager（立即执行）下正确的自定义 Function，在 `torch.func` 下可能要求 `setup_context`，在 AOTAutograd 下会被追踪成联合图（joint graph），最后再包成一个编译后的 `autograd.Function`。我们会在本章末尾看到 `Foo.apply(x).unsqueeze(0)` 这种“Function 输出再套一层 view”的边界，这正是 Practice C 的真实案例。

## 11.2 先建立直觉

先看一次普通 `Function.apply` 的往返路径：

```text
Python: ScaleSquare.apply(x, 2.0)
          |
          v
C++: THPFunction_apply  (torch/csrc/autograd/python_function.cpp:1742)
          |
          +-- resolve args / unpack inputs
          +-- 创建 _backward_cls 实例作为 ctx
          +-- cdata->set_next_edges(...)
          +-- AutoGradMode(false) 中执行 forward() / setup_context()
          +-- process_outputs -> _wrap_outputs -> _save_variables
          |
          v
PyNode (C++ Node) <---- pyobj() ----> THPFunction Python 实例
          |
          v
autograd engine: evaluate_function -> call_tensor_pre_hooks
          -> call_pre_hooks -> PyNode::apply -> Python backward
          -> validate_outputs -> call_post_hooks
          -> 把梯度送往 next_functions（例如 AccumulateGrad）
```

再看 functorch 的边界。`torch.func.vmap/jvp/vjp` 并不会“调用同一个 `forward` 就结束”，而是把自定义函数包成高阶算子（HigherOrderOperator，HOP）`custom_function_call`：

```text
eager:
  Function.apply -> THPFunction_apply -> (无 functorch TLS) -> 直接跑 forward/backward

functorch / AOTAutograd:
  Function.apply
    -> THPFunction_apply 检测 FuncTorchDynamicLayer* dispatch key
    -> custom_function_call HOP
       -> Grad/Jvp rule: 生成单层 _SingleLevelFunction 再 redispatch
       -> Vmap rule: 生成 vmap 版 Function 或用用户提供的 vmap rule
       -> AOTAutograd: 追踪成 joint graph，再包成 CompiledFunction
```

记住两个心智模型：

1. **Python `Function` 发生在常规 Dispatcher 之前**，但 functorch 需要假装它“发生在 Dispatcher 附近”，所以用 HOP 单独分发（`torch/_functorch/autograd_function.py:36-43`）。
2. **副本与归属分离**：`THPFunction` 是 Python 对象，`PyNode` 是 C++ 图的节点；`PyNode` 通过 `pyobj()` 找回 Python 对象，`THPFunction` 持有 `cdata`（`torch/csrc/autograd/python_function.h:30-33`）。

| 层 | 代表对象 | 关键职责 | 常见改动位置 |
|---|---|---|---|
| Python API | `Function` / `FunctionCtx` | 用户写法、`save_for_backward`、`setup_context` | `torch/autograd/function.py` |
| C++ 桥 | `THPFunction` / `PyNode` | 参数解包、ctx 生命周期、调 Python `backward` | `torch/csrc/autograd/python_function.cpp` |
| 图执行 | `Node` / `Engine` | 拓扑调度、hook 顺序、输出梯度校验 | `torch/csrc/autograd/engine.cpp` |
| 变换与编译 | `custom_function_call` / AOT | `vmap`/`jvp`/`vjp` 规则、联合图追踪 | `torch/_functorch/` |

## 11.3 主线一：Function、PyNode 与 hooks

### 11.3.1 正常路径：一次 `save_for_backward` 与三类 hook

下面这段脚本实际运行于 wheel。它同时演示旧式 `forward(ctx, ...)`、`setup_context(ctx, inputs, output)` 新式写法、`mark_non_differentiable`、以及 pre/post/tensor 三类 hook。

```python
import torch

print("torch:", torch.__version__)

class ScaleSquare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.save_for_backward(x)
        ctx.scale = scale
        return x.square() * scale

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        print("backward grad_out:", grad_out.tolist(), "saved x:", x.tolist())
        return 2 * x * ctx.scale * grad_out, None

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = ScaleSquare.apply(x, 2.0)
print("y:", y.tolist(), "grad_fn:", type(y.grad_fn).__name__)
print("next_functions:", [(type(n).__name__, i) for n, i in y.grad_fn.next_functions])

seen = []
h_pre = y.grad_fn.register_prehook(
    lambda gO: (seen.append(("pre", [t.tolist() for t in gO])) or None)
)
h_post = y.grad_fn.register_hook(
    lambda gI, gO: (
        seen.append(("post", [t.tolist() for t in gI], [t.tolist() for t in gO]))
        or None
    )
)
h_tensor = x.register_hook(lambda g: seen.append(("tensor", g.tolist())))
y.sum().backward()
print("hooks:", seen)
print("x.grad:", x.grad.tolist())
for h in (h_pre, h_post, h_tensor):
    h.remove()

class NewStyle(torch.autograd.Function):
    @staticmethod
    def forward(x):
        return x * 3, x > 0

    @staticmethod
    def setup_context(ctx, inputs, output):
        out, mask = output
        ctx.save_for_backward(inputs[0])
        ctx.mark_non_differentiable(mask)

    @staticmethod
    def backward(ctx, grad_out, grad_mask):
        (x,) = ctx.saved_tensors
        return grad_out * 3

z = torch.tensor([-1.0, 2.0], requires_grad=True)
out, mask = NewStyle.apply(z)
print("new-style:", out.tolist(), mask.tolist(), "requires_grad:", out.requires_grad, mask.requires_grad)
out.sum().backward()
print("z.grad:", z.grad.tolist())
```

运行命令与输出：

```bash
.scratch/pytorch-env/bin/python -W ignore /tmp/ch11_func_hooks.py
```

```text
torch: 2.16.0+cpu
y: [2.0, 8.0, 18.0] grad_fn: ScaleSquareBackward
next_functions: [('AccumulateGrad', 0)]
backward grad_out: [1.0, 1.0, 1.0] saved x: [1.0, 2.0, 3.0]
hooks: [('pre', [[1.0, 1.0, 1.0]]), ('post', [[4.0, 8.0, 12.0]], [[1.0, 1.0, 1.0]]), ('tensor', [4.0, 8.0, 12.0])]
x.grad: [4.0, 8.0, 12.0]
new-style: [-3.0, 6.0] [False, True] requires_grad: True False
z.grad: [3.0, 3.0]
```

从输出能读出三件事：

- `ScaleSquareBackward` 是 `FunctionMeta` 在类创建时动态生成的 `_backward_cls`（`torch/autograd/function.py:473-487`），它继承 `BackwardCFunction` 并持有 `_forward_cls`。所以 `y.grad_fn` 的类型名是 `ScaleSquareBackward`，不是一个裸 `PyNode`。
- `next_functions` 里只有 `AccumulateGrad`，因为 `scale` 不是张量、`x` 是叶子张量；`cdata->set_next_edges` 在 `torch/csrc/autograd/python_function.cpp:1860` 把输入边接好。
- hook 顺序是 tensor pre-hook → node pre-hook → Python `backward` → node post-hook。这里 `post` 看到的是 backward 的输入梯度 `[4, 8, 12]` 与输出梯度 `[1, 1, 1]`，而 `tensor` hook 挂在叶子 `x` 上，最后由 `AccumulateGrad` 调用。hook 顺序在 `torch/csrc/autograd/engine.cpp:900-929` 与 `:1146-1185` 中固定下来。

### 11.3.2 边界：新式 `setup_context`、`mark_non_differentiable` 与 view

`FunctionMeta` 生成 `_backward_cls` 后，`THPFunction_apply` 会判断用户是否覆盖了 `setup_context`（`torch/csrc/autograd/python_function.cpp:1520-1533`）。覆盖时走新式路径：先调用 `forward(*args)`，再把 `(ctx, inputs, output)` 交给 `setup_context`（`:1897-1915`）；不覆盖时走旧式 `forward(ctx, ...)`（`:1916-1919`）。这两条路径都在 `AutoGradMode(false)` 与 `AutoFwGradMode(false)` 中执行（`:1892-1893`），因此 `forward` 内部默认不会把中间操作接到图里。

新式路径有一个容易忽略的约束：`setup_context` 拿到的 `output` 是 `forward` 的原始返回值；在 `process_outputs` 完成之前，输出还没有被 `THPFunction` 包装成带正确 grad_fn 的张量。这也是 `process_outputs` 里注释强调“先包装输出，再创建 SavedVariable”的原因（`torch/csrc/autograd/python_function.cpp:1322-1329`）。如果顺序反过来，保存的 tensor 可能缺少 `version counter` 或 `grad_fn` 关系。

再看 view 的创建元数据（creation meta）。`torch/csrc/autograd/custom_function.cpp:451-456` 会把自定义 Function 内的 view 标成 `CreationMeta::IN_CUSTOM_FUNCTION`；多输出 Function 的 view 则可能在 `:468-478` 被标成 `MULTI_OUTPUT_NODE`。运行下面的脚本：

```python
import torch
class Foo(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)
    @staticmethod
    def backward(ctx, gx):
        return gx * 100.0

x = torch.ones(3, requires_grad=True)
y = Foo.apply(x)
o = y.unsqueeze(0)
print("y is view:", y._is_view(), "y.grad_fn:", type(y.grad_fn).__name__,
      "y meta:", torch._C._autograd._get_creation_meta(y))
print("o is view:", o._is_view(), "o.grad_fn:", type(o.grad_fn).__name__,
      "o meta:", torch._C._autograd._get_creation_meta(o))
print("o._base is x:", o._base is x)
try:
    print("x meta:", torch._C._autograd._get_creation_meta(x))
except Exception as e:
    print("x meta error:", type(e).__name__, str(e).splitlines()[0])
```

```bash
.scratch/pytorch-env/bin/python -W ignore /tmp/ch11_creation_meta.py
```

```text
y is view: True y.grad_fn: FooBackward y meta: CreationMeta.IN_CUSTOM_FUNCTION
o is view: True o.grad_fn: UnsqueezeBackward0 o meta: CreationMeta.IN_CUSTOM_FUNCTION
o._base is x: True
x meta error: RuntimeError Expected meta != nullptr to be true, but got false.  (Could this error message be improved?  If so, please report an enhancement request to PyTorch.)
```

这组输出揭示了后面非常重要的边界：`o` 的最外层 `grad_fn` 已经是普通 view 节点 `UnsqueezeBackward0`，但它的 creation meta 仍保留 `IN_CUSTOM_FUNCTION`。只看 `o.grad_fn` 会误判它“没有自定义 backward”，这正是 AOTAutograd 分类输出别名时的坑（Ch 11.4 与 Practice C 会回收这个线索）。

## 11.4 主线二：`torch.func` 的 `vmap`/`jvp`/`vjp` 与 functorch 边界

`torch.func` 是 Functorch 的用户入口：`vmap` 是向量化映射（vectorizing map），`jvp` 是前向模式 Jacobian-vector product，`vjp` 是反向模式 vector-Jacobian product。它们与 `autograd.Function` 的交互遵循严格规则：`torch.func.vmap` 的定义在 `torch/_functorch/apis.py:68`，`vjp` 在 `torch/_functorch/eager_transforms.py:239`，`jvp` 在 `:1094`。在 `Function` 上，`vjp = backward` 是定义层面的别名（`torch/autograd/function.py:593`），而 `jvp` 是单独的静态方法（`:623`）。

### 11.4.1 正常路径与真实失败

```python
import torch
from torch.func import vmap, jvp, vjp

f = lambda a: (a * a).sum()
xs = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print("vmap:", vmap(f)(xs).tolist())

primal = torch.tensor([2.0, 5.0])
tangent = torch.tensor([1.0, 3.0])
val, jvp_out = jvp(lambda t: (t * t).sum(), (primal,), (tangent,))
print("jvp:", val.item(), jvp_out.item())
out2, vjp_fn = vjp(lambda t: (t * t).sum(), primal)
print("vjp:", out2.item(), vjp_fn(torch.tensor(1.0))[0].tolist())

class VmapBad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t):
        return t * 2
    @staticmethod
    def backward(ctx, grad):
        return grad * 2

try:
    vmap(lambda t: VmapBad.apply(t))(torch.tensor([1.0, 2.0]))
except Exception as e:
    print("vmap bad:", type(e).__name__, str(e).splitlines()[0])

class VmapGood(torch.autograd.Function):
    generate_vmap_rule = True
    @staticmethod
    def forward(t):
        return t * 2
    @staticmethod
    def setup_context(ctx, inputs, output):
        pass
    @staticmethod
    def backward(ctx, grad):
        return grad * 2

print("vmap good:", vmap(lambda t: VmapGood.apply(t))(torch.tensor([1.0, 2.0])).tolist())
```

```bash
.scratch/pytorch-env/bin/python -W ignore /tmp/ch11_functorch.py
```

```text
vmap: [5.0, 25.0]
jvp: 29.0 34.0
vjp: 29.0 [4.0, 10.0]
vmap bad: RuntimeError In order to use an autograd.Function with functorch transforms (vmap, grad, jvp, jacrev, ...), it must override the setup_context staticmethod. For more details, please see https://pytorch.org/docs/main/notes/extending.func.html
vmap good: [2.0, 4.0]
```

关键在失败顺序。`VmapBad` 已经写了 `forward(ctx, t)` 和 `backward`，却没有覆盖 `setup_context`。当 functorch TLS（线程局部状态）里出现 `FuncTorchDynamicLayerFrontMode`/`BackMode` 时（`torch/csrc/autograd/python_function.cpp:1736-1740`），`THPFunction_apply` 在 `:1783-1801` 先检查“是否为 `Function` 子类且没有 `setup_context`”，如果是就直接抛错，**甚至还没走到 `generate_vmap_rule` 的检查**。所以只设 `generate_vmap_rule = True` 不够，必须同时采用新式 `forward` 签名并实现 `setup_context`。

`VmapGood` 通过后，`custom_function_call`（`torch/_functorch/autograd_function.py:75`）的 Vmap 规则会在 `:312-358` 决定使用用户 `vmap`、生成规则，还是报错；生成路径在 `:423-441`，真正包装函数在 `:454-560`。如果在 kwarg 里传 Tensor，`:319-327` 还会直接 `NotImplementedError`；Functionalize 规则目前是未实现（`:444-451`）。

### 11.4.2 AOTAutograd 边界：为什么“自定义 backward”仍然可能被追踪

AOTAutograd 的 `aot_function`（`torch/_functorch/aot_autograd.py:739`）会先追踪前向与反向的联合图，再交给 `partition_fn` 拆成前向/后向图（`:760-765`）。追踪入口在 `aot_dispatch_autograd_graph`（`torch/_functorch/_aot_autograd/graph_capture.py:485`）：它准备 `joint_inputs = (flat_args, fw_metadata.traced_tangents)`（`:501-505`），再调用 `create_joint`（`:513-515`）。

对自定义 `Function`，Functorch 侧用 `AutogradFunctionApply` 高阶算子（`torch/_functorch/autograd_function.py:808`）包住生成的 FX 前向/后向图；它的 `ApplyTemplate` 就是一个新式的 `torch.autograd.Function`（`:826-880`）。编译器返回的 `CompiledFunctionBackward` 则是 `_AOTDispatchAutogradFunctionFactory` 构造出来的（`torch/_functorch/_aot_autograd/runtime_wrappers.py:3566` 与 `:4035`）。

运行真实脚本，观察自定义 `ScaleSquare` 被追踪出的两张图：

```python
import torch, traceback
from torch._functorch.aot_autograd import aot_function

class ScaleSquare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.save_for_backward(x)
        ctx.scale = scale
        return x.square() * scale
    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return 2 * x * ctx.scale * grad_out, None

def custom_fn(a):
    return ScaleSquare.apply(a, 2.0).sum()

seen = []
def compiler(gm, example_inputs):
    seen.append(str(gm))
    return gm.forward

try:
    aot_custom = aot_function(custom_fn, fw_compiler=compiler, bw_compiler=compiler)
    b = torch.tensor([1.0, 2.0], requires_grad=True)
    r = aot_custom(b)
    print("r:", r, "grad_fn:", r.grad_fn)
    r.backward()
    print("b.grad:", b.grad)
    print("graphs:", len(seen))
    for i, gm in enumerate(seen):
        print(f"--- graph {i} ---")
        print(gm)
except Exception as e:
    print(type(e).__name__, e)
    traceback.print_exc(limit=8)
```

```bash
.scratch/pytorch-env/bin/python -W ignore /tmp/ch11_aot_custom.py
```

```text
（节选：省略 `GraphModule()`、空行与尾部提示）
r: tensor(10., grad_fn=<CompiledFunctionBackward>) grad_fn: <torch.autograd.function.CompiledFunctionBackward object at 0x322a3530>
b.grad: tensor([4., 8.])
graphs: 2
--- graph 0 ---
def forward(self, primals_1):
    pow_1 = torch.ops.aten.pow.Tensor_Scalar(primals_1, 2)
    mul = torch.ops.aten.mul.Tensor(pow_1, 2.0);  pow_1 = None
    sum_1 = torch.ops.aten.sum.default(mul);  mul = None
    return (sum_1, primals_1)
--- graph 1 ---
def forward(self, primals_1, tangents_1):
    expand = torch.ops.aten.expand.default(tangents_1, [2]);  tangents_1 = None
    mul_1 = torch.ops.aten.mul.Tensor(primals_1, 2);  primals_1 = None
    mul_2 = torch.ops.aten.mul.Tensor(mul_1, 2.0);  mul_1 = None
    mul_3 = torch.ops.aten.mul.Tensor(mul_2, expand);  mul_2 = expand = None
    return (mul_3,)
```

这里 `ScaleSquare.forward` 和 `backward` 都被展开成 ATen 算子：前向是 `pow -> mul(2.0) -> sum`，反向是 `mul(2) -> mul(2.0) -> mul(tangent)`。所以最终 `r.grad_fn` 是 `CompiledFunctionBackward`，不是 `ScaleSquareBackward`。这不是“AOT 丢失了自定义 Function”，而是 AOT 把它的 Python 公式追踪进了图，再统一包成编译版 Function。

失败边界也很重要：如果 `ScaleSquare.backward` 里保留 `print(grad_out.tolist())`，追踪器会把 `tolist()` 变成 `aten._local_scalar_dense.default`，从而抛出 `DataDependentOutputException aten._local_scalar_dense.default`。我们在另一个包含调试打印的探针上真实触发过这条错误。含义是：**AOT 追踪期间，backward 里不能有依赖张量具体数值的 Python 控制流或标量提取**；需要调试时，把打印移到 eager 路径或用 `torch._dynamo.config` 的图断裂/诊断工具，而不是留在被追踪的公式里。

`aot_module_simplified`（`torch/_functorch/aot_autograd.py:1169`）是 Dynamo 等前端使用的低开销入口（`:1191-1198`）：Dynamo 的函数/模块是静态的，输入输出已解包，因此可以省掉 pytree 开销和部分缓存读取步骤。读编译器问题时，先确认你面对的是 `aot_function` 的完整包装，还是 `aot_module_simplified` 的静态输入路径。

## 11.5 源码落点

把上面的现象对应到源码，可以分成四组。

**A. Python API 与元类**

| 锚点 | 作用 |
|---|---|
| `torch/autograd/function.py:473-487` | `FunctionMeta` 动态生成 `NameBackward`，设置 `_forward_cls` 与 `_autograd_function_id` |
| `torch/autograd/function.py:492-560` | `_SingleLevelFunction` 的 `forward` / `setup_context` / `backward` 契约 |
| `torch/autograd/function.py:593` | `vjp = backward` 别名 |
| `torch/autograd/function.py:607` | `clear_saved_tensors_on_access` 内存优化开关 |
| `torch/autograd/function.py:620` | `boxed_grads_call` 可变梯度列表模式 |
| `torch/autograd/function.py:646-745` | `Function` 基类、`generate_vmap_rule`、`vmap`、`apply` |

**B. Python ↔ C++ 桥**

| 锚点 | 作用 |
|---|---|
| `torch/csrc/autograd/python_function.h:30-33` | `PyNode` 与 `THPFunction` 的相互引用 |
| `torch/csrc/autograd/python_function.h:41` | `PyNode::apply` 重写 |
| `torch/csrc/autograd/python_function.h:81-101` | `THPFunction` 字段：`to_save`、`non_differentiable`、`dirty_tensors` |
| `torch/csrc/autograd/python_function.cpp:173` | `PyNode::apply`：取 GIL、OptionalDeviceGuard、转 Python 参数、调用 `apply`/`apply_boxed`、校验梯度数 |
| `torch/csrc/autograd/python_function.cpp:183-208` | `boxed_grads_call` 路径：把梯度转成可变 list，允许 backward 中释放单个梯度 |
| `torch/csrc/autograd/python_function.cpp:239-247` | 返回梯度数量校验 |
| `torch/csrc/autograd/python_function.cpp:1742` | `THPFunction_apply` 主入口 |
| `torch/csrc/autograd/python_function.cpp:1736-1740` | 检测 functorch TLS 的 dispatch key |
| `torch/csrc/autograd/python_function.cpp:1756` | 检测 `setup_context` 是否被覆盖 |
| `torch/csrc/autograd/python_function.cpp:1783-1801` | functorch 重定向；缺 `setup_context` 时抛错 |
| `torch/csrc/autograd/python_function.cpp:1846-1860` | 创建 `_backward_cls` 实例作为 ctx，并接 `next_edges` |
| `torch/csrc/autograd/python_function.cpp:1889-1924` | 关闭 grad/fw-grad 后调用 forward + setup_context，再进 `process_outputs` |
| `torch/csrc/autograd/python_function.cpp:1955` | `THPFunction_register_hook`：注册 node post-hook |
| `torch/csrc/autograd/python_function.cpp:1940` / `:1964` | `_register_hook_dict` 与 `register_prehook` |

**C. 输出包装、保存与 hook 执行**

| 锚点 | 作用 |
|---|---|
| `torch/csrc/autograd/python_function.cpp:640` | `_mark_dirty` 递增脏输入版本号并检查输出约束 |
| `torch/csrc/autograd/python_function.cpp:738` | `_wrap_outputs` 包装输出张量 |
| `torch/csrc/autograd/python_function.cpp:908` / `:971` | `_get_tensors_to_save` / `_save_variables` |
| `torch/csrc/autograd/python_function.cpp:1271` | `process_outputs`：统一处理新老式输出 |
| `torch/csrc/autograd/python_function.cpp:1322-1329` | 先包装输出再保存 SavedVariable，再触发 node creation hook |
| `torch/autograd/graph.py:105` / `:150` | `Node.register_hook` / `register_prehook` |
| `torch/autograd/graph.py:297-387` | `saved_tensors_hooks` 的 pack/unpack 契约 |
| `torch/autograd/graph.py:499-525` | `node_creation_hook`：节点完整填充后触发 |
| `torch/csrc/autograd/python_cpp_function.cpp:341` / `:363` | 给 C++ Function 注册 post/pre hook |
| `torch/csrc/autograd/python_hook.cpp:52-61` | `_call_hooks`：保持 hook 引用，修复自移除导致崩溃 |
| `torch/csrc/autograd/engine.cpp:900-929` | tensor pre-hook、pre-hook、post-hook 的调用顺序 |
| `torch/csrc/autograd/engine.cpp:1116-1186` | `call_function`：hook、`inputs_copy`、输出梯度校验、post-hook |
| `torch/csrc/autograd/engine.cpp:1224` | `Engine::evaluate_function` 节点调度入口 |

**D. functorch / AOTAutograd**

| 锚点 | 作用 |
|---|---|
| `torch/_functorch/autograd_function.py:36-75` | `CustomFunctionHigherOrderOperator` / `custom_function_call` |
| `torch/_functorch/autograd_function.py:105-173` | Grad/Jvp 规则：生成单层 Function 并 redispatch |
| `torch/_functorch/autograd_function.py:312-358` | Vmap 规则选择与错误消息 |
| `torch/_functorch/autograd_function.py:423-560` | 生成 vmap 规则的包装实现 |
| `torch/_functorch/autograd_function.py:444-451` | Functionalize 规则 NYI |
| `torch/_functorch/autograd_function.py:808-880` | `AutogradFunctionApply` 与 `ApplyTemplate` |
| `torch/_functorch/aot_autograd.py:739-765` | `aot_function` 与联合图/分区说明 |
| `torch/_functorch/aot_autograd.py:826-871` | 首次调用缓存编译结果、执行编译函数 |
| `torch/_functorch/aot_autograd.py:1169-1198` | `aot_module_simplified` 的低开销路径 |
| `torch/_functorch/_aot_autograd/graph_capture.py:485-515` | `aot_dispatch_autograd_graph` 与 `create_joint` |
| `torch/_functorch/_aot_autograd/runtime_wrappers.py:3566` / `:4035` | 构造编译版 `autograd.Function` |
| `torch/csrc/autograd/custom_function.cpp:451-456` | view 的 `IN_CUSTOM_FUNCTION` 元数据 |
| `torch/csrc/autograd/custom_function.cpp:468-478` | 多输出 view 的 `MULTI_OUTPUT_NODE` 元数据 |

读这张表时注意一个不变量：`THPFunction_apply` 的“普通 eager 路径”和“functorch 路径”以 `:1783` 为分叉点；`PyNode::apply` 则只负责反向执行，不负责判断是否处于 functorch 变换中。很多“compile 下梯度不对”的问题，根源在前向分类（输出别名、creation meta）或 AOT 追踪，而不是 `PyNode::apply` 本身。

## 11.6 可跑实验汇总

本章四个实验都可以直接保存为 `/tmp/*.py` 运行（命令见各节）。复现时请站在 `/data/Learning-with-Claude` 根目录，使用固定解释器：

```bash
.scratch/pytorch-env/bin/python -W ignore /tmp/ch11_func_hooks.py
.scratch/pytorch-env/bin/python -W ignore /tmp/ch11_functorch.py
.scratch/pytorch-env/bin/python -W ignore /tmp/ch11_aot_custom.py
.scratch/pytorch-env/bin/python -W ignore /tmp/ch11_creation_meta.py
```

输出分别对应：Function/hooks/新式输出、`vmap/jvp/vjp` 与失败、AOT 联合图、view 的 creation meta。`-W ignore` 只屏蔽 Python 3.14 的 `FutureWarning`，不改变语义。把 `ScaleSquare.backward` 的返回值删掉一个 `None`，会触发 `returned an incorrect number of gradients`（`torch/csrc/autograd/python_function.cpp:239-247`）。

## 11.7 Review / 贡献视角

如果我们要给 `autograd.Function`/functorch 相关路径提交改动，reviewer 通常会追问下面几层。

**改动该放哪一层？** 只是用户侧语义问题，优先写测试和文档，不要动引擎；Python API 规则放 `torch/autograd/function.py`，C++ 桥放 `python_function.cpp`，变换规则放 `torch/_functorch/autograd_function.py`，AOT 元数据/输出别名放 `torch/_functorch/_aot_autograd/`。如果修改 `PyNode::apply`，要同时看 GIL、device guard、`boxed_grads_call`、梯度数量校验与 `compiled_args` 路径。

**测试矩阵至少覆盖什么？**

1. eager 下旧式 `forward(ctx, ...)` 与新式 `forward + setup_context`；
2. `vmap`、`jvp`、`vjp` 各自路径，以及缺少 `setup_context`、缺少 `vmap` rule、kwarg Tensor 的失败；
3. `mark_dirty`、`mark_non_differentiable`、多输出、view、non-contiguous 输入；
4. hooks：pre/post/tensor、返回新梯度、hook 自移除、`saved_tensors_hooks`；
5. AOT：`aot_function` 与 `torch.compile(backend="aot_eager")` 下前后向图数量、输出 `grad_fn`、eager vs compiled 梯度一致性；
6. `gradcheck` 与 `once_differentiable` 等二阶梯度边界。

**BC 与行为风险。** 把“缺 `setup_context`”从运行时隐式失败改成显式报错，会改变旧代码行为；但这是把静默错误变成清晰错误，需要在 PR 描述里说明影响面。修改 hook 顺序、`inputs_copy` 或 `validate_outputs` 会牵扯 `accumulate_grad.cpp` 的引用计数优化（`torch/csrc/autograd/engine.cpp:1156-1171` 有明确注释），不能只看单测。改变 AOT 输出分类会同时影响梯度、storage alias、对象 identity 与 in-place 检查，必须有正向和反向回归测试。

**不要越界。** 只要求某个 Function 在 `vmap` 下工作时，不要顺手改全局 dispatch 规则或 `generate_vmap_rule` 默认值；先确认问题在 Python 规则、C++ 桥还是 AOT 元数据。

## 11.8 踩雷集锦

1. **错误直觉：`Function.apply` 会和其他 ATen 算子一样走普通 Dispatcher。**
   正确认识：它发生在常规 Dispatcher 之前；在 functorch 下由 `custom_function_call` HOP 单独分发（`torch/_functorch/autograd_function.py:36-43`）。所以普通 `TorchDispatchMode` 只看到 Function 内部的 ATen 算子，看不到 `Function.apply` 本身。

2. **错误直觉：`backward` 里的 Python 代码不会被追踪。**
   正确认识：AOTAutograd 会追踪自定义 Function 的 backward 并把公式展开成 ATen 图；`tolist()`、依赖张量值的 `if`、Python 打印都可能引入 `aten._local_scalar_dense` 或数据依赖异常。

3. **错误直觉：设置了 `generate_vmap_rule = True` 就能在 `vmap` 下工作。**
   正确认识：对于 `Function` 子类，functorch 先要求覆盖 `setup_context`（`torch/csrc/autograd/python_function.cpp:1783-1798`），甚至早于 `generate_vmap_rule` 的选择。缺少 `setup_context` 的旧式写法会先报错。

4. **错误直觉：hook 只能观察梯度，不能改写。**
   正确认识：pre-hook 可以返回新的 `grad_outputs`，post-hook 可以返回新的 `grad_inputs`（`torch/autograd/graph.py:105-159`）。因此 hook 也可能破坏下游形状或 device，必须写测试。

5. **错误直觉：`y.grad_fn` 是 view 节点，就说明自定义 backward 丢了。**
   正确认识：`Foo.apply(x).unsqueeze(0)` 的最外层 `grad_fn` 是 `UnsqueezeBackward0`，但 creation meta 仍是 `IN_CUSTOM_FUNCTION`；是否保留自定义梯度要看元数据和下游分类逻辑，不能只看类型名。

6. **错误直觉：多输出 Function 的 view 与单输出同等处理。**
   正确认识：多输出 view 会被标成 `MULTI_OUTPUT_NODE`（`torch/csrc/autograd/custom_function.cpp:468-478`），AOT 对其别名行为的限制不同；修一个单输出 view 的 bug 时不要把多输出语义一起改掉。

## 11.9 进阶层

**1. 编译自动微分（compiled autograd）。** `PyNode` 除了 `apply` 还有 `apply_with_saved_impl`（`torch/csrc/autograd/python_function.cpp:253`）与 `compiled_args` / `apply_with_saved`（`torch/csrc/autograd/python_function.h:42-55`）。编译自动微分需要把 Python backward 的参数、saved variables、hook 信息序列化给图编译器。读这块时，先看 `SavedVariable` 如何打包，再看 `PyNode` 如何重放；不要把它和 AOTAutograd 的“把 backward 追踪成 ATen 图”混为一谈，两者是不同的编译层次。

**2. 内存优化开关。** `clear_saved_tensors_on_access`（`torch/autograd/function.py:607`）让 `ctx.saved_tensors` 首次访问后释放引用；`boxed_grads_call`（`torch/autograd/function.py:620`）让 backward 收到单个可变 list，从而能在执行中弹出单个梯度释放内存。两者都改变了“Python 侧持有引用”的时序，不属于纯性能参数；PR 需要测试峰值内存与引用生命周期，而不是只测数值。

**3. 图捕获与 AOT 的 view 传播。** `ApplyTemplate` 会区分通过 `ctx.save_for_backward` 保存的张量与直接挂在 ctx 上的张量，并在 proxy 上标记 `saved_tensor_with_no_vc_check`（`torch/_functorch/autograd_function.py:836-845`）。这解释了为什么“保存方式”会影响版本检查与编译后的行为。再往上一层，AOT 的输出别名分类（`OutputType`、`alias_of_input`、`custom_function_view`）决定了运行期是重放 view 还是把自定义 backward 追踪进图；Practice C 会完整拆这个案例。

**4. 真实 bug 的读法。** hook 崩溃先看 `_call_hooks` 的引用保持与 Python GC；设备错误看 `PyNode::apply` 的 GIL 与 `OptionalDeviceGuard`；编译后梯度不对，先看追踪图与 creation meta。

## 动手练习

1. 给 `VmapBad` 补上 `setup_context`，观察是否仍需 `generate_vmap_rule`；再故意同时实现 `vmap` 和设置 `generate_vmap_rule=True`，验证 `torch/_functorch/autograd_function.py:329-340` 的互斥报错。
2. 把 `ScaleSquare` 改成返回 `(main, aux)` 两个输出，`aux` 不参与梯度；分别用旧式和新式写法实现，确认 `mark_non_differentiable` 是必须的还是可选的。
3. 在 `ScaleSquare.backward` 中返回一个 shape 不匹配的梯度，观察 engine 的 `validate_outputs` 错误（`torch/csrc/autograd/engine.cpp:1178-1182`）与 Python 侧错误消息。
4. 用 `saved_tensors_hooks` 统计一次 `y.sum().backward()` 中 `pack_hook`/`unpack_hook` 的调用次数，并解释为什么 `ctx.save_for_backward` 与 `ctx.x = x` 的路径不同。
5. 写一个注册后立即在自身内部 `handle.remove()` 的 hook，在 wheel 上运行；说明为什么 `_call_hooks` 需要 `PyDict_Values` 保持引用。

## 本章重点整理

- `Function.apply` 的第一跳是 `THPFunction_apply`；普通 eager 与 functorch 在 `torch/csrc/autograd/python_function.cpp:1783` 分叉。
- `PyNode::apply` 只负责反向执行：GIL、device guard、Python 参数转换、调用 `backward`、校验梯度返回数量。
- `FunctionMeta` 动态生成 `NameBackward`；`setup_context` 是新式写法的必要条件，也是 functorch 对 `Function` 子类的硬要求。
- hooks 有明确顺序：tensor pre-hook → pre-hook → backward → validate outputs → post-hook；hook 可以改写梯度。
- `torch.func` 通过 `custom_function_call` HOP 与每类变换规则工作；AOTAutograd 则把自定义 Function 追踪进联合图，再包成编译版 Function。
- 输出 view 的 `grad_fn` 与 creation meta 可能不同步：`UnsqueezeBackward0` 也可能携带 `IN_CUSTOM_FUNCTION`。

## 自我检核

- [ ] 能画出 `THPFunction_apply → process_outputs → PyNode → engine → PyNode::apply` 的完整路径。
- [ ] 能解释旧式 `forward(ctx, ...)` 与新式 `forward + setup_context` 的差异，以及为什么 functorch 强制新式。
- [ ] 能说出 `PyNode::apply` 中 GIL、device guard、梯度数量校验各自解决什么问题。
- [ ] 能解释 `prehook`、`posthook`、tensor hook 的调用顺序和改写语义。
- [ ] 能说明 `vmap` 缺 `setup_context` 时为什么先于 `generate_vmap_rule` 报错。
- [ ] 能解释 AOTAutograd 下自定义 Function 为什么会变成 `CompiledFunctionBackward`，以及哪些 Python 代码会让追踪失败。
- [ ] 能用 creation meta 解释 `Foo.apply(x).unsqueeze(0)` 的外层 `UnsqueezeBackward0` 为什么仍保留自定义 backward 语义。

## 延伸阅读

- PyTorch 官方文档 *Extending PyTorch — Autograd for non-tensor inputs and outputs*：重点读 `setup_context` 与 `setup_context` 之前的旧式写法差异；对应本章 11.3。
- `torch/autograd/function.py` 的 `Function` 类文档字符串与 `torch/_functorch/autograd_function.py` 的注释：对照读 HOP 与单层 Function 的生成逻辑；对应 11.4。
- `torch/csrc/autograd/python_function.cpp` 的 `THPFunction_apply` 与 `PyNode::apply`：沿行号读参数解包、保存、hook 与梯度校验；对应 11.5。
- GitHub issue #58354 与 `torch/csrc/autograd/python_hook.cpp:52-61`：理解 hook 生命周期与 Python GC 的经典边界；对应 11.8。
- `torch/_functorch/_aot_autograd/` 目录下的 `graph_capture.py`、`runtime_wrappers.py` 与 `collect_metadata_analysis.py`：为 Practice C 和后续编译章节打底。

→ [Ch 12 内存、分配器、设备与 stream](./12-memory-allocator-device-and-stream.md)
