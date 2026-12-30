# 练习 C — 在真实源码里定位一个 autograd/dispatch/内存边界问题

> **目标**：围绕真实 issue #200572 / PR #209217 / commit `4663760e67e`，完成一次从复现、追踪、源码定位到补丁与回归测试的完整练习：修复 AOTAutograd 对“自定义 `autograd.Function` 输出 view”的别名分类，让自定义 backward 在编译路径下与 eager 一致。
> **环境/基线**：源码树 `/data/pytorch`，`version.txt = 2.17.0a0`，HEAD `fd9446a5b80c`（2026-12-22，已包含 `4663760e67e` 的修复）；运行环境 `.scratch/pytorch-env/bin/python`，Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version = 3136e671b665`（不包含修复）；无 GPU。练习中的失败输出在 wheel 2.16 上真实复现；2.17 源码的修复后结果来自已合入提交与测试代码，本机未重编 2.17，相关验证标为 `guided`。
> **前置**：Ch 11 的 Python `Function`/functorch/AOT 边界，Ch 12 的 Storage/别名生命周期，Ch 13 的最小复现与源码考古。

## C.1 背景与动机

AOTAutograd 会把一次前向与反向追踪成联合图（joint graph），再拆成前向图与后向图。前向图返回张量时，运行期 wrapper 需要决定：这个输出是新建张量，还是输入/中间张量的 alias？如果是 alias，它应该“从某个 base 重放 view”，还是“把它当成带自定义 backward 的普通输出，把自定义 backward 追踪进图”？

这个决定由 `torch/_functorch/_aot_autograd/collect_metadata_analysis.py` 的元数据收集阶段做出，结果存成 `OutputAliasInfo.output_type`（定义在 `torch/_functorch/_aot_autograd/schemas.py`）。运行期再根据这个类型选择 handler：

- `OutputType.alias_of_input` → `AliasOfInputHandler`：从输入重放普通 view；
- `OutputType.custom_function_view` → `NoopAliasHandler`：不重放 view，把自定义 backward 保留在追踪图里。

真实 bug 的复现形态很短：定义一个 `forward` 返回 `x.view_as(x)`、`backward` 返回 `gx * 100.0` 的 `Foo`，然后计算 `Fn.apply(x).unsqueeze(0)`。eager 下梯度是 100；AOTAutograd/`torch.compile` 下梯度却变成 1，说明自定义 backward 完全没参与。

根因不是 `Function` 的 backward 写错，也不是 `unsqueeze` 的 kernel 错，而是**最外层 view 掩盖了自定义 Function 的归属**：`y = Foo.apply(x).unsqueeze(0)` 的 `y.grad_fn` 是 `UnsqueezeBackward0`，不是 `FooBackward`。旧分类逻辑只看 `grad_fn` 的类型，于是把 `y` 当成普通输入别名，重放 `unsqueeze`，丢掉了 `Foo` 的 backward。源码树中已合入的修复在 `torch/_functorch/_aot_autograd/collect_metadata_analysis.py:82-98` 增加了 creation meta 检查。

## C.2 精确任务规格

### C.2.1 目标

在不改变 API 的前提下，修复 AOTAutograd 对**单输出自定义 `autograd.Function` 的 view 输出**的别名分类，使其在 `aot_function` 与 `torch.compile(backend="aot_eager")` 下保留自定义 backward，同时不破坏 `mark_dirty` 与多输出 Function 的现有别名行为。

### C.2.2 输入

1. 一个 `torch.autograd.Function` 子类 `Foo`：
   - `forward(ctx, x)` 返回 `x.view_as(x)`（与输入共享 Storage）；
   - `backward(ctx, gx)` 返回 `gx * 100.0`。
2. 两种函数形态：
   - `f1(x) = Foo.apply(x).unsqueeze(0)`；
   - `f2(x) = Foo.apply(x).unsqueeze(0).expand(2, -1)`。
3. 用于回归保护的边界形态：
   - `Dirty`：`forward` 做 `x.mul_(2)` 并 `ctx.mark_dirty(x)`，再返回 `x`；`backward` 返回 `gx * 2`；
   - `Multi`：`forward` 返回两个 view 输出，用于观察 `MULTI_OUTPUT_NODE` 元数据。
4. 一个输入 `x = torch.ones(3, requires_grad=True)`（或 `base * 1` 的非叶子版本，用于 in-place 检查）。

### C.2.3 输出

1. eager 与 AOT 的梯度一致：
   - `f1`：eager 与 AOT 均为 `[100.0, 100.0, 100.0]`；
   - `f2`：eager 与 AOT 均为 `[200.0, 200.0, 200.0]`（`expand` 后求和对两行求和）。
2. `Dirty.apply(x).view(-1)` 与 `Dirty.apply(x); x.relu_(); return x` 在 eager 与 `torch.compile(backend="aot_eager")` 下：
   - 数值一致；
   - 输出与原输入共享 storage；
   - 对象 identity（`out is x`）与 eager 一致。
3. 一个解释性输出：说明为什么 `Foo.apply(x).unsqueeze(0)` 的 `y.grad_fn` 是 `UnsqueezeBackward0` 但仍应被识别为自定义 Function 输出。

### C.2.4 验收标准

1. **负例必须在旧代码上失败**：wheel 2.16 上 `eager grad` 为 `[100, 100, 100]`，`aot grad` 为 `[1, 1, 1]`，`match: False`；`torch.compile(backend="aot_eager")` 同样失败。
2. **测试覆盖正向路径**：修复后 `unsqueeze` 与 `unsqueeze().expand` 两种形态均与 eager 一致；测试使用 `verify_aot_autograd(..., test_mutation=False)`（或等价的 eager/AOT 对照）。
3. **保护别名语义**：`mark_dirty` 输出的 value、storage alias、identity 不回归；不能简单遍历整条 `grad_fn` 链来“找 Function”。
4. **限定范围**：多输出 Function 的 view（`MULTI_OUTPUT_NODE`）不要求在本练习修复，但必须在说明中明确其边界。
5. **代码位置与 diff 规模**：核心改动落在 `torch/_functorch/_aot_autograd/collect_metadata_analysis.py`，测试落在 `test/functorch/test_aotdispatch.py`；保持小 diff，不改全局 dispatcher 默认行为。

### C.2.5 版本与验证约束

- `/data/pytorch` HEAD 已包含 `4663760e67e` 的修复；`git show 4663760e67e^:torch/_functorch/_aot_autograd/collect_metadata_analysis.py` 可查看修复前逻辑。
- 本地 wheel 2.16 仍使用旧逻辑：`hasattr(collect_metadata_analysis, "_is_result_of_custom_autograd_fn")` 为 `False`。
- 本机没有构建 2.17，因此“修复后测试通过”来自已合入提交与测试代码，标为 `guided`，不伪造重编日志。
- 本地 venv 缺少 `expecttest`，直接运行源码树测试会 `ModuleNotFoundError: No module named 'expecttest'`；练习用独立脚本复现核心行为，官方测试入口作为 `guided` 验收命令。

## C.3 期望输出示例（真实可跑）

### C.3.1 最小复现：eager 与 AOT 梯度不一致

把下面脚本保存为 `/tmp/practice_c_repro.py`：

```python
import torch
from torch._functorch.aot_autograd import aot_function

class Foo(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)
    @staticmethod
    def backward(ctx, gx):
        return gx * 100.0

def f(x):
    return Foo.apply(x).unsqueeze(0)

inp = torch.ones(3, requires_grad=True)
eager_out = f(inp)
eager_out.sum().backward()
print("eager grad:", inp.grad.tolist(), "grad_fn:", type(eager_out.grad_fn).__name__)

inp2 = torch.ones(3, requires_grad=True)
compiled = aot_function(f, fw_compiler=lambda gm, ex: gm.forward, bw_compiler=lambda gm, ex: gm.forward)
out = compiled(inp2)
out.sum().backward()
print("aot grad:", inp2.grad.tolist(), "grad_fn:", type(out.grad_fn).__name__)
print("match:", torch.allclose(inp.grad, inp2.grad))

inp3 = torch.ones(3, requires_grad=True)
compiled2 = torch.compile(f, backend="aot_eager")
out2 = compiled2(inp3)
out2.sum().backward()
print("compile aot_eager grad:", inp3.grad.tolist(), "grad_fn:", type(out2.grad_fn).__name__)
print("match:", torch.allclose(inp.grad, inp3.grad))
```

```bash
.scratch/pytorch-env/bin/python -W ignore /tmp/practice_c_repro.py
```

真实输出（wheel 2.16.0+cpu，修复前）：

```text
eager grad: [100.0, 100.0, 100.0] grad_fn: UnsqueezeBackward0
aot grad: [1.0, 1.0, 1.0] grad_fn: UnsqueezeBackward0
match: False
compile aot_eager grad: [1.0, 1.0, 1.0] grad_fn: UnsqueezeBackward0
match: False
```

这组输出直接满足“负例在旧代码上失败”。eager 的 `grad_fn` 也是 `UnsqueezeBackward0`，但 eager 仍能沿着 autograd 图的 `next_functions` 找到 `FooBackward`；AOT 在追踪前就按输出类型分类，丢掉了 `Foo` 的 backward。

### C.3.2 对照：直接 `Foo.apply(x)` 是正常的

为了确认问题只在“view 输出”而不在 `Foo` 本身，可以运行一个对照：

```python
import torch
from torch._functorch.aot_autograd import aot_function

class Foo(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return x.view_as(x)
    @staticmethod
    def backward(ctx, gx): return gx * 100.0

def direct(x): return Foo.apply(x)
def viewed(x): return Foo.apply(x).unsqueeze(0)

for name, f in (("direct", direct), ("viewed", viewed)):
    inp = torch.ones(3, requires_grad=True)
    out = aot_function(f, lambda gm, ex: gm.forward)(inp)
    out.sum().backward()
    print(name, "aot grad:", inp.grad.tolist())
```

```bash
.scratch/pytorch-env/bin/python -W ignore /tmp/practice_c_direct.py
```

```text
direct aot grad: [100.0, 100.0, 100.0]
viewed aot grad: [1.0, 1.0, 1.0]
```

直接输出 `Foo.apply(x)` 在 2.16 上已经是 100（由更早的 #102992 修复覆盖）；加上 `unsqueeze(0)` 后退化成 1。这把范围锁定在“输出 view 的分类”，而不是 `Function` 本身或 AOT 的 backward 执行。

### C.3.3 边界：`unsqueeze().expand()` 与 in-place 语义

`unsqueeze().expand(2, -1)` 同样失败，且 `expand` 会把梯度放大 2 倍：

```text
unsqueeze eager: [100.0, 100.0, 100.0] aot: [1.0, 1.0, 1.0] match: False
unsqueeze_expand eager: [200.0, 200.0, 200.0] aot: [2.0, 2.0, 2.0] match: False
dirty_view value match: True storage alias: True identity match: True
dirty_relu_ value match: True storage alias: True identity match: True
```

（来自 `/tmp/practice_c_extra.py` 的真实输出；`Dirty` 的 `mark_dirty` 路径在 2.16 上本来就是正确的，修复时不能破坏它。）

另一个重要边界是非叶子输入上的 in-place 行为：

```text
eager error: RuntimeError Output 0 of Unsqueeze is a view and is being modified inplace. This view was created inside a custom Function ...
aot ok [[2.0, 2.0, 2.0]] x: [2.0, 2.0, 2.0]
```

（来自 `/tmp/practice_c_inplace2.py` 的真实输出节选，输入为 `base * 1` 的非叶子 Tensor。）修复前，eager 禁止在自定义 Function 的 view 输出上 in-place，而编译后的输出被重建为普通 view，竟然允许 `out.mul_(2)` 并改写了输入。提交的 BC 说明指出：修复后编译路径也应对齐 eager 的 “is a view and is being modified inplace” 错误。这条证据说明该 bug 不只是梯度错，还涉及**内存别名与 in-place 安全契约**。

修复后的期望（`guided`，本地未重编 2.17）：

```text
eager grad: [100.0, 100.0, 100.0] grad_fn: UnsqueezeBackward0
aot grad: [100.0, 100.0, 100.0] grad_fn: UnsqueezeBackward0
match: True
compile aot_eager grad: [100.0, 100.0, 100.0] grad_fn: UnsqueezeBackward0
match: True
```

## C.4 5 步完成源码定位与修复

### 第 1 步：固定版本并建立旧代码的失败基线

运行 C.3.1 的复现脚本，记录 eager、`aot_function`、`torch.compile(backend="aot_eager")` 三组输出。确认：

- wheel 的 `git_version` 是 `3136e671b665`，不是 `/data/pytorch` 的 HEAD；
- Python 侧检查旧逻辑：

```python
import torch
import inspect
import torch._functorch._aot_autograd.collect_metadata_analysis as m
print(torch.__version__, torch.version.git_version)
print("has helper:", hasattr(m, "_is_result_of_custom_autograd_fn"))
src = inspect.getsource(m.run_functionalized_fw_and_collect_metadata)
print("mentions IN_CUSTOM_FUNCTION:", "IN_CUSTOM_FUNCTION" in src)
```

真实输出：

```text
2.16.0+cpu 3136e671b6655d0fc6b0ac390914ce030fdb473c
has helper: False
mentions IN_CUSTOM_FUNCTION: False
```

这一步证明我们面对的是“旧代码”，而不是 2.17 源码树。把输出保存到练习记录里，作为“测试在旧代码上失败”的证据。

### 第 2 步：用 creation meta 解释为什么 `grad_fn` 不够

运行下面的元数据探针：

```python
import torch

class Foo(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return x.view_as(x)
    @staticmethod
    def backward(ctx, gx): return gx * 100.0

class Dirty(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x.mul_(2); ctx.mark_dirty(x); return x
    @staticmethod
    def backward(ctx, gx): return gx * 2

class Multi(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return x.view_as(x), x.view_as(x) + 1
    @staticmethod
    def backward(ctx, g1, g2): return g1 + g2

def show(name, t):
    meta = torch._C._autograd._get_creation_meta(t) if t._is_view() else None
    print(name, "grad_fn:", type(t.grad_fn).__name__, "is_view:", t._is_view(), "meta:", meta)

x = torch.ones(3, requires_grad=True) * 1
show("direct Foo", Foo.apply(x))
show("Foo.unsqueeze", Foo.apply(x).unsqueeze(0))
show("Dirty direct", Dirty.apply(x))
show("Dirty.view", Dirty.apply(x).view(-1))
y, z = Multi.apply(x)
show("Multi out0", y)
show("Multi.view", y.unsqueeze(0))
```

```bash
.scratch/pytorch-env/bin/python -W ignore /tmp/practice_c_meta_compact.py
```

```text
direct Foo grad_fn: FooBackward is_view: True meta: CreationMeta.IN_CUSTOM_FUNCTION
Foo.unsqueeze grad_fn: UnsqueezeBackward0 is_view: True meta: CreationMeta.IN_CUSTOM_FUNCTION
Dirty direct grad_fn: DirtyBackward is_view: False meta: None
Dirty.view grad_fn: ViewBackward0 is_view: True meta: CreationMeta.DEFAULT
Multi out0 grad_fn: MultiBackward is_view: True meta: CreationMeta.MULTI_OUTPUT_NODE
Multi.view grad_fn: UnsqueezeBackward0 is_view: True meta: CreationMeta.MULTI_OUTPUT_NODE
```

三个结论：

- `Foo.unsqueeze` 的 `grad_fn` 是普通 view 节点，但 meta 是 `IN_CUSTOM_FUNCTION`。这正是修复要利用的信号。
- `Dirty`/`Dirty.view` 的 meta 不是 `IN_CUSTOM_FUNCTION`（`mark_dirty` 的直接输出甚至不是 view），所以不能用“是否 view + 任意 meta”来一概而论。
- `Multi` 的 view 是 `MULTI_OUTPUT_NODE`；提交说明明确指出它不在本次修复范围，因为多输出的 view 语义需要单独处理。

### 第 3 步：定位 AOT 输出分类与 handler

在 `/data/pytorch` 读三个文件：

1. `torch/_functorch/_aot_autograd/collect_metadata_analysis.py`：
   - 修复后的辅助函数 `_is_result_of_custom_autograd_fn` 在 `:82-98`；
   - 输出分类把满足条件的置为 `OutputType.custom_function_view`（`:539-548`）。
2. `torch/_functorch/_aot_autograd/schemas.py:80-83`：`custom_function_view` 的注释说明“输出是 alias，但有自定义 backward；不应重放 view，而应把 backward 追踪进图”。
3. `torch/_functorch/_aot_autograd/runtime_wrappers.py:344-361`：`custom_function_view` 使用 `NoopAliasHandler`，而 `alias_of_input` 使用 `AliasOfInputHandler`。

修复前旧逻辑（用 `git show 4663760e67e^:...` 核实）只看 `grad_fn`：

```python
is_result_of_custom_autograd_fn = False
# Need to check for both custom cpp (CppFunction) and python (BackwardCFunction)
# autograd fns
if type(grad_fn).__name__ == "CppFunction":
    is_result_of_custom_autograd_fn = True
if isinstance(grad_fn, torch.autograd.function.BackwardCFunction):
    is_result_of_custom_autograd_fn = True
# ...
elif curr_storage in inp_storage_refs and grad_fn is not None and is_result_of_custom_autograd_fn:
    output_type = OutputType.custom_function_view
```

对于 `Foo.apply(x).unsqueeze(0)`，`grad_fn` 是 `UnsqueezeBackward0`，既不是 `CppFunction` 也不是 `BackwardCFunction`，所以走 `alias_of_input`；运行期重放 `unsqueeze`，自定义 backward 丢失。

### 第 4 步：设计判定条件并实现最小补丁

目标判定：

```text
是自定义 Function 输出/视图
  = grad_fn 本身是 CppFunction 或 BackwardCFunction
    OR (o 是 view 且 o 的 creation meta == IN_CUSTOM_FUNCTION)
```

为什么不能直接遍历 `grad_fn` 链去找 `FooBackward`？提交信息记录了一个重要的 review 经验：早期版本沿单输入 `grad_fn` 链向上走，结果会穿过 in-place / `mark_dirty` 节点，导致 `Dirty` 输出的 storage alias 与对象 identity 被破坏；另一个方案只看 `o._base.grad_fn`，但当 `Foo.apply(x)` 与最终输出之间还有多层 view（如 `unsqueeze().expand()`）时会看不到 Function。`IN_CUSTOM_FUNCTION` 是 autograd 在创建 view 时写入的元数据（`torch/csrc/autograd/custom_function.cpp:451-456`），它正好描述“这个 view 来自自定义 Function”，不需要猜 `grad_fn` 链。

把补丁放在 `collect_metadata_analysis.py`：新增 `_is_result_of_custom_autograd_fn`，并将分类条件从旧布尔量替换为函数调用。不要改 `schemas.py` 的枚举定义，不要改运行期 handler，也不要改 Dispatcher。

### 第 5 步：写回归测试并在旧/新代码上验证

在 `test/functorch/test_aotdispatch.py` 加两个测试（完整代码见 C.6）。运行：

```bash
# guided：需要匹配源码版本的可运行测试环境
python test/functorch/test_aotdispatch.py -k test_view_of_custom_autograd_function_output_aliasing_input
python test/functorch/test_aotdispatch.py -k test_mark_dirty_custom_autograd_function_output_still_aliases_input
python test/functorch/test_aotdispatch.py -k autograd_function
python test/functorch/test_aotdispatch.py -k alias
python test/functorch/test_aotdispatch.py -k custom
```

验收时要证明：

- 新测试在旧代码上失败（提交说明记录了两个失败：`unsqueeze` 与 `unsqueeze_expand`）；
- 新测试在修复后通过；
- `mark_dirty` 测试在修复前后都保持 alias/identity；
- `autograd_function`、`alias`、`custom` 切片不回归；
- `torch.compile(backend="aot_eager")` 与 `aot_function` 两条路径都覆盖。

## C.5 卡点提示

1. **先核对 `grad_fn`，再看 meta。** `Foo.apply(x).unsqueeze(0)` 的 `grad_fn` 是 `UnsqueezeBackward0`，这是正常的；不要因为类型名不是 `FooBackward` 就断言自定义 backward 丢失。线索在 `torch._C._autograd._get_creation_meta(o)`。
2. **不要沿 `grad_fn` 链暴力搜索。** 链上可能经过 `mark_dirty`、in-place 或中间 view；按 `grad_fn` 链回溯会改变 `Dirty` 的 alias/identity 语义，也可能漏掉多层 view 后面的 Function。用 creation meta。
3. **确认 `mark_dirty` 的 meta 不同。** 运行 C.4 的探针，你会看到 `Dirty.view` 是 `DEFAULT`，`Multi.view` 是 `MULTI_OUTPUT_NODE`；只有 `IN_CUSTOM_FUNCTION` 是本次要识别的标记。
4. **直接 `Foo.apply(x)` 已经正常。** 先跑对照（direct 100 vs viewed 1），避免把问题误判为 `Function` 本身或 AOT 的整体 backward；把范围缩到“view 输出分类”。
5. **完成 `expand` 与 `compile` 双重验证。** 只测 `unsqueeze` 可能漏掉 `expand` 的多行梯度；只测 `aot_function` 可能漏掉 Dynamo + `aot_eager` 路径。`verify_aot_autograd` 与 `self.subTest` 是合适的形式。

## C.6 参考解答

<details>
<summary>参考解答（真实 commit `4663760e67e`）</summary>

### 根因总结

AOTAutograd 在 `run_functionalized_fw_and_collect_metadata` 中按输出 `grad_fn` 判断它是否来自自定义 `autograd.Function`。修复前只识别 `CppFunction` 与 `BackwardCFunction`。当输出是 `Fn.apply(x)` 的 view 时，最外层 `grad_fn` 是普通 view 节点，分类落到 `alias_of_input`；运行期走 `AliasOfInputHandler`，从输入重放普通 view，自定义 backward 没有进入追踪图，梯度从 100 退化为 1。

修复后新增 `_is_result_of_custom_autograd_fn(o, grad_fn)`：保留对 `CppFunction` 与 `BackwardCFunction` 的识别，同时识别“`o` 是 view 且 `_get_creation_meta(o) == CreationMeta.IN_CUSTOM_FUNCTION`”。`mark_dirty` 输出不是 view，且 `Dirty.view` 的 meta 是 `DEFAULT`；多输出 view 是 `MULTI_OUTPUT_NODE`，都不会被这个条件误捕获。

### 核心 diff

```diff
+def _is_result_of_custom_autograd_fn(o: Tensor, grad_fn: Any) -> bool:
+    # Need to check for both custom cpp (CppFunction) and python (BackwardCFunction)
+    # autograd fns
+    if type(grad_fn).__name__ == "CppFunction" or isinstance(
+        grad_fn, torch.autograd.function.BackwardCFunction
+    ):
+        return True
+    # A view of a single-output custom Function's output, e.g.
+    # `Fn.apply(x).unsqueeze(0)`, has an ordinary view grad_fn, but autograd tags it
+    # IN_CUSTOM_FUNCTION. Honor the custom backward instead of regenerating it from
+    # the input as a plain alias. Outputs of a multi-output Function are tagged
+    # MULTI_OUTPUT_NODE and are not covered.
+    return (
+        o._is_view()
+        and torch._C._autograd._get_creation_meta(o)
+        == torch._C._autograd.CreationMeta.IN_CUSTOM_FUNCTION
+    )
...
-            is_result_of_custom_autograd_fn = False
-            # Need to check for both custom cpp (CppFunction) and python (BackwardCFunction)
-            # autograd fns
-            if type(grad_fn).__name__ == "CppFunction":
-                is_result_of_custom_autograd_fn = True
-            if isinstance(grad_fn, torch.autograd.function.BackwardCFunction):
-                is_result_of_custom_autograd_fn = True
...
-                and is_result_of_custom_autograd_fn
+                and _is_result_of_custom_autograd_fn(o, grad_fn)
```

对应源码位置：

- 新增函数：`torch/_functorch/_aot_autograd/collect_metadata_analysis.py:82-98`；
- 分类调用：`torch/_functorch/_aot_autograd/collect_metadata_analysis.py:539-548`；
- 枚举定义：`torch/_functorch/_aot_autograd/schemas.py:80-83`；
- handler 选择：`torch/_functorch/_aot_autograd/runtime_wrappers.py:344-361`。

### 新增回归测试

以下两段来自 `test/functorch/test_aotdispatch.py:2346-2401`（当前源码树）：

```python
    def test_view_of_custom_autograd_function_output_aliasing_input(self):
        class Foo(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.view_as(x)

            @staticmethod
            def backward(ctx, gx):
                return gx * 100.0

        for name, f in (
            ("unsqueeze", lambda x: Foo.apply(x).unsqueeze(0)),
            ("unsqueeze_expand", lambda x: Foo.apply(x).unsqueeze(0).expand(2, -1)),
        ):
            with self.subTest(name):
                inp = [torch.ones(3, requires_grad=True)]
                self.verify_aot_autograd(f, inp, test_mutation=False)

    def test_mark_dirty_custom_autograd_function_output_still_aliases_input(self):
        class Dirty(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                x.mul_(2)
                ctx.mark_dirty(x)
                return x

            @staticmethod
            def backward(ctx, gx):
                return gx * 2

        def view_of_dirty(x):
            return Dirty.apply(x).view(-1)

        def relu_after_dirty(x):
            Dirty.apply(x)
            x.relu_()
            return x

        for f in (view_of_dirty, relu_after_dirty):
            for compile_fn in (
                lambda f: aot_function(f, nop),
                lambda f: torch.compile(f, backend="aot_eager"),
            ):
                with self.subTest(f.__name__):
                    base_ref = torch.randn(3, requires_grad=True)
                    x_ref = base_ref * 1
                    x_cmp = base_ref.detach().clone().requires_grad_() * 1
                    out_ref = f(x_ref)
                    out_cmp = compile_fn(f)(x_cmp)
                    self.assertEqual(out_cmp, out_ref)
                    self.assertEqual(x_cmp, x_ref)
                    self.assertEqual(
                        out_cmp.untyped_storage().data_ptr(),
                        x_cmp.untyped_storage().data_ptr(),
                    )
                    self.assertEqual(out_cmp is x_cmp, out_ref is x_ref)
```

第一个测试覆盖 `unsqueeze` 与 `unsqueeze().expand`，并分别用 `subTest` 报告失败；第二个测试在 `aot_function` 与 `torch.compile(backend="aot_eager")` 下检查 `mark_dirty` 输出的 value、输入 value、storage alias 与对象 identity，防止按 `grad_fn` 链回溯的错误修复破坏别名语义。

### 验证证据与边界

- **旧代码真实失败（本机 wheel 2.16）**：C.3.1 输出 `eager grad: [100...]`、`aot grad: [1...]`、`match: False`；`torch.compile(backend="aot_eager")` 同样失败。C.3.2 对照显示 direct 为 100、viewed 为 1。C.3.3 显示 `expand` 为 `[200...]` vs `[2...]`，且 `mark_dirty` alias/identity 在 2.16 上正确。
- **提交自带证据**：commit `4663760e67e` 的 PR 描述记录“新测试在无改动时有 2 个失败，有改动后通过”，并给出 `autograd_function`、`alias`、`custom` 切片通过的记录。这是提交者运行结果，不是本机重跑。
- **本机测试入口边界**：直接运行 `/data/pytorch/test/functorch/test_aotdispatch.py` 会因 venv 缺 `expecttest` 失败（`ModuleNotFoundError: No module named 'expecttest'`，导入链在 `torch/testing/_internal/common_utils.py:60`），且 wheel 2.16 与源码 2.17 不一致。
- **修复后本地复现**：本机未重编 2.17；按修复后的分类逻辑，C.3.1 的期望输出为 `aot grad: [100...]`、`match: True`（`guided`）。验收应以提交测试在对应源码构建上的结果为准。

### 给 reviewer 的 PR 摘要模板

```text
Fix AOTAutograd classification for views of single-output custom autograd.Function outputs.

Problem:
- `Fn.apply(x).unsqueeze(0)` has outer grad_fn `UnsqueezeBackward0`.
- Metadata collection only checked `CppFunction` / `BackwardCFunction`, so it classified
  the output as `alias_of_input`, replayed a plain view, and dropped the custom backward.
- Eager grad was 100/200; AOT grad was 1/2.

Fix:
- Identify views tagged `CreationMeta.IN_CUSTOM_FUNCTION` in addition to direct custom
  Function grad_fn.
- Do not walk the grad_fn chain: that also passes through in-place/mark_dirty nodes and
  breaks alias/identity semantics.
- Multi-output Function views (`MULTI_OUTPUT_NODE`) are out of scope.

Tests:
- Add view regression for `unsqueeze` and `unsqueeze().expand`.
- Add mark_dirty alias/identity regression for aot_function and aot_eager.
- Verify gradient and storage/identity behavior match eager.
```

</details>

## C.7 加分挑战

1. **C++ 自定义 Function 版本。** 用 `torch.library` 或 C++ `torch::autograd::Function` 构造一个返回 view 的自定义算子，复用同一判定逻辑，验证 `CppFunction` 分支与 view meta 分支。验收：eager 与 AOT 梯度一致，且 `mark_dirty` 不受影响。
2. **多输出 Function 的 view。** 构造返回两个 view 的 `Multi`，观察 `MULTI_OUTPUT_NODE`。分析要让它的 AOT 梯度正确需要哪些额外信息（例如每个输出的 backward 对应关系、view replay 是否可逆），并写出你认为安全的 RFC/issue 描述；不要直接修改本次修复去覆盖它。
3. **in-place 语义回归。** 用非叶子输入运行 C.3.3 的 `out.mul_(2)` 对照，确认修复后 compiled 与 eager 都抛出 “is a view and is being modified inplace” 类错误；写成测试时匹配稳定错误片段。验收：不再出现 compiled 静默改写输入的情况。
4. **AOT 缓存与测试列表。** 阅读 `test/functorch/test_aotdispatch.py:16156-16165` 的 `FAILING_CACHE_TESTS`（`test_view_of_custom_autograd_function_output_aliasing_input` 在 `:16161`），解释为什么本地定义的 `autograd.Function` 会绕过 AOTAutograd 缓存，以及测试为什么要加入该列表。
5. **更广的别名审计。** 搜索 `torch/_functorch/_aot_autograd/collect_metadata_analysis.py` 中所有 `OutputType` 分支（`alias_of_input`、`is_input`、`alias_of_intermediate`、`custom_function_view`），列出每种分支的运行期 handler 与可能的 mutation/identity 风险。验收：产出一张“输出类型 → handler → 何时重放 view”的表格，并用至少 2 个最小脚本验证。

## C.8 提交前检查表

- [ ] 我能在 wheel 2.16 上复现 `eager=100`、`aot=1`、`match: False`，并保留命令与输出。
- [ ] 我能用 `_get_creation_meta` 解释 `Foo.unsqueeze` 为什么是 `IN_CUSTOM_FUNCTION`，而 `Dirty.view` 是 `DEFAULT`、`Multi.view` 是 `MULTI_OUTPUT_NODE`。
- [ ] 我没有通过遍历 `grad_fn` 链来识别 Function；修复基于 creation meta，并说明为什么链式遍历会破坏 `mark_dirty` 的 alias/identity。
- [ ] 补丁只改 `torch/_functorch/_aot_autograd/collect_metadata_analysis.py` 的分类逻辑，没有改全局 dispatcher 默认行为或 schema 枚举。
- [ ] 新测试覆盖 `unsqueeze`、`unsqueeze().expand`、`mark_dirty`、`aot_function` 与 `aot_eager`。
- [ ] 我能说明修复前测试为什么失败、修复后为什么通过，以及多输出 view 为什么不在本次范围。
- [ ] 我记录了环境边界：本机 wheel 2.16 与源码 2.17 不一致、缺少 `expecttest`、未重编 2.17，修复后验证标 `guided`。
- [ ] PR 描述包含根因、最小 diff、测试证据、BC 说明（in-place view 行为向 eager 对齐）与未覆盖范围。
- [ ] 若使用 AI 辅助，按 `AI_POLICY.md` 披露并确保人类能逐行解释与承担责任。

→ [Ch 14 nn.Module、协议与 Python 前端](./14-nn-module-protocols-and-python-frontend.md)
