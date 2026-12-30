# 练习 E — PR review 模拟：在“看起来对”的补丁里找 blocking 问题

> **目标**：扮演 PyTorch `module: inductor` / `oncall: pt2` 的维护者，审一份“解决真实 issue，但补丁和测试都有缺口”的教学候选 PR；写出有证据、可执行的 review comments、测试计划和最终决策（request changes / approve / close）。
>
> **环境/基线**：源码树 `/data/pytorch`（`2.17.0a0`，HEAD `fd9446a5b80c`，2026-12-22）；运行环境 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665`，无 GPU）。本练习的候选 diff 是**教学合成 diff**，不是真实上游 commit；真实修复为 `8ec4aa6ac05` / PR #198601，真实 issue 为 #198555。
>
> **前置**：[Ch 20 写回归测试](./20-writing-regression-tests-maintainers-trust.md)、[Ch 22 BC 与弃用](./22-backward-compatibility-and-deprecation.md)、[Ch 23 PR 形状与描述](./23-pr-shape-description-and-review.md)、[Ch 24 以维护者身份 review](./24-reviewing-code-as-a-maintainer.md)。

---

## E.1 场景设定

你是 PyTorch Inductor CPU codegen 的维护者。一个贡献者提交了 PR，标题为：

```text
[inductor][cpu] Fix neg and abs of integer minimum like eager
```

PR 描述里写：

```text
Fixes #198555

## BC-breaking?
No

## Summary (human written only)
Inductor 的 CPU codegen 对整数最小值生成 `-x` / `std::abs(x)`，
与 eager 的 wrap 语义不一致。本 PR 让 int32/int64 的 neg/abs
先转换成 unsigned 再取负，修复 argmax / abs 比较 / fmod 崩溃。

## Test plan
新增 test_neg_abs_int_min_wraps，在 CPU 上跑 int32/int64。
```

PR 声称修的是 `INT_MIN`，但你要像维护者一样，**先看契约、再看 diff、再看测试**。不要因为标题写了“Fix”就默认它修全了。

### E.1.1 教学候选 diff（合成，用于 review）

请先不要看真实修复；把下面这份 diff 当成待审补丁：

```diff
diff --git a/torch/_inductor/codegen/cpp.py b/torch/_inductor/codegen/cpp.py
@@ class CppOverrides(OpOverrides):
     @staticmethod
     def abs(x):
         if isinstance(x, CppCSEVariable) and x.dtype in (
             torch.uint8,
             torch.uint16,
             torch.uint32,
             torch.uint64,
         ):
             return f"{x}"
+        if x.dtype in (torch.int32, torch.int64):
+            # Wrap INT_MIN like eager.
+            return f"{x} < 0 ? -({x}) : {x}"
         return f"std::abs({x})"

     @staticmethod
     def neg(x):
+        if x.dtype in (torch.int64,):
+            return f"decltype({x})(-static_cast<std::make_unsigned_t<decltype({x})>>({x}))"
         return f"decltype({x})(-{x})"

diff --git a/test/inductor/test_cpu_repro.py b/test/inductor/test_cpu_repro.py
@@ class CPUReproTests(TestCase):
+    def test_neg_abs_int_min_wraps(self):
+        x = torch.tensor(
+            [torch.iinfo(torch.int32).min + 1, 1, -3, 7],
+            dtype=torch.int32,
+        )
+        for fn in (lambda t: -t, lambda t: t.abs()):
+            self.common(fn, (x,))
```

这份候选 diff 有多个问题：有的会让补丁继续错，有的会让测试假绿，有的会让代码在非预期输入上崩溃。你的任务是找出它们，并写成 reviewer 能执行的 comments。

## E.2 维护者的读 diff 顺序

不要从 diff 第一行开始“顺着读”；按下面的顺序更省时间：

```text
1. 读 PR 描述/issue：契约是什么？边界是什么？
2. 读测试：它到底证明了什么？旧代码会失败吗？
3. 读核心 diff：每一行对应哪条契约？
4. 查调用点/类型约束：CppCSEVariable 还是普通表达式？
5. 查相邻 dtype/backend/路径：int8/int16/float/uint？SIMD？
6. 查历史先例：git log -S / 同文件旧修复
7. 写 review：blocking / question / nit 分开
```

### E.2.1 先读真实源码上下文

在 `/data/pytorch` 只读查看当前实现：

```bash
cd /data/pytorch
nl -ba torch/_inductor/codegen/cpp.py | sed -n '752,800p'
nl -ba test/inductor/test_cpu_repro.py | sed -n '2970,3000p'
```

当前代码（真实 HEAD）关键点：

- `torch/_inductor/codegen/cpp.py:756` 是 `CppOverrides.abs`；
- `torch/_inductor/codegen/cpp.py:757` 先处理 unsigned dtypes；
- `torch/_inductor/codegen/cpp.py:766-773` 处理 int8/int16/int32/int64，调用 `CppOverrides.neg(x)`；
- `torch/_inductor/codegen/cpp.py:787` 是 `CppOverrides.neg`；
- `torch/_inductor/codegen/cpp.py:788` 先做 `isinstance(x, CppCSEVariable)` 判断；
- `torch/_inductor/codegen/cpp.py:789-792` 对 int32/int64 用 `DTYPE_TO_CPP` + unsigned cast；
- `test/inductor/test_cpu_repro.py:2980` 是真实 `test_neg_abs_int_min_wraps`，参数化 4 个 dtype 并遍历 `simd_lengths_to_test()`。

注意：你在 review 候选 diff 时，应把“当前真实代码”当作**参照/后续修复**，而不是说候选 diff 已经包含了当前代码。教学目的是让你体验“从差一版本的补丁里发现问题”。

## E.3 逐项审查

### E.3.1 契约：eager 的 `abs(INT_MIN)` 到底是什么？

先用本机 wheel 验证 eager 行为（版本与源码树不同，但语义可作为参照）：

```python
import torch

for dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
    mn = torch.iinfo(dtype).min
    x = torch.tensor([mn], dtype=dtype)
    print(dtype, "min=", mn, "neg=", (-x).item(), "abs=", x.abs().item())
```

本机实测（`torch 2.16.0+cpu`）：

```text
torch.int8 min= -128 neg= -128 abs= -128
torch.int16 min= -32768 neg= -32768 abs= -32768
torch.int32 min= -2147483648 neg= -2147483648 abs= -2147483648
torch.int64 min= -9223372036854775808 neg= -9223372036854775808 abs= -9223372036854775808
```

关键契约：**eager 对所有 signed integer 的 `INT_MIN` 取负/绝对值都 wrap 回 `INT_MIN`**。Inductor CPU 必须与 eager 一致。

候选 diff 只处理 int32/int64 `abs` 与 int64 `neg`；它没有处理 int8/int16 `abs`，也没有处理 int32 `neg`。这不是“可以以后再补”的小问题：一旦 PR 声称“like eager”，测试或实现必须覆盖同一个契约的全部 signed dtype。

### E.3.2 候选 `abs` 的 bug：`-({x})` 仍然是 signed overflow

候选 diff：

```python
return f"{x} < 0 ? -({x}) : {x}"
```

当 `x == INT_MIN` 时，`-x` 在 C++ 中仍是有符号溢出（UB），和原来的 `std::abs` 一样。正确方向是调用已经修好的 `CppOverrides.neg(x)`（或走 unsigned 转换），而不是在 `abs` 里重写一个有问题的负号。

维护者 comment 应该写成：

```text
Blocking: `abs` 的负分支仍然生成 `-({x})`。当 x == INT_MIN 时这仍是 signed overflow/UB，
和本 PR 要修的根因相同。请复用 `CppOverrides.neg(x)` 或先转 unsigned，确保
abs(INT_MIN) 与 eager 一致。
```

这不是风格问题；它直接否定“修复了 INT_MIN”的契约。

### E.3.3 候选 `neg` 的 bug：只处理 int64，漏掉 int32

候选 diff 只对 `torch.int64` 做 unsigned 转换，int32 仍走 `decltype({x})(-{x})`。`INT_MIN` 在 int32 上同样会溢出（真实 issue #198555 的复现就包括 int32/int64）。

Reviewer 应该要求：用同一个不变量覆盖所有会溢出的 signed 类型，或明确说明为什么 int32 不需要（例如先确认 C++ 提升规则；但 `-int32_t` 仍在 int 范围，`INT_MIN` 会溢出）。

### E.3.4 候选 `abs` 的 bug：int8/int16 完全没有覆盖

候选 diff 的 `abs` 只在 `x.dtype in (torch.int32, torch.int64)` 时分支；int8/int16 继续走 `std::abs(x)`。在 C++ 中，`std::abs` 对 `int8_t`/`int16_t` 会做整型提升到 `int`，`std::abs(-128)` 返回 `128`（int），而不是 eager 的 `-128`（int8 wrap）。

这是一个“看起来只差两个 dtype，实际是契约不完整”的问题。维护者应该问：

```text
Question/Blocking: 为什么只处理 int32/int64？eager 对 int8/int16 的 abs(INT_MIN)
同样 wrap。请给出 int8/int16 的 before/after，或说明它们在 Inductor 中被提升后的正确语义。
```

### E.3.5 候选代码的类型假设：`x.dtype` 不一定存在

候选 diff 写 `if x.dtype in (...)`，没有先判断 `isinstance(x, CppCSEVariable)`。当前真实实现（`torch/_inductor/codegen/cpp.py:788`）对 `neg` 先做 `dtype = x.dtype if isinstance(x, CppCSEVariable) else None`。

在 Inductor codegen 里，`x` 可能是 `CppCSEVariable`、字符串表达式或常量；直接访问 `.dtype` 可能抛 `AttributeError`，或者把非 CSE 表达式误当有 dtype 的对象。Reviewer 应要求：

```text
Blocking: `x` 不保证是 `CppCSEVariable`。请像 `neg()` 一样先判断类型，
或证明所有调用点都只传 `CppCSEVariable`。否则在非 CSE 表达式上会 AttributeError。
```

### E.3.6 候选 `neg` 的 C++ 类型写法：`decltype(x)` 可能带 const/ref，且可读性差

候选 diff：

```cpp
decltype(x)(-static_cast<std::make_unsigned_t<decltype(x)>>(x))
```

问题：

- `decltype` 可能包含 `const` 或引用，`std::make_unsigned_t<const int32_t>` 的类型行为与预期不同；
- 真实实现使用 `DTYPE_TO_CPP[dtype]` 得到精确 C++ 类型（`torch/_inductor/codegen/cpp.py:791`），更清晰；
- 重复写复杂的 cast 表达式，维护者难以确认它与 `CppOverrides.neg` 的其他分支一致。

这可以是 blocking（正确性/可维护性）或 question（请证明 `decltype` 在所有调用点都是非 const/ref 的纯类型）。维护者应要求用 `DTYPE_TO_CPP` 或复用 helper，并加注释说明 wrap 语义。

### E.3.7 测试假绿：输入没有碰到 INT_MIN

候选测试：

```python
x = torch.tensor([torch.iinfo(torch.int32).min + 1, 1, -3, 7], dtype=torch.int32)
```

它用的是 `min + 1`，不是 `min`。这会让 `INT_MIN` 的溢出路径完全没有被触发。即使补丁仍然有 `-INT_MIN` 的 UB，测试也可能通过。

Reviewer 的 comment 应该直接指出：

```text
Blocking: 测试用 `min + 1`，没有覆盖 `INT_MIN`。请改成 `torch.iinfo(dtype).min`，
并确认在未打补丁的代码上失败、打补丁后通过。
```

### E.3.8 测试覆盖不足：只测 int32、单 SIMD 长度、没有多操作

候选测试：

- 只测 `torch.int32`，没有 int8/int16/int64；
- 没有遍历 `simd_lengths_to_test()`（真实测试 `test/inductor/test_cpu_repro.py:2980` 会遍历）；
- 只测 `-t` 和 `t.abs()` 的基本执行，没有像真实测试那样比较 `flip(0)` 后的比较结果或 `abs` 的符号边界；
- 没有断言旧代码失败；如果 `self.common` 只比较输出，需要确保它真的覆盖了溢出路径。

Reviewer 应要求参数化 dtype 与 SIMD 长度，并明确测试矩阵。可以参考真实测试：

```python
@parametrize("dtype", (torch.int8, torch.int16, torch.int32, torch.int64))
def test_neg_abs_int_min_wraps(self, dtype):
    n = 67
    x = torch.tensor([torch.iinfo(dtype).min, 1, -3, 7], dtype=dtype).repeat(17)[:n]
    for fn in (lambda x: (-x).flip(0) < 0, lambda x: x.abs().flip(0) >= 0):
        for simdlen in simd_lengths_to_test():
            with config.patch({"cpp.simdlen": simdlen}):
                torch._dynamo.reset()
                metrics.reset()
                self.common(fn, (x,))
```

注意：这段真实测试来自 `test/inductor/test_cpu_repro.py:2980` 附近；在 review 中使用它作为“期望覆盖”的参照，不要让候选测试停留在 `min + 1`。

### E.3.9 PR 描述与证据：声称和 diff 不一致

PR 摘要写“让 int32/int64 的 neg/abs 先转换成 unsigned 再取负”，但 diff 里：

- int32 `neg` 没改；
- int8/int16 `abs` 没改；
- 测试没测 `INT_MIN`；
- 没有旧代码失败/新代码通过的输出；
- 没有说明 SIMD 长度。

维护者应要求作者把 PR 描述改成与 diff 一致，并给出：

```text
- 旧代码在哪个 dtype/op 上失败（具体输出）
- 新代码通过的测试矩阵
- 未覆盖项（例如其他后端/设备）与 guided 计划
```

这也呼应 `AI_POLICY.md:20-27`：提交前要读代码、简化、确保人类理解；如果 PR 描述无法与 diff 对齐，reviewer 很难相信作者理解了变更。

## E.4 写 review comments：按严重级别组织

### E.4.1 建议的 review 结构

```markdown
## Overall
Request changes. 方向对（修复 integer minimum 与 eager 的语义差异），
但实现和测试都没有覆盖完整契约。

## Blocking
1. `cpp.py` abs 负分支仍生成 `-({x})`，INT_MIN 仍是 signed overflow。
2. `neg` 只处理 int64，int32 仍溢出。
3. `x.dtype` 未检查 `CppCSEVariable`，非 CSE 表达式可能 AttributeError。
4. 测试使用 `min + 1`，没有触发 INT_MIN；请改为 `iinfo(dtype).min`。
5. 只测 int32；请参数化 int8/16/32/64，并遍历 SIMD 长度。

## Questions
- 为什么 `abs` 不直接复用 `CppOverrides.neg(x)`？
- `decltype(x)` 在调用点是否可能带 const/ref？请用 `DTYPE_TO_CPP` 或证明。
- int8/int16 的 `std::abs` 提升行为是否符合 eager wrap？请给测试。

## Nits
- 标题/摘要里“int32/int64”与 diff 不一致，请同步。
- 注释可引用 issue #198555 并说明 wrap 契约。
```

### E.4.2 每条 comment 的写法

好的 review comment 具备四个要素：

1. **位置**：文件/行/表达式；
2. **问题**：哪个不变量/边界被破坏；
3. **证据**：为什么（C++ 语义、eager 输出、源码先例、测试矩阵）；
4. **可执行下一步**：改哪、测什么、如何证明。

对比：

```text
差：这个实现不对，abs 应该用 unsigned。
好：Blocking: abs 的负分支生成 `-({x})`；当 x == INT_MIN（int32/int64）时
仍是 signed overflow。请复用 `CppOverrides.neg(x)`，并加 int8/16/32/64 的
INT_MIN 测试证明与 eager 一致。
```

### E.4.3 不要混入“偏好”为 blocking

以下通常是 nit，不是 blocking（除非有具体风险）：

- 变量命名；
- 注释风格；
- 是否用 helper 的审美偏好（但若涉及重复逻辑/正确性，则可升级）；
- 测试文件位置（除非违反 `test/REVIEW.md`）。

维护者要让作者知道“哪些必须改、哪些可选”。把 nit 标成 blocking 会消耗 review 信任；把 blocking 降成 nit 会让错误合入。

## E.5 测试计划：你会要求作者补什么

一个完整的 review 测试计划：

```markdown
## Required tests
- [ ] `test_neg_abs_int_min_wraps` 参数化 int8/int16/int32/int64
- [ ] 输入包含 `torch.iinfo(dtype).min`（不是 min+1）
- [ ] 覆盖 `-x` 与 `x.abs()` 两个操作
- [ ] 遍历 `simd_lengths_to_test()`，覆盖不同向量宽度
- [ ] 旧代码失败：在未修改的 cpp.py 上运行，保存具体失败输出
- [ ] 新代码通过：应用修复后运行同一测试
- [ ] 相邻回归：unsigned/float dtype 不走 signed wrap 分支

## Commands
- `python -m pytest test/inductor/test_cpu_repro.py -k test_neg_abs_int_min_wraps`
- `python test/run_test.py --include inductor/test_cpu_repro`
```

如果是完整 CI，还需要检查 `inductor/cpu` 相关 shard；本机无 GPU 时，CUDA 部分标 `guided`，不要伪造。

## E.6 真实修复对照（折叠）

完成自己的 review 后，再展开看真实 PR 的修复，比较你的发现。

<details>
<summary>展开：真实 commit 8ec4aa6ac05 / PR #198601</summary>

真实 commit 的关键实现（当前源码树）：

```python
# torch/_inductor/codegen/cpp.py:766-773
if isinstance(x, CppCSEVariable) and x.dtype in (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
):
    # eager wraps abs(INT_MIN) to INT_MIN
    return f"{x} < 0 ? {CppOverrides.neg(x)} : {x}"
```

```python
# torch/_inductor/codegen/cpp.py:787-793
def neg(x):
    dtype = x.dtype if isinstance(x, CppCSEVariable) else None
    if dtype is not None and dtype in (torch.int32, torch.int64):
        # -INT_MIN is signed overflow in C++; eager wraps
        cpp_type = DTYPE_TO_CPP[dtype]
        return f"{cpp_type}(-static_cast<std::make_unsigned_t<{cpp_type}>>({x}))"
    return f"decltype({x})(-{x})"
```

真实测试（`test/inductor/test_cpu_repro.py:2980` 附近）：

```python
@parametrize("dtype", (torch.int8, torch.int16, torch.int32, torch.int64))
def test_neg_abs_int_min_wraps(self, dtype):
    n = 67
    x = torch.tensor([torch.iinfo(dtype).min, 1, -3, 7], dtype=dtype).repeat(17)[:n]
    for fn in (lambda x: (-x).flip(0) < 0, lambda x: x.abs().flip(0) >= 0):
        for simdlen in simd_lengths_to_test():
            with config.patch({"cpp.simdlen": simdlen}):
                torch._dynamo.reset()
                metrics.reset()
                self.common(fn, (x,))
```

在这份真实实现里，注意它回答了候选中缺失的问题：

1. `abs` 调用 `CppOverrides.neg(x)`，不重复写 `-x`；
2. `neg` 先判断 `CppCSEVariable`，避免属性错误；
3. 用 `DTYPE_TO_CPP[dtype]` 得到精确 C++ 类型；
4. 覆盖 int8/int16/int32/int64；
5. 测试使用 `iinfo(dtype).min`，并遍历 SIMD 长度；
6. PR 描述给出旧代码失败/新代码通过的具体矩阵（gcc 12/13、int8/16/32/64、argmax/fmod 案例）。

这些是“实现正确 + 测试证明 + 跨边界矩阵”的组合。维护者不是要求每个 PR 都这么大，而是要求**声称的契约与证据一致**。

</details>

## E.7 决策：request changes 还是 approve？

### E.7.1 你的最终决策

基于候选 diff，你应该选择：

```text
Request changes
```

理由：

- 正确性：`abs` 负分支仍会 UB；int32 `neg` 未修；
- 完整性：int8/int16 未覆盖；
- 性能/鲁棒性：`x.dtype` 缺少类型判断；
- 测试：输入没碰到 INT_MIN，dtype/SIMD 覆盖不足；
- PR 描述与 diff 不一致。

### E.7.2 什么时候可以 approve？

如果作者修复了所有 blocking，并回复：

```text
- abs 改为调用 neg()，已覆盖 int8/16/32/64
- neg 处理 int32/int64 + CppCSEVariable 检查
- 测试改用 iinfo(dtype).min + simd_lengths_to_test()
- 旧代码失败/新代码通过日志见评论/CI
- PR 描述同步并链接 #198555
```

此时可以 approve，前提是：

- 你没有未解决的契约问题；
- 没有 BC/安全/跨后端风险未说明；
- CI 相关 job 通过，或剩余为明确的 guided/基础设施失败。

### E.7.3 维护者不要做的三件事

1. **不要替作者重写整个 patch**：指出问题和方向，让作者拥有修复；
2. **不要因为“只是 dtypes”就放过**：int8/int16 的差异正是 PR 的核心契约；
3. **不要在公开 review 里人身攻击**：聚焦代码/证据/契约，遵守 `CODE_OF_CONDUCT.md:34-66` 的维护者责任。

## 动手练习

1. 在不看 E.6 的情况下，写出你自己的 5 条 blocking comment，并标注每条对应的文件/行号/证据。
2. 用本机 Python 验证 int8/int16/int32/int64 的 eager `INT_MIN` 行为；把输出保存为 `eager_int_min.txt`。
3. 检查当前真实源码 `torch/_inductor/codegen/cpp.py:752-800`，说明真实修复如何回应你发现的每个问题。
4. 写一条“给作者的下一步”总结（不超过 8 行），区分 blocking 和 nit。
5. 如果作者只修了 int32/int64、没有改测试，你会 approve 吗？为什么？

## E.8 自检与评分

### E.8.1 自检

- [ ] 我指出了 `abs` 的 `-x` 仍是 signed overflow；
- [ ] 我发现了 `neg` 只处理 int64、漏掉 int32；
- [ ] 我发现了 int8/int16 `abs` 未覆盖；
- [ ] 我发现了 `x.dtype` 缺少 `CppCSEVariable` 检查；
- [ ] 我指出了测试用 `min + 1` 没有触发 `INT_MIN`；
- [ ] 我要求测试覆盖多 dtype 与 SIMD 长度；
- [ ] 我把 comment 按 blocking/question/nit 分类；
- [ ] 我给出了 request changes 的可执行理由；
- [ ] 我没有伪造 GCC/GPU 输出；未实测项标了 guided。

### E.8.2 评分（100 分）

| 维度 | 分值 | 不合格 | 合格 |
|---|---:|---|---|
| 契约理解 | 20 | 只看标题 | 能说明 eager wrap 与 int8/16/32/64 |
| 正确性发现 | 25 | 漏掉 `-x`/int32/int8 | 指出所有核心 bug |
| 测试审查 | 20 | 没发现 `min+1`/单 dtype | 指出输入、dtype、SIMD 缺口 |
| comment 质量 | 15 | 只有“请改” | 位置+证据+可执行下一步 |
| 严重级别与决策 | 10 | 把 nit 当 blocking | blocking/question/nit 分类正确 |
| 证据与诚实 | 10 | 伪造输出 | 真实验证/明确 guided |

低于 75 分建议重做，再看真实修复对照。

## 延伸阅读

- **[Ch 24 以维护者身份 review](./24-reviewing-code-as-a-maintainer.md)**：review 的通用检查表、blocking/nit 分类与 escalation。
- **[Practice A：上游考古](./practice-a-upstream-archaeology-dossier.md)**：先理解 issue/commit 的契约，再进入 review。
- **[PyTorch `torch/REVIEW.md`](/data/pytorch/torch/REVIEW.md)**：安全敏感变更的高严格度标准；本练习虽不涉及安全，但能对照“默认 Request Changes”的心态。
- **[PyTorch `test/REVIEW.md`](/data/pytorch/test/REVIEW.md)**：测试类职责、`hw_classification` 与覆盖保持规则。
- **[PyTorch issue #198555](https://github.com/pytorch/pytorch/issues/198555)** 与 **[PR #198601](https://github.com/pytorch/pytorch/pull/198601)**：真实问题与修复，可用于对照你的 review。
- **[PyTorch AI_POLICY.md](/data/pytorch/AI_POLICY.md)**：读 `AI_POLICY.md:20-32`，理解为什么“作者理解代码 + 人类责任”是 review 的前提。

> 完成练习 E 后，你已能以维护者身份审一份补丁。下一章开始看真实贡献闭环：如何选题、评估 issue 地景，并把前五个 PR 排成一条能力线。

→ [Ch 25 选题策略与 issue 地景](./25-contribution-strategy-and-issue-landscape.md)
