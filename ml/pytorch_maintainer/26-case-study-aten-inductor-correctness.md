# Ch 26 — 案例解剖一：ATen / Inductor 正确性——整数最小值的 neg 与 abs

> **目标**：沿着 issue #198555 → PR #198601 → commit `8ec4aa6ac05` 这条真实链路，学会定位一类“eager 正确、Inductor 生成代码错误”的语义偏差：理解为什么 `-INT_MIN` 与 `abs(INT_MIN)` 在 C++ 里是未定义行为（undefined behavior, UB），为什么修复落在 `CppOverrides` 这一层而不是 Dynamo 或 Dispatcher，如何读生成的 C++，如何判断标量/向量路径与 dtype 覆盖是否足够，以及如何用“旧代码必失败”的回归测试把语义锁住。
>
> **环境/基线**：源码树 `/data/pytorch`（`version.txt = 2.17.0a0`，HEAD `fd9446a5b80c`，2026-12-22）；运行环境 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665`，Linux x86_64，无 GPU）。源码树已包含修复，wheel 是旧快照，所以 wheel 用来复现“修复前”行为，修复后的完整测试运行需要重编源码树（标 `guided`）。GitHub 数据来自 2026-12-30 的只读 `gh` 查询，未评论、未开 issue、未改远端。
>
> **前置**：[Ch 05 ATen 算子实现路径](./05-aten-operator-implementation-path.md)、[Ch 17 AOTAutograd、Inductor 接口](./17-aot-autograd-inductor-and-compile.md)、[Ch 20 写维护者愿意合的回归测试](./20-writing-regression-tests-maintainers-trust.md)。Inductor 六段流水线细节见 [`compilers/inductor_deep_dive`](../../compilers/inductor_deep_dive/README.md)。

---

## 26.1 为什么维护者关心

编译器的底线是**语义守恒（semantic preservation）**：同一段 Python/ATen 程序，在即时执行（eager）与 `torch.compile` 下必须给出一致的值、dtype 与异常。数值容差可以讨论，整数回绕（wrap-around）没有容差：`-INT_MIN` 在 PyTorch eager 里应回绕成 `INT_MIN`，`abs(INT_MIN)` 也应回绕成 `INT_MIN`；如果编译产物给出相反的比较结果，调用方就会拿到错误索引、错误掩码，甚至除零崩溃。

这个案例的触发值是最小有符号整数，出现频率低，但维护者不能按“概率低”处理：

- **它是 C++ 未定义行为（UB）**：`-INT_MIN` 与 `std::abs(INT_MIN)` 都超出有符号类型可表示范围。编译器可以假设“有符号溢出不会发生”，据此折叠比较、删除分支或重排控制流。
- **不同编译器/指令集架构（ISA，Instruction Set Architecture）表现不同**：issue 报告里，gcc 12/13 与 clang arm64 都出现了错误；同一个源码在不同机器上可能一张图对、一张图错，CI 与用户环境很难对齐。
- **错误会传播到控制流**：issue 的最小复现是 `argmax(-(x & x.flip(-2)))`；commit message 还描述了 `abs(x) >= 0` 被折叠为 `true`，以及 `x.abs() % 7 + 1` 丢掉零检查后触发 `SIGFPE`（POSIX 上通常由整数除零等触发的浮点异常信号）。
- **修复点必须准确**：ATen eager kernel、Dynamo 抓图、FX 图都没有错；错在 Inductor 生成的 C++ 标量表达式。把补丁打到前端或 Dispatcher 会掩盖问题，还会制造不一致。

维护者读这类 PR 时会连续问四个问题：参考语义是什么？错误发生在哪一层？修得是否覆盖全部 dtype 与执行路径？测试能否在旧代码上失败、并且不依赖某台机器的 ISA？本章按这四个问题展开。

## 26.2 先建立直觉：从 eager 参考语义到生成的 C++

```text
参考语义（reference semantics）
  eager: aten.neg / aten.abs
    -> CPU/ATen kernel
    -> 有符号整数按位宽回绕：-INT_MIN == INT_MIN，abs(INT_MIN) == INT_MIN
                                  ^
                                  | 编译后必须一致
torch.compile 路径
  Python 函数
    -> Dynamo 抓 FX 图（aten.neg / aten.abs 节点）
    -> AOTAutograd / Functionalization / Decomposition
    -> Inductor GraphLowering 选择 scalar 或 vector lowering
    -> CppOverrides.neg / CppOverrides.abs（标量）
       或 CppVecOverrides.neg / CppVecOverrides.abs（向量，SIMD，Single Instruction Multiple Data）
    -> 生成 C++ 字符串
    -> gcc / clang 编译
    -> 若表达式含 UB，优化器按“不会溢出”假设重写
    -> 与 eager 结果不一致
```

先排除四个常见误判：

| 层 | 问题 | 本案例结论 | 判断依据 |
|---|---|---|---|
| Dynamo / FX | 图里是否少了一个 `neg`/`abs` 或 dtype 转换？ | 不是。FX 图记录了正确的 ATen op | `TORCH_LOGS="output_code"` 可见 `aten.neg`/`abs` 对应的计算 |
| Dispatcher（调度器） / ATen | eager kernel 是否也错？ | 不是。eager 是参考语义 | 本机 wheel 实测 eager 对四个有符号 dtype 都回绕 |
| Inductor 标量代码生成 | 生成的 C++ 表达式是否等价于 eager？ | **是这里的错**：`decltype(x)(-x)` 与 `std::abs(x)` 在 `INT_MIN` 上触发 UB | `torch/_inductor/codegen/cpp.py:787`、`torch/_inductor/codegen/cpp.py:756` |
| C++ 编译器 | 哪一步把 UB 变成错误结果？ | gcc/clang 利用 no-overflow 假设折叠比较 | issue 报告与 commit message 中的 gcc 12/13、clang arm64 现象 |

这就是“层级定位”的价值：先确认生成代码与 eager 语义的差，再改源码里的 codegen 函数，而不是在生成物或调用点打补丁。

## 26.3 问题现象与最小契约

issue #198555 的标题是 `[inductor][cpu] Integer neg is signed overflow in the generated C++, and argmax after it can return other indices than eager`。issue 给出的最小复现（2026-09-24 报告，下面是历史报告内容，不是本机输出）：

```python
import torch

torch.manual_seed(0)
x = torch.randint(-100, 100, (8, 8))
x[torch.rand(8, 8) < 0.25] = torch.iinfo(torch.int64).min
x = x.mT.contiguous().mT


def f(x):
    return (-(x & x.flip(-2))).argmax(-1)


print(f(x).tolist())
print(torch.compile(f)(x).tolist())
```

issue 记录的输出是：

```text
[0, 1, 1, 1, 1, 1, 1, 0]
[0, 2, 2, 1, 1, 2, 2, 0]
```

issue 作者还报告了一个关键对比：连续输入走向量化循环时结果正确；把一元负号换成 `* -1` 或 `0 - ...` 时结果也正确。这说明问题不在 `argmax` 算法，而在“标量 C++ 里的 `neg` 表达式在 `INT_MIN` 上触发了有符号溢出 UB”，让编译器对后续比较做了错误假设。

### 26.3.1 最小契约

把现象收敛成一条可测试的契约：

> 对 `torch.int8`、`torch.int16`、`torch.int32`、`torch.int64` 张量，`neg` 与 `abs` 的结果必须与 eager 一致，即按 dtype 位宽做二补码回绕；结果 dtype 不变；生成代码不得依赖有符号整数溢出 UB。

本机 wheel 2.16 的 eager 行为（实测）如下：

```text
$ .scratch/pytorch-env/bin/python - <<'PY'
import torch
for dt in (torch.int8, torch.int16, torch.int32, torch.int64):
    x = torch.tensor([torch.iinfo(dt).min], dtype=dt)
    print(dt, "(-x)=", (-x).tolist(), "abs=", x.abs().tolist(),
          "neg<0=", ((-x) < 0).tolist(), "abs>=0=", (x.abs() >= 0).tolist())
PY
torch.int8 (-x)= [-128] abs= [-128] neg<0= [True] abs>=0= [False]
torch.int16 (-x)= [-32768] abs= [-32768] neg<0= [True] abs>=0= [False]
torch.int32 (-x)= [-2147483648] abs= [-2147483648] neg<0= [True] abs>=0= [False]
torch.int64 (-x)= [-9223372036854775808] abs= [-9223372036854775808] neg<0= [True] abs>=0= [False]
```

注意 `abs>=0` 的 eager 结果是 `False`：`abs(INT_MIN)` 回绕后仍是负数。这是本案例最容易被“数学直觉”误导的地方——在 Python 的任意精度整数里 `abs(-2**31) >= 0` 当然为真，但 PyTorch 的整数张量按固定位宽回绕。

### 26.3.2 本机 wheel 复现：eager 与 Inductor 的差异

用与回归测试同样的输入和两个比较表达式，在 wheel 2.16 上实跑：

```text
$ .scratch/pytorch-env/bin/python - <<'PY'
import torch
x = torch.tensor([torch.iinfo(torch.int32).min, 1, -3, 7], dtype=torch.int32)
def fn(x):
    return (-x).flip(0) < 0, x.abs().flip(0) >= 0
print("eager:", fn(x))
print("compiled:", torch.compile(fn, backend="inductor")(x))
PY
eager: (tensor([ True, False,  True,  True]), tensor([ True,  True,  True, False]))
compiled: (tensor([ True, False,  True, False]), tensor([True, True, True, True]))
```

两条比较各错一个位置：

- `(-x).flip(0) < 0`：`INT_MIN` 取负后应为 `INT_MIN < 0`（`True`），编译结果给出 `False`。
- `x.abs().flip(0) >= 0`：`abs(INT_MIN)` 回绕后为 `INT_MIN`（`False`），编译结果给出 `True`。

再用 `TORCH_LOGS="output_code"` 打开 Inductor 生成物，可以看到旧表达式（实测节选）：

```text
$ TORCH_LOGS="output_code" .scratch/pytorch-env/bin/python - <<'PY'
import torch
x = torch.tensor([torch.iinfo(torch.int32).min, 1, -3, 7], dtype=torch.int32)
def fn(x):
    return (-x).flip(0) < 0, x.abs().flip(0) >= 0
torch.compile(fn, backend="inductor")(x)
PY
...
auto tmp0 = in_ptr0[static_cast<int64_t>(3L + ((-1L)*x0))];
auto tmp1 = decltype(tmp0)(-tmp0);
auto tmp2 = static_cast<int32_t>(0);
auto tmp3 = tmp1 < tmp2;
auto tmp4 = std::abs(tmp0);
auto tmp5 = tmp4 >= tmp2;
...
```

`decltype(tmp0)` 是 `int32_t`；`-(int32_t INT32_MIN)` 与 `std::abs(int32_t INT32_MIN)` 都是有符号溢出 UB。这就是“源码看起来只差一行 codegen，运行时却在不同编译器上错得不一样”的原因。修复后的生成代码应从源码格式串推导；本机 wheel 是旧快照，完整重编验证标 `guided`，但我们可以用独立 C++ 片段验证新表达式的语义（见 26.6）。

## 26.4 真实 commit、PR 与 issue 解剖

### 26.4.1 时间线与状态

| 对象 | 事实 | 说明 |
|---|---|---|
| issue #198555 | 2026-09-24 创建，2026-12-22 关闭；作者 `alepot55` | 标题指出 `neg` 在生成 C++ 中有符号溢出；标签含 `oncall: cpu inductor` |
| PR #198601 | 2026-09-25 创建，2026-12-22 关闭；作者 `alepot55`；`jansel` 批准 | 标题 `[inductor][cpu] Wrap neg and abs of the integer minimum like eager` |
| commit `8ec4aa6ac05` | 2026-12-22 09:05 UTC；`Fixes #198555` | 修改 `torch/_inductor/codegen/cpp.py` 与 `test/inductor/test_cpu_repro.py`，2 文件 25 行新增 |
| GitHub 口径 | PR `state = CLOSED`、`mergedAt = None`，标签含 `Merged` | PyTorch 的 ghstack 流程常见现象；以 `Merged` 标签 + 关闭时间判断落地 |

PR 的 17 条评论里不少是 bot 的 CI 状态与合并命令；真正影响内容的 review 来自 `jansel` 让 Claude 做的一次代码审查（详见 26.7）。作者在合并前后补了一条 AI 使用披露（见 26.7.5）。

### 26.4.2 commit message 里的根因与修复

commit message 把根因、症状、先例和修复写得很完整，核心内容可以拆成四段：

1. **旧表达式**：`CppOverrides.neg` 生成 `decltype(x)(-x)`，`CppOverrides.abs` 生成 `std::abs(x)`；对 `INT_MIN` 两者都是有符号溢出。
2. **编译器如何利用它**：gcc 12 和 13 会使用“不溢出”假设，导致 `argmax` 在 `neg` 之后选错索引、`abs(x) >= 0` 被折叠为 `true`、`x.abs() % 7 + 1` 丢掉零检查并触发 `SIGFPE`；clang 在 arm64 上也会让 `argmax` 出错（issue 中有记录）。
3. **先例**：`add`、`sub`、`mul` 已经在 #191132 中通过 `std::make_unsigned_t` 处理有符号溢出（源码见 `torch/_inductor/codegen/cpp.py:637` 的 `arith_promoted`）。
4. **修复**：int32/int64 的 `neg` 先转成无符号类型再取负，再转回有符号类型；所有有符号类型的 `abs` 改为 `x < 0 ? neg(x) : x`，顺带修复 int8/int16：旧 `std::abs` 会把 `int8_t(-128)` 提升为 `int` 的 `128`，这是 #187018 的另一半。

commit message 还给出了测试计划（来自作者在 2.14 CPU、gcc 13.3 上的运行；属于历史报告，不是本机输出）：

| 测试 | 旧代码（without） | 新代码（with） |
|---|---|---|
| `test_neg_abs_int_min_wraps` | int32/int64 的 `neg` 与 `abs` 都失败；int8/int16 的 `abs` 失败 | 四个 dtype 全通过；g++-12 同样结果 |
| `test/inductor/test_cpu_repro.py`（812 个，deselect `test_large_mean`） | 803 passed，5 skipped，4 个新参数化用例失败 | 807 passed，5 skipped |
| `test/inductor/test_torchinductor_opinfo.py` CPU int32/int64（104 个，覆盖 neg、abs、lcm、softsign、margin_ranking_loss 等 52 个 op） | 未单列旧结果 | 104 passed |
| 同一文件放开 int8/int16（906 个） | 未单列旧结果 | 880 passed，12 failed（einsum、linspace、resize_、resize_as_、to_sparse），2 xfailed，12 skipped |

这张表是维护者愿意看 PR 的原因：它不只说“我修了”，还给出了受影响面、既有失败隔离和跨 dtype 的量化结果。

### 26.4.3 diff 的形状

修复本身只有 13 行源码改动：

```diff
--- a/torch/_inductor/codegen/cpp.py
+++ b/torch/_inductor/codegen/cpp.py
@@ -763,6 +763,14 @@ class CppOverrides(OpOverrides):
             return f"{x}"
+        if isinstance(x, CppCSEVariable) and x.dtype in (
+            torch.int8,
+            torch.int16,
+            torch.int32,
+            torch.int64,
+        ):
+            # eager wraps abs(INT_MIN) to INT_MIN
+            return f"{x} < 0 ? {CppOverrides.neg(x)} : {x}"
         return f"std::abs({x})"
 
@@ -777,6 +785,11 @@ class CppOverrides(OpOverrides):
     def neg(x):
+        dtype = x.dtype if isinstance(x, CppCSEVariable) else None
+        if dtype is not None and dtype in (torch.int32, torch.int64):
+            # -INT_MIN is signed overflow in C++; eager wraps
+            cpp_type = DTYPE_TO_CPP[dtype]
+            return f"{cpp_type}(-static_cast<std::make_unsigned_t<{cpp_type}>>({x}))"
         return f"decltype({x})(-{x})"
```

为什么不是统一的 `x < 0 ? -x : x`？因为 `abs` 的负分支仍要调用 `neg`，而 `neg` 对 int32/int64 需要走无符号转换；对 int8/int16，`-x` 会先整数提升为 `int`，`-(-128) = 128` 不会溢出，再转回 `int8_t` 得到 `-128`，所以保留 `decltype(x)(-x)` 即可。

## 26.5 源码锚点

### 26.5.1 关键文件与行号

| 位置 | 作用 | 读法 |
|---|---|---|
| `torch/_inductor/codegen/cpp.py:756` | `CppOverrides.abs(x)` 入口 | 先处理无符号恒等，再处理有符号分支，最后 `std::abs` fallback |
| `torch/_inductor/codegen/cpp.py:763` | 无符号类型注释 | `abs(x) == x`，直接返回 `{x}`，避免 `-Wtautological-compare` 与无符号一元负号警告 |
| `torch/_inductor/codegen/cpp.py:766` | 有符号 int8/16/32/64 分支 | 条件表达式 `x < 0 ? neg(x) : x` |
| `torch/_inductor/codegen/cpp.py:772` | 注释 | 明确写出“eager wraps abs(INT_MIN) to INT_MIN” |
| `torch/_inductor/codegen/cpp.py:773` | 返回三元表达式 | 调用 `CppOverrides.neg(x)`，复用同一套回绕逻辑 |
| `torch/_inductor/codegen/cpp.py:774` | fallback | 非 `CppCSEVariable` 仍走 `std::abs(x)`；调用方需确认 dtype 已知 |
| `torch/_inductor/codegen/cpp.py:787` | `CppOverrides.neg(x)` 入口 | 先取 dtype，再决定是否走无符号路径 |
| `torch/_inductor/codegen/cpp.py:788` | `isinstance(x, CppCSEVariable)` | 只有 CSE 变量带 dtype；非 CSE 变量无法安全判断 |
| `torch/_inductor/codegen/cpp.py:789` | int32/int64 判断 | 只有这两个位宽在提升后仍可能溢出 |
| `torch/_inductor/codegen/cpp.py:792` | 无符号取负再转回 | `cpp_type(-static_cast<std::make_unsigned_t<cpp_type>>(x))` |
| `torch/_inductor/codegen/cpp.py:793` | fallback | `decltype(x)(-x)`，供 int8/int16、浮点和未知类型使用 |
| `torch/_inductor/codegen/cpp.py:637` | `arith_promoted` | `add`/`sub`/`mul` 的既有先例；`torch/_inductor/codegen/cpp.py:644` 按 int32/int64 走无符号转换，`torch/_inductor/codegen/cpp.py:647` 返回拼接表达式 |
| `torch/_inductor/codegen/cpp.py:655` | `CppOverrides.add` | 调用 `arith_promoted("+", a, b)` |
| `torch/_inductor/codegen/cpp.py:659` | `CppOverrides.sub` | 调用 `arith_promoted("-", a, b)` |
| `torch/_inductor/codegen/cpp.py:663` | `CppOverrides.mul` | 调用 `arith_promoted("*", a, b)` |
| `torch/_inductor/codegen/cpp.py:1233` | `CppVecOverrides` | 向量化路径继承 `CppOverrides`，但重写了 `abs`/`neg` |
| `torch/_inductor/codegen/cpp.py:1351` | 向量 `abs` | 无符号返回 `{x}`，其余返回 `{x}.abs()`；向量 intrinsic 已按位宽回绕 |
| `torch/_inductor/codegen/cpp.py:1717` | 向量 `neg` | 返回 `{x}.neg()`；review 认为 AVX2/AVX512/NEON intrinsic 已处理 INT_MIN |
| `torch/_inductor/codegen/cpp_utils.py:186` | `CppCSEVariable` | `self.dtype` 在 `torch/_inductor/codegen/cpp_utils.py:191` 保存，供 codegen 判断位宽 |
| `torch/_inductor/codegen/cpp_utils.py:31` | `DTYPE_TO_CPP` | `int32_t` 在 `torch/_inductor/codegen/cpp_utils.py:36`，`int64_t` 在 `torch/_inductor/codegen/cpp_utils.py:35`，`int8_t`/`int16_t` 分别在 `torch/_inductor/codegen/cpp_utils.py:38` 与 `torch/_inductor/codegen/cpp_utils.py:37` |

### 26.5.2 生成代码 before / after

根据 `torch/_inductor/codegen/cpp.py:756` 与 `torch/_inductor/codegen/cpp.py:787` 的格式串，int32 的 `neg` 与 `abs` 生成代码应从旧版：

```cpp
auto tmp1 = decltype(tmp0)(-tmp0);
auto tmp4 = std::abs(tmp0);
```

变成：

```cpp
auto tmp1 = int32_t(-static_cast<std::make_unsigned_t<int32_t>>(tmp0));
auto tmp4 = tmp0 < 0 ? int32_t(-static_cast<std::make_unsigned_t<int32_t>>(tmp0)) : tmp0;
```

int64 同理，把类型换成 `int64_t`；int8/int16 的 `abs` 负分支会落到 `neg` 的 fallback，即：

```cpp
auto tmp4 = tmp0 < 0 ? decltype(tmp0)(-tmp0) : tmp0;
```

这里有两个值得注意的细节：

1. **为什么无符号转换能定义回绕**：`static_cast<std::make_unsigned_t<int32_t>>(INT32_MIN)` 是 `2147483648u`，一元负号在无符号域得到 `2147483648u`，再 `static_cast<int32_t>` 得到 `INT32_MIN`。整个链路不触发有符号溢出。
2. **为什么 `abs` 用三元而不是 `std::abs`**：`std::abs` 对 `INT_MIN` 的返回值在 C++ 标准里不可表示；改用 `x < 0 ? neg(x) : x` 后，负分支与 `neg` 共享回绕语义。对 int8/int16，旧 `std::abs` 还会把参数提升为 `int` 并返回 `128`，导致 `abs(x) >= 0` 被算成 `True`；三元表达式在 `int8_t`/`int16_t` 域内回绕，修复了提升带来的语义泄漏。

### 26.5.3 为什么 codegen 能拿到 dtype

`CppOverrides.neg` 与 `abs` 的参数是生成表达式时用的字符串或 `CppCSEVariable`。Inductor 的 CSE（公共子表达式消除，Common Subexpression Elimination）变量在 `CppCSEVariable` 中保存 `dtype`（`torch/_inductor/codegen/cpp_utils.py:186`）；`abs`/`neg` 只在 `isinstance(x, CppCSEVariable)` 且 dtype 明确时走整数特化分支。这样既不会对浮点误用无符号转换，也不会在未知 dtype 上做错误假设；非 CSE 变量保留旧 fallback，风险由调用方保证。

## 26.6 测试与证据

### 26.6.1 回归测试长什么样

新增测试位于 `test/inductor/test_cpu_repro.py:2980`，方法与上面的 `test_signed_int_overflow_wraps`（`test/inductor/test_cpu_repro.py:2958`）保持同一形状：

```python
@parametrize("dtype", (torch.int8, torch.int16, torch.int32, torch.int64))
def test_neg_abs_int_min_wraps(self, dtype):
    # https://github.com/pytorch/pytorch/issues/198555
    n = 67
    x = torch.tensor([torch.iinfo(dtype).min, 1, -3, 7], dtype=dtype).repeat(17)[:n]
    for fn in (lambda x: (-x).flip(0) < 0, lambda x: x.abs().flip(0) >= 0):
        for simdlen in simd_lengths_to_test():
            with config.patch({"cpp.simdlen": simdlen}):
                torch._dynamo.reset()
                metrics.reset()
                self.common(fn, (x,))
```

逐项拆解它的设计：

- **参数化四个 dtype**：`test/inductor/test_cpu_repro.py:2979` 覆盖 int8/16/32/64；int8/int16 专门抓 `std::abs` 提升为 `int` 的问题。
- **`n = 67` 与重复输入**：输入包含 `iinfo(dtype).min`、`1`、`-3`、`7`，重复后截取 67 个元素，既超过最小向量宽度，也留下不对齐的尾部，确保标量路径与向量路径都参与。
- **`for simdlen in simd_lengths_to_test()`**：`test/inductor/test_cpu_repro.py:115` 返回 `[None, 1]`，如果当前 ISA 可用再追加首个向量位宽（如 256）。`config.patch({"cpp.simdlen": 1})` 强制标量路径；`None` 走自动选择；位宽值覆盖向量路径。
- **`torch._dynamo.reset()` 与 `metrics.reset()`**：避免缓存命中让这次循环复用上一次的生成物。
- **`self.common(fn, (x,))`**：`CPUReproTests` 在 `test/inductor/test_cpu_repro.py:166` 把 `common` 绑定为 `check_model`（`test/inductor/test_torchinductor.py:772`）；它会把输入克隆后分别跑 eager 参考与编译结果，并按 `exact_dtype=True` 检查 dtype 与值。
- **两个 `lambda`**：分别覆盖 `neg` 与 `abs` 的比较结果；`flip(0)` 改变元素顺序并影响向量化/尾部布局，review 评论也专门指出“仅 4 个元素时是否会走到标量路径取决于 ISA”。

### 26.6.2 本机旧代码实测：与 commit 报告一致

因为 wheel 是 2.16 旧快照，本机无法运行修复后的 2.17 测试；但可以验证“旧代码失败”与失败面。用与测试同形状的输入，在 `cpp.simdlen=1` 下跑四个 dtype（实测）：

```text
$ .scratch/pytorch-env/bin/python - <<'PY'
import torch
from torch._inductor import config
for dt in (torch.int8, torch.int16, torch.int32, torch.int64):
    x = torch.tensor([torch.iinfo(dt).min, 1, -3, 7], dtype=dt).repeat(17)[:67]
    fn = lambda x: ((-x).flip(0) < 0, x.abs().flip(0) >= 0)
    eager = fn(x)
    with config.patch({"cpp.simdlen": 1}):
        torch._dynamo.reset()
        comp = torch.compile(fn, backend="inductor")(x)
        print(dt, "neg_match", torch.equal(eager[0], comp[0]),
              "abs_match", torch.equal(eager[1], comp[1]))
PY
torch.int8 neg_match True abs_match False
torch.int16 neg_match True abs_match False
torch.int32 neg_match False abs_match False
torch.int64 neg_match False abs_match False
```

这与 commit message 的历史报告一致：int32/int64 的 `neg` 与 `abs` 都失败，int8/int16 只在 `abs` 上失败。把 `cpp.simdlen` 设为 `None`（自动）在本机也得到相同的四项结果；我们未隔离出“某个 ISA 下向量路径单独通过”的场景，因此向量路径结论仍以 PR review 与重编后的 CI 为准（`guided`）。

仓库测试文件本身在 `.scratch/pytorch-env` 中无法收集：`expecttest` 缺失（实测 `ModuleNotFoundError: No module named 'expecttest'`）；如果在 `/data/pytorch` 目录下直接跑 pytest，还会先导入未构建的源码树 `torch` 而失败。因此本章用独立脚本复现旧行为；在完整构建的 2.17 源码树上运行 `test_neg_abs_int_min_wraps` 并观察通过，属于 `guided` 步骤。

### 26.6.3 用独立 C++ 片段验证修复表达式

虽然不能在本机重编 PyTorch，但可以把修复后的表达式抽出来，用 g++ 加未定义行为检测器编译运行（实测，g++ 15.2.0）：

```text
$ g++ --version | head -1
g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0
$ cat > /tmp/ch26_neg_abs.cpp <<'CPP'
#include <cstdint>
#include <cstdio>
#include <type_traits>
template <class T> T neg_wrapped(T x) { return T(-static_cast<std::make_unsigned_t<T>>(x)); }
template <class T> T abs_wrapped(T x) { return x < 0 ? neg_wrapped(x) : x; }
int main() {
  int32_t i32 = INT32_MIN;
  int64_t i64 = INT64_MIN;
  int8_t i8 = INT8_MIN;
  int16_t i16 = INT16_MIN;
  std::printf("i32 neg=%d abs=%d\n", (int)neg_wrapped(i32), (int)abs_wrapped(i32));
  std::printf("i64 neg=%lld abs=%lld\n", (long long)neg_wrapped(i64), (long long)abs_wrapped(i64));
  std::printf("i8 abs=%d i16 abs=%d\n", (int)abs_wrapped(i8), (int)abs_wrapped(i16));
}
CPP
$ g++ -std=c++17 -O2 -fsanitize=undefined /tmp/ch26_neg_abs.cpp -o /tmp/ch26_neg_abs && /tmp/ch26_neg_abs
i32 neg=-2147483648 abs=-2147483648
i64 neg=-9223372036854775808 abs=-9223372036854775808
i8 abs=-128 i16 abs=-32768
```

`-fsanitize=undefined` 没有报告有符号溢出，且输出与 eager 的四行回绕结果一致。这个实验验证的是“表达式语义”，不替代完整 Inductor 构建与多编译器 CI。注意模板推导：`INT8_MIN` 是 `int` 类型的宏，直接传给模板会把 `T` 推成 `int`，所以先把值存入 `int8_t`/`int16_t` 变量再调用；这个坑属于验证脚本，不影响 Inductor 生成的 `decltype(tmp0)` 表达式。

### 26.6.4 测试覆盖的边界与缺口

这条测试锁住了 `neg`/`abs` 的比较结果，但 commit message 提到的第三种症状（`x.abs() % 7 + 1` 丢掉零检查触发 `SIGFPE`）没有直接写进回归测试。维护者可以追问：

- 如果未来有改动让 `abs` 的比较结果正确、但取模路径的常量折叠仍假设 `abs(x) >= 0`，当前测试能否捕获？大概率不能，因为测试只断言两个布尔张量。
- 是否需要再加一条直接对 `x.abs() % 7 + 1` 做编译/执行对比的用例？这属于“测试强度”讨论，不阻塞当前修复，因为比较测试已经覆盖了根因表达式；但如果根因换成更隐蔽的优化器行为，直接回归会更稳。
- OpInfo 侧的 104 个 CPU 测试覆盖了 `neg`、`abs`、`lcm`、`softsign`、`margin_ranking_loss` 等会到达该 codegen 的 op；重编后应作为 PR 的补充证据，而不是把一次性运行结果当成本地已复现。

## 26.7 Review / 维护者视角

### 26.7.1 reviewer 会问什么

| 问题 | 维护者期待的证据 | 本 PR 的答案 |
|---|---|---|
| eager 是否是参考语义？ | 四个 dtype 的 eager 回绕表；`abs(INT_MIN) >= 0` 为 `False` | 是；eager 在 `INT_MIN` 上回绕，编译结果应一致 |
| 为什么修在 codegen？ | 展示旧生成代码与 FX 图；说明 ATen/Dynamo 无错 | 旧生成代码为 `decltype(tmp0)(-tmp0)` 与 `std::abs(tmp0)`；改 `CppOverrides` |
| int8/int16 为何也改 `abs`？ | 解释整型提升；`std::abs(int8)` 返回 `int` 的 `128` | 三元表达式在窄类型域内回绕；`neg` 仍可利用提升后的 `int` 不溢出 |
| 标量 vs 向量路径是否都覆盖？ | 强制 `cpp.simdlen=1` 与默认/位宽循环 | 使用 `simd_lengths_to_test()`、`n=67`；review 要求后补上 |
| 会不会引入新的 UB？ | 无符号转换 + `-fsanitize=undefined` 验证；或编译器矩阵 | 表达式用 `std::make_unsigned_t`；本机 g++ UBSan 无报告；CI 覆盖 gcc/clang |
| 是否有性能影响？ | 标量循环多一次转换/条件选择；向量路径不变；可接受 | PR 未附 benchmark；这是潜在 review 问题，但改动只影响整数标量 codegen，且向量 intrinsic 不变 |
| 是否会破坏 BC / ABI / 序列化？ | 无公开 API、无 schema、无序列化格式变化 | 仅生成代码的表达式变化；dtype、shape、输出契约不变 |
| 范围是否够？其他后端/算子呢？ | 说明 PR 标题是 `[inductor][cpu]`；其他后端另行确认 | C++ 标量路径已修；向量路径依赖 intrinsic；Triton/CUDA/XPU 不在本 PR 证据内 |

### 26.7.2 review 回合留下的经验

PR 评论里，`jansel` 让 Claude 做了一次审查；Claude 的结论是“codegen 修复正确，但测试没有钉住它覆盖的 codegen 路径”，并建议照抄上面的 `test_signed_int_overflow_wraps`：用 `n = 67` 并循环 `simd_lengths_to_test()`，否则仅 4 个元素时可能完全走向量路径，测试在旧代码上也会碰巧通过。作者随后回复：

- 改成 67 个元素并循环 `simd_lengths_to_test()`；
- 在 2.14 上复测：旧代码在每个 dtype、每个 simdlen 都失败（None、1、256 三个值；尾部走标量路径）；新代码 24 个组合全通过；
- 另一次提交修复了 lint：pyrefly 要求先把 dtype 收窄再索引 `DTYPE_TO_CPP`，DOCSTRING_LINTER 要求补充 `CppOverrides` 文档字符串；生成代码未变。

这条 review 非常典型：**实现正确不等于证据充分**。维护者会盯着“测试到底在旧代码上证明了什么”，尤其是 ISA 相关路径。

### 26.7.3 为什么“修复正确但范围是否够”需要单独讨论

维护者会区分三类范围：

1. **算子范围**：`neg` 与 `abs` 是一对相关算子；commit message 明确提到 `add`/`sub`/`mul` 的先例，说明这不是孤立补丁，而是补齐同一类有符号溢出缺口。
2. **dtype 范围**：int8/16/32/64 全部覆盖；无符号类型仍走恒等；浮点不受影响。
3. **后端/执行路径范围**：C++ 标量路径已修；向量路径由 intrinsic 保证；其他后端不在本 PR 范围。维护者不会要求一个 PR 顺手修所有后端，但会要求作者说清楚“哪些是已验证，哪些是待确认”。这也是 commit message 里区分 gcc 12/13、clang arm64 与 OpInfo 结果的价值。

### 26.7.4 对照 mini-case：autograd 公式里的运算精度（opmath dtype）

另一类“正确性修复”也可以作为对照：commit `ea7e6aef64b`（2026-12-17）/ PR #209128 / `Fixes #209127`，标题 `[autograd] Prevent FP16 overflow in logcumsumexp_jvp by accumulating prefix sums in opmath dtype`。它修的不是 C++ 溢出 UB，而是自动微分（autograd）手写求导公式的累积精度：在 FP16 输入下，先用运算精度类型（opmath dtype，operation math dtype）累积前缀和，再转回输入 dtype。

- 文件：`torch/csrc/autograd/FunctionsManual.cpp:1204` 的 `logcumsumexp_jvp`；当前实现先在 `torch/csrc/autograd/FunctionsManual.cpp:1212` 取输入 dtype，在 `torch/csrc/autograd/FunctionsManual.cpp:1213` 计算 `at::toOpMathType(dtype)`，在 `torch/csrc/autograd/FunctionsManual.cpp:1215` 把输入提升到 opmath dtype，再在 `torch/csrc/autograd/FunctionsManual.cpp:1219` 做 `cumsum`，最后在 `torch/csrc/autograd/FunctionsManual.cpp:1232` 转回原 dtype。
- 测试：`test/test_autograd.py:13384` 的 `test_logcumsumexp_jvp_fp16_overflow`；输入 primal 为 3 个 0，tangent 为 `[-61440, -45056, 32768]`，期望雅可比-向量积（Jacobian-vector product, JVP）为 `[-61440, -53248, -24576]`。
- 本机 wheel 2.16 实跑（旧行为）得到 `fp16 jvp: tensor([-61440., -inf, -inf])`，与期望不等；同输入的 fp32 结果是正确的 `[-61440., -53248., -24576.]`。这是因为 FP16 前缀和 `-61440 + (-45056) = -106496` 超出 FP16 可表示范围（约 `±65504`），直接变成 `-inf`，后面的 `+ 32768` 也无法把它救回（本机实测：FP16 张量 `-61440.0` 加 `-45056.0` 的结果为 `tensor(-inf, dtype=torch.float16)`）；把前缀和放到 opmath dtype 累加后再转回原 dtype，既保持输出 dtype，又避免中间精度损失。
- 维护者视角的相似点：两例都要求“编译/公式实现不改变参考语义”，都需要用旧代码必失败的测试锁住边界值，都要说明 dtype 契约（整数回绕、输出 dtype 不变；FP16 输出 dtype 不变、累积在 opmath）；不同点是一个在 C++ codegen 的 UB，一个在 autograd 公式的数值累积。

### 26.7.5 AI 披露与人类责任

这个 PR 的 AI 使用披露是在批准之后补发的。作者 `alepot55` 在合并线程里写道（中文转述）：修复、测试、描述、lint 修复以及“我账号下的每一条评论（包括合并命令）”都由 Claude Code 编写和发布；由他本人审阅并批准。维护者应当注意两点：

- PyTorch 的 AI 政策要求披露 AI 生成内容、人类理解并对内容负责；在 PR 描述里从一开始就披露，比事后补发更利于 review 判断。
- 人类批准仍然存在，但 reviewer 需要把“AI 写的测试是否能捕获旧代码”当成独立问题验证；本 PR 的测试被 `jansel` 要求补强，正是这种验证的结果。

## 26.8 踩雷集锦

1. **只改 `neg` 不改 `abs`**：commit message 明确 int8/int16 的 `abs` 还会因整型提升返回 `128`；只修 `neg` 会留下 `abs(x) >= 0` 的折叠问题。
2. **把 int8/int16 也包进无符号转换**：对窄类型，`neg` 可以先提升到 `int` 再取负，回绕语义正确且简单；盲目套无符号转换会增加复杂度，且可能改变生成代码的 dtype 推断。
3. **用 `std::abs` 修有符号 `INT_MIN`**：`std::abs` 的返回类型和可表示范围仍是问题；三元表达式在负分支调用 `neg` 才能复用统一回绕逻辑。
4. **只测 4 个元素、只测默认 `simdlen`**：向量路径可能吞掉整个输入，导致旧代码也能通过；review 明确要求 `n = 67` 与 `simd_lengths_to_test()`。
5. **测试里不重置缓存**：`torch._dynamo.reset()` 与 `metrics.reset()` 缺失会让循环中的后续编译复用旧缓存，测试看似覆盖多个 simdlen，实际只测了第一次。
6. **把 PR 历史运行结果当成本机结果**：commit message 的 812/803/807 等数字来自作者环境，本机 wheel 是 2.16，必须分开标注。
7. **直接改生成出来的 C++ 或缓存目录**：生成物不是源码；正确做法是改 `torch/_inductor/codegen/cpp.py` 并重新生成。
8. **把 `decltype(x)` 当 Python 字符串处理**：`x` 在 codegen 里可能是表达式字符串；只有 `CppCSEVariable` 才有可靠 dtype，非 CSE 变量应保留 fallback。
9. **忽略跨编译器/ISA 证据**：UB 的行为依赖编译器优化；只用单一编译器验证无法说明问题消失。
10. **以为修复范围覆盖所有后端**：PR 标题是 `[inductor][cpu]`；Triton/CUDA/XPU 与其他 codegen 需要各自确认，不应把 CPU 证据外推。

## 动手练习

1. **复现旧生成代码**：用 `.scratch/pytorch-env` 对 int64 输入运行 `TORCH_LOGS="output_code"` 的编译，截取 `decltype(tmp0)(-tmp0)` 与 `std::abs(tmp0)` 两行；再把输入换成 int8，观察 `std::abs` 的输出类型与实际值。
2. **验证新表达式**：把 `torch/_inductor/codegen/cpp.py:756` 与 `torch/_inductor/codegen/cpp.py:787` 的格式串手写成 C++ 函数，分别用 int8/int16/int32/int64 的 `MIN` 调 `-fsanitize=undefined`；记录 UBSan 是否报告，并解释 int8/int16 为什么没有溢出。
3. **写一个更小的失败测试**：在草稿脚本中只写 `x = torch.tensor([INT_MIN], dtype=dt)` 与 `x.abs() >= 0`，在 wheel 2.16 的 Inductor 上确认失败；再说明为什么仓库测试需要 `n = 67` 与 simdlen 循环（参考 26.6.1）。
4. **做一次“测试强度”review**：假设有人把 `test_neg_abs_int_min_wraps` 改成只断言 `torch.equal(fn(x), eager)` 而不经过 `check_model`，指出可能漏掉的 dtype/异常/设备问题；再写出你会在 review 里要求的两个补充断言。
5. **对照 opmath 案例**：在 `.scratch/pytorch-env` 重跑 `logcumsumexp_jvp` 的 fp16 与 fp32 输入，记录 `jvp` 输出差异；从 `torch/csrc/autograd/FunctionsManual.cpp:1213` 解释为什么“先提升再累加、最后转回”是保持输出 dtype 的正确做法。

## 本章重点整理

- 本案例的根因是 Inductor 标量 C++ codegen 生成 `decltype(x)(-x)` 与 `std::abs(x)`，在 `INT_MIN` 上触发有符号溢出 UB；eager、Dynamo、FX、Dispatcher 都不是错误层。
- 参考契约：int8/16/32/64 的 `neg`/`abs` 按 dtype 位宽回绕，结果 dtype 不变；`abs(INT_MIN)` 回绕后仍为负数，`abs(x) >= 0` 在 `INT_MIN` 上应为 `False`。
- 修复在 `torch/_inductor/codegen/cpp.py:756` 与 `torch/_inductor/codegen/cpp.py:787`：int32/int64 的 `neg` 经 `std::make_unsigned_t` 回绕；所有有符号 int 的 `abs` 改为 `x < 0 ? neg(x) : x`，顺带修复 int8/int16 的整型提升。
- 先例是 `arith_promoted`（`torch/_inductor/codegen/cpp.py:637`）对 `add`/`sub`/`mul` 的处理；向量路径由 `CppVecOverrides` 的 intrinsic 负责，测试需用 `simd_lengths_to_test()` 覆盖标量与向量。
- 回归测试 `test/inductor/test_cpu_repro.py:2980` 用四 dtype、67 个元素、`simdlen` 循环和 `self.common`（`check_model`）锁住语义；旧代码在本机 wheel 2.16 的 simdlen=1 上复现了 int32/int64 双失败、int8/int16 仅 abs 失败。
- PR 历史运行数字（812/803/807、104、906/880）来自作者报告；本机无法重编 2.17 源码树且缺少 `expecttest`，修复后通过状态标 `guided`。
- mini-case：`logcumsumexp_jvp` 把前缀和提升到 `at::toOpMathType` 再转回，说明“语义守恒”既包括整数回绕，也包括浮点累积精度与输出 dtype 契约。

## 自我检核

- [ ] 能画出 eager → FX → Inductor → `CppOverrides` → C++ 编译器的链路，并指出本案例为什么落在 codegen 层。
- [ ] 能解释 `-INT_MIN` 与 `std::abs(INT_MIN)` 为什么是未定义行为，以及为什么用无符号转换能定义回绕。
- [ ] 能说出 int8/int16 为什么不需要在 `neg` 里加无符号转换，但需要在 `abs` 里避免 `std::abs` 的整数提升。
- [ ] 能解释 `test_neg_abs_int_min_wraps` 为什么要用 `n = 67`、`simd_lengths_to_test()`、`torch._dynamo.reset()` 与 `metrics.reset()`。
- [ ] 能用本机 wheel 2.16 复现至少一个 eager/Inductor 差异，并区分“wheel 实测”与“源码树修复后 guided 验证”。
- [ ] 能列出至少三个维护者会追问的范围问题，并区分已验证的 CPU 标量/向量路径与未验证的其他后端。
- [ ] 能说明 `logcumsumexp_jvp` 的 opmath dtype 修复与本案例在契约、测试与层级上的异同。

## 延伸阅读

- **issue #198555**：https://github.com/pytorch/pytorch/issues/198555 。读原始复现、gcc 13.3 输出与作者对 `add`/`sub`/`mul` 先例的说明；对照本章 26.3 与 26.4。
- **PR #198601**：https://github.com/pytorch/pytorch/pull/198601 。读 commit message 的测试计划、Claude review 对 `simd_lengths_to_test()` 的要求、作者的回复与 AI 披露评论；对照 26.4 与 26.7。
- **本地 `torch/_inductor/codegen/cpp.py:756`、`torch/_inductor/codegen/cpp.py:787`、`torch/_inductor/codegen/cpp.py:637`、`torch/_inductor/codegen/cpp.py:1233`、`torch/_inductor/codegen/cpp.py:1351`、`torch/_inductor/codegen/cpp.py:1717`**：分别看 `CppOverrides.abs`/`neg`、`arith_promoted` 先例、向量 `abs`/`neg`；配合 `torch/_inductor/codegen/cpp_utils.py:186` 理解 `CppCSEVariable.dtype`。
- **本地 `test/inductor/test_cpu_repro.py:2958`、`test/inductor/test_cpu_repro.py:2980`、`test/inductor/test_cpu_repro.py:115` 与 `test/inductor/test_torchinductor.py:772`**：看既有溢出测试、新回归测试、`simd_lengths_to_test` 与 `check_model` 的对比逻辑；这是写同类回归测试的直接模板。
- **本地 `torch/csrc/autograd/FunctionsManual.cpp:1204` 与 `test/test_autograd.py:13384`**：读 `logcumsumexp_jvp` 的 opmath 累积实现与 fp16 溢出测试；配合 PR #209128 的提交说明对比两类正确性修复。
- **PyTorch Docs — `torch.compile` troubleshooting / Inductor output code**：https://pytorch.org/docs/stable/torch.compiler_troubleshooting.html 与 https://pytorch.org/docs/stable/torch.compiler_debugging.html 。用 `TORCH_LOGS="output_code"` 观察生成 C++，把本章的“读生成式”方法用到其他 dtype/op 上。

> 下一章把视角从 C++ 代码生成切到 Python 协议层：Dynamo 在序列重复中如何偏离 CPython 的 `PyNumber_AsSsize_t`，以及一个 3 文件的小补丁如何用协议级测试锁住差异。

→ [Ch 27 案例解剖二：Dynamo 协议一致性](./27-case-study-dynamo-protocol-parity.md)
