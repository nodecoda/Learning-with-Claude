# Ch 27 — 案例解剖二：Dynamo 协议一致性——序列重复与 PyNumber_AsSsize_t

> **目标**：沿着 PR #210436 → commit `f6136bb8c59` 及其 ghstack 前置 #210408，读懂 Dynamo 如何在 Python 对象协议层复刻 CPython 的序列重复（sequence repeat）：区分 `_PyNumber_Index`、`PyNumber_Index` 与 `PyNumber_AsSsize_t`，理解 `int` 子类、非 int 的 `__index__` 返回值、溢出错误消息三类偏差，为什么修复落在 `torch/_dynamo/variables/object_protocol.py` 而不是 trace 规则，以及如何用协议级测试锁住这些差异。
>
> **环境/基线**：源码树 `/data/pytorch`（`version.txt = 2.17.0a0`，HEAD `fd9446a5b80c`，2026-12-22）；运行环境 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665`，无 GPU）。wheel 是旧快照，用来复现修复前的 Dynamo 行为；修复后的仓库测试需要 2.17 构建并安装 `expecttest`（本机缺失），标 `guided`。GitHub 信息来自 2026-12-30 只读 `gh` 查询。
>
> **前置**：[Ch 16 Dynamo、FX、FakeTensor 与 Export](./16-dynamo-fx-fake-tensor-and-export.md)、[Ch 20 写维护者愿意合的回归测试](./20-writing-regression-tests-maintainers-trust.md)、[Ch 25 选题策略与 issue 地景](./25-contribution-strategy-and-issue-landscape.md)。

---

## 27.1 为什么维护者关心

Dynamo 的本质是把 Python 字节码（bytecode）翻译成 FX 图，并在运行时用 guard 复用编译结果。它必须对用户程序保持**语义守恒**：`torch.compile(fn)(...)` 的结果、异常类型与异常消息，都应与 eager 执行一致。对 Tensor 计算，这通常体现为算子/dtype/设备语义；对 Python 对象协议，它体现为**协议一致性（protocol parity）**：`__index__`、`__len__`、`__iter__`、序列重复等 CPython 抽象层（abstract layer）行为是否逐条对齐。

序列重复看起来只是 `[1, 2] * n`，但它同时暴露三类维护者非常在意的风险：

- **静默错误**：`int` 子类重写了 `__index__` 时，Dynamo 旧实现调用了它，导致 `[1, 2] * IntWithIndex(2)` 重复 100 次而不是 2 次；程序不报错，只是结果完全不对。
- **异常语义漂移**：`__index__` 返回 `str` 时，CPython 抛 `TypeError: __index__ returned non-int (type str)`；Dynamo 旧实现抛出 `InternalTorchDynamoError`，内部信息是 `'<' not supported between instances of 'str' and 'int'`。用户看到的不是 Python 协议错误，而是编译器内部错误。
- **错误消息契约**：溢出时 CPython 的消息包含操作数类型名（`cannot fit 'IndexOverflow' into an index-sized integer`）；旧实现硬编码 `'int'`，用户和测试都难以定位操作数。

修复这一层的问题是**一个共享协议 helper 的问题**，不是某个算子的特例：`pysequence_repeat` 同时服务 list、tuple、str、bytes、bytearray 等序列类型；`pysequence_inplace_repeat` 服务 `*=`；`pynumber_as_ssize_t` 还被 `getindex`、`int(x, base)`、`_wrap_indexargfunc` 等调用。把它修在 `torch/_dynamo/variables/object_protocol.py`，才能一次对齐所有调用方，而不是在每个 `VariableTracker` 里复制一份判断。

## 27.2 先建立直觉：CPython 的序列重复协议

先看 CPython 侧 `[1, 2] * n` 的抽象层路径（对应 CPython `Objects/abstract.c` 的 `PyNumber_Multiply` / `sequence_repeat`）：

```text
Python 字节码 BINARY_OP *
  -> PyNumber_Multiply(v, w)
       -> binary_op1: 先试 nb_multiply
            （int/float/complex 等数值类型在这里处理）
       -> 若返回 NotImplemented，按顺序回退到 sq_repeat：
            v.tp_as_sequence.sq_repeat 存在 -> sequence_repeat(v, w)
            w.tp_as_sequence.sq_repeat 存在 -> sequence_repeat(w, v)
            （第二个分支用于 n * [1, 2] 这种反向写法）
       -> sequence_repeat(seq, n)
            1. 检查 n 是否 index-like（pyindex_check）
            2. count = PyNumber_AsSsize_t(n, PyExc_OverflowError)
                 -> _PyNumber_Index(n)
                      - 如果 n 是 PyLong（含 int 子类）：原样返回，不调用 __index__
                      - 否则：要求有 nb_index，调用它，并检查返回值是 int
                 -> PyLong_AsSsize_t
                      - 转成 C 的 Py_ssize_t
                      - 超出范围：OverflowError("cannot fit '<type>' into an index-sized integer")
                 -> err 非 NULL 时把 OverflowError 重映射为该异常类型
            3. 调用 seq 的 sq_repeat(seq, count)
  -> list_repeat / tuple_repeat / bytes_repeat / bytearray_repeat ...

`v *= n` 走 PyNumber_InPlaceMultiply：
  -> binary_iop1: 先试 nb_inplace_multiply / nb_multiply
  -> NotImplemented 时优先 v.sq_inplace_repeat，其次 v.sq_repeat，最后 w.sq_repeat
  -> 同样经过 sequence_repeat / PyNumber_AsSsize_t
```

这里的关键区分是三个 C API，Dynamo 在 `torch/_dynamo/variables/object_protocol.py` 中分别镜像：

| CPython API | Dynamo 对应 | 语义 | 典型调用方（源码锚点） |
|---|---|---|---|
| `_PyNumber_Index` | `_pynumber_index`（`torch/_dynamo/variables/object_protocol.py:1236`） | int 或子类原样返回；否则调用 `nb_index` 并检查结果是 int | `pynumber_as_ssize_t`（`torch/_dynamo/variables/object_protocol.py:1210`）、`pynumber_index`（`torch/_dynamo/variables/object_protocol.py:1275`）、`float()` 的 index 分支（`torch/_dynamo/variables/object_protocol.py:1132`）、`bin/oct/hex`（`torch/_dynamo/variables/object_protocol.py:1292`） |
| `PyNumber_Index` | `pynumber_index`（`torch/_dynamo/variables/object_protocol.py:1268`） | 先 `_PyNumber_Index`，再把非精确 int 转成 exact int | `int()`（`torch/_dynamo/variables/object_protocol.py:1003`）、`float()` 的 `__index__` 分支（`torch/_dynamo/variables/object_protocol.py:1081`） |
| `PyNumber_AsSsize_t` | `pynumber_as_ssize_t`（`torch/_dynamo/variables/object_protocol.py:1196`） | `_PyNumber_Index` → `PyLong_AsSsize_t`；溢出时按 `err` 抛出或裁剪 | `getindex`（`torch/_dynamo/variables/object_protocol.py:1152`）、`_wrap_indexargfunc`（`torch/_dynamo/variables/base.py:813`）、序列重复（`torch/_dynamo/variables/object_protocol.py:1832` 与 `torch/_dynamo/variables/object_protocol.py:1852`） |

把这三者混成一个函数，正是旧实现偏离的根源：旧 `pysequence_repeat` 直接调用 `n.nb_index_impl(tx)`，跳过了 `_PyNumber_Index` 的“int 子类原样返回”规则，也绕开了 `_pynumber_index` 对返回值的类型检查；随后 `validate_sequence_repeat_count` 只做范围判断并硬编码 `'int'`。

## 27.3 真实 commit、PR 与 issue 解剖

### 27.3.1 PR 与 ghstack 时间线

PyTorch 使用堆叠式 PR 工具 ghstack（把一个 stack 里的多个 PR 依次依赖，合入后自动 rebase 后继 PR）；本案例的两层是 #210408 与 #210436。

| 对象 | 事实 | 说明 |
|---|---|---|
| PR #210436 | 标题 `[dynamo] Use PyNumber_AsSsize_t in sequence repeat`；作者 `guilhermeleobas`；创建 2026-12-20，关闭 2026-12-21 | `Part of #192126`（`Support bytearray in Dynamo`），不是 `Fixes` 单个 issue |
| commit `f6136bb8c59` | 2026-12-21 13:23 UTC 落地；`git show --stat` 显示 3 文件、50 行新增、3 行删除 | test +47，`torch/_dynamo/variables/base.py` 1 行替换，`torch/_dynamo/variables/object_protocol.py` 2 行替换 |
| GitHub 口径 | `state = CLOSED`、`mergedAt = None`，标签含 `Merged`；comments 9、reviews 2 | 两个 approval：`hameerabbasi` 与 `Skylion007`；ghstack 合入后常见 `CLOSED + Merged` |
| ghstack 前置 | commit `3c506be5a85` / PR #210408，标题 `[dynamo] Match CPython's _PyNumber_Index / PyNumber_Index for int subclasses` | 先拆分 `_pynumber_index` / `pynumber_index`，把适配 `PyNumber_AsSsize_t` 的调用点切到 `pynumber_as_ssize_t`，并删除 `validate_sequence_repeat_count` |
| PR #210436 自身提交 | `gh pr view --json commits` 显示 `6908e93aae7`（主体）与 `2e5f94980d7`（匹配 3.15 错误消息的测试调整） | PR 累计 diff 在 `torch/_dynamo/variables/object_protocol.py` 是 +4/-19；rebase 到 main 后落地 commit 只剩未重复的部分 |

这里有一个非常重要的“读 PR  vs 读落地 commit”的差别：

- 如果只看 `git show f6136bb8c59`，会看到 `torch/_dynamo/variables/object_protocol.py` 只改了 2 行 docstring、`torch/_dynamo/variables/base.py` 只改了 1 行 docstring，真正的调用点切换与 validator 删除已经不在这个 commit 里——因为同 stack 的 #210408 先合入，把 `_PyNumber_Index`/`PyNumber_Index` 拆分和序列重复调用点迁移带进了 main。
- 如果只看 PR #210436 的描述与累计 diff，会看到完整故事：“Both functions now call `pynumber_as_ssize_t(tx, n, OverflowError)`, and `validate_sequence_repeat_count` is removed”。
- **当前 HEAD 的最终状态**与 PR 描述一致：`torch/_dynamo/variables/object_protocol.py:1832` 与 `torch/_dynamo/variables/object_protocol.py:1852` 都调用 `pynumber_as_ssize_t(tx, n, OverflowError)`，`validate_sequence_repeat_count` 不存在；`torch/_dynamo/variables/base.py:3351` 的 `sq_repeat_impl` docstring 也已改为 `pynumber_as_ssize_t`。

这提醒维护者：在 ghstack 仓库里，PR 的“最终效果”和某个落地 commit 的“增量”经常不是一回事；review 时要看 stack 的依赖顺序与当前 main 的最终树，而不是只读一条 commit。

### 27.3.2 旧实现到底错在哪

旧实现（来自 `3c506be5a85` 之前，即修复前）在 `pysequence_repeat` 与 `pysequence_inplace_repeat` 中前 8 行相同，最后分别调用 `sq_repeat_impl` / `sq_inplace_repeat_impl`。以 `pysequence_repeat` 为例：

```python
n_type = maybe_get_python_type(n)
if not pyindex_check(n_type):
    raise_type_error(
        tx,
        f"can't multiply sequence by non-int of type '{n.python_type_name()}'",
    )
count = n.nb_index_impl(tx)
validate_sequence_repeat_count(tx, count)
return seq.sq_repeat_impl(tx, count)
```

`validate_sequence_repeat_count` 的内容是：

```python
n = count.as_python_constant()
if n < -sys.maxsize - 1 or n > sys.maxsize:
    raise_observed_exception(
        OverflowError,
        tx,
        args=["cannot fit 'int' into an index-sized integer"],
    )
```

把这三段和 CPython 的 `sequence_repeat` 对齐，就能看到三个偏差：

1. **绕过了 `_PyNumber_Index` 对 int 子类的规则**：CPython 对 `PyLong` 子类直接原样返回，不调用其 `__index__`；`nb_index_impl` 会走用户定义的 `__index__`。于是 `IntWithIndex(2)` 被变成 `100`，`[1, 2] * IntWithIndex(2)` 重复 100 次（长度 200），`values *= IntWithIndex(2)` 长度 100。
2. **绕过返回类型检查**：`IndexReturnsStr.__index__` 返回 `"x"` 时，`nb_index_impl` 返回字符串常量；旧 `validate_sequence_repeat_count` 做 `n < -sys.maxsize - 1`，在 Python 层触发 `TypeError: '<' not supported between instances of 'str' and 'int'`，Dynamo 把它包成 `InternalTorchDynamoError`，而不是协议层应抛的 `TypeError: __index__ returned non-int (type str)`。
3. **错误消息写死 `'int'`**：即使 `IndexOverflow` 不是 `int`，旧 validator 仍然报告 `cannot fit 'int' into an index-sized integer`；CPython 会报告操作数类型名 `'IndexOverflow'`。

### 27.3.3 修复后的调用链

修复把两个入口统一为：

```python
count = pynumber_as_ssize_t(tx, n, OverflowError)
return seq.sq_repeat_impl(tx, count)
```

`pynumber_as_ssize_t`（`torch/_dynamo/variables/object_protocol.py:1196`）做的事情是：

1. 调用 `_pynumber_index(tx, item)`（`torch/_dynamo/variables/object_protocol.py:1210`）。如果有人传入 `int` 或 `int` 子类，`_pynumber_index` 在 `torch/_dynamo/variables/object_protocol.py:1244` 判断 `pylong_check(obj.python_type())` 且不是 `SymNodeVariable` 后原样返回；因此 `IntWithIndex.__index__` 不会被调用。
2. 如果返回值是 `SymNodeVariable`，在 `torch/_dynamo/variables/object_protocol.py:1215` 调用 `evaluate_expr(tx.output)` 做带 guard 的特化；否则取 `as_python_constant()`（`torch/_dynamo/variables/object_protocol.py:1217`）。
3. 在 `torch/_dynamo/variables/object_protocol.py:1223` 用 `int.__index__(val)` 把 `bool` 或 `int` 子类转成普通 `int`，避免用户 `__int__` 或比较方法介入。
4. 在 `torch/_dynamo/variables/object_protocol.py:1224` 判断是否在 `[-sys.maxsize - 1, sys.maxsize]`；若 `err is None`（`torch/_dynamo/variables/object_protocol.py:1226`）则裁剪到边界，否则在 `torch/_dynamo/variables/object_protocol.py:1229` 调用 `raise_observed_exception(err, tx, args=[...])`，消息用 `item.python_type_name()` 拼出操作数类型（`torch/_dynamo/variables/object_protocol.py:1232`）。
5. 两个序列重复入口传入 `OverflowError`，所以溢出时抛出 `OverflowError` 而不是默认的 `IndexError`。

对于 `__index__` 返回非 int 的情况，`_pynumber_index` 在 `torch/_dynamo/variables/object_protocol.py:1255` 调用 `obj.nb_index_impl(tx)` 后，在 `torch/_dynamo/variables/object_protocol.py:1258` 用 `pylong_check(result.python_type())` 检查；失败时按 Python 版本抛错：3.15+ 使用 `torch/_dynamo/variables/object_protocol.py:1260` 的 `X.__index__() must return an int, not str`，3.14 及更早使用 `torch/_dynamo/variables/object_protocol.py:1262` 的 `__index__ returned non-int (type str)`。这与 CPython 3.14/3.15 的消息差异一致。

`torch/_dynamo/variables/object_protocol.py` 的注释还指向 CPython 3.13 的 `Objects/abstract.c` 实现（`torch/_dynamo/variables/object_protocol.py:1206` 等链接），说明这些 helper 的设计目标是逐条对齐 CPython 抽象层，而不是“近似行为”。

### 27.3.4 与 issue #192126 的关系

issue #192126 是 `Support bytearray in Dynamo`，当前状态为 OPEN；它列出了 bytearray 在 Dynamo 中的能力缺口，其中就包括 `b * 2` 触发 `Unsupported: sq_repeat_impl not implemented`。要把 bytearray 纳入 `VariableTracker`，序列重复协议必须先正确；否则新增的 `ByteArrayVariable` 会复制旧的 `nb_index_impl` 逻辑，把同样的偏差带到新类型上。PR #210436 的 `Part of #192126` 正是这个含义：它不是单点修 bug，而是给后续 bytearray 支持铺协议地基。

## 27.4 源码锚点

### 27.4.1 Python 协议 helper

| 位置 | 作用 | 读法 |
|---|---|---|
| `torch/_dynamo/variables/object_protocol.py:1196` | `pynumber_as_ssize_t` | 镜像 `PyNumber_AsSsize_t`；先 `_pynumber_index`，再 `PyLong_AsSsize_t` 范围检查 |
| `torch/_dynamo/variables/object_protocol.py:1201` | docstring | 明确写出 `_PyNumber_Index(item)` 后再 `PyLong_AsSsize_t`，并引用 CPython `Objects/abstract.c` |
| `torch/_dynamo/variables/object_protocol.py:1210` | 调用 `_pynumber_index` | **修复的关键**：不再直接调用 `n.nb_index_impl(tx)` |
| `torch/_dynamo/variables/object_protocol.py:1214` | `SymNodeVariable` 特化 | 符号 int 需要 `evaluate_expr` 并带 guard，才能变成 C 的 `ssize_t` |
| `torch/_dynamo/variables/object_protocol.py:1223` | `int.__index__(val)` | 把 `bool`/int 子类转成普通 int，不触发用户 `__int__` 或比较 |
| `torch/_dynamo/variables/object_protocol.py:1224` | 范围检查 | `[-sys.maxsize - 1, sys.maxsize]`，对应 `Py_ssize_t` |
| `torch/_dynamo/variables/object_protocol.py:1229` | `raise_observed_exception(err, ...)` | `err` 为 `OverflowError` 时向上抛；消息在 `torch/_dynamo/variables/object_protocol.py:1232` 使用 `item.python_type_name()` |
| `torch/_dynamo/variables/object_protocol.py:1236` | `_pynumber_index` | 镜像 `_PyNumber_Index`；int/subclass 在 `torch/_dynamo/variables/object_protocol.py:1244` 原样返回；`SymNodeVariable` 不早退，走 `nb_index_impl` 特化 |
| `torch/_dynamo/variables/object_protocol.py:1249` | 无 `nb_index` 检查 | 抛 `'X' object cannot be interpreted as an integer` |
| `torch/_dynamo/variables/object_protocol.py:1255` | `obj.nb_index_impl(tx)` | 只有非 int 类型会走到这里 |
| `torch/_dynamo/variables/object_protocol.py:1258` | 返回值类型检查 | 非 `PyLong` 抛 `TypeError`；3.15+ 消息在 `torch/_dynamo/variables/object_protocol.py:1260`，3.14 及更早在 `torch/_dynamo/variables/object_protocol.py:1262` |
| `torch/_dynamo/variables/object_protocol.py:1268` | `pynumber_index` | 镜像 `PyNumber_Index`；在 `torch/_dynamo/variables/object_protocol.py:1275` 调 `_pynumber_index`，在 `torch/_dynamo/variables/object_protocol.py:1276` 把非 exact int 复制成 exact int |
| `torch/_dynamo/variables/object_protocol.py:1814` | `pysequence_repeat` | 序列重复入口；`torch/_dynamo/variables/object_protocol.py:1826` 取类型，`torch/_dynamo/variables/object_protocol.py:1827` 检查 index-like，`torch/_dynamo/variables/object_protocol.py:1832` 调 `pynumber_as_ssize_t`，`torch/_dynamo/variables/object_protocol.py:1833` 调 `sq_repeat_impl` |
| `torch/_dynamo/variables/object_protocol.py:1836` | `pysequence_inplace_repeat` | 原地重复入口；`torch/_dynamo/variables/object_protocol.py:1852` 调 `pynumber_as_ssize_t`，`torch/_dynamo/variables/object_protocol.py:1853` 调 `sq_inplace_repeat_impl` |
| `torch/_dynamo/variables/object_protocol.py:1856` | `pynumber_multiply` | `torch/_dynamo/variables/object_protocol.py:1868` 先试 `nb_multiply`；失败后在 `torch/_dynamo/variables/object_protocol.py:1872`/`torch/_dynamo/variables/object_protocol.py:1874` 对左/右操作数尝试 `sq_repeat` |
| `torch/_dynamo/variables/object_protocol.py:1884` | `pynumber_inplace_multiply` | `torch/_dynamo/variables/object_protocol.py:1896` 先试 `nb_inplace_multiply`/`nb_multiply`；失败后按 `sq_inplace_repeat` → `sq_repeat` → 右操作数 `sq_repeat` 回退 |
| `torch/_dynamo/variables/base.py:808` | 导入 `pynumber_as_ssize_t` | `_wrap_indexargfunc` 的复用入口；`torch/_dynamo/variables/base.py:813` 以 `err=OverflowError` 调用 |
| `torch/_dynamo/variables/base.py:3343` | `VariableTracker.sq_repeat_impl` 默认实现 | 未实现时 `unimplemented(...)`；`torch/_dynamo/variables/base.py:3351` docstring 说明 count 由 `pynumber_as_ssize_t` 产生 |

### 27.4.2 序列实现如何使用 count

| 位置 | 作用 | 读法 |
|---|---|---|
| `torch/_dynamo/variables/lists.py:367` | `ListVariable.sq_repeat_impl` | `torch/_dynamo/variables/lists.py:372` 取 `count.as_python_constant()`；`torch/_dynamo/variables/lists.py:373` 保留 tuple 对 `n == 1` 或空序列的恒等；`torch/_dynamo/variables/lists.py:376` 做 `self.items * n`；`torch/_dynamo/variables/lists.py:377` 捕获 `MemoryError`/`OverflowError` 并以 observed exception 重抛 |
| `torch/_dynamo/variables/lists.py:1278` | `ListVariable.sq_inplace_repeat_impl` | `torch/_dynamo/variables/lists.py:1284` 检查可变性；`torch/_dynamo/variables/lists.py:1289` 取 count；`torch/_dynamo/variables/lists.py:1291` 计算新 items；`torch/_dynamo/variables/lists.py:1294` 记录 side effect 并原地替换 |
| `torch/_dynamo/variables/lists.py:1689` | `DequeVariable.sq_repeat_impl` | 复用 `_repeat_items`；deque 的重复语义与 list 不同（受 `maxlen` 限制） |
| `torch/_dynamo/variables/lists.py:1701` | `DequeVariable.sq_inplace_repeat_impl` | 同样要求可变并记录 side effect |

`pynumber_as_ssize_t` 返回的是 `ConstantVariable(int)`（或带 guard 的折叠结果），所以 `ListVariable` 的 `count.as_python_constant()` 可以直接得到普通 `int`；这也是为什么把转换放在协议层比在每个序列类里各自解析 `n` 更一致。

## 27.5 测试与证据

### 27.5.1 三个测试辅助类与三个测试方法

测试文件 `test/dynamo/test_nb_multiply.py` 在顶部定义三个专门构造协议边界的类：

- `IndexOverflow`（`test/dynamo/test_nb_multiply.py:17`）：`__index__` 返回 `sys.maxsize + 1`（`test/dynamo/test_nb_multiply.py:18`），用于触发溢出。
- `IndexReturnsStr`（`test/dynamo/test_nb_multiply.py:22`）：`__index__` 返回 `"x"`（`test/dynamo/test_nb_multiply.py:24`），用于触发 `__index__` 返回非 int 的 `TypeError`。
- `IntWithIndex`（`test/dynamo/test_nb_multiply.py:27`）：继承 `int`，但把 `__index__` 重写为返回 `100`（`test/dynamo/test_nb_multiply.py:29`），用于验证 `PyNumber_Index` 不会调用 int 子类的 `__index__`。

三个测试方法都位于 `TestNbMultiply`（`test/dynamo/test_nb_multiply.py:119`，`hw_classification = HardwareClassification.GENERIC` 在 `test/dynamo/test_nb_multiply.py:120`）中，并使用 `@make_dynamo_test`：

1. `test_sequence_repeat_index_overflow_names_type`（`test/dynamo/test_nb_multiply.py:212`）：断言 `[1] * IndexOverflow()`、`IndexOverflow() * (1,)`、`values *= IndexOverflow()` 都抛 `OverflowError`，消息为 `cannot fit 'IndexOverflow' into an index-sized integer`（`test/dynamo/test_nb_multiply.py:213`）。三条语句分别覆盖左操作数重复、右操作数重复、原地重复。
2. `test_sequence_repeat_index_returns_non_int`（`test/dynamo/test_nb_multiply.py:223`）：断言 `[1] * IndexReturnsStr()` 与 `values *= IndexReturnsStr()` 抛 `TypeError`；`sys.version_info >= (3, 15)` 时使用 `IndexReturnsStr.__index__() must return an int, not str`（`test/dynamo/test_nb_multiply.py:225`），否则使用 `__index__ returned non-int (type str)`（`test/dynamo/test_nb_multiply.py:227`）。这是对 CPython 版本差异的显式建模。
3. `test_sequence_repeat_int_subclass_skips_index`（`test/dynamo/test_nb_multiply.py:235`）：断言 `[1, 2] * IntWithIndex(2) == [1, 2, 1, 2]`（`test/dynamo/test_nb_multiply.py:236`）、`IntWithIndex(2) * (1,) == (1, 1)`（`test/dynamo/test_nb_multiply.py:237`）、`values *= IntWithIndex(2)` 后 `values == [1, 1]`（`test/dynamo/test_nb_multiply.py:238` 到 `test/dynamo/test_nb_multiply.py:240`）。如果旧代码调用 `__index__`，前两者会得到 100 次重复，测试立即失败。

`@make_dynamo_test` 来自 `torch/testing/_internal/common_utils.py:2524`：它先执行一次 eager 版本的测试函数（`torch/testing/_internal/common_utils.py:2545` 的 `dummy()`），再用 `optimize_assert(CompileCounter())` 包装 `dummy`（`torch/testing/_internal/common_utils.py:2547`）并执行（`torch/testing/_internal/common_utils.py:2548`），最后 reset Dynamo。因此 `assertRaisesRegex` 在 eager 与编译两条路径上都会被触发；如果两条路径的异常类型/消息不一致，测试就会失败。这也是为什么测试能把“Dynamo 返回 InternalTorchDynamoError”和“eager 返回 TypeError”区分开。

### 27.5.2 本机 CPython 3.14.4 的真实协议行为

在 `.scratch/pytorch-env` 中直接运行纯 Python（不经过 Dynamo）：

```text
$ .scratch/pytorch-env/bin/python - <<'PY'
import sys
class IndexOverflow:
    def __index__(self): return sys.maxsize + 1
class IndexReturnsStr:
    def __index__(self): return "x"
class IntWithIndex(int):
    def __index__(self): return 100
print([1, 2] * IntWithIndex(2))
print(IntWithIndex(2) * (1,))
for expr in ["[1] * IndexOverflow()", "IndexOverflow() * (1,)", "[1] * IndexReturnsStr()"]:
    try: eval(expr)
    except Exception as e: print(expr, "->", type(e).__name__, str(e))
PY
[1, 2, 1, 2]
(1, 1)
[1] * IndexOverflow() -> OverflowError cannot fit 'IndexOverflow' into an index-sized integer
IndexOverflow() * (1,) -> OverflowError cannot fit 'IndexOverflow' into an index-sized integer
[1] * IndexReturnsStr() -> TypeError __index__ returned non-int (type str)
```

这与测试期望完全一致，也验证了本机 Python 是 3.14.4（走 `__index__ returned non-int (type str)` 分支）；如果 CI 用 Python 3.15，测试会走另一条消息分支。

### 27.5.3 本机 wheel 2.16 的真实旧 Dynamo 行为

因为 `.scratch/pytorch-env` 的 wheel 2.16 是修复前快照，我们可以直接对比 eager 与 Dynamo。下面的脚本对八种写法分别跑 eager 与 `torch.compile(backend="eager", fullgraph=True)`，打印长度或错误（实测）：

```text
$ .scratch/pytorch-env/bin/python - <<'PY'
import sys, torch
print("torch", torch.__version__, "git", torch.version.git_version, "python", sys.version.split()[0])
class IndexOverflow:
    def __index__(self): return sys.maxsize + 1
class IndexReturnsStr:
    def __index__(self): return "x"
class IntWithIndex(int):
    def __index__(self): return 100
def r_sub(): return [1, 2] * IntWithIndex(2)
def r_sub_rev(): return IntWithIndex(2) * (1,)
def r_sub_i():
    v = [1]
    v *= IntWithIndex(2)
    return v
def r_ovf(): return [1] * IndexOverflow()
def r_ovf_rev(): return IndexOverflow() * (1,)
def r_ovf_i():
    v = [1]
    v *= IndexOverflow()
    return v
def r_ni(): return [1] * IndexReturnsStr()
def r_ni_i():
    v = [1]
    v *= IndexReturnsStr()
    return v
cases = [
    ("[1,2] * IntWithIndex(2)", r_sub),
    ("IntWithIndex(2) * (1,)", r_sub_rev),
    ("v=[1]; v *= IntWithIndex(2)", r_sub_i),
    ("[1] * IndexOverflow()", r_ovf),
    ("IndexOverflow() * (1,)", r_ovf_rev),
    ("v=[1]; v *= IndexOverflow()", r_ovf_i),
    ("[1] * IndexReturnsStr()", r_ni),
    ("v=[1]; v *= IndexReturnsStr()", r_ni_i),
]
for label, fn in cases:
    print(label)
    try:
        e = fn()
        print("  eager : OK len=" + str(len(e)))
    except Exception as ex:
        print("  eager : %s: %s" % (type(ex).__name__, str(ex).splitlines()[0]))
    torch._dynamo.reset()
    try:
        d = torch.compile(fn, backend="eager", fullgraph=True)()
        print("  dynamo: OK len=" + str(len(d)))
    except Exception as ex:
        line = next((l.strip() for l in str(ex).splitlines() if "Developer debug context" in l), str(ex).splitlines()[0])
        print("  dynamo: %s: %s" % (type(ex).__name__, line[:150]))
PY
torch 2.16.0+cpu git 3136e671b6655d0fc6b0ac390914ce030fdb473c python 3.14.4
[1,2] * IntWithIndex(2)
  eager : OK len=4
  dynamo: OK len=200
IntWithIndex(2) * (1,)
  eager : OK len=2
  dynamo: OK len=100
v=[1]; v *= IntWithIndex(2)
  eager : OK len=2
  dynamo: OK len=100
[1] * IndexOverflow()
  eager : OverflowError: cannot fit 'IndexOverflow' into an index-sized integer
  dynamo: Unsupported: Developer debug context: raised exception OverflowError("cannot fit 'int' into an index-sized integer")
IndexOverflow() * (1,)
  eager : OverflowError: cannot fit 'IndexOverflow' into an index-sized integer
  dynamo: Unsupported: Developer debug context: raised exception OverflowError("cannot fit 'int' into an index-sized integer")
v=[1]; v *= IndexOverflow()
  eager : OverflowError: cannot fit 'IndexOverflow' into an index-sized integer
  dynamo: Unsupported: Developer debug context: raised exception OverflowError("cannot fit 'int' into an index-sized integer")
[1] * IndexReturnsStr()
  eager : TypeError: __index__ returned non-int (type str)
  dynamo: InternalTorchDynamoError: TypeError: '<' not supported between instances of 'str' and 'int'
v=[1]; v *= IndexReturnsStr()
  eager : TypeError: __index__ returned non-int (type str)
  dynamo: InternalTorchDynamoError: TypeError: '<' not supported between instances of 'str' and 'int'
```

这张表同时钉住了三个缺陷：

- 三个 int 子类用例在 Dynamo 下分别返回 200/100/100 个元素，而 eager 是 4/2/2；根因是 `nb_index_impl` 调用了 `IntWithIndex.__index__`。
- 三个溢出用例的 Developer debug context 都写着 `'int'`，而 eager 是 `'IndexOverflow'`；根因是 `validate_sequence_repeat_count` 的消息硬编码。注意：在顶层 `torch.compile` 中，Dynamo 把观察到的异常包成 `Unsupported: Observed exception`，真正的异常在 debug context 里；仓库测试通过 `assertRaisesRegex` 在测试函数内部捕获，因此断言的是原始 `OverflowError`。
- 两个非 int `__index__` 用例在 Dynamo 下是 `InternalTorchDynamoError` 且 TypeError 消息完全跑偏（`'<' not supported`），而 eager 是协议规定的 `TypeError: __index__ returned non-int (type str)`。

补充一个测试机制细节：旧代码里 `__index__` 返回非 int 时，错误发生在 Dynamo 内部 `validate_sequence_repeat_count` 的 `n < -sys.maxsize - 1` 比较，这是 trace 代码的 Python 异常，不是用户代码的 observed exception，所以用户函数里的 `try/except` 也接不住，最终只能表现为 `InternalTorchDynamoError`；修复后 `_pynumber_index` 通过 `raise_type_error` 产生 observed exception，`assertRaisesRegex` 才能捕获协议规定的 `TypeError`。溢出用例则本来就是 observed exception，只是旧消息写成了 `'int'`。

### 27.5.4 本机基线探针与仓库测试收集限制

课程自带的两个探针在 wheel 上也已实跑，用来确认编译链路与 dispatcher 基线可用：

```text
$ .scratch/pytorch-env/bin/python ml/pytorch_maintainer/code/06_probe_compile.py
compiled output: tensor([4.0820, 0.4131, 0.0000, 2.1369])
graph_count: 1
graph_break_count: 0
ops_per_graph: [['<built-in function mul>', '<built-in function add>']]
guard_count: 9
first_guards: [('SHAPE_ENV', None), ('DETERMINISTIC_ALGORITHMS', None), ('GRAD_MODE', None), ('DEFAULT_DEVICE', ['utils_device.CURRENT_DEVICE == None'])]
```

`ml/pytorch_maintainer/code/03_probe_dispatch.py` 的输出显示张量 dispatch keys 为 `DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)`，`aten::relu` 注册表 53 项且 CPU/Meta 都存在（完整输出在 `.scratch/pytorch_maintainer_outputs/03_dispatch.txt`）。这些探针说明 wheel 环境能正常抓图、编译与走 dispatcher；它们不是序列重复修复的专项证据，但提供了“环境无异常”的基线。

仓库 Dynamo 测试无法在本机直接运行：`/data/pytorch` 的源码树未构建，直接在 `/data/pytorch` 跑 pytest 会导入源码 `torch` 而失败；在 `/tmp` 用 wheel 收集测试则因为 `expecttest` 缺失而在 `torch/testing/_internal/common_utils.py:60` 报 `ModuleNotFoundError: No module named 'expecttest'`（实测）。因此本章用独立脚本复现旧行为，修复后的 `346 passed` 与“3 个新测试旧代码失败”来自 PR 描述（历史报告）；在完整构建 + 安装测试依赖的环境中重跑属于 `guided`。

### 27.5.5 PR 报告的测试证据

PR 描述中的测试计划（历史报告，本机未运行）是：

```text
python -m pytest -n 16 test/dynamo/test_nb_multiply.py test/dynamo/test_list.py test/dynamo/test_bytearray.py
```

报告结果为 `346 passed`，并声称 `test/dynamo/test_nb_multiply.py` 中 3 个新测试在旧代码上失败。PR 还含两个提交：`6908e93aae7`（主体）与 `2e5f94980d7`（把测试里 3.15 的 `__index__` 错误消息对齐）；后者说明作者在 review/CI 中补了版本分支。

对照 #210408 的报告，前序 PR 跑了 9 个 Dynamo 测试文件（`test/dynamo/test_nb_index.py`、`test/dynamo/test_getitem.py`、`test/dynamo/test_sequence_ops.py`、`test/dynamo/test_list.py`、`test/dynamo/test_functions.py`、`test/dynamo/test_misc.py`、`test/dynamo/test_bytearray.py`、`test/dynamo/test_nb_int.py`、`test/dynamo/test_nb_float.py`），报告 `2673 passed, 0 failed`，并新增 `test/dynamo/test_nb_index.py:349` 的 `test_int_subclass_index_not_called`。两条 PR 的测试设计相互补充：前序覆盖 int 子类在索引、删除、deque、size、slice 等多处调用；#210436 覆盖序列重复的溢出、非 int 返回与子类三件套。

## 27.6 Review / 维护者视角

### 27.6.1 reviewer 会问什么

| 问题 | 维护者期待的证据 | 本 PR 的答案 |
|---|---|---|
| 三种写法都覆盖了吗？ | `seq * n`、`n * seq`、`*= n` 都要有测试 | 三个新测试都分别覆盖；`test/dynamo/test_nb_index.py` 还覆盖索引、删除、deque、size、slice |
| int 子类为什么不能调用 `__index__`？ | 引用 `_PyNumber_Index` 的 PyLong 快速路径 | `_pynumber_index` 在 `torch/_dynamo/variables/lists.py:1244` 原样返回 PyLong/子类；测试用 `IntWithIndex` 验证 |
| `__index__` 返回非 int 怎么办？ | 抛 `TypeError`，消息与 CPython 版本一致 | `torch/_dynamo/variables/lists.py:1258` 检查；3.15 消息在 `torch/_dynamo/variables/lists.py:1260`，旧版消息在 `torch/_dynamo/variables/lists.py:1262` |
| 溢出消息为什么要带类型名？ | CPython 用操作数类型名；测试断言 `'IndexOverflow'` | `torch/_dynamo/variables/lists.py:1232` 用 `item.python_type_name()`；硬编码 validator 已删除 |
| 为什么传 `OverflowError`？ | `PyNumber_AsSsize_t` 在序列重复中传 `PyExc_OverflowError`；默认 `IndexError` 是给索引场景用的 | `torch/_dynamo/variables/lists.py:1832` 与 `torch/_dynamo/variables/lists.py:1852` 显式传 `OverflowError`；`getindex` 在 `torch/_dynamo/variables/lists.py:1152` 也用 `OverflowError` |
| `SymInt` 与动态 shape 会不会坏？ | 说明符号值如何特化、guard 如何产生 | `_pynumber_index` 在 `torch/_dynamo/variables/lists.py:1244` 排除 `SymNodeVariable`；`pynumber_as_ssize_t` 在 `torch/_dynamo/variables/lists.py:1215` 做 `evaluate_expr` |
| 为什么改 `torch/_dynamo/variables/object_protocol.py` 而不是 `ListVariable`？ | 序列重复是 CPython 抽象层协议，服务所有序列类型 | `pysequence_repeat` 被 list/tuple/str/bytes/bytearray 共用；`pynumber_as_ssize_t` 也被 getindex、base、`_wrap_indexargfunc` 共用 |
| 是否有未覆盖的 CPython 差异？ | 说明已知缺口 | #210408 明确说明未建模 `DeprecationWarning`（`__index__` 返回 strict int 子类时 CPython 的警告）；本章把它列为残余风险 |
| 测试能在旧代码上失败吗？ | 三个新测试对所有三种偏差都有断言 | PR 报告 3 个新测试旧代码失败；本机 wheel 2.16 实测复现了全部三类差异 |

### 27.6.2 协议层 vs trace 规则：为什么落点重要

Dynamo 处理 `BINARY_OP *` 时会经过 `pynumber_multiply` / `pynumber_inplace_multiply`，它们先尝试数值槽 `nb_multiply`，再回退到序列槽 `sq_repeat`。这条路径与 CPython 的 `PyNumber_Multiply` / `PyNumber_InPlaceMultiply` 一一对应，因此**“把 n 转成 ssize_t”属于对象协议，不属于某个序列对象的实现细节**。

如果修在 `ListVariable.sq_repeat_impl`：

- tuple、str、bytes、bytearray、deque 以及未来的 `ByteArrayVariable` 都要各自复制一份转换逻辑；
- `pynumber_multiply` 的反向分支（`n * seq`）与 `pynumber_inplace_multiply` 的回退分支需要重复处理；
- 错误消息、版本分支、SymInt 特化会出现多份实现，迟早再次漂移。

所以正确落点是 `pysequence_repeat` 与 `pysequence_inplace_repeat` 调 `pynumber_as_ssize_t`，并删除重复的 `validate_sequence_repeat_count`。这也是维护者常说的“在协议层修一次，让所有消费者受益”。

### 27.6.3 ghstack 口径与 review 证据

PR #210436 的 GitHub 数据是：`state = CLOSED`、`mergedAt = None`、标签含 `Merged`、comments 9、reviews 2（`hameerabbasi` 与 `Skylion007` 均 APPROVED）。维护者读 ghstack PR 时要注意：

- 不要用 `state == "MERGED"` 判断是否落地；在 PyTorch 里经常是 `CLOSED` + `Merged` 标签。
- stack 里的上一层 #210408 已经包含了 `_PyNumber_Index`/`PyNumber_Index` 拆分与 validator 删除；#210436 落地 commit 只剩 docstring 与测试增量。如果 reviewer 只看 #210436 的 `git show`，可能误以为“代码改动只有 docstring”，从而低估 PR 的实际协议修复。
- PR 的累计 diff（`gh pr view --json files`）与最终 commit 的 diff 可能不同；要结合 stack 顺序、base commit 和当前 HEAD 的最终树来 review。

### 27.6.4 AI 披露与人类验证

PR #210436 的 commit message 在 `## Agent details (if applicable)` 下明确写：

> Claude Code wrote the code, the tests and the text in this section.

同时 PR 由两位人类维护者批准（`hameerabbasi`、`Skylion007`），作者 `guilhermeleobas` 在 PR 线程中执行 rebase 与合并命令。与 Ch 26 的 PR #198601 相比，这个 PR 从描述阶段就把 AI 参与写在 `Agent details`，更符合 PyTorch AI 政策的“披露 + 人类负责”要求。维护者仍应独立检查：

- 三个测试是否在旧代码上真的失败，而不是只在新代码上通过；
- 测试是否覆盖 `seq * n`、`n * seq`、`*=` 三种形式；
- 错误消息是否按 Python 版本分支验证，而不是只在本机 3.14 通过；
- AI 生成的长描述里是否有夸大或遗漏（本 PR 的描述较短，且测试计划只有一行命令与 346 passed 的结果）。

## 27.7 踩雷集锦

1. **直接调用 `nb_index_impl`**：对 int 子类会错误触发 `__index__`；必须走 `_pynumber_index` 的 PyLong 快速路径。
2. **把 `pyindex_check` 当成完整校验**：它只检查类型有没有 `nb_index` 槽，不检查 `__index__` 返回值是不是 int；返回值类型在 `_pynumber_index` 的 `torch/_dynamo/variables/lists.py:1258` 检查。
3. **只修 `pysequence_repeat` 漏掉 `pysequence_inplace_repeat`**：`values *= n` 会继续走旧逻辑；本 PR 的两个入口都改，测试也覆盖了 `*=`。
4. **忘记 `err=OverflowError`**：`pynumber_as_ssize_t` 的默认 `err` 是 `IndexError`；序列重复必须传 `OverflowError`，否则溢出会抛错类型。
5. **把溢出消息写死成 `'int'`**：CPython 消息包含操作数类型名；测试直接断言 `'IndexOverflow'`。
6. **只测正向乘法**：`n * [1, 2]` 走 `pynumber_multiply` 的右操作数分支；不测会漏掉 `pysequence_repeat(w, v)` 的参数顺序问题。
7. **硬编码某一版 Python 的错误消息**：3.15 改成 `X.__index__() must return an int, not str`；测试在 `torch/_dynamo/variables/lists.py:224` 按 `sys.version_info` 分支，源码在 `torch/_dynamo/variables/lists.py:1259` 也分支。
8. **忽略已知缺口**：`DeprecationWarning`（strict int 子类作为 `__index__` 返回值时的警告）没有建模；在协议一致性 PR 里要明确写出“Not done”，而不是假装完全等价。
9. **只看落地 commit 不看 stack**：#210436 的 `git show` 只有 docstring/测试增量，真正的调用点切换在 #210408；只读一条 commit 会误判修改范围。
10. **用 `state == "MERGED"` 判断 ghstack PR**：会漏掉 `CLOSED + Merged` 的已落地 PR；应看标签与关闭时间。
11. **在本机未构建源码树或缺少 `expecttest` 时伪造 pytest 结果**：本机收集测试直接报 `ModuleNotFoundError`；应改用独立脚本复现旧行为，并明确标注修复后测试为 `guided`。
12. **把 AI 披露留到批准之后**：Ch 26 的 PR 在批准后补披露；更稳妥的做法是像本 PR 一样在 `Agent details` 中一开始就说明，并确保人类审阅者验证测试有效性。

## 动手练习

1. **复现三类偏差**：在 `.scratch/pytorch-env` 中用本章 27.5.3 的脚本分别去掉 `IntWithIndex` 的 `__index__`、把 `IndexReturnsStr.__index__` 改成返回 `1`、把 `IndexOverflow.__index__` 改成返回 `sys.maxsize`，观察哪些行为回到正常、哪些仍然触发旧错误。
2. **对齐 CPython 3.15 消息**：把 `test/dynamo/test_nb_multiply.py:224` 的版本分支与 `torch/_dynamo/variables/object_protocol.py:1259` 的分支对照，写出两个版本各自的完整消息；再用假想的 `sys.version_info` 检查测试是否会选对正则。
3. **检查 `SymInt` 路径**：构造一个 0 维整数 Tensor 作为重复次数（例如 `[1, 2] * torch.tensor(3)`，在支持 `__index__` 的路径上），分别用 eager 与 `torch.compile(backend="eager", fullgraph=True)` 运行；记录 Dynamo 是否特化、是否产生 guard，若失败写出栈与原因（可能属于 `guided`，不要改 `/data/pytorch`）。
4. **做一次协议层 vs trace 规则 review**：假设有人提议在 `ListVariable` 里修 `IntWithIndex`，列出 tuple、str、bytes、bytearray、`n * seq`、`*=` 六个场景分别会漏掉什么；再说明为什么共享 helper 更优。
5. **写一个更严格的测试**：在草稿中给 `test_sequence_repeat_index_overflow_names_type` 增加 `values = [1]; values *= IndexOverflow()` 的断言（现有测试已包含），再增加 `bytearray(b"a") * IndexOverflow()`；说明它需要哪些 `VariableTracker` 支持，为什么目前可能 graph break 而不是进入 `pysequence_repeat`。

## 本章重点整理

- Dynamo 必须在 Python 对象协议层对齐 CPython；序列重复走 `PyNumber_Multiply`/`PyNumber_InPlaceMultiply` → `sq_repeat` → `PyNumber_AsSsize_t`，其中 `PyNumber_AsSsize_t` = `_PyNumber_Index` + `PyLong_AsSsize_t`。
- `_PyNumber_Index` 对 int 及 int 子类原样返回，不调用 `__index__`；`PyNumber_Index` 再把非 exact int 转成 exact int；`PyNumber_AsSsize_t` 负责转 C `ssize_t` 并在溢出时按 `err` 抛 `OverflowError`。
- 旧实现 `n.nb_index_impl(tx)` + `validate_sequence_repeat_count` 造成三类偏差：int 子类被错误执行 `__index__`（100 倍重复）、非 int 返回值变成 `InternalTorchDynamoError`（消息 `'<' not supported`）、溢出消息硬编码 `'int'`。
- 修复是 `pysequence_repeat`（`torch/_dynamo/variables/object_protocol.py:1814`）与 `pysequence_inplace_repeat`（`torch/_dynamo/variables/object_protocol.py:1836`）调用 `pynumber_as_ssize_t(tx, n, OverflowError)`，并删除 `validate_sequence_repeat_count`；`pynumber_as_ssize_t` 在 `torch/_dynamo/variables/object_protocol.py:1196`，`_pynumber_index` 在 `torch/_dynamo/variables/object_protocol.py:1236`。
- 三个新测试分别覆盖溢出类型名、`__index__` 返回非 int、int 子类跳过 `__index__`，并都覆盖正向、反向、原地三种写法；`make_dynamo_test` 在 eager 与优化路径各执行一次。
- PR #210436 是 ghstack stack 的一部分：真正调用点切换与 validator 删除随 #210408（`3c506be5a85`）先落地，`f6136bb8c59` 只剩 docstring 与测试；当前 HEAD 最终状态与 PR 描述一致。
- 本机 CPython 3.14.4 与 wheel 2.16 的实测分别验证了协议期望与旧 Dynamo 偏差；修复后 346 passed 是 PR 历史报告，本机因缺少 `expecttest` 与未构建源码树无法重跑，标 `guided`。

## 自我检核

- [ ] 能画出 `PyNumber_Multiply` → `sq_repeat` → `PyNumber_AsSsize_t` → `_PyNumber_Index` → `PyLong_AsSsize_t` 的调用链，并指出 Dynamo 中对应函数。
- [ ] 能解释为什么 int 子类的 `__index__` 不应被调用，以及 `_pynumber_index` 的哪一行保证了这一点。
- [ ] 能说出 `_PyNumber_Index`、`PyNumber_Index`、`PyNumber_AsSsize_t` 三者的差别，并各举一个调用方。
- [ ] 能复述三个新测试分别锁住的偏差，并解释 `@make_dynamo_test` 为什么能比较 eager 与编译行为。
- [ ] 能解释为什么修复必须放在 `torch/_dynamo/variables/object_protocol.py` 而不是 `ListVariable`，以及 `n * seq`、`*=` 各自经过哪个回退分支。
- [ ] 能说明 PR #210436 与 #210408 的 stack 关系，以及为什么 `git show f6136bb8c59` 的 diff 比 PR 描述小。
- [ ] 能区分本机 wheel 实测、CPython 实测与 PR 历史报告，并对未运行的修复后测试标 `guided`。

## 延伸阅读

- **PR #210436**：https://github.com/pytorch/pytorch/pull/210436 。读 PR 描述的三种协议偏差、`Agent details`、测试计划与 3 个测试 diff；对照本章 27.3、27.4 与 27.5。
- **PR #210408**：https://github.com/pytorch/pytorch/pull/210408 。读 `_PyNumber_Index`/`PyNumber_Index` 拆分、`pynumber_as_ssize_t` 调用点迁移、`validate_sequence_repeat_count` 删除与 2673 passed 的报告；理解 ghstack stack 的上下文。
- **issue #192126**：https://github.com/pytorch/pytorch/issues/192126 。读 `Support bytearray in Dynamo` 的能力表与 `b * 2 -> Unsupported: sq_repeat_impl not implemented`；理解为什么序列重复协议是 bytearray 支持的前置。
- **本地 `torch/_dynamo/variables/object_protocol.py:1196`、`torch/_dynamo/variables/object_protocol.py:1236`、`torch/_dynamo/variables/object_protocol.py:1268`、`torch/_dynamo/variables/object_protocol.py:1814`、`torch/_dynamo/variables/object_protocol.py:1836`、`torch/_dynamo/variables/object_protocol.py:1856`、`torch/_dynamo/variables/object_protocol.py:1884`**：逐段读 `pynumber_as_ssize_t`、`_pynumber_index`、`pynumber_index`、序列重复与乘法的回退链；配合 `torch/_dynamo/variables/base.py:3343` 与 `torch/_dynamo/variables/lists.py:367` 看 count 如何被消费。
- **本地 `test/dynamo/test_nb_multiply.py:17`、`test/dynamo/test_nb_multiply.py:212`、`test/dynamo/test_nb_multiply.py:223`、`test/dynamo/test_nb_multiply.py:235` 与 `test/dynamo/test_nb_index.py:349`**：看三类协议测试与更广的 int 子类索引测试；配合 `torch/testing/_internal/common_utils.py:2524` 理解 `make_dynamo_test` 的双路径执行。
- **CPython `Objects/abstract.c` 的 `PyNumber_Multiply` / `PyNumber_InPlaceMultiply` / `PyNumber_AsSsize_t`，以及 `Objects/longobject.c` 的 `PyLong_AsSsize_t`**：源码中 `torch/_dynamo/variables/object_protocol.py` 的 docstring 给出了具体链接（如 `torch/_dynamo/variables/object_protocol.py:1206`）；对照阅读能把“协议一致性”落到 C 代码行。
- **PyTorch AI 政策**：`/data/pytorch/AI_POLICY.md`。读 AI 披露、人类理解与责任边界；对照本 PR 的 `Agent details` 与 Ch 26 的事后披露。

> 下一章进入第三个案例：c10d、序列化与向后兼容（backward compatibility, BC）。在写之前，先把本章的协议一致性方法记住：先找参考实现，再找共享 helper，最后用旧代码必失败的测试锁住差异。

→ [Ch 28 案例解剖三：c10d、序列化与 BC](./28-case-study-c10d-serialization-and-bc.md)
