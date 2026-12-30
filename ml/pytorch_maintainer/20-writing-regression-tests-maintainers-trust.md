# Ch 20 — 写一个维护者愿意合的回归测试

> **目标**：把“补了一个测试”升级为“提交了一份可复核的回归证据”：测试在旧代码上按预期失败，在新代码上通过；最小化到一个不变量；正确泛化设备/dtype；覆盖负例、边界与确定性；在算子语义场景用 `OpInfo` 生成测试；并能在 PR 中清楚区分本机实测、源码依据与历史构建报告。
> **环境/基线**：源码树 `/data/pytorch`，`2.17.0a0`，HEAD `fd9446a5b80c`（2026-12-22）；运行环境 `.scratch/pytorch-env`，Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version = 3136e671b665`，无 GPU。源码树已包含本章两个案例的落地提交（`f6136bb8c59`、`3e1482c104d`），但 wheel 是旧快照；本机可以复现部分行为，完整测试运行需要构建后的源码树与测试依赖（`guided`）。
> **前置**：[Ch 19 测试基础设施与 OpInfo](./19-testing-infrastructure-and-opinfo.md) 与 [Practice D](./practice-d-cross-subsystem-trace.md)。本章把 Ch 19 的机制用到两个真实 PR：Dynamo 序列重复协议（#210436）与 TCPStore barrier key 隔离（#209426）。

## 20.1 为什么维护者关心

维护者每天要判断的不是“这个测试有没有断言”，而是：**如果没有这个补丁，测试会不会失败？它失败的原因是否正是我们要修的那个不变量？** 一个测试如果旧代码也通过，它只是 smoke test；如果旧代码失败在新代码的无关路径，它不能证明修复；如果测试依赖随机种子、机器负载或某个 rank 的时序，它会把 CI 变成噪声。

所以，一个让 maintainer 愿意合的测试，至少要回答四个问题：

1. **红绿证据**：旧代码（或 revert 补丁后的构建）失败，新代码通过；失败类型、信息与测试名能对应到修复点。
2. **最小不变量**：测试尽量只包含触发问题所需的对象、输入和一个行为；不把模型训练、日志、网络初始化等无关变量混进来。
3. **泛化边界**：这属于设备无关的逻辑，还是所有加速器都应跑的算子语义，还是某个设备专属功能？对应的 `hw_classification`、实例化方式、dtype/Option 是否正确？
4. **负例与确定性**：非法输入、溢出、非整数、非数值用户值等边界是否被明确测到；测试是否固定种子、使用有限 timeout、清理进程组/store/lock，且不依赖执行顺序？

后面两个真实 PR 很适合做教材：一个在 Dynamo 的 Python 协议层，一个在 c10d 的 C++ TCPStore 层；它们都只有很小的测试 diff，却把“旧代码失败、新代码通过”的证据写得相对清楚。

## 20.2 先建立直觉：测试是“证伪器”，不是“保险丝”

把回归测试看成一条证伪流水线：

```text
现象/issue
   |
   v
最小复现（一个 API / 一个输入 / 一个错误类型）
   |
   v
旧代码运行测试  ---> 必须失败（并且失败在目标断言/异常上）
   |                         |
   |                         +-- 若通过：测试不能被修复证明，重写
   v
应用补丁
   |
   v
新代码运行测试  ---> 必须通过
   |
   +--> 同时跑相邻用例/负例，确认没有把别的协议分支打坏
   |
   +--> 检查设备/分类/OpInfo 是否让测试在正确矩阵上运行
```

这条流水线有三个容易混淆的层次：

| 层次 | 问题 | 典型入口 | 常见证据 |
|---|---|---|---|
| 单元/协议 | 这个函数/协议分支对不对？ | `torch/testing/_internal/common_utils.py:4216` 的 `TestCase` | `assertRaisesRegex`、精确值、版本分支 |
| 算子语义 | 这个 op 在设备/dtype/out/autograd 下对不对？ | `OpInfo` + `@ops` | `test/test_ops.py` 的 generated tests |
| 分布式/系统 | 多 rank、store、进程组生命周期对不对？ | `MultiProcessTestCase`、`MultiThreadedTestCase` | 2 rank/超时/清理/数值对照 |

写测试之前先选层；选错层，测试会变得又慢又不稳定。Dynamo 的序列重复协议属于单元/协议层；TCPStore barrier key 属于系统/store 层（但可以用单进程 store 缩小）；算子 dtype/out 行为才优先进入 OpInfo 生成矩阵。

### 20.2.1 提交前的最小检查表

| 检查项 | 通过标准 | 失败时先改什么 |
|---|---|---|
| 目标不变量 | 能用一句话说出测试锁定的契约 | 缩小测试或拆测试 |
| 旧代码失败 | 失败在目标异常/断言，而非环境 | 修 fixture 或重做复现 |
| 新代码通过 | 修复后同一命令通过 | 检查补丁是否覆盖完整分支 |
| 负例 | 错误类型、消息或边界值明确 | 去掉宽泛 `except Exception` |
| 分类 | `GENERIC`/`ACCELERATOR`/设备类匹配职责 | 调整 `hw_classification` 与实例化 |
| 确定性 | 固定种子、有界 timeout、清理资源 | 消除顺序依赖与裸 sleep |
| 覆盖 | 未无说明删除用例/扩大 skip | 恢复覆盖或解释原因 |

这张表不能替代真实运行，但能让作者在提交前自己发现大多数 review 会问的问题。

## 20.3 主线：四个案例维度

### 20.3.1 旧代码失败、新代码通过：先把“红”做干净

“旧代码失败”不等于“旧代码抛了任何异常”。一个合格的 red 需要：

- 失败在测试的断言/异常检查处，而不是测试环境、导入或 fixture 出错；
- 失败原因与补丁修复的不变量一一对应；
- 测试名、断言消息与 PR 描述能对应，reviewer 不必猜；
- 有条件时，在 revert 补丁或父提交上运行同一测试，记录失败输出；没有条件时，引用真实 PR 历史构建报告并明确标注证据来源。

`git show <commit>^:<path>` 可以不修改工作树就查看父提交的代码；本地完整 `git checkout`/重编属于 `guided`，不要在只读 `/data/pytorch` 课程环境中执行。真实 PR 里的“旧代码失败”通常来自作者在本地构建上 revert C++ 或 Python 修复后重跑测试；本章会把这类报告与本机 wheel 实测分开写。

一个可复核的取证顺序如下（前两步是源码历史只读，后两步需要构建好的测试树，标 `guided`）：

```bash
# 只读查看旧实现，不修改工作树；注意 #210408 先于 #210436 引入了 pynumber_as_ssize_t
git -C /data/pytorch show 3c506be5a85^:torch/_dynamo/variables/object_protocol.py | sed -n '1810,1865p'
git -C /data/pytorch show 3e1482c104d^:torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp | sed -n '1810,1845p'

# guided：在可构建的源码树中分别运行修复前/修复后的同一测试
python -m pytest test/dynamo/test_nb_multiply.py -k sequence_repeat
python -m pytest test/distributed/test_store.py -k barrier_does_not_use_user_keys
```

### 20.3.2 案例一：#210436 — 序列重复的 Python 协议对齐

PR `#210436` 标题为 `[dynamo] Use PyNumber_AsSsize_t in sequence repeat`，落地提交是 `f6136bb8c59`（2026-12-21；`git merge-base --is-ancestor f6136bb8c59 HEAD` 返回 0）。这个提交改 3 个文件：`test/dynamo/test_nb_multiply.py` +47 行，`torch/_dynamo/variables/base.py` 1 增 1 删，`torch/_dynamo/variables/object_protocol.py` 2 增 2 删（4 行变化，实际是 docstring 措辞）。

这里有一个真实的维护者陷阱：用 `git log -S 'pynumber_as_ssize_t(tx, n, OverflowError)'` 追历史，会发现把两个 `pysequence_*_repeat` 从 `nb_index_impl()` 切到 `pynumber_as_ssize_t` 的实现提交更早，是 `3c506be5a85`（#210408），且它是 `f6136bb8c59` 的祖先。也就是说，当前本地历史里 `f6136bb8c59^` 已经包含实现修复，`f6136bb8c59` 自身主要补测试与文档。PR 描述里的“3 个新测试在无修复时失败”是当时 PR 分支的历史报告；判断实际红绿基线必须核对当前祖先链，不能只信 PR 正文。

问题来自 CPython 协议：`sequence_repeat` 在计数时用 `PyNumber_AsSsize_t`，而 Dynamo 的 `pysequence_repeat` / `pysequence_inplace_repeat` 直接调用 `n.nb_index_impl()` 再做范围检查，绕过了 `_PyNumber_Index` 的语义。结果是三类偏差：

1. `int` 子类重写 `__index__` 时，Dynamo 错误地调用了它；
2. `__index__` 返回非 `int` 时，Dynamo 抛 `InternalTorchDynamoError`，而不是 Python 的 `TypeError`；
3. 溢出消息总是写 `'int'`，而不是实际操作数类型。

测试在 `test/dynamo/test_nb_multiply.py:211-240`，分三个测试方法，每个对应一种偏差：

```python
@make_dynamo_test
def test_sequence_repeat_index_overflow_names_type(self):
    msg = "cannot fit 'IndexOverflow' into an index-sized integer"
    with self.assertRaisesRegex(OverflowError, msg):
        [1] * IndexOverflow()
    with self.assertRaisesRegex(OverflowError, msg):
        IndexOverflow() * (1,)
    values = [1]
    with self.assertRaisesRegex(OverflowError, msg):
        values *= IndexOverflow()

@make_dynamo_test
def test_sequence_repeat_index_returns_non_int(self):
    if sys.version_info >= (3, 15):
        msg = r"IndexReturnsStr\.__index__\(\) must return an int, not str"
    else:
        msg = r"__index__ returned non-int \(type str\)"
    with self.assertRaisesRegex(TypeError, msg):
        [1] * IndexReturnsStr()
    values = [1]
    with self.assertRaisesRegex(TypeError, msg):
        values *= IndexReturnsStr()

@make_dynamo_test
def test_sequence_repeat_int_subclass_skips_index(self):
    self.assertEqual([1, 2] * IntWithIndex(2), [1, 2, 1, 2])
    self.assertEqual(IntWithIndex(2) * (1,), (1, 1))
    values = [1]
    values *= IntWithIndex(2)
    self.assertEqual(values, [1, 1])
```

三个辅助类在 `test/dynamo/test_nb_multiply.py:17-30`：`IndexOverflow.__index__` 返回 `sys.maxsize + 1`，`IndexReturnsStr.__index__` 返回 `"x"`，`IntWithIndex(int)` 故意让 `__index__` 返回 100（预期不应被调用）。测试的几个设计点值得学习：

- **三种语法都覆盖**：`[1] * obj`、`obj * (1,)`、`values *= obj`，分别命中序列在右、序列在左与原地重复，避免只修 `nb_multiply` 一个槽位。
- **负例精确到异常类型和消息**：溢出必须 `OverflowError` 且消息包含 `'IndexOverflow'`；非整数必须 `TypeError`，不能容忍 `InternalTorchDynamoError`。非整数消息还按 Python 版本分支（`sys.version_info >= (3, 15)`），避免上游 CPython 文本变化导致假失败。
- **正例防止过度修复**：`IntWithIndex` 必须像普通 `int` 一样重复 2 次，不能因为“跳过 `__index__`”而变成重复 100 次。
- **每个测试只有一个主题**：三个测试分别对应溢出、非整数、int 子类，不用一个大测试把所有断言混在一起。

当前实现位于 `torch/_dynamo/variables/object_protocol.py:1814-1853`：`pysequence_repeat` 与 `pysequence_inplace_repeat` 都调用 `pynumber_as_ssize_t(tx, n, OverflowError)`；`torch/_dynamo/variables/base.py:3343-3351` 的 `sq_repeat_impl` 文档同步说明 count 已由 `pynumber_as_ssize_t` 产生。注意区分“当前实现位置”与“单独引入该实现的提交”：后者是 #210408，而 #210436 把这些边界写成回归测试。

**红绿证据的边界**：PR 描述报告 `python -m pytest -n 16 test/dynamo/test_nb_multiply.py test/dynamo/test_list.py test/dynamo/test_bytearray.py` 得到 `346 passed`，并明确写“The 3 new tests in `test_nb_multiply.py` fail without the fix”。这是 GitHub PR 的历史报告，不是本机复现；而且当前祖先链里 #210408 已先引入实现，测试的真实红绿基线应取 #210408 之前的提交或 PR 当时的构建，而不是直接声称 `f6136bb8c59^` 一定失败。本机用 `torch 2.16.0+cpu` wheel 复测时，`IntWithIndex` 与 `IndexOverflow` 已经表现正确，`IndexReturnsStr` 在编译路径仍抛出 `InternalTorchDynamoError`（eager 路径抛 `TypeError`）；见 20.5 的实测输出。因此本机不能声称“三个测试全部在旧代码上失败”，完整红绿证据应引用 PR 报告，或在包含 #210408 之前的源码构建上重跑。

### 20.3.3 案例二：#209426 — TCPStore barrier 不污染用户 key

PR `#209426` 标题为 `[c10d] Keep TCPStore barrier counters out of the user key space`，落地提交是 `3e1482c104d`（2026-12-19；同样在 HEAD 祖先链中）。diff 只有两个文件：`test/distributed/test_store.py` +12 行，`torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp` +8/-13 行。

修复前的 `LibUVStoreDaemon::barrier` 把 arrival count 存在 `tcpStore_` 中调用者给的 key 下，并用 `std::stoll` 解析旧值。后果包括：

- 同名的数值用户值（如 `"100"`）会被当成已经到达的 rank，导致 barrier 虚假通过，并覆盖用户值；
- 同名的非数值用户值（如 `"abc"`）会让 `stoll` 抛错并断开客户端连接；
- 用户对同名 key 做 `set()` 会唤醒 barrier waiters。

回归测试在 `test/distributed/test_store.py:679-689`：

```python
def test_barrier_does_not_use_user_keys(self):
    store = self._create_store()
    # A numeric user value must not count as barrier arrivals.
    store.set("barrier_user_key", "100")
    with self.assertRaisesRegex(DistStoreError, "barrier timeout"):
        store.barrier("barrier_user_key", 2, timedelta(milliseconds=100))
    self.assertEqual(store.get("barrier_user_key"), b"100")
    # A non-numeric user value must not break the store connection.
    store.set("barrier_text_key", "abc")
    store.barrier("barrier_text_key", 1)
    self.assertEqual(store.get("barrier_text_key"), b"abc")
```

这个测试同样有几个可复用的设计点：

- **把用户 key 空间当成不变量**：先 `set` 用户值，再调用同名的 `barrier`，最后 `get` 验证值未变。它测的不是“barrier 能返回”，而是“barrier 不得与用户 key 共享状态”。
- **数值与非数值都覆盖**：`"100"` 覆盖“被误计为到达”的假通过；`"abc"` 覆盖“解析失败导致连接损坏”。两类失败机制不同，缺一不可。
- **等待用有界 timeout**：`barrier("barrier_user_key", 2, timedelta(milliseconds=100))` 预期超时并抛 `DistStoreError`，用 `assertRaisesRegex` 检查错误类别与消息。测试不依赖 `sleep`，也不启动额外进程；虽然依赖时钟，但操作是本地内存 store，风险可控。
- **单进程即可测的系统不变量**：`TCPStoreTest` 只用一个 store（`TCPStoreTest` 自身 `hw_classification = HardwareClassification.GENERIC`，`test/distributed/test_store.py:402-403`），不需要 2 rank 进程组；较小的时间预算让它适合 CI。

修复在 `torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp:774-775`：新增独立的 `barrierCounts_` map；`:1820-1837` 的 `barrier()` 用 `std::string("\0barrier\0", 9) + key` 作为私有 wait key，并把计数写入 `barrierCounts_`，不再触碰用户 `tcpStore_` 的 key。PR 描述也记录了一个已知限制：用户如果故意使用以 `"\0barrier\0"` 开头的 key，仍可能与私有命名空间冲突；这种边界应在 issue/文档中说明，而不是宣称绝对隔离。

**红绿证据**：PR 描述的表格写得很直接：

| 代码状态 | 测试结果 |
|---|---|
| main（revert C++ fix 后重新构建，保留测试） | `AssertionError: DistStoreError not raised`，1 failed |
| 本 PR（提交 `448c597f376`） | 1 passed |

PR 还报告同一文件中所有 TCPStore 类总计 `201 passed`，另有 3 个失败来自本地 CPU 构建 `USE_GLOO=0` 的 `Distributed package doesn't have Gloo built in`，与本次改动无关。这些数字是 PR 作者在其构建环境里的报告；本机 2.16 wheel 上能复现旧实现的“barrier 不超时、用户值被改写、文本值导致连接错误”，见 20.5，但不能把 wheel 的警告堆栈当成源码构建测试日志。

### 20.3.4 最小化与设备泛化：分类不是装饰

两个案例的测试都很小，但不是“随手写的短测试”：

- **最小化**：#210436 去掉模型、训练循环和分布式初始化，只保留三个类与三种序列重复语法；#209426 去掉多 rank 进程，只保留一个 `TCPStore` 与两个用户 key 场景。最小化不是目标本身，而是让失败原因不可被其他层掩盖。
- **按责任分类**：`TestNbMultiply` 声明 `hw_classification = HardwareClassification.GENERIC`（`test/dynamo/test_nb_multiply.py:120`），因为 Dynamo 的 Python 协议对齐与设备无关；它使用 `instantiate_parametrized_tests(TestNbMultiply)`（`test/dynamo/test_nb_multiply.py:662`），而不是 `instantiate_device_type_tests`。`TCPStoreTest` 同样是 `GENERIC`（`test/distributed/test_store.py:403`），因为 store key 逻辑不依赖加速器。
- **不要把 `GENERIC` 硬改成设备类**：如果为了“覆盖 CUDA”把协议测试塞进 `ACCELERATOR`，它在 GPU CI 上会重复运行，还可能失败在无关的设备初始化。只有算子/设备语义才进入 `ACCELERATOR`；测试必须真正使用 `device` 参数，不能只是签名里写着 `device`（`test/REVIEW.md:125-171`）。
- **算子问题优先用 OpInfo**：如果 bug 是某个 aten 算子的 dtype/out/错误输入语义，优先补 `OpInfo` 字段（`torch/testing/_internal/opinfo/core.py:659` 的 `sample_inputs_func`/`error_inputs_func`/`dtypes`），让 `test/test_ops.py` 的 generated tests 自动覆盖设备与 dtype 矩阵。`test_errors` 通过 `op.error_inputs(device)` 与 `assertRaisesRegex` 验证负例（`test/test_ops.py:789-798`）；`TestCommon` 是 `ACCELERATOR` 类（`test/test_ops.py:211-213`），底部由 `instantiate_device_type_tests` 展开（`test/test_ops.py:3344`）。

### 20.3.5 负例、边界与确定性

“只测 happy path”是回归测试最常见的缺陷。两个 PR 的测试都刻意覆盖了负例：

- **溢出/越界**：`IndexOverflow` 的 `__index__` 返回 `sys.maxsize + 1`，测试要求 `OverflowError`，并验证消息中的操作数类型是 `'IndexOverflow'`；同时覆盖 `*` 与 `*=`。
- **类型错误**：`IndexReturnsStr` 让 `__index__` 返回字符串，测试要求 `TypeError`，且明确不允许 `InternalTorchDynamoError` 包装；这是负例中的“错误类型必须精确”。
- **错误用户值**：`"100"` 触发“不能被当作 arrival 计数”的边界；`"abc"` 触发“非数值不能让连接崩溃”的边界。测试既检查异常，也检查用户值仍可读。
- **超时与清理**：`barrier` 用 `timedelta(milliseconds=100)` 让失败快速暴露；测试使用 `_create_store()` 提供的 store，不需要手工管理端口/进程组。若测试需要多进程，应在 `finally` 中 `destroy_process_group()`，并给 `init_process_group` 有限 timeout。
- **确定性**：随机输入应显式 `torch.manual_seed`；涉及并发的测试应避免依赖实际时间或调度顺序，使用有界 timeout 与重复次数；不要用 `sleep` 作为同步原语。安全类或 OpInfo 测试还要检查 `has_nondeterministic_output`（`torch/testing/_internal/opinfo/core.py:960-962`）等元数据，避免对不确定输出做逐位比较。

### 20.3.6 OpInfo：什么时候该用 generated tests

两种 PR 的测试都是定向协议/系统测试，不应硬塞进 `OpInfo`；但如果你的修复面向 aten 算子，维护者会期待你走 generated tests：

- 在对应 `OpInfo` 增加/修正 `sample_inputs_func` 或 `error_inputs_func`（`torch/testing/_internal/opinfo/core.py:717-724`），让 `test_ops.py` 的数值、错误、out、autograd 测试一起覆盖；
- 用 `dtypes` / `dtypesIf`（`torch/testing/_internal/opinfo/core.py:746-753`）表达设备支持差异，而不是在测试里写一堆 `if device == "cuda"`；
- 用 `OpDTypes.supported`/`unsupported` 选择正向或负向 dtype 矩阵（`torch/testing/_internal/common_device_type.py:1529-1538`）；
- 若 bug 只影响某台设备，使用 `DecorateInfo`/`skip`/`xfail` 精确限定，不要降低全矩阵覆盖（`test/REVIEW.md:178-182`）。

判断标准是：**修复是否会改变某个算子在所有设备/dtype 上的公共语义？** 是，优先 OpInfo；否，才写针对协议/后端的定向测试，并在 PR 中解释为什么没有进入 OpInfo。

## 20.4 源码落点速查

| 证据/对象 | 源码锚点 | 用途 |
|---|---|---|
| 序列重复协议测试 | `test/dynamo/test_nb_multiply.py:211`、`:222`、`:234` | 溢出类型名、非整数返回、int 子类跳过 `__index__` |
| 测试辅助类 | `test/dynamo/test_nb_multiply.py:17`、`:22`、`:27` | 三个最小输入类型，避免模型/设备噪声 |
| Dynamo 协议修复 | `torch/_dynamo/variables/object_protocol.py:1814`、`:1836` | `pysequence_repeat`/`pysequence_inplace_repeat` 改用 `pynumber_as_ssize_t` |
| Dynamo 槽位文档 | `torch/_dynamo/variables/base.py:3343` | 说明 `sq_repeat_impl` 的 count 已由 `pynumber_as_ssize_t` 产生 |
| TCPStore barrier 测试 | `test/distributed/test_store.py:679` | 数值/非数值用户 key 不被 barrier 污染 |
| TCPStore 分类 | `test/distributed/test_store.py:403` | `GENERIC`；单进程即可测 store 不变量 |
| barrier 实现 | `torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp:774`、`:1820` | `barrierCounts_` 与私有 `\0barrier\0` wait key |
| `OpInfo` | `torch/testing/_internal/opinfo/core.py:659`、`:718`、`:724`、`:748` | 元数据驱动 sample/error/dtype 测试 |
| generated error tests | `test/test_ops.py:789-798` | `test_errors` 用 `error_inputs` 与 `assertRaisesRegex` |
| `hw_classification` 规则 | `test/REVIEW.md:85-100`、`:125-171` | 分类正确、ACCELERATOR 必须使用 device 参数 |
| 覆盖与 allowlist | `test/REVIEW.md:178-182`、`:184-191` | 不得无说明降低覆盖；allowlist 机制 |
| 测试分片 | `test/run_test.py:1958`、`:1966`、`.ci/pytorch/test.sh:553` | 回归测试如何进入 CI 分片与并行执行 |

## 20.5 可跑实验：本机可见的行为证据

### 20.5.1 #210436 旧 wheel 的协议表现（本机实测）

在 `.scratch/pytorch-env` 中运行下面脚本（只依赖 torch，不依赖 `expecttest`）：

```python
import sys, torch

class IntWithIndex(int):
    def __index__(self):
        return 100

class IndexOverflow:
    def __index__(self):
        return sys.maxsize + 1

class IndexReturnsStr:
    def __index__(self):
        return "x"

print("eager:", ([1, 2] * IntWithIndex(2), IntWithIndex(2) * (1,)))
print("compile output:", torch.compile(lambda: ([1, 2] * IntWithIndex(2), IntWithIndex(2) * (1,)), backend="eager")())
try:
    torch.compile(lambda: [1] * IndexOverflow(), backend="eager")()
except Exception as e:
    print("overflow", type(e).__name__, e)
try:
    torch.compile(lambda: [1] * IndexReturnsStr(), backend="eager")()
except Exception as e:
    print("nonint", type(e).__name__, e)
try:
    [1] * IndexReturnsStr()
except Exception as e:
    print("eager exception:", type(e).__name__, e)
```

本机输出（节选关键行）：

```text
eager: ([1, 2, 1, 2], (1, 1))
compile output: ([1, 2, 1, 2], (1, 1))
overflow OverflowError cannot fit 'IndexOverflow' into an index-sized integer
nonint InternalTorchDynamoError TypeError: '<' not supported between instances of 'str' and 'int'
eager exception: TypeError __index__ returned non-int (type str)
```

解读时要克制：该 wheel 上 `IntWithIndex` 与 `OverflowError` 已经符合目标；非整数在编译路径仍是 `InternalTorchDynamoError`，与 `test_sequence_repeat_index_returns_non_int` 期望的 `TypeError` 不一致。PR 报告说的“3 个测试在旧代码上失败”来自修复前的源码构建；本机只复现了其中一部分行为面，不能据此编造完整的 3/3 失败日志。

### 20.5.2 #209426 旧 wheel 的 barrier 污染（本机实测）

```python
import datetime as dt, torch.distributed as dist

store = dist.TCPStore("127.0.0.1", 0, 1, True)
store.set("barrier_user_key", "100")
try:
    store.barrier("barrier_user_key", 2, dt.timedelta(milliseconds=100))
    print("barrier returned without timeout")
except Exception as e:
    print("barrier exception:", type(e).__name__, e)
print("value after barrier:", store.get("barrier_user_key"))
store.set("barrier_text_key", "abc")
try:
    store.barrier("barrier_text_key", 1)
    print("text barrier success")
except Exception as e:
    print("text barrier exception:", type(e).__name__, e)
try:
    print("get after text barrier:", store.get("barrier_text_key"))
except Exception as e:
    print("get after text barrier exception:", type(e).__name__, e)
```

关键输出（省略底层 C++ warning stack）：

```text
barrier returned without timeout
value after barrier: b'101'
text barrier exception: DistNetworkError Failed to recv, got 0 bytes. Connection was likely closed. Did the remote server shutdown or crash?
get after text barrier exception: DistNetworkError Failed to recv, got 0 bytes. Connection was likely closed. Did the remote server shutdown or crash?
```

这段输出恰好对应 PR 描述的三类缺陷：数值用户值被当成 arrival，值从 `b'100'` 变成 `b'101'`；非数值用户值导致连接被关闭。它证明旧 wheel 的问题面存在，但源码树 HEAD 的 `barrierCounts_` 与私有 wait key 已按 PR 修复；两者不是同一快照。

### 20.5.3 在构建好的源码树上跑测试（`guided`）

本机 venv 缺 `expecttest`，且没有构建 `/data/pytorch` 的测试产物；以下命令只作为 `guided` 维护流程，不在本机声称通过：

```bash
# guided：构建好的源码树上运行 Dynamo 回归集
python -m pytest -n 16 test/dynamo/test_nb_multiply.py test/dynamo/test_list.py test/dynamo/test_bytearray.py

# guided：运行 TCPStore 定向测试
python -m pytest test/distributed/test_store.py -k barrier_does_not_use_user_keys

# guided：检查提交是否已进入当前 HEAD 的祖先链
git -C /data/pytorch merge-base --is-ancestor f6136bb8c59 HEAD && echo "210436 landed"
git -C /data/pytorch merge-base --is-ancestor 3e1482c104d HEAD && echo "209426 landed"
```

PR 的 `mergedAt` 元数据在 ghstack 流程里可能为空、state 仍是 `CLOSED`；判断是否落地，应同时看 commit message/patch 与祖先链关系，而不是只看一个 GitHub 字段。本机对两个提交的 `git merge-base --is-ancestor` 均返回 0。

## 20.6 Review / 贡献视角

维护者 review 回归测试时，会按下面的顺序追问：

1. **没有补丁时失败在哪里？** 你能贴出父提交/revert 构建上的失败类型与消息吗？如果只有“在旧代码上也通过”，请说明它测的是新增行为还是漏写了回归断言。
2. **测试是否最小且只测一个不变量？** 是否混入了不相关初始化、训练、文件系统状态或超大矩阵？失败后能否在 30 秒内定位到目标断言？
3. **分类与设备泛化是否正确？** `GENERIC` 是否误用了设备 API？`ACCELERATOR` 是否真的使用 `device` 参数并经 `instantiate_device_type_tests` 展开？`OpInfo` 元数据是否会被所有相关生成测试消费？
4. **负例是否精确？** 是否检查异常类型与关键消息，而不是 `assertRaises(Exception)`？是否覆盖操作数顺序、`*`/`*=`、数值/非数值等边界？
5. **确定性是否足够？** 随机种子、timeout、临时目录、进程组/store 清理、并发顺序是否可控？CI 分片和并行 runner 下是否可能因资源竞争变成 flaky？
6. **是否降低覆盖或扩大 skip？** 对照 `test/REVIEW.md` Rule 6：任何覆盖减少必须在 PR 描述解释；`expectedFailure` 是否带对应 issue/修复计划？
7. **证据来源是否清楚？** 本机输出、源码构建报告与历史 PR 数字要分开写；不要把自己的 wheel 输出写成“在 main 上复现”，也不要把 PR 历史通过数写成本机结果。

## 20.7 踩雷集锦

- **误区：测试在旧代码上也会失败，所以是回归测试。** 正确认识：必须失败在目标断言/异常上；如果失败在导入、fixture 或无关路径，它不能证明修复。PR #210436 的三个测试分别对应三个精确异常/值断言。
- **误区：测试越短越简单越好。** 正确认识：短只是结果；最小化要求移除无关变量，同时保留触发不变量所需的正例与负例。删掉 `values *= ...` 会漏掉原地槽位，删掉 `IntWithIndex` 会漏掉过度修复。
- **误区：为了让测试跑遍 GPU，把协议测试标成 `ACCELERATOR`。** 正确认识：`GENERIC` 测试在 CPU-only CI 就能保证质量；盲目标 `ACCELERATOR` 会重复执行、增加硬件成本，还可能因未使用 `device` 参数违反 `test/REVIEW.md`。
- **误区：对负数/错误输入用一个宽泛 `except Exception`。** 正确认识：应检查 `OverflowError`/`TypeError`/`DistStoreError` 与关键消息（如 `cannot fit 'IndexOverflow'`、`barrier timeout`），否则回归可能变成另一种异常却仍然“通过”。
- **误区：CUDA/NCCL 没有本机结果也能写成已验证。** 正确认识：本机 `torch 2.16.0+cpu`、无 GPU；CPU/Gloo 实测与 NCCL 多卡结论分开写，缺的测试标 `guided`。
- **误区：所有测试都应该塞进 `OpInfo`。** 正确认识：OpInfo 面向算子语义生成矩阵；Dynamo 协议与 store key 管理属于框架/系统层，用定向测试更合适。反过来，算子 dtype/out/错误输入问题若不补 OpInfo，会漏掉设备组合。
- **误区：依赖 `sleep` 或很长的 timeout 制造稳定性。** 正确认识：用有界 timeout、固定输入、临时目录和显式清理；PR #209426 用 100ms 超时测试本地 store 的快速失败，没有用 sleep 等调度。
- **误区：看到 `mergedAt: null` 就认为 PR 没合。** 正确认识：PyTorch 的 ghstack PR 元数据常表现为 `CLOSED`/`mergedAt=null`；应核对 commit message、patch 与 `git merge-base --is-ancestor`。

## 20.8 进阶层：从一次测试到可维护的回归资产

把回归测试做成长期资产，可以继续考虑：

- **复现脚本与测试分离**：issue 里的最小复现用于沟通，合入的测试用于长期锁定契约。前者可以依赖临时注解/打印，后者应遵循 `TestCase`、分类、超时与清理规范。
- **红绿证据模板**：在 PR 描述里写“旧构建命令/失败输出/新构建命令/通过输出”，并附上相关测试集合统计；如果测试依赖真实硬件或编译，写清楚 `guided` 条件与 CI 覆盖，而不是留空。
- **回归资产的所有权**：每次修复后问“这个测试未来会不会因为合理重构而过时？”如果会，用行为断言而不是内部对象 id；如果测试依赖实现细节（如私有属性名），考虑它是否应该放在白盒测试集合里并说明。
- **与 CI 分片协作**：`test/run_test.py:1958` 的 shard 与 `:1966` 的 xdist 并行会让慢测试/flaky 测试更显眼；把测试保持短小、无共享端口、无固定路径，能让它在分片和并行运行下稳定。

- **把“失败证据”变成可审计记录**：在本地保留命令、退出码、关键断言输出与构建版本（commit、wheel git_version、后端可用性）；PR 里避免只写“已测试”。如果测试依赖外部硬件或长构建，写明光哪一项由 CI 覆盖、哪一项是人工验证、哪一项仍未验证。
- **把回归测试放在正确文件**：Dynamo 协议测试放 `test/dynamo/`，store/进程组测试放 `test/distributed/`，算子语义放 `test/test_ops.py`/OpInfo 或对应的算子测试文件。跨子系统的复现可以引用多个文件，但回归测试应落在能长期运行的最窄 owner 路径。

## 动手练习

1. **给 #210436 补一条更小的对照用例**：在 `test_nb_multiply.py` 的 `TestNbMultiply` 中添加一个 `int` 子类的正例，验证 `__index__` 未被调用且结果长度正确；说明它应放在 `GENERIC` 类而不是设备类。
2. **给 #209426 拆/并测试做一次 review**：`test_barrier_does_not_use_user_keys` 把数值与文本两个场景放在一个方法里。你会拆成两个测试还是保持现状？从失败定位、fixture 复用、CI 时间三个角度写出理由。
3. **写一个 OpInfo 回归方案**：假设一个 aten 算子的 `float16` 在 CUDA 上错误地给出 `out=` 结果，其他 dtype 正常。列出你要改的 `OpInfo` 字段、需要的 `DecorateInfo`/skip 范围和应运行的 `test_ops.py` 命令（命令标 `guided`）。
4. **做一次红绿证据审计**：选本章任一 PR，写出“旧代码失败”的证据来源、你实际运行过的命令、未运行的部分和为什么；把“PR 报告”与“本机实测”分别列出来。

## 本章重点整理

- 回归测试首先要证明“旧代码失败、新代码通过”，而且失败点必须对应目标不变量；历史 PR 报告与本机 wheel 实测必须分开标注。
- 最小化是移除无关的模型/训练/网络噪声，同时保留正例、负例与操作数顺序/原地形式；#210436 的三个测试与 #209426 的数值/非数值场景是范例。
- 设备泛化靠分类与实例化机制：协议/store 逻辑用 `GENERIC` + `instantiate_parametrized_tests`；算子/设备语义用 `ACCELERATOR` + `instantiate_device_type_tests` + `OpInfo`；硬件专属行为才用 CPU/CUDA/MPS/XPU 类。
- 负例要检查精确异常类型与关键消息；确定性依赖固定种子、有界 timeout、临时目录、进程组/store 清理与避免顺序依赖。
- OpInfo 是一份元数据驱动多类生成测试；不是所有 bug 都适合 OpInfo，算子语义优先，框架/系统协议用定向测试并解释原因。
- Review 时看证据链：旧/新结果、测试最小性、分类正确性、覆盖变化、确定性、CI 影响与来源诚实性。

## 自我检核

- [ ] 我能为一个测试写出“旧代码失败、新代码通过”的证据表，并明确失败异常/断言位置。
- [ ] 我能解释 #210436 三个测试各自防止的错误，以及为什么它们属于 `GENERIC`。
- [ ] 我能解释 #209426 为什么用单进程 store 和有界 timeout 就能锁定用户 key 隔离不变量。
- [ ] 我能为一个算子 bug 设计 OpInfo 改动，并说出会生成的设备/dtype/错误测试矩阵。
- [ ] 我能识别测试中的反模式：`assertRaises(Exception)`、硬编码设备、用 sleep 同步、只测 happy path。
- [ ] 我能把本机输出、源码依据与 PR 历史报告分开写，并对未实测部分标 `guided`。

## 延伸阅读

- **PyTorch CONTRIBUTING.md 的 Testing 与 PR 章节**：`/data/pytorch/CONTRIBUTING.md`，重点读测试运行、PR 描述与 review expectations；对照本章的“红绿证据”和“最小测试”要求。
- **`test/REVIEW.md`**：`/data/pytorch/test/REVIEW.md`，读 Rule 1–7 与 `Before approving` 四问；这是提交测试重构/新增测试前最直接的维护者规则。
- **PR #210436**：https://github.com/pytorch/pytorch/pull/210436 ，读 PR 描述中的三个协议偏差、测试差异与 `346 passed` 报告；对照 `test/dynamo/test_nb_multiply.py` 的三个测试。
- **PR #209426**：https://github.com/pytorch/pytorch/pull/209426 ，读 barrier 旧实现的三个后果、main/PR 对比表与 `barrierCounts_` 修复；对照 `test/distributed/test_store.py` 的回归测试。
- **`test/test_ops.py` 与 `torch/testing/_internal/opinfo/core.py`**：读 `TestCommon`、`test_errors`、`OpDTypes` 与 `OpInfo` 字段；理解算子语义为什么应该优先扩展 OpInfo，而不是堆叠零散测试。

→ [Ch 21 CI、lint 与构建失败诊断](./21-ci-lint-build-failure-triage.md)
