# Ch 19 — 测试基础设施与 OpInfo

> **目标**：读懂 PyTorch 测试从“一个测试类”膨胀成“设备 × dtype × 算子 × 参数”矩阵的过程：`TestCase` 与 `run_tests`、`@parametrize`、`instantiate_device_type_tests`、`OpInfo`、generated tests、`hw_classification` 与 `test/REVIEW.md`。读完后，你能判断一条测试应该用哪套展开机制、为什么会被 skip 或漏跑、以及新增 OpInfo 或测试类会触发多少生成项。
> **环境/基线**：源码树 `/data/pytorch`，`2.17.0a0`，HEAD `fd9446a5b80c`（2026-12-22）；运行环境 `.scratch/pytorch-env`，Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version = 3136e671b665`，无 GPU。**本机 venv 没有 `expecttest`**，导入 `torch.testing._internal.common_utils` 会真实失败；本章的框架输出由源码 AST 探测脚本给出，测试执行相关命令需要完整测试依赖或构建树，统一标 `guided`。
> **前置**：[Ch 18 分布式源码](./18-distributed-c10d-ddp-fsdp-dtensor.md) 与 [Practice D](./practice-d-cross-subsystem-trace.md)。Part 4 开始从“读源码”转向“维护测试契约”，下一章会把这里的机制变成可 review 的回归测试。

## 19.1 为什么维护者关心

PyTorch 的 CI 不是“跑几个单测”这么简单。一个普通算子可能同时有 CPU/CUDA/XPU/MPS 等设备、几十种 dtype、正例/负例/out/autograd/非连续输入等测试；一个 `@ops(op_db)` 方法会被展开成成百上千个测试名。维护者如果不懂生成规则，会在这里反复犯错：

- 新增一个测试方法，发现只在一个设备上跑了，其他设备静默漏掉；
- 为了修一个 CPU 特有问题，给测试类硬编码 `"cuda"`，结果在 CPU-only CI 上 skip，或把 `ACCELERATOR` 类写成不可泛化；
- 把一个 `OpInfo` 的 `dtypes` 写错，导致 `test_ops.py` 的 generated tests 在某个后端全部失败；
- 给 `GENERIC` 类套上 `instantiate_device_type_tests`，测试被重复展开或根本不被 CI 选中；
- 用 `skip` 掩盖已知 bug，而不是写 `expectedFailure`/OpInfo `error_inputs`，让“本应失败”的契约逐渐消失。

因此，维护者看测试改动，第一眼不是“断言写得漂不漂亮”，而是：**这个测试属于哪类责任？应该由哪套机制生成？它会在哪些设备和 dtype 上运行？新增/修改是否改变了覆盖矩阵？** 这些问题都能从 `common_utils.py`、`common_device_type.py`、`opinfo/core.py` 与 `test/REVIEW.md` 找到答案。

举一个真实的结构例子：`test/test_ops.py` 的 `TestCommon` 声明 `hw_classification = HardwareClassification.ACCELERATOR`（`test/test_ops.py:213`），其中的 `@ops(op_db, ...)` 方法（如 `test_multiple_devices`，`test/test_ops.py:237`）会被 `instantiate_device_type_tests(TestCommon, ...)`（`test/test_ops.py:3344`）展开到设备类型上。你看到的“一个测试”，在 unittest 收集时已经是很多个函数。理解这一点，才能解释“为什么我只改了一行测试，CI 却多跑了 400 个 case”。

## 19.2 先建立直觉：两条轴与三个责任等级

PyTorch 测试框架可以看成两条展开轴：

```text
轴 1：参数轴（与设备无关）
  TestCase 方法
     |  @parametrize("x,y", [(1,2), (3,4)])
     |  @instantiate_parametrized_tests
     v
  test_foo_x1_y2, test_foo_x3_y4      <- 同一个类里的多个方法

轴 2：设备/dtype/op 轴（面向硬件或算子）
  generic TestCase (没有 device 参数)
     |  instantiate_device_type_tests(...) devicetype
     v
  TestFooCPU, TestFooCUDA, TestFooMPS ...   <- 多个动态类
     |  @ops(op_db, dtypes=OpDTypes.supported)
     v
  test_op_cpu_float32, test_op_cuda_float16  <- 按 OpInfo 展开

共同底座：
  TestCase (torch/testing/_internal/common_utils.py:4216)
    -> unittest / pytest 发现
    -> HardwareClassificationTestLoader 过滤
    -> run_tests / run_test.py 执行与分片
```

为什么有两条轴？因为两类测试的责任不同：

- **设备无关的逻辑**（Dynamo 的字节码转换、FX pass、序列化格式、c10d 的 store key 逻辑）不应该反复在每个加速器上跑。它们属于 `GENERIC`，通常用普通 `TestCase` 或 `instantiate_parametrized_tests`。
- **设备/算子语义**（算子数值、dtype 支持、autograd、内存行为）必须在每个支持的设备上跑。它们属于 `ACCELERATOR`，用 `instantiate_device_type_tests` 与 `@ops` 展开。
- **特定硬件的功能**（只有 CUDA 才有的 API、CPU 专属实现）属于 `CPU`/`CUDA`/`MPS`/`XPU`，应尽量避免扩大硬件矩阵。

`test/REVIEW.md` 把这三类写成 Rule 1–7（`test/REVIEW.md:60-191`），并把“单一职责”“`hw_classification` 必须正确”“不得无说明降低覆盖”变成可执行的 review 规则。下面我们会把这些规则与具体实现一一对上。

### 19.2.1 三套展开机制对照

| 场景 | 实例化/装饰器 | 生成结果 | 典型文件 |
|---|---|---|---|
| 纯逻辑、无参数矩阵 | 普通 `TestCase` 子类 | 一个方法 | 许多小型工具测试 |
| 设备无关的参数组合 | `@parametrize` + `instantiate_parametrized_tests` | 同一类中的多个 `test_*_<param>` 方法 | `test/dynamo/test_nb_multiply.py` |
| 设备 + dtype + 算子 | `instantiate_device_type_tests` + `@ops` | `TestFooCPU`/`TestFooCUDA` 等类 × op × dtype | `test/test_ops.py` |
| 单个设备专属行为 | 带 `hw_classification` 的设备类或 `@only*`（尽量少用） | 只在一个设备矩阵中运行 | 硬件特性测试 |
| 需要双跑 eager/compile | `@make_dynamo_test` | 先 eager，再编译执行 | Dynamo 测试 |

判断时先问“测试的失败是否能脱离设备解释？”如果答案是可以，优先 `GENERIC`；如果失败与某个设备或 dtype 有关，才把它放进 `ACCELERATOR` 或设备专属类。这个判断比事后给测试加一串 skip 更可靠。

## 19.3 主线：从一个 `TestCase` 到成百上千个 generated tests

### 19.3.1 `TestCase` 与 `run_tests`：共同底座

`torch/testing/_internal/common_utils.py:4216` 定义了 PyTorch 测试的 `TestCase`：

```python
class TestCase(expecttest.TestCase):
    ...
```

它继承 `expecttest.TestCase` 而不是直接继承 `unittest.TestCase`，因为 PyTorch 大量使用 `assertExpectedInline` 之类的内联期望输出断言（例如把生成代码与期望文本直接比对）。这也解释了为什么本地 venv 缺 `expecttest` 时，`common_utils.py` 在导入阶段就失败：文件开头 `import expecttest`（`torch/testing/_internal/common_utils.py:60`）没有可选降级。

`run_tests` 在 `torch/testing/_internal/common_utils.py:1767`：

```python
def run_tests(argv=None):
    with torch._dynamo.config.patch(nested_graph_breaks=True):
        return _run_tests(argv)
```

它不只是调用 unittest runner，还在测试进程生命周期里打开 `nested_graph_breaks`，让 Dynamo 测试能观察嵌套的 graph break 行为。很多测试文件末尾的 `if __name__ == "__main__": run_tests()` 最终都走这里；底层的 unittest runner 与 pytest 收集逻辑在 `torch/testing/_internal/common_utils.py:1485-1535` 附近（例如 `HardwareClassificationTestLoader`）。

### 19.3.2 `@parametrize` 与 `instantiate_parametrized_tests`

`@parametrize` 定义在 `torch/testing/_internal/common_utils.py:875`。它的接口模拟 `pytest.mark.parametrize`，但多了一层“在 unittest 测试类上生成方法名”的职责：参数化后的函数名由基础测试名、参数名和值组成（`torch/testing/_internal/common_utils.py:888-891`），方便 unittest 发现与单测定位。

参数化本身只记录 `parametrize_fn`；真正把它变成方法的是 `instantiate_parametrized_tests`（`torch/testing/_internal/common_utils.py:797`）：

- 遍历类属性，找到带 `parametrize_fn` 的测试（`torch/testing/_internal/common_utils.py:815-818`）；
- 删除原始通用方法，避免它被重复发现（`torch/testing/_internal/common_utils.py:820-821`）；
- 对每个参数组合生成新方法并设置到类上（`torch/testing/_internal/common_utils.py:824-842`）；
- 类装饰器与函数装饰器两种用法都支持（`torch/testing/_internal/common_utils.py:804-810`）。

它适用于**设备无关**的测试类，例如 `test/dynamo/test_nb_multiply.py` 的 `TestNbMultiply` 在文件末尾调用 `instantiate_parametrized_tests(TestNbMultiply)`（`test/dynamo/test_nb_multiply.py:662`）。不要把 `@ops`（要求设备上下文）放进仅用 `instantiate_parametrized_tests` 的类；`@ops` 的 `_parametrize_test` 在 `device_cls is None` 时会直接抛错（`torch/testing/_internal/common_device_type.py:1690-1695`）。

此外，Dynamo 测试常用 `@make_dynamo_test`（`torch/testing/_internal/common_utils.py:2524`）。它先用 eager 执行一次 `dummy()`，再重置并用 `optimize_assert(CompileCounter())` 编译执行一次（`torch/testing/_internal/common_utils.py:2540-2549`）。这等于把“eager 语义”和“编译后语义”放在同一个测试体里对比，避免只测了编译路径却忘了基线。

### 19.3.3 `instantiate_device_type_tests`：动态生成设备测试类

`instantiate_device_type_tests` 定义在 `torch/testing/_internal/common_device_type.py:1385`。它的控制流可以概括成：

1. 从调用者 `scope` 删除通用测试类，避免原始类被重复发现（`torch/testing/_internal/common_device_type.py:1394-1396`）。
2. 找到类中所有 `test*` 方法（`torch/testing/_internal/common_device_type.py:1398-1399`）。
3. 遍历 `get_desired_device_type_test_bases(...)` 得到的设备基类（`torch/testing/_internal/common_device_type.py:1420-1422`）。
4. 对每个设备基类动态构造 `class_name = generic_test_class.__name__ + base.device_type.upper()`（`torch/testing/_internal/common_device_type.py:1427`），用 `type(class_name, (base, generic_test_class), {})` 创建新类（`torch/testing/_internal/common_device_type.py:1431`）。
5. 复制测试方法时调用 `device_type_test_class.instantiate_test`（`torch/testing/_internal/common_device_type.py:1461-1475`），把 `device`/`devices` 参数注入测试。
6. 把动态类放回调用者模块的 `scope`，交给 unittest 发现（`torch/testing/_internal/common_device_type.py:1489-1490`）。

所以写测试时看到的是一个 `TestFoo` 类，跑起来可能是 `TestFooCPU`、`TestFooCUDA` 等；每个类里的 `@ops` 或 `@dtypes` 再继续展开。`@ops` 本身是 `_TestParametrizer`（`torch/testing/_internal/common_device_type.py:1672`），`OpDTypes` 控制 dtype 选择策略（`torch/testing/_internal/common_device_type.py:1529-1538`）：`supported`、`unsupported`、`supported_backward`、`unsupported_backward`、`any_one`、`none`、`any_common_cpu_cuda_one`。

`test/test_ops.py` 是这条机制的最大使用者：`TestCommon` 类在 `test/test_ops.py:211`，`hw_classification` 在 `:213`，多个 `@ops(op_db, ...)` 方法在 `:237` 起，文件底部连续调用 `instantiate_device_type_tests`（`test/test_ops.py:3344-3350`）。你运行一个 `test_ops.py` 测试名时，实际命中的是 `TestCommonCPU` 等动态类中的某个展开项。

### 19.3.4 `OpInfo`：把算子语义变成测试数据

`OpInfo` 定义在 `torch/testing/_internal/opinfo/core.py:659`，是一个 `@dataclass`。它把“一个算子的测试契约”集中成结构化数据，而不是散落在几十个测试里。关键字段包括：

- `name`、`ref`（参考实现，通常接受 NumPy 数组，`torch/testing/_internal/opinfo/core.py:665-667`）；
- `variant_test_name`、`op`/`method_variant`/`inplace_variant` 等变体信息（`torch/testing/_internal/opinfo/core.py:674-705`）；
- `sample_inputs_func`、`reference_inputs_func`、`error_inputs_func`（`torch/testing/_internal/opinfo/core.py:717-724`）；
- `dtypes` 与按设备覆盖的 `dtypesIf`（`torch/testing/_internal/opinfo/core.py:746-753`）；
- `skips`、`decorators`、`supports_out`、`supports_autograd`（`torch/testing/_internal/opinfo/core.py:709-713`、`:811-817`）；
- `has_nondeterministic_output`（`torch/testing/_internal/opinfo/core.py:960-962`）与 `__post_init__`（`torch/testing/_internal/opinfo/core.py:964`）的元数据校验；
- `get_decorators`（`torch/testing/_internal/opinfo/core.py:1599`）与 `formatted_name`（`torch/testing/_internal/opinfo/core.py:1660`）等测试生成辅助方法。

`OpInfo` 的价值在于“一份元数据，多种测试复用”。`op_db` 汇总所有算子条目，`test/test_ops.py` 中的通用测试用 `@ops` 遍历它们：

- `test_errors` 只选有 `error_inputs_func` 的 OpInfo，遍历 `op.error_inputs(device)` 并用 `assertRaisesRegex` 验证错误类型与消息（`test/test_ops.py:789-798`）。
- `test_out` 用 `ops_and_refs` 与 `OpDTypes.any_one` 检查 `out=` 语义，同时根据 `op.supports_out` 调整测试（`test/test_ops.py:1101-1110`）。
- `test_numpy_ref` 用 `_ref_test_ops` 与参考实现对比（`test/test_ops.py:459-474`）。

因此，给算子补回归测试时，维护者会先问：“这个 bug 是通用算子语义，还是只在某个特定调用/设备上发生？”如果是通用语义，优先补 `OpInfo` 的 `sample_inputs_func`/`error_inputs_func`/`dtypes` 或 `DecorateInfo`，让所有生成的测试自然覆盖；如果是局部边界，再写最小定向测试，并说明为什么不能放进 OpInfo。

### 19.3.5 `hw_classification` 与 `test/REVIEW.md`：让 CI 只跑该跑的

`HardwareClassification` 定义在 `torch/testing/_internal/common_utils.py:129`，取值在 `:173-178`：

- `GENERIC`：共享的、设备无关逻辑（Dynamo dispatcher、FX pass、store key 语义等）；不能使用设备参数、设备 API 或 `instantiate_device_type_tests`。
- `ACCELERATOR`：所有加速器都应验证的行为（算子语义、内存分析等）；必须经由 `instantiate_device_type_tests` 展开，测试方法必须真正使用 `device`/`devices` 参数。
- `CPU`/`CUDA`/`MPS`/`XPU`：绑定特定设备的功能，使用应谨慎。

`torch/testing/_internal/common_utils.py:130-171` 的类 docstring 解释了 `--hw-classification` 的筛选语义；`HardwareClassificationTestLoader`（`torch/testing/_internal/common_utils.py:1503`）会按类过滤测试，并在模块级加载时统计被丢弃的项，避免“全被过滤却看起来像没跑”。环境变量 `PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION` 也可以在 CI 侧排除某些分类（docstring `:135-139`）。

`test/REVIEW.md` 把这套规则写成 7 条：

| 规则 | 位置 | 核心要求 |
|---|---|---|
| Rule 1 单一职责 | `test/REVIEW.md:60-83` | 每个测试类只负责 Generic、Accelerator-agnostic、Accelerator-specific 之一 |
| Rule 2 分类正确 | `test/REVIEW.md:85-100` | 每个含 `test*` 的类必须声明 `hw_classification`，并与职责匹配 |
| Rule 3 `GENERIC` | `test/REVIEW.md:102-123` | 测试不接受 `device`/`devices`；不用设备装饰器/API；不得用 `instantiate_device_type_tests` |
| Rule 4 `ACCELERATOR` | `test/REVIEW.md:125-171` | 测试必须使用设备参数；不硬编码设备；必须用 `instantiate_device_type_tests` 展开 |
| Rule 5 设备专属 | `test/REVIEW.md:173-176` | CPU/CUDA/MPS/XPU 类不强制额外形式，但只用于特定设备行为 |
| Rule 6 覆盖 | `test/REVIEW.md:178-182` | 不得无说明降低覆盖；降低必须在 PR 描述中说明 |
| Rule 7 allowlist | `test/REVIEW.md:184-191` | `tools/linter/adapters/test_linter_allowlist.json` 管理待重构/豁免文件 |

Rule 4 尤其容易被忽略：仅仅在测试签名里写 `device` 不够，必须真的用它创建张量或映射 backend（`test/REVIEW.md:127-131`）；硬编码 `.cuda()`、`.to("cuda")` 或 `device="cuda"` 都会让跨设备测试失效（`test/REVIEW.md:143-147`）。`test/REVIEW.md:193-203` 还给出批准前必须能回答的四个问题，可以作为你提交 PR 前的自检清单。

此外，`torch/testing/_internal/common_device_type.py:2194` 定义了 `expectedFailure`：它在匹配的 device/dtype 上要求测试抛出异常，若测试居然通过则 `fail`（`torch/testing/_internal/common_device_type.py:2217-2224`）。它和 `skip` 的语义相反：`skip` 是“不验证”，`expectedFailure` 是“验证它现在确实失败”，适合跟踪已公开、待修复的 bug。若 bug 已修好却忘记删 `expectedFailure`，测试会主动报错。

### 19.3.6 一次测试运行的调用链

把生成与执行连起来看，能解释“为什么报错里出现的是我没写过的类名”：

```text
测试文件底部 run_tests()                                  [torch/testing/_internal/common_utils.py:1767]
  -> 配置 nested_graph_breaks=True，进入 runner
  -> HardwareClassificationTestLoader 按 --hw-classification 过滤  [torch/testing/_internal/common_utils.py:1503]
  -> unittest 发现 TestFooCPU / TestFooCUDA 等动态类
  -> 动态类来源于 instantiate_device_type_tests(...)      [torch/testing/_internal/common_device_type.py:1385]
  -> 具体方法由 instantiate_test / @ops / @parametrize 生成
  -> 测试体执行：device 参数、dtype 参数、op 对象均来自生成阶段
  -> 失败时 traceback 指向动态类名与原始测试文件/行号
```

这条链提醒我们：`test_ops.py` 里的源代码行号是模板位置，测试名里的 `CPU`、`float32`、`add` 是生成时注入的参数。排查是否“漏跑”时，要同时检查：通用类是否被 `instantiate_device_type_tests` 放回 scope、`hw_classification` 是否被 loader 过滤、CI 的 `run_test.py` 是否选到了这个文件。只改模板而不检查这三步，可能看到“本地通过、CI 没跑”的假象。

### 19.3.7 一份 `OpInfo` 如何生成多类测试

以 `test/test_ops.py` 为例，`OpInfo` 到测试的路径不是单线的：

1. `_ref_test_ops` 在文件顶部从 `op_db` 中过滤出有 `ref`、且不属于特定类别的算子（`test/test_ops.py:108-116`）；`test_numpy_ref` 用它对比参考实现（`test/test_ops.py:459-474`）。
2. `test_errors` 只保留 `error_inputs_func is not None` 的条目，并通过 `dtypes=OpDTypes.none` 避免每个 dtype 都重复跑错误输入（`test/test_ops.py:789-798`）。
3. `test_out` 使用 `ops_and_refs` 与 `OpDTypes.any_one`，结合 `op.supports_out` 判断是否验证 out 变体（`test/test_ops.py:1101-1110`）。
4. 这些方法又位于 `TestCommon`（`test/test_ops.py:211`）中，最终由 `instantiate_device_type_tests` 加上设备轴（`test/test_ops.py:3344`）。

所以同一个 `OpInfo` 条目会同时影响“参考对比、错误输入、out 支持、autograd、设备支持”等多类测试。新增一个 sample 或修改 `supports_out`，不是只影响一个测试，而是可能改变整个 op 的矩阵。维护者在 review OpInfo 改动时，会要求作者说明它改变了哪些生成测试以及为什么。

## 19.4 源码落点速查

| 机制 | 源码锚点 | 维护者要记住什么 |
|---|---|---|
| `TestCase` | `torch/testing/_internal/common_utils.py:4216` | 继承 `expecttest.TestCase`；缺 `expecttest` 时导入失败 |
| `run_tests` | `torch/testing/_internal/common_utils.py:1767` | 在 `nested_graph_breaks=True` 的配置下进入 runner |
| `@parametrize` | `torch/testing/_internal/common_utils.py:875` | 参数展开与生成方法名；设备无关类使用 |
| 参数实例化 | `torch/testing/_internal/common_utils.py:797` | 删除通用方法、生成具体方法；不要和 device 展开混用 |
| `make_dynamo_test` | `torch/testing/_internal/common_utils.py:2524` | eager 基线 + 编译路径双跑，防止只测编译 |
| `hw_classification` | `torch/testing/_internal/common_utils.py:129`、`:1503` | 分类枚举与 loader 过滤；CI 只跑匹配项 |
| device 展开 | `torch/testing/_internal/common_device_type.py:1385` | 动态类、设备基类、`instantiate_test` 复制 |
| `@ops` / `OpDTypes` | `torch/testing/_internal/common_device_type.py:1672`、`:1529` | 只能在 device-specific 上下文使用；控制 dtype 矩阵 |
| `expectedFailure` | `torch/testing/_internal/common_device_type.py:2194` | 失败是期望，通过反而报错；不是 skip |
| `OpInfo` | `torch/testing/_internal/opinfo/core.py:659` | 一份元数据驱动 sample/error/dtype/out/autograd 测试 |
| generated tests | `test/test_ops.py:211`、`:3344` | `TestCommon` + `@ops` + device 展开；改一处影响多条 |
| review 规则 | `test/REVIEW.md:60-191` | 单一职责、分类正确、不降低覆盖、allowlist 管理 |
| 测试分片 | `test/run_test.py:1958`、`:1966` | `--shard` 与 xdist worker；Ch 21 详解 CI 日志 |

## 19.5 可跑实验：本机缺少 `expecttest` 的真实边界

### 19.5.1 源码探测脚本（本机实测）

因为本地 venv 没装 `expecttest`，直接 `import common_utils` 会失败。`ml/pytorch_maintainer/code/08_probe_test_infrastructure.py` 用 `ast.parse` 读取 `/data/pytorch` 源码，而不是导入测试框架：

```text
$ .scratch/pytorch-env/bin/python ml/pytorch_maintainer/code/08_probe_test_infrastructure.py
source: /data/pytorch
TestCase                         torch/testing/_internal/common_utils.py:4216 (ClassDef)
run_tests                        torch/testing/_internal/common_utils.py:1767 (FunctionDef)
instantiate_device_type_tests    torch/testing/_internal/common_device_type.py:1385 (FunctionDef)
OpInfo                           torch/testing/_internal/opinfo/core.py:659 (ClassDef)
test/REVIEW.md: True
note: runtime venv lacks expecttest; importing common_utils fails, so read before running.
expecttest: missing -> ModuleNotFoundError
```

然后在同一个 venv 里确认依赖状态：

```text
$ .scratch/pytorch-env/bin/python - <<'PY'
import importlib.util
for name in ('torch', 'pytest', 'expecttest', 'hypothesis', 'yaml'):
    print(f'{name}={importlib.util.find_spec(name) is not None}')
PY
torch=True
pytest=True
expecttest=False
hypothesis=False
yaml=False
```

### 19.5.2 直接导入 `common_utils` 的真实 traceback

执行：

```bash
.scratch/pytorch-env/bin/python -c "from torch.testing._internal.common_utils import TestCase"
```

得到：

```text
Traceback (most recent call last):
  File "<string>", line 1, in <module>
    from torch.testing._internal.common_utils import TestCase
  File "/data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/testing/_internal/common_utils.py", line 60, in <module>
    import expecttest
ModuleNotFoundError: No module named 'expecttest'
```

这条 traceback 同时暴露了两个事实：

1. **运行的是 wheel**：路径在 `.scratch/pytorch-env/lib/python3.14/site-packages/torch/...`，不是 `/data/pytorch` 源码树；行号 `line 60` 对应源码树的 `torch/testing/_internal/common_utils.py:60`，但文件本身来自 wheel。
2. **测试依赖不是运行时依赖**：PyTorch 用户安装 wheel 通常不需要 `expecttest`/`hypothesis`/`yaml` 这些测试依赖；维护者读测试基础设施时，可以先 AST/源码阅读，真正运行测试再准备构建环境或安装测试依赖（`guided`）。

### 19.5.3 观察 generated tests 的静态结构

```text
$ rg -n "class TestCommon|hw_classification =|@ops\\(op_db" /data/pytorch/test/test_ops.py | head -n 10
211:class TestCommon(TestCase):
213:    hw_classification = HardwareClassification.ACCELERATOR
237:    @ops(op_db, allowed_dtypes=(torch.float32, torch.long))
857:    @ops(op_db, allowed_dtypes=(torch.float32, torch.long, torch.complex64))
1566:    @ops(op_db, allowed_dtypes=(torch.complex32,))
1610:    @ops(op_db, allowed_dtypes=(torch.bool,))
1937:    hw_classification = HardwareClassification.ACCELERATOR
1975:    @ops(op_db, allowed_dtypes=(torch.float,))
2072:    @ops(op_db, allowed_dtypes=(torch.float,))
2265:    @ops(op_db, allowed_dtypes=(torch.float,))
```

这段静态输出说明：`TestCommon` 是 `ACCELERATOR` 类，且多个方法用 `@ops(op_db)` 做全量展开；文件底部 `instantiate_device_type_tests(TestCommon, globals(), allow_xpu=True, allow_mps=True)`（`test/test_ops.py:3344`）再把设备轴加上。生成测试的数量是乘法关系，而不是加法关系。

### 19.5.4 在完整测试树中运行（`guided`）

本机没有构建 `/data/pytorch` 的测试依赖，因此下面命令是 `guided`，用于说明真实维护流程；本机未执行，不伪造通过数：

```bash
# guided：在带测试依赖的源代码树上运行单个测试
python -m pytest test/test_ops.py -k "test_errors and abs_cpu"

# guided：按设备分类筛选用例
python test/test_ops.py --hw-classification ACCELERATOR

# guided：读取测试分片/并行入口（Ch 21 展开）
python test/run_test.py --shard 1 4 --pytest-xdist-workers 8
```

`test/run_test.py:1958` 的 `--shard` 接受两个整数（第几个分片、总分片数），`:1966` 的 `--pytest-xdist-workers` 控制非串行测试的并行 worker 数；CI 在 `.ci/pytorch/test.sh:553` 的 `test_python_shard` 中调用 `run_test.py ... --shard "$1" "$NUM_TEST_SHARDS"`（`.ci/pytorch/test.sh:564`）。这意味着测试类/生成测试的命名与分类会影响分片分布，CI 的“某文件超时”有时不是性能问题，而是展开数量或选择策略问题。

### 19.5.5 静态探测脚本为什么能绕过导入失败

`08_probe_test_infrastructure.py` 只依赖标准库：设置 `SOURCE = Path("/data/pytorch")`，把类/函数名映射到对应文件，然后用 `ast.parse` 遍历 `ClassDef`/`FunctionDef`/`AsyncFunctionDef`，返回 `lineno` 与节点类型（`ml/pytorch_maintainer/code/08_probe_test_infrastructure.py:17-30`）。它不在模块顶层导入 `torch.testing._internal.common_utils`，所以缺 `expecttest` 不会阻塞阅读；脚本末尾的 `try: import expecttest` 只是为了报告依赖是否存在。

这是一种“先读源码、后跑测试”的维护习惯：当完整测试依赖缺失时，AST/静态符号查找可以确认定义位置、类关系与调用入口，但不能替代测试执行。正式 PR 仍然要在带测试依赖的环境里运行对应测试，并附上命令与结果。

### 19.5.6 本地证据与 CI 证据的边界

本机能确认的是：wheel 中 `torch=True`、`pytest=True`、`expecttest=False`，`common_utils.py` 导入失败；源码树中 `TestCase`、`run_tests`、`instantiate_device_type_tests`、`OpInfo` 与 `test/REVIEW.md` 定义存在。本机**不能**确认的是：完整 `test_ops.py` 或 `test/test_ops.py --hw-classification` 的通过数量、CUDA/XPU/MPS 的展开结果、CI 分片后的执行时间。这些都要在构建好的源代码树上运行，属于 `guided`。同样，真实 PR 描述里报告的历史通过数只能作为 PR 证据，不能冒充本机复现结果。

## 19.6 Review / 贡献视角

测试基础设施的 PR 通常比产品代码 PR 更容易被低估。维护者看这类改动，会重点检查：

1. **改动的是测试、框架还是生产代码？** 若改 `common_utils.py` / `common_device_type.py` / `opinfo/core.py`，影响的是全仓库测试矩阵，需要更大的测试证据与 BC 评估；若只改单个测试文件，影响面小得多。PR 描述应明确覆盖范围。
2. **分类与责任是否一致？** 新测试类是否只有一个职责？`GENERIC` 是否混入设备 API？`ACCELERATOR` 是否真的使用 `device` 参数并走 `instantiate_device_type_tests`？`test/REVIEW.md` 的 Rule 1–7 是 review 清单，不是推荐阅读。
3. **OpInfo 元数据是否有根据？** 新增/修改 `OpInfo` 时，`dtypes`、`supports_out`、`supports_autograd`、`sample_inputs_func`、`error_inputs_func` 会改变大量 generated tests。需要说明某个 op 为什么支持/不支持某 dtype/out，并验证相关 `test_ops.py` 集合。
4. **是否降低覆盖？** 删测试、扩大 skip、把 `ACCELERATOR` 改成 `GENERIC` 以避免设备运行，都会缩小矩阵；Rule 6 要求任何覆盖降低在 PR 描述中明确解释（`test/REVIEW.md:178-182`）。
5. **生成名称与选择是否稳定？** `@parametrize`/`@ops` 生成的方法名必须能稳定被 unittest/pytest/`run_test.py` 选择；点号、空格、动态值或重复名称会破坏 test selection 或导致 CI 只跑一部分。
6. **是否把测试依赖强加给用户？** 测试基础设施只在测试环境导入，不要把 `expecttest`、`hypothesis` 等依赖带入普通 `import torch` 路径；同时，源码 AST 探测脚本是阅读期的替代手段，不替代真正的测试运行。

### 19.6.1 提交测试改动前的四问

`test/REVIEW.md:193-203` 要求在批准前能回答：

1. 这个 PR 落在哪个 scenario（测试重构还是普通开发），为什么？
2. 每个被改动测试类的单一职责是什么，`hw_classification` 为什么匹配？
3. 每个测试类是否满足 Rule 3/4/5 对该分类的要求？
4. `tools/linter/adapters/test_linter_allowlist.json` 是否变化，为什么？

把四问写进 PR 描述，能显著减少 reviewer 来回确认的成本；如果答不上来，通常说明分类或职责还没有想清楚。

## 19.7 踩雷集锦

- **误区：venv 能 `import torch`，就能导入 `common_utils`。** 正确认识：`torch/testing/_internal/common_utils.py:60` 直接 `import expecttest`，本机 `expecttest=False`，导入在模块顶层失败；需要测试依赖或先读源码/AST。
- **误区：`GENERIC` 类也可以用 `instantiate_device_type_tests`。** 正确认识：Rule 3 明确禁止（`test/REVIEW.md:123`）；`GENERIC` 只用普通类或 `instantiate_parametrized_tests`，避免无意义地扩大设备矩阵。
- **误区：`@ops` 可以放在任意测试类。** 正确认识：`@ops._parametrize_test` 在 `device_cls is None` 时抛错（`torch/testing/_internal/common_device_type.py:1690-1695`）；它必须和设备类型展开配合。
- **误区：`expectedFailure` 等于 `skip`。** 正确认识：`expectedFailure` 要求异常发生，若测试通过会失败（`torch/testing/_internal/common_device_type.py:2217-2224`）；它用于跟踪真实 bug，skip 表示当前不验证。
- **误区：`OpInfo` 只是名字表。** 正确认识：`sample_inputs_func`/`error_inputs_func`/`dtypes`/`supports_*`/`decorators` 直接驱动大量测试；改一个字段会影响跨设备、跨 dtype 的生成结果。
- **误区：只跑一个 `pytest -k` 就代表测试矩阵通过。** 正确认识：`@ops` 与 `instantiate_device_type_tests` 会生成多个设备和 dtype 用例；修改 `OpInfo` 或测试框架时，需要跑相应测试文件或 CI 分类，不能用一个名字推断全量。
- **误区：测试文件里的设备字符串只是局部选择。** 正确认识：`hw_classification` 和 `instantiate_device_type_tests` 决定 CI 分类与运行矩阵，硬编码设备会破坏 `ACCELERATOR` 类的跨设备契约。

## 19.8 进阶层：生成测试的规模与维护策略

读到这里，可以进一步思考三个工程问题：

- **生成测试的命名与过滤**：`@ops` 生成名称时会把 op 名、变体名、device、dtype 组合进去；`OpInfo.formatted_name`（`torch/testing/_internal/opinfo/core.py:1660`）与 `DecorateInfo`（`torch/testing/_internal/opinfo/core.py:74`）是查阅生成名称和跳过规则的入口。排查“CI 为什么跑了某个奇怪名称”时，从名称反查 OpInfo 比猜更可靠。
- **dtype 矩阵与设备能力**：`OpInfo.dtypes` 是 CPU 默认集合，`dtypesIf` 按设备覆盖（`torch/testing/_internal/opinfo/core.py:746-753`）；`OpDTypes.supported`/`unsupported` 等枚举决定测试是验证“支持”还是验证“应该报错”（`torch/testing/_internal/common_device_type.py:1529-1538`）。这两套机制结合起来，才能解释为什么某个 op 在 CPU 全绿、在 CUDA 报 dtype mismatch。
- **测试基础设施的稳定性和 BC**：`TestCase`、`instantiate_device_type_tests`、`OpInfo` 被全仓库测试文件依赖；改动这些接口时，先找调用点、再评估生成测试的行为变化，比改一个断言需要更严格的证据。Part 4 接下来的 Ch 21 会把测试分片、lint、构建与 CI 日志接上，形成完整维护链路。

维护 generated tests 时，还可以把下面三件事固定成习惯：

- **先看生成矩阵，再看单个用例**：新增 `OpInfo` 字段或 `@ops` 方法前，估算 op 数量 × 设备数量 × dtype 数量的量级；若矩阵过大，优先用 `OpDTypes.any_one` 或精确的 `allowed_dtypes`，而不是删掉整个测试。
- **从生成名反查来源**：看到失败名里的 `op_name`、device、dtype 与参数后缀，回到 `OpInfo.formatted_name`、`OpInfo.variant_test_name` 与 `decorators` 查找是哪条元数据生成了它；不要靠猜文件名。
- **让测试类保持单一职责**：generated tests 容易把多个责任堆进同一个类；按 `test/REVIEW.md` Rule 1–2 拆分后再展开，失败定位和 `hw_classification` 过滤都会更清晰。

这些习惯与下一章的“维护者信任”直接相关：如果测试矩阵无法预测，红绿证据就很难复核。

## 动手练习

1. **读一个 generated test 的来源**：打开 `test/test_ops.py` 的 `TestCommon`（`test/test_ops.py:211`），选 `test_errors`（`:791`）或 `test_out`（`:1101`），列出它依赖的 `OpInfo` 字段、设备展开方式与 dtype 策略。
2. **写一个分类判断表**：给下列测试类判断应属于 `GENERIC`、`ACCELERATOR` 还是 `CPU`/`CUDA`，并写出理由与应使用的实例化函数：Dynamo `nb_multiply`、`test_ops.TestCommon`、只测 CUDA graph capture 的测试、只测 CPU 分配器的测试。
3. **修复本地导入失败（不改仓库）**：在不污染仓库虚拟环境的前提下，解释为什么 `import common_utils` 会失败；写出你会如何准备测试依赖（`guided`），并说明为什么不应把 `expecttest` 加进普通用户依赖。
4. **预测矩阵规模**：选一个 `@ops(op_db, ...)` 方法，根据 `op_db` 数量、设备基类数量和 dtype 集合估算生成测试数量；说明这个估算如何影响 CI 分片和 PR review 成本。

## 本章重点整理

- `TestCase` 继承 `expecttest.TestCase`；`common_utils.py` 顶层 `import expecttest`，本机 venv 缺少该依赖，导入真实失败。
- `@parametrize` + `instantiate_parametrized_tests` 负责设备无关的参数展开；`@ops` + `instantiate_device_type_tests` 负责设备/dtype/算子展开，两者不能混用。
- `instantiate_device_type_tests` 动态创建 `TestFooCPU` 等类并复制测试；`test/test_ops.py` 是 generated tests 的最大集合。
- `OpInfo` 是算子测试元数据的单一来源：`ref`、`sample_inputs_func`、`error_inputs_func`、`dtypes`/`dtypesIf`、`supports_out`、`supports_autograd` 等共同决定生成测试。
- `hw_classification` 有六种取值；`test/REVIEW.md` 用 Rule 1–7 约束职责、分类、覆盖与 allowlist。
- 测试基础设施应支持源码阅读与实际运行两条路径：本地缺依赖时用 AST/静态检查；真正执行测试需要完整测试依赖与构建环境，相关步骤标 `guided`。

## 自我检核

- [ ] 我能解释 `TestCase`、`expecttest` 与 `common_utils` 导入失败之间的关系，并区分 wheel 与源码路径。
- [ ] 我能说出 `@parametrize` 与 `instantiate_device_type_tests` 各自的展开轴和使用场景。
- [ ] 我能从 `test_ops.py` 的 `TestCommon` 追到 `OpInfo` 字段与 `@ops`/`instantiate_device_type_tests` 的生成关系。
- [ ] 我能用 `test/REVIEW.md` 的 Rule 1–7 判断一个测试类应该怎么分类、应不应该被拆分。
- [ ] 我能解释 `expectedFailure` 与 `skip` 的区别，以及为什么不能用 skip 隐藏真实 bug。
- [ ] 我能指出本机缺 `expecttest` 时哪些验证做过、哪些测试命令属于 `guided`。

## 延伸阅读

- **PyTorch CONTRIBUTING 的 Testing 章节**：`/data/pytorch/CONTRIBUTING.md`，重点读测试入口、测试文件组织与本地运行约定；与本章的 `run_tests`、`run_test.py` 对照，建立从单测到 CI 的路径。
- **`torch/testing/_internal/common_utils.py`**：重点读 `HardwareClassification`、`@parametrize`、`instantiate_parametrized_tests`、`TestCase` 与 `run_tests`；理解测试底座如何把普通方法变成可发现用例。
- **`torch/testing/_internal/common_device_type.py`**：读 `instantiate_device_type_tests`、`@ops` 与 `OpDTypes`；这是设备/算子展开的核心实现，解释 generated tests 的命名与选择。
- **`torch/testing/_internal/opinfo/core.py`**：读 `OpInfo` 字段、`__post_init__`、`get_decorators` 与 `formatted_name`；再配合 `test/test_ops.py` 看一份元数据如何生成多类测试。
- **`test/REVIEW.md` 与 `tools/linter/adapters/test_linter_allowlist.json`**：把 Rule 1–7 与 allowlist 机制读一遍，理解维护者如何用分类和覆盖规则控制测试重构；提交测试 PR 前按 `Before approving` 的四问自检。

→ [Ch 20 写一个维护者愿意合的回归测试](./20-writing-regression-tests-maintainers-trust.md)
