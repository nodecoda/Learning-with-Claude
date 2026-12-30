# Ch 22 — 向后兼容与弃用

> **目标**：把“这个改动会不会破坏用户”从口头判断变成可审计的工程结论：识别 Python 应用程序接口（API）、行为与默认值、C++ 应用二进制接口（application binary interface, ABI）、序列化（serialization）与检查点（checkpoint）、TorchScript/export、算子模式（schema）与编译缓存中的向后兼容（backward compatibility, BC）风险；设计“警告 → 迁移 → 移除”的弃用（deprecation）周期；写出带影响面、迁移路径和回归测试的拉取请求（PR）。读完后，你能判断一次 BC-breaking 是否可接受、该走哪条弃用通道，并在 review 中要求正确的证据。
> **环境/基线**：源码依据为 `/data/pytorch`（`version.txt = 2.17.0a0`，HEAD `fd9446a5b80c`，2026-12-22）；运行环境为 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version = 3136e671b665`，无 GPU，`gloo=True`，`nccl=False`）。本机可实测 Python 警告、legacy 检查点拒绝与 C++ 弃用编译诊断；完整重编、CUDA/ROCm/NCCL、多机发布与内部持续集成（CI）标 `guided`，不伪造输出。
> **前置**：[Ch 02 Issue/PR 生命周期与维护者协议](./02-issue-pr-lifecycle-and-maintainer-protocol.md)、[Ch 15 序列化、weights_only 与 BC](./15-serialization-weights-only-and-bc.md)、[Ch 20 写一个维护者愿意合的回归测试](./20-writing-regression-tests-maintainers-trust.md)、[Ch 21 CI、lint 与构建失败诊断](./21-ci-lint-build-failure-triage.md)。

## 22.1 为什么维护者关心

PyTorch 的公共接口不只是一组函数名。用户代码会导入它、继承它、序列化（serialization）它的对象、编译它的算子、链接它的 C++ 库，还会把 `.pt` 文件和导出的模型保存到几年后继续加载。维护者口中的向后兼容（backward compatibility, BC）是这些使用者与 PyTorch 之间的一份长期契约：旧代码在不改动的条件下，应该继续得到相同语义或至少得到明确的迁移信号。

破坏这份契约的成本通常不对称：

- 一个无声行为变化（silent behavior change）可能让训练任务继续运行，却悄悄改变数值、梯度、默认设备或精度，用户很难在 CI 里发现；
- 一个默认值翻转可能让旧检查点（checkpoint）、旧脚本或旧模型在升级当天直接失败；
- 一个 C++ ABI 或 C 兼容层（C shim）变化可能让已经编译的下游扩展无法加载，问题会出现在用户自己的链接阶段，而不在 PyTorch 的测试里；
- 一个公共符号被移出 `__all__` 或改掉 `__module__`，可能让静态检查、序列化导入路径和文档生成一起失效。

因此，维护者 review 时问的不是“旧写法还酷不酷”，而是下面四个问题：

1. 改动落在哪一个兼容面（Python、行为、序列化、C++/ABI、编译产物）？
2. 旧用户会遇到错误、警告，还是无声的行为变化？
3. 有没有可执行的迁移路径、文档和测试？
4. 为什么现在必须破坏，而不是先弃用、先加可选参数、或把新行为放进私有路径？

PR 模板把这个问题放在显眼位置。`.github/PULL_REQUEST_TEMPLATE.md:24` 要求填写 `BC-breaking?`，`.github/PULL_REQUEST_TEMPLATE.md:26` 要求写明影响与迁移路径；`.github/PULL_REQUEST_TEMPLATE.md:16` 还要求关联 `actionable` issue 或得到维护者预先支持。`CONTRIBUTING.md:193` 的 PR pre-conditions 与 `CONTRIBUTING.md:465` 的贡献规则说明，这不是装饰性字段，而是能否进入 review 的前置证据。`AI_POLICY.md:29` 进一步把最终责任放在人类贡献者身上：AI 可以辅助写代码，但人必须理解、核验并对 BC 判断负责。

## 22.2 先建立直觉：兼容面不是一层

把一个改动想象成投入水面的石子，波纹会按契约强弱向外扩散：

```text
                       ┌─────────────────────────────┐
                       │  用户可见的长期契约         │
                       └─────────────────────────────┘
                                     │
        ┌────────────────────────────┼────────────────────────────┐
        │                            │                            │
   Python 表面                  行为与数据契约               二进制/编译契约
   import 路径                  默认值 / 误差语义             C++ ABI / C shim
   函数签名 / 参数顺序          返回类型 / 异常类型           LibTorch / stable C ABI
   __all__ / __module__         state_dict / checkpoint       AOTInductor fallback
        │                            │                            │
        └──────────────┬─────────────┴─────────────┬──────────────┘
                       │                           │
                警告与迁移文档               版本号与回归测试
                       │                           │
                       └──────────────┬────────────┘
                                      v
                         可合并的 BC-aware PR
```

这张图有三个直接推论：

- **“内部实现”不等于“没有契约”**。一个以下划线开头、放在 `torch._C` 私有子模块里的符号，风险通常远低于 `torch.XXX`，但用户仍可能依赖它；公开前要经过公共 API（public API）规则。
- **“加参数”也可能破坏 BC**。给已有 C shim 函数加一个带默认值的参数，在 Python 里看似兼容，在 C 应用二进制接口（C ABI）或 AOTInductor（AOTI）生成代码里可能改变调用约定；`torchgen/aoti/fallback_ops.py:12` 就明确记录了这种差异。
- **弃用不是删除的同义词**。弃用是让旧路径继续工作、同时让用户看见替代方案；删除是把警告变成不可逆的移除，必须等迁移窗口与证据成熟。

## 22.3 主线一：先给 BC 分类，再谈是否允许

维护者可以用一张分类表快速定位风险。分类越靠上，越依赖公共命名与导入语义；越靠下，越依赖二进制布局、持久化格式或生成代码。

| 兼容面 | 典型变化 | 为什么危险 | 最小保护证据 |
|---|---|---|---|
| Python 公共 API（public API） | 删除/重命名函数、改参数顺序、改默认值、改 `__module__` | 导入失败、调用签名变化、静态检查与文档失效 | 公共绑定测试、签名测试、弃用警告测试 |
| 行为与错误契约（behavior/error contract） | 返回类型变化、异常类型变化、边界条件语义变化 | 用户捕获不到旧异常，或结果在无报错时改变 | 旧失败/新通过回归测试、迁移说明 |
| C++ 与 LibTorch ABI | 删除虚函数、改对象布局、改导出符号、改 C shim 签名 | 已编译下游扩展无法链接或运行时崩溃 | C++ 编译诊断、ABI 版本测试、稳定 C 头文件约束 |
| 序列化与 checkpoint（serialization/checkpoint） | `torch.save` 格式、`torch.load` 默认值、`state_dict` 结构 | 旧文件加载失败，或安全边界被绕过 | 新旧格式兼容测试、`weights_only` 拒绝/接受测试 |
| TorchScript / `torch.export` | schema 字段、归档格式、版本检查、废弃字段 | 旧导出模型无法加载或反序列化 | schema 版本测试、旧格式警告测试 |
| 算子 schema 与生成代码 | 改 `native_functions.yaml` 的位置参数、移除回退算子（fallback op） | 即时编译（JIT）图、AOTInductor 编译模型或 C shim 调用失败 | schema 回归、AOTI C shim 重新生成、编译模型测试 |
| 内部缓存与临时格式 | Inductor 磁盘缓存、内部序列化占位格式 | 通常不承诺跨版本稳定，但错误失效会造成重建或误命中 | 缓存版本号、清理/失效测试 |

这张表不是“越靠下越不重要”的排序，而是提醒你：**不同兼容面需要不同证据**。只看 Python 单测通过，不能证明 C++ ABI 没问题；只看源代码能导入，不能证明旧 checkpoint 还能读。

### 22.3.1 公共 API 的边界由测试定义

`test/test_public_bindings.py:65` 的 `test_no_new_bindings` 阻止新的、非下划线开头的 `torch._C` 绑定自动暴露成 `torch.XXX`；其文档字符串（docstring）建议把新绑定放进 `torch._C` 的相关子模块，或显式加入允许列表（allowlist）。`test/test_public_bindings.py:503` 的 `test_correct_module_names` 则检查公共对象的 `__module__`、`__all__` 与命名规则；`test/test_public_bindings.py:519` 明确写着“不应向 `allowlist_for_publicAPI.json` 添加新条目”。

这意味着“把函数挂到 `torch` 顶层”不是一个小细节，而是公共契约扩张。维护者看到新增公共符号时，会反问：它是否必须公开？能否放在私有子模块？如果必须公开，是否有把握在后续版本保持名称、导入路径与签名？

### 22.3.2 行为契约往往比签名更隐蔽

改一个默认值、四舍五入规则、异常类型或边界输入的行为，常常没有语法变化。比如：过去返回 `Tensor`，现在返回 `Tensor | None`；过去抛出 `RuntimeError`，现在抛出 `ValueError`；过去默认使用旧算法，现在默认使用新算法。调用方可能仍然能运行，但 `except` 分支、数值比较和性能预期都会改变。

这一类变化需要把“旧行为会失败/产生不同结果”的测试写出来，而不是只写新行为的测试。对维护者而言，**能解释旧代码为什么不再成立**与**能证明新代码成立**同样重要。

## 22.4 主线二：什么时候 BC-breaking 可以接受

BC-breaking 不是绝对禁止，但它是需要论证的例外。维护者通常接受以下几类理由，并要求 PR 把理由、影响和迁移路径写清楚：

1. **安全边界必须修正**。旧行为声称安全，实际绕过安全限制；继续保留旧路径会把“看起来安全”的假象留给用户。legacy checkpoint 拒绝就是典型案例，本章 22.9 展开。
2. **旧行为违反已经公开的正确性契约**。例如旧实现会在特定输入下产生错误结果，且无法在不改变行为的前提下修复；此时要说明为什么不能通过可选参数兼容旧语义。
3. **面向私有或实验性接口**。名称以下划线开头、明确标注实验性、内部缓存或占位 schema 通常不提供稳定承诺；但仍要检查真实下游是否依赖，并尽量给出过渡。
4. **两个语义在同一个入口无法共存**。如果旧行为与新行为无法通过参数、开关或新 API 并存，才考虑破坏；优先方案仍是新增入口、旧入口转发并发出警告。
5. **发布窗口与迁移成本可接受**。提前公告、至少一个版本的警告期、文档示例和错误信息都能让用户自助迁移；如果时间不够，先加可选开关，不要直接翻转默认值。

反过来，维护者有理由拒绝的说法包括：“代码更简洁”“以后没人会用旧写法”“这个边界很少见”“我在 PR 里顺手改了”。这些理由没有回答影响面、迁移路径和回归证据。尤其要警惕“默认值一次翻转 + 不写迁移”：它把兼容成本转嫁给了全部下游用户。

一个可执行的判断顺序是：

```text
能保持旧行为吗？
  ├─ 能：新增 API / 新参数 / 新默认分支，旧路径保留
  └─ 不能：能否先给警告 + 迁移文档？
        ├─ 能：进入弃用周期，等窗口结束再移除
        └─ 不能：写明 BC-breaking 理由、影响面、替代方案、迁移命令与测试
```

## 22.5 主线三：弃用三阶段——警告、迁移、移除

弃用（deprecation）的目标不是让日志变吵，而是给用户一个可执行的出口。一个完整的弃用周期至少包含三个阶段：

| 阶段 | 用户看到什么 | 维护者要交付什么 | 常见失败 |
|---|---|---|---|
| 1. 宣布（announce） | 调用旧 API 时收到警告；文档出现弃用说明 | 警告文本、替代 API、起始版本、移除目标、迁移链接、测试 | 只改 docstring，没有任何运行时信号 |
| 2. 迁移（migrate） | 旧 API 仍能工作；新 API 可被独立测试 | 迁移指南、示例、兼容测试、下游反馈渠道 | 新 API 覆盖不了旧场景，用户无法迁移 |
| 3. 移除（remove） | 旧路径被删除或抛出明确错误 | 确认警告窗口、清理测试/文档、更新发布说明（release note） | 只过一个版本就删除；错误信息没有替代方案 |

源码里常见的“起始版本 + 移除目标”写法可以直接作为模板：

- `torch/_functorch/deprecated.py:35` 写明 functorch API 自 PyTorch 2.0 起弃用，并计划在 `>= 2.3` 的版本删除；`torch/_functorch/deprecated.py:40` 给出迁移指南链接。
- `aten/src/ATen/detail/XPUHooksInterface.h:36` 的弃用消息写明“自 2.16 起弃用、2.18 移除”，并说明替代做法与 issue 链接。
- `c10/cuda/CUDACachingAllocator.h:302` 写明“2.17 弃用、2.19 移除目标”，并在 `c10/cuda/CUDACachingAllocator.h:313` 解释为什么需要运行时警告。

这些日期或版本号不是自动调度器。它们是**对用户的承诺与 review 的锚点**：如果移除 PR 早于目标版本，reviewer 应要求解释；如果目标版本已到却仍在保留，也应更新计划或说明原因。

## 22.6 Python 弃用机制：让警告出现在调用者处

Python 侧最直接的机制是 `warnings.warn`，但警告要同时满足四个条件才有用：用户能看到、调用栈能定位、文本能行动、替代 API 不制造新警告。

`torch/_functorch/deprecated.py:47` 的 `warn_deprecated` 是一个可读范本：

```python
def warn_deprecated(api: str, new_api: str | None = None) -> None:
    warning = get_warning(api, new_api, replace_newlines=True)
    warnings.warn(warning, FutureWarning, stacklevel=3)
```

这里有三个关键选择：

- **`FutureWarning` 而不是默认的 `DeprecationWarning`**：`FutureWarning` 面向最终用户，默认更可见；`DeprecationWarning` 通常主要面向开发者，很多运行环境会过滤它。PyTorch 的公共弃用路径选择前者，避免“已经弃用但用户从未看到”。
- **`stacklevel=3`**：调用链是“用户代码 → 包装函数 → `warn_deprecated` → `warnings.warn`”，跳到第 3 层才能把警告指向用户的调用位置，而不是指向 PyTorch 内部。
- **警告文本给出替代方案与迁移资料**：`torch/_functorch/deprecated.py:29` 的 `get_warning` 同时包含旧 API、起始版本、移除目标、替代 API 和文档 URL，而不是只说“deprecated”。

`torch/_functorch/deprecated.py:52` 的 `setup_docs` 还会把同一段警告附加到旧函数 docstring，让文档与运行时提示保持一致；`torch/_functorch/deprecated.py:70` 的 `vmap` 是薄包装：先发出警告，再转发到新实现。该文件开头 `torch/_functorch/deprecated.py:6` 特意说明不使用 `*args, **kwargs`，因为那会改变文档里展示的签名——弃用包装也应保持真实签名。

运行时实测如下（wheel 2.16.0+cpu）：

```text
$ .scratch/pytorch-env/bin/python - <<'PY'
import warnings, torch, functorch
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    out = functorch.vmap(lambda x: x + 1)(torch.arange(4))
print('out:', out.tolist())
for w in caught:
    print(f'{w.category.__name__}: {w.message}')
print('warning_count:', len(caught))
PY
out: [1, 2, 3, 4]
FutureWarning: We've integrated functorch into PyTorch. As the final step of the integration, `functorch.vmap` is deprecated as of PyTorch 2.0 and will be deleted in a future version of PyTorch >= 2.3. Please use `torch.vmap` instead; see the PyTorch 2.0 release notes and/or the `torch.func` migration guide for more details https://pytorch.org/docs/main/func.migrating.html
warning_count: 1
```

同一替代 API 没有警告的对照实验：

```text
$ .scratch/pytorch-env/bin/python - <<'PY'
import warnings, torch
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    out = torch.vmap(lambda x: x + 1)(torch.arange(4))
print('out:', out.tolist())
print('warning_count:', len(caught))
PY
out: [1, 2, 3, 4]
warning_count: 0
```

测试应同时锁定“旧 API 发警告”和“新 API 不发警告”。`test/functorch/test_eager_transforms.py:3654` 用 `assertWarnsRegex(FutureWarning, "Please use \`torch.vmap\`")` 检查前者，并在 `test/functorch/test_eager_transforms.py:3660` 用 `warnings.simplefilter("error")` 检查后者；`test/functorch/test_eager_transforms.py:3669` 对 `grad`、`jacrev` 等做参数化测试。只断言警告存在而不检查替代 API，可能让新路径也意外继承旧包装。

还有一个实现细节：`torch/_utils.py:997` 的注释说明 TorchScript 不支持 `@deprecated`，因此该处的 `is_compiling` 通过手动 `warnings.warn` 路径处理。维护者需要确认：弃用包装不会破坏追踪（traced）/脚本化（scripted）路径，相关测试不能只覆盖立即执行（eager）模式。

## 22.7 C++ 弃用与 ABI：编译期与运行期要分别证明

C++ 侧的弃用依赖编译器和链接器，而不是 Python 的 warnings 系统。`torch/headeronly/util/Deprecated.h:23` 定义 `C10_DEPRECATED`，`torch/headeronly/util/Deprecated.h:24` 定义带消息的 `C10_DEPRECATED_MESSAGE(message)`；在 C++14 及以上使用 `[[deprecated]]`，在旧编译器/不同平台上回退到 `__attribute__((deprecated))` 或 `__declspec(deprecated)`。`torch/headeronly/util/Deprecated.h:46` 还说明 `using` 别名的弃用需要 `C10_DEFINE_DEPRECATED_USING`，并记录了 MSVC + CUDA 下属性不生效的限制。

一条带消息的弃用声明，在 `-Werror=deprecated-declarations` 下会把调用者直接挡在编译阶段：

```text
$ g++ -std=c++17 -I/data/pytorch -Werror=deprecated-declarations -x c++ -fsyntax-only - <<'CPP'
#include <torch/headeronly/util/Deprecated.h>
C10_DEPRECATED_MESSAGE("use new_api instead") int old_api() { return 1; }
int main() { return old_api(); }
CPP
<stdin>: In function ‘int main()’:
<stdin>:3:28: error: ‘int old_api()’ is deprecated: use new_api instead [-Werror=deprecated-declarations]
<stdin>:2:51: note: declared here
cc1plus: some warnings being treated as errors
EXIT:1
```

`aten/src/ATen/detail/XPUHooksInterface.h:36` 展示了虚函数的弃用消息如何携带版本、替代建议和 issue 链接。但虚函数有额外陷阱：`c10/cuda/CUDACachingAllocator.h:313` 的注释明确写着 `[[deprecated]]` 不会在重写（override）上触发，因此代码在转发路径里用 `TORCH_WARN_DEPRECATION` 给子类作者发出运行时警告，并用 `c10/cuda/CUDACachingAllocator.h:322` 的 diagnostic push/pop 包住对旧方法的调用，避免内部调用触发编译噪声。

ABI 比编译警告更严格。`docs/source/notes/libtorch_stable_abi.md:60` 说明稳定的 C 头文件承诺在发布后至少两年内保持 ABI 稳定，但使用时仍需自行管理对象生命周期等风险；`docs/source/notes/libtorch_stable_abi.md:434` 说明 C shim 从首次引入的 major.minor.patch 开始做版本化，2.10 是开始强制执行的版本；`docs/source/notes/libtorch_stable_abi.md:444` 规定不能把 `TORCH_TARGET_VERSION` 设为比编译所用 libtorch 更新的 ABI，否则直接编译错误。`docs/source/notes/libtorch_stable_abi.md:449` 进一步区分：`torch/csrc/stable` 和 `torch/headeronly` 的 C++ API 遵循 PyTorch 的前向兼容（forward compatibility, FC）/BC 政策，而 LibTorch 的 ABI 稳定 C shim 至少有两年兼容窗口。

前向兼容在这里的含义是：用旧版本目标编译的扩展，面对新版本 libtorch 时仍应能工作；反向地，用新版本目标编译的扩展不能假设旧版本 libtorch 认识新符号。C shim 的版本号与 `TORCH_TARGET_VERSION` 就是把这个约束放到编译期检查，而不是等运行时崩溃。

## 22.8 测试如何守住 BC

BC 测试的价值在于把“未来某个版本不能悄悄破坏”写成可执行契约。不同兼容面对应的测试形状不同：

| 保护对象 | 源码锚点 | 测试应证明什么 |
|---|---|---|
| 公共绑定与命名 | `test/test_public_bindings.py:65`、`test/test_public_bindings.py:503` | 新符号不能自动成为公共 API；公共对象的 `__module__` 与 `__all__` 一致 |
| Python 弃用警告 | `test/functorch/test_eager_transforms.py:3654`、`test/functorch/test_eager_transforms.py:3669` | 旧 API 发出 `FutureWarning`，替代 API 不发出警告 |
| checkpoint 新旧格式 | `test/test_serialization.py:964`、`test/test_serialization.py:988` | 新格式在 `weights_only=True/False` 下都可读；旧格式在安全模式下拒绝、可信模式下可读 |
| `state_dict` 版本 | `torch/nn/modules/module.py:443` | `_version` 与 `_metadata` 随 checkpoint 保存，加载时可迁移旧结构 |
| export schema | `torch/_export/serde/schema.py:12`、`torch/_export/serde/serialize.py:3652` | schema 主版本不匹配时拒绝反序列化，而不是静默读错 |
| 算子 schema / AOTI | `aten/src/ATen/native/native_functions.yaml:3721`、`torchgen/aoti/fallback_ops.py:12` | 位置参数与 C shim 变更需要可解释的兼容策略和生成物更新 |

几个容易被忽略的测试要求：

- **负例要打在旧代码上**：新增的 `test_serialization_new_format_old_format_compat` 既验证新格式可读，也验证旧格式在 `weights_only=True` 下被拒绝；如果只写新格式正向测试，旧行为回归时不会报警。
- **警告测试要有“无警告”对照**：替代 API 若也发出同一警告，用户无法判断迁移是否完成。
- **环境变量要单独测**：`TORCH_FORCE_WEIGHTS_ONLY_LOAD` 会改变 `torch.load` 的默认路径，`test/test_serialization.py:988` 验证了强制安全模式下 `pickle.loads(pickle.dumps(tensor))` 仍可工作。
- **`state_dict` 不是任意对象容器**：`torch/nn/modules/module.py:899` 明确说明只对 Tensor 的序列化提供 BC 保证；自定义 extra state 的 pickle 形式变化仍可能破坏兼容，必须自己提供版本迁移。
- **导出 schema 当前是占位设计**：`torch/_export/serde/schema.py:1` 明确写着设计仍在迭代、暂不提供保证；但 `torch/_export/serde/schema.py:12` 仍维护 `SCHEMA_VERSION`，`torch/_export/serde/serialize.py:3652` 会在主版本不匹配时拒绝。维护者需要区分“未承诺稳定”和“已经实现版本检查”，不能把前者当成随意破坏后者的理由。
- **旧导出格式有兼容窗口**：`torch/export/__init__.py:436` 为 2.7 的旧 zip 文件保留加载路径并计划删除；`torch/export/__init__.py:480` 对废弃字段发警告。兼容路径本身也需要测试和退出计划。
- **AOTI fallback op 是 ABI 面**：`torchgen/aoti/fallback_ops.py:1` 提醒编辑该文件会影响 AOTInductor ABI；`torchgen/aoti/fallback_ops.py:9` 说明移除已有 fallback op 会破坏已编译模型；`torchgen/aoti/fallback_ops.py:12` 说明加带默认值的新参数在 Python 看似兼容，在 C shim 却可能 BC-breaking，需要 bump 版本并运行 `python torchgen/gen.py --update-aoti-c-shim`。

## 22.9 真实案例：legacy checkpoint 拒绝 `weights_only=True`

本节追一个可完整复核的 BC-breaking 提交：

```text
commit 4b4cc04096a2adb30bbc1db4f794ca3531c39ee4
date   2026-12-04
title  torch.load: reject weights_only=True for the legacy format (#204437)
```

commit message 的 “BC-breaking?” 一节明确回答 `Yes`，并给出影响与迁移路径：使用 `weights_only=True` 加载 pre-1.6 或 `_use_new_zipfile_serialization=False` 保存的 legacy checkpoint，过去可以加载，现在会抛出 `pickle.UnpicklingError`；可信文件先用 `weights_only=False` 加载一次，再用 `torch.save` 重新保存。统计为 7 个文件、+96/-45 行，涉及 `torch/serialization.py`、`torch/storage.py`、文档、测试、量化 BC 测试与 benchmark 配置。

### 22.9.1 旧路径为什么危险

`torch/serialization.py:1569` 先检查文件是否为 zipfile；如果不是，就在 `torch/serialization.py:1621` 交给 `_legacy_load`。旧实现里，`weights_only=True` 也会进入 `_legacy_load` 并使用 `_weights_only_unpickler`；真正的拒绝只发生在 tar 分支。

commit message 对此的解释是：legacy 非 zip 格式在受限反序列化器（restricted unpickler）下仍能加载，这会给用户一种“受安全模式保护”的错觉，但该格式本身不适合作为不可信来源的安全反序列化路径。新的检查放在 `_legacy_load` 顶部，以 `pickle_module is _weights_only_unpickler` 为条件，统一拒绝所有 legacy 非 zip 格式，并给出迁移说明。对应源码在 `torch/serialization.py:1646` 和 `torch/serialization.py:1652`。

### 22.9.2 兼容性影响与迁移

源码文档同步更新了承诺边界：

- `docs/source/notes/serialization.md:180` 说明自 1.6 起 `torch.save` 默认使用 ZIP64；`docs/source/notes/serialization.md:182` 明确旧非 zip 格式只能用 `weights_only=False` 加载。
- `docs/source/notes/serialization.md:259` 说明自 2.6 起 `torch.load` 默认 `weights_only=True`；`docs/source/notes/serialization.md:262` 至 `docs/source/notes/serialization.md:265` 说明旧格式会被拒绝，以及可信文件的迁移步骤。
- `torch/serialization.py:1386` 的 docstring 也写明 `weights_only=True` 要求 zipfile 格式。

可信文件的最小迁移代码（实测自包含版本）：

```python
import tempfile
from pathlib import Path
import torch

with tempfile.TemporaryDirectory() as d:
    legacy_path = Path(d) / "legacy.pt"
    migrated_path = Path(d) / "migrated.pt"

    torch.save(torch.arange(4), legacy_path, _use_new_zipfile_serialization=False)
    try:
        torch.load(legacy_path, weights_only=True)
    except Exception as exc:
        print("legacy rejected:", type(exc).__name__)

    # 仅在确认文件可信时执行一次
    legacy = torch.load(legacy_path, weights_only=False)
    torch.save(legacy, migrated_path)
    loaded = torch.load(migrated_path, weights_only=True)
    print("migrated equal:", torch.equal(legacy, loaded))
```

实测输出：

```text
legacy rejected: UnpicklingError
migrated equal: True
```

另一个更小的复现直接展示拒绝错误：

```text
$ .scratch/pytorch-env/bin/python - <<'PY'
import pickle, tempfile, torch
x = torch.arange(4)
with tempfile.NamedTemporaryFile(suffix='.pt') as f:
    torch.save(x, f.name, _use_new_zipfile_serialization=False)
    try:
        torch.load(f.name, weights_only=True)
    except Exception as e:
        print('weights_only=True ->', type(e).__name__)
        print('message starts ->', str(e).splitlines()[0][:140])
    y = torch.load(f.name, weights_only=False)
    print('weights_only=False equal ->', torch.equal(x, y))
PY
weights_only=True -> UnpicklingError
message starts -> Cannot use ``weights_only=True`` with a checkpoint that is not in the zipfile format, such as one saved before PyTorch 1.6 or with ``_use_ne
weights_only=False equal -> True
```

### 22.9.3 为什么这个 break 被接受

这个案例能作为教材，不是因为它“拆了旧功能”，而是因为它把一次安全契约修正拆成了可审计的证据链：

1. **问题真实且属于安全边界**：restricted unpickler 在 legacy 格式上给出虚假的安全感；继续保留会让用户误以为不可信 checkpoint 被安全处理。
2. **影响面写得具体**：不是笼统说“可能有 BC 影响”，而是明确文件格式、触发条件、异常类型和迁移命令。
3. **迁移路径可自助执行**：受信任文件用 `weights_only=False` 读一次，再 `torch.save`；不需要用户猜内部格式。
4. **有测试与文档同步**：`test/test_serialization.py:964` 比较新旧格式，`test/test_serialization.py:988` 验证强制环境变量下的普通 pickle 路径；文档与 docstring 同时更新。
5. **保留内部不变量**：`torch/storage.py:550` 的 `_load_from_bytes` 绕过 `torch.load`，避免 `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` 把已受信任的 `Storage.__reduce__` payload 误伤；这是一个容易在 review 中被忽略的回归点。

这个案例也说明：**BC-breaking 的 review 不应只看“旧测试是否更新了”**。旧测试允许旧行为的地方需要改成断言新契约，否则测试会在无意识中把已修复的安全洞重新放回来。`test/test_serialization.py:995` 的 `TestOldSerialization` 就把 `*_safe` 测试改为断言拒绝，而不是继续用 `weights_only=False` 静默通过。

## 22.10 写一份可 review 的迁移计划

当 PR 确实需要破坏 BC 时，维护者希望看到一份短而完整的迁移计划。可以放在 PR 描述或 issue 评论中，至少包含以下字段：

```text
变更对象：
兼容面：Python API / 行为 / C++ ABI / checkpoint / export / 算子 schema
起始版本与移除目标：
旧行为（含最小复现）：
新行为（含错误类型/默认值）：
影响面（谁、在什么场景会受影响）：
迁移步骤（命令或代码，可复制执行）：
弃用机制（警告类别、消息、stacklevel、文档链接）：
测试证据（旧代码失败、新代码通过、替代路径无警告）：
回滚方案（revert 后旧文件/旧代码是否恢复）：
需要同步的文档与 release note：
```

迁移计划不是越长越好。它要让一个没有参与讨论的用户在 5 分钟内回答：我是否受影响、我该改哪一行、我怎么确认改对了。若只能写“请迁移到新 API”，却给不出替代 API 的行为和示例，这个计划还不成立。

## 22.11 真实源码锚点与命令输出

下表把本章的关键锚点压缩成查阅清单，所有行号均在 `/data/pytorch`（HEAD `fd9446a5b80c`）核对：

| 锚点 | 用途 |
|---|---|
| `.github/PULL_REQUEST_TEMPLATE.md:16`、`.github/PULL_REQUEST_TEMPLATE.md:24`、`.github/PULL_REQUEST_TEMPLATE.md:26` | PR 的 issue/维护者支持、BC-breaking 判断、影响与迁移路径 |
| `CONTRIBUTING.md:136`、`CONTRIBUTING.md:193`、`CONTRIBUTING.md:465` | PR lifecycle、pre-conditions 与 actionable issue 规则 |
| `AI_POLICY.md:29` | 人类对 AI 辅助贡献的理解与责任 |
| `test/test_public_bindings.py:65`、`test/test_public_bindings.py:503` | 公共绑定与模块命名保护 |
| `torch/_functorch/deprecated.py:29`、`torch/_functorch/deprecated.py:47`、`torch/_functorch/deprecated.py:70` | Python 弃用警告、`FutureWarning`、`stacklevel=3` 与包装器 |
| `test/functorch/test_eager_transforms.py:3654`、`test/functorch/test_eager_transforms.py:3669` | 弃用警告与替代 API 无警告测试 |
| `torch/headeronly/util/Deprecated.h:23`、`torch/headeronly/util/Deprecated.h:24`、`torch/headeronly/util/Deprecated.h:46` | C++ 弃用宏与平台/`using` 限制 |
| `aten/src/ATen/detail/XPUHooksInterface.h:36` | 带版本、替代方案与 issue 链接的虚函数弃用 |
| `c10/cuda/CUDACachingAllocator.h:302`、`c10/cuda/CUDACachingAllocator.h:313` | 弃用目标与 override 不触发 `[[deprecated]]` 的运行时警告 |
| `docs/source/notes/libtorch_stable_abi.md:60`、`docs/source/notes/libtorch_stable_abi.md:444`、`docs/source/notes/libtorch_stable_abi.md:449` | 稳定 C ABI 两年窗口、版本目标检查与 FC/BC 边界 |
| `torch/serialization.py:1317`、`torch/serialization.py:1482`、`torch/serialization.py:1646` | `torch.load`、`weights_only` 默认解析与 `_legacy_load` |
| `torch/serialization.py:1652`、`torch/storage.py:550` | legacy 格式拒绝与 `Storage` 内部路径兼容 |
| `docs/source/notes/serialization.md:180`、`docs/source/notes/serialization.md:259` | zipfile 默认格式与 2.6 起的 `weights_only` 默认值 |
| `torch/REVIEW.md:3`、`torch/REVIEW.md:20` | `weights_only` allowlist 的严格 review 指南 |
| `torch/nn/modules/module.py:443`、`torch/nn/modules/module.py:899` | `state_dict` 版本迁移与 Tensor 序列化保证边界 |
| `torch/_export/serde/schema.py:1`、`torch/_export/serde/schema.py:12`、`torch/_export/serde/serialize.py:3652` | export schema 占位状态、版本号与主版本检查 |
| `torch/export/__init__.py:436`、`torch/export/__init__.py:480` | 旧导出格式兼容路径与废弃字段警告 |
| `aten/src/ATen/native/native_functions.yaml:3721`、`aten/src/ATen/native/native_functions.yaml:5601` | 位置参数兼容性对 JIT 模型的影响 |
| `torchgen/aoti/fallback_ops.py:1`、`torchgen/aoti/fallback_ops.py:9`、`torchgen/aoti/fallback_ops.py:12` | AOTInductor ABI、fallback 移除与默认参数风险 |
| `torch/_inductor/cache.py:249`、`torch/_inductor/codecache.py:362` | Inductor 磁盘缓存版本与系统缓存信息 |

真实 commit 元数据与统计可直接复跑：

```text
$ git -C /data/pytorch show -s --format='%H%n%ad%n%s%n%b' --date=short 4b4cc04096a2adb30bbc1db4f794ca3531c39ee4 | sed -n '1,6p'
4b4cc04096a2adb30bbc1db4f794ca3531c39ee4
2026-12-04
torch.load: reject weights_only=True for the legacy format (#204437)
## BC-breaking?

Yes. Loading a checkpoint saved in the legacy (pre-1.6, non-zipfile) format with `weights_only=True` (the default since PyTorch 2.6) now raises `pickle.UnpicklingError` instead of loading. To migrate a trusted checkpoint, load it once with `weights_only=False` and re-save it with `torch.save`.

$ git -C /data/pytorch show --stat --format='' 4b4cc04096a2adb30bbc1db4f794ca3531c39ee4 | tail -1
 7 files changed, 96 insertions(+), 45 deletions(-)
```

本机可复现实验的环境基线：

```text
$ .scratch/pytorch-env/bin/python - <<'PY'
import platform, torch, torch.distributed as dist
print('python', platform.python_version())
print('torch', torch.__version__)
print('git_version', torch.version.git_version)
print('cuda_available', torch.cuda.is_available())
print('gloo', dist.is_gloo_available())
print('nccl', dist.is_nccl_available())
PY
python 3.14.4
torch 2.16.0+cpu
git_version 3136e671b6655d0fc6b0ac390914ce030fdb473c
cuda_available False
gloo True
nccl False
```

`torch/REVIEW.md:3` 到 `torch/REVIEW.md:26` 的 `weights_only` allowlist 规则值得单独读一遍：新增全局允许条目默认给 `Request Changes`，要求审阅完整源码、禁止新增标准库/内建可调用对象、禁止泛型可调用对象（callable）、要求对抗性 pickle 回归测试。它说明 BC 讨论在安全边界上会从“兼容性”升级为“威胁模型”讨论。

## 22.12 维护者 review 视角

维护者审一个涉及 BC 的 PR 时，可以按下面的顺序检查：

- [ ] PR 是否关联 `actionable` issue，或得到维护者预批准？PR 模板的 `BC-breaking?` 是否按事实填写，而不是默认 `No`？
- [ ] 变更属于哪个兼容面？Python 签名、默认值、异常类型、序列化格式、C++ ABI、export schema、算子 schema 是否逐一说明？
- [ ] 是否存在保持旧行为的方案（新 API、新参数、环境开关、兼容读取路径）？如果选择了破坏，理由是否成立？
- [ ] 影响面是否具体到“哪类用户、哪种文件/调用、会看到什么错误或行为差异”？
- [ ] 迁移路径能否复制执行？是否包含可信/不可信场景的安全警告？
- [ ] 旧 API 是否在运行时发出可见警告，警告是否有替代 API、版本、移除目标、文档链接，并指向调用者？
- [ ] 新 API 是否有“不发出旧警告”的测试？旧 API 是否有“发出预期警告”的测试？
- [ ] 公共符号是否遵守 `test_public_bindings.py` 的绑定与 `__module__` 规则？是否需要更新 allowlist？allowlist 新增是否有充分理由？
- [ ] C++ 弃用是否覆盖 override、模板、CUDA/MSVC 等平台差异？是否需要 `TORCH_WARN_DEPRECATION` 或编译诊断？
- [ ] 如果涉及 ABI/稳定 C shim，是否遵守版本目标与两年窗口？是否需要重新生成 C shim 并更新 AOTI fallback 版本？
- [ ] 如果涉及 `weights_only` allowlist，是否遵守 `torch/REVIEW.md` 的严格规则？是否提供对抗性测试？
- [ ] 文档、docstring、release note、错误信息和测试是否一致？如果测试仍在使用旧行为，是否明确改成断言新契约？
- [ ] 回滚方案是什么？如果今天 revert，旧文件、旧扩展和旧脚本能否恢复？

两条经验规则尤其重要：

1. **有警告不等于有迁移**。如果警告没有替代 API，或者替代 API 无法覆盖旧场景，用户只会收到噪音。
2. **有兼容读取不等于安全**。`weights_only` 相关路径必须先过安全 review；兼容性不能成为绕过 allowlist 的理由。

## 22.13 踩雷集锦

1. **只改 docstring，不改运行时**：用户不会读每个函数的文档；没有警告或错误信息，旧用法会一直传播。
2. **默认值直接翻转**：例如 `torch.load` 从 `False` 翻到 `True` 这样的大变化，必须先有文档、迁移路径和兼容测试；不能只在代码里改一行。
3. **警告文本没有替代方案**：只写“deprecated”会让用户不知道改什么；至少给出新 API、版本与迁移资料。
4. **`stacklevel` 写错**：警告指向 PyTorch 内部文件，用户看不到自己的调用点，排查成本反而上升。
5. **新 API 继承旧警告**：如果新路径也调用旧包装，用户会以为迁移没有完成；测试必须覆盖“新 API 无警告”。
6. **移除过快**：刚发出警告就在下一个版本删除，或者没有遵守自己写的移除目标；review 要核对版本号与窗口。
7. **C++ 只标 `[[deprecated]]` 不管 override**：如 `c10/cuda/CUDACachingAllocator.h:313` 所示，override 可能不触发编译警告，子类作者需要运行时提示。
8. **改动位置参数或 kw-only 边界**：`aten/src/ATen/native/native_functions.yaml:3721` 与 `aten/src/ATen/native/native_functions.yaml:5601` 都保留位置 `dtype`，因为改成 keyword-only 会破坏已有 JIT 模型。
9. **移除 AOTI fallback op 或随意加默认参数**：`torchgen/aoti/fallback_ops.py:9` 与 `torchgen/aoti/fallback_ops.py:12` 说明这会破坏已编译模型或 C shim，需要版本化与重新生成。
10. **把内部缓存当成公共格式**：Inductor 的 `OnDiskCache` 与系统缓存有内部版本号（`torch/_inductor/cache.py:249`、`torch/_inductor/codecache.py:362`），但这不等于承诺跨版本读取；不要用“缓存还在”证明公共 BC。
11. **把 `state_dict` 里的任意对象当作稳定 checkpoint**：`torch/nn/modules/module.py:899` 只保证 Tensor 的序列化 BC；自定义 extra state 要自己版本化。
12. **为了兼容旧格式而削弱安全边界**：`torch/REVIEW.md:3` 的 allowlist 规则优先级高于“让旧文件能读”；先确认威胁模型，再设计迁移。

## 动手练习

1. **给一个 Python 弃用写测试**：设计一个新旧 API 对，使旧路径发出 `FutureWarning` 且警告文字包含新 API 与移除目标，新路径在 `warnings.simplefilter("error")` 下不告警。说明 `stacklevel` 应设为多少以及如何验证警告位置。
2. **审查一个公共符号变更**：假设有人把 `torch._C` 中的新函数直接暴露到 `torch` 顶层。对照 `test/test_public_bindings.py:65` 和 `test/test_public_bindings.py:503`，写出三条 review 意见，并给出私有子模块或 allowlist 的替代方案。
3. **复现 legacy checkpoint 案例**：用 `_use_new_zipfile_serialization=False` 保存一个小 tensor，分别以 `weights_only=True/False` 加载；再用 `torch.save` 迁移，验证迁移后的 zip 文件在 `weights_only=True` 下可读。记录异常类型与迁移命令。
4. **写一份 C++ 弃用计划**：为一个虚函数写 `C10_DEPRECATED_MESSAGE`，说明为什么 override 可能不触发警告、是否需要 `TORCH_WARN_DEPRECATION`，并设计一个 `-Werror=deprecated-declarations` 编译测试。不要在 `/data/pytorch` 写文件，使用 `/tmp`。
5. **写迁移计划**：选择一个假设的默认行为变化（例如某个算子默认精度），用 22.10 的模板写一页计划。要求包含旧复现、影响面、替代 API、弃用窗口、测试证据和回滚方案。

## 本章重点整理

- 向后兼容（BC）是多层契约：Python 公共 API、行为/错误、C++/LibTorch ABI、序列化、export/TorchScript、算子 schema 与生成代码各有不同保护方式。
- 公共 API 边界由 `test_public_bindings.py` 等测试和 allowlist 共同约束；新增顶层符号不是无成本操作。
- BC-breaking 不是绝对禁止，但必须证明安全性、正确性或语义不可共存，并给出具体影响与可执行迁移路径。
- 弃用应经历“警告 → 迁移 → 移除”；警告要可见、指向调用者、包含替代 API、版本信息和迁移资料。
- Python 侧常见组合是 `FutureWarning` + `stacklevel=3` + docstring 警告 + 包装器签名保持；测试要同时检查旧 API 告警与新 API 不告警。
- C++ 侧使用 `C10_DEPRECATED`/`C10_DEPRECATED_MESSAGE`，注意 override、平台与 CUDA 限制；稳定 C ABI 有至少两年窗口与 `TORCH_TARGET_VERSION` 编译检查。
- 序列化与 `weights_only` 是安全边界；legacy checkpoint 案例展示了如何用明确异常、迁移步骤、负例测试和文档完成一次被接受的 BC-breaking。
- Review 时优先问：旧用户会看到什么？替代路径是什么？测试是否锁定契约？回滚是否可行？

## 自我检核

- [ ] 能区分 Python 公共 API、行为默认值、C++ ABI、checkpoint、export schema 与 AOTI fallback 的 BC 风险。
- [ ] 能解释为什么 `FutureWarning` 与 `stacklevel=3` 适合用户可见的 Python 弃用，并说明如何测试替代 API 无警告。
- [ ] 能说出 `C10_DEPRECATED_MESSAGE` 的编译期效果，以及为什么虚函数 override 可能需要运行时警告。
- [ ] 能解释稳定 C ABI 的两年窗口、`TORCH_ABI_VERSION` 与 `TORCH_TARGET_VERSION` 的关系。
- [ ] 能从 `torch/serialization.py:1646` 与 `torch/serialization.py:1652` 解释 legacy checkpoint 为什么在 `weights_only=True` 下被拒绝。
- [ ] 能写出包含影响面、迁移命令、测试证据、回滚方案的 BC-breaking 计划。
- [ ] 能对照 `torch/REVIEW.md:3` 说明为什么 `weights_only` allowlist 需要比普通 BC 更严格的 review。
- [ ] 知道本机可实测 Python/C++ 诊断与 checkpoint 行为；完整重编、CUDA/ROCm/NCCL 与内部 CI 仍需标 `guided`。

## 延伸阅读

- **[PyTorch CONTRIBUTING.md](/data/pytorch/CONTRIBUTING.md)**：读 `PR lifecycle`（第 136 行起）、`Pre-conditions`（第 193 行起）与 `AI-Assisted Development`（第 457 行起）；理解 BC 讨论为何发生在 PR 之前。
- **[PyTorch 的 PR 模板](/data/pytorch/.github/PULL_REQUEST_TEMPLATE.md)**：读 `Linked issue or supporting maintainer`、`BC-breaking?` 与 `Summary (human written only)`，对照真实 PR 如何写影响与迁移。
- **[PyTorch AI_POLICY.md](/data/pytorch/AI_POLICY.md)**：读第 29 行起的人类责任与完全自主 agent 限制；BC 判断需要可解释的人类责任链。
- **[`torch/_functorch/deprecated.py`](/data/pytorch/torch/_functorch/deprecated.py)**：读 `get_warning`、`warn_deprecated`、`setup_docs` 与 `vmap`；这是 Python 弃用包装的完整小样本。
- **[`test/test_public_bindings.py`](/data/pytorch/test/test_public_bindings.py)**：读 `test_no_new_bindings` 与 `test_correct_module_names`；理解公共 API 不是靠命名习惯维持，而是靠测试。
- **[PyTorch `torch/headeronly/util/Deprecated.h`](/data/pytorch/torch/headeronly/util/Deprecated.h)**：读 C++14、GCC、MSVC、CUDA 分支与 `C10_DEFINE_DEPRECATED_USING`；写跨平台弃用前先读它。
- **[PyTorch LibTorch stable ABI 说明](/data/pytorch/docs/source/notes/libtorch_stable_abi.md)**：重点读 `Stable C headers`（第 51 行起）与 `Versioning and Forward/Backward compatibility guarantees`（第 425 行起）。
- **[PyTorch 序列化说明](/data/pytorch/docs/source/notes/serialization.md)**：读 `Serialized file format for torch.save`（第 178 行起）与 `torch.load with weights_only=True`（第 257 行起）。
- **[PyTorch `torch/REVIEW.md`](/data/pytorch/torch/REVIEW.md)**：读 `weights_only allowlist`；这是安全相关 BC 变更的 review 清单。
- **[`torch/_export/serde/schema.py`](/data/pytorch/torch/_export/serde/schema.py)**：读占位说明与 `SCHEMA_VERSION`；理解实验性格式与版本检查可以同时存在。
- **[PyTorch BC policy wiki（源码树引用）](https://github.com/pytorch/pytorch/wiki/PyTorch's-Python-Frontend-Backward-and-Forward-Compatibility-Policy)**：用于核对 Python 前端 BC/FC 政策的官方定义；本课以本地源码与可复核测试为主要证据。

> 下一章把 BC 结论放回 PR 本身：一个变更如何用最小 diff、清晰描述和可验证测试，让维护者在几分钟内判断它值得 review。

→ [Ch 23 PR 形状、描述与 review](./23-pr-shape-description-and-review.md)
