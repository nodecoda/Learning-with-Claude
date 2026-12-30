# Ch 01 — 仓库地图与架构分层

> **目标**：把 22,251 个跟踪文件压缩成一张可用的分层地图：`c10` / `aten` / `torch` / `torchgen` / `functorch` / `test` / `tools` / `docs` / `.github` 各自负责什么、谁依赖谁、生成文件在哪里；并学会从 Python traceback、C++ 错误消息与 dispatch 表反查源码位置。
> **环境/基线**：源码树 `/data/pytorch`（`2.17.0a0`，HEAD `fd9446a5b80c`）；运行验证用 `.scratch/pytorch-env` 的 `torch 2.16.0+cpu`（wheel `git_version 3136e671b665`）；两者快照不同，所有 `file:line` 以源码树为准。
> **前置**：[Ch 00 环境、版本与证据基线](./00-environment-and-evidence-baseline.md)。

## 1.1 为什么维护者关心

刚进入 PyTorch 上游的人常问：“这个问题该在 `torch/` 还是 `aten/` 修？”层次判断错了，后面会连续踩坑：

- **改错层**：把该在 `native_functions.yaml` 或 generator 里补的注册信息，手写进生成的 C++ 文件；review 会直接指出“这是生成代码，源头在别处”。
- **绕错边界**：在 Python 前端加补丁，掩盖 ATen 层语义不一致；eager 对了，`torch.compile`、Meta 设备或另一个后端仍错。
- **找错 owner**：PR 放进错误目录，自动 triage 路由到错误模块；或者跨了多个 owner 却没在描述里说清楚。

维护者读仓库不是“背目录”，而是**先问控制流再问目录**：用户调用从 Python 进到 C++，经过 dispatcher 落到哪个 kernel？一个算子声明从 YAML 生成到哪些绑定？错误消息是 Python 抛的，还是 C++ 的 `TORCH_CHECK`？回答完这些，路径自然出现。

本章用三条线索建图：官方目录说明（`CONTRIBUTING.md:385-435`）、文件规模与 include 依赖方向、三个“从现象到源码”的真实案例。

## 1.2 先建立直觉

先看压缩后的依赖与生成关系。箭头 `-->` 表示“依赖/包含/由……生成”，不是严格的模块导入顺序：

```text
                         +------------------------------+
                         | torchgen/ (89 files)         |
                         | gen.py / model.py            |
                         | 读取 native_functions.yaml   |
                         +--------------+---------------+
                                        | emits at build time
                                        v
  +------------------+    +-------------+--------------+    +---------------------------+
  | torch/headeronly |<---| c10/ (452 files)           |<---| aten/ (2,864 files)       |
  | 与 LibTorch 解耦 |    | core/ util/                |    | src/ATen/core/            |
  +------------------+    +-------------+--------------+    | src/ATen/native/ (算子实现) |
                                        ^                  | src/ATen/native/cpu|cuda|...|
                                        |                  +-------------+-------------+
                                        | C++ 绑定/运行时                 | Tensor/Dispatcher
                              +---------+--------------------------------+----+
                              | torch/csrc/ (autograd, jit, api, distributed) |
                              | torch/*.py (Python 前端模块)                   |
                              +---------+-------------------------------------+
                                        ^
                                        | 测试与工具
          +--------------+  +-------------+  +-------------+  +-------------+
          | test/ (11k)  |  | tools/ (436)|  | docs/ (432) |  | .github/    |
          | 单测/C++测试 |  | 构建/生成/lint| | Sphinx 文档 |  | CI/模板/规则 |
          +--------------+  +-------------+  +-------------+  +-------------+

  +------------------+
  | functorch/ (83)  |  跨层：aten/src/ATen/functorch/ + torch/_functorch/ +
  | vmap/grad 变换   |  test/functorch/ + torch/csrc/functorch/
  +------------------+
```

读图要点：

- `torchgen/` 是构建期生成器，不在运行时库里；它读算子声明，产出 C++/Python 绑定代码。生成产物通常在 `build/` 或 `.gitignore` 忽略的目录。
- `c10/` 是底层核心；`aten/` 建立在它之上；`torch/csrc` 提供 autograd、JIT、分布式与 Python 绑定；`torch/*.py` 是 Python 前端。
- `torch/headeronly/` 是独立的小层，只含头文件、与 LibTorch 解耦；`c10` 有部分头文件向它迁移。
- `functorch` 不是单一目录：`vmap`/`grad` 代码分布在 ATen C++、`torch/_functorch` Python、`torch/csrc/functorch`，测试在 `test/functorch`。

## 1.3 主线：从官方地图到真实控制流

### 1.3.1 官方目录说明：先读 `CONTRIBUTING.md:385-435`

`CONTRIBUTING.md:385-435` 是权威入口（下面行号均已核对）：

- `CONTRIBUTING.md:387-392`：`c10` 是“core library files that work everywhere, both server and mobile”，面向必要功能与 binary size；文档说直接用它“会缺很多功能”。
- `CONTRIBUTING.md:393-418`：`aten` 是 C++ 张量库（不含 autograd）；`aten/src/ATen/core` 正向顶层 `c10` 迁移；`aten/src/ATen/native` 是新算子实现的位置；`native/cpu` 是带处理器指令（如 AVX）的实现，`native/cuda`、`mps`、`sparse`、`mkl`、`mkldnn`、`cudnn`、`quantized` 按后端/库拆分。
- `CONTRIBUTING.md:419-431`：`torch/` 是库本体；除 `torch/csrc` 外是 Python 前端；`torch/csrc` 混合 Python 绑定（约定 `python_` 前缀）与 C++ 重活，其下 `jit`、`autograd`、`api`、`distributed` 分别对应 TorchScript、反向自动微分、C++ 前端与分布式。
- `CONTRIBUTING.md:432-434`：`tools/` 是构建/代码生成脚本；`torchgen` 从算子定义（通常在 `native_functions.yaml`）生成低层 C++/Python 绑定。
- `CONTRIBUTING.md:435-451`：`test/` 是 Python 单测，含 `test/cpp`、`test/expect`、`test/onnx` 等。

提醒：文档列表不是全貌，没有逐一展开 `functorch/`、`docs/`、`.github/`、`.ci/`、`torch/headeronly/`；这些要结合仓库统计和实际文件补全。

### 1.3.2 实际规模：22,251 个文件都分布在哪里

总量（Ch 00 实测）：22,251 个跟踪文件，Python 5,064、C++ 5,216、Markdown 538。顶层目录计数（实验 A 实测）：

```text
c10           452
aten         2864
torch        5116
torchgen       89
functorch      83
test        11163
tools         436
docs          432
.github       350
.ci           207
```

几个重要观察：

1. **`test/` 最大**（11,163，接近总量一半）：单测、`test/expect` 期望输出、`test/dynamo`、`test/distributed`、`test/export`、`test/functorch`、`test/cpp` 等都在这里，但它不是一个平面。
2. **`torch/` 比 `aten/` 文件更多**（5,116 对 2,864），因为 Python 前端、`torch/csrc`、`_dynamo`、`_inductor`、`distributed`、`testing` 都在里面；只看目录大小猜“核心在哪”会失真。
3. **`torchgen/` 只有 89 个文件，影响面却很大**：它把 3,129 个 `native_functions.yaml` 条目（Ch 03 实测）变成 ATen/autograd/Python 绑定；`functorch/`（83）则跨多层，`.github/`（350，实测 166 workflow、28 action）与 `.ci/`（207）直接决定 triage 与 CI。

### 1.3.3 依赖方向：用 include 证据检查，而不是凭印象

用 `rg -l '#include <...>'` 统计跨目录头文件包含（命令与输出见实验 B）：

```text
ATen<-c10: 1
c10<-aten: 1154
ATen<-torch/csrc: 543
torch<-c10: 52
```

解读：

- `aten` 大量包含 `c10`（1154 个文件），而 `c10` 只有 1 个文件包含 `ATen`，符合“`c10` 在下、`aten` 在上”；`torch/csrc` 包含 `ATen`（543 个文件），符合“Python/C++ 前端在下层运行时之上”。
- `c10<-aten: 1` 不是 0：`c10/util/Half.h:7` 在 AVX2/AVX512 且非 Apple 时包含 `ATen/cpu/vec/vec_half.h`，开头注释说明这是保留 `Half` 迁移到 `torch/headeronly` 之前的 BC API。架构原则有**带注释的兼容例外**。
- `torch<-c10: 52` 包含 `#include <torch/headeronly/...>`（如 `c10/util/Half.h:1`、`c10/util/bits.h:1`）；这是 header-only 迁移，不是依赖高层 `torch` 运行时。`torch/headeronly/README.md:1-7` 说明它与 LibTorch 解耦的两种头文件类型。
- 统计只是导航：判断具体文件依赖，要读 include、CMake target 与注释；构建分层见 `CMakeLists.txt:24-33`。

各目录角色：

| 目录 | 主要角色 | 维护者视角 |
|---|---|---|
| `torch/headeronly/` | 与 LibTorch 解耦的头文件 API | 改动牵涉 ABI/多平台；先读 `torch/headeronly/README.md:1-7` |
| `c10/` | 跨 server/mobile 核心库：`TensorImpl`、`StorageImpl`、`DispatchKeySet` 等 | 二进制大小敏感；依赖要少，例外要有注释 |
| `aten/` | C++ 张量库（无 autograd）与算子实现/dispatcher | 新算子与后端 kernel 主入口 |
| `torch/` | Python 前端 + `torch/csrc`（autograd/JIT/前端/分布式） | PR 形状与 owner 差异大 |
| `torchgen/` | 从 YAML 生成 C++/Python 绑定与声明 | 改生成逻辑影响全部算子；Ch 04 展开 |
| `functorch/` | vmap/grad 可组合变换与兼容入口 | 跨 ATen/Python/C++ 多层 |
| `test/` | Python/C++ 单测、期望输出、子系统测试 | 测试入口与 `test/REVIEW.md` 规则关键 |
| `tools/` | 构建、代码生成、lint、测试统计脚本 | 很多脚本被 CMake/CI 直接调用 |
| `docs/` / `.github/` / `.ci/` | Sphinx 文档、模板/labels/merge rules/workflows、CI 脚本 | doc build、PR 规则与测试 shard 的源头（Ch 02/21/23） |

`functorch` 值得单独展开：`OWNERSHIP.yaml:208-218` 把它作为一个 ownership 组，路径跨 `/aten/src/ATen/functorch/`、`/functorch/`、`/test/functorch/`、`/torch/_functorch/`、`/torch/csrc/functorch/`。`vmap`/`grad` 问题往往同时涉及 ATen 批处理规则、`torch/_functorch` transform、`torch/csrc/functorch` plumbing 与 `test/functorch` 回归测试；读子系统时优先找这种“ownership 组跨路径”的定义。

### 1.3.4 源码、模板与生成产物：先分清哪份能改

看到一段 C++ 注册代码，先问：“这是手写源码，还是生成物？”仓库里有明确痕迹：

- `.gitignore:80` 忽略 `torch/csrc/autograd/generated/*`；
- `.gitignore:86` 忽略 `torch/testing/_internal/generated/annotated_fn_args.py`；
- `.gitignore:247` 忽略 `build/`；
- `torch/testing/_internal/generated/__init__.py` 是版本控制里保留的占位文件（实测 `git ls-files torch/testing/_internal/generated` 只返回它）。

`CMakeLists.txt:24-33` 总结构建流水线：`cmake/Codegen.cmake` 让 torchgen 读取 `native_functions.yaml`，生成 ATen 算子头文件与源文件；`tools/setup_helpers/generate_code.py` 生成 autograd 与 Python 绑定；`.pyi` stub 在后段生成。

修改规则：算子声明/变体/dispatch/tag 改 `aten/src/ATen/native/native_functions.yaml` 或 generator（Ch 04/05）；算子实现改 `aten/src/ATen/native/` 下 `.cpp`/`.cu`/`.mm` 或 `native/cpu/` 向量化 kernel；autograd 规则改 `tools/autograd/` 下 `derivatives.yaml` 与生成逻辑，不手改 `torch/csrc/autograd/generated/`；Python 前端改 `torch/`，C++ 绑定/前端改 `torch/csrc/`；测试改 `test/`，文档改 `docs/source/` 与 docstring。

这不是风格建议，而是 review 的基本判断：diff 里出现生成文件，reviewer 第一反应就是“源头改了吗？生成器/模板改了吗？”

### 1.3.5 从 traceback 反查源码：三个真实案例

#### 案例 A：Python traceback 指向 wheel，如何映射到源码树

在课程 venv 执行最小复现：

```bash
.scratch/pytorch-env/bin/python - <<'PY'
import traceback, torch
try:
    torch.load("/tmp/definitely_missing_checkpoint.pt")
except Exception:
    traceback.print_exc()
PY
```

实测输出（2026-12-30）：

```text
Traceback (most recent call last):
  File "<stdin>", line 3, in <module>
  File "/data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/serialization.py", line 1569, in load
    with _open_file_like(f, "rb") as opened_file:
         ~~~~~~~~~~~~~~~^^^^^^^^^
  File "/data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/serialization.py", line 796, in _open_file_like
    return _open_file(name_or_buffer, mode)
  File "/data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/serialization.py", line 777, in __init__
    super().__init__(open(name, mode))  # noqa: SIM115
                     ~~~~^^^^^^^^^^^^
FileNotFoundError: [Errno 2] No such file or directory: '/tmp/definitely_missing_checkpoint.pt'
```

定位步骤：

1. 从 traceback 取相对模块路径：去掉 `.../site-packages/` 前缀，得到 `torch/serialization.py`。
2. 在源码树里搜入口函数，而不是直接相信行号：

   ```bash
   rg -n '^def load\(' /data/pytorch/torch/serialization.py
   nl -ba /data/pytorch/torch/serialization.py | sed -n '1565,1572p'
   ```

   实测：`def load(` 在 `torch/serialization.py:1317`；源码第 1569 行正是 `with _open_file_like(f, "rb") as opened_file:`，与 wheel traceback 第 1569 行对齐。
3. 但不要把一次对齐推广成规律。wheel 是 2.16.0，源码是 2.17.0a0；插入/删除会让行号偏移。可靠顺序是：**函数/语句搜索 → 读上下文 → 记录源码行号**，traceback 行号仅作线索。
4. traceback 从上到下是“调用者 → 被调用者”；`FileNotFoundError` 是最底层异常，`load` 与 `_open_file_like` 是调用链上层。

#### 案例 B：C++ dispatch 表里的路径不在本地，但能追到源文件

命令（只取关键注册；完整 dump 共 17 行，另有 MkldnnCPU、Tracer、FuncTorchBatched、Sparse*/Nested* 等）：

```bash
.scratch/pytorch-env/bin/python -c "import torch; print(torch._C._dispatch_dump('aten::relu'))" | grep -E '^(name|schema|CPU:|Meta:|Autograd)'
```

实测输出：

```text
name: aten::relu
schema: aten::relu(Tensor self) -> Tensor
CPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCPU_2.cpp:3943 :: (Tensor _0) -> Tensor _0 [ boxed unboxed ]
Meta: registered at /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/_meta_registrations.py:61 :: (none) [ boxed ]
Autograd[alias]: registered at /__w/pytorch/pytorch/torch/csrc/autograd/generated/VariableType_4.cpp:9640 :: (Tensor _0) -> Tensor _0 [ boxed unboxed ]
```

先把三类路径分开：

1. **构建机路径 `/__w/pytorch/pytorch/build/...`**：CI 构建 wheel 时生成代码的路径，不在本机 `/data/pytorch` 里，不要搜 `/__w/pytorch`；它来自 torchgen 生成的 `RegisterCPU_*.cpp`/`RegisterSchema.cpp`。
2. **wheel 内 Python 路径** `.../site-packages/torch/_meta_registrations.py`（注册行号 61）：源码树对应 `torch/_meta_registrations.py`，行号需按源码快照重新核对。
3. **构建机里的源码路径 `/__w/pytorch/pytorch/aten/...` 与 `torch/csrc/...`**：去掉构建前缀就是仓库相对路径；`torch/csrc/autograd/generated/VariableType_4.cpp` 仍可能是生成文件，要对照 `.gitignore`。

从 `CPU` 注册回到源头：

```bash
cd /data/pytorch
nl -ba aten/src/ATen/native/native_functions.yaml | sed -n '5100,5112p'
nl -ba aten/src/ATen/native/Activation.cpp | sed -n '518,521p'
```

实测源码：

```yaml
5100	- func: relu(Tensor self) -> Tensor
5101	  device_check: NoCheck   # TensorIterator
5102	  variants: function, method
5103	  dispatch:
5104	    CPU, CUDA, MPS, XPU: relu
5105	    MTIA: relu_mtia
5106	    MkldnnCPU: mkldnn_relu
5107	    QuantizedCPU: relu_quantized_cpu
5108	    QuantizedCUDA: relu_quantized_cuda
5109	    NestedTensorCPU, NestedTensorHPU, NestedTensorCUDA, NestedTensorXPU: NestedTensor_relu
5110	    SparseCPU, SparseCUDA, SparseMPS, SparseXPU: relu_sparse
5111	    SparseCsrCPU, SparseCsrCUDA, SparseCsrMeta, SparseCsrXPU: relu_sparse_csr
5112	  tags: [core, pointwise]
```

```cpp
518	Tensor relu(const Tensor & self) {
519	  TORCH_CHECK_NOT_IMPLEMENTED(self.scalar_type() != at::kBool, "Boolean inputs not supported for relu");
520	  return at::clamp_min(self, 0);
521	}
```

路径闭合：`aten/src/ATen/native/native_functions.yaml:5100-5112` 声明 schema/variants/dispatch；torchgen 生成 `RegisterCPU_*.cpp` 注册（构建产物）；手写实现是 `aten/src/ATen/native/Activation.cpp:518` 的 `Tensor relu`，它再调用 `at::clamp_min(self, 0)` 走一次 dispatcher（Ch 05/06 展开）。C++ dispatch 入口在 `aten/src/ATen/core/dispatch/Dispatcher.h:72`，`findSchemaOrThrow` 在 `aten/src/ATen/core/dispatch/Dispatcher.cpp:151`，dispatch key 集合在 `c10/core/DispatchKeySet.h:167`。

#### 案例 C：没有 Python traceback 的 C++ 错误，怎么找源码？

```bash
.scratch/pytorch-env/bin/python - <<'PY'
import torch
import torch.nn.functional as F
F.linear(torch.randn(2, 3), torch.randn(4, 5))
PY
```

实测输出：

```text
Traceback (most recent call last):
  File "<stdin>", line 3, in <module>
RuntimeError: mm: mat1 and mat2 shapes cannot be multiplied (2x3 and 5x4)
```

traceback 没有 `torch` 的 Python 帧。原因：`torch/nn/functional.py:2450-2451` 把 `linear` 绑定到 C++ `torch._C._nn.linear`（`linear = _add_docstr(torch._C._nn.linear, ...)`）。所以要用错误消息搜索源码：

```bash
cd /data/pytorch
rg -n 'shapes cannot be multiplied' aten/src/ATen/native | head -10
rg -n 'check_mm_shapes' aten/src/ATen/native | head -10
```

落点：

- `aten/src/ATen/native/LinearAlgebraUtils.h:32` 定义 `check_mm_shapes`；`aten/src/ATen/native/LinearAlgebraUtils.h:48-59` 在维度不匹配时 `TORCH_CHECK` 拼接 `mat1 and mat2 shapes cannot be multiplied`。
- `aten/src/ATen/native/LinearAlgebra.cpp:200-204` 的 `TORCH_META_FUNC(mm)` 调用 `native::check_mm_shapes(self, mat2, "mm")`，这就是输出里 `mm:` 前缀的来源。
- 注意同一消息也出现在 `aten/src/ATen/native/sparse/cuda/SparseMatMul.cu:65` 等后端；先确定算子/后端，再引用具体行号。

教训：先判断错误来自 Python 还是 C++。Python traceback 给文件和行；C++ `TORCH_CHECK` 往往只给消息，要靠消息片段、算子名、dispatch 表与 `rg` 在 `aten` 定位。两种方式都要落到 `/data/pytorch` 的 `file:line`。

### 1.3.6 把定位结果落到 owner、测试与文档

定位源码后，还要回答“改动属于谁、测试放哪、文档改不改”：`OWNERSHIP.yaml:208-218` 定义 `functorch` 组与跨路径，`:123` 把 `module: vmap` 挂到父标签 `module: functorch`，`:248` 为 `torch/_functorch/aot_autograd.py` 指定 owner；Python/子系统单测在 `test/`，C++ 单测在 `test/cpp`（`CONTRIBUTING.md:599-615`），测试类重构与 `hw_classification` 见 `test/REVIEW.md:1-27`；文档在 `docs/source/` 与 docstring，格式规则从 `CONTRIBUTING.md:735` 开始。review 建议时同时给出源码层、生成关系（是否改 YAML/模板）、测试入口与 owner 路径。

## 1.4 源码落点

| 锚点 | 内容 | 作用 |
|---|---|---|
| `CONTRIBUTING.md:385-435` | 官方代码库结构 | 目录角色第一手依据 |
| `CONTRIBUTING.md:419-434` | `torch`/`torch/csrc`、`tools`、`torchgen`、`test` | 前端、生成与测试边界 |
| `torch/headeronly/README.md:1-7` | header-only 与 LibTorch 解耦 | 解释 `c10` 的 `torch/headeronly` include |
| `c10/util/Half.h:1` | 包含 `torch/headeronly/util/Half.h` | 迁移方向 |
| `c10/util/Half.h:7` | 条件包含 `ATen/cpu/vec/vec_half.h` | `c10<-aten` 唯一例外的证据 |
| `aten/src/ATen/native/native_functions.yaml:5100-5112` | `relu` schema/variants/dispatch | YAML 到 kernel 的源头 |
| `aten/src/ATen/native/Activation.cpp:518-521` | `Tensor relu(const Tensor&)` | 手写实现与二次 dispatch |
| `aten/src/ATen/native/LinearAlgebraUtils.h:32` | `check_mm_shapes` 定义 | C++ 形状错误消息来源 |
| `aten/src/ATen/native/LinearAlgebraUtils.h:48-59` | `mat1 and mat2 shapes cannot be multiplied` | 无 traceback 错误的定位演示 |
| `aten/src/ATen/native/LinearAlgebra.cpp:200-204` | `TORCH_META_FUNC(mm)` 调用 `check_mm_shapes(..., "mm")` | 解释 `mm:` 前缀 |
| `torch/nn/functional.py:2450-2451` | `linear` 绑定到 `torch._C._nn.linear` | 解释为什么没有 Python 栈帧 |
| `aten/src/ATen/core/dispatch/Dispatcher.h:72` | `Dispatcher` 类 | C++ dispatch 总入口 |
| `torchgen/gen.py:262` | `parse_native_yaml` | YAML 解析入口 |
| `torch/serialization.py:1317` | `def load(` | traceback 映射源码入口 |
| `torch/serialization.py:1569` | `_open_file_like` 调用点 | wheel 与源码行号对照点 |
| `.gitignore:80` | 忽略 `torch/csrc/autograd/generated/*` | 生成文件边界 |
| `.gitignore:86` | 忽略 `annotated_fn_args.py` | 测试生成辅助边界 |
| `.gitignore:247` | 忽略 `build/` | 构建目录边界 |
| `OWNERSHIP.yaml:208-218` | `functorch` ownership 组及跨路径 | 子系统跨层证据 |
| `OWNERSHIP.yaml:123` | `module: vmap` → `module: functorch` | 标签树路由示例 |
| `test/REVIEW.md:1-27` | 测试重构规则与 `hw_classification` | 测试落点规则 |

## 1.5 可跑实验

以下均在 `/data/Learning-with-Claude` 或只读 `/data/pytorch` 执行，输出为 2026-12-30 实测。案例 A/B/C 的命令与输出在 1.3.5 已给出，这里不再重复。

### 实验 A：顶层目录文件计数

```bash
cd /data/pytorch
for d in c10 aten torch torchgen functorch test tools docs .github .ci; do
  printf "%-10s %6s\n" "$d" "$(git ls-files "$d" | wc -l)"
done
```

实测输出：

```text
c10           452
aten         2864
torch        5116
torchgen       89
functorch      83
test        11163
tools         436
docs          432
.github       350
.ci           207
```

### 实验 B：跨目录 include 方向

```bash
cd /data/pytorch
echo -n "ATen<-c10: "; rg -l '#include <ATen/' c10 | wc -l
echo -n "c10<-aten: "; rg -l '#include <c10/' aten | wc -l
echo -n "ATen<-torch/csrc: "; rg -l '#include <ATen/' torch/csrc | wc -l
echo -n "torch<-c10: "; rg -l '#include <torch/' c10 | wc -l
```

实测输出：

```text
ATen<-c10: 1
c10<-aten: 1154
ATen<-torch/csrc: 543
torch<-c10: 52
```

进一步查看例外与迁移点（输出末尾三行是 `rg` 排序后的前三个文件）：

```bash
cd /data/pytorch
nl -ba c10/util/Half.h | sed -n '1,8p'
rg -l '#include <torch/' c10 | sort | head -3
```

实测输出：

```text
     1	#include <torch/headeronly/util/Half.h>
     2	
     3	// need to keep the following for BC because the APIs in here were exposed
     4	// before migrating Half to torch/headeronly
     5	#if (defined(CPU_CAPABILITY_AVX2) || defined(CPU_CAPABILITY_AVX512)) && \
     6	    !defined(__APPLE__)
     7	#include <ATen/cpu/vec/vec_half.h>
     8	#endif
c10/core/DeviceType.h
c10/core/DynamicCast.h
c10/core/Layout.h
```

（`def load` 在 `torch/serialization.py:1317`、`_legacy_load` 在 `torch/serialization.py:1646`；完整 traceback 与源码核对见 1.3.5 案例 A。）

（YAML 与 `Activation.cpp` 并排查看的输出见 1.3.5 案例 B；本节实验 A/B 与 1.3.5 的 A/B/C 已覆盖全部可跑输出。）

## 1.6 Review / 贡献视角

看一个“位置看起来不太对”的 PR，按顺序问：

1. **改动落在哪一层？** 算子行为是否该先改 `native_functions.yaml` / `aten/src/ATen/native/`？Python 推导是否该放 `torch/` 前端？
2. **有没有改生成源头？** diff 里出现 `torch/csrc/autograd/generated/*`、`build/...`、`Register*.cpp` 时，问 YAML/模板/生成器是否改了；生成文件不应手改。
3. **跨层一致性如何保证？** 改 `relu` 的 CPU 实现，Meta、其他后端（CUDA/MPS/XPU）与 `torch.compile` 语义是否一致？测试是否覆盖设备泛化（`test/REVIEW.md:1-27`）？
4. **schema/dispatch key 有没有变化？** 任何 `native_functions.yaml` 改动都可能影响所有后端与绑定生成，需要过 `NATIVEFUNCTIONS` lint（Ch 03/21）并检查 BC（Ch 22）。
5. **owner 路由对不对？** 查 `OWNERSHIP.yaml` 的路径组与标签树；跨路径子系统（如 functorch）是否需要多位 reviewer。
6. **测试入口对不对？** Python 还是 C++ 测试？是否要新增文件、更新 `test/expect`、按 `test/REVIEW.md` 标 `hw_classification`？

一句话自检：改的是手写源码而非生成产物；说得出所属层；查过 `OWNERSHIP.yaml` 路由；给了 `test/` 回归测试命令，并标明 wheel/源码构建与 `guided` 边界。

## 1.7 踩雷集锦

1. **错误直觉：源码树和 wheel 是同一份代码，traceback 行号可直接引用。**
   正确认识：wheel 是 `2.16.0+cpu`、`git_version 3136e671b665`；源码是 `2.17.0a0`、HEAD `fd9446a5b80c`。traceback 是 wheel 路径；要映射到源码模块并重新核对行号。

2. **错误直觉：`c10` 完全不依赖其他目录，include 统计必须为 0。**
   正确认识：`c10` 依赖 `torch/headeronly`（52 个文件包含 `<torch/headeronly/...>`），并有带 BC 注释的 `ATen/cpu/vec/vec_half.h` 条件包含（`c10/util/Half.h:7`）。

3. **错误直觉：dispatch dump 出现 `/__w/pytorch/pytorch/build/...`，说明本机源码缺文件。**
   正确认识：那是构建机生成路径。应从 `native_functions.yaml`、`aten/src/ATen/native/` 与 `torchgen/gen.py` / `cmake/Codegen.cmake` 找源头。

4. **错误直觉：`F.linear` 没有 Python traceback，所以无法定位源码。**
   正确认识：`torch/nn/functional.py:2450-2451` 绑定了 `torch._C._nn.linear`；用错误消息找到 `aten/src/ATen/native/LinearAlgebraUtils.h:48-59`，再找调用点 `aten/src/ATen/native/LinearAlgebra.cpp:200-204`。

5. **错误直觉：`functorch` 只是 `functorch/` 一个目录；同一错误消息只对应一个源码位置。**
   正确认识：`OWNERSHIP.yaml:208-218` 显示 `functorch` 跨 `aten/src/ATen/functorch/`、`functorch/`、`torch/_functorch/`、`torch/csrc/functorch/`、`test/functorch/`；`mat1 and mat2 shapes cannot be multiplied` 也在 `aten/src/ATen/native/LinearAlgebraUtils.h:51` 与 `aten/src/ATen/native/sparse/cuda/SparseMatMul.cu:65` 等多处存在，要先确定算子/后端再引用行号。

## 1.8 进阶层

### 用 90 天提交统计校准“哪里在发生工作”

`.scratch/pytorch_maintainer_outputs/01_repo_stats.txt`（由 `code/01_probe_repo_stats.py` 统计本地 `/data/pytorch` 最近 90 天非 merge 提交）给出：

```text
commits: 4842
avg_files: 4.8
median_files: 2.0
median_changed_lines: 68.0
small_files_le_3_lines_le_80: 2267 (46.8%)
one_file_commits: 1210 (25.0%)
top_subject_prefixes:
  dynamo                   463
  inductor                 359
  ROCm                     290
  Testcase Refactoring     231
  MPS                      191
  Inductor                 145
  CI                       100
  Test                     90
  CPP FakeTensor           89
  c10d                     80
  xpu                      74
  CUDA                     72
```

与地图对应：

- `dynamo`/`inductor` 对应 `torch/_dynamo/`、`torch/_inductor/`、`torch/_functorch/` 编译栈；最活跃不等于适合新手，改动常跨 `aten` 与 `torchgen`。
- `ROCm`/`MPS`/`CUDA`/`xpu` 对应 `aten/src/ATen/native/{mps,cuda}` 与后端注册；本机无 GPU，验证要标 `guided`。
- `Testcase Refactoring`/`Test` 对应 `test/` 重构与 `test/REVIEW.md` 规则；适合理解测试框架。
- `c10d` 对应 `torch/distributed/` 及相关进程组代码；CPU 可用 Gloo 实测（Ch 18）。

这些统计来自本地 git，不是 GitHub issue/PR 快照；引用时说明窗口（最近 90 天、非 merge）。

## 动手练习

目标：选一个本机能跑的现象，完成“现象 → 源码 → 分层 → owner → 测试位置”的定位档案。

1. 在 `/data/pytorch` 运行实验 A 与 B，记录顶层目录计数与四个 include 方向数字。
2. 选案例 A（`torch.load` 缺文件）或案例 C（`F.linear` 形状不匹配），写出完整命令与真实输出。
3. 案例 A 用 `rg -n '^def load\('` 与 `nl -ba` 找定义/调用点；案例 C 用 `rg -n 'shapes cannot be multiplied'` 与 `check_mm_shapes` 找调用链。
4. 在 `OWNERSHIP.yaml` 找对应路径的 ownership 组（用 `rg -n '/torch/serialization.py|/torch/nn/functional.py|/aten/src/ATen/native/' OWNERSHIP.yaml`；若没有精确规则，解释 fallback，不编造 owner）。
5. 写 8–12 行定位档案，说明改动属于哪一层、是否涉及生成文件（对照 `.gitignore:80/86/247` 与 `CMakeLists.txt:24-33`），每条结论标“实测 / 源码依据”，并列出至少一个 `guided` 验证点。

验收标准：所有 `file:line` 在 `/data/pytorch` 核实；至少一条 wheel 运行输出与一条源码锚点；能区分 traceback 的 wheel 路径与源码路径；没有对 `/data/pytorch` 或 GitHub 做写操作。

## 本章重点整理

- 官方地图入口是 `CONTRIBUTING.md:385-435`：`c10` 底层核心、`aten` C++ 张量库与算子实现、`torch` Python 前端与 `torch/csrc`、`tools`/`torchgen` 生成、`test` 单测与 C++ 测试。
- 源码快照 22,251 个跟踪文件：`test/` 最大（11,163），`torch/` 5,116，`aten/` 2,864；`torchgen/` 89 但生成影响面广，`functorch/` 83 却跨多层。
- 依赖方向用 include 统计辅助：`aten` 大量包含 `c10`，`torch/csrc` 包含 `ATen`，`c10` 包含 `torch/headeronly` 且有注释的 BC 例外（`c10/util/Half.h:1,7`）。
- 生成文件不在源码树：`build/`、`torch/csrc/autograd/generated/*`、`annotated_fn_args.py` 被 `.gitignore` 忽略；改动回到 YAML、模板或生成器。
- 从 Python traceback 定位：取相对模块路径 → `rg` 找函数/语句 → 核对源码行号；traceback 行号只是线索。
- 从 C++ 错误定位：先判断是否有 Python 帧；无帧时用 `rg` 搜 `TORCH_CHECK` 消息与调用点（`aten/src/ATen/native/LinearAlgebraUtils.h:48-59` + `aten/src/ATen/native/LinearAlgebra.cpp:200-204`）；dispatch dump 的 `/__w/pytorch/pytorch/build/...` 是生成代码，回到 YAML 与 `aten/src/ATen/native/`。
- 改动落点同时说明层、owner（`OWNERSHIP.yaml`）、测试（`test/`、`test/REVIEW.md`）与是否需要重生成。

## 自我检核

- [ ] 我能按 `CONTRIBUTING.md:385-435` 说出 `c10`、`aten`、`torch`、`tools`、`torchgen`、`test` 的职责。
- [ ] 我能用目录计数解释为什么 `test/` 不是“小目录”，以及 `torchgen/` 为什么不能按文件数低估。
- [ ] 我能给出至少两条 include 证据说明 `c10`/`aten`/`torch/csrc`/`torch/headeronly` 的依赖方向，并解释 `c10/util/Half.h:7`。
- [ ] 我能把 Python traceback 与 `torch._C._dispatch_dump('aten::relu')` 分别映射到源码，并说明 `/__w/pytorch/pytorch/build/...` 路径的含义。
- [ ] 我能解释为什么 `F.linear` 形状错误没有 Python traceback，并找到 `aten/src/ATen/native/LinearAlgebraUtils.h:48-59` 与 `aten/src/ATen/native/LinearAlgebra.cpp:200-204`。
- [ ] 我能说明 `functorch` 为什么是跨层子系统，并引用 `OWNERSHIP.yaml:208-218`；知道哪些生成文件被 `.gitignore` 忽略。

## 延伸阅读

- **[PyTorch `CONTRIBUTING.md:385-435`](/data/pytorch/CONTRIBUTING.md)**：官方代码库结构；先读每个目录第一句，再对照本章计数与 include 证据，理解“文档地图”与“真实仓库”的差异。
- **[PyTorch `torch/headeronly/README.md:1-7`](/data/pytorch/torch/headeronly/README.md)**：解释 `torch::headeronly` 与 LibTorch 解耦的两种头文件类型；读完能理解为什么 `c10` 包含 `<torch/headeronly/...>`。
- **[PyTorch `aten/src/README.md`](/data/pytorch/aten/src/README.md)**：读 ATen 历史与引用计数规则；理解 `aten/` 为什么既含现代 `ATen/` 又保留旧命名。
- **[PyTorch `torch/csrc/README.md`](/data/pytorch/torch/csrc/README.md)**：读 C++ 绑定与 `torch/csrc` 组织方式；与本章 `torch`/`torch/csrc` 边界直接相关。
- **[PyTorch `tools/README.md`](/data/pytorch/tools/README.md)**：读构建期脚本、autograd 生成与 `setup_helpers` 分工；为 Ch 03 的 codegen 入口铺垫。
- **[Edward Yang — Let's talk about the PyTorch dispatcher](http://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/)**：读 dispatch key 与注册模型的历史解释；与本章 `aten/src/ATen/core/dispatch/Dispatcher.h:72`、`c10/core/DispatchKeySet.h:167` 及 Ch 06 相互印证。

→ [Ch 02 Issue/PR 生命周期与维护者协议](./02-issue-pr-lifecycle-and-maintainer-protocol.md)
