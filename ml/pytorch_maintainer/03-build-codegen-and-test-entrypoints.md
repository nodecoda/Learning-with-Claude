# Ch 03 — 构建、代码生成与测试入口

> **目标**：知道一次 PyTorch 改动的四类入口：editable install / `spin`、CMake 与 torchgen 代码生成、Python/C++ 测试运行器、lint / CI 检查；分清哪些在本机能实测，哪些必须标 `guided`。读完后，你能从一个 YAML/`.cpp`/`.py` 改动推到“需要重建什么、跑哪条测试、过哪个 lint”。
> **环境/基线**：源码树 `/data/pytorch`（`2.17.0a0`，HEAD `fd9446a5b80c`）只读；运行环境 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665`）。本机没有 `/data/pytorch/build`，`spin` 与 `lintrunner` 未安装，venv 缺 `expecttest`；凡是完整重编、跑源码测试套件、CUDA/分布式 CI，都标 `guided`。
> **前置**：[Ch 00 环境、版本与证据基线](./00-environment-and-evidence-baseline.md)、[Ch 01 仓库地图与架构分层](./01-repo-map-and-architecture.md)、[Ch 02 Issue/PR 生命周期与维护者协议](./02-issue-pr-lifecycle-and-maintainer-protocol.md)。

## 3.1 为什么维护者关心

在 PyTorch 上游，一个改动通常不是“改一个文件就结束”。你改了 `aten/src/ATen/native/native_functions.yaml`，生成代码会变；你改了 C++ kernel，需要重编；你改了 Python 模块，editable install 可能免重装，但 wheel 不会自动更新；你加了测试，要选 `test/run_test.py` 还是 `pytest`；你写完了，还要过 `lintrunner` 与 CI shard。

维护者 review 时最常问的三个“工程问题”都来自本章：

- **“这个改动用重新生成吗？”** 如果 diff 改了 YAML/template/generator，却没看到对应的生成影响说明，reviewer 会追问；如果 diff 出现 `build/` 或 `generated/` 文件，更会直接指出“生成物不该提交”。
- **“你在哪一层验证的？”** 只跑 wheel 2.16 的 Python 测试，不能证明 2.17 源码构建的新 C++ kernel 正确；在本地 `pytest` 通过，也不等于 CI 的 `run_test.py --shard` 通过。
- **“为什么 lint / test / build 在这里失败？”** 很多“失败”其实是入口或依赖问题：缺 `expecttest`、`spin` 未安装、没有 `build/`、在仓库根目录运行而 CI 在 `test/` 目录运行。先定位入口，再谈代码。

本章把这些入口拆开，用本机可跑的两组探测输出（`02_native_functions.txt` 与 `08_test_infra.txt`）证明输入与测试框架长什么样，再把不能跑的步骤明确标 `guided`。

## 3.2 先建立直觉

先把“源码改动 → 构建/生成 → 运行/测试”画成一条链：

```text
手写源码 / 声明
  aten/src/ATen/native/native_functions.yaml + tags.yaml
  aten/src/ATen/templates/*, torchgen/*.py, tools/autograd/*
        |
        |  cmake/Codegen.cmake -> python -m torchgen.gen
        |  tools/setup_helpers/generate_code.py -> autograd / pybindings
        v
生成代码（不在 git 跟踪里）
  build/aten/src/ATen/Register*.cpp / Functions.h / ...
  torch/csrc/autograd/generated/*, torch/testing/_internal/generated/annotated_fn_args.py
        |
        |  CMake + Ninja（CMakeLists.txt:24-33）
        v
编译与安装
  c10 -> torch_cpu -> torch_python / libtorch
  editable install: build/install/<wheel tag>/ + import hook（Python 重定向到源码树）
        |
        v
运行与验证
  python test/run_test.py [--shard i n] / spin test --ci
  pytest test/... -k ...
  ./build/bin/<cpp_test> --gtest_filter=...
  spin lint / lintrunner / spin quicklint
```

两条入口容易混淆：

- **构建/生成入口**在 CMake 与 `torchgen`，控制“哪些文件会被生成、哪些库会被编译”。
- **测试/检查入口**在 `test/run_test.py`、`pytest`、C++ gtest 二进制与 lintrunner，控制“以什么粒度、什么分片、什么环境运行”。

本章的实测只覆盖“能读/能解析/能启动到什么程度”：`torchgen` 能解析 `native_functions.yaml`（3,129 个算子），测试框架的入口类/函数能用 AST 定位，`pytest` 可用；完整编译与跑源码测试套件因缺 `build/`、`expecttest`、工具链条件，按 `guided` 处理。

## 3.3 主线：四类入口怎么走

### 3.3.1 Editable install、`spin` 与重建边界

官方推荐的开发安装是（`CONTRIBUTING.md:237-241`）：

```bash
python -m pip install -e . -v --no-build-isolation
```

`CONTRIBUTING.md:237-241` 解释了它的行为：

- `-e`（editable）通过 `site-packages` 里的 import hook 把 `torch` 的 Python 模块重定向到本地源码树；编译产物安装到 `build/install/<wheel tag>/` 并从那里加载。
- 改 `.py` 不需要重复安装；改 `.pyi`、`.pyi.in` 或非 Python 文件（`.cpp`、`.cc`、`.cu`、`.h`）需要重新安装/重建（`:240-241`）。
- 指向另一个构建树（如另一个 CUDA toolkit 或 Debug build）可用 `SKBUILD_BUILD_DIR`，两个 editable install 不会互相覆盖（`:239`）。避免每次重新 `pip install -e` 的技巧是 `pushd torch/lib; sh -c "ln -sf ../../build/lib/libtorch_cpu.* ."; popd`，之后在 `build` 里 `ninja torch_cpu`（`:244-250`）。
- 自动重建开关：`SKBUILD_EDITABLE_REBUILD=true spin develop`，等价于 `python -m pip install -e . -v --no-build-isolation -C editable.rebuild=true`，默认关闭（`:252-264`）。构建主步骤是 `build` 里的 CMake（默认 Ninja），环境变量可通过 `ENV_KEY1=ENV_VAL1 ... pip install --no-build-isolation -v -e .` 传入（`:296-307`）。

`spin` 是统一入口（`CONTRIBUTING.md:468-528`）：`develop`/`editable`（editable install）、`install`、`clean`（清理 `.gitignore` 中 NOT-CLEAN-FILES 标记前的文件）、`lint`/`fixlint`/`quicklint`/`quickfix`（默认 lint / 自动修复默认范围 / 改动文件 lint / 自动修复改动文件）、`test`（pytest 透传，如 `spin test test/test_nn.py -k Linear`）、`test --ci ARGS`（转发 `test/run_test.py`）、`regenerate-*`（version/type stubs/clangtidy/github workflows）。

本机实测：`command -v spin` 输出 `spin: not installed`，所以所有 `spin` 命令标 `guided`。注意 `.github/PULL_REQUEST_TEMPLATE.md:8` 写的是 `spin fixlint`；它确实存在（`pyproject.toml:761-771` 注册，`.spin/cmds.py:469-474` 把 `lint(apply_patches=True)` 包成 `fixlint`），但 `CONTRIBUTING.md:498-502` 的 Linting 表只列 `lint`/`quicklint`/`quickfix`，属于文档漏列。遇到文档不齐时，装好 spin 后跑 `spin --help`（`CONTRIBUTING.md:474`），并对照 `.spin/cmds.py` 确认任务名，而不是猜。`pip install -e` 在本机同样标 `guided`：`test -d /data/pytorch/build` 实测输出 `no /data/pytorch/build`；完整构建需要 C++20 工具链（`CONTRIBUTING.md:1624-1625`：GCC 11.3+、Clang 16+ 或 MSVC 2022），超出本课实验范围。

### 3.3.2 CMake 与代码生成：谁调用谁

`CMakeLists.txt:24-33` 给出构建流水线总览：

- `cmake/Codegen.cmake` 运行 `torchgen` 读取 `native_functions.yaml`，生成 ATen 算子头文件与源文件；
- `tools/setup_helpers/generate_code.py` 生成 autograd 与 Python 绑定源文件；
- `.pyi` stub 在后面的 `torch/CMakeLists.txt` 生成；
- 主构建阶段 `add_subdirectory()` `torch/headeronly`、`c10`、`caffe2`（后者再添加 `torch/`），构建 `c10`、`torch_cpu`、`torch_cuda`/`torch_hip`/`torch_xpu`、umbrella `torch` 与 `torch_python`，以及 C++ 测试。

`cmake/Codegen.cmake:243-254` 的具体命令：

```cmake
set(GEN_COMMAND
    "${Python_EXECUTABLE}" -m torchgen.gen
    --source-path ${CMAKE_CURRENT_LIST_DIR}/../aten/src/ATen
    --install_dir ${CMAKE_BINARY_DIR}/aten/src/ATen
    --headeronly-install-dir ${CMAKE_BINARY_DIR}/torch/headeronly/core
    ${GEN_PER_OPERATOR_FLAG}
    ${GEN_ROCM_FLAG}
    ${GEN_MPS_FLAG}
    ${GEN_XPU_FLAG}
    ${GEN_MTIA_FLAG}
    ${CUSTOM_BUILD_FLAGS}
)
```

`cmake/Codegen.cmake:273-285` 对 `headers`、`sources`、`declarations_yaml` 三类输出分别执行 `--generate <gen_type> --output-dependencies ...`，并先用 `--dry-run` 获取输出清单（`:288-300`）。`torchgen/gen.py:2886-2915` 定义 CLI：`--source-path` 默认 `aten/src/ATen`，`--install-dir` 默认 `build/aten/src/ATen`，还有 `--dry-run`、`--per-operator-headers`、`--headeronly-install-dir`；`:3005-3012` 的 `--generate` 可选 `headers`/`sources`/`declarations_yaml`，默认三者全生成。

`tools/setup_helpers/generate_code.py:19-20` 固定输入路径 `NATIVE_FUNCTIONS_PATH = "aten/src/ATen/native/native_functions.yaml"` 与 `TAGS_PATH = "aten/src/ATen/native/tags.yaml"`；`:32-44` 导入 `tools.autograd.gen_autograd` / `gen_annotated_fn_args`，把输出目录设为 `install_dir/autograd/generated`（以及 `torch/testing/_internal/generated`），随后按 `subset`（`pybindings`/`libtorch`/`python`）调用生成器（`:48-75`）。这就是为什么 autograd 生成文件不在 `aten/` 而在 `torch/csrc/autograd/generated/`。

生成物边界（实测 `git check-ignore -v`）：

```text
.gitignore:247:build/	build/aten/src/ATen/RegisterCPU_2.cpp
.gitignore:80:torch/csrc/autograd/generated/*	torch/csrc/autograd/generated/Functions.cpp
.gitignore:86:torch/testing/_internal/generated/annotated_fn_args.py	torch/testing/_internal/generated/annotated_fn_args.py
```

含义：`build/`、autograd 生成目录、`annotated_fn_args.py` 都不在 git 跟踪里；`torch/testing/_internal/generated/__init__.py` 是唯一保留的占位文件。维护者改生成逻辑时，要改 `torchgen/`、`aten/src/ATen/templates/` 或 `tools/autograd/` 的源头，让生成器重建，而不是把生成产物提交进 diff。

### 3.3.3 Codegen 输入长什么样：`02_native_functions.txt` 实测

解析 YAML 的脚本需要用系统 Python（有 PyYAML 6.0.3）并设置 `PYTHONPATH=/data/pytorch`。命令：

```bash
PYTHONPATH=/data/pytorch /usr/bin/python3 ml/pytorch_maintainer/code/02_probe_native_functions.py
```

真实输出（同时保存在 `.scratch/pytorch_maintainer_outputs/02_native_functions.txt`）：

```text
native_functions: 3129
backend_indices: 30
dispatch_keys: CPU, CUDA, CompositeExplicitAutograd, CompositeExplicitAutogradNonFunctional, CompositeImplicitAutograd, CompositeImplicitAutogradNestedTensor, MPS, MTIA, Meta, MkldnnCPU, NestedTensorCPU, NestedTensorCUDA, NestedTensorHPU, NestedTensorMeta, NestedTensorXPU, QuantizedCPU, QuantizedCUDA, QuantizedMeta, SparseCPU, SparseCUDA, SparseCsrCPU, SparseCsrCUDA, SparseCsrMPS, SparseCsrMeta, SparseCsrXPU, SparseMPS, SparseMeta, SparseXPU, XPU, ZeroTensor
structured: 280 with_delegate: 391 manual_kernel_registration: 0
variants: {'function': 2892, 'method': 728}

== example: add.Tensor ==
schema: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
structured: False structured_delegate: add.out
variants: ['function', 'method']
tags: ['core', 'pointwise', 'pt2_compliant_tag']

== example: structured entries ==
- sgn.out delegate= None
- acos.out delegate= None
- add.out delegate= None
- addmv.out delegate= None
- all.out delegate= None
- all.dims_out delegate= None
- any.out delegate= None
- any.dims_out delegate= None
```

逐项解释（与 Ch 04/05 衔接）：

- `native_functions: 3129`：`native_functions.yaml` 里的算子条数；这是 torchgen 的输入规模，不是“手写 kernel 数量”（很多条目是 out/functional/structured 变体）。
- `backend_indices: 30` 与 `dispatch_keys` 列表：YAML 中每个 dispatch key 对应一个 `BackendIndex`（`torchgen/gen.py:177` 的 `parse_native_yaml_struct` 会构造 `bs: dict[DispatchKey, ...]`；`torchgen/model.py:99` 定义 `DispatchKey`）。列表里既有 `CPU`、`CUDA`、`MPS`、`XPU` 这类设备 key，也有 `CompositeImplicitAutograd`、`CompositeExplicitAutograd`、`QuantizedCPU`、`SparseCsr*`、`NestedTensor*`、`ZeroTensor` 等，说明 PyTorch 的“后端”远不止设备。
- `structured: 280 with_delegate: 391 manual_kernel_registration: 0`：structured kernel（带 Meta 函数与结构化 `out` 实现）有 280 条，带 `structured_delegate` 的有 391 条；`manual_kernel_registration` 为 0，说明当前所有算子都走标准注册/生成路径。Ch 05 会解释 structured kernel 的 Meta/Impl 分工。
- `variants: {'function': 2892, 'method': 728}`：函数形式与 Tensor 方法形式的条目数；同一个算子可以同时有 `function`/`method` 两种入口（如 `add.Tensor`）。
- `add.Tensor` 的例子：schema 完整写出 `Tensor self, Tensor other, *, Scalar alpha=1`，`structured: False`、`structured_delegate: add.out`，tags 包含 `core`、`pointwise`、`pt2_compliant_tag`。这解释了为什么 `torch.add` 和 `aten::add.out` 在 codegen 中互相关联。
- `structured entries` 列表展示 out 变体（`sgn.out`、`acos.out`、`add.out` 等）的 delegate 字段；`delegate= None` 表示该条不走 structured delegate，与上一条 `add.Tensor` 的 `structured_delegate: add.out` 要合并看。

入口函数位置：`torchgen/gen.py:262` 的 `parse_native_yaml` 读取 YAML（使用 `LineLoader` 记录行号，`:276-277`），调用 `torchgen/gen.py:177` 的 `parse_native_yaml_struct` 逐条构造 `NativeFunction`（`torchgen/model.py:520`）并做跨条目检查（`error_check_native_functions`，`torchgen/gen.py:294` 起）。所以你在 Ch 01 看到的 `relu` YAML（`aten/src/ATen/native/native_functions.yaml:5100-5112`）最终就来自这条解析路径。

注意本机边界：课程 venv 没有 PyYAML，用 venv 跑同一脚本会输出（实测）：

```text
missing dependency: ModuleNotFoundError No module named 'yaml'
hint: PYTHONPATH=/data/pytorch /usr/bin/python3 <this script>
```

这不是 YAML 坏了，而是解释器依赖边界；系统 Python 实测 `3.14.4 6.0.3`（Python 3.14.4 + PyYAML 6.0.3）。

### 3.3.4 测试入口：`run_test.py`、`pytest` 与测试框架

PyTorch 有两套常用 Python 测试入口（`CONTRIBUTING.md:530-597`）：

1. **`python test/run_test.py`**：CI 使用的 orchestrator；`spin test --ci ARGS` 转发给它（`CONTRIBUTING.md:550-553`）。可以只跑某个文件（`python test/FILENAME.py`，`:554-563`），也可以指定 `TestClass.test_method`（`:565-575`）。文档提醒：**CI 实际在 `test/` 目录下运行测试，而不是仓库根目录**，因此本地与 CI 可能有差异（`:578`）。
2. **`pytest`**：官方说“不正式支持，但能与 unittest 测试配合，提供有用的本地开发特性”（`:582-586`）；`spin test ARGS` 用安装 torch 的同一解释器跑 pytest。示例：`pytest test/test_nn.py -k Loss -v`（`:592`）。本机实测 `pytest 9.2.0` 可用。
3. **C++ 测试**：`test/cpp` 使用 Google Test，编译后二进制在 `build/bin`，用 `./build/bin/FILENAME --gtest_filter=TESTSUITE.TESTNAME` 运行（`CONTRIBUTING.md:599-615`）。本机没有 `build/`，标 `guided`。

`test/run_test.py` 的关键参数（`test/run_test.py:1958-1971`）：

- `--shard i n`：把选中测试分成 n 个 shard，只跑第 i 个（`i <= n`）；不是“跑第 i 个文件”。
- `--pytest-xdist-workers N`：对非 serial 测试使用 N 个 pytest-xdist worker（1..64）。
- `--include` / `--exclude`（`:1889`、`:1908`）：从 `TESTS` 列表选入/排除测试模块。
- `run_tests`（`:2503-2516`）会把选中测试分为 parallel 与 `must_serial` 两组；`uses_xdist = options.pytest_xdist_workers is not None`（`:2512`）；`main()`（`:2710`）先 `check_pip_packages()`，再解析参数、合并 `TESTS_TO_INCLUDE` 环境变量、计算 shard 并选测试。

CI 调用 shard 的真实入口在 `.ci/pytorch/test.sh:553-567`：

```bash
test_python_shard() {
  if [[ -z "$NUM_TEST_SHARDS" ]]; then
    echo "NUM_TEST_SHARDS must be defined to run a Python test shard"
    exit 1
  fi
  time python test/run_test.py --exclude-distributed-tests --exclude-quantization-tests $EXCLUDE_CLAUSE $INCLUDE_CLAUSE --shard "$1" "$NUM_TEST_SHARDS" --verbose $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
  assert_git_not_dirty
}
```

这解释了 CI 日志里 `--shard 3 8` 之类的参数：`NUM_TEST_SHARDS` 决定总 shard 数，测试参数由 `.ci/pytorch/test.sh` 统一注入。

测试框架的源码入口（来自 `08_probe_test_infrastructure.py` 的 AST 解析，因为 venv 缺 `expecttest` 无法导入 `common_utils`）：

- `torch/testing/_internal/common_utils.py:4216`：`class TestCase(expecttest.TestCase)`；
- `torch/testing/_internal/common_utils.py:1767`：`def run_tests(argv=None)`；
- `torch/testing/_internal/common_device_type.py:1385`：`def instantiate_device_type_tests(...)`；
- `torch/testing/_internal/opinfo/core.py:659`：`class OpInfo`；
- 测试重构与设备分类规则在 `test/REVIEW.md:1-27`（例如 `hw_classification`、GENERIC/ACCELERATOR/CPU 类要求）。

本机实测 `08_probe_test_infrastructure.py` 输出（同时保存在 `.scratch/pytorch_maintainer_outputs/08_test_infra.txt`）：

```text
source: /data/pytorch
TestCase                         torch/testing/_internal/common_utils.py:4216 (ClassDef)
run_tests                        torch/testing/_internal/common_utils.py:1767 (FunctionDef)
instantiate_device_type_tests    torch/testing/_internal/common_device_type.py:1385 (FunctionDef)
OpInfo                           torch/testing/_internal/opinfo/core.py:659 (ClassDef)
test/REVIEW.md: True
note: runtime venv lacks expecttest; importing common_utils fails, so read before running.
expecttest: missing -> ModuleNotFoundError
```

为什么不能直接导入？因为 `test/run_test.py:32-47` 在顶层 `from torch.testing._internal.common_utils import (...)`，而 wheel 的 `torch/testing/_internal/common_utils.py:60` 会 `import expecttest`；当前 venv 没有该包。实跑 `python test/run_test.py --help` 的真实失败：

```text
Traceback (most recent call last):
  File "/data/pytorch/test/run_test.py", line 32, in <module>
    from torch.testing._internal.common_utils import (
    ...<14 lines>...
    )
  File "/data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/testing/_internal/common_utils.py", line 60, in <module>
    import expecttest
ModuleNotFoundError: No module named 'expecttest'
```

修复方向不是改 `run_test.py`，而是安装测试依赖：`requirements.txt:8`、`pyproject.toml:363`、`.ci/docker/requirements-ci.txt:44` 都列出了 `expecttest`（`>=0.3.0` / CI 固定 `0.3.0`）；`CONTRIBUTING.md:534-543` 建议 `pip install --group dev`。但即使装上 `expecttest`，本机 wheel 2.16 仍不是 2.17 源码构建，跑依赖新源码的测试仍需源码构建；这些按 `guided` 处理。

### 3.3.5 Lint：`spin lint` / `lintrunner` 与 `.lintrunner.toml`

`CONTRIBUTING.md:1627-1648`：所有 lint（clang-tidy、flake8、格式等）通过 `lintrunner` 运行；推荐用 `spin`：

```bash
spin lint        # 默认 lint
spin quicklint   # 只 lint 最近 commit 与工作区改动
spin quickfix    # 自动修复改动文件
```

也可以直接调用 `lintrunner`（无参数 lint 相对 merge-base 的改动文件；`-a` 自动修复，`:1639-1648`）。

配置在 `/data/pytorch/.lintrunner.toml`：实测共 70 个 `[[linter]]` 条目；开头是 `FLAKE8`（`.lintrunner.toml:1-2`），其后有 `CLANGFORMAT`（`:47-48`）、`PYREFLY`（`:120-121`）、`CLANGTIDY`（`:148-149`）、`TYPEIGNORE`（`:362-363`）以及专门检查算子 YAML 的 `NATIVEFUNCTIONS`（`:426-428`，`include_patterns=['aten/src/ATen/native/native_functions.yaml']`）。CI 侧 `.github/workflows/_lint.yml:31-49` 先 `lintrunner init`（`:31-35`），再把对应脚本写入临时文件并执行（`:37-49`）。

本机实测：`command -v spin` 输出 `spin: not installed`，`command -v lintrunner` 输出 `lintrunner: not installed`。因此 `spin lint` / `lintrunner` 都标 `guided`。在装了工具的机器上，PR 前至少应跑与改动类型匹配的 lint；改了 `native_functions.yaml` 时，`NATIVEFUNCTIONS` 这项尤其关键（Ch 21 会展开 lint 失败诊断）。

### 3.3.6 本机能力边界：哪些必须标 `guided`

本章实测到的“能做什么”与“不能做什么”如下：

| 能力 | 本机实测 | 结论 |
|---|---|---|
| 解析 `native_functions.yaml` | 系统 Python + PyYAML 6.0.3，3129 条 | 实测 |
| 读取测试框架源码入口 | AST 解析成功；`08` 输出 | 实测 |
| `pytest` 可用性 | `pytest 9.2.0` | 实测 |
| `run_test.py --help` | 缺 `expecttest`，ModuleNotFoundError | 实测失败，非代码错误 |
| `torchgen` 用 venv | 缺 `yaml`，ModuleNotFoundError | 实测失败，切换系统 Python 可解决 |
| `/data/pytorch/build` | `no /data/pytorch/build` | 无构建树 |
| `pip install -e . -v --no-build-isolation` | 未执行 | `guided` |
| `spin` 命令 | `spin: not installed` | `guided` |
| `lintrunner` | `lintrunner: not installed` | `guided` |
| 从源码跑完整测试套件 / C++ gtest | 缺 build 与 expecttest | `guided` |
| CUDA/ROCm/MPS/XPU/NCCL、多机、内部 CI | 无硬件/内部环境 | `guided` |

`guided` 的写法：给出官方命令（如 `pip install -e . -v --no-build-isolation`）、源码依据（`CONTRIBUTING.md:237-241`、`CMakeLists.txt:24-33`）、预期流程（CMake → codegen → Ninja → install）与验证清单；不贴伪造的构建/测试日志。

## 3.4 源码落点

| 锚点 | 内容 | 在本章的作用 |
|---|---|---|
| `CONTRIBUTING.md:237-241` | `pip install -e` 行为、Python/C++ 重建边界 | editable install 的规则源 |
| `CONTRIBUTING.md:468-528` | Spin 的构建/lint/test/regenerate 命令 | `spin` 接口与文档漏列核对 |
| `CONTRIBUTING.md:530-578` | Python 测试入口、`run_test.py`、CI 在 `test/` 运行 | 测试入口选择 |
| `CONTRIBUTING.md:580-597` | pytest 支持定位与 `-k` 示例 | 本地 pytest 用法 |
| `CONTRIBUTING.md:599-615` | C++ gtest 二进制与 `--gtest_filter` | C++ 测试入口（guided） |
| `CONTRIBUTING.md:1627-1648` | lintrunner 与 `spin lint/quicklint/quickfix` | lint 入口（`fixlint` 见 `.spin/cmds.py:469-474`） |
| `CMakeLists.txt:24-33` | 构建流水线总览（codegen → main build → packaging） | 把 codegen 放进构建链 |
| `cmake/Codegen.cmake:243-254` | `python -m torchgen.gen ...` 命令 | CMake 调用生成器 |
| `cmake/Codegen.cmake:273-285` | `headers`/`sources`/`declarations_yaml` 生成 | 生成输出分类 |
| `torchgen/gen.py:177` | `parse_native_yaml_struct` | 结构化解析 YAML |
| `torchgen/gen.py:262` | `parse_native_yaml` | YAML 入口（用 `LineLoader`） |
| `torchgen/gen.py:2886-2915` | torchgen CLI：`--source-path`/`--install-dir`/`--dry-run`/`--per-operator-headers` | 手动运行生成器 |
| `torchgen/gen.py:3005-3012` | `--generate` 三类输出 | 生成子集 |
| `tools/setup_helpers/generate_code.py:19-20` | `NATIVE_FUNCTIONS_PATH`、`TAGS_PATH` | autograd/绑定生成输入 |
| `tools/setup_helpers/generate_code.py:32-44` | autograd/pybindings 输出目录 | 生成文件落点 |
| `test/run_test.py:1958-1971` | `--shard`、`--pytest-xdist-workers` | 测试分片参数 |
| `test/run_test.py:2710-2735` | `main()`：依赖检查、参数、shard 计算 | 运行器入口 |
| `.ci/pytorch/test.sh:553-567` | `test_python_shard` 调 `run_test.py --shard` | CI 分片真实入口 |
| `torch/testing/_internal/common_utils.py:1767` | `run_tests` | 测试框架入口 |
| `torch/testing/_internal/common_utils.py:4216` | `TestCase` | 测试基类 |
| `torch/testing/_internal/common_device_type.py:1385` | `instantiate_device_type_tests` | 设备泛化测试工厂 |
| `torch/testing/_internal/opinfo/core.py:659` | `OpInfo` | 算子测试元数据 |
| `test/REVIEW.md:1-27` | 测试重构规则、`hw_classification` | 测试改动 review 规则 |
| `.lintrunner.toml:1-2,47-48,362-363,426-428` | FLAKE8/CLANGFORMAT/TYPEIGNORE/NATIVEFUNCTIONS 配置 | lint 配置入口 |
| `.github/workflows/_lint.yml:31-49` | `lintrunner init` 与执行脚本 | CI lint 流程 |
| `requirements.txt:8` | `expecttest>=0.3.0` | 测试依赖缺失的依据 |
| `.gitignore:80,86,247` | generated 与 `build/` 忽略规则 | 生成文件边界 |

## 3.5 可跑实验

以下命令在 `/data/Learning-with-Claude` 或只读 `/data/pytorch` 执行，输出为 2026-12-30 实测。

### 实验 A：用 torchgen 解析 `native_functions.yaml`

命令：

```bash
cd /data/Learning-with-Claude
PYTHONPATH=/data/pytorch /usr/bin/python3 ml/pytorch_maintainer/code/02_probe_native_functions.py
```

实测输出（与 `.scratch/pytorch_maintainer_outputs/02_native_functions.txt` 一致，见 3.3.3 的完整块，不在本节重复粘贴）。

对比例子（venv 缺 PyYAML）的实测失败输出已见 3.3.3；用 `PYTHONPATH=/data/pytorch /usr/bin/python3` 可正常运行。

### 实验 B：检查测试基础设施与缺失依赖

```bash
cd /data/Learning-with-Claude
.scratch/pytorch-env/bin/python ml/pytorch_maintainer/code/08_probe_test_infrastructure.py
```

实测输出与 `.scratch/pytorch_maintainer_outputs/08_test_infra.txt` 一致，完整块见 3.3.4；末尾两行是 `note: runtime venv lacks expecttest; importing common_utils fails, so read before running.` 与 `expecttest: missing -> ModuleNotFoundError`。随后跑 `test/run_test.py --help` 会在导入 `expecttest` 处失败，完整 traceback 见 3.3.4；这不是 argparse 或测试代码错误。

### 实验 C：检查本机工具与构建目录

```bash
cd /data/Learning-with-Claude
test -d /data/pytorch/build && echo "build exists" || echo "no /data/pytorch/build"
command -v spin || echo "spin: not installed"
command -v lintrunner || echo "lintrunner: not installed"
.scratch/pytorch-env/bin/python -m pytest --version
```

实测输出：

```text
no /data/pytorch/build
spin: not installed
lintrunner: not installed
pytest 9.2.0
```

### 实验 D：核对生成物忽略规则与测试依赖声明

```bash
cd /data/pytorch
git check-ignore -v build/aten/src/ATen/RegisterCPU_2.cpp torch/csrc/autograd/generated/Functions.cpp torch/testing/_internal/generated/annotated_fn_args.py
rg -n 'expecttest' requirements.txt pyproject.toml .ci/docker/requirements-ci.txt | sort
```

实测输出：

```text
.gitignore:247:build/	build/aten/src/ATen/RegisterCPU_2.cpp
.gitignore:80:torch/csrc/autograd/generated/*	torch/csrc/autograd/generated/Functions.cpp
.gitignore:86:torch/testing/_internal/generated/annotated_fn_args.py	torch/testing/_internal/generated/annotated_fn_args.py
.ci/docker/requirements-ci.txt:44:expecttest==0.3.0
pyproject.toml:363:    "expecttest>=0.3.0",
requirements.txt:8:expecttest>=0.3.0
```

### 实验 E（guided）：完整构建与测试

本机不执行，仅给出官方命令与读法：

```bash
# guided: 需要完整 C++ 工具链、build 目录与时间预算
python -m pip install -e . -v --no-build-isolation

# guided: 需要 build/ 与 C++ 测试二进制
./build/bin/test_jit --gtest_filter=ContainerAliasingTest.MayContainAlias

# guided: 需要安装 spin 与测试依赖
spin test --ci test/test_nn.py
spin lint
```

读取源码对照：安装行为见 `CONTRIBUTING.md:237-241`，CMake 流水线见 `CMakeLists.txt:24-33`，codegen 命令见 `cmake/Codegen.cmake:243-254` 与 `torchgen/gen.py:2886-2915`，C++ 测试见 `CONTRIBUTING.md:599-615`，lint 见 `CONTRIBUTING.md:1627-1648`。这些步骤在本机无输出是预期边界，不伪造日志。

## 3.6 Review / 贡献视角

维护者审构建/测试相关改动时，重点看“入口与证据是否匹配”：

1. **改动类型决定验证方式**：只改 Python 模块可依赖 editable install 的源码映射；改 C++/CUDA/.pyi 必须重建；改 `native_functions.yaml`/templates/torchgen 必须重生成（`CONTRIBUTING.md:240-241`，`CMakeLists.txt:24-33`）。PR 描述应说明跑了哪类重建/生成。
2. **生成物不入 diff**：看到 `build/`、`torch/csrc/autograd/generated/*`、`annotated_fn_args.py` 被提交，检查 `.gitignore:80/86/247` 与源头改动；生成器改动应放在 `torchgen/`、`aten/src/ATen/templates/` 或 `tools/autograd/`。
3. **测试入口要匹配 CI**：CI 用 `test/run_test.py` 并可能在 `test/` 目录运行（`CONTRIBUTING.md:578`），带 shard 参数（`.ci/pytorch/test.sh:553-567`）；本地用 `pytest -k` 方便，但不等于 CI 覆盖。PR 应给出可复现命令与实际结果。
4. **测试改动遵守 `test/REVIEW.md`**：重构测试类时一个类一个职责、正确 `hw_classification`、保持覆盖（`test/REVIEW.md:1-27`）；新测试要考虑 GENERIC/ACCELERATOR/CPU 分类，而不是只在一台机器上硬编码。
5. **lint 要真跑**：`spin lint` / `spin quicklint` / `spin fixlint` / `lintrunner`（`CONTRIBUTING.md:1634-1644`、`pyproject.toml:761-771`）；改 YAML 时注意 `NATIVEFUNCTIONS`（`.lintrunner.toml:426-428`）。`spin fixlint` 在 `.spin/cmds.py:469-474` 实现为对默认 lint 范围应用自动修复；`quickfix` 只修复改动文件（`.spin/cmds.py:490-495`），两者不要混用；不要在 PR 里声称跑过没跑过的命令。
6. **区分 wheel 验证与源码验证**：本机 2.16 wheel 可以验证 Python 行为与解析脚本，但不能替代 2.17 源码构建；涉及新 kernel、codegen 输出、C++ ABI、CUDA 的结论标 `guided` 或在 CI 上补证据。

## 3.7 踩雷集锦

1. **错误直觉：改了 `.py` 也要重新 `pip install -e`。**
   正确认识：editable install 用 import hook 把 Python 模块指向源码树，改 `.py` 不需要重装；改 `.pyi`/`.cpp`/`.cu`/`.h` 才需要重建/重装（`CONTRIBUTING.md:237-241`）。但前提是你确实装的是本仓库的 editable，而不是本机 2.16 wheel。

2. **错误直觉：`build/aten/src/ATen/Register*.cpp` 是源码，可以直接改。**
   正确认识：它在 `.gitignore:247` 的 `build/` 下，是 torchgen 生成物；源头在 `native_functions.yaml`、`aten/src/ATen/templates/` 与 `torchgen/`，生成命令见 `cmake/Codegen.cmake:243-254`。

3. **错误直觉：`torchgen` 解析失败就是 YAML 语法错了。**
   正确认识：课程 venv 缺 PyYAML，会报 `No module named 'yaml'`；用 `PYTHONPATH=/data/pytorch /usr/bin/python3` 才有 PyYAML 6.0.3。先用正确解释器复现，再判断 YAML。

4. **错误直觉：`pytest test/test_nn.py` 与 `python test/run_test.py` 等价。**
   正确认识：`run_test.py` 是 CI orchestrator，支持 `--shard`、`--pytest-xdist-workers`、`--include/--exclude`，并可能从 `test/` 目录运行；pytest 是“不正式支持但方便”的本地入口（`CONTRIBUTING.md:582-586`）。

5. **错误直觉：`--shard 2 3` 会跑第 2 个测试文件。**
   正确认识：它把选中的测试分成 3 个 shard，跑第 2 个（`test/run_test.py:1958-1964`）；CI 由 `.ci/pytorch/test.sh:553-567` 用 `NUM_TEST_SHARDS` 调用。

6. **错误直觉：本机 `torch 2.16.0+cpu` 跑过 Python 测试，就能证明 2.17 源码里的 C++/codegen 改动正确。**
   正确认识：本机没有 `/data/pytorch/build`，wheel 是另一快照；C++/codegen/ABI 变化必须源码构建或 CI 验证，标 `guided`。

7. **错误直觉：`spin`/`lintrunner` 没装就说明 lint 不用管。**
   正确认识：CI 的 `.github/workflows/_lint.yml:31-49` 会跑 lintrunner，配置有 70 个 linter（含 `NATIVEFUNCTIONS`）；本机没装只是本地边界，PR 前要么安装运行，要么在 CI 上给出结果。

## 3.8 进阶层

### 手动验证 codegen 输出而不编译

在有 PyYAML 的环境里，可以用 `torchgen.gen` 的 `--dry-run` / `--generate` 只检查生成集合，而不触发完整 C++ 构建：

```bash
# guided：本机只有系统 Python，无完整构建依赖；先说明目的再在合适环境运行
PYTHONPATH=/data/pytorch /usr/bin/python3 -m torchgen.gen \
  --source-path /data/pytorch/aten/src/ATen \
  --install-dir /tmp/aten_codegen_out \
  --dry-run
```

依据：`torchgen/gen.py:2886-2915` 的 CLI 与 `cmake/Codegen.cmake:273-285` 的 `--dry-run` 用法。`--generate headers`/`sources`/`declarations_yaml` 可只生成子集（`:3005-3012`）；`--per-operator-headers` 控制 per-op 头文件（`:2904-2908`）。`tools/generated_dirs.txt` 与 `tools/git_add_generated_dirs.sh` / `git_reset_generated_dirs.sh` 可临时把生成目录加入 git index 做 diff（`tools/README.md`）。

### 测试分片与 CI 预算

`test/run_test.py` 的 shard 计算在 `main()`（`:2710-2735`）里由 `get_sharding_opts(options)` 得出 `(which_shard, num_shards)` 并写入 metrics（`:2730-2732`）；`.ci/pytorch/test.sh:564` 把 `--shard "$1" "$NUM_TEST_SHARDS" --upload-artifacts-while-running` 传给运行器。本地默认全量、没有 `NUM_TEST_SHARDS`；CI 按 shard 切分，还会应用 `--exclude-distributed-tests` 等环境参数、`--pytest-xdist-workers N`（只影响 non-serial 测试，`test/run_test.py:2512-2516`）、artifacts 上传与 `assert_git_not_dirty`（`.ci/pytorch/test.sh:566`）。调试 CI 失败时，先在本地复现同一 `--include`/`--exclude` 与 shard 参数，再判断是测试本身还是分片/环境差异；Ch 21 会展开 CI 日志诊断。

### `[no-ci]` 与局部 CI 作业

迭代时可用 `[no-ci]` 前缀禁用 CI（`CONTRIBUTING.md:640-652`），但移除前缀并 push 才会恢复；不要用它绕过必需检查。若只想跑特定 CI job，可用 `tools/testing/explicit_ci_jobs.py --filter-gha '*pull*' --make-commit`（`CONTRIBUTING.md:618-632`），但文档提醒不推荐给普通贡献者使用（会产生低信号的大 commit，`:634-636`）。

### 生成文件与 `NATIVEFUNCTIONS` lint

`.lintrunner.toml:426-428` 的 `NATIVEFUNCTIONS` linter 只作用于 `aten/src/ATen/native/native_functions.yaml`；它检查 YAML 的格式与一致性，是 codegen 的第一道门。因为 codegen 输入有 3,129 条算子（`02_native_functions.txt`），任何 schema/alias/dispatch 改动都可能同时影响多个后端与绑定生成；本地能做的第一步就是用系统 Python 跑 `02_probe_native_functions.py`，确认 YAML 能被 `torchgen.gen.parse_native_yaml` 解析。

## 动手练习

目标：为一个“改 `native_functions.yaml` + `aten` 实现 + `test/` 回归”的假想 PR 写构建/测试计划，不实际重编。

1. 运行 3.5 实验 A、B、C、D，记录真实输出；说明哪些是实测、哪些失败是环境边界。
2. 用 `02_probe_native_functions.py` 的输出，解释 `native_functions: 3129`、`structured: 280`、`variants` 与 `add.Tensor` 的关系。
3. 追踪 `relu` 从 `aten/src/ATen/native/native_functions.yaml:5100-5112` 到 `torchgen` 生成物的路径：引用 `cmake/Codegen.cmake:243-254`、`torchgen/gen.py:262`、`tools/setup_helpers/generate_code.py:32-44`，并说明哪些文件被 `.gitignore` 忽略。
4. 写一个测试计划：哪些用 `pytest -k` 本地跑（前提是安装 expecttest 且不改源码构建），哪些必须源码构建/CI；给出 `run_test.py` 的 `--include`、`--shard` 与 `spin --ci` 命令形态。
5. 说明 PR 描述里应写清的 lint/构建/测试证据，以及哪些结论必须标 `guided`。

验收标准：

- 所有 `file:line` 在 `/data/pytorch` 核实；
- 至少引用 `02_native_functions.txt` 与 `08_test_infra.txt` 的真实输出；
- 明确区分实测、环境失败（缺 yaml/expecttest/spin/lintrunner）与 `guided`（完整构建/C++ 测试/GPU CI）；
- 不修改 `/data/pytorch`、不运行完整重编、不写 GitHub。

## 本章重点整理

- 构建/生成链：`native_functions.yaml` → `torchgen.gen`（`CMakeLists.txt:24-33`、`cmake/Codegen.cmake:243-254`）→ `build/aten/src/ATen/Register*.cpp` 等生成物 → CMake/Ninja 编译 → editable install（`CONTRIBUTING.md:237-241`）。
- editable install 用 import hook 把 Python 模块指向源码树；改 `.py` 免重装，改 `.pyi`/C++/CUDA 需重建（`CONTRIBUTING.md:237-241`）。
- `spin` 统一构建/lint/test/regenerate（`CONTRIBUTING.md:468-528`）；`fixlint` 在 `pyproject.toml:761-771` 注册并由 `.spin/cmds.py:469-474` 实现，CONTRIBUTING 的 Linting 表未列出它（`CONTRIBUTING.md:498-502`），实际以 `spin --help` 与源码为准。
- 生成物不在 git：`build/`、`torch/csrc/autograd/generated/*`、`annotated_fn_args.py` 被 `.gitignore:80/86/247` 忽略；改动回源头 YAML/templates/generator。
- 代码生成输入实测：`02_probe_native_functions.py`（系统 Python + PyYAML）解析 3,129 条算子、30 个 backend index、280 structured、391 with_delegate、variants `{function:2892, method:728}`。
- 测试入口：`run_test.py` 是 CI orchestrator，支持 `--shard i n`、`--pytest-xdist-workers`、`--include/--exclude`（`test/run_test.py:1958-1971`，`.ci/pytorch/test.sh:553-567`）；pytest 是本地便利入口（`CONTRIBUTING.md:580-597`）；C++ gtest 在 `build/bin`（`CONTRIBUTING.md:599-615`）。
- 测试框架入口：`TestCase`（`torch/testing/_internal/common_utils.py:4216`）、`run_tests`（`torch/testing/_internal/common_utils.py:1767`）、`instantiate_device_type_tests`（`torch/testing/_internal/common_device_type.py:1385`）、`OpInfo`（`torch/testing/_internal/opinfo/core.py:659`）；本机 venv 缺 `expecttest`，`run_test.py --help` 实测失败。
- lint：`spin lint/fixlint/quicklint/quickfix` 或 `lintrunner`；`.lintrunner.toml` 有 70 个 linter，含 `NATIVEFUNCTIONS`（`.lintrunner.toml:426-428`）；本机 `spin`/`lintrunner` 未安装，标 `guided`。
- 本机无 `/data/pytorch/build`；完整构建、C++ 测试、CUDA/分布式/CI 均标 `guided`，不伪造日志。

## 自我检核

- [ ] 我能画出 `native_functions.yaml` 到生成代码再到编译/测试的链路，并指出每步对应的源码锚点。
- [ ] 我能解释 editable install 对 `.py` 与 `.cpp/.pyi` 的不同要求，以及 `SKBUILD_EDITABLE_REBUILD` 的作用。
- [ ] 我能解释为什么 `torchgen` 要用系统 Python，以及 venv 失败的真实报错。
- [ ] 我能复述 `02_native_functions.txt` 的关键数字并解释 `structured`/`structured_delegate` 的区别（Ch 04/05 再深入）。
- [ ] 我能列出 `run_test.py` 的 shard 参数、CI 在 `test/` 目录运行的事实，以及它和 pytest 的差异。
- [ ] 我能用 `08_test_infra.txt` 找到 `TestCase`/`run_tests`/`instantiate_device_type_tests`/`OpInfo` 的源码入口。
- [ ] 我能说明 `run_test.py --help` 失败的原因（缺 expecttest）与修复方向，不把环境失败当代码错误。
- [ ] 我能指出哪些命令在本机是 `guided`，并写出正确的官方命令与源码依据。

## 延伸阅读

- **[PyTorch `CONTRIBUTING.md:229-307`](/data/pytorch/CONTRIBUTING.md)**：读 editable install、构建排错、`SKBUILD_EDITABLE_REBUILD`、符号链接与 `ninja` 流程；这是本章构建入口的原始依据。
- **[PyTorch `CONTRIBUTING.md:468-528`](/data/pytorch/CONTRIBUTING.md)**：读 Spin 的构建/lint/test/regenerate 命令，并对照 `pyproject.toml:761-771` 与 `.spin/cmds.py:469-474` 确认 `spin fixlint`，练习识别文档遗漏。
- **[PyTorch `CONTRIBUTING.md:530-615`](/data/pytorch/CONTRIBUTING.md)**：读 Python 单测、pytest 定位、CI 在 `test/` 目录运行、C++ gtest 入口；为 Ch 19/21 做铺垫。
- **[PyTorch `cmake/Codegen.cmake:243-285`](/data/pytorch/cmake/Codegen.cmake)**：读 `python -m torchgen.gen` 的真实调用参数与 `--generate`/`--dry-run` 流程；与 `torchgen/gen.py:2886-2915` 和 Ch 04 一起读。
- **[PyTorch `CONTRIBUTING.md:1627-1648`](/data/pytorch/CONTRIBUTING.md)**：读 lintrunner 与 `spin lint/quicklint/quickfix`；对照 `.spin/cmds.py:469-474` 与 `.lintrunner.toml:426-428` 的 `NATIVEFUNCTIONS`，理解 `fixlint` 与 YAML lint 的关系。

→ [Ch 04 native_functions.yaml 与 torchgen 流水线](./04-native-functions-yaml-and-torchgen.md)
