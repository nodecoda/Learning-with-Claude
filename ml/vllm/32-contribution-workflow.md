# Ch 32 — 改动实战：从定位到提交

> **目标**：把“读懂了源码”变成“能安全地改一处、证明它没坏、写出可审阅的 PR”。你会知道 v0.35.0 的贡献文档、测试体系、哪些命令能在 CPU 无 GPU 的机器上跑，以及一个真实 patch 从失败用例到 `patch --dry-run`、`py_compile`、pytest 通过的完整闭环。

> **环境**：Python 3.14.4、`vllm 0.35.0+cpu`（已安装 wheel）、`pytest 9.2.0`、源码克隆 `.scratch/vllm-src-v0.35.0`（commit `4cc0dd4`）；无 GPU，无 CUDA 编译工具链，未安装 `pre-commit` / `ruff` / `mypy` / `tblib`。需要源码编译、GPU 或安装额外开发依赖的步骤标 `guided`。

## 为什么需要这个？

会读源码不等于会改源码。真正提交一个 vLLM 改动，通常要面对五个问题：

1. **改哪里？** 上一章给了入口和文件地图，但一个 issue 往往需要同时改实现、测试、配置或文档。
2. **怎么验证没坏？** vLLM 的测试目录有 641 个 `tests/v1` 文件（约 31.0 万行），不可能全跑；必须选相关子集，并知道哪些依赖 GPU 或编译扩展。
3. **怎么在 CPU 机器上迭代？** 本机装的是 CPU wheel（编译好的二进制），不能修改 `csrc/` 后立刻生效；要区分“纯 Python 可以改”和“需要源码构建/GPU”的路径。
4. **如何写一个会被维护者接受的 PR？** vLLM 有贡献文档、PR 模板、DCO sign-off、ruff/mypy/pre-commit、CI 失败归属判断流程；PR 描述里要写可验证结果和测试证据。
5. **如何避免“我改了，但默认用户全被影响”？** 需要最小影响面、失败用例先行、兼容性检查与清晰的风险说明。

历史背景也有用：vLLM 迭代速度快（两周一个 release，见 `docs/contributing/release_process.md`），版本间路径与配置会迁移。例如 v0.35.0 里 `vllm.entrypoints.openai.api_server` 已标记弃用，启动逻辑迁到 `vllm/entrypoints/launchers/`；这意味着“照抄两年前博客里的修改路径”经常会把 PR 送到错误的文件。**以当前 tag 的源码、测试与贡献文档为准**，这是能持续贡献的前提。

## 先建立直觉

把一次贡献想成一次“改发动机”的流程，不是打开盖子拧一颗螺丝：

```
issue / 自己发现的问题
        │
        ▼
① 复现与记录 ─── 版本(0.35.0 / commit)、模型、参数、最小输入、真实报错
        │
        ▼
② 写失败测试 ─── 旧代码上 FAIL；能区分“新行为”与“偶然通过”
        │
        ▼
③ 最小 patch ─── 只改一个行为点；共享接口改动要同步所有实现/调用方
        │
        ▼
④ 本地验证 ──── 目标单测通过 + py_compile +（有工具时）ruff/mypy/pre-commit
        │
        ▼
⑤ 提交 PR ────── DCO sign-off → PR 模板(Motivation/Modifications/Result) → CI
        │
        ▼
⑥ 处理 CI ────── 区分自己造成的失败 vs 已登记的 CI 不稳定（见 docs/contributing/ci/failures.md）
```

对应到本章的实操版：

```
旧代码 ──pytest──▶ 1 failed, 3 passed      （负例证明测试抓得住 bug）
  │
  ├─ 生成 unified diff → patch --dry-run → patch -p1
  │
补丁后 ──py_compile──▶ exit 0
  │
  └─pytest──▶ 4 passed                     （新行为成立，旧用例不回归）
```

本机不能对 `csrc/` 重新编译，不能运行 CUDA graph/FlashAttention/多卡测试；但**纯 Python 的调度、KV 管理、配置、输出处理逻辑**可以在源码树上改，并用 `PYTHONPATH` 指向源码、按需加 `--noconftest` 跑相关 CPU 测试。这就是本章的实操边界。

## 贡献文档与仓库规范（先核对真实位置）

### `CONTRIBUTING.md` 在哪里？

这里有一个容易踩的版本差异：**v0.35.0 根目录没有 `CONTRIBUTING.md`**。实际有两个入口：

- `.github/CONTRIBUTING.md`：只有一句指向官方文档页的入口说明；
- `docs/contributing/README.md`：真正的贡献指南（贡献方式、job board、开发环境、lint、文档）。

核对命令（实测）：

```bash
cd .scratch/vllm-src-v0.35.0
ls CONTRIBUTING.md 2>&1
cat .github/CONTRIBUTING.md
```

```text
ls: cannot access 'CONTRIBUTING.md': No such file or directory
# Contributing to vLLM
You may find information about contributing to vLLM on [docs.vllm.ai](https://docs.vllm.ai/en/latest/contributing).
```

`docs/contributing/README.md:3-8` 把贡献分为报告 issue、新增/请求模型支持、建议/实现新功能、改进文档/教程；`:14-21` 列出 Good first issues 与 New model requests 的入口。第一次贡献者先看这两处，避免直接上来改核心调度器。

### 开发环境与本地工具链（`guided`）

`docs/contributing/README.md:27-86` 给出的流程包括：

- 仅改 Python：`VLLM_USE_PRECOMPILED=1 uv pip install -e .`，随后 `vllm download-kernels`；
- 同时改 Python 与 CUDA/C++：先装 CUDA 版 torch，再装 `requirements/build/cuda.txt` 中除 torch 外的构建依赖，最后 `uv pip install -e . --no-build-isolation`；
- lint：`pre-commit install` 安装 Git hook，`pre-commit run -a` 跑全量检查。

这些命令需要 `uv`、开发依赖、可能的 CUDA 工具链与大量下载，本课程环境没有安装这些工具（实测 venv 中没有 `pre-commit`、`ruff`、`mypy`），因此**源码 editable 安装与全量 lint 标 `guided`**，不在本机伪造输出。你可以把 Python 代码改动与测试先在 `.scratch/vllm-src-v0.35.0` + `PYTHONPATH` 下验证，再到有开发工具的环境跑完整钩子。

本机实际安装的工具与缺失项：

```bash
cd /data/Learning-with-Claude
.scratch/vllm-env/bin/python - <<'PY'
import importlib.util
for name in ("pytest", "tblib", "ruff", "pre_commit", "mypy"):
    print(name, bool(importlib.util.find_spec(name)))
PY
```

```text
pytest True
tblib False
ruff False
pre_commit False
mypy False
```

### DCO、PR 模板与 pre-commit 钩子

- **DCO**：源码根有 `DCO` 文件（Developer Certificate of Origin 1.1）。提交需带 `Signed-off-by`，本地可用 `git commit -s`。`.pre-commit-config.yaml:291-302` 的 `signoff-commit` 钩子会在 `commit-msg` 阶段检查并补上 sign-off；没有正确身份信息时也可能补错，所以先确认 `git config user.name` / `user.email`。
- **PR 模板**：`.github/PULL_REQUEST_TEMPLATE.md` 要求四段：`Motivation`（问题和根因）、`Modifications`（改动点）、`Result`（可验证结果，新增/修改测试需贴 **exact pytest summary** 与 commit SHA）、可选 `Details`。底部 checklist 还包括 Design Fit、Testing and Validation、Code Quality and Style、PR Contents。
- **pre-commit**：`.pre-commit-config.yaml` 默认在 `pre-commit` 与 `commit-msg` 两个阶段运行（`:1-6`）。主要钩子：

| 钩子 | 配置位置 | 作用 |
|---|---|---|
| `ruff-check` / `ruff-format` | `.pre-commit-config.yaml:11-17`，ruff v0.17.2 | Python lint 与格式化 |
| `typos` | `:18-22` | 拼写检查 |
| `clang-format` | `:23-29` | C++/CUDA 格式 |
| `markdownlint-cli2` | `:30-35` | 文档格式 |
| `mypy`（Python 3.11） | `:45-52` | 旧版本 Python 类型检查 |
| `signoff-commit` | `:291-302` | 检查 DCO sign-off |
| `check-spdx-header` | `:303-307` | 检查 SPDX 头 |
| `check-root-lazy-imports` 等本地钩子 | `:308` 起 | 仓库特定的导入/文件规则 |

`pyproject.toml` 里，`[tool.ruff.lint]` 从 `:67` 开始定义规则集；`[tool.mypy]` 在 `:109` 起；`[tool.pytest.ini_options]` 在 `:122` 起。**配置存在不等于本机已装工具**：提交前必须在有工具的环境跑 `pre-commit run`，或者在 CI 中让失败暴露出来后再修。

### 提交 PR 的最小礼仪

- **每个 PR 只做一件事**：不要在一个 bugfix 里顺手重构 scheduler，除非 issue 需要；PR 模板明确要求 “Minimizes impact on core components”。
- **结果写证据，不写形容词**：例如“直接测试旧代码 `1 failed, 3 passed`，补丁后 `4 passed`”，比“我修好了”有用。
- **默认行为变更要显式论证**：影响公共接口、默认配置、调度策略时，说明为什么不会破坏现有用户，并检查是否需要 config 开关/版本说明。
- **CI 失败先归类**：`.github` 下的 CI 通过 Buildkite 跑；`docs/contributing/ci/failures.md` 给出 CI 失败 dashboard 与 issue 模板。先看失败是否已在 dashboard 登记、是否与你的改动文件相关、是否只在特定硬件/后端；不要盲目重跑几百次。

## 测试体系地图

### 目录与规模（本机 `find` / 脚本统计）

| 路径 | 内容 | 本机统计 |
|---|---|---|
| `tests/conftest.py` | 全局 fixture、session 级清理、模型/处理器测试辅助 | 2,122 行 |
| `tests/v1/core/` | 调度器、KV cache、前缀缓存、encoder cache 的单元/集成测试 | 26 个 Python 项（含 `prefix_cache/` 4 个测试文件） |
| `tests/v1/core/test_scheduler.py` | 调度主测试，核心纯 CPU 调度用例 | 10,007 行；`pytestmark = pytest.mark.cpu_test`（`:116`）；本机收集到 328 个测试 |
| `tests/v1/engine/` | `EngineCore`、`EngineCoreClient`、输入/输出处理器、async engine | 29 个 `test_*.py` 文件，另有 `conftest.py` |
| `tests/v1/attention/`、`tests/v1/worker/`、`tests/kernels/` | attention backend、worker、CUDA/Triton kernel | 多数需要 GPU/编译扩展，`guided` |
| `tests/v1/kv_connector/`、`tests/v1/kv_offload/` | KV connector、offload、PD 分离 | 依赖后端或 mock；部分可纯 Python |
| `tests/models/` | 模型前向/精度/量化测试 | 需要模型权重与 GPU，`guided` |

`pyproject.toml:122-133` 登记了测试 marker，常用：

- `cpu_test`：CPU-only 测试（如 `test_scheduler.py` 整体标记）；
- `cpu_model`：模型测试的 CPU 子集；
- `core_model`：每个 PR 都跑的模型核心测试；
- `slow_test`、`split`、`distributed`、`optional`。

marker 用于 CI 选择测试子集；本地用 `-m` 或 `-k` 缩小范围。注意本机没有完整的 dev 依赖，直接跑整个 `tests/` 会卡在全局 `conftest.py` 的导入上。

### 本机 `pytest` 的真实障碍

直接收集 `tests/v1/core/test_scheduler.py` 时，pytest 会加载 `tests/conftest.py`。该文件第 7 行：

```text
tests/conftest.py:7: from tblib import pickling_support
```

本机 venv 没安装 `tblib`，所以第一次收集失败（实测）：

```bash
cd /data/Learning-with-Claude
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
PYTHONPATH=$PWD/.scratch/vllm-src-v0.35.0 \
.scratch/vllm-env/bin/python -m pytest \
  .scratch/vllm-src-v0.35.0/tests/v1/core/test_scheduler.py \
  -k test_add_requests --collect-only -q -p no:cacheprovider
```

```text
ImportError while loading conftest '/data/Learning-with-Claude/.scratch/vllm-src-v0.35.0/tests/conftest.py'.
.scratch/vllm-src-v0.35.0/tests/conftest.py:7: in <module>
    from tblib import pickling_support
E   ModuleNotFoundError: No module named 'tblib'
```

两种处理方式：

1. **可选（不在本机执行）**：在开发环境安装完整测试依赖（按仓库 `requirements/test/` 和官方贡献指南），让 `conftest.py` 正常工作；这是 CI 的做法，标 `guided`。
2. **本章采用**：对不依赖 `conftest.py` fixture 的纯单元测试使用 `--noconftest`，同时**只在指定文件/测试范围内**运行。这样不会假装跑过完整测试集，也能验证选中的纯函数/调度逻辑。

### CPU 可跑的命令与真实结果

本章实测选中 `test_scheduler.py` 里 3 个纯调度测试，跳过 conftest：

```bash
cd /data/Learning-with-Claude
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
PYTHONPATH=$PWD/.scratch/vllm-src-v0.35.0 \
.scratch/vllm-env/bin/python -m pytest \
  .scratch/vllm-src-v0.35.0/tests/v1/core/test_scheduler.py \
  -k 'test_add_requests or test_finish_request or test_get_num_unfinished_requests' \
  -q -p no:cacheprovider --noconftest
```

```text
...                                                                      [100%]
3 passed, 325 deselected, 1 warning in 8.96s
=============================== warnings summary ===============================
.scratch/vllm-src-v0.35.0/vllm/__init__.py:7
  /data/Learning-with-Claude/.scratch/vllm-src-v0.35.0/vllm/__init__.py:7: RuntimeWarning: Failed to read commit hash:
  No module named 'vllm._version'
    from .version import __version__, __version_tuple__  # isort:skip
```

三个测试分别覆盖：`add_request` 后请求进入 `scheduler.requests` 与 `waiting`；`finish_requests` 后请求被移除、`waiting` 长度递减；`get_num_unfinished_requests` 随 finish 递减。它们是纯调度对象操作，不启动 EngineCore，不加载模型。

`--noconftest`、`PYTHONPATH` 和 `LD_PRELOAD` 三者的作用不同，别混为一谈：

| 设置 | 解决什么 | 不解决什么 |
|---|---|---|
| `PYTHONPATH=$PWD/.scratch/vllm-src-v0.35.0` | 让 `import vllm` 优先指向源码树，而非 site-packages wheel | 不安装缺失依赖；不编译 `csrc/` |
| `--noconftest` | 跳过 `tests/conftest.py`，绕开未安装的 `tblib` 等全局 fixture | 不会自动提供 fixture；只适合不依赖 conftest 的用例 |
| `LD_PRELOAD=.../libiomp5.so` | 给 vLLM CPU wheel 提供 Intel OpenMP 运行时 | 对纯静态脚本无影响；不要省略在 vLLM 运行时脚本中 |
| `TRITON_DEFAULT_BACKEND=cpu` | 规避本机可见 NVIDIA 驱动 + CPU torch 的 Triton 选择问题（issue #62484） | 不解决 GPU/编译后端缺失 |

### 哪些能跑、哪些必须 `guided`

| 改动/测试类型 | 本机 CPU 无 GPU 能否验证 | 原因与做法 |
|---|---|---|
| 调度器纯逻辑（队列、token budget、finish/abort） | 能（选中测试 + `--noconftest`） | 不依赖模型前向；参考 `test_scheduler.py` 的 `create_scheduler` / `create_requests` |
| KV 管理/prefix hash 纯逻辑 | 能 | `test_kv_cache_utils.py`、`tests/v1/core/prefix_cache/` 里部分测试可直接跑；先确认是否依赖 conftest fixture |
| 配置校验/EngineArgs 纯逻辑 | 多数能 | 需要完整 `tests/config/` 依赖；无 conftest 时选纯函数用例 |
| `ModelRunner.prepare_inputs` 张量拼装 | 部分能（CPU/纯张量） | x86 CPU 继承 `GPUModelRunner`；注意 `torch` CPU 版不支持 CUDA tensor；attention metadata 与 backend 选择相关测试常需平台 mock |
| Attention backend / Triton / CUDA kernel | 不能，必须 `guided` | 需要 GPU（≥ CC 7.5）、CUDA/Triton 编译环境；本机 GTX 1050 CC 6.1 不满足 vLLM 0.35.0 要求 |
| `csrc/` C++/CUDA 源码修改 | 不能，必须 `guided` | 当前安装的是编译好的 wheel；需源码构建（`uv pip install -e .` / CMake / CUDA 工具链） |
| 多进程/多卡 TP/PP、PD 分离、KV connector 远端 | 不能，必须 `guided` | 需要多进程/多卡/外部存储；本机可用纯拓扑/配置计算做前置验证 |
| 完整 `pytest tests/v1/core/` | 当前 venv 不行（缺 `tblib` 等 dev 依赖）；装齐依赖后 `guided` | 不伪造“全量通过”；本章只报告选中的 3 个测试结果 |
| 前端 `vllm serve` 端到端 smoke | 能跑但耗时/占内存（Ch 25/26） | 用 opt-125m + 小 `max_model_len`；与本章 patch 验证分开进行 |

## 小 patch 实战：`remove_all` 的重复项

### 怎么选一个适合演示的改动

本章选 `vllm/v1/core/sched/utils.py:65` 的 `remove_all`。它的 docstring 说 “Remove all items from a list that are in the items_to_remove set”，但单元素快路径在 `:88-93` 调 `lst.remove(item)` 只删除**第一个**匹配项。调用方在 `scheduler.py:2725`、`:3286` 用它从 `self.running` 移除请求；当 `items_to_remove` 只有一个 request 时走快路径。这个例子具备教学价值：

- 是调度热路径旁边的纯函数，容易写单元测试；
- 有清晰契约（docstring）与潜在边界（列表中有重复项）；
- 能展示“旧代码上失败 → 补丁后通过”的负例；
- 打补丁后还会产生一个 lint 细节：移除 `contextlib.suppress` 后 `import contextlib` 变成未使用，需同步删掉。

**重要声明**：这是一个候选 patch 演示，不是已经过上游确认的 issue。真要提交 PR，先确认维护者是否认为 `remove_all` 的重复项行为值得改、调用方是否依赖“只删第一个”。本章的“小 patch”用于练流程，不代替 issue 讨论。

原始代码（源码依据 `vllm/v1/core/sched/utils.py:65-95`，节选）：

```python
def remove_all(lst: list, items_to_remove: set) -> list:
    """Remove all items from a list that are in the items_to_remove set.
    ...
    """
    if not items_to_remove:
        return lst

    if len(items_to_remove) == 1:
        # Fast path for single item removal (most common case)
        item = next(iter(items_to_remove))
        with contextlib.suppress(ValueError):
            lst.remove(item)
        return lst
    # For multiple items, use list comprehension
    return [item for item in lst if item not in items_to_remove]
```

### 可运行脚本：`32_patch_workflow.py`

脚本 `ml/vllm/code/32_patch_workflow.py` 在临时目录完成全部动作，不修改 `.scratch/vllm-src-v0.35.0`：

1. 读取源码文件并校验代码块匹配 v0.35.0；
2. 生成 `a/...`、`b/...` 的 unified diff；
3. 在旧代码上跑 pytest，要求失败；
4. 用 `patch --dry-run -p1` 检查、再 `patch -p1` 应用；
5. 对补丁后文件跑 `python -m py_compile`；
6. 再跑 pytest，要求全部通过；
7. 对比补丁前后源文件的 SHA-256，证明源码树只读未改。

运行（仓库根目录，实测）：

```bash
cd /data/Learning-with-Claude
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/32_patch_workflow.py
```

真实输出（节选）：

```text
== 1) diff（vllm/v1/core/sched/utils.py）==
--- a/vllm/v1/core/sched/utils.py
+++ b/vllm/v1/core/sched/utils.py
@@ -1,6 +1,5 @@
 # SPDX-License-Identifier: Apache-2.0
 # SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-import contextlib
 from collections.abc import Sequence
@@ -88,8 +87,7 @@
     if len(items_to_remove) == 1:
         # Fast path for single item removal (most common case)
         item = next(iter(items_to_remove))
-        with contextlib.suppress(ValueError):
-            lst.remove(item)
+        lst[:] = (entry for entry in lst if entry != item)
         return lst
     # For multiple items, use list comprehension
     return [item for item in lst if item not in items_to_remove]

== 2) 旧代码先跑测试（负例应失败）==
pytest exit=1  1 failed, 3 passed in 5.11s
== 3) patch --dry-run 与正式应用 ==
dry-run exit=0  checking file vllm/v1/core/sched/utils.py
apply   exit=0  patching file vllm/v1/core/sched/utils.py
== 4) 语法检查（py_compile）==
py_compile exit=0  ok (no output)
== 5) 新代码再跑测试（应通过）==
pytest exit=0  4 passed in 4.31s
== 6) 源码树只读检查 ==
target sha256[:12] before=751ec81a7d73 after=751ec81a7d73 untouched=True
```

测试文件里测了 4 个行为：重复项在单元素删除时全部移除且原地修改、多个目标返回新列表、目标不存在时不变、空集合返回原列表。关键负例（在旧代码会 fail，新代码 pass）：

```python
def test_remove_all_removes_every_duplicate_in_place():
    mod = load_module()
    items = ["a", "b", "a", "c"]
    result = mod.remove_all(items, {"a"})
    assert result is items
    assert items == ["b", "c"]
```

旧代码结果 `['b', 'a', 'c']`，断言失败；新代码结果 `['b', 'c']`，通过。其他 3 个测试在旧代码上本来就通过，说明补丁没有破坏旧契约（包括“单目标原地修改”和“多目标返回新列表”）。

时间数字来自本机共享机器，仅作“两条命令大致跑了多久”的示例；关键证据是 `1 failed, 3 passed` → `4 passed` 和 `untouched=True`。

### 如果要把补丁真正应用到 clone（`guided` 提示）

在个人工作分支里，你可以直接对 clone 打 patch，然后跑：

```bash
cd .scratch/vllm-src-v0.35.0
git checkout -b fix-remove-all-duplicates
# 编辑 vllm/v1/core/sched/utils.py（或 git apply /path/to/0001-*.patch）
python -m py_compile vllm/v1/core/sched/utils.py
git diff --check
git status --short
```

若已安装开发工具，还应运行 `ruff check vllm/v1/core/sched/utils.py`、`ruff format --check ...`、相关 pytest（`tests/v1/core/test_scheduler.py` 或新增测试所在文件），并检查 `.pre-commit-config.yaml` 里的钩子。**本章不修改共享 clone，也不运行 `pip install -e .`**；需要 editable 安装与全量钩子时，在有开发依赖的环境按 `docs/contributing/README.md` 操作（`guided`）。

## 底层机制：import 解析、conftest 与编译边界

### 为什么 `PYTHONPATH` 能决定测的是哪份代码

Python 导入 `vllm` 时按 `sys.path` 顺序搜索。仓库根目录运行脚本/测试时：

- 默认 `sys.path` 中通常有 site-packages，`import vllm` 指向 `.scratch/vllm-env/.../site-packages/vllm`（wheel）；
- 设置 `PYTHONPATH=$PWD/.scratch/vllm-src-v0.35.0` 后，源码树排在 site-packages 前面，`import vllm` 指向源码。
- 源码树里没有 `vllm._version` 模块，所以 `vllm/__init__.py:7` 会打印 `RuntimeWarning: Failed to read commit hash: No module named 'vllm._version'`；这是源码运行时的已知 warning，不影响纯 Python 调度测试，但提示你确实加载了源码而不是 wheel。

如果想确认当前进程加载的是哪个 `vllm`：

```bash
cd /data/Learning-with-Claude
PYTHONPATH=$PWD/.scratch/vllm-src-v0.35.0 \
.scratch/vllm-env/bin/python -c "import vllm; print(vllm.__file__)"
```

本机默认加载 wheel 时输出 `/data/Learning-with-Claude/.scratch/vllm-env/lib/python3.14/site-packages/vllm/__init__.py`；加上 `PYTHONPATH` 会指向 `.scratch/vllm-src-v0.35.0/vllm/__init__.py`。测试或调试前先确认目标，避免“我改了源码但测试跑的是旧 wheel”或“我修了 wheel，clone 还是旧的”。

### 为什么 `--noconftest` 是权宜而不是常态

`tests/conftest.py` 不只导入 `tblib`，还提供 session 级的 `llm` fixture、模型/分布式/清理逻辑，并在收集阶段处理 `optional`、`cpu_test` 等标记。`--noconftest` 跳过这些，因此：

- 纯函数/纯调度测试（例如只构造 `Scheduler`）能跑；
- 依赖 fixture、模型下载、分布式初始化、全局清理的测试会报 fixture 不存在或行为不完整；
- 这不是取代 CI 的方式；提交 PR 前仍要在安装好开发依赖的环境跑完整的相关测试。

### 为什么 wheel 不能直接验证 C++/CUDA 改动

`pip show vllm` 显示的本机版本是 `0.35.0+cpu`，它是 GitHub release 的 manylinux CPU wheel；`.so` 扩展已经编好，源码树 `csrc/` 里只有源代码。因此：

- 改纯 Python 文件，`PYTHONPATH` 指向源码树即可验证控制流（只要不触发依赖编译扩展的分支）；
- 改 `csrc/`、CUDA/Triton kernel、或要让 editable install 重新生成扩展，必须走源码构建，常见入口是 `docs/contributing/incremental_build.md` 与 `docs/contributing/README.md` 的 “Developing”；
- 本机没有可用的 vLLM GPU 运行路径（GTX 1050 是 CC 6.1，低于要求 7.5；PyTorch 也是 CPU 版），所有 GPU/编译测试均为 `guided`。

## 对比与取舍

| 方案 | 优点 | 代价/边界 | 适用场景 |
|---|---|---|---|
| 源码树 + `PYTHONPATH` + `--noconftest` | 不安装、不编译、快速验证纯 Python 逻辑 | 缺 dev 依赖与 fixture；不能验证扩展/GPU | 本章调度/KV/配置类小改动 |
| editable 安装（`VLLM_USE_PRECOMPILED=1 uv pip install -e .`） | `import vllm` 直接指向源码，可调用已编译/预编译内核 | 需要 `uv` 与完整开发环境；可能缺 GPU kernel；`guided` | 本地长期开发、运行较完整测试 |
| 从源码编译安装（CUDA/C++） | 能验证 `csrc/` 改动与 GPU kernel | 需要 CUDA 工具链、长时间编译、GPU；`guided` | kernel、量化、attention backend 改动 |
| 临时副本（脚本 32） | 不动 clone、可重复、自动证明负例 | 只适合小文件/纯函数；不覆盖跨文件交互 | 演示流程、CI 前快速自检 |
| 修改共享 clone | 接近真实开发 | 容易留下 WIP；多个 agent 并行时会互相污染 | 仅在自己的分支或隔离 worktree 使用 |
| 直接运行全套 `tests/` | 覆盖最广 | 本机缺依赖、耗时、GPU/模型资源重 | CI/有 GPU 的开发机 |

## 踩雷集锦

1. **错误直觉：“我改了 `.scratch/vllm-src-v0.35.0`，下次 `python` 运行就自动生效。”**
   **正确认识**：只有在 `PYTHONPATH` 或 editable 安装让源码排在 site-packages 前面时才生效。先跑 `python -c "import vllm; print(vllm.__file__)"` 确认；本章用 `PYTHONPATH` 明确指定源码，避免改错对象。

2. **错误直觉：“`pytest tests/v1/core/test_scheduler.py` 直接跑就行。”**
   **正确认识**：本机 `conftest.py:7` 依赖 `tblib`，缺失时 pytest 在收集阶段就失败。要么安装完整 dev 依赖（`guided`），要么只对不依赖 conftest fixture 的纯逻辑测试用 `--noconftest` 并明确说明验证范围。

3. **错误直觉：“wheel 里能改 `csrc/`，或者 `pip install -e .` 立刻能编好 CUDA。”**
   **正确认识**：本机 `0.35.0+cpu` 是预编译 wheel；`csrc/` 修改需要源码构建与工具链。把纯 Python 改动和扩展/GPU 改动分开验证，不要用一个 `py_compile` 冒充 kernel 验证。

4. **错误直觉：“vLLM 根目录一定有 `CONTRIBUTING.md`，打开它就知道流程。”**
   **正确认识**：v0.35.0 根目录没有该文件；入口是 `.github/CONTRIBUTING.md`（短跳转）与 `docs/contributing/README.md`。同理，`api_server.py` 在本版本已经迁移到 `entrypoints/launchers/`；以 tag 内实际文件为准。

5. **错误直觉：“新代码能跑过测试，就说明改动正确。”**
   **正确认识**：需要证明测试在**旧代码上失败**，否则可能是测试没覆盖到 bug，或改动没有实际生效。脚本 32 先输出 `1 failed, 3 passed`，再输出 `4 passed`，并提供 `source untouched=True` 证据。

6. **错误直觉：“PR 描述写‘修复了 bug，测试通过’即可。”**
   **正确认识**：PR 模板要求 Motivation / Modifications / Result；测试结果要贴 exact pytest summary 与 commit SHA，说明根因、权衡、影响面。DCO sign-off、SPDX header、lint 格式也在 pre-commit/CI 里有对应检查。

## 进阶：CI 失败排查与 PR 质量

### 失败归类顺序

1. **本地复现是否一致**：用相同 Python 版本（CI 主要用 Python 3.14，见 `docs/contributing/README.md` 的 tip；mypy 用 3.11）、相同依赖、相同命令；如果在源码树运行，确认 `PYTHONPATH` 与 editable 安装没有混用。
2. **格式/lint/type 失败**：看 `.pre-commit-config.yaml` 的钩子 id。ruff 的自动修复可能改文件，提交前重新 `git diff` 检查；SPDX header 缺失、未使用 import（如本章 patch 删掉 `contextlib` 使用后要删 import）是常见低级错误。
3. **测试失败**：先判断是否由改动文件引起；看失败断言、堆栈、是否只在本机/特定 GPU/特定后端出现。`docs/contributing/ci/failures.md` 提供 CI failure dashboard 与已登记失败查询方式；先查是否已知基础设施失败，再开 issue 或修代码。
4. **资源/超时失败**：GPU 测试、模型下载、编译缓存、多进程端口冲突等常表现为超时或 OOM；检查是否触发了不该跑的 marker、是否缺 `VLLM_*` 环境配置、是否需要清理残留进程。
5. **PR 描述与证据**：失败修完后，把最终 `pytest` 摘要（通过数、失败数、时间、命令）和 commit SHA 更新到 PR 模板的 `Result`；如果测试未能在本地运行，明确写原因与 CI 证据，别省略。

### 性能相关改动至少要说清三件事

- **基准条件**：模型、硬件、batch/并发、prompt/output 长度、是否 streaming、是否开启 APC/chunked prefill/spec decode、是否 warmup。
- **对比方法**：同一台机器、同一配置、足够重复次数；区分稳态与启动/编译时间。vLLM 文档提醒 profiler/初次编译会显著影响数字。
- **正确性证据**：性能改动不能只看吞吐；还要验证输出一致（greedy/固定 seed）、调度状态与指标不异常、没有 preemption 激增或 KV 浪费。

### 哪些文件不要乱动

- `docs/` 的自动生成/索引文件、`.github/` 的 CI 配置、`requirements/` 编译锁、`csrc/` 大范围重构，都有专门钩子与维护者规则；第一次贡献先从实现文件 + 对应测试入手。
- 修改公共接口（如 `SchedulerInterface`）时，`grep -rn` 找到所有实现与调用方，更新类型/测试；不要只改一处让 import 在其他模块失败。

## 动手练习

1. 运行 `32_patch_workflow.py`，把补丁里的测试改成“只测单元素无重复项”，观察旧代码是否也会通过；解释为什么这样的测试无法作为负例。
2. 手动在临时目录构造一个错误 patch（例如上下文行不匹配），运行 `patch --dry-run -p1`，记录失败输出；再修正 diff 使其通过。
3. 在源码 clone 上运行本章的 3 个调度测试命令；再加一个 `-k` 选择 `test_max_num_active_seqs_caps_admission`，记录收集/运行结果。若遇到缺 fixture，分析是 conftest 依赖还是测试本身依赖。
4. 打开 `vllm/v1/core/sched/utils.py` 全文，找出另一个可独立写单元测试的纯函数（例如 `check_sequence_repetition`），写出 3 个测试用例：正常、边界、错误参数。先不修改源码，只写测试并运行。
5. 阅读 `.github/PULL_REQUEST_TEMPLATE.md` 与 `docs/contributing/ci/failures.md`，为本章 `remove_all` 模拟写一段 PR 描述：Motivation / Modifications / Result / 验证命令 / 影响面 / 未验证项（用中文，不夸大）。
6. 检查 `git status` 与 `git diff` 是否包含临时文件；练习用 `git diff --check` 检查空白错误，并说明为什么临时验证脚本不应混进提交。

## 本章重点整理

- v0.35.0 的贡献指南入口是 `.github/CONTRIBUTING.md`（短跳转）与 `docs/contributing/README.md`；根目录没有 `CONTRIBUTING.md`。PR 模板在 `.github/PULL_REQUEST_TEMPLATE.md`，DCO 在根 `DCO`，sign-off 钩子在 `.pre-commit-config.yaml:291`。
- 测试体系以 `tests/v1/core/`、`tests/v1/engine/`、`tests/v1/attention/` 等组织；`tests/v1/core/test_scheduler.py` 有 10,007 行、328 个测试用例（本机收集），文件级 `pytestmark = pytest.mark.cpu_test`；全局 `tests/conftest.py` 有 2,122 行。
- 本机直接跑测试会被 `tests/conftest.py:7` 的 `tblib` 依赖卡住；安装完整 dev 依赖是 `guided`。纯逻辑测试可用 `PYTHONPATH=...` + `--noconftest` 限定范围运行；本章实测 3 个调度测试通过（`3 passed, 325 deselected`）。
- 小 patch 闭环：旧代码负例失败 → unified diff → `patch --dry-run` → `patch -p1` → `py_compile` → 新代码测试通过 → 源码树保持只读（`untouched=True`）。
- wheel 是预编译二进制；修改 `csrc/`/CUDA kernel 或需要 editable 安装/全量 lint 时，需完整源码构建与 dev 工具链（`guided`）。
- PR 提交要写可复现结果、精确 pytest 摘要与 commit SHA；DCO sign-off、ruff/mypy/pre-commit、CI failure dashboard 都在仓库配置中有对应入口。

## 自我检核

- [ ] 不看资料，说明 `PYTHONPATH`、`--noconftest`、`LD_PRELOAD`、`TRITON_DEFAULT_BACKEND=cpu` 各自解决什么问题；哪一个与代码导入路径无关？
- [ ] 为什么 `tests/conftest.py` 缺失 `tblib` 时，`pytest` 在收集阶段就失败？如果只是跑一个不依赖 fixture 的纯函数，怎样最小化影响并如实说明？
- [ ] 给出一个能在旧代码失败的测试，再给出补丁后通过的结果；为什么“补丁前已经通过的 3 个测试”仍然有价值？
- [ ] 在 v0.35.0 中，贡献指南和 `api_server` 的真实位置分别是什么？为什么按两年前的博客路径改会出错？
- [ ] 如果一个改动只改了纯 Python 调度器，列出你的本地验证清单；如果同时改了 `csrc/`，再补哪几步（标 guided）？
- [ ] 你会怎样写 PR 的 Result 段？至少包含哪三类信息（测试摘要/commit、复现条件、未验证项）？
- [ ] 脚本 32 的补丁为什么要同时删除 `import contextlib`？如果忘了删，在 CI 中可能由哪个钩子报什么错？
- [ ] 举一个“CI 失败不是你造成的”的判断流程；`docs/contributing/ci/failures.md` 能提供什么证据？
- [ ] 如果你要改 `SchedulerInterface`，如何确保所有实现与调用方都被覆盖？写出检索和验证方法。
- [ ] 为什么用临时副本做 patch 演示比直接改共享 clone 更安全？什么情况下临时副本又会掩盖问题？

## 延伸阅读

1. **[vLLM 贡献指南（v0.35.0 `docs/contributing/README.md`）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/contributing/README.md)**
   - **读哪里**：`Job Board`（`:14-21`）、`Developing`（`:27` 起）、`Linting` 与 `Documentation` 小节。
   - **能学到什么**：官方推荐的开发环境安装、pre-commit 使用、可参与的 issue 入口；和本章的本地 CPU 折中方案对照。
   - **前提知识**：会使用虚拟环境与 Git/GitHub；了解 Python 打包基础（editable install）。

2. **[vLLM `.github/CONTRIBUTING.md`（v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/.github/CONTRIBUTING.md)**
   - **读哪里**：全文只有几行，确认 v0.35.0 根目录没有 `CONTRIBUTING.md`，官方贡献入口指向 docs.vllm.ai。
   - **能学到什么**：识别文档路径随版本迁移；避免在仓库根找错文件。
   - **前提知识**：了解 GitHub 仓库常见目录约定；无额外前置。

3. **[vLLM `.pre-commit-config.yaml`（v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/.pre-commit-config.yaml)**
   - **读哪里**：`:1-54` 的 ruff/typos/clang-format/mypy 配置，`:291-312` 的 `signoff-commit`、SPDX 与本地检查。
   - **能学到什么**：CI 之前会检查什么、ruff 版本/参数是什么、DCO sign-off 如何自动补；对照本章的踩雷与 lint 说明。
   - **前提知识**：知道 Git hook 与提交元数据；了解 ruff/mypy 的基本用途。

4. **[vLLM `pyproject.toml`（v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/pyproject.toml)**
   - **读哪里**：`[tool.ruff.lint]`（`:67` 起）、`[tool.mypy]`（`:109` 起）、`[tool.pytest.ini_options]`（`:122-133`）的 markers。
   - **能学到什么**：仓库实际 lint 规则、Python 版本要求与 pytest marker 语义（`cpu_test`、`cpu_model`、`slow_test` 等）。
   - **前提知识**：用过 `pytest -m/-k`；知道 Python 项目配置的基本结构。

5. **[vLLM CI Failures 指南（v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/contributing/ci/failures.md)**
   - **读哪里**：CI failure dashboard、何时开 CI failure issue、日志抓取脚本用法。
   - **能学到什么**：PR 失败时如何区分自身回归与基础设施/已有失败，如何提供可复现证据。
   - **前提知识**：有 GitHub PR/check 的基本概念；了解 build/test 日志的阅读方式。

→ [Ch 33 全课串联与性能模型](./33-full-stack-recap.md)
