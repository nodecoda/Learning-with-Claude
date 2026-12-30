# Ch 00 — 环境、版本与证据基线

> **目标**：在打开第一个 PyTorch 源文件之前，先建立两套可复核的基线：一套是实际运行代码的 wheel（预编译二进制包）环境，一套是只读的 `/data/pytorch` 源码树；同时约定证据标签、只读纪律与 `guided`（无法在本机完整执行、只给命令与读法）边界。
> **环境/基线**：源码树 `/data/pytorch`，`version.txt = 2.17.0a0`，HEAD `fd9446a5b80c`（2026-12-22）；运行环境 `.scratch/pytorch-env`，Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version = 3136e671b665`；无 GPU，`gloo: True`，`nccl: False`。两者**不是同一快照**。
> **前置**：课程总览 [`README.md`](./README.md) 的证据约定；会使用命令行、Git 与 Python 虚拟环境。

## 0.1 为什么维护者关心

上游维护者每天做的判断，几乎都不是“这段代码写得像不像”，而是**“这条结论有没有可复核的证据”**。一个 issue 说“PyTorch 2.17 nightly 上 `torch.load` 行为变了”，一个 PR 说“我在本地跑过了”，一份 review 说“我看了源码，问题在某个 kernel 里”——如果这些说法没有绑定到明确的版本快照、命令、输出与源码行号，讨论会迅速退化成互相猜测。

本课的工作环境有两个天然会制造混淆的事实：

1. **运行的不是源码树**。本机虚拟环境里安装的是 `torch 2.16.0+cpu`，导入路径在 `site-packages/torch`；而本课引用的源码锚点来自 `/data/pytorch`，版本是 `2.17.0a0`，HEAD 为 `fd9446a5b80c`。wheel 的 `git_version` 是 `3136e671b665`，与源码 HEAD 不同。
2. **源码树是只读证据，不是实验场**。我们不会在 `/data/pytorch` 里 checkout、编译、格式化或清理文件；所有运行实验都在仓库根目录 `/data/Learning-with-Claude` 的虚拟环境里完成，所有源码阅读用 `rg`、`nl`、`sed` 只读完成。

如果不先固定这两点，后面会遇到三类典型错误：

- 把 wheel 2.16 的运行结果当作 2.17 源码树的行为；
- 把 Python traceback 里的 `site-packages/torch/...` 行号直接抄成源码锚点，而源码树的行号可能已经移动；
- 把“本机没编过 PyTorch”的步骤写成已经验证通过，制造虚假的工程证据。

所以 Ch 00 不教任何算子原理，只做一件维护者最基础的功夫：**把证据的坐标系钉死**。

## 0.2 先建立直觉

把工作环境想成两个平行的平面，中间只有一条桥——“命令 + 输出 + 锚点”：

```text
+----------------------------------+        +--------------------------------------+
| Runtime plane（运行平面）        |        | Source plane（源码平面）             |
| /data/Learning-with-Claude       |        | /data/pytorch                        |
| .scratch/pytorch-env             |        | version.txt = 2.17.0a0               |
| Python 3.14.4                    |        | HEAD = fd9446a5b80c (2026-12-22)     |
| torch 2.16.0+cpu                 |        | 22,251 tracked files                 |
| git_version 3136e671b665         |        | 5,064 Python / 5,216 C++ / 538 md    |
+----------------+-----------------+        +------------------+-------------------+
                 |                                             |
                 | 实测行为：命令输出、traceback、dispatch 表   | 源码依据：file:line
                 +----------------------+----------------------+
                                        |
                                        v
             +------------------------------------------------------+
             | 证据标签：实测 / 源码依据 / GitHub 只读快照 / guided |
             +------------------------------------------------------+
```

两个平面各有各的职责：

- 运行平面回答“**这台机器实际发生了什么**”。它可以是 2.16 wheel，也可以是未来的源码构建产物；关键是写清楚是哪一个。
- 源码平面回答“**这个快照里的代码怎么写、控制流与不变量是什么**”。它不证明运行结果，只提供代码事实。
- 桥梁回答“**我如何从一个现象走到另一个事实**”。桥必须可重走：同一仓库根目录、同一解释器、同一命令、同一输出、同一 `file:line`。

后面每一章都会重复这套结构：先给运行平面的实测，再给源码平面的落点；不能实测的部分明确标 `guided`。

## 0.3 主线：先固定基线，再讨论代码

### 0.3.1 三个坐标：路径、版本、快照

维护者报 bug 或写 PR 时，最低限度要固定三个坐标：

| 坐标 | 本课取值 | 为什么不能省 |
|---|---|---|
| 工作目录 | `/data/Learning-with-Claude` | 相对脚本路径、`PYTHONPATH`、虚拟环境都依赖它 |
| 运行环境 | `.scratch/pytorch-env/bin/python`，Python 3.14.4，`torch 2.16.0+cpu` | 决定你实际执行的是哪份 Python 与哪个 wheel |
| 源码快照 | `/data/pytorch`，`2.17.0a0`，`fd9446a5b80c`，2026-12-22 | 决定 `file:line` 指向哪棵树；HEAD 变了行号会漂移 |

这三者里，最容易混淆的是“版本号”与“git 版本”：

- `torch.__version__` 是包版本，例如 `2.16.0+cpu`；
- `torch.version.git_version` 是构建该 wheel 时的提交，例如 `3136e671b6655d0fc6b0ac390914ce030fdb473c`；
- `/data/pytorch/version.txt` 是源码树的开发版本，例如 `2.17.0a0`；
- `/data/pytorch` 的 `git rev-parse HEAD` 是 `fd9446a5b80c012863668b0483f9807d93730be8`。

只有把四者都写出来，才能明确“运行结果属于 wheel，源码引用属于另一份快照”。这也是 Ch 00 的实测脚本会同时打印运行平面与源码平面的原因。

### 0.3.2 四种证据标签

本课所有结论都带证据等级。写作和做实验时，按下表标注，不允许混用：

| 标签 | 含义 | 本课中的例子 | 可以推出什么 | 不能推出什么 |
|---|---|---|---|---|
| **实测** | 在本机指定环境真实运行命令得到的输出 | `00_probe_baseline.py` 的 JSON；`pytest --version`；`torch._C._dispatch_dump` | 本机该环境下、该输入实际观察到的行为 | 不能直接推出 2.17 源码树或 CUDA 构建的行为 |
| **源码依据** | 在 `/data/pytorch` 用 `rg -n` / `nl -ba` 核对过的 `file:line` | `torch/serialization.py:1569`；`aten/src/ATen/native/Activation.cpp:518` | 该源码快照里存在的代码结构与控制流 | 不能证明本机 wheel 运行的就是这行代码 |
| **GitHub 只读快照** | 通过 `gh pr view` / `gh api` 等只读命令在某一时刻读到的远端状态 | PR `210436` 在 2026-12-30 的状态与标签 | 该时刻的远端元数据 | 不是离线可复现实验；时刻之后可能变化 |
| **guided** | 需要完整重编 PyTorch、GPU/多机、NCCL、内部构建或本机缺失的工具链，当前环境无法真实执行 | `pip install -e . -v --no-build-isolation`；CUDA/ROCm 测试；`spin`；`lintrunner` | 我们给出命令、源码读法、预期结构与验证清单 | 不能声称“本机通过”；不附伪造日志 |

配套还有两个写作约束：

- 如果没有真实输出，就不贴“看起来像输出”的日志；要么标记 `guided`，要么写“本段未实测，为理论预期行为”。
- 每个 `file:line` 先在 `/data/pytorch` 里核实再写；核实方式用 `rg -n` 找符号、再用 `nl -ba` 看上下文。不要凭记忆写行号。

`guided` 不是“跳过”，而是“把不能在本机验证的部分显式隔离”。例如 Ch 03 会给出 `pip install -e . -v --no-build-isolation` 的完整命令与源码依据，但不会伪造构建日志；本机 `spin`、`lintrunner` 缺失，也会在实测中如实呈现。

### 0.3.3 只读纪律：哪些操作绝对不做

这份课程依赖一套“证据不被动过”的环境。我们遵守下面的边界：

**对源码树 `/data/pytorch`：**

- 只读命令：`git -C /data/pytorch rev-parse/status/log/show`、`rg`、`nl`、`sed`、`python` 读取。
- 禁止：编辑文件、`git checkout`、`git clean`、`git reset`、`git apply`、在树内运行构建或格式化、删除任何未跟踪文件。
- 如果 `git status --short` 显示既有未跟踪项（本机实测看到 `?? study/`），保持原样，不清理、不提交、不猜测来源。
- 需要临时输出时写到 `/tmp` 或 `.scratch`，不写进 `/data/pytorch`。

**对学习仓库 `/data/Learning-with-Claude`：**

- 只写分配给自己的章节文件；不改 `README.md`、根目录索引、`MEMORY.md` 或其他 worker 的文件。
- 运行脚本放在已有 `ml/pytorch_maintainer/code/`，输出可记录到 `.scratch/pytorch_maintainer_outputs/`。

**对 GitHub：**

- 只读：`gh pr view`、`gh api` 的 GET 查询、`gh auth status`。
- 禁止：发 issue、发评论、开 PR、改 PR 描述/标签/标题、提交 review、请求 reviewer、关闭/合并/重开 PR、`git push` 修改远端。
- 本机 `gh` 虽然处于登录状态（`gh auth status` 显示账号 `nodecoda`），本课不使用这份凭据做任何写操作。AI 政策明确要求人类对贡献负责，并禁止完全自主 agent 提交（`AI_POLICY.md:29-32`）。

这条纪律不是形式主义：一份可复核的 issue dossier（问题档案）必须让别人能按你写的命令重走一遍，而重走的前提是环境没有被你悄悄改掉。

### 0.3.4 解释器与依赖边界

本机有两个 Python：

1. **课程虚拟环境** `.scratch/pytorch-env/bin/python`：有 `torch 2.16.0+cpu`、`pytest 9.2.0`，但**没有 PyYAML**，也**没有 expecttest**。
2. **系统 Python** `/usr/bin/python3`：有 PyYAML 6.0.3，但不要指望它导入 `torch`。

这带来两个直接后果：

- 解析 `native_functions.yaml` 的 `torchgen` 脚本必须用系统 Python 加 `PYTHONPATH=/data/pytorch`，否则会报 `No module named 'yaml'`（0.5 节有真实失败输出）。
- 从源码树运行 `test/run_test.py` 或导入 `torch.testing._internal.common_utils`，会触发 `import expecttest`；当前 venv 缺这个包，所以直接运行会失败（Ch 03 会展示）。

维护者遇到这类失败时，先分清是**代码问题**还是**环境边界**。把“缺依赖”误判成“代码坏了”，会浪费大量时间；反过来，把“依赖没装”当成“已通过”，则是伪造证据。

### 0.3.5 本机的能力边界（提前标好 guided）

本机环境是 Linux x86_64、无 GPU、无 NCCL 的 CPU 环境。下面这些内容在本课中一律按 `guided` 处理：

| 能力 | 本机状态 | 课程中的处理 |
|---|---|---|
| 完整重编 PyTorch | 无 `build/`，wheel 是预编译 2.16 | Ch 03 给命令、CMake/codegen 读法与预期；不伪造构建输出 |
| CUDA / ROCm / MPS / XPU | `torch.version` 显示仅 CPU；`nccl: False` | Ch 11/12/18/21 标 guided；CPU 路径用 Gloo 实测 |
| 多机多卡 / NCCL | 不可用 | Ch 18 给设计读法与 CPU Gloo 对照 |
| 运行完整 PyTorch 测试套件 | 缺源码构建，且 venv 缺 expecttest | Ch 03 给入口、shard 参数与失败诊断；实际跑标 guided |
| `spin` / `lintrunner` | 本机未安装 | Ch 03 给官方命令与源码锚点；标 guided |
| 内部构建、mobile/JNI、完整 CI | 不在本机范围 | 对应章节引导阅读 CI 配置与日志结构 |

这里先写下边界，后文引用时就不会把“理论上应该”混成“实测通过”。

## 0.4 源码落点

下面这些锚点在 `/data/pytorch` 已核实，分别支撑本章的版本、AI 政策、测试依赖与生成文件边界：

| 锚点 | 内容 | 与本章的关系 |
|---|---|---|
| `AI_POLICY.md:5-12` | AI 生成内容必须披露并围栏，且要有人类解释 | 只读纪律与“不得自动提交”的政策依据 |
| `AI_POLICY.md:14-18` | 不要用未审阅的 AI 输出回复别人的问题 | 维护者沟通的最低要求 |
| `AI_POLICY.md:20-27` | PR 提交前人要读懂代码；未就绪用 draft | 与 Ch 02 的 PR lifecycle 衔接 |
| `AI_POLICY.md:29-32` | 人类对 AI 辅助工作负责；不接受完全自主 agent 的贡献 | 本课禁止自动写 GitHub 的硬约束 |
| `CONTRIBUTING.md:237-241` | editable install 让 Python 模块指向源码树；C++/`.pyi` 改动仍需重建 | 解释 wheel 与源码树为何是两套平面（Ch 03 展开） |
| `CONTRIBUTING.md:457-466` | AI 辅助贡献提醒；非写权限作者需 `actionable` issue 或维护者预先同意 | Ch 02 的前置规则 |
| `CONTRIBUTING.md:530-543` | 运行测试需要 `expecttest`、`hypothesis`，推荐 `pytest` | 解释本机 venv 缺依赖时的失败 |
| `torch/serialization.py:1317` | `def load(` 定义处 | Ch 01 用 traceback 映射源码的落点示例 |
| `torch/serialization.py:1569` | `with _open_file_like(f, "rb")` 调用点 | 与 wheel traceback 行号对照的实测示例 |
| `torch/serialization.py:1646` | `def _legacy_load(` 定义处 | 后续 Ch 15 序列化路径的入口 |
| `torchgen/gen.py:262` | `def parse_native_yaml(` | Ch 03 解析 YAML 的入口；需要 PyYAML |
| `torch/headeronly/README.md:1-7` | `torch::headeronly` 与 LibTorch 解耦 | Ch 01 分层地图的起点 |
| `.gitignore:80` | `torch/csrc/autograd/generated/*` 被忽略 | 生成文件不入源码树的证据 |
| `.gitignore:86` | `torch/testing/_internal/generated/annotated_fn_args.py` 被忽略 | 测试辅助生成文件边界 |
| `.gitignore:247` | `build/` 被忽略 | 构建目录与生成产物边界 |

这些行号不是装饰。读到任何一条，都应该能打开 `/data/pytorch` 对应文件，看到同样的上下文；如果 HEAD 变了，重新用 `rg -n` 核对，而不是沿用旧行号。

## 0.5 可跑实验

下面的命令在 `/data/Learning-with-Claude` 仓库根目录或只读的 `/data/pytorch` 执行，输出是 2026-12-30 在本机的真实结果。

### 实验 A：运行基线探测脚本

命令：

```bash
.scratch/pytorch-env/bin/python ml/pytorch_maintainer/code/00_probe_baseline.py
```

实测输出：

```text
== runtime ==
python: 3.14.4
platform: Linux-7.0.0-44-generic-x86_64-with-glibc2.43
torch: 2.16.0+cpu
torch_file: /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/__init__.py
torch_git_version: 3136e671b6655d0fc6b0ac390914ce030fdb473c
cxx11_abi: True
gloo: True nccl: False

== source tree ==
source: /data/pytorch
version.txt: 2.17.0a0
head: fd9446a5b80c
head_date: 2026-12-22 12:05:23 +0000
head_subject: [Testcase Refactoring] 1. Add instantiate_device_type_tests to generalize device types. 2. Add proper hw_classification attribute to test classes. (#193076)
tracked_files: 22251
python_files: 5064
cxx_files: 5216
markdown_files: 538

== delta ==
wheel_matches_source_head: False
note: runtime wheel and /data/pytorch are different snapshots; cite source line anchors from the tree.

JSON: {"source_head": "fd9446a5b80c012863668b0483f9807d93730be8", "source_version": "2.17.0a0", "torch_git_version": "3136e671b6655d0fc6b0ac390914ce030fdb473c", "torch_version": "2.16.0+cpu", "tracked_files": 22251}
```

逐项读法：

- `torch_file` 在 `.scratch/pytorch-env/lib/python3.14/site-packages/torch/__init__.py`：这证明导入的是 wheel，不是 `/data/pytorch/torch`。
- `torch_git_version` 是 `3136e671b665...`，源码 `head` 是 `fd9446a5b80c`；`wheel_matches_source_head: False` 是脚本明确给出的结论。
- `tracked_files: 22251`、`python_files: 5064`、`cxx_files: 5216`、`markdown_files: 538`：这是源码快照的规模，用来判断后面某个目录“算大还是算小”。
- `gloo: True nccl: False`：CPU 分布式可以用 Gloo 做实测，NCCL/多卡相关只能 guided。
- `cxx11_abi: True`：wheel 的 C++11 ABI 标志；如果你要编译扩展，这个标志与本地构建必须匹配（Ch 03/08 会再谈）。

脚本同时打印 `JSON:` 行，是为了让其他脚本或练习可以机器读取这四个关键字段：`source_head`、`source_version`、`torch_git_version`、`torch_version`。写 issue dossier 时，直接粘这行比手工抄写更不容易错。

### 实验 B：只读核对源码 HEAD 与版本文件

命令：

```bash
git -C /data/pytorch rev-parse HEAD
cat /data/pytorch/version.txt
git -C /data/pytorch status --short
```

实测输出：

```text
fd9446a5b80c012863668b0483f9807d93730be8
2.17.0a0
?? study/
```

注意最后一行：`/data/pytorch` 里已经有一个未跟踪目录 `study/`。只读纪律要求我们保留它、不删除、不加入版本控制；`git status` 是只读命令，可以放心用来确认自己的实验没有污染源码树。

### 实验 C：解释器依赖边界

先用课程 venv 跑 YAML 解析脚本：

```bash
.scratch/pytorch-env/bin/python ml/pytorch_maintainer/code/02_probe_native_functions.py
```

实测输出：

```text
missing dependency: ModuleNotFoundError No module named 'yaml'
hint: PYTHONPATH=/data/pytorch /usr/bin/python3 <this script>
```

再用系统 Python 确认 PyYAML 存在：

```bash
PYTHONPATH=/data/pytorch /usr/bin/python3 -c "import sys, yaml; print(sys.version.split()[0], yaml.__version__)"
```

实测输出：

```text
3.14.4 6.0.3
```

这是本章最重要的“失败示例”：同一个脚本、同一个 `PYTHONPATH`，换解释器结果不同。维护者排错时要先确认依赖属于哪个解释器，再判断脚本逻辑。

### 实验 D：读 `CONTRIBUTING.md` 的 AI 与测试前提

命令：

```bash
cd /data/pytorch
nl -ba AI_POLICY.md | sed -n '29,32p'
nl -ba CONTRIBUTING.md | sed -n '530,543p'
```

实测输出：

```text
    29	All contributions should involve a human who understands and can take
    30	responsibility for the work produced with AI assistance. *We do not accept
    31	contributions created by fully autonomous agents*, and we may close pull requests
    32	that appear to have been generated without meaningful human involvement.
   530	## Unit testing
   531	
   532	### Python Unit Testing
   533	
   534	**Prerequisites**:
   535	The following packages should be installed with `pip`:
   536	- `expecttest` and `hypothesis` - required to run tests
   537	- `pyrefly` - recommended for type checking. [Pyrefly](https://pyrefly.org/)
   538	- `pytest` - recommended to run tests more selectively
   539	Running
   540	```
   541	pip install --group dev
   542	```
   543	will install these dependencies for you.
```

这两段解释了本课的两个硬边界：不允许自动 agent 提交；运行测试前需要安装 `expecttest` 等依赖，所以当前 venv 直接跑 `test/run_test.py` 失败并不意外（Ch 03 给出实测 traceback）。

## 0.6 Review / 贡献视角

如果你把本章的基线方法带进一次真实贡献，reviewer 会从这些角度追问：

- **“你在哪个版本上复现？”** 只写“最新版”没有信息量；要写 `torch.__version__`、`torch.version.git_version`，以及是否源码构建。
- **“你的源码行号对应哪个 commit？”** 写 `/data/pytorch` 的 HEAD，或者 PR base commit；不要用 wheel traceback 的行号充当源码引用。
- **“为什么本机能跑、CI 不能跑？”** CI 是源码构建加特定依赖/硬件；本机 wheel 2.16 不能替代 2.17 源码构建验证。
- **“AI 辅助部分在哪里？”** 按 `AI_POLICY.md:5-12` 围栏与披露，并给出人类判断；不要用自动生成的长文淹没讨论。
- **“你改动了只读环境吗？”** 一个可复核的实验应当能在干净环境重跑；不要依赖你手动删过/改过的源码树。

从“该放在哪一层”的角度看，本章的工作属于**证据层**：它不改变 PyTorch 行为，但决定你后面每个补丁的可信度。Ch 01 会把这份基线映射到仓库分层，Ch 02 会把证据带进 issue/PR 协议，Ch 03 会把证据落到构建与测试入口。

## 0.7 踩雷集锦

1. **错误直觉：`torch.__version__` 就是源码版本。**
   正确认识：`torch.__version__` 是 wheel 包版本，`torch.version.git_version` 是 wheel 构建提交，源码版本要看 `/data/pytorch/version.txt` 与 `git rev-parse HEAD`。本机三者分别是 `2.16.0+cpu`、`3136e671b665...`、`2.17.0a0`/`fd9446a5b80c...`。

2. **错误直觉：traceback 里的 `site-packages/torch/...:1569` 可以直接当源码锚点。**
   正确认识：那是 wheel 的行号。要先把它映射到源码树的同一函数，再用 `rg -n` / `nl -ba` 核实；本机恰好 `torch/serialization.py:1569` 对齐，不代表所有文件都对齐。

3. **错误直觉：所有 Python 都能跑 `torchgen`。**
   正确认识：`torchgen` 需要 PyYAML；课程 venv 没有，系统 Python 有。解析脚本固定用 `PYTHONPATH=/data/pytorch /usr/bin/python3`。

4. **错误直觉：为了让结果干净，可以清理 `/data/pytorch` 的未跟踪文件。**
   正确认识：源码树只读；`?? study/` 既不是我们的产物，也不是我们该清理的对象。只读纪律的底线是不制造、不删除、不提交。

5. **错误直觉：本机没 GPU 也能“验证” NCCL/CUDA 行为，只要写个例子。**
   正确认识：`gloo: True nccl: False` 是明确的能力边界；CUDA/NCCL/多机步骤标 `guided`，CPU 路径才做实测。

6. **错误直觉：`guided` 部分可以凭经验写一段“预期日志”。**
   正确认识：`guided` 只写命令、源码读法、预期结构与验证清单；不伪造输出。需要日志时，去真实 CI 或按步骤在具备条件的环境运行。

7. **错误直觉：GitHub 登录着就可以顺手开个 issue 验证流程。**
   正确认识：本课全程只读 GitHub；`gh auth status` 只说明凭据存在，不代表允许写。AI 政策也把责任放在人类身上，禁止完全自主 agent 提交。

## 0.8 进阶层

把本章方法再往前推一步，是一个可复用的**证据档案模板**。以后每做一次源码考古，都可以先填这七项：

```text
1. 源码快照：/data/pytorch @ <40 位或 12 位 HEAD>；version.txt = ...
2. 运行快照：interpreter=...；torch=...；git_version=...；CPU/GPU=...
3. 现象：一条最小命令 + 真实输出/完整 traceback
4. 证据标签：实测 / 源码依据 / GitHub 只读快照 / guided
5. 源码落点：file:line（先 rg -n 再 nl -ba 核对）
6. 生成/构建关系：这个文件是手写、生成，还是构建产物？
7. 未验证边界：哪些结论仍需要源码构建、GPU、CI 或远端状态确认？
```

第 6 项尤其容易被忽略。PyTorch 里很多“看起来是源文件”的 C++ 代码其实来自生成器：比如 `torch/csrc/autograd/generated/*` 被 `.gitignore:80` 忽略，`build/aten/src/ATen/RegisterCPU_*.cpp` 被 `.gitignore:247` 忽略。如果你在 traceback 或 dispatch dump 里看到 `/__w/pytorch/pytorch/build/...` 路径，那不是你可以直接编辑的源码；要回到 YAML、模板或生成器里找源头。Ch 01 和 Ch 03 会分别从仓库地图和构建入口两面解释这件事。

另一个进阶层动作是记录**快照漂移**。当 `/data/pytorch` 的 HEAD 前进后，旧行号可能偏移；这时不要机械搜索“第 1569 行”，而要先搜索符号或语句（例如 `rg -n 'def load\(' torch/serialization.py`），再读取附近上下文。行号是路标，符号与不变量才是地址。

## 动手练习

目标：用本章方法产出一份 10 行以内的“基线档案”，不修改 `/data/pytorch`，不写 GitHub。

1. 在仓库根目录运行 `00_probe_baseline.py`，把 `JSON:` 行保存到 `/tmp/baseline.json`。
2. 用 `git -C /data/pytorch rev-parse HEAD` 和 `cat /data/pytorch/version.txt` 交叉确认源码快照。
3. 运行一个最小复现：用课程 venv 执行 `torch.load("/tmp/definitely_missing_checkpoint.pt")`，记录完整 traceback 的第一行路径与行号。
4. 用 `rg -n '^def load\(' /data/pytorch/torch/serialization.py` 找到源码定义行，再 `nl -ba` 查看 traceback 行号附近源码；在档案里注明 wheel 行号与源码行号是否一致。
5. 用 venv 与系统 Python 各跑一次 `02_probe_native_functions.py`，记录失败与成功/下一步（不需要现在解析完整 YAML，只要说明解释器边界）。
6. 最后运行 `git -C /data/pytorch status --short`，确认源码树状态与开始时一致（应仍只有原有的 `?? study/`）。

验收标准：

- 档案包含源码 HEAD、wheel `git_version`、解释器路径与 `gloo/nccl` 状态；
- 每个结论都标了证据标签；
- 至少有一个真实失败输出，并区分“缺依赖”与“代码错误”；
- 不包含任何对 `/data/pytorch` 或 GitHub 的写操作。

## 本章重点整理

- 本课有两个基线平面：运行平面是 `.scratch/pytorch-env` 的 `torch 2.16.0+cpu`（wheel `git_version 3136e671b665`），源码平面是 `/data/pytorch` 的 `2.17.0a0`（HEAD `fd9446a5b80c`）；`wheel_matches_source_head: False`。
- 证据标签分四类：实测、源码依据、GitHub 只读快照、guided；没有真实输出就不冒充实测。
- 所有 `file:line` 先在 `/data/pytorch` 用 `rg -n`/`nl -ba` 核实；traceback 中的 `site-packages` 行号只是线索，不是源码锚点。
- 源码树 `/data/pytorch` 只读；GitHub 只读；不修改 README、根索引、MEMORY 或其他 worker 文件。
- 解释器边界：课程 venv 有 torch/pytest 但缺 PyYAML、expecttest；系统 Python 有 PyYAML 6.0.3。解析 `torchgen` 用 `PYTHONPATH=/data/pytorch /usr/bin/python3`。
- 本机无 GPU、`nccl: False`；完整重编、CUDA/ROCm、多机多卡、`spin`/`lintrunner`、完整测试套件均按 `guided` 处理。
- AI 政策禁止完全自主 agent 提交，并要求人类对贡献负责（`AI_POLICY.md:29-32`）；本课不产出任何自动提交。

## 自我检核

- [ ] 我能不看笔记说出本机 wheel 版本、wheel `git_version`、源码 `version.txt` 与源码 HEAD。
- [ ] 我能解释为什么 `wheel_matches_source_head: False` 会同时影响行为实验与行号引用。
- [ ] 我能区分“实测”“源码依据”“GitHub 只读快照”“guided”四种标签，并各举一个本课例子。
- [ ] 我知道 `/data/pytorch` 里哪些操作是禁止的，以及 `git status --short` 出现 `?? study/` 时应如何处理。
- [ ] 我能说明为什么 venv 跑 `02_probe_native_functions.py` 会报 `No module named 'yaml'`，以及正确命令是什么。
- [ ] 我能列出至少四项本机标为 `guided` 的能力，并说明 `guided` 不伪造日志。
- [ ] 我能引用 `AI_POLICY.md:29-32` 解释为什么不能自动开 PR/评论。
- [ ] 我完成了动手练习的基线档案，并复核源码树状态未变。

## 延伸阅读

- **[课程证据约定与课程地图](./README.md)**：先读开头的“证据约定”与“课程地图”，确认本课如何区分实测、源码依据、GitHub 快照与 guided；它是 Ch 00 的目录级约定。
- **[PyTorch `CONTRIBUTING.md:229-307`](/data/pytorch/CONTRIBUTING.md)**：读“Developing PyTorch / Tips and Debugging”里 editable install 与构建目录的说明，理解 wheel 与源码树为什么能并存，并核对本课的安装入口。
- **[PyTorch `AI_POLICY.md:1-32`](/data/pytorch/AI_POLICY.md)**：读 AI 披露围栏、人类责任和禁止完全自主 agent 的三段规则；Ch 02/23/29 都会回到这份政策。
- **[PyTorch `torch/headeronly/README.md:1-7`](/data/pytorch/torch/headeronly/README.md)**：读 header-only 层与 LibTorch 解耦的说明，作为 Ch 01 仓库分层与依赖方向的起点。
- **[PyTorch Internals（Edward Yang）](http://blog.ezyang.com/2019/05/pytorch-internals/)**：读 Tensor/Dispatcher 的历史直觉；它不替代本地源码核对，但能帮助理解 Ch 01/06 的分层动机。

→ [Ch 01 仓库地图与架构分层](./01-repo-map-and-architecture.md)
