# Ch 15 — 序列化安全边界：zip 格式、state_dict 与 BC

> **目标**：把 `torch.save`/`torch.load` 拆成容器格式、pickle 指令、allowlist 安全边界与 `state_dict` 命名契约四层；能读懂 `weights_only=True` 的失败信息，判断一个自定义类是否应被 allowlist，理解 `torch/REVIEW.md` 的严格 review 标准，并能解释 commit `4b4cc04096a` 为什么主动拒绝 legacy 格式、怎样迁移旧 checkpoint。
> **环境/基线**：源码依据为 `/data/pytorch`（`version.txt = 2.17.0a0`，HEAD `fd9446a5b80`，2026-12-22）；运行环境为 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665`，无 GPU）。源码行号按 `/data/pytorch` 核对；本章的 05 实验输出与额外实测来自 runtime wheel，若与源码树快照有差异会在文中说明。
> **前置**：[Ch 14 nn.Module 协议、Hook 与 Python 前端](./14-nn-module-protocols-and-python-frontend.md)、[Ch 00 环境与证据基线](./00-environment-and-evidence-baseline.md)。`state_dict` 的模块语义见上一章，本章关注“保存到文件后如何安全地读回来”。

## 15.1 为什么维护者关心

`torch.save` 写出的 `.pt` 文件长期被当作“模型权重”，但它同时承载了 Python pickle 对象图。pickle 的反序列化不是纯数据解析：`GLOBAL` 可以导入符号，`REDUCE` 可以把任意参数传给 callable，`NEWOBJ` 可以绕过 `__init__` 创建实例，`BUILD` 可以设置状态。只要 allowlist 中有一个可被滥用的类或函数，攻击者就能构造恶意 checkpoint，在受害者执行 `torch.load` 时触发文件读取、信息泄漏或代码执行。

因此 `weights_only=True` 不是“加载更快”的开关，而是**不可信 checkpoint 的安全边界**。维护者要回答四个问题：

1. 文件是 zip 容器还是 pre-1.6 legacy 格式，里面有哪些 record，`data.pkl` 位于哪里？
2. 反序列化时允许哪些全局符号？默认 allowlist 与用户 `safe_globals` 如何合并，blocklist 如何阻止绕过？
3. 如果 PR 要新增一个 allowlist 条目，它的构造函数、`__new__`、`__setstate__`、property、dunder 与后续使用路径是否都可能被攻击者控制？
4. 拒绝某个旧格式或改变默认行为时，这是不是有意的 BC break？迁移路径、文档与测试是否完整？

这类改动在 PyTorch 上游具有极高敏感度：`torch/REVIEW.md` 要求对 allowlist 变更默认给 `Request Changes`，并要求读到“完整源码，包括基类与所有被调用路径”。本章以一个真实 PR（`4b4cc04096a`，PR #204437）为主线，展示安全边界、BC 判断和测试迁移如何同时成立。

## 15.2 先建立直觉：容器、对象图与白名单

先把一个 zip checkpoint 拆开看：

```text
archive.pt（ZIP 容器）
├── archive/data.pkl                  <- pickle 指令流：对象图 + persistent_id 引用
├── archive/.format_version           <- 容器格式版本
├── archive/.storage_alignment        <- storage 对齐信息
├── archive/byteorder                 <- 字节序
├── archive/version                   <- 序列化版本
├── archive/data/0                    <- Tensor 的原始 storage 字节
├── archive/.data/serialization_id    <- 序列化标识
└── ...                               <- 更多 storage / record

torch.load(path)
  │
  ├─ 读 weights_only：None → 默认策略；显式 True/False；环境变量可能强制
  ├─ 检查是否为 safetensors（若安装 safetensors）
  ├─ 打开文件，判断 zip / 非 zip
  │    ├─ zip：拒绝 TorchScript archive；weights_only=True → _weights_only_unpickler
  │    └─ 非 zip：进入 _legacy_load；weights_only 路径直接拒绝
  │
  └─ unpickler 解释 data.pkl
       ├─ GLOBAL 查 allowed_globals（默认 allowlist + 用户 allowlist，受 blocklist 约束）
       ├─ REDUCE / NEWOBJ / BUILD 重建对象
       └─ persistent_load 读回 Tensor/Storage
```

把三个概念分开：

| 概念 | 回答的问题 | 所在位置 |
|---|---|---|
| 容器格式 | 文件是不是 zip，storage 如何存放 | `torch/serialization.py:945`、`:1185`、`:1317` |
| 对象图重建 | pickle 指令如何调用类/函数、设置状态 | `torch/_weights_only_unpickler.py:342` 起 |
| 安全策略 | 哪些全局符号允许被重建，谁批准 | `torch/_weights_only_unpickler.py:184`、`torch/REVIEW.md:5-26` |
| 状态字典 BC | 参数名、buffer、metadata 版本如何兼容 | `torch/nn/modules/module.py:2156`、`:2358` |

必须强调：`state_dict` 是模块的**命名与加载契约**，`torch.save`/`torch.load` 是**文件与对象图契约**。一个 checkpoint 可以只包含 `state_dict` 与普通张量（安全面相对容易控制），也可以包含整个 `nn.Module`、自定义 dataclass、优化器状态或闭包（安全面复杂得多）。维护者 review 时先看“保存了什么对象类型”，再看“加载时用什么 unpickler”。

## 15.3 主线：从 zip 布局到 legacy 拒绝

### 15.3.1 zip 格式与 `persistent_id`

`torch/serialization.py:945` 的 `save` 默认走新 zip 格式，在 `torch/serialization.py:1003` 根据 `_use_new_zipfile_serialization` 分流；实际写 zip 的 `_save` 在 `torch/serialization.py:1185`。它用 `persistent_id`（`torch/serialization.py:1201`）把 Tensor/Storage 从 pickle 对象图中“摘出来”，只留下 storage key、设备、dtype、shape、stride 等元信息；真正的字节写到 `archive/data/<n>`，pickle 写到 `data.pkl`（`torch/serialization.py:1261`）。此外还写 `.format_version`（`:1267`）、`.storage_alignment`、`byteorder`（`:1275`）、`version` 与 `serialization_id`。

读取侧 `load` 在 `torch/serialization.py:1317`。zip 分支先判断 `_is_zipfile`（`:1570`），再拒绝 TorchScript archive（`:1573`），因为 TS 归档已经不再由 `torch.load` 支持，应迁移到 `torch.export.load`。随后若 `weights_only=True`，才进入 `_weights_only_unpickler`（`:1594`）；否则用普通 `pickle_module` 进入 `_load`。非 zip 输入最终走 `torch/serialization.py:1621` 的 `_legacy_load`（定义在 `:1646`）。

这里有两个容易混淆的实验事实：

- zip 文件中的 `.format_version`、`byteorder` 等 record 是**容器元数据**，不是 Tensor 数据；`zip_entries` 会随 PyTorch 版本增加或调整，不能把精确列表当作跨版本 BC 契约。
- storage 的真实字节大小与 Tensor 的 shape/stride 相关；同一份 `state_dict` 存成 zip 后，`data.pkl` 里的 Tensor 节点只保存 metadata 与 storage 引用，而不是把整个张量序列化成 Python list。

### 15.3.2 `weights_only` 的默认策略与冲突检查

从 PyTorch 2.6 起，`torch.load` 在未显式传入 `weights_only` 时默认走安全加载。源码 `torch/serialization.py:89` 的 `_default_to_weights_only` 根据 `pickle_module` 是否为 `None` 以及构建渠道决定默认值，`torch/serialization.py:1482` 在 `load` 中应用它。这段默认策略不是永久不变的，但当前维护者与用户都必须知道：**省略参数不等于 `weights_only=False`**。

`load` 还支持两个环境变量（`torch/serialization.py:1487-1512`）：

- `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1`：强制 `weights_only=True`，即使调用方显式传入 `False` 也会被覆盖。维护者用它验证“全部加载路径在安全模式下是否还能工作”。
- `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`：只有在调用方没有显式传 `weights_only` 时才强制 `False`，并发出 warning；显式 `True` 不被覆盖。

如果 `weights_only=True` 同时显式指定了 `pickle_module`，`torch/serialization.py:1514` 会直接拒绝，因为安全加载必须使用受控的 `_weights_only_unpickler`，不能替换成任意 pickle 实现。另一方面，safetensors 文件在 `torch/serialization.py:1537` 附近有独立分支；它不走 pickle unpickler，因此安全模型不同。调试“为什么我的文件被当成 pickle 而不是 safetensors”时，先看文件扩展名与 magic bytes 判断，而不是猜 `weights_only`。

### 15.3.3 `_weights_only_unpickler`：默认 allowlist 与指令处理

`torch/_weights_only_unpickler.py:184` 的 `_get_allowed_globals()` 是默认白名单的入口。它先放入一小批基础对象（`collections.OrderedDict`、`Counter`、`Parameter`、`torch.Size`、`Tensor`、`device`、`_codecs.encode`、`bytearray`、`set`、`complex` 等），再按类别加入：

- dtype 与整数/浮点 dtype 名称（`:200-207`）；
- `torch._tensor_classes` 中的 Tensor 类（`:209-211`）；
- `torch._storage_classes` 中的 Storage 类（`:212-220`）；
- 量化相关符号（`:221-229`）；
- `_tensor_rebuild_functions()` 返回的 Tensor 重建函数（`:230-232`，定义在 `:161-179`）；
- Tensor subclass/带属性 Tensor 的 `torch._tensor._rebuild_from_type_v2`（`:234-236`）。

用户可以通过 `torch.serialization.add_safe_globals`、`torch.serialization.safe_globals` 或底层 `_add_safe_globals` 添加自己的全局符号。`torch/_weights_only_unpickler.py:139` 的 `_get_user_allowed_globals` 合并这些条目，并检查 `_blocklisted_modules`（`:80-86`）：目前包含 `sys`、`os`、`posix`、`nt`、`traceback`、`linecache`。即使用户通过别名把这些模块里的符号加入 allowlist，也会被跳过。这是“blocklist 不可被用户 allowlist 覆盖”的实现落点。

指令处理在 `Unpickler.load` 的循环里：`GLOBAL`（`:342`）解析模块名与属性名并查 allowed globals；`NEWOBJ`（`:385`）调用 `cls.__new__(cls, *args)`，因此绕过 `__init__`；`REDUCE`（`:408`）调用函数并传入攻击者可控参数；`BUILD`（`:425`）设置实例状态，可能触发 `__setstate__`、`__dict__.update` 或 `setattr`；`SETITEM`/`SETITEMS`（`:483`）修改容器；`persistent_load`（`:604`）读回 storage。理解这五个入口，才能理解 `torch/REVIEW.md` 为什么把“构造函数安全”视为远远不够。

### 15.3.4 `torch/REVIEW.md`：allowlist 的 review 清单

`torch/REVIEW.md:5` 把适用面写得很清楚：只要 PR 通过 `add_safe_globals`、`safe_globals`、`_add_safe_globals` 增加全局符号，或修改 `_get_allowed_globals()`/`_tensor_rebuild_functions()`，就适用最高严格度；这包括 `torch/distributed`、`torch/_dynamo`、vendored code 中的 import-time 注册，也包括文档/示例鼓励用户 allowlist 某个类。测试自身定义类并使用 `safe_globals([...])` 是豁免项。

核心威胁模型在 `torch/REVIEW.md:7`：恶意 pickle 可以把任意参数传给 allowlisted global（`REDUCE`）、绕过 `__init__` 创建实例（`NEWOBJ`）、设置任意状态（`BUILD`）。一个坏条目就足以造成任意文件读取、信息泄漏或代码执行；文中以 #200797 移除 `traceback.FrameSummary` 为例，因为其构造路径会通过 `linecache` 读取任意文件。维护者必须把 allowlist 条目当作“攻击面入口”，而不是“方便导入的符号”。

Review 规则可以压缩成七条：

1. **默认 Request Changes**（`:20`）：除非作者已经读完该全局符号的完整源码（含基类与被调用路径），并确认 unpickler 能到达的每条路径都只做纯内存数据处理，否则拒绝。
2. **禁止 Python stdlib/builtins**（`:21`）：`traceback`、`linecache`、`inspect`、`importlib`、`io`、`pathlib`、`shutil`、`subprocess`、`socket`、`logging`、`pickle`、`copyreg`、`functools.partial`、`operator.attrgetter`、`getattr`、`setattr`、`type`、`open`、`eval`/`exec`/`compile` 等默认视为不安全；现有少数基础项是上限，不是先例。
3. **禁止通用 callable**（`:22`）：允许一个函数就等于允许攻击者用它调用任意参数；只接受函数体明显只构造 Torch 数据的函数（如 `_rebuild_tensor_v2`）。同时检查参数是否能逃逸 allowlist，例如被当作文件路径、import 名称、`getattr` 查询或 format string。
4. **类不只有构造函数**（`:23`）：一个类型只要保存了路径、模块名、callable、格式字符串，就可能在后续 `print`、比较或属性访问时被利用；容器里保存 callable/hook/closure 永不安全。
5. **第三方类型同一标准**（`:24`）：其他包的实现可能变化而 PyTorch 无法控制，优先保存纯数据，加载后再重建对象。
6. **不得弱化 blocklist**（`:25`）：删除 `_blocklisted_modules` 条目或增加绕过路径，一律 Request Changes；发现新的危险模块应加入 blocklist。
7. **必须加对抗测试**（`:26`）：allowlist 变更要带一个 crafted pickle 测试，用攻击者可控的 `REDUCE` 参数、`NEWOBJ` 参数与 `BUILD` 状态触发新符号，断言它不能读文件、导入模块或调用任意函数。

`torch/REVIEW.md:9-16` 还指出 allowlist 的位置选择：如果 checkpoint 在加载后可以重新组织成纯数据，优先改布局，而不是把对象类型加入 allowlist；`torch/_dynamo`、`torch/distributed`、`torch/_vendor` 中已有的 import-time 注册是历史遗留，不构成新先例。源码树里可以看到这些注册点，例如 `torch/distributed/_serialization.py:21` 的 `_Entry`、`torch/distributed/device_mesh.py:74` 的 `_FlatLayout`/`_MeshLayout`、`torch/_dynamo/__init__.py:128` 的 `_DimRange`、`torch/_vendor/quack/blockscaled/operand.py:1060` 的 `BlockScaledOperand`/`BlockScaledFormat`。它们提醒维护者：allowlist 审查必须扫到 import 副作用，而不只是看 PR 新增的函数调用。

### 15.3.5 `state_dict` 的 BC 契约

回到 checkpoint 最常见的载荷：`state_dict`。`Module._save_to_state_dict`（`torch/nn/modules/module.py:2156`）只保存参数、persistent buffer 与 extra state；`state_dict`（`:2207`）递归拼接 `prefix`，同时把每层 `version` 写入 `_metadata`。加载时 `_load_from_state_dict`（`:2358`）接收 `local_metadata`，子类可以检查 `local_metadata.get("version", None)` 做向后兼容迁移；`load_state_dict`（`:2543`）在 `strict=True` 时对缺失与多余键报错，在 `strict=False` 时返回 `missing_keys`/`unexpected_keys`。

这意味着一次 checkpoint 兼容性评估至少要看四点：

- 键名与层级有没有变（包括 parametrization 的 `parametrizations.weight.original`）；
- buffer 的 `persistent` 标记有没有变；
- 默认 dtype/shape 假设有没有变，是否依赖加载时的 `assign` 或 `map_location`；
- `_metadata` 里的 `version` 有没有同步推进，旧版本是否有迁移分支。

一个常见误解是“只改了模型结构，权重加载失败才需要担心 BC”。实际上，buffer 是否持久化、子模块命名、parametrization 注入都会改变 state_dict 键空间；这些都属于用户可观察的 checkpoint 契约。

### 15.3.6 commit `4b4cc04096a`：legacy 格式的刻意拒绝

2026-12-04 合入的 commit `4b4cc04096a2adb30bbc1db4f794ca3531c39ee4`（PR #204437）标题是 `torch.load: reject weights_only=True for the legacy format`。它明确在提交说明中写了 **BC-breaking? Yes**：

- 旧行为：pre-1.6 或 `_use_new_zipfile_serialization=False` 写出的非 zip 文件，用 `weights_only=True` 加载时会尝试回退到受限 unpickler；源码注释指出该路径实际上不能安全地从不可信来源反序列化，这会给用户“安全模式仍可用”的假象。
- 新行为：legacy 格式与 `weights_only=True` 的组合直接抛 `pickle.UnpicklingError`；可信旧文件必须先以 `weights_only=False` 加载，再用 `torch.save` 重新保存为 zip 格式。

检查点放在 `torch/serialization.py:1646` 的 `_legacy_load` 顶部（`:1652`）：如果 `pickle_module is _weights_only_unpickler`，立即拒绝。这个条件不只覆盖 `torch.load(..., weights_only=True)`，也覆盖调用方显式传入 `pickle_module=torch._weights_only_unpickler` 从而绕过 `weights_only` 参数的路径——与之前只拒绝 legacy `.tar` 的局部检查相比，封住了整条非 zip 路径。

这个 PR 还有一个容易被忽略的配套修复：`torch/storage.py:550` 的 `_load_from_bytes` 原本通过 `torch.load(io.BytesIO(b), weights_only=False)` 重建 storage。`Storage.__reduce__` 生成的 legacy pickled storage 在 `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` 下会被 `torch.load` 强制为安全模式，导致普通 `pickle.loads(pickle.dumps(tensor))` 失败。修复后 `_load_from_bytes` 直接调用 `torch.serialization._legacy_load(io.BytesIO(b), None, pickle, encoding="utf-8")`，绕过 `torch.load` 的默认策略，同时保持 `Storage.__reduce__` 的 on-wire 格式不变。PR 说明给出的理由是：执行到这里时外层 pickle 已经被信任，安全责任已经由调用方承担；若改 `__reduce__` 为 zip 格式，会改变 pickle 传输格式，带来额外 BC 风险。

迁移策略也很明确：

1. 确认旧 checkpoint 来源可信；
2. 用 `torch.load(path, weights_only=False)` 加载一次；
3. 用 `torch.save(obj, new_path)` 重新保存为 zip；
4. 之后用 `torch.load(new_path, weights_only=True)` 验证；
5. 更新文档、错误信息与测试，说明为什么拒绝以及如何迁移。

这个案例是维护者判断的范本：安全边界优先于“旧路径还能跑”，但 BC break 必须显式声明、给出可执行迁移，并补齐 intent（为什么旧行为是假安全）与 regression tests。

## 15.4 源码落点：安全与 BC 的锚点

| 关注点 | 源码锚点 | 读什么 |
|---|---|---|
| 警示文本与默认策略 | `torch/serialization.py:76`、`:89`、`:1482` | 为何 `weights_only` 默认变为 `True`，`None` 如何解析 |
| save 与 zip 写入 | `torch/serialization.py:945`、`:1003`、`:1185`、`:1201` | zip/legacy 分流、persistent_id、storage 写入 |
| zip record 布局 | `torch/serialization.py:1261`、`:1267`、`:1275` | `data.pkl`、`.format_version`、`.storage_alignment`、`byteorder` |
| load 入口 | `torch/serialization.py:1317`、`:1482`、`:1514`、`:1537` | 默认、环境变量、`pickle_module` 冲突、safetensors 分支 |
| zip 与 legacy 分流 | `torch/serialization.py:1570`、`:1573`、`:1594`、`:1621`、`:1646` | TorchScript 拒绝、weights-only 加载、legacy 进入点 |
| legacy 拒绝条件 | `torch/serialization.py:1652` | 以 `pickle_module is _weights_only_unpickler` 判定 |
| Storage 配套修复 | `torch/storage.py:550` | `TORCH_FORCE_WEIGHTS_ONLY_LOAD` 下的 `pickle.loads(pickle.dumps(tensor))` |
| 默认 allowlist | `torch/_weights_only_unpickler.py:184`、`:200`、`:209`、`:212`、`:221`、`:230`、`:234` | 基础对象、dtype、Tensor/Storage、量化、rebuild 函数 |
| blocklist | `torch/_weights_only_unpickler.py:80`、`:139` | 禁止模块与用户 allowlist 的合并规则 |
| pickle 指令 | `torch/_weights_only_unpickler.py:342`、`:385`、`:408`、`:425`、`:483`、`:604` | `GLOBAL`/`NEWOBJ`/`REDUCE`/`BUILD`/容器设置/persistent load |
| 安全 review 指南 | `torch/REVIEW.md:5`、`:7`、`:20`、`:21`、`:22`、`:23`、`:24`、`:25`、`:26` | 适用面、威胁模型、逐条禁止项与对抗测试 |
| 静态探测 API | `torch/serialization.py:344` | `get_unsafe_globals_in_checkpoint` 的静态 GLOBAL 扫描 |
| state_dict 契约 | `torch/nn/modules/module.py:2156`、`:2207`、`:2358`、`:2543` | 键空间、metadata、strict 检查 |

阅读顺序建议：先看 `serialization.py` 的 `save`/`load` 主干与 `_legacy_load`，再看 `_weights_only_unpickler.py` 的 allowlist 与 `Unpickler.load`，最后对照 `torch/REVIEW.md`。这样能把“代码做了什么”与“为什么这样审”放在同一张图上。

## 15.5 可跑实验：真实输出与边界

### 15.5.1 复用仓库内 05 脚本

仓库已经提供 `ml/pytorch_maintainer/code/05_probe_serialization.py`，它做三件事：保存 `{"w": tensor}` 检查 zip 布局、保存自定义 `MyBox` 观察默认加载失败、用 `safe_globals([MyBox])` 重载成功。该脚本的真实输出保存在 `.scratch/pytorch_maintainer_outputs/05_serialization.txt`，本章直接引用它。命令与真实输出如下：

```bash
.scratch/pytorch-env/bin/python ml/pytorch_maintainer/code/05_probe_serialization.py
```

（输出中的 ANSI 粗体控制码已去除，其余文字保持原样。）

```text
is_zipfile: True
zip_entries: ['archive/data.pkl', 'archive/.format_version', 'archive/.storage_alignment', 'archive/byteorder', 'archive/data/0', 'archive/version', 'archive/.data/serialization_id']
roundtrip: tensor([1., 1.])
default_load_error: UnpicklingError
first_line: Weights only load failed. This file can still be loaded, to do so you have two options, do those steps only if you trust the source of the checkpoint.
safe_globals_roundtrip: MyBox tensor(3)
```

这段输出对应三层的真实行为：

1. `is_zipfile: True` 与 7 个 record 证明默认保存走 zip 容器；`archive/data/0` 是 Tensor storage，`archive/data.pkl` 是对象图。
2. `default_load_error: UnpicklingError` 证明未显式传 `weights_only` 时，runtime 2.16 默认不接受 `__main__.MyBox`；错误首行提示“只有信任来源时才按步骤处理”。
3. `safe_globals_roundtrip` 证明用户可以在上下文内临时允许 `MyBox`；退出上下文后该 allowlist 应消失（`safe_globals` 是临时上下文，`add_safe_globals` 才会进程级持久化）。

### 15.5.2 legacy 格式与 `state_dict` 边界的额外实测

再跑一段补充实验，覆盖 `05` 脚本没有展示的 legacy 拒绝、`strict=False` 键集合与 `get_unsafe_globals_in_checkpoint` 静态扫描：

```python
import io
import torch

class MyBox:
    def __init__(self, value):
        self.value = value

legacy = io.BytesIO()
torch.save({"w": torch.tensor([1.0])}, legacy, _use_new_zipfile_serialization=False)
legacy.seek(0)
try:
    torch.load(legacy)
except Exception as exc:
    print("legacy_default_error:", type(exc).__name__)
    print("legacy_msg:", str(exc).splitlines()[0])
legacy.seek(0)
print("legacy_explicit_false:", torch.load(legacy, weights_only=False)["w"].tolist())

class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.register_buffer("running", torch.zeros(1))
        self.register_buffer("cache", torch.ones(1), persistent=False)

t = Tiny()
print("sd_keys:", list(t.state_dict().keys()))
print("sd_metadata:", t.state_dict()._metadata)
result = t.load_state_dict(
    {"weight": torch.ones(1), "extra": torch.ones(1)}, strict=False
)
print("strict_false_missing:", result.missing_keys)
print("strict_false_unexpected:", result.unexpected_keys)
try:
    t.load_state_dict({"weight": torch.ones(1)})
except Exception as exc:
    print("strict_true_error:", type(exc).__name__, str(exc).splitlines()[0])

bad = io.BytesIO()
torch.save(MyBox(torch.tensor(3)), bad)
print(
    "unsafe_globals:",
    torch.serialization.get_unsafe_globals_in_checkpoint(io.BytesIO(bad.getvalue())),
)
```

在 runtime wheel 2.16 上实跑输出：

```text
legacy_default_error: UnpicklingError
legacy_msg: Cannot use ``weights_only=True`` with a checkpoint that is not in the zipfile format, such as one saved before PyTorch 1.6 or with ``_use_new_zipfile_serialization=False``. If the file is from a trusted source, load it with ``weights_only=False`` and re-save it with ``torch.save``. In PyTorch 2.6, we changed the default value of the `weights_only` argument in `torch.load` from `False` to `True`. Re-running `torch.load` with `weights_only` set to `False` will likely succeed, but it can result in arbitrary code execution. Do it only if you got the file from a trusted source.
legacy_explicit_false: [1.0]
sd_keys: ['weight', 'running']
sd_metadata: OrderedDict({'': {'version': 1}})
strict_false_missing: ['running']
strict_false_unexpected: ['extra']
strict_true_error: RuntimeError Error(s) in loading state_dict for Tiny:
unsafe_globals: ['__main__.MyBox']
```

解读时抓住四个边界：

- `legacy_default_error` 与 `legacy_explicit_false` 一起证明：拒绝的是 `weights_only=True` 与 legacy 的组合，不是拒绝加载可信旧文件；显式 `False` 仍可读。
- `sd_keys` 不含 `cache`，因为它是 non-persistent buffer；`sd_metadata` 记录空前缀的 `version: 1`。
- `strict=False` 不抛错，但把 `running` 报为缺失、`extra` 报为多余；`strict=True` 合并成 `RuntimeError`。缺失/多余键的区分是定位模型结构变更的第一手证据。
- `get_unsafe_globals_in_checkpoint` 只做静态 GLOBAL 扫描，因此能列出 `__main__.MyBox`；源码注释（`torch/serialization.py:355`）提醒，动态压栈的类不会出现在返回值里。它不是完整安全证明，不能替代对 unpickler 路径的理解。

补充说明版本差异：`get_unsafe_globals_in_checkpoint` 与 `add_safe_globals` 的进程状态还受 runtime 启动时 import 的模块影响；源码树 HEAD 中的 import-time 注册点与 wheel 2.16 的具体模块列表可能不同。上面输出只证明“静态扫描能识别本次自定义类”，不要把进程里已注册的模块清单当成源码树快照的精确复刻。

### 15.5.3 用 `pickletools` 对照 allowlist 与指令

前两段实验看的是 API 层输出。再往下拆一层，直接反汇编 `archive/data.pkl`，就能看到“默认 allowlist 到底在放行哪些 GLOBAL”以及自定义类为何被拦下：

```python
import io
import pickletools
import zipfile
import torch

class MyBox:
    def __init__(self, value):
        self.value = value

buf = io.BytesIO()
torch.save({"w": torch.ones(2), "box": MyBox(torch.tensor(3))}, buf)
with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as zf:
    pkl = zf.read("archive/data.pkl")

for op, arg, pos in pickletools.genops(pkl):
    if op.name in {"GLOBAL", "BINPERSID", "REDUCE", "NEWOBJ", "BUILD"}:
        print(f"{pos:4d} {op.name:10s} {arg!r}")
```

在 runtime wheel 2.16 上实跑输出：

```text
  14 GLOBAL     'torch._utils _rebuild_tensor_v2'
  65 GLOBAL     'torch FloatStorage'
 110 BINPERSID  None
 124 GLOBAL     'collections OrderedDict'
 152 REDUCE     None
 158 REDUCE     None
 171 GLOBAL     '__main__ MyBox'
 190 NEWOBJ     None
 214 GLOBAL     'torch LongStorage'
 250 BINPERSID  None
 259 REDUCE     None
 265 REDUCE     None
 269 BUILD      None
```

这段输出把前面的抽象规则变成了可逐条核对的证据：

- `torch._utils._rebuild_tensor_v2`、`torch.FloatStorage`、`torch.LongStorage` 与 `collections.OrderedDict` 都在 `_get_allowed_globals()` 的默认集合里（`torch/_weights_only_unpickler.py:184-237`），因此 weights-only 加载可以重建普通 Tensor 与有序字典。
- `BINPERSID` 对应 persistent id 引用，unpickler 通过 `persistent_load`（`torch/_weights_only_unpickler.py:604`）读取 storage key，而不是把 storage 字节写进 pickle。
- `__main__.MyBox` 不在默认 allowlist；加载器在 `GLOBAL` 指令处就拒绝它，后面的 `NEWOBJ` 与 `BUILD` 根本没有机会执行。若用户临时把它加入 `safe_globals`，`NEWOBJ` 会绕过 `__init__`，`BUILD` 会设置属性——这正是 `torch/REVIEW.md:7` 强调的攻击面。
- `REDUCE` 在这里对应普通容器/对象的重建调用；如果某个 allowlisted callable 能接受攻击者控制的字符串参数，`REDUCE` 就可能变成文件读取或动态调用入口。反汇编输出本身不具备判断“是否安全”的能力，必须结合被调用符号的源码。

把 API 失败信息、静态 GLOBAL 扫描和 `pickletools` 反汇编三层放在一起，就能形成序列化问题的最小证据链：先确认文件是不是 zip，再确认失败发生在哪个 GLOBAL，最后确认该符号为何不在 allowlist 以及是否存在安全替代方案。

## 15.6 Review / 贡献视角：安全 PR 该怎么审

### 15.6.1 allowlist 变更

allowlist PR 的 review 顺序建议固定：

1. **先看威胁模型**：新增符号是什么？由哪个 pickle 指令触发？攻击者能否控制传给它的参数或状态字段？
2. **读完整源码**：包括基类、`__new__`、`__init__`、`__setstate__`、`__setattr__`、property setter，以及可能被 `print`/比较/迭代/hash/format/delete 触发的 dunder。`torch/REVIEW.md:20` 明确说作者声明“安全”不够。
3. **检查逃逸路径**：参数是否可能是路径、模块名、函数名、格式字符串？类是否保存 callable 并在之后调用？容器是否会执行元素？
4. **检查 blocklist 与作用域**：是否通过 import-time 注册把风险扩散到所有进程？能否改成局部 `safe_globals`？能否重构 payload 为纯数据而不新增 allowlist？
5. **检查对抗测试**：是否有 crafted pickle 分别覆盖 `REDUCE`、`NEWOBJ`、`BUILD`，并断言不能读文件/导入模块/调用任意函数？测试是否在旧代码上失败或至少能证明新防护有效？
6. **检查文档**：用户是否会被示例误导成对不可信 checkpoint 调用 `weights_only=False`？迁移说明是否只针对可信来源？

任何“为了加载某第三方对象就把 `getattr`/`type`/`functools.partial`/`operator.attrgetter` 加进去”的方案都应按 `torch/REVIEW.md` 直接拒绝。优先方案是保存 plain dict/list/tensor，加载后在用户代码里重建；如果必须在库内注册，应限制作用域、最小化类型行为、补强对抗测试。

### 15.6.2 BC 与格式变更

序列化格式的 BC review 与普通 API 不同：

- **默认值变更**（如 `weights_only` 从 `False` 变 `True`）必须评估现有用户代码与生态库，错误信息要给出明确迁移步骤，文档与 release note 要同步。
- **拒绝旧格式**（如 `4b4cc04096a`）必须说明为什么旧路径是“假安全”，给出可信文件的迁移路径，并检查内部调用链（`Storage.__reduce__`、`torch.load` 内部调用）是否会被环境变量或默认策略误伤。
- **state_dict 键变化** 要提供 `_metadata` 版本与加载迁移，不能只在 `state_dict` 里改名。
- **测试** 要覆盖 zip/legacy、可信/不可信、显式参数/环境变量、`strict=True/False`、allowlist 上下文与进程级注册。能在旧代码上失败的安全负例尤其重要：它们证明测试真的锁住了边界，而不是只覆盖 happy path。

## 15.7 踩雷集锦

- **错误直觉**：`torch.load` 默认就是 `weights_only=False`，安全模式需要手动打开。  
  **正确认识**：从 PyTorch 2.6 起默认走 `weights_only=True`（源码 `_default_to_weights_only`，`torch/serialization.py:89`）；省略参数不等于关闭安全边界。

- **错误直觉**：`weights_only=True` 只会加载 Tensor，所以任何 `state_dict` 都能读。  
  **正确认识**：`state_dict` 本身可以包含 numpy、自定义类、量化对象、dataclass 或旧 storage；任何非默认类型都会撞上 allowlist。先看 `UnpicklingError` 的具体 GLOBAL，再决定重构 payload 还是 allowlist。

- **错误直觉**：只要新增的类 `__init__` 不执行危险操作，就可以 allowlist。  
  **正确认识**：`NEWOBJ` 绕过 `__init__`，`BUILD` 可设置任意属性，后续使用还可能触发 property、dunder、callable；`torch/REVIEW.md:23` 明确要求审查“类不止构造函数”。

- **错误直觉**：把符号加进 `safe_globals` 就能覆盖 blocklist。  
  **正确认识**：`_get_user_allowed_globals` 会跳过 `_blocklisted_modules`（`torch/_weights_only_unpickler.py:154`）；删除或弱化 blocklist 条目一律 Request Changes（`torch/REVIEW.md:25`）。

- **错误直觉**：`get_unsafe_globals_in_checkpoint` 返回空列表就代表文件绝对安全。  
  **正确认识**：它只做静态反汇编 GLOBAL 扫描，动态压栈或通过允许函数间接构造的类不会列出（`torch/serialization.py:354-357`）；它适合做初步诊断，不能替代完整安全审查。

- **错误直觉**：legacy 文件被拒绝是因为 `torch.load` 不再支持旧格式。  
  **正确认识**：可信 legacy 文件仍可用 `weights_only=False` 加载；被拒绝的是“legacy + `weights_only=True`”这一假安全组合（`torch/serialization.py:1652`）。迁移方式是先可信加载再重存为 zip。

- **错误直觉**：`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` 可以覆盖显式 `weights_only=True`。  
  **正确认识**：源码 `torch/serialization.py:1503-1512` 只有在调用方未显式设置时才强制 `False`；显式 `True` 仍是安全边界。

- **错误直觉**：`safe_globals` 与 `add_safe_globals` 等价。  
  **正确认识**：`safe_globals` 是上下文管理器，退出后恢复；`add_safe_globals` 是进程级注册，会影响后续所有加载。库代码里尤其要避免无意的 import-time 全局放宽。

## 15.8 进阶层：从安全边界到传输格式

1. **容器与对象图的分离**：zip 只是容器，不等于安全；恶意 `data.pkl` 仍在 zip 内。反过来，legacy 也不因为“更旧”而更安全——恰恰因为其读取路径难以在 `weights_only` 下可靠约束，才在 `4b4cc04096a` 中被拒绝。讨论安全时不要把“文件格式”和“反序列化器”混为一谈。

2. **allowlist 的进程级与库级边界**：`torch/distributed/_serialization.py:21`、`torch/distributed/device_mesh.py:74`、`torch/_dynamo/__init__.py:128` 等模块在 import 时就调用 `add_safe_globals`。这类注册会改变所有使用该进程的 `torch.load` 行为，因此源码树才会在 `torch/REVIEW.md:9-16` 把 import-time 注册单列为高严格度审查对象。新代码优先在真正加载 checkpoint 的局部上下文中使用 `safe_globals`。

3. **`Storage.__reduce__` 与嵌套 pickle**：普通 `pickle.dumps(tensor)` 并不经过 zip，而是用 `Storage.__reduce__` 生成 `_load_from_bytes` 调用。commit `4b4cc04096a` 特意修改 `torch/storage.py:550`，说明“外层 pickle 已信任”与“`torch.load` 的安全策略”是两个边界；修复安全路径时，必须检查内部调用链是否意外经过 `torch.load` 的环境变量强制逻辑。

4. **mmap 与资源安全**：`torch.load(..., mmap=True)` 只支持文件路径，源码在 `torch/serialization.py:1579` 附近检查；它把 storage 映射进内存，减少拷贝，但不替代 unpickler 的安全检查。对不可信文件，额外还要考虑文件大小、稀疏张量校验、storage 偏移与对齐等资源/内存风险；这些不是 allowlist 能覆盖的问题。

5. **（guided）跨版本 BC 实测**：本章只能运行本机 wheel 2.16 与源码树 2.17 的静态对照，无法在本机安装多个历史版本做完整矩阵。若要验证 pre-1.6 legacy 文件、旧 `weights_only` 行为与 `TORCH_FORCE_WEIGHTS_ONLY_LOAD` 的组合，需要在隔离环境准备对应版本的 PyTorch 与真实旧 fixture；本段未实测，不伪造跨版本日志。

## 动手练习

1. **复现并解释 `05_probe_serialization.py`**：先预测 `zip_entries` 与 `default_load_error`，再运行脚本核对；把 `MyBox` 改为 dataclass、namedtuple 或保存函数，观察错误从“Unsupported global”到哪一步，记录对应的 GLOBAL 名称。
2. **写一个最小对抗 pickle 测试**：选一个测试自定义类，构造一个包含 `REDUCE`/`NEWOBJ`/`BUILD` 的 pickle 载荷，确认在未 allowlist 时报错；再用 `safe_globals([类])` 放进上下文，检查 `__init__` 是否被绕过、`BUILD` 是否设置了属性。不要把它用于真实攻击，只用于验证防护边界。
3. **legacy 迁移演练**：用 `_use_new_zipfile_serialization=False` 保存一个小 checkpoint，按“默认失败 → `weights_only=False` 加载 → `torch.save` 重存 → `weights_only=True` 加载”的完整流程做一遍，记录每一步输出。
4. **state_dict 迁移测试**：写一个模块，保存 `weight`/`running`/non-persistent `cache`，用 `strict=False` 注入缺失和多余键；再写 `_load_from_state_dict` 按 `_metadata[""]["version"]` 把旧键映射到新键，验证旧 checkpoint 在 `strict=True` 下可加载。
5. **review 模拟**：假设有人提议把 `pathlib.Path` 加入默认 allowlist，用 `torch/REVIEW.md` 的七条规则写出至少 4 条 blocking comments，并给出可替代的 payload 设计。

## 本章重点整理

- `torch.save` 默认写 zip 容器：`data.pkl` 保存对象图，`data/<n>` 保存 storage 字节，元数据 record 包含 `.format_version`、`.storage_alignment`、`byteorder` 等。
- `torch.load` 从 2.6 起默认 `weights_only=True`；显式 `pickle_module` 与 `weights_only=True` 冲突；环境变量可以强制安全/非安全模式，但 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` 不覆盖显式 `True`。
- `_get_allowed_globals` 是默认白名单入口；用户可通过 `add_safe_globals`/`safe_globals` 扩展，但 `_blocklisted_modules` 不可被覆盖。`GLOBAL`/`NEWOBJ`/`REDUCE`/`BUILD`/`SETITEM`/`persistent_load` 是安全审查的关键指令。
- `torch/REVIEW.md` 要求 allowlist 变更默认 Request Changes、禁止 stdlib/builtins 与通用 callable、审查类的完整行为、不得弱化 blocklist，并补 adversarial regression tests。
- `state_dict` 是键空间与版本迁移契约：persistent buffer、parametrization 原始键、`_metadata` 版本与 `strict` 检查共同决定 checkpoint BC。
- commit `4b4cc04096a` 有意拒绝 legacy 格式与 `weights_only=True` 的组合，并修复 `Storage._load_from_bytes` 以避免环境变量误伤嵌套 pickle；可信旧文件的迁移是先 `weights_only=False` 加载再重存 zip。
- 静态 `get_unsafe_globals_in_checkpoint` 只能辅助发现 GLOBAL，不是完整安全证明；安全结论必须基于 unpickler 路径与源码审查。

## 自我检核

- [ ] 能画出 zip checkpoint 的主要 record，并说明 `data.pkl` 与 `data/0` 各自保存什么。
- [ ] 能解释默认 `weights_only` 的解析逻辑、两个 `TORCH_FORCE_*` 环境变量的差异，以及显式 `pickle_module` 为什么冲突。
- [ ] 能说出 `GLOBAL`、`NEWOBJ`、`REDUCE`、`BUILD` 四条 pickle 指令各自能造成什么风险，以及它们对应的 unpickler 行号。
- [ ] 能复述 `torch/REVIEW.md` 的七条 allowlist review 规则，并用它们拒绝一个把所有 stdlib 加白名单的 PR。
- [ ] 能解释 commit `4b4cc04096a` 为什么是有意 BC break、为什么同时改 `torch/storage.py:550`，以及可信旧文件的迁移步骤。
- [ ] 能用 `strict=False` 的 `missing_keys`/`unexpected_keys` 定位模型结构变化，并说明 `_metadata` 如何支持版本迁移。

## 延伸阅读

- **本地 `torch/REVIEW.md:5-26`**：weights_only allowlist 的完整 review 指南。读适用面、威胁模型、逐条禁止项与 adversarial regression test 要求；这是安全 PR 的 checklist 原文。
- **本地 `torch/_weights_only_unpickler.py:80-237` 与 `:342-491`**：blocklist、用户 allowlist、默认 allowlist 与 pickle 指令处理。重点对照 `NEWOBJ`/`REDUCE`/`BUILD` 的参数与状态设置路径。
- **本地 `torch/serialization.py:945-1275` 与 `:1317-1668`**：zip 写入、storage persistent_id、load 分流、legacy 拒绝与 TorchScript archive 拒绝；配合 `torch/storage.py:550` 看嵌套 pickle 修复。
- **commit `4b4cc04096a2adb30bbc1db4f794ca3531c39ee4`（本地 Git 历史）**：用 `git -C /data/pytorch show --stat 4b4cc04096a` 与 `git show` 读提交说明、BC 声明、测试改动和 `Storage._load_from_bytes` 修复；这是“安全边界 + BC + 迁移”的完整案例。
- **PyTorch Docs — Serialization Notes（官方）**：https://pytorch.org/docs/stable/notes/serialization.html 。读 zip 格式、向后兼容与安全建议，再回看本地 `serialization.py` 的默认策略和错误信息。

→ 下一章：[Ch 16 — Dynamo、FX、FakeTensor 与 Export](./16-dynamo-fx-fake-tensor-and-export.md)
