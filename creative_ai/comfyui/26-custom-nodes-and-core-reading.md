# Ch 26 自定义节点与核心阅读：V3 节点、执行模型与最小扩展

> **目标**：理解自定义节点的客户端/服务端分工、V1 与 V3 schema 的差异、加载与执行生命周期、常用张量类型，能写一个结构完整的 V3 最小节点包并测试其中的纯 Python 逻辑，同时知道如何阅读 ComfyUI 核心执行与缓存代码。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）与 docs.comfy.org 的 Custom Nodes、V3 Migration、Data Types、Lazy Evaluation、Lists、Node Expansion 页面（2026-12-17）为基线。编写环境没有 ComfyUI 运行时，节点在 ComfyUI 中的加载与执行标注“未在本机实测，理论预期行为”；节点包中的纯 Python 函数已在本机实际运行并贴出真实输出。

## 为什么需要这个？

内置节点覆盖了加载模型、编码条件、采样、解码、保存这些主干流程。但工作里总会出现“差一点”的场景：批量输出时想根据提示词自动生成安全文件名；想把 seed 和模型写进一行可检索日志；想对一批图片做特殊筛选。不写自定义节点时，只能把工作流导出来用外部脚本修改 API JSON，或者手工复制粘贴参数。

在 V3 schema 之前，自定义节点只有 V1 写法：一个 Python 类，靠 `INPUT_TYPES`、`RETURN_TYPES`、`FUNCTION`、`CATEGORY` 和模块级 `NODE_CLASS_MAPPINGS` 注册。它能用，但输入输出是字典和字符串，类型约束弱、属性分散、扩展点靠约定。当前官方文档把 V3 作为新节点的推荐写法：`comfy_api.latest` 提供 `io.ComfyNode`、`io.Schema`、`io.NodeOutput` 与 `ComfyExtension`，新特性只加到 V3，V1 继续兼容但不再扩展（以你当前版本的官方 V3 Migration 文档为准）。

这一章有两个目的。第一，写一个真正能装进 ComfyUI 的最小节点包，知道每个文件为什么存在。第二，借写节点读懂执行模型：节点何时被执行、何时命中缓存、列表输入如何逐个处理、懒求值如何剪枝。读不懂执行模型，写出来的节点很容易在缓存、列表或返回类型上翻车。

## 先建立直觉

ComfyUI 是客户端/服务端架构：浏览器前端（JavaScript）负责画布交互与节点图形；Python 服务端负责真正的数据处理、模型推理与节点执行。自定义节点按代码位置分四类（官方 Custom Nodes Overview）：

```
┌─────────────────────────── ComfyUI 前端（JavaScript）───────────────────────────┐
│  画布、节点图形、widget 交互、WEB_DIRECTORY 加载的 JS 扩展                      │
└───────────────────────────────────┬────────────────────────────────────────────┘
                                    │ HTTP / WebSocket（API prompt JSON）
┌───────────────────────────────────▼────────────────────────────────────────────┐
│  ComfyUI 服务端（Python）                                                       │
│  ├── 启动时扫描 custom_nodes/ → 导入模块 → 注册节点                              │
│  ├── PromptExecutor：拓扑求值、缓存、懒求值、节点展开                            │
│  └── 节点 execute()：调用你的 Python 函数，返回类型化输出                        │
└────────────────────────────────────────────────────────────────────────────────┘
```

| 节点类型 | 代码位置 | 典型用途 | API 兼容性 |
|---|---|---|---|
| 纯服务端 | Python 节点类 | 计算、文件、张量处理 | 兼容 API 与 UI |
| 纯客户端 | JavaScript | 改 UI、快捷键、菜单 | 不参与服务端执行 |
| 独立客户端 + 服务端 | Python + JS，通过数据流连接 | 新数据类型的服务端计算与前端组件 | 取决于是否依赖前端交互 |
| 强耦合客户端 + 服务端 | Python + JS，直接通信 | 自定义面板、实时控制 | 通常不兼容 API 模式 |

绝大多数实用节点属于第一类：**只写 Python，通过标准节点输入输出工作**。这也是本章的重点。官方文档特别提醒：任何需要客户端-服务端直接通信的节点，都不兼容通过 API 调用。

先约定几个术语：

- **节点类（node class）**：描述输入、输出和执行逻辑的 Python 类；V1 普通类，V3 继承 `io.ComfyNode`。
- **schema**：节点对外的类型与界面声明。V3 用 `define_schema()` 返回 `io.Schema`。
- **extension**：V3 用来把一组节点交给 ComfyUI 的对象，继承 `ComfyExtension`，由入口函数 `comfy_entrypoint()` 返回。
- **执行图（prompt）**：API prompt JSON；执行器按连线依赖决定节点顺序，而不是按节点 ID 排序。

## V1 与 V3 schema

### V1：类属性 + 模块级映射

V1 节点靠一组类属性和模块级字典注册。官方最小例子：

```python
class InvertImageNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image_in": ("IMAGE", {})}}
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image_out",)
    CATEGORY = "examples"
    FUNCTION = "invert"

    def invert(self, image_in):
        return (1 - image_in,)

NODE_CLASS_MAPPINGS = {"InvertImageNode": InvertImageNode}
NODE_DISPLAY_NAME_MAPPINGS = {"InvertImageNode": "Invert Image"}
```

V1 的要点：`INPUT_TYPES` 是类方法，返回 `required` / `optional` / `hidden`；`RETURN_TYPES` 是元组，只有一个输出时末尾逗号不能少；`FUNCTION` 指定实际调用的方法名；实例方法接收命名参数并返回元组。

### V3：对象化 schema + extension 入口

V3 节点继承 `io.ComfyNode`，实现两个类方法：`define_schema` 与 `execute`。核心结构（官方 V3 Migration 示例改写）：

```python
from comfy_api.latest import ComfyExtension, io

class Example(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MyPack_Example",
            display_name="Example Node",
            category="examples",
            description="Example V3 node.",
            inputs=[
                io.Image.Input("image"),
                io.String.Input("label", default="hello", multiline=False),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF,
                             control_after_generate=True),
            ],
            outputs=[io.String.Output(display_name="text")],
        )

    @classmethod
    def execute(cls, image, label, seed) -> io.NodeOutput:
        return io.NodeOutput(f"{label}:{seed}")

class MyExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [Example]

async def comfy_entrypoint() -> MyExtension:
    return MyExtension()
```

`max=0xFFFFFFFFFFFFFFFF` 是 64 位无符号整数上限，与官方 V3 文档的 seed 示例一致；`control_after_generate=True` 在界面上添加“生成后如何处理 seed”的控件，等价于 `io.ControlAfterGenerate.randomize`。

### 对照表

| 维度 | V1 | V3 |
|---|---|---|
| 节点基类 | 普通类 | `io.ComfyNode` |
| 输入声明 | `INPUT_TYPES()` 字典 | `define_schema()` 返回 `io.Schema`，输入是对象列表 |
| 输出声明 | `RETURN_TYPES` / `RETURN_NAMES` | `outputs=[io.Image.Output(...)]` |
| 执行方法 | `FUNCTION` 指向任意方法名 | 固定为 `execute` 类方法 |
| 注册方式 | `NODE_CLASS_MAPPINGS` / `NODE_DISPLAY_NAME_MAPPINGS` | `ComfyExtension.get_node_list()` + `comfy_entrypoint()` |
| 缓存指纹 | `IS_CHANGED` | `fingerprint_inputs` |
| 输入校验 | `VALIDATE_INPUTS` | `validate_inputs` |
| 实例状态 | 可用 `__init__` 保存状态 | 节点类会被清理，`__init__` 不保留状态，全部用类方法 |
| 懒求值 | `check_lazy_status` | `check_lazy_status` 类方法 |
| 扩展生命周期 | 无统一入口 | `on_load()`、`get_node_list()` |

V3 文档给出的官方定位是：V1 仍被完全支持，新节点推荐 V3；`comfy_api.latest` 指向最新仍在开发的版本号，前一个版本号视为稳定版。写节点包时固定一个 API 版本导入（如 `comfy_api.v0_0_2`）可以避免 `latest` 变动带来的意外。

## 注册、发现与加载生命周期

ComfyUI 启动时扫描 `custom_nodes/` 下的 Python 模块（目录含 `__init__.py`，或单个 `.py` 文件），逐个尝试导入。v0.49.0 `nodes.py` 的加载顺序是：

1. 导入模块；导入过程中出错，会在控制台打印 traceback，并标记该模块加载失败，但不会阻止其他模块加载。
2. 检查模块是否导出 `NODE_CLASS_MAPPINGS`。如果有，按 V1 注册节点，并用 `NODE_DISPLAY_NAME_MAPPINGS` 补显示名；注册后直接返回，**不再看 `comfy_entrypoint`**。
3. 否则检查是否导出 `comfy_entrypoint`。它可以是同步或异步函数；返回的必须是 `ComfyExtension` 实例，否则打印警告并跳过。
4. 调用 `await extension.on_load()`，再 `await extension.get_node_list()`，遍历每个节点类，调用 `GET_SCHEMA()` 拿到 `node_id`，注册到节点表。
5. 若模块导出了 `WEB_DIRECTORY`，把该目录下的 `.js` 作为前端扩展提供。只服务 `.js` 文件。

两个直接推论：

- **一个模块不要同时导出 V1 映射和 V3 入口**。因为加载逻辑是 `if V1 ... elif V3`，V1 会先命中并返回，V3 节点不会注册，而且通常没有明显报错。
- **改完节点代码必须重启 ComfyUI**。节点只在启动时导入一次；界面刷新不会重新加载 Python 模块。

## 常用数据类型

服务端数据通过类型名在节点间约束；前端会阻止明显不匹配的连线。官方 Datatypes 与 Images/Masks 文档给出的核心类型如下：

| 类型 | Python 形态 | 形状/内容 | 备注 |
|---|---|---|---|
| `INT` / `FLOAT` / `STRING` / `BOOLEAN` | `int` / `float` / `str` / `bool` | 标量 | widget 输入，可带 default/min/max/step |
| `COMBO` | `list[str]` 选项，值为 `str` | 下拉菜单 | V1 写成列表，V3 用 `io.Combo.Input(..., options=[...])` |
| `IMAGE` | `torch.Tensor` | `[B, H, W, C]`，通常 `C=3`（RGB） | **通道在后**；一张图也按 `B=1` 的批次处理 |
| `MASK` | `torch.Tensor` | 常见 `[B, H, W]`，也可能被 squeeze 成 `[H, W]` | `LoadImage` 从 alpha 通道生成；无 alpha 时给 `[1,64,64]` 默认 mask |
| `LATENT` | `dict` | `samples` 键为 `[B, C, H, W]` 的 tensor，图像模型中常见 `C=4` | **通道在前**，宽高约为像素图的 1/8 |
| `CONDITIONING` | 条件结构 | 由 CLIP 编码产生，供采样器的 positive/negative 使用 | 自定义节点通常只传递，不手工构造 |
| `MODEL` / `CLIP` / `VAE` | 模型对象 | 分别供采样、文本编码、编解码使用 | 不要序列化进 JSON |
| `AUDIO` | `dict` | `waveform` 为 `[B, C, T]`，另有 `sample_rate` | 音频节点使用 |

处理 `IMAGE` 时最容易犯错的是把形状记成 `[B, C, H, W]`。ComfyUI 的 `IMAGE` 是 `[B, H, W, C]`，而 `LATENT.samples` 是 `[B, C, H, W]`。官方 Images and Masks 文档的总结很直接：**LATENT 是 channel first，IMAGE 是 channel last**。另外，节点返回张量时必须是元组 `(image,)`，不要写成 `(image)`——那只是加括号的表达式，不是元组；V3 里用 `io.NodeOutput(...)` 则不存在这个歧义。

## 懒求值、列表输入与子图扩展

### 懒求值（Lazy Evaluation）

默认情况下，节点执行前会先求值它所有的 required/optional 输入，意味着上游整棵子树都会运行。懒求值让节点先看到一部分输入，再决定还要不要请求其余输入：

1. 把某个输入标记为 lazy：V1 在输入选项里写 `{"lazy": True}`，V3 用 `io.Image.Input("image1", lazy=True)`。
2. 实现 `check_lazy_status`：返回“现在还需要求值哪些输入”的名字列表；返回空列表表示够了。该方法会被多次调用，直到所有需要的输入就绪。
3. 未求值的 lazy 输入在 `check_lazy_status` 里表现为 `None`（列表模式下是 `(None,)`）。

典型用途是 Switch 节点、ratio 为 0 或 1 时跳过另一条分支、以及 `ModelMergeSimple` 不需要加载某个模型的情况。官方文档的建议是：如果节点有“可能不需要某输入”的场景，把它做成 lazy 的成本很低。若想彻底阻止某条分支继续执行，还可用 `comfy_execution.graph.ExecutionBlocker`，但阻塞会一直向下游传播，无法在中间解除。

### 列表输入（List Processing）

ComfyUI 内部节点之间传递的数据总是 Python 列表，通常长度为 1；执行器调用节点前会拆包，调用后把每个返回值再包成长度 1 的列表。**这与 batch 不同**：一个 `IMAGE` 张量的 `[B,H,W,C]` 是一个数据条目，不是长度 B 的列表。

当输入列表长度大于 1 时，默认按列表逐项调用节点：输入列表长度不同时，较短的列表用最后一个值补齐；输出也是等长列表。要让节点自己接收整个列表，V1 设置 `INPUT_IS_LIST = True`；要声明某个输出本身是列表、需要展开处理，设置 `OUTPUT_IS_LIST = (True, ...)`。官方 `ImageRebatch` 例子说明：开启 `INPUT_IS_LIST` 后，连 `batch_size` 这种 widget 也会以列表形式传入，需要取 `batch_size[0]`。V3 对应 `Schema.is_input_list` 与 `Output(is_output_list=...)`。

### 节点展开与子图

节点展开（Node Expansion）是更高级的机制：节点的 `execute` 不直接返回值，而是返回一个字典，包含 `result`（占位输出）与 `expand`（要插入当前图的子图）。执行器把子图展开到当前图里，子图里的每个节点独立缓存。这就是自定义节点实现循环的方式（通过尾递归展开）。

官方推荐用 `comfy_execution.graph_utils.GraphBuilder` 构建子图：

```python
from comfy_execution.graph_utils import GraphBuilder

def load_and_merge(checkpoint_path1, checkpoint_path2, ratio):
    graph = GraphBuilder()
    ckpt1 = graph.node("CheckpointLoaderSimple", ckpt_name=checkpoint_path1)
    ckpt2 = graph.node("CheckpointLoaderSimple", ckpt_name=checkpoint_path2)
    merge = graph.node("ModelMergeSimple", model1=ckpt1.out(0), model2=ckpt2.out(0), ratio=ratio)
    return {"result": (merge.out(0),), "expand": graph.finalize()}
```

不要把它和前端 Subgraph 混为一谈：前端 Subgraph（Ch 23）是用户把一组节点折叠成可复用组件，有独立 `LGraph` 与 UUID；节点展开是服务端运行时把子图插入执行图。V3 中启用展开需要在 Schema 设置 `enable_expand=True`，并在 `NodeOutput(..., expand=...)` 传图。节点 ID 必须全局唯一且在多次执行间稳定，GraphBuilder 会处理前缀分配。

## 最小可运行自定义节点

下面写一个节点包 `comfyui-seed-slug`：根据前缀、提示词和 seed 生成安全文件名前缀，并生成一行 seed 日志文本。它只有纯 Python 逻辑，因此不依赖 torch，测试可以在任意 Python 3 环境运行。

### 文件结构

```
ComfyUI/custom_nodes/comfyui-seed-slug/
├── __init__.py                 # 导出 comfy_entrypoint
├── pyproject.toml              # 发布元数据（PublisherId、版本、依赖）
├── requirements.txt            # 运行依赖（本包无第三方依赖）
├── LICENSE
└── seed_slug_pack/
    ├── __init__.py
    ├── slug.py                 # 纯 Python 逻辑，无 ComfyUI 导入
    ├── nodes.py                # V3 节点与 extension
    └── test_slug.py            # 本地测试
```

### 纯 Python 逻辑：`seed_slug_pack/slug.py`

```python
"""Pure helpers for the seed-slug node pack. No ComfyUI or torch imports here."""
import re
from pathlib import PurePosixPath

NON_SLUG = re.compile(r"[^a-z0-9]+")
UNSAFE_PREFIX = re.compile(r"[^A-Za-z0-9_./-]+")

def slugify(text: str, max_len: int = 48) -> str:
    slug = NON_SLUG.sub("-", text.lower()).strip("-")
    if not slug:
        return "untitled"
    if len(slug) <= max_len:
        return slug
    cut = slug[:max_len].rstrip("-")
    return cut.rsplit("-", 1)[0] if "-" in cut else cut

def safe_prefix(prefix: str) -> str:
    if not prefix or not prefix.strip():
        return "batch/item"
    cleaned = UNSAFE_PREFIX.sub("_", prefix.strip()).strip("./")
    parts = [p for p in PurePosixPath(cleaned).parts if p not in ("", ".", "..")]
    return "/".join(parts) if parts else "batch/item"

def make_filename(prefix: str, prompt: str, seed: int) -> str:
    if seed < 0:
        raise ValueError("seed must be non-negative")
    return f"{safe_prefix(prefix)}_{slugify(prompt)}_{seed}"

def seed_log_line(seed: int, label: str = "") -> str:
    if seed < 0:
        raise ValueError("seed must be non-negative")
    tag = slugify(label, 32) if label.strip() else "unnamed"
    return f"[seed] {tag} seed={seed}"
```

为什么把纯逻辑单独放在 `slug.py`：导入 `nodes.py` 需要 ComfyUI 运行时，而 `slug.py` 不依赖它，可以在 CI 或没有 GPU 的机器上直接测试。真实节点代码通常都值得留出这样一层。

### 本地测试与真实输出

`seed_slug_pack/test_slug.py`：

```python
from slug import make_filename, seed_log_line, slugify

cases = [
    ("char/hero", "A Lighthouse at Night, 42!", 1234),
    ("", "  ", 0),
    ("../escape/path", "Golden Hour / Cliff", 18446744073709551615),
    ("char/hero", "海边灯塔 黄昏", 7),
]
for prefix, prompt, seed in cases:
    print(f"{prefix!r:20} -> {make_filename(prefix, prompt, seed)}")
print(seed_log_line(1234, "lighthouse"))
print("truncated:", slugify("a-very-long-prompt-with-many-words-that-keeps-going-and-going", 24))
try:
    make_filename("x", "y", -1)
except ValueError as exc:
    print("rejected:", exc)
```

在 `seed_slug_pack/` 目录下执行 `python3 test_slug.py`，本机真实输出：

```
'char/hero'          -> char/hero_a-lighthouse-at-night-42_1234
''                   -> batch/item_untitled_0
'../escape/path'     -> escape/path_golden-hour-cliff_18446744073709551615
'char/hero'          -> char/hero_untitled_7
[seed] lighthouse seed=1234
truncated: a-very-long-prompt
rejected: seed must be non-negative
```

注意第四行：中文提示词经过 `[^a-z0-9]+` 替换后为空，slug 退回 `untitled`。这是纯 ASCII slug 的明确边界，不是 bug；若需要中文文件名，应改成保留 Unicode 字母的规则并在目标文件系统上测试。

### V3 节点：`seed_slug_pack/nodes.py`

```python
from comfy_api.latest import ComfyExtension, io
from .slug import make_filename, seed_log_line

class SeedSlugFilename(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SeedSlug_Filename",
            display_name="Seed Slug Filename",
            category="utils/filename",
            description="Build a filesystem-safe filename prefix from prefix, prompt, and seed.",
            inputs=[
                io.String.Input("prefix", default="batch/item"),
                io.String.Input("prompt", default="", multiline=True),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF,
                             control_after_generate=True),
            ],
            outputs=[io.String.Output(display_name="filename_prefix")],
        )

    @classmethod
    def execute(cls, prefix, prompt, seed) -> io.NodeOutput:
        return io.NodeOutput(make_filename(prefix, prompt, seed))

class SeedLogLine(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SeedSlug_LogLine",
            display_name="Seed Log Line",
            category="utils/log",
            description="Format a single-line seed record for logs.",
            inputs=[
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF),
                io.String.Input("label", default="", multiline=False),
            ],
            outputs=[io.String.Output(display_name="log_line")],
        )

    @classmethod
    def execute(cls, seed, label) -> io.NodeOutput:
        return io.NodeOutput(seed_log_line(seed, label))

class SeedSlugExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [SeedSlugFilename, SeedLogLine]
```

### 包入口：`__init__.py`

```python
from .seed_slug_pack.nodes import SeedSlugExtension

async def comfy_entrypoint() -> SeedSlugExtension:
    return SeedSlugExtension()

__all__ = ["comfy_entrypoint"]
```

### 依赖与元数据

`requirements.txt` 可以只放注释，表示没有额外第三方包：

```
# No third-party dependencies.
```

`pyproject.toml` 至少要能通过 `comfy node init` / Registry 校验（字段名以官方 Publishing 文档为准）：

```toml
[project]
name = "comfyui-seed-slug"
version = "0.1.0"
description = "Filename slug and seed log helpers for ComfyUI."
license = { file = "LICENSE" }
dependencies = []

[project.urls]
Repository = "https://github.com/your-name/comfyui-seed-slug"

[tool.comfy]
PublisherId = "your-publisher-id"
DisplayName = "Seed Slug Pack"
```

### 加载到 ComfyUI（未在本机实测）

把目录复制到 `ComfyUI/custom_nodes/comfyui-seed-slug/`，重启 ComfyUI。**未在本机实测，理论预期行为**：控制台没有 `Cannot import ... custom_nodes` 警告；在节点搜索里能看到 `Seed Slug Filename` 与 `Seed Log Line`；把 `Seed Slug Filename` 的 `filename_prefix` 输出接到 `SaveImage` 的 `filename_prefix` 输入；`SaveImage` 的 `images` 输入保持正常连接；点 Run 后输出目录出现带 slug 与 seed 的文件名前缀。

验证时可以先用 `--disable-all-custom-nodes` 启动一次确认核心工作流正常，再启用本节点；若节点没出现，先看控制台是否报导入错误。Ch 22 的隔离排错流程在这里同样适用。

## 如何阅读核心执行与缓存

想真正理解节点生命周期，直接读 v0.49.0 仓库里的 `execution.py` 与 `comfy_execution/caching.py`。建议按以下顺序：

1. **`server.py` 的 `/prompt` 路由**：校验 prompt，把任务放进 `PromptQueue`；返回 `prompt_id`。这解释了为什么提交是异步的。
2. **`execution.py` 的 `PromptExecutor.execute`**：创建 `DynamicPrompt`、缓存集 `CacheSet`，从输出节点集合开始做拓扑执行。
3. **`execution.py` 的 `execute` 函数**：每个节点先查 `caches.outputs.get(unique_id)`；未命中则组装输入、调用节点类、把结果写入缓存并通知 UI。
4. **`caching.py` 的 `CacheKeySetInputSignature`**：缓存键由节点类型、`fingerprint_inputs`/`IS_CHANGED` 值、排序后的输入值、以及祖先节点的签名组成。改一个输入或改一个上游节点，整条下游签名都变，缓存失效。
5. **`IsChangedCache`**：节点声明了 `IS_CHANGED` 或 `fingerprint_inputs` 才会调用；返回相同指纹就复用缓存。V3 Migration 文档专门提醒过这个反直觉点：`IS_CHANGED` 返回 `True` 并不代表“每次都重跑”，因为每次都返回相同值，反而会被当成没变。
6. **`Schema.is_output_node` / `OUTPUT_NODE`**：标记输出节点，让执行器把它和它的依赖作为执行目标；没有连到任何输出节点的子图不会被执行。

V3 还提供 `not_idempotent`（V1 为 `NOT_IDEMPOTENT`）：为 `True` 时，即使图里另一个节点输入完全相同，也不复用缓存结果。对带副作用或依赖外部状态的节点要特别小心这个选项。`--force-output-rerun` 可以在缓存命中时强制重跑输出节点以重新写盘，但 API 节点保持正常缓存，避免重复付费调用。

## 打包、版本与发布

要把节点包发布到 Comfy Registry（ComfyUI-Manager 的包来源），官方 Publishing 流程是：

1. 在 Comfy Registry 建 publisher，拿到 publisher id；创建 Registry publishing API key（与 Partner Nodes 的 API key 不同）。
2. 在仓库运行 `comfy node init` 生成或补全 `pyproject.toml`：`name`、`version`（语义化版本）、`license`、`dependencies`、`Repository`、`[tool.comfy]` 下的 `PublisherId` 与 `DisplayName`。
3. 用 `.comfyignore` 排除测试、设计稿、大样本；语法同 `.gitignore`，只对已被 git 跟踪的文件生效，`[tool.comfy].includes` 可强制包含被忽略目录。
4. 用 `comfy node publish` 发布，或在 GitHub Actions 中用 `Comfy-Org/publish-node-action` 配 `REGISTRY_ACCESS_TOKEN` 自动发布。

版本号要遵守语义化版本：修 bug 增 patch，加向后兼容输入增 minor，删除/改语义增 major。节点 `node_id` 是工作流里的 `class_type`，一旦发布就不要改名；要改名时用 V3 的节点替换（`io.NodeReplace`，在 `on_load` 里注册）做迁移，否则旧工作流会报缺节点。

## 对比与取舍

| 需求 | 写自定义节点 | 用内置节点组合 | 用外部脚本 / API |
|---|---|---|---|
| 单个工作流里复用的小逻辑 | 合适，但要维护包 | 优先，Subgraph/模板即可 | 过度设计 |
| 需要新张量运算或特殊文件处理 | 合适 | 难以表达 | 可用，但脱离画布复用 |
| 批量生产、命名、账本 | 不必要 | 不需要 | 合适，见 Ch 25 |
| 只改前端界面或快捷键 | 写 JS 扩展 | 不适用 | 不适用 |
| 需要读取外部服务或数据库 | 可行但要处理异步与失败 | 不适用 | 通常更合适 |

判断规则：如果逻辑只在你的批处理脚本里用一次，不要写节点；如果它要被多个工作流复用、需要出现在画布上供人调参、或要作为团队资产发布，再写节点。自定义节点是产品资产，不是脚本的替代品。

## 底层机制：它是怎么运行的？

把一次节点执行串起来：

```
启动：导入 custom_nodes 模块
  → 读 NODE_CLASS_MAPPINGS 或 comfy_entrypoint()
  → GET_SCHEMA() 得到 node_id / inputs / outputs
  → 注册到全局节点表（名称冲突时后加载者覆盖，需加前缀避免）

运行：POST /prompt 提交 API JSON
  → 校验节点类型与输入类型
  → 从输出节点反向确定需要执行的子图
  → 对每个节点：
       1. 查缓存（类型 + 指纹 + 输入 + 祖先签名）
       2. 命中 → 复用输出；未命中 → 组装输入
       3. 若存在 lazy 输入 → 先调 check_lazy_status，按需拉取上游
       4. 若输入是列表 → 逐项 map_node_over_list
       5. 调用 execute / FUNCTION，检查返回类型与数量
       6. 写缓存、发送 executed / progress 消息
  → 输出节点写文件或返回 UI 数据
```

几个由此推出的结论：

- **V3 节点没有实例状态**：所有方法都是类方法，节点类在执行前会被处理。不要指望在 `__init__` 里缓存连接或计数器；需要全局状态时用模块级对象或 `on_load` 初始化的资源。
- **缓存是按签名而不是按节点 ID**：两个节点类型相同、输入相同、祖先相同，可能共享输出；这就是 `not_idempotent` 存在的原因。
- **列表处理发生在调用节点之前**：节点看到的是一个输入列表里的单个元素（除非 `INPUT_IS_LIST`），所以不要自己再对普通输入做拆包。
- **错误会在不同阶段暴露**：导入错误在启动时打印；schema 错误在节点注册或校验时出现；返回类型不匹配在运行时抛异常；缺依赖在导入阶段就失败。

## 踩雷集锦

1. **“在 `__init__.py` 里同时写 V1 映射和 V3 入口，双保险” → V1 先命中，V3 被跳过。**
   v0.49.0 的加载逻辑是 `if NODE_CLASS_MAPPINGS ... elif comfy_entrypoint`。一个模块只选一种注册方式；迁移时把 V1 映射删干净。

2. **“V3 里还写 `def execute(self, ...)` 或 `FUNCTION = ...`” → 节点不会被正确调用。**
   V3 固定 `execute` 为**类方法**，没有 `FUNCTION` 属性；参数名必须与 schema 输入 `id` 一致。迁移时逐项对照 V3 Migration 表格。

3. **“返回单个张量而不是 `io.NodeOutput` / 元组” → 运行时报返回数量或类型错误。**
   V1 要返回与 `RETURN_TYPES` 等长的元组，单输出也要 `(image,)`；V3 用 `io.NodeOutput(value)`，多输出按顺序传参。返回类型必须与 schema 声明一致。

4. **“在节点里 import 了第三方库，但没写进 requirements.txt” → 用户安装后节点加载失败。**
   导入错误只会在控制台打印，画布上表现为“缺节点”。把运行依赖写进 `requirements.txt` 或 `pyproject.toml`，并在干净虚拟环境里验证导入。

5. **“`IS_CHANGED` 返回 `True` 表示每次强制重跑” → 每次都返回相同值，缓存反而一直命中。**
   指纹应该随真正影响输出的输入变化，例如文件内容哈希或版本号；要强制重跑可考虑 `not_idempotent` 或改变输入。

6. **“节点 ID 随便改，反正是自己用” → 已保存工作流全部变成缺节点。**
   `node_id` 是工作流 JSON 里的 `class_type`。发布后不要改；确需改名用 `io.NodeReplace` 做兼容映射，并保留旧 ID 的迁移期。

## 进阶：再往深一层

- **读 `comfy_api/latest/_io.py`**：所有输入输出类型、`Schema` 默认值、`NodeOutput` 行为都在这里；比文档更完整，也是核对参数名的最快方式。
- **节点替换（Node Replacement）**：`ComfyExtension.on_load` 中调用 `api.node_replacement.register(io.NodeReplace(...))`，把旧节点 ID 映射到新节点；注意 `old_widget_ids` 是按位置映射 widget 的关键。
- **进度与预览**：V3 用 `ComfyAPI().execution.set_progress(...)` 报告进度；返回 UI 预览用 `ui.PreviewImage`、`ui.PreviewText` 等 helper，输出节点保存图片可用 `ui.ImageSaveHelper`。
- **异步执行**：V3 支持 `async def execute`，适合 I/O 或外部 API 调用；同步节点不要在里面阻塞太久，否则会拖住执行线程。
- **安全边界**：自定义节点在 ComfyUI 进程内拥有完整 Python 权限。只安装可信来源的节点；发布自己的节点时不要执行未声明的网络请求或写工作流目录之外的文件。

## 动手练习

1. 把 `SeedSlugFilename` 扩展一个 `uppercase` 布尔输入，勾选时把 slug 转大写；先在 `test_slug.py` 里为纯函数写测试，再改节点 schema。
2. 给 `SeedSlugFilename` 增加 `fingerprint_inputs`，把 `prefix`、`prompt`、`seed` 拼接返回；思考为什么只返回常量是不对的。
3. 写一个最小 lazy 节点：输入 `flag`、`a`、`b`（后两者 lazy），`flag` 为 true 时只请求 `a`；在 ComfyUI 里用两个耗时上游验证未请求的分支没有执行。
4. 导出你节点包运行后的工作流 API JSON，找出 `SeedSlug_Filename` 的 `class_type` 与输入字段，确认与你写的 schema 一致。
5. 用 `comfy node init` 为节点包生成 `pyproject.toml`，填写版本与 PublisherId 字段；先不要发布，检查 `.comfyignore` 是否排除了测试文件。

## 本章重点整理

- 自定义节点分纯服务端、纯客户端、独立客户端+服务端、强耦合四类；API 模式只兼容纯服务端与不依赖前端交互的节点。
- V1 用 `INPUT_TYPES`/`RETURN_TYPES`/`NODE_CLASS_MAPPINGS`；V3 用 `io.ComfyNode`、`define_schema`、`execute`、`ComfyExtension` 与 `comfy_entrypoint`。
- 加载时 `NODE_CLASS_MAPPINGS` 优先于 `comfy_entrypoint`；同一模块不要混用两种注册方式。
- `IMAGE` 形状 `[B,H,W,C]`，`LATENT.samples` 形状 `[B,C,H,W]`，`MASK` 常见 `[B,H,W]` 或 `[H,W]`。
- 懒求值靠 lazy 输入标记与 `check_lazy_status`；列表处理与 batch 不是一回事；节点展开用 `result`/`expand` 子图实现循环。
- 缓存按节点类型、输入指纹与祖先签名命中；改输入或上游会让缓存失效；`not_idempotent` 用于禁止复用。
- 节点包要带 `requirements.txt`、`pyproject.toml`、许可证与测试；发布后不要改 `node_id`。
- 当需求只是批处理脚本或一次性转换时，优先外部脚本，不要为它写节点。

## 自我检核

- [ ] 不看笔记，能写出 V3 节点的最小骨架，并说出 `define_schema` 与 `execute` 各自的职责吗？
- [ ] 为什么同一个模块同时导出 `NODE_CLASS_MAPPINGS` 和 `comfy_entrypoint` 时 V3 节点可能不出现？
- [ ] `IMAGE` 与 `LATENT` 的张量形状分别是什么？为什么不能混用？
- [ ] 一个节点声明了 lazy 输入，但没有实现 `check_lazy_status`，会发生什么？
- [ ] 列表输入与 batch 维度有什么区别？什么情况下需要 `INPUT_IS_LIST`？
- [ ] 缓存键由哪些部分组成？要让节点在文件内容变化后重跑，应该改哪里？
- [ ] 节点发布后能否修改 `node_id`？如果不能，正确做法是什么？
- [ ] 举一个“不应该写自定义节点”的具体场景，并说明替代方案。

## 延伸阅读

- **[ComfyUI Custom Nodes: Architecture](https://docs.comfy.org/custom-nodes/overview)**
  - 读“Client-Server Model”与四类节点表；能判断自己的节点属于哪一类、是否兼容 API 模式。前提：知道浏览器前端与 Python 服务端的分工。
- **[V3 Migration: V1 to V3 Schema](https://docs.comfy.org/custom-nodes/v3_migration)**
  - 读“Core Concepts”“Migration Steps”“Complete Example”；能逐项把 V1 节点迁移到 V3，并理解 `fingerprint_inputs` 与 `IS_CHANGED` 的语义差异。前提：写过或读过一个 V1 节点。
- **[Data Types](https://docs.comfy.org/custom-nodes/backend/datatypes) 与 [Images, Latents, and Masks](https://docs.comfy.org/custom-nodes/backend/images_and_masks)**
  - 读张量类型表、MASK 形状说明与 LATENT 字典结构；能避免通道顺序与维度个数错误。前提：了解 torch.Tensor 的基本形状概念。
- **[Node Lifecycle](https://docs.comfy.org/custom-nodes/backend/lifecycle) 与 [Lazy Evaluation](https://docs.comfy.org/custom-nodes/backend/lazy_evaluation)**
  - 读启动加载流程与 `check_lazy_status` 示例；能解释节点为何需要重启、懒输入如何避免上游执行。前提：读过本章的注册与执行流程。
- **[Publish Custom Nodes to the Comfy Registry](https://docs.comfy.org/registry/publishing)**
  - 读 publisher 创建、`pyproject.toml` 字段、`.comfyignore` 与 CLI/CI 发布；能准备一个可被 Manager 安装的节点包。前提：已有可用的节点仓库。

→ [Ch 27 可复现工作流包：版本、依赖清单、许可证与交接](./27-reproducible-workflow-pack.md)
