# Ch 02 界面、文件与元数据：画布、资产库、工作流 JSON 与内嵌元数据

> **目标**：能在 ComfyUI 工作区里找到节点、模型、工作流和生成素材，能保存与恢复工作流 JSON，并能判断一张生成图为什么能或不能还原出工作流。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）、前端 1.61–1.62 系列与 docs.comfy.org 在 2026-12-17 的页面为基线。编写环境没有可用的 NVIDIA 驱动，也没有安装 ComfyUI；界面状态、操作结果和耗时均属于未在本机实测的理论预期行为（关键处另有标注），并给出验证方式。

## 为什么需要这个？

节点图回答“数据怎样流动”，界面和文件回答“人怎样操作、结果怎样留下来”。ComfyUI 的画布只是工作台：关掉浏览器或切换工作流后，画布不会自动变成长期资产。你需要分清哪些东西在内存里，哪些写进了磁盘，哪些被封装在生成文件的元数据里。

两个场景最容易出问题：

- **第一次出图后找不到结果**：不知道 `output/` 在哪里，也不知道 Assets 面板为什么只列出部分文件。
- **把 PNG 发给别人，以为对方能接着改**：经过截图、聊天软件压缩或图片编辑器重存后，内嵌的工作流可能已经消失；拖进画布只得到一个 `Load Image` 节点。

本章把界面、文件格式和元数据放在同一张地图上：先知道每个区域负责什么，再知道保存和恢复的路径，最后用命名与目录规划把它们变成可维护的资产。

## 先建立直觉

把 ComfyUI 工作区想成一张工作台加四个仓库：

```text
顶栏：工作流标签 / Run / 队列 / 登录 / 右侧面板开关
左侧栏：Assets / Nodes / Models / Workflows / Apps / Job History
画布：节点、连线、分组、备注 + 缩放、小地图、Focus Mode
右侧面板：Parameters / Info / Settings / Issues
底部面板：Shortcuts / Logs（Desktop 另有 Terminal）
```

四个仓库分别是：`models/` 中的模型权重（Model Library）、保存下来的 `.json` 工作流（Workflows）、`input/` 与 `output/` 中的媒体文件（Assets），以及队列与运行历史（Job History）。

画布上的图是“编辑态”，磁盘上的工作流 JSON 是“保存态”，提交给服务器的 API prompt 是“执行态”，生成文件里的 `workflow`/`prompt` 字段是“回程票”。四者相关，但不是同一份东西。

## 工作区地图：画布、侧栏与面板

官方 Interface Overview 把工作区分成左侧栏、画布、右侧面板、顶栏、底部面板与画布工具栏六个区域。顶栏 Run bar 包含批量次数、Run、队列模式、Cancel 和活动任务数；队列模式有 `Run`（点击才入队）、`Run (On Change)`（工作流变化时入队）与 `Run (Instant)`（当前任务结束后再次入队）。实验阶段保持手动 Run，避免还没改完参数就反复占用显存。

## 左侧栏：节点、模型、工作流与素材

### Node Library：找节点与加入画布

**Nodes** 打开 Node Library，列出 Comfy Core、Partner Nodes 和已安装的自定义节点，支持搜索、书签与拖拽添加。

- **Essentials**：按任务分组的常用节点网格，Comfy Cloud 和 nightly 构建启用；稳定版自托管通常只显示 **All nodes**。
- **All nodes**：完整列表，可按 Comfy Nodes、Partner Nodes、Extensions、Blueprints 过滤，支持分类顺序或 A-Z 排序。

把输出端口拖到空白画布并松开，会打开按数据类型过滤的节点搜索框，选中后自动连好线；按住 `Shift` 再松开则打开上下文菜单。

### Model Library：本地模型与拖拽加载

**Models** 打开 Model Library，按 `checkpoints`、`loras`、`vae`、`controlnet`、`diffusion_models`、`upscale_models`、`text_encoders` 等文件夹展示 `models/` 及 `extra_model_paths.yaml` 中的文件。

| 操作 | 行为 |
|---|---|
| 展开文件夹 | 默认在展开时加载内容，模型多时减少等待 |
| 搜索 | 按名称和相关字段过滤，搜索会加载全部文件夹补全结果 |
| 悬停 | 有元数据时显示标题、文件名、架构、作者、预览图和触发词 |
| 刷新 | 点面板刷新按钮或按 `R`，重新扫描节点定义与模型下拉列表 |
| 拖拽 | 拖到画布创建匹配加载器：`checkpoints` → `CheckpointLoaderSimple`，`loras` → `LoraLoader`，`vae` → `VAELoader` |

Model Library 不列图片、视频、音频等媒体；媒体在 Assets。新模型不在下拉列表时，先确认它在 ComfyUI 读取的目录中，再按 `R` 或重启。

### Workflows：已保存工作流与打开标签

**Workflows**（快捷键 `w`）管理保存的图：

- **Open**：当打开的工作流位置设为 Sidebar 时，列出当前打开的图；默认位置是顶栏标签，此时 Open 分区隐藏。
- **Bookmarks**：收藏的工作流。
- **Browse**：按存储路径展示的文件夹树。

搜索框按路径过滤。单个工作流可打开、重命名、删除、收藏、拖拽；右键菜单提供 **Insert**（插入当前图）和 **Duplicate**（复制）。顶栏标签和 Sidebar 列表展示同一批打开的工作流。

### Assets：生成素材与导入素材

**Assets** 把媒体分成 **Generated**（工作流保存的生成文件）和 **Imported**（上传的参考图、视频等输入素材）。一次运行产生多个输出时，卡片用角标显示数量，点击进入该任务的文件夹视图。

| 操作 | 说明 |
|---|---|
| 搜索 / 视图 | 按文件名过滤；切换列表、Grid (small)、Grid (large) |
| 插入为节点 | 右键 Insert as node，或拖到画布，创建匹配的加载节点 |
| 导出工作流 | 对带元数据的文件，可打开为新标签或导出 JSON |
| 下载 | 单文件直接下载；Cloud 上多选可打包 ZIP |
| 删除 | Cloud 删除存储文件；自托管若不支持文件删除，只从资产库移除，磁盘文件可能仍在 |

自托管资产库系统需要启动时带 `--enable-assets` 并且数据库可用；不带时面板仍可打开，但展示本地历史与输出目录里的文件。Comfy Cloud 默认启用资产库。

### Job History 与队列

**Job History** 要在设置中打开 **Docked job history/queue panel**（`Comfy.Queue.QPOV2`）后才出现在左侧栏。该设置带实验性质，稳定版默认关闭，nightly 默认开启；关闭时仍可通过浮动队列面板查看任务。

- **All / Completed / Failed**：全部、已完成、失败任务；Failed 只在有失败任务时出现。
- **Running / Queued**：查看进度、取消、复制 job ID、在新标签打开工作流。
- **Completed**：查看素材、插入当前工作流、下载、导出工作流、复制 job ID。
- **Failed**：打开工作流、复制错误信息、报告错误、从历史移除。
- **Clear queue**：取消尚未开始的排队任务，不停止正在执行的任务。

Comfy Cloud 可同时运行多个工作流，但画布一次只聚焦一个任务；点击另一个任务只改变显示焦点，不改变执行顺序。

## 画布与右侧面板：编辑、定位与排错

### 画布导航与 Focus Mode

| 功能 | 默认快捷键 / 入口 | 作用 |
|---|---|---|
| 适配视图 | `.` | 无选中时适配整张图；有选中时适配选区 |
| 小地图 | `Alt + Shift + M` | 显示节点与连线的缩略图，可开关 |
| Focus Mode | `F` | 隐藏顶部菜单、左右侧栏和底部面板，只留画布外壳 |
| 选择 / 手形平移 | `v` / `h` | `v` 编辑选择，`h` 只读平移 |
| 连线显隐 | 工具栏、View 菜单或 `L` | 临时隐藏所有或选中节点的连线，不改变连接 |
| 刷新节点定义 | `R` | 重新扫描节点与模型下拉列表 |

**Focus Mode** 不删除侧栏和底部面板；再次按 `F` 或点左上角菜单即可退出。**小地图**可按设置显示节点颜色、连线、分组、Bypass 状态和错误状态；大图里先定位红色错误节点再放大处理。

拖动节点或分组时，前端 1.61.9 及以上的 **Smart Guides** 默认提供三类吸附：边缘/中心对齐（Edges）、重复相邻间距（Spacing）、让连线拉直（Wires）。拖动时按住 `Shift` 可临时关闭智能引导线，改为吸附到网格。设置中的 **Always snap to grid** 默认关闭。

### Right Side Panel：参数、说明与 Issues

右侧面板从顶栏右上角打开，标签随选中内容变化：

| 选中状态 | 面板标题 | 标签 |
|---|---|---|
| 没有选中 | Workflow Overview | Parameters、Nodes、Settings |
| 选中一个节点 | 节点名称 | Parameters、Info、Settings，必要时有 Issues |
| 选中子图节点 | 子图名称 | Parameters、Settings、Issues、Edit subgraph |
| 选中多个对象 | 选中数量 | Nodes、Settings，必要时有 Issues |

- **Parameters**：列出输入；高级输入收在 `ADVANCED INPUTS` 分区；可重命名、收藏、重置默认值。
- **Nodes**：无选中时列出整张图的节点输入，可搜索、折叠、直接编辑。
- **Info / Settings**：Info 显示当前节点的内置文档；Settings 设置节点状态（Normal / Bypass / Mute）、颜色、固定位置。
- **Issues**：列出阻塞错误、缺失模型、缺失节点、可替换节点。加载工作流后若缺模型，会显示类似 `v1-5-pruned-emaonly-fp16.safetensors is missing` 的提示和应放入的目录。

收藏的输入会在无选中时显示在 Parameters 标签，适合频繁调整 `cfg`、`steps`、`seed`。

## 设置与快捷键

按 `Ctrl + ,`（macOS 为 `Cmd + ,`）打开 Settings。官方概览列出的主要分类有 **Comfy**（核心行为）、**Lite Graph**（画布渲染）、**Appearance**（外观）、**Keybinding**（快捷键）、**Server Config**（仅 Desktop 生效）和 **About**（版本与设备信息）。所有用户设置自动保存到 `ComfyUI/user/default/comfy.settings.json`。

完整快捷键在底部面板的 Shortcuts 标签和 Settings → Keybinding 中。常用的一组：

| 操作 | Windows / Linux | macOS |
|---|---|---|
| 运行 / 插到队列最前 | `Ctrl + Enter` / `Ctrl + Shift + Enter` | `Cmd + Enter` / `Cmd + Shift + Enter` |
| 中断当前执行 | `Ctrl + Alt + Enter` | `Cmd + Option + Enter` |
| 保存 / 打开工作流 | `Ctrl + S` / `Ctrl + O` | `Cmd + S` / `Cmd + O` |
| 撤销 / 重做 | `Ctrl + Z` / `Ctrl + Y` | `Cmd + Z` / `Cmd + Y` |
| Mute / Bypass 选中节点 | `Ctrl + M` / `Ctrl + B` | `Cmd + M` / `Cmd + B` |
| 打开设置 / 节点库 / 模型库 | `Ctrl + ,` / `N` / `M` | `Cmd + ,` / `N` / `M` |
| 打开工作流 / 队列 | `W` / `Q` | `W` / `Q` |
| 刷新节点定义 / 适配视图 | `R` / `.` | `R` / `.` |
| Focus Mode | `F` | `F` |

快捷键可在 Keybinding 中重绑定，也可保存为 JSON 预设，存放在用户目录的 `keybindings/` 下。改快捷键前先导出当前预设，避免与自定义节点命令冲突。

## 保存与加载：Workflow JSON

ComfyUI 菜单（左上角标志）的 **File** 子菜单提供：

| 菜单项 | 产物 | 用途 |
|---|---|---|
| Open | 打开磁盘工作流 | 继续编辑 |
| Save / Save As | 保存当前工作流 | 本地管理 |
| Export | 下载工作流 JSON | 分享、备份、版本控制 |
| Export (API) | 下载 API 格式 prompt | 程序提交，Ch 24 展开 |
| Export (Workflow Image) | 画布 PNG，内嵌工作流 | 图片查看器可看，拖回可恢复；需前端 1.61.4+ |

给同事分享时，优先同时给出 `.json` 和一张带元数据的 PNG，接收方可按习惯选择打开方式。

### UI Workflow JSON 与 API prompt 的区别

| 维度 | UI 保存格式 | API 格式 |
|---|---|---|
| 入口 | `File → Save` / `Ctrl + S` | `File → Export (API)` |
| 扩展名 | `.json` | `.json` |
| 节点表示 | 节点数组与界面字段 | 以节点 ID 为键的对象 |
| Widget 值 | 包含 | 包含 |
| 位置、尺寸、颜色、分组 | 包含 | 不包含 |
| 主要用途 | 在 ComfyUI 前端重新打开 | 提交给 ComfyUI 服务或 Cloud API |
| 能否在 UI 打开 | 可以 | 可以，但没有布局 |

下面是 UI 保存格式的**结构示例**，符合官方 Workflow JSON v1.0 schema，但不是完整可执行的文生图工作流：

```json
{
  "version": 1,
  "state": {"lastNodeId": 1, "lastLinkId": 0, "lastGroupId": 0},
  "nodes": [
    {"id": 1, "type": "CheckpointLoaderSimple", "pos": [0, 0], "size": [315, 98], "flags": {}, "order": 0, "mode": 0,
     "properties": {"Node name for S&R": "CheckpointLoaderSimple"},
     "widgets_values": ["v1-5-pruned-emaonly-fp16.safetensors"]}
  ],
  "links": [], "groups": [], "config": {}, "extra": {}
}
```

这里能看到 UI 格式的关键字段：`version`、`state`、`nodes` 是 schema 必填项；`nodes` 是数组，每个节点带 `id`、`type`、`pos`、`size`、`mode`、`properties` 等字段；`widgets_values` 保存 widget 值；`links` 保存连线；`extra` 可保存前端附加信息。

API prompt 把同样的信息压成“节点 ID → 节点”的对象，每个节点保留 `class_type` 与 `inputs`，连线写成 `["上游节点ID", 输出槽位]`，去掉布局、颜色、分组。Ch 03 给出完整的七节点 API prompt；Ch 24 再解释节点映射、批处理和服务端提交。

## 文件元数据：生成文件里的回程票

### 两个字段：`workflow` 与 `prompt`

官方 Workflow Metadata 文档说明，ComfyUI 保存输出时通常写入两个 JSON 字段：

| 字段 | 内容 | 用途 |
|---|---|---|
| `workflow` | 完整工作流图，包括节点、连线、布局 | 在前端恢复可编辑画布 |
| `prompt` | 执行用 API prompt，包括节点与输入 | 程序读取、执行或审计 |

简化后的结构如下：

```json
{"workflow": {"nodes": [], "links": []}, "prompt": {"3": {"class_type": "KSampler", "inputs": {}}}}
```

实际内容取决于工作流和 ComfyUI 版本；自定义节点可以通过 `extra_pnginfo` 追加字段。一个文件可能只有 `workflow` 而没有 `prompt`，也可能相反。两个字段都不是数字签名，不能证明作者或未被修改。

### 哪些格式能带元数据

| 输出格式 | 元数据位置 |
|---|---|
| PNG | PNG `tEXt` 文本块 |
| Animated PNG | PNG 文本元数据 |
| Animated WebP | EXIF 标签，内容形如 `workflow:{JSON}`、`prompt:{JSON}` |
| MP4 / WebM | 容器 metadata 标签 |
| `.latent` | Safetensors metadata |
| `.safetensors` | 由包含工作流信息的保存节点写入时，存于 Safetensors metadata |

官方表格列出的是 **Animated WebP** 的 EXIF 标签，不是所有静态 WebP；是否写入还取决于保存节点和写入路径。普通模型 checkpoint 也是 `.safetensors`，但通常只包含权重与模型元数据，不等于包含工作流。

### 怎样恢复、怎样关闭

默认情况下，`Save Image` 写出的 PNG 内嵌工作流。恢复方法：把文件拖进画布，或通过 `File → Open` 选择文件。若文件同时有 `workflow` 和 `prompt`，ComfyUI 用 `workflow` 重建画布；若没有 `workflow`，支持的媒体文件会被当作普通输入，例如拖入无工作流的 PNG 会创建一个 `Load Image` 节点（以上恢复行为未在本机实测，理论预期行为）。

关闭自托管/Portable 的元数据写入：

```bash
python main.py --disable-metadata
```

启用后保存节点不再写 prompt metadata，文件不能再用来恢复工作流。Comfy Desktop 在 **Settings → Server Config** 中提供 **Disable saving prompt metadata in files**。自定义保存节点可能使用自己的逻辑，该参数主要作用于核心写入路径。

### 用 Python 读取 PNG 的 `tEXt` 字段

下面的脚本只依赖 Python 标准库，读取 PNG `tEXt` 块中的 `workflow` 和 `prompt` 并校验 JSON；WebP、MP4、safetensors 需要各自格式的解析方式。

```python
import json, struct, sys

def read_png_text(path):
    data = open(path, "rb").read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    pos, fields = 8, {}
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos+4])[0]
        kind, body = data[pos+4:pos+8], data[pos+8:pos+8+length]
        pos += 12 + length
        if kind == b"tEXt":
            key, _, value = body.partition(b"\x00")
            if key in (b"workflow", b"prompt"):
                fields[key.decode()] = value.decode("utf-8")
        if kind == b"IEND":
            break
    return fields

fields = read_png_text(sys.argv[1])
for key in ("workflow", "prompt"):
    if key in fields:
        print(f"{key}: valid JSON, top-level keys = {sorted(json.loads(fields[key]))}")
    else:
        print(f"{key}: missing")
```

本机用合成的测试 PNG 在 Python 3.14.4 上运行过这段代码，真实输出如下（测试文件不是 ComfyUI 生成的）：

```text
$ python3 read_png_workflow.py sample_workflow.png
workflow: valid JSON, top-level keys = ['links', 'nodes', 'state', 'version']
prompt: missing
```

在真实生成文件上，你应当看到 `workflow` 和 `prompt` 两个字段（除非关闭了元数据或文件被其他软件重写）。普通模型 checkpoint 通常是 `.safetensors`，但其 metadata 不一定包含工作流。

## 素材命名与目录规划

把四类文件分开放，恢复和备份会轻松很多：

| 类型 | 典型位置 | 建议命名 | 注意 |
|---|---|---|---|
| 工作流 | ComfyUI 用户目录下的 workflows 存储 | `part1/txt2img_sd15_512.json` | 用 `Ctrl + S` 保存，不依赖画布标签 |
| 模型 | `ComfyUI/models/checkpoints/` 等 | 保留原始文件名并记录来源 | 改名会破坏旧工作流的 `ckpt_name` |
| 输入素材 | `ComfyUI/input/` | `charA/ref_front_01.png` | 按项目分目录 |
| 输出素材 | `ComfyUI/output/` | 由 `filename_prefix` 控制 | 加项目、日期、模型、尺寸前缀 |

模型和输入素材被工作流按名称引用。移动或重命名模型、输入文件，甚至改变自定义节点包名，都可能让能打开的工作流在运行时找不到依赖。

`Save Image` 的 `filename_prefix` 默认是 `ComfyUI`，产出形如 `ComfyUI_00001_.png`。它支持占位符和子目录：

- `%date:yyyy-MM-dd%`、`%year%`、`%month%`、`%day%`、`%hour%`、`%minute%`、`%second%`：日期与时间字段。
- `%width%` / `%height%`：图像宽高；`%batch_num%`：批次序号。
- `%Empty Latent Image.width%`：另一个节点的 widget 值（界面在入队时展开）。

例如把 `filename_prefix` 设为 `part1/txt2img/%date:yyyy-MM-dd%_sd15_512`，输出会落在 `ComfyUI/output/part1/txt2img/` 下并带日期前缀，末尾追加五位计数器。文件名无法表达全部参数，实验表里仍要记录模型、尺寸、sampler 和 seed。

## 底层机制：保存、提交与恢复的路径

```text
编辑态（画布）
  │ Ctrl+S
  ▼
UI Workflow JSON（节点 + 连线 + 布局 + widgets_values）
  │ Run / Queue
  ▼
API prompt 快照（节点 ID + class_type + inputs）
  │
  ▼
服务端执行 → 输出节点
  ├─ Save Image 接收隐藏输入 prompt 与 extra_pnginfo
  ├─ 把 workflow/prompt 序列化为 JSON 文本
  └─ 写入 PNG tEXt（或其他格式的元数据位置）
        │
        ▼
生成文件（PNG/WebP/MP4/safetensors）
  │ 拖回画布或 File → Open
  ▼
读取 workflow → 重建画布；若没有 workflow → 作为普通媒体输入
```

这解释了三个常见疑问：

- **为什么改了画布，旧文件里的工作流不是最新的**：元数据来自生成那一刻提交的快照；生成后再改画布不会回写旧文件。
- **为什么导出的 API prompt 在界面里没有布局**：API 格式只保留执行所需的节点和输入；它能在界面打开，但没有位置、颜色、分组。
- **为什么图片还能看，工作流却打不开**：像素与元数据是两套数据。截图只复制像素，编辑器重存可能重建文件容器，元数据就丢了。

## 失败案例：截图与二次压缩为什么会丢工作流

```text
原始生成 PNG（含 tEXt: workflow + prompt）
   │ 在图片查看器里截图
   ▼
截图 PNG（只有像素，没有 workflow）
   │ 拖进 ComfyUI
   ▼
出现 Load Image 节点，而不是工作流
```

同类问题还会发生在：把 PNG 发到会压缩图片的聊天软件，对方保存的是重新编码后的图片；用图像编辑器打开后另存为 JPEG；在视频编辑软件里重新导出 MP4，容器 metadata 被重建；启动时加了 `--disable-metadata` 或 Desktop 开启了关闭元数据选项。以上界面结果未在本机实测，理论预期行为。

**排查方法**：把文件拖回画布。出现 `Load Image`、`Load Video` 等加载节点而不是工作流节点，就说明文件没有可用的 `workflow` 字段；用前面的 Python 脚本检查 `tEXt`，确认 `workflow` 存在且 JSON 有效。

**正确做法**：同时保存三样东西：`Ctrl + S` 保存的 UI Workflow JSON、一张带元数据的图片，以及一份写明模型文件名、节点版本、参数、种子和输出路径的实验记录。

即便元数据还在，也不代表工作流一定能直接运行。官方文档提醒：工作流不包含模型文件、输入素材和自定义节点包；移动或改名模型、输入文件、自定义节点，仍然会让恢复后的工作流报错。恢复后若看到缺失模型提示，打开右侧 Issues 标签，按路径把文件放回模型目录，再按 `R` 刷新。

## 对比与取舍

| 保存方式 | 包含什么 | 优点 | 代价 / 边界 |
|---|---|---|---|
| UI Workflow JSON | 节点、连线、布局、widget 值 | 可完整恢复编辑状态，便于版本控制 | 文件较大；依赖本机模型与节点包 |
| API prompt JSON | 节点 ID、`class_type`、`inputs` | 适合程序提交与批处理 | 不含布局与界面信息 |
| 生成文件内嵌元数据 | `workflow` 与/或 `prompt` | 图和工作流一体，拖回即可恢复 | 重编码/截图会丢失；不是签名；不包含权重 |

## 踩雷集锦

1. **“截一张画布图就等于保存了工作流” → 截图只包含像素。** 截图没有 PNG `tEXt` 里的 `workflow`，拖回画布只会得到 `Load Image`；保存工作流用 `Ctrl + S` 或 `Export (Workflow Image)`。
2. **“在 Assets 里删除，磁盘文件一定被删” → 行为取决于服务端。** Cloud 删除存储文件；自托管若不支持文件删除，删除资产只移除库中引用，文件可能还在 `output/`。
3. **“刚下载的模型在 Model Library 里看不到，说明文件坏了” → 先查目录和刷新。** 模型必须在 `models/` 子目录或 `extra_model_paths.yaml` 路径中，放入后按 `R` 刷新。
4. **“工作流能从 PNG 恢复，就一定能直接运行” → 元数据不包含依赖。** 模型文件、输入图片、自定义节点包都不在工作流里；换机器恢复后先在 Issues 标签检查。
5. **“内嵌元数据是可信签名” → 它只是可选的 JSON 文本。** 元数据可以被修改、删除或伪造；自动化读取时先校验 JSON，再校验节点和资源是否存在。
6. **“API JSON 和 UI JSON 都是 `.json`，可以随便互换” → 结构不同。** API prompt 以节点 ID 为键且省略布局，能在界面打开，但不会恢复原来的节点排布。

## 进阶：再往深一层

- **Workflow JSON schema**：官方 v1.0 schema 规定 `version`、`state`、`nodes`、`links`、`groups`、`extra` 等字段。做版本控制或自动检查时可用 JSON Schema 校验；注意 `widgets_values` 顺序随节点版本变化，跨版本迁移要结合 `type` 与字段定义。
- **`extra_pnginfo` 与自定义字段**：保存节点接收隐藏输入 `extra_pnginfo`，自定义节点可追加信息。读取第三方文件时先看字段列表，不要假设只有 `workflow` 和 `prompt`。
- **Assets 数据库与内容哈希**：启用 `--enable-assets` 后，资产系统用数据库同步与后台扫描；需要跨机器去重时了解 `--enable-asset-hashing`，它会增加启动和哈希开销。

## 动手练习

1. 生成一张带默认元数据的 PNG，把它拖回空白画布。验收：工作流恢复；若只出现 `Load Image`，用 Python 脚本检查 `tEXt` 并记录缺失字段。
2. 保存同一张工作流为 UI JSON 和 API prompt 两份文件并对比。验收：能指出 API 版本缺少哪些布局字段，以及节点键从数组变成对象后的差异。
3. 把 `Save Image` 的 `filename_prefix` 改成包含日期和子目录的前缀，运行一次并找到文件。验收：能说出输出目录、文件名和计数器的关系（未在本机实测，理论预期行为）。
4. 在测试配置中加 `--disable-metadata`，生成一张图并拖回画布。验收：确认无法恢复工作流；恢复配置后再生成一次，确认元数据回来（未在本机实测，理论预期行为）。
5. 用本章 Python 脚本读取一张真实生成 PNG，确认 `workflow` 和 `prompt` 都能通过 JSON 解析。验收：记录脚本输出和 Python 版本。

## 本章重点整理

- 工作区由左侧栏、画布、右侧面板、顶栏、底部面板和画布工具栏组成；不同面板分别管理节点、模型、工作流、资产、参数与错误。
- Node Library 找节点，Model Library 找本地模型并拖出加载节点，Workflows 管理保存的图，Assets 管理媒体，Job History 查看与取消任务。
- `Ctrl + Enter` 运行，`Ctrl + S` 保存，`Ctrl + O` 打开，`F` 进入 Focus Mode，`.` 适配视图，`R` 刷新节点与模型列表。
- UI 工作流 JSON 保留布局和界面信息；API prompt 只保留执行所需节点与输入；两者都能在界面打开，但用途不同。
- 生成文件可内嵌 `workflow` 与 `prompt`：PNG 在 `tEXt`，Animated WebP 在 EXIF，MP4/WebM 在容器标签，safetensors 在其 metadata；没有 `workflow` 时媒体会被当作输入素材，截图、重编码、`--disable-metadata` 都会让元数据丢失。
- 元数据不是签名，也不包含模型、输入素材和自定义节点；恢复后仍要检查依赖。
- 用 `filename_prefix` 和项目子目录组织输出，同时保留工作流 JSON、带元数据图片和实验记录。

## 自我检核

- [ ] 不看笔记，能画出左侧栏、画布、右侧面板、顶栏和底部面板的位置与职责吗？
- [ ] 拖一个模型到画布时，`checkpoints`、`loras`、`vae` 分别会创建什么加载节点？
- [ ] UI 工作流 JSON 和 API prompt 各自保留哪些字段？为什么 API prompt 在界面里没有布局？
- [ ] 一张 PNG 的 `workflow` 元数据保存在哪里？拖回画布时，有和没有 `workflow` 分别会发生什么？为什么截图、聊天软件压缩和 `--disable-metadata` 都会导致无法恢复？
- [ ] `filename_prefix` 里的日期占位符和 `%width%` 分别在什么时候被替换？
- [ ] 如果恢复工作流后出现缺失模型提示，你会先看哪个面板、检查哪个目录、按哪个键刷新？

## 延伸阅读

- **[ComfyUI Interface Overview](https://docs.comfy.org/interface/overview)**
  - 读“Workspace map / Left sidebar / Right side panel / Run bar”几节；能把六个工作区区域和功能一次对齐。前提：无。
- **[ComfyUI Keyboard and Mouse Shortcuts](https://docs.comfy.org/interface/shortcuts)**
  - 读 Windows/Linux 与 macOS 默认快捷键表，以及 Keybinding 预设部分；能查到运行、保存、Focus Mode、刷新节点定义等快捷键。前提：已打开过画布。
- **[Canvas Controls: Minimap, Zoom, Focus Mode, and Snapping](https://docs.comfy.org/interface/canvas-controls)**
  - 读“Canvas toolbar / View menu / Focus Mode / Smart guides”几节；掌握小地图、适配视图、智能引导线和临时关闭吸附的边界。前提：知道节点和连线的基本操作。
- **[ComfyUI Workflow Metadata in Output Files](https://docs.comfy.org/development/api-development/workflow-metadata)**
  - 读“Embedded fields / Supported formats / How ComfyUI writes metadata / How ComfyUI reads metadata / Limitations”几节；核对 PNG、WebP、MP4、safetensors 的元数据位置与关闭方式。前提：知道 PNG 与 JSON 的基本概念。
- **[ComfyUI Workflow API Format](https://docs.comfy.org/development/api-development/workflow-api-format)**
  - 读“Save Format vs API Format / How to Export / Converting Between Formats”几节；能区分 UI 保存格式与执行格式。前提：已保存过一份 UI 工作流。

→ [Ch 03 第一条工作流：从空白画布搭出文生图](./03-first-workflow-text-to-image.md)
