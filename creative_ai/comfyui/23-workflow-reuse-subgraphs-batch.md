# Ch 23 工作流复用：Subgraph、App Mode、模板与批量实验

> **目标**：把一次性的节点图整理成可复用资产：用 Group/Reroute/Note 管理画布，用 Subgraph 封装子流程，用 App Mode 暴露表单界面，区分 UI JSON 与 API JSON，并设计可统计、可筛选的批量实验。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15）与 docs.comfy.org 在 2026-12-17 的界面文档为基线；Subgraph 需要前端 1.24.3+，App Mode 官方支持前端 1.41.13+，Subgraph Blueprint 需要 1.27.7+。本机没有 ComfyUI 运行时；任何界面操作结果、批量输出和统计数字都标注“未在本机实测，理论预期行为”，并给出验证方法。

## 为什么需要这个？

一条工作流从 7 个节点长到 70 个节点后，问题不再是“能不能生成”，而是“还能不能改、能不能交给别人、能不能批量比较”。复制整张图做 v2、v3 会产生三份互不同步的副本；把参数散落在画布上，批量实验时很难判断差异来自 seed、CFG 还是模型；把 UI 工作流 JSON 交给脚本，又会发现服务器根本不接受这种结构。

复用要解决四件事：

- **空间复用**：画布先分层，再用 Subgraph 把“模型装载 + 条件编码”“视频后处理”等子流程封装起来。
- **界面复用**：用 App Mode 只暴露输入和输出，让不熟悉节点图的人也能运行。
- **起点复用**：从官方 Templates 和节点作者的模板起步，但把模型与节点依赖重新核对。
- **实验复用**：用 Batch、List、Loop、Grid 和脚本建立“参数—种子—输出—分数”的记录，而不是靠文件夹里的一堆随机 PNG。

## 先建立直觉

把工作流资产分成四层，从里到外逐层稳定：

```
① 画布层       Group / Reroute / Note / 颜色 / 对齐
                 让图能读，不改变执行语义
        │
② 结构层       Subgraph / Subgraph Blueprint
                 把一组节点封装成可复用节点，暴露端口和参数
        │
③ 交互层       App Mode
                 只显示输入表单与输出区域，隐藏节点图
        │
④ 批量层       Batch count / List / Loop / Settings grid / API
                 固定控制变量，改变一个或两个参数，记录结果
```

版本化贯穿四层：每次结构变化保存新版本，记录输入输出、模型哈希、节点 commit 和实验分数。模板库提供起点，不提供依赖锁；Subgraph 提供复用，不自动锁定模型；App Mode 提供界面，不改变执行引擎。

## 先整理画布：Group、Reroute、Note、颜色与布局

在封装之前先让图可读。官方界面文档给出的工具：

| 工具 | 用途 | 注意 |
| --- | --- | --- |
| **Group（组）** | 把一组节点框在一起，给阶段命名 | 组可以改色、固定与对齐；组不是执行容器，不改变节点执行顺序 |
| **Reroute** | 整理交叉或过长的连线 | 可在连线菜单用 **Add Reroute** 加原生 reroute 点，也可使用 Reroute 节点；新图优先原生 reroute |
| **Note / MarkdownNote** | 写参数说明、seed 规则、模型要求 | 注释不是输入控件；需要用户填写的值仍应使用 Primitive 或 App Mode 输入 |
| **节点颜色 / 标题** | 区分模型、条件、采样、后处理 | 节点标题可在画布上修改；保存 workflow 时标题会保留，但 API JSON 主要只保留 `_meta.title` |
| **Pin / Node state** | 固定关键节点，切换 Normal/Bypass/Mute | 右侧面板 Settings 可批量设置；Bypass 会让下游接过未处理的数据，不等同于删除 |
| **对齐 / 分布 / 智能参考线** | 让输入与输出列对齐 | 选择节点后使用 Tidy up/Align；版本不同按钮位置略有差异 |
| **Minimap / Focus Mode** | 大图导航 | Minimap 可在设置中只显示节点、组或错误状态 |

推荐的画布布局是按执行方向从左到右分栏：

```text
[模型与参数]  →  [条件/控制]  →  [采样]  →  [解码与后处理]  →  [输出]
   Loader         CLIP/Control   KSampler     VAE Decode/   Save/Preview
   LoRA/VAE        IP-Adapter                 Upscale       WebSocket
```

把可调参数放在左侧或顶部并加 Note，把输出放在最右侧；不要用大量交叉线把参数从右拉回左。一个阶段一个 Group，组名写明“输入/模型/采样/输出”，节点标题写明“这个实例的用途”，例如 `CLIP Text Encode (Positive)` 与 `CLIP Text Encode (Negative)`。

## Subgraph：把一段图封装成节点

Subgraph 是把一组节点封装成“可复用子图节点”的前端功能。官方文档把每个子图描述为独立的 `LGraph`，带 UUID，可嵌套；它适合封装“固定结构的子流程”，例如双文本编码、LoRA 栈、视频慢动作重定时、参考图预处理。

### 创建与编辑

1. 在画布上选中要封装的节点。
2. 点击选择工具栏中的 **Subgraph** 图标；ComfyUI 会根据所选节点的输入输出自动创建子图节点，并把外部需要的端口暴露出来。
3. 双击子图节点内部的空白区域（不要点在 widget 上），或点编辑按钮进入编辑模式。
4. 编辑模式里有输入槽（Input slots）、输出槽（Output slots）和顶部导航栏。
5. 从默认空槽拖线可新增暴露端口；右键连接点可重命名、删除或断开与内部节点的连接。
6. 每个输入/输出行有拖动手柄，可拖动或聚焦后按 `Alt + Up/Down` 调整端口顺序；顺序保存在子图本身，所有实例同步。
7. 按 `Esc` 或点导航栏退出子图，回到父级画布。

### 参数与端口管理

- **只暴露必要端口**：子图节点的端口越多，连线越乱。输入端只暴露外部真要改的值（模型、提示词、分辨率、seed），输出端只暴露下游真要消费的类型。
- **Widget 提升**：内部节点的 widget 可以通过 Subgraph 的输入连接到父级子图节点，父节点上会出现对应参数；官方开发者文档提醒 widget 提升行为仍在演进，升级前端后要回归检查。
- **参数面板**：新版前端可在子图节点上使用 **Edit Subgraph Widgets** 打开参数面板，调整 widget 顺序与可见性（眼睛图标）；文档标注 v0.3.66+ 支持该入口。
- **实例值隔离**：进入某个子图节点修改输入值时，只改当前实例；其他使用同一子图定义的实例保持各自的值。若输入来自外部 Primitive，修改会改到那个共享源，界面会显示 **Shared source**。
- **只读链接值**：被其他节点驱动的参数显示 **Linked value · read-only**；源不可解析时显示 **Value unavailable**。此时不能当普通输入改值，应改上游节点。
- **解包**：选中子图节点，右键 **Unpack subgraph**，或使用选择工具栏的解包按钮，可恢复成普通节点。调试端口错位时先解包，再检查内部连线。

### 嵌套、复用与 Blueprint

- 子图可以嵌套子图；导航栏会显示当前层级。嵌套超过两三层后，定位端口和参数会变困难，建议用 Note 标明层级和职责。
- Subgraph Blueprint（前端 1.27.7+）可把子图发布到节点库：在选择工具栏点 `book` 图标，或用 **Add Subgraph to Library**。发布后可从节点库拖出新节点。
- 从 Blueprint 添加的新节点彼此隔离：修改其中一个不会影响其他实例，也不会自动改回 Blueprint。要更新 Blueprint，进入 Blueprint 编辑模式修改后按 `Ctrl+S` 保存。

### 失败案例：端口错位

给子图新增或重排端口后，父级已有连线可能接到新的位置，表现为“图像接进了 MASK 输入”“模型接了条件”“子图能打开但输出为空”。处理顺序：

1. 先停止执行，保存当前 workflow 副本。
2. 在子图节点上右键 **Unpack subgraph**，核对每条内部连线的源和类型。
3. 检查父级连线是否仍按名称匹配；必要时重新连线，而不是强行绕过类型检查。
4. 若刚重排过端口，使用 Undo 回到重排前，再在副本中逐步调整；端口顺序会同步到所有实例。
5. 完成后重新导出 UI JSON 与 API JSON，跑一个最小测试输入。

## App Mode：把工作流变成表单界面

App Mode 把节点图隐藏，只显示你选定的输入控件和输出区域。官方文档标明：App Mode 从 ComfyUI 前端 **1.41.13** 起正式支持；更早版本处于测试阶段。

### 进入与构建

入口有两个：

- 点左上角图标，选择 **Enter app mode**；
- 用界面顶部的 breadcrumb 导航下拉进入。

从未配置过 App Mode 的 workflow 会先进入 builder；点 **Build app** 后按四步配置：

| 步骤 | 做什么 | 关键选择 |
| --- | --- | --- |
| **Inputs** | 选择要暴露给用户的节点参数 | 图片上传、文本提示词、模型选择、尺寸、seed 等 |
| **Outputs** | 选择要显示的输出节点 | Preview、Save Image 或你需要的输出 |
| **Preview** | 检查最终表单布局 | 确认输入在右侧、输出在画布区域正常显示 |
| **Set a default view** | 决定打开 workflow 时默认进入 **App** 还是 **Node Graph** | 选 **App** 后点 **Apply**，再点 **View app** 预览 |

App Mode 的使用界面：右侧 **Input** 面板填写参数，点 **Run** 执行；执行中顶部出现 **Cancel this run**；底部可在队列与结果视图间切换，左侧可继续打开 Assets、工作流面板或重新构建 App。窄屏/移动端会自动变成标签页布局，在输入、输出和媒体资产之间切换。

### 保存、分享与边界

- 用 `Ctrl+S` / `Cmd+S` 保存 workflow，App Mode 配置随 workflow 保存；左侧工作流面板可切换已保存的 App。
- 分享按钮可生成链接，但**官方文档明确：Share 链接只在 Comfy Cloud 支持**，本地 Desktop/手动安装没有同样的托管链接。
- 分享链接包含完整工作流配置；如果工作流里有私有提示词、模型名或内部资产说明，发送前先检查内容。
- App Mode 只是界面封装，不会替你锁住模型、节点版本或安全边界。接收者本地仍需要相同模型、节点和 ComfyUI 版本，除非使用受管构建或云端环境。

## 模板库：从官方模板起步

打开方式：点左侧边栏 **Templates** 图标，或从菜单进入 **Browse Workflow Templates** / **Browse Templates**（不同版本文案略有差异）。模板库包含原生支持模型的官方工作流，也包含部分自定义节点的示例工作流。

模板加载时的行为：

- ComfyUI 会检查所需模型文件是否存在于对应 `ComfyUI/models/` 子目录；缺模型时会提示下载。
- Desktop 会先打开 **Template requirements** 视图：列出模型文件名、`ComfyUI/models` 下的目录、大小和节点；状态包括 **Installed**、**Download model**、**Get it manually**、**Unavailable**、**Unknown**。有下载权限时可用 **Download models & open**；门控仓库需要手动接受许可后下载。
- 模板可能依赖自定义节点包；模板示例不等于“核心自带”。加载后先看是否缺节点，再按 Ch 21 安装并固定版本。
- 模板是**起点**，不是依赖锁：它不会记录你的模型 SHA256、节点 commit、运行参数改动。要交付时仍需按下一节做版本化。

## 批量实验：Batch Generation、Seed 与参数扫描

官方 Batch Generation 教程把批量方法分成几类；名称与当前 v0.49/前端界面一致：

| 方法 | 改变什么 | 是否自动做笛卡尔积 | 适用场景 |
| --- | --- | --- | --- |
| **Batch count**（Run 按钮旁） | 每次排队一组运行，seed 配合 `control after generate` 的 `randomize`/`increment` | 按队列次数重复 | 同一提示词的多 seed 抽卡 |
| **Empty Latent Image 的 `batch_size`** | 一次采样多个 latent | 否，同一次前向并行 | 小批量图像，显存换吞吐 |
| **List + Create List** | 给 seed、prompt、CFG、steps 等输入喂列表 | **否**：多列表按位置配对，较短列表末项重复 | 一个维度的枚举 |
| **Start Loop / End Loop** | 对列表或区间逐次迭代，可累加输出 | 单层循环；嵌套可组合 | 需要逐次控制或跨迭代传值 |
| **Settings grid / XY Plot** | 固定 prompt、模型、seed，只变 sampler 设置 | 由 XY 节点或脚本组合 | CFG × steps × sampler × scheduler |
| **脚本 / API** | 任意参数组合 | 是，由你的脚本生成组合 | 大规模、跨 prompt/seed/模型实验 |

### Batch count 与种子

- **Run 按钮旁的 Batch count** 决定一次点击排队多少次运行。把 `KSampler` 的 seed 上 `control after generate` 设为 `randomize` 或 `increment`，每次运行会拿到下一颗种子；所有数值 widget 若都设为 `fixed`，排队多次会得到相同结果。
- **`batch_size`** 在 `Empty Latent Image` 上创建多个 latent，`KSampler` 一次去噪；每张图噪声不同，但显存占用更高。8GB 上先用 1，不要把 batch 大小当免费加速。
- **指定 seed 列表**：多个 `Int` 节点 → `Create List` → 连到 `KSampler` 的 `seed` 输入；每个 seed 运行一次。这样可复现实验，不依赖随机。

### List 的关键规则：配对而不是组合

把一个列表连到 `CLIP Text Encode` 的 `text`，或连到 `KSampler` 的 `cfg`，ComfyUI 会对每个列表项运行一次。但节点同时收到多个列表时，**按位置配对**：

```text
prompt list: [A, B, C]
seed list:   [1, 2, 3]
结果：       (A,1), (B,2), (C,3) —— 共 3 次，不是 9 次
较短列表：   [A, B, C] 与 [1, 2] → (A,1), (B,2), (C,2)
```

想要笛卡尔积，用 Settings grid、嵌套 Loop 或脚本。下拉框（`sampler_name`、`scheduler`、模型文件名）不能直接喂文本列表；复制节点分别配置，或用 XY 节点/脚本。

### Loop 与 Settings grid

- **Start Loop** 有三种模式：`simple`（按 `num_iterations`）、`For`（从 `start_iteration_index` 到不包含 `max_iteration`，按 `step` 递增）、`List`（遍历连接列表，输出 `list_item`）。`End Loop` 打开 `accumulate` 才能拿到每次迭代的结果，而不是最后一次。
- 单列表时，Loop 与普通 List 结果相同；Loop 的额外能力是把上一轮结果传给下一轮（`next_iteration_value` / `current_iteration_value`），以及通过 `parent_iteration` 嵌套。
- **Settings grid** 的原则是：固定 prompt、模型、seed，只改变 `cfg`、`steps`、`sampler_name`、`scheduler` 等采样设置，否则无法判断差异来自设置还是噪声。
- 官方教程使用 **FL KSampler XYZ Plot**（来自社区 Fill-Nodes 包，不是核心节点）做多轴网格；核心路径可用 `Create List` + `Make Image Grid`，并用 `Draw Text Overlay` 在每格写标签。没有 XY 节点时，复制 `KSampler` + `VAE Decode` 分别配置也能做小规模对比。
- `Start Loop` / `End Loop` 是较新的核心节点；找不到时先更新 ComfyUI，而不是马上去装来源不明的节点。

### 脚本化批量

官方 Batch Generation 教程在“Scripting with the Comfy API”中使用 `Export (API)` 导出 API JSON，把 `AXES` 写成 `<node ID>.<input name>` 到值列表的映射，再提交组合。注意协议差异：官方该示例提交到 **Comfy API v2** 的 `POST /api/v2/jobs`（Cloud 或自托管 API Proxy）；Ch 24–25 使用自托管 **raw Server API** 的 `POST /prompt`。两者都接受 API format，但端点和响应结构不同，不要混用脚本。

## Workflow JSON vs API JSON

| 维度 | UI Workflow JSON（保存格式） | API JSON（prompt 格式） |
| --- | --- | --- |
| 菜单入口 | `File → Save` / `Ctrl+S`；`File → Export` 下载 workflow JSON | `Export (API)`；部分文档写作 `File → Export Workflow (API)` |
| 顶层结构 | `nodes`、`links`、`groups`、`extra` 等数组/对象 | 以节点 ID 为键的对象，例如 `"3": {...}` |
| 节点描述 | 节点类型、位置、尺寸、颜色、widget 值、Group 等 | `class_type`、`inputs`、`_meta.title` |
| 连线表示 | `links` 列表 + 节点输入/输出引用 | `inputs` 里的 `[node_id, output_index]` 元组 |
| 布局/颜色/组 | 包含 | **不包含** |
| 用途 | 在界面重新打开、继续编辑 | 提交给 `/prompt`、API v2 或脚本 |
| 能否在 UI 加载 | 是，保留布局 | 能加载，但没有布局信息 |

API 格式示例片段：

```json
{
  "3": {
    "class_type": "KSampler",
    "inputs": {
      "seed": 42,
      "steps": 20,
      "cfg": 7.0,
      "sampler_name": "euler",
      "scheduler": "normal",
      "denoise": 1.0,
      "model": ["4", 0],
      "positive": ["6", 0],
      "negative": ["7", 0],
      "latent_image": ["5", 0]
    },
    "_meta": {"title": "KSampler"}
  }
}
```

这只是 API JSON 的一个节点片段，不是可单独提交的完整图；完整示例见 Ch 24。另有一个 **Export (Workflow Image)**（前端 1.61.4+）：把画布渲染成 PNG 并内嵌 workflow，适合发截图，但仍不能直接当 API prompt。

## 版本化一个工作流

建议用三段式版本号和稳定的文件名，而不是 `final_final_v3.json`：

```text
character_card__v1_0_0_ui.json
character_card__v1_0_0_api.json
character_card__v2_0_0_ui.json
```

建议约定：

- **major（1→2）**：节点图结构、Subgraph 端口、模型家族或输入输出契约变化，旧 API 调用需要改。
- **minor（1.0→1.1）**：新增可选参数、分支、后处理步骤，旧调用仍可运行。
- **patch（1.0.0→1.0.1）**：提示词、标签、默认 seed、说明文档等不破坏兼容的改动。

每个版本配一份改动记录：

```text
版本：character_card v2.0.0
日期：2026-12-17
基线：ComfyUI v0.49.0 / 前端 1.x
模型：<file>，SHA256 <hash>
自定义节点：<repo> @ <commit>
结构变化：把 CLIP 正负条件封装为 Subgraph；新增 IP-Adapter 分支
参数变化：steps 20→28，CFG 7→6，新增 seed 集合 [42, 1234]
验证：最小图 1 张 + 3 个 seed 对照通过
已知限制：8GB 下 1024×1024 需更长耗时
```

保存时同时保留 UI 与 API 两个导出：UI 供人工编辑，API 供脚本/API 调用。修改后重新导出 API，不要手工把 UI JSON 改造成 API JSON。

## 批量实验的统计与筛选

1000 张图无法筛选，通常不是“图太多”，而是**跑之前没有设计筛选条件**。先设计实验矩阵：

1. **固定控制变量**：模型+哈希、量化、分辨率、步数、CFG、采样器、节点版本。
2. **声明自变量**：本次只改 seed，或只改 CFG，或只改提示词；超过两个自变量就拆成多轮。
3. **先跑小样本**：先跑 8–16 张或一个小网格，确认命名、manifest、耗时和筛选规则可用，再扩大。这个数字是试点规模建议，不是统计定律。
4. **每个结果一条记录**：

```text
run_id,workflow_version,node_id,param,value,seed,output_path,duration_s,status,score,notes
0001,v2.0.0,3,cfg,6.0,42,out/0001.png,18.4,ok,4,构图好但边缘糊
0002,v2.0.0,3,cfg,8.0,42,out/0002.png,18.6,ok,2,过饱和
```

筛选流程：

- **先按字段过滤**：按 `status` 排除失败，按 `param/value` 找对比组，按 `seed` 做配对比较；不要一开始就逐张看图。
- **用接触表初筛**：把候选集做成 Markdown/图片网格（`Make Image Grid` 或外部脚本），只把通过初筛的图放大检查。
- **评分维度固定**：例如提示词贴合、主体结构、手部/文字、边缘伪影、风格一致性、构图；分数定义写进实验说明，避免边看边改标准。
- **统计要承认 seed 噪声**：单 seed 对比只能说明“这张图”，不能证明参数普遍更好。要比较参数，至少用多颗固定 seed 做配对，报告每组的中位数、范围和失败数；样本太少时只写观察，不写“显著提升”。
- **保留负结果**：把失败样本和失败原因留在 manifest 里，否则下一轮会重复踩坑。

## 失败案例

- **Subgraph 端口错位**：新增/重排端口后，父级线仍按旧位置连接，类型看似兼容但语义错了。处理：解包检查内部连线、按名称重新连接、Undo 回退重排、导出 API 后跑最小测试。
- **模板依赖缺失**：模板能加载，但打开就缺模型/缺节点；有人直接点 Install All 装了来源不明的包。处理：先看 Desktop **Template requirements** 与节点包来源，再按 Ch 21 固定模型哈希和节点 commit。
- **批量跑出 1000 张无法筛选**：随机 seed 与多组参数混在一个文件夹，没有 manifest。处理：先定自变量、做小规模试点、统一命名和记录字段，再批量执行。
- **以为列表会做笛卡尔积**：3 个 prompt × 3 个 seed 只得到 3 张，因为多列表按位置配对。处理：要交叉组合时用网格、嵌套 Loop 或脚本。
- **在本地找 App Mode 分享链接**：Share 链接只在 Comfy Cloud 支持；本地需要直接把 workflow JSON/文件交给对方，并说明依赖。

## 底层机制：它是怎么运行的？

**Subgraph** 是前端图结构上的封装：每个子图是独立的 `LGraph`，有 UUID，内部节点有局部 ID；执行时用冒号分隔的执行 ID（例如 `1:2:3`）定位嵌套层级中的节点，后端进度消息按该 ID 回报。父级子图节点的输入输出槽通过连接映射到内部节点，端口顺序改变会影响所有实例的连线。理解这一点，就能明白为什么端口重排可能让旧连线错位，以及为什么解包后能看到真实连线。

**App Mode** 保存的是 workflow 中的界面配置：选择了哪些输入节点/输出节点、默认视图是 App 还是 Node Graph。它不改变节点图的执行；点击 Run 仍然走和节点图相同的队列与校验。

**Batch/List** 在前端与执行层之间传递“列表长度”：同一节点收到列表时逐个执行并向下游传递结果；多个列表按位置配对，较短列表沿用末项，因此它不是组合生成器。**Loop** 则把迭代状态显式放进 `Start Loop`/`End Loop`，支持累加与跨轮传值。

## 对比与取舍

| 机制 | 解决的问题 | 不解决的问题 | 什么时候用 |
| --- | --- | --- | --- |
| Group / Note / Reroute | 画布可读性 | 不封装执行逻辑，不减少节点 | 从一开始就整理 |
| Subgraph | 复用子结构、减少顶层节点数 | 不锁模型/节点依赖；端口管理有成本 | 同一组节点重复出现 2 次以上 |
| App Mode | 给非节点用户表单界面 | 不提供依赖安装、不托管本地分享 | 固定 workflow 交付给他人运行 |
| Templates | 提供可运行起点 | 不记录你的版本与哈希 | 新模型/新流程起步 |
| Batch count / List | 低成本扫 seed/单参数 | 不做笛卡尔积，缺少统计记录 | 单维度小实验 |
| Loop / XY grid | 逐次迭代与二维设置对比 | 多轴组合仍会爆炸 | 小规模网格 |
| 脚本/API | 任意组合、可记录、可重试 | 需要 API JSON、队列与错误处理 | 大实验或生产批处理 |

## 踩雷集锦

- **错误直觉 → 正确认识**：Subgraph 端口顺序无所谓，反正名字在。**正确认识**：顺序保存在子图定义里，所有实例同步；重排/增删后要重新检查父级连线和 API 导出。
- **错误直觉 → 正确认识**：多个 List 连到同一节点会自动做所有组合。**正确认识**：按位置配对，较短列表末项重复；需要组合时用脚本、嵌套 Loop 或网格。
- **错误直觉 → 正确认识**：`batch_size` 和 Batch count 是同一个东西。**正确认识**：前者在一次采样中并行多个 latent、增加显存；后者排队多次运行、可配合 seed 递增。
- **错误直觉 → 正确认识**：App Mode 的分享链接本地也能用。**正确认识**：Share 链接只在 Comfy Cloud 支持；本地交付要交 workflow 文件并说明依赖。
- **错误直觉 → 正确认识**：模板能跑，交付就只发一个 workflow JSON。**正确认识**：模型、节点、版本和参数都要版本化；API JSON 与 UI JSON 的用途也不同。
- **错误直觉 → 正确认识**：1000 张图里总能靠肉眼挑出好图。**正确认识**：先设计 manifest 与筛选字段，用小样本验证流程，再扩大批量。

## 进阶：再往深一层

- **Subgraph Blueprint**（前端 1.27.7+）可把可复用组件发布到节点库；从 Blueprint 拖出的实例彼此隔离，适合在多个 workflow 之间共享“标准 LoRA 栈”或“视频解码后处理”。
- **嵌套子图与执行 ID**：调试后端进度消息或用自定义节点时，节点可能以 `1:2:3` 这样的执行 ID 出现，而不是画布上的局部数字 ID。不要把画布 ID 直接当执行 ID。
- **Comfy Hub 的 Grid 标签页**：部分开源文生图模型页提供预渲染的 CFG × steps × sampler × scheduler 网格，可先看趋势，再决定是否在本地跑完整网格。
- **模板中的自定义节点**：模板只提示缺什么，不替你判断安全等级与依赖冲突；加载模板前先看节点来源与 requirements，再按 Ch 21 管理。
- **API 导出与子图**：导出 API JSON 后检查节点 ID 与连接；不要假设 API 文件保留 Group、颜色或 Subgraph 的层级。Ch 24 会从服务端角度拆解提交格式。

## 动手练习

1. 把你 Ch 03 或 Ch 20 的一条 workflow 整理成 5 个 Group，至少放 2 个 Note、3 个 Reroute，并把节点颜色按阶段统一。验收：他人不看说明能指出模型、条件、采样、输出四个区域。
2. 选一段重复结构（例如正负提示词编码或 LoRA 栈）创建 Subgraph，只暴露必要端口和参数；再解包一次检查连线。验收：子图节点能独立运行，端口顺序变化后能说明影响。
3. 为一个固定 workflow 配置 App Mode：选择 3 个输入节点与 1 个输出节点，默认视图设为 App。验收：能在 App 模式运行并取消一次任务；知道本地没有 Share 链接。
4. 用 Batch count 跑 4 个递增 seed，再用 `Create List` 跑 3 个固定 seed，比较两者差异。验收：能解释 `batch_size`、Batch count 与 seed `control after generate` 的区别。
5. 设计一个小型 CFG × sampler 网格实验，固定 prompt、模型与 seed，保存 manifest 并记录评分。验收：最少 6 个单元格，能用字段筛选出最佳组并解释 seed 噪声。

## 本章重点整理

- 先用 Group、Note、Reroute、颜色和对齐把图整理可读，再封装 Subgraph。
- Subgraph 支持创建、输入/输出槽、端口重排、参数面板、嵌套、解包与 Blueprint 发布；端口顺序变化要回归连线。
- App Mode 用四步 builder 选择输入、输出、预览、默认视图；Share 链接只在 Comfy Cloud 支持。
- Templates 提供官方和自定义节点起点；Desktop 的 Template requirements 会显示模型/输入资产缺失状态，但仍需自己做版本与依赖管理。
- Batch count 是排队多次运行；`batch_size` 是一次并行多个 latent；List 多输入按位置配对，不做笛卡尔积；Loop 支持迭代与累加；网格/脚本适合交叉参数。
- UI workflow JSON 用于界面保存/编辑，含布局与组；API JSON 用于提交，按节点 ID 组织，不含布局。
- 版本化工作流要同时保存 UI/API 导出、模型哈希、节点 commit、改动记录与验证结果。
- 批量实验先设计矩阵与 manifest，小样本试点，再按字段筛选和固定评分 rubric 统计。

## 自我检核

- [ ] 不看文档，能说出创建、编辑、退出、解包 Subgraph 的操作吗？端口重排会影响哪些实例？
- [ ] 什么时候该用 Group，什么时候该用 Subgraph？两者对执行图的影响有何不同？
- [ ] App Mode 的四个构建步骤是什么？Share 链接在哪些部署可用？
- [ ] 为什么 3 个 prompt 配 3 个 seed 的 List 只得到 3 张图？如何得到 9 张？
- [ ] Batch count、`batch_size` 和 seed 的 `control after generate` 分别控制什么？
- [ ] UI workflow JSON 与 API JSON 的顶层结构、布局数据和用途有何差异？
- [ ] 你会怎样命名 v1/v2/v3 工作流，并在改动记录里写哪些依赖信息？
- [ ] 设计一个 1000 张图的批量实验时，如何避免跑完后无法筛选？

## 延伸阅读

- **[Subgraph - Simplify your workflow](https://docs.comfy.org/interface/features/subgraph)**
  - 读“Creating a Subgraph / Editing Subgraphs / Reorder input and output ports / Unpack Subgraphs / Subgraph Blueprint”；掌握端口、参数面板与 Blueprint。前提：已经搭过一条完整 workflow。
- **[ComfyUI APP Mode: Custom Input and Output Interfaces](https://docs.comfy.org/interface/app-mode)**
  - 读“Build an APP mode workflow / Use APP mode / Save and share the workflow”；核对四步 builder 与 Cloud 分享限制。前提：有一条已验证的工作流。
- **[Batch Generation in ComfyUI](https://docs.comfy.org/tutorials/basic/batch-generation)**
  - 读“Batch Seeds / Batch Prompts / Batch Any Setting / Loops / Settings Grids”；重点看多列表配对规则与网格方法。前提：理解 Ch 04 的 seed、CFG 与采样器。
- **[Templates - ComfyUI Built-in Workflow Templates](https://docs.comfy.org/interface/features/template)**
  - 读“How to use templates / Model setup on the desktop app”；理解模板如何检查模型和输入资产。前提：使用 ComfyUI v0.49 或 Desktop。
- **[ComfyUI Workflow API Format](https://docs.comfy.org/development/api-development/workflow-api-format)**
  - 读“Save Format vs API Format / How to Export”；对照 UI JSON 与 API JSON。前提：能在菜单中导出 workflow。

→ [Ch 24 Server API 与 API JSON：队列、历史、上传与 WebSocket](./24-server-api-and-api-json.md)
