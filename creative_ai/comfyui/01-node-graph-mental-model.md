# Ch 01 节点图心智模型：节点、连线、数据类型与执行顺序

> **目标**：看见一张 ComfyUI 工作流时，能说清每个节点做什么、每条连线传什么类型、哪些节点必须执行、缓存会复用哪一段，以及为什么连错类型或漏接必填输入会在运行前被拦住。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）与 docs.comfy.org 在 2026-12-17 的页面为基线。编写环境没有可用的 NVIDIA 驱动，也没有安装 ComfyUI；本章涉及界面状态、运行结果和耗时的描述均属于未在本机实测的理论预期行为（关键处另有标注），并给出在你的环境中的验证方式。

## 为什么需要这个？

早期的本地 Stable Diffusion 工具大多把一次生成封装成一张表单：上面填正向提示词，下面填负向提示词，再选模型、尺寸、步数、CFG、采样器和种子，点击生成。表单式 WebUI 把流程藏在按钮后面，降低了第一次出图的门槛，但用户看不见推理过程：模型从哪里加载，提示词在哪里变成条件，潜变量在哪里被解码成像素，哪一步最耗显存，换一个模型要改哪几个环节。

ComfyUI 选择另一条路：把推理拆成节点，把数据流画成连线。节点是工序，连线是物料，属性是这道工序的参数，工作流是整张工序图。这样做的好处不是“界面更复杂”，而是把控制权、可观察性和复用能力一起交还给使用者：你可以替换一个模型加载器，保留后面的采样与解码；可以让两个条件分支汇合到一个采样器；可以只重跑被改动的部分；也可以把整张图保存成 JSON 或提交给服务器。

代价同样真实。节点图要求你理解数据类型、依赖关系和缓存语义；一张混乱的图比一张表单更难排查。本章先建立节点图的心智模型，后续章节再把这个模型落到界面、文件和具体工作流上。

## 先建立直觉

把一条最简单的文生图工作流想成一条工厂流水线：

```text
[Load Checkpoint] ──MODEL──────────────────────────────┐
       │                                                │
       ├──CLIP──▶ [CLIP Text Encode] ──CONDITIONING──┐  │
       │                                              ├─▶ [KSampler] ──LATENT──▶ [VAE Decode] ──IMAGE──▶ [Save Image]
       └──VAE─────────────────────────────────────────┘         ▲
                                                                │
[Empty Latent Image] ───────────────LATENT──────────────────────┘
```

这张图里有四种东西：

- **节点（Node）**：一道工序。`Load Checkpoint` 负责把模型文件拆成三份可用对象；`CLIP Text Encode` 负责把文字编码成条件；`KSampler` 负责去噪；`VAE Decode` 负责把潜变量还原成像素图。
- **端口（Port / Socket）**：节点边缘的圆点。左侧是输入端口，右侧是输出端口。端口带着类型标签，例如 `MODEL`、`CLIP`、`CONDITIONING`、`LATENT`、`IMAGE`。
- **连线（Link）**：从一个输出端口指向一个输入端口的有向边，表示“把这份数据送过去”。
- **属性（Property）**：节点内部的设置项。可以直接在节点上的输入框、下拉框或滑块里改，这种控件叫 **widget**；也可以把属性切换成 **input slot**，让上游节点把值送进来。

流水线类比有两个边界要记住：

- **流水线不会因为节点摆在左边或右边而改变顺序**。顺序由连线决定，不由画布坐标决定。把 `Save Image` 拖到 `Load Checkpoint` 左边，数据仍然从 `Load Checkpoint` 流向 `Save Image`。
- **节点不是都执行**。执行从输出节点（例如 `Save Image`）开始，沿着输入连线反向找依赖；没有连到任何输出节点的分支不会进入这次执行。一个节点也可能因为输入没变而直接复用缓存。

## 节点、属性与端口：一个节点的解剖

官方文档把节点描述为“函数算子（function operator）”：接收输入，执行一段 Python 逻辑，产生输出。每个节点通常有：

| 部位 | 作用 | 例子 |
|---|---|---|
| 标题栏 | 显示节点名称，可重命名 | `KSampler`、`Load Checkpoint` |
| 输入端口 | 接收上游节点送来的同类型数据 | `KSampler` 的 `model`、`positive`、`negative`、`latent_image` |
| 输出端口 | 把结果送给下游节点 | `Load Checkpoint` 的 `MODEL`、`CLIP`、`VAE` |
| Widget | 直接在节点上编辑的参数 | `steps`、`cfg`、`seed`、`ckpt_name` |
| 输入插槽 | 由连线驱动的参数入口 | 把 `steps` 转成输入后，由上游 `INT` 节点控制 |

### Widget 与 input slot 的分工

一个属性在不同场景下有两种控制方式：

- **Widget**：由你在界面上手动填值。适合一次设定后很少变化，或需要人直接判断的参数，例如提示词、`steps`、`cfg`。
- **Input slot**：由上游节点的输出驱动。适合需要批量变化、由公式计算、由另一个节点统一控制的参数，例如把 `width` 接到一个整数节点，或在批处理时让种子从外部输入。

官方 Properties 页面指出，大多数属性通常可以在 widget 和 input slot 之间转换：手动控制时用 widget，自动控制时转成输入端口。转换后，节点仍保留该属性的类型和默认值，只是值的来源从“界面输入”变成“连线输入”。

### 连线的基本规则

官方 First Generation 教程给出了三条基础规则：

1. **一个输出可以同时接到多个输入**。`Load Checkpoint` 的 `CLIP` 输出可以同时接到正向提示词节点和负向提示词节点。
2. **一个输入只接受一条连线**。给已经连线的输入再接一条新线，旧线会被新线替换。
3. **连线只能连接同类型端口**。ComfyUI 不会在两个不同类型之间画出连线；拖动时，兼容端口会高亮，不兼容端口不会接受。

这三条规则决定了节点图的基本形态：输出可以扇出（fan-out），输入不能合并多个来源；需要合并多个条件时，要显式经过 `ConditioningCombine` 之类的节点，而不是把两条线塞进同一个 `positive` 输入。

### 有几个特殊节点要单独记住

- **Primitive 节点**：只存在于前端的数值/文本输入节点，本身没有固定数据类型，连到哪个端口就采用那个端口的类型。
- **Reroute 节点**：只负责整理连线走向，不改变数据。它连接后采用所接端口的类型，因此不能连到接受任意类型的 `*` 输入。
- **COMBO 输入**：下拉菜单。它通常由运行时的模型文件列表动态生成，例如 `Load Checkpoint` 的 `ckpt_name` 会列出 `models/checkpoints` 中 ComfyUI 能扫描到的文件。

## 数据类型：连线为什么会被拒绝

ComfyUI 的 Python 实现很灵活，但节点图前端和后端对类型却很严格。官方文档直接称之为“strongly typed”：不同数据类型不能混接，例如不能把 `IMAGE` 输出接到需要 `INT` 的输入。端口颜色就是类型的可视化标记，只有同色端口才能相连。

| 数据类型 | 端口颜色 | 语义 | 典型来源 | 典型去向 |
|---|---|---|---|---|
| `MODEL` | 淡紫色 | 用于去噪潜变量的扩散模型 | `Load Checkpoint` 的 `MODEL` | `KSampler` 的 `model` |
| `CLIP` | 黄色 | 文本编码器 | `Load Checkpoint` 的 `CLIP` | `CLIP Text Encode` 的 `clip` |
| `VAE` | 玫瑰色 | 图像与潜空间之间的编码器/解码器 | `Load Checkpoint` 的 `VAE` | `VAE Decode` 的 `vae`、`VAE Encode` 的 `vae` |
| `CONDITIONING` | 橙色 | 已编码的文本条件 | `CLIP Text Encode` | `KSampler` 的 `positive` / `negative` |
| `LATENT` | 粉色 | 潜空间张量及其附加字段 | `Empty Latent Image`、`KSampler` | `KSampler` 的 `latent_image`、`VAE Decode` 的 `samples` |
| `IMAGE` | 蓝色 | 像素图像批次 | `VAE Decode`、`Load Image` | `Save Image` 的 `images` |
| `MASK` | 绿色 | 区域遮罩 | `Load Image` 的 `MASK` 输出、遮罩节点 | `Set Latent Noise Mask`、`VAE Encode For Inpaint` 等遮罩输入 |
| `INT` / `FLOAT` | 灰色 | 整数或浮点数 | 数值节点、Primitive | 宽度、步数等数值输入 |
| `STRING` | 文本控件 | 字符串 | 文本节点、Primitive | 提示词、文件名前缀 |
| `MESH` | 亮绿色 | 三维网格 | 3D 节点 | 3D 处理或保存节点 |

### 张量类型的具体形状

官方自定义节点 Datatypes 文档给出了常用张量类型的数据形状。记住这些形状，后面分析显存和尺寸时会用到：

- **`IMAGE`**：PyTorch 张量，形状 `[B, H, W, C]`。`B` 是批次，`H` 是高度，`W` 是宽度，`C` 是通道数，通常是 RGB 的 3 通道。
- **`LATENT`**：一个字典，核心键是 `samples`，对应形状 `[B, C, H, W]` 的张量。对现有 Stable Diffusion 模型，`C` 通常是 4；`H` 和 `W` 是你在 `Empty Latent Image` 中设置的图像宽高的 1/8。字典里还可能包含 `noise_mask` 等额外字段。
- **`MASK`**：形状 `[H, W]` 或 `[B, C, H, W]` 的张量，用来表示需要处理或保留的区域。

### 为什么 `IMAGE` 不能接到 `LATENT`

看形状就能理解：`IMAGE` 是像素空间里的 `[B,H,W,C]` 张量，`LATENT` 是潜空间里的字典，里面装着 `[B,C,H,W]` 的 `samples`。二者不只是数值范围不同，连语义和容器结构都不一样。`KSampler` 的 `latent_image` 期待一个噪点潜变量，`VAE Decode` 的 `IMAGE` 输出已经是解码后的像素图；把 `IMAGE` 接到 `latent_image` 上，采样器既不知道图像的空间尺寸，也无法执行潜空间更新。

如果绕过界面直接改 API JSON，把 `VAE Decode` 的输出连到 `KSampler` 的 `latent_image`，后端会在执行前做类型校验并拒绝这张图。界面阶段的颜色限制只是第一道防线，服务端校验仍然存在。

### 一个“连错类型”的失败例子

```text
错误尝试：
[VAE Decode] ──IMAGE──▶ KSampler.latent_image（需要 LATENT）

界面结果：拖线时不会出现可用连接，输入端不接受这条线。
若手改 JSON：执行前类型校验失败，工作流不会进入采样。
```

正确的连接是把 `KSampler` 的 `LATENT` 输出接到 `VAE Decode` 的 `samples`，再把 `VAE Decode` 的 `IMAGE` 输出接到 `Save Image` 的 `images`。（界面拒绝与后端校验表现未在本机实测，理论预期行为；验证方式是实际拖线一次，若手改 JSON 再看服务端返回。）

### 一个“缺必填输入”的失败例子

官方 First Generation 教程给出的典型报错是：

```text
KSampler is missing a required input: latent_image
```

这句话的含义很具体：`KSampler` 把 `latent_image` 声明为必填输入，但当前没有任何连线送到这个输入，节点也没有把它转成带默认值的 widget。界面会把该输入标红，右键面板的 Issues 页会列出问题节点和缺失输入。

修复方式不是随便接一个 `IMAGE` 或数字，而是接一个 `LATENT` 输出。文生图的最小来源是 `Empty Latent Image` 的 `LATENT`。（报错文本来自官方文档；界面标红与 Issues 面板表现未在本机实测，理论预期行为。）

### 空字符串与未连接不是一回事

`CLIP Text Encode (Prompt)` 的 `text` 是必填的 `STRING` 输入，但它是 widget，默认可以是空字符串。把负向提示词节点留空并连接到 `KSampler.negative`，工作流仍然能执行，因为节点收到的是一个有效的空文本条件；把负向提示词节点删掉，或者不连线，`KSampler.negative` 就会变成“缺必填输入”。

这两个状态的工程含义不同：

- **空字符串**：条件存在，只是没有额外文本；模型仍会把它编码成条件向量。
- **未连接**：条件不存在，工作流在运行前就因缺少必填输入而失败。

## 有向无环图与依赖求值

### 有向边与无环结构

工作流在结构上是一张有向图：每条连线从上游节点的输出指向下游节点的输入，方向由数据流决定。正常的 ComfyUI 核心工作流还是一张**有向无环图（DAG）**：沿着连线走，不能从某个节点出发又回到它自己。

```text
                  ┌─▶ [CLIP Text Encode: positive] ──CONDITIONING──┐
[Load Checkpoint]─┼─▶ [CLIP Text Encode: negative] ──CONDITIONING──┼─▶ [KSampler] ──LATENT──▶ [VAE Decode] ──IMAGE──▶ [Save Image]
                  ├─▶ MODEL─────────────────────────────────────────┘         ▲
                  └─▶ VAE──────────────────────────────────────────────────────┘
[Empty Latent Image] ──LATENT──────────────────────────────────────────────────┘
```

这张图不是一个线性脚本。`Load Checkpoint` 的输出被扇出到四条路径：模型给采样器，CLIP 给两个提示词节点，VAE 给解码器；两个提示词分支和空潜变量在 `KSampler` 处汇合。只要某个节点的任一必填输入发生变化，依赖它的下游节点就可能需要重算。

### 拓扑顺序不是画布顺序

执行引擎在处理一张图时，会按依赖关系确定一个**拓扑顺序**：一个节点只有在它依赖的上游结果都可用后，才会被调度。节点在画布上的位置、节点 ID 的大小、你添加节点的先后，都不保证等于执行顺序。

官方执行模型文档特别提醒：执行顺序会随节点 ID 和缓存命中情况变化，除了图结构约束之外，应当把执行顺序视为**不确定**，不要编写依赖特定节点先后顺序的逻辑。这个提醒对自定义节点和调试很重要：不要假设“节点 3 一定比节点 5 先跑”，而要显式通过连线表达依赖。

### 输出节点决定执行目标

ComfyUI 从输出节点开始规划执行。`Save Image` 是输出节点（`OUTPUT_NODE = True`），它会触发上游依赖链；如果一张图里只有 `Load Checkpoint` 和 `KSampler`，没有任何输出节点，服务器就没有要执行的目标，校验会报 `Prompt has no outputs`。在界面里，如果你只是想预览而不落盘，可以使用 `Preview Image` 之类的输出节点；但最终交付工作流时，保留一个明确的 `Save Image` 更容易复现和检查。

### 目前不让你随意画环

普通核心工作流不允许形成循环依赖。需要在执行中反复调用自身的情况，属于高级的“节点展开（Node Expansion）”机制，由特定节点在运行时把自身展开成子图，或者由自定义节点实现；它不是画一条从下游回到上游的线就能完成的。Part 1 先把 DAG 走稳，Ch 26 再讨论自定义节点和更复杂的执行结构。

## 惰性求值与缓存：只计算需要的部分

### 默认先求值所有输入

官方 Lazy Evaluation 文档说明：默认情况下，一个节点的所有 `required` 和 `optional` 输入都会在节点执行前求值。对于 `KSampler` 这种节点，这意味着执行前要先准备好模型、正向条件、负向条件、潜变量以及其他参数输入。

大多数核心节点不需要惰性求值：它们本来就要使用所有输入。惰性求值是给“某些输入可能用不到”的节点准备的优化。

### 惰性输入由节点显式声明

一个输入只有在节点的 `INPUT_TYPES` 中标记了 `lazy: True`，才会延迟求值。执行引擎会调用节点的 `check_lazy_status` 方法，问它“现在还需要哪些输入”；方法返回需要求值的输入名列表。执行引擎可能多次调用 `check_lazy_status`，例如先拿到一个输入的值，再判断另一个输入是否真的需要。

官方文档给出的典型场景包括：

- **Merge 节点**：当融合比例是 `0.0` 或 `1.0` 时，可以跳过另一个模型的加载。
- **Switch 节点**：由开关决定走哪一条分支，另一条分支可以完全不求值。
- **图像插值**：当遮罩全为 `0` 或全为 `1` 时，省略其中一张图像的整棵上游子树。

### 缓存复用的是节点结果

ComfyUI 缓存节点的输出，而不只是缓存模型文件。官方自定义节点文档的描述是：ComfyUI 会缓存输出，只重新执行那些可能产生不同结果的节点。一个节点默认在“任意输入或 widget 发生变化”时被视为已改变；自定义节点可以通过 `IS_CHANGED` 覆盖这个判断。

在 v0.49.0 的执行代码中，`CacheKeySetInputSignature` 为每个节点构造签名，签名包含：

- 节点的 `class_type`；
- `IS_CHANGED` 的结果；
- 每个输入的常量值；
- 如果输入是连线，则记录上游节点的位置和输出槽位；
- 以及整条祖先链的签名。

因此，缓存不是按节点 ID 简单记忆，而是按“这个节点及其上游在当前输入下会算出什么”来复用。`Load Checkpoint` 的 `ckpt_name` 没变，`Empty Latent Image` 的宽高没变，两个提示词没变，只有 `KSampler.cfg` 从 `8.0` 改成 `7.0`，那么：

1. `Load Checkpoint`、两个 `CLIP Text Encode`、`Empty Latent Image` 的签名不变，可以复用缓存结果；
2. `KSampler` 的 `cfg` 变了，签名变化，需要重新采样；
3. `VAE Decode` 和 `Save Image` 的签名依赖上游，随 `KSampler` 结果变化而重算，除非它们自身的结果也被缓存命中。

如果改的是负向提示词，只有负向提示词对应的 `CLIP Text Encode` 及其下游 `KSampler`、`VAE Decode`、`Save Image` 会失效；正向提示词和模型加载仍可复用。

### 缓存不是永远保留

缓存会占用内存或显存，也会在长时间会话中积累。官方提供了几种控制方式：

- **默认缓存**：v0.49.0 的启动参数文档说明 `--cache-ram` 是默认模式，按 RAM 压力管理缓存。
- **`--cache-none`**：每次运行都重新执行每个节点，适合调试或排除缓存干扰，代价是更慢。
- **`--cache-lru N`**：只保留最近使用的 N 个节点结果。
- **`Unload Models`**：释放已加载的 checkpoint、LoRA、VAE 等模型占用的显存，但保留执行缓存。
- **`Unload Models and Execution Cache`**：同时清掉模型和节点结果缓存，下一次运行会重新计算所有内容。

在界面中，这两个卸载命令位于 ComfyUI 菜单的 Edit 子菜单。它们只影响本地会话；Comfy Cloud 隐藏这两个入口，因为服务器统一管理模型内存。

### Bypass 与 Mute：两种“不运行”

节点不执行时，下游能不能拿到数据，取决于模式：

| 模式 | 节点是否执行 | 下游能否拿到数据 | 典型用途 |
|---|---|---|---|
| Normal / Always | 输入变化时执行 | 能拿到本节点输出 | 默认状态 |
| Bypass | 不执行 | 能拿到未经本节点处理的输入数据 | 临时跳过某个 LoRA 或处理步骤 |
| Mute / Never | 不执行 | 拿不到本节点输出，下游可能报缺输入 | 临时切断一条分支 |

官方 Nodes 页面用两个 `Load LoRA` 节点对比了 Never 与 Bypass：Never 会让后续节点收不到输入而报错；Bypass 则让后续节点读取绕过该节点后的原数据，工作流可以继续运行。界面新版可能在节点状态里显示为 `Normal / Bypass / Mute`，旧文档和节点菜单里可能叫 `Always / Bypass / Never`；含义对应。

## 节点图与工作流执行的关系

### 画布上的图是“编辑态”，提交给服务器的是“执行态”

你在画布上看到的是可编辑的工作流：节点位置、大小、颜色、分组、连线弯曲方式、备注框都是工作流的一部分。点击 Run 时，前端把当前节点图整理成执行需要的表示，连同所有 widget 值和连线关系提交给队列。官方 Server Overview 明确指出：客户端在排队时提交整份工作流；你在提交之后继续修改界面，不会改变已经进入队列的那一份请求。

这带来两个重要后果：

- **想要改参数重跑，要重新提交**。队列里的任务是快照，不会读取你之后在画布上改的值。
- **工作流文件和 API prompt 不是同一种东西**。工作流文件保留布局和界面信息，方便在 ComfyUI 里重新打开；API prompt 以节点 ID 为键，只保留执行需要的 `class_type` 和 `inputs`，适合程序提交。两者的区别在 Ch 02 先建立概念，Ch 24 再展开 API 细节。

### 一次提交的基本生命周期

```text
浏览器画布
  │  Run / Queue
  ▼
前端序列化当前图（widget 值 + 连线 + 节点类型）
  │
  ▼
ComfyUI 服务端校验：节点存在？类型匹配？必填输入齐全？有输出节点？
  │
  ▼
执行引擎按依赖图调度节点
  ├─ 先查缓存签名
  ├─ 命中则复用输出
  ├─ 未命中则求值输入、调用节点函数
  └─ 把结果记入缓存并回传界面进度
  │
  ▼
输出节点写出文件（例如 Save Image → output/*.png）
```

这条链路上的任何一环失败，画布上看到的症状都不同：节点定义缺失会显示为缺失节点；必填输入缺失会在运行前标红；节点函数抛异常会在运行中显示错误；显存不足会在模型加载或采样阶段失败；输出文件没落盘可能是输出节点没有接上或缓存复用了旧结果。

### 节点状态与“缺失节点”

官方 Nodes 页面列出的常见节点状态包括正常、运行中、错误、缺失。缺失节点通常有两种来源：

- **核心节点缺失**：工作流使用了当前 ComfyUI 版本还没有的核心节点，需要升级 ComfyUI。
- **自定义节点缺失**：工作流依赖第三方节点包，而本机没有安装；需要安装对应节点包，或在 Issues 页使用节点替换建议。

这两种“缺失”都不是连线的类型错误，而是节点定义本身不存在。调试时要先区分“节点找不到”和“节点找到了但输入不对”。

## 底层机制：执行引擎怎样走完一张图

把前面几节合起来，可以画出执行引擎处理一张工作流的内部流程：

```text
1. 解析提交的 prompt（节点 ID → class_type + inputs）
        │
        ▼
2. 校验
   ├─ 每个 class_type 都能在 NODE_CLASS_MAPPINGS 找到
   ├─ 必填输入齐全，连线目标/槽位存在
   ├─ 端口类型兼容
   └─ 至少存在一个输出节点
        │
        ▼
3. 从输出节点反向收集依赖闭包
   └─ 找出本次真正需要执行的节点集合
        │
        ▼
4. 为每个节点计算缓存签名
   └─ class_type + IS_CHANGED + 常量输入 + 祖先签名
        │
        ▼
5. 建立可执行调度队列（满足依赖的节点先进入）
        │
        ▼
6. 逐个执行未命中缓存的节点
   ├─ 求值非惰性输入
   ├─ 对惰性输入调用 check_lazy_status
   ├─ 调用节点函数，得到输出元组
   └─ 写入缓存、发送进度事件
        │
        ▼
7. 输出节点完成
   ├─ 返回 UI 预览信息
   └─ 写入文件或外部结果
```

这里面有三个值得单独理解的机制。

### 依赖闭包与剪枝

执行引擎不会把画布里所有节点都跑一遍。它从输出节点出发，沿着输入连线反向遍历，只保留“能到达输出节点”的节点。画布上放着一个没有接到任何下游的 `KSampler`，它不会因为存在就消耗一次采样；但如果它接到了 `Save Image`，它就会进入依赖闭包。

这也是为什么删除 `Save Image` 后，前面的采样节点仍然在画布上，但运行可能什么都不做或报“没有输出”。图的可执行目标由输出节点决定，而不是由画布上“看起来有很多节点”决定。

### 缓存签名为什么包含祖先链

假设工作流是：

```text
Load Checkpoint ──CLIP──▶ CLIP Text Encode ──CONDITIONING──▶ KSampler ──LATENT──▶ VAE Decode
```

只把 `CLIP Text Encode` 的 `text` 从 `"cat"` 改成 `"dog"`。`KSampler` 自己的 widget 没变，但它的 `positive` 输入来自一个已经改变的祖先节点。如果缓存签名只看 `KSampler` 自身的输入常量，就会错误地复用旧结果。`CacheKeySetInputSignature` 把祖先链纳入签名，正是为了让这种上游变化沿着依赖传播。

反过来，如果只改 `Save Image.filename_prefix`，`KSampler` 和 `VAE Decode` 的签名不变，缓存可以复用；`Save Image` 需要重新写文件。缓存粒度是节点输出，而不是整张工作流。

### 惰性求值如何跳过整棵子树

对于普通节点，执行引擎在调用节点函数前必须把所有输入都准备好。对于惰性输入，引擎先执行 `check_lazy_status`，只求值它返回的那些输入。如果某个开关节点判断“本次不需要走 B 分支”，B 分支的上游节点就不会被加入求值队列，连模型加载或图像解码都可以跳过。

这解释了为什么“画了一条线”不等于“一定会执行那条线”。连线表达的是潜在依赖；惰性节点可以在运行时决定是否需要兑现这条依赖。对普通核心工作流来说，这种跳过是节点内部实现的优化，不需要你在画布上手动删除分支。

### 运行时不确定性与边界

官方执行模型文档提醒：除了图结构强制的先后关系，执行顺序不应被依赖。缓存命中、节点 ID、惰性求值、节点展开都可能改变实际调度顺序。对使用者来说，这意味着：

- 不要把“某节点先跑”当成调试假设；要看日志中的实际执行顺序。
- 需要固定顺序的副作用（例如写文件、调用外部服务）应该由显式依赖表达，而不是靠画布摆放。
- 不要用“我把节点挪到前面了”来解释为什么结果变了；先检查连线、缓存和参数。

## 对比与取舍

| 维度 | 表单式 WebUI | 节点图（ComfyUI） |
|---|---|---|
| 上手成本 | 较低，打开页面填参数 | 较高，需要理解节点、端口和类型 |
| 流程可见性 | 推理步骤藏在按钮后 | 每一步都在图上，可检查中间结果 |
| 分支与合并 | 依赖插件或脚本扩展 | 用连线显式表达 |
| 替换组件 | 通常受界面封装限制 | 可以替换单个加载器、编码器、采样器或输出节点 |
| 调试 | 看整体报错，难以定位到中间数据 | 可以单独检查某个节点的输出和 Issues |
| 复用与自动化 | 依赖界面或脚本 | 工作流 JSON、子图、API prompt 都可复用 |
| 缓存与部分重跑 | 由工具内部决定，用户可见性低 | 节点级缓存，改哪段重算哪段（仍有缓存边界） |
| 学习曲线 | 先出图，后补原理 | 先建立数据流模型，再逐步增加节点 |
| 常见失败 | 参数组合不匹配，错误信息笼统 | 类型不匹配、缺必填输入、缺失节点、缓存误解 |

节点图不是“更高级所以更好”。如果你只是临时试几个提示词，表单式界面更直接；当你要控制多条件分支、稳定复现、批量生产、把工作流交给别人或接入程序时，节点图的显式数据流才体现出价值。ComfyUI 的设计取舍是：把复杂度前移，换取可见性和可控性。

## 踩雷集锦

1. **“节点在画布左边就先执行” → 执行顺序由连线依赖决定。**
   画布坐标只是视觉布局。执行引擎按依赖关系调度，节点 ID 和摆放位置都不保证顺序。

2. **“端口颜色只是装饰” → 颜色就是数据类型。**
   同色端口才能连接。`IMAGE` 不能接到 `LATENT`，`MODEL` 不能接到 `CLIP`。界面拦住之后，后端仍会做类型校验。

3. **“负向提示词留空和没接一样” → 空字符串是有效条件，未连接是缺必填输入。**
   空文本会被编码成一个条件对象；没有连线则会在运行前报 `KSampler is missing a required input: negative` 一类的错误。

4. **“改了提示词，所有节点都会重跑” → 缓存会复用未变化的节点。**
   未变化的上游节点可以命中缓存；变化节点及其下游需要重算。想看全部重算，用 `--cache-none` 或卸载执行缓存。

5. **“Bypass 和 Mute 都是不执行” → 下游拿到的数据不同。**
   Bypass 把未处理的输入透传给下游；Mute/Never 切断输出，下游可能报缺输入。

6. **“重复运行一定重新生成” → 输出节点也可能命中缓存。**
   如果整条签名没变，输出节点可以复用缓存；需要每次都写文件时，使用 `--force-output-rerun` 或清缓存后再跑。

## 进阶：再往深一层

- **自定义节点的输入声明**：`INPUT_TYPES` 区分 `required`、`optional`、`hidden`；`RETURN_TYPES` 声明输出类型；`FUNCTION` 指向执行函数。Ch 26 会带你读 `nodes.py` 和 V3 schema。
- **`IS_CHANGED` 与 `NOT_IDEMPOTENT`**：当节点的输出取决于外部文件、随机数或唯一 ID 时，默认的“输入变了才重算”不够用。自定义节点可以用 `IS_CHANGED` 返回一个变化标记，或声明 `NOT_IDEMPOTENT` 让缓存键包含节点 ID。
- **ExecutionBlocker**：某些输出节点在特定条件下不应继续传播；自定义节点可以返回 `ExecutionBlocker` 让下游跳过执行。普通工作流用 Bypass/Mute 就够，不必手写它。
- **Subgraph 与 Node Expansion**：Subgraph 把一组节点折叠成可复用节点；Node Expansion 让节点在运行时展开成子图。它们都建立在“节点图可以先验证、再展开、再调度”的基础上，后续 Ch 23 和 Ch 26 会展开。

## 动手练习

1. 打开任意一个官方模板，数出节点、连线和输出节点。验收：能指出至少 3 条不同类型的连线，并说明每条线的源端口和目标端口类型。
2. 添加 `Load Checkpoint`、`KSampler`、`VAE Decode`，尝试把 `VAE Decode` 的 `IMAGE` 输出拖到 `KSampler.latent_image`。验收：记录界面是否拒绝连接；如果手改 API JSON，记录服务端报错（未在本机实测，理论预期为类型校验失败）。
3. 给 `KSampler` 接好 `model`、`positive`、`negative`，故意不接 `latent_image` 后运行。验收：记录报错文本，确认其中包含 `KSampler` 和 `latent_image`（官方示例为 `KSampler is missing a required input: latent_image`）。
4. 用一张已完成的小工作流，只改 `cfg`，观察界面中哪些节点被跳过、哪些节点运行。验收：能解释为什么上游模型加载和提示词编码可以复用缓存，而采样器必须重算。
5. 保持工作流不变连续运行两次，再执行 `Unload Models and Execution Cache` 后运行一次。验收：记录三次的耗时差异（未在本机实测，理论预期为第二次更快，清缓存后回到较慢水平；实际耗时以你的机器为准）。

## 本章重点整理

- 节点是函数算子，输入在左、输出在右，widget 是节点内参数，input slot 是可被连线驱动的参数。
- 端口颜色代表数据类型；同类型才能连接，一个输出可扇出到多个输入，一个输入只保留一条连线。
- 常见类型：`MODEL`、`CLIP`、`VAE`、`CONDITIONING`、`LATENT`、`IMAGE`、`MASK`；`LATENT` 的 `samples` 形状为 `[B,C,H,W]`，Stable Diffusion 常用 4 通道和 1/8 空间尺寸。
- 正常核心工作流是有向无环图；执行从输出节点反向收集依赖，按图结构调度，不依赖画布位置或节点 ID。
- 默认节点会求值所有输入；惰性输入由节点显式声明，可在运行时跳过不需要的上游子树。
- 缓存按节点签名复用，签名包含自身参数、上游链和 `IS_CHANGED`；改一个参数只让相关节点及下游失效。
- Bypass 透传数据，Mute/Never 切断数据；提交给队列的是快照，之后改画布不会影响已排队任务。
- 类型错误、缺必填输入、缺输出节点、缺失节点分别对应不同层面的校验失败，排查时要先定位层次。

## 自我检核

- [ ] 不看笔记，能画出一个节点、两个端口、一个 widget 和一个 input slot 的关系图吗？
- [ ] 能解释为什么 `IMAGE` 不能直接接到 `KSampler.latent_image`，以及 `LATENT` 的 `samples` 大致是什么形状吗？
- [ ] 给一张有两条提示词分支的图，能说出从输出节点反向收集依赖时会经过哪些节点吗？
- [ ] 把 `KSampler.cfg` 从 8 改成 7，哪些节点可以命中缓存，哪些节点需要重算？为什么？
- [ ] 能区分“负向提示词为空字符串”和“负向提示词节点没有连线”吗？
- [ ] 惰性求值在什么情况下会跳过一整棵上游子树？它和 Mute 的区别是什么？
- [ ] 为什么执行顺序不能靠节点 ID 或画布位置推断？官方对此的边界在哪里？
- [ ] 如果工作流出现 `Prompt has no outputs`，你会先检查什么？

## 延伸阅读

- **[ComfyUI Basic Concepts: Workflows](https://docs.comfy.org/basic-concepts/workflow)**
  - 读“Nodes are the steps / Links pass data / Properties control each step / Running a workflow”几节；能建立节点、连线、属性和执行的基本词汇。前提：无，先读这一页再读节点与属性页面。
- **[ComfyUI Properties: Widgets, Inputs, and Data Types](https://docs.comfy.org/basic-concepts/properties)**
  - 读“Nodes are containers for properties”和“Data types”两节；能确认 widget 与 input slot 的区别，以及 ComfyUI 的强类型约束。前提：已读 Workflows 页面。
- **[ComfyUI Custom Node Datatypes](https://docs.comfy.org/custom-nodes/backend/datatypes)**
  - 读“Comfy datatypes / Tensor datatypes / Model datatypes”三节；能查到 `IMAGE`、`LATENT`、`MASK` 的张量形状，以及 `COMBO`、`INT`、`FLOAT` 的定义。前提：知道 PyTorch 张量的维度记号。
- **[ComfyUI Lazy Evaluation for Custom Nodes](https://docs.comfy.org/custom-nodes/backend/lazy_evaluation)**
  - 读“Lazy Evaluation / Creating Lazy Inputs / check_lazy_status”几节；能理解节点如何跳过不需要的上游分支。前提：了解 `INPUT_TYPES` 的基本结构。
- **[Execution Model Inversion Guide](https://docs.comfy.org/development/comfyui-server/execution_model_inversion_guide)**
  - 读“Execution Order / Lazy Evaluation / Node Expansion”几节；能确认执行顺序的不确定性、惰性求值和节点展开的边界。前提：已理解 DAG 与依赖求值。
- **[ComfyUI Startup Flags](https://docs.comfy.org/development/comfyui-server/startup-flags)**
  - 读“Cache”和“VRAM”两组参数；能查到 `--cache-none`、`--cache-lru`、`--force-output-rerun` 等参数的行为。前提：知道 ComfyUI 通过 `main.py` 启动。

→ [Ch 02 界面、文件与元数据：画布、资产库、工作流 JSON 与内嵌元数据](./02-interface-files-and-metadata.md)
