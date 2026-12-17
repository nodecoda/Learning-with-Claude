# Ch 11 ControlNet：预处理、姿态/深度/线稿与多条件组合

> **目标**：理解 ControlNet 如何用控制图约束扩散过程，能区分“预处理器”和“ControlNet 模型”，掌握 `Apply ControlNet` 的 `strength`、`start_percent`、`end_percent`，能搭两遍姿态流程与多 ControlNet 组合，并识别预处理不匹配、控制过强、起止窗口错误与底模不兼容。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15）与 docs.comfy.org 截至 2026-12-17 的 ControlNet 教程、Flux ControlNet 教程与内置节点文档为基线。本章编写环境没有安装 ComfyUI；所有运行效果、耗时与显存表现均为“未在本机实测，理论预期行为”，并给出验证方法。

## 为什么需要这个？

只用文本提示词生成图像时，模型对“人物站在画面左侧、右手抬起、地平线在三分之一处、建筑透视朝向右边”这类空间关系的服从是概率性的。你可以反复改提示词、抽 seed，直到抽到接近的构图，但每次换 seed 结构又会变。这种“靠文字许愿 + 抽卡”的方式，对需要精确构图、角色姿态或建筑透视的工作流不够稳定。

2023 年，Lvmin Zhang、Anyi Rao、Maneesh Agrawala 发表 *Adding Conditional Control to Text-to-Image Diffusion Models*，提出 ControlNet。论文的要点是：锁定预训练的大扩散模型，复用它在海量图像上学到的深层层，再接一个可训练的条件分支来学习空间条件；分支通过“零卷积”（zero convolutions，零初始化的卷积层）连接，使训练初期不会把有害噪声注入原模型。论文在 Stable Diffusion 上测试了边缘、深度、分割、姿态等条件，支持单条件与多条件，也支持有无提示词两种模式。ComfyUI 官方教程把 ControlNet 的价值概括为：引入边缘图、深度图、姿态关键点等多模态条件，让生成过程更可控、更可复现，并支持同时使用多个 ControlNet。

在 ControlNet 之前，图生图（img2img）也能参考一张图，但它控制的是整体结构与颜色分布，调整 denoise 时“保留原图”和“按提示词重画”会一起变化。ControlNet 把结构条件单独抽出来：你可以用一张姿态骨架或深度图约束构图，同时让提示词决定材质、风格和人物外观。它和 LoRA、IP-Adapter 的分工也不同：LoRA 改权重里的风格/角色先验，IP-Adapter 注入图像提示，ControlNet 注入空间结构。

一个关键误区是“ControlNet 就是某个节点”。实际上它至少包含三层：**输入图像**、**预处理器（把图像变成控制图）**、**ControlNet 模型（把控制图接进扩散过程）**。官方教程特别说明：当前 Comfy Core 节点不包含所有类型的预处理器，官方示例直接提供已经预处理好的控制图；实际使用中常需要 `ComfyUI-Advanced-ControlNet`、`ComfyUI ControlNet aux` 等自定义节点包来做预处理。

## 先建立直觉

把 ControlNet 想成给去噪过程加一条“结构轨道”：

```
输入照片 / 草图 / 3D 截图
        │
        ▼
预处理器（例如 Canny、Depth、OpenPose、Lineart）
        │  生成控制图
        ▼
Load Image → Apply ControlNet
                 ▲
                 │  control_net（Load ControlNet Model）
                 │  positive / negative（CLIP Text Encode）
                 │  strength / start_percent / end_percent
                 ▼
             KSampler → VAE Decode → Save Image
```

在节点图中，ControlNet 不是替换底模，也不是替换提示词；它把控制图变成附加条件，与正负条件一起送进采样器。ControlNet 模型的来源目录是 `ComfyUI/models/controlnet/`，`Load ControlNet Model` 会自动扫描该目录（以及额外模型路径）。

先把几个术语钉死：

- **控制图（control image / hint）**：预处理后的图，例如 Canny 边缘图、深度灰度图、OpenPose 彩色骨架图、线稿图。
- **预处理器（preprocessor）**：把普通照片/草图转成控制图的工具；它不参与采样，但决定了 ControlNet 模型看到什么。
- **ControlNet 模型**：训练好的控制分支权重，必须与它训练时使用的控制图类型对应。
- **strength**：控制信号在采样中的整体强度。
- **start_percent / end_percent**：控制信号在去噪进度中的生效窗口，取值 `0.0~1.0`，不是步数编号。

> 如果你对 `CONDITIONING`、`MODEL` 与 `KSampler` 的输入输出不熟，先回看 [Ch 01 节点图心智模型](./01-node-graph-mental-model.md) 与 [Ch 04 扩散与采样参数](./04-diffusion-and-sampling-parameters.md)。

## 预处理器与控制图的种类

官方 ControlNet 教程按控制类型说明了不同的参考图。常用的几类：

| 控制类型 | 控制图长什么样 | 主要约束 | 常见适用场景 | 常见预处理器类型 |
|---|---|---|---|---|
| Canny / 边缘 | 黑底白线或白底黑线的边缘图 | 轮廓、边界、物体位置 | 线稿转图像、保留物体边缘 | Canny 边缘检测 |
| Lineart / Scribble | 线稿或手绘涂鸦 | 线条结构、形状 | 插画、建筑线稿、草图上色 | Lineart、Scribble 类预处理器 |
| Depth | 灰度深度图，官方说明越亮表示离观察者越近、越暗越远 | 前后关系、空间结构、透视 | 建筑、室内、产品、人物与背景分离 | 深度估计 |
| OpenPose | 彩色人体骨架点与连线 | 身体姿态、四肢、表情/手部（取决于模型） | 人物动作、多人姿态、角色场景 | 姿态估计 |
| Segmentation | 不同色块表示语义区域 | 区域布局、物体类别位置 | 场景布局、室内分区 | 语义分割 |
| Normal / 其他 | 法线图等专用控制图 | 表面朝向等 | 特定模型支持的场景 | 对应专用预处理器 |

OpenPose 的具体能力在官方 `Pose ControlNet` 教程中有明确数字：它可同时检测多人，捕捉 18 个身体关键点（头、肩、肘、腕、髋、膝、踝等）、70 个面部关键点、21 个手部关键点和 6 个脚部关键点。不同 OpenPose 模型或预处理器可能只输出身体骨架、不包含手脸细节；使用前确认你的工作流输出的是哪一种。

**预处理器节点从哪里来。** 官方 ControlNet 教程说明：Comfy Core 节点不包含所有预处理器，教程示例直接给你预处理好的图；实际工作流可以用 `ComfyUI ControlNet aux`、`ComfyUI-Advanced-ControlNet` 等自定义节点包。预处理器节点名称、参数和更新状态随节点包版本变化，本章不硬编码某个具体节点名；以你安装的节点包界面与官方示例工作流为准。判断预处理是否正确的标准很直接：打开预处理后的控制图，看它是否真的是目标类型（例如深度图是连续灰度，不是彩色照片；姿态图是骨架，不是原图）。

**控制图质量直接决定上限。** 常见的预处理问题包括：

- 原图分辨率太低，边缘断裂或深度图糊成一团；
- 光照过曝或背景杂乱，导致边缘检测把背景噪点也画成线；
- 人物被遮挡，姿态预处理器漏掉关节；
- 控制图与目标画布宽高比不一致，生成时被拉伸或裁切。

这些不是“ControlNet 不听话”，而是输入的控制信号本身不干净。先把控制图单独保存并检查，再调模型参数。

## 节点：`Load ControlNet Model` 与 `Apply ControlNet`

### `Load ControlNet Model`

`Load ControlNet Model`（节点类 `ControlNetLoader`）只有一个必填字段 `control_net_name`，从 `models/controlnet/` 选择权重，输出 `CONTROL_NET`。它不负责预处理，也不接提示词；只把权重加载进内存。

### `Apply ControlNet`

官方教程把节点称为 `Apply ControlNet`；当前内置节点文档与源码里的节点类是 `ControlNetApplyAdvanced`。输入输出如下（字段与默认值来自 ComfyUI 源码 `nodes.py` 与官方节点文档）：

| 参数 | 数据类型 | 默认值与范围 | 作用 |
|---|---|---|---|
| `positive` | CONDITIONING | 必填 | 正向条件，接入控制信号 |
| `negative` | CONDITIONING | 必填 | 负向条件，同样接入控制信号 |
| `control_net` | CONTROL_NET | 必填 | 来自 `Load ControlNet Model` 的控制模型 |
| `image` | IMAGE | 必填 | 控制图（预处理后的图） |
| `strength` | FLOAT | 默认 `1.0`，范围 `0.0~10.0`，步长 `0.01` | 控制信号的整体强度 |
| `start_percent` | FLOAT | 默认 `0.0`，范围 `0.0~1.0`，步长 `0.001` | 从去噪进度的百分之几开始应用 ControlNet |
| `end_percent` | FLOAT | 默认 `1.0`，范围 `0.0~1.0`，步长 `0.001` | 到去噪进度的百分之几停止应用 ControlNet |

输出为 `positive` 和 `negative` 两个 `CONDITIONING`。当前源码还提供可选的 `vae` 输入，官方内置节点文档的参数表未列出它；接不接 `vae` 取决于模型与工作流，以节点界面和模板为准。

官方文档对两个百分比的解释是：`start_percent=0.2` 表示在扩散完成 20% 时开始应用 ControlNet；`end_percent=0.8` 表示在完成 80% 时停止。它们描述的是去噪进度，不是“第 2 步到第 8 步”。如果你用 20 步采样，`0.2~0.8` 对应的是采样进度的前 20% 到 80% 区间，具体步映射由采样器调度决定，不要把它当成精确步号。

**旧节点 `Apply ControlNet (Old)`。** 官方教程提到，早期工作流里可能出现 `Apply ControlNet(Old)`，它是旧版本节点，默认在搜索和节点列表中不可见，属于已弃用节点；可以在设置里打开“显示弃用节点”找到它，但官方推荐使用新节点。本文所有示例都用新的 `Apply ControlNet`。

### 最小工作流

```
Load Checkpoint (MODEL, CLIP, VAE)
  ├─ CLIP → CLIP Text Encode（正向）→ Apply ControlNet.positive
  ├─ CLIP → CLIP Text Encode（负向）→ Apply ControlNet.negative
  └─ MODEL → KSampler.model

Load ControlNet Model (CONTROL_NET) → Apply ControlNet.control_net
Load Image（控制图，IMAGE）        → Apply ControlNet.image
Apply ControlNet.positive / negative → KSampler.positive / negative
Load Empty Latent Image → KSampler.latent_image
KSampler → VAE Decode → Save Image
```

注意 `Apply ControlNet` 的输出要接到 `KSampler` 的 `positive` 与 `negative`，而不是继续接原来的文本条件。如果只接了 `positive` 没接 `negative`，工作流会缺输入或行为不符合预期。

## 参数：强度与起止窗口

### `strength`

`strength` 控制控制图对去噪的总体约束力度。官方教程的描述是：数值越高，ControlNet 对生成图的影响越强。结合机制和失败案例，可以这样理解：

- 低强度：模型更依赖提示词和底模先验，控制图只提供弱提示，构图可能偏离控制图；
- 中等强度：控制图约束结构，提示词仍能决定材质、风格和细节；
- 高强度：结构更贴近控制图，但容易出现姿态僵硬、细节不自然、颜色/纹理被控制图带偏、提示词被压过。

不存在“所有 ControlNet 都用 1.0 就最好”的规则。官方混合教程在控制不同区域时建议把两个 ControlNet 的 `strength` 设得接近，例如都设为 `1.0`，目的是避免一个区域压过另一个区域；这是针对区域平衡的建议，不是全局最优值。实际起点应从 `0.6~1.0` 做单变量扫描，记录你的控制图类型、底模和模型版本。

### `start_percent` 与 `end_percent`

扩散早期决定大构图和空间关系，后期更多是在既定结构上细化材质与纹理。由此可以推导（未在本机实测，理论预期行为）：

- `start_percent` 太大：早期自由发挥，构图可能已经偏离控制图，后期再拉回来很困难；
- `end_percent` 太小：控制只作用在早期，后期模型可以自由改掉细节与结构，可能出现“前半段像，后半段跑掉”；
- 窗口太窄：控制只在中间一小段生效，既没锁住早期布局，也没锁住后期细节；
- 默认 `0.0~1.0`：全程应用，是最直接的基线。

官方 Pose 两遍流程把 ControlNet 用在第一遍姿态建立阶段，第二遍用低 denoise 的风格模型细化；这相当于用“两遍采样”而不是“调整 end_percent”来分工。两种思路都可以，关键是不要同时改多个变量而无法归因。

验证方法：固定 seed、提示词、控制图与 `strength`，只改 `end_percent` 做 `0.4 / 0.6 / 0.8 / 1.0` 四张对比；再固定最佳 `end_percent`，只改 `start_percent` 做 `0.0 / 0.2 / 0.4` 三张。观察结构在哪一档开始丢失。

## 两遍姿态流程

官方 `Pose ControlNet` 教程给出一个两遍（two-pass）工作流：第一遍用写实模型 + OpenPose ControlNet 建立姿态与基础结构；第二遍用另一个偏风格化的 checkpoint 对放大后的潜变量做低 denoise 细化。官方示例用的资产是：

- 第一遍 checkpoint：`majicmixRealistic_v7.safetensors`
- 第二遍 checkpoint：`japaneseStyleRealistic_v20.safetensors`
- ControlNet：`control_v11p_sd15_openpose_fp16.safetensors`
- VAE：`vae-ft-mse-840000-ema-pruned.safetensors`
- 输入：一张 OpenPose 骨架图

流程结构：

```
【第一遍：姿态与结构】
Load Checkpoint A（写实底模）
  ├─ MODEL → KSampler #1
  └─ CLIP  → CLIP Text Encode → Apply ControlNet → KSampler #1
Load ControlNet Model（OpenPose）→ Apply ControlNet
Load Image（姿态骨架）→ Apply ControlNet
KSampler #1（官方示例通常 20~30 步）→ VAE Decode → 第一遍图像
                                   └→ VAE Encode / Upscale Latent

【第二遍：风格与细节】
Load Checkpoint B（风格底模）
  ├─ MODEL → KSampler #2
  └─ CLIP  → CLIP Text Encode → KSampler #2
放大后的 LATENT → KSampler #2（较低 denoise，官方示例通常 0.4~0.6）
KSampler #2 → VAE Decode → Save Image
```

官方教程对两遍分工的说明是：

1. **第一遍**关注人物姿态、动作与基础结构，确保角色符合输入骨架；第一遍 KSampler 通常用 20–30 步。
2. **第二遍**通过 `Upscale latent` 扩大潜空间，换用风格模型，用较低的 denoise（通常 0.4–0.6）在保留第一遍结构的前提下做风格化与细节增强。

官方列出的优点包括：更高分辨率、混合两个模型的长处、第二遍专注细节、姿态控制完成后第二遍可专心风格化，以及在有限 GPU 资源下分两遍生成大图。这里的步数和 denoise 数字来自官方教程示例，是起点而非定律；不同模型和分辨率仍要做小范围扫描。

注意两遍流程里第一遍的 ControlNet 输出只服务第一遍采样器；第二遍没有再接 ControlNet，而是依靠低 denoise 保留第一遍结构。如果你在第二遍也接 ControlNet，就变成新的实验设计，需要单独验证是否过约束。

## 多 ControlNet：区域分工与多维约束

官方 `Mixing ControlNets` 教程给出两类组合方式：

### 1. 区域分工（regional division）

例子：左边人物用 Pose ControlNet 控制，右边骑滑板车的猫用 Scribble ControlNet 控制。做法是把两个 `Apply ControlNet` 串起来：

```
positive / negative（CLIP Text Encode）
        │
        ▼
Apply ControlNet #1（Pose + 人物控制图）
        │ positive / negative
        ▼
Apply ControlNet #2（Scribble + 猫/滑板车控制图）
        │ positive / negative
        ▼
     KSampler
```

`Apply ControlNet` 支持链式连接：第一个节点的 `positive` 与 `negative` 输出分别接到第二个节点的 `positive` 与 `negative` 输入，再把第二个节点的输出接到 `KSampler`。两个控制图必须按各自区域画好（人物控制图只在左，涂鸦控制图只在右），否则模型会收到互相矛盾的空间信号。

官方教程的强度平衡建议是：不同区域的两个 ControlNet 如果把强度设得差距很大，强的一边会压过另一边；建议设成相近的值，例如都设 `1.0`。提示词也要同时描述两个区域，官方示例的提示词同时包含 “a woman in red dress” 与 “a cat riding a scooter”，让模型知道两个区域都重要。

### 2. 对同一主体的多维控制

同一主体可以叠加不同类型 ControlNet：

- Pose + Depth：约束姿态，同时约束前后空间关系；
- Pose + Canny：约束姿态，同时锁住边缘细节；
- Pose + Reference：约束姿态，同时参考某种风格或结构参考（具体参考模型类型以模型卡为准）。

官方教程强调：多个 ControlNet 的参考图要对齐到同一主体，并调整各自强度保持平衡。比如 Pose 骨架和 Depth 图的角色位置、比例、朝向应当一致；如果两张图里人物一个在左一个在右，模型会被撕裂。

### 3. 组合时的提示词与顺序

组合控制时，提示词负责补充控制图没有的信息：颜色、材质、风格、表情、镜头氛围。控制图负责结构，不要指望控制图告诉你“红色连衣裙”或“赛博朋克霓虹”。同时，ControlNet 链的顺序会影响条件注入次序；官方教程展示了顺序连接，但没有承诺顺序无关。出现冲突时，用固定 seed 交换顺序做对照，并降低其中一个的 `strength`。

## 不同基础模型要配各自的 ControlNet

这是本章最容易踩的坑：**ControlNet 权重与基础模型架构绑定**。把 SD1.5 的 ControlNet 套到 SDXL、Flux 或 Qwen 上，轻则报错，重则条件完全失效或画面异常。以官方教程为准，各模型家族的接法并不相同：

| 基础模型家族 | 官方教程中的接法 | 权重与目录 | 备注 |
|---|---|---|---|
| Stable Diffusion 1.5 | `Load Checkpoint` → `Load ControlNet Model` → `Apply ControlNet` → `KSampler` | SD1.5 ControlNet（如官方教程的 `control_v11p_sd15_scribble_fp16`、`control_v11p_sd15_openpose_fp16`、`control_v11f1p_sd15_depth_fp16`）放 `models/controlnet/` | 官方 ControlNet、Pose、Depth、Mixing 教程均以 SD1.5 为主 |
| SDXL | 若使用标准 ControlNet 权重，仍是 `Load ControlNet Model` + `Apply ControlNet` 的结构 | 必须选择模型卡写明适用于 SDXL 的 ControlNet 权重 | 本章基线的官方教程索引没有单独的 SDXL ControlNet 教程；不要直接套用 SD1.5 的 `sd15` 权重，具体文件名以模型卡为准 |
| FLUX.1 | 官方教程分两条路：完整版 `FLUX.1-Canny-dev` / `FLUX.1-Depth-dev` 用 `Load Diffusion Model` 加载；`FLUX.1-Depth-dev-lora` 用 `Load Diffusion Model` + `LoraLoaderModelOnly` | 完整版 12B 模型放 `models/diffusion_models/`；Depth LoRA 放 `models/loras/`；社区版 ControlNet（InstantX、XLab 等）放 `models/controlnet/` | 官方 Flux 教程里 Canny/Depth 是 12B Rectified Flow Transformer 模型，不是 `Load ControlNet Model` 的接法 |
| Qwen-Image-Edit | 官方 Qwen-Image-Edit 教程说明 2509 版本增加了 ControlNet 支持；内置节点中有实验性的 `Apply Qwen Image DiffSynth ControlNet`（`QwenImageDiffsynthControlnet`） | 对应 Qwen ControlNet patch 模型，具体目录与加载节点以该教程/模板为准 | 该节点接收 `model`、`model_patch`、`vae`、`image`、`mask`、`strength`、`start_percent`、`end_percent`，输出被修补的 `MODEL`；与 SD 的 `Apply ControlNet` 不是同一个节点 |

**FLUX.1 的细节值得单独记住。** 官方 `FLUX.1 ControlNet` 教程写明：`FLUX.1-Canny-dev` 与 `FLUX.1-Depth-dev` 是 12B 参数模型，使用时需要 `Load Diffusion Model`、`DualCLIPLoader`、`Load VAE`；而 `FLUX.1-Depth-dev-lora` 是从完整模型中提取的适配器版本，套在 `FLUX.1 [dev]` 底模上，用 `LoraLoaderModelOnly` 加载。社区版本（InstantX 的 Canny/Depth/Union Pro、XLab 的 flux-controlnet-collections）则放在 `models/controlnet/`，通过对应工作流接入。三种东西都叫“Flux ControlNet”，但不是同一种加载路径。

**Qwen 的细节。** 官方 Qwen-Image-Edit 教程说明 Qwen-Image-Edit-2509 增加了多图输入、系列编辑一致性与 ControlNet 支持；其 2511 版本进一步强调整体一致性与多人一致性。内置节点文档把 `Apply Qwen Image DiffSynth ControlNet` 标为实验性，并且说明不同 patch 实现对 `mask` 的处理略有差异。使用前先确认你下载的 patch 对应哪个模型、放在哪个目录、用哪个加载节点。

## 失败案例：预处理、强度与窗口

**案例 1：预处理器与 ControlNet 模型类型不匹配。** 把彩色原图直接塞给 OpenPose ControlNet，或用 Canny 边缘图去驱动 Depth ControlNet。模型期望的输入分布对不上，结果是控制几乎无效、画面出现怪异涂抹，或结构完全不受约束。排查：打开 `Apply ControlNet.image` 前的控制图预览，确认它是该模型训练时使用的控制图类型；不确定时回看模型卡与官方示例图。修正：换正确预处理器，或换与现有控制图匹配的 ControlNet。

**案例 2：控制太强。** `strength` 拉到 `1.5~2.0`，控制图里的每条线都被硬生生当成最终边缘，画面变得僵硬、颜色发灰、材质不自然，提示词里的风格描述失效。修正：降到 `0.6~0.9` 做梯度对比；如果仍过强，检查是否是 `start_percent=0` 全程锁死，尝试缩短生效窗口，或换更简化的控制图（例如线稿不要包含杂乱背景）。未在本机实测，理论预期行为；验证方式是固定 seed 做强度扫描并记录画面从“贴合控制图”到“僵化”的转折点。

**案例 3：起止步设置错误。** 把 `start_percent` 设成 `0.5`，前半段自由生成，后半段才发现构图不对，ControlNet 很难把已经成形的布局拉回；把 `end_percent` 设成 `0.3`，后期模型脱离控制，细节结构跑偏。另一个常见错误是把百分比当步数，在 20 步采样时填了 `20` 或 `0.2` 却以为在控制第 2 到第 8 步。修正：先回到默认 `0.0~1.0`，分别对 `start_percent`、`end_percent` 做单变量扫描。

**案例 4：控制图与画布宽高比不一致。** 控制图是 `1024×1024`，潜变量画布是 `768×1024`，模型看到的结构可能被缩放或裁切，人物比例和位置与预期不符。修正：先按目标画布比例裁切或生成控制图，再接入 ControlNet；在 `Apply ControlNet` 前保存并检查控制图实际尺寸。

**案例 5：模型与底模不兼容。** 用 SD1.5 的深度 ControlNet 接 SDXL 底模，或用 Flux 的完整 Canny 模型去接 SD1.5 工作流。修正：按上面的家族表选择对应权重与加载节点；不要靠改文件名解决架构问题。

**案例 6：指望 ControlNet 锁住角色身份。** 姿态 ControlNet 只约束骨架，不约束脸、发型、服装颜色；同一张骨架可以生成任意人物。需要身份一致性时，要配合角色 LoRA、IP-Adapter/FaceID 或参考图条件，见 [Ch 12 参考图条件](./12-ip-adapter-and-reference-conditioning.md) 与 [Ch 13 角色与风格一致性](./13-character-and-style-consistency.md)。

**案例 7：两遍流程里第二遍 denoise 过高。** 官方 Pose 两遍流程第二遍用低 denoise 保留第一遍结构；如果第二遍 denoise 拉到 `0.8` 以上，第一遍建立的姿态与构图可能被重画，ControlNet 又没有接到第二遍，结果姿态丢失。修正：按官方示例从 `0.4~0.6` 起测，确认结构保留后再微调。

## 底层机制：控制图如何进入去噪

把 ControlNet 的计算流程拆开看：

```
控制图 → 转成张量（通常是 3 通道 IMAGE）
            │
            ▼
ControlNet 模型：复制/复用底模编码层，训练一个条件分支
            │  条件特征（hint）
            ▼
Apply ControlNet：把 hint 与 strength、start/end 窗口绑定
            │
            ▼
KSampler 每一步去噪时，在对应时间步注入额外条件
```

ControlNet 论文里的关键设计是“锁定”和“零卷积”：锁定预训练扩散模型，避免训练条件分支时破坏原模型；条件分支通过零初始化的卷积层接入，使训练开始时新增分支输出接近零，随后逐步学习。这样，ControlNet 可以把条件分支学到的空间信息加到原模型的特征上，而不需要重新训练整个生成模型。

在 ComfyUI 里，`Load ControlNet Model` 加载控制分支；`Apply ControlNet` 把控制图与当前 positive/negative 条件打包，并记录 `strength` 与起止百分比；采样器在去噪循环中依据当前去噪进度决定是否启用控制。由于控制只作用于一段进度窗口，`start_percent` 与 `end_percent` 直接改变“哪些时间步能听到控制信号”。这也解释了为什么窗口设置在早期会显著影响大构图、在后期会影响结构细节。

多 ControlNet 链式连接时，每个 `Apply ControlNet` 都把自己的控制分支挂到同一套条件上，采样器最终按链式顺序应用多个 hint。两个控制图的区域如果重叠且方向冲突，模型会收到相互矛盾的约束；如果区域分开，各自约束不同部分。强度平衡之所以重要，是因为每个分支的贡献都会被 `strength` 缩放，强的一支会在特征层面压过弱的一支。

预处理器不在扩散图里运行；它只把像素图转换成 ControlNet 期望的控制图。因此预处理器质量、分辨率、裁切和类型匹配会先于模型参数决定结果上限。把控制图保存下来肉眼检查，是最便宜也最有效的排错步骤。

## 排查表：控制图与参数

| 症状 | 先检查什么 | 常见原因 | 修正方向 |
|---|---|---|---|
| 完全没有控制效果 | 控制图预览、`strength`、节点连线 | 控制图类型不对、strength 接近 0、`Apply ControlNet` 输出没接进 KSampler | 换匹配控制图与控制模型，确认正负条件都接到采样器 |
| 画面像被描图，僵硬 | `strength`、控制图密度 | 强度过高、控制图包含太多背景边缘 | 降 strength，简化控制图，缩短生效窗口 |
| 早期像、后期跑掉 | `end_percent` | 控制停得太早，后期模型自由重建 | 提高 `end_percent`，观察结构保持 |
| 构图整体偏离控制图 | `start_percent`、控制图比例 | 控制开始太晚，或控制图与画布比例不一致 | `start_percent` 回到 0，先对齐控制图宽高比 |
| 多 ControlNet 一边压过另一边 | 各自 `strength`、控制图区域 | 强度差距大，控制图区域重叠或冲突 | 强度设接近，裁清区域，提示词覆盖两个区域 |
| 报错或输出乱码 | 底模与 ControlNet 家族 | SD1.5/SDXL/Flux/Qwen 权重混用 | 按家族表换对应权重与加载节点 |
| 两遍流程第二遍姿态丢失 | 第二遍 denoise、是否接 ControlNet | denoise 过高，第二遍没有控制信号 | 降 denoise 到官方示例区间，或第二遍也接 ControlNet 重新测试 |

“未在本机实测，理论预期行为”：这些是排错顺序，具体报错以控制台为准。

## 对比与取舍

| 方法 | 控制什么 | 需要额外模型 | 典型输入 | 优点 | 局限 |
|---|---|---|---|---|---|
| ControlNet | 空间结构、姿态、深度、线稿、分割等 | 是（按基础模型匹配） | 控制图 + 提示词 | 结构控制直接、可多条件组合 | 模型多、预处理链路长、过强会僵硬 |
| T2I-Adapter | 轻量结构/颜色/风格控制 | 是（轻量适配器） | 控制图 | 官方文档称约 77M 参数、约 300MB、推理约快 3 倍 | 控制精度通常不如 ControlNet，具体依场景 |
| img2img | 原图整体结构 + denoise | 否 | 原图 | 无需额外模型 | 保留结构与改动幅度耦合在 denoise 上 |
| Inpainting | 指定 mask 区域内重画 | 可选专用模型 | 原图 + mask | 局部修改自然 | 不适合控制整张图的新构图 |
| IP-Adapter | 图像提示（主体/风格） | 是（社区适配器） | 参考图 | 不需要控制图，参考外观 | 不保证空间精确，会与提示词竞争 |
| LoRA | 风格/角色/概念先验 | 是（LoRA 文件） | 提示词 + 触发词 | 稳定风格或身份，可叠加 | 不直接控制单张图的姿态构图 |

T2I-Adapter 的参数量与速度比较来自 ComfyUI 官方 `Depth T2I Adapter` 教程的说明；实际速度受硬件、分辨率和模型影响，不要当成绝对倍数。ControlNet 与 T2I-Adapter 在 ComfyUI 里都通过 `Apply ControlNet` 节点链使用，官方教程也展示了 T2I-Adapter 与 ControlNet 的混合方式。

## 踩雷集锦

1. **“把照片直接丢给 ControlNet 就行” → 先区分预处理器与控制模型。**
   ControlNet 模型期望的是特定类型的控制图（边缘、深度、骨架等），不是任意照片。先跑预处理器并保存控制图检查，再接入 `Apply ControlNet`。

2. **“strength 越高越听话” → 高强度的代价是僵硬和提示词失效。**
   从 `0.6~1.0` 做梯度扫描，找到结构贴合与自然度之间的平衡。官方混合教程建议区域控制时两个强度接近，这是平衡策略，不是万能值。

3. **“start_percent / end_percent 是步数” → 它们是去噪进度百分比。**
   取值 `0.0~1.0`，`0.2` 表示扩散完成 20% 时开始，`0.8` 表示 80% 时停止；换算成第几步取决于采样器调度。

4. **“SD1.5 ControlNet 也能给 SDXL/Flux 用” → 不同基础模型要各自的 ControlNet 与加载路径。**
   Flux 官方甚至把 Canny/Depth 做成完整的 12B 模型或 LoRA，不是标准 SD ControlNet 接法；Qwen 也有自己的 patch 节点。以官方教程和模型卡为准。

5. **“多个 ControlNet 直接叠就行” → 控制图要对齐同一主体，强度要平衡，提示词要覆盖各区域。**
   冲突的控制图会让模型收到矛盾信号。先单独验证每个 ControlNet，再组合并记录顺序与强度。

6. **“ControlNet 能锁住脸” → 它控制结构，不保证身份。**
   姿态骨架或深度图不包含足够的面部身份信息。角色一致性要配合 LoRA、参考图条件与局部重绘。

## 进阶：再往深一层

**控制图的可视化与版本化。** 把每张控制图和最终图一起保存，命名如 `pose_01.png`、`depth_01.png`，并在实验记录里写明预处理器类型与参数。这样出现“这次姿势怎么不对”时，你能先确认是控制图变了，还是 ControlNet 参数变了。控制图属于输入资产，不要只保存最终 PNG。

**两遍流程与 ControlNet 的取舍。** 官方两遍 Pose 流程通过“第一遍写实结构 + 第二遍低 denoise 风格化”实现分工；另一种做法是单遍生成后用 img2img/放大细化（见 [Ch 09 放大与细节修复](./09-upscaling-and-detail.md)）。两遍流程的代价是显存与时间增加、要管理两个 checkpoint 的显存占用；ComfyUI 会在模型之间做卸载/加载，具体开销在 8GB 机器上要用实测确认。不要把“两遍”当成必需步骤，先确认单遍是否已经满足质量。

**控制图与控制强度的关系。** 控制图越“密”（例如 Canny 把所有纹理边缘都画出来），高强度下画面越容易被锁死；控制图越“稀疏”（只保留主要轮廓），模型有更多发挥空间。与其只调 `strength`，也可以先简化控制图。对 OpenPose，只保留身体骨架而不画手脸细节，可能更适合远景；对 Depth，去掉背景噪声、保留主体前后关系，通常比硬拉强度更稳。

**混入其他条件。** 官方教程提到 Pose + Reference 的组合，其中 Reference 型 ControlNet 是另一类控制模型；不要把这里的 “Reference” 和 Ch 12 的 IP-Adapter 混为一谈。它们都能引入参考信息，但机制、节点与可控维度不同。选择前先明确你要控制的是“结构、姿态、纹理风格还是身份”。

## 控制图 QC 清单

在把控制图接进 `Apply ControlNet` 之前，按下面五项检查。它比事后调 strength 更省时间：

1. **类型正确**：控制图是 Canny 边缘、Depth 灰度、OpenPose 骨架、线稿还是分割图？与 `Load ControlNet Model` 选择的模型说明一致。
2. **比例一致**：控制图宽高比与 `Empty Latent Image`（或图生图潜变量）一致；如果必须缩放，确认缩放方式不会裁掉主体。
3. **主体清晰**：目标人物的四肢、头部、物体边界完整；被遮挡或出画的部位不会凭空生成。
4. **噪声可控**：背景没有大量误检边缘或深度噪点；必要时先裁切、提亮或手动清理。
5. **能复现**：保存控制图文件与预处理器参数，记录到实验表里；不要只保存最终图片。

## 动手练习

1. **最小 ControlNet 链路**：用一张简单线稿或边缘图，搭 `Load Checkpoint + Load ControlNet Model → Apply ControlNet → KSampler → VAE Decode`。验收：不接 ControlNet 与接 ControlNet 两张图在结构上有可见差异；控制图与输出图并排保存。
2. **强度扫描**：固定 seed 和提示词，把 `strength` 设为 `0.3 / 0.6 / 0.9 / 1.2` 跑四张。验收：能指出哪一档开始出现僵硬或颜色异常，并写一句话解释原因。
3. **起止窗口对照**：固定 `strength`，测试 `end_percent` 为 `0.4 / 0.7 / 1.0` 三张，再测试 `start_percent` 为 `0.0 / 0.2 / 0.4` 三张。验收：记录结构保持最好的组合，说明你在哪一档观察到了结构丢失。
4. **两遍姿态流程**：按官方 Pose 两遍结构，用一张 OpenPose 图搭第一遍姿态生成 + Upscale latent + 第二遍低 denoise 细化。验收：能标出两遍各自的 KSampler 参数；如果第二遍 denoise 提高，记录姿态是否丢失。
5. **双 ControlNet 区域组合**：用 Pose 与 Scribble（或 Pose + Depth）做一次链式组合。验收：能画出 `positive`/`negative` 的链式连线，说明两个控制图的区域如何分工，以及强度如何平衡。

## 本章重点整理

- ControlNet 来自 *Adding Conditional Control to Text-to-Image Diffusion Models*，通过在锁定的扩散模型上训练条件分支并零初始化接入，实现边缘、深度、姿态等空间控制。
- 预处理器与控制Net模型是两件事：预处理器把原图变成控制图，ControlNet 模型把控制图接入采样；Comfy Core 不包含所有预处理器，常借助 `ComfyUI ControlNet aux`、`ComfyUI-Advanced-ControlNet` 等节点包。
- `Load ControlNet Model` 从 `models/controlnet/` 加载权重；`Apply ControlNet` 接收 `positive`、`negative`、`control_net`、`image`、`strength`、`start_percent`、`end_percent`（以及可选 `vae`）。
- `start_percent` / `end_percent` 是去噪进度百分比（`0.0~1.0`），不是步数；`strength` 默认 `1.0`，范围 `0.0~10.0`。
- 多个 `Apply ControlNet` 可以通过正负条件链式连接，实现区域分工或同主体的多维控制；控制图要对齐、强度要平衡、提示词要覆盖各区域。
- 不同基础模型要匹配各自的 ControlNet：SD1.5 用 `sd15` 权重；SDXL 需 SDXL 兼容权重；Flux 官方有 12B 完整 Canny/Depth 模型与 Depth LoRA 路径；Qwen-Image-Edit-2509 起支持 ControlNet，并有实验性的 DiffSynth ControlNet 节点。
- 官方 Pose 两遍流程：第一遍姿态/结构（示例 20–30 步），第二遍 Upscale latent + 风格模型 + 低 denoise（示例 0.4–0.6）；这些是示例起点，需要按模型实测微调。
- 失败排查优先看：控制图类型是否匹配、控制图是否干净、strength 是否过高、起止窗口是否正确、底模架构是否匹配。

## 自我检核

- [ ] 不看笔记，能解释“预处理器、控制图、ControlNet 模型、Apply ControlNet”四者的关系吗？
- [ ] 为什么把彩色照片直接送进 OpenPose ControlNet 会出问题？你会如何验证控制图类型？
- [ ] `start_percent=0.2`、`end_percent=0.8` 在 20 步采样里大概覆盖什么区间？为什么它不等于“第 2 到第 8 步”？
- [ ] 如果画面结构很贴控制图但材质僵硬、提示词失效，你会先调什么？为什么？
- [ ] 官方两遍 Pose 流程的第一遍和第二遍各自解决什么问题？第二遍 denoise 过高会怎样？
- [ ] 链式两个 `Apply ControlNet` 时，`positive` 和 `negative` 应该怎样接？为什么只接一半会出问题？
- [ ] Flux 的 Canny/Depth 官方流程为什么不能直接照搬 SD1.5 的 `Load ControlNet Model` 接法？
- [ ] 你能举出两个“ControlNet 管不到”的东西，并说明该用哪一章的工具补上吗？

## 延伸阅读

- **[Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543)**
  - 读什么：Abstract、Introduction、Method 中关于锁定预训练模型、零卷积与多条件组合的段落。
  - 能学到什么：ControlNet 的原始设计动机、零初始化为什么能稳定训练，以及为什么它能复用大模型编码层。
  - 前提知识：了解扩散模型的基本去噪流程（Ch 04）；不要求读过完整数学推导。

- **[ControlNet in ComfyUI: Preprocessors, Models, and Workflows](https://docs.comfy.org/tutorials/controlnet/controlnet)**
  - 读什么：ControlNet Image Preprocessing Information、Related Node Explanations 的 Load ControlNet / Apply ControlNet 输入表。
  - 能学到什么：官方节点字段、`strength` 与起止百分比的解释、预处理器节点包的说明，以及旧节点已弃用的提示。
  - 前提知识：跑通过文生图工作流，知道 `Load Checkpoint`、`CLIP Text Encode`、`KSampler` 的连线。

- **[Pose ControlNet in ComfyUI: OpenPose and Two-Pass Workflows](https://docs.comfy.org/tutorials/controlnet/pose-controlnet-2-pass)**
  - 读什么：Introduction to OpenPose 与 Explanation of the Pose ControlNet 2-Pass Workflow。
  - 能学到什么：OpenPose 的关键点构成、两遍流程的分工、示例步数与 denoise 范围，以及官方列出的两遍优点。
  - 前提知识：本章前文的 ControlNet 基本链路；了解 VAE 编码/解码与 denoise（Ch 07、Ch 09）。

- **[Mixing ControlNets in ComfyUI: Region-Based Image Control](https://docs.comfy.org/tutorials/controlnet/mixing-controlnets)**
  - 读什么：Workflow Explanation 里的 Strength Balance、Prompt Techniques、Multi-dimensional Control Applications。
  - 能学到什么：链式 `Apply ControlNet` 的区域分工、强度平衡建议与同主体多维控制的组合思路。
  - 前提知识：能独立搭一个 `Apply ControlNet`；知道正负条件如何进入 `KSampler`。

- **[FLUX.1 ControlNet in ComfyUI: Canny and Depth Image Guidance](https://docs.comfy.org/tutorials/flux/flux-1-controlnet)**
  - 读什么：FLUX.1-Canny-dev 完整版流程、FLUX.1-Depth-dev-lora 流程与 Community Versions of Flux Controlnets。
  - 能学到什么：为什么 Flux 的官方 Canny/Depth 模型需要 `Load Diffusion Model` 或 `LoraLoaderModelOnly`，以及社区 ControlNet 的目录位置。
  - 前提知识：了解 Flux 的拆分加载方式（Ch 05）；熟悉 ControlNet 基本概念。

→ [Ch 12 参考图条件：IP-Adapter、FaceID 与指令式编辑](./12-ip-adapter-and-reference-conditioning.md)
