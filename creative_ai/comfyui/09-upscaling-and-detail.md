# Ch 09 放大与细节修复：两遍生成、模型放大与显存控制

> **目标**：能区分潜空间放大、像素插值放大、放大模型与扩散式第二遍生成，知道 `Upscale Latent`、`Upscale Image`、`Upscale Image (using Model)`、`Scale Image to Total Pixels` 与 tiled VAE 的输入输出和适用边界，能在 8GB 显存上设计可验证的放大链路，并识别伪影、过锐化、显存不足与黑图等失败信号。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）与 docs.comfy.org 在 2026-12-17 的页面为基线。编写环境没有可用的 NVIDIA 驱动，也没有安装 ComfyUI；所有生成效果、显存占用与耗时均为“未在本机实测，理论预期行为”。节点参数与默认值对照了 v0.49.0 `nodes.py`、`comfy_extras/nodes_upscale_model.py` 与官方教程，实际运行请在你的环境中核对。

## 为什么需要这个？

Ch 03 的文生图在 512×512 或 1024×1024 上工作；到了交付环节，你往往需要 2K、4K，或者至少让局部纹理经得起放大查看。直接把 latent 设得很大再生成会遇到两个问题：第一，显存与注意力计算随像素面积快速上升；第二，模型在自己的训练分辨率附近表现最好，超过训练分布后容易出现重复肢体、结构崩坏、纹理噪声。官方 Upscale 教程正是从这个现实出发：先在小尺寸生成，再放大。

放大有几种完全不同的含义，混在一起就会选错工具：

- **像素插值（interpolation）**：把已有像素重采样到更大网格，如 bilinear、bicubic、Lanczos。它只改变采样密度，不创造新的语义细节。
- **超分辨率模型（super-resolution）**：用训练过的放大网络（如 ESRGAN 系列）在像素空间重建边缘与纹理，能补出看似合理的细节，但不理解整张图的语义。
- **潜空间放大 + 第二轮去噪（hires fix / two-pass）**：先把 latent 放大，再用同一个或同类扩散模型在较低 denoise 下再去噪一遍，让模型在更大尺度上重建纹理与结构。
- **扩散式放大（diffusion upscale）**：用另一个生成模型把图片当参考，在中等 denoise 下重采样，例如官方指南中的 Z-Image-Turbo 2K upscaler。

官方 Image Upscaling Guide 还区分了 **upscaling（提高分辨率并重建细节）** 与 **enhancement（去噪、锐化、修复、调色、人脸增强等提升感知质量）**，并把放大模型分为 **conservative（尽量保留原图）** 与 **creative（重想象细节）** 两类。选型前先问自己：这张图是商品图、文字界面、角色定妆照，还是可以接受风格漂移的概念图？

## 先建立直觉

把放大想象成把一张小地图复印成大地图：普通复印只会把地名边缘放大成模糊块；专业描图员会照着已有地形把山脉和道路重新画细；而“两遍生成”相当于先描图，再请一位了解当地的画师按参考重画一遍。

```
一张 512×512 的生成图
   │
   ├─ 只要更大的像素尺寸，不新增细节
   │     └─▶ Upscale Image / Upscale Image By / Scale Image to Total Pixels（插值）
   │
   ├─ 想要更清楚的边缘与纹理，但保持内容尽量不变
   │     └─▶ Load Upscale Model → Upscale Image (using Model)（ESRGAN 等）
   │
   ├─ 想在同一模型体系里重新长细节
   │     └─▶ KSampler（第一遍）→ Upscale Latent / Upscale Latent By → KSampler（第二遍，denoise<1）
   │
   └─ 想用另一个扩散模型做 2K 重塑
         └─▶ 像素预放大（如 RealESRGAN）→ VAE Encode → 第二遍扩散采样（中等 denoise）
```

先记住两条边界：

- 插值放大**不会**生成新细节；它只会让现有信息分布在更多像素上。
- 扩散式第二遍**会**生成新细节，但新细节来自模型先验；denoise 越高，越可能改掉原图身份与结构。

## 三条放大路线

### 路线 1：潜空间放大

v0.49.0 提供两个节点：

| 节点（UI 标题 / 内部类） | 输入 | 关键参数 | 输出 | 说明 |
|---|---|---|---|---|
| Upscale Latent / `LatentUpscale` | `samples`（LATENT） | `upscale_method`、`width`、`height`、`crop` | `latent` | 宽高以像素为单位、step 8；某一维设 0 时按另一维保持比例；最小 64 |
| Upscale Latent By / `LatentUpscaleBy` | `samples`（LATENT） | `upscale_method`、`scale_by` | `latent` | `scale_by` 默认 1.5，范围 0.01–8.0；对 latent 宽高做乘法并四舍五入 |

`LatentUpscale` 的方法集合是 `nearest-exact`、`bilinear`、`area`、`bicubic`、`bislerp`，`crop` 可选 `disabled` 或 `center`。源码在调用 `common_upscale` 前把目标像素宽高除以 8 转成 latent 尺寸，所以宽高参数本质上是“目标像素尺寸”。

朴素的两遍生成链路：

```
Load Checkpoint / Load Diffusion Model ─▶ MODEL, CLIP, VAE
CLIPTextEncode（正/负）─▶ CONDITIONING
EmptyLatentImage / EmptySD3LatentImage ─▶ KSampler（第一遍）
        │
        ▼
   LATENT ─▶ Upscale Latent / Upscale Latent By ─▶ KSampler（第二遍，denoise<1）─▶ VAE Decode ─▶ Save Image
```

这条路线不经过中间 VAE 解码/编码，省掉一次像素往返；代价是中间无法用像素工具裁剪、调色或贴图。第二遍的 `denoise` 必须配合 `steps` 一起看，具体调度行为见 Ch 07：`steps/denoise` 决定 sigma 曲线的细密度，低 denoise 不会自动减少模型评估次数。

### 路线 2：像素插值放大

当需求只是“输出尺寸更大”或“为后续处理准备尺寸”时，用像素缩放节点：

| 节点（UI 标题 / 内部类） | 关键参数 | 何时使用 |
|---|---|---|
| Upscale Image / `ImageScale` | `image`、`upscale_method`、`width`、`height`、`crop` | 指定宽高；方法含 `nearest-exact`、`bilinear`、`area`、`bicubic`、`lanczos` |
| Upscale Image By / `ImageScaleBy` | `image`、`upscale_method`、`scale_by`（默认 1.0，0.01–8.0） | 按倍率等比缩放，适合后处理链路 |
| Scale Image to Total Pixels / `ImageScaleToTotalPixels` | `image`、`upscale_method`、`megapixels` | 按百万像素总量统一不同来源；官方 SeedVR2 提示就建议先用它把图降到 0.35 MP |
| Resize Image/Mask / `ResizeImageMaskNode` | `resize_type`、`multiple`、`match`、`scale_method` 等 | 需要匹配另一张图、对齐到 8/64 倍数或同时处理 mask 时 |

`ImageScale` 在某一维为 0 时按另一维保持比例；`ImageScaleBy` 会对宽高分别取整。像素插值不改变语义，适合把已经修好的图按目标尺寸交付，或在进入扩散重采样前把尺寸调到模型可承受的范围。

### 路线 3：放大模型

官方 Basic Upscale 教程的流程是：到 OpenModelDB 下载放大模型（示例为 `4x-ESRGAN`），把 `.pth` 放进 `ComfyUI/models/upscale_models`，然后在工作流里接：

```
Load Image (IMAGE) ─▶ Upscale Image (using Model) (IMAGE) ─▶ Save Image
Load Upscale Model (UPSCALE_MODEL) ─────────────▲
```

v0.49.0 的两个节点：

- **Load Upscale Model** / `UpscaleModelLoader`：扫描 `models/upscale_models`（以及 `extra_model_paths.yaml` 配置的附加路径），输出 `UPSCALE_MODEL`。新放入文件后如果列表里看不到，刷新页面或重启。
- **Upscale Image (using Model)** / `ImageUpscaleWithModel`：输入 `upscale_model` 与 `image`，输出放大后的 `image`。源码通过 spandrel 的 `ModelLoader` 加载权重，要求模型是单图模型（`ImageModelDescriptor`），否则抛出 `Upscale model must be a single-image model.`。

官方教程与指南按内容类型给出经验选择：

| 模型 | 官方描述的擅长方向 |
|---|---|
| RealESRGAN | 通用放大 |
| BSRGAN | 文字与锐利边缘 |
| SwinIR | 自然纹理、风景 |

模型放大完全在像素空间进行，可以接在文生图之后作为“generate + enhance”链路，也可以接在 `Load Image` 之后作为独立工具。官方还建议用 2x → 4x 的链式组合追求更高倍率，以及在自己的图片类型上比较多个模型。

## 两遍生成（hires fix）流程

两遍生成的核心不是“把图变大”，而是让第二遍在更大的画布上重新协调细节。第一遍确定构图、人物与色调；第二遍以低到中等的 denoise 在放大后的 latent 上补纹理与边缘。

### 基础参数设计

| 阶段 | 目标 | 规划起点（必须实测） | 观察重点 |
|---|---|---|---|
| 第一遍 | 低分辨率确定构图 | 512×512 或模型原生尺寸；steps 20、cfg 7、euler/normal（SD1.5 起点） | 构图、主体、颜色是否满意；第一遍不合格不要靠放大救 |
| 放大 | 提升 latent 或像素尺寸 | `LatentUpscaleBy` 的 `scale_by` 1.5–2.0；先用 1.5 做保守测试 | 像素面积随倍率平方增长：2x 是 4 倍像素 |
| 第二遍 | 重建细节、融合边界 | 同模型；denoise 0.35–0.55；固定 seed；steps 与第一遍同量级或按 Ch 07 规则缩减 | 细节是否增加、身份是否漂移、是否出现重复纹理 |
| 解码 | 回到像素 | `VAE Decode` 或 `VAE Decode (Tiled)` | 是否 OOM、是否有块状接缝或黑图 |

第二遍的 denoise 是核心变量，但没有跨模型通用值。对 SD1.5 的 latent hires fix，先用 0.35 / 0.45 / 0.55 扫描；对高噪声敏感的模型或低质量输入，从更低值开始。官方对 Z-Image-Turbo 2K upscaler 给出了更具体的参考区间（见下），这类官方数值比泛泛的“0.5 最好”可靠得多。

### 例子 A：SD1.5 的 latent 两遍放大

| 项目 | 设置（规划起点） |
|---|---|
| 第一遍 | 512×512，seed 12345，steps 20，cfg 7.0，`euler` + `normal` |
| 放大节点 | `Upscale Latent By`，`scale_by=1.5` 或 2.0，`upscale_method=bislerp` 或 `bicubic` |
| 第二遍 | 同模型、同 seed、同提示词，steps 20，cfg 7.0；denoise 依次取 0.35 / 0.45 / 0.55 |
| 输出 | `VAE Decode` → `Save Image` |
| 记录字段 | 第一遍尺寸、放大倍率、第二遍 denoise、是否 OOM、是否回退 tiled VAE、耗时、100% 裁切观察 |

验收方式：把三张第二遍结果并排，检查 100% 裁切下的眼睛、文字、织物纹理与背景线条。如果 0.35 细节不足而 0.55 已经换了脸或改了构图，正确动作是降低放大倍率、换更保守的放大方法，或改用更合适的放大路线，而不是继续加 denoise。

### 例子 B：像素预放大 + Z-Image-Turbo 2K upscaler

官方 Image Upscaling Guide 给出的本地扩散放大模式是：**先用 RealESRGAN 预放大，再用 Z-Image-Turbo 以中等 denoise 重采样**，目标 2K。其说明把 denoise 区间解释为：

| denoise | 官方描述的行为 |
|---|---|
| 0.15–0.25 | 贴近原图，改动小 |
| 0.25–0.35 | 通过重新解释增加更多细节 |
| 高于 0.35 | 除非传入详细描述而不是短标签，否则可能引入伪影 |

模板自带 `denoise = 0.33`。实际复现时，请从官方模板库打开 “Image Upscale: Z-Image-Turbo 2K”，核对模型文件、文本编码器、VAE 与采样器节点；不要只照抄一个 denoise 数字就替换掉模板其余部分。若用在自己的图片上，先做 0.15 / 0.25 / 0.33 的三档扫描，再决定是否升到 0.35。

### 像素预放大后再做第二遍扩散

如果第一遍的 latent 布局与后续第二遍不兼容，或者你想让第二次采样从一张已经变大的像素图开始，可以把像素放大与扩散重采样串起来：

```
Load Image 或 VAE Decode 的输出 (IMAGE)
    ├─▶ Load Upscale Model → Upscale Image (using Model)（像素放大，如 ESRGAN 4x）
    ├─▶ Scale Image to Total Pixels / ImageScale（调到目标像素预算）
    ▼
VAE Encode 或 VAE Encode (Tiled) (LATENT)
    ├─▶ CLIPTextEncode（正/负）
    └─▶ KSampler（denoise 0.15–0.35 起测）─▶ VAE Decode (Tiled) ─▶ Save Image
```

这条链路比 latent 放大多了两次 VAE 往返：先解码到像素，预放大后再编码回 latent。它带来轻微的颜色/细节损失，但允许你在第二遍之前用像素工具裁剪、调色或做模型放大。官方 Z-Image-Turbo 2K 的思路就是先做像素预放大，再用中等 denoise 重采样；对其他模型可以实验同类链路，但 denoise 区间必须重新测，不能直接照搬 Z-Image-Turbo 的 0.15–0.35 数值。

第二遍前的一个常见错误是尺寸没有对齐：`Upscale Image (using Model)` 的 4x 输出可能远大于目标，例如 512×512 经 4x 变成 2048×2048。继续进第二遍采样前，用 `ImageScale` 或 `Scale Image to Total Pixels` 调到实际目标，避免在不需要的尺寸上做完整采样。

### 两遍生成的实验记录表

无论用哪个模型，至少记录以下字段；否则你无法判断变化来自 denoise、放大倍率还是模型本身：

| 字段 | 示例填写方式 |
|---|---|
| 第一遍 | 模型名、512×512、seed、steps、cfg、sampler/scheduler |
| 放大 | `LatentUpscaleBy(1.5, bislerp)` 或 `Upscale Image (using Model)(4x-ESRGAN)` + 目标尺寸 |
| 第二遍 | 同/不同模型、steps、cfg、denoise、seed、提示词 |
| 显存与耗时 | 峰值显存、总耗时、是否触发 OOM 或 tiled 回退 |
| 观察 | 100% 裁切下的纹理、五官身份、文字、接缝、伪影 |
| 结论 | 采用/放弃及原因（例如“0.45 细节够但眼角变形”） |

把记录和输出图一起保存。工作流 JSON 与图片内嵌元数据（Ch 02）能帮你回到同一组参数；记录表补上了“当时为什么选它”的决策信息。

## 8GB 显存控制

8GB 显存的关键是认清哪一步在吃显存。放大链路里同时存在像素张量、latent 张量、扩散模型、放大模型与 VAE，任何一个环节都可能触发 OOM。

| 环节 | 控制手段 | 代价与注意 |
|---|---|---|
| 目标尺寸规划 | 用 `Scale Image to Total Pixels` 或预先算好宽高；512→1024 是 4 倍像素，1024→2048 又是 4 倍 | 不要在没有基线的情况下直接 512→2048；先 1.5x 验证 |
| VAE 编解码 | 用 `VAE Encode (Tiled)` / `VAE Decode (Tiled)`（默认 `tile_size=512`、`overlap=64`） | 分块降低峰值显存但增加耗时；块太小或 overlap 不合适可能出现接缝 |
| 放大模型 | `Upscale Image (using Model)` 内部按 512 像素块、32 像素重叠处理；OOM 时把 tile 减半，低于 128 仍失败则抛出错误 | 不需要手动设 tile；大图仍需留出显存余量 |
| 两遍生成 | 一次只跑一遍；第一遍结果落盘或确认 latent 后再跑第二遍 | 第二遍的 latent 更大，不能把第一遍的峰值当作上限 |
| 模型驻留 | 关闭无关工作流、避免同时加载多套大模型；优先按 Ch 05 选低精度或更小模型 | 权重卸载/流式加载会占用系统内存，速度通常低于常驻显存 |
| 监控 | 在终端运行 `nvidia-smi` 观察显存与进程（本机无可用驱动，未实测） | 记录峰值显存、耗时、是否自动回退，才能判断瓶颈 |

关于“低显存也能跑”：ComfyUI 官方 README 声称通过异步权重流式加载等技术，可在低至 4GB 显存 + 8GB 内存的配置上运行大型开源模型，并支持量化模型。这是官方对**能力范围**的说明，不等于每种放大工作流都能在 8GB 上以可接受速度运行；实际速度与可跑分辨率取决于模型、精度、tile、驱动与系统内存，必须实测。

VAE 解码出现**黑图**时，按以下顺序排查（推断性排查项，不是官方结论）：

1. **VAE 是否配套**：SD、Flux、Qwen-Image、Z-Image 的 latent 通道与 VAE 编码不同；用错 VAE 常见结果是通道不匹配、花屏或黑图。确认加载的 VAE 与模型来自同一套文件。
2. **latent 是否损坏或尺寸极端**：检查上游是否传入了空 latent、错误通道或超出可处理范围的尺寸。
3. **是否显存不足**：在 `VAE Decode` 前后观察控制台；v0.49 的 `VAE.decode` 在普通解码 OOM 时会记录 `Warning: Ran out of memory when regular VAE decoding, retrying with tiled VAE decoding.` 并尝试分块回退（此日志为源码中的预期文本，未在本机实测）。若显式换 `VAE Decode (Tiled)` 后恢复，说明方向在显存侧。
4. **精度/数值问题**：检查模型 dtype、是否混用了不兼容的量化权重；在最小分辨率下复现，再逐步放大。

### 目标尺寸与像素量估算

在 8GB 上，先把目标尺寸换算成像素量，再决定走哪条路线。以约 1 MP 为参照：

| 尺寸 | 像素量 | 相对 512×512 | 说明 |
|---:|---:|---:|---|
| 512×512 | 262,144 | 1× | SD1.5 常用原生尺寸 |
| 768×768 | 589,824 | 2.25× | 中等放大，先测采样峰值 |
| 1024×1024 | 1,048,576 | 4× | 常见 1 MP 交付尺寸；SDXL/Flux 的原生附近 |
| 1280×1280 | 1,638,400 | 6.25× | 8GB 上第二遍采样的压力明显上升 |
| 2048×2048 | 4,194,304 | 16× | 2K 级；是否可行取决于模型、精度与是否 tiled |

这些是像素算术，不是显存占用承诺。latent 通道数、注意力实现、模型精度、batch、采样器与 VAE 都会改变实际峰值。把每次实验的尺寸、模型、精度、是否 tiled 与是否 OOM 记在同一张表里，才能形成你自己的 8GB 边界。

## 放大后的细节修复与过锐化

放大不是万能修复。官方指南明确提醒：对典型 AI 伪影（多余手指、解剖错误、错误结构、形变），不要依赖放大来修；更好的做法是先在原尺寸用图像编辑模型、传统工具修复，或重新生成。放大模型看到坏结构，只会把坏结构放大。

过锐化通常来自三种叠加：

- 同一张图连续经过多级模型放大（例如 2x → 4x → 4x）或多次 Lanczos 重采样；
- 放大后又在外部软件里加了过强的 unsharp mask / sharpening；
- 第二遍扩散的 denoise 偏高，模型补出太多高频细节，再叠加锐化。

过锐化的视觉信号包括边缘出现白/黑描边（halo）、皮肤变成塑料或砂纸、发丝变成硬线、文字边缘发糊。修正顺序是：回到较低倍率或只做一次放大，换 conservative 放大模型，降低锐化或不额外锐化，用 100% 裁切而不是缩略图判断。

如果目标风格很有辨识度（例如插画、像素画、特定笔触），优先保守放大，避免 creative 模型把风格改掉；如果原图信息确实不足、需要重建纹理，再接受 creative 模型，但要检查结构是否被改造。

## 对比与取舍

| 方案 | 会新增语义细节吗 | 主要成本 | 适合 | 主要风险 |
|---|---|---|---|---|
| 像素插值（`ImageScale` 等） | 不会 | 低 | 交付尺寸调整、预处理 | 放大后模糊、边缘软 |
| 放大模型（ESRGAN 等） | 会，但属于局部纹理重建 | 中，按 tile 分块 | 修复模糊图、生成后增强 | 伪影放大、纹理重复、与内容类型不匹配 |
| 潜空间放大 + 第二遍扩散 | 会，按模型先验重建 | 高，第二遍完整采样 | 同模型体系下的 hires fix | denoise 过高导致身份漂移；显存压力大 |
| 扩散式 2K（如 Z-Image-Turbo） | 会，受 denoise 强控制 | 中–高 | 自然场景、允许重新解释的图 | 高 denoise 引入伪影；需要正确配方的模型与提示词 |
| Tiled VAE | 不改变内容，只改变计算方式 | 中，耗时增加 | 大图编解码、显存受限 | tile/overlap 不匹配时出现块状接缝 |

选择顺序可以简化为：**先确定“要不要新增细节”；再确定“由局部放大网络新增，还是由扩散模型新增”；最后才调显存与速度**。顺序反了，就会出现“用放大模型修坏结构”或“用高 denoise 重采样把脸换掉”的典型翻车。

## 底层机制：它是怎么运行的？

**1. 潜空间与像素空间的重采样。** `LatentUpscale` / `LatentUpscaleBy` 对 latent 张量做双线性/双三次/`bislerp` 等插值，尺寸变化按 8 倍空间压缩换算；像素节点 `ImageScale` 等则在 `[B, H, W, C]` 上做同类插值。两者都只是重采样：`bislerp` 会在通道维度做球面插值，但不会凭空生成训练分布之外的语义。新细节来自第二遍扩散或超分网络。

**2. 第二遍扩散为什么能补细节。** 第一遍输出的 latent 已经包含低频结构；经 latent 放大后，结构在更大网格上被拉伸。第二遍 KSampler 在 `denoise < 1` 时按 Ch 07 的调度从较低噪声段开始：它给放大后的 latent 加入部分噪声，再逐步去噪。模型因此有空间在已有结构周围生成高频纹理，但噪声起点越低，越受原 latent 约束；起点越高，越像重新生成。这也是第二遍 denoise 必须按模型实测的原因。

**3. ESRGAN 类模型的分块执行。** `ImageUpscaleWithModel` 在 v0.49 源码中把输入图像转成 `[B, C, H, W]`，以 `tile=512`、`overlap=32` 做 `tiled_scale`；遇到 OOM 时 `tile //= 2` 重试，`tile < 128` 时抛出错误。输出 clamp 到 0–1，若输入带 alpha 则对 alpha 做双线性放大后拼回。加载端通过 spandrel 读取权重，若不是单图模型就拒绝加载。分块意味着超分网络看不到全图上下文，某些模型在块边界可能产生轻微重复或色差，增大 overlap 或换模型需要实测。

**4. Tiled VAE 的块间融合。** `VAEEncodeTiled` 与 `VAEDecodeTiled` 把大图切成带 overlap 的块，分别编码/解码后按权重拼回。`VAEDecodeTiled` 源码会把 `tile_size` 除以 VAE 的空间压缩比得到 latent 块大小，并在 `tile_size < overlap * 4` 时把 overlap 降到 `tile_size // 4`；因此不要设置过小的 tile 配过大的 overlap。普通 `VAE.decode` 在 OOM 时也会自动回退到 tiled 解码路径，但自动回退的参数由实现内部决定；要稳定复现，显式使用 tiled 节点并记录参数更可靠。

**5. 为什么放大后会出现过锐化。** 超分网络的训练目标通常鼓励高频纹理重建，而多次重采样/锐化会累积高频。当模型先验与输入内容不匹配时，网络会用重复纹理或强边缘“填补”不确定性，视觉上就是塑料感、描边与噪点。控制方法是减少链路级数、降低第二遍 denoise、换 conservative 模型，并用 100% 裁切而不是缩略图评估。

## 哪些参数需要实测

以下参数没有跨模型通用最优值，必须在你自己的图、模型与 8GB 显卡上记录并比较：

| 参数 | 为什么必须实测 | 建议的对照方法 |
|---|---|---|
| 第二遍 denoise | 决定“保结构”与“长细节”的平衡，模型之间差异很大 | 固定 seed、提示词与倍率，测 0.15 / 0.25 / 0.35 / 0.45 / 0.55 中与你的模型相关的档位 |
| 放大模型类型 | RealESRGAN、BSRGAN、SwinIR 等在不同内容上表现不同 | 同一张图跑 2–3 个模型，比较 100% 裁切下的文字、边缘与自然纹理 |
| 放大倍率与目标分辨率 | 像素面积按平方增长，模型先验在过高分辨率下可能失真 | 先 1.5x，再 2x；记录峰值显存与伪影出现点 |
| `tile_size` / `overlap` | 影响显存峰值、速度与块边界接缝 | 默认 512 / 64 起步；只在 OOM 或接缝出现时调 |
| VAE 精度/dtype | 与模型和显存相关，可能出现数值溢出或黑图 | 用匹配 VAE、先小图复现；比较普通解码与 tiled 解码 |
| `steps` 与采样器 | 第二遍的步数与步密度影响细节与耗时 | 按 Ch 07 的 `steps/denoise` 关系记录实际评估次数 |
| 锐化/后处理强度 | 容易过锐化，且与显示缩放混淆 | 只在 100% 裁切比较，保留未锐化版本 |

## 失败案例

**案例 1：放大后出现重复纹理或伪影。**
错误直觉是“放大模型能把任何图变清晰”。实际是：原图已有 AI 伪影时，放大网络会把伪影当真实结构强化；创意型模型还可能补出多余细节。修正：先在原尺寸修复结构（Ch 08 局部重绘或重新生成），再选择 conservative 放大模型；不要用更激进的锐化掩盖。

**案例 2：第二遍放大直接显存不足。**
错误直觉是“既然有 tiled VAE，采样也能自动分块”。`VAE Encode/Decode (Tiled)` 只降低 VAE 阶段的峰值；第二遍 KSampler 仍要处理完整的放大 latent。512→2048 是 16 倍像素面积，8GB 上很容易失败。修正：分阶段放大（1.5x → 检查 → 再放大），降低模型精度或换更小模型，或改用像素空间放大模型。

**案例 3：VAE 解码得到黑图。**
错误直觉是“黑图一定是模型坏了”。可能原因包括 VAE 与模型不配套、latent 通道或尺寸异常、显存不足触发异常回退、dtype/量化不兼容。修正：先换用同一模型包的 VAE，显式改用 `VAE Decode (Tiled)`，检查控制台是否有 OOM 或维度错误；在最小分辨率复现后再逐步放大。

**案例 4：放大后过锐、边缘有白边。**
错误直觉是“越锐越清晰”。多级放大、Lanczos 重采样与额外锐化叠加会产生 halo 和塑料皮肤。修正：只保留一条放大链路，必要时换保守模型或不做额外锐化；用 100% 裁切检查而不是缩略图。

**案例 5：第二遍把人物脸改掉。**
错误直觉是“denoise 越高细节越多，所以越高越好”。第二遍 denoise 过高会让模型重新解释五官与身份，即使第一遍构图很好也会漂移。修正：降低 denoise、固定 seed 与提示词、对比原图；需要严格保持身份时，放大后用局部重绘只修服装/背景，或使用 Ch 12/13 的参考条件。

**案例 6：tiled 解码出现网格状接缝。**
错误直觉是“tile 设得越小越省显存就越好”。tile 过小、overlap 不足或 VAE 本身不擅长分块时，块边界会出现色差或纹理断点。修正：回到默认 512 / 64 或适度增大 overlap；确认 `tile_size < overlap * 4` 时源码会自动缩小 overlap，不要把参数设成互相冲突的组合。

## 踩雷集锦

1. **“像素插值能修复模糊” → 插值只重采样已有像素。**
   想补细节，需要超分模型或第二遍扩散；插值只适合尺寸交付与预处理。

2. **“第二遍是重新生成，denoise 越高越好” → denoise 越高越像重画。**
   第二遍的目标是低到中等 denoise 下补细节；高 denoise 会让构图与身份漂移，先从小倍率和低 denoise 做基线。

3. **“有 tiled VAE 就能在 8GB 上跑 2K 采样” → 分块只解决 VAE 的峰值。**
   扩散采样仍处理完整 latent；要控制放大倍率、模型精度与阶段数。

4. **“放大模型越强越好，锐化越多越清晰” → 过锐化会引入 halo 与塑料感。**
   先确认放大目标（保守还是重想象），少做多级叠加，用 100% 裁切评估。

5. **“放大后再修 AI 伪影也行” → 放大只会放大错误。**
   官方指南建议先在原尺寸修复 AI 伪影；放大后局部重绘仍可补救，但成本更高。

6. **“官方说 4GB 能跑，所以 8GB 什么放大都能跑” → 能力范围与端到端体验是两回事。**
   官方 README 的流式加载说明是能力声明；实际速度、可承受分辨率与模型类型必须实测。

## 进阶：再往深一层

- **局部精修而非整图重采样**：如果只有脸部或文字需要更清晰，把第二遍或放大后的结果用 Ch 08 的 mask 路线只修局部，保留其余区域的原始像素，能减少全局身份漂移。
- **保存中间产物**：把第一遍、放大后的像素图和第二遍结果分别 `Save Image`，保留各自的 workflow 元数据（Ch 02）。排查“是哪一步引入伪影”时，中间产物比最终图更有用。
- **多模型对比要有统一尺度**：比较不同放大模型时，用同一张输入、同一裁切区域、同一显示缩放；否则高分辨率模型会因为缩小显示而显得更清晰。
- **将放大接入交付管线**：先分辨率/比例适配，再放大，再按目标平台做压缩；不要在上传后让平台再次重采样。Ch 21 会讨论模型与依赖管理，Ch 27 会把可复现工作流打包。

## 动手练习

1. 取一张 512×512 生成图，分别用 `ImageScale`（`lanczos`）、ESRGAN 模型放大、`Upscale Latent By(1.5)` + 第二遍 KSampler 各做一次。验收：写一张对比表，记录是否新增细节、是否改变身份、耗时、显存峰值（无 GPU 时写清验证计划）。
2. 做第二遍 denoise 扫描：0.25 / 0.35 / 0.45 / 0.55，固定 seed、提示词、采样器与放大倍率。验收：用 100% 裁切选出“细节明显增加但身份未漂移”的最高 denoise，并解释为什么不能直接套用别人的值。
3. 在 8GB 显卡上测试 `VAE Decode` 与 `VAE Decode (Tiled)` 处理同一张大图。验收：记录两者峰值显存、耗时、是否出现控制台回退日志与可见接缝。
4. 复现一次过锐化：对同一张图做 2x 模型放大后再做一次 2x 模型放大，并叠加一次锐化；对比只放大一次的结果。验收：指出 halo 或纹理重复出现的位置，并给出修正方案。
5. 打开官方 “Image Upscale: Z-Image-Turbo 2K” 模板，记录它的模型文件、采样器、steps、denoise 与预放大节点；用 0.15 / 0.25 / 0.33 三档做对照。验收：能说明每一档相对原图改变了什么，以及 0.35 以上为什么需要更详细的提示词。

## 本章重点整理

- 放大分四类：像素插值、放大模型、潜空间放大 + 第二遍扩散、扩散式重采样；是否“新增细节”是选型的第一分界。
- `Upscale Latent` / `Upscale Latent By` 操作 LATENT，宽高按 8 倍换算，方法集与像素节点略有不同；`Upscale Image` / `Upscale Image By` / `Scale Image to Total Pixels` 操作 IMAGE，不创造新细节。
- `Load Upscale Model` 从 `models/upscale_models` 读取模型；`Upscale Image (using Model)` 用 spandrel 加载并在内部按 512/32 分块，OOM 时自动减半 tile，要求单图模型。
- 两遍生成的关键是第二遍的 denoise 与 seed：低 denoise 保守、高 denoise 重新解释；官方 Z-Image-Turbo 2K 的参考区间是 0.15–0.25 贴近、0.25–0.35 增细节、0.35 以上易出伪影（模板 0.33）。
- tiled VAE 解决编解码显存，不解决采样显存；默认 tile 512 / overlap 64，tile_size 小于 4 倍 overlap 时 overlap 会自动缩小。
- 先修 AI 伪影再放大；过锐化来自多级放大、重采样与锐化的叠加，用 100% 裁切判断。
- 官方 4GB 流式加载是能力声明，不是所有放大工作流在 8GB 上的速度保证；目标分辨率、tile、dtype、denoise、模型选择都需要实测。

## 自我检核

- [ ] 不看笔记，能区分四种放大路线，并说出哪一种会新增语义细节吗？
- [ ] 为什么 `Upscale Latent By(2.0)` 的像素面积是原来的 4 倍，而不是 2 倍？
- [ ] `Upscale Image (using Model)` 的 tile 与 overlap 在源码里是多少？OOM 时它如何变化？
- [ ] `VAE Decode (Tiled)` 中 `tile_size` 与 `overlap` 的默认值是多少？当 `tile_size < overlap * 4` 时会发生什么？
- [ ] 第二遍 denoise 过低和过高分别会看到什么现象？你会怎样固定其他变量做扫描？
- [ ] 为什么 tiled VAE 不能保证 8GB 上一定能完成 2K 的第二遍采样？
- [ ] 放大后出现黑图时，你的排查顺序是什么？每一步用什么证据确认？
- [ ] 官方为什么说“不要依赖放大修复 AI 伪影”？这与保守/创意放大的选择有什么关系？

## 延伸阅读

- **[ComfyUI Image Upscale Workflow](https://docs.comfy.org/tutorials/basic/upscale)**
  - 读模型安装、`Load Upscale Model` 与 `Upscale Image (Using Model)` 的连接，以及文生图接放大的组合流程；能核对 4x-ESRGAN 的放置目录与官方模型选择建议。前提：已读 Ch 03 的文生图工作流。
- **[Image Upscaling Guide](https://docs.comfy.org/tutorials/utility/image-upscale)**
  - 读 Upscaling vs. Enhancement、Conservative vs. Creative、AI artifacts 与 Z-Image-Turbo 2K upscaler 小节；能理解不同内容类型该选保守还是创意放大，以及官方给出的 denoise 区间。前提：已读本章前面的路线对比。
- **[Upscale Image (using Model) - ComfyUI Built-in Node](https://docs.comfy.org/built-in-nodes/ImageUpscaleWithModel)**
  - 读节点说明与输入输出；能确认 `upscale_model`、`image` 的类型与分块防 OOM 的设计意图。前提：已读 Ch 01 的数据类型与 Ch 05 的模型加载。
- **[VAE Decode (Tiled) - ComfyUI Built-in Node](https://docs.comfy.org/built-in-nodes/VAEDecodeTiled)**
  - 读 `tile_size`、`overlap`、`temporal_size`、`temporal_overlap` 的默认值与范围，以及 tile/overlap 冲突时的处理；能把 8GB 显存控制与具体参数对应起来。前提：已读 Ch 07 的 VAE 编解码。
- **[ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks](https://arxiv.org/abs/1809.00219)**
  - 读摘要与网络结构部分；能理解超分模型为何会重建高频纹理，以及为什么它可能放大伪影而不是修复语义错误。前提：了解生成器/判别器与超分辨率的基本概念。

→ [Ch 10 LoRA：加载、强度、叠加与风格/角色权重](./10-lora-and-style-weights.md)
