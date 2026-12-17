# Ch 08 局部重绘与扩图：Mask、Inpaint 编码与边缘修复

> **目标**：能区分 `MASK` 与 `IMAGE`，熟练使用 Mask Editor 和外部 mask，看懂 `Set Latent Noise Mask`、`VAE Encode (for Inpainting)`、`InpaintModelConditioning` 三条重绘编码路径的差别，能根据普通模型、SD inpaint 模型与 Flux Fill 选择正确接法，并用 mask 膨胀/羽化、扩图节点和两轮迭代修复把边缘接缝处理到可交付。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）与 docs.comfy.org 在 2026-12-17 的页面为基线。编写环境没有可用的 NVIDIA 驱动，也没有安装 ComfyUI；所有生成效果、显存占用和耗时均为“未在本机实测，理论预期行为”。节点名、输入输出与默认值对照了 v0.49.0 `nodes.py` 与官方文档，但仍请以你当前版本的节点下拉列表为准。

## 为什么需要这个？

Ch 07 的图生图是**全局重绘**：整张图一起加噪、一起去噪。它适合保留构图换风格，但不适合“只把背景里的路人去掉”“把左眼修好”“把画布向左扩 400 像素”。如果为了改一小块就把 denoise 拉到很高，画面其他地方也会跟着漂移；如果 denoise 太低，局部又改不动。

局部重绘（Inpainting）把问题拆成两件事：**在哪里改**由 mask 说明，**改成什么**由提示词、模型和 denoise 决定。扩图（Outpainting）则是它的一个变体：先给画布补出空白区域，再把空白区域当成 mask 来重绘，让画面延伸到原边界之外。

这条路线也经历了明显的演进：

1. 早期 Stable Diffusion 的 inpainting checkpoint 用带 mask 的额外输入训练，模型能看到“被遮住的图”和“要填的洞”，因此边界过渡比普通模型更自然。官方 ComfyUI Inpainting 教程用 `512-inpainting-ema.safetensors` 与普通 SD1.5 做过对照，并指出专用 inpaint 模型的局部过渡更好。
2. 普通模型也能做局部重绘：把原图编码成 latent，再给采样器一个 `noise_mask`，只让 mask 区域参与去噪。这条路线实现成本低，适合轻量修补与快速试验。
3. Flux Fill 等新一代模型把“蒙版图 + mask + 文本条件”一起送进模型，ComfyUI 用 `InpaintModelConditioning` 这类节点组织条件；Qwen-Image 的指令式编辑另有参考图与文本编码节点，见 Ch 12。它们能做更复杂的补全、扩图和对象移除，但也更依赖显存与配套文件。

本章的重点不是背节点名，而是建立一条判断链：**mask 是否正确 → 编码路径是否匹配模型 → 边缘是否需要过渡 → 结果是否需要第二轮修复**。

## 先建立直觉

把局部重绘想成装修队进一间已经住人的房子：mask 是“施工围挡”，围挡内可以拆改，围挡外必须原样保留。围挡画得太紧，新旧墙之间会出现硬接缝；画得太松，又会把原本完好的家具一起改掉。

```
原图 IMAGE [B, H, W, 3/4] + Mask MASK [B, H, W]
        │                         │
        │                         └── 白色(1)=要重绘，黑色(0)=要保留
        ▼
[选择编码路径]
  ├─ Set Latent Noise Mask      : 原图 latent + noise_mask
  ├─ VAE Encode (for Inpainting): 遮罩区填 0.5 后编码 + noise_mask
  └─ InpaintModelConditioning   : 原图 latent + 遮罩图 latent + mask 条件
        │
        ▼
KSampler 在 mask 区域加噪/去噪（或让 inpaint 模型读取 mask 条件）
        │
        ▼
VAE Decode ──▶ 局部新内容与未遮罩区域拼成新图 ──▶ Save Image
```

先把三个概念钉住：

- **mask 的 1 与 0**：在 ComfyUI 的节点约定里，白色（值 1）表示“这里要处理”，黑色（值 0）表示“这里保留”。mask 的灰度值（0 到 1 之间）会形成软边或过渡强度。
- **inpainting**：只修改图内已有画布的一部分。
- **outpainting**：先扩大画布，再修改新增出来的区域；它通常复用 inpainting 的编码路径，只是 mask 由 `Pad Image for Outpainting` 生成。

`MASK` 与 `IMAGE` 是两种不同的数据类型，不能互相替代：

| 维度 | `IMAGE` | `MASK` |
|---|---|---|
| 张量形状 | `[B, H, W, C]`，通常是 RGB 三通道，也可能带 alpha 四通道 | `[B, H, W]`，单通道 |
| 数值含义 | 归一化后的像素颜色 | 0–1 的处理强度；1 表示重绘，0 表示保留 |
| 典型来源 | `Load Image` 的 `IMAGE` 输出、`VAE Decode` | `Load Image` 的 `MASK` 输出、`Load Image (as Mask)`、Mask Editor |
| 典型去向 | `VAE Encode`、`Save Image`、`ImageScale` | `Set Latent Noise Mask`、`VAE Encode (for Inpainting)`、`InpaintModelConditioning` |

> 注意 `Load Image` 的 alpha 规则：v0.49.0 源码中，有 alpha 通道时 `MASK = 1 - alpha`；没有 alpha 时输出 64×64 的零 mask 占位。也就是说，图片中**透明**的区域会成为 mask=1 的重绘区，而不是透明区被保留。

## Mask Editor：在 ComfyUI 里画 Mask

ComfyUI 内置了 Mask Editor，不必先到外部绘图软件做黑白蒙版。官方文档确认它在 Graph Mode 与 App Mode 都能使用。

### 三种打开方式

1. **Selection Toolbox**：选中 `Load Image` 节点，点击节点上方选择工具栏里的 mask 图标。
2. **Image Overlay**：在 gallery 模式下把鼠标移到图片预览上，点击左上角出现的 **Edit or mask image** 按钮（mask 图标）。
3. **右键菜单**：右键 `Load Image` 节点，选择 `Open in Mask Editor`。

官方 Inpainting 教程演示的保存链路是：先右键 `Save Image` 选择 `Copy(Clipspace)`，再右键 `Load Image` 选择 `Paste(Clipspace)`，然后右键 `Load Image` 选择 `Open in MaskEditor` 绘制并点击 `Save`。保存后的内容作为 `Load Image` 的 `MASK` 输出进入下游节点（未在本机实测，理论预期行为：保存后下游 mask 预览应与绘制区域一致）。

### 五种工具与图层

| 工具 | 所在图层 | 用途 |
|---|---|---|
| **Mask Pen** | Mask | 主要绘制工具；按住左键拖动，把区域画进 mask |
| **Paint Pen** | RGB (Paint) | 直接修改图片的 RGB 层，适合修图或给指令式编辑写颜色标记 |
| **Eraser** | Mask / RGB | 擦掉已画的 mask 或 paint |
| **Paint Bucket** | Mask | 按颜色相似度做区域填充；点击已遮罩区域可反向擦除，Tolerance 控制扩散范围 |
| **Color Select** | Mask | 按目标颜色选中所有相似像素，支持 Simple HSL / LAB 匹配算法 |

右侧 **Layers** 面板可以分别显示/隐藏 Mask Layer、Paint Layer 与 Base Image Layer。Mask 图层可调透明度与混合模式：`Black`、`White`、`Negative`（反向显示）。需要切换绘制目标时，点击对应图层的 **Activate Layer**。

### 顶栏、笔刷与快捷键

顶栏包含撤销/重做、左转/右转 90°、水平/垂直镜像、Invert（黑白反转）、Clear（清空）、Save（保存并关闭）、Cancel（不保存关闭）。旋转与镜像会同时作用于 mask、paint 与底图三层，这一点容易忽略。

笔刷设置（Mask Pen、Paint Pen、Eraser 激活时显示）：

| 设置 | 范围 | 含义 |
|---|---|---|
| Brush Shape | Arc / Rect | 圆形或方形笔刷 |
| Thickness | 1–250 | 笔刷直径（像素） |
| Opacity | 0–100% | 笔触透明度 |
| Hardness | 0–100% | 边缘硬度；100% 是硬边，低值会向边缘渐隐 |
| Step Size | 1–100 | 笔刷采样间距；较小更平滑，较大可能出现断点 |

常用快捷键：`Space + 拖动` 平移画布，`Ctrl + 滚轮` 缩放，`Ctrl + Z` 撤销，`Ctrl + Shift + Z` 或 `Ctrl + Y` 重做，`Alt + 右键拖动` 调整笔刷（左右改大小、上下改硬度）。Settings 里的 Mask Editor 笔刷调节项还能调灵敏度倍率与“锁定主轴”开关。改大图时先把画布放大，再画细边缘，能减少误涂。

### 外部 mask 与 `Load Image (as Mask)`

除了手绘，还可以准备一张灰度图作为 mask：

- `Load Image (as Mask)`（内部类 `LoadImageMask`）提供 `channel` 选项：`alpha`、`red`、`green`、`blue`。
- 选 `red`/`green`/`blue` 时直接取该颜色通道作为 mask；白色区域为 1，黑色区域为 0。
- 选 `alpha` 时沿用 Load Image 的 alpha 规则，输出 `1 - alpha`。

这条路径适合批量生产：外部工具可以稳定生成同一尺寸的 mask 文件，再在 ComfyUI 里读取。要保证 mask 与图像**宽高一致**；如果尺寸不同，先用 `Resize Image/Mask` 的 `MATCH_SIZE` 把两者对齐，而不是指望下游节点替你猜。

### 画 mask 前的三个检查

在把图送进采样器前，按顺序确认三件事，能省掉大半轮无效重跑：

- **对齐**：mask 与输入图的宽高、构图一致；外部 mask 先用 `Resize Image/Mask` 的 `MATCH_SIZE` 对齐，再对齐到 8 的倍数。
- **方向**：用 `Convert Mask to Image` 接到预览节点，确认白色区域正是要改的位置；如果是反的，用 `Invert Mask` 或在 Mask Editor 顶栏反转。
- **范围**：检查 mask 是否包含物体边缘、投影、接触面与相邻反光；只圈主体往往会让旧阴影留在原地。

## 三条重绘编码路径

v0.49.0 里至少有三条常用路径。它们不是新旧替代关系，而是对应不同模型能力。

| 路径 | 节点（UI 标题 / 内部类） | 输入 | 输出 | 适用模型与注意点 |
|---|---|---|---|---|
| 潜空间 noise mask | `Set Latent Noise Mask` / `SetLatentNoiseMask` | `samples`（LATENT）、`mask` | `latent`（带 `noise_mask`） | 普通 SD/SDXL 模型做快速局部重绘；原图内容仍编码在 latent 中，靠 denoise 重画 |
| Inpainting 专用编码 | `VAE Encode (for Inpainting)` / `VAEEncodeForInpaint` | `pixels`、`vae`、`mask`、`grow_mask_by`（默认 6，范围 0–64） | `latent`（`samples` + `noise_mask`） | 官方 Inpainting 教程的 SD inpaint checkpoint 路径；遮罩区先填 0.5 再编码 |
| 模型级 Mask 条件 | `InpaintModelConditioning` | `positive`、`negative`、`vae`、`pixels`、`mask`、`noise_mask`（默认 True） | `positive`、`negative`、`latent` | Flux Fill 等支持 mask 条件的模型；把遮罩图 latent 与 mask 写入 conditioning |

### 路径 A：普通模型 + `Set Latent Noise Mask`

这条路径最接近 Ch 07 的图生图，只是在 latent 上多挂了一张 mask：

```
Load Image (IMAGE, MASK)
    ├─ IMAGE ─▶ VAE Encode ─▶ LATENT ─▶ Set Latent Noise Mask ─┐
    │                                        ▲                 │
    └─ MASK ─────────────────────────────────┘                 │
Load Checkpoint (MODEL, CLIP, VAE) ─▶ CLIPTextEncode（正/负）──┼─▶ KSampler ─▶ VAE Decode ─▶ Save Image
                                                               │
                                          (MODEL, VAE 接对应节点)
```

`Set Latent Noise Mask` 不修改像素，也不把遮罩区涂灰；它复制 latent 字典并写入 `noise_mask`。在采样器里，`noise_mask` 为 1 的区域才执行去噪，0 的区域保留原 latent。因此你必须把 `denoise` 调到足以改变遮罩内容的程度：

- 去掉小物体或换局部材质：规划起点 `denoise 0.6–0.9`；
- 局部轻修、修小瑕疵：规划起点 `denoise 0.3–0.5`；
- 以上都不是官方保证值，必须用固定 seed 做扫描，并观察遮罩外是否被波及。

这条路径的局限是：普通模型没有专门学过“masked image + mask”的条件输入，模型仍可能从原图 latent 读出旧物体，导致替换不彻底或边界不干净。要更自然，优先使用 inpaint 模型或 Flux Fill。

### 路径 B：SD inpaint 模型 + `VAE Encode (for Inpainting)`

官方 Inpainting 教程使用 `512-inpainting-ema.safetensors`（来自 `Comfy-Org/stable_diffusion_2.1_repackaged`，放进 `ComfyUI/models/checkpoints`），并把它与普通 SD1.5 模型对照。核心接法是：

```
Load Checkpoint (512-inpainting-ema → MODEL, CLIP, VAE)
Load Image (IMAGE, MASK)
    IMAGE + MASK + VAE ─▶ VAE Encode (for Inpainting) [grow_mask_by=6] ─▶ LATENT(noise_mask)
CLIPTextEncode（正/负）──────────────────────────────────────────────────▶ KSampler ─▶ VAE Decode
```

`VAE Encode (for Inpainting)` 的关键行为（来自 v0.49.0 `nodes.py`）：

1. 按 VAE 的空间压缩比把宽高裁到倍数；
2. 把 mask 双线性缩放到图像尺寸；
3. 用 `grow_mask_by` 指定的方形卷积核向外膨胀 mask，并截断到 0–1；
4. 把 mask 为 1 的像素值改为 0.5（中灰），再交给 VAE 编码；
5. 输出 `samples`（编码后的 latent）与 `noise_mask`（膨胀后的二值 mask）。

因为遮罩区在编码前已经被中灰替换，模型不会直接从 latent 里读到被遮住的旧物体；`noise_mask` 又让遮罩外的 latent 保持不动。规划起点是 `denoise = 1.0`，让遮罩区域走完整重绘；如果只想轻微修补，再降低 denoise 并实测。`grow_mask_by` 默认 6，它提供额外的过渡带，但也会让改动范围略微外扩；不要和后面的 `Grow Mask` 盲目叠加到很大。

普通 SD1.5 模型也能接这条路径，但官方教程的对照图显示专用 inpaint 模型的边界更自然。要复现该效果，checkpoint 与 VAE 必须来自同一个模型包。

### 路径 C：Flux Fill 等模型 + `InpaintModelConditioning`

Flux Fill 不是 SD checkpoint 的接法，而是拆分式加载：`flux1-fill-dev.safetensors` 放 `models/diffusion_models`，`clip_l.safetensors` 与 `t5xxl_fp16.safetensors` 放 `models/text_encoders`，`ae.safetensors` 放 `models/vae`。官方 Flux Fill 模板的核心链路如下（节点名与 v0.49.0 模板 JSON 对照过）：

```
Load Image (IMAGE, MASK)
    ├─ IMAGE ───────────────────────────────▶ pixels
    └─ MASK  ───────────────────────────────▶ mask
UNETLoader (flux1-fill-dev) ─▶ DifferentialDiffusion ─▶ MODEL
DualCLIPLoader (clip_l, t5xxl_fp16, type=flux) ─▶ CLIPTextEncode ─┬─▶ FluxGuidance (30) ─▶ positive
                                                                  └─▶ ConditioningZeroOut ─▶ negative
VAELoader (ae) ─▶ VAE
InpaintModelConditioning (positive, negative, vae, pixels, mask, noise_mask=True)
    └─ positive, negative, latent ─▶ KSampler (20 steps, cfg 1, euler, normal, denoise 1.0) ─▶ VAE Decode
```

官方 inpaint 模板使用 `InpaintModelConditioning` 的 `noise_mask=True`，扩图模板使用 `False`。节点说明明确提示：这个开关“might improve results or completely break things depending on the model”，所以不要把某一个模板的值当成所有模型的定律。`DifferentialDiffusion` 是 Flux Fill 官方模板的一部分，复现模板时保留即可。

`InpaintModelConditioning` 的 `noise_mask` 控制的是**采样时是否用 noise mask 限制区域**；无论开关如何，节点都会把遮罩图 latent 与 mask 写入 positive/negative 条件，让模型自己读取。这与 `Set Latent Noise Mask` 只写 `noise_mask` 的做法不同。

### 专用 inpaint 模型和普通模型差在哪？

- **训练目标不同**：普通文生图模型只学“从噪声恢复图像”；inpaint 模型额外学“根据保留区域和遮罩补全缺失区域”。官方教程的对照表明，同样的 mask 与提示词，专用 inpaint 模型的接缝更自然。
- **额外条件不同**：SD inpaint 模型依赖 masked image / mask 这类额外输入；Flux Fill 在 v0.49 的 `model_base.py` 中通过 `concat_latent_image` 与 `concat_mask` 接收额外通道。模型架构不匹配时，节点不会自动把它变成 inpaint 模型。
- **配套文件不同**：SD inpaint 常用单 checkpoint；Flux Fill 常用 diffusion model + 两个文本编码器 + VAE。跨家族混用通常会报维度或键名错误，或者得到黑图/噪声。
- **显存不同**：Flux Fill 属于大型拆分模型，8GB 上需要按 Ch 05 的精度取舍与内存管理策略处理；SD inpaint checkpoint 在 8GB 上更容易起步。

## 边缘控制：膨胀、羽化与模糊

mask 的边缘不是越干净越好，也不是越软越好。太硬会出现一条“贴上去”的接缝；太软会让模型把原图信息渗透进新内容，导致重影、颜色脏或改动范围失控。v0.49.0 提供了一组可组合的 mask 处理节点：

| 节点（UI 标题 / 内部类） | 关键输入 | 作用 |
|---|---|---|
| Grow Mask / `GrowMask` | `mask`、`expand`、`tapered_corners` | `expand` 为正时向外扩张，为负时向内收缩；`tapered_corners` 让角部过渡更圆滑 |
| Feather Mask / `FeatherMask` | `mask`、`left`、`top`、`right`、`bottom` | 从四边向内做羽化，把边缘变成渐变 |
| Blur Image/Mask / `ImageBlur` | `image`（IMAGE 或 MASK）、`blur_radius`、`sigma` | 对图片或 mask 做高斯模糊，软化边界 |
| Invert Mask / `InvertMask` | `mask` | 黑变白、白变黑；用来修正反相 |
| Threshold Mask / `ThresholdMask` | `mask`、`value`（默认 0.5） | 把灰度 mask 二值化 |
| Combine Masks / `MaskComposite` | `destination`、`source`、`x`、`y`、`operation` | 按偏移与布尔/算术操作合并两张 mask |
| Resize Image/Mask / `ResizeImageMaskNode` | `input`、`resize_type` 等 | 把 mask 与图像对齐；`MATCH_SIZE` 匹配另一输入，`SCALE_TO_MULTIPLE` / `STRETCH_TO_MULTIPLE` 对齐到 8 等倍数 |

组合顺序建议是：**先修正方向与尺寸 → 再膨胀/收缩 → 最后羽化或模糊**。如果先羽化再大幅膨胀，原本的柔和过渡会被推远；如果先二值化再羽化，边缘会更可预测。

几个实际影响：

- **膨胀**给模型更多上下文，常用于遮住物体边缘的阴影、高光、与背景相接的发丝；代价是原本正确的区域也被重画。先试 `expand = 4–16` 像素（规划起点），再看 100% 局部截图。
- **羽化**让新旧区域在 mask 边界平滑混合；但 latent 的空间分辨率通常只有像素的 1/8，1–2 像素的细羽化在编码后可能被压平。想要可见的软边，羽化宽度需要覆盖多个 latent 像素，具体值必须实测。
- **模糊**直接作用在 mask 或图像像素上，`blur_radius` 与 `sigma` 同时决定扩散范围；把 mask 模糊得太宽会让“保留区”也带上重绘强度。
- `FeatherMask` 只从四边处理；如果要让遮罩内部每个孔洞都柔和过渡，`ImageBlur` 更通用。
- `MaskComposite` 的 `operation` 可选集合以当前节点的下拉列表为准（节点文档只给出 add、subtract 与逻辑操作等类别）；用 `InvertMask` 可以快速做补集。

## 扩图：Pad Image for Outpainting

官方 Outpainting 教程指出，扩图与 inpainting 本质相同，只是用不同节点生成 mask。核心节点是 `Pad Image for Outpainting`（内部类 `ImagePadForOutpaint`）：

| 参数 | v0.49.0 默认/范围 | 含义 |
|---|---|---|
| `left` / `top` / `right` / `bottom` | 默认 0，step 8 | 四个方向新增多少像素 |
| `feathering` | 默认 40，0 起 | 在原图与新画布交界处向原图内部做渐变过渡的宽度（像素） |
| 输出 `IMAGE` | — | 扩大后的画布，新增区域在源码中填充为 0.5 中灰 |
| 输出 `MASK` | — | 新增区域为 1，原图区域为 0；羽化会把原图边缘的一小条也变为 0–1 渐变 |

源码里的羽化有一个边界条件：只有 `feathering > 0` 且 `feathering * 2 < 原图高`、`feathering * 2 < 原图宽` 时才生效；原图太小或羽化值太大时，羽化会被跳过。羽化值越大，mask 从 0 变到 1 的过渡越宽，模型对原图边缘的改动范围也越大。

扩图工作流与 inpainting 共用后半段：

```
Load Image ─▶ Pad Image for Outpainting (left/top/right/bottom, feathering)
                    ├─ IMAGE ─▶ InpaintModelConditioning.pixels 或 VAE Encode (for Inpainting).pixels
                    └─ MASK  ─▶ InpaintModelConditioning.mask   或 VAE Encode (for Inpainting).mask
                                        │
                                    KSampler ─▶ VAE Decode ─▶ Save Image
```

官方 Flux Fill 扩图模板里，`Pad Image for Outpainting` 的控件值是 `[400, 0, 400, 400, 24]`，按节点顺序对应 `left=400, top=0, right=400, bottom=400, feathering=24`；它接到 `InpaintModelConditioning` 时使用 `noise_mask=False`。阅读模板时先确认控件顺序，再套用到自己的画布尺寸。

官方 SD Outpainting 教程则使用 `512-inpainting-ema.safetensors` 加同一个 `Pad Image for Outpainting`，这再次说明扩图不是新的模型能力，而是“补画布 + 生成 mask + 走 inpaint 路径”。

v0.49.0 文档里还有一个较新的 `Pad Image`（内部类 `PadImageNode`）节点：支持 `padding_type`（`pad dimensions` / `pad by multiplier` / `pad to multiple`）、`padding_style`（`color` / `mirror image`）与 `feathering`，但**只输出 IMAGE**，不输出 MASK。它适合准备尺寸或做镜像延展底图；要让下游自动得到扩图 mask，使用 `Pad Image for Outpainting` 更直接。

扩图时还要控制画布膨胀带来的显存增长：从 512×512 左右各扩 400 像素，宽度变成 1312，像素量约为原来的 2.56 倍。8GB 上建议先扩一侧或较小步长，确认单次能跑通后再扩大；不要把“一次扩到 4K”当作常规工作流。

## 两张图迭代修复流程

实际工作中，扩图或重绘一次就完美的概率不高。更可靠的做法是把任务拆成两轮：第一轮建立大结构，第二轮只修交界处或残余瑕疵。下面以“把一张 512×512 人像向右、向下扩出空间”为例；参数是规划起点，不是官方保证值。

```
Pass 1（扩图）:
Load Image ─▶ Pad Image for Outpainting (left=0, top=0, right=384, bottom=256, feathering=24)
          ─▶ InpaintModelConditioning / VAE Encode (for Inpainting) ─▶ KSampler ─▶ VAE Decode
          ─▶ Save Image (extended_v1.png)

Pass 2（接缝修复）:
Load Image (extended_v1.png) ─▶ Mask Editor：沿新旧交界画一条窄带
          ─▶ VAE Encode (for Inpainting) 或 InpaintModelConditioning
          ─▶ KSampler（较低 denoise 或完整 inpaint 调度）─▶ VAE Decode ─▶ Save Image
```

| 阶段 | 目标 | mask 画法 | 模型/编码 | 规划起点参数 | 验收 |
|---|---|---|---|---|---|
| Pass 1 | 把画布扩出来，生成大致背景 | `Pad Image for Outpainting` 自动生成 | Flux Fill + `InpaintModelConditioning`，或 SD inpaint + `VAE Encode (for Inpainting)` | 提示词写清新区域的光线、材质、景深；固定 seed | 新区域与原图风格、透视、光照方向一致 |
| Pass 2 | 只修接缝、阴影或残余物体 | 在 Pass 1 输出上沿接缝画 16–48 px 窄带，可用 `Grow Mask` 稍扩 | 同一模型；优先用 inpaint 模型 | 较低 denoise（例如 0.35–0.55）或 inpaint 路径的局部重绘；`grow_mask_by` 6–12；固定 seed | 100% 视图下看不到直线接缝、色带或重复纹理 |

第二轮也可以直接修“光照不一致”：如果新区域太亮，提示词补充“same soft window light from camera-left, matching shadows”，并把 mask 画到原图与新区域的交界及阴影落点上，让模型同时看到两侧信息。单独改新区域、mask 不碰原图边缘，模型很难把两侧的光照接上。

两次之间不要只看缩略图。把两版图放到同一个 `Load Image`/`Save Image` 对照，或解码后用 `Image Composite Masked` 把新区域叠回原图，在 100% 视图检查边缘。`Image Composite Masked` 接收 `destination`、`source`、`x`、`y`、`resize_source` 与可选 `mask`，适合把修复好的局部精确贴回保留区。

## 失败案例

**案例 1：mask 反相，改的是背景而不是对象。**
错误直觉是“画出来的地方就是要改的，所以保存就对了”，但外部灰度图、alpha 通道与 `Invert Mask` 可能让 0/1 颠倒；`Load Image` 的 alpha 还会做 `1 - alpha`。正确认识：先在图上预览 `MASK`，确认白色区域正是目标。可用 `Invert Mask` 反转，或在 Mask Editor 顶栏点 Invert；如果用的是透明 PNG，记住透明区才会变成 mask=1。

**案例 2：mask 尺寸与原图不匹配。**
错误直觉是“节点会自动缩放，没问题”。`VAE Encode (for Inpainting)` 与 `InpaintModelConditioning` 确实会把 mask 双线性缩放到图像尺寸，但如果 mask 原本是另一张图的构图，缩放只会得到错位区域。正确认识：mask 必须与图像同构图；用 `Resize Image/Mask` 的 `MATCH_SIZE` 或从同一张图生成。不要用缩放来掩盖对齐错误。

**案例 3：缺少 inpaint 模型，却期待专用模型的边界。**
错误直觉是“所有模型接上 mask 都一样”。普通 SD1.5 配 `Set Latent Noise Mask` 或 `VAE Encode (for Inpainting)` 可以跑，但官方教程的对照图显示专用 inpaint 模型过渡更自然；Flux Fill 则需要 `flux1-fill-dev` 与 `InpaintModelConditioning` 的完整配套。正确认识：先确认模型是否支持该条件路径，再调 mask 与 denoise；用普通文生图模型配 `InpaintModelConditioning` 不会自动获得 inpaint 能力。

**案例 4：边缘接缝明显。**
错误直觉是“接缝是模型不行”。常见原因是 mask 画得太紧、没有覆盖交界阴影、mask 边缘是硬切、denoise 太低导致新区域没融合、或太高导致原图区域也漂移。正确认识：先把 mask 外扩 4–16 px 并适度羽化，确保提示词描述两侧共同的光照与材质，再用第二轮低 denoise 修接缝。

**案例 5：光照/阴影不一致。**
错误直觉是“把物体换掉就行，影子会自动跟着走”。如果 mask 只包住物体、不包含投影与地面反光，模型会保留旧影子，新物体看起来像贴上去的。正确认识：把影子、接触面、相邻反光一起画进 mask；提示词补充光源方向与色温；必要时第二轮扩大 mask 修投影。

**案例 6：一次扩图太大导致 OOM 或画面失控。**
错误直觉是“扩得越多，一次完成越省事”。画布面积随四边 padding 叠加，显存与采样时间一起上升，模型还要在更大的空区域里维持一致性。正确认识：分方向、分轮次扩图；每轮检查一次构图与光照，再决定下一轮扩多少。

## 底层机制：它是怎么运行的？

**1. mask 在采样器里是“保留/替换的混合系数”。** `Set Latent Noise Mask` 把 mask 写入 latent 的 `noise_mask`；采样器在每一步用 `denoise_mask` 对“去噪结果”和“原 latent”做线性混合。v0.49.0 `comfy/samplers.py` 的 `CFGGuider.__call__` 中有这样的路径（节选）：

```python
# comfy/samplers.py，CFGGuider.__call__（节选）
if denoise_mask is not None:
    latent_mask = 1. - denoise_mask
    x = x * denoise_mask + self.inner_model.inner_model.scale_latent_inpaint(
        x=x, sigma=sigma, noise=self.noise, latent_image=self.latent_image,
        denoise_mask=denoise_mask) * latent_mask
...
if denoise_mask is not None:
    out = out * denoise_mask + self.latent_image * latent_mask
```

所以 mask 为 1 的位置接受去噪后的 `out`，为 0 的位置回到原 `latent_image`。mask 会被缩放到 latent 分辨率，边缘过渡因此受 8 倍空间压缩影响。

**2. `VAE Encode (for Inpainting)` 先把遮罩区涂成中灰。** 源码先按 VAE 压缩比裁掉多余像素，把 mask 缩放到图像尺寸，再用 `grow_mask_by × grow_mask_by` 的全 1 卷积核膨胀，最后把 mask=1 的像素改为 0.5 后调用 `vae.encode(pixels)`，并返回 `noise_mask`。这样做有两个效果：模型在 latent 里看不到被遮住的旧内容，减少“旧物体残留”；同时 `noise_mask` 又保护了未遮罩区域不被改动。

**3. `InpaintModelConditioning` 把“原图”和“遮罩图”分开传。** 源码生成两份 latent：一份来自原图（作为输出 `samples`），一份来自被 0.5 涂掉遮罩区的图（作为 `concat_latent_image`）；再按 `noise_mask` 参数决定是否同时写入 `noise_mask`。positive 与 negative 条件都会附加 `concat_latent_image` 与 `concat_mask`。在模型侧，`BaseModel.concat_cond` 会把 `concat_mask` / `noise_mask` 与 `concat_latent_image` 拼成额外通道，供支持 inpaint 条件的模型读取；例如 Flux 的 `concat_cond` 会把遮罩图 latent 拼进输入，并在模型具有额外 inpainting 通道时拼接下采样后的 mask。这就是 Flux Fill 能同时看到“保留了什么”和“要填哪里”的原因。

**4. 扩图节点的 mask 是内外翻转的。** `ImagePadForOutpaint` 在新增区域填 0.5 中灰，把 mask 默认设为 1（表示新增区域要重绘），原图区域设 0（保留）；`feathering` 会在原图内侧靠近边界的位置写出一段二次曲线过渡，让模型把边界当作渐变带处理。若 feathering 超过原图尺寸的一半，源码会跳过羽化，直接给硬边。

**5. 为什么专用模型更自然。** mask 条件把“洞”的位置作为显式输入送进网络，而不是只靠 `noise_mask` 在原 latent 上做混合。网络因此能在训练中学习到洞边缘、阴影、纹理延续与物体遮挡关系。普通模型没有这套训练信号，它的成功更多依赖 denoise 和提示词，所以边界质量波动更大。

## 对比与取舍

| 需求 | 首选路径 | 为什么 | 主要代价 |
|---|---|---|---|
| 快速修小瑕疵、8GB 起步 | 普通模型 + `Set Latent Noise Mask` | 无需额外 inpaint 模型，节点少 | 边界与旧物体残留可能更明显，需要更仔细地调 mask 与 denoise |
| 用 SD inpaint checkpoint | `VAE Encode (for Inpainting)` | 官方 Inpainting 教程路径，遮罩区在编码前被中灰替换 | 需要匹配模型的 checkpoint/VAE；`grow_mask_by` 会扩大修改范围 |
| 用 Flux Fill 等条件式 inpaint 模型 | `InpaintModelConditioning` | 模型同时读取原图 latent、遮罩图 latent 与 mask，复杂补全更强 | 拆分模型文件多、显存要求高，`noise_mask` 需按模型实测 |
| 扩图 | `Pad Image for Outpainting` + 任一 inpaint 路径 | 自动生成“新增区为 1”的 mask，和 inpainting 共用后半段 | 画布面积与显存上升；需要控制 feathering 与扩图方向 |
| 外部批量 mask | `Load Image (as Mask)` + 对齐节点 | mask 可脚本化、可版本管理 | 必须保证尺寸、通道与黑白方向一致 |
| 只在像素层面精确贴合 | `Image Composite Masked` / 像素复合 | 可保留未修改区域的原始像素，避免二次 VAE 损失 | 不能替代生成；边界仍要做好羽化 |

## 踩雷集锦

1. **“mask 白色是保留，黑色是修改” → 在 ComfyUI 里相反，白色=1=修改。**
   先预览 mask 再跑；外部 PNG 的 alpha 还会被 `1 - alpha` 反转，透明区才是修改区。

2. **“普通模型也能接 inpaint 模型的条件，结果应该一样” → 模型架构与训练目标不匹配时，节点不会变魔术。**
   SD inpaint checkpoint、Flux Fill、普通 SD1.5 各有自己的输入约定；按官方模板或教程选择对应路径。

3. **“mask 越硬越准确” → 硬边更容易留下接缝。**
   先用小 `Grow Mask` 覆盖交界与阴影，再做适度羽化/模糊；同时注意 latent 1/8 分辨率会吃掉过细的羽化。

4. **“`grow_mask_by` 和 `Feather Mask` 可以随便拉大” → 过渡带也是改动区。**
   膨胀过大会改动原本正确的区域；羽化过宽会让旧内容渗进新内容，产生重影或色脏。每次只改一个参数并做 100% 局部对比。

5. **“`InpaintModelConditioning` 的 `noise_mask` 一定要开/一定要关” → 它依赖模型。**
   节点说明明确写了可能改善也可能破坏结果；官方 Flux Fill 的 inpaint 模板用 `True`、outpaint 模板用 `False`，按你的模型实测。

6. **“扩图后边缘接缝是模型问题” → 先检查 mask 覆盖和光照描述。**
   如果 mask 没有覆盖原图边界，或者提示词没有延续原图光源方向，模型没有足够信息把两边接上；用第二轮窄带修复。

## 进阶：再往深一层

- **像素级回贴**：生成后不一定让 VAE Decode 的输出整张覆盖原图。可以保留原图、用 `Image Composite Masked` 按 mask 贴回修改区，减少未修改区域的 VAE 往返色偏。贴回时注意 mask 的尺寸、坐标与羽化。
- **调试 mask**：用 `Convert Mask to Image`（`MaskToImage`）把 mask 变成 IMAGE 接到 Preview/Save，和 `Convert Image to Mask`（`ImageToMask`）配合检查通道。mask 有问题时，先修 mask，再谈模型。
- **先粗后细**：大面积替换先在较低分辨率或较宽 mask 下完成结构，再放大到目标尺寸后用窄 mask 修边缘（Ch 09）。这比一步到位地要求模型同时处理大结构和微纹理更稳定。
- **指令式编辑的边界**：Qwen-Image 等模型支持用 Mask Editor 的 Paint Pen 在图上做 RGB 标记来做编辑指令，这属于 Ch 12 的“参考图条件与指令式编辑”范畴。本章的 Mask Pen/`noise_mask` 路线仍是局部重绘的基础。
- **和 ControlNet 的分工**：mask 决定“改哪里”，ControlNet（Ch 11）决定“新结构长什么样”。需要严格保持人物姿势或在扩图中延续建筑透视时，可组合使用。

## 动手练习

1. 用一张 512×512 图片，在 Mask Editor 里只圈出一个小物体，分别用 `Set Latent Noise Mask`（denoise 0.4 / 0.7）和 `VAE Encode (for Inpainting)`（denoise 1.0）各跑一次。验收：记录两组的物体去除程度、遮罩外是否变化、边界是否自然，并解释差异来自哪里。
2. 对同一个 mask 依次做 `expand=0`、`expand=12`、`expand=12 + Feather 16`、`expand=12 + Blur mask`。验收：保存 100% 局部对比图，指出哪一组开始出现光晕或重影，并说明原因。
3. 用 `Pad Image for Outpainting` 向右扩 256 像素，`feathering` 分别取 0、24、64；比较接缝。验收：能指出羽化在源码中影响的是原图哪一侧的 mask，以及为什么羽化过大时修改范围会扩大。
4. 复现一次两轮流程：第一轮扩图，第二轮用 Mask Editor 沿接缝画窄带，固定 seed 做局部修复。验收：交付 `extended_v1`、`extended_v2`、最终图；写下第二轮使用的模型、mask 范围、denoise、`grow_mask_by` 与你的验收结论。
5. 造一个失败案例：把 mask 用 `Invert Mask` 反转后运行一次。验收：说明画面中真正被改的是哪一块，并给出在 Mask Editor 或节点链中修正它的两种方法。

## 本章重点整理

- `MASK` 是 `[B, H, W]` 单通道强度图，`IMAGE` 是带通道的像素图；ComfyUI 中 mask=1（白）表示重绘，0（黑）表示保留。`Load Image` 的 alpha 会转成 `1 - alpha`。
- Mask Editor 提供五种工具（Mask Pen、Paint Pen、Eraser、Paint Bucket、Color Select）、三层（Mask/Paint/Base）、顶栏反转/旋转/镜像/清空/保存，以及可调粗细、透明度、硬度、间距的笔刷。
- 三条编码路径：`Set Latent Noise Mask` 写 `noise_mask`；`VAE Encode (for Inpainting)` 在编码前把遮罩区填 0.5 并膨胀 mask；`InpaintModelConditioning` 把原图 latent、遮罩图 latent 与 mask 条件一起送给模型。
- 专用 inpaint 模型与普通模型的差异在训练目标和额外条件输入，不在节点名称。官方教程的 SD inpaint 模型与 Flux Fill 模板都体现了这一点。
- 边缘质量由 mask 覆盖、膨胀/羽化、denoise、模型能力共同决定；过硬的边界容易接缝，过软的边界容易重影。
- `Pad Image for Outpainting` 自动生成“新增区为 1、原图区为 0”的 mask 与 0.5 中灰画布，是扩图与 inpainting 的桥；新 `Pad Image` 节点只输出 IMAGE，适合做底图或尺寸准备。
- 两轮迭代修复通常比一次生成更可靠：第一轮定大结构，第二轮用窄 mask 修接缝、阴影与残留物。

## 自我检核

- [ ] 不看笔记，能画出三条重绘路径的节点链，并说出它们各自把 mask 放在哪里吗？
- [ ] 为什么 `Load Image` 的透明 PNG 会让透明区域变成重绘区？这个行为发生在哪段源码逻辑里？
- [ ] `VAE Encode (for Inpainting)` 把遮罩区像素改成 0.5 的目的是什么？如果去掉这一步，模型会看到什么？
- [ ] `InpaintModelConditioning` 的 `noise_mask` 与 `Set Latent Noise Mask` 的 `noise_mask` 作用范围有什么不同？
- [ ] 官方 Flux Fill 的 inpaint 与 outpaint 模板在 `noise_mask` 上分别取什么值？为什么不能直接互换？
- [ ] 原图 512×512，`feathering=300` 时 `Pad Image for Outpainting` 会发生什么？从源码条件解释。
- [ ] 接缝明显时，你会按什么顺序检查：mask 覆盖、羽化、denoise、模型类型、提示词光照？
- [ ] 为什么在 8GB 上“一次扩到 4K”不是好策略？请给出一个分轮次方案。

## 延伸阅读

- **[ComfyUI Inpainting Workflow](https://docs.comfy.org/tutorials/basic/inpaint)**
  - 读模型准备、Mask Editor 操作与 `VAE Encode (for Inpainting)` 参数表；能核对官方如何对比 inpaint 模型与普通模型，以及 `grow_mask_by` 的用途。前提：已读 Ch 07 的 VAE 编解码与 denoise。
- **[ComfyUI Outpainting Workflow](https://docs.comfy.org/tutorials/basic/outpaint)**
  - 读 `Pad Image for Outpainting` 的参数与输入输出说明；能把扩图理解为“自动生成 mask 的 inpainting”。前提：已读本章前面的 mask 与三条编码路径。
- **[ComfyUI Mask Editor](https://docs.comfy.org/interface/maskeditor)**
  - 读 How to Open、Tools、TopBar Actions、Layers、Brush Settings 与 Shortcuts；能完整复现 mask 绘制、反转、镜像与保存流程。前提：已安装并打开 ComfyUI v0.49 左右的版本。
- **[FLUX.1 Fill dev in ComfyUI](https://docs.comfy.org/tutorials/flux/flux-1-fill-dev)**
  - 读模型文件放置、inpaint 与 outpaint 两个模板的节点连接；能核对 `InpaintModelConditioning`、`DifferentialDiffusion`、`FluxGuidance` 与 `ConditioningZeroOut` 的实际接法。前提：已读 Ch 05 的拆分式模型加载。
- **[InpaintModelConditioning - ComfyUI Built-in Node](https://docs.comfy.org/built-in-nodes/InpaintModelConditioning)**
  - 读 Inputs/Outputs 与节点说明；能确认 positive/negative/latent 三个输出分别接到采样器的哪个输入。前提：知道 `CONDITIONING` 与 `LATENT` 的数据类型。

→ [Ch 09 放大与细节修复：两遍生成、模型放大与显存控制](./09-upscaling-and-detail.md)
