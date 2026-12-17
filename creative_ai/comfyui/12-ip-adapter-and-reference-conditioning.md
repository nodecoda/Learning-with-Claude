# Ch 12 参考图条件：IP-Adapter、FaceID 与指令式编辑

> **目标**：分清 IP-Adapter、IP-Adapter-FaceID 与原生参考图/指令式编辑模型的边界，理解身份、风格、构图各自能被保留到什么程度，会调参考图权重、起止范围与组合方式，并知道何时该用 IP-Adapter、何时用指令编辑、何时用 LoRA。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15）、docs.comfy.org 截至 2026-12-17 的教程与内置节点文档，以及社区节点包 `cubiq/ComfyUI_IPAdapter_plus` 的 GitHub README/源码为基线。本章编写环境没有安装 ComfyUI；所有节点运行结果、显存与效果描述均为“未在本机实测，理论预期行为”，并给出验证方法。

## 为什么需要这个？

提示词擅长描述“一个短发女性站在雨夜街头”，但不擅长精确指定“这张脸、这件外套、这种笔触”。上一章的 LoRA 通过学习权重来记住风格或角色，代价是需要训练或下载对应文件，并且绑定特定底模；ControlNet 能控制姿态和轮廓，但控制图本身不携带“这是谁”或“这是什么画风”的完整外观信息。

参考图条件（reference conditioning）走另一条路：直接给模型看一张或多张参考图，让它在生成时参考图中的主体、脸、风格或构图。它不需要你训练新权重，换一张参考图就能切换目标。代价是参考图条件通常更“软”：它把外观作为提示注入，不能像逐像素复制那样保证身份完全一致，也容易和文字提示词争夺控制权。

这一领域有三条经常被混在一起的技术路线：

1. **IP-Adapter**：社区节点包 `ComfyUI_IPAdapter_plus` 实现的图像提示适配器，基于 Ye 等人 2023 年的论文 *IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models*。它用 CLIP Vision 编码参考图，通过适配器把图像特征注入扩散模型。
2. **IP-Adapter-FaceID**：同一节点包里的 FaceID 系列，结合 InsightFace 人脸嵌入与对应 LoRA，重点保留人脸身份。
3. **原生参考图条件与指令式编辑模型**：ComfyUI 核心支持的 `ReferenceLatent` / `ReferenceMultiLatent` 等参考 latent 节点，以及 FLUX.1 Kontext Dev、Qwen-Image-Edit 这类把“参考图 + 自然语言指令”一起输入的多模态编辑模型。

**官方提及情况要说清楚。** 截至 2026-12-17，docs.comfy.org 的官方教程索引中没有独立的 IP-Adapter 教程；ComfyUI 核心内置的是 CLIP Vision 加载/编码、`StyleModelApply` 以及参考 latent 等原生节点。`ComfyUI_IPAdapter_plus` 是社区节点包，其 README 在 2025-04-14 标注作者已把仓库设为“维护模式（maintenance only）”，不计划持续开发，但可能合并关键修复。它不是 ComfyUI 核心的一部分；在 v0.49 上使用前，先确认节点包版本能正常加载，并准备好在节点报错时用 `--disable-all-custom-nodes` 隔离（Ch 22 会讲排错）。Flux Kontext 与 Qwen-Image-Edit 则有官方教程和内置节点文档。

## 先建立直觉

不同工具保留的东西不同。先看一张总图：

```
参考图（一张或多张）
   │
   ├─[IP-Adapter]───→ CLIP Vision 编码 → 适配器 → 注入扩散模型（主体/风格）
   ├─[FaceID]───────→ InsightFace 人脸嵌入 + CLIP 图像嵌入 + 配对 LoRA（身份）
   ├─[指令编辑模型]─→ 参考图 + 文字指令 → 编辑模型（保留/修改指定内容）
   └─[参考 latent]──→ VAE 编码参考图 → 附加到条件（模型支持的参考条件）
                                  │
                                  ▼
                          提示词仍然同时生效
```

可以把参考图条件理解为“给模型看样片”，而不是“把样片贴到画布上”。模型会从样片里提取它学过的特征，再结合提示词重新生成；因此：

- 参考图能影响**它被训练去提取的维度**；
- 它**不会**逐像素复制参考图，也**不会**自动理解“只保留脸，其他全部换掉”这种精确分工；
- 参考图与提示词是共同条件，权重过高时参考图会压过提示词，权重过低时提示词会接管。

先定义本章反复出现的几个词：

- **身份（identity）**：脸部结构、五官比例、肤色、发型等让人认出“是同一个人”的特征。
- **风格（style）**：笔触、渲染方式、色彩倾向、材质、光照气质。
- **构图（composition）**：主体位置、姿态、镜头景别、背景布局与空间关系。
- **参考图权重（weight）**：参考图条件在去噪过程中的相对影响力；不同节点范围不同。
- **指令式编辑（instruction editing）**：输入参考图和一段自然语言指令，让模型在保留原图大部分内容的前提下做指定修改。

> 如果你还不熟悉 `CONDITIONING`、`MODEL` 与潜变量，先回看 [Ch 01 节点图心智模型](./01-node-graph-mental-model.md) 与 [Ch 07 图生图与重绘强度](./07-image-to-image-and-denoise.md)。

## 三条路线分别是什么

### 1. IP-Adapter（社区节点包）

`ComfyUI_IPAdapter_plus` 的 README 把 IP-Adapter 描述为“非常强的图生图条件模型”：参考图的主体，甚至只是风格，都可以迁移到生成结果里；它自称“像一张图的 LoRA”。论文 `IP-Adapter` 的核心是**解耦交叉注意力（decoupled cross-attention）**：把文本特征和图像特征的交叉注意力层分开，使图像提示可以与文本提示共存；论文报告一个 22M 参数的 IP-Adapter 就能达到与完整微调图像提示模型相当或更好的效果，并且因为冻结了预训练扩散模型，可以泛化到同一底模微调出的其他模型与现有可控工具。

节点包里常见节点与职责（名称来自 `IPAdapterPlus.py` 的节点映射与源码）：

| 节点 | 节点类 | 作用 |
|---|---|---|
| `IPAdapter Unified Loader` | `IPAdapterUnifiedLoader` | 按 preset 自动选择并加载 CLIP Vision、IP-Adapter 权重，SD1.5/SDXL 走不同分支 |
| `IPAdapter Unified Loader FaceID` | `IPAdapterUnifiedLoaderFaceID` | FaceID 预设加载，包含 InsightFace 与配对 LoRA 的处理 |
| `IPAdapter Model Loader` | `IPAdapterModelLoader` | 手动加载 `models/ipadapter` 下的适配器 |
| `IPAdapter Advanced` | `IPAdapterAdvanced` | 主要应用节点，接 `model`、`ipadapter`、`image`，输出修改后的 `MODEL` |
| `IPAdapter FaceID` | `IPAdapterFaceID` | FaceID 应用节点，除常规参数外还有 `weight_faceidv2` 与可选 `insightface` |
| `IPAdapter Noise` | `IPAdapterNoise` | 生成/扰动参考图噪声（`fade`/`dissolve`/`gaussian`/`shuffle`），输出 `IMAGE` |
| `IPAdapter Combine Embeds` | `IPAdapterCombineEmbeds` | 合并多组图像嵌入 |

节点包要求模型放在特定目录：CLIP Vision 编码器放 `models/clip_vision/`，IP-Adapter 权重放 `models/ipadapter/`（README 说明 Unified Loader 对文件名有约定，legacy loader 可手选任意文件名）。SD1.5 与 SDXL 的 CLIP Vision 编码器和 IP-Adapter 权重不同，README 的模型列表按文件名给出了对应关系（例如 `ip-adapter_sd15*`、`ip-adapter_sdxl_vit-h*`、`ip-adapter-plus_sdxl_vit-h*` 等）。

`IPAdapter Advanced` 的关键参数（范围来自节点包源码）：

| 参数 | 默认值与范围 | 作用 |
|---|---|---|
| `model` | 必填 | 被注入条件的扩散模型 |
| `ipadapter` | 必填 | 来自 loader 的 IP-Adapter 封装 |
| `image` | 必填 | 参考图 `IMAGE` |
| `weight` | 默认 `1.0`，范围 `-1~5`，步长 `0.05` | 参考图条件的整体强度 |
| `weight_type` | 下拉选项 | 选择强调风格、构图或线性权重等策略；不同版本选项以节点为准 |
| `combine_embeds` | `concat`/`add`/`subtract`/`average`/`norm average` | 多张参考图嵌入的合并方式 |
| `start_at` / `end_at` | 默认 `0.0` / `1.0`，范围 `0.0~1.0` | 参考条件在去噪进度中的生效窗口 |
| `embeds_scaling` | 多个选项 | 调整嵌入在注意力中的缩放方式 |
| `image_negative`（可选） | `IMAGE` | 负向参考图，用于推远某些外观 |
| `attn_mask`（可选） | `MASK` | 空间掩码，限制参考条件作用的区域 |
| `clip_vision`（可选） | `CLIP_VISION` | 允许外部覆盖 CLIP Vision 编码器 |

README 的通用建议是：通常把 `weight` 降到至少 `0.8`，并增加采样步数；想提高对提示词的遵循度，可以尝试更换 `IPAdapter Advanced` 的 weight type。这些是节点包作者的建议，不是硬性最优值；具体数值要按你的参考图和底模测试。

### 2. IP-Adapter-FaceID

FaceID 是 IP-Adapter 的一个变体，重点是**人脸身份**。节点包 README 说明：

- FaceID 模型需要安装 `insightface`；
- 大多数 FaceID 模型还需要一个与该模型配对的 LoRA；
- Unified Loader FaceID 会按文件名约定自动处理；手动加载时必须让每个 FaceID 模型与它自己的 LoRA 配对；
- 模型列表里包含 SD1.5 与 SDXL 的 FACEID、FACEID PLUS V2、FACEID PORTRAIT 等变体，其中部分标注了“仅 SD1.5”或“仅 SDXL”。

FaceID 的输入仍然是参考图，但内部额外使用 InsightFace 提取的人脸嵌入；配对 LoRA 帮助模型把身份特征更好地映射进生成。它比普通 IP-Adapter 更偏向“像这张脸”，但**不保证**发型、服装、肤色光照、表情与参考图一致：身份是一个高维特征，模型可能保留五官结构而换掉其他属性。

### 3. 原生参考图条件与指令式编辑模型

ComfyUI 核心和官方模型教程提供另一条路线：让模型直接接收参考图和自然语言指令，做“保留原图、修改指定部分”的编辑。

**FLUX.1 Kontext Dev。** 官方教程说明：Kontext 是 Black Forest Labs 的多模态图像编辑模型，支持文本与图像同时输入，能在多轮迭代编辑中保持关键元素（如角色特征和构图）稳定；Dev 是开源版本，12B 参数，本地运行需要 `flux1-dev-kontext_fp8_scaled.safetensors`、`ae.safetensors`、`clip_l.safetensors` 与 `t5xxl_fp16.safetensors`（或 fp8 版本）。官方教程提示本地工作流的提示词只支持英文。工作流使用 `Load Diffusion Model`、`DualCLIPLoader`、`Load VAE`、`Load Image` 与 `CLIP Text Encode`；官方还提供 `FluxKontextImageScale` 节点，按训练时的分辨率桶缩放输入图（官方说明：过大输入可能导致质量下降或出现多个主体）。核心节点 `Set Reference Latent`（`ReferenceLatent`）把参考 latent 附加到条件上，且可链式追加多个参考。

**Qwen-Image-Edit。** 官方教程说明：Qwen-Image-Edit 是 20B Qwen-Image 的图像编辑版本，把输入图同时送入 Qwen2.5-VL（视觉语义控制）与 VAE 编码器（视觉外观控制），支持中英文精确文字编辑与语义/外观编辑。Qwen-Image-Edit-2509 增加多图输入、系列编辑一致性与 ControlNet 支持；Qwen-Image-Edit-2511 进一步声称改善图像漂移、角色一致性与多人一致性，并内置社区 LoRA 能力。工作流使用 `Load Diffusion Model`、`Load CLIP`（`qwen_2.5_vl_7b_fp8_scaled.safetensors`）、`Load VAE`（`qwen_image_vae.safetensors`）、`Load Image`、`CLIP Text Encode`，并可选 `LoraLoaderModelOnly` 加载 4 步 Lightning LoRA；核心节点 `TextEncodeQwenImageEdit` 把文本与可选参考图编码成条件，`TextEncodeQwenImageEditPlus` 支持最多三张图（官方节点文档说明：会先把图缩放到约 384×384 做视觉语言处理，并在接 VAE 时按约 1024×1024 目标编码参考 latent）。

**原生参考 latent。** 即使不用 IP-Adapter，ComfyUI 核心也有 `Set Reference Latent` 与 `Set Reference Multi Latent` 节点：前者接 `conditioning` 与可选 `latent`，后者接 `positive`、可选 `negative`、`vae`、`resolution` 与多张 `images`，把参考图编码后附加到条件。节点文档明确说明：参考 latent 以列表追加而不是替换；`Set Reference Multi Latent` 无 VAE 或无图时会返回原条件和空 latent。它们服务于“支持参考条件的编辑模型”，能否产生效果取决于你加载的模型是否使用这些条件；不要把 `ReferenceLatent` 当成能给任意 SD1.5 模型当 IP-Adapter 用。

## 实作一：IP-Adapter 的节点布局

用社区节点包搭一个最小 IP-Adapter 工作流，节点关系如下（节点显示名来自 `IPAdapterPlus.py`）：

```
Load Checkpoint (MODEL, CLIP, VAE)
  ├─ MODEL → IPAdapter Unified Loader (MODEL, IPADAPTER)
  │             └─ MODEL → IPAdapter Advanced ───────────────→ KSampler.model
  ├─ CLIP  → CLIP Text Encode（正向/负向）───────────────────→ KSampler.positive/negative
  └─ VAE   → VAE Decode

Load Image（参考图，IMAGE）→ IPAdapter Advanced.image
Load Empty Latent Image → KSampler.latent_image
KSampler → VAE Decode → Save Image
```

操作步骤：

1. 安装 `ComfyUI_IPAdapter_plus` 到 `custom_nodes/`，按 README 把 CLIP Vision 放到 `models/clip_vision/`、IP-Adapter 权重放到 `models/ipadapter/`；重启或刷新。
2. `IPAdapter Unified Loader` 的 preset 选项在源码中包含 `LIGHT - SD1.5 only (low strength)`、`STANDARD (medium strength)`、`VIT-G (medium strength)`、`PLUS (high strength)`、`PLUS FACE (portraits)`、`FULL FACE - SD1.5 only (portraits stronger)`。选与底模、模型文件匹配的预设；预设会自动匹配对应 CLIP Vision 与适配器文件。
3. `IPAdapter Advanced` 的 `model` 接 loader 输出，`ipadapter` 接 loader 的 `IPADAPTER`，`image` 接 `Load Image`。
4. 把 `IPAdapter Advanced` 输出的 `MODEL` 接到 `KSampler.model`；文本条件照常从 `CLIP Text Encode` 接到采样器。
5. 先设 `weight=0.8`、`start_at=0.0`、`end_at=1.0` 建立基线，再做权重与起止窗口的单变量扫描。

注意：IP-Adapter 修改的是 `MODEL`（在采样阶段注入图像条件），它不产出一个新的 `CLIP`。因此你不需要把它串到文本编码器前面；提示词仍由 `Load Checkpoint` 的 `CLIP` 编码。FaceID 节点的输出是 `MODEL` 与 `face_image`，后者可用于调试或后续处理，不接也能完成生成（以节点界面为准）。

## 实作二：Kontext 与 Qwen Edit 的指令编辑

官方工作流模板把编辑模型包进子图，但核心节点关系可以还原出来。

**FLUX.1 Kontext Dev**（对照官方模板 `flux_kontext_dev_basic.json` 的子图）：

```
Load Diffusion Model（flux1-dev-kontext_fp8_scaled）→ KSampler.model
DualCLIPLoader（flux）→ CLIP Text Encode（英文指令）→ FluxGuidance（模板为 2.5）→ KSampler.positive
ConditioningZeroOut（由负向条件得到空条件）→ KSampler.negative
Load VAE（ae.safetensors）→ VAEEncode / VAEDecode
Load Image → FluxKontextImageScale →（可选 ImageStitch 拼多图）→ VAEEncode
VAEEncode.latent → ReferenceLatent(conditioning, latent) → KSampler.positive
KSampler（模板为 20 步、CFG 1、euler、simple）→ VAE Decode → Save Image
```

官方模板的 `ReferenceLatent` 说明还给出多图参考的替代做法：不用 `ImageStitch` 把两张图拼在一起，而是分别 `VAEEncode` 每张图，再用多个 `ReferenceLatent` 节点串联追加到条件；`latent_image` 可用 `EmptySD3LatentImage` 自定义尺寸。这与内置节点文档“多个 Set Reference Latent 会追加而不是替换”的说明一致。

**Qwen-Image-Edit**（对照官方模板 `image_qwen_image_edit.json` 的子图）：

```
Load Diffusion Model（qwen_image_edit_fp8_e4m3fn）→ KSampler.model
Load CLIP（qwen_2.5_vl_7b_fp8_scaled）→ TextEncodeQwenImageEdit（prompt, image, vae）→ KSampler.positive / negative
Load VAE（qwen_image_vae）→ VAEEncode / TextEncodeQwenImageEdit / VAEDecode
Load Image → ImageScaleToTotalPixels → VAEEncode 与 TextEncodeQwenImageEdit.image
ModelSamplingAuraFlow、CFGNorm 等模板节点按官方模板连接
KSampler → VAE Decode → Save Image
```

官方模板的备注给出参考参数：官方实现约 50 步、CFG 4.0；Comfy 推荐约 20 步、CFG 2.5；使用 fp8 模型 + 4 步 Lightning LoRA 时约 4 步、CFG 1.0。模板里 `LoraLoaderModelOnly` 接在 `Load Diffusion Model` 与采样器之间。这些数值在官方页面标为“供参考、可自行测试”，不是所有输入图都固定的最优值。以上运行结果均为“未在本机实测，理论预期行为”，验证方式是按官方模板运行并固定 seed 做参数对照。

## 身份、风格、构图：各自保留什么

| 维度 | IP-Adapter（普通/Plus） | IP-Adapter-FaceID | 指令编辑（Kontext / Qwen Edit） | LoRA |
|---|---|---|---|---|
| 身份 | 可参考主体外观，但换角度/光照可能漂移 | 重点保留人脸身份；仍需配对 LoRA 与 InsightFace | 可通过指令要求保留角色特征；仍会随编辑幅度漂移 | 训练数据覆盖的身份通常最稳定，但受底模与强度影响 |
| 风格 | 可迁移风格，但容易同时带入参考图配色/背景 | 不是主要目标；肖像变体可做风格迁移 | 可用指令做风格转换并声明保留构图 | 风格 LoRA 直接学渲染风格，通常更可控 |
| 构图 | 不精确保证；参考图姿态可能泄漏 | 不保证构图 | 擅长“保留原构图，只改指定部分”，但大改动会漂移 | 不直接控制构图，需配 ControlNet |
| 需要训练 | 不需要 | 不需要，但需要 InsightFace + 配对 LoRA | 不需要 | 需要训练或下载匹配底模的文件 |
| 模型依赖 | SD1.5/SDXL 专用权重 + CLIP Vision；社区节点包 | SD1.5/SDXL FaceID 权重 + LoRA + InsightFace | Kontext 12B / Qwen-Edit 20B 等大模型 | 绑定底模架构 |
| 主要风险 | 压过提示词、风格泄漏、底模不兼容 | 换脸感、表情/光照不一致、身份过强 | 指令不精确导致改错、未指定内容也被改、大模型资源需求 | 强度冲突、触发词缺失、叠加污染 |

核心结论：**没有任何工具能同时无条件锁死身份、风格和构图**。你能做的是选择主要矛盾，把其他维度交给合适的工具，并用单变量实验确认每个工具的贡献。

## 参考图权重、起止范围与组合

### 权重不是越高越像

普通 IP-Adapter 的 `weight` 默认 `1.0`，节点包作者建议通常先降到至少 `0.8`。直觉上，提高权重会让参考图影响更强，但代价是：

- 参考图背景、姿势、光照一起泄漏，提示词里的新场景被压掉；
- 人脸变成“像但不是”的平均脸，或出现塑料感；
- 多张参考图时，不同图的特征互相平均，身份反而更模糊。

修正顺序：先降 `weight`，再看 `weight_type`（不同权重类型把影响集中到不同层，偏风格或偏构图），最后再考虑换参考图或裁剪参考图。每次只改一个变量，固定 seed 对照。

### `start_at` / `end_at`

和 ControlNet 的起止百分比类似，IP-Adapter 也允许把参考条件限制在去噪进度窗口内（`0.0~1.0`）。未在本机实测的理论预期是：早期主要影响构图与主体布局，中后期更影响风格和细节。若参考图把构图带偏，可尝试延后 `start_at`，让早期先按提示词建立场景，再注入外观；若参考图风格在后期丢失，可让 `end_at` 接近 `1.0`。具体窗口取决于模型与参考图，用固定 seed 的梯度测试确认。

### 多张参考图与 `combine_embeds`

`combine_embeds` 提供 `concat`、`add`、`subtract`、`average`、`norm average` 五种方式。它们决定多张参考图的图像嵌入如何合并：

- `concat`：把多组嵌入拼接，通常保留更多独立信息，但也更占条件容量；
- `average` / `norm average`：对嵌入做平均，适合多张相似参考图求稳，但可能把不同人的特征混在一起；
- `add`：相加，可能强化共同特征，也可能过冲；
- `subtract`：相减，可用于“去掉某种特征”的实验，但结果不稳定，不能当常规操作。

对多个人物，优先考虑“每人一张参考图 + 区域掩码/分别生成”，而不是把多张人脸塞进同一个 `concat` 让模型自己分。单人身份参考时，3–5 张同一个人、不同角度与光照的干净参考图，通常比大量混杂图片更容易得到稳定结果；这是经验建议，需按你的工具与数据验证。

### 噪声与扰动

节点包的 `IPAdapter Noise` 支持 `type`（`fade`/`dissolve`/`gaussian`/`shuffle`）、`strength`（`0~1`）与 `blur`（`0~32`），可选输入 `image_optional`，输出扰动后的 `IMAGE`。它可用于给参考图增加变化、避免每次生成都过于贴原图；但噪声会降低参考保真度，不属于默认必需步骤。使用前先保存扰动后的参考图并检查，确认没有把主体结构破坏掉。

### 提示词与参考图的分工

参考图负责“像谁/像什么风格”，提示词负责“在什么场景、做什么、穿什么、什么光线”。如果参考图已经把服装和背景都带进来，提示词里再写完全不同的服装，两者会打架。解决办法是把参考图裁到只保留需要的外观（例如只裁脸部/上半身），或在提示词中明确保留项与改动项：

```
保留：参考图中的面部特征与发型
改变：服装改为深蓝工装外套，背景改为雨夜街道，镜头改为中景
```

这种“显式保留/显式改变”的写法在 Kontext 官方提示词技巧里也有对应建议：具体描述主体、明确保留项、用“change/replace”而不是含糊的“transform”。

## 何时用 IP-Adapter，何时用指令编辑，何时用 LoRA

| 你的主要目标 | 首选工具 | 为什么 | 需要注意 |
|---|---|---|---|
| 用一张图快速迁移主体或画风 | IP-Adapter | 不需要训练，换参考图即可，节点包生态成熟 | 社区包维护模式；权重过高会压过提示词；底模要匹配 |
| 让生成的人脸像某张肖像 | IP-Adapter-FaceID | 专门使用人脸嵌入与配对 LoRA | 需 InsightFace；身份强但表情/光照/发型不保证；注意肖像授权 |
| 在保留原图主体和构图的前提下改一个元素 | FLUX Kontext / Qwen-Image-Edit | 原生“图 + 指令”编辑，显式保留原图内容 | 模型较大；提示词要具体；只支持英文或中英文的差异要看清 |
| 同一角色/画风跨大量提示词反复使用 | LoRA | 权重内化，推理时不依赖每次上传参考图 | 需训练或下载；绑定底模；注意强度和触发词 |
| 精确控制姿态、轮廓、空间结构 | ControlNet | 直接提供空间条件 | 不携带完整身份信息；控制图与模型要匹配 |
| 只改局部（脸、手、衣服） | Inpainting（+ 上述条件） | 限定修改区域，保留其他像素 | 需要干净 mask；边缘过渡与 denoise 要试 |

三者可以组合，但要控制变量。典型组合是：角色 LoRA 锁身份，ControlNet 锁姿态，低强度 IP-Adapter 补外观细节；或者用 Kontext/Qwen Edit 做局部修改，再用 inpaint 修补。组合越多，越需要固定 seed 和实验表，否则无法判断是哪一个条件导致变化。

## 失败案例：参考图压过提示词、换脸与泄漏

**案例 1：参考图压过提示词。** 参考图是一张暖色室内肖像，提示词要求“寒冷雪地全身像”，结果生成仍是室内半身、暖色背景。原因通常是 `weight` 太高、`start_at=0` 全程注入、参考图包含太多背景信息。修正：把参考图裁到只保留人物/风格区域；`weight` 降到 `0.6~0.8` 测试；把 `start_at` 延后，让提示词先建立场景；必要时用 `attn_mask` 限定参考条件作用区域。未在本机实测，理论预期行为；验证方式是固定 seed 只改 `weight`，观察背景与景别何时开始响应提示词。

**案例 2：FaceID 的“换脸感”。** 生成的脸像参考人物，但和身体光照不匹配、表情僵硬、发型被一起换掉，或者每次生成的脸略有漂移。原因可能是 FaceID 权重过高、缺少配对 LoRA、参考图角度单一、InsightFace 提取的人脸太小。修正：使用同一个人多角度、清晰正脸的参考图；确认 FaceID 模型与配对 LoRA 名称对应；把 `weight` 降到中间档，必要时用 IP-Adapter 普通模型补充整体外观；局部不一致用 inpainting 修正（Ch 08）。这是肖像合成中常见的问题，涉及真实人物时先取得授权并遵守平台规则。

**案例 3：风格泄漏（style leakage）。** 想把某张插画的画风迁移到新场景，结果参考图的角色、构图、配色、笔触全部一起被复制，新提示词里的物体没有出现。修正：先把参考图裁剪或重绘成只保留风格特征的样本；降低 `weight`；尝试不同 `weight_type`；用风格 LoRA 替代或补充；在提示词里明确主体与新场景，不要只写“same style”。如果参考图本身包含强主体，模型很难只取风格不取内容。

**案例 4：多人身份混淆。** 用两张不同人物的参考图生成双人画面，结果两张脸互相混合、衣服颜色串到对方身上，或者其中一个人被忽略。`combine_embeds` 的 `concat`/`average` 不能告诉模型“哪张脸属于哪个人”。修正：使用区域掩码把参考条件限制在各自区域；或分别生成两个角色再合成；社区包提供 `IPAdapterRegionalConditioning` 等区域工具，但具体用法以节点包示例为准。Qwen-Image-Edit-2511 官方说明强调多人一致性改进，可作为另一条路线测试，但仍需逐张验收，不能仅凭模型说明就认为不会混淆。

**案例 5：模型与底模/编码器不匹配。** SDXL 底模配了 SD1.5 的 IP-Adapter 权重，或 CLIP Vision 用了与权重不匹配的版本（README 的模型列表里有需要 bigG 编码器的条目）。结果可能是报错、画面崩坏或参考图完全不起作用。修正：按 README 的文件名和 preset 核对 SD1.5/SDXL 与 CLIP Vision 对应关系；用 Unified Loader 时遵循其文件命名约定。

**案例 6：指令编辑改错范围。** 用 Kontext 或 Qwen Edit 说“把人物放到海滩”，结果人物姿势、比例、构图全变；或说“改成维京战士”，脸也被换掉。官方 Kontext 教程的建议是：写清具体主体与保留项，用“change/replace”而非含糊的“transform”，把复杂修改拆成多步。例如不要写 “Transform the person into a Viking”，而要写 “Change the clothes to be a viking warrior while preserving facial features”。同理，换背景时明确“keep the person in the exact same position, scale, and pose”。

## 底层机制：参考条件如何进入生成

### IP-Adapter：解耦的图文交叉注意力

普通文生图模型在去噪时用文本特征通过交叉注意力控制 UNet/DiT。IP-Adapter 论文的做法是新增一套图像交叉注意力层，把文本交叉注意力与图像交叉注意力**解耦**：文本继续指导内容，图像特征通过独立分支注入。这样图像提示和文本提示可以同时生效，而不是二选一。原论文强调：

- 冻结预训练扩散模型，只训练轻量适配器；论文报告的适配器约 22M 参数；
- 因为底模冻结，适配器可以泛化到同一底模微调出的其他模型，也能和现有可控工具组合；
- 解耦交叉注意力让图像提示与文本提示协同工作。

在 ComfyUI 节点包里，`IPAdapter Advanced` 的 `weight_type` 会在不同层/注意力位置分配权重，`weight` 缩放整体贡献，`start_at`/`end_at` 控制哪些去噪时间步启用，`attn_mask` 把影响限制到空间区域，`combine_embeds` 合并多图嵌入。这些参数共同决定了参考图在“哪一层、哪个时间、哪个区域、多大强度”上影响生成。

### FaceID：人脸嵌入 + 配对 LoRA

FaceID 在普通图像嵌入之外引入 InsightFace 的人脸识别嵌入，并用配对 LoRA 让扩散模型理解这种身份信号。它更直接地作用于“这是谁的脸”，因此身份更强；但人脸嵌入主要描述身份，不描述服装、背景和光照，这些仍由提示词和底模决定。`weight_faceidv2` 是 FaceID v2 相关节点里的额外权重参数，用来调节 FaceID v2 分支的贡献；具体效果与模型变体有关。

### 指令式编辑：把参考图和指令一起编码

- **FLUX Kontext**：官方说明它支持文本与图像同时输入，能理解图像上下文并执行编辑；Dev 版本是 12B 开源扩散 Transformer。工作流把输入图缩放到训练分辨率桶（`FluxKontextImageScale`），通过条件节点把参考信息带入采样；核心的 `Set Reference Latent` 把参考 latent 追加到 conditioning，供支持编辑的模型使用。
- **Qwen-Image-Edit**：官方说明输入图同时进入 Qwen2.5-VL（语义理解）和 VAE 编码器（外观保持），所以既能做“把文字改成另一段”的语义/文字编辑，也能做风格、增删改等外观编辑。`TextEncodeQwenImageEditPlus` 支持最多三张图：视觉语言分支把图缩到约 384×384，VAE 分支编码到约 1024×1024 目标分辨率，再把文本与参考 latent 合成条件。
- **参考 latent**：`ReferenceLatent` 与 `ReferenceMultiLatent` 的文档说明它们是给“支持参考 latent 的编辑模型”使用的条件附加节点；后者必须在连接 VAE 时才会编码参考图，且无图时返回原条件与空 latent。

这类模型把“保留原图”更多交给模型训练时的编辑能力，而不像 ControlNet 那样由外部控制图强制约束。因此，指令写得越具体、越明确保留项，越容易得到可控结果；把复杂修改拆成多轮也比一次大改稳定。

## 排查表：参考条件不生效或过头

| 症状 | 先检查什么 | 常见原因 | 修正方向 |
|---|---|---|---|
| 参考图完全不起作用 | loader 预设、模型目录、CLIP Vision | 权重未加载、文件名不符合 Unified Loader 约定、底模与模型不匹配 | 用 Legacy loader 手动指定，或按 README 重命名；核对 SD1.5/SDXL |
| 画面被参考图完全占据 | `weight`、参考图内容 | 权重过高、参考图背景信息太多 | 降低 weight，裁剪参考图，延后 `start_at` |
| 脸像但场景/服装全被带跑 | 参考图范围、提示词 | 参考图包含完整服装背景，提示词冲突 | 只保留脸部/头部裁剪，强化场景提示词 |
| 多参考图特征混合 | `combine_embeds`、参考图数量 | 多张图被平均或拼接进同一条件 | 减少参考图，用区域掩码或分别生成 |
| FaceID 报错缺依赖 | `insightface`、配对 LoRA | 未安装 InsightFace 或 LoRA 不在 `models/loras` | 按 README 安装依赖、核对配对文件名 |
| 编辑模型改了不该改的地方 | 指令措辞、模型输入尺寸 | 指令含糊、未写保留项、输入图过大 | 使用具体保留句式，先缩放输入图，拆多步编辑 |

“未在本机实测，理论预期行为”：排查表是定位顺序，具体节点报错以控制台与节点包 issue 为准。

## 对比与取舍

| 维度 | IP-Adapter | FaceID | Kontext / Qwen Edit | LoRA | ControlNet |
|---|---|---|---|---|---|
| 输入 | 参考图 + 提示词 | 人脸参考图 + 提示词 | 参考图 + 自然语言指令 | 触发词 + 提示词 | 控制图 + 提示词 |
| 是否训练 | 否 | 否（需配对 LoRA 与 InsightFace） | 否 | 是/下载 | 否 |
| 主要优势 | 灵活迁移主体/风格 | 人脸身份强 | 保留原图做定向修改 | 稳定复用，推理轻 | 精确空间结构 |
| 主要限制 | 主观、易与提示词冲突 | 表情/光照/发型不保证 | 模型大、指令敏感 | 绑定底模、需要数据 | 不携带身份 |
| 官方支持 | 社区节点包（维护模式） | 社区节点包 | 官方教程与内置节点 | 官方教程与内置节点 | 官方教程与内置节点 |
| 典型资源 | 适配器 + CLIP Vision | 适配器 + LoRA + InsightFace | 12B/20B 级编辑模型 | LoRA 文件 | ControlNet 模型 |

## 踩雷集锦

1. **“参考图权重越高越像” → 权重过高会压过提示词并泄漏背景/姿势。**
   节点包作者建议通常从 `0.8` 或更低开始；先裁剪参考图、再调 `weight` 与起止窗口，最后才考虑换模型。

2. **“FaceID 能完整复制一个人” → 身份之外的发型、服装、光照、表情都不保证。**
   FaceID 侧重人脸嵌入；配合多角度参考图、配对 LoRA、适当权重与局部重绘，逐项验收，不要承诺“一键换脸不变样”。

3. **“指令编辑说什么就只改什么” → 模型仍可能改动未指定的部分。**
   按 Kontext 官方建议写清具体主体、保留项与动作，用“change/replace”而非含糊的“transform”，复杂任务拆成多步。

4. **“多张参考图放一起就能得到多人” → 嵌入合并不会自动区分谁是谁。**
   `concat`/`average` 可能混合特征。用区域掩码、分别生成后合成，或选择支持多图参考的编辑模型并逐张检查。

5. **“社区节点包装上就能长期用” → IPAdapter_plus 已标注维护模式。**
   它是社区包，不是核心；升级 ComfyUI 前先确认兼容性，排错时先隔离自定义节点，并准备原生替代路线（LoRA、ControlNet、Kontext/Qwen Edit）。

6. **“参考图能替代 LoRA 的所有用途” → 两者的稳定性和可复现性不同。**
   参考图适合快速迁移与探索；需要跨大量提示词、跨会话稳定复用同一角色/风格时，LoRA + 角色卡 + 固定工作流通常更可控（Ch 13）。

## 进阶：再往深一层

**把参考图当成可控输入，而不是随手丢进去的照片。** 参考图的质量和裁剪范围直接决定条件信号。做三份版本做对照：全身原图、只含头部/上半身的裁剪、去掉背景的干净主体图。固定 seed 与提示词，观察哪一份最能保留你要的维度、最少带入不想要的背景。把每份参考图的来源、尺寸、裁剪方式记录在角色卡或实验表里。

**显存与模型规模要实事求是。** IP-Adapter 节点包需要额外加载 CLIP Vision 与适配器；FaceID 还需要 InsightFace 与配对 LoRA。FLUX Kontext Dev 是 12B 模型，Qwen-Image-Edit 是 20B 模型；官方教程给出的本地权重包含 fp8 版本，但即便如此，8GB 显存能否流畅运行取决于量化、分辨率、ComfyUI 的内存卸载策略与你的系统内存。这里不给固定显存数字；使用 `nvidia-smi -l 1`、任务管理器与 ComfyUI 日志实测峰值，必要时使用 Comfy Cloud 或租用 GPU 完成练习。

**用原生节点做参考条件实验。** 如果你使用的是支持参考 latent 的模型，可以先不用社区节点包，直接用 `Load Image → VAE Encode → Set Reference Latent (conditioning, latent)`，把结果接到 `KSampler` 的 positive 条件，观察模型是否响应。节点文档说明多个 `Set Reference Latent` 会追加参考而不是替换，适合做多参考实验。这个路线的前提是模型本身支持识别这些参考 latent；对不支持的模型，它不会产生 IP-Adapter 那种效果。

**合规与肖像边界。** 用真实人物照片做 FaceID、参考图或 LoRA 训练前，确认你有权使用该肖像，并遵守发布平台与当地法律要求；不要把未经授权的真人脸用于冒充、欺诈或误导性内容。模型卡与素材来源记录同样适用于参考图：记录 URL、作者、授权范围，发布时保留必要署名或限制说明。这里不构成法律意见。

## 动手练习

1. **IP-Adapter 权重扫描**：用一张参考图 + 固定 seed，把 `IPAdapter Advanced` 的 `weight` 设为 `0.4 / 0.7 / 1.0` 生成三张，提示词要求一个与参考图不同的背景。验收：记录哪一档背景开始响应提示词，哪一档开始出现背景泄漏。
2. **参考图裁剪对照**：同一参考图做“全身原图”和“只裁上半身”两版，固定其余参数各生成一张。验收：比较哪一版更少带入原背景/姿势，写下你的选择。
3. **FaceID 配对检查**：阅读节点包 README 的 FaceID 模型列表，选一组 SD1.5 或 SDXL 的 FaceID 模型与配对 LoRA，确认 InsightFace 已安装。验收：写出模型文件名、LoRA 文件名、预设与目录；如果环境无法安装，记录阻塞点而不是跳过检查。
4. **指令编辑对照**：用 Kontext 或 Qwen-Image-Edit 的官方模板，对同一张图执行两条指令：一条含糊（“Make it a sketch”），一条具体（“Convert to pencil sketch with natural graphite lines, cross-hatching, and visible paper texture, keep composition unchanged”）。验收：比较两张图的保留程度，说明具体化指令改变了什么。
5. **路线选择练习**：给定三个需求（A：新场景里保持同一张脸；B：把现有照片背景换成海滩但人物姿势不变；C：在 50 个不同提示词里保持同一角色的外观），分别选择 IP-Adapter/FaceID、指令编辑、LoRA，并写出一个你不能保证的维度。

## 本章重点整理

- IP-Adapter 是社区节点包 `ComfyUI_IPAdapter_plus`（README 已标注维护模式），基于解耦图文交叉注意力，把 CLIP Vision 编码的参考图注入扩散模型；它不是 ComfyUI 核心节点，官方教程索引在本基线没有独立 IP-Adapter 教程。
- IP-Adapter-FaceID 需要 InsightFace，且大多数模型需要配对 LoRA；它重点保留人脸身份，不保证发型、服装、光照与表情。
- 原生路线包括 FLUX.1 Kontext Dev（12B，多模态编辑，官方示例用 `Load Diffusion Model` + `DualCLIPLoader` + `Load VAE` + `Load Image`）、Qwen-Image-Edit（20B，2509 多图与 ControlNet，2511 一致性与多人改进），以及核心的 `Set Reference Latent` / `Set Reference Multi Latent` 条件节点。
- IP-Adapter 的 `weight`、`weight_type`、`start_at`/`end_at`、`combine_embeds`、可选 `attn_mask` 与 `image_negative` 共同控制参考图影响；README 建议通常把 weight 降到至少 0.8 并增加步数。
- 参考图、提示词与模型先验会互相竞争；没有工具能无条件同时锁死身份、风格和构图。
- 选择顺序：快速外观迁移用 IP-Adapter；人脸身份用 FaceID；保留原图定向修改用 Kontext/Qwen Edit；跨提示词稳定复用用 LoRA；空间结构用 ControlNet。
- 常见失败：参考图压过提示词、FaceID 换脸感、风格泄漏、多人身份混淆、底模/编码器不匹配、指令编辑改错范围。
- 使用真人肖像与受版权素材前确认授权与许可；社区包与默认模型都可能有版本兼容风险。

## 自我检核

- [ ] 不用看表格，能说出 IP-Adapter、FaceID、指令编辑模型、LoRA 各自主要保留什么、不能保证什么吗？
- [ ] 为什么 IP-Adapter 的 `weight` 提高后，提示词里的新场景反而可能消失？你会按什么顺序排查？
- [ ] `Set Reference Latent` 与 IP-Adapter 的 `Advanced` 节点在机制和适用模型上有什么不同？
- [ ] 官方 Kontext 教程建议如何写“保留脸部、只换服装”的指令？为什么“transform”不如“change”？
- [ ] 用两张不同人物的参考图生成双人图时，为什么 `combine_embeds=average` 可能让两张脸更像同一个人？
- [ ] Qwen-Image-Edit 为什么既能改文字又能保持外观？它把输入图送进了哪两条路径？
- [ ] 如果 IP-Adapter 节点包在升级 ComfyUI 后报错，你会怎样隔离问题并准备替代方案？
- [ ] 你能为一个“跨 30 张图保持同一角色”的需求画出工具分工吗？

## 延伸阅读

- **[IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models](https://arxiv.org/abs/2308.06721)**
  - 读什么：Abstract、Introduction 与 Method 中关于 decoupled cross-attention 和 22M 参数适配器的部分。
  - 能学到什么：为什么图像提示能与文本提示共存、为什么冻结底模后仍能泛化，以及适配器的参数效率。
  - 前提知识：知道交叉注意力与扩散去噪的基本概念（Ch 04）；不要求读过完整 Transformer 推导。

- **[cubiq/ComfyUI_IPAdapter_plus](https://github.com/cubiq/ComfyUI_IPAdapter_plus)**
  - 读什么：README 的 Maintenance 提示、Installation、模型目录与文件名列表、Generic suggestions、Troubleshooting。
  - 能学到什么：节点包的真实目录约定、SD1.5/SDXL 模型与 CLIP Vision 的对应、FaceID 对 InsightFace 和配对 LoRA 的要求，以及作者给出的权重建议。
  - 前提知识：了解 ComfyUI 自定义节点目录与模型目录（Ch 00、Ch 21 会展开依赖管理）。

- **[FLUX.1 Kontext Dev in ComfyUI: Local Image Editing](https://docs.comfy.org/tutorials/flux/flux-1-kontext-dev)**
  - 读什么：Model Download、Workflow step by step、Kontext Prompt Techniques、Common Problem Solutions。
  - 能学到什么：官方 Kontext 工作流的模型与节点、英文提示词限制、保留角色/构图的具体写法与常见问题修正。
  - 前提知识：知道 Flux 的拆分加载方式（Ch 05）；了解图像编辑的基本输入输出。

- **[Qwen-Image-Edit ComfyUI Native Workflow Example](https://docs.comfy.org/tutorials/image/qwen/qwen-image-edit)**
  - 读什么：Model Features、Qwen Image Edit 与 Qwen Image Edit 2509 的模型下载与步骤。
  - 能学到什么：Qwen-Image-Edit 的双语义/外观编辑路径、文本编辑能力、2509 的多图与 ControlNet 支持。
  - 前提知识：能读懂 `Load Diffusion Model`、`Load CLIP`、`Load VAE`、`KSampler` 的工作流。

- **[Set Reference Latent - ComfyUI Built-in Node](https://docs.comfy.org/built-in-nodes/ReferenceLatent)**
  - 读什么：Inputs、Outputs 与 Notes。
  - 能学到什么：参考 latent 的追加语义、未接 latent 时的透传行为，以及多参考链式连接方式。
  - 前提知识：了解 `CONDITIONING` 与 `LATENT` 两种数据类型（Ch 01、Ch 03）。

→ [Ch 13 角色与风格一致性：角色卡、参考集与固定工作流](./13-character-and-style-consistency.md)
