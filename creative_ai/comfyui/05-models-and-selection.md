# Ch 05 模型全景与选型：Checkpoint、拆分模型、精度与 8GB 取舍

> **目标**：看懂 ComfyUI 里一个“模型”由哪些部件组成，能区分 checkpoint 与拆分式加载，知道 2026-12 官方教程里主流图片模型家族的加载方式，能在 8GB 显存约束下做出有依据的选型，并对模型来源、许可证与文件完整性留下记录。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）与 docs.comfy.org 在 2026-12-17 的页面为基线。编写环境没有可用的 NVIDIA 驱动，也没有安装 ComfyUI；凡涉及 ComfyUI 实际运行、显存占用和生成速度的内容都标注为“未在本机实测，理论预期行为”，并给出验证方法。文件体积来自 Hugging Face 响应头中的 `Content-Length`，是磁盘占用而不是显存占用。

## 为什么需要这个？

Ch 03–04 里，一条文生图工作流通常只用一个 `Load Checkpoint` 节点。那是 Stable Diffusion 1.5 时代的默认形态：扩散模型、文本编码器、VAE 被打包在同一个 `.safetensors` 文件里，文件名通常就是你在 Civitai 或 Hugging Face 上看到的那个模型名。

到了 2024 年之后，情况变了。Flux.1 [dev] 有 12B 参数，官方教程给出的原始文件约 23GB；Qwen-Image 是 20B 的 MMDiT，官方教程列出的 bf16 扩散模型就有 40.9GB；Z-Image 是 6B 的 S3-DiT。把这些扩散模型和同样庞大的文本编码器、VAE 打进一个文件，会导致三个实际问题：

1. **无法按需换件**：换 VAE 修颜色、换文本编码器提分辨率、给文本编码器单独上 fp8，都不需要替换整个扩散模型。
2. **许可证与来源不同**：扩散模型、文本编码器、VAE 可能来自不同作者、不同许可证，打包后很难追踪每个部件的义务。
3. **精度取舍不同**：文本编码器对量化更敏感，扩散模型对显存更敏感。拆开以后可以分别决定谁用 bf16、谁用 fp8、谁用 int8。

反过来，拆分模型也不是“更先进所以更好”。SD1.5 和 SDXL 的 checkpoint 生态成熟、文件少、加载简单，在 8GB 显存上仍然是稳定的日常主力。本章要建立的是**部件视角**：看到一个模型名，先问它由哪几件东西组成，再问它在你的显存上会以什么代价运行。

## 先建立直觉

把一次图片生成想成一条装配线，模型文件是三个工位的原料：

```
【打包式 checkpoint：一个文件，三个输出】
Load Checkpoint (ckpt_name)
    ├── MODEL ───────────────────────────────▶ KSampler
    ├── CLIP  ──▶ CLIPTextEncode ──▶ CONDITIONING ──▶ KSampler
    └── VAE   ──▶ VAEDecode（以及 img2img 的 VAEEncode）

【拆分式模型：每个部件单独加载】
Load Diffusion Model (UNETLoader) ──▶ MODEL
Load CLIP / Load CLIP (Dual)      ──▶ CLIP ──▶ CLIPTextEncode ──▶ CONDITIONING
Load VAE (VAELoader)              ──▶ VAE
Load CLIP Vision (CLIPVisionLoader) ──▶ CLIP_VISION（参考图/图生视频等工作流才用）
```

几个术语先在脑子里占好位置：

- **扩散模型（diffusion model / UNet / DiT）**：每一步去噪真正调用的网络，输出 `MODEL`。在拆分模型里放在 `models/diffusion_models`，在打包 checkpoint 里被塞在 `models/checkpoints`。
- **文本编码器（text encoder / CLIP / T5 / Qwen-VL 等）**：把提示词变成条件向量，输出 `CLIP`。Ch 06 会详细拆它的机制。
- **VAE**：负责像素图与潜空间之间的编码、解码，输出 `VAE`。Ch 07 会讲它的空间压缩与对齐。
- **CLIP Vision**：把图片编码成视觉向量，供 IP-Adapter、图生视频、参考图条件等使用（Ch 12、Ch 15），普通文生图用不到。
- **潜空间（latent）**：扩散模型工作的低分辨率张量。SD1.5/SDXL 使用 4 通道、空间压缩 8 倍的 latent 布局；Flux、Qwen-Image、Z-Image 的官方模板使用 `EmptySD3LatentImage` 的 16 通道布局。模型家族和 latent 布局必须配套。

一个最小的拆分式 Flux 工作流（节点名已对照 v0.49.0 源码与官方 Flux 教程）长这样：

```
DualCLIPLoader (CLIP) ──┬──▶ CLIPTextEncode (positive) ──▶ CONDITIONING ┐
                        └──▶ CLIPTextEncode (negative) ──▶ CONDITIONING │
UNETLoader (MODEL) ───────────────────────────────────────────────────────┼──▶ KSampler ──▶ VAELoader ──▶ VAEDecode ──▶ Save Image
EmptyLatentImage / EmptySD3LatentImage (LATENT) ──────────────────────────┘
```

注意 `DualCLIPLoader` 只在 Flux、SDXL、SD3 这类需要两个文本编码器的家族里出现；Qwen-Image 和 Z-Image 的官方模板使用的是单输入 `CLIPLoader`。节点名与 `type` 选项会随版本变化，换模型时对照官方模板核对，不要凭旧教程记忆。

## 2026-12 官方教程里的图片模型家族

下面只列 docs.comfy.org 教程与 ComfyUI README 在 2026-12 明确覆盖的家族，不补造教程里不存在的型号。文件体积是 Hugging Face `Content-Length` 的十进制 GB 换算，用于磁盘规划；显存占用还要加上文本编码器、VAE、激活值与框架开销。

### 经典 UNet 家族：SD1.5 与 SDXL

| 家族 | 官方教程定位 | 典型加载方式 | 代表文件与体积 |
|---|---|---|---|
| SD1.5 | 官方 Text to Image 教程的入门模型，训练分辨率 512×512，英文提示词效果更稳定 | `Load Checkpoint` 一个节点输出 MODEL/CLIP/VAE | `v1-5-pruned-emaonly-fp16.safetensors`，Content-Length 2.13GB；文档口述完整模型约 4GB，指的是更早的完整权重口径 |
| SDXL | Stability AI 的 1024 级模型，官方模板有 base、refiner、turbo 以及 SDXL Simple 等变体 | `Load Checkpoint`；需要参考图时会额外用 `Load CLIP Vision` | `sd_xl_base_1.0.safetensors`，Content-Length 6.94GB；`sd_xl_refiner_1.0.safetensors`、`sd_xl_turbo_1.0_fp16.safetensors` 走同一目录 |

SD1.5 的优势是生态和显存：单个 checkpoint 小，512×512 直接生成对 8GB 很友好，LoRA、Embedding、ControlNet 资料最多；缺点是构图复杂度和文字渲染明显落后。SDXL 把基础分辨率提高到 1024，提示词理解与细节更好，但 6.94GB 的单文件已经接近 8GB 显存的舒适边界，生成时还要与文本编码器、VAE 共享显存。

### 拆分式 DiT 家族：Flux.1、Flux.2、Flux.3 Klein

| 家族 | 官方教程要点 | 文件组成（按官方教程） | 加载器 |
|---|---|---|---|
| Flux.1 [dev] / [schnell] | 12B 参数；原始文件约 23GB；[dev] 为浅度蒸馏、非商业许可，[schnell] 为 Apache-2.0、4 步可用 | `diffusion_models/flux1-dev.safetensors`（或 `flux1-schnell.safetensors`）+ `text_encoders/clip_l.safetensors` + `text_encoders/t5xxl_fp16.safetensors`（低显存换 `t5xxl_fp8_e4m3fn.safetensors`）+ `vae/ae.safetensors` | `UNETLoader` + `DualCLIPLoader`（type=`flux`）+ `VAELoader` |
| Flux.1 FP8 checkpoint 版 | 把模型与文本编码器/VAE 打包成单个 fp8 checkpoint，教程说明质量略低于 fp16 完整版，但只需一个文件 | `checkpoints/flux1-dev-fp8.safetensors`，Content-Length 17.25GB | `Load Checkpoint` |
| Flux.2 Dev | 官方教程明确“使用量化权重”；支持最高 4MP、最多 10 张参考图、多参考一致性 | `diffusion_models/flux2_dev_fp8mixed.safetensors` + `text_encoders/mistral_3_small_flux2_bf16.safetensors` + `vae/flux2-vae.safetensors` | `UNETLoader` + `CLIPLoader`（type=`flux2`，见 v0.49 选项表）+ `VAELoader` |
| Flux 3 Image Klein | 文本生成与指令编辑同一套权重；单文件 checkpoint 提供 bf16、int8 (convrot)、nvfp4；需 ComfyUI 0.41.0+ | `diffusion_models/flux3-image-klein-*-int8-convrot.safetensors` + `text_encoders/qwen3vl_4b_int8_convrot.safetensors`（type=`flux3`）+ `vae/flux2-vae.safetensors` | `UNETLoader` + `CLIPLoader`（type=`flux3`）+ `VAELoader`；模板为省内存加载 int8，超过 24GB 显存教程建议换 bf16 |

Flux 的意义在于把提示词遵循、文字渲染和细节推到新水平，代价是文本编码器本身就可能占了几 GB。官方教程对低显存用户的直接建议是：把 `t5xxl_fp16.safetensors` 换成 `t5xxl_fp8_e4m3fn.safetensors`（Content-Length 4.89GB）；`t5xxl_fp16` 被标为“显存大于 32GB 时推荐”。这条建议比任何“8GB 能跑 Flux 吗”的口号都更能说明问题。

### 高文字能力家族：Qwen-Image 系列

| 模型 | 官方教程要点 | 组成 | 加载器 |
|---|---|---|---|
| Qwen-Image | 20B MMDiT，Apache-2.0，强调多语言文字渲染与编辑 | `diffusion_models/qwen_image_fp8_e4m3fn.safetensors`（Content-Length 20.43GB；教程另列 bf16 40.9GB）+ `text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors` + `vae/qwen_image_vae.safetensors` | `UNETLoader` + `CLIPLoader`（type=`qwen_image`）+ `VAELoader`；模板搭配 `EmptySD3LatentImage`、`ModelSamplingAuraFlow` |
| Qwen-Image-2512 | 2025-12 的 Qwen-Image 更新，官方教程强调人物真实感、自然细节与文字版式 | 按 2512 教程页下载的拆分文件 | 同上系列 |
| Qwen-Image-2.1 | 单个 checkpoint 同时覆盖文生图与指令编辑，原生 2K 输出、带 alpha 通道，最多 16 个参考图槽位；提供 int8 (convrot) 与 bf16 权重 | `diffusion_models/qwen_image_2.1_int8_convrot.safetensors`（模板加载的低内存版）或 bf16；文本编码器 `qwen3vl_8b_int8_convrot.safetensors`；VAE `qwen_image_2.1_vae_bf16.safetensors` | 官方模板的拆分式加载；具体 `type` 以模板为准 |

官方 Qwen-Image 教程给出了一个 RTX 4090D 24GB 的参考表：fp8_e4m3fn 模型占 86% 显存，首次生成约 94 秒、第二次约 71 秒；加 lightx2v 8 步 LoRA 后首次约 55 秒、第二次约 34 秒；蒸馏版 fp8 首次约 69 秒、第二次约 36 秒。这是官方在 24GB 卡上的实测，不是 8GB 上的数据，但足以说明 Qwen-Image 不属于“8GB 原生舒适区”。

### 高效双语家族：Z-Image 与 Z-Image-Turbo

Z-Image（造相）是阿里巴巴通义实验室的 6B 模型，采用 Scalable Single-Stream DiT（S3-DiT），强调写实质感、中英文文字渲染与提示词推理。官方教程列出 Base 与 Turbo 两个方向：

| 模型 | 官方教程要点 | 组成 | 加载器 |
|---|---|---|---|
| Z-Image（Base） | 非蒸馏基础模型，供微调与二次开发 | `diffusion_models/z_image_bf16.safetensors` + `text_encoders/qwen_3_4b.safetensors` + `vae/ae.safetensors` | 官方模板：`UNETLoader` + `CLIPLoader`（模板中 type=`lumina2`）+ `VAELoader` |
| Z-Image-Turbo | 蒸馏版，官方说明 8 NFE、可在 16GB 显存消费级设备运行 | `diffusion_models/z_image_turbo_bf16.safetensors`（Content-Length 12.31GB）+ 同一个 `qwen_3_4b.safetensors` + `ae.safetensors` | 同上；模板 KSampler 为 8 步、CFG 1、`res_multistep` + `simple` |

官方对 Z-Image-Turbo 的口径是“16GB 显存消费级设备”，8GB 低于这个目标线；能跑与否取决于量化权重、系统内存、ComfyUI 的卸载策略以及你能接受的耗时。官方模板里 `CLIPLoader` 的 `type` 是 `lumina2`，这不是笔误，而是该文本编码器在 v0.49 中的架构映射名；加载器类型必须跟模板一致。

## 加载器节点：当前名称与输入输出

下表按 docs.comfy.org 的 Built-in Nodes 页面与 v0.49.0 `nodes.py` 核对。UI 标题与内部类名不一定相同，写文档和排错时两个都要认识。

| UI 标题 | 内部类 | 关键输入 | 输出 |
|---|---|---|---|
| Load Checkpoint | `CheckpointLoaderSimple` | `ckpt_name`（扫描 `models/checkpoints`） | `MODEL`, `CLIP`, `VAE` |
| Load Checkpoint With Config | `CheckpointLoader` | `config_name`, `ckpt_name` | `MODEL`, `CLIP`, `VAE`；v0.49 标记为 deprecated，新工作流不用 |
| Load Diffusion Model | `UNETLoader` | `unet_name`（扫描 `models/diffusion_models`），`weight_dtype` | `MODEL` |
| Load CLIP | `CLIPLoader` | `clip_name`（扫描 `models/text_encoders`），`type`，可选 `device` | `CLIP` |
| Load CLIP (Dual) | `DualCLIPLoader` | `clip_name1`, `clip_name2`, `type`，可选 `device` | `CLIP` |
| Load VAE | `VAELoader` | `vae_name`（扫描 `models/vae`） | `VAE` |
| Load CLIP Vision | `CLIPVisionLoader` | `clip_name`（扫描 `models/clip_vision`） | `CLIP_VISION` |

几个容易看漏的细节：

- `UNETLoader` 的 `weight_dtype` 在 v0.49 提供 `default`、`fp8_e4m3fn`、`fp8_e4m3fn_fast`、`fp8_e5m2` 四项，它是高级选项。`fp8_e4m3fn_fast` 在源码中除设置 `torch.float8_e4m3fn` 外还打开了 `fp8_optimizations`。
- `CLIPLoader` 的 `type` 列表很长，v0.49 含 `stable_diffusion`、`sd3`、`flux2`、`qwen_image`、`flux3`、`lumina2` 等。选错 `type` 不是“效果差一点”，通常直接报架构不匹配或张量维度错误。
- `CLIPTextEncode` 的 `clip` 输入为 `None` 时，v0.49 源码会抛出：`ERROR: clip input is invalid: None`，并提示 checkpoint 可能不含有效的 CLIP。看到这句话先查 checkpoint 与 `CLIPLoader`，不要先改提示词。
- `Load CLIP Vision` 只在需要视觉条件的工作流里接；文生图工作流挂上它不会提升画质，反而多占内存。

## 模型目录：文件放哪里，由谁扫描

ComfyUI v0.49（`folder_paths.py`）对主要目录的映射如下：

| 逻辑类型 | 实际扫描目录 | 谁读取 |
|---|---|---|
| `checkpoints` | `models/checkpoints` | `Load Checkpoint` |
| `diffusion_models` | `models/diffusion_models` 与旧名 `models/unet` | `Load Diffusion Model` |
| `text_encoders` | `models/text_encoders` 与旧名 `models/clip` | `Load CLIP` / `Load CLIP (Dual)` |
| `vae` | `models/vae` | `Load VAE` |
| `clip_vision` | `models/clip_vision` | `Load CLIP Vision` |
| `embeddings` | `models/embeddings` | `embedding:名称` 提示词语法（Ch 06） |
| `upscale_models` | `models/upscale_models` | `Load Upscale Model`（Ch 09） |
| `loras` | `models/loras` | LoRA 加载器（Ch 10） |
| `controlnet` | `models/controlnet` 与 `models/t2i_adapter` | ControlNet 加载器（Ch 11） |

目录映射解释了大多数“我明明下载了，下拉框里没有”的问题：单个 Flux fp8 checkpoint 放在 `checkpoints/`，只能在 `Load Checkpoint` 里看到，不会出现在 `Load Diffusion Model`；反过来，`flux1-dev.safetensors` 放在 `diffusion_models/`，`Load Checkpoint` 也不会列出它。ComfyUI 在启动和刷新节点时扫描目录，运行中复制文件后按 `r` 刷新节点定义或重启服务。

## 精度与量化：fp16、bf16、fp8、原生量化与 GGUF

讨论精度前先分三个层次，混在一起就会得出错误结论：

1. **权重存储精度**：模型文件里每个参数用几位表示。bf16/fp16 是 2 字节，fp8 是 1 字节，int8 对应用 1 字节定点存储，w6a8/nvfp4 等是更低比特或混合精度方案。
2. **计算精度**：矩阵乘法、注意力在什么 dtype 上算。v0.49 有 `ModelComputeDtype` 节点，可取 `default`、`fp32`、`fp16`、`bf16`；它与权重存储精度是两件事。
3. **量化算法**：同一句“fp8”背后可能是不同缩放策略；同一句“int8”可能是原生 convrot，也可能是社区量化。文件扩展名不能替代模型卡。

官方口径里可以直接引用的事实：

- **Flux.1 fp8 checkpoint**：官方教程说明它是原 fp16 版本的量化版，“质量在某种程度上低于 fp16，但需要更少显存，并且只需安装一个文件”。
- **Flux.1 文本编码器**：低显存用 `t5xxl_fp8_e4m3fn.safetensors`，显存大于 32GB 才推荐 `t5xxl_fp16.safetensors`。
- **Flux.2 Dev**：官方教程注明工作流使用量化权重（`flux2_dev_fp8mixed`）。
- **Flux 3 Klein**：单文件有 bf16、int8 (convrot)、nvfp4 三种构建；模板默认加载 int8 以压低内存占用，显存超过 24GB 时教程建议换 bf16 并配合 bf16 prompt upsampler，因为 bf16 对长提示的遵循更好。
- **Qwen-Image-2.1**：官方同时提供 int8 (convrot) 与 bf16 扩散模型、文本编码器；模板加载 int8 低内存版。
- **Qwen-Image 教程**：fp8_e4m3fn 是教程主推的本地权重，bf16 为 40.9GB，文生图工作流可使用 8 步 LoRA 或蒸馏版降低采样时间。

**GGUF 要单独说。** docs.comfy.org 的模型概念页明确写着：ComfyUI 不原生支持 GGUF 模型，需要安装社区自定义节点（例如 `ComfyUI-GGUF`）。ComfyUI 仓库 README 的 Troubleshooting 段落更直接：建议移除所有 GGUF 相关节点和模型，改用 ComfyUI 原生格式如 convrot int8 或 w6a8，并称原生格式“快 2 倍以上”。这两处口径合起来说明：GGUF 不是 ComfyUI 的官方主力路径；它可能帮你把模型塞进更小显存，但会引入额外节点、额外转换步骤和性能不确定性。本课主线不使用 GGUF；如果要用，把它当作需要单独基准测试的实验分支（Ch 22），不要和原生精度混为一谈。

## 8GB 选型策略：真实边界与必须实测的部分

先给结论：**8GB 显存可以稳定做图片阶段的基础工作流，但不同模型家族的“稳定”含义差别很大。** 下面是基于官方文件体积、官方教程说明与常见硬件约束做的规划判断，不是本机实测结果。

| 模型家族 | 典型磁盘权重 | 8GB 显存下的判断（规划级） | 你必须自己测什么 |
|---|---|---|---|
| SD1.5 | 单 checkpoint 2.13GB | 最稳的日常主力；官方教程称其在 6GB 级消费卡上运行顺畅，512×512 直接生成压力小 | 512/768 下的耗时与峰值显存；LoRA/ControlNet 叠加后的余量 |
| SDXL | base checkpoint 6.94GB | 可以跑，但单文件接近 8GB，文本编码器与激活值时需要卸载；批量或多 ControlNet 会吃紧 | 1024×1024 的首次/二次耗时、是否触发系统内存换页、峰值显存 |
| Flux.1（fp8 单文件或拆分 fp8 T5） | fp8 单文件 17.25GB；或拆分扩散模型 + 4.89GB 的 T5 fp8 | 权重总量明显超过 8GB，必须依赖卸载/流式加载；能跑也往往以速度换空间 | 系统内存是否 ≥16GB、是否频繁换入换出、实际每张耗时是否可接受 |
| Qwen-Image（fp8） | 扩散模型 20.43GB + 文本编码器 + VAE | 官方 24GB 卡 benchmark 都占到 86% 显存；8GB 不适合作为首选，除非你接受极慢的卸载或使用云端 | 在租用 24GB GPU 上跑官方模板，再决定是否值得本地尝试 |
| Z-Image-Turbo | bf16 扩散模型 12.31GB + 文本编码器 + VAE | 官方目标线是 16GB 显存；8GB 低于目标线，需量化或卸载并实测 | 8 步模板加载后的峰值显存、是否 OOM、单张耗时 |
| Flux.2 / Flux.3 Klein | 教程模板本身即量化权重（fp8mixed / int8 convrot） | 教程默认按较低内存构建，但权重仍远大于 8GB；以卸载与量化为前提 | 模板能否完整加载、文本编码器是否常驻、生成时间 |

**不要把磁盘体积当成显存峰值。** 权重可以按 ComfyUI 的显存管理策略在 GPU、系统内存、磁盘之间搬运；README 甚至给出“4GB 显存 + 8GB 内存也能跑最大开源模型，利用异步权重流式加载”的能力描述。但“能跑”不等于“交互流畅”：当权重放不进显存时，每一步都要在 PCIe 或内存与显存之间搬数据，耗时会上升一个量级。8GB 用户的正确流程是：

1. 先用 SD1.5 在 512×512 上建立基线，记录耗时与显存。
2. 试 SDXL 的 1024×1024，观察首次运行（含加载）与第二次运行（缓存热）的差别。
3. 对 Flux/Qwen/Z-Image，先在云端或租用 GPU 上跑通官方模板，确认工作流与提示词值得，再决定本地是否用卸载硬扛。
4. 任何“我这边 8GB 能跑”的结论，必须附带显卡型号、系统内存、权重精度、分辨率、步数和耗时；没有这些条件的结论不可复现。

`nvidia-smi` 的验证方法（未在本机实测，理论预期行为）：跑任务时另开终端执行 `nvidia-smi -l 2` 观察显存；Linux 可用 `watch -n 1 nvidia-smi`。看两个数字：进程显存占用和 GPU 利用率。如果显存接近 8GB 而利用率很低、系统内存占用飙升，通常说明在卸载换页，而不是 GPU 在算。

### 官方文件体积速查（磁盘口径）

下表全部来自 Hugging Face 仓库文件的 `Content-Length` 响应头，2026-12-17 核对。单位换算按 1GB = 10^9 字节；同样的数字用 GiB 表示会小约 7%。

| 文件 | 字节数 | 十进制 GB | 典型用途 |
|---|---:|---:|---|
| `v1-5-pruned-emaonly-fp16.safetensors` | 2,132,696,762 | 2.13 | SD1.5 全量 checkpoint |
| `sd_xl_base_1.0.safetensors` | 6,938,078,334 | 6.94 | SDXL base checkpoint |
| `512-inpainting-ema.safetensors` | 5,214,662,094 | 5.21 | SD2.1 inpainting checkpoint（Ch 08） |
| `flux1-dev-fp8.safetensors` | 17,246,524,772 | 17.25 | Flux.1 Dev fp8 单文件 checkpoint |
| `t5xxl_fp8_e4m3fn.safetensors` | 4,893,934,904 | 4.89 | Flux 低显存文本编码器 |
| `clip_l.safetensors` | 246,144,152 | 0.25 | Flux / SDXL 的 CLIP-L 文本编码器 |
| `qwen_image_fp8_e4m3fn.safetensors` | 20,430,635,136 | 20.43 | Qwen-Image fp8 扩散模型 |
| `z_image_turbo_bf16.safetensors` | 12,309,866,400 | 12.31 | Z-Image-Turbo bf16 扩散模型 |

“磁盘小”不等于“显存小”：以 Flux 为例，fp8 单文件 17.25GB 指的是把扩散模型与文本编码器等打包后的磁盘体积；拆分方案里每个组件单独可量化，但运行时仍要同时满足激活值与模型调度。看体积时一定要连同文件名一起看，别只看“17GB 比 2GB 大”这一层。

### 8GB 选型决策树

```
你要做什么？
├─ 先稳定跑通文生图、练提示词/LoRA/ControlNet
│    └─ SD1.5（512×512）：2.13GB，8GB 最稳；配合 Ch 09 放大
├─ 想要 1024 细节、又不想离开本地
│    └─ SDXL（base 6.94GB）：单批、1024×1024，接受首次加载与卸载
├─ 想试现代 DiT 的提示词遵循/文字渲染
│    ├─ 本地只有 8GB：优先 Flux.1 fp8/拆分 fp8 T5，设为实验分支并实测耗时
│    └─ 有租用 GPU/云端：先跑官方 Qwen-Image、Z-Image、Flux 模板，再决定
└─ 需要可商用交付
     └─ 先看许可证：Flux.1 dev 非商业、Flux.1 schnell Apache-2.0、Qwen/Z-Image Apache-2.0、SD1.5/SDXL 各有 OpenRAIL 条款
```

这个决策树不是硬规则，只是把“先跑通、再升级、再上现代模型”的顺序固定下来。没有 SD1.5 基线时直接跳到 12GB 以上的 DiT 模型，很难分清问题出在提示词、采样参数、模型加载还是显存卸载。

### 8GB 实验记录模板

把下面表格抄进笔记；没有实测的格子留空，不要用别人的截图填写：

| 模型与精度 | 分辨率 | 步数/CFG | 系统内存 | 首次耗时 | 第二次耗时 | 峰值显存 | 是否 OOM/明显卸载 |
|---|---|---|---:|---:|---:|---:|---|
| SD1.5 fp16 | 512×512 | 20 / 7 |  |  |  |  |  |
| SDXL base fp16 | 1024×1024 | 20 / 7 |  |  |  |  |  |
| Flux fp8 单文件 | 1024×1024 | 20 / guidance 3.5 |  |  |  |  |  |
| Z-Image-Turbo bf16 | 1024×1024 | 8 / 1 |  |  |  |  |  |

Flux 的 guidance、Qwen/Z-Image 的 cfg 1 与步数只用于填表时提醒“不同家族参数不同”；具体以官方模板为准。真正判断体验的指标是第二次耗时与峰值显存，而不是第一次运行（首次包含磁盘加载）。

### 显存爆还是内存爆？

下面是排查顺序，属于理论预期行为，需要在你机器上用日志与任务管理器验证：

- **CUDA out of memory**：控制台出现 `torch.OutOfMemoryError` 或 `Allocation on device` 相关字样，通常说明 GPU 显存不足；ComfyUI 会尝试卸载或回退到 tiled VAE，若仍失败则任务中止。
- **系统卡死/进程被系统杀掉**：GPU 显存看似没满，但系统内存与交换分区被权重和卸载数据吃满；在 Linux 上可看 `dmesg` 的 OOM killer 记录，在 Windows 上看任务管理器的提交内存。解决办法是减少同时驻留的模型或换更小权重，而不是只调 GPU 参数。
- **没有报错但每步都很慢**：GPU 利用率低、显存接近上限、系统内存持续高位，通常是模型在显存与内存之间来回搬运。减少文本编码器/扩散模型精度或分辨率后对比耗时，才能确认。

## 模型来源、许可证与哈希意识

### 来源

本课优先使用官方教程直接链接的来源：

- Comfy-Org 在 Hugging Face 的模型仓库（例如 `Comfy-Org/Qwen-Image_ComfyUI`、`Comfy-Org/z_image_turbo`）与 Comfy-Org 的 workflow_templates。
- 模型原厂仓库（如 `black-forest-labs/FLUX.1-dev`、`Qwen/Qwen-Image`、`Tongyi-MAI/Z-Image-Turbo`、`stabilityai/stable-diffusion-xl-base-1.0`）。
- 有些模型是 gated 仓库：Flux.1 [dev] 需要登录 Hugging Face 并同意许可后才能下载；官方教程专门放了这一步的截图。

Civitai 等社区站点的微调 checkpoint 也可以用，但要把它视作第三方衍生品：记录原模型、下载日期、页面 URL、文件名与哈希；不要用来源不明的 `.pt`/`.ckpt` 权重文件，因为旧式 pickle checkpoint 在加载时可能执行代码，`.safetensors` 格式在这方面的风险面更小（参见 Hugging Face safetensors 文档）。

### 许可证

不同家族的许可证差别很大，而且同一家族的不同变体也可能不同：

| 模型 | 许可证线索 | 注意 |
|---|---|---|
| SD1.5 | CreativeML OpenRAIL-M（Hugging Face 标签 `creativeml-openrail-m`） | 商用前读条款与使用限制 |
| SDXL | OpenRAIL++（Hugging Face 标签 `openrail++`） | 与 SD1.5 不是同一份条款 |
| Flux.1 [dev] | 官方教程称非商业许可；Hugging Face 标签为 `other`，且为 gated 仓库 | 商用需另找授权；不要把它等同于 Apache-2.0 |
| Flux.1 [schnell] | Apache-2.0 | 与 [dev] 不同 |
| Flux 3 Klein | 官方教程标为 FLUX Kommunity License | 以仓库内 LICENSE 为准 |
| Qwen-Image / Qwen-Image-2.1 | Apache-2.0 | 仍要保留版权与许可声明 |
| Z-Image-Turbo | Hugging Face 标签 `apache-2.0` | 以仓库 LICENSE 为准 |

许可证不是“模型好不好用”的附注，而是交付物的一部分。团队项目至少保存：模型名、来源 URL、许可证名称、下载日期、SHA256。不要只写“网上下的”。

### 哈希

下载完成后计算 SHA256 并记录下来。Linux/macOS：

```bash
sha256sum models/checkpoints/v1-5-pruned-emaonly-fp16.safetensors
```

Windows PowerShell：

```powershell
Get-FileHash -Algorithm SHA256 .\models\checkpoints\v1-5-pruned-emaonly-fp16.safetensors
```

输出是一个 64 位十六进制串。为了核对命令输出格式，本机用一个小演示文件实际运行过一次（不是模型文件）：

```text
$ printf 'demo-model' > /tmp/demo.safetensors
$ sha256sum /tmp/demo.safetensors
0022fafe71a8ca2ca5f6bb0ddc0165781aee236bc0b398533b5637514c471cae  /tmp/demo.safetensors
```

你可以在 Hugging Face 文件页的 LFS 信息里核对官方哈希，或把首次下载的哈希写进 `models-manifest.md`，以后每次换盘、同步、重下都对比一次。哈希不匹配通常意味着下载中断、被代理改写或文件损坏，先别往 ComfyUI 里放。

## 失败案例：模型缺失与架构不匹配

**案例 1：下拉框为空。** 把 `flux1-dev-fp8.safetensors` 放进 `models/diffusion_models/`，然后打开 `Load Checkpoint`，列表里没有它。原因不是格式不支持，而是检查点目录与扩散模型目录分工不同。修正：checkpoint 版放 `checkpoints/` 用 `Load Checkpoint`；拆分版放 `diffusion_models/` 用 `Load Diffusion Model`。如果文件刚复制进去，按 `r` 刷新或重启。

**案例 2：checkpoint 里没有 CLIP。** 有些社区 checkpoint 是“纯扩散权重”，却放在 `checkpoints/` 目录或结构不完整。`Load Checkpoint` 能加载出 `MODEL`，但 `CLIP` 输出为空；接上 `CLIPTextEncode` 后源码抛出 `ERROR: clip input is invalid: None`。修正：改用拆分式加载，明确给 `CLIPLoader` 指定匹配的文本编码器与 `type`。

**案例 3：文本编码器 `type` 选错。** Qwen-Image 模板中 `CLIPLoader` 的 `type` 是 `qwen_image`，Z-Image-Turbo 模板中是 `lumina2`。如果沿用新建 `CLIPLoader` 的默认值 `stable_diffusion`，模型结构与文本编码器不匹配，轻则报错，重则编码出无意义的条件。修正：从官方模板拖入对应家族的加载器，保留其中的 `type`。

**案例 4：VAE 不配套。** 用 SD1.5 的 VAE 解码 Flux 的 latent，或用 `ae.safetensors` 解码 Qwen-Image 的 latent，常见表现是报张量通道/尺寸错误、颜色完全错乱或输出黑图。每个拆分式家族都有自己的 VAE：Flux 用 `ae.safetensors`，Qwen-Image 用 `qwen_image_vae.safetensors`，Qwen-Image-2.1 用 `qwen_image_2.1_vae_bf16.safetensors`，Flux.2/Flux 3 用 `flux2-vae.safetensors`。修正：把“模型文件 → 文本编码器 → VAE → latent 布局”当作一组绑定资产，换模型时整组替换，不要只换扩散模型。

**案例 5：8GB 上硬上 fp16 T5XXL。** Flux 完整拆分方案里 `t5xxl_fp16.safetensors` 体积大，官方教程都标明只在显存大于 32GB 时推荐。8GB 用户照抄后看到频繁卸载、系统内存吃满，甚至因内存不足被杀进程。修正：按官方教程换 `t5xxl_fp8_e4m3fn.safetensors`，或直接用 fp8 checkpoint 版，并在记录里写清权重精度。

**案例 6：装了来源不明的 GGUF 节点。** 社区 GGUF 节点可能要求特定版本、额外依赖，并与官方节点的模型管理策略冲突；README 的排错建议就是移除 GGUF 节点与模型。修正：先在干净环境里用官方支持的格式验证工作流，再决定是否引入实验性量化。

## 底层机制：它是怎么运行的？

**1. 目录扫描与节点注册。** ComfyUI 启动时读取 `folder_paths.py` 里的映射，扫描模型目录并把文件名列表注入节点的下拉控件。`CheckpointLoaderSimple` 的 `ckpt_name` 选项来自 `checkpoints` 列表；`UNETLoader` 的 `unet_name` 来自 `diffusion_models`（含旧 `unet`）列表；`CLIPLoader` 来自 `text_encoders`（含旧 `clip`）列表；`VAELoader` 来自 `vae` 列表。这就是为什么放对目录比改文件名更重要。

**2. checkpoint 拆分。** `Load Checkpoint` 调用 `load_checkpoint_guess_config`，从 state dict 的键名推断模型架构，输出 `(MODEL, CLIP, VAE)` 三元组。它省去了你手动选配置的步骤，代价是“打包成什么样就只能怎么用”：想换 VAE 或只量化文本编码器，得改用拆分节点。

**3. 拆分加载与精度参数。** `UNETLoader` 把 `weight_dtype` 翻译成 `model_options`：`fp8_e4m3fn` 设置 `dtype=torch.float8_e4m3fn`，`fp8_e4m3fn_fast` 额外设置 `fp8_optimizations=True`，`fp8_e5m2` 设置 `torch.float8_e5m2`，`default` 不覆盖。随后 `load_diffusion_model` 按模型文件的配置加载权重并交给模型管理器。`CLIPLoader` 与 `DualCLIPLoader` 则把 `type` 映射到对应的 `CLIPType`，决定用 CLIP-L、CLIP-G、T5XXL、Qwen-VL 还是 Mistral 的分词与编码实现。

**4. 显存管理的延迟加载。** 一条工作流里不是所有模型同时驻留。执行引擎按依赖求值：文本编码时加载 CLIP，采样时加载扩散模型并让 CLIP 让出显存，解码时加载 VAE。模型管理器根据可用显存决定常驻、卸载到内存或流式加载；README 把“smart VRAM and RAM management, model offloading”和异步权重流式加载列为核心特性。这解释了两个现象：

- 第一次运行比第二次慢：首次要从磁盘加载权重并可能触发显存布局调整。
- 切换模型后首次运行变慢：上一套权重被换出，新权重需要重新加载；多套大模型交替测试时尤其明显。

**5. latent 布局与模型家族绑定。** 标准 SD1.5/SDXL 的 VAE 把像素压缩 8 倍、latent 为 4 通道；`EmptyLatentImage` 生成 `[B, 4, H//8, W//8]`。`EmptySD3LatentImage` 生成 16 通道、空间压缩 8 倍的 latent，Flux、Qwen-Image、Z-Image 的官方模板都用它作为起点。扩散模型、文本编码器、VAE、latent 布局四者必须来自同一家族；这也是“架构不匹配”类错误常常在 VAE Decode 或第一次去噪时才暴露的原因——前面的节点只是搬运张量，直到真正做运算才发现通道数或维度对不上。

## 对比与取舍

| 选择 | 得到什么 | 放弃什么 | 适合场景 |
|---|---|---|---|
| 打包式 checkpoint | 一个文件、三个输出，节点图简单；SD1.5/SDXL 生态成熟 | 不能按部件换精度、换 VAE 或追踪许可；大模型单文件巨大 | 入门、8GB 日常 SD1.5/SDXL、固定风格 |
| 拆分式加载 | 独立选扩散模型/文本编码器/VAE，可分别量化与替换；许可清晰 | 节点更多、文件配对容易出错；首次配置慢 | Flux、Qwen-Image、Z-Image、多模型复用同一编码器/VAE |
| fp16/bf16 | 画质上限高、行为可预期；bf16 动态范围更宽 | 体积大；8GB 上容易触发卸载或 OOM | SD1.5/SDXL；大显存跑 Flux/Qwen bf16 |
| fp8 / int8 convrot | 权重体积约减半或更低，官方模板与教程主推的低显存路径 | 质量可能略降；不同 GPU 对低精度算子的支持不同 | 8–24GB 本地；官方已提供量化权重的模型 |
| GGUF 社区路径 | 社区转换、可做更低比特量化 | 非原生；需自定义节点；README 建议移除；性能需单独测 | 仅在明确知道代价并做基准后实验 |
| SD1.5 | 快、稳、生态最大、512 够用 | 复杂构图、文字、现代质感弱 | 8GB 入门、大量 LoRA/ControlNet 练习 |
| SDXL | 1024 细节与构图优于 SD1.5，checkpoint 生态仍丰富 | 6.94GB 单文件，8GB 上需要管理卸载 | 8GB 上的进阶图片主力 |
| Flux / Qwen / Z-Image | 提示词遵循、文字渲染、写实质感强 | 权重远超 8GB，依赖量化/卸载或云端 | 租用 GPU、云端，或愿意用时间换空间的本地实验 |

## 踩雷集锦

1. **“模型越大越好，8GB 也能硬跑” → 能加载不等于能交互使用。**
   权重超过显存时会卸载到内存甚至磁盘，每一步都在搬数据；先确认官方目标显存与权重体积，再用 `nvidia-smi` 测峰值与耗时。

2. **“文件放 `models/` 根目录就行” → 每个加载器只扫描自己的子目录。**
   `Load Checkpoint` 看 `checkpoints/`，`Load Diffusion Model` 看 `diffusion_models/`，`Load CLIP` 看 `text_encoders/`（兼容旧 `clip/`），`Load VAE` 看 `vae/`。放错目录就是下拉框为空或缺少模型。

3. **“fp8 是精确的 8 位浮点，所以一定比 fp16 快、画质一样” → 量化有质量与硬件两重代价。**
   官方 Flux 教程明确说 fp8 checkpoint 质量略低于 fp16；低精度算子在不同 GPU/PyTorch 组合上的实际速度也要实测。`weight_dtype` 是加载时选择，不是无损开关。

4. **“GGUF 是 ComfyUI 原生支持的格式” → 官方文档与 README 都不推荐。**
   文档说需要安装 `ComfyUI-GGUF` 等社区节点；README 排错段直接建议移除 GGUF 节点与模型，改用 convrot int8、w6a8 等原生格式。学习阶段先用官方路径。

5. **“换了扩散模型，VAE 和文本编码器可以沿用旧的” → 每个家族绑定自己的组件。**
   Flux 用 `ae`/`flux2-vae`，Qwen-Image 用 `qwen_image_vae`，Z-Image 用 `ae`，Flux 3 用 `flux2-vae`；文本编码器 `type` 也要同步。混用最常见的结果是报维度错误、颜色错乱或黑图。

6. **“下载页写着模型名，就等于知道许可证” → 同名不同变体，许可证可能完全不同。**
   Flux.1 [dev] 非商业、[schnell] Apache-2.0；SDXL 是 OpenRAIL++ 而非 SD1.5 的 OpenRAIL-M。把许可证链接与哈希一起存档。

## 进阶：再往深一层

**按部件做精度组合。** 拆分式加载的真正价值是混合精度：例如 Flux.1 完整方案可以扩散模型用 fp16/bf16、T5 文本编码器用 fp8，或者只把文本编码器放 CPU（`CLIPLoader` 的 `device=cpu` 高级选项）以释放显存。代价是每次文本编码可能变慢，且需要确认节点把张量正确搬到对应设备。

**理解 `ModelComputeDtype`。** v0.49 的 `ModelComputeDtype` 节点可以在不换权重文件的前提下改变计算 dtype（`default`/`fp32`/`fp16`/`bf16`）。它适合做精度排错（例如怀疑某个算子在 fp16 下溢出），不是免费的加速开关。

**给模型资产做清单。** 至少记录：家族与型号、文件相对路径、来源 URL、许可证、SHA256、文件字节数、加载节点与关键参数（如 `type`、`weight_dtype`）、在你的硬件上的首次/二次耗时与峰值显存。Ch 21 会把单模型清单扩展成依赖管理，Ch 27 会把它并入可复现工作流包。

**量化不是只有一种。** 原生格式里已经出现 convrot int8、w6a8、nvfp4 等名字（见 README 与 Flux 3/Qwen-Image-2.1 教程），它们的实现、支持 GPU 与质量曲线各不相同。看到社区说的“4bit 能跑”时，先问是哪种格式、哪套加载器、在哪个模型上测的，再决定是否进入自己的主工作流。

## 动手练习

1. 打开你的 `models/` 目录，按本章表格画一张目录树，标出每类目录对应的加载节点。验收：能用一句话解释为什么 `flux1-dev-fp8.safetensors` 放在 `checkpoints/` 时不会出现在 `Load Diffusion Model` 的下拉里。
2. 从官方教程任选两个家族（例如 SD1.5 与 Z-Image-Turbo），在纸上画出它们的节点图，标出每个加载器的输出类型与关键 `type`/`weight_dtype`。验收：不看笔记能说出 `DualCLIPLoader` 与 `CLIPLoader` 分别出现在哪个家族的模板里。
3. 对已有的任意一个模型文件计算 SHA256，把文件名、来源 URL、许可证、哈希与字节数写入 `models-manifest.md`。验收：哈希为 64 位十六进制；文件与实际字节数一致（Linux 可用 `stat -c %s` 核对）。
4. 找一张你打算用的模型卡，列出它的许可证与隐藏条件（是否 gated、是否禁止商用、是否要求保留声明）。验收：能回答“这个模型生成的图能否用于你的目标场景”。
5. 只有在你有可用 GPU 时：用 SD1.5 跑一张 512×512，再用 `nvidia-smi` 记录峰值显存与两次运行耗时；然后换 SDXL 1024×1024 重复一次。验收：记录中包含显卡型号、系统内存、权重精度、耗时与是否发生卸载。没有 GPU 就跳过运行，写下你要在云端验证的相同清单。

## 本章重点整理

- 一个图片模型由扩散模型、文本编码器、VAE 组成；打包式 checkpoint 三合一，拆分式模型分别加载，CLIP Vision 只在视觉条件工作流里使用。
- 2026-12 官方教程覆盖的主流图片家族包括 SD1.5、SDXL、Flux.1/Flux.2/Flux.3 Klein、Qwen-Image 系列、Z-Image/Z-Image-Turbo；各家族的加载器与 `type` 以官方模板为准。
- `Load Checkpoint`、`Load Diffusion Model`、`Load CLIP`、`Load CLIP (Dual)`、`Load VAE`、`Load CLIP Vision` 各自只扫描固定目录；旧目录名 `unet`/`clip` 仍被兼容。
- 精度要分权重存储精度、计算精度与量化算法；官方提供 fp8、int8 convrot、w6a8、nvfp4 等路径，GGUF 属于社区自定义节点路线，官方 README 建议移除。
- 8GB 显存对 SD1.5 最友好，对 SDXL 可行但需管理卸载，对 Flux/Qwen/Z-Image 属于低于官方舒适目标线的场景，必须依赖量化/卸载或云端，并实测耗时。
- 模型文件体积是磁盘指标，不是显存峰值；峰值显存、系统内存与首次/二次耗时都要实测记录。
- 来源、许可证、SHA256 与加载参数应当和模型一起归档；同名不同变体的许可证可能完全不同。

## 自我检核

- [ ] 不看笔记，能画出 checkpoint 与拆分式加载各自的节点连线，并指出哪三个部件必须成套匹配吗？
- [ ] 为什么 Flux 的官方模板用 `DualCLIPLoader`，而 Z-Image-Turbo 模板用单输入 `CLIPLoader`？两者的 `type` 分别是什么？
- [ ] 如果把 `flux1-dev.safetensors` 复制到 `models/checkpoints/`，会出现什么现象，为什么？
- [ ] `UNETLoader` 的 `weight_dtype` 与 `ModelComputeDtype` 节点的 `dtype` 分别改变什么？
- [ ] 官方对 GGUF 的两处口径分别是什么？你会如何处理一个只有 GGUF 版本的模型？
- [ ] 8GB 显存下，为什么“文件 2GB 的模型”和“文件 12GB 的模型”不可以用同一句“能不能跑”回答？你会记录哪些指标？
- [ ] 举出两个许可证不同但名字相近的 Flux 变体，并说明各自的使用边界。
- [ ] 为什么 VAE 不匹配的问题有时到 `VAEDecode` 才暴露？

## 延伸阅读

- **[ComfyUI Models: Files, Folders, and Loader Nodes](https://docs.comfy.org/basic-concepts/models)**
  - 读“Models in plain terms / Use models in ComfyUI / Common issues”三段，尤其是 GGUF 的 FAQ 与“模型找不到”的排查步骤；能学到官方对模型目录、刷新与额外路径的定义。前提：已安装 ComfyUI 并见过一次空模型列表。
- **[ComfyUI GitHub README](https://github.com/Comfy-Org/ComfyUI)**
  - 读 Features、Installing、Troubleshooting 三节；能核对当前版本对模型格式、量化、GGUF 与显存管理的官方口径。前提：能阅读英文技术 README。
- **[FLUX.1 Text-to-Image in ComfyUI](https://docs.comfy.org/tutorials/flux/flux-1-text-to-image)**
  - 读 Flux.1 Dev/Schnell 的拆分安装、`DualCLIPLoader` 配置与 FP8 checkpoint 对比；能学到“完整方案 vs 量化单文件”的取舍与低显存建议。前提：已读本章加载器表与 Ch 03。
- **[Qwen-Image in ComfyUI](https://docs.comfy.org/tutorials/image/qwen/qwen-image)**
  - 读“Model Download / VRAM Usage Reference / Workflow Instructions”；能学到 20B 级模型的文件组成、24GB 实测参考与 `CLIPLoader` 的 `type` 用法。前提：了解 latent 与文本编码器的基本概念。
- **[Z-Image-Turbo in ComfyUI](https://docs.comfy.org/tutorials/image/z-image/z-image-turbo)**
  - 读模型下载、目录结构与设置网格说明；能核对 6B 模型的拆分文件、官方 16GB 目标线与 8 步模板参数。前提：已读 Ch 04 的采样参数。
- **[Hugging Face Safetensors 文档](https://huggingface.co/docs/safetensors/index)**
  - 读格式简介与安全说明；能理解为什么优先使用 `.safetensors` 而不是来源不明的 pickle checkpoint。前提：知道文件格式与反序列化风险的基本区别。

→ [Ch 06 提示词与条件：CLIP、正负条件、权重语法与单变量实验](./06-prompts-and-conditioning.md)
