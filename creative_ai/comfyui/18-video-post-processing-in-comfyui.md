# Ch 18 视频后期：补帧、超分、修复与编码交付

> **目标**：知道生成后的视频该补什么、不该补什么，能在 ComfyUI 内完成补帧、超分、对象移除与编码，能判断哪些工作应交给外部剪辑软件，并能在 8GB 条件下分段处理。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）与 docs.comfy.org 在 2026-12-17 的页面为基线，默认 NVIDIA 8GB 显存。本机没有可用的 NVIDIA 驱动，也没有安装 ComfyUI；凡涉及节点实际运行、显存占用、耗时或输出文件的行为，均标注“未在本机实测，理论预期行为”，并给出读者侧验证方法。节点名、模型文件名与默认参数来自官方教程、官方 workflow JSON 与 ComfyUI v0.49.0 源码。

## 为什么需要这个？

生成的视频通常不是交付规格：不少模板输出 16fps 或 24fps，分辨率是 640×640、768×512 或 1280×704；镜头里可能有闪烁、锯齿、压缩感、多余物体或背景瑕疵。后期阶段要解决的是三类问题：

1. **时间**：帧率太低导致运动卡顿，或者片段节奏需要更流畅。
2. **空间**：分辨率不够、细节糊、压缩痕迹明显。
3. **内容**：画面里有不想出现的物体、阴影或物理交互。

在 ComfyUI 原生支持这些工具之前，创作者通常要把片段导出到外部工具做 RIFE 补帧、Topaz 超分或手工擦除。现在 ComfyUI 提供了 FILM/RIFE 补帧、SeedVR2/RelayVSR 超分、VOID 视频修复等模板，但每条路线的输入输出、显存代价和适用边界不同。把它们混在一起“全开”，往往得到更锐但更假、更流畅但更抖的成片。

## 先建立直觉

把后期想成一条可选流水线，不是每个节点都必须开：

```
生成片段
   │
   ├─ 需要移除物体/修复内容？ → VOID（SAM3 mask + 两遍扩散）
   │
   ├─ 需要更高分辨率？       → SeedVR2 / RelayVSR / FlashVSR
   │
   ├─ 需要更高帧率？         → FILM / RIFE 补帧
   │
   └─ 需要交付文件？         → Create Video → Save Video
                                      │
                                      ▼
                              外部剪辑 / 调色 / 音频 / 字幕
```

先定义术语：

- **帧插值（frame interpolation）**：在已有帧之间生成中间帧，提高 fps 或平滑运动；不创造新的叙事动作。
- **视频超分（video super-resolution）**：提高单帧分辨率，同时尽量保持帧间一致。
- **视频修复（video inpainting）**：根据 mask 移除或替换视频中的内容，并补出跨帧一致的背景。
- **保守超分（conservative upscale）**：尽量保留原片结构与细节，少发明内容；适合档案、真实素材和需要忠实的镜头。
- **创意超分（creative upscale）**：会重绘和增强细节，锐利但可能产生幻觉与闪烁；适合风格化或 AI 生成素材。
- **编码（encoding）**：把帧序列压成 MP4/WebM/MOV 等容器；fps、码率、CRF、色彩空间都在这一步确定。

## 帧插值：FILM 与 RIFE

### 官方模板与模型

ComfyUI 官方的 Frame Interpolation 模板使用 FILM 或 RIFE 模型，把片段插值到更高帧率。模型放在：

```
ComfyUI/models/frame_interpolation/
├── film_net_fp16.safetensors
├── rife_v4.25.safetensors
├── rife_v4.25_heavy.safetensors
├── rife_v4.25_lite.safetensors
├── rife_v4.26.safetensors
└── rife_v4.26_heavy.safetensors
```

官方页面明确说明：该工作流包含自定义节点，需要先用 ComfyUI Manager 安装；当前模板默认加载 `film_net_fp16.safetensors`。官方 workflow JSON 里的节点类型包括 `FrameInterpolationModelLoader`、`FrameInterpolate`、`GetVideoComponents`、`CreateVideo` 与 `ComfyMathExpression`；UI 显示名可能随节点包版本变化，以你当前模板为准。

### 节点链

```
Load Video (VIDEO)
   │
   ▼
Get Video Components (images, fps)
   │
   ├──────────────┐
   ▼              ▼
FrameInterpolationModelLoader → FrameInterpolate (factor=2)
                                  │
                                  ▼
                         Create Video (new fps)
                                  │
                                  ▼
                              Save Video
```

模板的核心参数是插值倍数（`FrameInterpolate` 的倍数，默认 2）和输出 fps。模板用 `ComfyMathExpression` 计算 fps 与帧数关系，默认表达式是 `min(abs(b), 16) * a` 一类形式；不同模板版本可能不同，别只抄常数，要理解它在算“原 fps × 倍数”。

### 时长与帧数的关系

假设原片 81 帧@16fps（约 5.06 秒），插值 2 倍：

- 新帧数约为 `(81 - 1) × 2 + 1 = 161` 帧。
- 新 fps 应设为 `16 × 2 = 32` fps，这样时长约为 `161 ÷ 32 ≈ 5.03` 秒，与原片接近。
- 如果只把帧数变多、fps 仍设 16，时长会变成约 10 秒，音频会不同步。

这是后期最常见的错误之一：**补帧改的是采样密度，不是叙事时长。** 要改变时长，应该用剪辑变速或重新生成，而不是只改插值倍数。

### 什么时候该补帧

- 16fps 生成片段在平移、摇镜、人物行走时出现明显台阶感。
- 你需要 24/30/60fps 的交付规格，但不想重新生成。
- 片段动作简单、遮挡少、背景纹理不过密。

不适合补帧的情况：

- 快速挥手、交叉肢体、透明物体、细密纹理、强运动模糊；插值模型容易产生鬼影或肢体扭曲。
- 动作本身缺失或跳变；补帧只能补中间帧，不能补“人物从坐着到站起”的缺失动作。
- 原片已经有严重闪烁；补帧可能把闪烁复制成更密的闪烁。

## 视频超分：SeedVR2、RelayVSR 与 FlashVSR

官方 Video Upscaling 页面把路线分成质量模式、速度模式、AI 视频修复、档案修复与 CGI 等。当前页面列出的本地/合作模型包括 SeedVR2、FlashVSR、RelayVSR、Topaz、HitPaw、Fast GAN、Wan 2.2 等；这里只展开与本地 ComfyUI 工作流最相关的三条。

### SeedVR2：一步扩散式修复与超分

SeedVR2 是 ByteDance Seed 的一步扩散视频修复模型，官方文档说明它同时支持图像与视频，提供 3B 与 7B 两种规模，以及 FP16、FP8、INT8、MXFP8、NVFP4 等量化版本；Apache 2.0 许可。3B 更轻，7B 质量更高但显存与时间更大。

官方 3B Int8 视频模板使用：

- 扩散模型：`seedvr2_3b_int8_convrot.safetensors`，放 `ComfyUI/models/diffusion_models/`。
- VAE：`seedvr2_ema_vae_fp16.safetensors`，放 `ComfyUI/models/vae/`。
- 关键节点：`UNETLoader`、`VAELoader`、`VAEEncode`、`KSampler`（1 步、CFG 1、`euler`/`simple`、denoise 1）、`VAEDecode`、`SeedVR2Preprocess`、`SeedVR2Conditioning`、`SeedVR2PostProcessing`、`SeedVR2TemporalChunk`、`SeedVR2TemporalMerge`、`ResizeImageMaskNode`、`GetVideoComponents`、`CreateVideo`、`Save Video`。
- 模板参数：`scale_multiplier` 默认 2；`denoise=1` 表示完整修复；`color_correction_method` 默认 `none`；可选 `trim_video` 与 `trim_start_time`/`duration`。
- 长视频：官方模板提示可开启 `trim_video`，分段超分后合并，避免 OOM 或变慢。

SeedVR2 的官方 troubleshooting 值得记住：如果 INT8 工作流输出全黑，按顺序尝试关闭 FlashAttention（用默认 attention 后端）、换同尺寸 FP16/FP8 checkpoint、确认扩散模型与 VAE 都完整下载、关闭 live preview 排除“只有预览黑”的情况。这些是官方页面列出的排查顺序，不是本机实测结果。

### RelayVSR：2x/4x 的流式超分

RelayVSR 是官方文档中的一步式 Wan2.2 5B 超分模型：大模型每隔 15 帧写一次参考 latent，小的 Flash decoder 根据这些 latent 和原始低清帧补出每一帧。帧率与音频原样通过，只改画面尺寸；缩放倍数由 checkpoint 决定，不是节点上的一个通用倍数。

- 2x：`relayvsr_x2_lightx2v_int8_convrot.safetensors` + `relayvsr_flash_vae_x2_fp32.safetensors`。
- 4x：`relayvsr_x4_int8_convrot.safetensors` + `relayvsr_flash_vae_x4_fp32.safetensors`。
- 2x 与 4x 的模型和 VAE 必须配对，混用会失败。
- 节点链：`Load Video` → `RelayVSR Video Upscaler` 子图（内部 `UNETLoader`、`VAELoader`、`RelayVSRConditioning`、`KSampler` 1 步、`GetVideoComponents`、`VSRDecode`、`CreateVideo`）→ `Save Video`。
- 官方模板用 `Video Slice` 把输入截到前 5 秒；更长片段要自己提高时长或分段。若 OOM，官方建议裁剪片段并分成多次处理。
- 模板输出到 `ComfyUI/output/video/`，节点 `Save Video` 前缀 `video/RelayVSR`。

### FlashVSR：速度优先，注意本地/云端边界

官方 Video Upscaling 页面把 FlashVSR 列为速度模式，并给出本地 720p→1080p 的参考时间；但 FlashVSR 的详情页是 WaveSpeed Partner Node，说明“All processing runs on ComfyCloud's infrastructure”，不需要本地 GPU。两处信息存在边界差异：视频总览页把本地与 API 路线放在一起比较，详情页则明确是合作节点。

实际选择时：

- 如果你要本地离线，先确认你当前版本的 ComfyUI 与节点包是否真的有 FlashVSR 本地工作流；不要在只有 Partner Node 的环境里找本地模型文件。
- 如果你有云端预算，FlashVSR 的定位是速度优先的保守超分；适合长片段或快速迭代。
- 需要严格本地、可复现时，优先 SeedVR2 3B 或 RelayVSR，并把模型/版本记录清楚。

## 视频修复：VOID 对象移除

VOID（Video Object Inpainting and Deletion）是 Netflix 开源的视频修复模型，基于 CogVideoX 的两遍扩散管线，用于移除视频中的物体，并补出它造成的阴影、反射和物理交互。官方文档举的例子很直观：移除拿着吉他的人时，VOID 也会处理吉他的受力变化，让吉他自然落下，而不是只把人物遮掉。

### 模型与目录

```
ComfyUI/models/
├── checkpoints/sam3.1_multiplex_fp16.safetensors
├── text_encoders/t5xxl_fp16.safetensors
├── vae/cogvideox_vae.safetensors
├── optical_flow/raft_large_C_T_SKHT_V2-ff5fadd5.safetensors
└── diffusion_models/
    ├── void_pass1.safetensors
    └── void_pass2.safetensors
```

官方模板节点包括 `Load Video`、`SAM3_Detect`、`VOIDInpaintConditioning`、`VOIDWarpedNoise`、`VOIDWarpedNoiseSource`、`VOIDSampler`、`OpticalFlowLoader`、`UNETLoader`、`CLIPLoader`、`VAELoader`、`CreateVideo`、`Save Video`。模板会先跑 Pass 1，再用 Pass 2 精修；Pass 2 对长片段或纹理背景的时间稳定性更好。

### 输入怎么写

- **SAM3 object prompt**：写“要移除什么”，例如 `person in blue jacket`、`red cup on table`；最多 32 tokens，多目标可用逗号与 `:N`（例如 `eye:2, window panels:4`）。
- **Positive prompt（inpaint fill）**：写“移除后画面应该是什么样”，例如 `empty kitchen counter, daylight, tiles visible`；不要写“remove the person”。
- **Negative prompt**：可选的反伪影列表；没有重复缺陷时可以留空。

### 限制

VOID 不是万能擦除：官方明确说，不清晰的 mask、混乱运动、占据画面主体的目标仍可能失败；提示词不能修复错误的语义分割。做替换/移除前，先确认 SAM3 mask 是否干净、是否逐帧跟踪正确。

## 输出编码、帧率与分辨率

### Create Video 与 Save Video 的分工

官方节点文档说明：

- `Create Video` 输入 `images`（IMAGE）、`fps`（默认 30）、可选 `audio`、`bit_depth`、`color_space`、`chroma_subsampling`、`codec`；输出 `VIDEO`。`codec` 保持 `none` 时输出仍是张量形式；选择编码器会立即编码。
- `Save Video` 输入 `video`（VIDEO）、`filename_prefix`、`format`（`auto`/`mp4`/`mkv`/`webm`/`mov`）、`codec`（`auto`/`h264`/`av1`/`prores`），以及对应编码器的 `encoding`、`crf` 等参数。H.264 的 CRF 默认 23，AV1 默认 30；CRF 越低质量越高、文件越大。
- `Save WEBM` 是另一条路径：输入 `images`（IMAGE），输出 WEBM；支持 `vp9`/`av1`，RGBA alpha 只在 VP9 下保留。

交付前先决定：

| 用途 | 建议格式 | 帧率 | 说明 |
| --- | --- | --- | --- |
| 剪辑中间素材 | MOV/ProRes 或高码率 MP4 | 与生成/补帧后一致 | 少一次有损压缩，便于多轨剪辑 |
| 网络交付 | MP4/H.264 | 24/30fps | 兼容性优先；CRF 按平台要求 |
| 透明素材 | WebM/VP9 或带 alpha 的中间格式 | 与项目一致 | AV1 会忽略 alpha |
| 归档母版 | 高码率 MP4/ProRes | 24/30fps | 保留色彩空间与元数据 |

### 帧率与分辨率选择

- **帧率**：生成 16fps 的片段，如果交付 24fps，可用 2x 插值到 32fps 再决定是否降帧；也可以直接按 24fps 重新生成。不要为了“看起来高级”一律补到 60fps，慢动作/对话镜头通常不需要。
- **分辨率**：先确定最终交付尺寸。要 1080p，就把超分目标定在 1080p；不要先 4x 到 4K 再压回 1080p，除非你要重新构图或做细节重建。
- **画幅**：超分不改变比例；如果原片比例不对，先裁切/重构，再超分。
- **色彩**：`Create Video` 的 `color_space` 支持 sRGB、HDR、HDR PQ；普通 SDR 交付保持 sRGB。HDR 不是“更鲜艳”，而是另一套传递函数；没有 HDR 工作流时不要随便切。
- **音频**：`Create Video` 可接 `audio`；补帧/超分不应改变音频时长，除非你同时改了 fps。RelayVSR 官方说明帧率与音频原样通过；其他工作流要检查音画是否同步。

## 在 ComfyUI 内做后期，还是交给外部剪辑？

| 任务 | 适合 ComfyUI | 适合外部剪辑/NLE | 原因 |
| --- | --- | --- | --- |
| 补帧 | 是 | 可以 | ComfyUI 有 FILM/RIFE 模板；NLE 也有光流补帧 |
| 超分/修复 | 是 | 通常不 | 模型推理在 ComfyUI/专门工具里更合适 |
| 对象移除 | 是（VOID） | 遮罩/擦除工具 | VOID 能处理跨帧交互，但 mask 质量决定上限 |
| 剪辑、切镜、转场 | 不推荐硬做 | 是 | 需要帧精确、多轨、时间线 |
| 字幕、标题、音乐、混音 | 不推荐 | 是 | NLE/音频工具更成熟 |
| 调色、LUT、交付规格 | 可做简单编码 | 是 | 专业调色与平台规格在 NLE 更稳 |
| 批量导出 | 可以用模板/API | 是 | 取决于你的流水线（Ch 24–25） |

实用边界：ComfyUI 负责“生成与模型后期”，NLE 负责“叙事与交付”。不要在 ComfyUI 里用节点图硬拼 10 个镜头的剪辑时间线；把镜头导出为高质量中间文件，再进剪辑软件，效率更高，也更容易做 v1→v2 修改。

## 8GB 下的分段与批处理

- **补帧**：按片段处理；一次只补 3–5 秒，确认没有鬼影后再处理长片段。
- **SeedVR2**：优先 3B INT8；用模板的 `trim_video` 分段，配合 `SeedVR2TemporalChunk`/`SeedVR2TemporalMerge`；`scale_multiplier` 先 2x，不要一上来 4x。7B 与 FP16 不适合 8GB 本地主线。
- **RelayVSR**：模板默认截前 5 秒；更长片段手动分段，OOM 时裁剪后分多次跑。2x 优先于 4x。
- **FlashVSR**：若只有 Partner Node，走云端；本地支持以当前节点包为准。
- **VOID**：模型文件大（`void_pass1/pass2` 各约 10GB 级，官方模板备注列出），8GB 本地不作为舒适路线；优先云端或短片段分段，先做 Pass 1 预览再决定是否 Pass 2。
- **批处理**：batch 保持 1；用队列处理多个片段，不要在一个 batch 里塞多个视频。每段记录输入帧数、输出帧数、fps、模型与耗时。

## 失败案例

### 案例 1：补帧伪影

快速挥手或人物交叉走路时，补帧模型在手臂边缘产生重影，或者把两条腿“粘”在一起。原因是光流/遮挡判断在快速运动、细结构、透明物体上不可靠。

修复：降低插值倍数；只在运动较缓的镜头补帧；对快速动作镜头直接提高生成 fps 或接受 24fps；不要用补帧修复已经跳变的动作。

### 案例 2：超分过锐与幻觉细节

SeedVR2 的“当前 3B”与“旧 3B”官方模板备注提到：旧 3B 输出更软、更干净，当前 3B 更锐；创意超分可能发明眼睛、文字、纹理等细节，导致看起来更清晰但不真实。

修复：需要忠实原片时选保守模式/较软 checkpoint；不要盲目追求锐度；对脸部、文字、道具逐帧检查；必要时保留未超分版本做对比。

### 案例 3：时间不一致（闪烁）

逐帧超分或逐帧修复时，相邻帧的纹理、噪点、亮度可能不一致，播放时表现为闪烁。SeedVR2 的时间分块与 VOID 的 Pass 2 都是为了减少这种问题；但分段边界仍可能闪。

修复：使用带时间一致性的模型/模板；减少分段边界；在剪辑里用交叉溶解掩盖极短闪烁；不要把“每帧单独超分”当成视频超分。

### 案例 4：音画不同步

原片 81 帧@16fps（5.06 秒），补帧 2 倍后变成 161 帧，但 `Create Video` 的 fps 仍设 16，时长变成约 10.06 秒，音频还是 5.06 秒，立刻不同步。

修复：补帧后把 fps 设为 `原 fps × 倍数`（16→32），并核对总时长；如果要保持 16fps 交付，就抽帧回去，而不是让时长翻倍。超分/修复不应改 fps；RelayVSR 文档明确帧率与音频原样通过。

### 案例 5：SeedVR2 INT8 全黑

官方 troubleshooting 给出的可能原因包括 attention 后端与 INT8 量化路径不兼容、checkpoint 或 VAE 下载不完整、只有 live preview 黑。修复顺序：关闭 FlashAttention → 换 FP16/FP8 同尺寸模型 → 核对两个文件完整 → 关闭 live preview 看保存文件。

### 案例 6：VOID mask 错误

SAM3 把“人”识别成“整片人群”，或者 mask 在运动中没有跟随目标，结果移除了一大块背景或留下鬼影。修复：换更具体的 SAM3 描述、检查 mask 预览、缩短片段、避免目标占据画面主体；提示词无法修复错误分割。

## 底层机制：它是怎么运行的？

### 补帧

FILM/RIFE 这类模型通常先估计相邻帧之间的运动（光流或双向流），再合成中间帧。它假设中间时刻的画面可以由前后帧的运动插值得到；当出现遮挡、快速运动、透明物体或运动模糊时，这个假设变弱，所以会产生鬼影、断裂或重复肢体。

### SeedVR2

SeedVR2 用一步扩散做视频修复/超分：先把视频帧编码到潜空间，经过一次扩散式修复，再解码成更高分辨率。它不是逐帧独立处理，而是利用时间分块保持跨帧一致性。官方模板里的 `SeedVR2Preprocess`、`SeedVR2Conditioning`、`SeedVR2PostProcessing`、`SeedVR2TemporalChunk`、`SeedVR2TemporalMerge` 就是围绕预处理、条件、后处理与时间分块组织的。

### RelayVSR

RelayVSR 采用“稀疏关键帧 + Flash decoder”的两级结构：Wan2.2 5B 一步模型每隔 15 帧生成参考 latent，`VSRDecode` 再结合原始低清帧补出中间每一帧。这样避免了对每一帧都跑大模型，适合流式/长片段超分。缩放倍数来自 checkpoint，2x/4x 的模型与 VAE 必须配对。

### VOID

VOID 用 SAM3 语义分割得到要移除的 mask，用光流把 mask 与内容在时间轴上对齐，再用两遍扩散修复：Pass 1 生成初步补全，Pass 2 精修时间稳定性。它试图处理“物体引起的阴影、反射和物理交互”，所以比逐帧擦除更连贯；但 mask 错误或运动混乱会让两遍都失败。

### 编码

`Create Video` 只负责把帧序列和 fps 打包成 VIDEO；`Save Video` 再选择容器与编码器。fps 改变的是播放时间轴，不会改变已经生成的像素；超分改变分辨率；补帧改变帧数与采样密度。三者不能互相替代。

## 对比与取舍

| 工具 | 解决什么 | 输入 | 8GB 本地 | 主要风险 |
| --- | --- | --- | --- | --- |
| FILM/RIFE | 补帧、提高 fps | 视频帧 + 模型 | 较可行，需自定义节点 | 鬼影、肢体扭曲、时长算错 |
| SeedVR2 3B Int8 | 视频修复/超分 | 视频 + 扩散模型 + VAE | 可尝试，建议分段 | 全黑、过锐、时间不一致 |
| SeedVR2 7B | 更高质量修复 | 同上 | 不建议本地主线 | 显存/时间高 |
| RelayVSR 2x/4x | 流式超分 | 视频 + 配对模型/VAE | 2x 可尝试，4x 需分段 | 模型/VAE 配错、OOM |
| FlashVSR | 速度优先超分 | 视频（多为 Partner Node） | 本地支持看节点包 | 本地/云端边界混淆 |
| VOID | 对象移除/修复 | 视频 + mask/光流 + 两遍模型 | 不建议本地主线 | mask 质量、模型大、运动复杂 |
| Save Video | 编码交付 | VIDEO | 可行 | 容器/编码器不匹配、CRF 过高 |

## 踩雷集锦

- **错误直觉：补帧会让动作更自然。** → 正确认识：补帧只增加采样密度；动作跳变、缺失或快遮挡会产生鬼影，不能替代重生成。
- **错误直觉：补帧后帧数变多，时长自然正确。** → 正确认识：帧数变多后必须同步提高 fps；只加帧不改 fps 会让时长翻倍、音画不同步。
- **错误直觉：超分越锐越好。** → 正确认识：创意超分会发明细节；保守修复更适合真实素材与角色一致性要求高的镜头。
- **错误直觉：逐帧超分就是视频超分。** → 正确认识：逐帧处理会产生闪烁；SeedVR2/RelayVSR/VOID 的时间结构才是视频超分的关键。
- **错误直觉：FlashVSR 一定是本地模型。** → 正确认识：官方详情页是 WaveSpeed Partner Node；本地是否可用取决于节点包与版本。
- **错误直觉：VOID 能修复所有闪烁和瑕疵。** → 正确认识：VOID 是对象移除/修复模型，mask 错误、目标占满画面或运动混乱都会失败。
- **错误直觉：反复导出 MP4 没关系。** → 正确认识：每次 H.264 重编码都会损失细节；中间素材用高质量格式，最后只编码一次交付版。

## 进阶：再往深一层

- 处理顺序：需要移除物体时先修复，再超分，最后补帧；如果补帧模型在低分辨率更稳，可先补帧再超分，但总处理帧数会上升。每次只加一个后期步骤，比较前后差异。
- 质量控制：对同一片段保留“原片 / 超分 / 补帧 / 超分+补帧”四个版本，逐帧看脸部、文字、边缘和快速动作；不要只在大屏缩略图里看。
- 交付边界：ComfyUI 内只做模型后期与最终编码；多镜头剪辑、字幕、配乐、混音和平台规格放到 NLE。Ch 19 会给出镜头导出与命名方法。
- 8GB 策略：先 2x/3B/短片段验证，再决定是否 4x/7B/长片段；每个阶段记录模型、分段、帧数和耗时，方便 Ch 20 的制作清单。

## 动手练习

1. 用 FILM 或 RIFE 把一个 16fps 的 3 秒片段补到 32fps，并设置 Create Video 的 fps 为 32。验收：总时长接近原片，没有音画不同步；逐帧检查手脚是否出现鬼影。
2. 用 SeedVR2 3B Int8 把一个 2–3 秒片段 2x 超分。验收：记录模型、VAE、`scale_multiplier`、是否分段、输出分辨率与耗时。
3. 用 RelayVSR 2x 模板处理一个 5 秒片段，确认输出 fps 与音频是否原样通过。验收：能说明 `relayvsr_x2_lightx2v_int8_convrot` 与 `relayvsr_flash_vae_x2_fp32` 必须配对。
4. 用 VOID 模板（或云端）移除一个简单背景物体，写对 SAM3 prompt 与 positive inpaint prompt。验收：mask 正确，移除后背景随时间连贯。
5. 做一次错误对比：补帧 2 倍但忘记改 fps，记录时长与音频差异。验收：能写出正确公式并修复。
6. 列出你的短片里哪些镜头需要补帧、哪些需要超分、哪些交给剪辑软件；说明每项的先后顺序。

## 本章重点整理

- 补帧（FILM/RIFE）只提高采样密度，不创造动作；补帧后必须同步调整 fps，才能保持时长与音画同步。
- 视频超分优先考虑时间一致性：SeedVR2 用一步扩散与时间分块，RelayVSR 用稀疏关键帧 + Flash decoder，FlashVSR 多为 Partner Node 云端路线。
- VOID 是对象移除/修复模型，依赖 SAM3 mask、光流与两遍扩散；mask 质量决定上限。
- `Create Video` 负责帧序列 + fps + 可选音频 → VIDEO；`Save Video` 负责容器/编码器/CRF；`Save WEBM` 接收 IMAGE。
- 10 个镜头、字幕、混音和平台交付交给外部 NLE；ComfyUI 负责模型后期与高质量中间文件。
- 8GB 下用 3B INT8、2x、短片段、分段与 batch 1；7B、4x、VOID、FlashVSR 云端优先。
- 常见失败：补帧鬼影、超分过锐、逐帧处理闪烁、fps 不改导致音画不同步、SeedVR2 INT8 全黑、VOID mask 错误。

## 自我检核

- [ ] 补帧 2 倍后，帧数和 fps 应该怎么变？如果只改帧数会发生什么？
- [ ] FILM/RIFE 在哪些运动上容易出错？为什么？
- [ ] SeedVR2、RelayVSR、FlashVSR 的定位与输入输出有什么差别？
- [ ] 为什么“逐帧超分”容易闪烁？SeedVR2/RelayVSR 用什么结构缓解？
- [ ] VOID 的 SAM3 prompt 与 positive inpaint prompt 分别写什么？
- [ ] `Create Video` 和 `Save Video` 的输入/输出类型分别是什么？`Save WEBM` 为什么不能接 VIDEO？
- [ ] 8GB 下你会怎么安排 2x 超分、补帧与分段？哪些任务直接上云？
- [ ] 如果补帧后音画不同步，你会先检查哪一个参数？

## 延伸阅读

- **[Frame Interpolation in ComfyUI: FILM and RIFE Workflows](https://docs.comfy.org/tutorials/utility/frame-interpolation)**
  - 读 What is frame interpolation、模型目录与 Get started；能核对 FILM/RIFE 模型放置、自定义节点与 16fps 补帧用途。前提：已读 Ch 15–16 的 fps 与时长关系。
- **[SeedVR2: Image and video upscaling in ComfyUI](https://docs.comfy.org/tutorials/utility/seedvr2)**
  - 读 Model Installation、3B Int8 视频模板、Performance 与 Troubleshooting；能理解量化版本、时间分块与全黑排查。前提：了解 diffusion、VAE 与显存取舍。
- **[RelayVSR: 2x and 4x video upscaling in ComfyUI](https://docs.comfy.org/tutorials/utility/relayvsr)**
  - 读 2x/4x 模型配对、Video Slice 与 OOM 提示；能理解稀疏关键帧 + Flash decoder 的流式超分。前提：已了解 Wan2.2 5B 与 VAE。
- **[VOID: Video Inpainting in ComfyUI](https://docs.comfy.org/tutorials/utility/void-video-inpainting)**
  - 读 Key strengths、Limitations、模型目录与 SAM3/positive prompt 写法；能理解两遍扩散与 mask 质量的重要性。前提：了解 mask 与视频时间一致性。
- **[Video Upscaling in ComfyUI: Models and Use Cases](https://docs.comfy.org/tutorials/utility/video-upscale)**
  - 读 Conservative vs Creative、Quality/Speed mode 与可用模型表；能比较 SeedVR2、FlashVSR、RelayVSR、Topaz 等路线的适用场景。前提：已读本章前四节。

→ [Ch 19 从分镜到多镜头：镜头表、命名与衔接](./19-storyboard-to-multi-shot.md)
