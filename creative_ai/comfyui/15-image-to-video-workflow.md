# Ch 15 图生视频工作流：Wan / LTX 原生节点与首个镜头

> **目标**：搭出一条能核对、能排错的图生视频工作流，理解 Wan2.2 5B 与 14B I2V 的节点差异，能把首帧、提示词、分辨率、帧数和输出节点接对，并知道 8GB 下该走哪条路线。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）与 docs.comfy.org 在 2026-12-17 的页面为基线，默认 NVIDIA 8GB 显存。本机没有可用的 NVIDIA 驱动，也没有安装 ComfyUI；凡涉及节点实际运行、显存占用、耗时或输出文件的行为，均标注“未在本机实测，理论预期行为”，并给出读者侧的验证方法。节点名与默认值来自官方教程、官方 workflow JSON 与 ComfyUI v0.49.0 源码。

## 为什么需要这个？

文生视频（T2V）从噪声和文本开始，构图、角色长相、服装和光线都有很大的随机性。图生视频（I2V）把一张已经确认的图作为首帧条件，让模型从这张图继续生成运动。对于要控制角色和镜头的创作者，I2V 比 T2V 更接近实际工作流：先用图片阶段把角色卡和构图做好，再让视频模型负责“接下来发生什么”。

在 I2V 工作流普及之前，常见做法是给静态图加 2D 视差、局部变形、光流或简单镜头运动。这些方法能做出“会动的图片”，但很难生成自然的肢体动作、遮挡变化和复杂镜头。I2V 模型把首帧编码进潜变量条件，在时间轴上继续去噪，因此能同时保留首帧身份和生成新的运动。

代价是：首帧不是“参考图”而是“第一帧”。模型会把首帧的姿态、构图和光线当作起点，后面的运动必须从这个起点自然发生。首帧如果裁切错误、分辨率不匹配、角色姿态不适合运动，后面的片段就会继承这些问题。

> 如果你还没有做角色卡或风格锁，先回看 [Ch 13 角色与风格一致性](./13-character-and-style-consistency.md)。图生视频的角色稳定，前提是首帧本身已经稳定。

## 先建立直觉

把 I2V 想成“给模型一张起跑照片，再让它在时间轴上继续画”：

```
Load Image（首帧）
        │
        ├──────────────┐
        ▼              ▼
WanImageToVideo   Wan22ImageToVideoLatent
（14B I2V：把首帧     （5B TI2V：把首帧写入
  写入 concat latent    latent + noise_mask）
  与 mask）             │
        │              │
        └──────┬───────┘
               ▼
      KSampler / KSamplerAdvanced
      （文本条件 + 噪声 + 采样）
               │
               ▼
          VAE Decode
               │
               ▼
        Create Video(fps)
               │
               ▼
          Save Video
```

两条主线的关键差别：

- **Wan2.2 5B TI2V**：单个混合模型，节点链更短。`Wan22ImageToVideoLatent` 只负责生成带首帧条件的 LATENT，文本条件直接进 `KSampler`。同一张图去掉 `start_image` 就能做 T2V。
- **Wan2.2 14B I2V**：高噪声、低噪声两个专家，节点链更长。`WanImageToVideo` 把正向/负向条件、首帧和 VAE 组合成新的 CONDITIONING 与 LATENT，再交给两个 `KSamplerAdvanced` 阶段。

先定义几个术语：

- **首帧（start image）**：视频的第 0 帧，也是 I2V 的锚点。
- **条件（conditioning）**：文本、图像或控制信号被编码后的张量，供采样器使用。
- **Latent**：VAE 压缩后的视频表示，采样器在它上面去噪。
- **Decode**：把潜变量还原成 IMAGE 帧序列；此时还不是 MP4。
- **Create Video**：把 IMAGE 帧序列按 `fps` 打包成 VIDEO；`Save Video` 才写成文件。

## 模型文件放在哪里

官方 Wan2.2 教程使用 `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` 的文件布局。以下文件名与目录来自 2026-12-17 的官方页面与模板，不是本机实测结果。

### 8GB 主线：Wan2.2 5B TI2V

| 文件 | 放置目录 | 作用 |
| --- | --- | --- |
| `wan2.2_ti2v_5B_fp16.safetensors` | `ComfyUI/models/diffusion_models/` | 5B 混合扩散模型 |
| `wan2.2_vae.safetensors` | `ComfyUI/models/vae/` | Wan2.2 5B 的高压缩 VAE |
| `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | `ComfyUI/models/text_encoders/` | UMT5-XXL 文本编码器 |

```
ComfyUI/
└── models/
    ├── diffusion_models/
    │   └── wan2.2_ti2v_5B_fp16.safetensors
    ├── text_encoders/
    │   └── umt5_xxl_fp8_e4m3fn_scaled.safetensors
    └── vae/
        └── wan2.2_vae.safetensors
```

### 14B I2V（本地需 offload 或云端）

| 文件 | 放置目录 | 作用 |
| --- | --- | --- |
| `wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors` | `ComfyUI/models/diffusion_models/` | 高噪声专家 |
| `wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors` | `ComfyUI/models/diffusion_models/` | 低噪声专家 |
| `wan_2.1_vae.safetensors` | `ComfyUI/models/vae/` | Wan2.1 VAE，官方说明与 Wan2.2 兼容 |
| `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | `ComfyUI/models/text_encoders/` | UMT5-XXL 文本编码器 |
| `wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors` | `ComfyUI/models/loras/` | 可选 4-step 高噪声 LoRA |
| `wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors` | `ComfyUI/models/loras/` | 可选 4-step 低噪声 LoRA |

Wan2.2 14B I2V 官方模板没有使用 CLIP Vision；不要因为 Wan2.1 I2V 需要 `clip_vision_h.safetensors` 就把它硬接到 Wan2.2 模板里。Wan2.1 I2V/FLF2V 才需要：

```
ComfyUI/models/clip_vision/clip_vision_h.safetensors
```

官方 Wan2.2 14B I2V 教程页面有一个小坑：下载卡片列的是 `wan2.2_i2v_*` 文件，步骤文字里却出现了 `wan2.2_t2v_*` 文件名。以官方模板实际加载的 `wan2.2_i2v_high/low_noise_14B_fp8_scaled` 文件和模型下载卡片为准，不要照抄步骤文字里的 T2V 文件名。

### 可选：LTX-2.5 I2V

LTX-2.5 的官方模板使用 22B distilled transformer、Gemma 4 12B 文本编码器、视频 VAE、音频 VAE 与空间上采样器。文件多、模型大，8GB 本地不作为首选；如果你在云端或强 GPU 上尝试，按官方页面放置：

```
ComfyUI/models/
├── diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors
├── text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors
├── vae/ltx-2.5-video-vae-bf16.safetensors
├── vae/ltx-2.5-audio-vae-bf16.safetensors
└── latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors
```

LTX-2.5 的节点链不是 Wan 的 `WanImageToVideo`，而是 `EmptyLTXVLatentVideo`、`LTXVImgToVideoInplace`、`LTXVConditioning`、`LTXVEmptyLatentAudio`、`LTXVConcatAVLatent`、`SamplerCustomAdvanced`、`LTXVSeparateAVLatent` 与 `LTXVAudioVAEDecode`。本章先把 Wan 链路走通；LTX 的音频与 multishot 在 Ch 16–18 再展开。

## Wan2.2 5B：首个可核对的 I2V 工作流

下面按官方 5B 模板整理节点链。UI 显示名可能因版本略有差异，节点类型与连接关系以 v0.49.0 模板为准。

```
Load Diffusion Model (MODEL)
        │
        ▼
ModelSamplingSD3 (MODEL)  ← 5B 模板默认 shift=8.0
        │
        ▼
KSampler (MODEL, positive, negative, latent_image)

Load CLIP (CLIP, type=wan)
        ├── CLIP Text Encode (positive) ──┐
        └── CLIP Text Encode (negative) ──┤
                                          ▼
Load VAE (VAE) ──┐                  KSampler
                 │                       │
Load Image (IMAGE) ──┐                  ▼
                     ▼             VAE Decode (IMAGE)
Wan22ImageToVideoLatent (LATENT) ────────┘
                                          │
                                          ▼
                                 Create Video (VIDEO, fps=24)
                                          │
                                          ▼
                                   Save Video
```

### 节点与参数

1. **Load Diffusion Model**：选择 `wan2.2_ti2v_5B_fp16.safetensors`。它输出 MODEL，接 `ModelSamplingSD3`；5B 模板的 shift 默认是 8.0。
2. **Load CLIP**：选择 `umt5_xxl_fp8_e4m3fn_scaled.safetensors`，`type` 选 `wan`。输出 CLIP，接两个 `CLIP Text Encode`。
3. **CLIP Text Encode**：正向写“画面里发生什么”；负向可参考模板里的静态、模糊、字幕、畸形手部等列表。两条都输出 CONDITIONING。
4. **Load VAE**：选择 `wan2.2_vae.safetensors`。它同时接 `Wan22ImageToVideoLatent` 和 `VAE Decode`。
5. **Load Image**：选择首帧。它输出 IMAGE，接 `Wan22ImageToVideoLatent` 的 `start_image`。
6. **Wan22ImageToVideoLatent**：输入 `vae`、`start_image`；设置 `width`、`height`、`length`、`batch_size`。5B 模板默认 `1280×704`、`121` 帧、batch 1；宽高步进 32，长度步进 4 且从 1 开始，所以合法长度是 `4n + 1`。
7. **KSampler**：模板默认 seed 随机、20 步、CFG 5、`uni_pc`、`simple`、denoise 1。`positive`/`negative` 来自文本编码，`latent_image` 来自 `Wan22ImageToVideoLatent`。
8. **VAE Decode**：把 KSampler 输出的 LATENT 还原成 IMAGE 帧序列。
9. **Create Video**：`images` 接 VAE Decode，`fps` 设 24（与 5B 模板一致），输出 VIDEO。没有音频输入时得到无声视频。
10. **Save Video**：`video` 接 Create Video；`filename_prefix` 可用 `video/ComfyUI` 或项目名；`format` 选 `mp4`，`codec` 选 `h264`。输出文件默认写到 `ComfyUI/output/video/` 下。

### 纯文生视频怎么复用这张图

5B 是 TI2V 混合模型。把 `Load Image` 的连线从 `start_image` 断开（或禁用该节点），`Wan22ImageToVideoLatent` 就会生成纯噪声潜变量，同一套文本编码与采样链就变成 T2V。不要另外找“5B T2V 模型”，官方页面明确说 5B 是 T2V/I2V 共用的混合版本。

### 工作流核对表

搭完 5B 工作流后，用这张表逐项核对，比盯着整张画布更容易发现漏接：

| 节点 | 关键输入 | 关键输出/参数 | 常见错法 |
| --- | --- | --- | --- |
| Load Diffusion Model | 模型文件 | MODEL | 选到 14B 或 T2V 文件 |
| ModelSamplingSD3 | MODEL | 5B 模板 shift=8.0 | 删掉节点或套用 14B 的 5.0 |
| Load CLIP | `type=wan` | CLIP | 选成普通 CLIP 或 `type` 不对 |
| CLIP Text Encode ×2 | CLIP | CONDITIONING | 正负条件接反 |
| Load VAE | `wan2.2_vae` | VAE | 混用 14B 的 `wan_2.1_vae` |
| Load Image | 首帧 | IMAGE | 比例不对，被居中裁切 |
| Wan22ImageToVideoLatent | `vae`、`start_image` | LATENT | 只接 VAE 忘接首帧；长度填 80 |
| KSampler | MODEL、正负条件、LATENT | LATENT | positive/negative 接反或 latent 没接 |
| VAE Decode | LATENT、VAE | IMAGE | VAE 与模型不匹配 |
| Create Video | IMAGE、fps | VIDEO | fps 填错导致时长不对 |
| Save Video | VIDEO | 文件 | 误用 Save WEBM 接 VIDEO |

这张表也适用于排错：先看节点类型是否正确，再看参数，最后才看提示词。多数“模型不听话”的问题，实际是某个输入没接或接错。

### 边界案例：同一条 5 秒视频，16fps 还是 24fps？

假设你想要 5 秒的 5B 视频：

- 24fps 需要约 121 帧（`121 ÷ 24 ≈ 5.04` 秒），121 是 `4n + 1`。
- 16fps 需要约 81 帧（`81 ÷ 16 ≈ 5.06` 秒），81 也是 `4n + 1`。
- 两者模型看到的帧数不同：121 帧比 81 帧多出约 50% 的时间位置，潜变量时间长度从 21 增加到 31。
- 如果 8GB 机器在 121 帧下吃力，先降 fps 与帧数到 81/16fps，确认动作与构图，再决定是否回到 121/24fps。

注意，这里不是为了省显存而随意改 fps；你是在改变“每秒采样多少帧”的生成预算。交付帧率应在镜头表里提前定好，避免最后靠补帧硬拉（Ch 18）。

## Wan2.2 14B I2V：双专家与首帧条件

如果你在云端或 24GB 级 GPU 上跑，官方 14B I2V 模板是这样组织的：

```
Load Diffusion Model (high noise) → LoraLoaderModelOnly (high, 可选)
        │
        ▼
ModelSamplingSD3 (shift=5.0) → KSamplerAdvanced (0 → 2 步，4-step 模式)

Load Diffusion Model (low noise) → LoraLoaderModelOnly (low, 可选)
        │
        ▼
ModelSamplingSD3 (shift=5.0) → KSamplerAdvanced (2 → 4 步，4-step 模式)

Load CLIP → CLIP Text Encode (pos/neg)
Load VAE
Load Image ──┐
             ▼
WanImageToVideo (positive, negative, vae, width=640, height=640,
                 length=81, batch_size=1, start_image)
        │
        ├── positive (CONDITIONING)
        ├── negative (CONDITIONING)
        └── latent (LATENT)
                │
                ▼
        KSamplerAdvanced × 2 → VAE Decode → Create Video(16fps) → Save Video
```

关键点：

- **两个模型要配对**：高噪声模型配高噪声 LoRA，低噪声模型配低噪声 LoRA。官方 Fun Control/InP 文档反复强调“high noise 和 low noise 模型与 LoRA 需要对应使用”。
- **`WanImageToVideo` 的输入**：`positive`、`negative`、`vae`、`width`、`height`、`length`、`batch_size` 是主要输入；`start_image` 是首帧；`clip_vision_output` 是可选输入。Wan2.2 14B I2V 模板不接 CLIP Vision。
- **模板默认**：`640×640`、`81` 帧、batch 1、`Create Video` fps 16。81 帧@16fps 约 5.06 秒。
- **4-step 模式**：模板默认开启 4-step LoRA，两个 `KSamplerAdvanced` 分别处理 0→2 和 2→4 步；关闭 LoRA 的完整步数模式则使用 20 步、CFG 3.5 一类设置。切换模板时，确认模型、LoRA、步数和采样器一起切换，不要只关 LoRA 却保留 4 步。
- **8GB 现实**：官方 14B I2V 的参考性能是在 RTX4090D 24GB 上给出的（fp8_scaled 约 84% 显存）。8GB 上即使 offload 能启动，速度和稳定性也不可与 24GB 直接类比；正式生成优先云端。

## 运动提示词怎么写

官方 Wan2.2 模板的正向提示词本身就是一个很好的结构示例：主体、动作、环境、镜头运动、光线与氛围各有一部分。把它拆成可复用的骨架：

```
主体 + 一个主要动作 + 一个主要运镜 + 环境/光线 + 稳定性约束
```

### 好例子：一个动作，一个运镜

```text
A street musician in a worn blue jacket plays guitar in a dim 1970s
subway station. The camera slowly pushes in from a medium shot to a
close-up. Commuters pass in the background; warm station light reflects
on the guitar. Stable face, natural hand motion, no scene cut.
```

这段提示词只要求一个主要动作（弹吉他）和一个主要运镜（缓慢推近）。背景通勤者是环境运动，不和主体抢动作。最后一句是稳定性约束，不要写成夸张的质量堆词。

### 坏例子：动作、运镜和事件互相打架

```text
masterpiece, 8k, ultra detailed, fast orbit around the man, crowd dancing,
train arriving, camera zoom in and out, multiple costume changes, cinematic
```

问题不在“词不够多”，而在同时要求了快速环绕、人群跳舞、火车进站、镜头推拉和换装。模型很难在 5 秒里安排这些事件，常见结果是动作跳变、镜头滑动或画面静止。

### 运动幅度与静止的边界

- **运动过大**：动作词太多、速度副词太强、主体和镜头同时大幅运动。先删到“一个主体动作 + 一个镜头运动”，再逐步加回。
- **运动静止**：只写静态形容词，没有动词；或者负向提示词把“运动”压得太死。正向提示词至少有一个明确动词（`walks`、`turns`、`raises`、`pans`、`pushes in`）。Wan 模板的负向提示词里包含“静止”等词，用来减少冻结画面；如果你的片段仍然不动，先检查正向动作是否具体，而不是盲目加大负向权重。
- **镜头运动**：推（push in）、拉（pull out）、摇（pan left/right）、移（truck/track）、跟（follow）、升降（crane）一次选一个主运镜。需要精确到方向或角度时，Ch 17 的 Fun Control / Camera Control 更合适。
- **LTX-2 提示词**：官方教程建议用一段按时间顺序展开的描述，包含主要动作、动作细节、角色外观、环境、镜头角度与运动、光线与颜色，控制在 200 词以内。不要写成标签堆。

## 首帧、分辨率与帧数

### 首帧先过三关

1. **比例匹配**：`WanImageToVideo` 和 `Wan22ImageToVideoLatent` 在源码里用 `common_upscale(..., "bilinear", "center")` 把首帧缩放到目标宽高。`center` 表示按目标比例居中裁切。首帧比例与目标不一致时，画面边缘会被裁掉；人物头部、手部或道具可能直接出框。
2. **构图留余量**：如果角色接下来要抬手、转身或走出画面，首帧不要把人贴死在边缘。中景和全身镜头要给动作留空间。
3. **信息干净**：首帧尽量避免水印、字幕、过多文字和复杂遮挡；这些内容会被模型当作场景的一部分延续或扭曲。

建议先在图片阶段把首帧裁成目标比例，再进视频工作流。比如 14B 模板用 640×640，就把首帧先裁成 1:1；5B 模板用 1280×704，就按这个比例准备首帧，而不是把 16:9 原图直接塞进去期待自动适配。

### 分辨率与帧数的硬约束

- **Wan2.2 5B**：`Wan22ImageToVideoLatent` 的宽高步进是 32，长度步进是 4、最小值 1，所以长度是 `4n + 1`。官方模板默认 1280×704 / 121 帧 / 24fps。
- **Wan2.2 14B**：`WanImageToVideo` 的宽高步进是 16，长度步进是 4、最小值 1。官方模板默认 640×640 / 81 帧 / 16fps。
- **不要填 80**：80 不是 `4n + 1`。模板用 81；官方 Fun InP 文档举例“5 秒 × 16 = 80”是近似说明，实际模板仍是 81。保持 `4n + 1`，不要让像素帧数和潜变量帧数错位。
- **8GB 试跑**：5B 先按模板默认跑；如果 OOM 或太慢，宽高按 32 的倍数降，长度按 `4n + 1` 降，batch 保持 1。每次只改一个变量。未在本机实测，理论预期行为。

### seed 与可复现

模板里 seed 默认是 `randomize`。做单变量实验时，先固定 seed，只改提示词或首帧；找到方向后，再开随机 seed 抽 3–5 个变体。seed 只保证“同一模型、同一参数、同一输入”下可复现，不保证换提示词后构图不变。

## 如何检查输出

生成完成不等于交付。按下面顺序核对：

1. **文件是否存在**：`Save Video` 默认前缀是 `video/ComfyUI`，输出通常在 `ComfyUI/output/video/`。文件名带计数器后缀，不会覆盖旧文件。未在本机实测，理论预期行为。
2. **格式与帧率**：把输出视频接回 `Load Video` → `Get Video Components`，读取 `images`、`audio`、`fps`、`bit_depth`、`color_space`。确认 fps 与 Create Video 设置一致（5B 模板 24，14B 模板 16）。
3. **帧数与时长**：数一下 `images` 的帧数，或用播放器信息面板确认时长。81 帧@16fps 约 5.06 秒；121 帧@24fps 约 5.04 秒。
4. **画面对照**：对比首帧、中段、尾帧与原始首帧，检查身份、服装、光线和构图是否漂移。
5. **五项审片**：闪烁、身份漂移、动作跳变、镜头运动失败、结构崩坏。至少逐帧看一遍动作峰值附近。
6. **元数据**：`Save Video` 默认会把工作流元数据嵌入文件（除非启动时禁用）。把文件拖回 ComfyUI 可检查工作流；不同版本行为可能不同，以你当前版本为准。

## 失败案例与排错

| 症状 | 可能原因 | 检查与修复 |
| --- | --- | --- |
| 节点报“model not found” | 文件放错目录或未刷新 | 确认在 `diffusion_models/`、`vae/`、`text_encoders/`；重启/刷新节点列表 |
| 文本条件完全不生效 | `Load CLIP` 的 `type` 不是 `wan`，或接错编码器 | 确认 `type=wan`，使用 `umt5_xxl_fp8_e4m3fn_scaled` |
| 报长度/形状错误 | `length` 不是 `4n + 1`，或分辨率为负/过小 | 用 81、121、45 等合法值；5B 宽高按 32，14B 按 16 |
| 首帧边缘被裁掉 | 首帧比例与目标宽高不一致，节点居中裁切 | 先在图片阶段裁成目标比例，或调整 `width`/`height` 匹配首帧 |
| 视频几乎不动 | 正向提示词缺少具体动作；负向“静止”过强；首帧姿态太封闭 | 写一个明确动作；检查负向；换一张更适合运动的起始姿态 |
| 动作乱跳或镜头漂移 | 同时要求多个冲突动作/运镜；片段太长 | 缩到 3–4 秒；只留一个主体动作和一个运镜；固定 seed 重试 |
| 显存不足/系统卡死 | 14B 或高分辨率/长帧数超过 8GB；offload 频繁 | 切 5B；降低宽高/帧数；保持 batch 1；正式镜头转云端 |
| 高噪声/低噪声效果异常 | 只换了模型或只换了 LoRA，另一侧没配对 | high 模型配 high LoRA，low 模型配 low LoRA；确认步数模式一致 |
| 输出节点报类型错误 | 用 `Save WEBM` 接 VIDEO，或 `Save Video` 接 IMAGE | `VAE Decode → Create Video (VIDEO) → Save Video`；`Save WEBM` 接收 IMAGE |
| 没有音频 | `Create Video` 未接 `audio` | 这是无声短片的正常结果；需要音频时用 LTX-2.5 或后期合成 |

### 一个具体的失败案例：首帧被裁切

假设你有一张 16:9 的全身角色图，直接接到 14B 模板的 640×640 `WanImageToVideo`。节点的 `common_upscale(..., "center")` 会先按目标 1:1 比例居中裁切，人物两侧和可能的脚部会被切掉。模型随后把裁切后的画面当作首帧，生成出来的人物可能“从腰部开始”，或者脚部在运动中出现又消失。

修复不是加提示词“full body”，而是回到图片阶段，把首帧裁成 1:1 并重新确认构图，再送进视频工作流。首帧阶段的构图错误，视频阶段很难补回来。

### 一个具体的失败案例：缺模型与错目录

最常见的启动失败是：模型下载到了 `ComfyUI/models/` 根目录，而不是 `diffusion_models/`、`vae/`、`text_encoders/` 子目录；或者文本编码器下载了别的模型，`Load CLIP` 里选中了不兼容的 CLIP。此时节点下拉框里可能根本看不到文件，或者选中后报错。先在文件管理器里核对目录，再刷新 ComfyUI；不要靠反复重装节点解决目录问题。

## 底层机制：它是怎么运行的？

I2V 的核心是“把首帧变成条件，而不是只把首帧当参考图”。

以 `WanImageToVideo` 源码为例（v0.49.0）：

1. 把 `start_image` 缩放到目标 `width`/`height`，并复制到长度为 `length` 的帧序列开头。
2. 对整段帧序列做 VAE 编码，得到 `concat_latent_image`。
3. 生成一个 `concat_mask`：首帧对应的潜变量位置设为 0（已知），其余位置设为 1（待生成）。
4. 把 `concat_latent_image` 与 `concat_mask` 写入 positive/negative 条件。
5. `KSampler` 在潜变量上从噪声开始去噪；已知的首帧区域被保留，其余区域根据文本和首帧条件生成。
6. 解码后，第 0 帧应与首帧高度接近，后续帧逐渐产生运动。

`Wan22ImageToVideoLatent` 的思路类似，但直接把首帧编码进 LATENT，并设置 `noise_mask`；它没有 `positive`/`negative` 输入，文本条件直接进 `KSampler`。这就是 5B 节点链更短的原因。

`Create Video` 不参与扩散。它只是把解码后的 IMAGE 序列按 `fps` 打包成 VIDEO；`Save Video` 再编码成 MP4/WebM/MOV 等容器。因此：

- 改 `fps` 不改变模型去噪结果，只改变播放速度和时长。
- 改 `length` 才会改变潜变量时间长度与计算量。
- 改 `width`/`height` 会改变空间潜变量和 VAE 解码峰值。

Wan2.2 14B 的双专家则在去噪时间轴上分工：高噪声阶段先建立整体结构和运动，低噪声阶段再补细节。两个阶段共享同一段潜变量，所以高噪声阶段的构图错误会被低噪声阶段继承；这也是为什么首帧和提示词要在前段就写清楚。

## 对比与取舍

| 路线 | 节点复杂度 | 8GB 可用性 | 画质/运动 | 适合场景 |
| --- | --- | --- | --- | --- |
| Wan2.2 5B TI2V | 低：`Wan22ImageToVideoLatent` + `KSampler` | 官方称配合 offload 适合 8GB | 中等；高压缩 VAE | 本地首个镜头、预演、多镜头草稿 |
| Wan2.2 14B I2V | 高：`WanImageToVideo` + 双专家 + 双采样阶段 | 需 offload 或云端；官方参考 24GB | 更高细节与运动上限 | 正式镜头、复杂运动、云端生成 |
| Wan2.1 14B I2V | 中高：需要 CLIP Vision + `WanImageToVideo` | 需 offload/云端 | 成熟稳定，480p/720p 分模型 | 已有 Wan2.1 资产、需要 CLIP Vision 条件 |
| LTX-2.5 I2V | 高：音视频潜变量 + 双 VAE + 采样器 | 不建议 8GB 本地硬跑 | 音视频同步、multishot | 有声短片、云端/强 GPU |
| 首尾帧 FLF2V | 中：`WanFirstLastFrameToVideo` | 同对应 I2V 模型 | 起点/终点可控，中间仍可能漂移 | 转场、动作起止明确（Ch 16） |

## 踩雷集锦

- **错误直觉：首帧只是参考，裁切一点没关系。** → 正确认识：I2V 把首帧当作第 0 帧；节点会居中裁切到目标比例，构图错误会被整段继承。
- **错误直觉：5B 和 14B 用同一套节点。** → 正确认识：5B 用 `Wan22ImageToVideoLatent` + 单模型；14B I2V 用 `WanImageToVideo` + 高/低噪声双专家与两个采样阶段。
- **错误直觉：帧数填 80 和 81 差不多。** → 正确认识：Wan 需要 `4n + 1`；80 会破坏帧数与潜变量的对应，模板用 81。
- **错误直觉：Wan2.2 I2V 也要接 CLIP Vision。** → 正确认识：Wan2.2 14B I2V 模板不接 CLIP Vision；Wan2.1 I2V/FLF2V 才需要 `clip_vision_h`。
- **错误直觉：`Save WEBM` 和 `Save Video` 可以随便换。** → 正确认识：`Save Video` 接收 VIDEO，`Save WEBM` 接收 IMAGE 序列；节点类型不匹配会直接报错。
- **错误直觉：提示词越长、质量词越多，运动越好。** → 正确认识：一个主体动作 + 一个主运镜通常比一堆冲突动作更稳；质量词不能修复错误的首帧构图。
- **错误直觉：14B 量化后 8GB 也能放心跑。** → 正确认识：官方 14B 参考是 24GB；8GB 先 5B，正式镜头转云端或接受明显 offload 代价。

## 进阶：再往深一层

- 把 `Load Image` 换成两个 `Load Image`，接 `WanFirstLastFrameToVideo`，就能做首尾帧过渡；下一章会讲 `WanFirstLastFrameToVideo`、`WanFunInpaintToVideo` 与 VACE FLF 的差别。
- 把 `Load Image` 换成控制视频/姿态视频，接 `Wan22FunControlToVideo` 或 `WanVaceToVideo`，就能做运动控制；Ch 17 展开。
- 把 5B 的单次 `KSampler` 换成多段循环或分段续写，可以突破单次时长；Ch 16 与 Ch 17 会给出分段策略。
- 如果 5B 的首帧条件不够强，先检查首帧比例、清晰度和构图，再考虑加参考图/控制视频；不要一开始就叠三个 LoRA。

## 动手练习

1. 按官方 5B 模板搭出节点链：`Load Diffusion Model → ModelSamplingSD3 → KSampler`、`Load CLIP → CLIP Text Encode ×2`、`Load VAE`、`Load Image → Wan22ImageToVideoLatent`、`VAE Decode → Create Video → Save Video`。验收：节点类型与连线正确，`Load CLIP` 的 type 为 `wan`。
2. 用同一张首帧和同一 seed，分别写“一个动作 + 一个运镜”和“多个冲突动作”两条提示词，各生成一次。验收：能指出哪条出现动作跳变或镜头漂移。
3. 把首帧裁成目标比例（5B 按 1280×704，14B 按 640×640），再生成一次，对比边缘是否还被裁切。验收：首帧四角内容与生成视频第 0 帧一致。
4. 用 `Load Video → Get Video Components` 检查输出 fps、帧数和色彩空间。验收：能写出实际时长，并与 `length ÷ fps` 对照。
5. 故意把 `length` 设为 80，再改回 81，记录节点/输出差异。未在本机实测，理论预期行为；请以你机器上的实际报错或帧数为准。
6. 如果本地只有 8GB，写下一条“本地 5B 预演、云端 14B 正式生成”的分工计划，列出哪些镜头值得上云。

## 本章重点整理

- I2V 把首帧当作第 0 帧条件；首帧比例、构图和清晰度会被整段继承。
- Wan2.2 5B 用单个 TI2V 模型与 `Wan22ImageToVideoLatent`；去掉 `start_image` 即可复用为 T2V。
- Wan2.2 14B I2V 用 `WanImageToVideo`、高/低噪声双专家与两个 `KSamplerAdvanced` 阶段；模型与 LoRA 必须高低配对。
- Wan2.2 14B I2V 模板不需要 CLIP Vision；Wan2.1 I2V/FLF2V 需要 `clip_vision_h`。
- 5B 默认 1280×704 / 121 帧 / 24fps；14B 默认 640×640 / 81 帧 / 16fps；长度遵守 `4n + 1`。
- 输出链是 `VAE Decode → Create Video → Save Video`；`Save WEBM` 接收 IMAGE，不要与 `Save Video` 混用。
- 8GB 优先 5B 与低预算试跑；14B、LTX-2.5、Fun Control 正式生成优先云端或强 GPU。

## 自我检核

- [ ] 不看图，能画出 5B I2V 与 14B I2V 的节点链差异吗？
- [ ] 为什么 `Wan22ImageToVideoLatent` 不需要 positive/negative 输入，而 `WanImageToVideo` 需要？
- [ ] 首帧 16:9 接到 640×640 的节点会发生什么？为什么加“full body”提示词修不好？
- [ ] `Create Video` 的 fps 和 `WanImageToVideo` 的 length 分别影响什么？固定长度时改 fps 会改计算量吗？
- [ ] 为什么 14B 的高噪声模型和低噪声模型不能配错 LoRA？
- [ ] `Save Video` 和 `Save WEBM` 的输入类型分别是什么？怎样检查输出 fps 与帧数？
- [ ] 如果片段几乎不动，你会按什么顺序检查提示词、负向词、首帧和采样设置？
- [ ] 8GB 上为什么先推 5B，而不是把 14B 的所有设置照搬？

## 延伸阅读

- **[Wan2.2 in ComfyUI](https://docs.comfy.org/tutorials/video/wan/wan2_2)**
  - 读 5B TI2V、14B I2V 两节的模型下载与步骤；能核对文件名、目录、`Wan22ImageToVideoLatent` 与 `WanImageToVideo` 的使用差异。前提：已读 Ch 14 的显存与潜变量基础。
- **[Wan2.1 in ComfyUI](https://docs.comfy.org/tutorials/video/wan/wan-video)**
  - 读 Model Installation 与 I2V 480P/720P 两节；能理解 CLIP Vision、`clip_vision_h` 和 Wan2.1 按分辨率分模型的做法。前提：已了解 I2V 的首帧条件。
- **[LTX-2.5 in ComfyUI](https://docs.comfy.org/tutorials/video/ltx/ltx-2-5)**
  - 读 I2V 的 Model downloads、Model storage 与 Prompting tips；能对照 Wan 与 LTX 的节点结构和音视频差异。前提：了解 VAE、文本编码器与潜变量。
- **[Create Video 节点文档](https://docs.comfy.org/built-in-nodes/CreateVideo)** 与 **[Save Video 节点文档](https://docs.comfy.org/built-in-nodes/SaveVideo)**
  - 读 Inputs/Outputs 表，确认 `images`/`fps`/`video` 的类型与 `format`/`codec` 选项；能避免把 Save WEBM 接到 VIDEO。前提：已搭过一次完整输出链。
- **[ComfyUI v0.49.0 `nodes_wan.py` 源码](https://github.com/Comfy-Org/ComfyUI/blob/v0.49.0/comfy_extras/nodes_wan.py)**
  - 读 `WanImageToVideo`、`Wan22ImageToVideoLatent` 的 schema 与 `execute`；能理解首帧如何写入 `concat_latent_image`/`noise_mask`。前提：能读简单 Python 与张量形状。

→ [Ch 16 文生视频与首尾帧：FLF2V、镜头运动与时长边界](./16-text-to-video-and-first-last-frame.md)
