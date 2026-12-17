# Ch 03 第一条工作流：从空白画布搭出文生图

> **目标**：不依赖模板，从空白画布放置 7 个节点、连好 9 条线，跑通一条 Stable Diffusion 1.5 的 512×512 文生图工作流；能解释每个节点的输入、输出与关键参数，并能识别缺模型、缺必填输入和负向提示词接错。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）与 docs.comfy.org 在 2026-12-17 的页面为基线。编写环境没有可用的 NVIDIA 驱动，也没有安装 ComfyUI；所有运行结果、界面状态与耗时均属于未在本机实测的理论预期行为（关键处另有标注），并给出你在本机的验证方式。

## 为什么需要这个？

Ch 01 解释了节点、连线和数据类型，Ch 02 解释了画布、文件和元数据。现在把这两层合起来：亲手从空白画布搭一条会出图的工作流。选择文生图作为第一条，是因为它覆盖了 ComfyUI 最核心的五段数据流：加载模型、编码文本条件、创建潜变量、采样去噪、解码并保存。

这一步的意义不在于“得到一个瓶子图片”。模板能让你更快出图，但模板里的节点为什么这样接、哪个参数属于哪一层、哪条线断了会出现什么报错，只有在空白画布上逐个放置和连接时才会真正暴露。搭完并故意接错一次，你对后续图生图、局部重绘、ControlNet、LoRA 和视频工作流的修改能力会完全不同。

本章使用官方 *Your First Image in ComfyUI* 教程与 *ComfyUI Text to Image Workflow* 教程的 7 节点结构：1 个 `Load Checkpoint`、2 个 `CLIP Text Encode (Prompt)`、1 个 `Empty Latent Image`、1 个 `KSampler`、1 个 `VAE Decode`、1 个 `Save Image`。总计 7 个节点、6 种节点类型、9 条连线。

## 先建立直觉

先把整条流水线画出来，注意每个端口旁边标注的是数据类型，不是节点名字：

```text
                       ┌── CLIP ──▶ [CLIP Text Encode (正向)] ──CONDITIONING──┐
[Load Checkpoint] ─────┤                                                       ├──▶ [KSampler] ──LATENT──▶ [VAE Decode] ──IMAGE──▶ [Save Image]
 (MODEL, CLIP, VAE)    ├── CLIP ──▶ [CLIP Text Encode (负向)] ──CONDITIONING──┤      ▲
                       ├── MODEL ──────────────────────────────────────────────┘      │
                       │                                                              │
                       └── VAE ───────────────────────────────────────────┐          │
                                                                          ▼          │
[Empty Latent Image] ──────────────────────────────LATENT───────────────────────────┘
```

把这条流水线想成一家小型印刷厂：

- `Load Checkpoint` 是仓库，一次交出三样原料：扩散模型（`MODEL`）、文本编码器（`CLIP`）、图像解码器（`VAE`）。
- 两个 `CLIP Text Encode` 是翻译台，把“要画什么”和“不要画什么”分别翻译成 `CONDITIONING`。
- `Empty Latent Image` 是空白画布，但它是**潜空间**里的空白画布，不是像素图。
- `KSampler` 是印刷机，用 `MODEL` 和正负条件，把空白潜变量一步步去噪成有内容的潜变量。
- `VAE Decode` 把潜变量还原成像素图，`Save Image` 负责预览并写入磁盘。

几个术语在第一次出现时固定下来：

- **input slot（输入槽）**：节点左侧带颜色的圆点，接收上游输出；每条连线占用一个输入，新线会替换旧线。
- **output slot（输出槽）**：节点右侧的圆点，可以连到多个下游输入。
- **widget（控件）**：节点内部的参数框，例如 `ckpt_name`、`width`、`steps`、`cfg`；它不占输入槽，但界面上可以升级成 input slot 接受外部值。
- **link（连线）**：同类型输出槽到输入槽的连接；类型不同时界面不会画出连线。

## 准备：模型与空白画布

### 把 checkpoint 放进 models/checkpoints

官方教程使用 `v1-5-pruned-emaonly-fp16.safetensors`，它来自 Comfy-Org 的 stable-diffusion-v1-5-archive。`Load Checkpoint` 只列出 ComfyUI 扫描到的 `checkpoints` 目录中的文件，所以文件位置比文件名更重要。

| 安装方式 | 放置位置 |
|---|---|
| Comfy Desktop | Desktop Settings → Storage → Shared Models → 标注 Downloads 的文件夹 → `checkpoints` |
| ComfyUI Portable | `ComfyUI_windows_portable\ComfyUI\models\checkpoints` |
| 手动安装 | ComfyUI 根目录（含 `main.py`）下的 `models/checkpoints` |

如果 ComfyUI 已经打开，放入模型后按 `R` 刷新模型列表；仍不出现时，确认你放的是 ComfyUI 实际读取的目录。模型下载与目录规则见 Ch 00；模型格式与选型见 Ch 05。

### 打开空白工作流

在左侧栏顶部点 ComfyUI 标志（Menu）→ **New**；也可以点顶栏工作流标签旁的 **+**。画布变空后，用三种方式放置节点：

1. 在画布空白处右键 → **Add Node** → 按节点路径选择（本章每个节点都给出路径）。
2. 按 `N` 打开 Node Library，搜索节点名后点击节点，再点击画布放置。
3. 从已有节点的输出槽拖到空白画布，松开后搜索节点，ComfyUI 会自动创建节点并连好这条线。

| 节点（界面名） | 类名 | Add Node 路径 | 职责 |
|---|---|---|---|
| `Load Checkpoint` | `CheckpointLoaderSimple` | `model > loaders` | 加载 checkpoint，输出 MODEL、CLIP、VAE |
| `CLIP Text Encode (Prompt)` | `CLIPTextEncode` | `model > conditioning` | 把提示词编码为 CONDITIONING |
| `Empty Latent Image` | `EmptyLatentImage` | `model > latent` | 创建指定宽高的空白潜变量 |
| `KSampler` | `KSampler` | `model > sampling` | 按模型与条件迭代去噪 |
| `VAE Decode` | `VAEDecode` | `model > latent` | 把潜变量解码为像素图 |
| `Save Image` | `SaveImage` | `image` | 预览并保存 PNG |

## 从空白画布搭出 7 个节点

### 1. Load Checkpoint

在 `model > loaders` 添加一个 `Load Checkpoint`，在 `ckpt_name` 下拉框选 `v1-5-pruned-emaonly-fp16.safetensors`。

| 端口 / 控件 | 类型 | 说明 |
|---|---|---|
| `ckpt_name`（widget） | COMBO（来自 `models/checkpoints`） | 选择 checkpoint 文件 |
| `MODEL`（输出槽 0） | MODEL | 扩散模型，交给 KSampler 去噪 |
| `CLIP`（输出槽 1） | CLIP | 文本编码器，交给两个提示词节点共享 |
| `VAE`（输出槽 2） | VAE | 变分自编码器，交给 VAE Decode |

一个输出可以连多个输入，所以后面两个 `CLIP Text Encode` 都从同一个 `CLIP` 输出取文本编码器。这是第 0 个需要记住的事实：`Load Checkpoint` 一次给出了三类模型，分别走三条不同的下游路径。

### 2. KSampler

在 Node Library 搜索 `KSampler` 并放置，或者从 `Load Checkpoint` 的 `MODEL` 输出拖一条线到空白画布，搜索 `KSampler` 自动连接。

先不要改参数。官方 7 节点教程保留默认值：`steps = 20`、`cfg = 8.0`、`denoise = 1.0`，采样器和调度器选择工作流里的默认值即可。本教程的完整 JSON 例子用 `euler` 与 `normal`，与官方 API 格式示例一致。

| 输入 | 类型 | 必填 | 默认 / 范围 | 作用 |
|---|---|---|---|---|
| `model` | MODEL | 是 | — | 提供去噪的扩散模型 |
| `seed` | INT | 是 | 默认 0；0–18446744073709551615 | 决定初始噪声 |
| `steps` | INT | 是 | 默认 20；1–10000 | 去噪步数 |
| `cfg` | FLOAT | 是 | 默认 8.0；0–100 | 条件引导强度；官方建议约 6–8 |
| `sampler_name` | COMBO | 是 | 由当前版本采样器列表提供 | 去噪算法 |
| `scheduler` | COMBO | 是 | 由当前版本调度器列表提供 | 噪声衰减曲线 |
| `positive` | CONDITIONING | 是 | — | 正向提示词条件 |
| `negative` | CONDITIONING | 是 | — | 负向提示词条件 |
| `latent_image` | LATENT | 是 | — | 待去噪的初始潜变量 |
| `denoise` | FLOAT | 否 | 默认 1.0；0–1.0 | 去噪比例；文生图保持 1.0 |

输出只有一个 `LATENT`（输出槽 0）。界面里种子参数旁还会出现 `control_after_generate` 选项，决定 Run 之后种子是否变化；Ch 04 会把它与随机种子、固定种子的实验设计一起讲透。

### 3. 两个 CLIP Text Encode (Prompt)

在 `model > conditioning` 添加一个 `CLIP Text Encode (Prompt)`，把 `Load Checkpoint` 的 `CLIP` 输出连到它的 `clip` 输入。点击文本区输入正向提示词，例如：

```text
beautiful scenery nature glass bottle landscape, purple galaxy bottle
```

右键这个节点 → **Duplicate**，复制出第二个同名节点，把文本改成负向提示词，例如：

```text
text, watermark
```

再补两条线：正向节点的 `CONDITIONING` 输出接 `KSampler.positive`，负向节点的 `CONDITIONING` 输出接 `KSampler.negative`。两个节点都要各自从 `Load Checkpoint` 的同一个 `CLIP` 输出接 `clip`，不要把前一个节点的输出接到后一个节点的 `clip`。

| 端口 / 控件 | 类型 | 说明 |
|---|---|---|
| `text`（widget） | STRING，多行 | 要编码的提示词 |
| `clip`（输入槽） | CLIP | 文本编码器 |
| `CONDITIONING`（输出槽） | CONDITIONING | 编码后的条件，交给 KSampler |

如果 `clip` 输入拿到的值不是有效的 CLIP，节点会抛出运行时错误，提示 `clip input is invalid: None`，并提醒检查 checkpoint 是否包含有效的文本编码器。

### 4. Empty Latent Image

在 `model > latent` 添加 `Empty Latent Image`，把 `width` 和 `height` 都设为 `512`，`batch_size` 保持 `1`，再把它的 `LATENT` 输出连到 `KSampler.latent_image`。

| 控件 / 端口 | 类型 | 默认与约束（v0.49.0） | 说明 |
|---|---|---|---|
| `width` | INT | 默认 1024；最小 16；步长 8 | 目标图像宽度（像素） |
| `height` | INT | 默认 1024；最小 16；步长 8 | 目标图像高度（像素） |
| `batch_size` | INT | 默认 1；1–4096 | 一次生成的潜变量数量 |
| `LATENT`（输出） | LATENT | — | 内容为全零的潜变量 |

源码里这个节点创建的是 `[batch_size, 4, height // 8, width // 8]` 的张量，也就是 512×512 对应 `[1, 4, 64, 64]`。`width`/`height` 的步长是 8，不是任意整数：因为潜空间在每个空间维度上缩小了 8 倍。

### 5. VAE Decode

搜索 `VAE Decode` 并放置，接两条线：`KSampler` 的 `LATENT` 输出 → `VAE Decode.samples`；`Load Checkpoint` 的 `VAE` 输出 → `VAE Decode.vae`。输出 `IMAGE` 就是像素图。

| 端口 | 类型 | 说明 |
|---|---|---|
| `samples`（输入） | LATENT | 采样后的潜变量 |
| `vae`（输入） | VAE | 负责把潜变量解码成像素 |
| `IMAGE`（输出） | IMAGE | 像素空间图像批次，形状 `[B, H, W, C]`，一般为 RGB |

### 6. Save Image

从 `VAE Decode` 的 `IMAGE` 输出拖到空白画布，搜索并选择 `Save Image`，连线会自动接到 `images` 输入。`filename_prefix` 保持默认 `ComfyUI`。

| 端口 / 控件 | 类型 | 说明 |
|---|---|---|
| `images`（输入） | IMAGE | 要保存的图像批次 |
| `filename_prefix`（widget） | STRING，默认 `ComfyUI` | 输出文件名前缀，可带日期与节点值占位符 |
| `prompt`、`extra_pnginfo`（隐藏输入） | PROMPT / EXTRA_PNGINFO | 由 ComfyUI 自动填充，用于写入 PNG 元数据 |
| `images`（输出） | IMAGE | 原样返回输入图像，可继续接下游节点 |
| `ui`（仅界面） | UI_RESULT | 返回已保存文件列表，供前端预览 |

`Save Image` 是输出节点（`OUTPUT_NODE = True`）。没有输出节点时，即使画布上有 KSampler，执行图也可能没有可写的终点。默认保存为 `output/ComfyUI_00001_.png`，PNG 压缩级别为 4，并在开启元数据时写入 `workflow` 与 `prompt`（见 Ch 02）。

### 连线总表：9 条线

| # | 上游输出（类型） | 下游输入 |
|---|---|---|
| 1 | `Load Checkpoint.MODEL`（MODEL） | `KSampler.model` |
| 2 | `Load Checkpoint.CLIP`（CLIP） | 正向 `CLIP Text Encode.clip` |
| 3 | `Load Checkpoint.CLIP`（CLIP） | 负向 `CLIP Text Encode.clip` |
| 4 | 正向 `CLIP Text Encode.CONDITIONING`（CONDITIONING） | `KSampler.positive` |
| 5 | 负向 `CLIP Text Encode.CONDITIONING`（CONDITIONING） | `KSampler.negative` |
| 6 | `Empty Latent Image.LATENT`（LATENT） | `KSampler.latent_image` |
| 7 | `KSampler.LATENT`（LATENT） | `VAE Decode.samples` |
| 8 | `Load Checkpoint.VAE`（VAE） | `VAE Decode.vae` |
| 9 | `VAE Decode.IMAGE`（IMAGE） | `Save Image.images` |

搭完后，画布上应有 7 个节点、9 条连线。没有选中节点时按 `.` 让整张图适配屏幕；按 `Ctrl + S` 保存为 `part1/txt2img_sd15_512.json`，命名规则见 Ch 02。

## 运行、队列与输出

点击顶栏 **Run**，或在 Windows/Linux 按 `Ctrl + Enter`、macOS 按 `Cmd + Enter`。运行会把当前工作流序列化成 API prompt 放进队列；顶栏和队列面板显示排队与执行进度（未在本机实测，理论预期行为）。

完成后，结果会出现在：

- `Save Image` 节点内的预览；
- 左侧栏 **Assets → Generated**；
- Portable 与手动安装下的 `ComfyUI/output/ComfyUI_00001_.png`；Comfy Desktop 的输出位置以 Desktop 设置为准。

官方教程指出，重复运行时 KSampler 会按种子与 `control_after_generate` 设置使用不同的随机种子，因此每次生成可能不同；想复现某张图，先固定 `seed` 与 `control_after_generate`，并记下模型文件名与所有参数（Ch 04 给实验方法）。在 `Save Image` 节点上右键可另存图片。以上界面表现均“未在本机实测，理论预期行为”。

## 两个完整工作流例子

下面的 JSON 是 **API prompt 格式**（节点 ID → `class_type` + `inputs`），不是界面的 UI Workflow JSON。官方格式表说明 API 格式也能在界面加载，但不包含节点位置、颜色和分组；Ch 02 对比过两种 JSON，Ch 24 会深入服务端提交与格式转换。把下面任一 JSON 存成 `.json` 文件后，可用 `python3 -m json.tool` 校验语法。

### 例 1：最小可跑（负向提示词留空）

这是 7 节点、9 条线的完整执行快照。负向节点仍然存在，也接着 `KSampler.negative`，只是 `text` 为空字符串；因为 `negative` 是必填输入，不能省掉节点或连线。

```json
{
  "3": {
    "class_type": "KSampler",
    "inputs": {
      "seed": 156680208700286, "steps": 20, "cfg": 8.0,
      "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0,
      "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]
    }
  },
  "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "v1-5-pruned-emaonly-fp16.safetensors"}},
  "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
  "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "beautiful scenery nature glass bottle landscape, purple galaxy bottle", "clip": ["4", 1]}},
  "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["4", 1]}},
  "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
  "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ComfyUI", "images": ["8", 0]}}
}
```

读法：节点 `4` 的 `["4", 0]`、`["4", 1]`、`["4", 2]` 分别取 `Load Checkpoint` 的 `MODEL`、`CLIP`、`VAE` 三个输出槽；节点 `3` 的 `model`、`positive`、`negative`、`latent_image` 四条输入各自指回上游节点。节点 ID 只是键名，你可以换成任意不冲突的字符串，但连线引用必须与键名一致。界面里的节点标题（如 `Load Checkpoint`）由类名映射而来，不需要写进 API prompt。

### 例 2：加负向提示词与竖幅尺寸变体

在例 1 基础上改三处：负向 `text` 改为 `"text, watermark"`，`width/height` 改为 `512×768`，`filename_prefix` 改为 `"ComfyUI_512x768"`。其余参数（seed、steps、cfg、sampler、scheduler、denoise）保持不变，方便观察负向提示词与尺寸各自带来的变化。

```json
{
  "3": {
    "class_type": "KSampler",
    "inputs": {
      "seed": 156680208700286, "steps": 20, "cfg": 8.0,
      "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0,
      "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]
    }
  },
  "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "v1-5-pruned-emaonly-fp16.safetensors"}},
  "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 768, "batch_size": 1}},
  "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "beautiful scenery nature glass bottle landscape, purple galaxy bottle", "clip": ["4", 1]}},
  "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "text, watermark", "clip": ["4", 1]}},
  "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
  "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ComfyUI_512x768", "images": ["8", 0]}}
}
```

512×768 的潜变量是 `[1, 4, 96, 64]`（高 768÷8=96，宽 512÷8=64）。SD1.5 主要在 512×512 上训练，竖幅会改变构图约束；它仍然落在常用尺寸范围内，但质量是否稳定取决于模型与你机器上的显存。这里同时改了两个变量，适合看“变体长什么样”，不适合用来判断某个变量单独造成的影响；单变量对照见 Ch 04 与练习 A。

## 失败案例：三种最常见的“跑不起来”

### 1. 缺模型：`... is missing`

**现象**（官方教程给出的提示形式）：加载工作流后出现 `v1-5-pruned-emaonly-fp16.safetensors is missing`。右侧面板的 **Issues** 标签会在 **Missing Models** 下列出该文件，并在文件名下方显示它应放入的目录，例如 `checkpoints`。

**原因**：`Load Checkpoint` 的 `ckpt_name` 指向文件，但文件不在 ComfyUI 读取的 `checkpoints` 目录中，或文件已改名。

**处理**：把模型放回对应的 `checkpoints` 目录，再按 `R` 或点 Issues 面板的刷新按钮。若界面提供 **Download** 按钮且链接是受支持的来源，Desktop 可下载到 Downloads 模型目录，Portable 与手动安装会由浏览器下载后手动移动。以上界面行为未在本机实测，理论预期行为；验证方式是打开任意包含缺失模型的工作流，观察问题详情指向的目录，放入文件后按 `R` 确认提示消失。

### 2. 必填输入缺失：`Required input missing`

**现象**：点 Run 时提示 `KSampler is missing a required input: latent_image`。官方文档明确说明这类报错会指出节点名与具体输入名。

**原因**：`Empty Latent Image` 的 `LATENT` 输出没有接到 `KSampler.latent_image`，或连线被删除/替换。`KSampler` 的 `model`、`positive`、`negative`、`latent_image` 都是必填输入，缺任何一条都无法进入执行。

**处理**：按报错里的输入名补线，再 Run。排查时可以先看节点上哪个输入圆点没有连线；画布放大后看红线/空槽，或打开右侧 Issues。本站主机没有 ComfyUI，报错文本与触发条件来自官方文档，未在本机实测；验证方式是故意断开 `latent_image` 后点 Run，观察提示是否点名该输入。

### 3. 负向提示词没接或接反

**现象 A（没接）**：`KSampler.negative` 空着，报 `KSampler is missing a required input: negative`，工作流在执行前被拦住。

**现象 B（接反）**：正向文本接到 `negative`、负向文本接到 `positive`。工作流能跑，但画面会偏离你想要的描述，并接近负向词里的内容。两个节点都只输出 `CONDITIONING`，类型完全相同，连线不会报类型错误，只能靠语义和实验发现。

**现象 C（同一个节点接到正负两端）**：`cond` 与 `uncond` 相同。ComfyUI 的 CFG 公式是 `uncond + (cond - uncond) * cfg`，两者相同时差值项为 0，条件引导退化，调高 CFG 也几乎没有效果。它不是“负向写空”，而是把正负条件变成了同一个。

**处理**：给两个提示词节点贴清楚标签（例如用 Frame 分组或改标题），连接前确认源节点是正向还是负向。删除一条线的方法是把线拖到空白处，或重新从一个 `CONDITIONING` 输出拖到目标输入替换旧线。以上运行效果未在本机实测，理论预期行为；验证方式是固定 seed 与其余参数，分别跑正确接法、正负互换、同一节点接两端三组并对比。

## 底层机制：一条 512×512 文生图内部发生了什么

把 7 个节点连起来后，一次执行的数据形状大致如下（数值来自 v0.49.0 源码与官方 datatypes 文档）：

```text
Load Checkpoint
  ├─ MODEL ─────────────────────────────▶ KSampler（每步调用一次）
  ├─ CLIP ──▶ CLIPTextEncode(正向) ─┐
  │          CLIPTextEncode(负向) ─┴─▶ CONDITIONING ─▶ KSampler(positive/negative)
  └─ VAE ───────────────────────────────────────────▶ VAEDecode

EmptyLatentImage(512×512, batch=1)
  └─ LATENT: samples 形状 [1, 4, 64, 64] ─▶ KSampler.latent_image
                                             │ 20 步去噪
                                             ▼
                                    LATENT: samples [1, 4, 64, 64]
                                             │ VAEDecode
                                             ▼
                                  IMAGE: [1, 512, 512, 3]（RGB）
                                             │ SaveImage
                                             ▼
                              output/ComfyUI_00001_.png（含 workflow/prompt 元数据）
```

几个关键点：

1. **CLIP 编码只做一次，采样阶段做很多次**：两个 `CLIPTextEncode` 在每次执行中各运行一次，输出 `CONDITIONING` 被 KSampler 在每一步采样中反复使用；模型推理才是耗时主体。
2. **潜变量尺寸是图像尺寸的 1/8**：`EmptyLatentImage` 生成 `[B, 4, H//8, W//8]`，所以 512×512 在潜空间里是 `64×64` 的 4 通道张量，而不是 `512×512×3` 像素张量。这就是 VAE 压缩带来的计算量下降（Ch 04 展开）。
3. **KSampler 输入的是 LATENT，输出仍是 LATENT**：它不直接产生像素图；`VAE Decode` 才做潜空间 → 像素空间转换。把 KSampler 的输出直接接到 `Save Image.images` 会被类型系统拒绝，因为 `LATENT` 与 `IMAGE` 不兼容。
4. **Save Image 是执行终点**：它接收 `IMAGE`，写出 PNG，并通过隐藏输入 `prompt` 与 `extra_pnginfo` 把本次执行快照写入元数据。所以生成后再改画布，旧 PNG 里仍是生成当时的图。
5. **固定 seed 与缓存**：同一个工作流、同一组输入连续运行时，ComfyUI 会复用缓存节点结果；如果界面把种子随机化，KSampler 的输入变化，采样及其下游需要重新计算（未在本机实测，理论预期行为；验证方法是连续 Run 两次，观察 `Save Image` 的 seed 与耗时/输出是否变化）。

## 对比与取舍

| 起步方式 | 你能控制什么 | 优点 | 代价 / 边界 |
|---|---|---|---|
| 从空白画布手工搭 7 节点 | 每个节点、每条线、每个参数 | 建立可迁移的心智模型，排错有依据 | 第一次较慢；容易漏线 |
| 拖入带工作流的示例 PNG | 打开后可以改参数和结构 | 最快看到结果，适合对照官方示例 | 容易把模板当黑盒，遇到缺模型不知从哪查 |
| 用官方模板/预设 | 参数与节点结构已配好 | 新模型上手快 | 模型、节点包与版本依赖多，迁移成本高 |
| 直接写 API prompt JSON | 精确的节点 ID、输入与连线 | 可版本控制、可脚本生成 | 没有布局，调试要回界面或看日志 |

| 参数或结构选择 | 本教程选择 | 理由 | 什么时候改 |
|---|---|---|---|
| checkpoint | SD1.5 `v1-5-pruned-emaonly-fp16.safetensors` | 官方入门教程使用；512×512 基线明确 | 学完 Ch 04、Ch 05 后换 SDXL/Flux 或拆分模型 |
| 负向提示词 | 两个 `CLIPTextEncode`，其中一个可为空 | `negative` 是必填，空字符串是合法基线 | 想抑制水印/文字时填负向词 |
| 尺寸 | 512×512 | SD1.5 的训练分辨率，8GB 入门预算友好 | 做构图实验时改 512×768 等 8 的倍数 |
| 采样器/调度器 | `euler` / `normal` | 官方 API 示例组合，行为容易理解 | Ch 04 做单变量比较时再换 |

## 踩雷集锦

1. **“模型放进 `models/` 根目录就会出现在下拉框” → 层级错了。** `Load Checkpoint` 扫描的是 `models/checkpoints`；Desktop 是共享模型目录下的 `checkpoints`。放对后按 `R` 刷新。
2. **“只保留正向提示词节点就行，负向可以省掉” → `negative` 是必填输入。** 必须有一个 `CLIPTextEncode`（或等价的条件来源）接到 `KSampler.negative`；文本可以为空，节点与连线不能省。
3. **“正负两个提示词节点接反也能跑，所以没关系” → 能跑不等于接对。** 两者输出都是 `CONDITIONING`，类型检查不会拦住语义互换；接反会让画面朝负向词方向走。
4. **“`width`/`height` 想填多少填多少” → 它们以 8 为步长。** `EmptyLatentImage` 源码里 `step: 8`，内部做 `height // 8`、`width // 8`；非 8 的倍数会被界面限制或在下取整时产生意外尺寸。
5. **“`KSampler` 输出可以直接预览保存” → 它输出 `LATENT`。** 必须经过 `VAE Decode` 变成 `IMAGE` 才能接 `Save Image`；把 `LATENT` 往 `images` 上拖会被类型拒接。
6. **“跑出图后就自动记住了所有设置” → 工作流和参数要自己保存。** PNG 元数据能恢复图与参数，但模型、输入和自定义节点不在其中；`Ctrl + S` 保存 JSON、记录 seed 与模型版本，Ch 02 的清单仍然适用。

## 进阶：再往深一层

- **看懂输出槽编号**：在 API prompt 里，`["4", 0]`、`["4", 1]`、`["4", 2]` 分别是 MODEL、CLIP、VAE。界面上的端口顺序来自节点 `RETURN_TYPES` 的定义顺序；换一个 checkpoint 加载器（例如拆分式加载）时，槽位编号要重新核对。
- **空负向与“无负向”的差别**：空字符串仍会被 CLIP 编码成一段条件向量，作为 `uncond` 参与 CFG；它与“不接 negative”不是一回事，后者直接是缺少必填输入。
- **KSamplerAdvanced**：内置 `KSamplerAdvanced` 把 `add_noise`、`noise_seed`、`start_at_step`、`end_at_step`、`return_with_leftover_noise` 暴露出来，适合两段式采样与放大器工作流（Ch 09、Ch 23 会用到）。
- **官方参数网格**：官方 text-to-image 教程在 Comfy Hub 上提供同提示词同种子的 CFG × steps × sampler × scheduler 网格，可以先看趋势，再用 Ch 04 的方法在自己的机器上复现。
- **拆分加载**：SD1.5 的 checkpoint 把 UNet、CLIP、VAE 打包在一个文件；后续章节会改为 `UNETLoader` / `CLIPLoader` / `VAELoader`，节点数量变多，但数据流仍是本章这五段。

## 动手练习

1. **空白重建**：关闭 Ch 03，按记忆从空白画布搭 7 节点、9 连线文生图，保持默认参数运行一次。验收：能指出每条线对应的类型，输出文件出现在 `output/`（未在本机实测，理论预期行为）。
2. **故意断线**：断开 `KSampler.latent_image`，点 Run，记录报错文本；再接回并断开 `negative`，记录第二次报错。验收：两次报错都包含节点名和输入名。
3. **负向对照**：固定 seed、steps、cfg、size，先后用空负向与 `text, watermark` 生成两张，比较水印/文字出现情况。验收：保存两张图与参数记录，不用“感觉”判断。
4. **尺寸变体**：把 512×512 改成 512×768，运行一次并记录输出尺寸与潜变量形状（`[1,4,96,64]`）。验收：能说出为什么宽高必须是 8 的倍数。
5. **API JSON 导出**：用 `File → Export (API)` 导出本章工作流，与文中的例 1 对比字段差异。验收：能指出 `_meta`、节点顺序差异，以及为什么没有节点坐标。

## 本章重点整理

- 7 个节点、6 种类型、9 条连线：`Load Checkpoint`、2×`CLIP Text Encode (Prompt)`、`Empty Latent Image`、`KSampler`、`VAE Decode`、`Save Image`。
- `Load Checkpoint` 的 `ckpt_name` 从 `models/checkpoints` 读取，输出顺序是 MODEL、CLIP、VAE（槽位 0、1、2）；文件不在扫描目录时显示 `... is missing`，按 `R` 刷新。
- `CLIP Text Encode` 接收 `text`（STRING）与 `clip`（CLIP），输出 `CONDITIONING`；正向与负向各需要一个，接反类型不会报错但语义会错。
- `Empty Latent Image` 接收 `width`、`height`（默认 1024、步长 8）与 `batch_size`（默认 1），输出 `[B, 4, H//8, W//8]` 的 LATENT；512×512 对应 `[1,4,64,64]`。
- `KSampler` 必填 `model`、`seed`、`steps`、`cfg`、`sampler_name`、`scheduler`、`positive`、`negative`、`latent_image`；默认 `steps=20`、`cfg=8.0`、`denoise=1.0`，输出 LATENT。
- `VAE Decode` 把 LATENT + VAE 转成 IMAGE；`Save Image` 是输出节点，默认保存 `output/ComfyUI_00001_.png` 并写入工作流元数据。
- 三类常见失败：缺模型（`... is missing`）、缺必填输入（`KSampler is missing a required input: latent_image`）、负向未接/接反/与正向同源导致 CFG 退化。
- API prompt JSON 用节点 ID 映射 `class_type` 与 `inputs`，连线写成 `["上游ID", 输出槽]`；可直接用于程序提交，也能在界面打开但没有布局（Ch 24 深入）。

## 自我检核

- [ ] 不画图，能说出 7 个节点的名称、顺序和每个节点的输出类型吗？
- [ ] 9 条连线里，哪两条从 `Load Checkpoint` 的同一个 `CLIP` 输出出发？为什么可以一条输出连多个输入？
- [ ] 如果没有负向提示词节点，会发生什么？负向节点存在但 `text` 为空，和完全不接 `negative` 有什么区别？
- [ ] 为什么 `Empty Latent Image` 的 512×512 在潜空间里是 64×64，而不是 512×512？
- [ ] `KSampler` 的输出能不能直接接 `Save Image`？为什么？中间缺了哪个节点？
- [ ] 报错 `KSampler is missing a required input: latent_image` 时，你的排查顺序是什么？
- [ ] 把正负提示词节点接反，工作流会报错吗？画面会发生什么？如何用实验验证？
- [ ] API prompt 里 `["4", 1]` 表示什么？它和 UI Workflow JSON 的连线表示有什么不同？

## 延伸阅读

- **[Your First Image in ComfyUI: Build a Text-to-Image Workflow](https://docs.comfy.org/get_started/first_generation)**
  - 读什么：Learn the parts of a Workflow、从空白画布添加节点的步骤、Run the Workflow、Fix a missing model 与 Troubleshoot。
  - 能学到什么：官方逐节点的搭建顺序、9 条连线的来源、缺模型与 Required input missing 的原始提示。
  - 前提知识：无；已安装 ComfyUI 并知道如何打开空白画布。
- **[ComfyUI Text to Image Workflow](https://docs.comfy.org/tutorials/basic/text-to-image)**
  - 读什么：节点解释（Load Checkpoint、Empty Latent Image、CLIP Text Encode、KSampler、VAE Decode、Save Image）与 Compare settings。
  - 能学到什么：每个节点在文生图中的职责、SD1.5 的 512×512 训练背景，以及 CFG/steps 网格的观察方式。
  - 前提知识：读完官方 first_generation 或已搭过一次 7 节点图。
- **[Load Checkpoint / KSampler / Save Image - ComfyUI Built-in Nodes](https://docs.comfy.org/built-in-nodes/overview)**
  - 读什么：在 Built-in Nodes 索引中打开 `CheckpointLoaderSimple`、`KSampler`、`EmptyLatentImage`、`VAEDecode`、`SaveImage` 的 Inputs 与 Outputs 表。
  - 能学到什么：字段名、默认值、取值范围与输出槽含义；版本变化时用来核对界面字段。
  - 前提知识：知道节点表格里类型列（INT/FLOAT/STRING/MODEL 等）的含义。
- **[ComfyUI Workflow API Format](https://docs.comfy.org/development/api-development/workflow-api-format)**
  - 读什么：Save Format vs API Format 表格、官方 7 节点 API 示例、Export Workflow (API) 与格式转换。
  - 能学到什么：`class_type`、`inputs`、`["节点ID", 槽位]` 的写法，以及 API 格式省略了哪些界面信息。
  - 前提知识：已保存过一份 UI 工作流，能在界面找到 Export 菜单。
- **[Stable Diffusion v1.5 archive (Hugging Face)](https://huggingface.co/Comfy-Org/stable-diffusion-v1-5-archive/blob/main/v1-5-pruned-emaonly-fp16.safetensors)**
  - 读什么：文件页与仓库说明；确认 `v1-5-pruned-emaonly-fp16.safetensors` 的来源与许可信息。
  - 能学到什么：教程所用 checkpoint 从哪里下载、文件实际叫什么；不要凭记忆拼模型文件名。
  - 前提知识：知道 Hugging Face 文件页的基本布局；下载前确认网络与磁盘空间。

→ [Ch 04 扩散与采样参数：潜空间、步数、CFG、采样器与种子](./04-diffusion-and-sampling-parameters.md)
