# Ch 10 LoRA：加载、强度、叠加与风格/角色权重

> **目标**：理解 LoRA 的低秩适配机制，能准确使用 `Load LoRA` 的 `model`、`clip`、`lora_name`、`strength_model`、`strength_clip`，会搭单 LoRA 与多 LoRA 链式叠加，并能判断强度、叠加冲突与模型不兼容造成的失败。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15）与 docs.comfy.org 截至 2026-12-17 的页面为基线。本章编写环境没有安装 ComfyUI，也没有可用的 NVIDIA 运行时；所有节点行为、图像效果与显存表现均为“未在本机实测，理论预期行为”，并给出你在本机上的验证方法。

## 为什么需要这个？

一个完整 checkpoint 的权重动辄覆盖整套扩散模型与文本编码器。想让它学会一种画风、某张脸或某套服装，传统做法是继续训练全部权重，也就是完整微调（full fine-tuning）。完整微调的成本不只在训练：每个变体都要保存一整份大模型，分发、切换和回滚都很重；对 8GB 显存的个人机器，训练和存放多份完整权重都很难受。

LoRA（Low-Rank Adaptation，低秩适配）来自 Hu 等人在 2021 年发表的论文 *LoRA: Low-Rank Adaptation of Large Language Models*。原论文的出发点是：大模型预训练后，针对下游任务完整重训全部参数变得不现实；LoRA 冻结预训练权重，在 Transformer 的每层注入可训练的低秩分解矩阵，从而大幅减少可训练参数。论文报告，在 GPT-3 175B 的设定下，相比用 Adam 完整微调，LoRA 把可训练参数减少约 10,000 倍、GPU 显存需求减少约 3 倍，并在 RoBERTa、DeBERTa、GPT-2、GPT-3 上保持与完整微调相当或更好的质量。论文还强调：由于低秩增量可以在推理前合并回原权重，它不像传统 adapter 那样增加推理延迟。这个“大模型加小补丁”的思路，后来被广泛移植到 Stable Diffusion、SDXL、Flux 等图像模型上。

在 LoRA 之前，图像创作者主要靠提示词、Textual Inversion 嵌入或完整微调来控制风格与角色。提示词控制不了训练数据里没有的稳定人脸；完整微调又太重；Textual Inversion 只在文本编码空间学一个新词，适合概念提示，但对细节外观的塑形能力有限。LoRA 的取舍正好落在中间：它需要训练或下载，但文件小、可叠加、可以按强度调节，也能和提示词、ControlNet、参考图条件配合。

需要先纠正一个常见误解：LoRA 不是“滤镜开关”，也不是保证角色永不变化的保险。它是对基础模型权重和文本编码器的增量修改；强度、叠加顺序、底模版本、触发词都会改变结果。

## 先建立直觉

先看 LoRA 在权重层面做了什么。对某个线性层权重矩阵 $W_0 \in \mathbb{R}^{d \times k}$，LoRA 冻结 $W_0$，额外学习两个小矩阵 $B \in \mathbb{R}^{d \times r}$ 与 $A \in \mathbb{R}^{r \times k}$，其中秩 $r \ll \min(d, k)$。前向计算从 $xW_0$ 变成：

```
基础权重 W0（冻结不动）
        +
低秩增量 ΔW = B · A   （B 和 A 可训练，r 很小）
        × strength_model
        =
加载 LoRA 后的有效权重
```

在图像模型里，LoRA 通常同时包含两类补丁：

```
Load Checkpoint (MODEL, CLIP, VAE)
   ├── MODEL → Load LoRA → MODEL ─────────────→ KSampler.model
   └── CLIP  → Load LoRA → CLIP → CLIP Text Encode → KSampler.positive/negative
                                  ▲
                                  │
                            触发词写在这里
```

几个术语先定义清楚：

- **底模（base model / checkpoint）**：LoRA 训练时依附的基础模型。底模架构或训练底库不同，LoRA 补丁的键名和维度就可能对不上。
- **adapter / LoRA 文件**：保存增量权重的小文件，放在 `ComfyUI/models/loras/`。
- **rank（秩）**：增量矩阵的中间维度。秩越高，可表达的变化越多，文件通常也越大。
- **trigger words（触发词）**：训练时与目标概念绑定的词或短语。它本身不是魔法开关，而是模型在训练数据里学到的提示线索。
- **strength_model / strength_clip**：加载时对“扩散模型补丁”和“文本编码器补丁”分别施加的缩放系数。

把 LoRA 想成给底模加一段“可调音量的风格/角色补丁”：`strength_model` 控制扩散模型受补丁影响多少，`strength_clip` 控制文本编码器受补丁影响多少。两者分开，是因为训练时这两部分可以独立学习，推理时你也需要分别调。

> 如果你对 MODEL、CLIP、CONDITIONING 这些连线类型还不熟，先回看 [Ch 01 节点图心智模型](./01-node-graph-mental-model.md) 与 [Ch 06 提示词与条件](./06-prompts-and-conditioning.md)。

## 目录、节点与参数

### LoRA 文件放在哪里

ComfyUI 默认扫描 `ComfyUI/models/loras/`，也支持子目录。官方 `Load LoRA` 节点文档说明：节点会自动检测该目录（包括子文件夹），并读取 `extra_model_paths.yaml` 里配置的额外路径。你可以在桌面版或额外路径配置中共享其他目录，避免重复复制几 GB 的权重文件（目录配置细节见 [Ch 00 环境与安装](./00-installation-and-environment.md)）。

复制文件后，如果节点下拉列表没有更新，按官方常见问题页的做法：在画布按 `r` 刷新节点定义，或重启 ComfyUI。文件扩展名与格式要匹配节点支持的加载格式；不要把 checkpoint 直接改后缀放进 `loras/`。

### `Load LoRA` 节点输入与输出

官方 LoRA 教程把节点称为 `Load LoRA`；当前版本内置节点文档同时称它为 `Load LoRA (Model and CLIP)`，节点类是 `LoraLoader`。它的字段如下（参数范围与默认值来自 ComfyUI 源码 `nodes.py`）：

| 参数 | 数据类型 | 默认值与范围 | 作用 |
|---|---|---|---|
| `model` | MODEL | 必填连线 | 接入底模的扩散模型 |
| `clip` | CLIP | 必填连线 | 接入底模的文本编码器 |
| `lora_name` | 下拉选择 | 来自 `models/loras` 扫描结果 | 选择要加载的 LoRA 文件 |
| `strength_model` | FLOAT | 默认 `1.0`，范围 `-100.0` 到 `100.0`，步长 `0.01` | 缩放扩散模型补丁；数值越高，LoRA 对去噪过程的影响越强 |
| `strength_clip` | FLOAT | 默认 `1.0`，范围 `-100.0` 到 `100.0`，步长 `0.01` | 缩放文本编码器补丁；影响提示词编码与条件 |

节点输出两个类型：`MODEL`（应用 LoRA 后的扩散模型）与 `CLIP`（应用 LoRA 后的文本编码器）。官方节点文档给的使用建议是：这两个强度通常在日常生成中取 `0~1`，数值越高，模型调整效果越明显。源码的提示文字还说明该值可以为负；负值属于实验性用法，不能当成常规推荐。

如果 LoRA 只含扩散模型补丁、不需要改 CLIP，可以用 `Load LoRA (Model Only)`（节点类 `LoraLoaderModelOnly`）。它的输入是 `model`、`lora_name`、`strength_model`，输出只有 `MODEL`，内部把 `strength_clip` 固定为 `0`。官方 Flux 教程里的 `flux1-depth-dev-lora.safetensors` 就是通过 `LoraLoaderModelOnly` 加载的。

本基线检查的 ComfyUI 源码里还提供 `Load LoRA (Model)` 与 `Load LoRA (Text Encoder)` 这类堆叠节点（节点类 `LoadLoraModel`、`LoadLoraTextEncoder`），可以在一行行列表里同时管理最多 20 个 LoRA 及其 `strength` 和 `enabled`。它们的具体界面名称以你当前版本的节点列表为准；本章主线仍用官方教程里的 `Load LoRA` 链式接法。

## 单 LoRA：从底模到采样器

最小可用链路如下（`→` 表示连线，括号里是输出类型）：

```
Load Checkpoint (MODEL, CLIP, VAE)
  ├─ MODEL → Load LoRA (MODEL) ─────────────────────→ KSampler.model
  ├─ CLIP  → Load LoRA (CLIP)  → CLIP Text Encode (CONDITIONING) → KSampler.positive / negative
  └─ VAE   → VAE Decode
Load Empty Latent Image (LATENT) → KSampler.latent_image
KSampler (LATENT) → VAE Decode (IMAGE) → Save Image
```

操作顺序与验证点：

1. `Load Checkpoint` 选择与 LoRA 匹配的底模。
2. `Load LoRA` 的 `model` 接 checkpoint 的 `MODEL`，`clip` 接 checkpoint 的 `CLIP`。
3. `lora_name` 选择目标 LoRA；先保持 `strength_model=1.0`、`strength_clip=1.0` 建立基线。
4. 把 `Load LoRA` 输出的 `MODEL` 接到 `KSampler.model`，输出的 `CLIP` 接到两个 `CLIP Text Encode`。
5. 固定 seed、步数、CFG、采样器和分辨率，只改 `strength_model`，按 `0.0 / 0.4 / 0.7 / 1.0` 做单变量扫描，记录哪一档最接近目标。

“未在本机实测，理论预期行为”：在相同 seed 与其余参数不变时，`strength_model=0.0` 与 `0.0` 附近的结果应接近未加载 LoRA 的底模；增大强度会逐步增强 LoRA 学到的风格或角色特征。你的验证方法：保存每个强度的输出图，用图像查看器并排对比，或比较文件哈希确认它们确实不同。

### 强度怎么定

官方教程只给出“通常 `0~1`、越高越强”的方向，没有给适用于所有 LoRA 的万能值。实际起点可以这样选：

| 场景 | 起始尝试 | 理由 |
|---|---|---|
| 风格 LoRA，想保留底模质感 | `strength_model 0.4~0.7` | 降低风格压过底模和提示词的风险 |
| 角色 LoRA，想稳定身份 | `strength_model 0.8~1.0` | 身份特征通常需要较强注入；仍要配合角色提示词 |
| 只改文本编码器行为 | 单独调 `strength_clip` | 观察提示词响应变化，不要同时改两个维度 |
| 做减法/反向实验 | 小幅负值 | 源码允许负值；结果可能不只是“减弱”，必须单独验证 |

这些是规划用的起点，不是效果保证。具体 LoRA 的模型卡常会给出推荐权重，优先按模型卡试，再做自己的 A/B。

两个强度分开还有一个诊断作用。固定其他参数时，四种组合代表不同实验：

| `strength_model` | `strength_clip` | 理论预期 | 适合验证什么 |
|---|---|---|---|
| `0` | `0` | 等于绕过该 LoRA（源码在两个强度都为 0 时直接返回原模型与 CLIP） | 确认基线图和“无 LoRA”一致 |
| `1` | `0` | 只应用扩散模型补丁，文本编码器保持原样 | 判断外观/风格变化是否来自模型路径 |
| `0` | `1` | 只应用文本编码器补丁，扩散模型保持原样 | 判断提示词理解是否被 LoRA 改写 |
| `1` | `1` | 两条路径都应用 | 正常使用；也是强度扫描的起点 |

以上对照属于“未在本机实测，理论预期行为”。验证方式：固定 seed 与提示词，分别跑四张图，观察 `strength_clip` 单独开启时画面是否变化，以及模型路径单独开启时风格/角色是否仍然出现。不同 LoRA 可能只包含其中一种补丁，此时对应的 `strength` 可能没有可见效果。

### 触发词（trigger words）

触发词是训练时与目标概念绑定的文字线索。ComfyUI 的 `Load LoRA` 节点**不会**替你自动把触发词写进提示词；是否需要、具体写什么，取决于该 LoRA 的训练说明。验证与使用顺序：

1. 打开 LoRA 的来源页或模型卡，找训练说明、示例提示词和触发词。
2. 在正向 `CLIP Text Encode` 里加入触发词，其他提示词保持一致。
3. 固定 seed，对比“有触发词”和“无触发词”两张图；如果差别很小，说明该 LoRA 可能没有依赖显式触发词，或少见词已经足够。
4. 不要把触发词写进负向提示词来“关闭”LoRA；真要关闭，先把 `strength_model` 和 `strength_clip` 设为 `0`，或用 `Ctrl+B` 绕过节点（界面快捷键以当前版本为准）。

触发词不是角色一致性的充分条件。角色 LoRA 学到的外观仍会受到底模、提示词、分辨率、姿态和光照影响。

### 拆分模型与 Model Only 接法

不是所有模型都用 `Load Checkpoint` 一次加载。以官方 Flux 教程为例：Flux 使用 `Load Diffusion Model` 加载扩散模型、`DualCLIPLoader` 加载文本编码器、`Load VAE` 加载 VAE。此时 LoRA 的接法随之变化：

```
Load Diffusion Model (MODEL) ─┐
                              ├→ Load LoRA (MODEL, CLIP) → KSampler.model
DualCLIPLoader (CLIP) ────────┘         │
                                        └→ CLIP → CLIP Text Encode
```

如果 LoRA 只提供扩散模型补丁，例如官方 Flux 教程中的 `flux1-depth-dev-lora.safetensors`，教程用 `Load LoRA (Model Only)` 接在 `Load Diffusion Model` 与采样器之间。判断该用哪个节点，看 LoRA 文件包含哪些补丁；不确定时先用同时接 `MODEL` 和 `CLIP` 的 `Load LoRA`，若发现 `strength_clip` 完全不影响结果，再考虑 Model Only 接法。

## 多 LoRA：链式叠加

官方 `ComfyUI Multiple LoRAs` 教程示范了链式接法：把两个 `Load LoRA` 节点串起来，同时应用 `blindbox_V1Mix` 与 `MoXinV1` 两个 LoRA，得到混合风格。节点文档也明确说明：`Load LoRA` 支持链式连接，多个节点串联即可叠加多个 LoRA。

链路结构：

```
Load Checkpoint
  ├─ MODEL → Load LoRA #1 → MODEL → Load LoRA #2 → MODEL → KSampler.model
  └─ CLIP  → Load LoRA #1 → CLIP  → Load LoRA #2 → CLIP  → CLIP Text Encode
```

每个 `Load LoRA` 都有自己的 `lora_name`、`strength_model`、`strength_clip`。`Load LoRA #2` 接收的是 #1 已经打补丁的模型和 CLIP；最终模型等于在底模上按顺序叠加两个增量。

叠加时的控制策略：

1. **先分别测单 LoRA**：记录每个 LoRA 单独在 `0.5 / 0.8 / 1.0` 下的表现，避免把两个未知效果混在一起。
2. **再叠两个**：先各取保守强度（例如各 `0.5~0.7`），确认不互相压制，再逐步提高。
3. **一次只改一个强度**：固定 seed 和提示词，改 A 的强度时保持 B 不变。
4. **交换顺序做对照**：当两个 LoRA 都修改同一批层时，顺序可能影响最终补丁；官方教程没有承诺顺序无关，所以要用固定 seed 的 A/B 测试确认你的组合。
5. **记录完整栈**：文件名、顺序、`strength_model`、`strength_clip` 全部写进实验记录；只写“加载了两个风格 LoRA”无法复现。

提示词与触发词会同时作用于整个栈。如果两个 LoRA 各有触发词，先把两个触发词都放进正向提示词，再检查哪一个在抢画面。多 LoRA 叠加不是“越多越好”：每个 LoRA 都往同一组权重里加增量，冲突会累积。

## 组合强度与顺序：把实验做干净

多 LoRA 的难点不是连线，而是把变量隔离开。下面是一张可以直接照抄的实验表结构：

| 实验编号 | LoRA A | A 的 model / clip | LoRA B | B 的 model / clip | seed | 观察结论 |
|---|---|---|---|---|---|---|
| E1 | 无 | - | 无 | - | 42 | 底模基线 |
| E2 | A | 0.7 / 0.7 | 无 | - | 42 | A 单独效果 |
| E3 | 无 | - | B | 0.7 / 0.7 | 42 | B 单独效果 |
| E4 | A | 0.5 / 0.5 | B | 0.5 / 0.5 | 42 | 低强度叠加 |
| E5 | A | 0.7 / 0.7 | B | 0.7 / 0.7 | 42 | 中强度叠加 |
| E6 | B | 0.5 / 0.5 | A | 0.5 / 0.5 | 42 | 交换顺序对照 |

E6 的目的不是追求“正确顺序”，而是确认这个组合对顺序是否敏感。如果 E4 与 E5 都出现颜色或结构崩坏，先回到 E2、E3 确认是哪个 LoRA 的问题，不要同时降两个来掩盖原因。

提示词也要一起做对照。若 A 与 B 各有触发词，分别测试“只写 A 触发词”“只写 B 触发词”“两个都写”，观察触发词是否让另一个 LoRA 的效果被压制。触发词与强度同时改，会让结论无法归因。

## 失败案例：强度、污染与不兼容

**案例 1：强度过高。** 把风格 LoRA 的 `strength_model` 拉到 `1.8~2.5`，常见结果是颜色过饱和、线条变粗或糊成一片、皮肤塑料感、解剖结构崩坏，提示词里的场景描述被风格淹没。原因是 LoRA 增量被过度放大，压过了底模和文本条件。修正顺序：先把 `strength_model` 降到 `0.5~0.8`，再单独检查 `strength_clip`，最后才考虑换底模或减少其他 LoRA。以上为未在本机实测的理论预期；验证方式是同一 seed 下做强度梯度图，观察从哪一档开始出现崩坏。

**案例 2：强度过低或完全没生效。** `strength_model=0.05` 时画面几乎不变；`lora_name` 选错文件、把文件放进错误目录、复制后没刷新，也会表现为“加载了但没效果”。检查顺序：确认节点下拉里选的是目标文件、`strength_model` 和 `strength_clip` 没被设为 0、没有误按节点绕过、底模与 LoRA 架构匹配。触发词缺失只会让效果变弱或偏离，不会让任意 LoRA 都完全无效。

**案例 3：互相污染（concept pollution）。** 两个风格 LoRA 都携带自己的配色和笔触，叠加后可能出现“人物像角色 A、背景像风格 B、光照像风格 C”的拼贴感；角色 LoRA 与强风格 LoRA 叠加时，风格 LoRA 可能改掉角色的脸型、发色或服装材质。修正方法：先只留一个 LoRA 建立干净基线；把两个 LoRA 的强度都降一档；把风格迁移交给低强度风格 LoRA + 参考图条件，把身份交给角色 LoRA；如果仍然互相覆盖，分开生成再局部合成，或换兼容性更好的组合。

**案例 4：模型不兼容。** LoRA 训练时依附特定架构与底模：SD1.5 的 LoRA 不能正常套在 SDXL 或 Flux 上，SDXL 的 LoRA 也不能套在 SD1.5 上。表现可能是加载时报键名、维度或权重不匹配错误，也可能不报错但画面结构异常；具体报错文字以控制台为准。修正方法：看模型卡的 “Base Model / Trained on” 字段，选择同架构底模；不要用改文件名或改后缀的方式“修复”兼容性。

**案例 5：负强度被当成常规操作。** 源码允许 `-100` 到 `100`，负值会把补丁朝反方向缩放。它可能被用于某些减法实验，但效果不稳定，容易得到结构崩坏或语义反转。把它当成高级实验项，先在固定 seed 下小步测试，不要写进常规流程。

**案例 6：把 LoRA 当作跨场景身份保证。** 角色 LoRA 能记住训练集里的外观倾向，但不能保证任意角度、任意服装、任意光照下脸都不变；服装和场景仍需要提示词与参考条件控制。需要完整工程做法时回看 [Ch 13 角色与风格一致性](./13-character-and-style-consistency.md)。

## 显存与 8GB 机器：只谈机制，不编数字

本课以约 8GB 显存为默认基线。关于 LoRA 的显存影响，只能确认机制层面的结论：

- 底模仍是显存占用的主体；LoRA 文件通常远小于完整 checkpoint，但“文件小”不等于“显存增量等于文件大小”。
- 加载 LoRA 会读取增量权重，并在模型中应用补丁；叠加多个 LoRA 会增加需要保存或缓存的权重与补丁结构。具体增加多少取决于底模、LoRA 格式、精度、节点实现、分辨率和 ComfyUI 的卸载/缓存策略。
- ComfyUI 本身会在显存与系统内存之间做换入换出；显存不足时可能变慢或触发卸载，而不是直接给出某个固定倍数。
- 不同来源的“LoRA 只占多少 MB 显存”说法，如果没有说明底模、精度、分辨率与测量方式，不能直接套到你的机器上。

验证方法（需在你自己的 ComfyUI 环境执行）：固定工作流、分辨率和 seed，先只跑底模记录一次运行时间与峰值显存，再叠加 1 个、2 个 LoRA 分别重复，使用 `nvidia-smi -l 1` 或任务管理器观察峰值，同时记录单张耗时。以上测量结果属于你的环境，不要把它当成所有 8GB 卡的数字。

## 底层机制：LoRA 到底改了什么

### 低秩增量为什么省参数

对一个 $d \times k$ 的权重矩阵，完整更新需要 $d \times k$ 个参数；LoRA 只训练 $r(d+k)$ 个参数。下面这段纯 Python 只做算术，不依赖 torch 或 ComfyUI，可以在本机直接复现（这是本地实跑结果，不是 ComfyUI 运行结果）：

```python
d = k = 4096
for r in (4, 8, 16, 64):
    full = d * k
    lora = r * (d + k)
    print(f"d={d} k={k} r={r}: full={full:,} lora={lora:,} ratio={full // lora}:1")
```

实际输出：

```
d=4096 k=4096 r=4: full=16,777,216 lora=32,768 ratio=512:1
d=4096 k=4096 r=8: full=16,777,216 lora=65,536 ratio=256:1
d=4096 k=4096 r=16: full=16,777,216 lora=131,072 ratio=128:1
d=4096 k=4096 r=64: full=16,777,216 lora=524,288 ratio=32:1
```

这张表解释了 LoRA 为什么容易分发：在 $4096 \times 4096$ 的单层上，秩 8 的增量只有完整矩阵的 1/256。整个模型由很多层组成，不同层的秩可以不同，所以真实文件大小要按实际 LoRA 统计，不能拿单层比例当全模型数字。

### 从权重到画面

一次生成里，LoRA 影响两条路径：

1. **扩散模型路径（`strength_model`）**：补丁修改去噪网络预测噪声/速度的方式，改变画面如何从噪声收敛到图像。它影响构图倾向、纹理、材质、光照和角色外观。
2. **文本编码器路径（`strength_clip`）**：补丁修改 CLIP 对提示词与触发词的编码，让同一段文字产生不同条件向量。它影响模型如何“理解”你的提示词，尤其是触发词附近的语义。

需要明确边界：LoRA 原论文研究的是语言模型，图像模型上的 LoRA 把同样的低秩思想用到 UNet/DiT 的线性层与注意力投影等位置。训练时学到的秩、缩放系数和层选择都封装在 LoRA 文件里；推理时你无法通过 `strength_model` 改变它学过的内容，只能缩放补丁。训练数据里的偏差、水印、服装习惯也会一起被学进去，强度越高越明显。这也是为什么“下载一个 LoRA 就永久解决角色一致性”不成立：它只提供一部分外观先验，姿态、场景、光照仍要靠提示词、ControlNet、参考图与局部重绘共同约束。

因此，同一个 LoRA 的两个强度不是重复旋钮：只降 `strength_clip` 可能减轻“提示词被改写”的感觉，但风格/角色仍由模型路径注入；只降 `strength_model` 可能保留触发词的语义偏移，但减弱画风。想定位问题，分别做单变量测试。

推理时，低秩增量可以合并进原权重（$W = W_0 + \frac{\alpha}{r} BA$），这就是原论文所说“合并后不增加推理延迟”的含义；具体 LoRA 实现里的缩放方式可能使用 $\alpha/r$ 或其他等价参数。ComfyUI 的加载器负责把文件里的补丁应用到模型与 CLIP；它不一定每步都做显式矩阵合并，所以不要把这个公式当成 ComfyUI 内部实现细节的完整描述。

叠加多个 LoRA 时，补丁按节点链顺序作用在同一份模型上。如果两个补丁修改相同的权重键，后来的补丁会建立在前一个补丁之上；它们可能互补，也可能互相抵消或放大。不同架构的 LoRA 权重键对不上，加载器就无法正确应用，通常表现为报错或无效，这就是“模型不兼容”的机制来源。

## 排查表：症状、原因与验证

| 症状 | 常见原因 | 验证方法 | 修正方向 |
|---|---|---|---|
| 画面完全没变化 | 强度为 0、节点被绕过、选错文件 | 检查两个 strength 与 `lora_name`；对比 `0/0` 与 `1/1` 的输出 | 重新选文件、取消绕过、提高强度 |
| 画面轻微变化但目标概念不出现 | 缺触发词、强度太低、底模不匹配 | 有/无触发词 A/B；确认模型卡底模 | 补触发词、提高到推荐范围、换匹配底模 |
| 颜色过饱和、结构崩坏 | 强度过高、多个 LoRA 叠加过量 | 固定 seed 做强度梯度图 | 降到 `0.5~0.8`，减少叠加数量 |
| 提示词里的场景被风格吞掉 | 风格 LoRA 过强或 `strength_clip` 过强 | 只改 `strength_clip` 做单变量测试 | 降 `strength_clip`，在提示词里强调主体 |
| 两个 LoRA 效果像拼贴 | 概念重叠、层补丁冲突 | 单独跑 A、B，再交换顺序跑 | 降强度、更换组合、分开生成再合成 |
| 加载报错或输出异常结构 | 跨架构不兼容、文件损坏 | 核对模型卡底模与文件哈希，换匹配底模 | 换正确架构的 LoRA 或底模 |
| 换机器后效果变化 | 底模版本、精度、ComfyUI 版本或扩展不同 | 记录并对比环境清单与已安装节点 | 固定版本、快照与文件哈希 |

“未在本机实测，理论预期行为”：表中列的是排查顺序，不是对具体报错的逐字复现。实际控制台信息以你机器输出为准。

## 对比与取舍

| 方法 | 改变什么 | 成本与分发 | 模型兼容 | 控制方式 | 适合场景 |
|---|---|---|---|---|---|
| 完整微调 | 整套模型权重 | 训练成本高，单个文件大 | 绑定原底模 | 换 checkpoint | 需要系统性改变模型能力、有训练资源 |
| LoRA | 冻结底模，注入低秩增量 | 训练成本较低，文件小，易叠加 | 绑定底模架构与训练底模 | `strength_model` / `strength_clip`，可叠加 | 稳定风格、角色、服装、材质 |
| Textual Inversion / embedding | 文本编码器里的新词向量 | 文件很小 | 绑定文本编码器 | 触发词与权重语法 | 学一个概念词，不擅长精确塑形 |
| ControlNet | 额外空间条件分支 | 需要单独 ControlNet 模型 | 绑定基础模型 | 控制图、strength、起止百分比 | 控制姿态、深度、线稿、构图 |
| IP-Adapter | 图像提示适配器 | 社区节点与适配器模型 | 绑定基础模型与 CLIP Vision | 参考图、weight、起止范围 | 用参考图引导主体或风格（Ch 12） |
| 指令式编辑模型 | 用自然语言改图 | 模型通常较大 | 绑定各自模型家族 | 指令、参考图、参考 latent | 保留原图结构做局部修改（Ch 12） |

LoRA 与 ControlNet 不冲突：LoRA 决定“长成什么风格/谁”，ControlNet 决定“站在哪、什么姿态”。LoRA 与 IP-Adapter 也不冲突，但两者都会往模型里注入外观信号，叠加过强时会互相压制，需要分变量调参。

## 踩雷集锦

1. **“加载了 LoRA 就一定会变风格” → 强度、触发词、底模匹配三者缺一不可。**
   先确认 `lora_name` 选对、`strength_model` 和 `strength_clip` 不为 0、底模架构匹配，再检查模型卡里的触发词。任何一项错了，画面都可能看起来“没加载”。

2. **“`strength_model` 和 `strength_clip` 设成一样就行” → 两条路径影响不同。**
   模型路径改变去噪网络，CLIP 路径改变文本条件。排查角色不像或提示词失灵时，分别做单变量测试，而不是同时拧两个旋钮。

3. **“两个 LoRA 都开 1.0，效果叠加得更强” → 叠加可能互相覆盖或污染。**
   每个 LoRA 都在同一模型上打补丁。先单独测，再用保守强度叠加，固定 seed 对比顺序和强度，并记录完整栈。

4. **“SD1.5 LoRA 放到 SDXL 上也能凑合用” → 架构不匹配会报错或产生不可控结果。**
   看模型卡的底模字段，用同架构底模。文件名相同不代表权重兼容。

5. **“文件小，所以显存占用可以忽略” → 文件大小不等于显存增量。**
   加载补丁、叠加多个 LoRA 与缓存策略都会影响显存和内存；用你机器上的峰值测量说话，不要引用没有条件的数字。

6. **“负强度就是把风格反过来” → 负值是实验手段，不是稳定反向按钮。**
   源码允许负值，但结果可能破坏结构或语义。只在固定 seed 下做小步实验，不进入常规参数表。

## 进阶：再往深一层

**把 LoRA 当作版本化资产来管理。** 为每个 LoRA 建一条来源记录，至少包含：

| 字段 | 示例 | 为什么记录 |
|---|---|---|
| 文件名 | `my_style_v2.safetensors` | 与工作流里的 `lora_name` 对应 |
| 底模 / 架构 | SDXL / Flux.1 dev / SD1.5 | 避免跨架构误用 |
| 来源 URL | CivitAI 或 Hugging Face 页面 | 追溯作者与更新版本 |
| 作者与版本 | 作者名、发布日期、版本号 | 版本更新可能改变效果 |
| SHA256 | 文件哈希 | 防止“同名不同文件” |
| 触发词 | 模型卡给出的词或短语 | 复现训练时的提示条件 |
| 推荐强度 | 模型卡建议的范围 | 避免从 1.0 盲猜 |
| 许可证与限制 | 商用/转载/生成内容限制 | 合规与交付边界 |

**许可证与来源记录不是形式。** 很多 LoRA 的模型卡会写明允许或禁止的用途、是否允许商用、是否要求署名、是否禁止用于特定内容。不同来源的条款不同；发布作品或把 LoRA 放进工作流包之前，读一遍模型卡并保留链接与哈希。这里不构成法律意见，遇到模糊条款按你的项目要求向权利方确认。

**用 v0.49 的 LoRA 堆叠节点减少连线混乱。** 当栈里超过两三个 LoRA 时，逐节点串联会让画布横向膨胀。`LoadLoraModel` / `LoadLoraTextEncoder` 提供带 `enabled` 开关的列表行，适合做“开关式对照实验”：固定 seed，逐行启用/禁用，不必反复拔线。具体节点显示名与可用性以你当前版本为准。

**读模型卡时先看红旗。** 一份来源清楚的 LoRA 页面通常会给出底模、触发词、推荐权重、训练数据或示例图、许可证。值得停下来的红旗包括：底模写得含糊（只写“SD”而不写版本）、许可证缺失或与用途冲突、示例图与文件版本对不上、声称一个 LoRA 能同时适配所有架构、下载来源不是作者发布页。遇到这些情况，先小规模验证再进入正式工作流。

**LyCORIS 等变体怎么理解。** 官方 LoRA 教程说明：Lycoris、LoHa、LoKr、LoCon 等变体在 ComfyUI 里用同一套 `Load LoRA` 思路加载。它们属于低秩/分解适配的不同实现，文件扩展名和内部结构可能不同；对使用者来说，仍按“选择文件、接 model/clip、调强度”的流程处理，兼容性以模型卡和加载结果为准。

**做可控的 A/B 实验。** 固定底模、提示词、负向提示词、分辨率、步数、CFG、采样器与 seed，只改一个变量。记录文件名与参数，不要靠记忆比较。下一步会把“控制空间结构”的 ControlNet 接进来，见 [Ch 11 ControlNet](./11-controlnet.md)。

## 复现清单：把 LoRA 实验变成可复用资产

每次确定一套可用的 LoRA 组合后，把下面这份记录和输出图保存在同一目录。它比“记住大概开了 0.7”可靠，也方便你几天后排查“为什么这次画出来不一样”。

```markdown
# LoRA 实验记录

- ComfyUI 版本：v0.49.0
- 底模：<checkpoint 文件名与 SHA256>
- 分辨率 / 步数 / CFG / 采样器 / seed：<逐项填写>
- 正向提示词：<原文>
- 负向提示词：<原文>

## LoRA 栈（按节点顺序）

1. <lora A 文件名> | model=0.6 | clip=0.6 | 触发词=<...> | 来源=<URL>
2. <lora B 文件名> | model=0.5 | clip=0.0 | 触发词=<...> | 来源=<URL>

## 结论

- 保留强度：<...>
- 已排除的失败组合：<...>
- 许可证备注：<...>
```

这份记录有三类用途：复现同一张图、比较不同 LoRA 版本、向协作者解释你为什么选这个强度。工作流 JSON 里保存的是节点参数，但它不会自动记录模型卡的触发词、许可证和下载来源；这些要由你自己补齐。

## 动手练习

1. **单 LoRA 强度扫描**：选一个风格或角色 LoRA，用固定 seed 生成 `strength_model` 为 `0.0 / 0.4 / 0.7 / 1.0` 的四张图，`strength_clip` 固定 `1.0`。验收：四张图同尺寸同提示词，能指出从哪一档开始出现明显风格化，以及是否出现崩坏。
2. **区分两个强度**：固定 `strength_model=0.8`，只把 `strength_clip` 设为 `0.0 / 0.5 / 1.0` 生成三张。验收：写下你认为 `strength_clip` 改变了什么，并给出证据而不是猜测。
3. **触发词对照**：同一 LoRA、同一 seed，做“有触发词 / 无触发词”两张。验收：记录两张差异，如果几乎没有差异，回查模型卡确认该 LoRA 是否需要触发词。
4. **双 LoRA 叠加**：选两个风格或一个风格 + 一个角色 LoRA，先各自单独跑 `0.7`，再叠加 `0.5 + 0.5`、`0.7 + 0.7` 两组。验收：保存四张图，写出哪组出现互相污染，以及你如何降强度或换顺序。
5. **兼容性检查**：打开两个 LoRA 的来源页，抄下底模、触发词、推荐强度与许可证要点，填进上表。验收：能在加载前判断它们是否能与你的 checkpoint 搭配。

## 本章重点整理

- LoRA 来自 *Low-Rank Adaptation of Large Language Models*：冻结预训练权重，注入低秩增量 $\Delta W = BA$；原论文强调可训练参数和显存大幅下降，合并后不增加推理延迟。
- `Load LoRA` 同时接收 `MODEL` 与 `CLIP`，输出修改后的 `MODEL` 与 `CLIP`；字段是 `model`、`clip`、`lora_name`、`strength_model`、`strength_clip`。
- `strength_model` 控制扩散模型补丁，`strength_clip` 控制文本编码器补丁；官方建议日常取值通常在 `0~1`，源码允许负值但属于实验用法。
- 单 LoRA 的最小链路是 checkpoint → `Load LoRA` → 条件编码 + `KSampler`；多 LoRA 通过串联多个 `Load LoRA` 叠加，每个节点有独立强度。
- 触发词由训练说明决定，节点不会自动注入；没有触发词不必然失效，但要按模型卡验证。
- 常见失败：强度过高、强度过低、概念污染、跨架构不兼容、把负强度当常规、把 LoRA 当身份保证。
- LoRA 放在 `models/loras/`；记录来源、底模、触发词、推荐强度、许可证与哈希，是复现和合规的一部分。
- 8GB 下 LoRA 的显存影响取决于底模、格式、叠加数量与策略，不存在可直接引用的固定数字；用本机峰值与耗时测量。

## 自我检核

- [ ] 不看公式表，能用自己的话解释 LoRA 为什么能用很少的参数改变大模型吗？
- [ ] 如果角色 LoRA 让画面有风格但人物仍不像，你会如何分别检查 `strength_model`、`strength_clip` 与触发词？
- [ ] 两个 LoRA 叠加后画面出现拼贴感，你的排查顺序是什么？为什么先单独测？
- [ ] 为什么把 SD1.5 的 LoRA 直接用于 SDXL 可能报错或产生异常？你会先看模型卡的哪个字段？
- [ ] `Load LoRA` 和 `Load LoRA (Model Only)` 的输入输出差在哪里？什么情况下用后者？
- [ ] 你能说出“文件小”和“显存增量小”为什么不是同一件事吗？
- [ ] 如果同事说“这个 LoRA 在别人机器上效果很好”，你会要求他补充哪三类信息？
- [ ] 为什么固定 seed 的 A/B 扫描比“凭感觉把强度调到 1.2”更有价值？

## 延伸阅读

- **[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)**
  - 读什么：Abstract、Introduction 与 Method 中关于低秩分解、冻结权重和合并推理的段落。
  - 能学到什么：$\Delta W = BA$、rank 与参数量的关系，以及“为什么合并后不增加推理延迟”的原始论证。
  - 前提知识：知道矩阵乘法与“冻结权重”是什么意思；不要求读过 Transformer 论文。

- **[LoRA Models in ComfyUI: Install, Load, and Apply Styles](https://docs.comfy.org/tutorials/basic/lora)**
  - 读什么：Required Model Installation、Load LoRA Node Introduction 的输入输出表，以及 Try It Yourself。
  - 能学到什么：官方工作流里 `Load LoRA` 的接法、文件目录和教程示例。
  - 前提知识：完成过 Ch 03 的文生图工作流，知道 `MODEL`、`CLIP`、`CONDITIONING` 的作用。

- **[ComfyUI Multiple LoRAs: Chain Loaders for Blended Styles](https://docs.comfy.org/tutorials/basic/multiple-loras)**
  - 读什么：Multi-LoRA Workflow 与 Complete the Workflow Step by Step。
  - 能学到什么：官方如何串联两个 `Load LoRA`，以及调整两个 `strength_model` 的实验入口。
  - 前提知识：读完本章单 LoRA 部分，知道节点链如何传递 `MODEL` 与 `CLIP`。

- **[Load LoRA (Model and CLIP) - ComfyUI Built-in Node](https://docs.comfy.org/built-in-nodes/LoraLoader)**
  - 读什么：Inputs 与 Outputs 两节。
  - 能学到什么：节点字段、子目录扫描、额外模型路径与强度的官方说明。
  - 前提知识：无；遇到界面字段与教程不一致时用它核对。

- **[ComfyUI Models: Files, Folders, and Loader Nodes](https://docs.comfy.org/development/core-concepts/models)**
  - 读什么：LoRAs 与 ControlNets 的目录说明、`extra_model_paths.yaml` 示例。
  - 能学到什么：模型目录的约定、Desktop 的 Storage 设置与刷新/重启排查。
  - 前提知识：安装过 ComfyUI 并见过 `models/` 目录（Ch 00）。

→ [Ch 11 ControlNet：预处理、姿态/深度/线稿与多条件组合](./11-controlnet.md)
