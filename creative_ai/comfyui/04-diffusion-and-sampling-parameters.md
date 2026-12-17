# Ch 04 扩散与采样参数：潜空间、步数、CFG、采样器与种子

> **目标**：理解文生图工作流里每个采样参数在改变什么，能算清 512×512 与其他尺寸的潜变量规模，能解释 steps、CFG、sampler/scheduler、seed、denoise、batch_size 的作用与边界，并能设计只改一个变量的对照实验。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）、`nodes.py` 与 `comfy/samplers.py` 源码、docs.comfy.org 截至 2026-12-17 的页面，以及 Latent Diffusion 与 Classifier-Free Guidance 原论文为基线。编写环境没有可用的 NVIDIA 驱动，也没有安装 ComfyUI；所有出图效果、耗时与显存数字均为“未在本机实测，理论预期行为”，并给出你在本机的验证方式。

## 为什么需要这个？

Ch 03 用默认值跑通了第一条工作流，但默认值只是起点。同一张工作流换一个 `cfg`，画面可能从柔和变得过饱和；换一个 `seed`，构图完全改变；把 `steps` 从 20 加到 100，耗时增加数倍而画面未必更好；把 512×512 改成 1024×1024，显存可能直接不够。把这些变化归因于“抽卡”的人，只能靠反复试；理解参数含义的人，可以用受控实验在几步内找到边界。

参数之间有耦合。提高分辨率会改变潜变量尺寸，进而改变显存与注意力开销；增大 batch 会同时改变潜变量的批次维度和耗时；如果 `control_after_generate` 让 seed 每次都变，那么你比较 CFG 时其实同时比较了不同噪声，结论不可信。把每个参数放回它在数据流里的位置，才能拆开这些耦合。

这一章也承担一个硬件任务：默认学习基线是约 8GB 显存的 NVIDIA 显卡。8GB 能舒适地跑什么、在哪里开始紧张，需要从潜变量尺寸和采样流程推算，再用本机测量校正，而不是背一个“能跑/不能跑”的绝对数字。

## 先建立直觉

先看 `KSampler` 在整条链路中的位置。它左边接收三类东西，右边只交出一样东西：

```text
文本提示词 ─▶ CLIP ─▶ CONDITIONING ─┐
                                     ├─▶ [KSampler] ─▶ 去噪后的 LATENT ─▶ [VAE Decode] ─▶ IMAGE
空白潜变量 ──────────────────────────┤        ▲
                                     │        │
MODEL ───────────────────────────────┘        │
seed / steps / cfg / sampler / scheduler / denoise / batch 都作用在这一步
```

把它想成一位画家在噪点画布上反复修改：

- **像素空间（pixel space）**：你最终看到的图像，形状 `[B, H, W, C]`，一般是 RGB 三通道。
- **潜空间（latent space）**：VAE 编码器压缩后的低维表示，扩散模型在这里工作；SD 风格的潜变量是四通道、每个空间轴为像素尺寸的 1/8。
- **噪声（noise）**：按 seed 生成的随机张量；文生图从空白潜变量加噪声开始。
- **去噪（denoising）**：扩散模型在每一步预测“当前噪声长什么样”，采样器据此把潜变量往更干净的方向推进一步。
- **step（步）**：一次“预测噪声 + 更新潜变量”的迭代；`steps` 决定迭代多少次。
- **sigma / 调度器（scheduler）**：每一步对应的噪声强度序列；调度器决定这条序列如何从高噪声降到零。
- **采样器（sampler）**：拿到模型预测后如何更新潜变量的数值方法。
- **CFG**：条件引导强度，决定模型多听正向/负向条件的“差值”。
- **seed（种子）**：初始噪声的随机种子；相同条件与相同 seed 产生相同噪声。
- **denoise**：从噪声序列的哪一段开始、保留多少已有结构；文生图用 1.0。
- **batch_size**：一次并行生成多少张潜变量。

先给出一张参数地图，后面逐项拆：

| 参数 | 所属节点 | 它影响什么 | 文生图建议起点 |
|---|---|---|---|
| `width` / `height` | `Empty Latent Image` | 潜变量空间尺寸、显存、构图 | 512×512（SD1.5） |
| `batch_size` | `Empty Latent Image` | 潜变量与输出的批次大小 | 1 |
| `steps` | `KSampler` | 迭代次数、耗时、细节收敛 | 20 |
| `cfg` | `KSampler` | 条件贴合度与画面多样性/画质 | 6–8 |
| `sampler_name` | `KSampler` | 每步更新公式与采样路径 | `euler` |
| `scheduler` | `KSampler` | 噪声强度随步数的衰减序列 | `normal` |
| `seed` | `KSampler` | 初始噪声 | 固定值做实验 |
| `denoise` | `KSampler` | 起始噪声强度与输入结构保留 | 1.0（txt2img） |

## 像素空间、潜空间与 VAE 压缩

扩散模型直接在像素空间工作会非常昂贵：一张 512×512 的 RGB 图像有 `512 × 512 × 3 = 786,432` 个数值。Latent Diffusion Models（LDM）论文的出发点是先训练一个感知压缩自编码器，把像素图压到潜空间，再在潜空间里训练扩散模型。论文把空间下采样倍率记为 `f = H / h = W / w`（`H、W` 是图像高宽，`h、w` 是潜变量高宽），并在 `f ∈ {1, 2, 4, 8, 16, 32}` 之间实验；`f = 1` 就是像素空间扩散。论文的结论是中等压缩能显著降低训练与采样成本，同时保留重建质量。

需要把论文的通用表述与 ComfyUI 的具体实现分开：

- **LDM 原论文**没有把 `f = 8` 写成唯一规定；它研究多个 `f = 2^m` 的取值与取舍。
- **ComfyUI 的 SD 风格工作流**采用空间 1/8：官方 Custom Node Datatypes 文档写明 `LATENT` 的 `H`、`W` 是对应图像尺寸的 1/8；v0.49.0 的 `EmptyLatentImage.generate` 创建 `[batch_size, 4, height // 8, width // 8]`，并携带 `downscale_ratio_spacial: 8`。

把这一点变成可计算的表（SD 风格，`C = 4`，`B = 1`）：

| 输出尺寸 H×W | 潜空间 H×W | 潜变量形状 | 潜变量元素数 | 相对 512×512 |
|---|---|---|---|---|
| 512×512 | 64×64 | `[1, 4, 64, 64]` | 16,384 | 1.00× |
| 512×768 | 96×64 | `[1, 4, 96, 64]` | 24,576 | 1.50× |
| 768×768 | 96×96 | `[1, 4, 96, 96]` | 36,864 | 2.25× |
| 1024×1024 | 128×128 | `[1, 4, 128, 128]` | 65,536 | 4.00× |

计算式是 `潜变量元素数 = B × 4 × (H ÷ 8) × (W ÷ 8)`。潜变量与像素 RGB 张量的元素数之比为 `(4 × (H/8) × (W/8)) / (3 × H × W) = 4 / (3 × 64) = 1/48`。以 512×512 为例，像素张量是 786,432 个数值，潜变量是 16,384 个数值，相差 48 倍。

这也是为什么 `Empty Latent Image` 的宽高步长是 8：输入不是 8 的倍数时，`// 8` 会向下取整，节点与模型期望的尺寸对不上。官方源码把 `width`、`height` 的最小值设为 16、步长设为 8。

下面这段纯 Python 不依赖 ComfyUI，可以用来核对你对尺寸与元素数的理解。它在本机 Python 3.14.4 上实际运行过，输出如下：

```python
c = 4
for w, h in [(512, 512), (512, 768), (768, 768), (1024, 1024)]:
    lh, lw = h // 8, w // 8
    latent = c * lh * lw
    pixels = 3 * h * w
    print(f"{w}x{h}: latent [1, {c}, {lh}, {lw}] = {latent} values, pixel ratio 1/{pixels // latent}")
```

```text
$ python3 latent_shape.py
512x512: latent [1, 4, 64, 64] = 16384 values, pixel ratio 1/48
512x768: latent [1, 4, 96, 64] = 24576 values, pixel ratio 1/48
768x768: latent [1, 4, 96, 96] = 36864 values, pixel ratio 1/48
1024x1024: latent [1, 4, 128, 128] = 65536 values, pixel ratio 1/48
```

## 噪声与去噪：KSampler 在循环什么

扩散模型推理可以拆成两步：

1. **前向加噪（训练时定义）**：对干净数据逐步加入高斯噪声，直到接近纯噪声。噪声强度由 sigma/时间步控制。
2. **反向去噪（生成时执行）**：从纯噪声出发，模型预测当前噪声或干净数据，采样器用这个预测更新潜变量，逐步降低噪声。

KSampler 在文生图里做的事情，按时间顺序是：

```text
1. 取 latent_image["samples"]（Empty Latent Image 给出的全零张量）
2. 按 seed 生成同形状噪声
3. 用 denoise 与 scheduler 决定 sigma 序列
4. 循环每一步：
   ├─ 把当前带噪潜变量、sigma、MODEL 与正向/负向条件送入模型
   ├─ 得到条件噪声预测 eps_cond 与无条件噪声预测 eps_uncond
   ├─ 按 cfg 混合：eps_uncond + (eps_cond - eps_uncond) * cfg
   └─ 采样器按算法用 eps 更新潜变量
5. 返回新的 LATENT（samples 字典），交给 VAE Decode
```

这里有两个常被忽略的细节：

- **模型不“画图”，它预测噪声**：图像是在多步去噪中逐渐显现的；每一步只改变一点潜变量，`steps` 就是这条路径被离散成多少段。
- **模型与条件是每步都重新参与的**：`MODEL` 的推理是主要计算成本；`CLIP` 编码在采样前只做一次，编码后的 `CONDITIONING` 在每一步被复用。

## 参数逐项拆解

### steps：步数不是越多越好

`KSampler` 的 `steps` 是 INT，默认 20，范围 1–10000。它决定 sigma 序列长度（官方 SIGMAS 文档说明序列长度为 `steps + 1`），也决定模型被调用多少次。大致上，`steps` 翻倍会让采样阶段的模型评估次数翻倍，耗时也随之增加；但不同采样器每步的模型调用次数可能不同，实际耗时以本机为准。

步数的作用是让去噪路径走得更细：步数太少，细化和收敛不足；步数增加到一定程度后，画面变化进入平台期，再多步数主要是在花时间。官方 KSampler 文档只说明“more steps mean more accurate results”，没有给一个通用最优值。合理做法是在固定 seed 的对照实验里比较 10 / 20 / 30 / 40，记录耗时与可见差异，再决定你的默认值。

### CFG：条件引导强度

`cfg` 是 FLOAT，默认 8.0，范围 0–100，步长 0.1。它对应 Classifier-Free Guidance（Ho & Salimans, 2022）里的引导强度。原论文 Algorithm 2 写的是：

```text
eps_guided = (1 + w) * eps_cond - w * eps_uncond
           = eps_uncond + (1 + w) * (eps_cond - eps_uncond)
```

其中 `w` 是论文的 guidance strength。ComfyUI v0.49.0 `comfy/samplers.py` 的 `cfg_function` 写的是：

```text
cfg_result = uncond_pred + (cond_pred - uncond_pred) * cond_scale
```

也就是 ComfyUI 的 `cond_scale`（界面上的 `cfg`）满足 `cfg = 1 + w`。对照关系：

| Comfy `cfg` | 等价论文 `w` | 含义 |
|---|---|---|
| 1.0 | 0 | 不加引导，模型只按无条件预测走；源码里此时会跳过无条件分支的额外计算 |
| 6–8 | 5–7 | 官方文档建议的常用范围 |
| 12 | 11 | 引导很强，画面可能更“贴词”，也更容易过饱和、僵硬或出现伪影 |

当 `cfg = 1.0` 时，混合式退化为 `uncond_pred + (cond_pred - uncond_pred) = cond_pred`；这正是 `comfy/samplers.py` 在 `math.isclose(cond_scale, 1.0)` 时把 `uncond_` 置空、跳过无条件计算的依据。注意官方的“1.0 跳过无条件”优化针对的是 `cfg == 1.0`，不是 `cfg == 0`。

用任意数值代入两个公式，可以验证换算关系（本机 Python 3.14.4 实际输出，纯算术，不调用 ComfyUI）：

```python
cond, uncond = 0.8, 0.2
for w in (0, 2, 7):
    paper = (1 + w) * cond - w * uncond
    cfg = 1 + w
    comfy = uncond + (cond - uncond) * cfg
    print(f"w={w}: paper={paper:.2f}, cfg={cfg}, comfy={comfy:.2f}, equal={abs(paper - comfy) < 1e-12}")
```

```text
$ python3 cfg_equiv.py
w=0: paper=0.80, cfg=1, comfy=0.80, equal=True
w=2: paper=2.00, cfg=3, comfy=2.00, equal=True
w=7: paper=5.00, cfg=8, comfy=5.00, equal=True
```

边界情况：

- **`cfg = 0`**：混合结果为 `uncond_pred`，条件分支被完全乘掉；画面会远离提示词，接近“无条件生成”。除非在做特定实验，不要把它当作“降低引导”。
- **`cfg` 过高**：官方 KSampler 文档明确说 6–8 是推荐范围，过高会负面影响画质。机制上，`cond - uncond` 的差值被放大后，每一步更新都更激进，容易产生高对比、过饱和、色偏或结构崩坏。具体阈值取决于模型与采样器，必须实测。
- **正负条件相同**：`cond_pred == uncond_pred`，差值为零，任何 `cfg` 都不起作用；这解释了 Ch 03 里“同一个节点接正负两端”的陷阱。

### sampler_name 与 scheduler：算法与噪声曲线分开选

在 v0.49.0 里，`KSampler` 的 `sampler_name` 来自 `comfy.samplers.SAMPLER_NAMES`，`scheduler` 来自 `SCHEDULER_NAMES`。两者是不同的轴：

- **scheduler** 生成 sigma 序列：每一步应该从多高的噪声开始、降到多低。官方 datatypes 文档用一个 20 步的 `normal` 调度示例：`SIGMAS` 是长度为 21 的张量，从模型相关的起点逐步降到 `0.0000`；起点取决于模型，所以调度器需要 `MODEL` 参与计算。
- **sampler_name** 决定拿到模型预测后怎样更新潜变量；同一组 sigma 配不同采样器，路径和结果都会不同。

v0.49.0 源码中完整可见的调度器列表为：

```text
simple, sgm_uniform, karras, exponential, ddim_uniform, beta, normal, linear_quadratic, kl_optimal
```

`SAMPLER_NAMES` 在 `comfy/samplers.py` 中包含下列常见项（这是子集，不是完整列表）：

```text
euler, euler_ancestral, heun, dpm_2, dpmpp_2m, dpmpp_2m_sde,
dpmpp_3m_sde, ddpm, lcm, ddim, uni_pc
```

`KSampler` 的官方文档与示例工作流把 `euler` + `normal` 作为默认演示组合。选型时不要凭名字猜“哪个更高级”；采样器的行为会随版本、调度器与模型变化。把 `sampler_name` 当唯一变量做对照，才能知道它在你当前环境里有没有收益。名称列表以你当前版本的 UI 或 `comfy/samplers.py` 为准。

### seed 与 control_after_generate：复现的关键

`seed` 决定初始噪声，范围 0–18446744073709551615（即 `2^64 − 1`）。v0.49.0 的 `prepare_noise` 用 `torch.manual_seed(seed)` 生成与潜变量同形状的噪声张量；因此在模型、提示词、尺寸、采样参数都相同的前提下，同一 seed 会得到同一份初始噪声。手册还提供 `control_after_generate`，它在界面上的选项是 Random / Inc / Dec / Keep，控制 Run 结束后种子如何变化：

| 选项 | Run 之后发生什么 | 用途 |
|---|---|---|
| Random | 换成新的随机 seed | 探索不同构图 |
| Inc | seed 加一 | 连续生成不同但有序的样本 |
| Dec | seed 减一 | 反向遍历种子 |
| Keep | 保持不变 | 复现、单变量对照实验 |

关键区别：`control_after_generate` 是界面侧的“运行后如何改 widget”行为，不是采样算法的一部分。导出成 API prompt 时，你提交的是当时的 `seed` 数值，没有“运行后自动加一”这回事；脚本提交若不改 seed，每次拿到的就是同一张图。也正因为如此，做实验时把 `control_after_generate` 设为 Keep（或在 API 里固定 seed），否则你会在比较 CFG 时悄悄改变第二个变量。

### denoise：从噪声序列的哪一段开始

`denoise` 是 FLOAT，默认 1.0，范围 0–1.0。官方 tooltip 写明：较低的值保留输入图像的结构，用于 image-to-image；1.0 是完整去噪。

看 v0.49.0 `KSampler.set_steps` 的实现可以理解得更精确：

```text
如果 denoise 为 None 或 > 0.9999：
    sigmas = 按 steps 生成完整序列
否则如果 denoise <= 0.0：
    sigmas = 空张量（没有采样步）
否则：
    new_steps = int(steps / denoise)
    sigmas = 按 new_steps 生成序列后，取最后 (steps + 1) 个
```

这意味着降低 `denoise` 不会按比例减少 `steps` 的迭代次数；它让流程从更长噪声序列的某个尾段开始，从而跳过最高噪声的那一段，保留更多输入结构。对于文生图，输入是全零潜变量，`denoise` 通常保持 1.0；`denoise < 1` 的完整用法、图像编码与结构保留放在 Ch 07。`denoise = 0.0` 是边界：采样步为空，`KSampler` 不会把空白潜变量变成有效图像，不能把它当作“不采样但解码”。

### batch_size：一次并行几张

`Empty Latent Image` 的 `batch_size` 默认 1，范围 1–4096。它把潜变量的批次维度 `B` 设为该值：`[B, 4, H//8, W//8]`。`KSampler` 对整个批次做去噪，`VAE Decode` 输出 `[B, H, W, 3]`，`Save Image` 按批次号写出多张文件（文件名里的 `%batch_num%` 占位符也与此有关）。

对显存与时间的影响是规划层面的：`batch_size` 增大时，潜变量、模型激活值和输出张量都随 `B` 增长，显存峰值通常上升，总耗时也上升；是否比多次单张运行更省显存取决于模型实现与显存管理，不能凭直觉假设。8GB 环境下先用 `batch_size = 1` 建立基线，再测 `2`、`4`，记录是否 OOM 与单张平均耗时，不要直接开到 4096。

### 参数默认值速查（v0.49.0 源码）

| 节点 | 参数 | 默认 | 范围 / 备注 |
|---|---|---|---|
| `EmptyLatentImage` | `width` / `height` | 1024 / 1024 | 最小 16，步长 8 |
| `EmptyLatentImage` | `batch_size` | 1 | 1–4096 |
| `KSampler` | `seed` | 0 | 0–18446744073709551615；带 `control_after_generate` |
| `KSampler` | `steps` | 20 | 1–10000 |
| `KSampler` | `cfg` | 8.0 | 0–100，步长 0.1 |
| `KSampler` | `denoise` | 1.0 | 0–1.0，步长 0.01 |
| `KSampler` | `sampler_name` / `scheduler` | 由当前列表提供 | 以 UI 与 `comfy/samplers.py` 为准 |

## 8GB 显存：分辨率、潜变量与显存的关系

先把官方给出的基线放在这里：官方 text-to-image 教程说明 SD1.5 模型文件约 4GB，可在消费级 GPU（例如 6GB 显存）上运行，并指出 SD1.5 在 512×512 上训练，直接生成 1024×1024 时质量会下降。这并不等于“512×512 只占 4GB 显存”；模型权重只是显存的一部分，采样时的激活值、注意力临时张量、VAE 解码和输出缓冲都另算。下面给的是**规划预算**，不是在本机测得的数值，你需要用 `nvidia-smi` 或系统监视工具实测。

| 尺寸（B=1） | 潜变量元素数 | 相对 512×512 | 8GB 规划提示（未在本机实测） |
|---|---|---|---|
| 512×512 | 16,384 | 1.00× | SD1.5 入门基线；先确保这一档稳定跑通 |
| 512×768 | 24,576 | 1.50× | 潜变量与输出面积增加；可能仍可运行，需观察峰值 |
| 768×768 | 36,864 | 2.25× | 更明显的显存与耗时上升；以实测为准 |
| 1024×1024 | 65,536 | 4.00× | 潜变量元素数是 512² 的 4 倍；SD1.5 直接生成质量也会下降 |

显存不只看潜变量元素数：

- **模型权重**：checkpoint 文件大小只是磁盘体积，加载到显存后占用量受 dtype、模型结构与运行时策略影响。
- **激活与注意力**：扩散模型中间层张量随空间尺寸增加；标准注意力对序列长度的计算开销通常呈二次增长，实际峰值取决于注意力实现与显存优化，不能按潜变量元素数简单线性外推。
- **VAE Decode**：把 `[B, 4, H/8, W/8]` 解码成 `[B, H, W, 3]`；1024² 的像素输出是 512² 的 4 倍，解码阶段也会出现峰值。
- **batch 与并行任务**：`batch_size > 1`、ComfyUI 队列里同时运行多个任务、浏览器和其他 GPU 程序都会共享同一块 8GB 显存。

官方 Troubleshooting 对慢速与 out-of-memory 症状的建议是：先降低分辨率或 batch size、关闭不必要的应用、检查显存占用；不要盲目加所谓“性能 flag”。启动参数里，`--reserve-vram GB` 可以为操作系统保留显存，`--lowvram` 在启用动态显存时没有效果，否则会把文本编码器放到 CPU（见官方 Startup Flags）。这些行为未在本机实测，验证方式是在你的机器上记录不同尺寸/批次的 `nvidia-smi` 峰值与日志。

## 单变量实验设计：把“感觉”变成证据

比较参数时，最常见的错误是一次改两个：既换 CFG 又换 sampler，既改尺寸又换 seed，然后把差异归给其中一个。一个可复用的方法是：

1. **固定基线**：固定模型文件名、提示词、正负文本、尺寸、seed、`control_after_generate = Keep`、`denoise = 1.0`、`batch_size = 1`。
2. **一次只改一个变量**：每次只动 `cfg`、`steps`、`sampler_name`、`scheduler`、尺寸或 seed 中的一个。
3. **记录可复现信息**：模型、节点版本、全部参数、输出文件名、耗时、是否 OOM；带元数据的 PNG 或 UI Workflow JSON 一起留档。
4. **用同一把尺子判断**：先看是否贴合提示词，再看结构/细节/伪影，最后看耗时；不要只凭“看起来更高级”下结论。
5. **设置边界值**：每个参数至少取低、中、高三个点（例如 CFG 3 / 8 / 12，steps 10 / 20 / 40），而不是只比较两个相邻值。

对照表模板（baseline 在第 1 行，后续每行只改一个字段；实际填你机器上的结果）：

| # | 变更变量 | cfg | steps | sampler | scheduler | seed | 尺寸 | 耗时 | 观察 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | baseline | 8.0 | 20 | euler | normal | 12345 | 512×512 | 待测 | 待记 |
| 2 | cfg=4 | 4.0 | 20 | euler | normal | 12345 | 512×512 | 待测 | 待记 |
| 3 | cfg=12 | 12.0 | 20 | euler | normal | 12345 | 512×512 | 待测 | 待记 |
| 4 | steps=10 | 8.0 | 10 | euler | normal | 12345 | 512×512 | 待测 | 待记 |
| 5 | steps=40 | 8.0 | 40 | euler | normal | 12345 | 512×512 | 待测 | 待记 |
| 6 | sampler=dpmpp_2m | 8.0 | 20 | dpmpp_2m | normal | 12345 | 512×512 | 待测 | 待记 |
| 7 | 尺寸=512×768 | 8.0 | 20 | euler | normal | 12345 | 512×768 | 待测 | 待记 |
| 8 | seed=12346 | 8.0 | 20 | euler | normal | 12346 | 512×512 | 待测 | 待记 |

注意第 7 行：改尺寸会同时改变潜变量形状和噪声形状，所以它回答的是“这个尺寸变体整体如何”，不是“宽度这一个数字的因果效应”；这是几何变量的固有限制，记录时写明即可。第 6 行的 `dpmpp_2m` 名称来自 v0.49.0 源码核对，但它的速度与画质必须在你的环境里测。

## 失败与边界案例

1. **CFG 过高**：画面过饱和、对比过强、边缘出现脏色或构图僵硬。先确认是 CFG 而不是模型/负向词问题，再用同一 seed 在 6 / 8 / 10 / 12 做单变量比较。官方建议范围是 6–8；阈值随模型变化。以上效果未在本机实测，理论预期行为。
2. **`cfg = 0` 或 `cfg = 1` 的误用**：`cfg = 0` 会把条件乘掉，输出接近无条件生成；`cfg = 1` 是论文 `w = 0` 的无引导状态，同时 ComfyUI 会跳过 uncond 分支以省算力。它们都不是“温和一点的条件引导”，实验时要标清楚。
3. **步数浪费**：把 20 步直接拉到 100 步，耗时大致随步数上升，但画面可能早已进入平台期。用 10 / 20 / 40 三档、同 seed 对比，并记录每张耗时；如果 40 步与 20 步肉眼差异很小，就保留 20 步作为默认值。
4. **黑图（边界排查）**：黑图不是某一个参数的必然结果。在 SD1.5 工作流里先检查：`VAE Decode` 用的是不是与模型匹配的 VAE（替换成不兼容的 `VAELoader` 时尤其容易出问题）、日志里是否有数值异常（NaN/Inf；`SaveImage` 最终会把数值裁剪并转成 8 位整数，异常值可能表现为全黑或全白）、`denoise` 是否被误设为 0、`KSampler` 是否真的接入了 `LATENT` 与 `MODEL`。不要用“加 CFG”或“加步数”来治黑图。具体原因以你机器上的日志与逐节点输出为准，本章未实测。
5. **低步数边界**：`steps = 1` 是源码允许的最小值，但只走一步的去噪路径很粗；不要期待细颗粒的画面。若要做极端测试，固定 seed 记录与 20 步的差异，不要据此判断模型好坏。
6. **种子串联导致实验污染**：界面 `control_after_generate` 设为 Random 时，每次 Run 都换 seed。你以为是 CFG 的效果，实际上混入了不同初始噪声。做单变量实验前先把它改成 Keep，并检查输出文件名/元数据中的 seed。
7. **OOM（out of memory）**：优先降尺寸或 `batch_size`，关闭其他占用 GPU 的程序，再考虑官方启动参数。不要同时叠加多个“性能 flag”；官方 Troubleshooting 明确提醒，许多被宣传为加速的 flag 反而会让生成变慢。

## 底层机制：一次采样循环的最小模型

把 KSampler 的内部逻辑压缩成伪代码（这是帮助理解的示意，不是 v0.49.0 逐行源码；各采样器的实际更新公式不同）：

```text
def sample(model, cond, uncond, latent, seed, steps, cfg, scheduler, denoise):
    sigmas = scheduler.make_sigmas(model, steps, denoise)   # 可能被 denoise 截成尾段
    x = latent["samples"] + noise_like(latent["samples"], seed) * sigmas[0]
    for i in range(len(sigmas) - 1):
        sigma = sigmas[i]
        eps_cond = model(x, sigma, cond)
        if cfg == 1.0:
            eps = eps_cond                                   # 源码里的跳过优化
        else:
            eps_uncond = model(x, sigma, uncond)
            eps = eps_uncond + (eps_cond - eps_uncond) * cfg
        x = sampler_step(x, eps, sigmas[i], sigmas[i + 1])
    return {"samples": x}
```

从这段伪代码可以读出几件事：

- `steps` 决定 sigma 序列有多少个区间，也决定循环次数；`denoise` 通过截取 sigma 尾段改变起始噪声，而不是把循环按比例减少。
- 每次循环至少做一次条件模型前向；`cfg != 1.0` 时还要做一次无条件前向，所以 CFG 比较不仅有“引导强弱”，也有成本差异。
- `scheduler` 决定 `sigmas` 的数值分布；`sampler_name` 决定 `sampler_step` 如何把 `eps` 与当前 `x` 变成下一步的 `x`。二者正交，可以分别替换。
- seed 只进入初始噪声（在文生图里），后续步骤由模型、条件、sigma 序列和采样器共同决定。这就是“同 seed + 同配置可复现”的机制基础。

## 对比与取舍

| 选择 | 偏低 | 偏高 | 取舍 |
|---|---|---|---|
| `steps` | 10：快，细节可能不足 | 40+：慢，收益递减 | 用平台期前的步数做默认值 |
| `cfg` | 1–3：条件弱、更自由 | 12+：更贴词但易过饱和/崩坏 | 官方建议 6–8，结合实际模型测 |
| `sampler_name` | 无“高低”之分 | — | 算法不同；速度与画质依模型和调度器变化 |
| `scheduler` | 无“高低”之分 | — | 噪声曲线不同；需与采样器一起做单变量测试 |
| `batch_size` | 1：峰值低，方便对照 | 4+：并行多张，峰值与耗时上升 | 8GB 先从 1 起测，逐档加 |
| 尺寸 | 512×512：SD1.5 训练基线 | 1024×1024：潜变量元素 4 倍 | 8GB 上把 512 基线跑稳，再逐档扩大 |
| `denoise` | 0–0.5：保留输入结构（img2img） | 1.0：完整去噪（txt2img） | 文生图用 1.0；其它值在 Ch 07 展开 |

## 踩雷集锦

1. **“CFG 越高，图越符合提示词，所以直接拉满” → 过高会破坏画质。** 官方建议约 6–8；Comfy 的 `cfg = 1 + w`，`cfg = 8` 已相当于论文里 `w = 7` 的强引导。用同 seed 比较 6 / 8 / 12 再决定。
2. **“把 steps 从 20 加到 100 一定更好” → 收益递减且成本近似线性上升。** 先用 10 / 20 / 40 测平台期；不同采样器每步开销不同，耗时不能只按 steps 推算。
3. **“ComfyUI 的 cfg 和论文里的 w 是一回事” → 差一个 1。** 原论文是 `(1+w)ε_c − w ε_u`，ComfyUI 是 `ε_u + cfg × (ε_c − ε_u)`，所以 `cfg = 1 + w`；`cfg = 1` 才是无引导。
4. **“`denoise` 调低会让采样更快” → 它改变的是噪声序列的起点。** 源码里 `denoise < 1` 仍按 `steps` 截取尾段，步数不按比例变少；文生图保持 1.0。
5. **“每次点 Run 做 A/B 对比就行” → `control_after_generate` 可能换了 seed。** 做实验前设为 Keep；API prompt 里 seed 是固定值，不会自动递增。
6. **“黑图就是 CFG 不够高” → 先查模型/VAE 匹配、数值异常与连线。** 黑图可能来自异常值、VAE 不匹配、`denoise = 0` 或工作流接错，盲目调 CFG 解决不了。
7. **“显存占用就是模型文件大小” → 权重只是其中一部分。** 分辨率、batch、激活值、VAE 解码与并行任务都会影响峰值；8GB 上以实测为准。

## 进阶：再往深一层

- **SIGMAS 与自定义采样**：官方 datatypes 文档把 `SIGMAS` 定义为长度 `steps + 1` 的一维张量，`NOISE` 是噪声源对象，`SAMPLER` 与 `GUIDER` 是可调用对象。理解这三者后，`SamplerCustomAdvanced` 一类节点只是把 KSampler 的内部步骤拆开暴露。
- **两段式采样**：`KSamplerAdvanced` 暴露 `start_at_step`、`end_at_step`、`return_with_leftover_noise`、`add_noise`，可以把高噪声段与低噪声段分成两个采样器（常见于放大与细节修复工作流，Ch 09 展开）。
- **CFG=1 优化**：源码在 `cfg` 接近 1.0 时只计算条件分支，这解释了你可能看到的“CFG=1 明显更快”。部分采样器名称带 `cfg_pp` 后缀，表示不同的 CFG 处理实现；其效果需按版本源码与实际测试确认。
- **自定义调度器与采样器**：`comfy/samplers.py` 中 `SCHEDULER_HANDLERS` 与 `SAMPLER_NAMES` 是 UI 列表的来源；升级 ComfyUI 后新的采样器可能自动出现，旧工作流若写了不存在的名字会报错。
- **显存测量方法**：在运行期间用 `nvidia-smi --query-gpu=memory.used,memory.total --format=csv -l 1` 采样（Linux/Windows NVIDIA 驱动提供），或在任务管理器查看专用 GPU 内存；记录峰值时同时记录尺寸、batch、模型与是否启用其它程序。

## 动手练习

1. **算潜变量**：不运行 ComfyUI，计算 512×512、512×768、768×768、1024×1024 在 B=1、C=4 时的潜变量元素数，并解释与 1024² 相比 512² 为什么是 1/4。验收：四个数字与本章表格一致。
2. **CFG 三点实验**：固定 seed、steps、sampler、尺寸，只改 CFG 为 4 / 8 / 12，各生成一张。验收：记录三张图、耗时与参数；能指出画面在哪个值开始出现明显过饱和或伪影（未在本机实测，理论预期行为）。
3. **步数平台期**：固定 seed 与 CFG，比较 steps = 10 / 20 / 40。验收：记录每张耗时与可见差异，说明你是否愿意为 40 步多付时间。
4. **采样器对照**：固定 seed、CFG、steps 与调度器 `normal`，比较 `euler` 与 `dpmpp_2m`（名称来自 v0.49.0 源码核对）。验收：记录耗时、细节与稳定性差异，结论只针对当前模型。
5. **seed 与 control_after_generate**：设 `control_after_generate = Keep`，用同一 seed 连跑两次，确认结果一致；再设 Random 连跑两次，确认 seed 变化。验收：记录两次的 seed 与输出文件，能解释 API prompt 中 seed 为什么不会自动变化。
6. **8GB 预算实测**：在同一模型下测 512×512 与 512×768 的峰值显存与耗时。验收：记录测量工具、峰值与是否 OOM，不把本章规划数字当作实测结果。

## 本章重点整理

- 像素空间是 `[B, H, W, 3]` 的图像；潜空间 `LATENT` 的 `samples` 是 `[B, C, H/8, W/8]`（SD 风格 `C=4`），512×512 对应 `[1, 4, 64, 64]`，元素数是像素 RGB 的 1/48。
- LDM 原论文用 `f = H/h = W/w` 表示压缩倍率并研究 `f ∈ {1,2,4,8,16,32}`；ComfyUI 的 SD 风格潜变量采用每个空间轴 1/8，源码 `EmptyLatentImage` 明确按 `H//8`、`W//8` 创建。
- `steps` 是去噪迭代次数，默认 20、范围 1–10000；增加步数通常增加耗时，画质收益会递减，平台期要实测。
- `cfg` 默认 8.0、范围 0–100；官方建议约 6–8。ComfyUI 公式是 `uncond + (cond - uncond) * cfg`，对应论文 `cfg = 1 + w`；`cfg = 0` 会把条件乘掉，`cfg = 1` 是无引导且有跳过无条件计算的优化。
- `sampler_name` 决定每步如何更新潜变量，`scheduler` 生成 sigma 序列；v0.49.0 源码中调度器为 `simple`、`sgm_uniform`、`karras`、`exponential`、`ddim_uniform`、`beta`、`normal`、`linear_quadratic`、`kl_optimal`，采样器列表以 `SAMPLER_NAMES` 与当前 UI 为准。
- `seed` 控制初始噪声，相同 seed 与相同配置可复现；`control_after_generate` 的 Random/Inc/Dec/Keep 是界面运行后的种子变化行为，API prompt 提交的是固定 seed。
- `denoise` 默认 1.0；小于 1 时源码按 `int(steps/denoise)` 生成序列并取尾段，保留输入结构，主要用于图生图；`denoise = 0` 没有采样步。
- `batch_size` 改变潜变量批次维 `B`，会推高显存与耗时；8GB 基线从 `batch_size = 1`、512×512 开始，逐步实测，不编造固定 VRAM 数字。
- 单变量实验的底线：固定模型、提示词、尺寸、seed 与 `control_after_generate = Keep`，一次只改一个参数，记录耗时与输出。

## 自我检核

- [ ] 不看表，能写出 512×512 与 1024×1024 的潜变量形状和相对元素数吗？为什么是 1/8 而不是 1/4？
- [ ] LDM 论文里的 `f` 是什么？ComfyUI 的 1/8 与论文的关系是什么？
- [ ] `KSampler` 每一步做了哪两件事？模型预测的是图像还是噪声？
- [ ] ComfyUI 的 `cfg = 8` 对应论文里的 `w` 是多少？`cfg = 0` 和 `cfg = 1` 分别会发生什么？
- [ ] 同一个 seed、同样参数连续运行两次，为什么结果相同？换掉 `sampler_name` 后 seed 还能保证画面相同吗？
- [ ] 把 `denoise` 从 1.0 调到 0.5，`steps = 20` 会变成 10 步吗？源码里的实际行为是什么？
- [ ] 如果 CFG 对比实验里忘了把 `control_after_generate` 改成 Keep，会出现什么混杂因素？怎么在记录里发现它？
- [ ] 遇到黑图，你会按什么顺序排查？为什么先检查 VAE 与模型匹配，而不是先加 CFG？
- [ ] 8GB 显存上，为什么“模型文件约 4GB”不能直接推出 1024×1024 也能跑？

## 延伸阅读

- **[High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)** — Rombach et al., CVPR 2022
  - 读什么：Section 3 的感知压缩与潜空间表示，以及 Section 4.1 对 `f ∈ {1,2,4,8,16,32}` 的压缩倍率取舍分析。
  - 能学到什么：为什么先在低维潜空间做扩散、`f = H/h = W/w` 的定义，以及高压缩与重建质量之间的权衡。
  - 前提知识：了解扩散模型的基本去噪思想；知道卷积自编码器的输入输出尺寸概念即可。
- **[Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)** — Ho & Salimans, 2022
  - 读什么：Section 3.2 与 Algorithm 2，特别是 `(1 + w) ε_cond − w ε_uncond` 的混合式与 `w` 的含义。
  - 能学到什么：CFG 的原始推导、条件/无条件预测如何混合，以及它与 ComfyUI `cfg = 1 + w` 的换算。
  - 前提知识：知道条件扩散模型与“预测噪声”的基本记号；不要求读过完整推导。
- **[KSampler - ComfyUI Built-in Node](https://docs.comfy.org/built-in-nodes/KSampler)**
  - 读什么：Inputs 表（steps、cfg、seed、denoise、control_after_generate）与 Output，以及文档中对 6–8 CFG 的建议。
  - 能学到什么：界面字段的官方定义、默认值与范围；核对版本变化后的参数含义。
  - 前提知识：已跑通 Ch 03 的 7 节点工作流。
- **[ComfyUI Custom Node Datatypes](https://docs.comfy.org/custom-nodes/backend/datatypes)**
  - 读什么：IMAGE、LATENT、MASK 的张量形状；NOISE、SAMPLER、SIGMAS、GUIDER 的定义与 `normal` 调度的示例序列。
  - 能学到什么：`[B,C,H,W]` 与 `[B,H,W,C]` 的差别、SIGMAS 长度为什么是 `steps + 1`，以及采样阶段各对象的职责。
  - 前提知识：知道 PyTorch 张量维度记号的读法（`[B,C,H,W]` 的含义）。
- **[ComfyUI Startup Flags](https://docs.comfy.org/development/comfyui-server/startup-flags)**
  - 读什么：Cache 组（`--cache-none`、`--cache-lru`、`--force-output-rerun`）与 VRAM 组（`--reserve-vram`、`--lowvram`）。
  - 能学到什么：8GB 环境下缓存与显存参数的官方语义，避免把相互冲突或无效的 flag 叠加使用。
  - 前提知识：知道如何通过 `main.py` 或启动脚本带参数启动 ComfyUI（Ch 00）。

→ [练习 A：拆解并重建第一条工作流](./practice-a-first-workflow.md)
