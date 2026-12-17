# Ch 16 文生视频与首尾帧：FLF2V、镜头运动与时长边界

> **目标**：理解 T2V、I2V 与 FLF2V 各自控制了什么，能写出可执行的镜头运动提示词，能用首尾帧做可控过渡，并知道什么时候该分段续写、什么时候该交给剪辑。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）与 docs.comfy.org 在 2026-12-17 的页面为基线，默认 NVIDIA 8GB 显存。本机没有可用的 NVIDIA 驱动，也没有安装 ComfyUI；凡涉及节点实际运行、输出或耗时的内容，均标注“未在本机实测，理论预期行为”，并给出读者侧验证方法。节点名与模板默认值来自官方教程、官方 workflow JSON 与 ComfyUI v0.49.0 源码。

## 为什么需要这个？

T2V 从文本和噪声开始，适合“没有现成首帧，先探索画面”。I2V 从一张首帧开始，适合“角色和构图已经确认，只让画面动起来”。但这两者都有一个缺口：你只能控制起点或一段描述，终点经常不受控。

首尾帧生成（FLF2V，First-Last Frame to Video）把起点和终点都交给模型：你提供两张图，模型生成中间的过渡帧。在 FLF2V 之前，视频过渡通常靠剪辑软件的交叉溶解、变形或逐帧手修；这些方法要么是纯叠化，要么需要大量人工。FLF2V 让“同一个角色从坐着到站起”“同一辆车从街口开到楼下”这类起止明确的镜头有了可生成的路径。

但要先建立边界：**首尾帧是约束，不是保证。** 模型只保证第 0 帧和最后一帧尽量接近输入，中间怎么走由提示词、模型先验和两张图的兼容性决定。如果起止图是两个人、两套服装、两个房间，模型不会“理解剧情”，只会尝试把两张图变形连接起来，结果常见换脸、融化或闪烁。

## 先建立直觉

三种生成方式，差别在“哪些帧被钉住”：

```
T2V：   [噪声] [噪声] [噪声] [噪声] [噪声]
          │      │      │      │      │
       文本 ────┴──────┴──────┴──────┴──▶ 生成全部帧

I2V：   [首帧] [噪声] [噪声] [噪声] [噪声]
          │      │      │      │      │
       文本 ────┴──────┴──────┴──────┴──▶ 钉住起点，生成后续

FLF2V： [首帧] [噪声] [噪声] [噪声] [尾帧]
          │      │      │      │      │
       文本 ────┴──────┴──────┴──────┴──▶ 钉住两端，生成中间
```

关键术语：

- **T2V（Text-to-Video）**：只用文本条件生成视频。
- **I2V（Image-to-Video）**：用首帧 + 文本生成视频。
- **FLF2V（First-Last Frame to Video）**：用首帧 + 尾帧 + 文本生成中间过渡。
- **起止兼容性**：首尾帧在角色身份、服装、场景、光线、镜头角度、画幅比例上是否像“同一段连续时间”。
- **续写（extension）**：把上一段最后一帧作为下一段首帧，继续生成后续动作。
- **插值（interpolation）**：在已有帧之间补中间帧，提高流畅度；它不创造新的叙事动作，Ch 18 会展开。

一个直观判断：T2V 像“给演员一段文字让他自由发挥”，I2V 像“给演员一张定妆照和一句动作指令”，FLF2V 像“给演员起点和终点，让他自己走完中间”。

## T2V 与 I2V 的差别

| 维度 | T2V | I2V |
| --- | --- | --- |
| 起点 | 噪声 | 首帧图像 |
| 文本作用 | 决定整个画面、动作、镜头 | 决定首帧之后的运动与变化 |
| 角色一致性 | 较弱，靠提示词/参考图/LoRA | 较强，首帧直接锚定身份与构图 |
| 构图控制 | 较弱，模型重新构图 | 较强，继承首帧构图 |
| 适合场景 | 概念探索、无素材镜头、空镜 | 角色镜头、已有角色卡、精确构图 |
| 典型失败 | 角色随机、构图不可控 | 首帧裁切、动作被首帧姿态限制 |

Wan2.2 5B 是 TI2V 混合模型：同一张图去掉 `start_image` 就是 T2V，接上 `start_image` 就是 I2V。Wan2.2 14B 则拆成 T2V 与 I2V 两个模型家族，各有高/低噪声专家。LTX-2.5 的 T2V/I2V 共用同一套 22B distilled transformer 与文本编码器，但节点链包含音视频潜变量与双 VAE。

### 官方 T2V 模板参数

| 模板 | 默认分辨率 | 帧数 | fps | 时长 | 备注 |
| --- | ---: | ---: | ---: | ---: | --- |
| Wan2.2 5B TI2V（不接首帧） | 1280×704 | 121 | 24 | 5.04 秒 | 单模型、`KSampler` 20 步、CFG 5 |
| Wan2.2 14B T2V | 640×640 | 81 | 16 | 5.06 秒 | 高/低噪声双专家、4-step LoRA 可选 |
| LTX-2.5 T2V | 768×512 | 97 | 24 | 4.04 秒 | 音视频同步、Gemma 4 12B |

这些是官方模板默认值，不是本机实测。Wan2.2 14B T2V 模板里的 `ModelSamplingSD3` shift 是 5.0，5B 模板是 8.0；切换模型时不要把这两个值混用。

## 首尾帧：Wan2.1、Wan2.2、Fun InP 与 VACE

官方文档里有多条“首尾帧”路线，名字相近，模型与节点不同。先看对照：

| 路线 | 扩散模型 | 关键节点 | 默认模板 | 关键前提 |
| --- | --- | --- | --- | --- |
| Wan2.2 14B FLF2V | `wan2.2_i2v_high/low_noise_14B_fp8_scaled` | `WanFirstLastFrameToVideo` | 640×640 / 81 帧 / 16fps | 复用 I2V 模型；4-step LoRA 可选 |
| Wan2.1 FLF2V | `wan2.1_flf2v_720p_14B_fp16` 或 fp8 | `WanFirstLastFrameToVideo` | 720×1280 / 720p 级 | 需要 `clip_vision_h` + CLIP Vision Encode |
| Wan2.2 Fun InP | `wan2.2_fun_inpaint_high/low_noise_14B_fp8_scaled` | `WanFunInpaintToVideo` | 640×640 / 81 帧 / 16fps | 独立 fun_inpaint 模型；4-step LoRA 可选 |
| Wan2.1 VACE FLF | `wan2.1_vace_14B` | `WanVaceToVideo` | 512×512 / 45 帧 / 16fps | 统一多任务模型；模板/文档有版本差异 |
| LTX-2.5 FLF2V | `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot` | `LTXVAddGuide` | 768×512 / 97 帧 / 24fps | 首尾帧同比例；可调 guide strength |

### Wan2.2 FLF2V：先跑通最常用的路线

Wan2.2 14B FLF2V 的模型文件与 I2V 相同，只是条件节点换成 `WanFirstLastFrameToVideo`。节点链：

```
Load Diffusion Model (high noise) → LoraLoaderModelOnly (high, 可选)
Load Diffusion Model (low noise)  → LoraLoaderModelOnly (low, 可选)
Load CLIP → CLIP Text Encode (pos/neg)
Load VAE
Load Image (start) ──┐
Load Image (end) ────┤
                     ▼
WanFirstLastFrameToVideo (positive, negative, vae, width=640, height=640,
                          length=81, batch_size=1, start_image, end_image)
        │
        ▼
两个 KSamplerAdvanced（高噪声 → 低噪声）→ VAE Decode → Create Video(16fps) → Save Video
```

`WanFirstLastFrameToVideo` 的输入包括 `positive`、`negative`、`vae`、`width`、`height`、`length`、`batch_size`，可选 `clip_vision_start_image`、`clip_vision_end_image`、`start_image`、`end_image`。输出是新的 positive、negative 与 LATENT。Wan2.2 模板不接 CLIP Vision，直接给 `start_image` 与 `end_image`。

### Wan2.1 FLF2V：720p 专用模型与 CLIP Vision

Wan2.1 FLF2V 使用专门的 `wan2.1_flf2v_720p_14B_*` 模型，官方教程说明它是在高分辨率上训练的，建议使用接近 720×1280 的尺寸；尺寸太小可能效果不好。它还需要 `clip_vision_h.safetensors`，并通过 `CLIP Vision Encode` 把首帧/尾帧的语义特征送进 `WanFirstLastFrameToVideo`。

8GB 用户要注意：官方文档直接说明 720×1280 对低显存用户可能很吃力、耗时很长。不要因为“Wan2.1 有 fp8”就假设 720p FLF2V 在 8GB 上舒适；优先云端，或改用 Wan2.2 FLF/Fun InP 的 640×640 模板并接受分辨率与质量取舍。

### Wan2.2 Fun InP：独立的首尾帧修复/过渡模型

Fun InP 使用独立的 `wan2.2_fun_inpaint_high/low_noise_14B_fp8_scaled` 模型，节点是 `WanFunInpaintToVideo`。官方模板默认 640×640、81 帧、16fps，并默认启用 4-step LoRA。官方文档说明 14B 版本模型体积超过 32GB，显存要求高；同时提醒 4-step LoRA 会显著加速，但可能损失视频动态。

Fun InP 适合“首尾帧之间需要补全一段过渡”的镜头。它与 Wan2.2 FLF2V 的差别主要在模型：FLF 复用 I2V 模型，Fun InP 用专门的 inpaint 模型。实际项目中，先用 FLF 模板做原型；如果中间过渡出现明显接缝或首尾不贴合，再试 Fun InP。

### Wan2.1 VACE FLF：统一模型，但注意文档版本差异

VACE 用 `WanVaceToVideo` 统一处理文本、参考图、控制视频、mask 与首尾帧。官方当前 VACE FLF 模板使用 `512×512`、`45` 帧、`16fps`，节点输入是 `width=512, height=512, length=45, batch_size=1, strength=1`。

官方 VACE 教程页末尾仍有一段旧说明，声称首尾帧需要 `length - 1` 可被 4 整除且 `batch_size = length - 2`；这与当前模板的 `length=45, batch_size=1` 不一致。处理原则：**以你当前 ComfyUI 版本的模板与节点实际输入为准，不照抄旧文字。** 如果你要改长度，先确认 `length` 的步进与模板的 batch 设置，再用小片段验证。

### LTX-2.5 FLF2V：用 Add Guide 钉住首尾

LTX-2.5 的 FLF2V 模板用 `LTXVAddGuide` 在时间轴上钉住首帧和尾帧，`frame_idx` 分别为 `0` 和 `-1`（负数从结尾计数），模板中两层 guide 的 `strength` 默认是 0.7。官方文档说明：

- 首尾帧使用相同比例，过渡更平滑。
- `strength=1.0` 是全强度约束；降低 strength 会让被引导的帧保留更多自由，主体仍可运动。
- guide 只钉住两端，镜头仍可能在中间漂移；官方给了一个“固定机位”技巧：把同一张图同时作为首帧和尾帧，并把 `frame_idx=-1` 的 guide strength 降到约 0.3。这只能减少漂移，不能完全锁死镜头。

## 两个完整例子

### 例子 1：T2V 镜头（无首帧）

目标：生成一个 5 秒的雨夜街道镜头，主体骑自行车从画面左侧进入，镜头从右侧跟随。

使用 **Wan2.2 5B TI2V（不接首帧）** 或 **Wan2.2 14B T2V（云端）**，默认参数如下：

| 参数 | 5B 本地试跑 | 14B T2V 云端 |
| --- | --- | --- |
| 模型 | `wan2.2_ti2v_5B_fp16` | `wan2.2_t2v_high/low_noise_14B_fp8_scaled` |
| 分辨率 | 1280×704（或 8GB 先降 704×704） | 640×640 |
| 帧数 | 121（或先 81） | 81 |
| fps | 24 | 16 |
| 采样 | 20 步、CFG 5、`uni_pc`/`simple` | 4-step LoRA 或 20 步完整模式 |
| seed | 先固定一个，再抽 3 个变体 | 同左 |

正向提示词：

```text
A lone cyclist rides through a rain-soaked neon alley at night. The camera
tracks alongside from left to right, keeping the cyclist in a steady medium
shot. Reflections shimmer on wet asphalt; steam rises from a vent. Stable
subject, smooth motion, no scene cut.
```

负向提示词可用模板里的静态、模糊、字幕、畸形手部等词。生成后检查：自行车是否保持同一辆、骑手是否保持同一人、镜头是否真的“跟随”而不是主体在画面里滑动、雨夜灯光是否闪烁。

这个例子的关键是“一个主体动作（骑行）+ 一个主运镜（侧向跟拍）”。不要同时写“镜头环绕”“镜头推近”“骑手加速冲向镜头”，模型会在 5 秒内无法安排。

### 例子 2：FLF2V 过渡（首尾帧）

目标：同一个角色从“坐在桌前”过渡到“站在窗前”，时长约 3–4 秒。

准备两张图：

- 首帧：角色坐在桌前，侧光，穿深蓝外套，1:1 构图。
- 尾帧：同一角色站在窗前，同一件外套，同一光线方向，同一画幅比例。

使用 **Wan2.2 14B FLF2V**（云端）或先用 5B I2V 生成两个端点图再拼接；首尾帧参数：`640×640`、`81` 帧、`16fps`、`batch_size=1`。

正向提示词：

```text
The same person in a dark blue jacket stands up from the desk and walks
slowly to the window. The camera remains steady, with a slight push in.
The room light stays warm and consistent. Natural body movement, stable face,
continuous motion between the first and last frame.
```

检查清单：

1. 首尾帧是否同一角色、同一外套、同一房间、同一光线方向？
2. 中间是否出现换脸、衣服变色、房间结构融化？
3. 动作是否从“坐”自然过渡到“站”，还是突然瞬移？
4. 首帧和尾帧的画面比例是否一致？不一致会被居中裁切。
5. 如果中间出现明显 morph，缩短时长或把首尾动作差距改小，再重试。

### 首尾帧兼容性检查表

| 维度 | 兼容 | 不兼容 | 后果 |
| --- | --- | --- | --- |
| 角色身份 | 同一人、同一脸型/发型 | 两个不同人 | 换脸、脸部融化 |
| 服装 | 同一套或可解释的变化 | 突然换装 | 衣服闪烁、身体变形 |
| 场景 | 同一房间/同一地点 | 完全不同的背景 | 背景溶解、空间跳变 |
| 光线 | 同一方向与色温 | 白天切夜景 | 亮度闪烁、阴影矛盾 |
| 镜头 | 同一景别/角度，或可解释的运动 | 正反打、巨大角度差 | 镜头旋转、主体滑动 |
| 画幅 | 同比例 | 16:9 对 1:1 | 居中裁切，构图丢失 |
| 动作距离 | 小幅到中幅连续动作 | 坐姿直接跳到跑步 | 中间怪异变形 |

首尾相差越大，模型越需要“编”中间过程；编不出来时就会用变形、溶解或瞬移来连接。

## 镜头运动与提示词

### 常见镜头运动

| 中文 | 英文 | 画面效果 | 示例 |
| --- | --- | --- | --- |
| 推 | push in / dolly in | 镜头靠近主体，主体变大 | `The camera slowly pushes in to a close-up.` |
| 拉 | pull out / dolly out | 镜头远离主体，环境变多 | `The camera slowly pulls out to reveal the street.` |
| 摇 | pan left/right、tilt up/down | 机位不动，镜头左右/上下转 | `The camera pans right across the storefront.` |
| 移 | truck / track | 机位横向或纵向移动 | `The camera tracks alongside the cyclist.` |
| 跟 | follow | 镜头跟随主体运动 | `The camera follows the character from behind.` |
| 升降 | crane up/down | 机位上下移动 | `The camera rises above the rooftops.` |
| 环绕 | orbit / arc | 围绕主体旋转 | `The camera slowly orbits the statue.` |
| 固定 | static / locked-off | 机位不动 | `The camera remains static.` |

### 镜头运动与主体运动分开写

一条稳的提示词通常包含两层运动：

- **主体运动**：人物/物体在画面里做什么。
- **镜头运动**：摄影机怎么动。

两者要能共存。比如“人物向右走 + 镜头向右跟拍”是协调的；“人物向右走 + 镜头向左摇”会让主体快速滑出画面；“镜头快速环绕 + 人物同时大幅度跳舞”会让模型在 5 秒内处理不了太多变化。

官方 Wan2.2 Fun Camera Control 文档列出了预设的 Pan Up/Down/Left/Right、Zoom In/Out 以及组合运镜。需要精确方向时，优先用相机控制模型或控制视频；纯文本运镜适合“方向明确、速度不快、一个主运镜”的镜头。

### 控制文字与冲突

- **不要说两个互相矛盾的运镜**：`static camera` 与 `fast orbit` 不能同时成立。
- **不要把“镜头运动”写成“主体运动”**：`the camera pans right` 与 `the man walks right` 是两件事，最好各写一句。
- **不要用太多速度副词**：`slowly`、`gently` 比 `fast`、`rapidly` 更容易保持稳定；需要快动作时，缩短时长并减少其他事件。
- **不要忽略终点构图**：如果镜头要推近到脸部，尾帧或提示词里要说明最终景别；否则模型可能推到一半停住。

## 时长边界与分段续写

### 官方模板的时长锚点

当前官方模板默认时长大多在 2.8–5.1 秒：Wan 14B 的 81 帧@16fps 约 5.06 秒，Wan 5B 的 121 帧@24fps 约 5.04 秒，LTX-2.5 的 97 帧@24fps 约 4.04 秒，VACE 的 45 帧@16fps 约 2.81 秒。这个范围不是硬上限，而是单次去噪在质量、运动和显存之间的实践起点。

超过这个范围，常见问题不是立刻报错，而是质量缓慢下降：后半段身份漂移、动作重复、背景融化、镜头不受控。模型在训练时见过更多短片段；一次生成 15 秒，时间注意力更贵，模型也更容易在后半段失去锚点。

### 续写的三种做法

1. **首帧链式续写**：把上一段最后一帧作为下一段首帧，继续写“接下来发生什么”。实现简单，但每段独立采样，接缝处可能跳变；需要在提示词里保持主体、服装、光线和运动方向一致。
2. **重叠分段**：生成下一段时保留上一段末尾若干帧作为重叠，拼接时删掉重复帧。官方 SCAIL-2 文档给出了一套具体参数：每段默认 81 帧、重叠 5 帧、步进 76 帧，长视频段数为 `ceil(total_frames / 76)`。这比单帧续写更稳，但需要处理段索引与拼接。
3. **循环/扩展工作流**：Wan Animate 2 的官方工作流用 `StartLoop`/`EndLoop` 自动续写，每次生成 81 帧，重复上一段最后一帧并删掉重复帧，每段净增 `fragment_length - 1` 帧；长度必须是 `4n + 1`。它要求 ComfyUI 0.36.0 或更新版本的核心 loop 节点。

### 插值不是续写

帧插值（FILM/RIFE）只在已有帧之间补中间帧，让 16fps 看起来更流畅。它不能补出“人物从坐着到站起”的中间动作，也不能修复错误的镜头运动。正确用法是：先生成完整动作，再用插值提高帧率，并同步提高 `Create Video` 的 fps 以保持时长近似不变。如果只加帧不改 fps，视频时长会变长，音画也会不同步。Ch 18 会详细讲。

### 先选路线，再写提示词

```
你有现成首帧吗？
    ├─ 没有，只想探索画面
    │     └─ T2V
    └─ 有
          ├─ 只控制起点，终点随意
          │     └─ I2V
          └─ 起点和终点都要可控
                ├─ 中间是同一场景的小幅动作
                │     └─ Wan2.2 FLF2V / Fun InP
                ├─ 需要 720p Wan2.1 生态或 CLIP Vision
                │     └─ Wan2.1 FLF2V
                ├─ 需要参考图/控制视频/多任务统一
                │     └─ VACE
                └─ 需要音视频同步或多 guide
                      └─ LTX-2.5 FLF2V
```

### 边界案例：3 秒过渡拉成 8 秒

首尾帧是“坐着”到“站起走到窗边”，3 秒（48 帧@16fps 不是合法 Wan 长度，实际用 49 帧@16fps 约 3.06 秒）时动作紧凑；如果改成 8 秒（129 帧@16fps 约 8.06 秒，129 是 `4n + 1`），模型需要在中间填充更多时间，常见结果是站立过程中停顿、来回晃动，或者背景先变化再变回来。

修复：要么保持 3–5 秒并让动作更明确，要么把动作拆成“坐→站”和“站→走到窗边”两段，用重叠帧续写。不要用更长的单次生成去硬换“更慢的动作”。

## 失败案例

### 案例 1：首尾帧不兼容，人物换脸

首帧是短发、深蓝外套、白天客厅；尾帧是长发、红色连衣裙、夜晚街道。模型不知道这是“换装+换场景+时间跳跃”，只会尝试把两张图连续变形。结果通常是：中间几帧脸融成第三个人，衣服颜色闪烁，背景从客厅溶解成街道。

修复：把首尾帧改成同一角色、同一服装、同一场景、同一光线方向；如果剧情确实需要换装或换场，拆成两个镜头，中间用剪辑转场，不要指望 FLF2V 在一次生成里完成。

### 案例 2：动作不连续

首帧人物坐着，尾帧人物已经跑到门口。中间只有 3 秒，模型可能让角色“滑”过去，或者腿部突然变形，而不是自然地站起、转身、行走。

修复：缩小首尾动作距离；把“坐→站→走到门口”拆成两段；或者把时长增加到 5 秒并降低镜头运动。动作跨度越大，越需要中间关键帧或分段。

### 案例 3：超过时长后质量下降

把 81 帧直接改成 241 帧（约 15 秒），前 5 秒看起来正常，10 秒后脸部开始漂移、背景重复、动作循环。这不是提示词能修复的，而是单次生成长度超出模型稳定范围。

修复：用 81 帧分段生成，重叠 1–5 帧，接缝处删重复帧；用尾帧/参考图锚定下一段；必要时把长镜头剪成两个镜头，用动作匹配或视线匹配衔接。

### 案例 4：VACE FLF 旧文档参数与模板不一致

按旧说明设置 `batch_size = length - 2`，但当前模板使用 `length=45, batch_size=1`。结果可能直接形状错误或输出异常。修复：以当前模板为准，先不要改 batch；改长度时确认节点步进和模板标识。

### 案例 5：首帧/尾帧比例不一致

16:9 首帧与 1:1 尾帧一起送进 640×640 节点，会先被居中裁切再编码；首尾构图都对不上，过渡自然不可能平滑。修复：先在图片阶段把两张图裁成同一比例、同一分辨率。

## 底层机制：它是怎么运行的？

`WanFirstLastFrameToVideo` 的源码逻辑可以概括为：

1. 创建长度为 `length` 的中间帧缓冲区，默认填充中间灰。
2. 把 `start_image` 放到缓冲区开头，把 `end_image` 放到缓冲区末尾。
3. 对整段缓冲区做 VAE 编码，得到 `concat_latent_image`。
4. 创建 `concat_mask`：首帧和尾帧对应的位置设为 0（已知），中间位置设为 1（待生成）。
5. 把 `concat_latent_image` 与 `concat_mask` 写入 positive/negative 条件。
6. 采样器从噪声开始去噪；已知的起止位置被保留，中间位置根据文本和两端条件生成。
7. 解码后，首尾帧尽量接近输入，中间帧是模型生成的过渡。

这解释了为什么首尾帧兼容性比提示词更关键：模型看到的是一段被两端钉住的潜变量序列，中间没有额外的语义锚点。文本只能告诉它“中间应该发生什么”，不能改变两端已经写死的身份、服装、场景和构图。

Wan2.1 FLF2V 额外使用 CLIP Vision：`clip_vision_start_image` 和 `clip_vision_end_image` 的语义特征会被合并进条件，帮助模型理解两端的视觉内容。Wan2.2 FLF 模板不接 CLIP Vision，主要依赖起止帧的潜变量条件和文本。

LTX-2.5 的 `LTXVAddGuide` 则是显式在 `frame_idx` 上施加引导，`strength` 控制引导强度。它比“只钉首尾两帧”更灵活：你可以在时间轴中间再加 guide，形成多关键帧控制（Ch 17 会讲）。

## 对比与取舍

| 路线 | 控制点 | 中间自由度 | 显存/成本 | 适合场景 |
| --- | --- | --- | --- | --- |
| T2V | 文本 | 最高 | 中到高 | 无素材探索、空镜、概念镜头 |
| I2V | 首帧 + 文本 | 高 | 中到高 | 已有角色卡、精确首帧构图 |
| Wan2.2 FLF2V | 首尾帧 + 文本 | 中 | 14B，云端优先 | 起止明确的角色动作、转场 |
| Wan2.1 FLF2V | 首尾帧 + CLIP Vision | 中 | 14B、720p，重 | 已有 Wan2.1 生态、720p 需求 |
| Wan2.2 Fun InP | 首尾帧 + 文本 | 中 | 14B、独立模型 | 首尾贴合的过渡、修复式生成 |
| VACE FLF | 首尾帧/参考/控制 | 中到低 | 14B/1.3B，模板较小 | 多任务统一模型、后续做参考/控制 |
| LTX-2.5 FLF2V | 首尾 guide + 文本 | 中 | 22B，云端优先 | 音视频同步、多镜头/多 guide |

## 踩雷集锦

- **错误直觉：首尾帧给得越远，戏剧性越强。** → 正确认识：起止差距越大，模型越需要“编”中间，越容易换脸、融化或瞬移；拆镜头或加中间关键帧更稳。
- **错误直觉：FLF2V 会自动保持角色一致。** → 正确认识：它只钉住两端；中间一致性取决于起止兼容性、提示词和模型先验。身份不稳时加参考图/控制视频或分段。
- **错误直觉：T2V 和 I2V 只差一个首帧节点。** → 正确认识：5B 可以共用模型，但 14B 是不同模型家族；T2V 的构图自由度更高，I2V 的首帧约束更强。
- **错误直觉：把 81 帧改 241 帧就能做 15 秒。** → 正确认识：单次时长超出稳定范围会质量下降；长视频用分段、重叠、循环扩展或剪辑。
- **错误直觉：帧插值能补出缺失动作。** → 正确认识：插值只在已有帧之间补帧，不创造新的叙事动作；动作缺失要靠生成或重拍。
- **错误直觉：VACE 旧文档的 `batch_size = length - 2` 可以直接照抄。** → 正确认识：当前模板用 `length=45, batch_size=1`；以你当前版本的模板和节点输入为准。
- **错误直觉：精确运镜靠堆“fast orbit, zoom in, pan”就行。** → 正确认识：一个片段一个主运镜；精确方向用 Fun Camera Control 或控制视频。

## 进阶：再往深一层

- 多关键帧：VACE 官方文档提到首尾帧支持自定义关键帧序列；LTX-2.5 可以在时间轴上加多个 `LTXVAddGuide`；MiniMax H3 Multiframe 用 `Add Guide` 把参考图钉在指定帧索引。它们都是“在时间轴上增加锚点”的思路。
- 续写时保持运动方向：上一段结尾是“向右走”，下一段首帧和提示词也要延续向右；如果下一段写“向左走”，接缝会像突然转身。
- 把插值放在生成之后、剪辑之前：先确认动作与时长，再补帧；不要在生成前用插值“伪造”更多帧给模型。
- 用官方模板的 `ModelSamplingSD3` shift、4-step LoRA 和双专家设置作为基线；一次只改一个变量，否则很难判断质量变化来自哪里。

## 动手练习

1. 用 T2V 生成一个 5 秒镜头，提示词只包含“一个主体动作 + 一个主运镜”。验收：能指出镜头运动方向与主体动作是否协调。
2. 准备一对兼容的首尾帧（同角色、同服装、同场景、同比例），用 Wan2.2 FLF2V 或 Fun InP 生成 3–4 秒过渡。验收：首尾帧接近输入，中间无换脸/融化。
3. 故意做一对不兼容的首尾帧（不同服装或不同场景），生成一次并记录失败表现。验收：能说出模型用了哪种“错误连接”方式（变形、溶解、瞬移）。
4. 把 81 帧片段复制成两段，用第一段最后一帧作为第二段首帧，写一句延续动作的提示词，尝试拼接。验收：能指出接缝处是否需要重叠帧或重选。
5. 写一张镜头运动表：镜头、主体动作、运镜、时长、预期终点构图。验收：每条只有一个主运镜，且主体动作与运镜不冲突。

## 本章重点整理

- T2V 从噪声生成，构图自由但角色/构图控制弱；I2V 用首帧锚定身份与构图；FLF2V 同时钉住起点和终点。
- 首尾帧是约束，不是保证；起止图在身份、服装、场景、光线、镜头、画幅上越兼容，中间越稳。
- Wan2.2 FLF2V 复用 I2V 双专家模型 + `WanFirstLastFrameToVideo`；Wan2.1 FLF2V 用专用 720p 模型 + CLIP Vision；Fun InP 用 `WanFunInpaintToVideo`；VACE 用 `WanVaceToVideo`；LTX-2.5 用 `LTXVAddGuide`。
- 镜头运动要拆成“主体动作”和“摄影机运动”，一条片段只保留一个主运镜；精确运镜用控制模型。
- 当前模板默认时长集中在 3–5 秒；更长视频靠首帧续写、重叠分段、循环扩展或剪辑。
- 插值只补帧，不创造动作；补帧后要同步调整 fps 以保持时长。
- 首尾帧不兼容时，先改图像和拆分镜头，不要指望提示词修复。

## 自我检核

- [ ] 不看笔记，能画出 T2V、I2V、FLF2V 三者“哪些帧被钉住”的示意图吗？
- [ ] 为什么首尾帧差距越大，越容易换脸或融化？你会先改哪三个条件？
- [ ] Wan2.2 FLF2V、Wan2.1 FLF2V、Fun InP、VACE FLF、LTX-2.5 FLF 的模型与关键节点分别是什么？
- [ ] 为什么“镜头向右摇”和“人物向右走”不一定是同一件事？怎样写才不冲突？
- [ ] 81 帧@16fps 是多少秒？改成 241 帧后，为什么不能期待质量线性保持？
- [ ] 帧插值和续写的差别是什么？补帧后为什么必须检查 fps 与时长？
- [ ] 如果首尾帧比例不同，节点会怎么处理？应该在哪一步修？
- [ ] VACE FLF 文档与模板冲突时，你以什么为准？怎样验证？

## 延伸阅读

- **[Wan2.2 in ComfyUI](https://docs.comfy.org/tutorials/video/wan/wan2_2)**
  - 读 14B T2V、I2V、FLF2V 三节与模型表；能核对 `WanFirstLastFrameToVideo` 的默认分辨率/帧数与双专家模型。前提：已读 Ch 15 的 I2V 节点链。
- **[Wan2.1 FLF2V in ComfyUI](https://docs.comfy.org/tutorials/video/wan/wan-flf)**
  - 读 Model Installation 与 Steps；能理解 720p 专用模型、CLIP Vision、`clip_vision_h` 和低显存警告。前提：了解 I2V 与 CLIP Vision 的基本角色。
- **[Wan2.2 Fun InP in ComfyUI](https://docs.comfy.org/tutorials/video/wan/wan2-2-fun-inp)**
  - 读模型下载、4-step LoRA 说明与 `WanFunInpaintToVideo` 步骤；能对比 Fun InP 与 FLF2V 的模型差异。前提：已读 Ch 14 的显存取舍。
- **[LTX-2.5 in ComfyUI](https://docs.comfy.org/tutorials/video/ltx/ltx-2-5)**
  - 读 FLF2V、Static camera 与 Prompting tips；能理解 `LTXVAddGuide` 的 `frame_idx`/`strength` 与固定机位技巧。前提：了解 LTX 的音视频潜变量。
- **[Wan2.1 VACE in ComfyUI](https://docs.comfy.org/tutorials/video/wan/vace)**
  - 读 About VACE、FLF/Inpainting/Outpainting 与模板说明；能识别 VACE 的统一多任务能力与文档版本差异。前提：已读 Ch 15 的节点类型与条件概念。

→ [Ch 17 视频控制与一致性：控制视频、参考帧与角色漂移](./17-video-control-and-consistency.md)
