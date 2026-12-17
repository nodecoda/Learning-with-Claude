# 练习 B：角色卡 + 8 张同角色场景图

> **目标**：设计一份原创角色卡与 3–5 张参考图，用一套固定工作流生成 8 张同角色、不同场景/景别/光线的图片，并用验收表与 QC 记录证明一致性，而不是凭“看起来差不多”交差。

> **环境**：本练习以 ComfyUI v0.49.0（2026-12-15）与 docs.comfy.org 截至 2026-12-17 的 LoRA、ControlNet、Inpainting、参考图教程为基线。编写环境没有安装 ComfyUI；所有运行效果、参数与耗时均为“未在本机实测，理论预期行为”，需要你在自己的本地环境或云端 GPU 上执行并记录实测结果。

## 任务目标

你要交付一个“可复用的角色生产单元”：

1. 一份原创角色卡，写清外貌、服装、气质、负面约束、参考图集与固定参数；
2. 3–5 张同角色参考图，覆盖不同角度或表情；
3. 一套固定工作流（工作流 JSON + 参数记录），能在同一底模与同一套条件下重复生成；
4. 8 张同角色、不同场景/景别/光线的图片，全部通过验收表；
5. 一份实验与 QC 记录，包含失败案例、修正过程与最终评分。

这不是“抽 8 张好看的图”。核心是**控制变量**：8 张图之间，角色、服装、画风、分辨率、底模、LoRA/参考图配置与采样参数保持一致；变化的是场景、景别、光线与动作。任何一项“固定项”在过程中变了，都要在记录里说明并重跑，否则验收不通过。

## 前置知识

开始前确认你已经完成或理解以下内容：

- [Ch 03 第一条工作流](./03-first-workflow-text-to-image.md)：知道 `Load Checkpoint`、`CLIP Text Encode`、`KSampler`、`VAE Decode`、`Save Image` 的连线。
- [Ch 04 扩散与采样参数](./04-diffusion-and-sampling-parameters.md)：知道 seed、steps、CFG、sampler 的作用。
- [Ch 06 提示词与条件](./06-prompts-and-conditioning.md)：会写正向/负向提示词，知道单变量实验。
- [Ch 08 局部重绘与扩图](./08-inpainting-and-outpainting.md) 与官方 Inpainting 教程：会用 Mask Editor 与 `VAE Encode (for Inpainting)` 修正局部。
- [Ch 10 LoRA](./10-lora-and-style-weights.md)：理解角色 LoRA、风格 LoRA 与强度；不要求你自己训练 LoRA，但需要会加载匹配底模的 LoRA（若使用）。
- [Ch 12 参考图条件](./12-ip-adapter-and-reference-conditioning.md)：理解 IP-Adapter/FaceID 与指令编辑的边界；若你的环境没有安装社区节点包，可以只用角色卡 + LoRA + 提示词完成主线。
- [Ch 13 角色与风格一致性](./13-character-and-style-consistency.md)：角色卡字段、参考集、seed 边界、风格锁与 QC 清单。

如果你没有本地 GPU，可以使用 Comfy Cloud 或租用 GPU；工作流结构与参数记录要求相同，只需在记录里注明运行环境。

## 交付清单

把成果放在一个自建目录（例如 `comfyui-practice-b/`），至少包含：

| 文件/目录 | 内容 | 验收要点 |
|---|---|---|
| `character-card.md` | 原创角色卡，六类字段齐全 | 能只看卡片还原角色设定与固定参数 |
| `refs/` | 3–5 张参考图 + `refs.md`（来源、角度、许可） | 同角色、干净、授权清楚 |
| `workflow.json` | 最终固定工作流的 UI 导出 JSON | 能重新导入并生成同配置 |
| `params.md` | 底模、LoRA、采样器、步数、CFG、分辨率、seed 策略、负向提示词 | 与 8 张图的元数据一致 |
| `outputs/` | 8 张 PNG，按 `B_01_<场景>_<景别>.png` 命名 | 尺寸一致、角色一致、场景各不相同 |
| `experiment-log.md` | 至少 2 次单变量对照（如 LoRA 强度/参考图权重/风格开关） | 每次只改一个变量，有结论 |
| `qc.md` | 8 张图的验收表、分数、失败案例与修正记录 | 每张有评分与结论，不涂改失败记录 |
| `reflection.md` | 200–400 字复盘：哪一步最容易漂移、你如何修正 | 有具体证据而非泛泛而谈 |

## 精确规格

### 角色设定（必须原创）

设计一个不基于真实人物、不基于现有版权角色（如动漫、游戏、影视 IP）的原创角色。角色卡至少写清：

- 年龄感、脸型、肤色、眼睛、发型、发色、身高体型、至少一个标志性特征（如眉疤、痣、耳饰）；
- 常服：上装、下装、外套、鞋、配色、材质、配饰；
- 气质与习惯动作；
- 负面约束：不能改变的特征、不能出现的元素；
- 参考图集：3–5 张，标注角度、光线、来源与许可；
- 固定参数：底模、LoRA 栈与强度（若使用）、采样器、步数、CFG、分辨率、seed 策略、参考图条件配置（若使用）。

**禁止项**：使用未经授权的真人照片作为角色参考；使用受版权保护的既有角色；把不同年龄/不同画风的角色图混入参考集；让参考图带有明显水印或文字。

### 画幅与分辨率

- 推荐使用 SDXL 类底模：所有 8 张统一为 **768×1024**（竖版 3:4）。
- 如果使用 SD1.5 类底模：所有 8 张统一为 **512×768**（竖版 2:3），并在 `params.md` 里说明原因。
- 不允许在同一组 8 张里混用分辨率，也不允许生成后再裁切成不同比例来掩盖问题；如需裁切，统一裁切规则并记录。
- 8GB 显存提示：本练习不提供任何固定显存数字；如果本地生成出现显存不足，先按 Ch 00/Ch 22 的方法检查模型精度、分辨率与卸载策略，或改用云端。改变分辨率后需要整组重跑，不能只改其中几张。

### 画风（8 张统一）

统一为**低饱和电影剧照写实质感**，固定以下风格块并在 8 张图里复用：

```text
low-saturation cinematic still, realistic photography, 35mm film grain,
soft contrast, cool teal shadows with warm practical lights,
natural skin texture, clean composition, no text, no watermark
```

负向约束至少包含：`different hairstyle, long hair, glasses, missing eyebrow scar, extra limbs, deformed hands, text, watermark, logo`。你可以按自己的角色调整，但同一组内必须保持一致；如果故意改变光线时段（如白天/夜晚），把光线写入场景变量表，不要把风格块也改掉。

### 8 张场景矩阵（至少 2 个变化维度）

下表是**建议规格**，你可以替换场景细节，但必须保留三类变化维度中的至少两类：**场景/环境、景别、光线**。角色、服装、画风、分辨率、底模、LoRA/参考图配置、采样参数、seed 策略在 8 张之间保持不变。

| 图号 | 场景 | 景别 | 光线 | 动作/道具 |
|---|---|---|---|---|
| 01 | 清晨便利店门口 | 中景 | 冷白荧光 + 清晨侧光 | 手持纸杯咖啡，看向镜头 |
| 02 | 雨夜公交站台 | 近景 | 霓虹侧光 + 雨滴反光 | 撑透明伞，侧身等车 |
| 03 | 黄昏天台 | 全身 | 暖橙逆光 | 站在栏杆旁，手插外套口袋 |
| 04 | 图书馆书架间 | 中近景 | 暖黄台灯 | 抽出一本书，低头看封面 |
| 05 | 地铁车厢 | 中景 | 冷绿顶灯 | 坐着，手扶扶手，目视前方 |
| 06 | 夜晚城市天桥 | 半身 | 冷暖城市散景 | 靠在栏杆边，微微转头 |
| 07 | 阴天公园雪地 | 全身 | 阴天柔光 | 缓慢行走，双手插袋 |
| 08 | 画室窗边 | 特写 | 柔和窗侧光 | 平静直视镜头，手边有画笔 |

要求：8 张里至少覆盖 4 种不同景别、4 种不同光线条件与 8 个不同场景；相邻两张不要出现完全相同的构图。每张图只改变表中的场景/景别/光线/动作，不改变固定项。

### 固定参数与 seed 策略

- 8 张必须使用同一个底模、同一套工作流结构、同一组 LoRA（若有）与相同的 `strength_model` / `strength_clip`、相同的参考图条件配置（若有）、相同的采样器、步数、CFG、分辨率与负向提示词。
- seed 策略二选一并写进 `params.md`：
  - **统一 seed**：8 张都用同一 seed，便于把差异归因到场景提示词；若某张因 seed 崩坏，只改该张并记录。
  - **逐张固定 seed**：每张指定一个 seed 并记录，复现时原样使用；同一场景的 A/B 对比必须使用相同 seed。
- 工作流中所有会影响结果的开关（节点绕过、`enabled`、denoise、ControlNet 强度）都要记录；不要用“忘了关掉某个节点”解释差异。

## 验收表与边界测试

### 逐张验收表

每张图按 `0–3` 打分（3 = 与角色卡/规格一致，2 = 轻微偏差可接受，1 = 明显偏差需修正，0 = 不可用）：

| 维度 | 检查内容 | 通过标准 |
|---|---|---|
| 身份 | 脸型、眼睛、肤色、发型长度、标志性特征（如左眉疤） | ≥2 分；若关键特征缺失必须返修 |
| 服装 | 常服颜色、剪裁、材质、配饰、鞋 | ≥2 分；不得出现明显换装 |
| 风格 | 低饱和、胶片颗粒、冷青阴影 + 暖色实用光、写实质感 | ≥2 分；不得漂移成插画/3D 塑料感 |
| 构图 | 景别、主体位置、动作、场景与场景表一致 | ≥2 分；不与相邻场景重复构图 |
| 伪影 | 手指、四肢、眼睛、文字、水印、重复主体、接缝 | 无明显伪影；严重伪影判不通过 |
| 组级一致 | 8 张并排看是否像同一角色、同一系列 | 最终 `outputs/` 的 8 张全部通过，且身份项全部 ≥2 |

最终必须满足：8 张尺寸一致、8 张全部有评分记录，且最终交付的 8 张都通过全部维度；过程中出现的失败图或首轮未通过图要保留在原图/案例目录并写明原因与修正，不能只交“挑出来的 6 张”。

### 边界与非法输入

以下情况视为不通过或需要重做：

1. 参考图少于 3 张，或超过 5 张且没有说明筛选理由；
2. 参考图混入不同人物、不同年龄或明显不同画风；
3. 使用未授权的真人照片或现有版权角色；
4. 8 张中混用底模、分辨率、画风配置或 LoRA 强度；
5. 场景矩阵少于 2 个变化维度，或 8 张里有重复场景/重复景别过多；
6. 只保留成功图，隐藏失败图与修正过程；
7. 没有 `workflow.json` 或 `params.md`，无法复现；
8. 图片带有明显文字、水印、logo 或平台标识；
9. 把 seed 当成跨模型复现保证，换环境后不做重新验收。

## 分段实现建议

### 第 1 步：做角色卡与参考集

先写 `character-card.md`，再准备 3–5 张参考图。参考图覆盖正面、3/4 侧面、侧面或全身、至少一张表情图；主参考图用中性柔光、干净背景。没有现成参考图时，可以先用你的底模 + 初步提示词生成 6–8 张候选，挑出最符合角色卡设定的 3–5 张作为参考集，并在 `refs.md` 标明“AI 生成候选，模型与参数如下”。这一步的验收标准是：只看角色卡与参考图，你能说清角色的固定特征与服装。

### 第 2 步：搭固定工作流并跑基线

选一个与你的 LoRA（若有）匹配的底模；没有 LoRA 时，用角色卡提示词 + 参考图条件（若已安装 IPAdapter）作为身份控制。先不接 ControlNet、不接风格 LoRA（若使用）或把它们的强度设为 0，生成第 1 张场景图，确认：

- 角色关键特征可见；
- 服装正确；
- 构图与景别符合场景表；
- 工作流没有缺节点或报错。

保存 `workflow.json` 和 `params.md`。基线的 seed 与参数就是后续 8 张的固定基础。

### 第 3 步：做单变量一致性测试

在正式生成 8 张前，选 2 个场景（例如 01 与 05），固定 seed 做至少两组单变量对照：

- 角色条件：角色 LoRA 强度（或参考图 weight）低/中/高三档；
- 风格条件：风格 LoRA 开/关，或风格参考图 weight 低/高。

每次只改一个变量，记录哪一档让身份更稳、哪一档让风格压过角色。测试结论写进 `experiment-log.md`，并把选定的参数写回 `params.md`。验收标准：你能解释为什么选这个强度，而不是“感觉这个好”。

### 第 4 步：生成 8 张并按清单验收

按场景矩阵逐张生成，文件命名 `B_01_<场景>_<景别>.png`。每张生成后立刻记录 seed 与关键参数；不要在生成中途换底模、LoRA 或分辨率。全部生成后先做逐张评分，再做组级对比（并排 / 缩略图总览）。至少保留 2 张失败案例（可以是首轮失败、修正后成功），记录失败现象与你的诊断。

### 第 5 步：局部重绘修正与复盘

对身份/服装/手部有明显问题的图，按 Ch 08/Ch 13 用 `VAE Encode (for Inpainting)` + mask 修正；每次修正只改一个局部，修完重新评分。最后完成 `qc.md` 与 `reflection.md`，确认 8 张图、角色卡、参考图、工作流与记录齐全。

## 卡点提示

1. **如果 8 张图脸都不一样**：先不要猛加拉高所有强度。按“角色卡提示词 → 角色 LoRA/参考图 → 风格 LoRA → seed”的顺序逐层排查；角色条件太弱时，风格条件和噪声会主导结果。
2. **如果风格变得越来越像插画**：检查风格块是否在所有场景中保持一致，以及风格 LoRA/参考图权重是否被场景提示词带偏；把风格条件固定下来，再只改场景词。
3. **如果服装颜色在部分图里改变**：确认常服描述出现在每一张的正向提示词里，负向提示词是否包含错误服装特征；场景提示词里的“夏夜/雪地”可能让模型自行改衣服，需要在提示词里明确“same outfit”。
4. **如果某一两张构图总是僵硬或重复**：检查是否所有场景都用了同一张 ControlNet 控制图或同一参考图姿势；让景别与动作真正变化，而不是只换背景词。
5. **如果本地显存不够**：不要在不同分辨率之间来回切换；先记录失败配置，再按 Ch 00/Ch 22 检查精度与卸载策略，或改用云端完成整组，保证 8 张条件一致。

## 加分挑战

- **表情扩展**：在 8 张之外再做 4 张同角色不同表情（平静/微笑/惊讶/疲惫），同样固定服装与风格，加入 QC。
- **多角度验证**：用同一角色生成正面、3/4 侧面、侧脸各一张，检查参考集覆盖是否足够。
- **风格与角色解耦**：做一组 2×2 对照（角色 LoRA 开/关 × 风格 LoRA 开/关），固定 seed，验证两者各自贡献。
- **指令编辑返修**：选一张背景或服装不合格的图，用 FLUX Kontext 或 Qwen-Image-Edit 做定向修改，与 inpainting 方案对比保留程度。
- **接触表**：用本地脚本或图像工具把 8 张拼成一张带图号与场景标签的 contact sheet，方便组级 QC（注意不要覆盖原图）。

## 评分表

| 项目 | 分值 | 评分标准 |
|---|---|---|
| 角色卡完整度 | 20 | 六类字段齐全、可转成提示词、负面约束明确 |
| 参考集质量 | 15 | 3–5 张、同角色、覆盖角度、来源与许可清楚 |
| 工作流可复现 | 20 | `workflow.json` 与 `params.md` 完整一致，固定项清楚 |
| 8 张一致性 | 25 | 8 张全部通过验收，身份/服装/风格达标，场景/景别/光线有变化 |
| QC 与失败记录 | 10 | 有逐张评分、失败案例、修正证据 |
| 加分项 | 10 | 至少完成一项加分挑战并记录 |

总分 100 分；身份项全部不达标的作品不得评为通过，即使画面好看。

## 自检

- [ ] 我的角色是原创的，参考图来源与许可都已记录吗？
- [ ] 角色卡里的每项固定特征都能在正向/负向提示词里找到对应吗？
- [ ] 8 张图的底模、分辨率、画风、LoRA/参考图配置和采样参数是否完全一致？
- [ ] 8 张图是否至少有两个变化维度（场景/景别/光线），且没有重复构图？
- [ ] 我是否记录了每张图的 seed，并知道同一 seed 在不同模型/平台不保证复现？
- [ ] QC 表里是否保留了失败图与修正过程，而不是只交最好看的几张？
- [ ] 如果别人拿到我的 `character-card.md`、`workflow.json` 和 `params.md`，能复现同一组图吗？

<details>
<summary>完整参考解答</summary>

下面给出一套可照抄改造的参考实现。它是模板，不是“唯一正确答案”；角色名、服装、场景可以替换，但固定项与变量分离的原则要保留。所有参数均为规划起点，未在本机实测；请用自己的环境验证并记录。

### 1. 角色卡模板（已填示例：林岚，原创）

```markdown
# 角色卡：林岚（Lin Lan，原创）

## 外貌
- 28 岁女性，鹅蛋脸，肤色偏暖白，深棕色眼睛，眉毛自然偏直。
- 齐耳黑色短发，发尾略内扣；左眉尾有一道浅色小疤。
- 身高约 168cm，体型偏瘦但肩线清晰。

## 常服
- 米色工装外套（哑光棉质，两个胸袋），深蓝色高领内搭，
  黑色直筒长裤，深棕色短靴，银色方形小耳钉。

## 气质与习惯动作
- 冷静、克制、观察力强；说话少，站姿重心略偏一侧。
- 常用动作：手插外套口袋、低头翻书、撑透明伞等车。

## 负面约束
- 不改变短发长度与发色；不戴眼镜；不加重妆；
- 不改变左眉尾的浅疤；不换掉常服配色；不出现夸张笑容。

## 参考图集
| 文件 | 角度/内容 | 光线 | 来源/许可 |
|---|---|---|---|
| refs/ref_front.png | 正面半身 | 中性柔光 | 自生成候选，模型与 seed 见 refs.md |
| refs/ref_34.png | 3/4 侧面半身 | 中性柔光 | 同上 |
| refs/ref_side.png | 侧面轮廓 | 中性柔光 | 同上 |
| refs/ref_expr.png | 平静/微笑表情 | 中性柔光 | 同上 |
| refs/ref_full.png | 全身站姿 | 中性柔光 | 同上 |

## 固定参数
- 底模：<SDXL 写实 checkpoint，填写文件名与 SHA256>
- 角色条件：<角色 LoRA 文件名> strength_model=0.8, strength_clip=0.8
  （若不用 LoRA：IPAdapter Advanced weight=0.7, start_at=0.0, end_at=0.8）
- 风格条件：风格块固定文本；风格 LoRA（若有）strength=0.5
- 采样：steps=28, cfg=5.5, sampler=dpmpp_2m, scheduler=karras, denoise=1.0
- 分辨率：768×1024；seed：20261217（8 张统一使用，逐张记录）
- 负向：different hairstyle, long hair, glasses, missing eyebrow scar,
  extra limbs, deformed hands, text, watermark, logo
```

如果使用 SD1.5 底模：分辨率改为 `512×768`，步数可用 `24`、CFG `7.0` 作为起点，其余按你的模型卡调整；同一组内保持统一。上述步数、CFG、采样器与强度都是规划起点，不是实测最优值；请先用 2 个场景做单变量测试再定稿。

### 2. 提示词模板

固定角色块（每张都放）：

```text
28-year-old woman, Lin Lan, oval face, dark brown eyes, chin-length black hair,
faint scar at the tail of left eyebrow, beige work jacket, dark blue turtleneck,
black straight trousers, dark brown ankle boots, small silver square earrings,
calm expression, same outfit, consistent facial features
```

固定风格块（每张都放）：

```text
low-saturation cinematic still, realistic photography, 35mm film grain,
soft contrast, cool teal shadows with warm practical lights,
natural skin texture, clean composition, no text, no watermark
```

场景块（按图替换，示例）：

```text
# 01 清晨便利店门口 / 中景 / 冷白荧光 + 清晨侧光
standing outside a convenience store at dawn, medium shot,
holding a paper coffee cup, cool white fluorescent store light mixed
with soft morning side light, glass door reflections, quiet street

# 05 地铁车厢 / 中景 / 冷绿顶灯
sitting inside a subway car, medium shot, hand on a vertical handrail,
looking ahead, cool green-tinted overhead lighting, metal and plastic
interior, blurred passengers in background
```

完整正向提示词 = 角色块 + 场景块 + 风格块；负向提示词 = 固定负面约束 + 场景相关的排除项（如 `crowded street` 只在需要空旷时添加，且同一场景内固定）。

### 3. 工作流结构

方案 A：LoRA 路线（有角色/风格 LoRA 时）：

```
Load Checkpoint (MODEL, CLIP, VAE)
  ├─ MODEL → Load LoRA（角色）→ Load LoRA（风格，可选）→ KSampler.model
  ├─ CLIP  → CLIP Text Encode（正向/负向）→ KSampler.positive / negative
  └─ VAE   → VAE Decode
Load Empty Latent Image (768×1024) → KSampler.latent_image
KSampler → VAE Decode → Save Image
```

方案 B：参考图路线（无 LoRA、已安装 `ComfyUI_IPAdapter_plus` 时）：

```
Load Checkpoint (MODEL, CLIP, VAE)
  ├─ MODEL → IPAdapter Unified Loader → IPAdapter Advanced → KSampler.model
  ├─ CLIP  → CLIP Text Encode（正向/负向）→ KSampler.positive / negative
  └─ VAE   → VAE Decode
Load Image（refs/ref_front.png）→ IPAdapter Advanced.image
Load Empty Latent Image → KSampler.latent_image
KSampler → VAE Decode → Save Image
```

可选结构控制：如果某个场景需要精确姿态，接入 `Load ControlNet Model` + `Apply ControlNet`（控制图来自 `Load Image`），并把 `strength`、控制图类型与版本记录到 `params.md`，8 张保持一致或只在明确标注的场景变量中使用。若使用 ControlNet，注意 `Apply ControlNet` 是接在条件分支上，不是接在 LoRA 后面。

### 4. 参数表（参考起点）

| 参数 | SDXL 路线参考 | SD1.5 路线参考 | 说明 |
|---|---|---|---|
| 分辨率 | 768×1024 | 512×768 | 整组统一，不混用 |
| steps | 28 | 24 | 可从 20–30 间测试；记录实际值 |
| CFG | 5.5 | 7.0 | 高低会改变提示词贴合与色彩；按底模调 |
| sampler / scheduler | dpmpp_2m / karras | dpmpp_2m / karras | 整组固定 |
| denoise | 1.0（文生图） | 1.0 | 若用图生图/重绘另记 |
| 角色 LoRA | 0.8 / 0.8 | 0.8 / 0.8 | 按 Ch 10 做 0.5/0.7/0.9 扫描 |
| 风格 LoRA | 0.5 / 0.5 | 0.5 / 0.5 | 观察是否压过角色 |
| IP-Adapter weight | 0.7 | 0.7 | 参考图路线起点，按 Ch 12 调 |
| seed | 20261217 | 20261217 | 统一或逐张固定，必须记录 |

表里的数值只是“从哪开始试”的规划值，不是从官方文档抄来的万能值，也没有在本机实测。请用 2 个场景做对照后确定你自己的最终参数。

### 5. QC 表模板（含示例）

| 图号 | seed | 身份 | 服装 | 风格 | 构图 | 伪影 | 结论/修正 |
|---|---|---|---|---|---|---|---|
| 01 | 20261217 | 3 | 3 | 3 | 3 | 无 | 通过 |
| 02 | 20261217 | 2 | 3 | 3 | 3 | 无 | 通过；脸部略圆，记录 |
| 03 | 20261217 | 2 | 2 | 2 | 2 | 无 | 通过；全身脸偏小，可接受 |
| 04 | 20261217 | 1 | 3 | 3 | 3 | 无 | 首轮不通过：左眉疤不明显 → 局部重绘后复核升至 3 |
| 05 | 20261217 | 3 | 3 | 3 | 3 | 手部 | 手部重绘后复核通过 |
| 06 | 20261217 | 2 | 2 | 2 | 3 | 无 | 通过；外套颜色偏浅，记录 |
| 07 | 20261217 | 2 | 3 | 3 | 3 | 无 | 通过 |
| 08 | 20261217 | 3 | 3 | 3 | 3 | 无 | 通过 |
| 组级 | - | 8/8 通过（返修后）；身份项全部 ≥2 | - | - | - | - | 首轮失败保留在原图/案例记录中 |

### 6. 常见失败与修正表

| 现象 | 可能原因 | 修正 |
|---|---|---|
| 8 张脸不一致 | 角色条件太弱、风格压过身份、seed 变化导致噪声主导 | 先固定 seed 与角色提示词；按 Ch 10/13 做角色强度扫描；必要时用脸部局部重绘 |
| 服装颜色变化 | 提示词漏写常服、场景词让模型改衣、参考图穿别的衣服 | 在每张提示词加入固定服装块；负向排除错误服装；参考图统一常服 |
| 画风变成插画/3D | 风格块不一致、风格 LoRA 过强/过弱、参考图泄漏 | 固定风格块；按 Ch 10/13 调风格强度；裁剪参考图 |
| 姿势僵硬/重复 | 参考图姿势泄漏、ControlNet 控制过强、场景动作不明确 | 裁剪参考图上半身；降 weight/ControlNet strength；让场景动作词真正变化 |
| 手部/眼睛伪影 | 分辨率不足、模型能力限制、提示词未约束 | 用局部重绘修正；必要时换 seed 并保留失败案例 |
| 局部重绘后接缝明显 | mask 太硬、`grow_mask_by` 太小、denoise 过高 | 扩大过渡区、降低 denoise、让光线描述与周围一致，再修一次 |

### 7. 复核数据与记录

把 8 张图的元数据（工作流 JSON 内嵌参数）导出或在 `params.md` 里逐项登记；至少记录：ComfyUI 版本、底模文件名与哈希、LoRA 文件名与强度、参考图文件名、ControlNet 模型（若用）、采样器、步数、CFG、分辨率、seed、正向/负向提示词、生成日期。这样即使几个月后模型更新，你也能知道当时用了什么。

</details>

## 交付前结构检查（本地可运行）

下面的纯 Python 脚本不依赖 torch 或 ComfyUI，用来检查交付目录的文件数量与命名。在临时目录放入占位文件后，本地实跑输出如下；它只检查结构，不检查图像质量，图像质量仍以 QC 表为准。

```python
from pathlib import Path
import sys

root = Path(sys.argv[1])
required = ["character-card.md", "workflow.json", "params.md",
            "experiment-log.md", "qc.md", "reflection.md"]
missing = [name for name in required if not (root / name).is_file()]
refs = sorted((root / "refs").glob("*.png")) if (root / "refs").is_dir() else []
outs = sorted((root / "outputs").glob("B_*.png")) if (root / "outputs").is_dir() else []
naming_ok = all(o.name.startswith(f"B_{i:02d}_") for i, o in enumerate(outs, 1))

print("missing required files:", missing or "none")
print("reference images:", len(refs), "(need 3-5)")
print("output images:", len(outs), "(need 8)")
print("output naming OK:", naming_ok)
print("CHECKS:", "PASS" if not missing and 3 <= len(refs) <= 5 and len(outs) == 8 and naming_ok else "FAIL")
```

本地实跑输出：

```
missing required files: none
reference images: 4 (need 3-5)
output images: 8 (need 8)
output naming OK: True
CHECKS: PASS
```

使用时把脚本保存为 `check_practice_b.py`，运行 `python3 check_practice_b.py comfyui-practice-b`。如果输出 `FAIL`，先补齐缺失文件、参考图数量或命名，再进入人工 QC；结构检查通过不代表画面达标。

→ [练习 C：风格锁与可控构图](./practice-c-style-and-composition.md)
