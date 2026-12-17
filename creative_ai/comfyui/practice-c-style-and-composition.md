# 练习 C：风格锁与可控构图

> **目标**：用 LoRA/风格参考 + ControlNet，对同一角色、同一场景生成一组受控构图，用单变量实验比较 ControlNet 强度、起止百分比与多条件配置，并提交实验表、对比图、失败案例与验收结论。

> **环境**：本练习以 ComfyUI v0.49.0（2026-12-15）与 docs.comfy.org 截至 2026-12-17 的 LoRA、ControlNet、Mixing ControlNets、Pose 两遍流程与内置节点文档为基线。编写环境没有安装 ComfyUI；所有运行效果、参数趋势与耗时均为“未在本机实测，理论预期行为”，需要你在本地或云端环境执行并记录实测结果。

## 任务目标

你要完成一个“风格锁 + 可控构图”的小型实验：

1. 固定同一角色与同一场景设定；
2. 固定风格条件（风格 LoRA 和/或风格参考图 + 固定风格块）；
3. 准备至少两张控制图（OpenPose 与 Depth，或 Pose 与 Canny 等），并保证控制图与画幅比例一致；
4. 生成 6 张受控构图对比图：
   - A 组 3 张：单 Depth ControlNet，强度不同（`0.35 / 0.65 / 1.0`）；
   - B 组 3 张：双 ControlNet（OpenPose + Depth），固定两个强度，只改 `end_percent`（`0.5 / 0.75 / 1.0`）；
5. 填写实验表，标出每张图唯一变化的变量；
6. 至少记录 2 个失败案例（例如控制过强、预处理不匹配、起止窗口错误、角色被风格压过等），并给出修正方案；
7. 给出验收结论：哪组参数在结构遵循、自然度、角色一致性与风格一致性之间最平衡。

核心不是“选出最好看的一张”，而是**证明差异来自哪个变量**。同一系列内，seed、提示词、底模、LoRA、风格条件、分辨率、采样参数都要保持一致；跨系列比较时要在记录里说明两个系列的条件差异，不能把跨系列差异当成单变量结论。

## 前置知识

- [Ch 04 扩散与采样参数](./04-diffusion-and-sampling-parameters.md)：理解 `KSampler` 的 seed、steps、CFG、sampler，以及 denoise 的含义。
- [Ch 10 LoRA](./10-lora-and-style-weights.md)：会加载角色/风格 LoRA，理解 `strength_model`、`strength_clip` 与叠加。
- [Ch 11 ControlNet](./11-controlnet.md)：理解预处理器、ControlNet 模型、`Apply ControlNet` 的 `strength`、`start_percent`、`end_percent`，以及多 ControlNet 链式连接。
- [Ch 12 参考图条件](./12-ip-adapter-and-reference-conditioning.md)：理解风格参考图/参考条件的作用与权重（本练习可选）。
- [Ch 13 角色与风格一致性](./13-character-and-style-consistency.md)：理解角色卡、风格锁、单变量测试与 QC 清单。
- [练习 B](./practice-b-character-card.md)：建议先完成或复用其角色卡与固定参数；本练习可以沿用同一角色。

## 交付清单

放在自建目录（例如 `comfyui-practice-c/`）：

| 文件/目录 | 内容 | 验收要点 |
|---|---|---|
| `controls/` | 至少两张控制图（`pose.png`、`depth.png` 或等价物）+ 预处理说明 | 类型正确、分辨率/比例与画布一致 |
| `outputs/` | 6 张对比图，命名 `C_A1_...png` 到 `C_B3_...png` | 每组命名清楚，参数可追溯 |
| `workflow.json` | 最终 ControlNet 工作流 JSON（至少包含双 ControlNet 版本） | 可导入，控制图与模型路径可检查 |
| `experiment-table.md` 或 `.csv` | 6 行实验表（含 seed、strength、start/end、结论） | 每行只有一个变量相对同组基线变化 |
| `params.md` | 底模、LoRA、ControlNet 模型、采样参数、分辨率、seed、提示词 | 与图元数据一致 |
| `failure-cases.md` | 至少 2 个失败案例：现象、原因、修正、证据 | 保留失败图或截图，不编造 |
| `qc.md` | 逐张评分 + 组间对比 + 最终建议 | 有验收标准与结论 |
| `reflection.md` | 200–400 字复盘 | 有具体参数与观察支撑 |

## 精确规格

### 固定角色与场景

- **角色**：原创角色（可以复用练习 B 的“林岚”，也可以另设原创角色）。固定外貌、常服、标志性特征与负面约束。
- **场景**：同一场景贯穿 6 张图。建议“雨夜旧书店橱窗前”：角色撑透明伞站在橱窗边，背景有暖黄灯光与湿润路面反光，中景，冷青环境光 + 暖色橱窗光。
- **风格块**：固定“低饱和电影剧照写实质感，35mm 胶片颗粒，柔和对比，冷青阴影 + 暖橙实用光”，6 张复用同一段风格描述；如果使用风格 LoRA 或风格参考图，固定其文件名与强度。
- **固定项**：底模、分辨率、LoRA 栈与强度、风格参考配置、采样器、步数、CFG、seed、正向/负向提示词、ControlNet 模型文件与画幅比例。只有实验变量允许变化。

### 画幅与控制图

- 推荐 SDXL 路线：**768×1024**；SD1.5 路线：**512×768**。6 张与两张控制图保持相同宽高比；不要在组内混用分辨率。
- 控制图要求：
  - `pose.png`：OpenPose 骨架图（身体姿态清晰，主体居中或按构图放在左侧）；
  - `depth.png`：深度图（越亮越近、越暗越远，主体与橱窗前后的空间关系清楚）；
  - 两张图的主体位置、比例、朝向要一致，否则双 ControlNet 会收到矛盾信号；
  - 控制图与画布同宽高比；如果预处理输出尺寸不同，先按比例裁切/缩放到目标画幅，再接入 `Load Image`。
- 预处理器来源：Comfy Core 不包含所有预处理器，可使用 `ComfyUI ControlNet aux` 或 `ComfyUI-Advanced-ControlNet` 等节点包，或使用官方示例里的预处理图；在 `controls/README.md` 写明你使用的工具与参数。具体节点名称以你当前安装版本为准。

### 两组实验矩阵（6 张）

**A 组：单 Depth ControlNet，强度扫描（3 张）**

| 图号 | Depth strength | start_percent | end_percent | 其他 |
|---|---|---|---|---|
| A1 | 0.35 | 0.0 | 0.8 | 固定 seed、提示词、LoRA、风格条件 |
| A2 | 0.65 | 0.0 | 0.8 | 只改 Depth strength |
| A3 | 1.00 | 0.0 | 0.8 | 只改 Depth strength |

**B 组：双 ControlNet（OpenPose + Depth），起止窗口扫描（3 张）**

| 图号 | Pose strength | Depth strength | start_percent | end_percent | 其他 |
|---|---|---|---|---|---|
| B1 | 0.60 | 0.50 | 0.0 | 0.50 | 固定 seed、提示词、LoRA、风格条件 |
| B2 | 0.60 | 0.50 | 0.0 | 0.75 | 只改 end_percent |
| B3 | 0.60 | 0.50 | 0.0 | 1.00 | 只改 end_percent |

说明：

- A 组内部只有 `Depth strength` 变化；B 组内部只有 `end_percent` 变化。A 组与 B 组之间同时改变了 ControlNet 数量与控制参数，因此**不能把 A1 与 B1 的差异当成单变量结论**；两组各自独立分析。
- 两个系列的 seed 使用同一个固定值（例如 `20261218`），但跨系列比较时仍需注明条件差异；如果 B 组使用不同 seed，必须在表里写明，且组内保持相同。
- 如果 B 组中 `end_percent=0.50` 导致结构明显丢失，这是有效实验观测，不是“失败要删掉”；把它写进失败案例或结论。
- 推荐在正式实验前跑一张**无 ControlNet 基线**（不计入 6 张），用来确认提示词与风格本身能生成接近的目标场景。

### 可选：风格参考与 LoRA 配置

- 风格 LoRA（如有）：固定在 `strength_model=0.6 / strength_clip=0.6` 作为起点，先用 2 张图测试是否压过角色，再定稿。
- 角色 LoRA（如有）：固定 `0.8 / 0.8` 作为起点；无 LoRA 时可用固定角色卡提示词 + 参考图条件（若已安装 IPAdapter），但必须 6 张一致。
- 风格参考图（如有）：若使用 IP-Adapter 的参考图模式，固定参考图、`weight`、`start_at`/`end_at`，不要在不同图之间改 weight；否则“风格锁”就被破坏，无法归因 ControlNet 的效果。
- 不使用任何 LoRA/参考图也可以完成本练习：固定提示词中的角色块与风格块，靠 ControlNet 与 seed 做对照；结论同样有效。

## 验收表与边界测试

### 逐张验收表

每张图按 `0–3` 分评分（3 = 完全符合，2 = 轻微偏差可接受，1 = 明显偏差，0 = 不可用）：

| 维度 | 检查内容 | 通过标准 |
|---|---|---|
| 结构遵循 | 姿态、主体位置、前后空间关系是否贴近控制图 | 与同组控制图对照，A3/B3 应比 A1/B1 更贴结构（理论预期，需实测） |
| 风格一致 | 低饱和、胶片颗粒、冷青阴影 + 暖色实用光是否稳定 | 6 张之间无画风突变；≥2 分 |
| 角色一致 | 脸型、发型、眉疤、服装配色是否保持 | 6 张身份项 ≥2 分；明显换脸需返修 |
| 自然度 | 画面是否僵硬、材质是否可信、构图是否合理 | ≥2 分；过强控制导致僵硬需记录 |
| 伪影 | 手部、四肢、眼睛、文字、水印、重复主体 | 无明显伪影 |
| 实验完整性 | 同组内只有一个变量变化，参数记录完整 | 必须满足，否则该组结论无效 |

最终必须满足：6 张图全部有评分；同组内参数记录与图一致；至少提交 2 个失败案例；能明确回答“A 组最佳强度”和“B 组最佳 end_percent”，并说明依据。

### 边界与非法输入

以下情况视为实验无效或需要重做：

1. 同组内同时改变两个以上参数（例如强度、seed、提示词一起改）；
2. 同组内更换底模、分辨率、LoRA 强度或风格条件；
3. 控制图与控制模型类型不匹配（例如把深度图喂给 OpenPose ControlNet）；
4. 控制图与画布宽高比不一致且未记录处理方式；
5. 双 ControlNet 的两张控制图主体位置/姿态相互矛盾；
6. 少于 6 张对比图，或缺少至少 2 个失败案例；
7. 删除不利结果，只保留“最好看”的图；
8. 未记录 ControlNet 模型文件名、`start_percent`/`end_percent`、seed 或采样参数；
9. 使用未授权真人照片或版权角色作为参考/控制素材；
10. 把理论预期（例如“强度越高越贴结构”）写成自己实测的结论，而没有实际对比图与参数记录。

## 分段实现建议

### 第 1 步：准备控制图

先确定角色与场景（可直接复用练习 B）。准备一张构图草图或参考姿态，再用预处理器或绘制方式得到 `pose.png` 与 `depth.png`。检查：

- 两张图主体位置、比例、朝向一致；
- 画幅比例与目标分辨率一致（例如 3:4）；
- 控制图类型与你要加载的 ControlNet 模型匹配；
- 把两张控制图并排保存到 `controls/`，并写 `controls/README.md` 记录预处理器、参数与来源。

如果暂时没有深度预处理器，可以用官方示例的预处理图做学习，或先只做 A 组单条件练习，再补 B 组；但最终提交必须满足“两组 6 张”的规格。

### 第 2 步：搭固定工作流并跑基线

搭两条分支：

- 模型分支：`Load Checkpoint → Load LoRA（角色/风格，若有）→ KSampler.model`；
- 条件分支：`CLIP Text Encode` → `Apply ControlNet（一个或两个）` → `KSampler.positive/negative`。

先不接 ControlNet 跑一张基线，确认提示词、角色卡与风格条件能生成合理画面；再接入单个 Depth ControlNet 跑一张测试，确认控制图确实影响构图。保存 `workflow.json` 与 `params.md`。

### 第 3 步：跑 A 组单条件强度扫描

固定 seed、提示词、LoRA、风格条件、`start_percent=0.0`、`end_percent=0.8`，只改 Depth `strength` 为 `0.35 / 0.65 / 1.0` 生成 A1–A3。每次生成后记录参数与观察：结构是否更贴控制图？有没有僵硬、颜色偏移、角色特征丢失？不要中途换 seed 或改 prompts。

### 第 4 步：跑 B 组双条件起止窗口扫描

在条件分支上再串一个 `Apply ControlNet`：先 Pose 后 Depth（或按你的工作流顺序，但组内固定）。把两个 `strength` 固定为 `0.6` 与 `0.5`，`start_percent=0.0`，只改 `end_percent` 为 `0.5 / 0.75 / 1.0` 生成 B1–B3。确认两个 `Apply ControlNet` 的 `positive` 与 `negative` 都正确串联：第一个节点的两个输出分别接第二个节点的两个输入，第二个节点再接到 `KSampler`。

### 第 5 步：对比、记录失败与验收

把 A 组三张、B 组三张分别拼成对比图（保持原始文件不覆盖），按 QC 表评分；同时整理至少两个失败案例（可以是本轮出现的，也可以是你按边界测试故意跑出的，如“深度图配 OpenPose 模型”“end_percent=0.5 结构丢失”），写清现象、原因、修正和证据文件。最后写 `reflection.md`，给出你推荐的单条件强度与双条件窗口。

## 为什么这样分组：单变量逻辑与理论预期

A 组与 B 组各自回答一个不同的问题，组内只允许一个变量变化：

| 组别 | 唯一变量 | 固定条件 | 想回答的问题 | 理论预期（必须由你的图验证） |
|---|---|---|---|---|
| A | Depth `strength` | seed、提示词、LoRA、风格块、start=0.0、end=0.8 | 多强的深度控制能兼顾结构贴合与自然度？ | 强度升高，结构更贴控制图，但可能更僵硬、材质自由度下降 |
| B | `end_percent` | seed、提示词、LoRA、风格块、Pose=0.6、Depth=0.5、start=0.0 | 控制窗口延伸到多晚，才能避免后期结构漂移？ | `end_percent` 太小，后期自由重建导致结构漂移；接近 1.0 结构更稳，但可能更紧 |

重要：A 组与 B 组之间同时改变了控制条件数量与参数，所以“A2 比 B2 好”不是单变量结论，只能作为探索线索。不要把两组的差异写成“强度导致的”，除非你另开一组只改强度的对照。趋势描述属于“未在本机实测，理论预期行为”，实际结果取决于底模、ControlNet 模型、控制图质量与提示词。

## 失败案例记录模板

至少提交 2 个失败案例。每个案例用下面的结构，避免写成“效果不好所以换了个参数”：

```markdown
## 失败案例 1：<短标题>

- 图号/文件：<保留失败图或截图路径>
- 现象：<画面具体哪里不对：结构、脸、颜色、伪影、僵硬……>
- 配置：<模型、ControlNet、strength、start/end、seed、提示词要点>
- 排查：<先检查了什么，排除了什么>
- 原因：<最终判断的原因，不确定就标注“疑似”>
- 修正：<改了哪个单一变量，结果如何>
- 可复现性：<再次运行是否仍出现；是否与环境/节点版本有关>
```

示例标题可以是“B1 后期结构丢失”“深度图配 OpenPose 模型导致控制无效”“A3 强度过高导致材质僵硬”“控制图比例与画布不一致导致主体拉伸”。不要编造不存在的失败图；如果你本轮没有出现这些现象，可以按边界测试主动做一次错误对照，保留真实结果。

## 卡点提示

1. **如果 ControlNet 看起来完全没效果**：先打开 `Apply ControlNet` 的 `image` 输入预览，确认控制图类型正确、不是原图；再检查 `strength`、正负条件是否都接入 `KSampler`、控制图比例是否与画布一致。
2. **如果画面僵硬、颜色怪异**：不要急着换模型。先降 `strength` 或缩短生效窗口，检查控制图是否细节过密；A 组的高强度图出现僵硬本身就是有价值的实验观测。
3. **如果结构在后期跑掉**：看 `end_percent` 是否太小；B 组的 `end_percent=0.5` 可能让后期自由重建，先确认这是不是原因，再对比 B2/B3。
4. **如果人脸或服装在 A 组里变化**：检查控制图是否同时约束了不该约束的细节，或角色条件是否太弱；风格条件与角色条件的竞争按 Ch 13 的单变量方法排查。
5. **如果双 ControlNet 互相冲突**：检查 Pose 与 Depth 控制图是否对齐同一主体；先只开 Pose 或只开 Depth 各跑一张，确认每个条件单独有效，再组合。

## 加分挑战

- **start_percent 扫描**：固定 A 组最佳强度与 `end_percent`，只改 `start_percent`（如 `0.0 / 0.2 / 0.4`），观察早期构图是否丢失。
- **双 ControlNet 权重平衡矩阵**：固定 `end_percent`，做 Pose/Depth 强度组合（如 `0.8/0.4`、`0.6/0.6`、`0.4/0.8`），比较结构侧重。
- **denoise 扫描（图生图 + ControlNet）**：用一张底图做 img2img，接 ControlNet，固定 seed，只改 denoise（例如 `0.55 / 0.70 / 0.85`），观察保留原图与重画程度。参考 [Ch 07 图生图与重绘强度](./07-image-to-image-and-denoise.md)。
- **T2I-Adapter 对照**：用同样控制图对比 T2I-Adapter 与 ControlNet 的构图贴合与自然度（官方教程说明 T2I-Adapter 参数更少、通常更快，但控制精度依场景而变）。
- **批处理**：把 6 组参数写成脚本或用 API 批量提交（Ch 24 会讲 API 格式），比较手动与批量的一致性和耗时。

## 评分表

| 项目 | 分值 | 评分标准 |
|---|---|---|
| 控制图质量 | 15 | 两张控制图类型正确、对齐、比例一致、有说明 |
| 工作流正确性 | 20 | 单/双 ControlNet 接线正确，正负条件完整，JSON 可导入 |
| 单变量实验设计 | 25 | A/B 两组各自只有一个变量变化，参数记录完整 |
| 对比图与实验表 | 15 | 6 张齐全、命名清楚、表格与图像一致 |
| 失败案例 | 15 | 至少 2 个，现象/原因/修正/证据清楚 |
| 结论与复盘 | 10 | 结论有数据支撑，不把理论预期写成实测结果 |
| 加分项 | 10 | 至少完成一项加分挑战并记录 |

总分 100 分；同组内出现多变量变化且未说明的，实验设计项不得分。

## 自检

- [ ] 我是否能指出每张图相对同组基线唯一变化的变量？
- [ ] A 组与 B 组之间是否存在多个条件差异？我是否避免了把跨组差异当单变量结论？
- [ ] 两张控制图的类型、比例、主体位置是否一致？我是否核对过控制图预览？
- [ ] 双 `Apply ControlNet` 的 `positive` 与 `negative` 是否都按链式顺序接好了？
- [ ] 我是否固定了 seed、提示词、LoRA、风格条件、分辨率与采样参数？
- [ ] 我是否保留了至少 2 个失败案例，并写清现象、原因与修正？
- [ ] 我能否根据对比图说明 ControlNet 强度与起止窗口对结构/自然度的影响，而不是只凭印象？
- [ ] 如果换到另一张显卡或升级 ComfyUI，我知道哪些记录能帮助我重新验收吗？

<details>
<summary>完整参考解答</summary>

下面给出一套可直接改造的参考实现。角色可沿用练习 B 的“林岚”，场景固定为“雨夜旧书店橱窗前”。所有参数为规划起点，未在本机实测；趋势描述属于理论预期，必须由你的对比图验证。

### 1. 节点链（单 ControlNet 与双 ControlNet）

**单 Depth（A 组）：**

```
Load Checkpoint (MODEL, CLIP, VAE)
  ├─ MODEL → Load LoRA（角色）→ Load LoRA（风格，可选）→ KSampler.model
  ├─ CLIP  → CLIP Text Encode（正向/负向）
  │            → Apply ControlNet（Depth）
  │                 ├─ positive / negative → KSampler.positive / negative
  │                 ├─ control_net ← Load ControlNet Model（Depth 模型）
  │                 └─ image ← Load Image（controls/depth.png）
  └─ VAE → VAE Decode
Load Empty Latent Image（768×1024 或 512×768）→ KSampler.latent_image
KSampler → VAE Decode → Save Image
```

**双 ControlNet（B 组）：**

```
positive / negative（CLIP Text Encode）
        │
        ▼
Apply ControlNet #1（Pose）
  ├─ control_net ← Load ControlNet Model（OpenPose 模型）
  ├─ image ← Load Image（controls/pose.png）
  ├─ strength = 0.60，start_percent = 0.0，end_percent = 0.5 / 0.75 / 1.0
  └─ positive / negative
        │
        ▼
Apply ControlNet #2（Depth）
  ├─ control_net ← Load ControlNet Model（Depth 模型）
  ├─ image ← Load Image（controls/depth.png）
  ├─ strength = 0.50，start_percent = 0.0，end_percent 与 #1 相同
  └─ positive / negative → KSampler.positive / negative
```

要点：两个 `Apply ControlNet` 各自的 `positive` 与 `negative` 都要串联；Pose 与 Depth 的控制图必须对齐同一主体；两个 ControlNet 模型都要与底模家族匹配（SD1.5 用 SD1.5 权重，SDXL 用 SDXL 兼容权重，Flux/Qwen 走各自官方接法）。

### 2. 固定参数表（参考起点）

| 参数 | 值 | 说明 |
|---|---|---|
| 底模 | `<与 LoRA/ControlNet 匹配的 SDXL 或 SD1.5 checkpoint>` | 整组固定，记录文件名与哈希 |
| 分辨率 | SDXL：768×1024；SD1.5：512×768 | 控制图同比例 |
| 角色条件 | 角色 LoRA `0.8 / 0.8`，或固定角色提示词 + IPAdapter `0.7` | 6 张不变 |
| 风格条件 | 风格 LoRA `0.6 / 0.6`，或固定风格参考 + 固定风格块 | 6 张不变 |
| 采样 | steps=28（SDXL）/24（SD1.5），CFG=5.5（SDXL）/7.0（SD1.5），dpmpp_2m + karras，denoise=1.0 | 整组固定 |
| seed | 20261218 | 组内固定；如改 seed 需记录 |
| 正向提示词 | 林岚角色块 + 雨夜旧书店橱窗场景块 + 固定风格块 | 完整文本写入 params.md |
| 负向提示词 | different hairstyle, glasses, missing eyebrow scar, extra limbs, deformed hands, text, watermark, logo | 整组固定 |
| A 组变量 | Depth strength = 0.35 / 0.65 / 1.0；start=0.0，end=0.8 | 仅 strength 变化 |
| B 组变量 | Pose=0.60，Depth=0.50；start=0.0，end=0.5 / 0.75 / 1.0 | 仅 end_percent 变化 |
| 模型目录 | ControlNet 权重放 `models/controlnet/`；LoRA 放 `models/loras/`；控制图放 `inputs/` | 以你的环境为准 |

参数解释：`steps`、`CFG` 是常用起点范围，不是官方针对本场景给出的最优值；`0.35/0.65/1.0` 与 `0.5/0.75/1.0` 覆盖“弱—中—强”与“短—中—全程”窗口，便于观察趋势。所有值都要通过自己的对比图重新评估。

### 3. 提示词模板

```text
[角色块]
28-year-old woman, Lin Lan, oval face, dark brown eyes, chin-length black hair,
faint scar at the tail of left eyebrow, beige work jacket, dark blue turtleneck,
black straight trousers, dark brown ankle boots, small silver square earrings,
calm expression, same outfit

[场景块]
standing in front of an old bookstore window on a rainy night, holding a
transparent umbrella, medium shot, wet pavement reflections, warm yellow
window light mixed with cool teal street light, bookstore shelves visible

[风格块]
low-saturation cinematic still, realistic photography, 35mm film grain,
soft contrast, cool teal shadows with warm practical lights,
natural skin texture, clean composition, no text, no watermark
```

6 张图只换控制参数，不改这三段文本。若你想测试风格强度对身份的影响，另开一个单变量实验，不要混进 A/B 组。

### 4. 实验表模板

| 图号 | Depth strength | Pose strength | start_percent | end_percent | seed | 结构遵循 | 自然度 | 角色 | 风格 | 伪影 | 结论 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 0.35 | - | 0.0 | 0.8 | 20261218 | 1 | 3 | 3 | 3 | 无 | 结构偏弱，背景更自由 |
| A2 | 0.65 | - | 0.0 | 0.8 | 20261218 | 2 | 3 | 3 | 2 | 无 | 平衡候选 |
| A3 | 1.00 | - | 0.0 | 0.8 | 20261218 | 3 | 2 | 3 | 2 | 无 | 结构最稳，略僵 |
| B1 | 0.50 | 0.60 | 0.0 | 0.50 | 20261218 | 1 | 2 | 2 | 2 | 无 | 后期结构漂移，失败案例 |
| B2 | 0.50 | 0.60 | 0.0 | 0.75 | 20261218 | 2 | 3 | 3 | 3 | 无 | 平衡候选 |
| B3 | 0.50 | 0.60 | 0.0 | 1.00 | 20261218 | 3 | 2 | 3 | 3 | 无 | 结构最贴，细节略紧 |

以上分数与结论是**示例格式**，不是实测结果；你必须在自己的图上打分，并把失败图保留在 `failure-cases.md` 里。

### 5. 验收标准（具体化）

- A 组：三张同 seed、同提示词、同 LoRA、同分辨率；除 `Depth strength` 外无差异；能指出最佳强度并说明结构/自然度的取舍。
- B 组：三张同 seed、同提示词、同 LoRA、同分辨率；除 `end_percent` 外无差异；两个 `Apply ControlNet` 的强度与模型、控制图在组内固定；能指出 `end_percent` 过小造成的具体现象。
- 失败案例：至少 2 个，每个都有“现象 → 原因 → 修正 → 证据文件”；例如 B1 后期结构漂移、把深度图配给 OpenPose 模型导致控制失效、或 A3 过强导致僵硬。
- 结论：明确写出推荐的单条件强度与双条件窗口，并说明它只适用于当前底模/控制图/风格配置，换模型需重新验证。

### 6. 排错表

| 现象 | 可能原因 | 修正 |
|---|---|---|
| ControlNet 完全无效果 | 控制图类型错、strength=0、条件未接入 KSampler、节点被绕过 | 检查控制图预览与连线；先用单 ControlNet 验证 |
| 结构贴合但画面僵硬/发灰 | 强度过高、控制图过密、窗口全程锁死 | 降 strength、简化控制图、缩短 end_percent |
| 早期像、后期结构丢失 | end_percent 太小，后期自由重建 | 提高 end_percent，先回到 1.0 做对照 |
| 双 ControlNet 一边压过另一边 | 两个强度差距大、控制图不一致、区域冲突 | 强度设接近，对齐控制图主体，逐步单开验证 |
| 角色换脸或服装变化 | 角色条件太弱、风格条件过强、控制图影响了不该约束的区域 | 按 Ch 10/13 做单变量测试；降低风格强度；必要时局部重绘 |
| 控制图与画布比例不一致 | 预处理输出宽高比不同、未裁切 | 预处理后按目标比例裁切/缩放，更新后重跑整组 |
| 加载报错或输出乱码 | ControlNet 与底模不匹配、模型文件损坏 | 核对家族与模型卡；校验文件哈希；换匹配权重 |
| 显存不足或运行很慢 | 分辨率高、双 ControlNet、8GB 显存限制 | 降低分辨率并整组重跑，或使用云端；记录实测峰值，不套用固定数字 |
| 修改后无法复现 | 改过提示词/seed/LoRA/控制图却没记录 | 每次只改一个变量；保存 workflow.json、params.md 与失败图 |

### 7. 结论模板

```markdown
# 练习 C 结论

- 推荐单条件强度：<值>，理由：<结构遵循 vs 自然度的观察>。
- 推荐双条件窗口：Pose=<值>，Depth=<值>，start=<值>，end=<值>，
  理由：<与 B1/B3 的对比>。
- 主要失败模式：<...>；修正方式：<...>。
- 适用范围：本结论基于 <底模/ControlNet/LoRA/控制图>，换模型或换控制图后需重新测试。
- 未实测声明：本记录中的趋势与参数为本人环境实测/或按官方教程规划，<明确区分>。
```

</details>

## 交付前结构检查（本地可运行）

下面的纯 Python 脚本检查交付目录的文件数量、命名顺序、控制图数量与记录文件是否存在。它不依赖 torch 或 ComfyUI；在临时目录放入占位文件后本地实跑，输出如下。它只检查结构，不检查图像质量或实验表内容。

```python
from pathlib import Path
import sys

root = Path(sys.argv[1])
expected = ["C_A1", "C_A2", "C_A3", "C_B1", "C_B2", "C_B3"]
outs = sorted((root / "outputs").glob("C_*.png")) if (root / "outputs").is_dir() else []
names_ok = len(outs) == len(expected) and all(o.name.startswith(e) for o, e in zip(outs, expected))
controls = [p for p in (root / "controls").glob("*")
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}] if (root / "controls").is_dir() else []
exp_ok = any((root / n).is_file() for n in ("experiment-table.md", "experiment-table.csv"))
fail_ok = (root / "failure-cases.md").is_file()

print("output images:", len(outs), "(need 6: C_A1..C_B3)")
print("naming/order OK:", names_ok)
print("control maps:", len(controls), "(need at least 2)")
print("experiment table:", exp_ok)
print("failure cases file:", fail_ok)
print("CHECKS:", "PASS" if names_ok and len(controls) >= 2 and exp_ok and fail_ok else "FAIL")
```

本地实跑输出：

```
output images: 6 (need 6: C_A1..C_B3)
naming/order OK: True
control maps: 2 (need at least 2)
experiment table: True
failure cases file: True
CHECKS: PASS
```

使用时保存为 `check_practice_c.py`，运行 `python3 check_practice_c.py comfyui-practice-c`。结构检查通过后，再核对 `experiment-table.md` 是否每一行确实只有一个变量变化；这一步脚本无法替你判断。

→ [Ch 14 视频生成机制与显存预算：帧数、分辨率、时序潜变量](./14-video-mechanics-and-vram-budget.md)
