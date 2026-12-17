# AI 视觉内容生产：图片 → 视频 → 剪辑

> 给想用 AI 完成一条完整短片的创作者：不追求“抽卡出奇迹”，而是建立一条可控、可复用、可复盘的生产流水线。

这门课沿着“图片 → 视频 → 剪辑”推进。每个阶段都要求你交出能被下一阶段消费的素材：角色卡与场景图喂给图生视频，分镜与镜头片段喂给剪辑，最终交付一条 30–60 秒、带声音与字幕、有明确节奏的完整成片。工具会变，但“判断力 + 素材链 + 版本管理”不会过时。

---

## 为什么学这个？

- **从“碰运气”到“可控复现”**：只会写一句提示词，结果好坏靠运气；会拆变量、锁角色、控构图，才能稳定产出想要的效果。
- **工具不是目标，成片才是**：单张图、单段视频都不算完成品。真实工作流需要分镜、镜头衔接、声音、字幕和节奏。
- **AI 素材有天然瑕疵**：闪烁、换脸、动作跳变、口型不准。剪辑不是最后一步拼接，而是重新赋予叙事、掩盖缺陷、控制情绪的核心能力。
- **建立可迁移的生产系统**：角色卡、提示词模板、分镜表、命名规范、版本记录、质检清单，换工具后仍然能用。

## 先修知识

- 会用浏览器、文件管理器和一款剪辑软件的基本界面（会拖入素材、切开、导出即可）。
- 不需要编程基础；ComfyUI 与本地部署是可选进阶路线。
- 不需要绘画或摄影专业背景；Ch 03 会补足构图、景别、光线、色彩的最低限度视觉语言。
- 建议自备：一台能上网的电脑、耳机、一个稳定的素材文件夹，以及愿意做“对比实验”的耐心。

## 课程地图

### Part 0 — 基本功：可控性与素材链（Ch 00–03）
- [Ch 00 环境、工具与素材系统](./00-environment-and-asset-system.md)
- [Ch 01 可控性模型：从抽卡到生产流水线](./01-controllability-model.md)
- [Ch 02 提示词架构：结构化描述与单变量实验](./02-prompt-architecture.md)
- [Ch 03 视觉语言：景别、构图、光线、色彩与镜头](./03-visual-grammar.md)

### Part 1 — 图片生成（Ch 04–09）
- [Ch 04 图片生成机制：扩散、潜空间与关键参数](./04-image-generation-mechanics.md)
- [Ch 05 图片工具选型：云端、WebUI 与 ComfyUI](./05-image-tools.md)
- [Ch 06 提示词迭代实验：一次只改一个变量](./06-prompt-iteration-lab.md)
- [Ch 07 角色一致性：角色卡、参考图、LoRA 与身份适配器](./07-character-consistency.md)
- [Ch 08 风格一致性：风格参考、LoRA 与视觉规范](./08-style-consistency.md)
- [Ch 09 可控构图与图片质检：重绘、扩图、ControlNet 与验收](./09-controlled-composition-and-qc.md)
- [练习 A：角色卡 + 8 张同角色场景图](./practice-a-character-card.md)

### Part 2 — 视频创作（Ch 10–14）
- [Ch 10 图生视频基础：起始帧、运动提示与镜头时长](./10-image-to-video-fundamentals.md)
- [Ch 11 视频生成机制：时序一致性、闪烁与身份漂移](./11-video-generation-mechanics.md)
- [Ch 12 分镜与镜头设计：把 60 秒拆成可生成的镜头](./12-storyboard-and-shot-design.md)
- [Ch 13 从静帧到运动：运镜、动作、首尾帧与变体重试](./13-from-stills-to-motion.md)
- [Ch 14 视频工具链与系列一致性：云端、本地与固定节点](./14-video-toolchain-and-series-consistency.md)
- [练习 B：30–60 秒无声短片（6–10 个镜头）](./practice-b-silent-short.md)

### Part 3 — 剪辑与成片（Ch 15–20）
- [Ch 15 剪辑语法：连续性、匹配剪辑与 J/L Cut](./15-editing-grammar.md)
- [Ch 16 粗剪：先让故事成立，再让画面好看](./16-rough-cut.md)
- [Ch 17 节奏：呼吸式结构、镜头时长与情绪曲线](./17-rhythm-and-breathing.md)
- [Ch 18 声音、配音与配乐：让画面“可信”的另一半](./18-sound-voice-and-music.md)
- [Ch 19 字幕与 AI 辅助剪辑：效率杠杆与人工质检](./19-subtitles-and-ai-editing.md)
- [Ch 20 瑕疵救援、调色与交付：把不完美剪成完成品](./20-rescue-finishing-and-delivery.md)
- [练习 C：节奏与声音重剪](./practice-c-rhythm-and-sound.md)
- [练习 D：AI 瑕疵救援剪辑](./practice-d-artifact-rescue.md)

### Part 4 — 发布、系统与责任（Ch 21–23）
- [Ch 21 发布与反馈循环：画幅、钩子、封面与数据复盘](./21-publishing-and-feedback.md)
- [Ch 22 可复用生产系统：模板、资产库、成本与协作](./22-reusable-production-pipeline.md)
- [Ch 23 版权、肖像、披露与负责任创作](./23-rights-and-responsible-creation.md)

### Final Project
- [Final Project：30–60 秒完整 AI 短片](./final-project-ai-short-film.md)

---

## 学习方式建议

1. **交付物驱动**：每完成一个 Part，必须产出一个可播放、可检查的资产，而不是只记笔记。
2. **单变量实验**：一次只改一个因素（镜头、光位、色调、运动幅度），把结果和判断写进实验记录。
3. **保存 v1 / v2 / v3**：每个作品至少保留三个版本，标注“改了什么、为什么改、效果如何”。这份记录就是判断力的成长轨迹。
4. **先做短，再做精**：单镜头控制在 3–8 秒起步，单条成片控制在 30–60 秒；先跑通闭环，再追求复杂度。
5. **遇到瑕疵先想“怎么藏”**：切反应镜头、插空镜、缩短镜头、用声音转移注意力，往往比反复抽卡更接近真实工作流。

## 建议工具组合

| 环节 | 零门槛云端路线 | 本地可控路线 | 进阶工作流 |
|---|---|---|---|
| 图片 | 即梦 / 豆包 | Stable Diffusion WebUI / Forge | ComfyUI |
| 视频 | 即梦 / 可灵 | ComfyUI + 本地视频模型（如 Wan 系列） | 云端主管线 + 本地补镜 |
| 剪辑 | 剪映 | 剪映专业版 / DaVinci Resolve | Premiere Pro + AI 辅助 |

工具不是课程主角。具体版本、价格、地区可用性和模型名称会变化，章节里会明确区分**稳定原理**与**会过期的产品细节**。

## 精选资料库

### 必读基础

- **[High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)** — Rombach et al., CVPR 2022
  - 潜空间扩散的奠基论文；理解“为什么在压缩后的 latent 上生成”以及文本条件如何进入去噪过程。
- **[Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)** — Ho & Salimans, 2022
  - 解释 CFG（guidance scale）为什么会同时影响提示词贴合度和画面多样性。
- **[Video Diffusion Models](https://arxiv.org/abs/2204.03458)** — Ho et al., 2022
  - 视频扩散的基础框架；理解时间维度如何进入模型、为什么会出现闪烁和时序不一致。
- **《In the Blink of an Eye》** — Walter Murch
  - 剪辑不是“把镜头接起来”，而是情绪与思维的排序；读前半本即可建立正确的剪辑观。

### 官方文档与工具入口

- **[ComfyUI 官方仓库](https://github.com/comfyanonymous/ComfyUI)** 与 **[ComfyUI 官网](https://www.comfy.org/)**
  - 节点式工作流的事实标准；重点是读懂节点图、模型加载与可复用模板。
- **[ControlNet 官方仓库](https://github.com/lllyasviel/ControlNet)**
  - 构图控制的代表工作；Canny、Depth、Pose、Lineart 等条件图如何约束生成。
- **[IP-Adapter 官方仓库](https://github.com/tencent-ailab/IP-Adapter)**
  - 参考图条件注入；理解 IP-Adapter 与 IP-Adapter-FaceID 的区别和适用边界。
- **[Stable Diffusion WebUI Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge)**
  - 比原始 WebUI 更适合现代显卡与显存受限环境的本地入门路线。
- **[即梦](https://jimeng.jianying.com/)**、**[可灵](https://klingai.com/)**、**[剪映](https://www.capcut.cn/)**
  - 中文云端创作与剪辑入口；产品功能与额度会变化，以官方页面为准。

### 推荐论文与延伸

- **[ControlNet: Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543)** — Zhang et al., ICCV 2023
  - 解释条件控制分支如何在不破坏原模型能力的前提下注入额外约束。
- **[IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models](https://arxiv.org/abs/2308.06721)** — Ye et al., 2023
  - 用轻量适配器把参考图变成可组合条件；角色与风格一致性的核心机制之一。
- **[AnimateDiff: Animate Your Personalized Text-to-Image Diffusion Models without Specific Tuning](https://arxiv.org/abs/2307.04725)** — Guo et al., 2023
  - 把图像模型扩展为动画生成器的代表路线；理解运动模块与身份保持的张力。
- **[Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets](https://arxiv.org/abs/2311.15127)** — Blattmann et al., 2023
  - 图生视频的规模化实践；了解起始帧条件、时长和运动质量之间的关系。
- **[Runway](https://runwayml.com/)**、**[Luma Dream Machine](https://lumalabs.ai/dream-machine)**、**[DaVinci Resolve](https://www.blackmagicdesign.com/products/davinciresolve)**、**[Adobe Premiere Pro](https://www.adobe.com/products/premiere.html)**
  - 视频生成与专业剪辑的对照入口；用于理解不同产品在运动控制、时间线和后期上的边界。

### 读完之后

- **《The Grammar of the Edit》** — Roy Thompson & Christopher Bowen
  - 系统补强剪辑语法、镜头关系与连续性规则，适合完成本课后继续精进。
- **《Film Art: An Introduction》** — David Bordwell & Kristin Thompson
  - 从形式与风格角度理解电影语言，帮助你把“能出片”推进到“会表达”。
