# AI 漫剧制作：从爆款剧本到连载成片的竖屏短剧流水线

> 给想做“AI 漫剧 / 动态漫短剧 / 连载式短视频”的创作者：先学编剧和导演判断力，再学 AI 工具，最终能独立做出一季可连载的漫剧。

这门课不做“AI 工具大全”，也不做“提示词玄学”。它把漫剧拆成一条可管理的生产线：**剧本 → 分镜 → 角色与场景资产 → 镜头生成 → 配音与口型 → 剪辑与声音 → 成片质检 → 连载发行与商业化**。每个阶段都要求你交出能被下一阶段消费的资产，最后交付一部 6 集迷你漫剧和完整的生产、发行与复盘包。

漫剧的竞争，AI 降低的是“画出来”的成本，抬高的是“让人点开、看完、追下一集”的门槛。所以本课的顺序是：**编剧定上限，导演定成片质量，美术一致性定留存，工具决定产能**。

---

## 为什么学这个？

- **工具会变，判断力不会**：模型名称、价格、平台规则几个月就换一轮；能迁移的是钩子设计、节拍表、分镜语言、节奏判断和资产管理系统。
- **漫剧不是“一张图配一段旁白”**：竖屏、1–3 分钟一集、连续追更、角色跨集不崩、每集结尾留钩子——它同时考验编剧、导演、美术和剪辑，是一个完整的微型制片流程。
- **AI 素材有天然缺陷**：脸崩、手崩、动作跳变、画面闪烁、口型对不上。会用差分、分层、首尾帧、剪辑和声音去“藏”，比无限抽卡更重要。
- **连载意味着工程化**：3 集靠灵感，30 集靠资产库、命名规范、模板、排期和复盘。越早建立 SOP，越不会被产能拖垮。
- **合规是生死线**：改编授权、素材许可、AI 生成标识、平台审核红线，必须在第一集之前就想清楚。

## 先修知识

- 会写中文短故事、会用浏览器和文件夹即可；不需要绘画、摄影或编程基础。
- 看过至少 2–3 部市面上的漫剧/动态漫/竖屏短剧，能说出自己为什么想看下一集（看完 Ch 01 会更清楚）。
- 自备：一台能上网的电脑、耳机、稳定的项目文件夹，以及愿意做“改版对比”的耐心。
- 可选进阶：Stable Diffusion / ComfyUI 基础（见同目录 `../ai_visual_production/` 与 `../comfyui/`），没有也能完成全课——本课默认提供云端零门槛路线与本地进阶路线两条轨道。

## 课程地图

### Part 0 — 定位、工具链与可控生产（Ch 00–03）
- [Ch 00 环境、工具链与漫剧项目工作区](./00-environment-and-project-workspace.md) — 建好项目目录、命名规范和工具组合，让每份资产可找、可追、可复用
- [Ch 01 什么是 AI 漫剧：形态、产业链与成本结构](./01-what-is-ai-comic-drama.md) — 分清漫剧、动态漫、短剧与动画的边界，看懂钱和人从哪里来
- [Ch 02 可控性模型：从抽卡到漫剧流水线](./02-controllability-and-production-pipeline.md) — 每个环节的输入、输出契约与版本管理，理解“素材链”
- [Ch 03 竖屏视觉语言与镜头语法](./03-vertical-visual-language.md) — 9:16 构图、景别、轴线、视线引导与字幕安全区

### Part 1 — 编剧与分镜：先让人追下去（Ch 04–08）
- [Ch 04 题材、受众与钩子工程](./04-genre-and-hook-engineering.md) — 常见漫剧题材、平台受众差异与“黄金三秒”的钩子类型学
- [Ch 05 单集结构：1–3 分钟的节拍表](./05-episode-structure.md) — 开场钩子 → 冲突升级 → 反转 → 集末悬念，以及短句台词与声画错位
- [Ch 06 连载结构：主线、人物弧线与追更机制](./06-serial-structure-and-arcs.md) — 10 集一小季怎么排布主线、单元、伏笔回收与每集末尾的“下一集按钮”
- [Ch 07 从网文/漫画到漫剧剧本：改编与压缩](./07-adaptation-and-screenplay-craft.md) — 心理描写转可拍画面、内心独白、旁白与演出的取舍
- [Ch 08 从剧本到分镜表：把 90 秒拆成镜头](./08-from-script-to-storyboard.md) — 节拍拆镜头、时长估算与镜头表字段，写出可直接开工的分镜
- [练习 A：90 秒漫剧剧本 + 分镜表](./practice-a-script-and-storyboard.md)

### Part 2 — 美术与角色资产：让角色跨集不崩（Ch 09–14）
- [Ch 09 漫剧美术风格谱系与风格卡](./09-comic-drama-art-styles.md) — 日漫/国漫/韩漫/条漫/赛璐璐/厚涂的视觉特征，以及如何把风格写成可复现规范
- [Ch 10 角色设计与角色圣经](./10-character-design-and-bible.md) — 人设锚点、三视图、表情差分与跨集一致性管理
- [Ch 11 场景、道具与空间一致性](./11-scene-props-and-space.md) — 场景卡、空间轴线、光影氛围与可复用场景库
- [Ch 12 图片生成与一致性技术](./12-image-generation-and-consistency.md) — 扩散模型直觉、参考图、ControlNet、IP-Adapter、LoRA 与 seed 的取舍
- [Ch 13 动态漫的动静语言：差分、分层与局部动画](./13-dynamic-comic-animation.md) — 表情/口型/姿势差分、分层推拉与局部动态，何时用动态漫、何时用 AI 视频
- [Ch 14 镜头资产生成流水线与质检](./14-shot-asset-pipeline.md) — 从场景图到镜头图再到视频片段，建立重试、备份与质检清单
- [练习 B：角色圣经 + 三集复用视觉资产包](./practice-b-character-bible-and-scene-pack.md)

### Part 3 — 导演、声音与成片（Ch 15–21）
- [Ch 15 导演的镜头调度：从分镜到可拍镜头](./15-directing-shot-blocking.md) — 镜头动机、景别选择、正反打视线匹配与场面调度
- [Ch 16 AI 视频镜头生成与运动控制](./16-ai-video-shot-generation.md) — 图生视频、首尾帧、运镜提示、时长与变体重试的边界
- [Ch 17 表演与情绪：让角色“有戏”](./17-performance-and-emotion.md) — 表情、微动作、身体语言与情绪曲线，避免面瘫和情绪空转
- [Ch 18 配音、对口型与声音设计](./18-voice-lip-sync-and-sound.md) — 角色声线、TTS/声音克隆、语速停顿、Lip-sync、音效与 BGM 混音
- [Ch 19 剪辑与节奏：单集好看、连播想追](./19-editing-and-rhythm.md) — 粗剪到精剪、J/L cut、镜头时长、卡点与集末悬念的剪辑实现
- [Ch 20 动作戏与漫画化演出：低成本做出“燃”](./20-action-and-comic-effects.md) — 速度线、拟声词、切镜、定格、特效字与打斗/追逐的简化方案
- [Ch 21 调色、包装、成片质检与导出交付](./21-finishing-qc-and-delivery.md) — 统一色调、片头片尾、封面、平台适配、QC 清单与母版管理
- [练习 C：60–90 秒单集成片](./practice-c-60-90s-episode.md)
- [练习 D：连播两集的追更钩子改造](./practice-d-bingeability-retool.md)

### Part 4 — 连载生产、平台与商业化（Ch 22–25）
- [Ch 22 系列化生产与量产 SOP](./22-series-production-sop.md) — 资产库、模板、批量生成、排期、分工与成本模型
- [Ch 23 平台逻辑与发行：抖音/快手/视频号/红果/小程序](./23-platforms-and-distribution.md) — 各渠道的内容逻辑、封面标题、连载节奏与数据看板
- [Ch 24 商业化与增长：分账、付费、广告与投流](./24-monetization-and-growth.md) — 变现模式、ROI 基础、品牌合作与定价成本控制
- [Ch 25 版权、授权、合规与 AI 标识](./25-rights-compliance-and-ai-labeling.md) — 原创与改编授权、素材许可、肖像权、平台红线与披露
- [练习 E：10 集一季的生产与发行计划](./practice-e-season-plan.md)

### Final Project
- [Final Project：6 集迷你漫剧与完整制作发行包](./final-project-mini-series.md)

---

## 学习方式建议

1. **交付物驱动**：每完成一个 Part 必须产出一个可播放、可检查的资产（分镜表、角色圣经、单集成片、发行计划），不能只记笔记。
2. **先写完，再画好**：Part 1 结束必须先有能让人读下去的剧本和分镜，再进入美术与生成。剧本不成立时，任何画面质量都救不回来。
3. **单变量改版 + 保留 v1/v2/v3**：每次只改一个因素（镜头、表情、节奏、声音），写下“改了什么、为什么改、效果如何”。
4. **每集留痕**：记录剧本版次、镜头表、使用的模型/工具、失败素材与修复方式；连载第 10 集时你会感谢前 9 集留下的资产。
5. **合规前置**：第 1 集开工前先完成 Ch 25 的授权与披露清单；不要等成片上线后补救。

## 建议工具组合

| 环节 | 零门槛云端路线 | 本地可控路线 | 进阶工作流 |
|---|---|---|---|
| 剧本/分镜 | 文档表格 + LLM 助手 | 同左 | 结构化分镜模板 + LLM 批处理 |
| 图片 | 即梦 / 豆包 / 可灵等图像能力 | SD WebUI / Forge | ComfyUI + LoRA / ControlNet / IP-Adapter |
| 动态 | 剪映关键帧、镜面推拉、局部动画 | 同左 + 差分分层素材 | 动态漫工作流（分层/绑定）+ 图生视频 |
| 视频 | 可灵 / 即梦 / 海螺 / Runway / Veo 等 | ComfyUI + Wan / LTX 等本地视频模型 | 云端主管线 + 本地补镜 |
| 配音 | 剪映朗读 / 在线 TTS | GPT-SoVITS / CosyVoice 等 | 自建声线库 + 口型驱动 |
| 剪辑 | 剪映 / CapCut | 剪映专业版 / DaVinci Resolve | Premiere Pro + DaVinci 调色 |

工具名称、价格、额度和可用性都会变化。课程只把**会变的**（产品与操作）放进具体章节的“当前版本注记”，**不变的**（结构、语言、判断标准）才是主线。

## 精选资料库

### 必读基础

- **《故事：材质、结构、风格和银幕剧作的原理》（Story）** — Robert McKee（1997）
  - 编剧结构的经典；Ch 04–06 的节拍、冲突、高潮与人物弧线都建立在这套框架上。
- **《救猫咪：电影编剧指南》（Save the Cat!）** — Blake Snyder（2005）
  - 强钩子、节拍表与商业类型片的节奏；对 1–3 分钟短集的结构压缩尤其有用。
- **《电影艺术：形式与风格》（Film Art: An Introduction）** — David Bordwell & Kristin Thompson
  - 形式、场面调度、摄影与剪辑的教科书；补足导演和视听语言的基础。
- **《眨眼之间》（In the Blink of an Eye）** — Walter Murch（2001）
  - 剪辑首先服务情绪与思维；Ch 19 的剪辑节奏判断以此为基础。
- **《动画师生存手册》（The Animator's Survival Kit）** — Richard Williams（2001）
  - 少即是多、关键帧与运动规律；做动态漫差分和局部动画时反复翻看。
- **《理解漫画》（Understanding Comics）** — Scott McCloud（1993）
  - 分格、时间感、视线引导与“读者脑补”的机制；Ch 08、Ch 13 的漫画化演出从这里来。

### 官方文档与工具入口

- **[ComfyUI 官方仓库](https://github.com/comfyanonymous/ComfyUI)** 与 **[ComfyUI 官网](https://www.comfy.org/)**
  - 本地节点式工作流的事实标准；配套课程见本仓库 `creative_ai/comfyui/`。
- **[ControlNet 官方仓库](https://github.com/lllyasviel/ControlNet)**、**[IP-Adapter 官方仓库](https://github.com/tencent-ailab/IP-Adapter)**、**[AnimateDiff 官方仓库](https://github.com/guoyww/AnimateDiff)**
  - 构图控制、参考图身份/风格注入、时序动画三类关键条件的代表实现。
- **[DaVinci Resolve](https://www.blackmagicdesign.com/products/davinciresolve)**、**[剪映](https://www.capcut.cn/)**
  - 专业剪辑/调色与低门槛短视频剪辑的对照入口。
- **[即梦](https://jimeng.jianying.com/)**、**[可灵](https://klingai.com/)**、**[Runway](https://runwayml.com/)**
  - 中文与英文云端图像/视频生成与编辑的代表产品；功能与价格以官方页面为准。

### 推荐论文与延伸

- **[StoryDiffusion: Consistent Self-Attention for Long-Range Image and Video Generation](https://arxiv.org/abs/2405.01434)** — Zhou et al., 2024
  - 长程角色/风格一致性的代表工作；理解漫画与连续帧一致性的技术方向。
- **[ControlNet: Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543)** — Zhang et al., ICCV 2023
  - 条件控制分支如何在不破坏原模型的前提下约束构图。
- **[IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models](https://arxiv.org/abs/2308.06721)** — Ye et al., 2023
  - 参考图条件注入；角色与风格一致性的核心机制之一。
- **[AnimateDiff: Animate Your Personalized Text-to-Image Diffusion Models without Specific Tuning](https://arxiv.org/abs/2307.04725)** — Guo et al., 2024
  - 给图像模型加运动模块的路线；理解“动起来”与“身份保持”的张力。
- **[Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets](https://arxiv.org/abs/2311.15127)** — Blattmann et al., 2023
  - 图生视频的规模化实践；理解起始帧条件与时长/运动质量的边界。
- **[Movie Gen: A Cast of Media Foundation Models](https://arxiv.org/abs/2410.13720)** — Polyak et al., 2024
  - 视频生成与音频生成的系统报告；了解“视频 + 音频”一体化生成的趋势。

### 读完之后

- **《电影导演方法：开拍前第4版》（Directing: Film Techniques and Aesthetics）** — Michael Rabiger
  - 系统补强导演工作流（文本分析、选角、排练、场面调度），帮你从“会出片”走到“会导演”。
- **《电影语言的语法》（Grammar of the Film Language）** — Daniel Arijon
  - 镜头关系的百科式手册；拍多人、动作、对话轴线和连续镜头时当工具书查。
- **[ComfyUI 课程](../comfyui/README.md)** 与 **[AI 视觉内容生产课程](../ai_visual_production/README.md)**
  - 本课的两个技术底座：前者补本地工作流与一致性技术，后者补图片→视频→剪辑的通用流水线。
