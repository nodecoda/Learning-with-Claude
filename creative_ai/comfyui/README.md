# ComfyUI 工作流实战：从节点图到可控图片与视频

> 给零基础但想把图片、视频和一致性工作流真正掌握在自己手里的创作者与工程师。

这门课不把 ComfyUI 当成“更复杂的出图软件”，而是当成一套**可视化的推理与素材生产系统**。你从空白画布搭出第一条文生图工作流开始，理解节点、连线、模型、条件与采样，再进入局部重绘、ControlNet、IP-Adapter、LoRA、角色卡与风格锁，最后用 Wan / LTX 做图生视频、多镜头短片，并学会用 Subgraph、Server API、批处理和排错把一次性抽卡变成可复现的生产线。

默认学习基线：**零基础、NVIDIA 8GB 左右显存、简体中文**。没有本地显卡时，Comfy Cloud 或租用 GPU 可以完成同样的工作流练习；课程会明确标注本地与云端的能力边界。如果你还没有建立“图片 → 视频 → 剪辑”的整体制作观，可以先读 [AI 视觉内容生产](../ai_visual_production/README.md)；本课把其中的 ComfyUI 分支展开为一门完整课程。

---

## 为什么学 ComfyUI？

- **把控制权拿回来**：WebUI 把流程封装成表单，ComfyUI 把每一步摆到图上。你能看见模型从哪里进来、条件在哪里注入、哪一步最耗显存，也能精确复现一次成功。
- **一致性靠工程，不靠抽卡**：角色卡、固定参数、LoRA、IP-Adapter、ControlNet、局部重绘和版本清单组合起来，才能让同一个人物跨场景、跨镜头不换脸。
- **图片与视频共享同一套节点思维**：图生视频不是另一个黑盒，它同样由模型加载、条件、采样、解码和输出组成；理解图片阶段的潜空间与参数，视频阶段的帧数、时序潜变量和显存预算才有落点。
- **从“会点节点”走到“能交付”**：Subgraph、App Mode、Workflow JSON、Server API、批处理与依赖清单，决定你的工作流是玩具还是能反复使用的资产。

## 先修知识

- 会用 Windows、macOS 或 Linux 的浏览器与文件管理器；知道如何解压文件、查看目录、复制路径。
- 不需要编程基础；Part 4 会从零解释 Python 请求与自定义节点，愿意读代码即可。
- 不需要绘画或摄影专业背景；构图、景别与光线的最低限度概念会在控制章节补齐。
- 硬件：默认 NVIDIA 显卡约 8GB 显存、16GB 以上内存与充足磁盘空间；无本地显卡时可使用 Comfy Cloud 或租用 GPU，具体差异见 Ch 00。

## 课程地图

### Part 1 — 地基：环境、节点图与第一条工作流（Ch 00–04）
- [Ch 00 环境与安装：Desktop、Portable、手动安装与 8GB 显存基线](./00-installation-and-environment.md)
- [Ch 01 节点图心智模型：节点、连线、数据类型与执行顺序](./01-node-graph-mental-model.md)
- [Ch 02 界面、文件与元数据：画布、资产库、工作流 JSON 与内嵌元数据](./02-interface-files-and-metadata.md)
- [Ch 03 第一条工作流：从空白画布搭出文生图](./03-first-workflow-text-to-image.md)
- [Ch 04 扩散与采样参数：潜空间、步数、CFG、采样器与种子](./04-diffusion-and-sampling-parameters.md)
- [练习 A：拆解并重建第一条工作流](./practice-a-first-workflow.md)

### Part 2 — 图片生成：模型、控制与一致性（Ch 05–13）
- [Ch 05 模型全景与选型：Checkpoint、拆分模型、精度与 8GB 取舍](./05-models-and-selection.md)
- [Ch 06 提示词与条件：CLIP、正负条件、权重语法与单变量实验](./06-prompts-and-conditioning.md)
- [Ch 07 图生图与重绘强度：VAE 编解码、denoise 与结构保留](./07-image-to-image-and-denoise.md)
- [Ch 08 局部重绘与扩图：Mask、Inpaint 编码与边缘修复](./08-inpainting-and-outpainting.md)
- [Ch 09 放大与细节修复：两遍生成、模型放大与显存控制](./09-upscaling-and-detail.md)
- [Ch 10 LoRA：加载、强度、叠加与风格/角色权重](./10-lora-and-style-weights.md)
- [Ch 11 ControlNet：预处理、姿态/深度/线稿与多条件组合](./11-controlnet.md)
- [Ch 12 参考图条件：IP-Adapter、FaceID 与指令式编辑](./12-ip-adapter-and-reference-conditioning.md)
- [Ch 13 角色与风格一致性：角色卡、参考集与固定工作流](./13-character-and-style-consistency.md)
- [练习 B：角色卡 + 8 张同角色场景图](./practice-b-character-card.md)
- [练习 C：风格锁与可控构图](./practice-c-style-and-composition.md)

### Part 3 — 视频生成：从静帧到多镜头（Ch 14–20）
- [Ch 14 视频生成机制与显存预算：帧数、分辨率、时序潜变量](./14-video-mechanics-and-vram-budget.md)
- [Ch 15 图生视频工作流：Wan / LTX 原生节点与首个镜头](./15-image-to-video-workflow.md)
- [Ch 16 文生视频与首尾帧：FLF2V、镜头运动与时长边界](./16-text-to-video-and-first-last-frame.md)
- [Ch 17 视频控制与一致性：控制视频、参考帧与角色漂移](./17-video-control-and-consistency.md)
- [Ch 18 视频后期：补帧、超分、修复与编码交付](./18-video-post-processing-in-comfyui.md)
- [Ch 19 从分镜到多镜头：镜头表、命名与衔接](./19-storyboard-to-multi-shot.md)
- [Ch 20 系列化生产：固定参数、镜头变体与制作清单](./20-series-production-consistency.md)
- [练习 D：30–60 秒无声短片（6–10 个镜头）](./practice-d-silent-short.md)

### Part 4 — 工程化：复用、API、排错与自定义节点（Ch 21–27）
- [Ch 21 模型与依赖管理：目录、共享路径、Manager 与环境快照](./21-model-and-dependency-management.md)
- [Ch 22 排错与 8GB 性能工程：日志、OOM、隔离与基准](./22-troubleshooting-and-performance.md)
- [Ch 23 工作流复用：Subgraph、App Mode、模板与批量实验](./23-workflow-reuse-subgraphs-batch.md)
- [Ch 24 Server API 与 API JSON：队列、历史、上传与 WebSocket](./24-server-api-and-api-json.md)
- [Ch 25 批处理生产流水线：参数注入、重试、命名与账本](./25-batch-production-pipeline.md)
- [Ch 26 自定义节点与核心阅读：V3 节点、执行模型与最小扩展](./26-custom-nodes-and-core-reading.md)
- [Ch 27 可复现工作流包：版本、依赖清单、许可证与交接](./27-reproducible-workflow-pack.md)
- [练习 E：API 批处理 10 个变体并生成清单](./practice-e-api-batch-production.md)

### Final Project
- [Final Project：可复现的角色短片工作流包](./final-project-comfyui-workflow-pack.md)

---

## 学习方式建议

1. **每章都要有产物**：一条能跑的工作流、一张对比图、一份 JSON 或一段脚本，比“看懂了”可靠。
2. **一次只改一个变量**：固定模型、种子和提示词，只改 CFG、采样器、denoise 或控制强度，把结果写进实验记录。
3. **保存 v1 / v2 / v3**：每个工作流保留版本、改动原因和所用模型文件；工作流 JSON 不是完整复现包。
4. **先跑通闭环，再堆复杂度**：前三个阶段分别以“单张文生图”“角色卡 8 图”“30–60 秒无声短片”为交付物，最终再整合成可复现工作流包。
5. **排错先隔离**：先禁用自定义节点、确认模型路径、读取控制台报错，再谈改参数或换模型。

## 章节规模指引

- 普通章节：300–450 行；原理深挖章节：400–550 行；练习：400–600 行；Final Project：500–700 行。
- Part 1 的节点图与采样、Part 2 的 ControlNet / IP-Adapter / 一致性、Part 3 的视频机制、Part 4 的执行模型与 API 会按“原理深挖”规格写。

## 环境与工具策略

| 路线 | 组成 | 适合场景 |
|---|---|---|
| 推荐主线 | ComfyUI Desktop 或 Windows Portable + 原生节点 | 有一块 NVIDIA 8GB 左右显卡，想理解并固定自己的工作流 |
| 手动安装 | Python 虚拟环境 + ComfyUI 仓库 + PyTorch | 需要精确控制 Python / PyTorch / 多版本环境 |
| 无本地显卡 | Comfy Cloud / 租用 GPU + 同一份工作流 JSON | 先用真实工作流建立手感，再迁移到本地 |
| 进阶扩展 | ComfyUI-Manager、自定义节点包、Server API | 做系列内容、批处理或把工作流接入应用 |

模型名称、显存占用和 UI 细节变化很快。章节会以 **2026-12 的官方文档与 ComfyUI v0.49 系列** 为版本基线；无法在本机实测的行为会明确标注“未实测，理论预期行为”，并给出验证方法。

## 精选资料库

### 必读基础

- **[ComfyUI 官方文档](https://docs.comfy.org/)**
  - 权威入口；遇到节点名、界面行为或安装差异时，以这里的英文原页和更新日期为准。
- **[ComfyUI Basic Concepts: Workflows](https://docs.comfy.org/basic-concepts/workflow)**
  - 先用它校准“节点、连线、工作流 JSON”这三个核心概念，再进入界面细节。
- **[Your First Image in ComfyUI](https://docs.comfy.org/get_started/first_generation)**
  - 官方从空白画布搭文生图的教程；和 Ch 03 对照阅读，重点看模型目录与缺模型报错。
- **[ComfyUI GitHub 仓库](https://github.com/Comfy-Org/ComfyUI)**
  - 版本、安装要求、启动参数与变更记录都在这里；读 README 的安装与故障排查段即可覆盖大部分环境问题。

### 官方专题

- **[ComfyUI Built-in Nodes](https://docs.comfy.org/built-in-nodes/overview)**
  - 内置节点参考；查节点输入输出与数据类型的最终依据。
- **[ComfyUI Manager](https://docs.comfy.org/manager/overview)**
  - 自定义节点、模型下载与环境快照的管理入口；Ch 21 会讲它的权限与安全边界。
- **[ControlNet in ComfyUI](https://docs.comfy.org/tutorials/controlnet/controlnet)**、**[LoRA Models in ComfyUI](https://docs.comfy.org/tutorials/basic/lora)**
  - 图片控制与风格/角色适配的两条主线教程；作为 Ch 10–11 的官方对照。
- **[Wan2.2 in ComfyUI](https://docs.comfy.org/tutorials/video/wan/wan2_2)**
  - 当前本地视频工作流的代表入口；Ch 15–16 会拆解它的节点结构与显存取舍。
- **[ComfyUI Server API](https://docs.comfy.org/development/comfyui-server/comms_overview)** 与 **[Workflow API Format](https://docs.comfy.org/development/api-development/workflow-api-format)**
  - 从界面操作走向自动化的接口依据；重点区分“保存的工作流 JSON”与“API 提交格式”。
- **[Troubleshooting](https://docs.comfy.org/troubleshooting/overview)**
  - 排错顺序与自定义节点隔离方法；Ch 22 的骨架。

### 推荐论文与原理

- **[High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)** — Rombach et al., CVPR 2022
  - 潜空间扩散的奠基论文；理解 VAE 压缩、潜变量尺寸与去噪过程的关系。
- **[Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)** — Ho & Salimans, 2022
  - CFG 的原始解释；读完能理解“提示词贴合度”和“画面多样性”的拉扯。
- **[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)** — Hu et al., 2021
  - LoRA 的低秩增量思想；对应 Ch 10 的模型/CLIP 强度与叠加冲突。
- **[Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543)** — Zhang et al., ICCV 2023
  - ControlNet 的条件分支设计；对应 Ch 11 的控制强度与起止步。
- **[IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models](https://arxiv.org/abs/2308.06721)** — Ye et al., 2023
  - 参考图条件注入的机制；对应 Ch 12 的身份、风格与构图分离。
- **[Wan: Open and Advanced Large-Scale Video Generative Models](https://arxiv.org/abs/2503.20314)** — Wan Team, 2025
  - Wan 系列视频模型的设计脉络；配合 Ch 14–15 理解时序建模与生成预算。

### 读完之后

- **[ComfyUI Examples](https://comfyanonymous.github.io/ComfyUI_examples/)**
  - 官方示例工作流集合；完成本课后用它补充新模型的最小可跑图，再改造成自己的模板。
- **[ComfyUI Custom Nodes 文档](https://docs.comfy.org/custom-nodes/overview)**
  - 想写自己的节点或读执行模型时继续深入；先完成 Ch 26，再按 V3 schema 扩展。
- **[AI 视觉内容生产](../ai_visual_production/README.md)**
  - 补强分镜、剪辑节奏、声音与成片交付；把 ComfyUI 生成的镜头放进完整叙事。
