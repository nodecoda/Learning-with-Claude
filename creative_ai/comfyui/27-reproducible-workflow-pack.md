# Ch 27 可复现工作流包：版本、依赖清单、许可证与交接

> **目标**：把一条“在我机器上能跑”的工作流变成可交付、可审计、可在另一台机器复现的工作流包：会组织目录，记录模型与节点清单、环境锁、种子与随机性边界、素材版本，完成跨机器验收，并处理许可证与肖像边界。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）、docs.comfy.org 2026-12-17 的 Desktop Snapshots、Server API、Registry 文档与 ComfyUI 仓库为基线。编写环境没有 ComfyUI 运行时，涉及 ComfyUI 执行与跨机器验收的内容标注“未在本机实测，理论预期行为”；纯 Python 的 SHA256 清单校验已在本机实际运行并贴出真实输出。

## 为什么需要这个？

Workflow JSON 只描述了“节点怎么连、widget 填了什么值”。它不包含 checkpoint 与 LoRA 权重、不包含自定义节点代码、不包含 Python/PyTorch 版本，也不记录输入图片和参考视频。把一份 `workflow.json` 发给同事，最常见的三种结果是：打开后一片红色“Missing Node Type”；装好节点后报“模型文件不存在”；终于跑起来，出来的图和你的不一样，因为对方的模型文件同名不同源、采样器版本不同，或者参考图被换过。

ComfyUI Desktop 的快照功能能记录 build 的 ComfyUI 版本、自定义节点与 Python 包，但官方文档明确说明：**模型、输入与输出不在快照里**。ComfyUI-Manager 能检测缺失节点并一键安装，但“装上同名节点”不等于“装上同一个 commit”。所以可复现交付必须自己组包：把代码版本、模型文件指纹、输入素材、参数、账本和许可证放在一个目录里，让别人按 README 从零走通，并能用清单核对。

这不是形式主义。Final Project 要求交付“可复现的角色短片工作流包”，评审会换一台机器按你的 README 验收；许可证与肖像边界也会决定你的作品能不能公开发布或二次分发。

## 先建立直觉

把工作流包想成一只发货箱，而不是一张配方卡：

```
workflow-pack/
├── README.md                 ← 收货人第一步：怎么装、怎么跑、怎么验
├── LICENSE                   ← 你的工作流/文档/脚本的授权
├── ATTRIBUTION.md            ← 第三方模型、节点、素材的来源与许可
├── workflows/                ← API JSON 与 UI JSON，带版本号
├── prompts/                  ← 正/负提示词与参数表
├── inputs/                   ← 参考图、控制图、音频等原始素材
├── outputs/                  ← 最终成片、联系表、对比图
├── models-manifest.json      ← 每个权重：文件名、来源、SHA256、许可、目录
├── nodes-manifest.json       ← 每个自定义节点包：仓库、commit、依赖
├── env-lock.json             ← ComfyUI/Python/PyTorch/CUDA/驱动版本
├── run-manifest.jsonl        ← 每条任务的 seed、参数、输出、耗时、状态
└── checks/                   ← 校验结果、验收记录、抽检截图
```

配方卡（Workflow JSON）告诉你“理论上怎么做菜”；发货箱（工作流包）保证对方拿到同样的食材、厨具和说明书。两者缺一不可，但先把哪个放进箱子想清楚，才不会到了对方厨房才发现少了一袋盐。

定义两个术语：

- **可复现（reproducible）**：在相同版本、相同模型文件、相同输入与参数下，能得到可接受一致的结果与流程记录。对扩散模型而言，通常指**参数与流程可重放**，不承诺跨 GPU/驱动的逐像素相同。
- **可审计（auditable）**：任何一张输出都能追溯到输入清单、seed、模型指纹、节点 commit、工作流版本与运行时间。

## 工作流包目录结构

| 路径 | 放什么 | 验收标准 |
|---|---|---|
| `README.md` | 环境要求、安装步骤、运行命令、已知限制、验证方法 | 陌生人只读 README 能跑通 |
| `LICENSE` | 你的代码、工作流、文档与原创素材的授权 | 有明确 SPDX 标识或完整许可文本 |
| `ATTRIBUTION.md` | 第三方模型、自定义节点、字体、音乐、参考图的署名与许可 | 每一项都能追到来源 |
| `workflows/` | `text2image-v1.api.json`、`text2image-v1.ui.json`、视频工作流等 | 文件名带版本；API 与 UI 格式成对出现 |
| `prompts/` | 提示词表、负向提示词、角色卡、风格卡 | 与 run manifest 的 `prompt_id` 对得上 |
| `inputs/` | 参考图、ControlNet 图、首尾帧、音频 | 原始文件不修改；命名带来源与版本 |
| `outputs/` | 最终成片、关键帧、联系表 | 与 `run-manifest` 的输出路径一致 |
| `models-manifest.json` | 模型文件清单 | 每个文件有 SHA256、来源、许可、目标目录 |
| `nodes-manifest.json` | 自定义节点包清单 | 每个包锁定到 commit 或 release |
| `env-lock.json` | 运行环境版本快照 | 能回答 ComfyUI/Python/PyTorch/CUDA/驱动版本 |
| `run-manifest.jsonl` | 批处理账本（Ch 25） | 每条任务可重放，失败有原因 |
| `checks/` | 跨机器验收记录与脚本输出 | 包含哈希核对与至少一次端到端复跑记录 |

空目录不是交付。`outputs/` 可以放最终成片与联系表，但不要把几十 GB 的中间帧全塞进去；中间产物用 `run-manifest` 里的路径或单独归档说明。

### 最小 README 模板

README 是收货人的入口，建议固定成下面几节，避免把关键信息埋在聊天记录里：

```markdown
# <项目名> 工作流包 v0.1

## 环境
- ComfyUI: <版本/commit>（见 env-lock.json）
- Python / PyTorch / CUDA / 驱动: <见 env-lock.json>
- 自定义节点: <见 nodes-manifest.json>

## 安装
1. 按 models-manifest.json 下载模型并核对 SHA256，放入 target_dir。
2. 按 nodes-manifest.json 的 repo 与 commit 安装自定义节点。
3. 启动 ComfyUI：<完整启动命令>。

## 运行
- 单条：导入 workflows/<name>.ui.json 并 Run。
- 批量：python run_batch.py --input prompts/batch.jsonl

## 验收
- 按 checks/acceptance.md 执行；期望输出在 outputs/。

## 已知限制
- <随机性边界、显存要求、未验证的平台>
```

模板里的每一项都要填成实际内容；保留尖括号占位符等于没写。

## 模型清单

`models-manifest.json` 建议一个对象数组，每个模型条目包含：

| 字段 | 说明 | 例子 |
|---|---|---|
| `file` | 目标目录里的文件名，必须与工作流里的 `ckpt_name` / `lora_name` 一致 | `sd15-base.safetensors` |
| `target_dir` | 相对 ComfyUI 根目录的放置位置 | `models/checkpoints` |
| `source_url` | 官方或原始发布页 URL，不是网盘转存 | `https://huggingface.co/...` |
| `sha256` | 文件完整 SHA256，用于确认同名文件是否同源 | 64 位十六进制 |
| `size_bytes` | 可选，用于快速发现下载截断 | 整数 |
| `license` | 模型许可名称与链接；未知写 `unknown` 并说明 | `CreativeML OpenRAIL-M` |
| `purpose` | 在本项目里做什么 | `base checkpoint` / `character LoRA` |
| `notes` | 触发词、版本差异、可否商用等补充 | `requires trigger word ...` |

例子（字段值为演示，替换为你实际下载的文件）：

```json
{
  "models": [
    {
      "file": "sd15-base.safetensors",
      "target_dir": "models/checkpoints",
      "source_url": "https://huggingface.co/<owner>/<model-page>",
      "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "license": "unknown",
      "purpose": "base checkpoint for storyboard frames",
      "notes": "license must be verified on the model page"
    }
  ]
}
```

不要在清单里写“约 2GB”代替哈希。文件大小帮助你发现下载不完整，SHA256 才能确认内容一致。计算与核对可以用下面的本机实测脚本。

### 本机实测：SHA256 校验脚本

```python
import hashlib, json
from pathlib import Path

def sha256_file(path: Path, chunk=1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()

manifest = {
    "models": [
        {"file": "model.safetensors", "sha256": "", "license": "Apache-2.0",
         "target_dir": "models/checkpoints"},
        {"file": "missing.safetensors", "sha256": "deadbeef", "license": "unknown",
         "target_dir": "models/loras"},
    ]
}
for item in manifest["models"]:
    path = Path(item["file"])
    if not path.exists():
        print(f"MISSING {item['file']}")
        continue
    actual = sha256_file(path)
    item["sha256"] = actual
    print(f"OK {item['file']} {actual[:16]}... -> {item['target_dir']}")
```

真实输出：

```
OK model.safetensors a4fb55ae83135a0c... -> models/checkpoints
MISSING missing.safetensors
```

把它改成读取真实 `models-manifest.json`、并与下载目录逐项比对，就能在验收时快速回答“模型是不是同一个文件”。

## 自定义节点 commit 锁定

`nodes-manifest.json` 记录每个自定义节点包的来源与版本。只写节点包名字不够，因为节点仓库可能更新、改 `node_id`、改默认参数或删节点。

| 字段 | 说明 |
|---|---|
| `name` | 节点包目录名 / 显示名 |
| `repo` | Git 仓库 URL |
| `commit` | 完整 40 位 commit SHA，不是 `main` 或 tag 别名 |
| `version` | 发布版本或 `pyproject.toml` 里的 version |
| `install` | 安装方式：Manager、`git clone`、ZIP |
| `requirements` | 该包额外安装的 Python 依赖及版本（或指向 lock 文件） |
| `nodes_used` | 工作流里实际用到的 `class_type` 列表 |

验证 commit 的命令（在自定义节点目录执行）：

```bash
git rev-parse HEAD
git status --short
```

第二条应没有输出（工作区干净）。如果节点包是 ZIP 安装且没有 `.git`，记录 ZIP 的 SHA256 与下载地址，并在 README 里写明不能自动升级。

**不要**把整个 `custom_nodes/` 打包进工作流包充当依赖清单：里面可能有几十个你并未使用的包、二进制、密钥和本地补丁。清单加安装步骤更可控；确实需要分发自己写的节点源码时，把该仓库单独放在 `vendor/` 或作为工作流包的子模块，并固定 commit。

## 环境版本记录

`env-lock.json` 至少记录以下维度。每一项都给出获取方式，而不是凭记忆填写：

| 维度 | 获取方式 | 备注 |
|---|---|---|
| ComfyUI 版本 | 仓库 `git describe --tags` 或 `git rev-parse HEAD`；界面关于页 | 手动安装记录 commit，Desktop 记录 build 版本与通道 |
| Python 版本 | `python --version` | 记录解释器路径与虚拟环境名 |
| PyTorch 版本与 CUDA 构建 | `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"` | 注意是 PyTorch 的构建标记 |
| GPU 驱动 | `nvidia-smi` 顶部 Driver Version | 驱动版本影响 CUDA 兼容 |
| GPU 型号与显存 | `nvidia-smi --query-gpu=name,memory.total --format=csv` | 显存影响能否跑视频工作流 |
| 操作系统 | `uname -a`（Linux/macOS）或系统信息（Windows） | 64 位/ARM 等也要记 |
| Python 依赖 | `pip freeze > env/pip-freeze.txt` | 作为 `env-lock.json` 的附件 |
| 启动参数 | 记录 `python main.py` 的完整命令 | 如 `--port`、缓存/显存相关 flags |

`env-lock.json` 示例：

```json
{
  "comfyui": {"version": "0.49.0", "commit": "<git rev-parse HEAD>", "install": "manual"},
  "python": {"version": "3.13.x", "venv": "comfy-env"},
  "pytorch": {"version": "2.x.x", "cuda_build": "cu130", "cuda_available": true},
  "driver": {"nvidia": "580.x"},
  "gpu": {"name": "<from nvidia-smi>", "vram_gb": 8},
  "os": "Linux x86_64",
  "launch_command": "python main.py --port 8188",
  "pip_freeze": "env/pip-freeze.txt"
}
```

这些字段的具体值必须来自你的机器，不要照抄示例。Desktop 用户可以用快照导出环境状态作为补充，但记住快照不含模型；手动安装用户必须自己保存 `pip freeze`。

## seed 与随机性边界

固定 seed 是复现的必要条件，不是充分条件。要诚实标注哪些能复现、哪些不能：

- **能固定**：`KSampler` 的 seed、步数、CFG、采样器、调度器、denoise、分辨率、batch size、模型文件哈希、提示词、ControlNet/IP-Adapter/LoRA 权重与强度、输入图片哈希。
- **可能变化**：PyTorch/CUDA/驱动版本变化导致 GPU kernel 或数值精度差异；不同 GPU 架构的浮点实现差异；自定义节点的非确定性操作（随机数、时间、网络请求）；CPU 与 GPU 执行差异；模型文件被同名替换。
- **显式随机的节点**：某些节点内部使用随机数或时间戳。不要把“seed 固定”当成所有节点都确定；对关键节点做 `fingerprint_inputs`（V3）或 `IS_CHANGED`（V1）核对，或在 README 里声明该步骤不保证逐像素一致。

推荐的复现承诺写法：

> 在相同 ComfyUI v0.49.0、相同 PyTorch/CUDA 构建、相同模型 SHA256、相同输入素材与相同参数下，重跑应得到视觉上一致的结果；不承诺跨驱动版本逐像素相同。随机性边界：KSampler 之外无随机节点。验收以 `checks/` 中的并排对比与参数核对为准。

## 输入素材与输出素材的版本命名

素材会变：参考图换了一版、首帧重拍、提示词微调。命名不带版本，账本就失去意义。

- 输入：`inputs/ref/char_hero_ref_v01.png`、`inputs/control/pose_shot03_v02.png`；在 `prompts/` 或 `run-manifest` 里记录每个输入文件对应的用途与 SHA256。
- 工作流：`workflows/text2img_api_v01.json` 与 `text2img_ui_v01.json`；参数改动后递增版本，不覆盖旧版。
- 输出：`outputs/shot03_v01.mp4`、`outputs/shot03_v02.mp4`；`run-manifest` 记录产生该输出的 `workflow_version`、`input_hashes`、`seed` 与 `duration_s`。
- 联系表：`outputs/contact_sheet_v01.jpg`，旁边附 `outputs/contact_sheet_v01.md` 标明每个缩略图对应的 `input_id`。

不要用 `final_final_v3_真的最终.png` 这类命名；用递增版本加简短变更说明，例如 `v02_denoise-0.35`，具体变更写在 README 的 changelog 里。

## 跨机器验收步骤

“能跑”要写成可重复的验收流程：

```
1. 准备干净环境
   ├─ 按 README 安装 ComfyUI（版本或 commit 与 env-lock 一致）
   ├─ 安装自定义节点（按 nodes-manifest 的 commit）
   └─ 下载模型（按 models-manifest 的 URL 与 SHA256 核对）
2. 导入工作流
   ├─ 打开 workflows/*.ui.json 检查缺节点/缺模型
   └─ 用 workflows/*.api.json 走一次 API 提交
3. 跑通最小闭环
   ├─ 单张图 / 单个镜头先跑
   └─ 检查输出路径、状态与错误日志
4. 比对结果
   ├─ 核对 seed、模型哈希、节点版本、输入哈希
   ├─ 视觉并排对比与关键帧抽检
   └─ 记录 checks/acceptance-<date>.md
5. 全量重跑
   ├─ 用 run-manifest 断点续跑整批
   └─ 记录成功/失败/重试统计
```

验收记录里写清楚“通过/不通过”的判据：例如 10 个镜头 8 个视觉一致、2 个有轻微差异且原因已定位；不要写“看起来差不多”。

### 验收记录模板

`checks/acceptance-2026-12-17.md` 可以按下面的骨架填：

```markdown
# 跨机器验收记录

- 验收机器：<GPU 型号 / 驱动 / OS>
- 环境核对：env-lock.json 各项是否一致：<是/否，差异列出>
- 模型核对：<N>/<N> 个文件 SHA256 一致；不一致项与处理
- 节点核对：<N>/<N> 个 commit 一致；缺失节点列表
- 单条复跑：input_id=<id>，seed=<seed>，结果：<通过/不通过>
- 整批复跑：成功 <a> / 失败 <b> / 重试 <c>
- 视觉对比：<一致镜头数>/<总镜头数>；差异镜头与原因
- 结论：<可交付 / 需修复后重验>
```

这份记录放在 `checks/` 里随包交付，比在聊天里说“我这边跑通了”可核验得多。

## 许可证、肖像、披露与二次分发边界

工作流包一旦离开你的机器，就要面对四类边界：

1. **模型许可证**：checkpoint、LoRA、ControlNet、视频模型各有自己的许可。有的允许商用、有的限制输出用途、有的要求署名或禁止再分发权重。不要把“我能下载”当成“我能商用”。在 `models-manifest.json` 与 `ATTRIBUTION.md` 记录许可名称与来源链接；许可不明时写 `unknown` 并停止公开分发，而不是猜。
2. **自定义节点许可证**：节点代码也有许可证（MIT、Apache-2.0、GPL 等）。分发节点源码或修改版时保留版权与许可文本；只在清单里贴仓库链接时，也要说明安装来源。
3. **肖像与参考图**：使用真实人物照片、名人脸、他人角色作为 IP-Adapter/FaceID 或 LoRA 训练素材，需要确认授权。不要用未经同意的真人肖像生成误导性内容；作品公开时说明是否使用了 AI 生成、使用了哪些参考素材。
4. **披露与二次分发**：如果平台要求标注 AI 生成，按要求标注。二次分发工作流包时，区分“你的原创部分”（工作流、脚本、README）与“第三方部分”（模型、节点、素材）；你的 `LICENSE` 不能覆盖第三方部分。

一个实用做法是在 `ATTRIBUTION.md` 用表列出：素材/模型/节点名、来源 URL、作者、许可证、在本项目中的用途、是否可再分发。没有把握的条目宁可留空待确认，也不要写一个看似合理的许可证名。

## 对比与取舍

| 交付方式 | 包含什么 | 适合场景 | 限制 |
|---|---|---|---|
| 单个 Workflow JSON | 节点连线与 widget 值 | 自己复用、同一环境内分享 | 不含模型、节点代码与环境 |
| 工作流包（本章） | JSON + 清单 + 环境锁 + 素材 + 账本 + 许可 | 课程交付、跨机器复现、作品归档 | 需要人工维护清单；大模型不随包分发 |
| Desktop 快照 / Manager 快照 | ComfyUI 版本、自定义节点、Python 包 | 本机回滚、快速恢复环境 | 官方明确不含模型、输入、输出 |
| 容器镜像 / 云 Build | 环境与依赖打包 | 团队统一运行环境、CI | 镜像体积大；模型仍需单独挂载或下载 |

多数组队交付用“工作流包 + 清单”，环境用快照或锁文件描述，模型只给来源与哈希，不把权重塞进 Git。若需要完全离线交付，单独提供模型归档并在 README 写明大小与校验方式。

## 底层机制：为什么 Workflow JSON 不是完整复现？

从 ComfyUI 的执行链路看，一次运行依赖五层输入：

```
Workflow JSON（节点图与参数）
   +
模型权重（checkpoint / LoRA / ControlNet / VAE / 视频模型）
   +
节点实现（核心节点版本 + 自定义节点 commit + Python 依赖）
   +
运行环境（Python / PyTorch / CUDA / 驱动 / GPU）
   +
外部素材与随机源（参考图、控制图、首帧、seed、系统随机）
   ↓
输出文件（PNG 内嵌部分元数据，但不含模型与代码）
```

Workflow JSON 只覆盖第一层。输出 PNG 里内嵌的工作流元数据能帮你恢复节点图，但不包含权重与节点代码。ComfyUI 的缓存机制按节点输入签名命中（见 Ch 26），不同环境里同名节点的默认值或实现变了，签名与结果都会变。因此“可复现”必须把其余四层也纳入包内，并用哈希与 commit 固定。

另一个常见误解是把路径当成可移植的。Workflow JSON 里可能出现绝对路径（输入图片、输出目录、模型路径），换机器后直接失效。交付前检查工作流是否使用相对路径或 ComfyUI 的目录约定；必须使用外部路径时，在 README 里明确列出并给出替代方案。

## 踩雷集锦

1. **“工作流 JSON 能打开就能复现” → 换机器后缺模型、缺节点、结果不一致。**
   JSON 只含节点图与参数。把模型哈希、节点 commit、环境版本、输入素材与账本一起交付，并按本章的跨机器验收步骤实测。

2. **“同名模型文件就是同一个模型” → 同名不同源会导致完全不同的出图。**
   模型站上常见同名文件被替换或量化版本混用。记录 `source_url` 与 `sha256`，验收时先核对哈希再跑。

3. **“节点包装最新版就好” → 节点更新可能改 `node_id`、默认值或移除功能。**
   在 `nodes-manifest.json` 锁定 commit；升级前在副本环境重跑，确认工作流没有变成缺节点或结果漂移。

4. **“快照能备份一切” → Desktop/Manager 快照不含模型、输入与输出。**
   快照适合恢复 ComfyUI 与自定义节点环境；模型与素材要单独列入清单并备份。

5. **“模型许可以后再查” → 公开或商用交付时无法补票。**
   下载时就把 `source_url` 与 `license` 记进 `models-manifest.json`；许可未知的模型不要放进公开包，也不要声称可商用。

6. **“固定 seed 就能逐像素复现” → 跨 GPU/驱动的数值差异与随机节点会破坏假设。**
   在 README 里写清复现承诺的范围与随机性边界，用并排对比与参数核对作为验收标准，而不是要求哈希相同。

## 进阶：再往深一层

- **把清单校验做成 CI**：用脚本检查 `models-manifest.json` 中的 SHA256、`nodes-manifest.json` 的 commit 是否存在、`run-manifest` 里的输出文件是否存在；任何一项失败就拒绝打包。
- **生成可读的验收报告**：从 `run-manifest.jsonl` 汇总成功/失败/重试次数、平均耗时、模型使用分布，写入 `checks/acceptance.md`，比截几张图更有说服力。
- **区分“公开包”与“内部包”**：内部包可以包含完整素材与权重路径；公开包应移除未授权素材、私人路径、API key 与账号信息。
- **给工作流加版本头**：在 README 的 changelog 记录每次 `workflow_version` 改了什么、为什么改、对应哪批输出；这比在 JSON 文件名里堆形容词可靠。
- **了解 Comfy Cloud Builds 与容器化**：需要团队统一环境时，可研究 Comfy Cloud 的 build/release 机制或自建容器镜像；它们能固定环境，但模型分发与许可边界仍需你自己处理。

## 交接 checklist

把工作流包交给别人前逐项确认：

- [ ] `README.md` 写清环境要求、安装步骤、运行命令、验收方法与已知限制。
- [ ] `workflows/` 同时包含 UI JSON 与 API JSON，文件名带版本号，且能被 ComfyUI 加载。
- [ ] `models-manifest.json` 每个模型都有 `file`、`target_dir`、`source_url`、`sha256`、`license`、`purpose`。
- [ ] 模型文件本身不随公开包分发；需要离线时另附归档并说明校验方式。
- [ ] `nodes-manifest.json` 每个自定义节点包锁定到完整 commit，并列出实际用到的 `class_type`。
- [ ] `env-lock.json` 记录 ComfyUI、Python、PyTorch/CUDA 构建、驱动、GPU、OS 与 `pip freeze`。
- [ ] `run-manifest.jsonl` 覆盖主要输出，seed、模型、参数、输出路径与状态齐全。
- [ ] `inputs/` 与 `outputs/` 命名带版本，不覆盖旧素材。
- [ ] `LICENSE` 与 `ATTRIBUTION.md` 覆盖原创部分与第三方模型、节点、素材。
- [ ] 肖像授权与 AI 披露已处理，未授权素材已移除。
- [ ] `checks/` 至少有一份跨机器验收记录，包含哈希核对与复跑结果。
- [ ] 压缩包解压后可读，未混入 API key、私人路径、缓存文件与大模型权重。

## 动手练习

1. 为你的一条现有工作流建立 `workflow-pack/` 目录，补齐 `models-manifest.json`、`nodes-manifest.json`、`env-lock.json` 与 `README.md`；验收：按 README 让另一台机器（或新虚拟环境）能指出还缺什么。
2. 用本章的 SHA256 脚本校验你的模型目录，找出至少一个“清单里有但磁盘上没有”或“磁盘上有但清单没记”的文件。
3. 给一个工作流包写 `ATTRIBUTION.md`，列出每个模型、节点包与输入素材的来源和许可；对许可未知的条目写出处理决定。
4. 写一份跨机器验收记录模板，至少包含环境核对、缺节点/缺模型检查、单条复跑、整批复跑和视觉对比五部分。
5. 修改一条工作流的 seed 后重跑，把两次输出与账本放进 `checks/`，说明哪些字段变了、哪些没变。

## 本章重点整理

- Workflow JSON 只是节点图与参数，不是完整复现包；模型、节点代码、运行环境、素材与随机源都要记录。
- 工作流包至少包含 README、LICENSE、ATTRIBUTION、workflows、prompts、inputs、outputs、models-manifest、nodes-manifest、env-lock、run-manifest 与 checks。
- 模型清单用 `file`、`target_dir`、`source_url`、`sha256`、`license`、`purpose` 固定来源与用途。
- 自定义节点锁定到完整 commit，不写 `main` 或浮动 tag；发布后不改 `node_id`。
- 环境锁记录 ComfyUI、Python、PyTorch/CUDA 构建、驱动、GPU、OS 与依赖快照。
- 固定 seed 不等于逐像素复现；在 README 明确复现承诺与随机性边界。
- 素材与输出都带版本号；跨机器验收先核对哈希，再跑单条，再跑整批。
- 许可证、肖像与 AI 披露是交付的一部分；许可未知的模型不要公开分发。

## 自我检核

- [ ] 不看笔记，能列出 Workflow JSON 之外的至少四层复现依赖吗？
- [ ] 为什么 ComfyUI Desktop 快照不能替代工作流包？它包含和不包含什么？
- [ ] 模型清单里 `sha256` 与 `license` 各自防止什么问题？
- [ ] 自定义节点为什么要锁定到 commit 而不是版本号或 `main`？
- [ ] 固定 seed 后仍可能出现结果差异的三个原因是什么？你会怎样在 README 里写明复现承诺？
- [ ] 跨机器验收时，为什么先核对哈希再跑工作流？
- [ ] 你的工作流包里哪些部分可以再分发，哪些受第三方许可证约束？
- [ ] 如果模型许可不明，你的交付流程会怎么处理？

## 延伸阅读

- **[Snapshots in Comfy Desktop](https://docs.comfy.org/installation/desktop/usage/build-snapshots)**
  - 读“Save and restore snapshots”与“When Comfy Desktop saves a snapshot”；能确认快照包含 ComfyUI 版本、自定义节点与 Python 包，但不含模型/输入/输出。前提：使用或了解 Comfy Desktop。
- **[ComfyUI Manager Overview](https://docs.comfy.org/manager/overview)**
  - 读功能列表与 snapshot management、missing node detection；能理解 Manager 如何帮助恢复环境，以及它不能替代模型与素材清单。前提：安装过至少一个自定义节点。
- **[Publish Custom Nodes to the Comfy Registry](https://docs.comfy.org/registry/publishing)**
  - 读 `pyproject.toml` 字段、`.comfyignore`、版本与发布流程；能理解节点包版本与依赖声明为什么是复现的一部分。前提：读过 Ch 26。
- **[ComfyUI Server API Routes](https://docs.comfy.org/development/comfyui-server/comms_routes)**
  - 读 `/system_stats`、`/models`、`/object_info` 等路由；能用接口核对环境与模型列表，辅助跨机器验收。前提：会发简单 HTTP 请求。
- **[ComfyUI Registry Specifications](https://docs.comfy.org/registry/specifications)**
  - 读节点包 spec 与版本约定；能判断自己的节点清单字段是否足够固定依赖。前提：准备发布或长期维护自定义节点。

→ [练习 E：API 批处理 10 个变体并生成清单](./practice-e-api-batch-production.md)
