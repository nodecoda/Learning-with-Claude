# Ch 00 环境与安装：Desktop、Portable、手动安装与 8GB 显存基线

> **目标**：把 ComfyUI 在自己的机器或云端跑起来，知道浏览器、ComfyUI 服务、PyTorch、模型文件和节点之间是什么关系，并能用命令验证 GPU 是否真的被用上。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15 发布）与 docs.comfy.org 在 2026-12-17 的页面为基线，覆盖 Windows、Linux、macOS 与 Comfy Cloud。本章编写环境没有可用的 NVIDIA 驱动，也没有安装 ComfyUI；凡涉及实际运行结果的输出均标注为“未在本机实测，理论预期”，并给出在你机器上的验证命令。

## 为什么需要这个？

ComfyUI 不是一个双击就能出图的单文件软件。它由四层东西拼起来：浏览器里的画布、运行在 Python 进程里的 ComfyUI 服务、负责矩阵计算的 PyTorch 与 GPU 驱动、以及从网上下载的模型权重。任何一层没对上，症状都很像：页面能打开但点 Run 报错、控制台说找不到模型、或者生成了几张图却慢得离谱。

在 ComfyUI 出现之前，本地 Stable Diffusion 用户通常用 WebUI：安装 Python、Git、CUDA 相关依赖，配置一个界面，所有参数都在表单里。WebUI 降低了“看见节点”的门槛，但也把采样、条件、VAE 解码（把模型输出的潜变量还原成像素图像，见 Ch 03–04）都藏进了函数调用。ComfyUI 把同一套推理流程拆成节点和连线，换来的是可控性和可复用性，代价是环境与依赖也一起暴露在你面前。

这一步不能跳过。很多人第一次失败不是因为不会写提示词，而是因为：装的是 CPU 版 PyTorch、模型放错目录、显卡太旧却用了 cu130 包、或者把系统 Python 和一个项目的依赖混在了一起。本章要建立的不是“装完能用”的运气，而是**能判断问题出在哪一层**的能力。

## 先建立直觉

把 ComfyUI 想成一家餐厅：

```
浏览器（点单界面）
    │  HTTP / WebSocket
    ▼
ComfyUI 服务（后厨调度）
    ├── 核心节点 + custom_nodes（菜谱与厨具）
    ├── PyTorch + CUDA（灶台火力）
    ├── models/（食材：checkpoint、VAE、LoRA、ControlNet…）
    └── input/ output/ temp/（备菜、出餐、临时台面）
```

这里先给几个术语打个标签：**checkpoint** 是打包好的完整模型文件，**VAE** 负责把潜变量还原成像素图，**LoRA** 是叠加风格或角色的小型适配器（Ch 10），**ControlNet** 是用边缘、深度、姿态等条件图控制构图的模型（Ch 11）。

你在画布上连线，相当于给后厨写一张工序单：先取哪个模型、把哪段文字编码成条件、从哪个尺寸的噪声开始去噪、最后用哪个 VAE 解码成图片。ComfyUI 服务把这套图转换成可执行的节点调用，PyTorch 把权重和张量送到 GPU 上算，结果写进 `output/`，再回传到浏览器预览。

这个类比有两个边界要记住：

- **界面和服务是分开的**：服务可以不开浏览器，直接作为 HTTP 服务器跑在后台，被脚本调用（Ch 24 会用到）。浏览器关掉不等于任务停止，反过来，服务没启动时浏览器也打不开画布。
- **模型不是“软件的一部分”**：ComfyUI 安装包本身很小，不包含生成模型。模型是你之后单独下载的权重文件，放在 `models/` 对应子目录里，由加载节点读取。

## 底层机制：一次启动到一次生成发生了什么

安装之前先看清运行时链路，后面遇到“模型不显示”“点了 Run 没反应”“改了代码要重启”时，才知道问题落在哪一段：

```
启动（Desktop 的 build / run_nvidia_gpu.bat / python main.py）
        │
        ▼
加载核心节点，并扫描 custom_nodes/ 注册自定义节点
        │
        ▼
启动本地 HTTP + WebSocket 服务（默认 127.0.0.1:8188）
        │
        ▼
浏览器打开画布 ── 点击 Run ──▶ 前端把节点图提交到队列
                                   │
                                   ▼
                        执行引擎按连线依赖求值
                        ├─ 校验输入类型与必填项
                        ├─ 命中缓存则复用上次结果
                        ├─ 需要时从 models/ 加载权重并管理显存
                        └─ 调用节点函数，把输出交给下游节点
                                   │
                                   ▼
                       VAE Decode → Save Image → output/
                       （输出文件通常内嵌工作流元数据）
```

这条链路解释了几个初学者常见现象：

- **为什么复制模型后要重启或刷新**：模型列表与节点定义在启动/刷新时扫描，已经运行的进程不会自动知道磁盘上多了文件。
- **为什么“页面能打开”不等于“能出图”**：页面能打开只说明 HTTP 服务就绪；点 Run 之后才会触发节点输入校验、权重加载与 GPU 计算。
- **为什么关闭命令行窗口服务就停了**：浏览器只是客户端，真正的 Python 服务在命令行窗口或 Desktop 的 build 进程里。
- **为什么节点报错可以先看控制台**：前端只显示“执行失败”与简短报告，完整的 Python traceback、缺少的模块名和模型路径通常在服务端日志里。

具体的数据类型、执行顺序与缓存规则会在 Ch 01、Ch 22 和 Ch 24 展开；这里先记住：**ComfyUI 是一个会把节点图排队执行的服务，不是浏览器里的纯前端程序。**

## 先看硬件：8GB 显存意味着什么

本课默认你有一块 **NVIDIA 显卡，显存约 8GB**。这个配置能完成图片阶段的大部分练习，但到了视频阶段，显存会变成硬约束。先把三个容易被混在一起的资源分开：

| 资源 | 主要被什么占用 | 对 8GB 机器的影响 |
|---|---|---|
| **显存（VRAM）** | 当前加载的模型权重、中间激活、VAE 解码、视频帧张量 | 决定单次能跑多大分辨率、多少帧、能不能同时挂多个适配器 |
| **系统内存（RAM）** | 模型在显存和内存之间换入换出、节点缓存、操作系统 | 内存不足会触发大量换页，表现为卡死或极慢 |
| **磁盘空间** | ComfyUI 环境、模型文件、输入输出素材 | 一个视频模型和几个 LoRA 就可能占掉几十 GB；下载前要留余量 |

8GB 显存能做什么，取决于模型和精度，不存在“8GB 只能跑某某模型”的固定答案。能确定的是三条：

1. **图片模型更容易起步**：SD1.5、SDXL，以及经过量化或低精度加载的现代模型，是 8GB 机器上的常见选择；这些模型家族与精度取舍在 Ch 05 展开。
2. **视频模型的预算更紧**：帧数、分辨率、时序潜变量（见 Ch 14）一起放大显存占用，8GB 往往需要量化、分段生成、CPU offload 或云 GPU；Ch 14 会做详细预算。
3. **显存不是唯一瓶颈**：磁盘慢会让模型加载变慢，内存小会让卸载/重载变频繁，CPU 弱会拖慢文本编码与 VAE 解码。排错时先看瓶颈在哪里，不要把所有问题都归因于显存。

本课建议的 **额外** 配置（不是官方最低要求）：16GB 以上内存、至少 50GB 可用磁盘用于课程素材与模型，条件允许时预留 100GB。原因是课程会同时涉及基础模型、VAE、LoRA、ControlNet、放大模型和至少一组视频模型；你可以只保留当前章节需要的文件，但磁盘见底会让所有排错都变得更困难。

### 先做一次硬件体检

在 Windows、Linux 或 WSL 的终端里执行：

```bash
nvidia-smi
```

不需要猜输出长什么样，只读四项：

- **GPU 型号与总显存**：例如 `NVIDIA GeForce RTX ...` 和 `MiB` 总量。8GB 卡通常显示约 `8192MiB`（不同型号会有细微差别）。
- **Driver Version**：驱动版本。它决定了你能用的 CUDA 运行时上限。
- **CUDA Version**：这是**驱动支持的 CUDA 版本上限**，不是“系统里装了完整 CUDA Toolkit”。PyTorch 的 pip wheel 会自带所需的 CUDA 运行时，通常更新 NVIDIA 驱动即可。
- **显存占用**：如果其他程序已经占掉大块显存，先关掉它们再启动 ComfyUI。

如果 `nvidia-smi` 命令不存在或报错，先处理驱动问题，不要继续安装 PyTorch；后面所有步骤都会白费。

## 四条安装路线，先选一条

ComfyUI 官方目前提供多种安装方式。它们运行的是同一套 ComfyUI 核心，差别在于“谁帮你管 Python 和更新”。

| 路线 | 适合谁 | 优点 | 代价 |
|---|---|---|---|
| **Comfy Desktop** | 大多数 Windows / macOS / Linux 用户 | 安装器自动处理 Python 与 ComfyUI；多个 build 并存；可视化更新、快照、模型目录管理 | 默认跟踪 stable 通道；需要安装桌面应用 |
| **Windows Portable** | Windows 用户，想追最新提交或不想装桌面应用 | 解压即用，自带 Python；更新脚本清晰 | 仅 Windows；需要自己管理依赖；更新依赖脚本有风险 |
| **手动安装** | 想控制 Python / PyTorch 版本、做开发或 Linux 服务器部署 | 完全可控；便于脚本化、快照与排错 | 需要终端操作；依赖冲突要自己处理 |
| **Comfy Cloud / comfy-cli** | 没有本地显卡，或想先用真实工作流建立手感 | 浏览器即用；模型与常用节点预装；可把工作流迁回本地 | 按 GPU 时间计费；自定义节点与模型受环境限制 |

选择顺序可以按这个流程判断：

```
有 NVIDIA 8GB 左右显卡？
├── 是，Windows / macOS / Linux → 先用 Comfy Desktop
│   └── 需要最新提交 / 不想装桌面应用 → Windows 用 Portable；Linux 用手动安装
├── 是，但需要多版本 Python / 服务器无头运行 → 手动安装或 comfy-cli
└── 没有合适显卡 → 先用 Comfy Cloud 或租用 GPU
```

下面按路线展开。第一次安装只选一条走通，不要同时装三套，否则后面的路径排查会变得混乱。

## 路线一：Comfy Desktop（推荐给大多数人）

Comfy Desktop 是官方桌面应用。它不要求你预先安装 Python、git 或终端工具：应用会在首次启动时下载 ComfyUI、建立独立运行环境，并把每一份 ComfyUI 安装称为一个 **build**。

### 系统要求（截至 2026-12）

- **Windows**：Windows 10 或更新版本，x64 或 ARM64；ARM64 上的本地 build 需要 NVIDIA GPU。
- **macOS**：macOS 13（Ventura）或更新版本，Apple Silicon（M1 或更新）。
- **Linux**：x64，推荐 Ubuntu 22.04 或更新版本；提供 AppImage 与 `.deb` 包。
- **磁盘**：每个 build 至少约 4.85GB 可用空间；若安装失败，官方故障排查页建议至少留出 15GB。模型文件另算。
- **GPU**：Windows x64 支持 NVIDIA 与 RDNA 2 及更新的 AMD 显卡；没有合适显卡时，Desktop 仍可连接 Comfy Cloud。

### 安装步骤

1. 从官方下载页获取安装包：`https://www.comfy.org/download`；中文页面是 `https://comfy.org/zh-CN/download`。
2. 按操作系统安装：
   - Windows 运行 `.exe` 安装器，按提示完成；
   - macOS 打开 `.dmg`，把 Comfy Desktop 拖入 Applications；若首次打开被系统拦截，到“系统设置 → 隐私与安全性”里允许打开；
   - Linux 可用 AppImage（需要 FUSE 2）或 `.deb` 包，具体命令见官方安装页。
3. 首次启动会进入 **setup screen**。屏幕会显示 Detected（检测到的 GPU/处理器与内存）、Hardware（是否为 GPU 加速 build）、Version（ComfyUI 版本与通道）、Location（安装目录与剩余空间）和下载大小。
4. 第一次安装先保留 Desktop 自动选择的配置。确认硬件被正确识别；如果显示 “No GPU acceleration”，说明会走 CPU，性能会明显下降。
5. 勾选 EULA 与 Terms of Service，点击 **Install**。如果你在中文界面，安装时可能询问是否启用中国镜像（`gitcode.com`、`mirrors.aliyun.com`、`mirrors.cloud.tencent.com`）；网络能稳定访问 GitHub / PyPI 时不必改，下载失败时再切换。
6. 等待 Home 里的 build 安装完成，启动 build，再打开 ComfyUI。后续每次使用都从 Home 启动对应 build。

### 文件放在哪里

Desktop 默认使用共享的模型、输入和输出目录，也可以在 build 页面的 **Folders** 标签里改为：

- **Models**：共享模型目录、build 自有目录，或单独添加的目录；
- **Input**：共享输入目录或 build 自有输入目录；
- **Output**：共享输出目录或 build 自有输出目录。

模型目录在 Desktop 的 **Settings / Storage** 里也能配置。不要把从网上看到的路径直接套到 Desktop 上：不同安装方式的 `models/` 位置不同，Desktop 以应用里显示的路径为准。

### 更新

Desktop 应用本身会自动更新；ComfyUI build 的更新在 build 管理页的 **Update** 里完成，有 **Stable**（默认）与 **Latest on GitHub** 两个通道。更新前先创建快照（snapshot），这样自定义节点或依赖出问题时可以回滚。更新 ComfyUI 核心后如果界面缺模板、缺前端或节点帮助文档，通常还需要同步更新依赖，具体步骤见 Ch 21。

## 路线二：Windows Portable（想追最新提交或不想装桌面应用）

Windows Portable 是一个自带 Python 的压缩包，适合愿意自己管理更新与依赖的 Windows 用户。它不安装系统级程序，解压即可运行。

### 选择正确的压缩包

| 硬件 | 包 | 自带环境 |
|---|---|---|
| 现代 NVIDIA RTX 显卡 | `ComfyUI_windows_portable_nvidia.7z` | CUDA 13.0 / Python 3.13 |
| NVIDIA GTX 10 系及更老显卡 | `ComfyUI_windows_portable_nvidia_cu126.7z` | CUDA 12.6 / Python 3.12 |
| Windows on ARM + NVIDIA | `ComfyUI_windows_portable_nvidia_arm64.7z` | Python 3.14 |

AMD 与 Intel 也有对应压缩包，但在本课默认的 NVIDIA 路线里用不到。下载后建议用 7-Zip 解压，不要直接在压缩包里双击运行。

解压后的目录结构大致如下：

```
ComfyUI_windows_portable
├── ComfyUI/                  # ComfyUI 主程序与 models/ input/ output/
├── python_embeded/           # 独立 Python 环境
├── update/                   # 更新脚本
├── advanced/                 # 额外启动脚本（CPU、fp16 累积、禁用 API 节点等）
├── README_VERY_IMPORTANT.txt
└── run_nvidia_gpu.bat        # 双击启动（NVIDIA）
```

### 启动与验证

1. 双击 `run_nvidia_gpu.bat`。会弹出一个命令行窗口，不要关闭它；关闭窗口等于停止 ComfyUI 服务。
2. 当窗口出现 `To see the GUI go to: http://127.0.0.1:8188` 之类提示时，说明服务已启动；浏览器通常会自动打开，没打开就手动访问 `http://127.0.0.1:8188`。
3. 在 Portable 目录下验证 PyTorch 是否看到 GPU（未在本机实测，理论预期输出）：

```bat
.\python_embeded\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

预期第一项是 PyTorch 版本与 CUDA 构建标记，第二项必须是 `True`，第三项是你的显卡名。若第二项是 `False`，先检查是否用错了包（例如老显卡用了 cu130 包）以及驱动是否更新。

### 更新

Portable 的 `update/` 目录里有三个脚本：

- `update_comfyui_stable.bat`：更新到稳定版；
- `update_comfyui.bat`：更新到最新开发版；
- `update_comfyui_and_python_dependencies.bat`：**危险**，会重装 Python 依赖，可能破坏现有环境。

日常更新用前两个即可。第三个脚本会重装依赖，甚至调整 PyTorch/CUDA 组合；在 cu126 的旧显卡包上盲目执行，可能把原本可用的环境弄坏。执行任何更新前，先复制一份可用的 Portable 目录作为备份。

## 路线三：手动安装（控制版本与开发）

手动安装适合 Linux 服务器、需要精确控制 Python/PyTorch 的场景，以及后续要做自定义节点或 API 自动化的人。核心原则是：**永远在独立虚拟环境里做，不要污染系统 Python**。

### 准备

- 安装 Git。
- 确认 Python 版本：官方文档推荐 **3.12–3.14**；其中 3.13 的支持情况很好，遇到某些自定义节点依赖问题时可以退回 3.12。Python 3.15 能跑，但部分依赖与自定义节点可能出问题。
- 安装并更新 NVIDIA 驱动。你不需要安装完整 CUDA Toolkit，PyTorch wheel 会带上运行时。官方故障排查页（2026-12）建议 RTX 20 系及以上使用 cu130 或更新版本的 PyTorch，并搭配 580 系或更新的 NVIDIA 驱动；具体以官方页面为准。
- Windows 手动安装还需要 Microsoft Visual C++ Redistributable。

### 创建虚拟环境并拉取代码

```bash
python --version
python -m venv comfy-env
source comfy-env/bin/activate        # Linux / macOS
# Windows PowerShell: .\comfy-env\Scripts\Activate.ps1

git clone https://github.com/Comfy-Org/ComfyUI.git
cd ComfyUI
```

激活虚拟环境后，命令行提示符通常会带上环境名；后续所有 `pip` 和 `python` 命令都必须在这个环境里执行。不确定时用 `which python`（Windows 用 `where python`）确认路径指向 `comfy-env`。

### 安装 PyTorch 与 ComfyUI 依赖

NVIDIA 显卡使用官方文档给出的稳定版安装命令（截至 2026-12；cu130 要求 RTX 20 系及以上）：

```bash
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

官方文档同时说明：PyTorch 2.7 是最低支持版本，强烈建议使用更新版本；如果 PyTorch 超过 6 个月未更新，就更新它。cu130 以下的构建在 RTX 20 系及以上不被推荐。对 GTX 10 系及更老的显卡，应使用与之匹配的旧版 CUDA 构建（或直接用 Portable 的 cu126 包），不要硬套 cu130 命令。

在同一个虚拟环境里验证：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

这一句必须返回 `True`。如果报错 `Torch not compiled with CUDA enabled`，通常表示装了 CPU 版 PyTorch；官方排查步骤是先 `pip uninstall torch`，再用上面的 cu130 命令重装。

### 启动

```bash
python main.py
```

手动安装默认**不会**自动打开浏览器（`--auto-launch` 默认关闭）。看控制台打印的地址，通常是 `http://127.0.0.1:8188`，手动在浏览器打开。也可以加 `--auto-launch`，或换成自定义端口，例如：

```bash
python main.py --auto-launch
python main.py --port 8190
```

更新时先 `git pull`，再在同一个虚拟环境里执行 `pip install -r requirements.txt`。只 `git pull` 不更新依赖，是更新后出现“缺前端、缺模板、节点报错”的常见原因。

## 路线四：没有本地显卡时（Comfy Cloud 或租用 GPU）

Comfy Cloud 是官方托管版 ComfyUI：同样的画布、节点和快捷键，但计算跑在托管的 NVIDIA RTX PRO 6000 GPU 上，浏览器打开即可使用。标准 build 预装模板所需的模型和受支持的自定义节点；你也可以用 Custom Builds 打包自己的自定义节点、LoRA 与模型；计费按 GPU 使用时间，价格以官网为准。

| 维度 | Comfy Cloud | 本地 ComfyUI |
|---|---|---|
| 硬件 | 托管 GPU | 自己的显卡与显存 |
| 安装 | 登录即用 | 安装 Desktop、Portable 或手动环境，再下载模型 |
| 自定义节点 | 预装受支持节点；自定义环境用 Custom Builds | 自己安装并解决依赖 |
| 模型 | 预装模型 + 可从 Civitai / Hugging Face 导入 | 自己下载并放到 `models/` |
| 离线 | 需要网络 | 可离线 |
| 成本 | 按用量计费 | 硬件与电费 |

没有本地 NVIDIA 显卡时，用 Cloud 完成 Ch 01–Ch 13 的图片与一致性练习完全可行；到了需要修改启动参数、检查模型目录、做 OOM 排错或运行本地自定义节点的章节，你需要一台租用 GPU 的机器（或之后补齐本地硬件），否则就按章节说明做静态阅读与记录。

如果使用租房 GPU 或远程 Linux 主机，请先确认三件事：驱动与显存可见、端口只对你开放、磁盘足以放下模型。不要把无认证的 `--listen` 服务直接暴露到公网；远程访问的边界会在 Ch 24 详细讨论。

## 模型目录：安装完成不等于能生成

无论哪条安装路线，ComfyUI 的模型都按类型放在 `models/` 的子目录里。ComfyUI v0.49 的目录包含这些主要类别：

```
ComfyUI/
├── models/
│   ├── checkpoints/          # 完整 checkpoint（模型 + 文本编码器 + VAE）
│   ├── diffusion_models/     # 拆分式扩散模型（如 Flux、Wan 的 UNet/DiT）
│   ├── clip/                 # 文本编码器（旧目录名）
│   ├── text_encoders/        # 文本编码器（新目录名，同样可用）
│   ├── clip_vision/          # 视觉编码器（图生视频/参考图常用）
│   ├── vae/                  # VAE 权重
│   ├── loras/                # LoRA
│   ├── controlnet/           # ControlNet
│   ├── upscale_models/       # 放大模型
│   ├── embeddings/           # 文本嵌入
│   └── ...                   # 还有 audio_encoders、style_models 等专用目录
├── input/                    # 上传的输入图片与视频
├── output/                   # 生成结果
├── custom_nodes/             # 自定义节点包
└── extra_model_paths.yaml.example
```

几个容易踩的点：

- **模型文件不随安装包提供**。安装成功后画布能打开，但还没有模型，直接跑模板通常会看到“缺少模型”或下拉列表为空。
- **目录名会随模型类型变化**。旧教程写 `models/clip`，新版本也支持 `models/text_encoders`；以你所用节点的加载器与官方模型页为准。
- **手动复制文件后需要刷新**。ComfyUI 运行时复制模型进去，可能要在界面按 `r` 刷新节点定义，或重启 ComfyUI；最稳妥的是复制完再启动。
- **不要重复存放**。多个 ComfyUI 实例或 WebUI 共享模型时，用 `extra_model_paths.yaml` 或 Desktop 的 Storage 设置指向同一个目录，避免复制出几份几十 GB 的文件。Ch 21 会讲具体配置。

## 第一次启动验证清单

在进入 Ch 01 之前，逐项确认：

1. **服务能启动**：Desktop 的 build 状态为 Running，或 Portable / 手动安装的控制台显示本地地址；浏览器打开画布无报错。官方文档推荐使用 Chrome 143 或更新版本，旧版 Chrome（142 及以下）有已知的显示与性能问题；画布出现异常时先换新版 Chrome 排除浏览器因素。
2. **GPU 被识别**：手动与 Portable 用上面的 `torch.cuda.is_available()` 验证；Desktop 在 build 的 Terminal 里执行同一句检查，或在 setup/性能页面确认检测到的 GPU 与内存。
3. **版本已记录**：在笔记里写下 ComfyUI 版本（例如 v0.49.0）、安装方式、安装路径、Python 版本、PyTorch 版本与 NVIDIA 驱动版本。后续任何“换个版本就好了”的判断都需要这份基线。
4. **磁盘有余量**：确认 `models/` 所在磁盘剩余空间足够放下下一章的模型；不要把系统盘塞满。
5. **输出目录可写**：知道 `output/` 在哪里，并能在文件管理器里打开它。
6. **知道怎么停止服务**：Portable 关闭命令行窗口；手动安装按 Ctrl+C；Desktop 在 build 页面停止。

验证通过后，不要急着下载一堆模型。Ch 01 先把节点图与执行顺序讲清楚，Ch 03 才第一次真正生成图片。

## 对比与取舍

| 需求 | 首选 | 原因 |
|---|---|---|
| 第一次安装，想少折腾 | Comfy Desktop | 自动处理 Python、版本、快照与模型目录 |
| Windows 上追最新提交 | Windows Portable | 解压即用，更新脚本直接；但要自己承担依赖风险 |
| Linux 服务器 / 无头自动化 | 手动安装或 comfy-cli | 可控、可脚本化，能精确固定 Python 与 PyTorch |
| 没有本地显卡 | Comfy Cloud / 租用 GPU | 同一份工作流，不受本地显存限制 |
| 需要多套环境并存 | Desktop builds 或手动多 venv | 避免依赖冲突，但会增加磁盘占用 |
| 只想验证工作流是否值得学 | Comfy Cloud | 免安装，先跑通再决定是否本地部署 |

## 踩雷集锦

1. **“装好 ComfyUI 就能直接生成图片” → 模型需要另外下载。**
   ComfyUI 安装包不包含 checkpoint、VAE 等权重；没有模型时节点下拉列表是空的，或者运行时报缺少模型。这是设计如此，不是安装坏了。

2. **“`nvidia-smi` 里显示 CUDA 13.0，说明我已经装了 CUDA Toolkit” → 那是驱动支持的 CUDA 版本上限。**
   PyTorch 的 pip wheel 自带 CUDA 运行时，NVIDIA 用户通常装好驱动即可，不需要单独安装完整 CUDA Toolkit。判断 PyTorch 能不能用，以 `torch.cuda.is_available()` 为准。

3. **“所有 NVIDIA 显卡都装 cu130 包” → 老架构有独立构建。**
   官方 Portable 为 GTX 10 系及更老显卡提供 cu126 / Python 3.12 包；手动安装的 cu130 要求 RTX 20 系及以上。用错包会出现启动失败或无法调用 GPU。

4. **“Python 越新越好” → 依赖生态可能跟不上。**
   官方推荐 Python 3.12–3.14；3.15 能运行，但部分依赖与自定义节点可能有问题。手动安装优先选 3.13；遇到节点依赖报错时退到 3.12 往往更省时间。

5. **“更新时顺手跑一键重装依赖脚本” → 可能把可用环境弄坏。**
   Portable 的 `update_comfyui_and_python_dependencies.bat` 会重装依赖，并可能改变 PyTorch/CUDA 组合。日常更新用普通更新脚本，更新前先做快照或复制目录。

6. **“系统 Python 里直接 pip install 就行” → 依赖冲突会跨项目传染。**
   ComfyUI 的依赖版本可能与系统工具、其他 AI 项目冲突。Desktop 和 Portable 自带隔离环境；手动安装要始终使用独立 venv。

7. **“多加启动参数会更快” → 官方反而提醒多数‘性能参数’会让生成变慢。**
   ComfyUI 当前的动态显存与卸载机制已有默认策略。除非某个参数是为解决具体的显存或网络问题，否则先不加；要比较性能，用同一工作流做基准，而不是照抄旧教程的 flag 列表。

8. **“自定义节点报错，一定是 ComfyUI 坏了” → 先隔离自定义节点。**
   官方排错文档指出，大量问题来自自定义节点。用 `--disable-all-custom-nodes` 启动可以先把问题范围缩小；在 Ch 22 会完整走一遍排错流程。

## 进阶：再往深一层

**把环境当作可复现实验的一部分。** 从第一次安装就建立记录习惯：

```bash
# 在 ComfyUI 仓库根目录（手动安装或 Portable 的 ComfyUI 目录）
git rev-parse HEAD
python -c "import torch; print(torch.__version__)"
pip freeze > requirements.lock.txt
```

这三行分别固定 ComfyUI 代码版本、PyTorch 版本与 Python 依赖快照。再加上显卡型号、驱动版本、模型文件名与来源（最好记录 SHA256），你就得到了一份最小的“环境清单”。Ch 27 会把它扩展成完整的工作流交付包。

**理解 `extra_model_paths.yaml` 的用途。** 示例文件 `extra_model_paths.yaml.example` 在 ComfyUI 根目录。它解决的是“模型已经在别的目录，不想复制”的问题：例如 WebUI 已经有一份 `models/Stable-diffusion`，或者多个 ComfyUI 实例要共享同一套模型。修改后需要重启 ComfyUI；Desktop 也可以直接通过 Storage 设置管理共享目录。具体 YAML 结构在 Ch 21 展开。

**关注显存治理的默认变化。** 截至 2026-12，ComfyUI 官方在启动参数中提供动态显存、异步权重卸载、缓存策略等开关（例如 `--reserve-vram`、`--disable-smart-memory`、`--cache-none`、`--lowvram`、`--novram`），并强调这些模式互斥、不要叠加乱用。官方 README 还给出一个方向性提醒：GGUF 自定义节点与模型可能导致更慢，新的原生格式（如 convrot int8、w6a8）在官方口径下更快。具体取舍要以你的显卡与模型实测为准，Ch 22 会给出基准方法。

**安全边界。** 手动安装默认只监听本机；`--listen` 会把服务暴露到局域网，`--listen 0.0.0.0` 更是对所有网卡开放。ComfyUI 本地服务默认没有面向公网的用户认证，不要在不可信网络或公网直接暴露；远程访问需要反向代理、认证和网络隔离，Ch 24 会展开。

## 动手练习

1. 运行 `nvidia-smi`，把 GPU 型号、总显存、驱动版本与当前显存占用记录到 `comfyui-env-notes.md`。
2. 从四条路线里选一条完成安装。验收标准：浏览器里能看到 ComfyUI 画布，控制台没有启动报错。
3. 在对应环境里执行 PyTorch 检查命令，确认 `torch.cuda.is_available()` 为 `True`，并记录 PyTorch 版本和构建标记。
4. 找到你的 `models/`、`input/`、`output/`、`custom_nodes/` 目录，记录绝对路径；确认磁盘剩余空间。
5. 打开 `extra_model_paths.yaml.example` 读一遍，但先不要修改。
6. 如果使用 Desktop，创建一个 snapshot，以后再更新；如果使用手动安装，记录当前 `git rev-parse HEAD` 与 `pip freeze` 输出。

## 本章重点整理

- ComfyUI 是“浏览器前端 + Python 服务 + PyTorch/CUDA + 模型文件 + 节点”的组合；安装成功只说明服务能启动，生成还需要模型。
- Windows/macOS/Linux 优先 Comfy Desktop；Windows 追最新提交可用 Portable；需要控制版本、无头运行或开发时用独立虚拟环境手动安装；没有 GPU 可用 Comfy Cloud 或租用 GPU。
- 8GB 显存能覆盖图片阶段的大部分基础工作流，但视频阶段需要量化、分段或云端资源；显存、内存、磁盘要分开规划。
- `nvidia-smi` 显示的是驱动与显存信息；PyTorch 是否可用以 `torch.cuda.is_available()` 为准。
- 项目依赖必须隔离；更新前备份或快照；不要照抄性能启动参数，也不要直接暴露无认证的 `--listen` 服务。
- 从第一天起记录 ComfyUI 版本、Python/PyTorch 版本、驱动与模型来源，这些是后续可复现工作流的基础。

## 自我检核

- [ ] 不看笔记，能画出浏览器、ComfyUI 服务、PyTorch、模型与节点之间的关系图吗？
- [ ] 能解释为什么 `nvidia-smi` 显示 CUDA 版本不等于系统装了 CUDA Toolkit 吗？
- [ ] 能说出 Desktop、Portable、手动安装各自适合的场景与至少一个缺点吗？
- [ ] 如果 `torch.cuda.is_available()` 返回 `False`，你会按什么顺序排查驱动、PyTorch 构建与环境？
- [ ] 为什么模型文件不放在 ComfyUI 仓库根目录，而要放进 `models/` 的对应子目录？
- [ ] 为什么不要随便执行 `update_comfyui_and_python_dependencies.bat`？
- [ ] 你能说出 8GB 显存下图片与视频两类工作流在资源预算上的主要差别吗？
- [ ] 如果一个工作流可以复现，你会记录哪五类环境信息？

## 延伸阅读

- **[ComfyUI System Requirements](https://docs.comfy.org/installation/system_requirements)**
  - 读“Supported Operating Systems / Python Version / Browser Requirements / Supported Hardware / FAQ”几节；能确认 OS、Python、浏览器与各 GPU 后端的最低要求。前提：无，先读这一页再选安装路线。
- **[Install Comfy Desktop](https://docs.comfy.org/installation/desktop/install)**
  - 读各系统的系统要求、首次启动的 setup screen 与安装步骤；能补齐 Desktop 安装、目录位置和卸载细节。前提：已决定使用 Desktop。
- **[Install ComfyUI Manually](https://docs.comfy.org/installation/manual_install)**
  - 读“Create a virtual environment / Clone / Install GPU and ComfyUI dependencies / Start / How to update / Adding Extra Model Paths”；能理解手动环境的完整流程和 `extra_model_paths.yaml` 的作用。前提：会用终端与基础 Git 命令。
- **[ComfyUI Portable for Windows](https://docs.comfy.org/installation/comfyui_portable_windows)**
  - 读 Nvidia GPU 的包选择、解压后的目录结构与启动方式；能区分 cu130 标准包与 cu126 旧显卡包。前提：使用 Windows。
- **[Troubleshooting ComfyUI](https://docs.comfy.org/troubleshooting/overview)**
  - 读“Common Issues & Quick Fixes / Installation-Specific Issues / Slow Performance”；能理解为什么排错要先隔离自定义节点、以及低显存模式的边界。前提：已经装好并运行过一次。
- **[ComfyUI GitHub README](https://github.com/Comfy-Org/ComfyUI)**
  - 读 Installing 与 Troubleshooting 两节；能对照当前版本的 PyTorch/CUDA 要求与官方性能建议，避免抄到过期教程。前提：能阅读简单英文技术文档。

→ [Ch 01 节点图心智模型：节点、连线、数据类型与执行顺序](./01-node-graph-mental-model.md)
