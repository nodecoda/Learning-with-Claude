# Ch 21 模型与依赖管理：目录、共享路径、Manager 与环境快照

> **目标**：把模型权重、自定义节点、Python 依赖和环境状态分开管理；能按 v0.49.0 的目录规则放置模型、记录 SHA256、配置共享路径、启用 ComfyUI-Manager、控制安全等级，并在更新失败后用快照回滚。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15）与 docs.comfy.org 在 2026-12-17 的页面为基线，覆盖 Desktop、Windows Portable 与手动安装。本机没有 ComfyUI 运行时和可用 NVIDIA 驱动；凡涉及实际启动、下载、安装或生成结果的输出，均标注“未在本机实测，理论预期行为”，并给出验证步骤。

## 为什么需要这个？

一条工作流能跑起来，靠的不是单个 JSON 文件，而是四样东西同时对齐：ComfyUI 核心版本、自定义节点代码、Python 依赖环境、以及磁盘上的模型权重。JSON 只记录“用哪个文件名、接哪条线”，不会把权重和虚拟环境一起带走。

早期用 WebUI 时，模型目录和依赖都相对固定；进入 ComfyUI 后，多个版本、多个自定义节点包和多种模型格式共用一台机器。常见故障因此从“提示词不好”变成了“模型重复放了四份”“装一个节点把另一个节点的依赖降级”“更新后前端扩展空白”“下载到一半磁盘满了”。这些问题不靠重装解决，而靠清单、路径和快照解决。

本管理的是三类对象：

- **权重资产**：`checkpoints`、`diffusion_models`、`vae`、`loras`、`controlnet` 等模型文件。
- **代码资产**：ComfyUI 核心版本与 `custom_nodes/` 中的节点包。
- **运行环境**：Python、PyTorch、pip 包、启动参数和 Manager 配置。

## 先建立直觉

把一次安装想成四个相互引用、但生命周期不同的仓库：

```
ComfyUI 安装目录
├── ComfyUI 核心代码（git commit / Desktop build 版本）
├── custom_nodes/           自定义节点代码（Git 仓库或 ZIP 目录）
├── models/                 本地权重目录
│   ├── checkpoints/
│   ├── diffusion_models/   （旧名 unet/ 仍被搜索）
│   ├── text_encoders/      （旧名 clip/ 仍被搜索）
│   ├── vae/ loras/ controlnet/ ...
│   └── upscale_models/ ...
├── user/__manager/         Manager 配置、快照、缓存（新版路径）
├── input/ output/ temp/    输入、输出与临时文件
└── Python 虚拟环境          PyTorch 与自定义节点的 pip 依赖

外部共享模型库  ── extra_model_paths.yaml ──▶ 合并进搜索路径
```

四个仓库的更新节奏不一样：模型不会随 ComfyUI 自动升级；自定义节点可能因为前端更新而不兼容；pip 包可能被新节点改写版本；核心更新可能要求新的 PyTorch/CUDA 构建。管理的关键是**更新前留快照、安装前看依赖、下载后验哈希、共享前定归属**。

## 模型目录：以 v0.49.0 源码为准

ComfyUI v0.49.0 的 `folder_paths.py` 定义了模型类型到目录的映射。下表列出常用分类；`models/` 是默认根目录，可用 `--models-directory` 覆盖，或用 `extra_model_paths.yaml` 追加只读/共享目录。

| 目录 | 放什么 | 说明 |
| --- | --- | --- |
| `models/checkpoints/` | 完整 checkpoint | 含扩散模型、文本编码器和 VAE 的整合包 |
| `models/diffusion_models/` | 拆分出的扩散模型 | 旧目录 `models/unet/` 仍在搜索列表中 |
| `models/text_encoders/` | CLIP、T5 等文本编码器 | 旧目录 `models/clip/` 仍在搜索列表中 |
| `models/vae/` | 独立 VAE | 与主模型架构必须匹配，见 Ch 22 |
| `models/vae_approx/` | 预览用近似 VAE | 例如采样预览，不替代正式解码 VAE |
| `models/loras/` | LoRA 适配器 | 对应 Ch 10 的加载节点 |
| `models/embeddings/` | Textual Inversion 等 embedding | 通过提示词引用，名称以文件名为准 |
| `models/controlnet/` | ControlNet 权重 | 旧目录 `models/t2i_adapter/` 也在搜索列表中 |
| `models/clip_vision/` | CLIP Vision 编码器 | 用于视觉条件或参考图流程 |
| `models/style_models/` | 风格适配模型 | 如 Redux 类权重；具体加载器以节点为准 |
| `models/upscale_models/` | 图像放大模型 | 例如 ESRGAN 类权重 |
| `models/latent_upscale_models/` | 潜空间放大模型 | 与像素放大模型不同 |
| `models/model_patches/` | 模型补丁 | 如模型修补、patch 类权重 |
| `models/audio_encoders/` | 音频编码器 | 视频/音频工作流使用 |
| `models/background_removal/` | 背景移除模型 | 对应相应加载节点 |
| `models/frame_interpolation/` | 插帧模型 | 视频后处理使用，见 Ch 18 |
| `models/geometry_estimation/` | 几何估计模型 | 深度/法线等条件模型可能在此类目录 |
| `models/optical_flow/` | 光流模型 | 视频一致性或运动分析使用 |
| `models/detection/` | 检测模型 | 目标检测、分割类工作流使用 |
| `models/gligen/`、`photomaker/`、`hypernetworks/` | 专用适配权重 | 只在对应节点出现时使用 |
| `models/diffusers/` | Diffusers 格式目录 | 接收文件夹，不是单个 `.safetensors` |
| `models/configs/` | `.yaml` 配置文件 | 模型配置，不是权重 |

补充规则：

- v0.49.0 识别的常见权重扩展名为 `.ckpt`、`.pt`、`.pt2`、`.bin`、`.pth`、`.safetensors`、`.pkl`、`.sft`。`.yaml` 主要用于 `configs/`，`diffusers/` 则按文件夹处理。
- `custom_nodes/`、`datasets/`、`input/`、`output/`、`temp/`、`previews/`、`user/` 位于 ComfyUI 基础目录，不在 `models/` 下。
- 文件夹类型决定加载节点能看到什么。把 LoRA 放进 `checkpoints/`，Checkpoint 加载器可能列出它，但模型架构会报错；把 `diffusion_models` 文件放进 `checkpoints/` 也可能被错误加载。
- 模型列表在启动、刷新节点定义或 ComfyUI 扫描目录时更新。图形界面里可以按 `R` 刷新节点定义；复制文件后仍找不到，先刷新再重启，见 Ch 22。

## 模型命名、清单与 SHA256

文件名同时承担两个职责：给加载节点一个下拉选项，给人一个可读标签。**文件名被工作流引用，改名会让旧工作流找不到模型**。建议采用稳定命名：

```text
<模型族>-<变体>-<精度或量化>-<版本>.<扩展名>
```

官方文档示例中出现过 `v1-5-pruned-emaonly-fp16.safetensors` 与 `flux1-dev-fp8.safetensors`；你可以沿用上游原名以减少混淆。只有在上游名无法区分本地版本时，才加前缀或后缀，并把“原名 → 本地名”记入清单。

用 SHA256 记录文件内容，目的是发现下载损坏、重复文件和“同名但内容不同”的文件。以下命令适用于 Linux/macOS 与 Git Bash：

```bash
cd ComfyUI/models/checkpoints
sha256sum *.safetensors > SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
```

`sha256sum` 只证明文件内容与记录一致，不证明来源可信或许可证允许使用。Windows 可用 PowerShell 的 `Get-FileHash -Algorithm SHA256 <文件>` 生成同样的哈希。本章没有模型文件，因此不展示真实模型哈希；请在你自己的机器上运行后记录输出。

建议为每个工作流维护一份模型清单：

| 字段 | 示例 | 作用 |
| --- | --- | --- |
| `role` | `base_checkpoint` | 这张权重在工作流中负责什么 |
| `folder_type` | `checkpoints` | 必须放进哪个 models 子目录 |
| `file` | `v1-5-pruned-emaonly-fp16.safetensors` | 加载节点下拉中显示的名称 |
| `source_url` | 上游模型页地址 | 复查来源与版本 |
| `sha256` | 64 位十六进制摘要 | 验证文件未损坏、识别重复 |
| `license` | 上游标注的许可证 | 商用或再分发前核对 |
| `date_added` | `2026-12-17` | 追溯下载时间 |

SHA256 不能替代版本号：同一模型的 fp8 与 bf16 是不同文件，哈希也不同；同一文件换名复制则哈希相同。发现哈希相同的重复文件时，保留一个规范路径，再更新引用它的工作流。

## extra_model_paths.yaml 与共享模型

有多个 ComfyUI 实例、或想让 ComfyUI 直接读取 A1111/WebUI 的模型时，用 `extra_model_paths.yaml` 追加搜索路径，而不是复制权重。

在 ComfyUI 根目录复制示例文件并编辑：

```bash
cd ComfyUI
cp extra_model_paths.yaml.example extra_model_paths.yaml
```

最小共享配置示例：

```yaml
shared_models:
  base_path: /srv/models
  is_default: true
  checkpoints: checkpoints/
  diffusion_models: |
    diffusion_models/
    unet/
  text_encoders: |
    text_encoders/
    clip/
  loras: loras/
  vae: vae/
  controlnet: controlnet/
  upscale_models: upscale_models/
```

要点：

- `base_path` 是基准目录；下面各项写成相对路径。多行 `|` 表示同一类型可以对应多个子目录，顺序按列出的顺序。
- `is_default: true` 让该段中的路径在列表里排在前面，并作为 Manager 默认的自定义节点或模型下载位置；Manager 文档把 `custom_nodes` 和 `download_model_base` 归到这一段配置下。
- 官方示例还给出 A1111 映射：`base_path` 指向 WebUI 根目录，再用 `models/Stable-diffusion`、`models/VAE`、`models/Lora`、`models/LyCORIS`、`models/ControlNet` 等相对目录接入。
- `custom_nodes:` 也可以追加外部路径，但官方文档明确说明：这只是增加启动搜索路径，不会改变默认安装位置，也不会替你安装依赖；外部节点所需的 pip 包仍要装进当前 Python 环境。
- YAML 缩进错误会让整段配置失效。修改前备份；保存后重启 ComfyUI，或在 Desktop 的启用刷新入口重新检查状态。

Desktop 用户看两个位置：

- **Storage 标签**：官方 Models 文档说明，Desktop 顶部胶囊菜单打开 **Storage** 可查看模型目录设置；浏览器版没有这个胶囊。
- **Folders 标签**：构建（build）页面的 **Folders** 页签显示共享目录、构建自己的目录、手动添加的目录，以及标记为 **YAML** 的 `extra_model_paths.yaml` 条目。点 **Show extra_model_paths.yaml** 找到文件，编辑保存后点 **Refresh status**，再重启。

用共享目录前先约定归属：只读共享库不要被某个构建的 Manager 当作默认下载位置；删除共享模型前检查哪些 build 的 YAML 或 Folders 正在引用它。共享能省磁盘，但会把“一个构建的破坏”扩散到所有构建。

## ComfyUI-Manager：启用、节点、模型与快照

v0.49.0 把 Manager 作为核心配套组件发布，但**是否启动由安装方式决定**：

- **Desktop**：随 ComfyUI 安装并默认带 `--enable-manager` 启动。
- **Portable 与手动安装**：先安装 `manager_requirements.txt` 中的依赖，再用 `--enable-manager` 启动。
- **Manager 自身也是独立 Python 包**：ComfyUI 核心在 `manager_requirements.txt` 中约束其版本；更新 ComfyUI 后要单独同步 Manager 依赖。

手动安装启用命令：

```bash
# 在已激活的 ComfyUI 虚拟环境中
pip install -r manager_requirements.txt
python main.py --enable-manager
```

Windows Portable 启用命令（未在本机实测，理论预期行为）：

```bat
cd ComfyUI_windows_portable
.\python_embeded\python.exe -m pip install -r ComfyUI\manager_requirements.txt
.\python_embeded\python.exe -s ComfyUI\main.py --windows-standalone-build --enable-manager
```

想固定使用旧界面时加 `--enable-manager-legacy-ui`（它会隐含启用 Manager）；只隐藏 Manager 界面和端点、保留后台任务时加 `--disable-manager-ui`。Desktop 可在 **Server Settings → UI Settings → Use legacy manager interface** 切换（界面文案随版本可能变化）。

Manager 的主要用途：

- **节点管理**：搜索并安装、更新、卸载、禁用自定义节点；加载缺节点的 workflow 时提示缺失包，可选择 **Install All** 或 **Open Manager** 查看详情后再装。
- **版本选择**：新 UI 的节点详情面板可选择 **Version** 后安装或更新，比无脑升最新版更可控。
- **模型下载**：Manager 提供模型下载管理；Desktop 的缺模型对话框或右侧 **Issues** 页也能走 Desktop 下载流程，文件按类型写入对应 models 子目录。下载后仍要核对来源、许可证与 SHA256。
- **快照**：保存当前安装状态，更新失败或节点冲突后恢复。快照不包含模型、输入和输出，见下节。
- **缺失节点检测**：新 UI 只支持从 Comfy Registry 安装；它不提供通过任意 git URL 安装的入口，未注册节点要走 Git 或 ZIP 手动流程。

## Manager 配置：安全等级、网络模式与离线

Manager 配置与快照位于用户目录下的受保护路径。文档标明：

| ComfyUI/Manager 版本 | 配置目录 |
| --- | --- |
| ComfyUI v0.3.76+（含 System User API） | `<USER_DIRECTORY>/__manager/` |
| 更旧版本 | `<USER_DIRECTORY>/default/ComfyUI-Manager/` |

`<USER_DIRECTORY>` 默认是 `ComfyUI/user`，可用 `--user-directory` 覆盖；实际路径会打印在启动日志里。目录中包含 `config.ini`、`snapshots/`、`pip_blacklist.list`、`pip_overrides.json`、`pip_auto_fix.list` 等文件。

`config.ini` 常用项：

```ini
[default]
git_exe = <git 可执行文件路径>
security_level = normal
network_mode = public
downgrade_blacklist = diffusers, kornia
always_lazy_install = False
```

安全等级对应功能风险，不是“越严越好”的口号：

| `security_level` | 允许范围（官方说明） | Desktop 对应标签（以当前界面为准） |
| --- | --- | --- |
| `strong` | 禁止高风险与中风险功能 | Strict（只读） |
| `normal` | 禁止高风险，允许中风险 | Standard（推荐） |
| `normal-` | 仅在 `--listen` 绑定非 `127.` 地址时禁止高风险；其余允许中风险 | Relaxed 的语义接近 |
| `weak` | 允许全部功能 | Permissive |

风险分级来自 Manager 文档：

| 风险等级 | 功能 |
| --- | --- |
| 高 | 通过 git URL 安装、pip 安装、安装非默认渠道节点、修复自定义节点 |
| 中 | 卸载/更新、安装默认渠道节点、恢复/删除快照、重启 |
| 低 | 更新 ComfyUI |

Desktop 文档给出的四档语义更直观：**Strict** 阻止所有节点包安装/更新/卸载；**Standard（推荐）** 只允许已注册节点包，阻止任意 git URL；**Relaxed** 在仅本机可访问时允许未注册来源；**Permissive** 允许所有风险等级。若使用 Public 网络模式并加了 `--listen`，Desktop 文档说明所有安全等级下节点包安装都会被阻止。不要把 `weak`/Permissive 当成解决安装失败的默认手段；先确认节点是否可信、是否必须。

网络模式：

| `network_mode` | 行为 |
| --- | --- |
| `public` | 使用公开节点数据库与网络 |
| `private` | 使用通过 `channel_url` 指定的私有节点数据库，缓存可用时离线工作 |
| `offline` | 不建立外网连接；只使用缓存；需要下载的安装/更新不可用 |

Desktop 还提供 **Personal cloud** 网络模式，文档说明它会解除 `--listen` 对安装的阻止，只应在你控制的机器上选择。

**不要把 Manager 的 `offline` 和 ComfyUI 的 `--offline` 混为一谈**：

- Manager 的 `network_mode = offline` 管的是 Manager 自己的注册表/下载行为，使用缓存，不访问外网。
- ComfyUI 的 `--offline` 是启动参数：给前端加严格的 Content-Security-Policy，阻止页面加载外部资源，并禁用 Partner Nodes（付费 API 节点）。它不替代 Manager 的网络模式。
- 只禁用 Partner Nodes、仍允许前端访问外网时，用 `--disable-partner-nodes`；`--disable-api-nodes` 是 `--offline` 的已弃用别名。

完整的离线运行通常是：模型和节点已提前安装，Manager 设 `offline`，启动加 `--offline`。这样即使是本地工作流，也不会误触发云端节点、外部字体或缩略图请求。验证方法：断网启动，检查启动日志、设置里的 Partner Nodes 状态，以及一个纯本地文生图工作流能否完成；本章未在本机实测该流程。

## 通过 Git / ZIP 安装自定义节点

三种方式如何选：

- **Manager（推荐）**：节点在 Registry 中时优先使用；它自动处理 `requirements.txt`，若仓库含 `install.py` 也会执行安装脚本，并提供版本选择和卸载。
- **Git clone**：节点未注册，或你需要锁定某个 commit 时使用。优点是可追踪版本，代价是依赖要自己装。
- **ZIP 下载**：无法使用 Git 或 Manager 时使用；缺少版本追踪，升级和回滚都更粗放，官方不推荐作为常规方式。

Git 安装流程（在 ComfyUI 虚拟环境中执行；未在本机实测，理论预期行为）：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/<author>/<node-repo>.git <node-folder-name>
cd <node-folder-name>
git rev-parse HEAD > COMMIT.txt
pip install -r requirements.txt
```

Windows Portable 要把 `pip` 换成嵌入式解释器：

```bat
..\..\python_embeded\python.exe -m pip install -r requirements.txt
```

ZIP 安装时，把压缩包解压后的**顶层目录**放进 `ComfyUI/custom_nodes/`，确认该目录里直接有节点的 `__init__.py` 或 `pyproject.toml`。常见错误是解压成 `custom_nodes/ComfyUI-Manager-main/`，或把文件直接散落在 `custom_nodes/`。随后安装 `requirements.txt`，重启 ComfyUI 并刷新浏览器。

验收清单：

1. 启动日志没有 `import failed` 或依赖缺失的 traceback。
2. Manager 的已安装列表能看到包，加载含该节点的 workflow 不再提示缺失。
3. 节点真的能运行，而不仅是出现在搜索里；依赖、模型、前端扩展任一缺失都可能让它“装上但跑不起来”。
4. 记录节点仓库 URL、commit 或 ZIP 哈希；Git 方式可用 `git rev-parse HEAD`，ZIP 方式至少记录下载 URL 与文件哈希。

## 更新、依赖冲突与快照回滚

更新 ComfyUI 或安装新节点前，先做快照，再动依赖。更新顺序建议：

1. 记录当前版本：ComfyUI 版本/commit、Python、PyTorch、GPU 驱动、自定义节点 commit、模型清单哈希。
2. 停止正在运行的 ComfyUI，创建快照（Desktop 或 Manager/手工备份）。
3. 更新核心代码与 `requirements.txt`；如核心版本要求新的 PyTorch/CUDA 构建，单独更新 PyTorch。
4. 更新或重新安装 Manager 依赖，启动并跑一个最小工作流。
5. 再逐个更新自定义节点；每更新一批就重启验证，出现问题立即停手。

**Desktop 快照**：构建页面的 **Snapshots** 页签记录 ComfyUI 版本、自定义节点和 Python 包；模型、输入、输出不在快照内。可点 **Create snapshot** 加标签，点 **Restore** 恢复；恢复时 Desktop 会先备份当前 build，停止运行中的 build，恢复后重启。用 **What changed in this snapshot** 查看节点和包的变化。带标签的快照不会被自动淘汰。

**Manager 旧 UI 快照**：在 Snapshot Manager 点 **Save snapshot**，恢复后在下一次启动生效；文档提示，非 Git 管理的自定义节点快照支持不完整。新版 Manager 的 `snapshots/` 位于 `<USER_DIRECTORY>/__manager/snapshots/`（版本差异以启动日志显示的路径为准）。

**手动备份最低集合**：

```bash
cd ComfyUI
git rev-parse HEAD > comfyui-commit.txt
python -m pip freeze > pip-freeze.txt
find custom_nodes -maxdepth 2 -name .git -type d -print
```

再复制一份 `extra_model_paths.yaml`、Manager 的 `config.ini`，以及每个自定义节点的 commit。模型如果已有 SHA256 清单，不必复制到快照里，但清单必须备份。

依赖冲突通常长这样：节点 A 的 `requirements.txt` 写了 `diffusers==0.x`，节点 B 要求 `diffusers>=0.y`；安装 A 时 pip 降级了共同依赖，B 下次导入就失败。处理顺序是：确认冲突包和两个节点要求的版本范围；查看 Manager 的 `downgrade_blacklist`、`pip_blacklist.list`、`pip_auto_fix.list` 是否已有保护；优先选兼容版本或替代节点；仍无法共存时，恢复快照并回到上一组可用版本，而不是在同一个环境里反复升降级。

## 失败案例

| 现象 | 常见原因 | 处理与预防 |
| --- | --- | --- |
| 模型列表出现多个几乎同名的文件，磁盘占用翻倍 | 同一文件被重复下载/改名，或不同构建各存一份 | 用 SHA256 找重复；保留规范路径；用 `extra_model_paths.yaml` 共享；改名后同步更新 workflow |
| 安装新节点后，旧节点导入失败或启动崩溃 | 依赖版本冲突、节点要求特定 PyTorch、前端扩展不兼容 | 先恢复快照；用 `--disable-all-custom-nodes` 隔离；再按 Ch 22 二分定位；必要时拆分环境 |
| 节点显示已安装，但拖进工作流无法执行 | ZIP 目录嵌套、依赖未装进当前环境、缺模型、未重启/刷新 | 检查 `custom_nodes/<folder>/__init__.py`；用同一解释器安装 requirements；看启动日志；重启后再测试 |
| 下载模型到一半失败，加载时报 header/反序列化错误 | 磁盘满、网络中断、文件不完整 | 用 `df -h` 与 `du -sh` 查空间；删临时文件和重复模型；重新下载并核对 SHA256 |
| 改了共享 YAML 后模型仍不出现 | 缩进错误、相对路径错、未重启、Desktop 未刷新 | 用 YAML 校验器检查缩进；先写绝对 `base_path`；保存后重启；Desktop 点 **Refresh status** |

## 底层机制：它是怎么运行的？

启动时，ComfyUI 按以下顺序建立“文件 → 节点”的映射：

```
读取 main.py 启动参数（--base-directory / --models-directory / --extra-model-paths-config）
        │
        ▼
folder_paths.py 注册每种模型类型的有序目录列表
        │
        ├── 默认 models/<type>/（含旧别名 unet/、clip/、t2i_adapter/）
        ├── extra_model_paths.yaml 追加的目录
        └── is_default 段改变默认下载/安装位置与列表顺序
        │
        ▼
扫描目录建立文件名列表（启动/刷新/请求触发）
        │
        ├── 节点加载器用列表填充下拉选项
        └── 工作流按文件名引用模型，而不是按绝对路径
```

自定义节点则是另一个阶段：ComfyUI 遍历 `custom_nodes/` 下的 Python 包，执行模块导入并读取 `NODE_CLASS_MAPPINGS` 注册节点。导入失败会出现在启动日志中，不会影响其他成功导入的节点，所以症状常是“部分节点消失/部分 workflow 缺节点”。若节点含前端扩展，浏览器还会加载对应的 JavaScript 文件；这就是为什么核心更新后会出现空白画布、预览消失等 UI 层故障，而不仅是后端 traceback。

Manager 的快照保存的是**环境状态**：核心版本、节点包和 Python 包，不是模型权重。因此它适合回滚“更新导致的依赖/节点故障”，不适合用来恢复误删的模型或输出；模型侧要靠哈希清单与共享库备份。

## 对比与取舍

| 方案 | 优点 | 代价 | 适用场景 |
| --- | --- | --- | --- |
| Manager 安装节点 | 自动处理依赖、版本选择、缺失检测 | 新 UI 只认 Registry；安全等级限制多 | 日常节点管理，优先选择 |
| Git clone | 可锁 commit，支持未注册节点 | 手动装依赖、需理解 Git | 复现实验、私有节点、固定版本 |
| ZIP 下载 | 无需 Git | 无版本历史、依赖手工、升级粗放 | 临时或离线救急 |
| 复制模型到各 build | 隔离彻底，删除不会影响别人 | 磁盘成倍占用、版本漂移 | 少量关键模型、完全隔离的 build |
| `extra_model_paths.yaml` 共享 | 省磁盘、统一更新 | 误删/误改会扩散，权限需规划 | 多实例、本地与 A1111 共享 |
| Desktop 快照 | 自动记录核心/节点/包，一键恢复 | 不含模型、输入、输出 | Desktop 构建的更新回滚 |
| `pip freeze` + commit 清单 | 可读、可放入 Git、跨平台 | 恢复需要手工步骤 | 手动安装、无 Desktop 的环境 |

## 踩雷集锦

- **错误直觉 → 正确认识**：模型文件放进 `models/` 就一定能用。**正确认识**：类型目录必须匹配加载器；v0.49.0 用不同目录区分 checkpoint、diffusion model、text encoder、VAE，放错目录会看不到或加载失败。
- **错误直觉 → 正确认识**：文件名一样就是同一个模型。**正确认识**：是否相同由内容哈希决定；同名不同哈希是不同权重，同哈希不同名是重复文件。工作流引用文件名，改名要同步更新。
- **错误直觉 → 正确认识**：Manager 安全等级设成 `weak` 就能解决节点安装失败。**正确认识**：先判断节点是否在 Registry、是否可信、网络模式是否阻止下载；`weak`/Permissive 会放开高风险功能，只应在你控制的机器上临时使用。
- **错误直觉 → 正确认识**：`--offline` 会让 ComfyUI 完全不读写网络，所以 Manager 也会离线。**正确认识**：`--offline` 管前端 CSP 与 Partner Nodes；Manager 的离线由 `network_mode = offline` 控制。
- **错误直觉 → 正确认识**：Desktop 快照能连模型一起恢复。**正确认识**：快照只覆盖核心版本、自定义节点和 Python 包；模型、输入、输出要另建哈希清单与备份。
- **错误直觉 → 正确认识**：更新 ComfyUI 后报错，重装就能解决。**正确认识**：先恢复快照定位是哪一层变化，再决定是回退核心、回退节点，还是单独调整 PyTorch 版本。

## 进阶：再往深一层

把“可复现”从口头约定变成机器可读的锁文件：为每个交付 workflow 保存一份 `environment.lock.json`，记录 ComfyUI commit、Python/PyTorch 版本、每个自定义节点的仓库与 commit、每个模型文件的目录类型、文件名、SHA256 与来源。这样换机器或交接给别人时，能按字段逐项核对，而不是靠记忆。

ComfyUI 自己在比较重复文件名/内容时默认使用 `sha256`（`--default-hashing-function` 的默认值也是 `sha256`，可选 `md5`、`sha1`、`sha512`），但**你的发布清单仍应固定 SHA256**，不要因为排查性能问题临时改成更弱的哈希。

Manager 还提供 `cm-cli`，可在不打开图形界面的情况下调用部分管理功能，适合无头环境和自动化；但自动化安装同样受安全等级和网络模式约束。把共享模型目录放在只读挂载上、把下载目录和缓存目录分开，是比“谁都可以往共享库里写”更稳的长期方案。

## 动手练习

1. 按照 v0.49.0 目录表，列出你机器上 `models/` 下已有的目录与文件；把当前没有使用的目录也记下来。验收：能说出每个文件属于哪种加载器。
2. 选 3 个模型文件生成 SHA256 清单，故意复制其中一个并改名，用哈希找出重复文件。验收：清单能指出重复项，并给出清理后的规范文件名。
3. 创建 `extra_model_paths.yaml`，接入一个外部共享目录，重启后确认加载器下拉中出现该目录的模型。验收：修改前有备份，Desktop 能在 Folders 页看到 **YAML** 行。
4. 在 Desktop 或 Manager 中创建一个带标签的快照，安装/更新一个自定义节点后再恢复。验收：能说明快照包含什么、不包含什么，并跑通一个最小 workflow。
5. 启用 `--offline`（并检查 Manager `network_mode`），确认 Partner Nodes 不再出现，纯本地 workflow 仍可运行。验收：记录启动命令与验证结果；不要把未实测结果写成已通过。

## 本章重点整理

- v0.49.0 的模型必须放进对应 `models/<type>/`；`unet/` 与 `diffusion_models/`、`clip/` 与 `text_encoders/`、`t2i_adapter/` 与 `controlnet/` 是兼容旧路径。
- 工作流引用模型文件名；SHA256 用来验证内容、识别重复，不代替来源与许可证核查。
- `extra_model_paths.yaml` 用 `base_path` + 相对目录追加搜索路径；Desktop 在 **Storage** / **Folders** 查看或管理目录，改 YAML 后要重启。
- Manager 在 Desktop 默认启用；Portable/手动安装需装 `manager_requirements.txt` 并以 `--enable-manager` 启动。
- 新 Manager UI 只支持 Registry；未注册节点走 Git 或 ZIP，依赖必须装进当前 ComfyUI 的 Python 环境。
- 安全等级控制可执行风险；`--listen` 与公共网络模式会进一步限制安装。`--offline` 与 Manager `network_mode = offline` 是两层不同的离线控制。
- 更新前留快照；Desktop 快照不含模型；依赖冲突时先恢复环境，再逐个定位节点。
- 磁盘满会伪装成模型损坏、下载失败或更新失败；先看剩余空间和重复文件。

## 自我检核

- [ ] 不看笔记，能画出 `models/`、`custom_nodes/`、Python 环境与 `extra_model_paths.yaml` 的关系图吗？
- [ ] 给定一个文件 `models/controlnet/xxx.safetensors`，你能说出它应由哪类加载器读取吗？如果放进 `loras/` 会发生什么？
- [ ] 为什么 SHA256 相同不代表两个模型文件可以随意互换文件名？工作流引用的是哪一层信息？
- [ ] `extra_model_paths.yaml` 中 `base_path` 和 `is_default` 各自改变什么？修改后为什么要重启？
- [ ] Manager 的 `offline`、ComfyUI 的 `--offline` 与 `--disable-partner-nodes` 各控制什么？
- [ ] Desktop 快照不包含哪些内容？如果误删模型，应该靠什么恢复？
- [ ] 安装一个自定义节点后启动报 `import failed`，你会按什么顺序检查目录结构、Python 环境和依赖版本？
- [ ] 你能为一份交付工作流写出环境锁文件需要记录的最小字段吗？

## 延伸阅读

- **[ComfyUI Models: Files, Folders, and Loader Nodes](https://docs.comfy.org/basic-concepts/models)**
  - 读“Models in plain terms / Adding Extra Model Paths / Common issues”；能把模型目录、共享路径和 Desktop Storage 入口串起来。前提：已安装过 ComfyUI 并见过加载节点。
- **[ComfyUI-Manager Configuration](https://docs.comfy.org/manager/configuration)**
  - 读“Configuration paths / Config.ini options / Security levels / Network modes”；掌握 `config.ini`、风险分级和 `__manager/` 路径。前提：已启用 Manager 或准备启用。
- **[ComfyUI-Manager Installation](https://docs.comfy.org/manager/install)**
  - 读 Desktop、Portable、Manual install 三节与命令行选项；对照你当前安装方式启用 Manager。前提：能打开终端与虚拟环境。
- **[Snapshots in Comfy Desktop](https://docs.comfy.org/installation/desktop/usage/build-snapshots)**
  - 读“Save and restore snapshots / Restore a snapshot / Export, import, and delete snapshots”；理解快照覆盖范围与恢复行为。前提：使用 Comfy Desktop。
- **[ComfyUI v0.49.0 folder_paths.py](https://github.com/Comfy-Org/ComfyUI/blob/v0.49.0/folder_paths.py)**
  - 读开头 `folder_names_and_paths` 与 `supported_pt_extensions`；确认目录别名和扩展名清单。前提：能阅读简单 Python 字典定义。

→ [Ch 22 排错与 8GB 性能工程：日志、OOM、隔离与基准](./22-troubleshooting-and-performance.md)
