# Ch 22 排错与 8GB 性能工程：日志、OOM、隔离与基准

> **目标**：建立按层定位故障的习惯；会读控制台、Logs 与 Show report；能隔离自定义节点、处理缺模型/类型不匹配/CUDA OOM/黑图；能在 8GB 显存上控制分辨率、帧数、量化与 offload，并用固定基准验证改动是否真的更快。

> **环境**：本章以 ComfyUI v0.49.0（2026-12-15）、docs.comfy.org 与 v0.49.0 README 在 2026-12-17 的内容为基线。本机没有 ComfyUI 运行时和可用 NVIDIA 驱动；任何控制台输出、耗时、显存数字与修复结果都标注“未在本机实测，理论预期行为”，并给出在你的机器上验证的步骤。

## 为什么需要这个？

ComfyUI 的报错表面上都在说“运行失败”，实际上可能来自五个完全不同的层：Python/PyTorch 环境、核心或自定义节点、模型文件、显存/内存，以及前端扩展。把它们混在一起排查，就会出现“重装三次”“把所有性能 flag 都加上”“删掉所有节点”这类高成本动作，问题却还在。

ComfyUI v0.49.0 的 README 在 2026-12 直接给了两条反直觉提醒：**移除 GGUF 自定义节点与 GGUF 模型，改用原生量化格式；移除那些声称提升性能的命令行参数**。官方还发现大量问题来自自定义节点，因此排错顺序应该是：先拿到完整错误，再隔离变量，最后才改参数或换模型。

## 先建立直觉

把一次失败拆成一条从启动到输出的链路：

```
浏览器点击 Run
   │
   ├─ 前端层：节点定义、扩展 JS、连线类型、表单值
   │      └─ 症状：空白界面、节点缺失、连线接不上
   ├─ 服务层：启动、队列、校验、路由
   │      └─ 症状：服务起不来、Prompt execution failed、400 校验错误
   ├─ 节点层：core / custom_nodes / Python import
   │      └─ 症状：import failed、缺节点、执行到某节点报错
   ├─ 模型层：目录、文件名、格式、架构、VAE 匹配
   │      └─ 症状：Value not in list、channel mismatch、反序列化失败
   ├─ 资源层：显存 VRAM、内存 RAM、磁盘、offload
   │      └─ 症状：CUDA out of memory、系统卡死、磁盘满
   └─ 输出层：解码、精度、黑图、文件写入
          └─ 症状：全黑图、花图、保存失败
```

先定义几个词：

- **显存（VRAM）**：GPU 板载内存，模型权重、激活值和中间张量都要占用；不够时会出现 `CUDA out of memory`。
- **内存（RAM）**：主机内存，用于加载权重、存放 CPU offload 的模型和缓存；RAM 也会被占满，症状可能是系统卡顿或进程被杀。
- **offload**：把暂时不用的权重从 VRAM 移到 RAM（或磁盘）腾出显存，需要时再搬回来；它会增加传输时间。
- **动态显存（dynamic VRAM）**：v0.49.0 在支持的 NVIDIA/ROCm 环境自动启用，根据运行时内存压力动态加载、卸载权重；异步权重 offload 默认在 NVIDIA/AMD 启用，用额外流把传输和计算重叠。
- **校验错误 vs 执行错误**：`/prompt` 在入队前校验节点和输入；校验失败直接返回 400。节点真正运行后抛出的异常，则出现在执行报告、WebSocket `execution_error` 与日志中。

## 分层定位：先判定问题在哪一层

### 1. 收集证据：控制台、Logs 与 Show report

不同安装方式看日志的位置不同：

| 安装方式 | 日志入口 | 说明 |
| --- | --- | --- |
| 手动 / Portable | 启动终端窗口 | 启动信息、`import failed`、traceback、执行耗时都在这里 |
| 自托管 / Desktop | 底部面板 **Logs** | 默认 `Ctrl` + `` ` `` 切换 Logs 标签，实时显示后端输出 |
| Desktop | 底部面板 **Terminal** | 内置终端，可执行命令，但不等同于自动抓取的 Logs |
| 浏览器前端 | 开发者工具 Console（F12） | 查看前端扩展、资源加载、WebSocket 错误；与后端 traceback 分开看 |
| 执行失败弹窗 | **Show report** | 官方排错文档要求先点开读取详细错误，而不是只看“Prompt execution failed” |

读日志时抓三样东西：**最早的错误行**（不是后面连带的几百行）、**出错节点/类名**、**完整 traceback 的最后一层调用**。如果日志被 `--dont-print-server` 隐藏，调试时先去掉这个参数。不要只截一句 `Error occurred` 就发问，节点 ID 和异常类型往往决定排查方向。

### 2. 环境层：先确认 Python、PyTorch 与 CUDA

在启动 ComfyUI 的**同一个 Python 环境**里运行：

```bash
python --version
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"
nvidia-smi
```

`nvidia-smi` 能显示驱动与 GPU，不代表 PyTorch 一定能用 CUDA。排查顺序：

- `nvidia-smi` 失败：驱动或硬件层问题，先修驱动。
- `nvidia-smi` 正常、`torch.cuda.is_available()` 为 `False`：检查是否在正确的虚拟环境、是否装了 CPU 版 PyTorch、PyTorch 构建是否匹配 CUDA/驱动。
- 官方 v0.49.0 README 要求 NVIDIA 20 系及以上使用 cu130 或以上构建，PyTorch 最低支持 2.7；排错文档同时提醒，2026-12 时 NVIDIA 20 系及以上应使用 cu130 与 580 系列或更新的驱动。驱动/PyTorch 版本会变，执行前以当前官方文档为准。
- 报 `libcuda.so.1`、`libnccl.so` 等找不到时，再看 `LD_LIBRARY_PATH` 与 PyTorch 自带的 NVIDIA 库路径，见官方 Troubleshooting 的 Linux-Specific Issues。

### 3. 启动失败、卡死与排队

启动失败时不要先改模型：先确认端口是否被占用（默认 `8188`）、上次进程是否还活着、磁盘是否已满、是否有半截下载的模型或损坏的节点目录。启动卡在扫描自定义节点时，用 `--disable-all-custom-nodes` 能快速区分“扫描/导入节点”与“核心启动”。

点击 Run 后没有反应时，依次看：浏览器是否连上 WebSocket、底部 Logs 是否出现 `got prompt`、队列里是否有任务、显存是否已被其他程序占满。若是队列里有别的任务，本任务只是排队；若是模型正在从磁盘加载，SSD/HDD 与首次加载会明显影响等待时间。把这些状态和“真的 OOM”区分开，能避免误删模型或乱加 flag。

## 六类高频故障

### 缺模型

典型校验错误来自官方 Model Issues：

```text
Prompt execution failed
Prompt outputs failed validation:
CheckpointLoaderSimple:
- Value not in list: ckpt_name: 'model-name.safetensors' not in []
```

它表示加载节点的候选列表里没有这个文件名。依次检查：文件是否在正确类型目录（Ch 21）、ComfyUI 是否重启/刷新过、文件名是否与工作流完全一致（大小写、空格、扩展名）、是否被 `extra_model_paths.yaml` 指到了别的目录。不要通过改名来“骗过”加载器；如果确实是另一个模型，更新工作流的模型选择。

### 缺节点或导入失败

症状是加载 workflow 时提示缺失节点，或启动日志出现 `import failed`。先区分两种情况：

- **核心节点缺失**：ComfyUI 版本较旧，更新核心或找该节点所属版本。
- **自定义节点缺失/导入失败**：节点包没装、目录结构错误、Python 依赖缺失、前端扩展不兼容。用下节的隔离流程判断。

### 类型不匹配

这里有两种“类型”：

1. **图连线类型不匹配**：节点输出是 `IMAGE`，下游需要 `MASK` 或 `LATENT`。ComfyUI 用颜色区分数据类型，只有兼容类型才能连接。检查端口类型，不要试图用中转节点硬接；需要转换时使用明确的转换节点。
2. **张量/架构不匹配**：来自不同模型家族混用。官方 Model Issues 给出的例子包括：

```text
Given groups=1, weight of size [64, 4, 3, 3], expected input[1, 16, 128, 128] to have 4 channels, but got 16 channels instead
mat1 and mat2 shapes cannot be multiplied (154x2048 and 768x320)
```

官方文档说明：SD1.5 与 SDXL 使用 4 通道潜空间，Flux 使用 16 通道；ControlNet 必须与基础模型同架构。看到 `4 channels` 与 `16 channels` 冲突时，优先怀疑 VAE 或模型家族配错，而不是采样器。

### CUDA OOM（显存不足）

`RuntimeError: CUDA out of memory` 是 VRAM 分配失败。先区分：

- 单次张量太大：降低分辨率、帧数、`batch_size`，或减少一次性解码的序列长度。
- 峰值由额外模型造成：同时加载了多个大模型、放大模型或视频 VAE；用 Edit → **Unload Models** / **Unload Models and Execution Cache** 释放，或分段执行。
- 其他程序占用显存：关闭游戏、浏览器硬件加速、其他推理进程；看 `nvidia-smi`。
- RAM 不足导致 offload 失败：系统内存不足时，模型无法搬到 CPU 侧，表现可能是卡死或进程被杀；降低并发与缓存，检查页面文件/swap。

### CUDA 不可用

启动日志里出现 `CUDA available: False` 或 torch 退回 CPU，按“环境层”检查虚拟环境、PyTorch 构建与驱动。不要在 CUDA 不可用时用 `--cpu` 硬跑视频模型还期待可用耗时；CPU 模式是兜底，不是性能方案。Apple Silicon 用 MPS，AMD 用 ROCm，Intel 用 XPU，各自检查官方对应安装矩阵。

### 黑图

官方启动参数文档明确提到两类与黑图有关的线索：`--fp16-vae` 可能造成黑图；`--force-upcast-attention` 的说明是“如果它修复了黑图请报告”。因此先检查：VAE 是否与主模型匹配、是否误开了 `--fp16-vae`、是否用了不兼容的自定义量化/采样节点。可用 `--fp32-vae`（或不用 fp16 VAE）做对照；如果只在某个自定义节点后出现，按节点隔离流程排查。不要先用“调高 CFG”掩盖问题。

### 排查顺序速查表

| 现象 | 先看什么 | 再验证什么 |
| --- | --- | --- |
| 服务启动就退出 | 终端/Logs 最早的 traceback、Python/PyTorch 版本 | 禁用自定义节点后再启动；检查驱动与 CUDA |
| 页面空白或控件错位 | 浏览器 Console、前端扩展开关 | 禁用第三方扩展；更新或回退节点 |
| 加载 workflow 就提示缺节点 | `import failed`、`custom_nodes` 目录层级 | 用 `--disable-all-custom-nodes` 判断是否节点引起 |
| 点 Run 立即弹校验错误 | Show report 中的 `node_errors` | 模型文件名/目录、输入类型、下拉候选 |
| 运行到中途报张量形状错误 | 出错节点、通道数、模型家族 | VAE、ControlNet、文本编码器是否同架构 |
| 运行到中途报 CUDA OOM | `nvidia-smi`、当前分辨率/帧数/batch | 先降计算量，再测试 offload 参数 |
| 生成黑图或花图 | VAE 匹配、`--fp16-vae`、自定义节点 | 用 fp32 VAE/关闭节点做对照 |
| 长时间排队或卡住 | `/queue`、是否并发运行其他 build | 中断任务、检查是否在等待大文件/磁盘 I/O |
| 下载模型后被判损坏 | 文件大小、磁盘余量、SHA256 | 重新下载并校验；清理重复模型与 temp |

## 隔离自定义节点：官方推荐流程

### 第一步：禁用全部自定义节点

官方 Troubleshooting 推荐先启动时加 `--disable-all-custom-nodes`：

```bash
cd ComfyUI
python main.py --disable-all-custom-nodes
```

Windows Portable 可复制 `run_nvidia_gpu.bat` 为 `run_nvidia_gpu_disable_custom_nodes.bat`，把启动行改成：

```bat
.\python_embeded\python.exe -s ComfyUI\main.py --disable-all-custom-nodes --windows-standalone-build
pause
```

Desktop 也可从设置菜单以禁用自定义节点的方式启动，或手动运行服务。需要保留某个节点做对照时，用 `--whitelist-custom-nodes`：

```bash
python main.py --disable-all-custom-nodes --whitelist-custom-nodes ComfyUI-Manager
```

判定规则：

- 禁用后问题消失：问题来自自定义节点或其前端扩展。
- 禁用后问题仍在：问题在核心、模型、驱动或资源层，继续按分层定位。

### 第二步：先查前端扩展，再二分后端节点

官方自定义节点排错文档建议先处理**带前端扩展的节点**，因为它们最常见的故障是空白界面、预览消失、连线异常、节点错位，根源是前端更新后扩展未适配。

1. 在设置里打开 **Extensions**，禁用全部第三方前端扩展，重启 ComfyUI。
2. 若问题消失，用二分法每次启用一半扩展，刷新/重启后测试，直到定位到具体扩展。
3. 若问题仍在，回到后端：备份 `custom_nodes/`，把其中一半目录移到临时目录，启动测试。
4. 问题仍在，说明故障在留下的那一半；问题消失，说明在移走的那一半。反复二分，直到单个节点。
5. 定位后按“更新节点 → 替换节点 → 向作者报告 → 移除或禁用”的顺序处理。

不要直接永久删除节点目录；先移动到临时目录并保留备份。排错期间不要让 Manager 自动更新全部节点，否则变量会再次混在一起。官方文档也提示，先测试内置默认工作流，再测试你的自定义工作流，以区分“核心坏了”还是“这个 workflow 的依赖没装”。

## 显存与性能启动参数

v0.49.0 的启动参数分组很严格。先看互斥关系，再看单个参数：

- **VRAM 模式互斥**：`--gpu-only`、`--highvram`、`--lowvram`、`--novram`、`--cpu` 只能选一个。
- **缓存模式互斥**：`--cache-ram`、`--cache-classic`、`--high-ram`、`--cache-lru`、`--cache-none` 只能选一个。
- **注意力后端互斥**：`--use-split-cross-attention`、`--use-quad-cross-attention`、`--use-pytorch-cross-attention`、`--use-sage-attention`、`--use-flash-attention`、`--use-ck-attention` 只能选一个。
- **upcast 互斥**：`--force-upcast-attention` 与 `--dont-upcast-attention` 不能同时用；后者只用于调试。

常用显存/内存参数：

| 参数 | 默认/条件 | 作用 | 副作用与注意 |
| --- | --- | --- | --- |
| `--lowvram` | 关闭 | 未启用动态显存时，把文本编码器等放到 CPU | **启用动态显存时没有效果**；不会自动把大模型切成任意大小 |
| `--novram` | 关闭 | `--lowvram` 仍不够时的最小显存模式 | 会关闭动态显存路径，依赖估算式加载；速度明显下降 |
| `--cpu` | 关闭 | 全部在 CPU 上跑 | 很慢；仅作最后兜底，不能代表 GPU 性能 |
| `--gpu-only` | 关闭 | 全部放 GPU | 8GB 上更容易 OOM，不是省显存方案 |
| `--highvram` | 关闭 | 模型用后不卸载，留在 GPU | 适合大显存；8GB 上容易挤爆 |
| `--reserve-vram GB` | 由 OS 决定 | 为系统/其他软件预留显存 | 不提升速度；预留过多会减少可用显存 |
| `--vram-headroom GB` | `0` | 动态显存在默认余量之上再保留的空闲显存 | 给桌面/其他程序留空间，代价是模型可用显存更少 |
| `--cache-none` | 关闭 | 降低 RAM/VRAM，缓存关闭 | 每次运行重新执行每个节点，明显变慢；调试缓存问题时用 |
| `--disable-smart-memory` | 关闭 | 更积极地把模型 offload 到 RAM | 省 VRAM 但增加 RAM 与传输压力；RAM 小时可能更糟 |
| `--async-offload [N]` | NVIDIA/AMD 默认启用（默认 2 流） | 异步权重 offload | 增加流与内存复杂度；已默认开启时通常不需要手动加 |
| `--disable-async-offload` | 关闭 | 关闭异步 offload | 用于排查兼容/稳定性问题，可能变慢 |
| `--disable-dynamic-vram` | 关闭 | 关闭动态显存，改用估算式加载 | 只有需要对比旧行为或排查问题时才用 |
| `--enable-dynamic-vram` | NVIDIA 自动、ROCm 7.14+ 自动 | 在不默认支持的平台强制开启 | 可能受驱动/显存管理影响，需实测 |
| `--fast-disk` / `--disable-fast-disk` | 自动检测 | 强制/禁用磁盘后备动态加载 | 只有所有模型在快 NVMe 上才可能更快；HDD 上会拖慢 |
| `--cpu-vae` | 关闭 | VAE 解码放到 CPU | 省显存，但显著增加解码时间；可作为黑图/显存排查对照 |

## 2026-12 官方提醒：不要乱加性能 flag

v0.49.0 README 的 Troubleshooting 段在 2026-12 写明：

1. NVIDIA 用户确认使用 cu130 或以上 PyTorch（20 系及以上；PyTorch 超过 6 个月建议更新）。
2. **移除所有 GGUF 相关节点和模型，并从系统中彻底删除**；官方称改用 convrot int8、w6a8 等原生格式“会快 2 倍以上”。这是官方在其测试环境中的表述，不是所有 8GB 卡的保证；你应记录自己的对照基准。
3. 用 `--disable-all-custom-nodes` 排除自定义节点；临时重命名 `custom_nodes` 目录也可行。
4. **移除所有命令行 flag**。官方原话指出，人们声称能提高性能的 flag 往往让结果更慢。

官方排错页的措辞更细：保留你真正需要的 flag，例如远程访问用的 `--listen`，或让工作流刚好放进硬件的显存参数。性能 flag 不是“叠得越多越快”，而是会改变缓存、精度、注意力实现或 offload 路径，可能互相抵消。

## 8GB 显存工程：分辨率、帧数、量化、offload 与分段

下面是从 8GB 机器起步的**规划起点，不是官方性能保证**。每改一项都要用后面的基准方法实测。

| 维度 | 规划起点 | 调整方法 | 主要代价 |
| --- | --- | --- | --- |
| 图像分辨率 | 先跑模板原生尺寸；SD1.5 可从 512×512 起，SDXL 从模板默认尺寸起 | 宽高按 8 的倍数对齐（常见 VAE 下采样倍率为 8），每次小步增减；高分辨率用两阶段放大 | 像素数近似按面积增长，显存与时间上升 |
| 视频帧数 | 从短片段起测，例如 16 帧，再按 8 或 16 帧递增 | 先保证单镜头能跑，再增加帧数；长片用分镜/分段，后处理插帧见 Ch 18 | 时序注意力随帧数增长，帧数不是线性成本 |
| 批量大小 | `batch_size=1` 起测 | 优先减少同时解码的帧/图数量，不用大 batch 换吞吐 | `batch_size` 会让多个样本同时占用显存 |
| 量化/精度 | 优先模型自带的原生支持格式 | 对比 fp16/bf16/fp8 与原生 int8/w6a8；固定同一模型家族再比较 | 量化影响质量与速度，必须用固定种子对比 |
| offload | 保留默认动态显存与异步 offload | 仍 OOM 时减少工作量；需要时试 `--reserve-vram`、`--disable-smart-memory`、`--novram` | offload 增加 RAM/磁盘传输，速度下降 |
| 分段策略 | 先降分辨率，再降帧数，最后切分模型/解码 | 放大分两遍；视频按镜头切段；VAE 解码分块/分批复核节点是否支持 | 分段增加拼接、一致性和管理成本 |

经验顺序是：**先减少计算量（分辨率/帧数/batch），再处理量化，最后才动 offload 与缓存参数**。先加 flag 再降分辨率，你会分不清收益来自哪里。

### 8GB 的三档起步策略

**档位 A：先建立可运行基线。** 保持默认启动参数，选官方模板或一条已验证的单图工作流，`batch_size=1`，不改 offload，不装新节点。目标不是最快，而是确认“这套模型和 VAE 能在这张卡上完成一次正确输出”。记录模型量化、分辨率、耗时与峰值显存，之后所有改动都和这份基线比。

**档位 B：视频或长序列。** 把“镜头长度”和“单次执行帧数”分开看：先做短片段测试，确认单次执行帧数能放下，再通过分镜或多段生成扩展时长；不要用 `batch_size` 一次塞入多段视频。若模板要求特定分辨率与帧数对齐，以模板为准；减少帧数时同步检查音频、首尾帧和时序控制节点是否仍成立。

**档位 C：显存紧张但必须运行。** 依次尝试：降分辨率 → 降帧数/batch → 换更省显存的量化格式 → 用 `--reserve-vram` 给系统留空间（示例值按桌面和其他程序占用调整，不是固定推荐值）→ 最后再对比 `--disable-smart-memory` 或 `--novram`。每次只改一项，并观察 RAM 是否反而成为瓶颈。若系统开始频繁换页、卡死，说明 offload 把压力转移到了主机内存，应回退上一档。

## 建立基准：固定工作流、秒数、峰值显存与输出尺寸

没有基准的“感觉更快”不可信。最小基准协议：

1. **固定工作流**：保存一份专用基准 workflow（UI JSON），并导出 API JSON 作为实际运行输入；不要拿正在编辑的图直接测。
2. **固定变量**：模型文件与 SHA256、量化格式、采样器、步数、CFG、分辨率、帧数、`batch_size`、seed（或固定种子列表）。
3. **隔离机器**：关闭游戏、视频导出、其他 ComfyUI/推理进程；笔记本接电源，避免降频；不要在后台下载大模型。
4. **预热**：先跑 1 次不计入结果，让模型加载与缓存进入稳定状态。
5. **重复测量**：至少测 3–5 次；记录每次耗时，报告中位数与范围，不只报最快一次。
6. **记录峰值显存**：在另一个终端运行 `nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 1`（本机未实测）。1 秒轮询可能错过瞬时峰值，把它当作下界；关键结论要重复运行并观察趋势。
7. **记录输出尺寸**：图片记录宽×高与张数；视频记录宽×高、帧数、FPS 与时长。仅看文件大小无法判断是否真的生成了同样规格。

基准记录表：

| 日期 | 版本/commit | GPU/驱动 | 模型+量化 | 分辨率/帧数 | seed | 暖机 | 各次耗时(s) | 中位数(s) | 峰值显存(GB) | 输出规格 | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

Desktop 用户可以使用官方 **Performance tests**：它会在独立会话中启动 build，先跑 Warm-up runs（默认 1），再跑 Measured runs（默认 5），每次自动递增 seed 以避免命中缓存，并保存系统信息和结果；**Benchmarks** 页可比较不同 build/GPU 的中位数、范围与基线。官方文档特别说明：导入自定义 workflow 必须是 **API format**，否则会报 “The selected file is not a ComfyUI API-format workflow.”。这正好说明 API JSON 与 UI workflow JSON 的区别，Ch 23–24 会展开。

## 如何写 bug report

先查 GitHub Issues、Forum、Discord，确认不是已知问题；再用默认工作流和 `--disable-all-custom-nodes` 做最小复现。报告位置：

| 问题类型 | 去哪里报 |
| --- | --- |
| ComfyUI 核心 | `Comfy-Org/ComfyUI` GitHub Issues |
| Comfy Desktop | `Comfy-Org/Comfy-Desktop` GitHub Issues |
| 前端/界面 | `Comfy-Org/ComfyUI_frontend` GitHub Issues |
| 自定义节点 | 对应节点仓库的 Issues，附上节点版本 |

最小报告模板：

```text
标题：<操作> 导致 <具体错误>（v0.49.0 / Windows Portable）

环境：
- OS：
- 安装方式：Desktop / Portable / Manual / 其他
- ComfyUI 版本或 commit：
- Python / PyTorch / CUDA available / torch.version.cuda：
- GPU 型号与驱动版本：

复现步骤：
1. 启动命令（完整参数）：
2. 加载的工作流（附 JSON 或最小节点图）：
3. 点击 Run 后的实际结果：
4. 期望结果：

错误证据：
- 完整 traceback 首段与最后一层调用：
- Show report / Logs 里的关键信息：
- 是否用 --disable-all-custom-nodes 复现：是/否
- 已安装自定义节点列表（含版本/commit）：
- 最近改动：更新核心、更新 PyTorch、安装节点、换模型等
```

日志里可能包含本地用户名、路径或 API key；提交前脱敏。没有最小复现和版本信息的报告，维护者通常无法判断问题属于哪一层。

## 失败案例

- **OOM 后把所有性能 flag 都加上**：`--lowvram` 在动态显存下可能无效，`--gpu-only`/`--highvram` 又往反方向走；先降分辨率和帧数，再逐个变量测。
- **看到黑图就换采样器**：先检查 VAE 是否匹配、是否开了 `--fp16-vae`；官方把黑图与 fp16 VAE、attention upcasting 联系起来。
- **把 `import failed` 当成模型问题**：这是节点导入失败，先看目录、依赖和前端扩展；用 `--disable-all-custom-nodes` 隔离更快。
- **把 `--cache-none` 当性能优化**：它降低 RAM/VRAM，但每次重新执行所有节点，速度更慢；只在排查缓存或极端内存时用。
- **用随机 seed、冷启动、后台视频导出做基准**：变量混在一起，结果没法比较；固定工作流、预热、重复测量、记录峰值显存。

## 底层机制：它是怎么运行的？

一次排错要理解三个分界：

```
1. /prompt 入队前校验
   节点类是否存在 → 输入名/类型是否正确 → 下拉值是否存在（模型文件名在此检查）
   失败：返回 400 与 error/node_errors，尚未开始 GPU 计算
        │
        ▼
2. 执行引擎按依赖执行节点
   命中缓存则跳过；否则调用节点函数
   模型加载/卸载由内存管理模块决定
        │
        ├─ 运行时异常 → execution_error / 控制台 traceback
        ├─ 被中断 → execution_interrupted
        └─ 完成 → execution_success / history 输出
        │
        ▼
3. 内存管理
   动态显存：根据显存压力流式加载权重，必要时 offload 到 RAM/磁盘
   异步 offload：用额外流把搬运与计算重叠
   缓存策略：决定节点结果是否保留，以及占用多少 RAM/VRAM
```

这解释了为什么“模型没放对”通常在校验阶段就失败，而“架构不匹配”在真正加载权重或解码时才报张量形状错误；也解释了为什么缓存参数会影响显存，却不会改变单个节点的数学结果。

## 对比与取舍

| 方案 | 省显存 | 速度 | 质量风险 | 适用场景 |
| --- | --- | --- | --- | --- |
| 降分辨率/帧数 | 直接且可控 | 通常更快 | 依赖模型，可能细节下降 | 首选的第一步 |
| 减小 `batch_size` | 明显 | 吞吐可能下降 | 低 | 批量图/视频同时解码 |
| 原生量化格式 | 明显 | 取决于硬件与内核 | 需固定 seed 比较 | 8GB 上跑大模型 |
| GGUF 自定义节点 | 取决于实现 | 官方 2026-12 建议移除 | 自定义链路复杂 | 不建议作为新工作流默认 |
| 动态显存 + 异步 offload | 默认生效 | 通常优于完全卸载 | 依赖内存/磁盘 | 8GB 基础知识 |
| `--cache-none` | 降 RAM/VRAM | 变慢 | 低 | 调试缓存/内存极限 |
| 分段执行 | 可把峰值切小 | 总时间增加 | 拼接/一致性需检查 | 视频长镜头、超大图 |
| GPU 升级/云端 | 根本解决 | 取决于租用规格 | 低 | 本地优化到边界后 |

## 踩雷集锦

- **错误直觉 → 正确认识**：遇到 OOM 就加 `--lowvram`。**正确认识**：v0.49.0 的动态显存默认启用时 `--lowvram` 没有效果；先减少工作量，必要时再按文档测试关闭动态显存或 `--novram`。
- **错误直觉 → 正确认识**：`--cache-none` 能清掉占用的显存让生成更快。**正确认识**：它降低缓存占用但强制每个节点重新执行，速度更慢。
- **错误直觉 → 正确认识**：控制台最后一行就是根因。**正确认识**：抓最早的异常、出错节点与 traceback 最后一层；Show report 和 Logs 往往比弹窗摘要更完整。
- **错误直觉 → 正确认识**：缺节点就重装 ComfyUI。**正确认识**：先用 `--disable-all-custom-nodes` 判断是否自定义节点引起，再二分定位；核心缺失和自定义节点缺失处理方式不同。
- **错误直觉 → 正确认识**：跑一次更快就是优化成功。**正确认识**：预热、固定 seed、重复测量、记录峰值显存和输出规格，才能排除缓存、后台程序和降频的影响。
- **错误直觉 → 正确认识**：GGUF 一定比原生格式省显存且更快。**正确认识**：官方 2026-12 的 v0.49.0 README 明确建议移除 GGUF 节点与模型，改用原生格式；是否适合你的硬件要以固定基准验证。

## 进阶：再往深一层

- `--fast` 会启用实验性优化，可能影响质量或稳定性；单独使用会启用全部项目。生产工作流不要默认加它。
- `--deterministic` 让 PyTorch 尽量使用确定性算法，但官方明确说明它不能保证所有情况下图片完全一致；速度也更慢。
- 注意力后端参数互斥，且部分依赖特定硬件；`--force-upcast-attention` 可用于排查黑图，`--dont-upcast-attention` 只用于调试。
- `--max-concurrent-workflows` 默认是 1（v0.49.0），并发会显著增加显存与排队复杂度；8GB 上不要为了“吞吐”随意调大。
- 内存不足时，除了显存参数，还要看系统 RAM、交换空间/页面文件、模型所在磁盘类型；`--fast-disk` 只在快 NVMe 上才可能带来收益。
- 用 `--debug-hang` 可以在 Ctrl-C 时输出栈信息，用于定位卡死；它不解决显存不足。
- 排查完成后删掉临时 token、调试用白名单和一次性缓存参数，避免它们进入日常启动脚本。

## 动手练习

1. 在你的机器上运行环境检查命令，保存 Python、PyTorch、CUDA available、GPU 与驱动版本。验收：能解释 `nvidia-smi` 与 `torch.cuda.is_available()` 各自证明什么。
2. 制造一个缺模型错误或加载一个故意缺节点的 workflow，分别记录校验错误与执行错误。验收：能从 `Show report` 或 Logs 指出错误发生阶段。
3. 用 `--disable-all-custom-nodes` 启动一次，再开启一个白名单节点。验收：能判断问题是否来自自定义节点，并说明前端扩展与后端导入的区别。
4. 设计一个固定基准：同一 workflow、同一 seed、预热 1 次、测量 3 次，记录耗时、峰值显存、输出规格。验收：给出中位数与范围，而不是单次数字。
5. 在 8GB 上做一组对照：只改分辨率或只改帧数，或只切换一种量化格式。验收：每次只改一个变量，并能说明瓶颈在显存、RAM 还是时间。

## 本章重点整理

- 排错顺序：先读 Show report/Logs 拿证据，再按启动、模型、节点、显存、驱动分层，不要先乱改参数。
- `--disable-all-custom-nodes` 是官方推荐的隔离起点；前端扩展先禁用，后端节点用二分法定位。
- 模型校验错误看目录、文件名、刷新与重启；张量错误看模型家族、VAE 与 ControlNet 匹配；类型错误看端口数据类型。
- v0.49.0 的 VRAM 模式、缓存模式、注意力后端都有互斥组；动态显存启用时 `--lowvram` 无效。
- 官方 2026-12 建议移除 GGUF 节点/模型、不要乱加性能 flag；flag 只保留工作流真正需要的。
- 8GB 上先降分辨率/帧数/batch，再考虑量化与 offload；分段会增加管理与一致性成本。
- 基准必须固定工作流、seed、环境，预热并重复测量，记录耗时分布、峰值显存与输出规格。
- bug report 要包含系统、版本、完整启动参数、复现步骤、错误证据、自定义节点与是否已隔离验证。

## 自我检核

- [ ] 不看笔记，能画出“前端 → 校验 → 执行 → 输出”的故障分层图吗？
- [ ] 给定 `CUDA out of memory`、`Value not in list`、`mat1 and mat2 shapes` 三个错误，分别属于哪一层？
- [ ] 为什么 `--lowvram` 在 v0.49.0 的动态显存环境下可能没有效果？你会先改什么？
- [ ] `--cache-none` 与 `--disable-smart-memory` 分别牺牲什么来换取什么？
- [ ] 官方 2026-12 对 GGUF 和性能 flag 的提醒是什么？为什么不能把它当成所有硬件的绝对结论？
- [ ] 如何证明一次优化有效？至少说出四个必须固定的变量。
- [ ] 你会在 bug report 里放哪些信息，哪些信息要先脱敏？
- [ ] 黑图出现时，你会先检查 VAE、精度参数还是采样器？为什么？

## 延伸阅读

- **[How to Troubleshoot and Solve ComfyUI Issues](https://docs.comfy.org/troubleshooting/overview)**
  - 读“Common Issues & Quick Fixes / Slow Performance / Getting Help & Reporting Bugs”；建立排错顺序与 bug report 清单。前提：已经运行过一次 ComfyUI。
- **[Troubleshooting Custom Node Issues](https://docs.comfy.org/troubleshooting/custom-node-issues)**
  - 读“How to disable all custom nodes / Two Troubleshooting Methods / Using Binary Search”；掌握官方隔离与二分流程。前提：知道 `custom_nodes` 目录在哪。
- **[How to Troubleshoot and Solve ComfyUI Model Issues](https://docs.comfy.org/troubleshooting/model-issues)**
  - 读“Model Architecture Mismatch / Missing Models Error / Model Loading Errors”；对照通道数与 VAE/ControlNet 匹配。前提：了解 Ch 05 的模型家族概念。
- **[ComfyUI Startup Flags](https://docs.comfy.org/development/comfyui-server/startup-flags)**
  - 读“VRAM & Memory / Cache / Performance & Debugging / Custom Nodes”；确认互斥参数与默认行为。前提：能在终端启动 ComfyUI。
- **[ComfyUI v0.49.0 README](https://github.com/Comfy-Org/ComfyUI/blob/v0.49.0/README.md)**
  - 读 Troubleshooting 一节；核对 2026-12 关于 cu130、GGUF、自定义节点与性能 flag 的官方原话。前提：能阅读英文 README。

→ [Ch 23 工作流复用：Subgraph、App Mode、模板与批量实验](./23-workflow-reuse-subgraphs-batch.md)
