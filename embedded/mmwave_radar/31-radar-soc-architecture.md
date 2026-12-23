# Ch 31 — 雷达 SoC 平台架构

> **目标**：建立“雷达 SoC ≠ 单核 MCU”的架构直觉：看得懂 RF/ADC + DSP + HWA/SPT + 安全 MCU + DMA + 共享内存 + IPC + BootROM 的分工；能画出 TI AWR、NXP S32R、Infineon AURIX+CTRX、Renesas R-Car 的对比；能推导 radar cube 内存占用、设计核间通信与 offload 数据流，并知道哪些细节必须以具体型号 TRM 为准。

> **环境**：本章不需要跑代码，所有图是架构示意、不是实际地址或寄存器。厂商平台细节（核数、频率、SRAM 容量、加速器版本、外设、安全特性、启动流程）随型号、芯片修订版、SDK/TRM 版本变化；写固件前务必查对应型号的 Technical Reference Manual（TRM）、数据手册和安全手册。

## 为什么需要这个？

在 Linux/驱动背景里，你习惯了“一个 SoC、几个核、共享内存、DMA、中断、cache 一致性”。雷达 SoC 把这些概念推到更极端的形态：

- 它不是“一个 Cortex-M 加 SPI 外设”，而是**异构多核**：安全 MCU 核、DSP、硬件加速器（HWA/SPT）、DMA、可能还有 HSM，各自有本地内存、共享 SRAM、不同位宽/格式和启动顺序。
- 雷达前端（MMIC 或集成 RF 子系统的 SoC）有**自己的固件、校准、BIST 和实时约束**，不是“配置几个寄存器就出数据”。
- 处理链是**流水线**：ADC 采样 → DMA → range FFT → Doppler FFT → CFAR/角度 → 点云 → 跟踪 → CAN/以太网；每一段可能跑在不同单元上，用共享内存和 mailbox 衔接。
- 车规要求**安全岛/锁步/ECC/SMU/看门狗/安全启动**，这些会改变启动顺序、内存布局和错误处理方式。

不懂平台架构，写出来的驱动只能“在开发板上跑通”：不知道数据放在 TCM 还是共享 RAM、不知道 HWA 描述符怎么排队、不知道 DSP 和 R5F 谁先启动、不知道 cache 维护该在哪一侧做，最后在量产/HIL 阶段被时序和一致性问题拖死。

## 先建立直觉

### 一颗典型雷达 SoC 的分区

```
                 ┌────────────────────────── 雷达 SoC ──────────────────────────┐
                 │                                                              │
 天线 ──► RF/MMIC│  TX/RX 前端（PLL、VCO、混频、PA/LNA、ADC、数字前端）           │
   (77/79GHz)    │        │                                                     │
                 │        ▼                                                     │
                 │  ┌───────────┐    ┌──────────────────┐    ┌───────────────┐   │
                 │  │ ADC / DFE │───►│  HWA / SPT / LAX │───►│  DSP 子系统    │   │
                 │  │ 采样缓冲  │    │ (FFT/CFAR/矩阵)  │    │ C674x/C66x/C7x│   │
                 │  └─────┬─────┘    └────────┬─────────┘    │ 本地 RAM/L1/L2 │   │
                 │        │ DMA               │ descriptors  └───────┬───────┘   │
                 │        ▼                   ▼                      │           │
                 │  ┌─────────────────────────────────────────────────────────┐ │
                 │  │           共享 SRAM / 片上 RAM（radar cube、IPC ring、描述符）│ │
                 │  └───────────────┬─────────────────────────┬───────────────┘ │
                 │                  │                         │                 │
                 │        ┌─────────▼────────┐     ┌──────────▼──────────┐      │
                 │        │ 安全 MCU 子系统    │     │ HSM / 安全模块       │      │
                 │        │ R4F/R5F/TriCore    │     │ 密钥、签名、安全启动  │      │
                 │        │ lockstep/ECC/SMU   │     └─────────────────────┘      │
                 │        └───────┬──────────┘                                  │
                 │                │ CAN-FD / 以太网 / SPI / GPIO                 │
                 │        ┌───────▼──────────┐                                  │
                 │        │ BootROM / Flash   │  启动、镜像加载、安全校验          │
                 │        └──────────────────┘                                  │
                 └──────────────────────────────────────────────────────────────┘
```

### 一帧雷达数据怎么流过这些单元

```
ADC 原始采样（chirp×RX×sample）
   │  DMA + ping-pong buffer
   ▼
[Range FFT]  ← HWA/DSP，窗函数、DC/offset 校正、缩放
   │
   ▼
radar cube（range × chirp × RX × TX，按格式/步长布局在共享 RAM）
   │  DMA/描述符
   ▼
[Doppler FFT] ← HWA/DSP（可能先转置/重排）
   │
   ▼
[Angle / CFAR] ← HWA(SPT)/DSP：波束形成、CFAR、峰值搜索、距离/速度/角度
   │
   ▼
点云（range, velocity, angle, SNR）→ DSP 跟踪/聚类 → 共享内存
   │  IPC / mailbox
   ▼
安全 MCU（R5F/TriCore）→ 打包 CAN-FD / 以太网 → 域控
   │
   └─ 同时：诊断、BIST、watchdog、温度/校准监控
```

记住两个关键事实：

1. **数据搬运和同步是架构的一部分**，不是“代码细节”。共享 RAM 的布局、DMA 描述符、cache 属性、IPC 协议决定了能不能在 20 ms 内完成一帧。
2. **加速器是固定流水线的一部分**，不是“通用 DSP 的更快版”。HWA/SPT 对数据格式、对齐、变换长度、描述符、缩放和输出布局有硬约束；算法设计必须先看它能接受什么。

## 平台横评：TI / NXP / Infineon / Renesas

先说明：下面是**架构层面的对比**，用于建立选型/面试语感，不是采购参数表。核数、频率、SRAM、加速器版本、接口和安全特性会因具体型号/修订版/SDK 而不同，务必以对应型号的数据手册、TRM、安全手册为准。

### TI AWR 系列（AWR6843 / AWR2944 及后续）

- **AWR6843**：60–64 GHz 单芯片毫米波雷达，集成 3 TX / 4 RX；处理侧典型为 **TI C674x DSP + ARM Cortex-R4F**，带 **HWA**（硬件加速器，常见为 HWA 1.2 级别）和 BIST 子系统；适合角雷达/舱内/短距等场景。软件栈是 mmWave SDK（mmWaveLink 控制 RF、DSP 信号链、Mailbox/IPC、SBL）。
- **AWR2944**：76–81 GHz，集成 4 TX / 4 RX；处理侧典型为 **C66x DSP + ARM Cortex-R5F**，带 **HWA 2.0**；面向更高性能的前向/角雷达。仍采用“RF 子系统 + DSP + MCU + HWA + 共享内存/Mailbox”的分工。
- **后续/更高端器件**：TI 在更新平台中引入更强大的 DSP（如 C7x 类）和更大存储/更高集成度；具体哪颗料对应哪代 DSP，以 TI 产品页/TRM 为准，不要凭型号数字猜。
- **共同模式**：BootROM → SBL → 加载 MSS（R5F/R4F）与 DSS（DSP）镜像、RF 固件/patch → RF init/校准 → 启动 chirp；核间通过 Mailbox + 共享 RAM 通信，DSP 做信号处理，MCU 做控制/通信/诊断；部分器件提供安全启动/安全特性，需按安全手册确认。

### NXP S32R 系列（S32R45 / S32R294）

- **S32R45**：面向高算力雷达/成像雷达与域控的高性能 SoC；典型配置包含 **ARM Cortex-A53 集群 + SPT（Signal Processing Toolbox）雷达信号处理加速 + 大容量片上 SRAM**，并配有高速接口；适合 4D 成像雷达、集中式雷达处理。具体核数、SRAM 容量、SPT 版本和接口按型号 RM 确认。
- **S32R294**：面向雷达 MCU 的实时平台，典型包含 **ARM Cortex-R52 实时核 + SPT 雷达加速**；部分型号/版本提供 **LAX（Linear Algebra Accelerator，线性代数加速）** 一类矩阵加速能力。它更强调实时控制、安全与雷达前端控制，和 S32R45 的“应用核 + 大算力”定位不同。
- **共同模式**：SPT 把 FFT/CFAR 等固定 kernel 做成硬件加速，LAX 处理矩阵/线性代数；核间用 MU（Messaging Unit）、RDC/RDCU（资源域控制）和共享 SRAM 做隔离与通信；软件侧有 S32R Radar SDK、MCAL/RTD 和 AUTOSAR 集成。**不同 SDK 版本的加速器支持和限制不同**，做项目要锁定 SDK 版本。

### Infineon AURIX TC3xx / TC4x + CTRX

- **AURIX TC3xx**：TriCore 实时多核（典型 1.6.x 代，最多 6 核，具体看型号），带 **lockstep**、ECC、**SRI（Shared Resource Interconnect）** 交叉开关、**SMU（Safety Management Unit）**、DMA、GTM 定时器、安全库（如 safeTlib）和部分型号的 HSM。它是安全 MCU 平台，强项是确定性、安全监控和汽车控制。
- **AURIX TC4x**：更新一代 TriCore（1.8 代）+ **PPU（Parallel Processing Unit）** 等并行/加速资源，面向更高算力和区域/域控场景；同样强调 lockstep、安全岛、高速互连与信息安全。具体核数、PPU 能力和存储按型号手册。
- **CTRX**：Infineon 的 77 GHz 毫米波雷达前端/MMIC 系列（具体型号、TX/RX 通道、ADC 输出接口按数据手册）。在 **AURIX + CTRX** 方案里，CTRX 负责 RF/收发/ADC 前端，AURIX 做控制、信号处理（TriCore/PPU/加速器）、安全监控和 CAN/以太网通信；这与 TI 的单芯片集成路线不同，是“安全 MCU + 雷达前端”的组合。
- **共同模式**：SRI 连接 CPU、DMA、外设、共享 RAM；SMU 汇聚错误信号并触发安全反应；lockstep 比较器、ECC 和看门狗构成安全机制；调试/标定通过 JTAG/DAP 和厂商工具链。

### Renesas R-Car（补充对比）

- **R-Car V3H / V4H 一类**：属于 **ADAS/自动驾驶域控 SoC**，不是雷达 MMIC 或雷达 MCU 的直接同类。典型配置是 Cortex-A 应用核（如 A76/A55 级）+ 专用视觉/AI 加速 + 高速摄像头/以太网接口，运行 Linux/QNX/AUTOSAR Adaptive，负责多传感器融合/感知。
- 它的对比价值在于：**雷达 SoC 负责“把回波变成点云/目标”，域控 SoC 负责“把多传感器变成驾驶决策”**。R-Car 也会接雷达（通过 CAN-FD/以太网/LVDS 等），但雷达前端控制和 FMCW 信号链通常仍在雷达 SoC/MCU 上完成。具体接口与加速器以型号手册为准；Ch 33–34 会展开域控/Linux SoC 侧。

### 平台对比表（概览，细节按型号 TRM）

| 平台 | 定位 | 处理核（典型） | 加速/雷达处理 | 安全/隔离特色 | 典型分工 |
|---|---|---|---|---|---|
| TI AWR6843 | 60–64 GHz 单芯片雷达 | C674x DSP + Cortex-R4F | HWA 1.2 级、BIST 子系统 | 看门狗/ECC/部分安全特性，按安全手册 | RF+DSP+MCU+HWA 集成，角雷达/舱内 |
| TI AWR2944 | 76–81 GHz 单芯片雷达 | C66x DSP + Cortex-R5F | HWA 2.0 | 同上，按器件 | 更高性能前向/角雷达 |
| NXP S32R45 | 高算力雷达/成像 | Cortex-A53 集群 | SPT 2.x、可能 LAX（按型号） | 资源域/RDC、ECC、安全 | 4D 成像/集中雷达处理 |
| NXP S32R294 | 雷达 MCU | Cortex-R52 | SPT、LAX（按型号/版本） | 实时安全、MU/RDC | 雷达控制/实时信号链 |
| Infineon AURIX TC3xx + CTRX | 安全 MCU + 雷达前端 | TriCore 1.6.x 多核 | SMU、DMA、PPU/加速按型号 | lockstep、ECC、SRI、SMU | 安全控制/处理 + CTRX RF 前端 |
| Infineon AURIX TC4x + CTRX | 新一代安全/域控 | TriCore 1.8 + PPU | PPU/加速、SRI | lockstep、安全岛、HSM 按型号 | 高算力安全平台 + 雷达前端 |
| Renesas R-Car V3H/V4H | ADAS/域控 SoC | Cortex-A76/A55 级 | AI/视觉加速 | 虚拟化/隔离/安全启动按型号 | 多传感器融合，不直接做 FMCW 前端 |

## 底层机制：它是怎么运作的？

### Boot 链：谁先启动、谁验证谁

多核 SoC 的启动顺序是硬约束，画不出这张图就很难 debug“上电没反应”：

```
上电/复位
  │
  ▼
BootROM（芯片内固化的第一阶段，读 boot mode/strap）
  │  如果启用安全启动：用 OTP/HSM 里的根密钥/哈希校验 SBL
  ▼
SBL（Secondary Bootloader，跑在安全 MCU 核上）
  │  1) 初始化时钟/PLL、电源、Flash/外部存储、DDR（如有）
  │  2) 校验/加载各核镜像：
  │       ├─ MCU 应用（R5F/R4F/TriCore）
  │       ├─ DSP 镜像（C674x/C66x/C7x）
  │       ├─ RF 前端固件/patch（mmWaveLink/CTRX/SPT 配置）
  │       └─ 校准/配置 NVM（可能由 MCU 应用加载）
  │  3) 释放各核复位，建立共享内存/邮箱
  ▼
MCU 启动 → 初始化外设/驱动 → 检查 DSP 心跳 → 加载校准
  │
  ▼
RF init / BIST / 校准生效 → 配置 chirp/profile/frame → start chirp
  │
  ▼
DSP/HWA 开始处理 → 第一帧点云 → MCU 打包 CAN/以太网
```

工程要点：

- **启动依赖**：DSP 镜像没加载完，MCU 不能发“开始处理”；RF 固件/校准没完成，不能 start chirp；HWA 描述符/共享内存没初始化，不能投递任务。启动顺序错了，现象可能是“卡在某个 mailbox 等待”或“第一帧全零”。
- **看门狗跨越启动**：SBL/应用启动阶段可能耗时几百毫秒（Flash 初始化、校准加载、RF patch），看门狗必须在合法节奏内喂；但别为了启动方便直接关掉看门狗。
- **安全启动与恢复**：校验失败的镜像不能执行；要有恢复镜像/工厂模式/诊断上报；防回滚版本号存在 OTP/熔丝。
- **多核同步**：BootROM/SBL 负责 release 各核复位；应用层再用 mailbox 做“ready”握手（例如 DSP 报 ready 后 MCU 才配置 RF）。

### IPC：mailbox + 共享内存 + 中断 + 内存屏障

异构核之间没有“普通函数调用”。典型 IPC 组合：

```
发送核（如 DSP）                         接收核（如 R5F）
  1. 写共享内存 ring slot               3. 收到 mailbox IRQ
  2. 写内存屏障（确保数据可见）           4. 读 mailbox 寄存器/清中断
  3. 写 mailbox 寄存器（doorbell）        5. 取 ring slot，校验长度/CRC/seq
  4. 可选触发对方 IRQ                     6. 处理并回 ACK（另一个 slot）
```

关键规则：

1. **所有权清晰**：ring slot 由谁写、谁读、何时释放要写进协议；不要两边同时写同一区域。
2. **缓存一致性**：共享 RAM 若映射为 cacheable，发送前要 clean（写回），接收后要 invalidate（失效），或者把共享区映射为 non-cacheable/TCM；否则对方读到旧数据。
3. **内存屏障**：写数据后、写 doorbell 前要有 release 语义屏障；读 doorbell 后、读数据前要有 acquire 语义屏障。只靠 `volatile` 不够。
4. **中断 vs 轮询**：中断延迟低但可能丢/合并；轮询简单但耗 CPU。工程上常用“中断唤醒 + 环形队列批处理”，并用序号/超时防止丢消息。
5. **超时与错误**：每个请求要有超时、重试上限、错误码；对方复位/崩溃时不能让本核永久等待。Mailbox 本身也可能有状态位/中断清除顺序，按 TRM 写完再读回确认。
6. **平台原语**：TI 常用 IPC/Mailbox 驱动；NXP 用 MU/RDC；Infineon 用共享 RAM + 中断/SRI 访问；具体 API 和寄存器名字以对应 SDK/TRM 为准，**不要跨平台照抄函数名**。

### 内存映射：不是一张“SRAM 很大”的图

异构 SoC 的地址空间通常分几类，每类有不同访问者、cache 属性和带宽：

```
（示意，地址/大小以具体型号链接脚本和 TRM 为准）

低地址     BootROM / 中断向量 / 启动配置
           │
           ├─ 各核 TCM / L1 / L2（本地、低延迟；别的核不一定能直接访问）
           │     ├─ R5F/TriCore TCM（中断栈、关键循环、IPC 快速路径）
           │     └─ DSP L1D/L1P/L2（FFT 中间结果、twiddle、滤波状态）
           │
           ├─ 共享 SRAM（多核/DMA/HWA 可见；容量有限、带宽共享）
           │     ├─ ADC ping/pong buffer
           │     ├─ radar cube（range/Doppler/角度维度）
           │     ├─ HWA/SPT 描述符与中间结果
           │     ├─ IPC ring / mailbox 共享区
           │     └─ 点云/跟踪输出 buffer
           │
           ├─ 外设 MMIO（SPI、CAN、DMA、HWA、ADC、GPIO、定时器）
           │
           └─ 外部 Flash / 校准 NVM（通过 QSPI/OSPI/Flash 控制器映射或驱动访问）
```

规划内存时问四个问题：**谁读、谁写、多大、要什么属性**（cacheable？DMA 可见？对齐？TCM？）。例如：

- ADC→DMA buffer 必须 DMA 可见、按 cache line/突发对齐；CPU 读之前做 cache invalidate。
- HWA 输入/输出 buffer 要按加速器要求对齐（常见 16/32/64 字节），描述符也要对齐且不能被 cache 写回覆盖。
- IPC ring 放 non-cacheable 共享区或严格做 clean/invalidate；不要和 radar cube 抢同一段带宽。
- 中断栈/关键 ISR 放 TCM，避免 cache miss；但 TCM 容量小，别把大数组塞进去。

### 加速器 offload：radar cube 数据流与限制

以 range/Doppler FFT + CFAR 为例，一帧数据在内存里的量级（示例计算，用于建立直觉）：

```
配置：4 RX × 64 chirps × 256 range bins，复数 int16（I/Q 各 2 字节 = 4 B/sample）
一个通道（1 RX）：64 × 256 × 4 B = 64 KiB
4 RX：            4 × 64 KiB = 256 KiB
若还有 4 TX（TDM MIMO，按 TX 分开存）：4 × 256 KiB = 1 MiB
双缓冲（ping/pong）：512 KiB（单 TX 场景）或 2 MiB（4 TX 全存）
再加 Doppler/角度输出、描述符、IPC、点云：共享 SRAM 很快吃掉大半
```

所以量产后第一件事常是：**能不能不存全 cube？能不能在 HWA 里融合 range+Doppler？能不能用压缩/分段/流式处理？** 这也是 HWA 的价值：它可以在片内 SRAM 里完成多级 FFT，减少中间结果往返共享 RAM。

HWA/SPT 的典型能力与限制：

| 维度 | 典型情况 | 设计影响 |
|---|---|---|
| 支持算子 | 1D/2D FFT、CFAR、窗、缩放、矩阵/相关（按平台） | 非标准算法要拆成支持算子或放 DSP |
| 数据格式 | Q15/Q24/块浮点/复数 int16 等（按型号） | 输入输出格式、缩放、饱和要提前对齐 |
| 对齐/步长 | 固定对齐、stride 约束、描述符格式 | buffer 布局和 padding 要按手册 |
| 配置方式 | 描述符/寄存器表预先配置，启动后批量执行 | 运行时改配置有延迟/同步成本 |
| 启动/完成 | 启动延迟 + 完成中断/状态轮询 | 小任务 offload 可能不划算 |
| 调试 | 可见性差、错误码有限 | 先用 DSP/PC 参考模型对齐，再上 HWA |
| 并发 | 与 DSP/DMA 共享 SRAM 带宽 | 需要双缓冲/带宽预算，避免互相拖慢 |

**Offload 决策**：先估算“搬运 + 启动 + 计算 + 同步”的端到端时间，再和 CPU/DSP 直接算比较。大而规则的 FFT/CFAR 通常值得；小规模、分支多、需要高精度或频繁改参数的算法，留在 DSP 更灵活。

## 跑一遍？本章不跑代码

本章没有可运行脚本；请用下面的练习在纸上/文档里把架构图画出来。如果你想验证内存计算，可以用 Python 一行算：

```bash
.scratch/radar-env/bin/python -c "print(4*64*256*4/1024, 'KiB per TX;', 2*4*4*64*256*4/1024, 'KiB double-buffer 4TX')"
```

输出（实测）：`256.0 KiB per TX; 2048.0 KiB double-buffer 4TX`——这就是为什么共享 SRAM 规划不能拍脑袋。

## 对比与取舍

### 单芯片集成 vs 安全 MCU + 外置雷达前端

| 方案 | 代表 | 优点 | 代价 | 适用 |
|---|---|---|---|---|
| 单芯片雷达 SoC | TI AWR6843/AWR2944 | 集成 RF+ADC+DSP+HWA+MCU，板级小、成本低 | RF/处理绑定同一供应商，算力/存储上限固定 | 角雷达、前向雷达、舱内 |
| 安全 MCU + 雷达 MMIC | Infineon AURIX + CTRX | MCU 安全生态强、可扩展、控制灵活 | 板级面积/成本、接口带宽、软件集成更多 | 安全要求高、平台化/域控配套 |
| 高算力雷达 SoC | NXP S32R45 | A53+SPT 大算力、适合成像雷达 | 功耗/成本高、软件和散热复杂 | 4D 成像、集中式雷达处理 |
| 雷达 MCU | NXP S32R294 | R52 实时安全 + SPT | 算力不如 A53 平台 | 雷达控制 + 中规模信号链 |
| ADAS 域控 SoC | Renesas R-Car 等 | 多传感器融合、AI、Linux/Adaptive | 不是雷达前端，实时安全控制弱于 MCU | 域控/融合，不是雷达 SoC 替代 |

### 共享内存 vs 核间通信

| 方式 | 延迟 | 吞吐 | 复杂度 | 适用 |
|---|---|---|---|---|
| 共享 RAM + mailbox 中断 | 低 | 高 | 中（同步/cache） | 帧数据、点云、描述符 |
| MPU/消息队列（软件） | 中 | 中 | 高（OS 资源） | 控制消息、状态同步 |
| 串行接口（SPI/UART） | 高 | 低 | 低 | 外部 MCU/调试，不适合核间大流量 |
| DMA 搬运 | 低（后台） | 高 | 中（描述符/中断） | 大块数据、ping-pong |

## 踩雷集锦

1. **错误直觉：雷达 SoC 就是“更快的单核 MCU”，代码直接搬到 DSP 上跑。**
   **正确认识**：多核有各自启动顺序、本地内存/缓存、共享 RAM 和 mailbox；DSP 代码要按 DSP 工具链/内存模型编译，MCU 与 DSP 的同步、缓存维护、错误恢复都是额外工作。先画启动链和内存图，再写第一行驱动。

2. **错误直觉：HWA/SPT 是硬件加速器，什么算法丢进去都能加速。**
   **正确认识**：加速器通常只支持固定算子、固定数据格式/对齐/点数，有描述符、启动延迟和共享带宽约束；小任务、非标准算法、频繁变参可能更适合 DSP。先看手册的支持矩阵和端到端（含搬运）时间。

3. **错误直觉：共享内存嘛，两边直接读写就行，加个 `volatile` 就够了。**
   **正确认识**：共享内存需要明确所有权、环形队列/序号、内存屏障和 cache clean/invalidate；`volatile` 不保证跨核顺序和 cache 一致性。还要处理对方复位、超时、队列满和错误恢复。

4. **错误直觉：DMA 搬数据到共享 RAM，CPU 直接读就行。**
   **正确认识**：DMA 不经过 CPU cache；CPU 写的数据要先 clean 才能让 DMA/加速器看到，DMA 写的数据要先 invalidate 才能让 CPU 读到，除非 buffer 被映射为 non-cacheable/TCM。这就是 Ch 14 的一致性规则在多核 SoC 上的放大版。

5. **错误直觉：上电顺序无所谓，反正初始化代码会依次跑完。**
   **正确认识**：BootROM → SBL → 多核镜像 → RF 固件/patch → 校准 → HWA 描述符 → start chirp 有严格依赖；顺序错了会卡在 mailbox、读不到设备 ID、RF 不 lock 或第一帧全零。看门狗跨越长启动时要按节奏喂，但安全启动/校验失败要能进入恢复/安全状态。

## 进阶：再往深一层

- **SRI/SMU/安全岛**：Infineon AURIX 这类平台用 SRI 连接主从、SMU 汇聚错误（ECC、lockstep、时钟/电压监控、看门狗）并触发安全反应；理解“错误信号如何从外设/核传到 SMU，再触发复位/中断/关输出”，比背模块名更重要。
- **资源域与隔离**：NXP 的 RDC、TC4x 的虚拟化/分区、TI 的内存保护，都是让不同功能（安全/非安全、不同 ASIL）共享硬件而不互相干扰；和 Ch 28 的 FFI 对应。
- **DMA + 加速器流水线**：用描述符链把 ADC→HWA→DSP 串起来，减少 CPU 参与；要算清每段的吞吐、启动延迟、buffer 数和中断合并，避免“流水线气泡”。
- **卫星雷达/分布式雷达**：高端车型把雷达前端（卫星节点）和集中处理分开，通过高速链路（以太网/LVDS/CSI-2）传原始/半处理数据；这改变了“雷达 SoC 里全做”的假设，也是 Ch 33–34 域控架构的背景。
- **安全启动与调试生命周期**：量产件锁定 JTAG/SWD、启用安全启动、密钥放 HSM/OTP；开发件通过生命周期状态/调试授权解锁。不同芯片的生命周期管理（OTP 熔丝、挑战-响应调试）差异很大，按安全手册设计。
- **选型方法**：别只比 TOPS/DMIPS。列清单：雷达通道数/带宽、ADC 位宽/采样率、HWA 支持的算子/格式、SRAM 容量/带宽、安全等级与 lockstep、接口（CAN-FD/以太网/LVDS）、工具链/SDK/AUTOSAR 支持、供货周期和团队经验。然后用自己的一帧数据做端到端预算。

## 动手练习

1. 按本章配置（4 RX × 64 chirp × 256 range，复数 int16），计算：单 TX、4 TX TDM、双缓冲、加 20% padding 各占多少共享 SRAM；如果 SRAM 只有 1 MiB，怎么切分/压缩/流式处理？
2. 画一张你选定的平台（TI AWR2944、NXP S32R294 或 AURIX+CTRX）的启动链时序图，标出 BootROM/SBL/各核镜像/RF 固件/校准/chirp start 的先后、依赖和失败分支。
3. 设计一个 DSP↔R5F 的 IPC 协议：消息头（magic/version/type/seq/len/CRC）、ring 大小、超时、ACK/NAK、复位恢复；写出发送/接收的 cache 与 barrier 步骤。
4. 选择两个平台做对比：一颗角雷达（成本/功耗优先）和一颗 4D 成像雷达（算力/带宽优先），从核、加速器、SRAM、安全、接口、软件生态六个维度写选型理由。
5. 把一帧处理链映射到 CPU/DSP/HWA：标出每段输入/输出格式、buffer 位置（TCM/共享 RAM）、搬运方式和同步点；估算哪一段最可能成为带宽瓶颈。
6. 列出 5 个“必须查 TRM 才能确认”的问题（例如 HWA 对齐、Mailbox 中断清除、DMA 通道映射、看门狗时钟源、安全启动熔丝），并写出你会查哪份文档的哪一章。

## 本章重点整理

- 雷达 SoC 是异构平台：RF/ADC + DSP + HWA/SPT/PPU + 安全 MCU（lockstep/ECC）+ DMA + 共享 SRAM + BootROM/HSM；不是单核 MCU。
- TI AWR 走单芯片集成（C674x/C66x + R4F/R5F + HWA + Mailbox/共享 RAM）；NXP S32R 用 A53/R52 + SPT/LAX；Infineon 用 AURIX（TriCore/SRI/SMU/lockstep）+ CTRX 前端；Renesas R-Car 是域控/ADAS SoC 而非雷达前端。
- Boot 链有严格依赖：BootROM/SBL → 多核镜像 → RF 固件/patch → 校准 → HWA 描述符 → start chirp；安全启动在每一级校验哈希/签名/版本。
- IPC = 共享内存 ring + mailbox/doorbell + 中断 + barrier + cache 维护 + 超时/恢复；所有权和错误路径要协议化。
- 内存规划要回答“谁读、谁写、多大、什么属性”；radar cube 与双缓冲很容易吃光共享 SRAM，HWA 还要对齐/步长/描述符。
- Offload 要算端到端成本（搬运+启动+同步+计算）；加速器有固定算子/格式/带宽限制，不是万能 DSP。
- 平台细节随型号/版本变化，任何寄存器级结论都要回到对应 TRM/数据手册/安全手册。

## 自我检核

- [ ] 不看图，能画出雷达 SoC 的主要分区，并说明 ADC、DMA、HWA、DSP、安全 MCU、共享 RAM 各自负责什么。
- [ ] 能说清 TI AWR6843/AWR2944、NXP S32R45/S32R294、Infineon AURIX+CTRX、Renesas R-Car 的定位差异（至少各一句），并指出哪些细节需要查 TRM。
- [ ] 能解释为什么共享内存需要 cache 维护和内存屏障，`volatile` 为什么不够。
- [ ] 给定 radar cube 配置，能估算内存占用并说明双缓冲、对齐和布局对容量的影响。
- [ ] 能列出 HWA/SPT offload 的至少 5 个限制，并判断一个小任务是否值得 offload。
- [ ] 能描述一次从上电到第一帧点云的启动顺序，指出至少 3 个可能卡住/失败的依赖点。

## 延伸阅读

- **TI AWR6843 / AWR2944 数据手册与 Technical Reference Manual（TI 官网产品页，按型号下载）**：读“Device Overview / Subsystems / Memory Map / Boot / IPC / HWA / BIST / Security”章节；把本章的 TI 架构图和实际模块、寄存器、启动模式对上。不同器件/修订版的差异以对应文档为准。
- **NXP S32R45 / S32R294 Reference Manual 与 S32R Radar SDK 文档（NXP 官网，部分需账号）**：读 SPT/LAX、Cortex-A53/R52、MU/RDC、共享 SRAM 和启动流程章节；对照本章看“应用核 SoC”和“雷达 MCU”两条路线。
- **Infineon AURIX TC3xx / TC4x User Manual 与 CTRX 数据手册（Infineon 官网，按型号下载）**：读 TriCore 多核、SRI、SMU、lockstep、ECC、启动与安全章节，以及 CTRX 的 RF/ADC 接口；理解安全 MCU + 雷达前端的组合。
- **ARM Cortex-R52 Technical Reference Manual（Arm 官网）**：读异常模型、MPU、cache、锁步/错误报告和中断章节；S32R294/AWR2944 等平台的实时核基础，和 Ch 10/15 衔接。
- **Renesas R-Car V3H / V4H 产品页与硬件手册（Renesas 官网）**：看 ADAS/域控 SoC 的 CPU/加速器/接口定位，理解“雷达 SoC 做感知、R-Car 类域控做融合”的边界；Ch 33–34 会从 Linux/BSP 侧继续。

架构图有了，下一步把它落成可维护的固件工程：目录、启动、校准、诊断、AUTOSAR 分层和现场定位。

→ [Ch 32 雷达 SoC 固件工程](./32-radar-soc-firmware-engineering.md)
