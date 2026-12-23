# Ch 00 — 环境搭建：Python、host C、Cortex-M/QEMU 与虚拟 PD 实验室

> **目标**：把整门 PD 充电器课程需要的工具链一次跑通；知道哪些实验是「本机实测」、哪些必须依赖示波器/电子负载/协议分析仪/温箱或厂商 SDK（标 `guided`）。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4 + NumPy 2.5.5 + pytest 9.2.0）、gcc 15.2.0、arm-none-eabi-gcc 14.2.1、qemu-system-arm 10.2.1，Linux x86_64。

## 为什么需要这个？

PD 充电器岗位的难点，很少是「C 语法不会」，而是**协议、功率级、时序和测量**交织在一起：

- 只读 spec，你会记住 `Source_Capabilities`、`Request`、`Accept`、`PS_RDY`，但不知道 GoodCRC 丢一次会怎样、为什么重试三次后要 Hard Reset。
- 只看原理图，你会看到一堆 MOSFET、TVS、电感、反馈电阻，但不知道 20V/3.25A 时占空比、纹波、损耗、结温和保护阈值之间怎么互相牵制。
- 没有 Cortex-M 实验，你会把中断优先级、定时器、DMA、看门狗、双 Bank OTA 当成「SDK 会自动处理」的黑盒。
- 没有协议分析仪/示波器，你仍然可以先把**协议状态机、功率预算、保护逻辑、兼容性矩阵**跑通；等拿到硬件时，只补模拟前端和实测调参，而不是从零理解概念。

这门课不要求你先买板子。我们搭一个**可重复、可测量、可回归**的最小实验室：

```text
                ┌────────────────────────────────────────────┐
                │         embedded/pd_charger/code/          │
                ├────────────────────────────────────────────┤
                │ Python 仿真：PD 协议/功率级/保护/兼容矩阵    │
                │ host C：CRC/Header/固定点与内存预算         │
                │ arm-none-eabi-gcc + QEMU：裸机 PD Source   │
                │ pytest：把「行为」锁成可重复的回归测试       │
                └────────────────────────────────────────────┘
                                  │
                         真实硬件/仪器（guided）
                ┌────────────────────────────────────────────┐
                │ 示波器/差分探头、电子负载、可编程电源、      │
                │ USB PD 协议分析仪、温箱、EMC 暗室、认证实验室│
                └────────────────────────────────────────────┘
```

## 本机工具链实测

运行环境探针：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/00_env_probe.py
```

实测输出（2026-12-23，Linux x86_64）：

```text
python=3.14.4 numpy=2.5.5 pytest=9.2.0
platform=Linux x86_64
gcc=gcc (Ubuntu 15.2.0-16ubuntu1) 15.2.0
arm-none-eabi-gcc=arm-none-eabi-gcc (15:14.2.rel1-1) 14.2.1 20241119
qemu-system-arm=QEMU emulator version 10.2.1 (Debian 1:10.2.1+ds-1ubuntu3.4)
simulation_route=python+numpy, host-C, Cortex-M firmware on QEMU, virtual PD/power pipelines
hardware_lab=guided (示波器/电子负载/协议分析仪/温箱需实物环境)
```

> 为什么用 `.scratch/radar-env/bin/python`？这是仓库里已经装好 NumPy/pytest 的隔离环境。你当然可以用自己的 venv，只要版本满足即可。

## 目录结构与每个工具的分工

```text
embedded/pd_charger/
├── README.md                     课程地图
├── 00..35-*.md                   36 章
├── practice-a..d-*.md            4 个练习
├── final-project-pd-charger.md   端到端 Final
└── code/
    ├── pd_core.py                CRC-32/BMC/Header/PDO/RDO/PD 状态机
    ├── charger_power.py          功率级/保护/电池/多口分配
    ├── 0N_*.py                   章节实验
    ├── practice_a_pd_sim.py      练习 A（协议仿真）
    ├── practice_b_charger.py     练习 B（功率与保护）
    ├── practice_c_firmware/      练习 C（QEMU 裸机 PD Source）
    ├── practice_d_compat.py      练习 D（兼容矩阵）
    └── final_pd_charger.py       Final 端到端场景
```

| 工具 | 用来验证什么 | 不能替代什么 |
|---|---|---|
| Python | PD 消息、PDO/RDO、状态机、功率/热/保护、兼容矩阵 | 真实 CC 模拟前端、真实开关波形 |
| host gcc | C 位域、CRC-32、固定点、结构体对齐、内存占用 | Cortex-M 启动/中断/链接脚本 |
| arm-none-eabi-gcc + QEMU | 启动、向量表、SysTick、UART、I2C/TCPC 模型、故障安全态 | 真实芯片外设、真实 USB PD PHY、EMI |
| pytest | 回归测试，保证改参数后协议行为可复现 | 真实设备互操作与认证 |
| 示波器/电子负载/协议分析仪/温箱 | 纹波、瞬态、效率、热、EMC、互操作 | 本机没有，标 `guided` |

## 先跑三条基线命令

```bash
# 1) 看 PD 物理层与 CRC/BMC（Ch 04 配套）
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/04_bmc_phy.py

# 2) 跑全部 Python/QEMU 测试（会调用 arm-none-eabi-gcc 和 qemu-system-arm）
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python -m pytest -q \
  embedded/pd_charger/code/*_test.py

# 3) 跑 Final 端到端场景
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/final_pd_charger.py
```

跑通后你应该看到类似结果（后续章节会逐项解释）：

```text
crc32('123456789') = 0xcbf43926
bit_rate=270 kbps -> bit_time=3.704 us
PDO #4: 0x00064145  Fixed 20000mV/3250mA (65.0W)
FINAL SUMMARY scenarios=11 pass=True
```

## 证据约定：实测 / 源码依据 / guided

本课所有章节都遵守同一套证据纪律：

- **实测**：在本机 Linux x86_64 上真正运行脚本得到的输出，原样贴进正文。
- **源码依据**：对照 Linux `include/linux/usb/pd.h`、Chromium EC `include/usb_pd.h`、内核 Type-C/power_supply 文档等查证的位域、常量、路径。
- **guided**：需要真实硬件、厂商 SDK、仪器或认证实验室才能做的部分，只给步骤、预期现象和排查方法，绝不伪造「实测波形」「厂商寄存器值」或「认证通过截图」。

例如，本课可以实测 `CRC-32`、`BMC 编码`、`PDO/RDO`、`GoodCRC 重试`、`65W 功率预算`、`QEMU 裸机 PD 状态机`；但「这颗 MOSFET 在 20V/5A 下的实际温升」「这台手机是否接受你的 PPS 9V/3A」「USB-IF 认证是否通过」必须 `guided`，因为结果依赖你的板子、器件批次、线缆和仪器。

## 为什么用 QEMU `mps2-an385` 而不是模拟某颗厂商 PD 芯片？

`mps2-an385` 是 ARM 官方 MPS2 平台，QEMU 自带 Cortex-M3、CMSDK UART、SysTick 和 SRAM/Flash 映射。对学习以下内容足够：

- 启动代码：向量表 → `Reset_Handler` → `.data` 拷贝 → `.bss` 清零 → `main()`；
- 裸机外设：UART 轮询输出、SysTick、GPIO/ADC 模拟、I2C/TCPC 寄存器模型；
- 实时性：主循环 tick、看门狗喂狗、中断延迟、故障安全态。

它**不模拟**：

- 真实 USB PD PHY（CC 线上的 BMC、Rp/Rd/Ra、VCONN、模拟前端）；
- 真实充电器功率级（MOSFET、电感、变压器、纹波、EMI）；
- 某颗具体 PD 控制器（STM32 UCPD、TPS25750、CCG、FUSB302 等）的完整寄存器与固件流程。

所以我们把实验拆成三层：

```text
协议与策略层：Python 精确建模（可断言、可注入故障）
        ↓
固件结构层：Cortex-M 裸机 C（QEMU 真交叉编译、真 ELF）
        ↓
硬件与产测层：guided 清单 + 实测方法（示波器/电子负载/温箱）
```

## 读厂商 SDK 前要建立的 5 个习惯

1. **先找入口，不背 API**：`main()` → 时钟/GPIO 初始化 → UART/调试 → I2C/TCPC 初始化 → PD 状态机任务 → 事件循环。
2. **先看内存图**：Flash 多少、RAM 多少、协议栈占用、DMA 缓冲、栈大小、双 Bank OTA 需要的分区。
3. **先抓时序**：`tCCDebounce`、`tSenderResponse`、`tPSTransition`、`tSinkWaitCap`，以及主循环 tick 是否足够支撑 27ms 响应。
4. **先做可观测**：UART/RTT 日志、GPIO 翻转、CRC/GoodCRC 计数器、错误码、看门狗复位原因。
5. **先写最小复现**：不要把「SDK 很大」当作不敢改的理由；每加一个功能，先写可回归的最小测试。

## 本课的两条路线

| 路线 | 目标岗位 | 核心能力 | 本课对应章节 |
|---|---|---|---|
| Track A | 充电器/MCU 固件工程师（JD 主目标） | PD 协议栈、MCU 外设、功率级、保护、兼容、产测 | Ch 03–30、练习 A–C、Final |
| Track B | Linux Type-C/PD、充电与电源管理工程师（差异化优势） | Type-C class/TCPM/TCPCI、power_supply、热管理、debugfs | Ch 31–32 + Track A 地基 |

你不需要二选一。Ch 00–30 是共同地基；Ch 31–32 把你的 Linux 内核经验翻译到 Type-C/PD 子系统；Ch 34–35 给出系统设计、面试与项目叙事。

## 工具链排障与常见问题

第一次跑不通很正常。下面是最常见的 6 类问题与定位顺序：

### 1. Python 找不到模块

```text
ModuleNotFoundError: No module named 'pytest'
```

先确认你用的是课程环境：

```bash
.scratch/radar-env/bin/python -c "import pytest; print(pytest.__version__)"
```

如果换用自己的 venv，安装 `pytest` 和 `numpy` 即可；本课脚本核心依赖只有标准库，NumPy 主要用于数值演示。

### 2. `arm-none-eabi-gcc` 或 `qemu-system-arm` 缺失

```bash
which arm-none-eabi-gcc qemu-system-arm
```

- 缺 `arm-none-eabi-gcc`：Ubuntu/Debian 上安装 `gcc-arm-none-eabi`；macOS 用 `brew install arm-none-eabi-gcc`。
- 缺 `qemu-system-arm`：安装 `qemu-system-arm`；确认 `qemu-system-arm -M help | grep mps2-an385` 能看到机器名。
- 没有工具链时，Ch 00–15、Ch 19–35 的 Python/host C 实验仍然可以跑；只有练习 C 的 QEMU 固件需要交叉工具链。

### 3. QEMU 不退出，终端像卡住

正常现象。裸机固件在打印 `[DONE]` 后进入 `WFI` 死等，QEMU 不会自己退出。手动运行时加 `timeout`：

```bash
timeout 3 qemu-system-arm -M mps2-an385 -nographic -kernel build/pd_src.elf
```

pytest 里的 `_run()` 读到 marker 后会主动 `terminate()`，所以测试不会卡。

### 4. 从别的目录运行脚本报 `ModuleNotFoundError`

本课脚本都在开头把自身目录加入 `sys.path`，所以从仓库根目录或任意目录运行都可以：

```bash
cd /tmp
/data/Learning-with-Claude/.scratch/radar-env/bin/python   /data/Learning-with-Claude/embedded/pd_charger/code/06_pdo_rdo.py
```

如果你的脚本报 `No module named 'pd_core'`，检查是否用的是仓库里最新版本，或手动 `cd` 到 `code/` 目录运行。

### 5. pytest 收集到别的课程的测试

本课测试文件命名都是 `*_test.py`，运行：

```bash
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python -m pytest -q   embedded/pd_charger/code/*_test.py
```

不要直接 `pytest` 仓库根目录，否则会跑全仓库几十门课，耗时且噪音大。

### 6. 输出和文档不一样

先检查三件事：

1. Python 版本是否 ≥ 3.10（本课用 3.14.4 实测）；
2. 是否改了 `pd_core.py` / `charger_power.py` 的默认参数；
3. 浮点格式化/字典顺序可能因版本略有差异，但关键数值（CRC、PDO、功率、温度）应一致。

如果只是打印顺序或空格差异，不影响理解；如果关键数值不同，先跑 `pd_core_test.py` 与 `practice_a_test.py` 定位。

## 每章实验的推荐流程

```text
1. 读标题与目标（30 秒）
2. 跑对应 code/NN_*.py，把输出贴到终端旁边（1 分钟）
3. 读「先建立直觉」与「底层机制」，对照输出里的每个数字（10 分钟）
4. 读「进一步用法」「对比取舍」「踩雷」，想一个自己的反例（5 分钟）
5. 做「动手练习」，至少改一个参数/破坏一个假设（10 分钟）
6. 跑 pytest 确认没改坏（30 秒）
7. 用「自我检核」合上书复述（5 分钟）
```

不要跳过第 2 步。PD 的很多坑（位域、定时器、线缆限制、热降额）看文字觉得懂，自己算一遍才发现边界。

## 不同宿主系统的注意事项

本课命令默认在 Linux 或 WSL2 的 bash 下执行。不同宿主平台的差异主要集中在交叉编译工具链和 QEMU 的设备模型：

| 宿主 | Python 环境 | host gcc | arm-none-eabi-gcc | QEMU | 注意事项 |
|---|---|---|---|---|---|
| Ubuntu/Debian | `.scratch/radar-env` | `build-essential` | `gcc-arm-none-eabi` | `qemu-system-arm` | 可直接照文档执行 |
| WSL2 | 同 Linux | 同 Linux | 同 Linux | `qemu-system-arm` | 源码放在 `/home/<user>` 或 `/data`，避免 `/mnt/c` 的 9p 性能拖慢 pytest |
| macOS | 同 Linux | Apple clang | `arm-none-eabi-gcc`（Homebrew） | `qemu-system-arm`（Homebrew） | `mps2-an385` 机器名需 QEMU ≥ 6；`timeout` 用 `gtimeout` 或去掉 |
| Windows 原生 | 不推荐 | 缺 POSIX 工具 | 需 MSYS2 路径处理 | 版本差异大 | 建议改用 WSL2 |

几个常见问题：

- **`arm-none-eabi-gcc: command not found`**：说明只装了本机 gcc。运行 `00_env_probe.py` 会把它标成缺失；先装工具链，否则练习 C 和 QEMU 无法完成。
- **QEMU 一启动就退出**：检查 `-M mps2-an385` 是否拼错；旧版本 QEMU 可用 `qemu-system-arm -M help | grep mps2` 查看可用机器。
- **`timeout` 命令不存在（macOS）**：用 `perl -e 'alarm 3; exec @ARGV' qemu-system-arm ...`，或在另一个终端手动 `Ctrl-A x` 退出。
- **pytest 收集到 0 个测试**：确认命令是在仓库根目录执行，且 glob 展开到了 `*_test.py`；不要在 `code/` 子目录里只跑一个文件。

## 目录整洁与缓存清理

仿真脚本会产生 `__pycache__`、`.pytest_cache` 和 QEMU 的 `build/`。为了复现问题时不混入旧产物，建议：

```bash
# 只清理 Python 缓存，不动源码
find embedded/pd_charger -name '__pycache__' -type d -prune -exec rm -rf {} +

# 清理固件构建产物，再重新编译
make -C embedded/pd_charger/code/practice_c_firmware clean
make -C embedded/pd_charger/code/practice_c_firmware all
```

本课约定所有 Python 命令都带 `PYTHONDONTWRITEBYTECODE=1`，这样即使忘记清理也不会读入过期的 `.pyc`。如果你在 VS Code 里加了自定义 `pytest` 配置，先确认它没有覆盖根目录的 `testpaths`，否则可能跑到别的课程测试。

## 离线学习与最低可用集

没有网络时，本课仍可完整运行：所有代码、脚本和测试都在仓库内，不依赖在线下载数据集。你只需要保证：

1. `.scratch/radar-env` 里的 Python 能跑本课脚本；
2. host gcc 能编译 `pd_protocol_host.c`；
3. 想做练习 C 时再装 `arm-none-eabi-gcc` 与 `qemu-system-arm`。

延伸阅读里的 USB-IF 规范与 Linux 源码链接需要网络，但它们只是进一步查证，不影响完成本课的 42 篇内容与 54 项测试。

## 动手练习

1. 运行 `00_env_probe.py`，确认你机器上缺少哪个工具；至少让 Python 与 host gcc 可用。
2. 运行 `04_bmc_phy.py`，把 `BMC_BIT_RATE_KBPS` 从 270 改成 300，观察 26 字节报文时长如何变化，并解释为什么 PD 不能随便改速率。
3. 打开 `embedded/pd_charger/code/`，列出所有 `.py` 与 `.c` 文件，按「协议 / 功率 / MCU / 测试」分类。
4. 故意把 `practice_c_firmware/pd_protocol.c` 里的某个 CRC 计算改错，重新编译运行 QEMU，观察测试如何失败，再改回来。

## 本章重点整理

- 本课是 **仿真优先 + 真交叉编译 Cortex-M + 真实测试回归**，每条协议/功率输出都对应可运行脚本。
- 证据分三级：实测、源码依据、`guided`；厂商 SDK 与仪器结果绝不伪造。
- Python 负责协议/功率/兼容矩阵，host C 负责底层位运算与内存，QEMU 负责裸机固件结构，真实硬件负责最终验证。
- 先跑通基线命令，再进入 Ch 01 的能力地图；后面每章都会回到「协议—功率—固件—测试」四层。

## 自我检核

- [ ] 能说出本课哪些结果是实测、哪些是 `guided`，以及为什么这样划分
- [ ] 能解释 QEMU `mps2-an385` 能验证什么、不能验证什么
- [ ] 知道 Python、host C、Cortex-M 固件三层实验各自解决什么问题
- [ ] 能在自己的环境里跑通 `04_bmc_phy.py` 与 `final_pd_charger.py`

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF
  - **读哪里**：先读 Introduction、Physical Layer、Protocol Layer、Policy Engine 的目录与状态机图；本课 Ch 04–07 对应这些章节。
  - **为什么读**：位域、定时器、状态机的最终权威；厂商文档与博客冲突时以 spec 为准。
  - **前提**：懂串行通信、CRC、状态机；不需要先读完整份 800 页规范，按章节查。
- **[USB Type-C Cable and Connector Specification](https://www.usb.org/document-library/usb-type-c-cable-connector-specification-revision-21)** — USB-IF
  - **读哪里**：CC 引脚、Rp/Rd/Ra、VCONN、e-marker、Alt Mode 相关章节；对应 Ch 03、Ch 08。
  - **为什么读**：PD 不是孤立协议，物理连接与线缆能力决定了哪些 PDO 能谈。
- **[Linux `include/linux/usb/pd.h`](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/usb/pd.h)** — Linux 内核
  - **读哪里**：PD Header 位域、Message Type、PDO/RDO 位域宏；本课 `pd_core.py` 的位布局与它一致。
  - **为什么读**：把 spec 的表格翻译成真实 C 宏，是读内核 Type-C 驱动的入口。
- **[Linux Kernel Type-C and Power Supply Documentation](https://docs.kernel.org/driver-api/usb/typec.html)** — Linux 内核文档
  - **读哪里**：Type-C class、TCPM、TCPCI、mux 与 altmode 的框架；对应 Ch 31–32。
  - **为什么读**：你有 Linux 内核背景，这条路线是差异化优势；先建立框架再看驱动源码。
- **《Making Embedded Systems》** — Elecia White（O'Reilly，2011/2023 2nd ed.）
  - **读哪里**：启动、中断、调试、功耗与工程习惯章节。
  - **为什么读**：补「嵌入式工程手感」，把 Linux 的调试思维迁移到无 OS 环境。

> 下一章把 JD 的每一条要求拆成能力项，并给出本课的学习顺序和面试检查表。

→ [Ch 01 JD 技能地图与学习路线](./01-jd-skill-map.md)
