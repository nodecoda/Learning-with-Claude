# Ch 32 — 雷达 SoC 固件工程

> **目标**：把前 31 章落成可维护的雷达 ECU 固件工程：目录、BSP/MCAL 分层、SPI 配雷达、校准 NVM、BIST/诊断、AUTOSAR Classic 映射、构建/烧录/调试、HIL、bring-up 与现场定位；并用状态机仿真跑通“启动到出点”和故障路径。

> **环境**：Python 3.14.4（`.scratch/radar-env/bin/python`），Linux x86_64；`code/32_fw_arch_sim.py` 是纯软件状态机，不需要硬件。AUTOSAR 工具、厂商 SDK（TI mmWave SDK、NXP S32R SDK/RTD、Infineon iLLD 等）、JTAG/SWD 与 HIL 台架在本环境不可用，相关小节标 `guided`，只给流程和检查项，不伪造输出。

## 为什么需要这个？

跑通 SDK demo 离量产很远。雷达 ECU 固件要同时满足确定性时序、上电自检与安全状态、校准可靠存储、诊断服务、AUTOSAR/OEM 集成、可复现构建、可烧录调试、现场可定位。项目翻车通常不是算法不行，而是：NVM 写到一半掉电导致校准丢失；中断里调 BSW 卡死 3 ms 丢帧；MCAL 的 CAN 位定时和整车不一致；现场没点云却没有任何可读日志；为调试在 20 ms 帧里加 `printf` 把实时性打崩。这一章用 `32_fw_arch_sim.py` 模拟 BSP、POST、NvM、SPI 配雷达、DEM、CAN、WDT 的交互，再映射到真实项目的目录与流程。

## 先建立直觉

### 玩具 ECU 固件架构

```
┌──────────────────────────── 应用/SWC ─────────────────────────────┐
│ RadarControl（INIT→POST→RF_INIT→RUN→SAFE_STATE）                   │
│ SignalChain（ADC→DMA→FFT→CFAR→点云→跟踪）                          │
│ Diagnostics（故障响应、读 DID、例程控制）                            │
└───────────────┬───────────────────────────────┬───────────────────┘
                │ RTE/接口（队列/回调）           │
┌───────────────▼───────────┐       ┌───────────▼───────────────┐
│ 服务/BSW                   │       │ 安全/存储                  │
│ Com/CanIf（CAN 收发）      │       │ Dem（DTC/事件）            │
│ Dcm（UDS 0x10/22/27/31…）  │       │ NvM（A/B 校准、故障快照）   │
│ Os（任务/事件/中断）        │       │ WdgM/WDT（喂狗/监控）       │
└───────────────┬───────────┘       └───────────┬───────────────┘
                │ MCAL/驱动 API                   │
┌───────────────▼───────────────────────────────▼───────────────┐
│ MCAL / BSP / 厂商 SDK                                          │
│ Spi/Can/Dio/Port/Adc/Gpt/Pwm/Wdg/Fls/Fee；DMA、中断、雷达驱动   │
│（mmWaveLink/CTRX 初始化、RF 固件加载、HWA 描述符）               │
└───────────────┬───────────────────────────────────────────────┘
                ▼
┌──────────────────────────── 硬件 ─────────────────────────────┐
│ 雷达 SoC + RF 前端 + Flash/NVM + CAN 收发器 + 晶振/电源         │
└───────────────────────────────────────────────────────────────┘
```

### 从复位到第一帧点云（仿真模型）

```
0 ms    BSP：电源/时钟/PLL
0–2 ms  POST：memory/reg/ADC/loopback 快速自检
2–4 ms  NvM：读校准（CRC 校验，坏 bank 切备份）
4–8 ms  RF_INIT：SPI reset → device_id → patch → rf_init → cal_load → start
8–24 ms RF 初始化/BIST 完成，chirp 使能；CAN 报 radar available
24 ms   RUN：首帧调度（20 ms 帧周期 → 50 Hz）
44 ms   frame 0：range/doppler/CFAR → 8 pts → CAN 0x210
64 ms   frame 1：11 pts → CAN 0x210
```

真实毫秒数因芯片/SDK 而异，但**顺序和依赖是硬约束**：POST 不过不能加载应用；NVM 无效不能 RF init；RF 没 ready 不能 start chirp；DSP/HWA 没准备好不能处理首帧。

## 工程目录结构

按“变化原因”划分，而不是按“谁写的”划分：

```text
radar-ecu-fw/
├── app/                    # SWC：radar_control/、signal_chain/、diagnostics/
├── services/               # BSW/服务适配：Com、CanIf、Dcm、Dem、NvM、WdgM
├── mcal/                   # cfg/（人维护 XML/ARXML/JSON）+ generated/（禁止手改）
├── bsp/                    # board_x/、startup/：时钟、电源、引脚、Flash、WDT
├── drivers/                # 非 AUTOSAR 封装：radar/、hwa/、dma/
├── cal/                    # 校准算法、NVM 布局、EOL/在线校准
├── config/                 # 编译配置、链接脚本、版本号
├── test/  tools/  docs/    # 测试/SIL/HIL、脚本、架构与排查手册
└── third_party/            # 厂商 SDK/中间件（记录版本/补丁）
```

纪律：生成代码不手改（CI 查 diff）；配置是数据（SPI/CAN/DTC/NVM/周期集中管理）；SDK 固定版本；校准与标定分离；测试和工具进仓库。

## 分层：BSP / MCAL / 驱动 / 服务 / 应用

| 层 | 负责 | 典型模块 | 不该做 |
|---|---|---|---|
| 应用/SWC | 状态机、信号链编排、诊断策略、安全响应 | RadarControl、SignalChain、DiagManager | 直接碰寄存器/SPI 寄存器序列 |
| 服务/BSW | 通信、诊断、存储、OS、看门狗 | Com、CanIf、Dcm、Dem、NvM、Os、WdgM | 包含雷达信号处理算法 |
| 驱动/ECU 抽象 | 把硬件/厂商 SDK 包装成稳定接口 | radar/HWA/DMA driver、IoHwAb、Fee、CanTrcv | 依赖车型业务逻辑 |
| MCAL | 标准外设驱动 | Spi、Can、Adc、Dio、Gpt、Fls、Wdg | 手写“临时”配置绕过工具 |
| BSP/启动 | 复位、时钟、电源、启动代码、链接脚本 | startup、clock、power、flash、watchdog | 依赖 OS/应用层 |

**BSP vs MCAL**：BSP 贴近板级启动（时钟、电源、引脚复用、启动代码），MCAL 是 AUTOSAR 标准外设驱动；原则都是**上层不直接写寄存器，硬件差异收敛在底层**。初始化顺序写进设计文档：`reset → 看门狗初态 → 时钟/电源 → Flash → 端口 → SPI/DMA → CAN → ADC/定时器 → 雷达驱动 → 服务/OS → 应用`。不同芯片的看门狗默认状态、复位后引脚状态、时钟源不同，按 TRM/板级设计确认，不要假设“复位后外设都是关的”。

## 底层机制：它是怎么运作的？

### SPI 配雷达：状态机与错误处理

以 TI mmWaveLink/厂商 SDK 为例（`guided`，API/命令名以 SDK 版本为准），一次 RF 初始化通常包含：

```
1. 上电/复位雷达前端，等待稳定（按器件要求的 ms 级延时）
2. 读 device ID / 版本，确认 SPI 通路和器件型号
3. 下载 RF 固件/patch（可能分块、需要 ACK/重试）
4. RF init：PLL、VCO、TX/RX 通道、ADC、数字前端
5. 加载 profile/chirp/frame 配置
6. 加载校准（或读取雷达内部 NVM 后校验）
7. 启动 chirp/frame，检查状态寄存器/中断
```

不要写成一长串阻塞调用，而是**状态机 + 超时 + 重试上限**：

| 失败现象 | 可能原因 | 第一检查 |
|---|---|---|
| device ID 全 0/全 F | 引脚/模式/时钟、未上电/未复位 | 示波器看 CS/SCLK/MOSI；核对 CPOL/CPHA、位序、波特率 |
| patch 下载 NACK | 版本不匹配、分区/地址错、SPI 丢字节 | 比对 SDK/器件版本、读状态、降速/缩短线验证 |
| RF init 超时 | 参考时钟未稳、电源、RF 固件未加载 | 测时钟/电源；查 PLL lock 状态 |
| chirp 不启动 | frame 配置非法、校准无效、安全锁 | 查配置返回码、校准 CRC、安全状态 |
| 偶发 NACK/丢帧 | EMI、地弹、中断延迟、从机忙 | 错误计数 + 波形；查中断优先级/临界区 |

**规则**：SPI 传输可在中断/高优先级任务做，但**不要在 ISR 里做整段 RF 初始化、等 ACK、写 NVM 或调 DCM/DEM**。驱动提供“发起/轮询/完成回调”，状态机在任务上下文推进。

### 校准 NVM：A/B bank、CRC、写放大

```
NVM 校准区（示意）
┌───────────────────────────────────────────┐
│ Bank A                          │ Bank B   │
│ ┌──────┬────────┬───────┬─────┐ │ ┌──────┐ │
│ │Header│ Cal    │ CRC32 │commit│ │ │ ...  │ │
│ │magic │ blob   │       │标志  │ │ │      │ │
│ └──────┴────────┴───────┴─────┘ │ └──────┘ │
└───────────────────────────────────────────┘
Header: magic, version, length, type, sequence, CRC
```

写协议（掉电原子性）：选非活动 bank → 擦除并校验 → 写数据+头（先不写 commit）→ 回读验 CRC → 写 commit/序列号 → 回读确认 → 更新活动指针。启动读活动 bank；CRC/commit 无效切另一 bank 并记 DTC；两个都坏则安全状态。**不要原地覆盖活动 bank**，否则掉电会同时毁掉新旧数据。

**写放大**：NVM 寿命有限（常见 10k–100k 次，按器件）。策略：批量合并、区分高频/低频数据（或走 Fee）、不在中断/帧路径写、记录写次数/坏块/校验失败。仿真实测：

```text
100 次参数更新：立即写=100 次页写，20 条合并=5 次页写，减少 95 次擦写
```

### BIST 与诊断：把 Ch 27/28 落到工程

- **启动**：POST（内存/寄存器/ADC/loopback/RF）结果写 Dem；失败则 RadarControl 进 `SAFE_STATE`，关 TX，CAN 报 radar invalid。
- **运行**：周期 BIST/在线监控（PLL lock、TX 功率、噪声/温度、ECC、看门狗）→ Dem 事件 → DTC。
- **Dcm（UDS）**：`0x10` 会话、`0x22` 读 DID（软硬件/校准版本、状态、温度）、`0x27/0x29` 安全访问、`0x31` 例程（BIST、EOL 校准）、`0x19` 读 DTC、`0x14` 清码、`0x2E` 写 DID（需安全访问）。
- **DTC 设计**：唯一编号、触发/去抖/恢复条件、冻结帧（温度/电压/帧计数）、严重度；区分当前/历史故障；表驱动，不散落 magic code。
- **安全状态**：停 chirp/关 PA、置 invalid、发 CAN 状态、记 DTC；是否重试/恢复按安全目标与故障严重度定。

### AUTOSAR Classic 如何落地（guided）

```
SWC（RadarControl / SignalChain / Diag）── 应用层，经 RTE 通信
        │
RTE（端口/接口/可运行实体到 OS 任务映射，生成代码）
        │
BSW 服务：Os / Com / PduR / CanIf / Dcm / Dem / NvM / WdgM / BswM / EcuM
        │
ECU 抽象：IoHwAb / Fee / CanTrcv
        │
MCAL：Spi / Can / Adc / Dio / Port / Gpt / Pwm / Wdg / Fls / Mcl
```

落地步骤：① 用厂商工具配 MCAL（时钟、端口、SPI、CAN、DMA、ADC、Flash、WDT），核对原理图与引脚/通道；② 配 OS 任务/优先级/周期/中断/资源/内存保护，ISR 只置标志；③ 配 CanIf/Com/PduR、CAN ID、周期、E2E（如适用）；④ 配 Dcm/Dem/NvM（服务/会话/安全访问/DID/例程、事件/DTC/去抖/冻结帧、块/CRC/冗余）；⑤ 配 RTE 与 SWC，把状态机/信号链/诊断挂到 Runnable；⑥ 启动链 EcuM → Os → BswM → RTE → SWC；⑦ 集成验证：链接/内存布局/MPU、诊断一致性、E2E、时序、HIL，记录 AUTOSAR/MCAL/工具版本。

高频坑：MCAL 配置与硬件不一致、ISR 里调 BSW、RTE 周期/任务不匹配、MPU 权限导致 BSW 访问失败；都要在 bring-up 早期暴露。

### 构建、烧录与调试

**构建**：固定工具链版本与 flags，产物带版本/构建 ID/Git commit；链接脚本明确 Flash/RAM/TCM/共享 RAM/栈/对齐/保留区，检查 `.map`；CI 跑编译、单元测试、静态检查（`-fstack-usage`、MISRA/警告）；镜像签名在发布流程完成，密钥不进仓库。

**烧录**：烧录前确认分区/地址、签名、电压/车速、看门狗、回滚；烧录后校验哈希并记录。

| 方式 | 场景 | 注意 |
|---|---|---|
| JTAG/SWD + 调试器 | 研发、bring-up、救砖 | 量产锁定后不可用；注意复位/时钟/WDT |
| Bootloader + UART/CAN | 产线/售后刷写 | 超时、校验、A/B、断电恢复 |
| UDS 编程（0x34/0x36/0x37/0x31） | 售后/OTA | 安全访问、刷写条件（车速/电压）、超时 |
| 专用产线工具 | EOL 校准 + 刷写 | 绑定校准 NVM、序列号、密钥注入 |


**调试与 trace**：JTAG/SWD 断点/watchpoint（抓谁改了校准/描述符）、复位原因；ITM/SWO（M）、ETM/ETB（R/A）做非侵入时间线；DWT/PMU 测阶段耗时（Ch 30）；crash dump 记录异常 PC/LR/栈、最近 DTC、关键计数到保留 RAM/NVM。热路径日志用内存 ring buffer，空闲时批量导出；**不要在 ISR/帧处理里直接串口打印**，量产默认关详细日志。

### HIL 与测试（guided）

```
┌────────────┐  CAN-FD   ┌──────────────┐  报文/故障  ┌────────────────┐
│ 雷达 ECU   │◄─────────►│ CAN 卡/仿真器 │◄───────────►│ 测试脚本/上位机 │
│ (DUT)      │ 电源/复位  └──────────────┘              │ 用例/断言/记录  │
│            │◄─────────►│ 程控电源/IO   │              └────────────────┘
│            │ RF/回波   ┌──────────────┐
│            │◄─────────►│ 雷达目标模拟器 │（无硬件时用 SIL/回放）
└────────────┘           └──────────────┘
```

测试矩阵：冷/热启动、反复上下电、电压跌落/过压、CAN 错误/bus-off、SPI NACK/超时、NVM 损坏/掉电写、RF 失锁/功率异常、看门狗复位、长跑、诊断服务（0x10/0x22/0x27/0x31/0x19/0x14）、OTA 断电回滚。无台架时用 Python 状态机/回放做 SIL 与故障注入（本章脚本是最小例子）。

## Bring-up checklist

| 阶段 | 检查项 | 通过标准 |
|---|---|---|
| 电源 | 各轨电压/纹波、上电顺序、复位 | 示波器确认，无过冲/跌落 |
| 时钟 | 晶振/PLL、系统/外设时钟 | 频率正确，PLL lock |
| 调试 | JTAG/SWD 识别、halt、烧写 | 能读 ID、能烧写 |
| 启动 | BootROM/SBL、启动输出、复位原因 | 能进 SBL/应用/CLI |
| Flash/NVM | 擦写/回读、A/B、CRC、掉电 | 校验通过、切备成功 |
| 基础外设 | GPIO、Timer、DMA、ADC、WDT | 自测/读回正确 |
| CAN/通信 | 位定时、收发、错误帧、UDS | 与 CAN 卡/整车正常通信 |
| SPI/RF | device ID、patch、RF init、PLL | 驱动状态机到 READY |
| Chirp/采集 | 启动 chirp、ADC 数据 | 原始/range 数据合理 |
| 信号链 | FFT/CFAR/点云、坐标/单位 | 与仿真/模拟器一致 |
| 校准/诊断 | EOL 写入/读取、DTC、BIST、安全状态 | 故障注入可触发/恢复 |
| 时序/环境 | 帧预算 p99/max、高低温、EMC | 满足预算并留余量 |

## 量产现场问题定位流程

```
现象（无点云/间歇丢帧/DTC/雷达不可用）
  │
  ▼
1. 控制风险：确认是否已进入安全状态；必要时降级/停用
2. 取证据：DTC/冻结帧、复位原因、黑匣子、CAN 日志、供电/温度、软件/校准版本
3. 复现：同版本固件 + 同配置 + 故障注入/回放；区分单件/批次/工况
4. 隔离：电源→时钟→复位→SPI/RF→NVM/校准→软件任务/中断→CAN/整车
5. 修复验证：最小改动 + 单元/SIL/HIL/长跑/温度回归；补 DTC/日志
6. 闭环：OTA/售后刷写、批次追溯、经验写入排查手册
```

| 现象 | 先看什么 | 常见根因 |
|---|---|---|
| 上电无点云、CAN 无 available | 电源/时钟/复位、POST、SPI device ID | 电源时序、复位、SPI 配置、RF patch 失败 |
| 运行中偶发丢帧 | 帧时间分布、中断/DMA 完成、WDT/复位原因 | 高优先级中断占用、cache/DMA 争用、日志 I/O |
| 某 DTC 反复出现 | 冻结帧（温度/电压/帧号）、去抖、硬件计数 | 供电/温度边界、连接器、校准漂移、阈值过紧 |
| 校准后角度/距离偏差 | 校准版本/CRC、NVM bank、EOL 记录 | NVM 写入失败/掉电、校准流程错、安装面变化 |
| 刷写后变砖/重启 | bootloader 日志、分区/签名、WDT | 断电、签名/版本校验失败、喂狗、回滚标志 |
| 台架正常、整车异常 | CAN 位定时/负载、地线/EMC、供电、唤醒 | 总线错误帧、电源瞬态、接地、EMC |

## 跑一遍：玩具 ECU 状态机

```bash
.scratch/radar-env/bin/python embedded/mmwave_radar/code/32_fw_arch_sim.py
```

实测输出（节选）。正常启动到出点：

```text
    0 ms  BSP       power-on, clock/PLL init
    2 ms  POST      memory/reg/ADC/loopback quick self-test PASS
    4 ms  NvM       loaded cal v7 from bank A
   12 ms  RadarDrv  SPI patch_load ok
   18 ms  RadarDrv  SPI start ok
   24 ms  ECU       RF_INIT -> RADAR_START (chirps enabled)
   24 ms  CAN       tx 0x7FF 010000
   44 ms  Chain     frame 0: range/doppler/CFAR -> 8 pts
   44 ms  CAN       tx 0x210 020008
```

SPI 连续 NACK 三次 → 安全状态；运行期 RF 失锁 + 看门狗复位：

```text
   12 ms  RadarDrv  SPI patch_load NACK (attempt 1)
   14 ms  RadarDrv  SPI patch_load NACK (attempt 2)
   16 ms  RadarDrv  SPI patch_load NACK (attempt 3)
   18 ms  DEM       set DTC C1002 (radar front-end SPI init failed)
   18 ms  ECU       RF_INIT -> SAFE_STATE (RF init failed, TX disabled)
-- final state=SAFE_STATE frames_out=0 dtcs=['C1002'] can_tx=1

   64 ms  RadarDrv  RF PLL unlock IRQ
   64 ms  DEM       set DTC C1003 (RF PLL unlock during frame)
   64 ms  ECU       RUN -> SAFE_STATE (runtime RF fault, stop TX)

   64 ms  Task      signal chain busy-loop (no WDT feed)
   94 ms  WDT       timeout: no feed for 50 ms -> reset
   94 ms  ECU       RUN -> RESET_BY_WDT (watchdog expired)
```

真实项目模块更多，但排障时问的仍是：**现在在哪个状态、哪一步失败、证据是什么、谁负责恢复**。

## 对比与取舍

| 方案 | 优点 | 代价 | 适用 |
|---|---|---|---|
| 裸机 + 状态机 | 启动快、可控、资源小 | 复用差、并发/诊断自己搭 | 简单节点、早期 bring-up |
| 厂商 SDK + RTOS | 驱动/RF 初始化现成、迭代快 | 与 AUTOSAR/OEM 集成需适配 | 原型、算法验证、部分量产 |
| AUTOSAR Classic | 标准分层、诊断/存储成熟、OEM 生态 | 配置复杂、资源开销、学习曲线 | 车规量产 ECU |
| 裸机 + 厂商 MCAL | 保留控制力、满足部分 OEM | 服务层/诊断仍需自建 | 中小型项目 |

| 观测手段 | 需硬件 | 改善什么 | 局限 |
|---|---|---|---|
| 串口日志 | 引脚 | 快速看状态/版本 | 慢、阻塞、破坏实时性 |
| 内存 ring log + 导出 | 否 | 低侵入、可回放 | 需要导出通道/容量 |
| JTAG/SWD | 是 | 断点/watchpoint/寄存器 | 量产锁定，改时序 |
| Trace（ETM/ITM/SWO） | 是 | 非侵入时间线 | 引脚/工具/数据量 |

## 踩雷集锦

1. **错误直觉：中断里顺手调 Dcm/Dem/NvM/Com，反正很快。**
   **正确认识**：BSW 服务可能加锁、排队、访问 Flash/NVM、等总线，耗时不可控且可能不可重入；会拉长中断延迟/死锁。ISR 只置标志、拷贝少量数据、清中断，重活放任务。

2. **错误直觉：参数一变就立刻写 NVM，保证不丢。**
   **正确认识**：频繁小写放大擦写次数、增加掉电窗口和延迟。要批量合并、区分高频/低频、A/B + CRC + commit，避免在帧处理/中断写；算寿命（仿真 100 次逐写 vs 20 条合并 = 100 vs 5 次页写）。

3. **错误直觉：初始化按自己习惯排，反正最后能跑。**
   **正确认识**：时钟/电源 → Flash/驱动 → 校准 NVM → RF 固件/patch → RF init/BIST → chirp start → DSP/HWA ready → 首帧，有硬依赖；多核还要先加载/释放对应核。顺序错会卡 mailbox、读不到 device ID、RF 不 lock、首帧全零。

4. **错误直觉：MCAL 配置是工具生成的，肯定和板子一致。**
   **正确认识**：工具只按你填的配置生成。引脚复用、SPI 模式/CS、CAN 位定时/采样点、DMA 通道、ADC 通道、时钟源任何一项与原理图/整车不一致，都会“代码对、硬件不通”。Bring-up 要示波器/寄存器逐项核对。

5. **错误直觉：多打日志方便定位，量产也开详细日志。**
   **正确认识**：`printf`/UART 阻塞且慢，放在 ISR/帧处理直接破坏帧预算；日志量会淹没存储/总线。热路径用无阻塞 ring buffer、分级开关、批量导出；量产默认关详细日志，保留 DTC/冻结帧/黑匣子。

## 进阶：再往深一层

- **启动时间优化**：把 RF patch、NVM 读、BIST 分阶段并行/延后（在安全目标允许下），用“快速 POST 先出点 + 后台详细自检”满足唤醒时间；每次改动重验安全状态与 FTTI。
- **AUTOSAR 多核与 FFI**：安全监控/通信放独立核或分区，配置 OS 内存/时间保护、MPU；DMA/共享内存也纳入隔离（对应 Ch 28 FFI）。
- **OTA 与回滚**：A/B + 镜像签名 + 防回滚 + 刷写条件（电压/车速/会话）+ 断电恢复；升级后检查校准格式兼容性，必要时迁移/重标定。
- **EOL 与 SOTIF**：序列号/硬件版本/校准/密钥/测试结果绑定追溯；现场误检/漏检可能是场景局限（雨雾/隧道/金属反射），用日志回放与数据闭环改进，和功能安全流程分开管理。
- **故障注入验证**：HIL/软件注入 SPI NACK、NVM 损坏、CAN 错误、看门狗、时钟/电源异常，验证安全状态在 FTTI 内生效，而不只是“代码里有 if”。

## 动手练习

1. 跑 `code/32_fw_arch_sim.py`，新增“两个 NVM bank 都损坏 → SAFE_STATE + DTC”和“CAN 发送失败/bus-off”场景，定义重试与安全状态。
2. 把 POST 拆成“快速 POST + 后台详细 BIST”，要求首帧提前且详细 BIST 在 100 ms 内完成；说明如何避免与帧处理抢资源。
3. 设计 A/B NVM 布局与写入流程（含擦除/写入/commit 各阶段掉电的重启行为），写读路径 CRC/fallback 伪代码。
4. 把玩具 ECU 映射到 AUTOSAR Classic：RadarControl/SignalChain/Diag → SWC，SPI/Can/Dio → MCAL，Dcm/Dem/NvM/Com → BSW；列 RTE 端口与 OS 任务/周期。
5. 写一份 bring-up checklist（≥12 项）和“现场无点云”排查流程，每步有可观察证据、责任模块，不靠猜；再设计一个黑匣子结构（复位原因、DTC、帧计数、温度/电压、状态迁移历史），说明如何在 ring buffer 低开销保存。

## 本章重点整理

- 量产固件的关键是分层、状态机、错误处理、可靠 NVM、可诊断、可复现构建、可定位现场，而不是“能跑 demo”。
- 目录按变化原因划分：app/services/mcal/bsp/drivers/cal/config/test/tools；生成代码不手改，SDK 固定版本。
- MCAL 配置必须匹配硬件/整车；时钟、SPI 模式、CAN 位定时、DMA 通道是 bring-up 高频雷区。
- SPI 配雷达做状态机（device ID → patch → RF init → 配置 → 校准 → start），每步有 ACK/超时/重试；不在 ISR 里阻塞等待。
- 校准 NVM 用 A/B + CRC + commit + 回读；批量合并降低写放大；启动作 backup 切换，双坏进安全状态。
- AUTOSAR 映射：SWC/RTE/BSW/MCAL；Dcm/Dem/NvM/Os/WdgM 分工；ISR 短、任务重、RTE 通信不绕过。
- 构建/烧录/调试/HIL/现场定位闭环：版本可追溯、日志不破坏实时性、DTC/黑匣子能还原现场。

## 自我检核

- [ ] 能画出雷达 ECU 固件分层图，说明 SWC、RTE、BSW、MCAL、BSP 各自不做什么。
- [ ] 能解释 SPI 配雷达为什么做状态机，以及 ISR 里做整段初始化的风险。
- [ ] 能设计 A/B 校准 NVM 写入/启动流程，说明各阶段掉电会发生什么。
- [ ] 能说出 Dcm、Dem、NvM 在“BIST 失败 → 记 DTC → 诊断仪读取 → 清码”链路中的分工。
- [ ] 能列出 bring-up 前 8 项检查及证据；给定“现场偶发无点云 + 重启”，能给出不先改代码的定位流程。

## 延伸阅读

- **AUTOSAR Classic Platform 规范（AUTOSAR 官网）**：读 Layered Software Architecture、OS、RTE、DCM、DEM、NvM、WdgM 的 SWS；把本章模块映射到标准接口与生命周期。
- **《AUTOSAR Compendium》/厂商 AUTOSAR 入门资料（Vector、Elektrobit、NXP 等）**：读 Classic Platform 分层与启动流程；配合具体 MCAL/BSW 工具理解配置项，注意资料对应的 AUTOSAR 版本。
- **TI mmWave SDK / Radar Toolbox 文档（TI 官网，按器件与 SDK 版本）**：读 mmWaveLink、SBL、IPC、RF 初始化、BIST 与校准章节；对照本章的 SPI 状态机和启动时序。
- **NXP S32R Radar SDK / RTD 文档（NXP 官网，部分需账号）**：读 S32R 启动、SPT/LAX、MCAL 与 AUTOSAR 集成；与 Ch 31 的 NXP 平台架构配合看。
- **《Making Embedded Systems》**（Elecia White，第 2 版，O'Reilly，2024）：读调试、启动、存储、实时性与工程习惯章节；适合转岗第一年补“把东西做可靠”的直觉。

雷达 ECU 固件做稳之后，下一章把视角抬到整车：ADAS 域控如何接入多颗雷达、摄像头与车载以太网。

→ [Ch 33 ADAS 域控架构](./33-adas-domain-controller-architecture.md)
