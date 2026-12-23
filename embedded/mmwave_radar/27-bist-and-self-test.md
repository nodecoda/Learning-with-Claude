# Ch 27 — BIST 与自检

> **目标**：理解车载雷达 ECU 从上电到进入正常工作前，BIST/POST 到底在测什么、测不到什么；能设计带超时和看门狗的上电自检顺序、处理失败后的安全状态，并用故障注入量化诊断覆盖率。

> **环境**：Python 3.14.4 + NumPy 2.5.5（`.scratch/radar-env/bin/python`），Linux x86_64；本章脚本是纯软件模型，不需要雷达硬件。不依赖 `arm-none-eabi-gcc` 或 QEMU。

## 为什么需要这个？

一辆车上电时，雷达 ECU 不知道自己的 SRAM 有没有坏 bit、ADC 有没有卡码、RF PLL 能不能锁、SPI 链路是否通。如果直接启动 DSP 和发射链路，最轻是输出一帧垃圾点云，最重是把错误目标送给 AEB，或者在 TX 功率失控时干扰其他传感器。

BIST（Built-In Self-Test，内建自检）是把“硬件是否可信”变成可执行测试的工程手段：芯片厂提供 MBIST/LBIST/RF BIST，ECU 厂把它们编排进 POST（Power-On Self-Test），再配合看门狗、ECC、CRC、lockstep 等运行期安全机制。对转岗工程师来说，关键不是背缩写，而是能回答三个问题：

1. 每个测试**覆盖什么故障**，**测不到什么**？
2. 测试失败后，ECU 进入什么**安全状态**，如何上报？
3. 测试本身是否**破坏现场**、是否**超时**、看门狗由谁喂？

先看一个真实事故模式：某次低温启动，SRAM 某个 bit 在 0.9 V 下读不稳定，POST 只写读了一遍 0xAAAA/0x5555 就通过；运行 30 秒后 SRAM 温漂导致地址表被破坏，DSP 读到错误 chirp 配置。问题不在“有没有 BIST”，而在 **March 测试覆盖不足 + POST 只跑一次**。这一章就是把这类坑拆开。

## 先建立直觉

把上电启动想成机场安检：不是所有旅客都搜身，而是按风险分层——先查身份证（寄存器/时钟），再做爆炸物检测（存储/逻辑），然后验证通信和通道（ADC/loopback/RF），全部放行才允许登机（进入 RUN）。任何一道关失败，飞机不起飞（安全状态），并记录原因（DTC）。

```
             POR / 复位
                 │
                 ▼
        ┌──────────────────┐
        │ BootROM → SBL    │  时钟、电源、基本内存
        └────────┬─────────┘
                 ▼
        ┌──────────────────┐   失败 ──► 记录 DTC
        │  POST 顺序自检    │             │
        │ 1 SRAM / Reg     │             ▼
        │ 2 ADC / Loopback │      ┌─────────────┐
        │ 3 RF BIST        │      │ SAFE_STATE  │
        └────────┬─────────┘      │ TX 关、停止  │
                 │ 全通过          │ 输出不可用   │
                 ▼                 │ CAN 报故障   │
        ┌──────────────────┐       └─────────────┘
        │ 加载校准 → RUN   │
        └────────┬─────────┘
                 ▼
        运行期：周期自检 + ECC/CRC/WDT/lockstep
                 │
         故障 ───┴──► 降级/复位/安全状态
```

另一个直觉：**BIST 是“体检”，不是“疫苗”**。体检通过只说明“按本次测试项没查出问题”，不保证功能指标满足规格（增益、SNR、天线方向图可能已经漂了），也不保证明天不会坏。所以量产系统通常是“启动自检 + 周期自检 + 在线监控 + 安全状态”四层，而不是只跑一次 POST。

## 核心概念：六类机制分别在测什么

### POST（Power-On Self-Test）

上电或复位后、应用接管前执行的有序测试集合。它负责**准入**：不通过就不让雷达发射。POST 不是单独一种硬件，而是调度器——给每项测试分配时间片、超时、失败动作，并处理看门狗喂狗。

### MBIST（Memory BIST）

在 SRAM/ROM 周围加测试逻辑，用 March 算法（如 March C-：`⇕w0; ⇑r0,w1; ⇑r1,w0; ⇓r0,w1; ⇓r1,w0; ⇕r0`）遍历地址和数据图案，检测 stuck-at、transition、coupling、address decoder 故障。特征：

- **破坏性**：会覆盖被测 RAM 全部内容，所以必须在应用加载前跑，或只测保留区。
- **片上执行**：由硬件状态机跑，速度远快于 CPU 逐字测；但某些器件只允许启动时跑一次。
- **边界**：MBIST 用固定图案，不覆盖所有动态时序/温度退化；汽车级常用 startup MBIST + 运行期 ECC。

### LBIST（Logic BIST）

用片上 LFSR 生成伪随机向量打进扫描链，再用 MISR（Multiple-Input Signature Register）压缩输出，与期望签名比较。它测的是数字逻辑（CPU 核、总线、状态机）的制造缺陷和部分随机故障，通常是 **cold reset 后由硬件执行**，耗时可达几毫秒到几十毫秒。

边界：LBIST 依赖扫描链和测试时钟，通常要求系统处于安全隔离状态；它不验证 RF/模拟性能；某些芯片只在生产测试或特定复位源下允许跑。

### RF BIST 与 loopback

RF BIST 验证毫米波前端“能不能发、能不能收、频率对不对”，典型检查项：

| 检查 | 方法 | 能发现 | 发现不了 |
|---|---|---|---|
| PLL lock | 读 lock 状态/超时 | VCO/参考时钟/环路故障 | 相位噪声轻微劣化 |
| Chirp 计数/斜率 | 计数器、定时器比对 | 斜坡发生器/时钟错误 | 线性度小幅漂移 |
| TX 功率 | 功率检测器读数在窗口内 | PA 失效、供电异常 | 天线增益慢漂 |
| RX 增益/噪声 | 内置噪声源或 loopback 幅度 | LNA/混频器/IF 链路故障 | 通道间幅相失配 |
| 数字 loopback | 发已知序列，收端比对 | ADC→DSP 数据通路、DMA/内存 | 天线、LNA、混频器 |

注意区分 **digital loopback**（只测数字链路，不经过 RF）和 **RF/antenna loopback**（经过耦合器/开关，成本高）。车载雷达常用片上 RF loopback 做 startup 自检；天线和 PCB 馈线的问题更多靠 EOL 校准和在线诊断。

### ADC BIST

ADC 是雷达接收链的入口，常用自检方法：

- **ramp/known reference**：DAC 或参考电压产生斜坡，检查输出码单调、无卡码、误差在 ±N LSB 内；
- **histogram test**：统计正弦/斜坡命中码的分布，估计 INL/DNL 与失码；
- **short/AC test**：输入短接或已知交流，检查噪声与增益。

边界：ADC BIST 通常只能抓明显卡码/大偏差；小幅 INL 漂移、温度漂移、通道间失配需要更精细的出厂测试或在线校准。

### Watchdog、ECC、CRC、lockstep

它们不是“启动测试”，而是**运行期安全机制**，但和 BIST 一起构成自检体系：

| 机制 | 检测对象 | 典型实现 | 边界 |
|---|---|---|---|
| Watchdog（看门狗） | 软件跑飞/死锁/任务超时 | 独立时钟计数器；窗口看门狗要求“太早/太晚都复位” | 喂狗任务本身卡死时无法发现；需要独立喂狗路径 |
| ECC | SRAM/Flash 单 bit/多 bit 错误 | SEC-DED；错误计数、scrub | 双 bit 错误只能检测不能纠正；地址译码故障需 MBIST |
| CRC | 通信帧、配置、NVM 数据完整性 | 硬件 CRC 或查表 | 只防随机错误，**不防恶意篡改**（无密钥） |
| Lockstep | CPU 核内部故障 | 双核延迟锁步 + 比较器 | 共因失效（时钟/电源/复位）需额外机制；比较器自身也要诊断 |

## 底层机制：它是怎么运作的？

### 上电自检顺序与时间预算

POST 顺序不是随便排的，要满足依赖关系：**先时钟/电源，再存储，再模拟和通信，最后 RF**；同时给每项设超时，避免某个外设卡死拖垮启动。一个典型预算如下（数字是示例，真实项目按芯片和安全目标定）：

| 顺序 | 测试 | 依赖 | 超时预算 | 失败动作 |
|---|---|---|---|---|
| 1 | 时钟/PLL/电源监控 | 无 | 2 ms | 保持复位，安全状态 |
| 2 | 寄存器读写（walking 1/0） | 时钟 | 3 ms | 记录 DTC，安全状态 |
| 3 | SRAM MBIST / March | 时钟、电源 | 5–20 ms | 禁用应用，安全状态 |
| 4 | ADC BIST | 参考电压、时钟 | 5 ms | 关闭 RX，安全状态 |
| 5 | 数字/RF loopback | RF 时钟、DSP 通路 | 10–20 ms | 禁止 TX，安全状态 |
| 6 | RF BIST（PLL/功率/chirp） | RF 电源、时钟、FW | 10–20 ms | 禁止 TX，记录 DTC |
| 7 | 加载校准 NVM + 校验 | Flash/NVM 驱动 | 5–20 ms | 切备份 bank；都坏则安全状态 |

**关键点**：每一项都要有独立超时；自检总时间要满足整车唤醒/首帧时间要求（例如摄像头/雷达需要在 100 ms 内出第一帧，具体看 OEM 需求）。如果 POST 太长，OEM 可能要求“先快速 POST 出点云，再做后台详细 BIST”，这是工程取舍。

### 看门狗怎么在长测试里喂

看门狗的本质是“**证明系统还在按预期节奏活着**”。POST 期间如果某项测试耗时 12 ms、看门狗超时 8 ms，而代码只在每个测试结束后喂一次，那么测试中途就会复位。两种正确做法：

1. 把长测试拆成可分段执行的步骤，在段间喂狗，并确保每段都短于超时窗口；
2. 用独立的硬件/定时器喂狗路径，但必须持续证明主 CPU 的进度（例如由主循环更新进度计数器，喂狗任务检查进度是否变化，而不是无脑喂）。

错误做法是“在自检循环里加一个定时器无条件喂狗”——这会让看门狗失去发现死循环的能力。**窗口看门狗**还要求喂狗不能太早：如果喂狗周期远小于窗口下限，说明软件节奏异常，也会复位。

### 失败之后：安全状态与诊断

“安全状态”不是一句口号，而是**可验证的硬件/软件状态**，例如：

- RF TX 关闭、chirp 停止，PA 使能拉低；
- 雷达状态信号从“valid”切到“invalid/degraded”，CAN 帧发送故障状态；
- 记录 DTC（如前端初始化失败、PLL 失锁、NVM 校准无效），保存 freeze frame/reset reason；
- 进入降级模式（例如仅自检、不输出目标）或保持复位，取决于安全目标；
- 若要重试，必须有次数上限和退避，连续失败后锁存安全状态，避免无限重启。

诊断上报链路通常是：BIST 结果 → DEM/DTC → DCM 通过 UDS 0x19 读取 → 通过 CAN/以太网通知域控。注意区分“当前故障”和“历史故障”，以及上电自检失败是否允许清码后再次尝试。

### 覆盖率不是“全部测到”

诊断覆盖率（Diagnostic Coverage, DC）可以用故障注入估算：

```
DC = 被安全机制检测到的故障数 / 注入的故障总数
```

它衡量的是**这套测试对这些故障模型**的覆盖，不是对真实世界所有退化的覆盖。举例：注入 8 类故障，POST 抓住 6 类，覆盖率 75%；没抓住的“ADC 小幅 INL 漂移”和“天线增益慢漂”需要在线监控、周期自检或 EOL 校准。ISO 26262 里还会区分单点故障、残余故障、潜伏故障，并要求 FMEDA 论证——Ch 28 会展开。

## 跑一遍：POST 模型与失败分支

脚本 `code/27_bist.py` 模拟一块雷达 ECU：64 字 SRAM、32 位配置寄存器、12 位 ADC、数字 loopback、RF 前端（PLL/chirp 计数/功率检测），以及看门狗和故障注入。

```bash
.scratch/radar-env/bin/python embedded/mmwave_radar/code/27_bist.py
```

正常上电（实测输出节选）：

```text
== 正常上电 POST ==
test       ticks result detail
memory         2 PASS   64 words x 4 patterns ok
registers      1 PASS   walking-1 over 32 bits ok
adc            5 PASS   ramp monotonic, max_err=0 LSB <= 8
loopback      12 PASS   rx_amp=0.500 within [0.25, 0.75]
rf             6 PASS   pll=locked chirps=24 tx_power=12.5 dBm
-> safety_state=RUN first_fail=None wdt_reset=False wdt_feeds=6
```

注意 loopback 耗时 12 tick，超过看门狗超时 8 tick；正确实现在测试中途按 4 tick 周期喂狗（共 6 次），所以没有复位。把 `feed_watchdog=False` 再跑，会看到：

```text
== 看门狗：长测试期间不喂狗 ==
buggy : safety_state=RESET_BY_WDT wdt_reset=True results_done=2
fixed : safety_state=RUN wdt_reset=False wdt_feeds=6
```

故障分支（实测）：

```text
== 故障分支：SRAM stuck-at ==
memory         2 FAIL   addr=0x1b wrote=0xe4e4 read=0xe4c4
-> safety_state=SAFE_STATE first_fail=memory wdt_reset=False wdt_feeds=0

== 故障分支：RF PLL 不锁 ==
memory         2 PASS   ...
registers      1 PASS   ...
adc            5 PASS   ...
loopback      12 PASS   ...
rf             6 FAIL   PLL lock timeout
-> safety_state=SAFE_STATE first_fail=rf wdt_reset=False wdt_feeds=6
```

故障注入与覆盖率（实测）：

```text
injected fault             POST result  detected by
SRAM stuck-at bit          SAFE_STATE   memory <-- expected
config reg stuck-at bit    SAFE_STATE   registers <-- expected
ADC stuck code             SAFE_STATE   adc <-- expected
ADC small INL drift        RUN          -
loopback gain -12 dB       SAFE_STATE   loopback <-- expected
RF PLL no lock             SAFE_STATE   rf <-- expected
TX power low               SAFE_STATE   rf <-- expected
antenna gain slow drift    RUN          -
coverage = 6/8 = 75.0% (未覆盖项在 POST 之后只能靠周期自检/在线监控发现)
```

最后一个反例说明“BIST 通过 ≠ 功能正确”：

```text
== BIST pass != 功能正确（合成示例）==
POST: PASS (loopback/RF 都在门限内)
SNR 30.0 dB -> 24.0 dB, R_max 估计变为原来的 0.708 (约 -29.2%)
```

假设天线增益慢掉 6 dB，loopback 和 RF BIST 的门限都看不出来，但接收 SNR 从 30 dB 掉到 24 dB。按噪声受限近似 `R_max ∝ SNR^(1/4)`，最大探测距离变成原来的 `10^(-6/40) ≈ 0.708`，损失约 29%。这就是为什么量产系统除了 BIST，还要有周期性噪声/增益监控、温度补偿和在线校准。

## 对比与取舍

| 方案 | 覆盖 | 执行时间 | 破坏现场 | 适用位置 |
|---|---|---|---|---|
| MBIST（March C-） | SRAM stuck/transition/coupling | 短（硬件） | 是（覆盖 RAM） | 启动、保留区周期测试 |
| LBIST | 数字逻辑制造缺陷 | 中（ms 级） | 需隔离 | 冷启动、生产测试 |
| 软件 POST | 寄存器/通信/简单数据通路 | 可控（ms） | 否（可保存现场） | 每次上电 |
| RF BIST | PLL/功率/loopback | 中（10–20 ms） | 可能改变 RF 状态 | 上电、周期/休眠唤醒 |
| ECC | 运行期单 bit 翻转 | 零延迟（硬件） | 否 | 全程 |
| CRC | 通信/配置/存储完整性 | 很低 | 否 | 全程 |
| Watchdog | 软件跑飞/死锁 | 超时窗口 | 复位 | 全程 |

| 设计选择 | 优点 | 代价 | 建议 |
|---|---|---|---|
| 上电一次完整 POST | 实现简单 | 启动慢，抓不到运行期退化 | 满足唤醒时间时可用；否则拆快速+后台 |
| 快速 POST + 周期 BIST | 首帧快、覆盖运行期 | 调度复杂、要处理并发 | 雷达常用；周期 BIST 不能干扰出点 |
| 失败直接安全状态 | 最简单、最安全 | 可用性下降 | 安全目标要求 fail-silent 时 |
| 有限重试后安全状态 | 可用性更好 | 可能掩盖间歇故障 | 重试次数/退避必须受控并记录 |

## 踩雷集锦

1. **错误直觉：BIST 通过，雷达功能就正常。**
   **正确认识**：BIST 只验证它设计覆盖的故障模型。天线增益漂移、通道幅相失配、小 INL、温度漂移都可能让 BIST 全绿而 SNR/探测距离已经劣化。要把 BIST、在线监控、校准、EOL 测试分层组合。

2. **错误直觉：自检测试随便跑，反正测试完会重启。**
   **正确认识**：MBIST 会覆盖 RAM，寄存器测试会改配置，RF BIST 会切换天线/loopback 开关甚至短暂发射。测试前要保存/恢复现场，或把测试限制在保留区/启动阶段；测试后要确认所有外设回到已知状态，否则应用会读到“测试残留”。

3. **错误直觉：POST 期间看门狗会碍事，先关掉或定时无条件喂。**
   **正确认识**：长测试必须按节奏喂狗，或使用窗口看门狗配合进度证明；无条件喂狗等于废掉看门狗。测试超时也要作为失败路径处理，不能无限等待外设 ACK。

4. **错误直觉：只在上电测一次就够了。**
   **正确认识**：温度循环、电压波动、老化、软错误（中子/α 粒子）都发生在运行期。启动 POST + 周期 BIST（如每 N 帧或休眠唤醒时）+ 运行期 ECC/WDT/CRC/在线监控，才是完整的自检体系；周期自检还要注意不要占用实时帧预算。

5. **错误直觉：覆盖率 100% 等于不会出安全问题。**
   **正确认识**：故障注入覆盖率是对注入故障模型的比例；真实失效模式可能不在模型里，共因失效（电源、时钟、复位）也可能同时打掉主核和锁步核。安全论证需要 FMEDA、FTTI、共因分析和安全状态验证，不能只报一个百分比。

## 进阶：再往深一层

- **March 算法的选择**：March C- 覆盖 stuck-at、transition、地址译码和部分 coupling；更严格的 March SS/LA 覆盖更多耦合故障但时间更长。车规 SRAM 常用 March C- 或厂商提供的 MBIST 控制器，具体看芯片安全手册。
- **LBIST 的签名**：MISR 把长响应压成短签名，判据是“签名等于期望值”；单点故障可能产生相同签名（alias），所以 LBIST 的故障覆盖率要看工具报告，不是“跑了 LBIST 就 100%”。
- **RF BIST 的校准耦合**：RF BIST 的功率/增益读数本身受温度影响；工程上常做温度分段门限，或先读片上温度传感器再判断。不要把固定门限套在全温区。
- **周期自检的调度**：周期 BIST 要拆成小片（每片几微秒到几百微秒），放在帧间空隙执行，并保证不阻塞 ADC DMA/中断；如果一项测试需要独占 RF，必须安排在雷达不工作的窗口（如停车/休眠唤醒）。
- **故障注入（Fault Injection）**：安全机制本身也要测。可以用软件注入（改位、模拟 ECC 错误、SPI NACK）、硬件注入（电压毛刺、时钟抖动、JTAG 改寄存器）验证安全状态是否真的触发；Ch 32 的 HIL 会展开。

## 动手练习

1. 跑 `code/27_bist.py`，把 ADC 门限从 `8 LSB` 改成 `2 LSB`，观察 `adc_inl_drift` 是否被抓到，覆盖率变成多少。
2. 在 `Faults` 里新增一种故障（例如 `loopback_noise` 或 `rf_chirp_stuck`），实现对应的硬件模型和测试，并把覆盖率更新到表中。
3. 把 `POST_PLAN` 中 loopback 的 tick 改成 30、看门狗超时保持 8，验证 `feed_interval=4` 的实现仍能喂狗，而 `feed_watchdog=False` 会在哪个 tick 复位。
4. 给 `run_post` 增加“失败后重试一次”的策略，要求连续两次失败才进入 `SAFE_STATE`，并记录每次失败原因。
5. 设计一个周期自检方案：假设帧周期 20 ms、每帧空余 200 µs，把 5 项测试拆成片并排调度，说明如何避免影响出点。

## 本章重点整理

- POST 是上电准入测试的调度器；MBIST 测存储、LBIST 测数字逻辑、RF BIST 测前端、ADC BIST 测转换器、loopback 测数据通路。
- 每项测试要有**依赖顺序、超时预算、失败动作**；长测试要按节奏喂狗，窗口看门狗还限制喂狗过早。
- BIST 失败后进入可验证的**安全状态**（关 TX、停 chirp、报 DTC、置无效状态），并考虑有限重试。
- BIST 通过不等于功能正确；诊断覆盖率是相对故障模型的比例，真实系统需要启动自检 + 周期自检 + 在线监控 + 安全状态。
- 测试可能破坏现场；MBIST/寄存器/loopback 测试前后要保存恢复或限定在启动阶段。
- 运行期机制（ECC、CRC、watchdog、lockstep）与启动自检互补，不能互相替代。

## 自我检核

- [ ] 不看笔记，能说出 MBIST、LBIST、RF BIST、ADC BIST 各自能发现哪类故障、测不到什么。
- [ ] 能画出从 POR 到 RUN 的 POST 顺序图，并解释为什么 SRAM 测试要排在加载应用之前。
- [ ] 能解释“看门狗在长测试期间怎么喂才不是废掉看门狗”，以及窗口看门狗和普通看门狗的区别。
- [ ] 给定一次 BIST 通过但 SNR 下降的现场问题，能列出至少三种可能原因和对应的在线监控手段。
- [ ] 能用自己的话说明“诊断覆盖率 75%”代表什么、不代表什么。
- [ ] 能设计一个失败后的安全状态，并说明如何通过 UDS/CAN 让诊断仪看到原因。

## 延伸阅读

- **ISO 26262-5:2018（道路车辆功能安全 — 硬件层面产品开发）**：读第 6–9 章与附录中的诊断覆盖率/硬件架构度量，重点看硬件安全机制、FMEDA 与故障分类；和本章的 BIST/ECC/WDT 边界直接对应。
- **《VLSI Test Principles and Architectures》**（Laung-Terng Wang、Cheng-Wen Wu、Xiaoqing Wen，Morgan Kaufmann，2006）：读 MBIST、LBIST、扫描测试章节；系统讲清 March 算法、MISR 签名和 BIST 架构，能补上本章“为什么 March C- 这样写”的背景。
- **《Testing Semiconductor Memories: Theory and Practice》**（A. J. van de Goor，1991）：读 March 测试与故障模型章节；做 MBIST 选型或和芯片厂讨论覆盖率时，这是常用参考。书较老，但故障模型章节仍适用。
- **TI mmWave SDK / Radar Toolbox 文档（TI 官网）**：在 `docs/` 下找 BIST、mmWaveLink、RF 初始化相关应用说明；对照本章看真实 AWR 器件的 POST/RF BIST 流程。具体 API 与寄存器以对应器件 TRM 和 SDK 版本为准。
- **ARM Cortex-R52 / Cortex-M 技术参考手册（Arm 官网）**：读 ECC、锁步、MPU、故障报告相关小节；理解 lockstep 比较器、ECC 错误信号如何送到安全逻辑，是 Ch 28 的基础。

自检把“硬件是否可信”变成了可执行的路径；下一步要回答：这些机制如何组成功能安全论证，又如何防止恶意篡改？

→ [Ch 28 功能安全与信息安全基础](./28-functional-safety-and-security.md)
