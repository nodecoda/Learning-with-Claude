# Ch 16 — SPI 与雷达 MMIC 配置

> **目标**：理解雷达 MMIC 上电配置为什么不是“一串寄存器写操作”，而是带状态约束、CRC 校验、时序预算和错误恢复的协议事务；能设计并实现主机侧配置状态机。
> **环境**：Linux x86_64，Python 3.14.4 + NumPy 2.5.5，`gcc 15.2.0`；使用 `.scratch/radar-env/bin/python` 运行仿真。本章为纯软件仿真，不需要雷达板或逻辑分析仪。

## 为什么需要这个？

车载毫米波雷达的射频前端通常是一颗 MMIC（单片微波集成电路）：它包含 PLL、VCO、TX、RX、ADC，但**没有大容量 Flash 来保存完整配置**。每次上电，主控 MCU 或雷达 SoC 都要通过 SPI 把它从复位态“唤醒”到可发射、可采样的状态：

1. 写入 RF 初始化寄存器，打开内部偏置、PLL、LO 链路；
2. 写入 chirp profile：斜率、起始频率、采样点数、chirp 周期；
3. 写入 frame config：chirp 数量、循环数、帧周期；
4. 使能 RF，等待 PLL 锁定和 RF 稳定；
5. 读回关键寄存器核对，再启动帧采集。

如果你在 Linux 下写过网卡 PHY 驱动，这个过程有点像 PHY 上电、软复位、等 link up、读写 MII 寄存器；但区别很关键：

| 维度 | Linux 下的普通外设 | 雷达 MMIC 配置 |
|---|---|---|
| 错误反馈 | 控制器通常有完成位/中断，部分总线自动重试 | SPI 只是搬字节，错误要自己校验、重试、恢复 |
| 状态依赖 | 多数寄存器可随机读写 | 有严格顺序：RF init → RF stable → profile → frame |
| 时序约束 | 多数由控制器处理 | CS setup/hold、SCLK 上限、RF 稳定等待都要软件遵守 |
| 失败后果 | 常见是功能不生效 | 可能整帧无数据、PLL 失锁、噪声底抬升，甚至需要重新上电序列 |

所以这一章的重点不是“SPI 怎么发一个字节”，而是**配置事务的可靠性**：模式对不对、CRC 有没有覆盖对、burst 有没有对齐、RF 有没有真的稳定、出错以后怎么恢复。

## 先建立直觉

把 MMIC 想成一个有门禁的状态机：每扇门只能在前一扇门打开后才能进入。

```text
主机 MCU / SoC                                雷达 MMIC
┌────────────────────┐                     ┌──────────────────────────┐
│ SPI master         │  SCLK / MOSI / MISO │ SPI slave + 寄存器文件     │
│  配置缓冲 + CRC    │ ◄─────────────────► │  0x0000 CHIP_ID (RO)     │
│  重试状态机        │  CS (active low)    │  0x0004 RF_CTRL          │
│  超时/看门狗      │                     │  0x0100.. RF_INIT        │
└────────────────────┘                     │  0x0200.. CHIRP_PROFILE  │
                                           │  0x0300.. FRAME_CFG      │
                                           │  内部状态机:              │
                                           │  RESET → RF_INIT         │
                                           │        → RF_STABLE(2 ms) │
                                           │        → PROFILE → FRAME │
                                           │        → READY           │
                                           └──────────────────────────┘
```

状态机不是“文档约定”而已：真实芯片会在错误状态下忽略写操作，或者让 PLL 一直不锁。下面这条时序线是本章所有讨论的骨架：

```text
复位释放  ──► 写 RF_INIT ──► RF_EN=1 ──► 等 2000 µs ──► 读 RF_STATUS
                                              │
                                              ├─ PLL_LOCK=0 → 超时/重试/报错
                                              └─ 稳定 → 写 chirp profile → 写 frame config
```

SPI 的四种模式、四根线和 CPOL/CPHA 已经在 [Ch 3 SPI 协议原理](../protocols/03-spi-protocol.md) 讲透；ESP32 控制器寄存器在 [Ch 4 ESP32 SPI 寄存器](../protocols/04-esp32-spi-registers.md)。本章不重复那些内容，只取雷达配置真正关心的约束：**Mode 0、SCLK 上限、CS 建立/保持时间、每个 burst 内 CS 不能中途拉高**。

## MMIC 寄存器模型

下面用一个**教学模型**说明约束。它不是某颗量产芯片的完整寄存器表，但地址分段、读写属性和状态依赖都按真实雷达 MMIC 的常见做法设计：

| 地址范围 | 名称 | 属性 | 作用 | 写入约束 |
|---|---|---|---|---|
| `0x0000` | `CHIP_ID` | RO | 芯片 ID（`0x1630`） | 上电后先读，确认 SPI 通路和模式正确 |
| `0x0004` | `RF_CTRL` | RW | bit0=`RF_EN` | 必须先完成 RF init，否则置 1 被拒绝 |
| `0x0008` | `RF_STATUS` | RO | bit0=PLL_LOCK，bit1=RF_STABLE | RF_EN 后至少等待 2000 µs 才稳定 |
| `0x0100–0x0105` | `RF_INIT[6]` | RW | 偏置、PLL、LO、RX 增益等初始化 | 复位后最先写 |
| `0x0200–0x0207` | `CHIRP_PROFILE[2][4]` | RW | 2 个 chirp profile，各 4 个寄存器 | RF 稳定后才能写 |
| `0x0300–0x0303` | `FRAME_CFG[4]` | RW | chirp 数、循环、帧周期等 | profile 写完才能写 |

真实器件的寄存器数量远大于此：TI AWR、NXP S32R、Infineon CTRX 等平台各有自己的寄存器手册和厂商配置序列。**不要把这里的地址当成厂商手册**；要学的是：读 ID → 初始化 → 等稳定 → 写 profile → 写 frame → 读回校验 → 出错恢复这一套方法。

### 线上格式：地址 + 数据 + CRC

每个寄存器字按 40 bit 传输：16-bit 地址、16-bit 数据、8-bit CRC-8（16+16+8=40 bit）。CRC-8 使用多项式 `0x07`、初值 `0x00`，计算范围是地址和数据的 4 个字节：

```text
MOSI/CS 帧（一个 word）:
┌────────────┬────────────┬────────────┬────────────┬──────────┐
│ addr[15:8] │ addr[7:0]  │ data[15:8] │ data[7:0]  │ CRC-8    │
└────────────┴────────────┴────────────┴────────────┴──────────┘
  ◄──────────── CRC 覆盖这 4 字节 ────────────────────►
```

为什么用 CRC 而不是奇偶校验？奇偶校验只能发现奇数个 bit 翻转，无法发现两个 bit 同时翻转；CRC-8 对短帧的突发错误和多位错误检测能力强得多。代价是每字多 1 字节、多一次计算，但对配置路径完全可以接受。真实 MMIC 可能只在多字节 burst 末尾放 CRC，也可能用 4-bit CRC，取决于厂商协议；**关键是确认 CRC 覆盖范围、初值、多项式和字节序，并在主机侧用同一份定义实现**。

### burst 写与读回校验

配置几十个寄存器时，如果每个字都拉高一次 CS，CS setup/hold 的开销会变成主要瓶颈，而且更容易受噪声干扰。做法是把多个连续地址放进一次 CS 有效的 burst：

```text
CS   ‾‾|________________________________________|‾‾
SCLK __|‾|_|‾|_|‾|_|‾|_|‾|_|‾|_|‾|_|‾|_|‾|_|‾|_|...
MOSI   [addr0][data0][crc0][addr1][data1][crc1]...[last]
       ◄────────────── 一次 CS，多个 word ──────────────►
```

写完之后必须读回关键寄存器。原因很直接：SPI 是主从双方共享的物理链路，主机以为“发出去了”，不代表从机真的写进去了。读回校验能发现三类问题：

- 从机在错误状态拒绝了写（比如 RF 未稳定时写 profile）；
- 地址或字节序错，写到了相邻寄存器；
- 某个 bit 在线上翻转但 CRC 没有覆盖到（或校验被绕过）。

模型里的 `readback` 演示就是让寄存器内容静默翻转一位：`0x1234` 变成 `0x1235`。如果主机不读回、只相信写请求成功，后面 RF 行为异常时根本无从定位。

## 上电配置序列与错误恢复

把状态机拆成四个阶段，每个阶段都有进入条件、动作和退出条件：

| 阶段 | 进入条件 | 动作 | 退出条件 |
|---|---|---|---|
| 1. SPI 探测 | 复位释放 | 读 `CHIP_ID`，配置 Mode 0 / 分频 | 读到 `0x1630`，否则不继续 |
| 2. RF init | ID 正确 | burst 写 `RF_INIT[0..5]`，读回校验 | 6 个寄存器全部匹配 |
| 3. RF 稳定 | RF init 完成 | 写 `RF_CTRL.RF_EN=1`，等待 ≥2000 µs，轮询 `RF_STATUS` | `PLL_LOCK & RF_STABLE` |
| 4. profile/frame | RF 稳定 | 写 `CHIRP_PROFILE`，再写 `FRAME_CFG`，读回校验 | 全部匹配，进入 READY |

错误恢复要区分**可重试错误**和**需要重建状态的错误**：

```text
写 word/burst ──CRC 失败──► 重试剩余部分（最多 3 次）
                                  │
                                  ├─ 成功 → 继续下一阶段
                                  └─ 3 次仍失败 → 标记链路故障
                                                     │
                                                     ▼
                                    复位 MMIC + 从阶段 1 重放完整序列
                                    （不能只补写失败的寄存器：
                                      RF/PLL 状态可能已经不一致）
```

为什么失败后不是简单重发那一个寄存器？因为一次失败的 burst 可能已经部分提交：前几个寄存器写进去了，后几个没写；或者 RF_EN 已置位但 PLL 没有锁。此时若只补写失败字，状态机的“已初始化”标记会和真实硬件不一致。工程上常见的做法是**整段重放 + 读回校验**，代价是几百微秒到几毫秒，比留下一个半配置的 RF 靠谱得多。

## 底层机制：它是怎么运作的？

### 1. 时序预算怎么算

一个 word 是 40 bit。若 SCLK 为 10 MHz，单 bit 100 ns，一个 burst 的纯传输时间是：

```text
t_burst = (n_words × 40 bit) / f_sclk + t_cs_setup + t_cs_hold
```

代入模型参数（`t_cs_setup = t_cs_hold = 50 ns`）：

| burst 长度 | 10 MHz | 1 MHz |
|---|---:|---:|
| 8 words（320 bit） | 32.1 µs | 320.1 µs |
| 17 words（680 bit） | 68.1 µs | 680.1 µs |
| 4 words frame config | 16.1 µs | 160.1 µs |

如果 frame config 的截止时间是 100 µs，1 MHz 下连一次 4-word burst 都放不下（160.1 µs > 100 µs），10 MHz 只需 16.1 µs。这里还没算软件准备数据、DMA 搬运和重试时间；真实预算要把这些全部加进去。

CS setup/hold 不是“差不多就行”：CS 拉低后到第一个 SCLK 沿之间如果不到 50 ns，从机可能还没识别帧开始；最后一个 SCLK 沿到 CS 拉高之间不足 50 ns，最后一位可能还没锁存。模型里 `timing_check(20, 30)` 直接报：

```text
CS setup 20 ns < 50 ns
CS hold 30 ns < 50 ns
```

### 2. CRC 与重试的边界

CRC 只负责**发现**错误，不负责纠正。主机收到 NAK 或 CRC 不匹配时，必须决定重发哪一段。本章模型采用“逐字校验、失败后从失败字开始重试”：

```python
def burst_write(self, words, corrupt_at=None):
    done = 0
    self.frames_sent += 1
    self.now_us = int(self.now_us + self.burst_time_us(len(words)))
    for i, (addr, data) in enumerate(words):
        res = self.mmic.spi_write(addr, data, self.now_us, corrupt=(i == corrupt_at))
        if not res.ok:
            return False, done, i      # 返回失败位置，由上层重试剩余部分
        done += 1
    return True, done, -1
```

这个模型能演示两种故障：

- **瞬时故障**：第一次 burst 第 2 个字 CRC 错，重试后成功，配置继续；
- **持续故障**：同一位置连续 3 次都失败，触发 `ConfigError`，进入“复位 + 完整重放”的恢复路径。

真实芯片可能整包 CRC、按字节 CRC，或者没有硬件 NAK 而只有读回值异常。无论哪种，软件都要把“检测”和“恢复”分开：先确认错在哪一段，再决定重试还是重配。

### 3. DMA 与寄存器访问

配置数据量不大（本章模型 19 个字 = 95 字节），用 CPU 轮询 SPI 也能跑。但量产固件通常走 DMA，原因不是省那几十微秒，而是**让配置序列可排队、可超时、可与其他初始化并行**，并避免 CPU 在 SPI 传输时被阻塞：

```text
CPU 填配置缓冲（按 8 字节对齐）
        │
        ▼
DMA 逐块搬运到 SPI FIFO ──► 每次 burst 结束产生完成中断
        │
        ▼
CPU 在中断/任务里检查 CRC 结果，决定重试或进入下一阶段
```

要点：

- DMA 缓冲必须按控制器要求对齐（模型里按 8 字节对齐，19 字拆成 3 个 burst chunk）；
- **不要在 DMA 正在读配置缓冲时改写同一块内存**，否则可能发出混合内容；
- 配置阶段结束后，如果运行时还要通过 SPI 读寄存器（例如监控温度、读 PLL 状态），必须先确认 DMA 空闲并取得总线所有权，不能让 DMA 与 CPU 的寄存器访问交错；
- 使用内存屏障/缓存维护确保 CPU 写入对 DMA 可见（详见 [Ch 14 DMA 与 cache 一致性](./14-dma-and-cache-coherency.md)）。

### 4. RF 稳定等待为什么不能用固定 delay 糊弄

模型用固定 `2000 µs` 表示最坏稳定时间，但真实器件的 PLL 锁定时间随温度、供电、频段和个体差异变化。正确做法是：

1. 先等一个保守下限（避免频繁轮询）；
2. 再轮询 `RF_STATUS.PLL_LOCK` 和 `RF_STABLE`，带超时；
3. 超时则记录故障码、复位 RF、重试或进入安全状态。

只写 `delay_us(2000)` 不读状态，在冷启动或低压时可能还没锁就发 chirp；只读状态但不超时，则 PLL 坏掉时固件会死等。两者都要有。

## 对比与取舍

| 方案 A | 方案 B | 取舍 |
|---|---|---|
| 逐字 CS 传输 | burst 传输 | 逐字简单、易排错；burst 减少 CS 开销、提高总线利用率，但要求处理部分提交 |
| CRC-8 | 奇偶校验 | 奇偶实现最便宜，只能发现奇数位错；CRC 能发现多位/突发错，适合配置可靠性 |
| 固定 delay 等 RF | 轮询状态 + 超时 | 固定 delay 代码短但不可靠；轮询可靠但要处理超时与状态位 |
| 失败后重试剩余字 | 复位后完整重放 | 重试快，适合瞬时错；完整重放慢但保证状态一致，适合持续错/状态未知 |
| CPU 轮询 SPI | DMA + 完成中断 | 轮询简单、确定；DMA 释放 CPU、方便排队，但要处理对齐、缓存和总线互斥 |
| 写后不读回 | 关键寄存器读回 | 不读回省时间但会掩盖静默错误；读回增加一次传输，是配置可靠性的最低成本保险 |

## 跑一遍：SPI 配置仿真

脚本：[`code/16_spi_config.py`](./code/16_spi_config.py)。在仓库根目录执行：

```bash
.scratch/radar-env/bin/python embedded/mmwave_radar/code/16_spi_config.py
```

实测输出（Linux x86_64，Python 3.14.4）：

```text
== 1. register write / readback / CRC-8 ==
write 0x0100=0x1234  crc_calc=0xE7  ack=True
corrupt 1 bit        crc_rx=0x6B  crc_calc=0xE7  ack=False
read back 0x0100=0x1234  match=True
silent reg flip      readback=0x1235  mismatch detected=True

== 2. timing budget ==
burst  8 words (320 bits): 10 MHz=  32.1 us, 1 MHz=  320.1 us
burst 17 words (680 bits): 10 MHz=  68.1 us, 1 MHz=  680.1 us
frame config budget=100 us -> 10 MHz ok=True, 1 MHz ok=False
CS timing check (20 ns setup, 30 ns hold): ['CS setup 20 ns < 50 ns', 'CS hold 30 ns < 50 ns']

== 3. power-on sequence (10 MHz, no fault) ==
  SPI check CHIP_ID=0x1630 (Mode 0, 10 MHz)
  RF init: 6 regs, attempts=1, t=124 us
  RF_EN=1, wait 2000 us, RF_STATUS=0x0003 (PLL_LOCK|RF_STABLE)
  chirp profiles: 8 regs, t=2166 us
  frame config: 4 regs, t=2182 us
  frames=3 retries=0 final_rf_ctrl=0x0001

== 4. fault injection: CRC error -> retry -> recovery ==
  transient: retries=1 frames=4 ok=True
  persistent error: burst failed after 3 attempts at word 0
  recovery: reset model, replay sequence -> retries=3, frames=3
    SPI check CHIP_ID=0x1630 (Mode 0, 10 MHz)
    RF init: 6 regs, attempts=1, t=124 us
    RF_EN=1, wait 2000 us, RF_STATUS=0x0003 (PLL_LOCK|RF_STABLE)
    chirp profiles: 8 regs, t=2166 us
    frame config: 4 regs, t=2182 us
  recovered ok=True

== 5. DMA burst buffer ==
config words=19 payload=95 B burst=8 words (40 B) chunks=3 align=8B
```

读输出时重点看四个数字/现象：

- `crc_rx=0x6B` 与 `crc_calc=0xE7` 不等，说明 1 bit 翻转被 CRC 抓住；
- 10 MHz 与 1 MHz 的 burst 时间差约 10 倍，1 MHz 直接超出 100 µs 预算；
- 无故障上电序列从 t=124 µs 开始，RF 稳定等待把总时间推到 2166 µs；
- 瞬时故障只重试 1 次就恢复，持续故障在重试耗尽后走“复位 + 重放”。

## 踩雷集锦

1. **错误直觉：SPI 只要把线接对、时钟设高就能通信** → **正确认识**：Mode（CPOL/CPHA）、CS 极性、MSB/LSB、CS setup/hold 和从机最高 SCLK 必须同时匹配。模式不匹配时常见现象是读到全 `0xFF`/`0x00` 或 CRC 全错；先降速到 1 MHz、用示波器/逻辑分析仪确认第一个 bit，再恢复目标速率。复习 [Ch 3](../protocols/03-spi-protocol.md) 的采样沿。
2. **错误直觉：写完 RF 初始化后立刻写 chirp profile 就行，反正 SPI 写成功了** → **正确认识**：RF 初始化完成不等于 RF 稳定，PLL 锁定需要时间。写 `RF_EN` 后必须等待并轮询 `PLL_LOCK/RF_STABLE`，超时要报故障；否则 profile 可能被忽略，或者 RF 输出不稳定。
3. **错误直觉：SPI 有 CRC 就万事大吉，不需要读回** → **正确认识**：CRC 只验证“这一帧传输有没有被改”，不验证“从机有没有接受写、地址有没有写错、状态是否允许写”。关键寄存器（RF 使能、profile、frame 配置）必须读回比对；否则一个静默翻转会变成现场无法解释的雷达异常。
4. **错误直觉：CS 在每个字节之间拉高拉低没关系，只要总线上数据对** → **正确认识**：burst 中途拉高 CS 可能让从机把后续字当成新的命令，或者破坏内部地址自增；CS setup/hold 不足会丢首尾 bit。确认器件要求的是“整 burst 保持低”，并按 ns 级时序约束配置控制器。
5. **错误直觉：DMA 搬配置和 CPU 读寄存器可以同时进行，反正都是 SPI** → **正确认识**：同一 SPI 控制器/总线上的访问必须互斥；DMA 读缓冲时 CPU 改写缓冲会发出混合内容，运行时寄存器访问和 DMA 交错会破坏事务边界。切换前停 DMA、确认完成、做缓存维护和必要的屏障。

## 进阶：再往深一层

- **真实 MMIC 的 SPI 变体**：不少雷达 MMIC 使用 32-bit 地址 + 32-bit 数据，或把 CRC 放在 burst 末尾、或多器件共享总线用独立 CS。读完本章后，拿任意一颗 TI AWR / NXP S32R / Infineon CTRX 的 datasheet，找“SPI protocol / device configuration”章节，对照本章的“地址、数据、CRC、burst、状态机”五个维度做一张映射表。
- **配置状态机的故障注入**：在模型里加一个“写寄存器被静默忽略”的故障位，测试读回路径是否能发现；再加一个“RF_STATUS 卡在未锁”的故障，检查超时和恢复逻辑。这比只测 CRC 更接近量产问题。
- **上电时序与电源**：MMIC 往往要求数字 IO、1.8 V/3.3 V、RF 电源按顺序上电，复位释放与 SPI 首个事务之间也有最小间隔。软件能控制的是“等电源好、释放复位、读 ID、失败重试”，电源时序本身要和硬件一起验证。
- **从 SPI 到系统级配置**：量产项目通常由 AUTOSAR MCAL 的 SPI 驱动或厂商 SDK 的 `rfInit`/`chirpConfig`/`frameConfig` 完成底层搬运，但**配置顺序、校验、重试、故障码**仍是应用/系统层的责任。后续 [Ch 31 雷达 SoC 平台架构](./31-radar-soc-architecture.md) 和 [Ch 32 雷达 SoC 固件工程](./32-radar-soc-firmware-engineering.md) 会把这些放回整机启动链。
- **逻辑分析仪怎么抓**：触发 CS 下降沿，先看 `CHIP_ID` 读事务的 40 bit 是否与软件发出的完全一致；再看 RF 稳定后的 profile 写入。不要一上来抓整帧采集，配置问题通常在前几百微秒就出现了。

## 动手练习

1. 运行 `16_spi_config.py`，把 `SCLK_HZ` 改成 `1_000_000` 再跑一次；记录 frame config burst 的时间，并解释为什么 `FRAME_CFG_BUDGET_US=100` 会判失败。
2. 把 `crc8` 的多项式从 `0x07` 改成 `0x31`，先只改发送端、不改校验端，观察 `corrupt=False` 时是否也会报 CRC 错；再两端同时改，确认恢复。
3. 在 `power_on_sequence` 中去掉 `RF_STABLE_US` 等待（设为 0）并立即写 profile；观察模型抛出的 `ConfigError`，再恢复等待，确认状态机通过。
4. 把 `corrupt_at=0, persistent=True` 改成 `corrupt_at=2`，看持续故障在第几个字失败；思考为什么重试逻辑返回的是“剩余部分”的索引而不是原始索引。
5. 把 `BURST_WORDS` 从 8 改成 4，重算 19 个字的 DMA chunk 数和总传输时间；讨论 burst 变短对 CS 开销和重试粒度的影响。

## 本章重点整理

- 雷达 MMIC 配置是**有状态约束的事务**：读 ID → RF init → 等 RF 稳定 → chirp profile → frame config → 读回校验。
- SPI 的 Mode、SCLK、CS setup/hold、burst 边界必须同时匹配；不要只盯“数据对不对”。
- 40-bit word = 16-bit 地址 + 16-bit 数据 + 8-bit CRC；CRC 负责发现错误，重试/重放负责恢复。
- 时序预算公式：`t = (n_words × 40) / f_sclk + t_cs_setup + t_cs_hold`；预算要包含软件、DMA 和重试。
- RF 稳定不能只靠固定 delay，要轮询状态位并设置超时；持续错误要复位后完整重放，而不是只补写一个字。
- DMA 配置缓冲要按控制器要求对齐，且与 CPU 寄存器访问互斥；缓存一致性按 [Ch 14](./14-dma-and-cache-coherency.md) 处理。
- 失败路径（NACK、CRC 错、读回不一致、PLL 超时）要在设计时就定义故障码和恢复动作。

## 自我检核

- [ ] 不看笔记，能画出雷达 MMIC 从复位到 READY 的状态机，并说出每个阶段的进入/退出条件。
- [ ] 能解释为什么 CRC-8 比奇偶校验更适合配置链路，以及 CRC 不能替代读回校验的原因。
- [ ] 给定 SCLK、burst 字数和 CS setup/hold，能在纸上算出一次 burst 的耗时，并判断是否满足截止时间。
- [ ] 能说出瞬时 CRC 错和持续 CRC 错分别应该走什么恢复路径，为什么持续错不能只补写失败字。
- [ ] 能解释 DMA 配置时为什么要注意缓冲对齐、CPU 改写时机和与寄存器访问的互斥。
- [ ] 如果现场发现“SPI 写都成功但 RF 不工作”，你会按什么顺序检查模式、CRC、RF 状态位、profile 顺序和读回值？
- [ ] 能说出真实 MMIC 配置与本模型至少三个不同点（例如寄存器规模、CRC 范围、状态位定义）。

## 延伸阅读

- **[Linux Kernel Documentation — SPI](https://docs.kernel.org/spi/index.html)** — 读哪里：`SPI transfers`、`spi_message`/`spi_transfer` 与控制器驱动章节；学什么：Linux 如何把多个 transfer 聚合到一次 CS 有效周期内，以及同步/异步传输的边界；关联：对照本章的 burst 和 CS 约束，理解“一次 CS 内多字”在驱动层的表达。
- **[TI AWR1642 产品页](https://www.ti.com/product/AWR1642)** — 读哪里：Datasheet 的 “Serial Peripheral Interface (SPI)” 与 Technical Reference Manual 里的 device initialization/control 章节；学什么：真实毫米波雷达 SoC 的接口、寄存器与启动约束；关联：把本章教学寄存器模型映射到厂商手册的术语和流程。
- **[TI mmWave Radar Academy / Training](https://training.ti.com/mmwave-radar-training)** — 读哪里：与 sensor configuration、RF initialization、chirp/frame profile 有关的模块；学什么：RF init、profile、frame 配置在真实 SDK 中的先后关系；关联：本章上电序列的工程背景。
- **[AUTOSAR 标准文档入口](https://www.autosar.org/standards/)** — 读哪里：Classic Platform 的 MCAL 文档，重点看 SPI Handler Driver 的 channel/job/sequence 抽象；学什么：配置事务如何映射到 AUTOSAR 驱动分层与异步完成通知；关联：本章配置状态机在量产 BSW/MCAL 里的对应边界（后续 Ch 32）。
- **Elecia White《Making Embedded Systems》（O'Reilly）** — 读哪里：与状态机、调试、固件架构相关的章节；学什么：如何把外设初始化写成可测试、可恢复的状态机；关联：本章的配置状态机与错误处理模式。

现在配置链路已经能可靠跑通，下一步看低速传感器和调试控制台：I2C 的 NACK/时钟拉伸，以及 UART 命令 shell 如何在实时约束下工作。

→ [Ch 17 I2C / UART 与调试链路](./17-i2c-uart-debug.md)
