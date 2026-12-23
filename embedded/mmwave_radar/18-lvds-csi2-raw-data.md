# Ch 18 — LVDS / CSI-2 与原始数据链路

> **目标**：理解雷达 ADC 原始数据如何通过 LVDS/SerDes/CSI-2 从 MMIC 送到 SoC；掌握 lane 对齐、帧同步、CRC/ECC、ADC 打包与字节序，以及带宽估算的公式和适用条件。软件工程师负责配置、诊断和 DMA 抓取，不负责设计 PHY。
> **环境**：Linux x86_64，Python 3.14.4 + NumPy 2.5.5，`gcc 15.2.0`；运行 `.scratch/radar-env/bin/python` 下的纯仿真脚本。带宽与帧格式为教学模型，位宽/通道数/帧率可改。

## 为什么需要这个？

前面的章节里，雷达数据还停留在“信号处理算法”和“MMIC 寄存器配置”。真实系统中，MMIC 的 ADC 采样结果要先经过一条高速串行链路，才能进入雷达 SoC 的 DSP/HWA：

```text
天线 → MMIC（RF/IF/ADC） → 高速串行链路 → SoC（DMA → range/Doppler/CFAR） → 跟踪 → CAN/Ethernet
```

这条链路一旦配错，后面所有算法都会收到“看起来有数据、其实是垃圾”的帧：字节序反了、位宽对不上、lane 偏移了一个 word、CRC 只覆盖了 payload 没覆盖头部。表现可能是距离谱全是镜像、角度符号随机，或者帧率正常但偶尔整帧内容错乱。

对 Linux 网络/驱动背景的读者，可以把它类比成“MAC 收到了一串 DMA 描述符指向的帧，但 PHY 的 lane 顺序、VLAN 标签和 checksum offload 都没配对”。区别在于：CSI-2/LVDS 这边没有一套统一的内核网络栈帮你兜底，很多对齐、字节序和 CRC 要在自己的驱动里处理。

本章的边界要说清楚：**软件工程师通常不设计 SerDes PHY、不画差分对、不做眼图**；但必须能：

- 配置 deserializer/CSI-2 receiver 的 lane 数、速率、虚拟通道、reset 序列；
- 读懂 link lock、lane skew、CRC/ECC 错误计数等诊断寄存器；
- 把 DMA 收到的原始数据按正确格式解包（位宽、字节序、通道映射）；
- 估算链路带宽，判断“需不需要加 lane”或“12-bit 打包是否值得”。

## 先建立直觉

把整条原始数据链路想成“并行采样 → 串行搬砖 → 再并行还原”的过程：

```text
MMIC 侧                                      SoC 侧
┌──────────────┐   ┌───────────┐           ┌────────────┐   ┌─────────────┐
│ ADC 采样      │   │ 打包/串行化│  lane0   │ 解串器      │   │ 字对齐/帧同步│
│ 4 RX × 256   │──►│ packer    │══════════►│ deserializer│──►│ word align  │
│ × 64 chirp   │   │ SerDes TX │  lane1   │ (CDR/8b10b) │   │ frame sync  │
│ int16/12-bit │   │           │══════════►│            │   ├─────────────┤
└──────────────┘   └───────────┘           └────────────┘   │ CRC/ECC 检查 │
                                                            └──────┬──────┘
                                                                   ▼
                                                              DMA → range cube
```

lane skew 是这条链路最典型的“物理问题在软件侧暴露”的场景：

```text
理想：
  lane0: [SYNC][D0][D1][D2][D3]...
  lane1: [SYNC][D0][D1][D2][D3]...

实际（lane1 晚 1 个 word 到达）：
  lane0: [SYNC][D0][D1][D2][D3]...
  lane1: ......[SYNC][D0][D1][D2]...

不做 deskew 直接配对：
  (SYNC, ???) (D0, SYNC) (D1, D0) ...  ← 全部错位
按每条 lane 的 SYNC 找起点后再配对：
  (D0, D0) (D1, D1) ...               ← 恢复正确通道映射
```

这里的关键直觉：**同步字/帧头是“锚点”**。没有锚点，软件无法区分“数据晚到了”还是“通道接反了”；有了锚点，才能对每条 lane 做 word 对齐与 deskew。

## 链路层：LVDS、SerDes、FPD-Link 与 CSI-2

这些名词经常被混用，先把层次拆开：

| 名称 | 属于哪一层 | 作用 | 软件能看到什么 |
|---|---|---|---|
| LVDS | 电气层 | 低压差分信号，抗共模噪声，常用于板内/短距高速传输 | 通常不可见；看到的是解串后的并行数据 |
| SerDes | 物理层器件/技术 | Serializer + Deserializer，把并行数据串行化并恢复时钟 | 链路 lock、lane 数、速率、错误计数 |
| FPD-Link（TI） | SerDes 链路方案 | 在 coax/STP 上传输视频/雷达数据，许多型号带反向控制通道（I2C/GPIO） | 通过 I2C 配置串行器/解串器、查 link 状态 |
| GMSL（ADI/Maxim） | SerDes 链路方案 | 与 FPD-Link 类似的视频/传感器串行链路 | 同理，具体寄存器看器件手册 |
| MIPI CSI-2 | 协议层 | 面向摄像头/传感器的包协议：短包（同步事件）+ 长包（payload），跑在 D-PHY/C-PHY 上 | 帧/行同步、虚拟通道、data type、CRC/ECC |

注意两个常见混淆：

- **CSI-2 不是物理层**：CSI-2 定义包格式和同步，D-PHY/C-PHY 才是物理层；FPD-Link 是另一套 SerDes 链路，可以承载 CSI-2 包，也可以承载厂商自定义格式。
- **LVDS 不是 Ethernet**：LVDS 是电气层，没有 MAC、没有 IP/ARP、没有 VLAN。把 LVDS 数据直接丢给 Linux 的 Ethernet 栈或按 MTU 解析，只会得到垃圾。

### MIPI CSI-2 的包结构（软件关心的部分）

CSI-2 用短包和长包承载事件与数据：

```text
短包（Short Packet）：同步事件，如 Frame Start / Frame End / Line Start / Line End
┌────────────┬────────────┬────────────┐
│ Data ID    │ Frame/Line │ ECC        │   （4 字节包头）
│ VC + 类型  │ 编号/计数  │            │
└────────────┴────────────┴────────────┘

长包（Long Packet）：承载一行/一帧像素或原始数据
┌────────────┬────────────┬────────────┬──────────────┬────────────┐
│ Data ID    │ Word Count │ ECC        │  Payload     │ CRC-16     │
│ VC + 类型  │ 字节数     │            │  RAW8/10/12… │ 校验 payload│
└────────────┴────────────┴────────────┴──────────────┴────────────┘
```

软件通常直接看到的是 CSI-2 receiver 提供的“帧/行 + data type + 虚拟通道（VC）”抽象；至于包头 ECC 和 payload CRC，有的控制器硬件会检查并丢包，有的需要驱动读错误计数。原始雷达数据常用 RAW10/RAW12/RAW14 或厂商自定义数据 type；如果是自定义数据，解包规则以 MMIC/解串器手册为准。

## 原始 ADC 数据如何打包

一个雷达原始数据立方体通常有四个维度：`chirp × rx × sample`（外加可选的 I/Q 两路）。打包时要明确五件事：

| 要素 | 常见选择 | 软件影响 |
|---|---|---|
| 样本位宽 | 12-bit / 14-bit / 16-bit | 12-bit 如果装在 16-bit 容器里会浪费 25% 带宽；打包成 12-bit 则解包要移位/拼字节 |
| 实数还是复数 | 实数 ADC 或 I/Q 两路 | I/Q 是双倍数据量（2×16 bit），解包时 channel/imag 维度要拆开 |
| 字节序 | 链路常约定 big-endian；主机多为 little-endian | 用 `struct('>i2')`/`np.dtype('>i2')` 显式指定，不要靠主机默认 |
| 通道顺序 | `[chirp][rx][sample]`、`[rx][chirp][sample]` 等 | 顺序错会导致 Doppler/angle 维度错位，必须在驱动和算法间共享一份约定 |
| 有符号/无符号 | ADC 原始码多为无符号/偏移码，DSP 用有符号 | 12-bit 无符号转有符号要做符号扩展或减去中点，避免把 0x800 当成 -2048 |

以本章脚本的示例帧为例：`shape=(2 chirp, 2 rx, 4 sample)`，`int16`，大端字节序。第一个样本故意设为 `0x1234`：

```python
payload = cube.astype(">i2", copy=False).tobytes(order="C")
```

在线上是大端字节 `12 34`；如果主机错误地按 little-endian 解，得到 `0x3412 = 13330`，而正确值是 `0x1234 = 4660`。这类错误在纯噪声数据里可能只表现为“数值偏大/偏怪”，在强目标上则会让相位和幅度全部失真。

雷达帧头通常还带 `frame_id`、维度（chirp/rx/sample）、格式（real/IQ、位宽）和 payload 长度。这些元数据不是装饰：解包前必须校验维度和长度，否则一个被截断的 DMA 缓冲会被解释成“另一帧”。

## lane 对齐、frame sync、CRC 与 ECC

### word alignment 与 deskew

SerDes 接收端要完成两件事：

1. **bit/word alignment**：从串行流里找到符号边界（例如 8b/10b 的 comma、同步字、或协议定义的 sync pattern）；
2. **lane deskew**：多 lane 并行时，每条 lane 的到达时间可能差几个 bit/word。接收端用每条 lane 的同步字确定偏移，再用弹性缓冲（elastic buffer）把各 lane 对齐到同一拍。

这些动作通常由硬件 CDR + 解串器完成；软件的职责是：配置 lane 数和速率、执行 reset/初始化序列、检查 `link_lock`、读取 `lane_skew`/错误计数、在链路不稳定时重训。**不要假设“链路 lock 了就一定对齐”**：有些器件 lock 和 deskew 是两个状态位，要看手册确认。

软件仍可能看到帧级同步问题：帧头丢了、同步字错了、lane 映射配反了。本章模型用 16-bit sync word `0xA55A` 演示：如果 lane1 晚一个 word，直接 `zip` 会得到 `(0xA55A, 0x0000)`、`(0x1111, 0xA55A)` 这样的错位配对；按每条 lane 找 sync 下标后，偏移差 1，deskew 后配对才相等。

### frame sync 与时间戳

frame sync 决定“这一帧从哪里开始、到哪里结束”。雷达采集通常需要和 chirp/frame 的硬件触发对齐：

- 帧起始用硬件信号或 CSI-2 Frame Start 短包标记；
- 帧号（frame_id）随帧递增，用于检测丢帧/重复帧；
- 时间戳应在 frame start（或 chirp 0）由硬件锁存，而不是等 DMA 完成后再打（详见 [Ch 20](./20-radar-data-acquisition-pipeline.md)）。

### CRC 与 ECC：发现错误 vs 纠正错误

| 机制 | 位置 | 能力 | 适用 |
|---|---|---|---|
| 奇偶校验 | 任意 | 只检奇数 bit 错 | 成本最低，但不够 |
| CRC | 包/帧末尾 | 检测多位突发错误，**不能纠正** | payload、帧完整性校验 |
| ECC（如 SECDED） | 包头/控制字段 | 纠正 1 bit、检测 2 bit | 元数据（帧号、长度、VC）比 payload 短，适合纠错 |
| 序列号/帧号 | 协议头 | 检测丢帧、重复、乱序 | 配合 CRC 使用，不替代 CRC |

CSI-2 长包的包头用 ECC 保护，payload 用 16-bit CRC；本章教学协议用 CRC-32 覆盖 **header + payload**。为什么要覆盖 header？看脚本的演示：只改 `frame_id` 的一个字节，payload 没动，如果 CRC 只算 payload 会“通过”，但整帧其实已经错帧号了。CRC 覆盖范围要写入协议文档，并在两端用同一份字节范围实现。

## 带宽怎么估：公式与条件

原始数据率的基本公式是：

```text
payload_bps = n_rx × n_samples × n_chirps × bits_per_sample × fps
line_bps    = payload_bps × line_coding_overhead × protocol_overhead
per_lane    = line_bps / n_lanes
```

代入脚本假设：4 RX、256 samples、64 chirps、16-bit 实数、20 fps：

- `payload_bps = 4 × 256 × 64 × 16 × 20 = 20,971,520 bps ≈ 20.97 Mbps`
- 8b/10b 编码开销 `10/8 = 1.25`，协议头/帧间隙假设 10%：`20.97 × 1.25 × 1.10 ≈ 28.84 Mbps`
- 1/2/4 lane 每 lane 分别为 28.84 / 14.42 / 7.21 Mbps

这些数字成立的条件必须说清楚：

- 这是 **ADC 原始实数样本**，不含 I/Q（I/Q 翻倍到 41.94 Mbps 原始、57.67 Mbps 编码后）；
- 帧率 20 fps、每 chirp 每 RX 256 点、16-bit 容器；如果实际是 12-bit 打包，原始数据降为 15.73 Mbps（16→12 少 25% 位）；
- 8b/10b 是示例编码；若链路用 64b/66b，编码开销是 `66/64 = 1.03125`，不是 1.25；具体以 SerDes 手册为准；
- 没有计入反向控制通道、嵌入式数据、blanking 和错误重传；批量抓取/标定模式可能远高于 20 fps，需要重新算。

工程上宁可留 30–50% 余量：带宽估算是“最低线速”，还要考虑突发、协议开销、时钟容差和未来分辨率升级。

## 底层机制：它是怎么运作的？

### 串行化、CDR 与编码

并行 ADC 数据先被打包成字，再经 SerDes 串行化。接收端没有独立的时钟线（或只有参考时钟），要靠 **CDR（Clock and Data Recovery）** 从数据跳变中恢复采样时钟；这就是为什么链路需要 8b/10b 或 64b/66b 这类编码：

- 保证足够的跳变密度，让 CDR 不失锁；
- 保持直流平衡（DC balance），避免交流耦合后基线漂移；
- 提供 comma/同步特征，用于 bit/word 对齐。

8b/10b 把 8 bit 映射成 10 bit（额外 25% 带宽），同时提供控制字符（comma）用于对齐；64b/66b 用 2 bit 同步头 + 64 bit 数据，开销只有 3.125%，是现代高速链路更常见的选择。具体选哪种取决于 SerDes/CSI-2 版本和速率。

### 帧同步与 DMA 抓取

解串器把对齐后的数据送给 CSI-2 receiver 或并行采集接口，SoC 侧通常用 DMA 把每一帧/每一行搬到内存。软件需要保证：

- DMA 目标缓冲按 cache line（常见 32/64 B）和控制器要求对齐；
- 在启动 DMA 前清理/无效化 cache（见 [Ch 14](./14-dma-and-cache-coherency.md)）；
- 帧结束/行结束中断或描述符完成中断里只做“标记缓冲就绪”，不要做重活；
- 缓冲区大小按最大帧长分配，并检查实际收到的长度与帧头声明是否一致。

### 错误处理策略

链路错误分三层：

1. **物理/链路层**：CDR 失锁、lane skew 超限、8b/10b disparity 错误 → 查链路状态、重训、降速或减少 lane，必要时复位 deserializer；
2. **包/帧层**：CRC 错、ECC 不可纠、帧头长度不合理 → 丢弃当前帧，记录错误计数，等待下一帧同步；
3. **数据层**：格式/维度/帧号不连续 → 丢弃或标记无效，通知上层（跟踪/融合）不要把坏帧当有效目标。

雷达数据通常可以丢单帧（下一帧 50 ms 后再来），但不应该把坏帧继续送进 FFT/CFAR；如果连续丢帧超过阈值，要进入降级/故障状态。

## 对比与取舍

| 方案 A | 方案 B | 取舍 |
|---|---|---|
| LVDS 并行 + 源同步时钟 | SerDes 串行（FPD-Link/GMSL） | 并行线多、抗干扰和距离受限；SerDes 线少、距离长，但要 CDR/链路训练和配置 |
| 8b/10b 编码 | 64b/66b 编码 | 8b/10b 开销 25%、控制字符成熟；64b/66b 开销约 3.1%，但对齐/实现更复杂 |
| 12-bit 打包 | 16-bit 容器 | 12-bit 省 25% 带宽，但解包要移位/拼字节、边界处理容易错；16-bit 对齐简单、浪费带宽 |
| CRC | ECC | CRC 擅长检错、实现简单，不能纠错；ECC 能纠 1 bit，适合短包头/控制字段，长 payload 用 CRC 更实际 |
| 单 lane 高速 | 多 lane 降速 | 单 lane 省引脚/少 deskew，但每 lane 速率和 PCB 要求高；多 lane 每 lane 速率低，但要处理 lane 间 skew |

## 跑一遍：原始帧打包、CRC 与 lane skew

脚本：[`code/18_lvds_frame.py`](./code/18_lvds_frame.py)。执行：

```bash
.scratch/radar-env/bin/python embedded/mmwave_radar/code/18_lvds_frame.py
```

实测输出（Linux x86_64，Python 3.14.4）：

```text
== 1. bandwidth estimate ==
assume: 4 RX x 256 samples x 64 chirps x 16-bit real x 20 fps
raw payload = 20.97 Mbps (2.62 MB/s)
8b/10b x1.25 + 10% overhead = 28.84 Mbps
  1 lane(s): 28.84 Mbps per lane
  2 lane(s): 14.42 Mbps per lane
  4 lane(s): 7.21 Mbps per lane
12-bit packed saves 25% (16->12): raw 15.73 Mbps
complex I/Q (2x16 bit): raw 41.94 Mbps -> coded 57.67 Mbps

== 2. pack / unpack / CRC (small sample frame) ==
shape=(2, 2, 4) header=18B payload=32B crc32=0x16D256AA
header hex: 4c5601000000002a00020200040100000020
payload first 8B: 1234064c0672fe63  (sample0 BE = 0x1234)
unpack: {'frame_id': 42, 'n_chirps': 2, 'n_rx': 2, 'n_samples': 4, 'fmt': 1} crc_ok=True roundtrip_equal=True
wrong endianness (<i2): sample0=13330 != BE 4660
1-bit flip in payload: stored=0x16D256AA calc=0x6063687D crc_ok=False
header byte flip: payload-only CRC matches=True but header+payload CRC ok=False

== 3. lane sync / word alignment / skew ==
naive zip pairs: [('0xa55a', '0x0'), ('0x1111', '0xa55a'), ('0x2222', '0x1111')] ...
sync offset lane0=0 lane1=1 -> deskew=1 word(s)
aligned pairs match: True
lane without sync (0x0 first) -> link NOT ready, drop frame
```

输出对应的四个检查点：

- 带宽从 payload 20.97 Mbps 涨到编码后 28.84 Mbps，lane 数只改变“每 lane 速率”，不改变总带宽；
- `header=18B` 包含 magic/版本/帧号/维度/格式/length，解包时先校验维度再 reshape；
- 字节序错误把 `4660` 变成 `13330`；CRC 一次覆盖 header+payload，改 frame_id 也会被抓到；
- lane1 晚 1 个 word 时 naive zip 立刻错位；按 sync 对齐后 4 个 word 全部匹配，没 sync 的 lane 直接判 link not ready。

## 踩雷集锦

1. **错误直觉：ADC 是 12-bit，所以链路带宽按 12-bit 算就行** → **正确认识**：如果链路/驱动把 12-bit 样本装在 16-bit 容器里（方便对齐），线上仍然传 16 bit，带宽多 25%，解包也必须按 16-bit 步长读。要省带宽必须真的做 12-bit 打包（如 RAW12 的 2 样本/3 字节），并同步修改解包和 stride。
2. **错误直觉：通道映射不重要，反正数据都在缓冲里，FFT 会自己处理** → **正确认识**：`[chirp][rx][sample]` 和 `[rx][chirp][sample]` 在内存里完全不同；lane 到 RX 的映射错一位，Doppler 和 angle 都会错。驱动和算法之间必须共享一份维度/stride/通道映射表，并用已知测试图样（单通道注入）验证。
3. **错误直觉：链路上所有 lane 同时到达，直接按数组下标拼就行** → **正确认识**：lane 间存在 skew，PCB 走线、连接器和解串器缓冲都会引入差异。接收端要做 word alignment 和 deskew；软件至少检查每条 lane 的 sync 和 skew 状态，不能假设 `zip(lane0, lane1)` 天然对齐。
4. **错误直觉：CRC 只算 payload 就够了，头部由链路层保证** → **正确认识**：如果 CRC 不覆盖帧头，`frame_id`、长度、维度被改坏时 payload 仍可能“校验通过”，导致错帧号/错维度进入算法。CRC 覆盖范围要包含所有软件依赖的头部字段；若使用 CSI-2，则理解包头 ECC 与 payload CRC 各自保护哪一段。
5. **错误直觉：LVDS/CSI-2 就是另一种以太网，用 MTU/帧头解析就行** → **正确认识**：LVDS 是电气层，CSI-2 是传感器包协议，没有 Ethernet MAC/IP/VLAN/FCS 这套语义。拿 Ethernet 解析器或 MTU=1500 的假设去读原始帧，只会把同步字和样本当成乱码；先确认链路类型，再按对应协议解包。

## 进阶：再往深一层

- **CSI-2 的虚拟通道（VC）与 data type**：同一物理链路上可以复用多个虚拟通道，区分不同传感器/不同数据流；raw10/raw12 的打包格式（例如 RAW10 的 4 像素装 5 字节）是实际解包最容易错的细节，建议拿 MIPI 规范或传感器手册逐位核对。
- **D-PHY 与 C-PHY**：D-PHY 用独立时钟 lane + 数据 lane，C-PHY 用 trio 编码（无独立时钟）；两者带宽计算和 lane 概念不同。软件通常通过 receiver 驱动配置，不必手写 PHY 时序，但要懂“为什么 lane 数/速率配置不匹配会 link 不上”。
- **FPD-Link/GMSL 的反向通道**：很多 SerDes 链路上行传数据、下行传 I2C/GPIO/中断，用来配置远端 MMIC/摄像头。调试时要分清“数据 link 没锁”与“反向控制通道没通”：前者查 lane/速率/线缆，后者查 I2C alias、地址和远端供电。
- **链路诊断与测试图样**：量产硬件通常支持 PRBS、固定 ramp、checkerboard 等测试模式，用来区分“ADC 数据本身有问题”还是“打包/链路有问题”。软件应能触发测试图样并读错误计数器；这比在 FFT 结果里猜原因高效得多。
- **与雷达 SoC 的接口**：不同平台可能把 CSI-2 receiver 直接连到 HWA/DMA，或先落到 L2/DDR 再由 DSP 读取；这会影响缓冲布局、cache 维护和带宽规划，详见 [Ch 20](./20-radar-data-acquisition-pipeline.md) 和 [Ch 31](./31-radar-soc-architecture.md)。

## 动手练习

1. 运行 `18_lvds_frame.py`，把 `n_rx` 从 4 改成 3、`fps` 从 20 改成 30，重新算 raw/coded 带宽和每 lane 速率；说明为什么 3 lane 时每 lane 速率不是简单除以 4。
2. 把样本位宽从 16 改成 12（在带宽函数里），但保持 payload 仍按 16-bit 打包，比较“名义 12-bit”和“实际 16-bit 容器”的带宽差异；再用 12-bit 打包公式算一次。
3. 修改 `pack_frame`，让大端改成小端（`<i2`），但解包仍用 `>i2`；观察 `roundtrip_equal` 和第一个样本值如何变化，并写出两端必须一致的三项约定。
4. 把 `lane1` 的偏移从 1 个 word 改成 2 个 word，验证 deskew 是否仍能找到 sync；再删掉 lane1 的 sync，观察脚本如何判定 link not ready。
5. 在 `unpack_frame` 里去掉 header 的 CRC 覆盖（只对 payload 算 CRC），重复“只改 frame_id”的测试，记录结果并解释为什么这种设计会漏错。

## 本章重点整理

- 原始数据链路分三层：电气/SerDes（LVDS、FPD-Link、GMSL）、协议（CSI-2 短包/长包、VC、data type）、软件打包（位宽、字节序、通道顺序、帧头）。
- 软件职责是配置、诊断、DMA 抓取和解包，不是设计 PHY；但要能读 link lock、lane skew、CRC/ECC 错误计数。
- lane deskew 靠每条 lane 的同步字/锚点；没有锚点，`zip` 会把通道拼错。帧同步与 `frame_id` 用于检测丢帧/错帧。
- CSI-2 包头有 ECC，长包 payload 有 CRC-16；自定义雷达链路可用 CRC-32 覆盖 header+payload。CRC 负责检错，ECC 适合纠短元数据的 1-bit 错。
- 带宽公式：`n_rx × n_samples × n_chirps × bits × fps`，再乘编码开销（8b/10b=1.25，64b/66b≈1.03125）和协议开销，最后除以 lane 数；必须写清位宽、实数/IQ、帧率等条件。
- 12-bit 装在 16-bit 容器不省带宽；I/Q 翻倍；字节序错误会把 `0x1234` 读成 `0x3412`；这些都要在解包前校验。

## 自我检核

- [ ] 不看笔记，能画出 ADC → SerDes → 解串 → word align → frame sync → CRC → DMA 的完整链路，并说出每层软件能看到什么。
- [ ] 能解释 LVDS、SerDes、FPD-Link、CSI-2 各在哪一层，为什么“CSI-2 不是物理层”“LVDS 不是 Ethernet”。
- [ ] 给定 RX 数、采样点数、chirp 数、位宽、帧率和编码方式，能算出 payload 带宽、编码后带宽和每 lane 速率，并写出成立条件。
- [ ] 能解释 12-bit 打包 vs 16-bit 容器的带宽/解包取舍，以及 I/Q 数据为什么要按 2× 计算。
- [ ] 能说清 lane skew 的表现、sync word 如何用于 deskew，以及为什么没有 sync 就不能硬拼数据。
- [ ] 能解释 CRC 覆盖 header+payload 与只覆盖 payload 的差别，并说明 CRC 与 ECC 各自适合保护什么。
- [ ] 如果雷达距离谱出现镜像/角度异常，你会按什么顺序检查位宽、字节序、通道映射、lane 对齐和 CRC 计数？

## 延伸阅读

- **[MIPI CSI-2 Specification 页面](https://www.mipi.org/specifications/csi-2)** — 读哪里：CSI-2 规范概览与版本说明，重点找 short/long packet、Data ID/VC、ECC/CRC 的定义；学什么：协议层标准结构，理解本章 CSI-2 包头/payload 保护的规范依据；关联：把本章教学帧格式映射到真实 CSI-2 包。
- **[Linux Kernel Documentation — Media Subsystem](https://docs.kernel.org/driver-api/media/index.html)** — 读哪里：V4L2/media controller 与 CSI-2 receiver 相关驱动文档入口；学什么：Linux 如何管理传感器/接收器/CSI-2 链路与 DMA 缓冲；关联：理解“配置、诊断、DMA 抓取”在 Linux 驱动里的分工。
- **[TI FPD-Link SerDes 产品与资料](https://www.ti.com/interface/fpd-link-serdes/overview.html)** — 读哪里：FPD-Link III/IV 的链路结构、反向通道与器件选型资料；学什么：SerDes 链路如何承载传感器数据并复用控制通道；关联：本章 FPD-Link 与 LVDS/CSI-2 层次划分的工程背景。
- **[MIPI D-PHY Specification 页面](https://www.mipi.org/specifications/d-phy)** — 读哪里：D-PHY 规范概览与 lane/HS-LP 模式说明；学什么：CSI-2 下面的物理层是什么、为什么 lane 数/速率配置会影响 link；关联：补齐本章“CSI-2 不是物理层”的下半块，区分协议层与 D-PHY 的职责。

原始数据到达 SoC 内存后，下一章换一个方向：如果数据要走车载以太网到域控制器，100BASE-T1/1000BASE-T1、VLAN、TSN 和 gPTP 会带来哪些新的配置与诊断问题。

→ [Ch 19 车载以太网](./19-automotive-ethernet.md)
