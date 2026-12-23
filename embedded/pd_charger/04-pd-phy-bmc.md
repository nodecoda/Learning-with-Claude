# Ch 04 — PD 物理层：BMC、SOP 与 CRC-32

> **目标**：理解 USB PD 在 CC 单线上如何用 BMC（Biphase Mark Coding）同时传时钟和数据；掌握每个 bit 的起始跳变、`1` 的中点跳变、SOP/SOP'/SOP'' 的目标差异、CRC-32 校验与前导/EOP 的位置；能解释 270kbps 下的 3.704µs 位时间、6/10/26 字节帧时长和 CRC 错误注入结果；明确真实前导/EOP 波形与电气参数必须按规范/示波器确认（guided）。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4），Linux x86_64；本章脚本 [`code/04_bmc_phy.py`](./code/04_bmc_phy.py)，公共实现 [`code/pd_core.py`](./code/pd_core.py)。脚本只依赖 Python 标准库，所有输出均已在本机重跑核对。

## 为什么需要这个？

Ch 03 解决的是“有没有插上、谁供电、哪根 CC 通信”。插上之后，Source 与 Sink 要在同一根 CC 线上交换 `Source_Capabilities`、`Request`、`Accept`、`PS_RDY` 等消息，但 CC 没有单独的时钟线，也没有像 USB 数据对那样的独立差分对。

PD 的物理层必须一次解决五个问题：

- **自同步**：接收端没有外部时钟，怎么从波形里恢复每个 bit 的边界？
- **无长连 0/1**：如果数据里出现一长串 0 或 1，接收端会不会丢时钟？
- **区分对端与线缆**：怎么知道这条消息是发给 Source/Sink、线缆近端 e-marker，还是线缆远端？
- **检错**：CC 上可能有噪声、边沿退化、冲突；接收端如何发现坏帧？
- **算清时间预算**：270kbps 下，一个 6 字节控制消息和 26 字节 `Source_Capabilities` 各占多少微秒？还要给前导/SOP/EOP 和 GoodCRC 留多少余量？

BMC 就是为“单线、无独立时钟、短帧、半双工”设计的编码。CRC-32 负责发现帧内错误，SOP/SOP'/SOP'' 负责寻址到不同物理对象。理解这一层，才能在示波器或协议分析仪上看出“这不是简单的 UART，也不是 Manchester”。

## 先建立直觉

### 直觉 1：BMC 像带节拍器的单线编码

```text
bit 周期:        bit0        bit1        bit2        bit3
                 (0)         (1)         (1)         (0)
                ┌────┬────┐ ┌────┬────┐ ┌────┬────┐ ┌────┬────┐
半 bit:          φ1   φ2    φ1   φ2    φ1   φ2    φ1   φ2
                │    │    │ │    │    │ │    │    │ │    │    │
规则: 每个 bit 起点必跳变；bit=1 中点再跳变；bit=0 中点不跳变
```

把 CC 上的 BMC 想成一条“节拍器 + 数据”的线：

- **每个 bit 周期开始必有一次跳变**：接收端看到这些边沿就能对齐 bit 边界，不需要额外时钟线。
- **bit=1 时，周期中点再跳变一次**：同一个 bit 周期内出现两次边沿（起点 + 中点）。
- **bit=0 时，周期中点不跳变**：只有起点那一次边沿。
- 因为每个 bit 起点都有边沿，连续 0 或连续 1 都不会让线路长期不变，时钟恢复有保障。

注意：BMC 不是 Manchester。Manchester 通常在**每个 bit 中点**必跳变，用跳变方向表示 0/1；BMC 是**每个 bit 起点必跳变**，用中点“有没有再跳”表示 1/0。两者都能自同步，但波形规则不同。

### 直觉 2：一帧 PD 报文像“信封 + 内容 + 封条”

```text
[ Preamble ][ SOP / SOP' / SOP'' ][ Header 2B ][ Data Objects 0..7 × 4B ][ CRC-32 4B ][ EOP ]
    前导         起始定界             16-bit        控制=0 个；数据=1..7 个      校验         结束
                                      消息头
```

- **Header** 是信封上的标签：消息类型、Source/Sink、DFP/UFP、协议版本、MessageID、对象数、是否扩展消息。
- **Data Objects** 是内容：例如 PDO、RDO、VDM。
- **CRC-32** 是封条：覆盖 Header + Data Objects（扩展消息还覆盖扩展头/数据），不覆盖前导/SOP/EOP/CRC 自身。
- **GoodCRC** 是收件回执（Ch 05 详谈），它不是业务上的 Accept。

真实示波器上，前导、SOP/SOP'/SOP''、EOP 都有规范定义的波形序列、边沿速率和电气容差；本教学模型只实现 bit 级 BMC 与帧内 CRC，**不对前导/SOP*/EOP 做 bit-exact 波形**。涉及板级调试、认证和示波器判读时，必须查对应 PD 版本的规范和 PHY 电气章节（guided）。

## 核心概念

### 1. BMC 编解码

脚本 [`code/pd_core.py`](./code/pd_core.py) 中的 BMC 模型用“每个 bit 两个半 bit 采样点”表示电平：`bmc_encode()` 在每个 bit 起点翻转一次，bit=1 时中点再翻转一次；`bmc_decode()` 检查起点跳变，并按中点是否翻转还原 0/1。

下面是与完整脚本等价的关键片段（完整脚本还包含 CRC、帧时长和错误注入输出）：

```python
# 摘自 embedded/pd_charger/code/pd_core.py
def bmc_encode(bits: str, start_level: int = 0) -> list[int]:
    level = start_level & 1
    out: list[int] = []
    for ch in bits:
        if ch not in "01":
            raise ValueError(f"bit must be 0/1, got {ch!r}")
        level ^= 1          # 每个 bit 起点必跳变
        first = level
        second = level
        if ch == "1":
            level ^= 1      # bit=1：中点再跳变
            second = level
        out.extend((first, second))
    return out

def bmc_decode(levels: list[int], start_level: int = 0) -> str:
    if len(levels) % 2:
        raise ValueError("levels must have even length (2 samples per bit)")
    if not levels:
        return ""
    if levels[0] == (start_level & 1):
        raise ValueError("missing start transition at bit 0")
    prev_second = start_level & 1
    bits: list[str] = []
    for i in range(0, len(levels), 2):
        first, second = levels[i] & 1, levels[i + 1] & 1
        if first == prev_second:
            raise ValueError(f"missing start transition at bit {i // 2}")
        bits.append("1" if first != second else "0")
        prev_second = second
    return "".join(bits)

def bmc_waveform(bits: str, start_level: int = 0) -> str:
    levels = bmc_encode(bits, start_level)
    return "".join("-" if lv else "_" for lv in levels)
```

### 2. CRC-32、帧时长与 BMC 实测

[`code/04_bmc_phy.py`](./code/04_bmc_phy.py) 调用 `pd_core.py` 的 CRC-32、BMC、Message 编解码，并对 CRC 做错误注入。运行命令：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/04_bmc_phy.py
```

本机实测输出（Python 3.14.4）：

```text
== CRC-32 校验 ==
crc32('123456789') = 0xcbf43926
Source_Capabilities(1 PDO) bytes=a1 11 2c 91 01 00 da 2e 2c 31
payload=6B crc=0x312c2eda

== BMC 波形（10 bit） ==
bits     : 10110010
levels   : 1011010100110100
waveform : -_--_-_-__--_-__
decoded  : 10110010

== 位时间与报文时长 ==
bit_rate=270 kbps -> bit_time=3.704 us
 6 bytes -> 177.8 us (不含前导/SOP*/EOP)
10 bytes -> 296.3 us (不含前导/SOP*/EOP)
26 bytes -> 770.4 us (不含前导/SOP*/EOP)
CRC/长度字段：header 2B + data objects 4B each + CRC 4B

== 错误注入：翻转 CRC 最低位 ==
rejected: CRC mismatch: got 0x302c2eda, calc 0x312c2eda

== SOP 类型（协议层标签，真实波形 guided） ==
SOP   -> 端口对端 Source<->Sink
SOP'  -> 线缆近端 e-marker/plug
SOP'' -> 线缆远端（如适用）
```

### 3. 逐行读输出

**CRC-32 校验**：

- `crc32('123456789') = 0xcbf43926` 是 CRC-32/ISO-HDLC（与 `zlib.crc32` 一致）的标准检查向量：反射多项式 `0xEDB88320`（正规写法 `0x04C11DB7`）、初值 `0xFFFFFFFF`、结果再异或 `0xFFFFFFFF`。
- `Source_Capabilities(1 PDO)` 的 10 字节是 `a1 11 2c 91 01 00 da 2e 2c 31`：前 2 字节 `a1 11` 是 Header（小端值 `0x11A1`），中间 4 字节 `2c 91 01 00` 是一个 Fixed PDO，最后 4 字节 `da 2e 2c 31` 是 CRC（小端值 `0x312c2eda`）。
- `payload=6B crc=0x312c2eda`：payload 是 Header(2B) + 1 个 Data Object(4B) = 6B；CRC 只对这 6B 计算，不包含 CRC 自身。

**BMC 波形（10 bit）**：

- 输入位串 `10110010`，编码成 16 个半 bit 采样点 `1011010100110100`，每个 bit 对应两个采样点。
- `waveform` 把 1 画成 `-`、0 画成 `_`，得到 `-_--_-_-__--_-__`。读这个波形时，先看每个 bit 配对的两个半 bit：起点一定与上一 bit 末尾相反；如果 `first != second`，这个 bit 是 1，否则是 0。
- `decoded=10110010` 与输入一致，说明编码/解码可逆。注意脚本的 `start_level=0` 只是模型初始电平；真实接收端通过前导/边沿同步，具体前导与空闲电平按规范（guided）。

**位时间与报文时长**：

```text
bit_time = 1 / 270,000 s = 3.7037µs ≈ 3.704µs
frame_us(N) = N × 8 × 1000 / 270  (µs)
6B  = 48 bit  → 177.8µs    （Control 消息：2B Header + 4B CRC）
10B = 80 bit  → 296.3µs    （1 个 Data Object：2B + 4B + 4B CRC）
26B = 208 bit → 770.4µs    （5 个 Data Objects：2B + 20B + 4B CRC）
```

这三个长度正好对应常见帧形态：`GoodCRC/Accept/PS_RDY` 这类 Control 消息是 6B；`Request`（1 个 RDO）是 10B；带 5 个 PDO 的 `Source_Capabilities` 是 26B。**这些时长不含前导、SOP/SOP'/SOP'' 和 EOP**，也不含 GoodCRC 往返与软件处理时间；实际线上占用的时间更长。

**CRC 错误注入**：

脚本把最后一字节的最低位翻转，CRC 从 `0x312c2eda` 变成 `0x302c2eda`，解码器计算出的仍是 `0x312c2eda`，于是抛出 `CRC mismatch`。这说明接收端必须先校验 CRC，再相信 Header/Data Objects；否则坏的 MessageID 或 PDO 会直接进入策略引擎。

**SOP 类型**：

- `SOP`：端口到端口，即 Source ↔ Sink 的普通 PD 消息。
- `SOP'`：端口到线缆插头/近端 e-marker，常用于读取线缆身份、线缆能力、线缆发现。
- `SOP''`：线缆远端（如适用，例如有源线缆/远端插头）。具体哪些线缆使用、如何寻址，以 Type-C/PD 规范和线缆实现为准。

脚本只打印 SOP 类型的协议层标签；真正的 SOP/SOP'/SOP'' 前导序列、脉冲数、边沿和 EOP 需要按 PD 规范与示波器确认（guided）。

## 底层机制

### 1. BMC 半 bit 时序

```text
bit:           0           1           0           0
             ┌───┬───┐   ┌───┬───┐   ┌───┬───┐   ┌───┬───┐
半 bit:      φ1  φ2     φ1  φ2     φ1  φ2     φ1  φ2
电平(示意):  ‾‾‾|___|   ___|‾‾‾|   ‾‾‾|___|   ___|‾‾‾|
起点跳变:     ↑           ↑           ↑           ↑
中点跳变:     无          有          无          无
```

- 每个 bit 的起始边沿把 bit 边界钉在固定网格上；接收端用边沿锁定半 bit 相位。
- 连续 bit 之间，上一 bit 的末尾电平与下一 bit 的起点电平必然相反，所以接收端能检查“start transition 是否存在”；缺失边沿意味着失步或毛刺。
- 对于 bit=1，中点跳变把该 bit 分成两个相反电平；对于 bit=0，两个半 bit 电平相同。
- 脚本用 2× 过采样（每个 bit 两个采样点）验证规则；真实 PHY 需要更高采样/边沿检测、去毛刺、时钟恢复和容差判断，不能直接照搬脚本的“恰好两个采样点”。

### 2. 帧结构与 CRC 覆盖范围

```text
Preamble | SOP* | Header (2B) | Data Objects (4N B) | CRC (4B) | EOP
             │         │                 │               │
             │         └────── CRC 覆盖 ──┘               │
             │                                           │
             └────────────── 不进入 CRC ─────────────────┘
```

- **Preamble**：接收端做位同步/AGC 的前导，具体序列与电气参数看规范和 PHY 实现（guided）。
- **SOP/SOP'/SOP''**：区分端口对端与线缆对象；不同 SOP 类型有各自的起始波形，不能只看逻辑 Header。
- **Header (2B)**：小端字节序，低字节先留在内存中；例如 `0x51A1` 在线上字节为 `A1 51`。
- **Data Objects**：Data 消息 0 个表示 Control，1–7 个表示 Data；每个对象 4B。扩展消息有独立的扩展头和块机制（Ch 05）。
- **CRC (4B)**：USB PD CRC-32，覆盖 Header 与所有 Data Objects（扩展消息按扩展格式），**不覆盖 preamble/SOP*/EOP，也不覆盖 CRC 自身**。
- **EOP**：结束定界；真实波形和结束条件按规范和 PHY（guided）。

### 3. CRC-32 字节流示例

以脚本的 1-PDO `Source_Capabilities` 为例：

```text
wire bytes:   a1 11 | 2c 91 01 00 | da 2e 2c 31
字段:         Header | Fixed PDO    | CRC-32
小端数值:     0x11A1 | 0x0001912C   | 0x312C2EDA
```

- Header `0x11A1`：`objs=1`、`Source`、`DFP`、`rev=2 (PD 3.x)`、`type=1 (Source_Capabilities)`、`ext=0`。
- PDO `0x0001912C`：Fixed PDO，5V/3A。
- CRC 输入是前 6 字节 `a1 11 2c 91 01 00`，计算得到 `0x312C2EDA`，再按小端写成 `da 2e 2c 31`。
- 只要 Header、Data Object 或 CRC 任意一 bit 变化，正常情况下都会触发 CRC mismatch；但如果错误恰好落在未被 CRC 覆盖的前导/SOP/EOP，CRC 本身看不出来，需要 PHY 的帧/同步检查。

### 4. PHY 收发与 SOP* 目标

```text
发送路径:
  Protocol 组帧 ──> Header+Objects+CRC ──> 加 Preamble/SOP*/EOP ──> BMC ──> CC 线

接收路径:
  CC 线 ──> 边沿检测/同步 ──> 识别 Preamble/SOP* ──> BMC 解位 ──> 收 Header/Objects/CRC
                                                                    │
                                                          CRC 通过? ──否──> 丢弃/不回 GoodCRC
                                                                    │是
                                                                 交给 Protocol/Policy
```

| SOP 类型 | 目标对象 | 典型用途 | 注意点 |
|---|---|---|---|
| `SOP` | 端口对端（Source ↔ Sink） | `Source_Capabilities`、`Request`、`Accept`、`PS_RDY` | 普通 PD 合同协商 |
| `SOP'` | 线缆近端插头/plug | 读取 e-marker 身份、线缆能力 | 需要 VCONN；不是发给 Sink 的普通消息 |
| `SOP''` | 线缆远端（如适用） | 有源/远端线缆发现与管理 | 具体支持范围看线缆和规范 |
| `SOP'_Debug` / `SOP''_Debug` | 调试模式 | 调试/测试扩展 | 本课不展开，TCPCI/EC 有对应枚举 |

真实 PHY 还要处理：半双工总线冲突、边沿速率、共模/地弹、CC 电容和线缆负载、BMC 位速率容差、GoodCRC 收发切换。这些是板级调试和认证的核心，图中只保留教学主路径。

## 进一步用法与重要变体

### 1. 正常变体：另一组 BMC、300kbps 时长、失败边界

下面直接调用 `04_bmc_phy.py` 和 `pd_core.py` 里的函数，覆盖正常 BMC、改变位速率的边界，以及两类失败输入。命令与输出已实际运行：

```bash
cd /data/Learning-with-Claude
PYTHONPATH=embedded/pd_charger/code PYTHONDONTWRITEBYTECODE=1 \
  .scratch/radar-env/bin/python - <<'PY'
from importlib import import_module
m = import_module("04_bmc_phy")
from pd_core import bmc_encode, bmc_decode
bits = "11110000"
levels = bmc_encode(bits)
print(f"bits={bits} levels={''.join(map(str, levels))} decoded={bmc_decode(levels)}")
print(f"26B@300kbps={m.frame_us(26, 300.0):.1f} us")
try:
    bmc_decode([0, 0])
except ValueError as exc:
    print(f"malformed BMC -> ValueError: {exc}")
try:
    bmc_encode("102")
except ValueError as exc:
    print(f"invalid bit -> ValueError: {exc}")
PY
```

真实输出：

```text
bits=11110000 levels=1010101011001100 decoded=11110000
26B@300kbps=693.3 us
malformed BMC -> ValueError: missing start transition at bit 0
invalid bit -> ValueError: bit must be 0/1, got '2'
```

怎么读：

- **正常 1**：`11110000` 编码为 `1010101011001100`，解码回到原串。连续 1 时每个 bit 起点和中点都有跳变；连续 0 时只有起点跳变，不会出现长连无跳变。
- **正常 2**：把位速率改成 300kbps，26B 帧时长从 770.4µs 缩短到 693.3µs（约 10% 缩短）。这说明位速率是协议定时和兼容性的基础，不能为了“传快一点”随便改；PD 的 270kbps 是规范值，接收端按规范容差和位恢复设计。
- **失败 1（malformed BMC）**：输入 `[0, 0]` 的第一个采样点与 `start_level=0` 相同，说明 bit 0 缺少起始跳变，解码器直接报错。真实 PHY 会在同步/边沿检测阶段丢弃这种帧。
- **失败 2（invalid bit）**：输入含字符 `2`，编码器报 `bit must be 0/1`。这对应输入数据被污染或软件位拼接错误，越早失败越容易定位。

### 2. CRC 错误注入（脚本已覆盖）

`04_bmc_phy.py` 把最后一字节的最低位翻转，输出：

```text
rejected: CRC mismatch: got 0x302c2eda, calc 0x312c2eda
```

这属于**帧内错误**：接收端能收齐字节，但校验失败，因此不能把消息交给协议层，也不能回 GoodCRC。对比之下，如果错误导致 BMC 失步或 SOP/EOP 无法识别，接收端可能在 CRC 之前就丢帧；这两类故障在示波器/分析仪上的表现不同。

### 3. 扩展消息与 AMP 之外的长度边界

本脚本只算普通帧长度：6B、10B、26B。扩展消息还有 16-bit Extended Header 与数据块，长度不再由 `6 + 4N` 唯一决定；同时 PD Data 消息最多 7 个 Data Object（3-bit `objs` 字段），超过就不是“把帧拉长”能解决的。Ch 05 会从 Header 位域解释这些边界。

## 对比与取舍

### 表 1：编码方式对比

| 编码 | 跳变规则 | 是否需要独立时钟 | 特点 | 在 PD 中的位置 |
|---|---|---|---|---|
| NRZ | 数据变才跳，可有长连 0/1 | 通常需要 | 实现简单，但长连会丢同步/产生直流 | 不适合直接作为本章的单 CC 自同步编码 |
| Manchester | 每个 bit 中点必跳，方向表 0/1 | 可自同步 | 跳变密度高，边沿多 | 常见于其他总线，不是 PD 的 BMC |
| BMC | 每个 bit 起点必跳；1 中点再跳 | 可自同步 | 单线、边沿足够、无长连；规则简单 | USB PD 物理层 |
| 4b5b 等块码 | 用码表保证跳变/直流平衡 | 可自同步 | 有编码开销，需要码表 | 本课程不展开，非 PD 物理层主路径 |

### 表 2：CRC-32 与其他校验的取舍

| 方案 | 检错能力 | 成本 | 适合场景 | 本章结论 |
|---|---|---|---|---|
| 简单 XOR/累加和 | 弱，容易漏检成对错误 | 极低 | 极短、低风险数据 | 不足以保护 PD 的 Header/PDO |
| CRC-16 | 中等，适合短帧 | 低 | 许多短帧协议 | 能检错，但不是 PD 规定的校验 |
| USB PD CRC-32 | 强，覆盖 Header+Objects | 中（可查表/硬件） | PD 帧 | 脚本使用，检查值 `0xcbf43926` |
| 应用层重试/GoodCRC | 不替代 CRC | 需要协议交互 | 链路确认/恢复 | CRC 先过滤坏帧，GoodCRC 再确认送达 |

### 表 3：SOP 类型的工程取舍

| 类型 | 目标 | 典型用途 | 容易出现的问题 |
|---|---|---|---|
| `SOP` | 对端端口 | 普通 PD 合同 | 与 SOP' 混用、MessageID 计数混在一起 |
| `SOP'` | 线缆近端 plug | e-marker/线缆能力 | 没开 VCONN、把线缆当 Sink、超时重试错误 |
| `SOP''` | 远端 plug（如适用） | 有源线缆/远端管理 | 线缆不支持却强行发、寻址/超时处理不当 |

## 踩雷集锦

1. **“BMC 就是 Manchester” → 错。** Manchester 通常每个 bit 中点必跳变，用跳变方向编码；BMC 每个 bit 起点必跳，`1` 才在中点再跳。把两者混在一起，写出的编解码器会和真实 PD PHY 不兼容。
2. **“位时间是 3.704ms” → 错。** 270kbps 的 bit time 是 `1/270000 ≈ 3.704µs`，不是 ms；帧时长也是百微秒级，不是毫秒级。
3. **“26 字节帧就是 770.4µs，线上总时长也一样” → 错。** 770.4µs 不含前导、SOP*/SOP''、EOP，也不含 GoodCRC 往返和软件处理；实际时序预算必须加上这些 overhead 和 GoodCRC。
4. **“CRC 覆盖整条线上的所有 bit” → 错。** CRC-32 只覆盖 Header + Data Objects（扩展消息按扩展格式），不覆盖前导、SOP*/SOP''、EOP 和 CRC 自身。
5. **“0xcbf43926 是每个 PD 帧的 CRC” → 错。** 它是对 ASCII `"123456789"` 的检查向量；每个帧的 CRC 取决于具体 Header/Data Objects。
6. **“SOP' 和 SOP 都是发给 Sink 的消息” → 错。** SOP' 面向线缆近端 e-marker/plug，SOP'' 面向远端（如适用）；它们的目标、VCONN 条件和处理逻辑不同。
7. **“本脚本的 BMC 波形就等于示波器上的 PD 帧” → 错。** 脚本只做 bit 级 BMC 逻辑；真实前导/SOP*/EOP 波形、边沿、容差、空闲电平和冲突检测必须按规范与示波器实测（guided）。

## 进阶

- **前导与 SOP* 精确波形**：真实 PD 帧的前导、SOP/SOP'/SOP''、EOP 属于 PHY 规范（guided）；做硬件/认证时要用示波器或协议分析仪核对脉冲数、边沿和定时，不能只靠本脚本。
- **时钟恢复与过采样**：实际接收端通常用更高采样率、数字锁相/边沿窗口、去毛刺和多数判决；脚本的 2× 采样只是“每 bit 两半”的教学抽象。
- **半双工与冲突**：CC 是共享单线，Source/Sink 不能同时发送；PHY 需要检测总线忙、发送冲突和异常边沿，再由策略引擎决定重试或复位。
- **CRC 硬件加速**：MCU 可用查表法或硬件 CRC 外设；要确认多项式、反射、初值/终值和字节序与 PD 规范一致，并用 `"123456789" → 0xCBF43926` 做上电自测。
- **BIST 与产测**：PD 有 BIST（Built-In Self-Test）模式，用于眼图/压力测试；BIST 帧和普通合同消息不同，需要单独的测试流程和仪器。
- **与 CC 检测共存**：BMC 通信发生在 Rp/Rd 建立之后；设计时要保证 CC 模拟前端的检测阈值、VCONN 开关和 BMC 收发不会互相干扰。

## 动手练习

1. 手工画出 bit 串 `01101110` 的 BMC 半 bit 波形，标出每个 bit 起点跳变和 `1` 的中点跳变；再用 `bmc_encode` 验证。
2. 计算 1 个、3 个、7 个 Data Object 的 Data 消息各多少字节、在 270kbps 下各多少微秒（不含前导/SOP/EOP）；与脚本的 6/10/26 字节结果对照。
3. 把 `BMC_BIT_RATE_KBPS` 改成 300，重跑 `04_bmc_phy.py`，解释为什么实际 PD 接收端不能接受任意速率。
4. 构造一帧 `Source_Capabilities`，分别翻转 Header 的一位、Data Object 的一位和 CRC 的一位，观察哪些会被 CRC 拒绝，哪些可能导致长度/帧同步错误。
5. 用协议分析仪或示波器（若有硬件）抓一条真实 PD 消息，标出 Preamble、SOP、Header、Objects、CRC、EOP，并与本脚本的逻辑帧对比；没有硬件时把“哪些细节必须 guided”列成清单。

## 本章重点整理

- PD 在 CC 单线上使用 BMC：每个 bit 起点必跳变，bit=1 在中点再跳变，bit=0 中点不跳变；因此可自同步且不会长连无跳变。
- BMC 不是 Manchester；270kbps 对应 bit time `3.704µs`，6/10/26 字节帧分别约 `177.8/296.3/770.4µs`，且不含前导/SOP*/EOP。
- CRC-32 检查值 `0xCBF43926`；CRC 覆盖 Header + Data Objects，不覆盖前导/SOP*/EOP/CRC 自身。
- SOP 面向端口对端，SOP' 面向线缆近端 e-marker/plug，SOP'' 面向远端（如适用）；不要把它们当成同一种消息。
- 前导/SOP*/EOP 的真实波形、边沿和电气参数必须按 PD 规范与示波器/协议分析仪确认（guided）；本脚本只是 bit 级教学模型。

## 自我检核

- [ ] 能画出 0、1 两种 bit 的 BMC 半 bit 波形，并说清起点/中点跳变规则
- [ ] 能解释为什么 BMC 不等同于 Manchester，以及它如何自同步
- [ ] 能算出 270kbps 下的位时间和 6/10/26 字节帧时长
- [ ] 能说出 CRC-32 的检查向量、覆盖范围和小端字节序
- [ ] 能区分 SOP、SOP'、SOP'' 的目标与典型用途
- [ ] 能明确指出前导/EOP 的哪些细节必须查规范或用示波器确认

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery)** — USB-IF
  - **读哪里**：Physical Layer 章节的 BMC、Preamble、SOP/SOP'/SOP''、EOP、CRC-32 与电气参数；同时看版本对应的定时器/容差表。
  - **学什么**：把本章的 bit 级模型扩展到真实 PHY 波形、速率容差和帧定界。
  - **和本章关联**：Ch 04 的所有术语和规则都来自这份规范；做硬件/认证时以规范版本为准。
- **[USB-IF USB Charger (USB PD) 页面](https://www.usb.org/usb-charger-pd)** — USB-IF
  - **读哪里**：USB PD 规范入口、版本公告与测试/合规资源。
  - **学什么**：了解 PD 版本演进、认证和一致性测试的入口。
  - **和本章关联**：帮助把“能跑通脚本”与“能过一致性测试”区分开。
- **[Linux `include/linux/usb/pd.h`](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/usb/pd.h)** — Linux 内核
  - **读哪里**：PD 消息类型、Header 位域宏、CRC/消息结构相关定义。
  - **学什么**：真实内核如何命名和编码 PD Header/消息类型，为 Ch 05 做对照。
  - **和本章关联**：本章的 Header 字节示例会在 Ch 05 用 Linux 位域定义逐位核对。
- **[Chromium EC `include/usb_pd.h`](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/include/usb_pd.h)** — Chromium OS EC
  - **读哪里**：SOP*、PD 消息类型、定时器和策略状态定义。
  - **学什么**：开源充电器固件如何组织 PHY/Protocol 边界与 SOP* 类型。
  - **和本章关联**：SOP'/SOP'' 与协议层消息类型可直接和 EC 代码对照。
- **《USB Complete: The Developer's Guide》** — Jan Axelson（Lakeview Research）
  - **读哪里**：USB 物理层、位编码/时钟恢复、供电与枚举基础章节。
  - **学什么**：补足自同步编码、差分/单端信号和 USB 物理层调试的背景。
  - **和本章关联**：帮助理解为什么 PD 要在 CC 单线上使用 BMC，而不是照搬 USB 数据对。

> 下一章进入消息层：把 CC 上解出来的字节拆成 16-bit Header、Control/Data/Extended Message，理解 MessageID、GoodCRC、重试、Soft Reset 与关键定时器。

→ [Ch 05 PD 消息层：Header、MessageID、GoodCRC 与重试](./05-pd-message-layer.md)
