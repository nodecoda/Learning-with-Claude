# Ch 05 — PD 消息层：Header、MessageID、GoodCRC 与重试

> **目标**：把 CC 上解出来的字节流还原成 PD 消息：逐位拆开 16-bit Header，区分 Control/Data/Extended Message，理解 MessageID、GoodCRC、超时重试、Soft Reset 与 Hard Reset 的边界；能解释 `05_pd_messages.py` 的 Header 值、消息长度、GoodCRC 丢失恢复和连续丢失触发 Hard Reset 的真实输出；掌握关键定时器及其 PD 版本差异，尤其不要把 `tSenderResponse=27ms` 说成所有修订版的精确值。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4），Linux x86_64；本章脚本 [`code/05_pd_messages.py`](./code/05_pd_messages.py)，公共实现 [`code/pd_core.py`](./code/pd_core.py)。脚本只依赖 Python 标准库，所有输出均已在本机重跑核对。

## 为什么需要这个？

Ch 04 解决“如何把 bit 变成字节并通过 CRC”。Ch 05 要回答的是：**这些字节是什么意思，谁该回复什么，丢了怎么办？**

只背 `Source_Capabilities → Request → Accept → PS_RDY` 不够，因为真实抓包和日志里最常见的问题是：

- `0x51A1`、`0x0681` 这样的 Header 到底怎么读？为什么类型都是 `1`，一个是 `GoodCRC`，另一个是 `Source_Capabilities`？
- 为什么 `Accept` 之后还要等 `PS_RDY`？`GoodCRC` 和 `Accept` 到底哪个是“收到”，哪个是“同意”？
- 发送方没收到 `GoodCRC` 时，重发同一条消息还是换一个 MessageID？重试几次后会发生什么？
- `Soft_Reset` 和 `Hard_Reset` 都“复位”，为什么一个保留功率合同，另一个会把 VBUS 打回安全状态？
- 为什么固件里到处写 `27ms`、`500ms`、`575ms`？这些数在不同 PD 版本里一样吗？

消息层是物理层和策略引擎之间的桥。Header 决定“这是什么消息、发给谁/谁发的、带几个对象、是不是扩展”；MessageID 和 GoodCRC 决定“怎么可靠送达”；定时器决定“等多久算失败”。这一章把这些规则钉死，Ch 06 再进入 PDO/RDO 的具体位域。

## 先建立直觉

### 直觉 1：一条 PD 消息像快递包裹

```text
[ 2B Header ] [ 0..7 × 4B Data Objects ] [ 4B CRC-32 ]
    运单            包裹内容                防拆封条
      │                  │                     │
      ├─ type：是什么     ├─ PDO / RDO / VDM     └─ CRC 错 → 丢弃
      ├─ pwr/data role    └─ 扩展消息另有块结构
      ├─ rev / msg_id
      ├─ objs：有几件
      └─ ext：是否扩展

链路层回执：GoodCRC（“我收到了，CRC 对”）
业务层答复：Accept / Reject / PS_RDY（“我同意 / 拒绝 / 电源好了”）
```

关键区别：

- **GoodCRC 是链路层收货回执**：它只证明“这一帧收到了，CRC 没错，MessageID 对上了”，不表示对方接受 `Request`。
- **Accept/Reject 是业务层答复**：Source 同意 Sink 的 `Request`，才回 `Accept`；如果 PDO/电流不合法，回 `Reject`。
- **PS_RDY 是电源执行完成通知**：Source 调压到目标值后才发；收到它之前，合同还不算完成。

### 直觉 2：MessageID 像双方各自的包裹流水号

```text
Source 发送流水号：0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 0
Sink   发送流水号：0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 0

每成功收到 GoodCRC 后，发送方的计数器才 +1
若 GoodCRC 丢失或超时：重发同一 MessageID，不换号
Soft Reset / Hard Reset 后：计数器回到 0
```

不是“每发一个包就 +1”，而是“确认送达后才推进”。如果重试时换了 MessageID，接收端会以为是新消息，去重和重传语义就乱了。

## 核心概念

### 1. 16-bit Header 位域

16-bit Header 按小端放在线上，字段定义如下（bits 从 0 开始）：

| 位 | 宽度 | 字段 | 含义 |
|---|---|---|---|
| bits 0–4 | 5 | Message Type | 消息类型；与 `ext`/`objs` 一起决定命名空间 |
| bit 5 | 1 | Data Role | `1=DFP`，`0=UFP` |
| bits 6–7 | 2 | Specification Revision | `0=PD 1.0`，`1=PD 2.0`，`2=PD 3.0`；`3` 保留 |
| bit 8 | 1 | Power Role | `1=Source`，`0=Sink` |
| bits 9–11 | 3 | MessageID | 0–7，循环使用；重试保持同号 |
| bits 12–14 | 3 | Number of Data Objects | Control 为 0；Data 为 1–7 |
| bit 15 | 1 | Extended | `1=扩展消息` |

脚本中 `PD_REV_10=0`、`PD_REV_20=1`、`PD_REV_30=2`。**不要把 PD 3.x 写成版本值 3**：这里只有 2 bit，`3` 保留；PD 3.1/3.2 的新能力通过 Extended Message、EPR 等机制表达，而不是把 Header 的 revision 字段改成 3。

Linux `include/linux/usb/pd.h` 用宏定义了同一套位置：`PD_HEADER_TYPE_MASK 0x1f`（shift 0）、`PD_HEADER_DATA_ROLE BIT(5)`、`PD_HEADER_REV_SHIFT 6`/`MASK 0x3`、`PD_HEADER_PWR_ROLE BIT(8)`、`PD_HEADER_ID_SHIFT 9`/`MASK 0x7`、`PD_HEADER_CNT_SHIFT 12`/`MASK 0x7`、`PD_HEADER_EXT_HDR BIT(15)`。Chromium EC `include/usb_pd.h` 中的 `PD_HEADER_DROLE`、`PD_HEADER_REV`、`PD_HEADER_PROLE` 也对应这些位。本课 `pd_core.py` 与它们一致。

### 2. 运行脚本看 Header、消息、重试与定时器

下面是 [`code/05_pd_messages.py`](./code/05_pd_messages.py) 的关键片段（完整脚本还包含常用消息构造、扩展消息和重试场景）。完整脚本已实际运行：

```python
# 摘自 embedded/pd_charger/code/05_pd_messages.py
def header_fields(h: int) -> dict:
    return {
        "type": h & 0x1F,
        "pwr_role": (h >> 8) & 1,
        "data_role": (h >> 5) & 1,
        "rev": (h >> 6) & 3,
        "msg_id": (h >> 9) & 7,
        "objs": (h >> 12) & 7,
        "ext": (h >> 15) & 1,
    }

h = PDHeader(DATA_SOURCE_CAP, "source", "dfp", PD_REV_30, msg_id=0, num_objects=5)
print(f"Source_Capabilities header = 0x{h.encode():04X}, fields={header_fields(h.encode())}")
h2 = make_control(CTRL_GOOD_CRC, power_role="sink", data_role="ufp", msg_id=3).header
print(f"GoodCRC header             = 0x{h2.encode():04X}, fields={header_fields(h2.encode())}")
```

运行完整脚本：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/05_pd_messages.py
```

本机实测输出（Python 3.14.4）：

```text
== Header 位域 ==
Source_Capabilities header = 0x51A1, fields={'type': 1, 'pwr_role': 1, 'data_role': 1, 'rev': 2, 'msg_id': 0, 'objs': 5, 'ext': 0}
GoodCRC header             = 0x0681, fields={'type': 1, 'pwr_role': 0, 'data_role': 0, 'rev': 2, 'msg_id': 3, 'objs': 0, 'ext': 0}

== 常用消息 ==
SOP Source_Capabilities rev=2 id=0 objs=2    len=14B crc=0x48396b4e
SOP Request rev=2 id=0 objs=1                len=10B crc=0xf320e29f
SOP Accept rev=2 id=1 objs=0                 len=6B crc=0x5dfaac6f
SOP PS_RDY rev=2 id=2 objs=0                 len=6B crc=0xc9eefd1f
Request RDO decode: {'pdo_index': 2, 'op_current_ma': 3000, 'max_current_ma': 3000, 'give_back': False, 'cap_mismatch': False, 'usb_comm': False, 'no_suspend': False}

== 扩展消息（示意：Extended header + data） ==
Extended bytes=ac 99 05 00 11 22 33 44 3b cd eb e4 len=12B
ext_header=0x0005 ext_data=11223344

== GoodCRC / 重试 / Hard Reset ==
丢 1 次 GoodCRC: ok=True retries=1 hard_resets=0 state=SRC_READY contract=fixed pdo#4 20000mV/3250mA
连续丢 3 次 GoodCRC: ok=False retries=2 hard_resets=1 state=SRC_DISABLED contract=default pdo#0 5000mV/0mA

== 关键定时器（ms；范围见 PD 规范/Chrome EC include/usb_pd.h） ==
tCCDebounce          100 ms
tSenderResponse      27 ms
tPSTransition        500 ms
tSinkWaitCap         575 ms
tHardResetComplete   5 ms
tDiscoverIdentity    45 ms
tEnterEPR            500 ms
```

### 3. 逐段读 Header 与消息输出

**`Source_Capabilities header = 0x51A1`**：

```text
0x51A1 = 0101 0001 1010 0001b
bit15       = 0       ext=0（普通消息）
bits14..12  = 101     objs=5（5 个 PDO）
bits11..9   = 000     msg_id=0
bit8        = 1       pwr_role=Source
bits7..6    = 10      rev=2（PD 3.x）
bit5        = 1       data_role=DFP
bits4..0    = 00001   type=1
```

因为 `ext=0` 且 `objs=5`（非 0），type=1 落在 **Data Message** 命名空间，即 `Source_Capabilities`。它的线上字节按小端是 `A1 51`；脚本 `make_data()` 还按 `num_objects` 设置 `objs=5`。

**`GoodCRC header = 0x0681`**：

```text
0x0681 = 0000 0110 1000 0001b
bit15       = 0       ext=0
bits14..12  = 000     objs=0
bits11..9   = 011     msg_id=3
bit8        = 0       pwr_role=Sink
bits7..6    = 10      rev=2
bit5        = 0       data_role=UFP
bits4..0    = 00001   type=1
```

同样是 type=1，但 `objs=0`，因此落在 **Control Message** 命名空间，即 `GoodCRC`。这是消息层最容易混的点：**Control 和 Data 共用 type 数值空间，必须结合 `objs` 判断；Extended 则先看 `ext=1`。**

**常用消息长度**：

- `Source_Capabilities`（2 个 PDO）：`2B Header + 2×4B Objects + 4B CRC = 14B`。
- `Request`（1 个 RDO）：`2B + 4B + 4B = 10B`。
- `Accept` / `PS_RDY`（Control）：`2B + 4B = 6B`。
- `Request RDO decode`：输出 `pdo_index=2, op_current_ma=3000` 等字段，说明 Data Object 已经被正确解析；PDO/RDO 具体位域在 Ch 06 拆。

**扩展消息示意**：

```text
Extended bytes = ac 99 05 00 11 22 33 44 3b cd eb e4
                 └─┬─┘ └─┬─┘ └── ext_data ──┘ └── CRC ──┘
                  Header  ext_header 0x0005     4B
```

Header `0x99AC` 的 `ext=1`、`type=12`（Extended `PPS_Status`）、`msg_id=4`、`objs=1`。脚本把 `ext_header=0x0005` 和 4 字节 `11223344` 原样编解码，**但 0x0005 只是示意的原始值，不是经过规范校验的完整 Extended Header**。真实扩展消息的 Data Block Size、Chunked/Chunk Number/Request Chunk 等字段要按 PD 版本编码；不要把这 12 字节直接当成合规的 PPS_Status 报文。

**GoodCRC 丢失与重试**：

- `丢 1 次 GoodCRC: ok=True retries=1 hard_resets=0 state=SRC_READY contract=fixed pdo#4 20000mV/3250mA`：第二次发送（第一次重试）拿到了 GoodCRC，合同成功建立。
- `连续丢 3 次 GoodCRC: ok=False retries=2 hard_resets=1 state=SRC_DISABLED contract=default pdo#0 5000mV/0mA`：模型 `max_retries=2`，即**初始发送 + 2 次重试 = 3 次尝试**；3 次都失败后触发 `_hard_reset()`，清合同、MessageID 归零、Source 进入 `SRC_DISABLED`。
- 注意 `retries=2` 不是“重试 3 次”，而是“发生 2 次重试、总共 3 次尝试”。真实 PD 规范的重试次数、Hard Reset 条件和错误恢复路径取决于具体修订版和状态机，生产代码不能直接照搬本模型的 `max_retries` 常数。

**关键定时器**：

| 定时器 | 脚本值 | 规范/实现范围（对照） | 作用 |
|---|---|---|---|
| `tCCDebounce` | 100ms | 100–200ms；EC 常用 140ms | CC attach 去抖，确认不是插拔抖动 |
| `tSenderResponse` | 27ms | PD 2.0 24–30ms（EC 取 26ms）；PD 3.1 26–32ms（EC 取 28ms）；PD 3.2 27–33ms | 发送方等待对端响应消息的预算；本模型复用它演示 GoodCRC 超时重试 |
| `tPSTransition` | 500ms | 450–550ms | 电源从旧档位过渡到新档位的允许时间 |
| `tSinkWaitCap` | 575ms | 310–620ms | Sink 等待 Source 发 `Source_Capabilities` 的上限 |
| `tHardResetComplete` | 5ms | 4–5ms | Hard Reset 完成后的恢复窗口 |
| `tEnterEPR` | 500ms | 450–550ms | 进入 EPR 模式的过渡时间 |

**关于 `tSenderResponse=27ms`**：这是本课 `PD_TIMING_MS` 表采用的**教学中间值**，不是所有 PD 修订版的精确值。Chromium EC `include/usb_pd.h` 就分别定义了 `PD2_T_SENDER_RESPONSE (26ms)` 和 `PD3_T_SENDER_RESPONSE (28ms)`，并在注释中列出 PD 2.0/3.1/3.2 的范围。做固件或认证时，应按产品声明的 PD 版本、端口角色和规范原文选择超时，并留出调度抖动/中断延迟余量。真实实现中 GoodCRC 与业务响应属于不同协议阶段，本模型为教学把两者收敛到同一预算，落地时请分别核对规范与 PHY/策略实现。

## 底层机制

### 1. Header 位域图与小端字节序

```text
bit:   15 14 13 12 11 10  9  8  7  6  5  4  3  2  1  0
       ┌──┬──────┬──────┬──┬─────┬──┬──────────────┐
field: │ex│ objs │ msg  │pr│ rev │dr│     type      │
       │t │[2:0] │_id   │  │[1:0]│  │    [4:0]      │
       └──┴──────┴──────┴──┴─────┴──┴──────────────┘
        15 14..12 11..9  8  7..6  5    4..0
```

- 逻辑值 `0x51A1` 在内存/线上按小端写成 `A1 51`（低字节先出）。
- 读取时先拼出 16-bit 小端整数，再按上表移位遮罩；不要按大端直接读 `A1` 当高字节。
- `objs` 只有 3 bit，最大 7；Data 消息超过 7 个对象不是合法帧，必须用扩展/分块机制或拆消息。
- `ext=1` 时，Header 后面先是 16-bit Extended Header 和数据块，再是 CRC；扩展消息的 type 使用独立的 Extended 类型表。

### 2. Control / Data / Extended 三套类型空间

| 判定顺序 | 条件 | 类型空间 | 典型消息（type 值） | 帧长度 |
|---|---|---|---|---|
| 先看 bit15 | `ext=1` | Extended Message | type 1 `Source_Capabilities_Extended`、2 `Status`、12 `PPS_Status` | 2B Header + 2B Ext Header + data + 4B CRC |
| 再看 objs | `ext=0, objs=0` | Control Message | 1 `GoodCRC`、3 `Accept`、4 `Reject`、6 `PS_RDY`、13 `Soft_Reset` | 6B |
| 剩余 | `ext=0, objs=1..7` | Data Message | 1 `Source_Capabilities`、2 `Request`、4 `Sink_Capabilities`、15 `Vendor_Defined` | `6 + 4×N` B |

重要：type 值在 Control 和 Data 之间**重叠**。例如 type=1：

- `objs=0` → Control `GoodCRC`；
- `objs>0` → Data `Source_Capabilities`；
- `ext=1` → Extended `Source_Capabilities_Extended`。

所以解析 Header 时不能只看低 5 位；必须先判断 `ext`，再看 `objs`。Linux `include/linux/usb/pd.h` 与 Chromium EC `include/usb_pd.h` 都把 Control/Data/Extended 消息类型分成不同枚举，正是这个原因。

### 3. MessageID、GoodCRC 与重试时序

```text
Source                                   Sink
  │── Source_Capabilities id=0 ───────────>│
  │<───────────── GoodCRC id=0 ────────────│
  │<───────────── Request id=0 ────────────│
  │── GoodCRC id=0 ───────────────────────>│
  │── Accept id=1 ────────────────────────>│
  │<───────────── GoodCRC id=1 ────────────│
  │── PS_RDY id=2 ────────────────────────>│
  │<───────────── GoodCRC id=2 ────────────│
```

- Source 和 Sink 各自维护发送 MessageID；第一次发送从 0 开始，成功收到 GoodCRC 后加 1（模 8）。
- 接收方回 GoodCRC 时，Header 的 MessageID 填**被确认消息的 ID**，不是接收方自己的流水号。
- 若 GoodCRC 丢失/超时，发送方用**相同 MessageID** 重发；不要提前递增。
- 若多次重试仍失败，进入 Hard Reset/错误恢复（具体次数和路径按 PD 版本与状态机）。
- 真实实现里，MessageID 还可能按 SOP/SOP'/SOP'' 通道分别维护；本模型简化为 Source/Sink 各一个计数器，读 EC 代码时要注意 `SOP'`/`SOP''` 的独立 MessageID 检查。

### 4. Soft Reset 与 Hard Reset 的边界

**Soft Reset** 是 Control Message（type 13），走正常的 GoodCRC 链路；接收方回 `Accept`，双方把 MessageID 归零，但**保留功率合同/VBUS 状态**。它用于协议层失步、MessageID 异常等需要“重新对齐但不掉电”的场景。

```text
Sink                                      Source
  │── Soft_Reset id=0 ────────────────────>│
  │<───────────── GoodCRC id=0 ────────────│
  │<───────────── Accept id=0 ─────────────│
  │  MessageID=0，合同继续有效（VBUS 不掉）  │
```

**Hard Reset** 是 PHY 层的复位信号，不是普通 GoodCRC 消息；它会清除合同、让 VBUS 回到安全/默认 5V 流程并重置状态机。它用于严重链路错误、重试耗尽或策略引擎要求强制恢复的场景。不要把 Soft Reset 写成“会掉 VBUS”，也不要把 Hard Reset 写成“只清 MessageID”。

### 5. 补充实测：Soft Reset 与消息边界

`05_pd_messages.py` 本身不调用 `soft_reset()`，下面直接使用 `pd_core.PDSimulator` 验证 Soft Reset 保留合同，并测试 8 个对象和截断帧两个边界。命令和输出已实际运行：

```bash
cd /data/Learning-with-Claude
PYTHONPATH=embedded/pd_charger/code PYTHONDONTWRITEBYTECODE=1 \
  .scratch/radar-env/bin/python - <<'PY'
from pd_core import (PDMessage, PDSimulator, standard_source_pdos,
                     make_data, DATA_SOURCE_CAP, FixedPDO)

sim = PDSimulator(standard_source_pdos("65w"))
assert sim.attach()
r = sim.request_fixed(4, 3250)
print(f"before soft reset: ok={r.ok} contract={sim.contract.describe()} src_id={sim.source_msg_id} snk_id={sim.sink_msg_id}")
ok = sim.soft_reset("sink")
print(f"soft reset: ok={ok} contract_kept={sim.contract.describe()} src_id={sim.source_msg_id} snk_id={sim.sink_msg_id} soft_resets={sim.soft_resets}")

try:
    make_data(DATA_SOURCE_CAP, [FixedPDO(5000, 3000).encode()] * 8,
              power_role="source", data_role="dfp", msg_id=0).encode()
except ValueError as exc:
    print(f"8 objects -> ValueError: {exc}")

raw = make_data(DATA_SOURCE_CAP, [FixedPDO(5000, 3000).encode()],
                power_role="source", data_role="dfp", msg_id=0).encode()
try:
    PDMessage.decode(raw[:-2])
except ValueError as exc:
    print(f"truncated frame -> ValueError: {exc}")
PY
```

真实输出：

```text
before soft reset: ok=True contract=fixed pdo#4 20000mV/3250mA src_id=3 snk_id=1
soft reset: ok=True contract_kept=fixed pdo#4 20000mV/3250mA src_id=0 snk_id=0 soft_resets=1
8 objects -> ValueError: PD data message supports at most 7 data objects
truncated frame -> ValueError: CRC mismatch: got 0x2eda0001, calc 0x774ea047
```

怎么读：

- **Soft Reset 正常场景**：调用前合同是 `fixed pdo#4 20000mV/3250mA`，Source 计数器为 3、Sink 为 1；Soft Reset 后双方 `src_id=0`、`snk_id=0`，合同仍是 `20000mV/3250mA`，`soft_resets=1`。这验证了“清 MessageID、保功率合同”。
- **边界 1（8 个对象）**：Header 只有 3-bit `objs`，最大 7；`make_data()` 在编码前直接抛 `PD data message supports at most 7 data objects`，避免静默截断。
- **边界 2（截断帧）**：把 10B 帧截掉 2B 后，解码器先拿最后 4B 当 CRC 校验，报 `CRC mismatch` 而不是“长度不足”。这是当前 `PDMessage.decode()` 的检查顺序；生产解析器通常应先做最小长度/长度字段检查，再报 CRC 错，便于定位截断或丢字节。

## 进一步用法与重要变体

### 1. 正常与失败场景总览

| 场景 | 输入/配置 | 实际结果 | 说明 |
|---|---|---|---|
| 正常：1 次 GoodCRC 丢失 | `drop_goodcrc=(2,)` | `ok=True retries=1 hard_resets=0 state=SRC_READY` | 重发同一条 Request，1 次重试成功 |
| 失败：连续 3 次丢失 | `drop_goodcrc=(2,3,4)` | `ok=False retries=2 hard_resets=1 state=SRC_DISABLED` | 初始 + 2 次重试都失败，Hard Reset |
| 正常：Soft Reset | 已建立 20V/3.25A 后 `soft_reset("sink")` | `ok=True src_id=0 snk_id=0 contract_kept=...` | 保留合同，MessageID 归零 |
| 边界：8 个 Data Object | `make_data(...×8)` | `ValueError: ... at most 7 data objects` | 3-bit objs 上限 |
| 边界：截断帧 | `PDMessage.decode(raw[:-2])` | `ValueError: CRC mismatch ...` | 先校验 CRC，错误信息表现为 CRC 而非长度 |

### 2. 正常变体：改变重试上限

脚本默认 `max_retries=2`（共 3 次尝试）。如果业务需要不同重试预算，不要把逻辑写死在应用层，而是让策略引擎持有可配置的 `max_retries`，并把每次尝试的 `MessageID`、原因和结果记录到 trace。注意：加大重试会拉长恢复时间，可能和其他定时器（如 `tSenderResponse`、`tPSTransition`）叠加，导致对端先超时。

### 3. 边界：扩展消息不是“Data + ext 位”这么简单

本脚本的扩展示例只演示“Header + Ext Header + data + CRC”的打包顺序；真实 Extended Message 还需处理数据块大小、分块/Chunk 编号、`Request Chunk`、以及不同 Extended Message 各自的负载语义。Ch 28/后续扩展章节会展开；当前只需记住：

- `ext=1` 时 type 使用 Extended 类型表；
- 扩展头不是随便填的 16-bit 常数；
- 解析时必须按规范检查块大小和分块状态，不能只看 CRC 通过。

## 对比与取舍

### 表 1：Control / Data / Extended 三类消息

| 维度 | Control Message | Data Message | Extended Message |
|---|---|---|---|
| Header 判定 | `ext=0, objs=0` | `ext=0, objs=1..7` | `ext=1` |
| type 命名空间 | Control 类型（1/3/4/6/13...） | Data 类型（1/2/4/15...） | Extended 类型（1/2/12...） |
| 负载 | 无 Data Object | 1–7 个 4B Data Object | 2B Extended Header + 数据块 |
| 帧长 | 6B | `6 + 4N` B | 6B + 2B + data |
| 典型用途 | GoodCRC、Accept、PS_RDY、Soft_Reset | Source_Capabilities、Request | PPS_Status、Status、厂商扩展 |
| 常见误判 | 把 type=1 当 Source_Capabilities | 忽略 `objs` 上限 | 把 `ext_header` 当任意 16-bit 常数 |

### 表 2：GoodCRC、Accept、Soft Reset、Hard Reset 的区别

| 名称 | 层次 | 是否走 GoodCRC | 对合同/VBUS 的影响 |
|---|---|---|---|
| `GoodCRC` | 链路层 | 不是被确认对象，是回执 | 不影响合同；只确认收到且 CRC 对 |
| `Accept` / `Reject` | 策略/业务层 | 本身作为 Control 消息也要 GoodCRC | 表示同意/拒绝 Request；合同仍以 PS_RDY 为准 |
| `Soft_Reset` | 协议层 Control 消息 | 是，对端回 GoodCRC + Accept | MessageID 归零，合同保留，VBUS 不掉 |
| `Hard_Reset` | PHY/错误恢复 | 不是普通 GoodCRC 消息 | 清合同，VBUS 回安全/默认流程，状态机复位 |

### 表 3：PD 版本与 `tSenderResponse`

| PD 版本 | 规范范围（EC 注释对照） | EC 实现取值 | 本课脚本值 |
|---|---|---|---|
| PD 2.0 | 24–30ms | `PD2_T_SENDER_RESPONSE = 26ms` | 27ms（教学统一值） |
| PD 3.1 | 26–32ms | `PD3_T_SENDER_RESPONSE = 28ms` | 27ms（教学统一值） |
| PD 3.2 | 27–33ms | `PD3_T_SENDER_RESPONSE = 28ms` | 27ms（教学统一值） |

结论：`27ms` 可以作为课程里的统一中间值，但**不能对所有 PD 版本宣称“精确等于 27ms”**。产品代码应按声明的 PD 修订版、角色和规范表配置定时器。

## 踩雷集锦

1. **“Header type=1 就是 GoodCRC” → 错。** type=1 在 Control 是 `GoodCRC`，在 Data 是 `Source_Capabilities`，在 Extended 是 `Source_Capabilities_Extended`；必须先看 `ext` 和 `objs`。
2. **“收到 GoodCRC 就说明 Request 被接受了” → 错。** GoodCRC 只是链路层收货回执/CRC 通过；业务接受要看 `Accept`，最终功率合同还要看 `PS_RDY`。
3. **“重试时要递增 MessageID” → 错。** 重试必须重发同一 MessageID；成功收到 GoodCRC 后才推进计数器，否则接收端无法去重/对齐。
4. **“连续丢 3 次就是 retries=3” → 错。** 本模型 `max_retries=2`，实际是“初始 1 次 + 2 次重试 = 3 次尝试”，所以输出 `retries=2, hard_resets=1`。
5. **“Soft Reset 和 Hard Reset 一样会掉电” → 错。** Soft Reset 是 Control 消息，保留合同/VBUS；Hard Reset 是 PHY 级复位，清合同并回到安全/默认流程。
6. **“tSenderResponse 所有版本都是 27ms” → 错。** PD 2.0 为 24–30ms、PD 3.1 为 26–32ms、PD 3.2 为 27–33ms；`27ms` 只是本课教学值，EC 也分别取 26ms/28ms。
7. **“PD_REV_30=2 说明 PD 3.2 的 Header 版本字段是 3” → 错。** revision 只有 2 bit，`3` 保留；PD 3.x 仍用 `2`，新能力通过 Extended/EPR 等机制表达。

## 进阶

- **按 SOP* 维护 MessageID**：真实固件通常按 SOP、SOP'、SOP''（以及调试通道）分别跟踪 MessageID；不要用一个全局计数器覆盖线缆 e-marker 与端口对端消息。
- **GoodCRC 时序与调度**：GoodCRC 由接收方在链路层回送，业务响应则受 `tSenderResponse` 预算约束；两者都受本地中断/调度抖动影响，MCU 上要让 PD 收发中断/定时器优先于慢速日志或 I2C 阻塞操作。
- **重试与错误恢复策略**：把“CRC 错、GoodCRC 丢、对端不回、超时”分开统计；不同错误可能走不同恢复路径（重发、Soft Reset、Hard Reset、重新 attach），不要只用一个 `retry` 计数覆盖。
- **扩展消息分块**：PD 3.x 的 Extended Message 支持分块/Chunk；需要维护块大小、Chunk Number、Request Chunk 和超时，不能把扩展负载当成无限长普通 Data Object。
- **Linux/EC 对照调试**：用 `include/linux/usb/pd.h` 的 Header 宏和 Chromium EC `include/usb_pd.h` 的定时器/状态机注释核对抓包；遇到差异先确认 PD 版本和端口角色，再判断是抓包解析错还是实现问题。

## 动手练习

1. 不看脚本，手工把一条 `GoodCRC`（Sink/UFP、PD 3.x、MessageID=3）编码成 16-bit Header，再与脚本输出的 `0x0681` 对照。
2. 手工解码 `Source_Capabilities` 的 `0x51A1`，写出每个位域；再把 `objs` 从 5 改成 2，观察 Header 如何变化、帧长如何从 26B 变成 14B。
3. 修改 `05_pd_messages.py` 的 `max_retries` 或 `drop_goodcrc`，分别构造“丢 1 次恢复”“连续丢 3 次 Hard Reset”“丢 2 次后恢复”的场景，并记录 `retries`、`hard_resets`、`final_state`。
4. 用 `PDSimulator` 建立 20V/3.25A 合同后调用 `soft_reset()`，验证合同保留、双方 MessageID 归零；再调用 `hard_reset()`，对比合同、状态和 VBUS 语义。

## 本章重点整理

- Header 16-bit：type bits0–4、data role bit5、rev bits6–7、power role bit8、MessageID bits9–11、objs bits12–14、ext bit15；`PD_REV_30=2`，版本值 3 保留。
- Control/Data 共用 type 数值空间，靠 `objs` 区分；`ext=1` 先进入 Extended 类型空间。Type=1 分别是 GoodCRC / Source_Capabilities / Source_Capabilities_Extended。
- MessageID 每方向 0–7 循环；重试重用同号，成功收到 GoodCRC 才递增；Soft/Hard Reset 后归零。
- GoodCRC 是链路层回执，Accept/Reject 是业务答复，PS_RDY 才标志功率合同完成；重试耗尽会进入 Hard Reset/错误恢复。
- Soft Reset 是 Control 消息，保留合同；Hard Reset 清合同并复位 VBUS/状态机。
- 关键定时器：`tCCDebounce 100ms`、`tSenderResponse 27ms`（仅教学值，按 PD 2.0/3.1/3.2 区分范围和实现）、`tPSTransition 500ms`、`tSinkWaitCap 575ms`、`tHardResetComplete 5ms`、`tEnterEPR 500ms`。

## 自我检核

- [ ] 能画出 16-bit Header 位域，并手工编码/解码 `0x51A1`、`0x0681`
- [ ] 能解释为什么 type=1 可能是 GoodCRC，也可能是 Source_Capabilities 或扩展消息
- [ ] 能说清 MessageID 何时递增、重试为什么保持同号、Soft Reset 后如何变化
- [ ] 能区分 GoodCRC、Accept/Reject、PS_RDY 的层次和含义
- [ ] 能解释丢 1 次 GoodCRC 恢复和连续丢 3 次触发 Hard Reset 的输出
- [ ] 能说出 Soft Reset 与 Hard Reset 对合同/VBUS 的不同影响
- [ ] 能说出 `tSenderResponse=27ms` 的版本范围，不把它当作所有修订版的精确值

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery)** — USB-IF
  - **读哪里**：Message Header、Control/Data/Extended Message、GoodCRC、MessageID、Soft Reset/Hard Reset、定时器表。
  - **学什么**：把本章的简化模型对应到规范的消息格式、重试/错误恢复和版本差异。
  - **和本章关联**：Header 位域、消息类型和定时器的最终权威来源；做认证前必须按具体修订版核对。
- **[Linux `include/linux/usb/pd.h`](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/usb/pd.h)** — Linux 内核
  - **读哪里**：`PD_HEADER_*` 宏/掩码、`pd_ctrl_msg_type`、`pd_data_msg_type`、`pd_ext_msg_type` 枚举。
  - **学什么**：真实内核如何把 Header 位域和消息类型写成可编译的常量。
  - **和本章关联**：与 `pd_core.py` 的 Header 位布局逐位对照；本章的 Linux 对照表就来自这里。
- **[Chromium EC `include/usb_pd.h`](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/include/usb_pd.h)** — Chromium OS EC
  - **读哪里**：PD Header 宏、`PD_CTRL_*`/`PD_DATA_*`、`PD_T_*` 定时器、SOP/SOP'/SOP'' 与状态机定义。
  - **学什么**：真实开源充电器固件如何处理 MessageID、定时器、Soft Reset 和线缆通道。
  - **和本章关联**：特别适合对照 `tSenderResponse` 的 PD2/PD3 差异，以及协议层与策略引擎的边界。
- **[USB-IF USB Charger (USB PD) 页面](https://www.usb.org/usb-charger-pd)** — USB-IF
  - **读哪里**：USB PD 规范/合规资源入口与版本公告。
  - **学什么**：了解 PD 规范版本变化和一致性测试要求。
  - **和本章关联**：帮助判断你的实现应以哪一版规范/测试计划为准。
- **《USB Complete: The Developer's Guide》** — Jan Axelson（Lakeview Research）
  - **读哪里**：USB 事务、重试、错误处理与设备枚举章节。
  - **学什么**：用传统 USB 的事务/确认概念类比 PD 的 GoodCRC、重试和状态机。
  - **和本章关联**：帮助区分链路层确认与业务层结果，避免把 GoodCRC 当 Accept。

> 下一章进入 PDO/RDO：把 `Source_Capabilities` 和 `Request` 里的 32-bit Data Object 拆成 Fixed/PPS/AVS 字段，理解电压/电流步进与编码边界。

→ [Ch 06 PDO/RDO 与供电规则：Fixed、PPS、AVS](./06-pdo-rdo-power-rules.md)
