# Ch 23 — 协议分析仪与 CC trace 解析

> **目标**：掌握 PD/CC trace 的字段 `ts/dt/SOP/hdr/type/id/crc/GoodCRC/tResp/flags`，能读懂健康 20V Fixed 握手、GoodCRC 丢失重试、坏 CRC 加超时三组样本；运行 `embedded/pd_charger/code/23_protocol_analyzer.py` 复现 `goodcrc_missing=1, retries=1`、`crc_bad=1, goodcrc_missing=1, tSenderResponse_timeout=2, retries=1` 以及三样本汇总 `frames=26 crc_bad=1 goodcrc_missing=2 timeout=2 retries=2`。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4），本章脚本 [`code/23_protocol_analyzer.py`](./code/23_protocol_analyzer.py) 与 [`code/pd_core.py`](./code/pd_core.py)，只依赖标准库。脚本解析简化 trace 文本并用 `pd_core.crc32_pd` 实算 CRC；不模拟真实 BMC 波形/SOP*/EOP，也不能替代协议分析仪。真实 CC 抓包、物理层边沿和时序测量属于 `guided`，需要仪器验证。

## 为什么需要这个？

PD 握手失败时，串口日志通常只告诉你“没有拿到 20V”或“Request 超时”。真正的原因可能完全不同：

- Source 发了 `Source_Capabilities`，但 CRC 坏了，Sink 直接丢弃、不回 GoodCRC；
- CRC 没问题，GoodCRC 在线上丢了，发送方按同一 MessageID 重试；
- GoodCRC 收到了，但 `Accept` 或 `PS_RDY` 太慢，触发策略层超时；
- 线缆 e-marker 的 SOP' 流量与 SOP 混在一起，分析器把 MessageID 对错了；
- 重试次数耗尽后触发 Hard Reset，VBUS 掉回 5V，但日志只看到“重启”。

只看 MCU 日志，很难区分“链路层没收到回执”和“策略层没给业务答复”。协议分析仪/CC trace 把时间、SOP、Header、MessageID、CRC、GoodCRC 和重试放在同一条时间线上，才能定位问题发生在哪一层。

本章的教学解析器不直接抓 CC 模拟波形，而是读取已经解码成文本的 trace。这样你可以专注在协议语义和错误统计上；真实分析仪的物理层设置、探头负载、触发和校准放在 `guided` 部分。

## 先建立直觉

### 直觉 1：trace 是“带时间戳的对话记录”

```text
时间轴 ──────────────────────────────────────────────────────────►
Source ── Source_Capabilities(id=0) ──► GoodCRC(id=0) ── ...
Sink   ◄─────────────────────────────────┘
       GoodCRC 只确认“这一帧 CRC 对、MessageID 对”，并不接受 Request

随后：Sink ── Request(id=0) ──► Source ── Accept(id=1) ──► PS_RDY(id=2)
       每条业务消息本身也要有 GoodCRC
```

一条普通消息后面期望紧跟一条 `GoodCRC`：

- `GoodCRC` 是链路层回执，MessageID 填被确认消息的 ID；
- 如果没有 `GoodCRC`，发送方用**相同 MessageID**重发；
- `Accept/Reject/PS_RDY` 是业务层消息，它们自己也会被对端用 GoodCRC 确认；
- 因此“收到 GoodCRC”不等于“Request 被接受”，更不等于“功率已经到位”。

### 直觉 2：10 列字段各自回答什么问题

| 字段 | 回答的问题 | 例子 |
|---|---|---|
| `#` | 这是 trace 中的第几帧 | `1`、`8` |
| `ts_ms` | 该帧的时间戳 | `1000.000` |
| `dt_ms` | 距上一帧的时间差 | `24.000` |
| `SOP` | 发给谁/来自哪类对象 | `SOP`；真实还有 `SOP'`、`SOP''` |
| `hdr` | 16-bit Header 原始值 | `0x21A1`、`0x0081` |
| `type` | Header 解码后的消息名 | `Source_Capabilities`、`GoodCRC` |
| `id` | MessageID（3 bit，0–7） | `0`、`1`、`2` |
| `crc` | 本帧 CRC 实算结果 | `ok` / `BAD` |
| `GoodCRC` | 该普通消息是否收到匹配的 GoodCRC | `ok` / `MISS` / `n/a` |
| `tResp` | 到下一帧的时间（本教学模型的响应时间） | `22.0`、`24.0`、`40.0` |
| `flags` | 附加错误标签 | `CRC_bad,GoodCRC_missing,tSenderResponse_timeout` |

注意：`dt_ms` 是“上一帧到这一帧”的差，`tResp` 是“这一帧到下一帧”的差，方向相反。`GoodCRC` 自己的 `GoodCRC` 列显示 `n/a`，因为它本身就是回执，不需要再被确认。

### 直觉 3：三种故障在 trace 里长什么样

```text
健康：   Message(id=0) -> GoodCRC(id=0) -> Message(id=1) -> GoodCRC(id=1)
丢回执： Request(id=0) --22ms--> Request(id=0) -> GoodCRC(id=0)
         MISS + GoodCRC_missing    同 id 重试，成功后 ok
坏 CRC： Source_Cap(id=0) --40ms--> Source_Cap(id=0) -> GoodCRC(id=0)
         BAD+MISS+timeout          重试成功；后面 Accept 的 30ms 再超时一次
```

关键区别：

- **坏 CRC**：接收端不应处理该帧，也不应回 GoodCRC；发送方超时后用同 ID 重发。
- **GoodCRC 丢失**：帧本身 CRC 可能是好的，只是回执没回来；同样用同 ID 重试。
- **响应超时**：帧和 GoodCRC 都成功，但业务响应（或本模型中的下一帧）超过了时间预算。

## 核心：运行脚本与真实输出

运行命令：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/23_protocol_analyzer.py
```

本机实测输出（2026-12-23，与 `.scratch/pd_samples/group3.txt` 的 23 段逐行一致）：

```text
== 样本 healthy_20v_fixed ==
 #    ts_ms   dt_ms SOP     hdr type                  id crc  GoodCRC  tResp  flags
 1    0.000       - SOP  0x21A1 Source_Capabilities    0 ok   ok        22.0  -
 2   22.000  22.000 SOP  0x0081 GoodCRC                0 ok   n/a          -  -
 3 1000.000 978.000 SOP  0x1082 Request                0 ok   ok        24.0  -
 4 1024.000  24.000 SOP  0x0081 GoodCRC                0 ok   n/a          -  -
 5 1050.000  26.000 SOP  0x03A3 Accept                 1 ok   ok        24.0  -
 6 1074.000  24.000 SOP  0x0281 GoodCRC                1 ok   n/a          -  -
 7 1100.000  26.000 SOP  0x05A6 PS_RDY                 2 ok   ok        26.0  -
 8 1126.000  26.000 SOP  0x0481 GoodCRC                2 ok   n/a          -  -
  error stats: frames=8 messages=4 goodcrc_frames=4 crc_bad=0 goodcrc_missing=0 tSenderResponse_timeout=0 retries=0 limit=27ms

== 样本 goodcrc_lost_retry ==
 #    ts_ms   dt_ms SOP     hdr type                  id crc  GoodCRC  tResp  flags
 1 2000.000       - SOP  0x21A1 Source_Capabilities    0 ok   ok        20.0  -
 2 2020.000  20.000 SOP  0x0081 GoodCRC                0 ok   n/a          -  -
 3 2050.000  30.000 SOP  0x1082 Request                0 ok   MISS      22.0  GoodCRC_missing
 4 2072.000  22.000 SOP  0x1082 Request                0 ok   ok        24.0  -
 5 2096.000  24.000 SOP  0x0081 GoodCRC                0 ok   n/a          -  -
 6 2120.000  24.000 SOP  0x03A3 Accept                 1 ok   ok        24.0  -
 7 2144.000  24.000 SOP  0x0281 GoodCRC                1 ok   n/a          -  -
 8 2170.000  26.000 SOP  0x05A6 PS_RDY                 2 ok   ok        24.0  -
 9 2194.000  24.000 SOP  0x0481 GoodCRC                2 ok   n/a          -  -
  error stats: frames=9 messages=5 goodcrc_frames=4 crc_bad=0 goodcrc_missing=1 tSenderResponse_timeout=0 retries=1 limit=27ms

== 样本 bad_crc_and_timeout ==
 #    ts_ms   dt_ms SOP     hdr type                  id crc  GoodCRC  tResp  flags
 1 3000.000       - SOP  0x21A1 Source_Capabilities    0 BAD  MISS      40.0  CRC_bad,GoodCRC_missing,tSenderResponse_timeout
 2 3040.000  40.000 SOP  0x21A1 Source_Capabilities    0 ok   ok        24.0  -
 3 3064.000  24.000 SOP  0x0081 GoodCRC                0 ok   n/a          -  -
 4 3090.000  26.000 SOP  0x1082 Request                0 ok   ok        26.0  -
 5 3116.000  26.000 SOP  0x0081 GoodCRC                0 ok   n/a          -  -
 6 3140.000  24.000 SOP  0x03A3 Accept                 1 ok   ok        30.0  tSenderResponse_timeout
 7 3170.000  30.000 SOP  0x0281 GoodCRC                1 ok   n/a          -  -
 8 3200.000  30.000 SOP  0x05A6 PS_RDY                 2 ok   ok        24.0  -
 9 3224.000  24.000 SOP  0x0481 GoodCRC                2 ok   n/a          -  -
  error stats: frames=9 messages=5 goodcrc_frames=4 crc_bad=1 goodcrc_missing=1 tSenderResponse_timeout=2 retries=1 limit=27ms

== 汇总 ==
内置样本帧数=26 crc_bad=1 goodcrc_missing=2 tSenderResponse_timeout=2 retries=2
说明：CRC 用 pd_core.crc32_pd 对 header+objects 实算；tSenderResponse 阈值取 PD_TIMING_MS=27ms（教学中间值，认证需按规范核对）。
限制：不解析真实 BMC 波形/SOP*/EOP；真实 CC 抓包需协议分析仪，属 guided 实验。
```

### 1. 健康样本：0 错误

`healthy_20v_fixed` 有 8 帧：4 条普通消息 + 4 条 GoodCRC，`messages=4`、`goodcrc_frames=4`、`frames=8`。逐条看：

| 普通消息 | Header | 语义 | GoodCRC | tResp |
|---|---|---|---|---:|
| `Source_Capabilities` | `0x21A1` | `objs=2`，Source/DFP，id=0 | `0x0081`，id=0 | 22.0ms |
| `Request` | `0x1082` | `objs=1`，Sink/UFP，id=0 | `0x0081`，id=0 | 24.0ms |
| `Accept` | `0x03A3` | Control，Source/DFP，id=1 | `0x0281`，id=1 | 24.0ms |
| `PS_RDY` | `0x05A6` | Control，Source/DFP，id=2 | `0x0481`，id=2 | 26.0ms |

- `Source_Capabilities` 与 `GoodCRC` 的 type 值都是 1，但 `0x21A1` 的 `objs=2`（Data 消息），`0x0081` 的 `objs=0`（Control 消息）；这正是 Ch 05 讲的“type 共用数值空间，必须结合 objs/ext 判断”。
- 这里 22–26ms 的 GoodCRC 延迟是**合成样本的时间间隔**，不是真实 PD 的 GoodCRC 时延；真实 GoodCRC 是链路层即时回执，远快于 27ms。脚本用这些时间演示“下一帧是否在阈值内”。
- 统计行：`frames=8 messages=4 goodcrc_frames=4 crc_bad=0 goodcrc_missing=0 tSenderResponse_timeout=0 retries=0`。

### 2. GoodCRC 丢失样本：`goodcrc_missing=1, retries=1`

`goodcrc_lost_retry` 有 9 帧、5 条普通消息（多出一次重试）：

- 第 3 帧 `Request id=0` 后面没有跟 GoodCRC，而是第 4 帧同 SOP、同 id 的 `Request`；分析器把第 3 帧标为 `GoodCRC=MISS`、`GoodCRC_missing`，并记录 `tResp=22.0`（到重试帧的间隔）。
- 第 4 帧重试成功拿到第 5 帧 `GoodCRC id=0`，所以 `tResp=24.0`、`GoodCRC=ok`。
- 因为 22ms ≤ 27ms，第 3 帧**没有** `tSenderResponse_timeout`；它只有 `GoodCRC_missing`。
- `retries` 统计相邻普通消息中“前一条 `goodcrc_ok is False` 且 SOP/id 相同”的次数，所以这里是 1。
- 统计行：`frames=9 messages=5 goodcrc_frames=4 crc_bad=0 goodcrc_missing=1 tSenderResponse_timeout=0 retries=1`。

注意：第 3 帧的 `tResp=22.0` 是“到重试帧”的间隔，不是“到 GoodCRC”的间隔；因为根本没收到 GoodCRC。读 trace 时要结合 `GoodCRC=MISS` 看，不能把 22ms 当作回执延迟。

### 3. 坏 CRC + 超时样本：`crc_bad=1, goodcrc_missing=1, tSenderResponse_timeout=2, retries=1`

`bad_crc_and_timeout` 有 9 帧、5 条普通消息：

- 第 1 帧 `Source_Capabilities` 的 CRC 被人为翻转最低 bit，标为 `crc=BAD`；下一帧不是匹配的 GoodCRC，而是 40ms 后的重试，因此同时加上 `CRC_bad`、`GoodCRC_missing`、`tSenderResponse_timeout`。
- 第 2 帧重试成功，第 3 帧 GoodCRC 正常；`retries=1` 来自第 1→2 帧同 SOP/id。
- 第 6 帧 `Accept` 在第 7 帧拿到 GoodCRC，但间隔 30ms > 27ms，因此 `GoodCRC=ok` 但 `flags=tSenderResponse_timeout`。
- 所以 `tSenderResponse_timeout=2`：一次来自坏 CRC 后的 40ms，另一次来自 Accept 的 30ms。`crc_bad=1` 只统计第 1 帧；`goodcrc_missing=1` 也只统计第 1 帧（Accept 的 GoodCRC 是匹配的）。
- 统计行：`frames=9 messages=5 goodcrc_frames=4 crc_bad=1 goodcrc_missing=1 tSenderResponse_timeout=2 retries=1`。

### 4. 三样本汇总

```text
内置样本帧数=26 crc_bad=1 goodcrc_missing=2 tSenderResponse_timeout=2 retries=2
```

- `frames=26` = 8 + 9 + 9，包含 GoodCRC 帧；
- `crc_bad=1` = 坏 CRC 样本中的第 1 帧；
- `goodcrc_missing=2` = GoodCRC 丢失样本 1 次 + 坏 CRC 样本 1 次；
- `tSenderResponse_timeout=2` = 坏 CRC 后的 40ms + Accept 的 30ms；
- `retries=2` = 两个样本各一次同 SOP/id 重试。

### 5. 为什么 `tSenderResponse` 是 27ms

脚本从 `pd_core.PD_TIMING_MS["tSenderResponse"]` 取 27ms；该表注释写明这是常见中间值，且不同 PD 版本范围不同：PD 2.0 为 24–30ms，PD 3.1 为 26–32ms，PD 3.2 为 27–33ms，Chromium EC 也分别取 26ms/28ms。**27ms 是教学中间值，不是所有修订版的精确值；认证或量产必须按产品声明的 PD 版本、端口角色和规范原文核对。**

更重要的边界是：真实 PD 中 `tSenderResponse` 约束的是发送方等待**策略响应**（如 Request 后的 Accept/Reject、Accept 后的 PS_RDY）的预算，而 GoodCRC 是链路层的即时回执，时限远小于 27ms。本脚本为了教学，把“普通消息到下一帧”的间隔统一和 27ms 比较；所以输出中的 `tSenderResponse_timeout` 应理解为“本教学的响应超时标签”，不能直接当作固件的 GoodCRC 超时配置。

## 底层机制

### 1. trace 行格式与 CRC 实算

输入格式在脚本文件头（[`embedded/pd_charger/code/23_protocol_analyzer.py:1-11`](./code/23_protocol_analyzer.py)）：

```text
<ts_ms> <SOP> <header_hex> <payload_hex> <crc_hex>
```

其中 `payload_hex` 是 `Header(2B) + Data Objects` 的原始字节，CRC 是 `pd_core.crc32_pd(payload)`。`parse_line()` 在 [`23_protocol_analyzer.py:84-104`](./code/23_protocol_analyzer.py) 中完成：

```python
# embedded/pd_charger/code/23_protocol_analyzer.py:84-104（节选）
def parse_line(line: str, idx: int) -> TraceEvent:
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(f"line {idx}: expected 5 fields, got {line!r}")
    ts_ms = float(parts[0])
    sop = parts[1]
    header_raw = int(parts[2], 16)
    payload = bytes.fromhex(parts[3])
    crc_wire = int(parts[4], 16)
    header = PDHeader.decode(header_raw)
    crc_ok = crc32_pd(payload) == crc_wire
    is_goodcrc = (not header.extended and header.msg_type == CTRL_GOOD_CRC
                  and header.num_objects == 0)
    ev = TraceEvent(idx=idx, ts_ms=ts_ms, sop=sop, header_raw=header_raw,
                    msg_type=header.msg_type, name=message_name(header),
                    msg_id=header.msg_id, is_goodcrc=is_goodcrc, crc_ok=crc_ok)
    if len(payload) < 2 or int.from_bytes(payload[:2], "little") != header_raw:
        ev.flags.append("header_mismatch")
    if not crc_ok:
        ev.flags.append("CRC_bad")
    return ev
```

几个要点：

- **CRC 是实算的**：`crc32_pd()` 对 `payload`（Header+Objects）计算；样本构造时 `_frame_line()` 也用它生成正确 CRC，坏样本只是把 CRC 异或 0x1。
- **Header 与 payload 一致性**：如果 payload 的前 2 字节和独立给出的 `header_hex` 不一致，会加 `header_mismatch`；本内置样本没有触发该 flag。
- **GoodCRC 判定**：`not extended`、`msg_type == CTRL_GOOD_CRC`、`num_objects == 0` 三者同时成立。仅看 type 不够，因为 Data 消息也可能 type=1（`Source_Capabilities`）。
- **CRC 坏帧仍被解析**：这是教学 trace 的简化——真实接收端在 CRC 校验失败后应丢弃整帧，不采信 Header/Objects；这里仍打印解码后的 `Source_Capabilities` 和 MessageID，便于你在时间线上看到“哪条消息坏了”。不要据此认为坏 CRC 帧可以被策略引擎处理。

### 2. GoodCRC 匹配、超时与重试统计

`analyze()` 在 [`23_protocol_analyzer.py:106-138`](./code/23_protocol_analyzer.py) 中遍历事件：

```python
# embedded/pd_charger/code/23_protocol_analyzer.py:110-137（节选）
    for i, ev in enumerate(events):
        if ev.is_goodcrc:
            continue
        nxt = events[i + 1] if i + 1 < len(events) else None
        if nxt is None:
            ev.goodcrc_ok = False
            ev.flags.extend(["GoodCRC_missing", "tSenderResponse_timeout"])
            continue
        dt = round(nxt.ts_ms - ev.ts_ms, 3)
        ev.t_response_ms = dt
        matched = (nxt.is_goodcrc and nxt.sop == ev.sop and nxt.msg_id == ev.msg_id)
        ev.goodcrc_ok = matched
        if not matched:
            ev.flags.append("GoodCRC_missing")
        if dt > limit:
            ev.flags.append("tSenderResponse_timeout")
    # 统计：msgs 排除 GoodCRC；crc_bad 统计所有帧；timeout 按 flags 计数；
    # retries 统计相邻普通消息同 SOP/id 且前一条 goodcrc_ok is False
```

逐条解释：

1. **只看普通消息**：遇到 `is_goodcrc` 就跳过，不把它当成“需要 GoodCRC 的消息”。
2. **找下一条事件**：`nxt = events[i + 1]`。本模型假设帧顺序简单，没有并行端口/乱序；真实多端口 trace 需要按 SOP/方向/端口分组。
3. **匹配条件**：下一帧必须是 GoodCRC、SOP 相同、MessageID 相同。匹配成功说明“链路层回执对应这条消息”；匹配失败加 `GoodCRC_missing`。
4. **时间阈值**：`dt = nxt.ts_ms - ev.ts_ms`，若 `dt > limit` 加 `tSenderResponse_timeout`。注意即使 `nxt` 不是 GoodCRC（比如重试帧），也会用这个间隔比较；这就是为什么坏 CRC 样本的第 1 帧同时有 missing 和 timeout。
5. **retries 统计**：遍历相邻普通消息，若前一条 SOP/id 与后一条相同，且前一条 `goodcrc_ok is False`，记为一次重试。它不检查后一条的内容是否完全一致，真实分析器还应比较 payload/type。
6. **frames 与 messages**：`frames` 包含 GoodCRC，`messages` 不包含；`goodcrc_frames = frames - messages`。健康样本 8/4/4 就是这个关系。
7. **统计字段命名**：内部 key 是 `t_sender_response_timeouts`，打印时写成 `tSenderResponse_timeout`；汇总脚本用 `totals["timeouts"]` 累加。

**模型简化**：`matched` 没有要求 `nxt.crc_ok` 为真。如果 GoodCRC 自身 CRC 坏了，本脚本仍可能把它当作匹配的 GoodCRC，同时 `crc_bad` 加 1。真实分析器应先校验 GoodCRC 的 CRC，校验失败就视为未收到有效回执；这是你在扩展解析器时应该补的第一项。

### 3. Header 解码与消息名

`PDHeader.decode()` 把 16-bit Header 拆成 type、power role、data role、revision、MessageID、num_objects、extended；`message_name()` 再按 `ext` 和 `num_objects` 选择命名空间：

- `ext=1` → Extended 消息；
- `ext=0, objs=0` → Control 消息（`GoodCRC`、`Accept`、`Reject`、`PS_RDY` 等）；
- `ext=0, objs>0` → Data 消息（`Source_Capabilities`、`Request` 等）。

样本中的关键 Header：

```text
0x21A1: objs=2, id=0, Source, DFP, rev=2(PD3.x), type=1 -> Source_Capabilities
0x0081: objs=0, id=0, Sink,   UFP, rev=2,         type=1 -> GoodCRC
0x1082: objs=1, id=0, Sink,   UFP, rev=2,         type=2 -> Request
0x03A3: objs=0, id=1, Source, DFP, rev=2,         type=3 -> Accept
0x05A6: objs=0, id=2, Source, DFP, rev=2,         type=6 -> PS_RDY
```

`0x21A1` 的 bit 14..12 是 2，所以 `Source_Capabilities` 带 2 个 PDO；`0x0081` 的这些 bit 是 0，所以同样是 type=1，却是 Control 的 GoodCRC。这个例子说明为什么 trace 表必须同时列 `hdr` 和 `type`：只打印 `type=1` 会让人误判。

### 4. `guided`：真实协议分析仪能看到什么

真实 USB-PD 协议分析仪通常串接/旁路 CC1、CC2 和 VBUS，捕获 BMC 波形并解码为 PD 帧，还能按 SOP/SOP'/SOP''、方向和消息类型过滤。它与本章脚本的差异：

- **真实分析仪**看得到 preamble、SOP/SOP'/SOP''、EOP、边沿质量、CRC 原始字节、重试和 Hard Reset；需要正确设置 CC 探头、触发条件和参考地。
- **本脚本**只看已经解码成 5 个字段的文本，CRC 用 `pd_core.crc32_pd` 实算，不验证 BMC 波形，也不处理 SOP' 的 e-marker 流量。
- **两者都不能替代示波器**：解码正确不代表边沿/共模/纹波/时序余量合格；物理层问题仍要用示波器和差分探头检查（Ch 24）。

真实抓包步骤（`guided`）：

1. 确认分析仪支持目标 PD 版本和 CC 探头量程；按厂商手册接地、接 CC1/CC2，避免额外电容负载改变 BMC。
2. 触发条件设为 SOP（或所有 SOP/SOP'/SOP''），先抓一次 attach + Source_Capabilities + Request/Accept/PS_RDY。
3. 导出 CSV/文本 trace，保留时间戳、SOP、Header、payload、CRC、GoodCRC 和错误标记；确认分析仪没有把 GoodCRC 过滤掉。
4. 用本章 `analyze()` 或自写脚本统计 `frames/messages/crc_bad/goodcrc_missing/timeout/retries`，再与 MCU 日志、VBUS 波形对齐时间。
5. 对照实际 PD 版本和规范核对定时器；不要直接把 27ms 当作 GoodCRC 超时。

## 进一步用法

### 1. 修改阈值观察超时标签

`analyze(lines, limit_ms=...)` 的第二个参数可以覆盖默认 27ms。下面命令把健康样本的阈值改为 20ms，已经实际运行过：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python - <<'PY'
import runpy
m = runpy.run_path("embedded/pd_charger/code/23_protocol_analyzer.py", run_name="trace")
_, stats = m["analyze"](m["builtin_samples"]()["healthy_20v_fixed"], limit_ms=20)
print(stats)
PY
```

输出：

```text
{'frames': 8, 'messages': 4, 'goodcrc_frames': 4, 'crc_bad': 0, 'goodcrc_missing': 0, 't_sender_response_timeouts': 4, 'retries': 0, 'limit_ms': 20.0}
```

健康样本的 4 个 `tResp` 是 22/24/24/26ms，全部超过 20ms，因此 4 条普通消息都被标记超时；但 `goodcrc_missing` 仍为 0，因为下一帧都是匹配的 GoodCRC。这个实验说明“收到 GoodCRC”与“响应时间在预算内”是两个独立维度。

### 2. 把分析器接进 CI

可以保留一个 `trace/` 目录，把分析仪导出的文本或转换后的 5 字段行纳入回归：

- 逐行校验格式、Header/payload 一致性、CRC；
- 统计 `frames/messages/goodcrc_missing/crc_bad/timeout/retries`；
- 对关键场景设阈值，例如健康用例 `crc_bad == 0`、`goodcrc_missing == 0`、`retries == 0`；
- 对故障注入用例断言 `retries == 1` 且 `hard_resets == 0`（如果扩展了 Hard Reset 事件）；
- 输出 JSON 到 HIL 报告，与 MCU 日志和电子负载状态做时间对齐。

注意：CI 断言的是“协议事件统计”，不是“物理层通过”。真实认证仍需分析仪、示波器和实验室测试。

### 3. 扩展解析器

建议按以下顺序扩展：

1. **校验 GoodCRC 自身 CRC**：`matched` 增加 `nxt.crc_ok`，否则把该 GoodCRC 视为无效回执；
2. **按端口/方向分组**：真实多口充电器可能同时有多个 CC 通道；不能简单用全局 `events[i+1]`；
3. **支持 SOP'/SOP''**：e-marker 发现会与普通 SOP 流量交错；按 SOP 类型和 MessageID 分开统计；
4. **支持扩展消息**：Extended Header、Chunked、Data Block Size 需要额外解析和 CRC 覆盖范围；
5. **加入 Hard Reset/Soft Reset 事件**：统计重试耗尽后的状态恢复，而不是只看单帧；
6. **输出结构化 JSON**：包含每条事件的 `ts/sop/type/id/crc/goodcrc/tresp/flags`，便于和波形、日志、HIL 报告合并。

## 对比表

### 表 1：不同工具能看到什么

| 工具/方法 | 能看到 | 看不到 | 典型用途 |
|---|---|---|---|
| 示波器 + 差分探头 | BMC 波形、边沿、幅度、共模、纹波、瞬态 | 高层消息语义、PDO/RDO 字段 | 物理层、信号完整性、VBUS 质量 |
| 逻辑分析仪 | 数字电平/边沿、协议时序（若支持解码） | 模拟边沿质量、共模、CRC 语义 | 数字时序、GPIO/中断关联 |
| USB-PD 协议分析仪 | SOP/SOP'/SOP''、Header、CRC、GoodCRC、重试、时间戳 | 模拟余量、探头负载效应、系统热/效率 | 协议调试、互操作、认证预扫 |
| 本章 Python 解析器 | 简化 5 字段 trace 的 CRC/GoodCRC/超时/重试统计 | 真实 BMC、SOP*/EOP、物理层质量 | 教学、trace 回归、CI 统计 |
| MCU 日志 | 本地状态机、驱动返回值、软件决策 | 线上实际帧、对端是否回 GoodCRC | 固件路径定位，需与抓包对照 |

### 表 2：错误签名与下一步

| 现象 | 可能原因 | 先查什么 |
|---|---|---|
| `CRC_bad` 且无 GoodCRC | 线缆/CC 干扰、边沿退化、位翻转、探头负载 | 示波器看 CC 波形/边沿；换短线缆；核对探头电容 |
| `GoodCRC_missing` 但 CRC ok | 对端未及时回、回执丢失、MessageID 不匹配、方向/端口分组错 | 分析仪看是否真有 GoodCRC；检查对端状态机与中断延迟 |
| `GoodCRC=ok` 但 `tSenderResponse_timeout` | 业务响应慢、调度阻塞、对端策略等待 | 看 Accept/PS_RDY 时间线；测 MCU 中断延迟；核对 PD 版本定时器 |
| 重试后仍失败/出现 Hard Reset | 重试耗尽、链路持续坏、协议失步 | 统计重试次数与间隔；检查 Hard Reset 事件和 VBUS 回落 |
| `header_mismatch` | payload 前 2 字节与 Header 字段不一致、trace 转换错误 | 检查导出格式/字节序；确认 CRC 覆盖范围 |

## 踩雷集锦

1. **“没有 GoodCRC 就是 Request 被拒绝” → 错。** GoodCRC 是链路层回执，只说明这一帧是否被收到；业务拒绝看 `Reject`，合同完成看 `PS_RDY`。
2. **“27ms 是所有版本的 GoodCRC 超时” → 错。** 27ms 是教学中间值，且 `tSenderResponse` 在真实 PD 中约束策略响应；GoodCRC 是更快的链路层回执，具体时限按 PHY/规范版本核对。
3. **“重试时 MessageID 要加 1” → 错。** 未收到 GoodCRC 时重发同一 MessageID；成功收到 GoodCRC 后才推进计数器。加 1 会让对端以为是新消息，破坏去重/重传语义。
4. **“frames 就是消息条数” → 错。** 健康样本 `frames=8`，但普通消息只有 `messages=4`，另 4 条是 GoodCRC。统计超时/重试时要用 `messages`，看总线上帧负载时用 `frames`。
5. **“坏 CRC 帧也能看 Header 所以可以继续处理” → 错。** 解析器为了显示错误仍解码了 Header；真实接收端必须先丢弃 CRC 坏帧，不能把其中的 PDO/MessageID 送进策略引擎。
6. **“GoodCRC 匹配了就等于它 CRC 也对” → 本脚本不一定。** 当前 `matched` 没检查 GoodCRC 自身的 `crc_ok`；真实分析器/固件应先校验回执 CRC，否则会把坏回执当成功。
7. **“本脚本的 22ms/24ms 是真实 GoodCRC 延迟” → 错。** 这些是内置合成样本的时间戳；真实抓包要按分析仪时钟和 PD 版本的定时器解释。
8. **“解码 trace 正确就说明物理层没问题” → 错。** 解码成功可能只是裕量暂时够；边沿、共模、CC 电容、地弹、纹波必须用示波器/差分探头验证（Ch 24）。
9. **“SOP' 的流量可以混在 SOP 里按 MessageID 匹配” → 容易误判。** e-marker/线缆发现使用 SOP'，目标与普通端口消息不同；真实多对象 trace 必须按 SOP 类型分组。

## 进阶

- **真实抓包与波形对齐**：用分析仪抓协议流，同时用示波器抓 CC/VBUS；用 GPIO 或触发标记对齐时间，验证“CRC bad”对应的是边沿退化、共模干扰还是探头负载。
- **多端口/多角色 trace**：为每个 CC 通道维护独立的事件流、MessageID 和定时器；处理 DRP 切换、Try.SRC、VCONN、SOP' e-marker 流量混排。
- **协议一致性检查器**：在统计之外增加状态机断言，例如 `Source_Capabilities` 后必须出现 `Request` 或超时、`Accept` 后必须出现 `PS_RDY`、每个普通消息后必须有匹配 GoodCRC、MessageID 是否按规则递增/回绕/重试保持。
- **故障注入与 HIL**：在 HIL 中注入丢 GoodCRC、坏 CRC、延迟 Accept、错误 PDO 索引、SOP' 干扰；记录 DUT 的重试次数、Hard Reset 和 VBUS 回落，建立基线。
- **硬件时间戳与时钟**：分析仪时间戳与 MCU 时钟可能有漂移；用共同触发/GPIO 标记测量 `tSenderResponse`、`tPSTransition`，不要把主机时间直接当固件时间。
- **`guided` 真实仪器实验**：用商用 USB-PD 协议分析仪抓一次完整 attach→20V Fixed/PPS 握手，导出 trace，按本章字段重排并统计；再用示波器检查同一时刻的 CC 边沿和 VBUS，记录仪器型号、探头、固件版本和 PD 修订版。

## 动手练习

1. 运行脚本，手动数出健康样本的 `frames/messages/goodcrc_frames`，与统计行核对；再解释为什么 `dt_ms=978.000` 不是错误。
2. 把健康样本的 `limit_ms` 改成 20ms，复现 `t_sender_response_timeouts=4`，并说明为什么 `goodcrc_missing` 仍是 0。
3. 在 `goodcrc_lost_retry` 样本中把重试帧时间从 2072ms 改为 2080ms，重跑并观察第 3 帧的 flags；解释 `goodcrc_missing` 与 `tSenderResponse_timeout` 是否同时出现。
4. 把 `healthy_20v_fixed` 的某条 GoodCRC 的 CRC 翻转最低 bit，重跑并观察 `crc_bad` 与 `goodcrc_missing`；解释当前解析器为什么可能漏报，以及如何修。
5. 构造一个连续丢两次 GoodCRC 的样本（同 id 重试两次），预测 `messages/frames/goodcrc_missing/retries`，再用脚本验证。
6. 给解析器增加一个 `hard_reset` 事件类型或统计字段，模拟“重试耗尽后 Hard Reset、MessageID 归零、VBUS 回 5V”，并用一个小样本验证。
7. （`guided`）用协议分析仪抓一次真实 20V Fixed 握手，导出 trace，按本章格式统计；将抓包时间与 MCU 日志、VBUS 波形对齐，写一页故障定位记录。

## 本章重点整理

- trace 字段：`#/ts_ms/dt_ms/SOP/hdr/type/id/crc/GoodCRC/tResp/flags`；`dt_ms` 是到上一帧，`tResp` 是到下一帧，GoodCRC 自身显示 `n/a`。
- 健康样本：8 帧 = 4 消息 + 4 GoodCRC，`crc_bad=0 goodcrc_missing=0 timeout=0 retries=0`。
- GoodCRC 丢失：9 帧 / 5 消息，第一次 Request 后 22ms 出现同 id 重试，`goodcrc_missing=1 retries=1`，没有超时。
- 坏 CRC + 超时：9 帧 / 5 消息，坏帧后 40ms 重试，Accept 的 GoodCRC 间隔 30ms；`crc_bad=1 goodcrc_missing=1 tSenderResponse_timeout=2 retries=1`。
- 三样本汇总：`frames=26 crc_bad=1 goodcrc_missing=2 tSenderResponse_timeout=2 retries=2`。
- GoodCRC 匹配检查下一帧是否 GoodCRC、SOP 相同、MessageID 相同；重试统计相邻普通消息同 SOP/id 且前一条无有效 GoodCRC。
- 27ms 是教学中间值；真实 PD 的 `tSenderResponse` 按版本/角色核对，且 GoodCRC 是更快的链路层回执，不能用 27ms 当 GoodCRC 超时。
- 本脚本用 `pd_core.crc32_pd` 实算 CRC，不解析真实 BMC/SOP*/EOP；真实协议分析仪、物理层测量和认证均为 `guided`。

## 自我检核

- [ ] 能解释 `ts_ms`、`dt_ms`、`tResp` 三者的方向差异，以及为什么 GoodCRC 行的 `GoodCRC=n/a`。
- [ ] 能手算健康样本的 `frames=8 messages=4 goodcrc_frames=4`。
- [ ] 能解释 `goodcrc_lost_retry` 为什么是 `goodcrc_missing=1, retries=1` 且 `timeout=0`。
- [ ] 能解释 `bad_crc_and_timeout` 为什么出现 `timeout=2`，分别来自哪两帧。
- [ ] 能说出三样本汇总 `frames=26 crc_bad=1 goodcrc_missing=2 timeout=2 retries=2` 的来源。
- [ ] 能说明 27ms 为什么只是教学值，以及真实 GoodCRC 与 `tSenderResponse` 的区别。
- [ ] 能指出当前解析器未校验 GoodCRC 自身 CRC 的简化，并说出修复方法。
- [ ] 能列出真实协议分析仪抓包前的探头、触发、版本与时间对齐注意事项（`guided`）。

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery)** — USB-IF
  - **读哪里**：Message Header、Control/Data/Extended Message、GoodCRC、MessageID、重试、定时器与错误恢复章节。
  - **为什么读**：trace 字段和超时语义的最终依据；认证/量产必须按具体 PD 修订版核对。
- **[Chromium EC `include/usb_pd.h`](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/include/usb_pd.h)** — Chromium OS EC
  - **读哪里**：PD Header、Control/Data 消息类型、MessageID、PD2/PD3 定时器定义。
  - **为什么读**：对照本课 `pd_core.py` 与真实开源 PD 协议栈的字段/定时器差异。
- **[Teledyne LeCroy USB Protocol Analyzer](https://www.teledynelecroy.com/protocolanalyzer/usb/)** — Teledyne LeCroy
  - **读哪里**：USB-PD 抓包、CC 探头、触发、解码与导出说明（按具体型号手册）。
  - **为什么读**：真实协议分析仪的 `guided` 操作入口；把本章的文本 trace 与仪器抓包对应起来。
- **《Making Embedded Systems》** — Elecia White（O'Reilly，2nd ed. 2023）
  - **读哪里**：调试、日志、状态机、时间测量与工程习惯章节。
  - **为什么读**：补足“如何把协议 trace 变成可复现的现场定位流程”的工程方法。

> 下一章从协议 trace 转到物理层：用差分探头、示波器和功率分析思路检查纹波、瞬态、效率、PF/THD 与 BMC 位时间。

## 下一章

→ [Ch 24 示波器、功率与纹波测量](./24-scope-power-measure.md)
