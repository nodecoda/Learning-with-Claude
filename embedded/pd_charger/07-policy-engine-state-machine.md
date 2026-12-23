# Ch 07 — 策略引擎与状态机：Attach → Source_Cap → Request → Accept → PS_RDY

> **目标**：把 PD 从“零散消息”变成可验证的状态机：谁在什么时候发哪条消息、Message ID 怎么递增、GoodCRC 丢了怎么重试、Reject 停在哪、Soft Reset 与 Hard Reset 各自清什么、定时器如何约束固件响应；并能解释 `07_policy_engine.py` 的六个场景与每个 CRC。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4 + NumPy 2.5.5 + pytest 9.2.0），Linux x86_64；本章只跑 Python 策略引擎模型，不需要 gcc、QEMU 或协议分析仪。输出均为 2026-12-23 本机实跑。

## 为什么需要这个？

Ch 05 只讲了“消息长什么样”，Ch 06 只讲了“PDO/RDO 怎么编码”。真实充电器里，消息本身不会自动变成合同，中间还隔着一层**策略引擎（Policy Engine）**：

- 谁先发 `Source_Capabilities`？Sink 什么时候才能发 `Request`？`Accept` 之后为什么还要 `PS_RDY`？
- 每条消息都要回 `GoodCRC`；如果 `GoodCRC` 丢了，发送方是重发同一条，还是发新消息？重试几次后怎么办？
- Sink 请求 5A 但 PDO 只有 3.25A，Source 应该回 `Reject` 还是 `Wait`？回完 `Reject` 后状态回到哪里？

这些问题不靠背消息名解决，只能靠状态机 + 定时器 + 异常路径。本章用 `pd_core.py` 的教学策略引擎，把正常路径和五种异常路径都跑一遍，并把每条 trace 的 CRC 与 Message ID 对上。

## 先建立直觉

### 一次 65W 固定档握手（正常路径）

```text
Source（DFP / Source）                           Sink（UFP / Sink）
      │                                               │
      │  EVT ATTACH cc=connected vbus=5000mV          │
      │  Source_Capabilities(id=0, objs=5)            │
      ├──────────────────────────────────────────────►│
      │◄─────────────────────── GoodCRC(id=0) ────────┤
      │                                               │ 选 PDO#4 20V/3.25A
      │                                               │ 生成 RDO=0x40051545
      │◄───────────── Request(id=0, RDO=0x40051545) ──┤
      ├─────────────────────── GoodCRC(id=0) ────────►│
      │  Accept(id=1)                                 │
      ├──────────────────────────────────────────────►│
      │◄─────────────────────── GoodCRC(id=1) ────────┤
      │  EVT TRANSITION vbus 5000mV -> 20000mV        │
      │  PS_RDY(id=2)                                 │
      ├──────────────────────────────────────────────►│
      │◄─────────────────────── GoodCRC(id=2) ────────┤
      │  EVT CONTRACT fixed pdo#4 20000mV/3250mA      │
```

注意三层确认不要混：

1. **GoodCRC**：链路层确认“这一帧收到了、CRC 对了”。它不代表对方接受请求。
2. **Accept / Reject**：策略层回答“这个 Request 我收不收”。
3. **PS_RDY**：功率层通知“电压/电流已经到位，可以按新合同取电”。

### 状态机骨架

```text
Source 侧（本课模型）:

SRC_STARTUP
    │ attach() 发出 Source_Capabilities 并收到 GoodCRC
    ▼
SRC_CAPABILITY ──► 收到合法 Request ──► SRC_NEGOTIATE_CAPABILITY
    │                                         │ 发出 Accept
    │ 收到非法 Request：发 Reject，留在原地     ▼
    │                                   SRC_TRANSITION_SUPPLY
    │                                         │ VBUS 到位，发 PS_RDY
    ▼                                         ▼
（仍可再收 Request）                        SRC_READY
                                              │
                    Soft Reset：保合同、Message ID 归零 ──► 仍在 SRC_READY
                    Hard Reset：清合同、VBUS 回 5V ──► SRC_DISABLED ──► 重新 Attach
```

## 核心概念：角色、消息与状态

### Source / Sink / DRP 与 DFP / UFP

| 概念 | 含义 | 本课中的位置 |
|---|---|---|
| Source | 供电方，发 `Source_Capabilities` | `PDSimulator` 的 source 侧 |
| Sink | 受电方，发 `Request` | `request_fixed` / `request_pps` |
| DFP / UFP | 数据角色（Downstream/Upstream Facing Port） | 消息头的 `data_role` 位 |
| DRP | 双角色端口，可在 Source/Sink 间切换 | 真实产品需 CC 上 Rp/Rd 交替；本课固定 Source |
| PR_Swap / DR_Swap | 电源角色/数据角色交换控制消息 | 本课保留常量，未在场景中展开 |

**Power Role 与 Data Role 相互独立**：Source 不一定是 DFP，Sink 也不一定是 UFP；`PR_Swap` 只换电源角色，`DR_Swap` 只换数据角色。DRP 端口在未连接时要在 CC 上周期性切换 Rp/Rd，并用 `tCCDebounce` 防抖；本课为了聚焦策略层，固定为 Source。

### 状态的进入条件与退出动作

| 当前状态 | 触发 | 动作 | 下一状态 |
|---|---|---|---|
| `SRC_STARTUP` | `attach()` | 发 `Source_Capabilities`，等 GoodCRC | `SRC_CAPABILITY` |
| `SRC_CAPABILITY` | Sink 发合法 `Request` | 校验 PDO 类型/范围/电流 | `SRC_NEGOTIATE_CAPABILITY` |
| `SRC_CAPABILITY` | Sink 发非法 `Request` | 记录原因，回 `Reject` | 留在 `SRC_CAPABILITY` |
| `SRC_NEGOTIATE_CAPABILITY` | 准备响应 | 发 `Accept` | `SRC_TRANSITION_SUPPLY` |
| `SRC_TRANSITION_SUPPLY` | Accept 后 | 调整 VBUS（Fixed 用 `TRANSITION`，PPS 用 `PPS ADJUST`） | 发 `PS_RDY` 后 `SRC_READY` |
| `SRC_READY` | Sink 再发 PPS `Request` | 允许在 `SRC_READY` 调压 | `SRC_NEGOTIATE_CAPABILITY` |
| 任意 | Soft Reset | 保合同，双方 Message ID 归零，回 `Accept` | 保持当前合同 |
| 任意 | Hard Reset / 重试耗尽 | 清合同，VBUS 回 5V，双方 ID 归零 | `SRC_DISABLED` |

本课模型里 `request_fixed()` 只允许在 `SRC_CAPABILITY` 调用；`request_pps()` 允许在 `SRC_CAPABILITY` 或 `SRC_READY` 调用，所以 PPS 可以连续调压（9V/3A → 5V/2A）。

### 代码：场景与重试循环

策略模拟的主入口在 `embedded/pd_charger/code/07_policy_engine.py`：

```python
sim = PDSimulator(standard_source_pdos("65w"))
assert sim.attach()                      # 发 Source_Capabilities
r = sim.request_fixed(4, 3250)           # PDO#4 20V/3.25A

sim = PDSimulator(standard_source_pdos("65w"), drop_goodcrc=(2,))
assert sim.attach()
r = sim.request_fixed(4, 3250)           # 第一次 Request 丢 GoodCRC -> 重试成功
```

重试逻辑在 `embedded/pd_charger/code/pd_core.py` 的 `PDSimulator._exchange()`：

```python
for attempt in range(self.max_retries + 1):
    self.tx_index += 1
    idx = self.tx_index
    # 日志行略：打印 id/objs/crc/attempt
    if idx in self.drop_goodcrc:
        self._log("RX", "GoodCRC lost")
        if attempt < self.max_retries:
            self.retries += 1
            continue                      # 重发同一条：id/RDO/CRC 都不变
        self._hard_reset("GoodCRC retry exhausted (lost)")
        return None
    return decoded
```

`max_retries` 默认 2，所以最多发 3 次（attempt 1/2/3）；第 3 次仍失败就 Hard Reset。

## 运行脚本：六个场景

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python embedded/pd_charger/code/07_policy_engine.py
```

实测输出（完整 83 行）：

```text
== 65W -> 20V/3.25A 固定档 ==
ok=True state=SRC_READY contract=fixed pdo#4 20000mV/3250mA tx=4 retries=0 hard_resets=0
  EVT ATTACH cc=connected vbus=5000mV
  SRC->TX Source_Capabilities id=0 objs=5 crc=0xfb73623b attempt=1
  RX GoodCRC id=0
  EVT SINK request fixed pdo#4 20000mV/3250mA rdo=0x40051545
  SNK->TX Request id=0 objs=1 crc=0x3fd6ffb3 attempt=1
  RX GoodCRC id=0
  SRC->TX Accept id=1 objs=0 crc=0x5dfaac6f attempt=1
  RX GoodCRC id=1
  EVT TRANSITION vbus 5000mV -> 20000mV
  SRC->TX PS_RDY id=2 objs=0 crc=0xc9eefd1f attempt=1
  RX GoodCRC id=2
  EVT CONTRACT fixed pdo#4 20000mV/3250mA

== 100W -> PPS 9V/3A -> PPS 5V/2A ==
ok=True state=SRC_READY contract=pps pdo#5 5000mV/2000mA tx=7 retries=0 hard_resets=0
  EVT ATTACH cc=connected vbus=5000mV
  SRC->TX Source_Capabilities id=0 objs=5 crc=0xe12fb402 attempt=1
  RX GoodCRC id=0
  EVT SINK request PPS pdo#5 9000mV/3000mA rdo=0x5003843c
  SNK->TX Request id=0 objs=1 crc=0x9edd7580 attempt=1
  RX GoodCRC id=0
  SRC->TX Accept id=1 objs=0 crc=0x5dfaac6f attempt=1
  RX GoodCRC id=1
  EVT PPS ADJUST vbus -> 9000mV/3000mA
  SRC->TX PS_RDY id=2 objs=0 crc=0xc9eefd1f attempt=1
  RX GoodCRC id=2
  EVT CONTRACT pps pdo#5 9000mV/3000mA
  EVT SINK request PPS pdo#5 5000mV/2000mA rdo=0x5001f428
  SNK->TX Request id=1 objs=1 crc=0x5da1ecfa attempt=1
  RX GoodCRC id=1
  SRC->TX Accept id=3 objs=0 crc=0x5a976876 attempt=1
  RX GoodCRC id=3
  EVT PPS ADJUST vbus -> 5000mV/2000mA
  SRC->TX PS_RDY id=4 objs=0 crc=0xc058b134 attempt=1
  RX GoodCRC id=4
  EVT CONTRACT pps pdo#5 5000mV/2000mA
  first: pps pdo#5 9000mV/3000mA second: pps pdo#5 5000mV/2000mA

== 请求 5A 超过 PDO 3.25A -> Reject ==
ok=False state=SRC_CAPABILITY contract=default pdo#0 5000mV/0mA tx=2 retries=0 hard_resets=0
  EVT ATTACH cc=connected vbus=5000mV
  SRC->TX Source_Capabilities id=0 objs=5 crc=0xfb73623b attempt=1
  RX GoodCRC id=0
  EVT REQUEST pdo#4 5000mA > PDO max 3250mA
  SRC->TX Reject id=1 objs=0 crc=0x12bb3aa8 attempt=1
  RX GoodCRC id=1

== 第一次 Request GoodCRC 丢失 -> 重试成功 ==
ok=True state=SRC_READY contract=fixed pdo#4 20000mV/3250mA tx=5 retries=1 hard_resets=0
  EVT ATTACH cc=connected vbus=5000mV
  SRC->TX Source_Capabilities id=0 objs=5 crc=0xfb73623b attempt=1
  RX GoodCRC id=0
  EVT SINK request fixed pdo#4 20000mV/3250mA rdo=0x40051545
  SNK->TX Request id=0 objs=1 crc=0x3fd6ffb3 attempt=1
  RX GoodCRC lost
  SNK->TX Request id=0 objs=1 crc=0x3fd6ffb3 attempt=2
  RX GoodCRC id=0
  SRC->TX Accept id=1 objs=0 crc=0x5dfaac6f attempt=1
  RX GoodCRC id=1
  EVT TRANSITION vbus 5000mV -> 20000mV
  SRC->TX PS_RDY id=2 objs=0 crc=0xc9eefd1f attempt=1
  RX GoodCRC id=2
  EVT CONTRACT fixed pdo#4 20000mV/3250mA

== 连续三次 GoodCRC 丢失 -> Hard Reset ==
ok=False state=SRC_DISABLED contract=default pdo#0 5000mV/0mA tx=4 retries=2 hard_resets=1
  EVT ATTACH cc=connected vbus=5000mV
  SRC->TX Source_Capabilities id=0 objs=5 crc=0xfb73623b attempt=1
  RX GoodCRC id=0
  EVT SINK request fixed pdo#4 20000mV/3250mA rdo=0x40051545
  SNK->TX Request id=0 objs=1 crc=0x3fd6ffb3 attempt=1
  RX GoodCRC lost
  SNK->TX Request id=0 objs=1 crc=0x3fd6ffb3 attempt=2
  RX GoodCRC lost
  SNK->TX Request id=0 objs=1 crc=0x3fd6ffb3 attempt=3
  RX GoodCRC lost
  EVT HARD_RESET reason=GoodCRC retry exhausted (lost) vbus=5000mV contract=cleared

== Soft Reset ==
ok=True contract_kept=fixed pdo#4 20000mV/3250mA src_msg_id=0 snk_msg_id=0 soft_resets=1
```

### 逐个场景读 trace

1. **65W 固定档**：`Source_Capabilities(id=0)` → `Request(id=0, RDO=0x40051545)` → `Accept(id=1)` → `PS_RDY(id=2)`，最终 `state=SRC_READY`、`tx=4`。四次发送对应：Source_Capabilities、Request、Accept、PS_RDY，GoodCRC 不计入 `tx`。
2. **PPS 调压**：第一次 9V/3A（`rdo=0x5003843c`），第二次 5V/2A（`rdo=0x5001f428`）。第二次不需要重新发 `Source_Capabilities`，直接在 `SRC_READY` 发新的 `Request`；Source 回 `Accept(id=3)` + `PS_RDY(id=4)`，最终 `contract=pps pdo#5 5000mV/2000mA`、`tx=7`。
3. **超流 Reject**：Sink 请求 PDO#4 5A，但 PDO 最大 3.25A；Source 不发 `Accept`，直接发 `Reject(id=1)`，状态留在 `SRC_CAPABILITY`，合同仍是默认 `5000mV/0mA`。
4. **GoodCRC 丢一次**：`Request(id=0, rdo=0x40051545)` 连续发两次，两次 CRC 完全相同（`0x3fd6ffb3`）；第二次拿到 GoodCRC 后继续 `Accept`/`PS_RDY`。`retries=1`、`tx=5`。
5. **连续丢三次**：同一 `Request` 发 3 次（attempt 1/2/3），全部丢；`retries=2`（前两次失败各计一次），第 3 次失败触发 `HARD_RESET`，`hard_resets=1`、`state=SRC_DISABLED`、合同被清成默认。
6. **Soft Reset**：`ok=True`、合同保持 `fixed pdo#4 20000mV/3250mA`，`src_msg_id=0`、`snk_msg_id=0`、`soft_resets=1`。Soft Reset 不是“重启充电”，而是协议层复位。

### 消息 CRC 对照表

| 消息 | 场景 | Message ID | CRC（脚本实测） |
|---|---|---|---|
| `Source_Capabilities`（65W） | 65W / Reject / retry / Hard Reset | 0 | `0xfb73623b` |
| `Source_Capabilities`（100W） | PPS | 0 | `0xe12fb402` |
| `Request` fixed PDO#4 20V/3.25A | 65W / retry / Hard Reset | 0 | `0x3fd6ffb3` |
| `Request` PPS 9V/3A | PPS 第一步 | 0 | `0x9edd7580` |
| `Request` PPS 5V/2A | PPS 第二步 | 1 | `0x5da1ecfa` |
| `Accept` | 65W / PPS 第一步 | 1 | `0x5dfaac6f` |
| `Accept` | PPS 第二步 | 3 | `0x5a976876` |
| `PS_RDY` | 65W / PPS 第一步 | 2 | `0xc9eefd1f` |
| `PS_RDY` | PPS 第二步 | 4 | `0xc058b134` |
| `Reject` | 超流 | 1 | `0x12bb3aa8` |

观察：同样的 `Accept` 在 id=1 时 CRC 是 `0x5dfaac6f`，在 id=3 时是 `0x5a976876`。因为 CRC-32 覆盖整个 Header（含 Message ID）+ 数据对象，所以**消息 ID 变了，CRC 也会变**；反过来，重试同一条消息时 ID、负载、CRC 都不变（请求重试两次都是 `0x3fd6ffb3`）。

## 底层机制：Message ID、重试、定时器与复位

### Message ID 是“每方向、3 位、独立递增”

`pd_core.py` 里有两个独立计数器 `source_msg_id` / `sink_msg_id`，范围 0..7，每次成功发送后 `(id + 1) & 0x7`：

- 65W 场景：Source 依次发 `Source_Capabilities(0)`、`Accept(1)`、`PS_RDY(2)`；Sink 发 `Request(0)`。
- 重试时**不递增**：`Request` 两次都是 `id=0`，这样对端才能识别这是同一条消息的重发。
- Soft Reset 与 Hard Reset 后两边都归零（Soft Reset 输出 `src_msg_id=0 snk_msg_id=0`）。
- 两个方向各自计数：Source 发到 2 时，Sink 的 `Request` 仍然是 0，不共享一个全局计数器。

### GoodCRC 重试与耗尽

`_exchange()` 的规则（`max_retries=2`）：

```text
attempt 1 ──GoodCRC lost──► retries=1 ──► 重发同一帧（同 ID/同负载/同 CRC）
attempt 2 ──GoodCRC lost──► retries=2 ──► 再重发同一帧
attempt 3 ──GoodCRC lost──► 不重发，Hard Reset（retries 不再加）
```

这解释了为什么 `retries=2` 却发了 3 次：`retries` 统计“失败后还继续重试”的次数，最后一次失败直接进入复位，不再算重试。真实 spec 会按 `tSenderResponse` 等定时器与重试计数决定 Hard Reset；认证时需以 spec 和具体 PD 修订版为准。

### 定时器：27ms 是硬约束

`pd_core.py` 的 `PD_TIMING_MS`（数值取自 Chromium EC `include/usb_pd.h` 的常用中间值，范围见 PD 规范）：

| 定时器 | 本课取值 | 作用 | 固件含义 |
|---|---|---|---|
| `tCCDebounce` | 100 ms | CC 连接防抖 | 不能刚检测到电平就发 PD |
| `tSenderResponse` | 27 ms | 发完消息等 GoodCRC/响应的窗口 | 主循环/中断必须在 27ms 内处理 |
| `tPSTransition` | 500 ms | 电源转换时间 | Accept 后到 PS_RDY 的 VBUS 建立窗口 |
| `tSrcTransition` | 25 ms | Source 开始转换前的等待 | 与功率级时序配合 |
| `tSinkWaitCap` | 575 ms | Sink 等 Source_Capabilities 的上限 | 超时要重试/报错 |
| `tHardResetComplete` | 5 ms | Hard Reset 完成等待 | 复位后短窗口内不要发业务消息 |
| `tDiscoverIdentity` | 45 ms | VDM Discover Identity 超时 | 对应 Ch 08 的 e-marker 发现 |
| `tEnterEPR` | 500 ms | 进入 EPR 的等待 | 240W/48V 的 EPR 协商 |
| `tSinkEPRKeepAlive` | 375 ms | EPR 保活周期 | EPR 下 Sink 需周期性保活 |

固件里只要有一个阻塞操作超过 27ms（例如同步 I2C 读一个慢寄存器、长日志、Flash 写），就可能错过 `tSenderResponse`，表现为“对端重发/超时/进入 Hard Reset”。把 PD 任务放在高优先级或把慢操作拆成状态机，是量产固件的常见做法。

### Soft Reset vs Hard Reset

| 维度 | Soft Reset | Hard Reset |
|---|---|---|
| 消息 | `Soft_Reset` 控制消息，对端回 `Accept` | 协议层复位，可带 `Hard_Reset` 控制消息 |
| 合同 | **保持**（本课输出 `contract_kept=fixed pdo#4 20000mV/3250mA`） | **清除**（`contract=default pdo#0 5000mV/0mA`） |
| Message ID | 双方归零 | 双方归零 |
| VBUS | 保持不变 | 回 vSafe5V / 关闭后重建 |
| 状态 | 留在 `SRC_READY`（或对应合同态） | 进入 `SRC_DISABLED` / `SNK_DISCONNECTED` |
| 典型触发 | 协议错误恢复、ID 不同步 | 重试耗尽、无法恢复的协议错误、显式请求 |

补充实测：Soft Reset 在协议层的 trace 是 `SNK->TX Soft_Reset id=0 crc=0xcff4f4f9` → `RX GoodCRC id=0` → `SRC->TX Accept id=0 crc=0xb3f4cd43` → `RX GoodCRC id=0` → `EVT SOFT_RESET done`；它只重置 ID，不动合同。

## 进一步用法：正常路径与失败边界

### 正常：练习 A 的摘要

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python embedded/pd_charger/code/practice_a_pd_sim.py --scenario fixed_20v
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python embedded/pd_charger/code/practice_a_pd_sim.py --scenario pps_charge
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python embedded/pd_charger/code/practice_a_pd_sim.py --scenario get_source_cap
```

```text
SCENARIO fixed_20v              {'ok': True, 'contract': 'fixed pdo#4 20000mV/3250mA', 'voltage_mv': 20000, 'current_ma': 3250, 'final_state': 'SRC_READY', 'tx': 4, 'retries': 0, 'hard_resets': 0, 'soft_resets': 0}
SCENARIO pps_charge             {'ok': True, 'step1': 'pps pdo#5 9000mV/3000mA', 'step2': 'pps pdo#5 5000mV/2000mA', 'voltage_mv': 5000, 'current_ma': 2000, 'tx': 7}
SCENARIO get_source_cap         {'ok': True, 'contract': 'fixed pdo#4 20000mV/3250mA', 'source_cap_frames': 2}
```

`get_source_cap` 的 `source_cap_frames=2` 说明：握手后 Sink 发 `Get_Source_Cap`，Source 会重新发一次 `Source_Capabilities`；如果固件只在 attach 时缓存一次 PDO 表，就可能漏掉重新协商。

### 失败/边界：Reject、重试耗尽、线缆限流

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python embedded/pd_charger/code/practice_a_pd_sim.py --scenario reject_overcurrent
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python embedded/pd_charger/code/practice_a_pd_sim.py --scenario goodcrc_retry
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python embedded/pd_charger/code/practice_a_pd_sim.py --scenario goodcrc_exhaust
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python embedded/pd_charger/code/practice_a_pd_sim.py --scenario cable_3a_limit
```

```text
SCENARIO reject_overcurrent     {'ok': False, 'contract': 'default pdo#0 5000mV/0mA', 'voltage_mv': 5000, 'current_ma': 0, 'final_state': 'SRC_CAPABILITY', 'tx': 2, 'retries': 0, 'hard_resets': 0, 'soft_resets': 0}
SCENARIO goodcrc_retry          {'ok': True, 'contract': 'fixed pdo#4 20000mV/3250mA', 'voltage_mv': 20000, 'current_ma': 3250, 'final_state': 'SRC_READY', 'tx': 5, 'retries': 1, 'hard_resets': 0, 'soft_resets': 0}
SCENARIO goodcrc_exhaust        {'ok': False, 'contract': 'default pdo#0 5000mV/0mA', 'voltage_mv': 5000, 'current_ma': 0, 'final_state': 'SRC_DISABLED', 'tx': 4, 'retries': 2, 'hard_resets': 1, 'soft_resets': 0}
SCENARIO cable_3a_limit         {'ok': True, 'contract': 'fixed pdo#4 20000mV/3000mA', 'voltage_mv': 20000, 'current_ma': 3000, 'final_state': 'SRC_READY', 'tx': 4, 'retries': 0, 'hard_resets': 0, 'soft_resets': 0, 'cable': (20000, 3000), 'cable_limited': True}
```

`cable_3a_limit` 里协议请求的是 5A，但 3A 线缆把实际合同压到 `3000mA`；这说明**策略引擎通过 ≠ 线缆允许**，Ch 08 会把 e-marker 和这条限流规则展开。

### 边界：调用时机、PDO 类型、范围与步进

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python - <<'PY'
import sys; sys.path.insert(0, "embedded/pd_charger/code")
from pd_core import PDSimulator, standard_source_pdos
for label, fn in [
    ("fixed on PPS index", lambda s: s.request_fixed(5, 3000)),
    ("pps 22V out of range", lambda s: s.request_pps(5, 22000, 3000)),
    ("pps 9002mV step", lambda s: s.request_pps(5, 9002, 3000)),
]:
    s = PDSimulator(standard_source_pdos("100w")); s.attach()
    r = fn(s)
    print(f"-- {label}: ok={r.ok} state={r.final_state}")
    for line in r.trace[-2:]:
        print("  " + line)
s = PDSimulator(standard_source_pdos("65w"))
try:
    s.request_fixed(4, 3250)
except Exception as e:
    print("-- before attach:", type(e).__name__, str(e))
PY
```

```text
-- fixed on PPS index: ok=False state=SRC_CAPABILITY
  SRC->TX Reject id=1 objs=0 crc=0x12bb3aa8 attempt=1
  RX GoodCRC id=1
-- pps 22V out of range: ok=False state=SRC_CAPABILITY
  SRC->TX Reject id=1 objs=0 crc=0x12bb3aa8 attempt=1
  RX GoodCRC id=1
-- pps 9002mV step: ok=False state=SRC_CAPABILITY
  SRC->TX Reject id=1 objs=0 crc=0x12bb3aa8 attempt=1
  RX GoodCRC id=1
-- before attach: RuntimeError request_fixed before attach/without Source_Capabilities
```

边界行为要点：

- 未 `attach()` 就 `request_fixed()` 直接抛 `RuntimeError`，不会进入状态机。
- 选错 PDO 类型（Fixed 请求打到 PPS 索引）、PPS 电压越界、PPS 步进不合法，都会回 `Reject(id=1)` 并留在 `SRC_CAPABILITY`；三条 Reject 的 CRC 都是 `0x12bb3aa8`，因为 Header（含 id=1）与 0 个数据对象完全相同。
- `Soft Reset` 后合同保持；`Hard Reset` 后合同清零、状态 `SRC_DISABLED`，需要重新 attach 再走一遍。

## 对比取舍表

### 消息/响应的语义

| 名称 | 层次 | 是不是业务确认 | 合同影响 | 典型场景 |
|---|---|---|---|---|
| `GoodCRC` | 链路层 | 否 | 无 | 每帧都要回 |
| `Accept` | 策略层 | 是（接受） | 准备切换 | Request 合法 |
| `Reject` | 策略层 | 是（拒绝） | 不变 | 超流/越界/类型错 |
| `Wait` | 策略层 | 否（稍后） | 不变 | Source 暂时忙 |
| `PS_RDY` | 策略/功率层 | 是（到位） | 新合同生效 | VBUS/电流到位后 |
| `Soft Reset` | 策略层 | 对端回 Accept | 保持 | 协议恢复 |
| `Hard Reset` | 策略层 | 复位 | 清除 | 重试耗尽/不可恢复 |

## 踩雷集锦

1. **把 GoodCRC 当成 Accept**：GoodCRC 只证明“帧收到了”，Sink 收到 Request 的 GoodCRC 不代表 Source 同意；必须等 `Accept`/`Reject`。
2. **Accept 后立刻按新电压取电**：必须等 `PS_RDY`；`Accept` 到 `PS_RDY` 之间要经历 `tPSTransition`（500ms 量级），Sink 提前拉载会触发 UVP/OCP。
3. **Message ID 全局共享或重试时递增**：每个方向独立 3 位计数；重试必须保持同一 ID/负载/CRC，否则对端会当成新消息。
4. **27ms 内没响应**：主循环里做长 I2C/Flash 操作会错过 `tSenderResponse`；PD 任务要能抢占或拆成非阻塞状态机。

## 进阶

- **对照真实状态机**：Chromium EC `include/usb_pd.h` 与 Linux Type-C/TCPM 文档中的 `SRC_*`/`SNK_*` 状态枚举、`tSenderResponse` 等定时器；把本课模型的状态名映射过去，注意真实实现多了 `SRC_DISCOVERY`、`SRC_SEND_CAPABILITIES`、`SNK_DISCOVERY`、`SNK_DEBOUNCED` 等。
- **固件落地**：把 `_exchange` 的同步循环改造成事件驱动：定时器 + 重试计数 + 状态表；再配合 Ch 16–18 的 SysTick、中断、I2C/TCPC 与看门狗。

## 动手练习

1. 把 `PDSimulator(..., max_retries=2)` 改成 `max_retries=4`，重跑 `drop_goodcrc=(2,3,4)`，观察 Hard Reset 是否还会在第 3 次发生，以及 `retries` 如何变化。
2. 打开 `07_policy_engine.py`，把 `drop_goodcrc=(2, 3, 4)` 改成 `bad_crc=(2,)`，运行并对比输出：`_exchange` 的 CRC 错误路径与 GoodCRC 丢失路径有什么相同/不同？

## 重点整理

- 一次固定档握手：`Source_Capabilities → Request → Accept → PS_RDY`，每帧都有 `GoodCRC`；`Accept` 不是结束，`PS_RDY` 才表示功率到位。
- Source/Sink 是电源角色，DFP/UFP 是数据角色，DRP 可在运行时切换；本课固定 Source，真实产品要处理角色交换。
- Message ID 每方向独立、3 位、0..7；重试不递增；Soft/Hard Reset 归零。
- `max_retries=2` 表示最多 3 次发送；最后一次失败触发 Hard Reset，`retries` 只统计继续重试的次数。
- Soft Reset 保合同、只清协议状态；Hard Reset 清合同、回安全 VBUS；Reject 留在 `SRC_CAPABILITY`。
- 定时器是硬约束：`tSenderResponse` 27ms、`tPSTransition` 500ms、`tCCDebounce` 100ms、`tSinkWaitCap` 575ms 等。

## 自我检核

- [ ] 能画出 Attach → Source_Cap → Request → Accept → PS_RDY 的时序，并标出每条 GoodCRC
- [ ] 能区分 GoodCRC、Accept/Reject、PS_RDY 三层语义
- [ ] 能说出 Soft Reset 与 Hard Reset 在合同、VBUS、Message ID、状态上的差异
- [ ] 能运行 `07_policy_engine.py` 并解释六个场景的输出与 CRC

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF
  - **读哪里**：Policy Engine 章节的 Source/Sink 状态机、消息时序、重试与复位规则；Appendix 的定时器表。
  - **学什么**：`SRC_*`/`SNK_*` 状态、`Accept/Reject/Wait/PS_RDY` 的规范语义、`tSenderResponse`/`tPSTransition` 的合法范围。
  - **关联**：本章状态名与时序来自 spec 的教学简化；做认证前按具体修订版核对。
- **[Chromium EC `include/usb_pd.h`](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/include/usb_pd.h)** — Chromium OS EC
  - **读哪里**：状态机枚举、定时器常量、`PD_*` 控制消息宏、策略引擎头文件与对应 `.c` 实现。
  - **学什么**：量产固件如何把状态机、定时器和重试组织成可测试的代码。
  - **关联**：本课的 `PD_TIMING_MS` 与消息常量直接对照这里；可继续读 `common/usb_pd_protocol.c`。
- **[Linux `include/linux/usb/pd.h`](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/usb/pd.h)** — Linux 内核
  - **读哪里**：PD 消息类型、`RDO_*`/`PDO_*` 宏、控制消息常量与 `pd.h` 的协议结构定义。
  - **学什么**：内核如何用 C 结构/宏表达 PD 消息和请求，便于与 `pd_core.py` 对照。
  - **关联**：本章的 Message ID、控制消息类型和 CRC 计算可与内核实现逐条比对。

> 下一章进入线缆与 VDM：e-marker 在 SOP' 上怎么被发现、5A/EPR 线缆有什么要求、VDM header 如何编码 Discover Identity/SVIDs/Modes/Enter Mode，以及 Alt Mode 的 PD 侧边界在哪里。

→ [Ch 08 线缆 e-marker、VDM 与 Alt Mode](./08-cable-emarker-altmode.md)
