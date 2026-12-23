# Ch 18 — TCPC 与 I2C：FUSB302 风格寄存器模型与错误恢复

> **目标**：理解 MCU（TCPM/Policy Engine）如何通过 I2C 控制独立 TCPC：7-bit 地址、寄存器读写、CC 附着状态译码、TX/RX FIFO、GoodCRC 中断、Request 解码、NACK/超时重试、总线恢复、GoodCRC 丢失重试与重试耗尽后的 hard reset 边界。

> **环境**：Linux x86_64，`python3`（标准库）重跑本章脚本；`practice_c_firmware` 的裸机固件另用内存 MMIO mock，不与本章 I2C 寄存器模型混用。完整脚本 [`code/18_i2c_tcpc.py`](./code/18_i2c_tcpc.py) 依赖 [`code/pd_core.py`](./code/pd_core.py)，输出已在本机重跑并与 `.scratch/pd_samples/group2.txt` 一致。**本章是教学寄存器模型，不是 FUSB302B/TCPCI 的逐位 datasheet 复刻**；真实驱动必须对照芯片 datasheet、Linux TCPM/Chromium EC 实现并用逻辑分析仪/示波器做 guided 实测。

## 为什么需要这个？

MCU 可以直接用集成 UCPD 外设，也可以把 CC 模拟前端和 BMC PHY 交给独立 TCPC（如 FUSB302B 风格芯片），自己通过 I2C 跑 TCPM/策略引擎。后一种架构在充电器、扩展坞和 Linux 设备里很常见，因为它把模拟/实时 PD 物理层从 MCU 分离出来，但代价是：

- MCU 必须正确处理 I2C 地址、寄存器读写、FIFO 和中断状态；
- `GoodCRC` 由 TCPC/PHY 自动回，但 MCU 仍要在中断后读 FIFO、推进状态机；
- I2C NACK、总线卡死、2ms 超时、GoodCRC 丢失、重试耗尽都可能发生；
- 一次“读不到 DEVICE_ID”可能是硬件没上电、地址错、总线被 SDA 拉死，也可能是 TCPC 处于复位；
- 真实 FUSB302B 和 TCPCI 的寄存器偏移/位域与教学模型不同，照抄教学代码上板会直接读错寄存器。

Ch 03 讲了 CC 电压和方向，Ch 05 讲了 Header/MessageID/GoodCRC，本章把它们落到“寄存器 + I2C + 错误恢复”的固件接口上。Ch 19 再抽象成协议栈分层。

## 先建立直觉

先看角色分工：MCU 不是直接驱动 CC 引脚，而是通过 I2C 读写 TCPC 寄存器/FIFO。

```text
┌──────────────────────┐        I2C 400kHz        ┌──────────────────────────┐
│ MCU / TCPM           │  SDA/SCL, 7-bit 0x22     │ TCPC（FUSB302 风格）     │
│  Policy Engine       │ <======================> │  CC 比较器 / BMC PHY     │
│  PDO/RDO 编解码      │  寄存器 / TX/RX FIFO     │  GoodCRC 自动生成/校验   │
│  VBUS/电流控制       │  中断/状态               │  CC1/CC2 / VCONN / VBUS  │
└──────────────────────┘                          └────────────┬─────────────┘
                                                               │ CC1/CC2
                                                               ▼
                                                     Sink / 线缆 e-marker
```

TX 路径：MCU 把 PD 帧写进 TX FIFO，触发发送；TCPC 在 CC 上发 BMC 帧，对端回 GoodCRC，TCPC 给 MCU 置 `GOODCRC` 中断。

```text
MCU: write FIFOS(header + objects + CRC) -> trigger
TCPC: BMC encode -> CC1/CC2 -> peer
peer: GoodCRC 回执 -> TCPC 校验 -> INTERRUPT.GOODCRC=1
                                     │
MCU: read INTERRUPT -> 确认链路层送达 -> 继续等业务层 Accept/Reject/PS_RDY
```

RX 路径：对端发来 Request，TCPC 自动回 GoodCRC 并把帧放进 RX FIFO；MCU 读 `INTERRUPT.RX`、取 FIFO token/长度、读完整帧并校验 CRC。

```text
peer Request -> TCPC 自动回 GoodCRC -> RX FIFO(token, len, frame) -> INTERRUPT.RX=1
                                                                          │
MCU: read INTERRUPT -> read FIFOS token/len -> read frame -> CRC/decode -> handle_request()
```

错误路径：I2C 访问失败先重试；重试耗尽做总线恢复（9 SCL + STOP、RESET、verify DEVICE_ID）；TX 没收到 GoodCRC 则用同一个 MessageID 重发，重试耗尽进入 hard reset/TCPC recover。

```text
I2C NACK ---------> retry 1..3 -> 成功则继续；仍失败 -> 总线恢复
I2C timeout ------> 每次 2000us > 1000us -> 3 次失败 -> 9 SCL + STOP + RESET
TX no GoodCRC ----> 重发同一 msg_id（attempt=1,2）-> 仍无 -> hard reset + recover
```

## 核心概念：运行脚本看真实输出

完整脚本：`embedded/pd_charger/code/18_i2c_tcpc.py`。运行命令：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/18_i2c_tcpc.py
```

实测输出（完整，已与 `.scratch/pd_samples/group2.txt` 比对）：

```text
== 1. I2C 地址与寄存器访问 ==
addr7=0x22 write=0x44 read=0x45; 2B@400kHz 约 50.0us
DEVICE_ID=0x81 (期望 0x81)

== 2. CC 附着与状态译码 ==
INTERRUPT=0x31 -> ATTACH|CC_CHANGE|VBUS_OK
STATUS0=0xE0 VBUSOK=True BC_LVL=3->3000mA; STATUS1=0x01 orientation=CC1

== 3. TX Source_Capabilities 与 GoodCRC ==
[TX] Source_Capabilities(5 PDO) attempt=1 GoodCRC ok
INTERRUPT=0x02 -> GOODCRC (GoodCRC 由 TCPC 自动回)

== 4. RX Request 与 FIFO 解析 ==
INTERRUPT=0x04 -> RX
FIFO token=0xE0 len=10 crc=0x3FD6FFB3
decoded: SOP Request rev=2 id=0 objs=1 pdo_index=4 op_current=3250mA

== 5. 错误恢复：NACK / 超时 / GoodCRC 丢失 ==
  [I2C] try 1/3 FAIL: I2C NACK
  [I2C] try 2/3 FAIL: I2C NACK
NACK 注入重试成功: STATUS0=0xE0 (recoveries=0)
  [I2C] try 1/3 FAIL: I2C timeout 2000us > 1000us
  [I2C] try 2/3 FAIL: I2C timeout 2000us > 1000us
  [I2C] try 3/3 FAIL: I2C timeout 2000us > 1000us
  [RECOVER] 9 SCL clocks + STOP -> RESET=0x01 -> verify DEVICE_ID
  [RECOVER] DEVICE_ID=0x81 ok, CC re-read
超时后总线恢复成功: STATUS0=0xE0 (recoveries=1)
[TX] Source_Capabilities(retry) attempt=1: no GoodCRC (timeout 310us)
[TX] Source_Capabilities(retry) attempt=2 GoodCRC ok
GoodCRC 丢 1 次 -> attempt=2；重试期间 msg_id 保持不变
[TX] Source_Capabilities(fail) attempt=1: no GoodCRC (timeout 310us)
[TX] Source_Capabilities(fail) attempt=2: no GoodCRC (timeout 310us)
[TX] Source_Capabilities(fail) retries exhausted -> PD hard reset / TCPC recover
  [RECOVER] 9 SCL clocks + STOP -> RESET=0x01 -> verify DEVICE_ID
  [RECOVER] DEVICE_ID=0x81 ok, CC re-read
重试耗尽 -> hard_resets=1, recoveries=2

== 6. 统计 ==
i2c_txns=26 i2c_time=4338us errors=5 tx_frames=5 goodcrc=2 drops=3 tx_errors=0 resets=2
边界：不模拟 BMC 波形、GoodCRC 的 30us 硬实时要求与模拟前端；真实驱动还需处理 FIFO 溢出、VBUS 检测与 TCPC alert。
```

### 1. I2C 地址与寄存器模型

7-bit 地址 `0x22` 左移一位得到写地址 `0x44`，再加读位得到 `0x45`。I2C 计时模型是每个字节 9 个时钟（8 数据 + 1 ACK），再加起止开销：

```text
2 字节 @400kHz: (2 × 9 + 2) / 400kHz = 20/400k = 50.0us
```

脚本里的寄存器表是**教学自定义**，为了叙事紧凑把常用寄存器放在低地址：

| 模型偏移 | 名称 | 模型语义 | 复位/默认 |
|---:|---|---|---|
| `0x00` | `DEVICE_ID` | 只读芯片 ID | `0x81` |
| `0x01` | `SWITCHES0` | CC/VCONN 开关 | `0x00` |
| `0x09` | `POWER` | 电源模式 | `0x07` |
| `0x0A` | `RESET` | 写即复位 | `0x00` |
| `0x13` | `STATUS0` | VBUSOK + BC_LVL | `0x00` |
| `0x14` | `STATUS1` | 方向/CC 状态 | `0x00` |
| `0x15` | `INTERRUPT` | 事件位，读清 | `0x00` |
| `0x16` | `FIFOS` | TX 写/RX 读 FIFO | — |

`INTERRUPT` 的模型位定义：

| bit | 名称 | 值 | 含义 |
|---:|---|---:|---|
| 0 | `ATTACH` | `0x01` | 检测到 Sink/附件附着 |
| 1 | `GOODCRC` | `0x02` | 发送帧收到 GoodCRC |
| 2 | `RX` | `0x04` | RX FIFO 有新帧 |
| 3 | `TX_ERR` | `0x08` | CRC 错或发送失败 |
| 4 | `CC_CHANGE` | `0x10` | CC 电平/方向变化 |
| 5 | `VBUS_OK` | `0x20` | VBUS 在有效范围 |

注意：模型里读 `INTERRUPT` 会**清零**（`regs[REG_INTERRUPT] = 0`），这是“读清”语义；真实芯片可能是 read-clear、write-1-clear 或需要写 `Mask`，必须按 datasheet 做。不要把“读一次状态”当成无副作用的普通过程。

### 2. CC 附着与状态译码

脚本调用 `dev.attach(1688, 5000)`：CC1=1688mV、CC2=5000mV。模型规则：

```text
low1 = cc1 < 3000mV; low2 = cc2 < 3000mV
orientation = CC1 if low1 and not low2
            = CC2 if low2 and not low1
            = BOTH if low1 and low2
            = NONE otherwise
BC_LVL = 3 if v > 1230mV, 2 if >660, 1 if >200, else 0
BC_LVL -> {0: 0mA, 1: 900mA, 2: 1500mA, 3: 3000mA}
```

因此 `CC1=1688mV` 得到 `BC_LVL=3 -> 3000mA`、`orientation=CC1`，同时置 `ATTACH|CC_CHANGE|VBUS_OK = 0x31`：

```text
INTERRUPT=0x31 -> ATTACH|CC_CHANGE|VBUS_OK
STATUS0=0xE0 VBUSOK=True BC_LVL=3->3000mA
STATUS1=0x01 orientation=CC1
```

位域：模型 `STATUS0` 的 bit7 是 `VBUSOK`，bits6:5 是 `BC_LVL`（`0x80 | 3<<5 = 0xE0`）；`STATUS1` bits1:0 是方向。`CC1=1688mV` 来自 Ch 03 的 10kΩ Rp / 5.1kΩ Rd 分压，真实 Type-C 有阈值窗口、容差、去抖和 CC 压降，不能只拿 1688mV 一个点硬判 3A。

### 3. TX Source_Capabilities 与 GoodCRC

脚本构造 65W 的 5 个 PDO：5V/3A、9V/3A、15V/3A、20V/3.25A、PPS 3.3–21V/3A，编码成 `Source_Capabilities` 数据消息：

```text
frame = header(2B) + 5 × PDO(4B) + CRC-32(4B) = 26B
```

TCPC 的 `_tx()` 先检查长度和 CRC，再发送并等待 GoodCRC。实测：

```text
[TX] Source_Capabilities(5 PDO) attempt=1 GoodCRC ok
INTERRUPT=0x02 -> GOODCRC (GoodCRC 由 TCPC 自动回)
```

这里必须区分两件事：

- **GoodCRC** 是链路层回执：“这帧收到了，CRC 对，MessageID 对得上”；它不代表 Sink 接受 20V 合同；
- **Accept/Reject** 是业务层答复；**PS_RDY** 是电源调到目标后的完成通知。

TCPC 收到对端消息时也会自动回 GoodCRC；MCU 看到的是 `INTERRUPT=0x02`，而不是自己发了一条 `GoodCRC` 控制消息。真实系统中这个回执由 PHY 在很紧的窗口内完成；本章脚本用 310µs 作为 MCU 等待超时，并明确不模拟 BMC 波形与更紧的 30µs 级硬实时回执窗口。**保持链路层回执和业务层决策分离**，是后面写协议栈的第一原则。

### 4. RX Request 与 FIFO 解析

Sink 发来一个 Fixed RDO：PDO #4（20V/3.25A），操作电流 3250mA。`encode_rdo_fixed(4, 3250, 3250)` 的位域：

| 位 | 字段 | 值 | 计算 |
|---|---|---:|---|
| 30:28 | PDO index | 4 | `4 << 28 = 0x40000000` |
| 19:10 | Op current | 325 | `325 × 10mA = 3250mA` |
| 9:0 | Max current | 325 | `325 × 10mA = 3250mA` |
| 31、27:20 | 保留/flags | 0 | 本帧未置位 |

所以 RDO=`0x40051545`。整帧是 2B Header + 4B RDO + 4B CRC = **10 字节**。脚本从 FIFO 读到 token 和长度，再读 10 字节并解码：

```text
INTERRUPT=0x04 -> RX
FIFO token=0xE0 len=10 crc=0x3FD6FFB3
decoded: SOP Request rev=2 id=0 objs=1 pdo_index=4 op_current=3250mA
```

FIFO 内存布局（模型）：

```text
read FIFOS(2) -> [token=0xE0][len=10]
read FIFOS(10) -> [header 2B][RDO 4B][CRC 4B]
                   ^ 0x1082  ^ 0x40051545  ^ 0x3FD6FFB3 (小端 B3 FF D6 3F)
```

`PDMessage.decode()` 会校验 CRC、对象数量和尾部多余字节；CRC 或长度不对就应丢帧并记错误。注意 `token=0xE0` 是教学 token，真实 FUSB302B/TCPCI 的 FIFO token 包含 SOP/SOP'/SOP''、消息类型、翻转位和长度编码，不能直接套用。

### 5. 错误恢复：NACK、超时、GoodCRC 丢失

`TcpcHost` 把 I2C 错误和 PD 链路错误分开处理：

```text
I2C 访问（NACK/timeout）：重试 3 次；仍失败 -> recover() -> 9 SCL + STOP + RESET
TX 等待 GoodCRC：重发 2 次（同 msg_id）；仍失败 -> hard_resets++ + recover()
```

**NACK 注入**：`nack_left=2`，前两次 `read_reg(STATUS0)` 抛 `OSError`，第三次成功；因为最终成功，不触发总线恢复，`recoveries=0`，读回 `STATUS0=0xE0`。

```text
  [I2C] try 1/3 FAIL: I2C NACK
  [I2C] try 2/3 FAIL: I2C NACK
NACK 注入重试成功: STATUS0=0xE0 (recoveries=0)
```

**2000µs 超时**：`stall_us=2000 > timeout_us=1000`，三次 I2C 访问都超时；重试耗尽后执行总线恢复：

```text
  [I2C] try 3/3 FAIL: I2C timeout 2000us > 1000us
  [RECOVER] 9 SCL clocks + STOP -> RESET=0x01 -> verify DEVICE_ID
  [RECOVER] DEVICE_ID=0x81 ok, CC re-read
超时后总线恢复成功: STATUS0=0xE0 (recoveries=1)
```

“9 SCL clocks + STOP”是 I2C 总线恢复的标准动作：从设备可能把 SDA 拉低不放，主设备发最多 9 个 SCL 脉冲让从设备完成当前字节并释放，再发 STOP；然后写 TCPC `RESET`，重新读 `DEVICE_ID` 确认芯片在线，重新配置电源/开关/中断掩码并重读 CC 状态。模型里的 `RESET=0x01` 是抽象复位命令，真实芯片可能是 bit0 软复位，且恢复后要重新写 `POWER`、`SWITCHES0`、中断掩码和 FIFO 清空。

**GoodCRC 丢失一次**：`drop_goodcrc=1`。attempt 1 写入帧后 TCPC 不置 `GOODCRC`；attempt 2 使用**同一帧、同一 msg_id** 重发成功：

```text
[TX] Source_Capabilities(retry) attempt=1: no GoodCRC (timeout 310us)
[TX] Source_Capabilities(retry) attempt=2 GoodCRC ok
GoodCRC 丢 1 次 -> attempt=2；重试期间 msg_id 保持不变
```

重试必须保持 MessageID 不变：接收端用 MessageID 识别重传；如果每次重试都递增，接收端会把它当成新消息，去重和状态机都会乱。只有成功收到 GoodCRC 后，发送方的 MessageID 才在下次新消息时递增。

**重试耗尽**：`drop_goodcrc=5`，`tx_retries=2`，两次 attempt 都无 GoodCRC；进入 hard reset/TCPC recover：

```text
[TX] Source_Capabilities(fail) attempt=1: no GoodCRC (timeout 310us)
[TX] Source_Capabilities(fail) attempt=2: no GoodCRC (timeout 310us)
[TX] Source_Capabilities(fail) retries exhausted -> PD hard reset / TCPC recover
[RECOVER] 9 SCL clocks + STOP -> RESET=0x01 -> verify DEVICE_ID
[RECOVER] DEVICE_ID=0x81 ok, CC re-read
重试耗尽 -> hard_resets=1, recoveries=2
```

这里的边界要说清：教学模型只是记录“重试耗尽 -> hard reset / TCPC recover”的语义并调用 TCPC 恢复，**没有真的发 PD Hard Reset 控制消息、没有拉低 VBUS 放电、也没有模拟 tHardReset 时序**。真实固件必须按 PD 规范执行 Hard Reset：停发、进入安全态、关/放 VBUS、复位协议、重新 attach，并把结果记入故障日志。

最终统计：

```text
i2c_txns=26 i2c_time=4338us errors=5 tx_frames=5 goodcrc=2 drops=3 tx_errors=0 resets=2
```

数字能对上：`errors=5` = 2 次 NACK + 3 次超时；`tx_frames=5` = 首次 1 + 重试成功 2 + 耗尽 2；`goodcrc=2` = 首次 + 重试成功；`drops=3` = 丢 1 次 + 丢 2 次；`resets=2` = 超时恢复 + 重试耗尽恢复。

## 底层机制：I2C 时序、位域与内存

### 1. I2C 读写帧

```text
写寄存器:
START | 0x44 (0x22<<1 | W) | ACK | REG | ACK | VALUE | ACK | STOP
读寄存器:
START | 0x44 | ACK | REG | ACK | REPEATED_START | 0x45 (R) | ACK | VALUE | NACK | STOP
```

模型把读抽象成 `access(1+n)`：1 字节寄存器地址 + n 字节数据。真实 I2C 需要检查每个 ACK、支持重复起始（repeated start）、处理时钟延展（clock stretching）和 NACK；400kHz 下 2 字节约 50µs，100kHz 下约 200µs。I2C 时间会直接影响 PD 响应预算，所以不要把“读几个寄存器”当零成本。

### 2. 关键位域与状态

| 寄存器/位 | 宽度 | 模型含义 | 备注 |
|---|---:|---|---|
| `STATUS0[7]` | 1 | `VBUSOK` | 1=VBUS 在有效窗口 |
| `STATUS0[6:5]` | 2 | `BC_LVL` | 0/1/2/3 -> 0/900/1500/3000mA |
| `STATUS1[1:0]` | 2 | `orientation` | 0=NONE,1=CC1,2=CC2,3=BOTH |
| `INTERRUPT[0]` | 1 | `ATTACH` | 附着 |
| `INTERRUPT[1]` | 1 | `GOODCRC` | TX 收到 GoodCRC |
| `INTERRUPT[2]` | 1 | `RX` | RX FIFO 有帧 |
| `INTERRUPT[3]` | 1 | `TX_ERR` | 发送/CRC 错 |
| `INTERRUPT[4]` | 1 | `CC_CHANGE` | CC 变化 |
| `INTERRUPT[5]` | 1 | `VBUS_OK` | VBUS 有效 |
| RDO[30:28] | 3 | PDO index | Fixed/Battery RDO |
| RDO[19:10] | 10 | Op current | ×10mA |
| RDO[9:0] | 10 | Max current | ×10mA |

真实 FUSB302B 的寄存器偏移和位域不同。例如 datasheet 中 `DEVICE_ID` 在 `0x01`、`STATUS0` 在 `0x40`、`STATUS1` 在 `0x41`、`Interrupt` 在 `0x42`、`FIFOs` 在 `0x43`；真实 `STATUS0` 的 `BC_LVL` 在 bits1:0 而不是 bits6:5，`STATUS1` 主要表示 RX/TX FIFO 与 OCP/OVRTEMP，不直接等于本模型的 orientation。**教学模型可以帮你理解流程，但上板前必须逐位对照 datasheet。**

### 3. 定时器与状态机边界

| 参数 | 模型值 | 含义/真实边界 |
|---|---:|---|
| I2C 频率 | 400kHz | 2 字节约 50µs；100kHz 会慢 4 倍 |
| I2C 超时 | 1000µs | `stall_us=2000` 触发超时；真实超时要覆盖 clock stretch |
| I2C 重试 | 3 次 | 每次 NACK/超时都计数；耗尽后恢复总线 |
| GoodCRC 等待 | 310µs | 模型超时；真实 tGoodCRC 按规范版本/PHY |
| GoodCRC 硬实时窗口 | 30µs（教学口径） | 模型不模拟 BMC；真实 PHY/TCPC 要在窗口内回执 |
| TX 重试 | 2 次 | 同一 msg_id；耗尽后 hard reset/TCPC recover |
| FIFO 帧长 | `len` 字节 | Request 10B = 2B Header + 4B RDO + 4B CRC |

这些定时器不是孤立常数：I2C 读 FIFO 的时间、TCPC 中断响应、MCU 策略处理、PD 状态机超时共同占用响应预算。比如 100kHz I2C 读 10B FIFO 本身就要约 1ms，加上重试和调度，可能挤压 `tSenderResponse`。所以要把 I2C 事务时间计入最坏路径，而不是只算 CPU 指令。

## 进一步用法：正常与失败/边界

### 正常初始化/握手顺序

1. 上电复位后等 TCPC 电源稳定，读 `DEVICE_ID`；失败则重试/总线恢复，仍失败进入安全态；
2. 配置 `POWER`、CC 开关/VCONN、中断掩码；清 RX FIFO 和 pending 中断；
3. 轮询/中断等待 `ATTACH|CC_CHANGE|VBUS_OK`，读 `STATUS0/1` 确认 VBUSOK、BC_LVL、方向；
4. 发送 `Source_Capabilities`，等 `GOODCRC` 中断；链路层成功不等于合同成功；
5. 等 `RX` 中断，读 FIFO token/长度，读整帧并校验 CRC，解码 `Request`；
6. 校验 PDO 索引、电压/电流和线缆能力；合法则回 `Accept`，调 VBUS/限流，稳定后发 `PS_RDY`；
7. 处理 `CC_CHANGE`/拔出/OVP/OCP/OTP：关 VBUS 或进入安全态，再重新 attach。

### 失败/边界清单

- **NACK 连续 3 次 / 2000µs 超时**：先查地址/上拉/供电和 SDA 是否被拉死；按 9 SCL+STOP 恢复、复位 TCPC、验证 `DEVICE_ID`、重读 CC，并记录 `recoveries`。
- **GoodCRC 丢失**：同 msg_id 重发，默认 2 次；如果对端一直不回，按规范 hard reset，不要无限重试把状态机卡死。
- **业务失败 / FIFO 异常**：`Reject` 或超时不发 `Request` 属策略/兼容问题；`len` 超限、token 异常或 CRC 错则丢弃并清 FIFO，置错误计数，必要时复位 TCPC。
- **VBUS 不在窗口**：`VBUSOK=0` 时要关功率级/进入安全态，不能仅凭 CC attach 就发 `Source_Capabilities`。
- **真实芯片差异**：FUSB302B 是 vendor-specific 寄存器，TCPCI 是标准化寄存器接口；Linux TCPM/Chromium EC 会做 quirk 和状态转换，不能把教学模型寄存器表直接复制到产品驱动。

## 对比与取舍表

| 方案 | 优点 | 代价/边界 |
|---|---|---|
| MCU 集成 UCPD | BOM 低、少一颗 I2C 器件、时序可控 | 绑定 MCU 选型；模拟前端/认证经验依厂商 |
| 独立 TCPC（FUSB302B 风格） | 把 CC/BMC/GoodCRC 交给专用芯片；MCU 可替换 | 增加 I2C 事务、FIFO/中断/恢复复杂度与 BOM |
| TCPCI 标准接口 | 寄存器语义标准化，Linux TCPM 易复用 | 仍需处理 vendor quirk、alert、时序和固件版本差异 |
| 轮询 TCPC | 实现简单、无中断配置 | 响应慢、占 CPU；可能错过事件/增加延迟 |
| 中断 + deferred 处理 | 响应快、ISR 短 | 要防丢中断、读清状态、处理并发与优先级 |
| I2C 400kHz | 50µs/2B，PD 响应预算友好 | 走线/上拉/EMI 要求高，长线易出错 |
| I2C 100kHz | 容错好、布线简单 | 事务慢 4 倍，重试/恢复会吃满定时预算 |
| 教学寄存器模型 | 流程清晰、可复现实验 | 偏移/位域与真实 FUSB302B/TCPCI 不同，不能直接上板 |

## 踩雷集锦

1. **错误直觉**：“脚本里的 `0x00/0x13/0x15` 就是 FUSB302B 寄存器地址，照着写驱动就行。”  
   **正确认识**：这是教学模型。真实 FUSB302B 的 `DEVICE_ID` 在 `0x01`、`STATUS0` 在 `0x40`、`FIFOs` 在 `0x43`，位域也不同；必须对照 datasheet 与 Linux/Chromium EC 驱动。
2. **错误直觉**：“收到 GoodCRC 就说明 Sink 接受 Request 了。”  
   **正确认识**：GoodCRC 只是链路层收货回执；业务接受看 `Accept`，电源完成看 `PS_RDY`。把 GoodCRC 当 Accept 会提前调压/误判合同。
3. **错误直觉**：“GoodCRC 丢了，重发时把 MessageID 加 1，算是新消息。”  
   **正确认识**：重传必须保持同一 MessageID；换号会让接收端当成新消息，破坏去重与重传语义。只有收到 GoodCRC 后，下一条新消息才递增 MessageID。
4. **错误直觉**：“读 `INTERRUPT` 只是查询，读多少次都没关系。”  
   **正确认识**：模型是读清；真实芯片可能是 read-clear 或 W1C。若 ISR 和主循环都读，可能把事件清掉后没人处理；要固定一个消费者，读后立即保存/分发。
5. **错误直觉**：“NACK 重试三次失败，再重试几次就行了。”  
   **正确认识**：持续 NACK/超时说明总线或从设备异常；应先做 9 SCL+STOP 恢复、复位 TCPC、验证 `DEVICE_ID`、重配电源/开关/CC，再回到业务，不要无限重试。
6. **错误直觉**：“重试耗尽就只发一个 Hard Reset，VBUS 不用管。”  
   **正确认识**：真实 Hard Reset 要进入安全态、关/放 VBUS、复位协议并重新 attach；模型只抽象了“hard_reset+recover”的计数，不能当成完整硬件流程。
7. **错误直觉**：“FIFO 读出来 10 字节，前两字节就是 Header。”  
   **正确认识**：模型 FIFO 先返回 token+len，再返回 Header+对象+CRC；真实 FUSB302B/TCPCI FIFO token 编码更复杂，读法要看 datasheet。

## 进阶：再往深一层

- **真实 FUSB302B 寄存器与 TCPCI**：对照 datasheet 的 `DEVICE_ID/SWITCHES/POWER/STATUS0/STATUS1/Interrupt/FIFOs` 与 Linux `fusb302.c`、TCPCI 规范；区分 vendor-specific 和标准 TCPCI 寄存器。
- **FIFO 溢出与 Alert**：真实 TCPC 有 RX_FULL/TX_FULL/OVRTEMP/OCP 等状态；ISR 要读状态、清中断、处理 FIFO 溢出，并避免在中断里长时间阻塞。
- **GoodCRC 与 PHY 时序**：用示波器看 CC 上的 BMC 波形、GoodCRC 回执延迟、SOP/SOP'/SOP''；30µs 级窗口不能被 UART 日志或长临界区拖慢。
- **Hard Reset/Soft Reset 边界**：Soft Reset 保留功率合同，Hard Reset 回安全态并重新 attach；固件要记录原因、清 MessageID、重置 PD 状态机、控制 VBUS 放电。
- **Linux TCPM/Type-C**：看 `drivers/usb/typec/tcpm/`、`include/linux/usb/pd.h` 与 `Documentation/driver-api/usb/typec.rst`；理解 TCPM 如何把 TCPC 事件映射到 `typec` class 和 `power_supply`。
- **guided 实测**：I2C 逻辑分析仪抓 NACK/重试、示波器看 CC/BMC、电子负载做 Request 阶跃、故障注入测试 GoodCRC 丢失/总线卡死；本章脚本不能替代这些。

## 动手练习

1. 修改 `18_i2c_tcpc.py` 的 `nack_left` 为 3 和 4，观察重试次数与 `recoveries`；解释为什么 NACK 耗尽后必须先恢复总线再读 `STATUS0`。
2. 把 `tx_retries` 从 2 改成 3、`drop_goodcrc=3`，重跑并核对 `attempt`、`hard_resets`、`recoveries` 与最终统计；说明为什么重试期间不能递增 MessageID。
3. 给 `FUSB302` 增加 `rx_fifo` 长度上限（例如 16B）和 `INT_TX_ERR` 注入：当帧长度超限或 CRC 错时，打印错误并清 FIFO；写出你的错误恢复顺序。
4. 把 `dev.attach(1688, 5000)` 改成 `dev.attach(5000, 1688)`，预测并验证 `STATUS0/STATUS1/INTERRUPT`；再试 `attach(1688, 1400)`，解释为什么 `BOTH` 不应被固件当成正常 Source-Sink。
5. 对照 FUSB302B datasheet，写出真实 `DEVICE_ID/STATUS0/STATUS1/Interrupt/FIFOs` 的地址与关键位域，并列出至少 3 个与本章教学模型不同的地方。

<details>
<summary>参考思路（先自己做再看）</summary>

1. 3 次 NACK 会在 3 次尝试后触发 `recover()`，`recoveries=1`；4 次同理，因为第三次失败后退出循环。恢复后重新验证 DEVICE_ID/重配，不能假设芯片状态还在。
2. `tx_retries=3` 时 `attempt=1..3`；丢 3 次会在第 3 次失败后 hard reset，`hard_resets=1`；msg_id 不变，否则接收端去重失败。
3. 长度超限直接判 `TX_ERR`/丢弃；CRC 错在 `PDMessage.decode()` 抛异常；恢复顺序：停发 -> 清 FIFO -> 读/清中断 -> 如需则 RESET/verify -> 重配 -> 重新同步。
4. 反接时 `STATUS1=0x02`、orientation=CC2、BC_LVL 仍为 3；`BOTH` 可能表示音频/调试附件或非标线，Source 不应按普通 Sink 直接开 PD。
5. 真实 FUSB302B：`DEVICE_ID=0x01`、`STATUS0=0x40`、`STATUS1=0x41`、`Interrupt=0x42`、`FIFOs=0x43`；`STATUS0.BC_LVL` 在 bits1:0，`STATUS1` 含 RX/TX FIFO/OCP/OVRTEMP，`Interrupt` 为 R/C，具体复位值/掩码以 datasheet 为准。

</details>

## 本章重点整理

- 独立 TCPC 把 CC 比较器、BMC PHY、GoodCRC 从 MCU 分离；MCU（TCPM）通过 I2C 配置寄存器、读写 FIFO、处理中断。
- 本章 7-bit 地址 `0x22` -> 写 `0x44` / 读 `0x45`；2 字节 @400kHz 约 50µs；I2C 超时/重试要算进 PD 响应预算。
- `DEVICE_ID=0x81`、`STATUS0=0xE0`（VBUSOK、BC_LVL=3->3000mA）、`STATUS1=0x01`（CC1）都是**教学模型**输出；真实 FUSB302B 偏移/位域不同。
- 5 个 PDO 的 `Source_Capabilities` 收到 GoodCRC 只表示链路层送达；`Request` 的 PDO index=4、op_current=3250mA 需从 FIFO 读出并校验 CRC。
- 重试规则：I2C NACK/超时重试 3 次，耗尽做 9 SCL+STOP、RESET、verify DEVICE_ID；TX 无 GoodCRC 时同 msg_id 重发，耗尽进入 hard reset/TCPC recover。
- 模型实测：GoodCRC 丢 1 次 -> attempt=2；重试耗尽 -> `hard_resets=1`、`recoveries=2`；总统计 `i2c_txns=26,i2c_time=4338us,errors=5,tx_frames=5,goodcrc=2,drops=3,resets=2`。
- 模型不模拟 BMC 波形、30µs 级 GoodCRC 硬实时窗口、VBUS 放电和真实 FIFO 溢出；真实产品必须 datasheet + guided 实测。
- 真实驱动要区分链路层（GoodCRC）、业务层（Accept/Reject/PS_RDY）和硬件层（VBUS/CC/OCP/OTP），并记录每类错误与恢复次数。

## 自我检核

- [ ] 能画出 MCU ↔ I2C ↔ TCPC ↔ CC 的 TX/RX 路径，并说明 GoodCRC 由谁生成。
- [ ] 能解释 7-bit 地址 `0x22` 为什么变成 `0x44/0x45`，以及 2B@400kHz 为什么约 50µs。
- [ ] 能根据 `CC1=1688mV` 解释 `BC_LVL=3 -> 3000mA`、`orientation=CC1`，并说明这是教学阈值模型。
- [ ] 能解释 5 PDO `Source_Capabilities` 收到 GoodCRC 后，为什么还要等 Request/Accept/PS_RDY。
- [ ] 能从 10 字节 FIFO 帧解出 Header、RDO、CRC，并说明 `pdo_index=4/3250mA` 来自哪些位。
- [ ] 能区分 I2C NACK 重试、I2C 超时总线恢复、TX GoodCRC 丢失重试、重试耗尽 Hard Reset。
- [ ] 能说出为什么重试必须保持 MessageID 不变，以及为什么不能把 GoodCRC 当业务 Accept。
- [ ] 能列出至少 3 个教学模型与真实 FUSB302B/TCPCI 的差异，并知道上板前要查 datasheet 和做 guided 实测。

## 延伸阅读

1. **onsemi FUSB302B 产品页** — <https://www.onsemi.com/products/interfaces/usb-type-c/fusb302b>
   - **读哪里**：产品概述、数据手册下载、典型应用与封装/版本信息。
   - **学什么/关联**：确认 FUSB302B 的定位、引脚和版本；把本章的“FUSB302 风格”与实际芯片型号对应起来。
2. **FUSB302B Datasheet（onsemi）** — <https://www.onsemi.com/download/data-sheet/pdf/fusb302b-d.pdf>
   - **读哪里**：Register Definitions、DEVICE_ID、STATUS0/STATUS1、Interrupt、FIFOs、BMC/CC 时序章节。
   - **学什么/关联**：核对真实寄存器偏移和位域（如 `DEVICE_ID=0x01`、`STATUS0=0x40`、`FIFOs=0x43`），纠正教学模型差异；这是本章最重要的现实对照。
3. **Linux Kernel Type-C Documentation** — <https://docs.kernel.org/driver-api/usb/typec.html>
   - **读哪里**：Type-C class、port/partner/cable、TCPM/TCPC 抽象、mux/altmode。
   - **学什么/关联**：把本章的 TCPM 与 TCPC 分工映射到 Linux 的 `typec`/TCPM 框架；Ch 31 会展开 Linux 侧驱动。
4. **Chromium EC USB PD Header** — <https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/include/usb_pd.h>
   - **读哪里**：PD Header、MessageID、控制/数据消息类型、定时器与状态机定义。
   - **学什么/关联**：开源充电器固件如何组织 PD 消息和重试；与本章 `pd_core.py` 的枚举和错误路径对照。
5. **USB Power Delivery Specification 页面** — <https://www.usb.org/document-library/usb-power-delivery>
   - **读哪里**：Physical Layer、Protocol Layer、Policy Engine、GoodCRC/重试/Hard Reset 与定时器章节（按所用版本查表）。
   - **学什么/关联**：本章的 30µs/310µs 是教学口径，真实 tGoodCRC、重试次数和 Hard Reset 时序以对应版本规范和芯片 datasheet 为准。

下一章把 TCPC/I2C 继续往上抽：协议栈分层、TCPM/Policy Engine、消息路由和状态机边界。

→ [Ch 19 PD 协议栈架构](./19-pd-stack-architecture.md)
