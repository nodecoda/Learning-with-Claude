# Ch 22 — ISO-TP 与 UDS 基础

> **目标**：理解 ISO-TP（ISO 15765-2）为什么存在、SF/FF/CF/FC 四类帧怎样配合、流控参数 BS/STmin 与超时怎么工作；掌握 UDS（ISO 14229-1）的服务模型、会话与安全访问、NRC、DTC 状态位；能用本章脚本实测多帧分段/重组、序列号回绕、FC WAIT/OVFLW、超时与序列错误。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4 + `python-can 4.7.0`）。脚本走 `interface="virtual"`，不需要 root 或 vcan；真实 SocketCAN 与 can-utils 命令标为 `guided`（本机未实测）。

## 为什么需要这个？

CAN 一帧经典数据帧最多 8 字节，去掉 PCI（Protocol Control Information，协议控制信息）后，ISO-TP 单个 SF 最多带 7 字节。可诊断数据经常超过 7 字节：

- 读 VIN（数据标识符 `0xF190`）要返回 17 字节 ASCII，加上服务号与 DID 共 20 字节；
- 读 DTC 列表（`0x19 0x02`）可能返回几十字节；
- 写标定参数、下载 flash（`0x34/0x36/0x37`）动辄几百 KB；
- 雷达固件 OTA、校准数据上传，靠单帧根本装不下。

ISO-TP（ISO 15765-2，常叫 CAN-TP 或 ISO-TP）在 CAN 帧之上提供**面向字节流的传输层**：把长报文切成带序号的帧，接收端按顺序重组，并用流控帧告诉发送端“我还能收多少、两帧之间至少隔多久”。UDS（Unified Diagnostic Services，ISO 14229-1）则不负责分段，它定义诊断服务的请求/响应语义，跑在 ISO-TP（CAN 上）或 DoIP（以太网上，见 Ch 26）之上。

反过来，只懂 UDS 服务码不懂 ISO-TP，现场就会出现“单帧服务能通、读 VIN 超时”“写完 DID 值不对”“0x22 返回一半就卡住”这类问题；根因多半在流控参数、序列号或寻址方式。

## 先建立直觉

把 ISO-TP 想成“把一本书拆成带编号的箱子，收件人按批放行”：

```text
发送方                                接收方
  │  FF: "总共 20 字节，先给你前 6 字节" │
  ├─────────────────────────────────────►│
  │                                      │ 看长度、看自己缓冲够不够
  │  FC: "可以发，连续发 4 帧(BS=4)，    │
  │       帧间隔至少 5ms(STmin=5)"        │
  │◄─────────────────────────────────────┤
  │  CF#1: 7 字节 (SN=1)                 │
  ├─────────────────────────────────────►│
  │  CF#2: 7 字节 (SN=2)                 │
  ├─────────────────────────────────────►│
  │  ... 收满 BS=4 帧后再等下一个 FC      │
  └──────────────────────────────────────┘

单帧 SF:   [PCI=0x05] [5 字节数据]                     （总长 ≤ 7，一帧搞定）
首帧 FF:   [PCI=0x10|len_hi] [len_lo] [前 6 字节]       （总长 ≥ 8）
连续帧 CF: [PCI=0x20|SN(4bit)] [7 字节数据]             （SN 从 1 开始，15 后回 0）
流控帧 FC: [PCI=0x30|FS] [BS] [STmin] [填充]            （FS: 0=CTS,1=WAIT,2=OVFLW）
```

这个类比有三个真实限制要记住：

1. **箱子数量不是无限**：经典 CAN 的 FF 用 12-bit 长度，最大 4095 字节；超过需要 CAN FD 的 32-bit 长度形式或换 DoIP。
2. **接收方可能让你等**：FC WAIT 不是错误，但连续 WAIT 超过 N_WFTmax 就是协议失败；等 FC 有超时。
3. **每个数据帧只有 8 字节，控制信息占位**：SF 1 字节 PCI、FF 2 字节 PCI、CF 1 字节 PCI、FC 3 字节控制 + 填充。

## ISO-TP 帧格式

| 帧类型 | 首字节 PCI | 其余字节 | 说明 |
|---|---|---|---|
| SF（Single Frame） | `0x0N`，N=有效数据长度 1..7 | `N` 字节数据 + 填充 | 总长 1..7 用 SF；N=0 在经典 CAN 中非法（CAN FD 中 `0x00` 是转义） |
| FF（First Frame） | `0x1N`，N=长度高 4 位 | 第 2 字节长度低 8 位 + 前 6 字节数据 | 长度 `FF_DL = ((首字节 & 0x0F) << 8) | 第二字节`，范围 8..4095；`FF_DL=0` 保留给 32-bit 长度转义 |
| CF（Consecutive Frame） | `0x2N`，N=序列号 SN 0..15 | 最多 7 字节数据 + 填充 | 第一帧 CF 的 SN=1，之后每次加 1，15 之后回 0；接收端逐个校验 |
| FC（Flow Control） | `0x3F`，F=FS 0..15 | `[BS] [STmin] [填充×5]` | FS=0 CTS（Continue To Send）、FS=1 WAIT、FS=2 OVFLW（Overflow） |

几个容易混的点：

- **BS（Block Size）** 的单位是“连续帧个数”，不是字节数。`BS=4` 表示发送方一次最多发 4 个 CF，之后要再等一个 FC；`BS=0` 表示发完剩余所有 CF，直到整条报文结束，不再需要新的 FC。
- **STmin（Separation Time minimum）** 是相邻 CF 之间的最小间隔。经典编码：`0x00..0x7F` 表示 0..127 ms；`0xF1..0xF9` 表示 100..900 µs（`0xF1`=100 µs，`0xF9`=900 µs）；其余是保留值。本 demo 对保留值抛错；量产协议栈通常需要明确选择“拒绝”或“按安全上限处理”，以 ISO 15765-2 与你的栈文档为准。
- **填充字节**：每个 CAN 帧固定 8 字节，最后不足的部分填固定值（常见 `0x00`、`0xAA`、`0x55`、`0xCC`）。接收端必须用长度字段截断，不能把填充当数据；本脚本统一填 `0xCC`。
- **方向是对称的**：无论 ECU 发请求还是响应，只要报文长于 7 字节，就由“发送方”切 FF/CF，“接收方”回 FC。UDS 请求和响应都可以多帧（例如 `0x2E` 写 17 字节 VIN 的请求就是多帧，见 Ch 23）。

### 寻址方式

ISO-TP 在 CAN ID 之上还有寻址模式，常见的有：

- **Normal addressing（11-bit）**：请求用 `0x7E0`、响应 `0x7E8`，或用 OEM 自定义的一对 ID；ISO-TP 不额外插入地址字节。本章与 Ch 23 的 demo 都采用这种形式。
- **Extended addressing**：数据区第一个字节放目标地址；诊断地址在 11-bit ID 之外再编码，常用于同一对 CAN ID 上挂多个 ECU。
- **Mixed addressing / 29-bit normal addressing**：用于 29-bit ID 网络或特定 OEM 规范。

做诊断工具时，第一个要问清的是“物理请求 ID、物理响应 ID、功能请求 ID、寻址模式、填充值、P2/P2* 超时”这几项，而不是先猜服务号。

## UDS 服务模型基础

UDS（ISO 14229-1）是请求-响应协议：客户端（Tester/诊断仪）发请求，服务端（ECU）返回正响应或负响应。

```text
请求:  [SID] [子功能/参数 ...]
正响应: [SID + 0x40] [子功能/参数/数据 ...]
负响应: [0x7F] [原 SID] [NRC]          # NRC = Negative Response Code
```

例如：

- `10 03`（DiagnosticSessionControl，进入扩展会话）→ 正响应 `50 03`。
- `22 F1 90`（ReadDataByIdentifier 读 VIN）→ 正响应 `62 F1 90` + 17 字节 VIN。
- 在默认会话里写 DID：`2E F1 90 ...` → 负响应 `7F 2E 7F`（`serviceNotSupportedInActiveSession`）。

第 22 章先把服务地图、会话、安全访问、NRC 与 DTC 状态位建立起来；第 23 章在虚拟 CAN 上把 0x10/0x11/0x22/0x27/0x2E/0x19/0x14/0x31/0x3E 全部跑通；第 24 章再用 0x34/0x36/0x37 做 OTA。

### 服务地图（UDS 常用子集）

| SID | 服务 | 典型请求 | 作用与常见约束 |
|---|---|---|---|
| `0x10` | DiagnosticSessionControl | `10 01`/`10 03`/`10 02` | 切默认/扩展/编程会话；换会话通常清安全状态、重置种子 |
| `0x11` | ECUReset | `11 01`（hard）、`11 03`（soft） | 重启 ECU；正响应后回到默认会话，重启用时由实现决定 |
| `0x14` | ClearDiagnosticInformation | `14 FF FF FF` | 清 DTC 组；通常要求扩展会话（很多项目还要求安全解锁） |
| `0x19` | ReadDTCInformation | `19 02 08` | 子功能 0x02 按状态掩码读 DTC；还有 0x01 数量、0x04 快照、0x0A 支持的 DTC 等 |
| `0x22` | ReadDataByIdentifier | `22 F1 90` | 读 DID；权限随 DID 不同（VIN 常可默认会话读，标定数据可能要扩展/安全） |
| `0x27` | SecurityAccess | `27 01`→`27 02 key` | 请求种子/发密钥解锁；演示级实现仅用于讲状态机 |
| `0x2E` | WriteDataByIdentifier | `2E F1 90 ...` | 写 DID；通常要求扩展会话 + 安全访问，长度必须与 DID 定义一致 |
| `0x31` | RoutineControl | `31 01 02 01` | 启动/停止/查结果例程（自检、擦除、校验、标定）；会话/安全要求按例程定义 |
| `0x3E` | TesterPresent | `3E 00`（或 `3E 80`） | 保活：非默认会话里周期发送，防止 S3 超时退回默认会话 |
| `0x34/0x36/0x37` | RequestDownload/TransferData/RequestTransferExit | 见 Ch 24 | 下载数据到 ECU（OTA/刷写）；通常要求编程会话 + 安全访问 |

### 会话、S3 与安全访问

- **会话（Session）**：默认会话（0x01）用于常规读取与故障读取；扩展会话（0x03）开放写 DID、例程、清 DTC 等；编程会话（0x02）用于刷写。不同项目对“哪些服务在哪个会话可用”有差异，以诊断规范（CDD/ODX/诊断矩阵）为准。
- **S3 超时**：非默认会话下，Tester 必须周期性发 `0x3E`；若超过 S3（常见实现约 5 s，可配置）没有请求，ECU 退回默认会话并清安全状态。我们的 demo 不自动超时，用 `0x11` 和会话切换显式演示状态重置。
- **安全访问 0x27**：Tester 先 `27 01` 拿 seed，用约定算法算 key，再 `27 02 key`。成功后进入解锁状态；失败则 seed 作废（要重新请求），连续失败达到阈值会进入延迟/锁定（NRC 0x36/0x37 一类）。**真实安全访问必须使用密码学安全算法、足够熵的随机数与受保护的密钥存储**；本章脚本里的 32-bit 变换只用于让状态机可观察、可复现，不能当安全设计。

### NRC：负响应码

| NRC | 名称 | 常见触发 |
|---|---|---|
| `0x11` | serviceNotSupported | 服务号不认识 |
| `0x12` | subFunctionNotSupported | 子功能不支持 |
| `0x13` | incorrectMessageLengthOrInvalidFormat | 长度/格式不合法 |
| `0x22` | conditionsNotCorrect | 条件不满足（例如车速非零、电压异常） |
| `0x24` | requestSequenceError | 顺序不对（没请求 seed 就发 key） |
| `0x31` | requestOutOfRange | DID/Routine/DTC 组不支持或只读 |
| `0x33` | securityAccessDenied | 未解锁 |
| `0x35` | invalidKey | key 校验失败 |
| `0x36` | exceedNumberOfAttempts | 安全访问失败次数超限 |
| `0x37` | requiredTimeDelayNotExpired | 安全访问锁定时间未到 |
| `0x78` | requestCorrectlyReceivedResponsePending | 请求已收到，结果稍后给（P2* 延长等待） |
| `0x7E` | subFunctionNotSupportedInActiveSession | 子功能在当前会话不支持 |
| `0x7F` | serviceNotSupportedInActiveSession | 服务在当前会话不支持 |

`0x78` 是 UDS 层的“稍等”，不是 ISO-TP 的 FC WAIT：服务端先回 `7F <SID> 78`，客户端把等待超时从 P2 切到 P2*，直到收到最终正/负响应或超时。把 `0x78` 当最终响应、或让 ISO-TP 的 FC 去等它，都会导致诊断仪行为错乱。

### DTC 状态字节（ISO 14229-1）

DTC（Diagnostic Trouble Code）通常为 3 字节，配 1 字节状态。8 个 bit 的语义在第 25 章展开，这里先认识它们：

| bit | 掩码 | 名称 | 含义 |
|---|---|---|---|
| 0 | `0x01` | testFailed | 最近一次测试失败（经防抖确认） |
| 1 | `0x02` | testFailedThisOperationCycle | 本操作循环内失败过 |
| 2 | `0x04` | pendingDTC | 待定 DTC：本次/最近操作循环失败 |
| 3 | `0x08` | confirmedDTC | 已确认 DTC：需要跨操作循环或满足确认条件 |
| 4 | `0x10` | testNotCompletedSinceLastClear | 自上次清故障后测试尚未完成 |
| 5 | `0x20` | testFailedSinceLastClear | 自上次清故障后失败过（清除前一直保留） |
| 6 | `0x40` | testNotCompletedThisOperationCycle | 本操作循环测试尚未完成 |
| 7 | `0x80` | warningIndicatorRequested | 需要点亮警告指示（按项目定义） |

`0x19 0x02 <mask>` 返回所有 `status & mask != 0` 的 DTC；`0x14` 清除后状态通常回到 `0x50`（未完成标志位 4 与 6）或项目定义的复位值。第 25 章会看到清状态位与安全状态隔离是两件事。

## 底层机制：它是怎么运作的？

### 发送端状态机

1. 若总长 ≤ 7：发 SF，结束（不涉及 FC，也没有序列号）。
2. 若总长 ≥ 8：检查 `8 ≤ length ≤ 4095`，发 FF（含前 6 字节），进入“等 FC”。
3. 收到 FC：
   - `FS=WAIT`：计数加 1，未超过 N_WFTmax 就继续等 FC；超过则中止。
   - `FS=OVFLW`：接收端缓冲不足，中止并上报。
   - `FS=CTS`：取 `BS` 与 `STmin`，发送最多 `BS` 个 CF（`BS=0` 表示发完全部剩余数据）；每个 CF 的 SN 从 1 开始、到 15 后回 0。
4. 每发送一个 CF，与上一个 CF 的发送时刻至少相隔 STmin（跨越 FC 等待后仍要满足“相邻 CF”间隔，除非实现按规范允许更细的边界处理；本 demo 以“最后一次 CF 时间”为基准强制满足）。
5. 若还有剩余数据且 BS>0，回到“等 FC”；否则结束。

### 接收端状态机

1. 收到 SF：按 `SF_DL` 截断填充，直接交付。
2. 收到 FF：取长度，检查是否超过接收缓冲；
   - 超过：回 `FC(OVFLW)`，报错；
   - 未超过：先回 `FC(CTS, BS=本端配置, STmin=本端配置)`，再收 CF。
3. 每收到一个 CF：检查 PCI 高 4 位是 `0x2`、SN 等于期望值；不匹配立即中止（本 demo 直接抛错，真实协议栈会回负响应/中止并可能发 FC 相关错误）。
4. 收满 BS 个 CF 且数据还没齐：再发一个 `FC(CTS)`；`BS=0` 时不再发。
5. 收到足够字节后按 FF 长度截断，交付上层 UDS。

### 超时与流控参数

ISO-TP 定义了一组网络层定时器（不同资料/版本符号略有差异）：等待 FF 后的 FC（N_Bs）、发送端等待 CF（N_Cr）、接收端等待 CF、以及 FC 内部允许的 WAIT 次数（N_WFTmax）等。工程上抓包要盯：

- FF 与第一个 FC 的间隔是否超过 N_Bs；
- 接收端发 FC 后，CF 是否在 N_Cr 内到达；
- STmin 是否被违反（尤其 BS 切换边界）；
- WAIT 次数是否超过 N_WFTmax；
- 序列号是否在块边界处衔接正确。

## 跑脚本：分段/重组与失败路径

脚本 `embedded/mmwave_radar/code/22_isotp.py` 实现了 `IsoTpTransport`（经典 8 字节帧）：

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/mmwave_radar/code/22_isotp.py
```

关键接口：

```python
from importlib.util import spec_from_file_location  # 文件名以数字开头，用路径加载
sender = IsoTpTransport(bus, tx_id=0x700, rx_id=0x708, timeout=0.5)
receiver = IsoTpTransport(bus2, tx_id=0x708, rx_id=0x700, block_size=4, stmin_ms=0)
```

**实测输出**（2026-12-23，本机 `.scratch/radar-env`）：

```text
python-can 4.7.0 / virtual bus
== STmin 编码解码 ==
0x00 -> 0 us
0x05 -> 5000 us
0x7F -> 127000 us
0xF1 -> 100 us
0xF9 -> 900 us
0x80 -> reserved STmin 0x80
== 正常路径：SF / FF+CF / 多块 FC / 序列号回绕 ==
7B (SF)                ok=True tx_frames=1 cf=0 fc_rx=0 elapsed=5.7ms err=None
8B (FF+1CF)            ok=True tx_frames=2 cf=1 fc_rx=1 elapsed=2.9ms err=None
63B (9CF, BS=4)        ok=True tx_frames=10 cf=9 fc_rx=3 elapsed=3.2ms err=None
120B (17CF, seq wrap)  ok=True tx_frames=18 cf=17 fc_rx=5 elapsed=2.5ms err=None
4095B (585CF, BS=0)    ok=True tx_frames=586 cf=585 fc_rx=1 elapsed=6.5ms err=None
== STmin 与 FC WAIT ==
STmin=5ms: ok=True cf=2 elapsed=5.9ms err=None
FC WAIT x2 then CTS: ok=True frames_tx=3 cf=2 fc_rx=1 wait_rx=2 err=None
== 边界与错误路径 ==
4096B: classic ISO-TP 单次 payload 长度范围 1..4095
overflow: sender='IsoTpError: FC overflow: receiver buffer too small' receiver='IsoTpError: payload 100 > receiver buffer 64'
no receiver: FC timeout after 100 ms elapsed=100ms
manual sender got FC: 300000
bad sequence: IsoTpError: CF sequence: expected 1 got 2
```

对照输出读：

- **7B 与 8B 的边界**：7 字节走 SF（1 帧）；8 字节必须走 FF+CF（2 帧），因为 FF 只能带 6 字节，剩余 2 字节放 CF#1。
- **63B（9 CF，BS=4）**：FF 后收 3 个 FC（初始、4 个 CF 后、8 个 CF 后），共 10 个发送帧（1 FF + 9 CF）。
- **120B（17 CF）**：17 个 CF 的 SN 依次是 1..15、0、1，验证 4-bit 序列号回绕；BS=4 时共 5 个 FC（初始 + 每 4 个 CF 后一次，最后一组 1 个 CF 前）——脚本输出 `fc_rx=5`。
- **4095B（585 CF，BS=0）**：12-bit FF 长度的上限；`BS=0` 时接收端只在开头回一个 FC，后续不再流控。
- **STmin=5ms**：20 字节需要 2 个 CF，实测耗时约 6 ms（两个 CF 间隔 ≥5 ms，剩余是调度开销）。
- **FC WAIT ×2 后 CTS**：发送端允许等待，`wait_rx=2`，最终成功；超过 `max_wait_fc` 会抛错。
- **4096B**：超过经典 ISO-TP FF 的 12-bit 上限，发送端直接拒绝。
- **overflow**：接收端缓冲配置 64B，FF 声明 100B，接收端回 `FC(OVFLW)` 并抛错，发送端收到 `FS=2` 同样报错。两端都能看到失败，才算流控协议闭环。
- **no receiver**：等 FC 100 ms 超时（脚本把 `timeout` 设成 0.1s 演示）；真实项目里 N_Bs 通常按规范/项目参数配置。
- **bad sequence**：手工发 `FF` 收到 `FC 30 00 00` 后，故意发 `SN=2` 的 CF，接收端报 `expected 1 got 2`。

## 对比与取舍

| 方案 | 单条消息上限 | 额外开销 | 流控/可靠性 | 典型场景 |
|---|---|---|---|---|
| 裸经典 CAN 帧 | 8 B（实际应用 8 B 全用） | 无 | 靠应用层自己编号/应答 | 周期信号、目标列表、简单命令 |
| ISO-TP over 经典 CAN | 4095 B（12-bit FF） | PCI + FC + CF 序号，约每 7B 多 1B | 有流控、序号、超时；无重传（依赖 CAN 错误恢复） | UDS 诊断、标定、小数据下载 |
| ISO-TP over CAN FD | 可达 32-bit 长度（FD 帧 64B） | 每帧 1–2B PCI，CF 可带 62/63B | 同上，吞吐高很多 | 大 DID、日志、刷写 |
| DoIP over Ethernet | 4B 长度字段，理论很大（受 TCP/MTU/缓冲限制） | TCP/IP + DoIP 头 | TCP 可靠性 + 应用层超时 | 整车以太网诊断、OTA（见 Ch 26） |

## 踩雷集锦

- **错误直觉：BS 是“一次发多少字节”。**
  正确认识：BS 是连续帧（CF）的个数，每个 CF 在经典 CAN 上带 7 字节；`BS=4` 是 4 个 CF（约 28 字节）后等下一个 FC。`BS=0` 才是“不再等 FC”。
- **错误直觉：CF 的序列号从 0 开始，0 之后是 1。**
  正确认识：第一帧 CF 的 SN 是 1，依次 2..15，然后回绕到 0、1。首帧 FF 与流控 FC 没有 SN；不要拿 FF 的 PCI 低 4 位当 SN。
- **错误直觉：0x78 就是 ISO-TP 的 FC WAIT / 流控帧。**
  正确认识：`7F <SID> 78` 是 UDS 的 response pending，由服务端发给诊断仪，表示业务处理中；ISO-TP 的 WAIT 是 `0x31` 流控帧（FS=1），由接收端在传输层发。两层超时（N_Bs/N_Cr 与 P2/P2*）要分开配。
- **错误直觉：只要 CAN ID 对上，寻址模式无所谓。**
  正确认识：Normal、Extended、Mixed、29-bit 寻址下 PCI 后面可能还多一个地址字节，填错地址或把地址字节当 PCI 会让 SF/FF 解析全错；客户端与服务端的 ID、寻址模式、填充值必须成对配置。
- **错误直觉：长度 7 和 8 都能用 FF，4095 以上也能塞进去。**
  正确认识：长度 1..7 必须用 SF；8..4095 用 FF 12-bit 长度；`FF_DL=0` 是 32-bit 长度转义（ISO 15765-2:2016/CAN FD），`FF_DL=1..7` 非法。接收端必须拒绝非法 FF，而不是继续收 CF。

## 进阶：再往深一层

- **CAN FD 下的 ISO-TP**：ISO 15765-2:2016 支持 64 字节 CAN FD 帧。SF 长度大于 7 时采用两字节 PCI（首字节 `0x00` + 第二字节 SF_DL）；FF 长度大于 4095 时用 `0x10 0x00` + 4 字节 FF_DL 的 32-bit 形式；CF 的可用数据随帧长扩展。实现或对接时注意 `TX_DL` 配置和填充规则，避免和经典模式混用。
- **Linux 内核 can-isotp**：主线内核有 ISO-TP socket 支持（`can-isotp` 模块），can-utils 提供 `isotpsend`/`isotprecv`/`isotpsniffer` 一类工具；配置示例如 `modprobe can-isotp`、`ip link add dev vcan0 type vcan` 后接 ISO-TP socket。不同内核版本参数（`tx_dl`、`tx_flags`、block size/STmin）有差异，建议在内核文档 `Documentation/networking/can.rst` 对应版本上核对。以下命令未在本机执行（`guided`）：

  ```bash
  sudo modprobe can-isotp
  sudo modprobe vcan
  sudo ip link add dev vcan0 type vcan && sudo ip link set up vcan0
  # 示例工具用法需已安装 can-utils；参数按版本核对
  # isotpsend -s 7E0 -d 7E8 vcan0 <<< "22F190"
  ```

- **UDS 0x19 的子功能与冻结帧**：`0x19 0x04` 按 DTC 读快照记录（freeze frame），`0x19 0x06` 读扩展数据，`0x19 0x0A` 报告 ECU 支持的 DTC；这些常用于售后读故障现场，而不仅是看 DTC 有没有 confirmed。
- **0x85/0x28 与刷写**：刷写期间常用 `0x85`（ControlDTCSetting）暂停 DTC 记录、`0x28`（CommunicationControl）停发/停收应用报文，避免刷写中的通信超时污染 DTC；这要和 Ch 24 的 OTA 状态机一起设计。

## 动手练习

1. 把脚本中 63B 用例的 `bs` 改成 1、2、9，分别记录 `tx_frames`、`cf`、`fc_rx`，验证 `fc_rx = ceil(cf / bs)`（bs=0 时恒为 1）。
2. 修改 `_wait_fc()` 里的 `max_wait_fc` 与手工 WAIT 用例，让接收端发 4 次 WAIT 再 CTS，观察 `N_WFT_R exceeded`；再改成 3 次，确认成功。
3. 在接收端 `stmin_ms=5` 时，把 120B 的发送结果拿来对比耗时随 CF 数量的增长；再试 `stmin_ms` 编码为 `0xF1`（需要扩展脚本支持微秒 STmin），验证 100 µs 间隔与 5 ms 的差异。
4. 把 `overflow` 用例的 `rx_max_payload` 改成 4095，验证 100B 正常成功；再试 4095 与 4096 两个边界。
5. 让手工“bad sequence”在收满 4 个 CF 后才出错，观察发送端是否已在等下一个 FC；讨论真实协议栈此时应如何清理状态并回到空闲。
6. （`guided`）在装有 can-utils 与 `can-isotp` 的 Linux 上，用 `isotpsend/isotprecv` 在 `vcan0` 复现一条 20 字节请求/响应；记录内核/工具版本与参数。

## 本章重点整理

- ISO-TP 解决 CAN 单帧 8 字节的限制：SF（1..7B）、FF（≥8B，前 6B）、CF（7B/帧，SN 从 1 起、15 后回 0）、FC（CTS/WAIT/OVFLW + BS + STmin）。
- 经典 ISO-TP 用 12-bit FF_DL，最大 4095 字节；8 字节边界由 FF+1CF 完成；BS 是 CF 个数，STmin 可为 ms 或 100..900 µs。
- 一次多块发送需要多个 FC：BS>0 时每 BS 个 CF 等一个 FC；BS=0 只在开头等一个 FC。FC WAIT 不是错误，超过 N_WFTmax 才失败；等 FC、等 CF 都有超时。
- UDS 请求以 SID 开头，正响应 `SID+0x40`，负响应 `7F SID NRC`；`0x78` 是 response pending（P2*），与 ISO-TP 的 WAIT 不同层。
- 会话决定哪些服务可用；安全访问 0x27 是 seed/key 状态机；DTC 状态字节 8 个 bit 描述测试与确认生命周期。
- `python-can` virtual 总线可以完整验证 ISO-TP 分段/流控/异常路径；真实 SocketCAN ISO-TP 需要内核模块与 can-utils，标 `guided`。

## 自我检核

- [ ] 不看笔记，能画出 SF/FF/CF/FC 的首字节格式与字节布局，并说明 FF 的 12-bit 长度怎么拼。
- [ ] 能解释 7 字节、8 字节、63 字节、120 字节各自需要多少帧与多少个 FC（BS=4/BS=0 分别算一次）。
- [ ] 能说清 BS 与 STmin 的单位、STmin 的毫秒编码与 100..900 µs 编码，以及保留值的处理策略。
- [ ] 能解释发送端和接收端各自在什么条件下超时，N_WFTmax 超限会发生什么。
- [ ] 能区分 `0x78`（UDS）与 FC WAIT（ISO-TP），并说明 P2 与 P2* 的意义。
- [ ] 能说出 UDS 正响应、负响应与 NRC 0x11/0x13/0x22/0x31/0x33/0x7F 的典型触发场景。
- [ ] 能解释 DTC 状态字节 0x01/0x02/0x04/0x08/0x20/0x80 各是什么意思，以及 `0x19 0x02 0x08` 会筛出哪些 DTC。

## 延伸阅读

- **[ISO 15765-2:2016 — Road vehicles — Diagnostic communication over Controller Area Network (DoCAN) — Part 2: Transport protocol and network layer services](https://www.iso.org/standard/66574.html)**
  - **读哪里**：帧格式（SF/FF/CF/FC）、流控参数（BS/STmin）、寻址模式、定时器与错误处理章节。
  - **能学到什么**：本章状态机与参数表的规范依据，特别是 CAN FD 下的 SF/FF 转义形式与保留 STmin 的处理要求。
  - **前提**：先跑通 `22_isotp.py`，知道 PCI 高 4 位的含义。
- **[Linux Kernel Documentation — CAN / ISO-TP](https://docs.kernel.org/networking/can.html)**
  - **读哪里**：can-isotp 小节中 socket API、TX_DL、block size/STmin 配置与示例。
  - **能学到什么**：把脚本里的 ISO-TP 状态机对到内核实现，理解真实 SocketCAN 上怎么配置流量控制参数。
  - **前提**：有 socket 编程基础；需要内核模块与 vcan 的部分在本机未实测。
- **[linux-can/can-utils](https://github.com/linux-can/can-utils)**
  - **读哪里**：`isotpsend`、`isotprecv`、`isotpsniffer` 的源码/README 用法。
  - **能学到什么**：台架上手工构造诊断请求、观察 ISO-TP 交互的常用工具；读源码能看到流控与超时的真实实现。
  - **前提**：已有 `vcan` 或真实 CAN 接口与权限（`guided`）。
- **[CSS Electronics — UDS Explained: A Simple Intro](https://www.csselectronics.com/pages/uds-protocol-tutorial-unified-diagnostic-services)**
  - **读哪里**：UDS 请求/响应格式、会话、安全访问、NRC 与典型服务示例。
  - **能学到什么**：把本章服务地图与真实诊断仪抓包对应起来，适合建立面试用的整体框架。
  - **前提**：已理解 CAN 帧与 ISO-TP 单/多帧差别。
- **[AUTOSAR Classic Platform — Specification 文档集](https://www.autosar.org/standards/classic-platform/)**
  - **读哪里**：CanTp（ISO-TP 层）与 DCM（诊断通信管理）规范。
  - **能学到什么**：量产 AUTOSAR 项目里 ISO-TP 与 UDS 分层怎么落（CanTp ↔ PduR ↔ DCM），以及配置项映射。
  - **前提**：先有本章 ISO-TP 与 UDS 基础；规范较长，按 CanTp/DCM 章节检索阅读。

下一章把服务地图变成可运行的代码：在 virtual CAN 上实现 UDS server 与 client，把会话、seed/key、DID 读写、DTC 读取/清除、例程控制和 0x78 全部跑通。

→ [Ch 23 UDS 实战](./23-uds-hands-on.md)
