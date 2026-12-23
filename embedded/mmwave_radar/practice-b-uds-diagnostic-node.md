# 练习 B — 虚拟 CAN 上的 UDS 诊断节点

> **目标**：把 Ch 21–25 的诊断链路拼成一个能收发的雷达 ECU 节点：CAN FD 帧承载 ISO-TP 多帧，UDS 服务端与诊断仪客户端完成会话、安全访问、DID、DTC、例程、内存写入、`0x78` pending 和超时重试；完成后能从原始帧解释每条正/负响应，并用 pytest 反复验证。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4、`python-can 4.7.0`、`pytest 9.2.0`）。本练习用 `virtual` 总线实测，不需要 root/`vcan`/硬件；真实 SocketCAN `vcan0` 跨进程连接只给 `guided` 命令。

## 背景与动机

假设 Tier1 把一台毫米波雷达 ECU 接到整车 CAN FD 总线。产线或售后诊断仪经网关访问它：请求 ID `0x7E0`，ECU 在 `0x7E8` 应答。诊断仪要读 VIN、写雷达配置、跑自检、读/清故障码；ECU 必须区分“当前会话不允许”“没解锁”“DID 不存在”“长度不对”“车辆在运动”，并给出对应 NRC，而不是笼统失败。

相比 Ch 23 的 31 条请求演示，这个练习多了三件事：

- **固定 ECU 地址**：请求 `0x7E0`、响应 `0x7E8` 是诊断规范的一部分，不能随意换。
- **把服务矩阵写死**：哪些服务在默认会话可用、哪些要扩展会话、哪些还要安全访问，先有表再写代码。
- **把失败路径当一等功能**：`0x78` pending、超时重试、`0x3E 0x80` 抑制响应、`0x14` 清除后状态字节回 `0x50`、`0x10 0x83` 无响应但状态已切换，都要能被测试看到。

```text
诊断仪 Tester                        虚拟 CAN FD 总线                     雷达 ECU 节点
┌─────────────┐   0x7E0 请求         ┌──────────────────┐   0x7E0 → 0x7E8   ┌──────────────────┐
│ UdsClient   │ ─────────────────────► │ python-can       │ ───────────────► │ ISO-TP 重组 (Ch22)│
│ 超时/重试   │ ◄───────────────────── │ virtual channel  │ ◄─────────────── │ UDS 分派 + 状态   │
│ 0x78 等待   │   0x7E8 响应         │ SF/FF/CF/FC      │                  │ DID/DTC/例程/内存 │
└─────────────┘                       └──────────────────┘                  └──────────────────┘
        │                                                                             │
        └──────────── 多帧 > 7B：FF + CF 序号 1..15 回绕；服务端回 FC(BS/STmin) ───────┘
```

> 对 ISO-TP 的 FC/CF 或 UDS 会话/安全状态还不熟，先回看 [Ch 22](./22-iso-tp-and-uds-basics.md) 的「底层机制」与 [Ch 23](./23-uds-hands-on.md) 的「服务端的状态与数据」。

本练习的 CAN FD 用 **TX_DL=8**：链路帧 `is_fd=True`，ISO-TP 仍按经典 8 字节帧分段，所以 20 字节 VIN 读写会走 FF + 2 个 CF。ISO 15765-2:2016 的 64 字节 FD 分段（两字节 SF PCI、32-bit FF_DL）放到加分挑战。`python-can` 的 `virtual` 总线只在进程内共享，因此一键场景在同进程用后台线程起服务端；跨进程要用 `vcan0`（`guided`）。

（`guided`，本机未实测）真实 SocketCAN：`sudo modprobe vcan && sudo ip link add dev vcan0 type vcan && sudo ip link set up vcan0`；服务端 `--role server --interface socketcan --channel vcan0`，另一终端客户端 `--role client --channel vcan0`，旁路抓包用 `candump vcan0`。

## 任务规格

### 总线与帧

- 接口：`python-can` `virtual`（`--interface socketcan` 仅作 guided 交叉验证）。
- 寻址：11-bit 标准帧，请求 `0x7E0`、响应 `0x7E8`；服务端监听 `0x7E0`，客户端监听 `0x7E8`。
- 帧格式：默认 CAN FD、`is_fd=True`、8 字节载荷（TX_DL=8）；不足 8 字节用 `0xCC` 填充。
- ISO-TP：复用 Ch 22 `IsoTpTransport`。1–7 字节走 SF；8–4095 字节走 FF（12-bit FF_DL）+ CF；CF 序号 1..15 再回 0；发送端等 FC，接收端按 BS/STmin 回 FC。
- 多帧长度：`0xF190` 读响应 20 B、写请求 20 B、`0x19 02` 响应 15 B、`0x3D` 写请求 11 B，都必须真实走 FF+CF。

### DID 表

| DID | 含义 | 长度 | 初始值 | 默认会话可读 | 写入条件 |
|---|---|---|---|---|---|
| `0xF190` | VIN | 17 B | `LSVAM4187C2184321` | 是 | 扩展会话 + 已解锁 + 车速 0 |
| `0xF195` | 软件版本 | 12 B | `RDR-01.04.02` | 是 | 只读；写返回 NRC `0x31` |
| `0x0100` | 雷达配置 | 4 B | `01 02 00 64` | 是 | 扩展会话 + 已解锁 + 车速 0 |

读写都用 2 字节大端 DID：`22 <DID>` → `62 <DID> <data>`；`2E <DID> <data>` → `6E <DID>`。未知 DID、写只读 DID 均回 `7F 22 31` 或 `7F 2E 31`。

### 会话矩阵与安全访问

| 服务 | 默认会话 `0x01` | 扩展会话 `0x03` | 额外条件 |
|---|---|---|---|
| `0x10` DiagnosticSessionControl | 允许 | 允许 | 只支持 `0x01`、`0x03` |
| `0x11` ECUReset | 允许 | 允许 | 只支持 `0x01`（hard）、`0x03`（soft）；复位回默认会话 |
| `0x22` ReadDataByIdentifier | 允许 | 允许 | DID 必须存在 |
| `0x19` ReadDTCInformation | 允许 | 允许 | 支持子功能 `0x01` 计数、`0x02` 按掩码列 DTC |
| `0x3E` TesterPresent | 允许 | 允许 | `3E 80` 抑制正响应 |
| `0x27` SecurityAccess | 拒绝 `0x7F` | 允许 | 等级 1：`27 01` 取 seed、`27 02 <4B key>` 解锁 |
| `0x2E` WriteDataByIdentifier | 拒绝 `0x7F` | 允许 | 已解锁、DID 可写、长度匹配、车速 0 |
| `0x14` ClearDiagnosticInformation | 拒绝 `0x7F` | 允许 | 已解锁；只接受全组 `FF FF FF` |
| `0x31` RoutineControl | 拒绝 `0x7F` | 允许 | 子功能 `0x01` 启动、`0x03` 查结果；`0x02` 不支持 |
| `0x3D` WriteMemoryByAddress | 拒绝 `0x7F` | 允许 | 已解锁；ALFID `0x14`，地址 `0x20000000–0x200000FF` |

安全访问（演示级，复用 Ch 23 `toy_key`，**不是密码学安全实现**）：

- `27 01` 生成 4 B seed，回 `67 01 <seed>`；切会话、复位、错误 key 都会让旧 seed 失效。
- `27 02` 必须在 `27 01` 之后；未取 seed 或 seed 已作废回 `0x24`。
- key 错误回 `7F 27 35`，seed 清空、失败次数加 1；满 3 次后 `27 02` 回 `0x36`，锁定窗口内 `27 01` 回 `0x37`；窗口（默认 200 ms）过后重新取 seed 并清零次数。
- 解锁成功回 `67 02`；进入扩展会话、切回默认会话、`0x11` 复位都会清解锁状态和尝试次数。

### 支持的 UDS 服务

| SID | 请求格式 | 正响应 | 说明 |
|---|---|---|---|
| `0x10` | `10 <sub>`（bit7=suppress） | `50 <sub>` | sub=`01`/`03`；其他 `0x12`；长度≠2 `0x13` |
| `0x11` | `11 <sub>`（bit7=suppress） | `51 <sub>` | sub=`01`/`03`；复位后回默认会话 |
| `0x22` | `22 <DID 2B>` | `62 <DID> <data>` | 长度≠3 `0x13`；未知 DID `0x31` |
| `0x2E` | `2E <DID 2B> <data>` | `6E <DID>` | 权限/长度/车速见 DID 表 |
| `0x27` | `27 01` 或 `27 02 <key 4B>` | `67 01 <seed>` / `67 02` | 仅扩展会话 |
| `0x19` | `19 01 <mask>` 或 `19 02 <mask>` | `59 01 FF 01 <count 2B>` / `59 02 FF <DTC+status>...` | `19 02 00` 返回空列表 |
| `0x14` | `14 FF FF FF` | `54` | 清除后每条 DTC 状态置 `0x50` |
| `0x31` | `31 <sub> <RID 2B>` | `71 <sub> <RID> 00` | `0201` 自检、`0202` 校准（需解锁）、`FF00` 慢例程（回 `0x78`） |
| `0x3E` | `3E 00` 或 `3E 80` | `7E 00`（`80` 时不回） | 其他 sub `0x12` |
| `0x3D` | `3D 14 <addr 4B> <size 1B> <data>` | `7D 14` | 地址 `0x20000000..0x200000FF`；越界 `0x31` |

`0x78` pending：慢例程 `31 01 FF 00` 先回 `7F 31 78`，服务端等待处理延迟（默认 150 ms）再发 `71 01 FF 00 00`。客户端把 `0x78` 记入 `pending`、不当作最终结果并延长等待；总超时仍无最终响应才按重试策略重发。

### NRC 要求

| NRC | 名称 | 触发示例 |
|---|---|---|
| `0x11` | serviceNotSupported | `99` |
| `0x12` | subFunctionNotSupported | `10 04`、`31 02 02 01`、`19 03 08` |
| `0x13` | incorrectMessageLengthOrInvalidFormat | `22 F1`、`2E 01 00 01 02`、`3D` 长度不匹配 |
| `0x22` | conditionsNotCorrect | 车速 50 时写 `0x0100` |
| `0x24` | requestSequenceError | 未 `27 01` 直接 `27 02`，或 key 错后拿旧 seed 重试 |
| `0x31` | requestOutOfRange | 未知 DID、写只读 `F195`、未知 RID、`3D` 越界 |
| `0x33` | securityAccessDenied | 扩展会话未解锁时写 DID、清 DTC、写内存、启校准 |
| `0x35` | invalidKey | `27 02` key 不匹配 |
| `0x36` | exceedNumberOfAttempts | 连续 3 次 key 失败后继续 `27 02` |
| `0x37` | requiredTimeDelayNotExpired | 锁定窗口内请求 `27 01` |
| `0x78` | requestCorrectlyReceivedResponsePending | `31 01 FF 00` 的中间响应 |
| `0x7F` | serviceNotSupportedInActiveSession | 默认会话里发 `27`/`2E`/`14`/`31`/`3D` |

### DTC 列表与状态

| DTC | 含义 | 初始状态 | 说明 |
|---|---|---|---|
| `C1 00 01` | RF_PLL_UNLOCK | `0x09` | testFailed + confirmedDTC |
| `C1 00 02` | CAN_TX_TIMEOUT | `0x2F` | 本周期失败 + pending + confirmed + 清除后失败过 |
| `C1 00 03` | SPI_CRC_ERR | `0x08` | confirmedDTC |

`0x19 02 <mask>` 返回 `status & mask != 0` 的记录，格式 `59 02 FF` + 若干 `<DTC 3B><status 1B>`。`0x14 FF FF FF` 不删 DTC 表，只把状态改回 `0x50`（`TNCSLC | TNCTOC`）：`19 02 08` 返回 `59 02 FF`（无 confirmed），而 `19 02 10` 仍能列出三条状态 `0x50` 的 DTC。对应 Ch 25 的“清除故障记忆不等于物理故障消失”。

### 超时、重试与边界

- 客户端 `request(req, timeout, retries)` 每轮发请求等最终响应；遇到 `7F <SID> 78` 记录 pending 并继续等；超时后按 `retries` 重发整条请求，并累计 `attempts`。
- 无节点地址（如 `0x7E1`）必须返回 `final=None`、`attempts=retries+1`、错误信息含 `timeout`。
- `3E 80`、`10 83`、`11 83` 服务端执行状态变更但不回帧；客户端等待超时属于预期，随后用正常请求确认节点仍存活。
- 7 字节走 SF；8 字节起必须走 FF+CF；4096 字节超出经典 12-bit FF_DL，Ch 22 直接拒绝；CF 序号错误由 Ch 22 抛 `IsoTpError`。
- pytest 使用随机/独立 channel（`pb_test_<uuid>`）；每个 fixture 结束关闭 bus 并停服务端线程。

## 期望输出示例

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/mmwave_radar/code/practice_b_uds_node.py --channel radar_pb_doc
```

**实测输出**（2026-12-23，Python 3.14.4、python-can 4.7.0，virtual；原样粘贴）：

```text
== Practice B UDS node: python-can 4.7.0, interface=virtual, channel=radar_pb_doc, frame=FD(TX_DL=8) ==
server: req=0x7E0 resp=0x7E8 session=0x01
[01] TesterPresent (default): req=3E 00 -> resp=7E 00 (2B)
[02] ReadDID 0xF190 VIN (multi-frame response): req=22 F1 90 -> resp=62 F1 90 4C 53 56 41 4D 34 31 38 37 43 32 31 38 34 33 32 31 (20B)
[03] WriteDID 0xF190 in default session: req=2E F1 90 58 58 58 58 58 58 58 58 58 58 58 58 58 58 58 58 58 -> resp=7F 2E 7F (3B) NRC=serviceNotSupportedInActiveSession
[04] SecurityAccess in default session: req=27 01 -> resp=7F 27 7F (3B) NRC=serviceNotSupportedInActiveSession
[05] ReadDID 0xF195 SW version: req=22 F1 95 -> resp=62 F1 95 52 44 52 2D 30 31 2E 30 34 2E 30 32 (15B)
[06] SessionControl extended 0x03: req=10 03 -> resp=50 03 (2B)
[07] RequestSeed: req=27 01 -> resp=67 01 A6 C4 03 01 (6B)
[08] SendKey wrong (6C 76 4A 82): req=27 02 6C 76 4A 82 -> resp=7F 27 35 (3B) NRC=invalidKey
[09] RequestSeed retry: req=27 01 -> resp=67 01 A7 C5 06 02 (6B)
[10] SendKey correct (00 DB BA 1A): req=27 02 00 DB BA 1A -> resp=67 02 (2B)
[11] WriteDID 0xF190 new VIN (multi-frame request): req=2E F1 90 4C 53 56 41 4D 34 31 38 37 43 39 39 39 39 39 39 39 -> resp=6E F1 90 (3B)
[12] ReadDID 0xF190 readback: req=22 F1 90 -> resp=62 F1 90 4C 53 56 41 4D 34 31 38 37 43 39 39 39 39 39 39 39 (20B)
[13] WriteDID 0x0100 radar config (4B): req=2E 01 00 03 01 00 64 -> resp=6E 01 00 (3B)
[14] WriteDID 0xF195 read-only: req=2E F1 95 58 58 58 58 58 58 58 58 58 58 58 58 -> resp=7F 2E 31 (3B) NRC=requestOutOfRange
[15] ReadDID unknown 0xABCD: req=22 AB CD -> resp=7F 22 31 (3B) NRC=requestOutOfRange
[16] ReadDTC 0x19 02 08: req=19 02 08 -> resp=59 02 FF C1 00 01 09 C1 00 02 2F C1 00 03 08 (15B)
[17] RoutineControl 0x0201 self-test: req=31 01 02 01 -> resp=71 01 02 01 00 (5B)
[18] RoutineControl 0xFF00 slow (0x78 pending): req=31 01 FF 00 -> pending=7F 31 78 | resp=71 01 FF 00 00 (5B)
[19] WriteMemoryByAddress 0x3D (multi-frame request): req=3D 14 20 00 00 10 04 DE AD BE EF -> resp=7D 14 (2B)
[20] ClearDTC 0x14 0xFFFFFF: req=14 FF FF FF -> resp=54 (1B)
[21] ReadDTC after clear (mask 0x08): req=19 02 08 -> resp=59 02 FF (3B)
[22] ReadDTC mask 0x10 (status stays 0x50): req=19 02 10 -> resp=59 02 FF C1 00 01 50 C1 00 02 50 C1 00 03 50 (15B)
[23] WriteDID while speed=50: req=2E 01 00 01 02 00 64 -> resp=7F 2E 22 (3B) NRC=conditionsNotCorrect
[24] WriteDID after speed=0: req=2E 01 00 01 02 00 64 -> resp=6E 01 00 (3B)
[25] ECUReset hardReset 0x11 01: req=11 01 -> resp=51 01 (2B)
[26] SecurityAccess after reset: req=27 01 -> resp=7F 27 7F (3B) NRC=serviceNotSupportedInActiveSession
[27] TesterPresent suppressed 3E 80: req=3E 80 -> <timeout after 100 ms, attempts=1>
[28] TesterPresent after suppressed: req=3E 00 -> resp=7E 00 (2B)
[29] Unsupported service 0x99: req=99 -> resp=7F 99 11 (3B) NRC=serviceNotSupported
[30] No-response address 0x7E1 (timeout=100ms, retries=1, elapsed=201ms): req=3E 00 -> <timeout after 100 ms, attempts=2>
```

读输出时抓这些对应关系：

- `[02]` 20 B 响应来自 `FF(0x10 0x14) + CF(0x21) + CF(0x22)`；`[11]` 的 20 B 写请求同样 3 条帧。
- `[03]/[04]` 默认会话被 `7F xx 7F` 拒绝；`[06]` 切扩展会话后才能取 seed。
- `[08]` 错误 key 回 `0x35` 并作废 seed；`[09]` 重新 `27 01`，`[10]` 才解锁。
- `[14]/[15]` 只读/未知 DID 都是 `0x31`；`[23]` 车速 50 时写配置是 `0x22`。
- `[16]` 的 15 B DTC 响应也是多帧；`[20]` 清除后 `[21]` 的 confirmed 列表为空，`[22]` 仍按掩码 `0x10` 看到 `0x50`。
- `[18]` 先 `pending=7F 31 78` 才 `71 01 FF 00 00`；`[27]` 的 `3E 80` 无响应是抑制位生效，`[28]` 证明节点仍活。
- `[30]` 的 `attempts=2` 与约 200 ms 对应 `timeout=100ms, retries=1`。

## 边界输入

| 输入（UDS 请求） | 预期输出/行为 | 原因 |
|---|---|---|
| `2E F1 90` + 17 B（默认会话） | `7F 2E 7F` | 会话矩阵拒绝；20 B 请求仍先经 ISO-TP 重组 |
| `2E 01 00 03 01 00 64`（扩展未解锁） | `7F 2E 33` | 缺少安全访问 |
| `2E 01 00 03 01 00 64`（已解锁、车速 50） | `7F 2E 22` | 条件不满足 |
| `27 02` + 4 B（未 `27 01` 或 seed 已作废） | `7F 27 24` | 请求顺序错误 |
| `31 01 02 02`（扩展未解锁） | `7F 31 33` | 校准例程要求解锁 |
| `31 01 FF 00` | `7F 31 78`，延迟后 `71 01 FF 00 00` | 慢例程 pending，不是最终失败 |
| `3E 80` / `10 83` | 无响应；随后 `3E 00`→`7E 00`，`27 01` 成功 | 抑制正响应；`10 83` 会话仍已切换 |
| `14 FF FF FE` / `19 02 00` | `7F 14 31` / `59 02 FF` | 只支持全组；掩码 0 不命中 |
| `3D 14 20 00 01 00 01 AA` / `22 F1 90 00` | `7F 3D 31` / `7F 22 13` | 地址越界 / 长度不合法 |

## 如果你卡住了

1. **先看帧再看 UDS。** 请求前挂同 channel 的 spy bus，打印 `ID + data[0]`：`0x10 0x14` 是 20 B FF，`0x21/0x22` 是 CF 序号，`0x30 0x00 0x00` 是 FC CTS；帧层对不上时先别怀疑 UDS 分派。
2. **固定检查顺序。** 参考实现是“服务支持 → 当前会话 → 子功能/长度 → DID/例程范围 → 安全访问 → 车辆条件”。顺序不同，同一条坏请求会返回不同 NRC。
3. **seed/key 一次性。** `27 02` 后无论成败都清 `self.seed`；客户端 key 失败必须重新 `27 01`，不要拿旧 seed 重试。
4. **`0x78` 不是 FC WAIT。** `7F 31 78` 是 UDS 负载，要走完整 ISO-TP；FC WAIT 是 `0x31` 流控帧，由传输层处理。客户端只把 `7F SID 78` 记 pending。
5. **virtual 总线只在进程内。** 两个 `can.Bus` 共用同一 channel；测试用 uuid channel，并在 finally 里 `bus.shutdown()` 与 `srv.stop()`。

## 实现步骤建议

1. **传输层**：写 `CanFdIsoTpTransport(IsoTpTransport)`，只覆盖 `_send_frame()` 设 `is_fd=True`，数据仍用 Ch 22 `_pad8()`；先用 7/8/20 B echo 验证 SF 与 FF+CF。
2. **状态骨架**：建立 `session`、`unlocked`、`seed`、`key_attempts`、`lockout_until`；`dispatch()` 先查 SID（`0x11`）再查会话集合（`0x7F`）。实现 `0x10/0x11/0x3E/0x27`，跑通错 key 与锁定的 `0x24/0x35/0x36/0x37`。
3. **DID 与 DTC**：DID 定义成 `(名称, 长度, 可写)`；`0x22` 查存在性，`0x2E` 按“存在/可写 → 长度 → 解锁 → 车速”校验。DTC 用 `[dtc, status]` 列表；实现 `0x19` 的 `01/02` 与 `0x14` 全组清除置 `0x50`。
4. **例程、内存与 pending**：`0x31` 支持 `0201/0202/FF00`；慢例程返回 `[7F 31 78, 71 01 FF 00 00]`，`serve_once()` 在第二响应前按 `pending_delay_s` 休眠；`0x3D` 解析 ALFID `0x14`、4 B 地址、1 B 长度并做越界检查。
5. **整合与测试**：提供 `--role both|server|client`；pytest 每例用独立 uuid channel，除服务断言外再挂 spy bus 断言 FF/CF PCI 与 `is_fd`。

## 完整参考解答

**写到这里再展开。** 下面是节点核心完整实现（CAN FD ISO-TP 传输 + 全部分派/状态/服务）；仓库里的 `practice_b_uds_node.py` 额外包含 `Reporter`、30 步演示场景与 CLI，`practice_b_test.py` 是 15 个 pytest 用例。

<details>
<summary>点开参考实现（核心完整代码）</summary>
```python
"""Practice B: virtual-CAN UDS diagnostic node (radar ECU simulation).
复用 Ch 22 ISO-TP（SF/FF/CF/FC、BS/STmin、超时）与 Ch 23 的 toy_key/NRC/UdsClient；
CAN FD 帧按 TX_DL=8 承载经典分段，便于观察多帧。
运行：.scratch/radar-env/bin/python embedded/mmwave_radar/code/practice_b_uds_node.py
"""
from __future__ import annotations
import argparse
import hmac
import importlib.util
import struct
import threading
import time
import uuid
from pathlib import Path
import can
def _load(name: str, filename: str):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
_ISOTP = _load("pb_ch22_isotp", "22_isotp.py")
_CH23 = _load("pb_ch23_uds_server", "23_uds_server.py")
_CLIENT = _load("pb_ch23_uds_client", "23_uds_client.py")
IsoTpError = _ISOTP.IsoTpError
NRC = _CH23.NRC
neg = _CH23.neg
toy_key = _CH23.toy_key
UdsClient = _CLIENT.UdsClient
UdsResult = _CLIENT.UdsResult
REQ_ID = 0x7E0
RESP_ID = 0x7E8
MEM_BASE = 0x20000000
MEM_SIZE = 0x100
DEFAULT_STATUS = 0x50  # TNCSLC | TNCTOC：清除后测试尚未完成
class CanFdIsoTpTransport(_ISOTP.IsoTpTransport):
    """Ch 22 ISO-TP 状态机 + 可选 CAN FD 帧（TX_DL=8，PCI 仍是经典 SF/FF/CF）。"""
    def __init__(self, bus: can.BusABC, tx_id: int, rx_id: int, *, fd: bool = True, **kwargs) -> None:
        super().__init__(bus, tx_id, rx_id, **kwargs)
        self.fd = fd
    def _send_frame(self, frame: bytes | bytearray) -> None:
        self.bus.send(
            can.Message(
                arbitration_id=self.tx_id,
                data=_ISOTP._pad8(frame),
                is_extended_id=self.is_extended,
                is_fd=self.fd,
            )
        )
class UdsDiagnosticNode:
    """雷达 ECU 诊断服务端：会话/安全/DID/DTC/例程/内存写入。"""
    DID_TABLE = {
        0xF190: ("VIN", 17, True),
        0xF195: ("SW_VERSION", 12, False),
        0x0100: ("RADAR_CONFIG", 4, True),
    }
    ALL_SERVICES = {0x10, 0x11, 0x14, 0x19, 0x22, 0x27, 0x2E, 0x31, 0x3D, 0x3E}
    SESSION_SERVICES = {
        0x01: {0x10, 0x11, 0x19, 0x22, 0x3E},
        0x03: ALL_SERVICES,
    }
    def __init__(
        self,
        *,
        interface: str = "virtual",
        channel: str | None = None,
        req_id: int = REQ_ID,
        resp_id: int = RESP_ID,
        fd: bool = True,
        timeout: float = 0.5,
        pending_delay_s: float = 0.15,
        lockout_s: float = 0.2,
        max_key_attempts: int = 3,
        speed_kph: int = 0,
    ) -> None:
        self.channel = channel or f"radar_pb_{uuid.uuid4().hex[:8]}"
        self.interface = interface
        self.req_id = req_id
        self.resp_id = resp_id
        self.fd = fd
        self.timeout = timeout
        self.pending_delay_s = pending_delay_s
        self.lockout_s = lockout_s
        self.max_key_attempts = max_key_attempts
        self.speed_kph = speed_kph
        self.bus = can.Bus(interface=interface, channel=self.channel)
        self.transport = CanFdIsoTpTransport(
            self.bus, resp_id, req_id, fd=fd, timeout=timeout
        )
        self.dids: dict[int, bytes] = {
            0xF190: b"LSVAM4187C2184321",
            0xF195: b"RDR-01.04.02",
            0x0100: bytes([0x01, 0x02, 0x00, 0x64]),
        }
        self.dtcs: list[list[bytes | int]] = [
            [bytes([0xC1, 0x00, 0x01]), 0x09],  # RF_PLL_UNLOCK
            [bytes([0xC1, 0x00, 0x02]), 0x2F],  # CAN_TX_TIMEOUT
            [bytes([0xC1, 0x00, 0x03]), 0x08],  # SPI_CRC_ERR
        ]
        self.memory = bytearray(MEM_SIZE)
        self.session = 0x01
        self.unlocked = False
        self.seed: bytes | None = None
        self.seed_counter = 0
        self.key_attempts = 0
        self.lockout_until = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error: str | None = None
        self._handlers = {
            0x10: self._svc_session,
            0x11: self._svc_reset,
            0x14: self._svc_clear_dtc,
            0x19: self._svc_read_dtc,
            0x22: self._svc_read_did,
            0x27: self._svc_security,
            0x2E: self._svc_write_did,
            0x31: self._svc_routine,
            0x3D: self._svc_write_memory,
            0x3E: self._svc_tester_present,
        }
    # ---------- 状态与存储 ----------
    def _reset_session_state(self) -> None:
        self.session = 0x01
        self.unlocked = False
        self.seed = None
        self.key_attempts = 0
        self.lockout_until = 0.0
    def _next_seed(self) -> bytes:
        self.seed_counter += 1
        value = (0xA5C30000 + self.seed_counter * 0x01010301) & 0xFFFFFFFF
        return struct.pack(">I", value)
    def read_memory(self, address: int, size: int) -> bytes:
        if not (MEM_BASE <= address and address + size <= MEM_BASE + MEM_SIZE):
            raise ValueError("address out of simulated memory")
        off = address - MEM_BASE
        return bytes(self.memory[off : off + size])
    # ---------- 10 / 11 / 3E ----------
    def _svc_session(self, req: bytes) -> list[bytes]:
        if len(req) != 2:
            return [neg(0x10, 0x13)]
        suppress, sub = bool(req[1] & 0x80), req[1] & 0x7F
        if sub not in (0x01, 0x03):
            return [neg(0x10, 0x12)]
        self._reset_session_state()
        self.session = sub
        return [] if suppress else [bytes([0x50, sub])]
    def _svc_reset(self, req: bytes) -> list[bytes]:
        if len(req) != 2:
            return [neg(0x11, 0x13)]
        suppress, sub = bool(req[1] & 0x80), req[1] & 0x7F
        if sub not in (0x01, 0x03):
            return [neg(0x11, 0x12)]
        self._reset_session_state()
        return [] if suppress else [bytes([0x51, sub])]
    def _svc_tester_present(self, req: bytes) -> list[bytes]:
        if len(req) != 2:
            return [neg(0x3E, 0x13)]
        suppress, sub = bool(req[1] & 0x80), req[1] & 0x7F
        if sub != 0x00:
            return [neg(0x3E, 0x12)]
        return [] if suppress else [b"\x7E\x00"]
    # ---------- 27 安全访问 ----------
    def _svc_security(self, req: bytes) -> list[bytes]:
        if len(req) < 2:
            return [neg(0x27, 0x13)]
        sub = req[1]
        if sub == 0x01:
            if len(req) != 2:
                return [neg(0x27, 0x13)]
            now = time.monotonic()
            if self.key_attempts >= self.max_key_attempts:
                if now < self.lockout_until:
                    return [neg(0x27, 0x37)]
                self.key_attempts = 0
                self.lockout_until = 0.0
            self.seed = self._next_seed()
            self.unlocked = False
            return [bytes([0x67, 0x01]) + self.seed]
        if sub == 0x02:
            if len(req) != 6:
                return [neg(0x27, 0x13)]
            if self.key_attempts >= self.max_key_attempts:
                return [neg(0x27, 0x36)]
            if self.seed is None:
                return [neg(0x27, 0x24)]
            expected = toy_key(self.seed)
            self.seed = None
            if hmac.compare_digest(req[2:6], expected):
                self.unlocked = True
                self.key_attempts = 0
                self.lockout_until = 0.0
                return [b"\x67\x02"]
            self.key_attempts += 1
            if self.key_attempts >= self.max_key_attempts:
                self.lockout_until = time.monotonic() + self.lockout_s
            return [neg(0x27, 0x35)]
        return [neg(0x27, 0x12)]
    # ---------- 22 / 2E DID ----------
    def _svc_read_did(self, req: bytes) -> list[bytes]:
        if len(req) != 3:
            return [neg(0x22, 0x13)]
        did = int.from_bytes(req[1:3], "big")
        if did not in self.dids:
            return [neg(0x22, 0x31)]
        return [bytes([0x62]) + req[1:3] + self.dids[did]]
    def _svc_write_did(self, req: bytes) -> list[bytes]:
        if len(req) < 4:
            return [neg(0x2E, 0x13)]
        did = int.from_bytes(req[1:3], "big")
        entry = self.DID_TABLE.get(did)
        if entry is None or not entry[2]:
            return [neg(0x2E, 0x31)]
        if len(req) - 3 != entry[1]:
            return [neg(0x2E, 0x13)]
        if not self.unlocked:
            return [neg(0x2E, 0x33)]
        if self.speed_kph > 0:
            return [neg(0x2E, 0x22)]
        self.dids[did] = req[3:]
        return [bytes([0x6E]) + req[1:3]]
    # ---------- 19 / 14 DTC ----------
    def _svc_read_dtc(self, req: bytes) -> list[bytes]:
        if len(req) != 3:
            return [neg(0x19, 0x13)]
        sub, mask = req[1], req[2]
        if sub == 0x02:
            resp = bytearray([0x59, 0x02, 0xFF])
            for dtc, status in self.dtcs:
                assert isinstance(dtc, bytes)
                if status & mask:
                    resp.extend(dtc)
                    resp.append(status)
            return [bytes(resp)]
        if sub == 0x01:
            count = sum(1 for _, status in self.dtcs if status & mask)
            return [bytes([0x59, 0x01, 0xFF, 0x01]) + struct.pack(">H", count)]
        return [neg(0x19, 0x12)]
    def _svc_clear_dtc(self, req: bytes) -> list[bytes]:
        if len(req) != 4:
            return [neg(0x14, 0x13)]
        if not self.unlocked:
            return [neg(0x14, 0x33)]
        if req[1:4] != b"\xFF\xFF\xFF":
            return [neg(0x14, 0x31)]
        for entry in self.dtcs:
            entry[1] = DEFAULT_STATUS
        return [b"\x54"]
    # ---------- 31 例程 ----------
    def _svc_routine(self, req: bytes) -> list[bytes]:
        if len(req) < 4:
            return [neg(0x31, 0x13)]
        sub = req[1]
        rid = int.from_bytes(req[2:4], "big")
        if sub not in (0x01, 0x03):
            return [neg(0x31, 0x12)]
        if rid not in (0x0201, 0x0202, 0xFF00):
            return [neg(0x31, 0x31)]
        if len(req) != 4:
            return [neg(0x31, 0x13)]
        if rid == 0x0202 and not self.unlocked:
            return [neg(0x31, 0x33)]
        if rid == 0xFF00 and sub == 0x01:
            return [neg(0x31, 0x78), bytes([0x71, 0x01, 0xFF, 0x00, 0x00])]
        return [bytes([0x71, sub, rid >> 8, rid & 0xFF, 0x00])]
    # ---------- 3D 写内存 ----------
    def _svc_write_memory(self, req: bytes) -> list[bytes]:
        if len(req) < 7 or req[1] != 0x14:
            return [neg(0x3D, 0x13)]
        address = int.from_bytes(req[2:6], "big")
        size = req[6]
        data = req[7:]
        if size == 0 or len(data) != size:
            return [neg(0x3D, 0x13)]
        if not self.unlocked:
            return [neg(0x3D, 0x33)]
        if address < MEM_BASE or address + size > MEM_BASE + MEM_SIZE:
            return [neg(0x3D, 0x31)]
        off = address - MEM_BASE
        self.memory[off : off + size] = data
        return [b"\x7D\x14"]
    # ---------- 分派与服务循环 ----------
    def dispatch(self, req: bytes) -> list[bytes]:
        if not req:
            return []
        sid = req[0]
        if sid not in self.ALL_SERVICES:
            return [neg(sid, 0x11)]
        if sid not in self.SESSION_SERVICES[self.session]:
            return [neg(sid, 0x7F)]
        return self._handlers[sid](req)
    def serve_once(self, timeout: float = 0.05) -> bool:
        req = self.transport.recv(timeout=timeout)
        if req is None:
            return False
        responses = self.dispatch(req)
        for idx, resp in enumerate(responses):
            if idx > 0:
                time.sleep(self.pending_delay_s)
            self.transport.send(resp)
        return True
    def serve_forever(self) -> None:
        while not self._stop.is_set():
            try:
                self.serve_once()
            except can.CanError:
                if self._stop.is_set():
                    break
                time.sleep(0.01)
            except Exception as exc:  # noqa: BLE001 - 服务端不因坏帧退出
                self.last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(0.01)
    def start(self) -> None:
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.bus.shutdown()
```

**使用方式**：保存为可 import 模块后，用 Ch 23 的 `UdsClient` 驱动：

```python
bus = can.Bus(interface="virtual", channel="radar_pb_doc")
srv = UdsDiagnosticNode(channel="radar_pb_doc"); srv.start()
client = UdsClient(CanFdIsoTpTransport(bus, REQ_ID, RESP_ID, fd=True, timeout=0.5))
print(client.request(b"\x22\xF1\x90").final)              # 62 F1 90 + VIN
client.request(b"\x10\x03")
seed = client.request(b"\x27\x01").final[2:6]
print(client.request(b"\x27\x02" + toy_key(seed)).final)   # 67 02
print(client.request(b"\x2E\xF1\x90" + b"LSVAM4187C9999999").final)  # 6E F1 90
bus.shutdown(); srv.stop()
```

关键设计决策：

- **复用 Ch 22 ISO-TP 状态机**：只覆盖帧发送的 `is_fd`，分段、FC/WAIT、STmin、序列号与超时都走既有实现。
- **`dispatch()` 统一做未知服务与会话判断**：NRC `0x11`/`0x7F` 只有一处来源，各服务只处理格式与权限。
- **`0x78` 用多响应列表表达**：处理函数不阻塞，`serve_once()` 在响应间延迟；客户端在同一 ISO-TP 上等到最终响应。
- **清除 DTC 置 `0x50` 不删记录**：保留 DTC 表与状态位语义，对应 Ch 25 的 DEM 生命周期。
- **seed/key 是演示算法**：`toy_key`、固定计数器 seed、可配置锁定窗口只用于跑清状态机；量产需密码学算法、真随机熵源、受保护密钥与失败延迟。
</details>

## 验收测试

测试文件：`embedded/mmwave_radar/code/practice_b_test.py`（15 个用例）：

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/pytest -q embedded/mmwave_radar/code/practice_b_test.py
```

**实测结果**（2026-12-23，连续运行两次一致）：

```text
...............                                                          [100%]
15 passed in 2.07s
```

覆盖内容：默认会话拒绝（`27/2E/14/31/3D` → `0x7F`）、`10` 切换/非法子功能/`10 83` 抑制、安全访问成功/失败/3 次锁定与 `0x36/0x37`、DID 存在/缺失/长度、spy bus 验证 20 B VIN 读写的 `0x10 0x14/0x21/0x22` 与 `is_fd`、`2E` 权限/车速/回读、DTC 读取/计数/清除后 `0x50`、例程与 `0x78` pending、`0x3D` 内存写入与越界、复位/`3E 80`、NRC 全集（`11/12/13/22/24/31/33/35/36/37/78/7F`）、无节点超时重试 `attempts=2`。补充检查：`--role server --seconds 0.2` 打印 channel 后干净退出；`--classic` 时同一场景在经典 8 字节帧上也能跑完。

## 延伸挑战（加分）

1. **CAN FD 64 字节 ISO-TP + 多 ECU**：同一虚拟总线挂两个节点（`0x7E0/0x7E8`、`0x7E1/0x7E9`），把 ISO-TP 扩成 TX_DL=64（SF 8–62 用两字节 PCI、FF_DL > 4095 用 32-bit 转义、CF 每帧 63 B），验证互不串包、功能寻址 `0x7DF` 与响应抑制。
2. **迁移 DoIP**：把 ISO-TP 换成 TCP 上的 DoIP 帧（协议版本、payload type `0x8001`、源/目标地址、4 B 长度），UDS 层保持不变；用 loopback TCP 跑同一套 pytest，对比 N_Bs/N_Cr 与 TCP 超时差异。参考 [Ch 26 — DoIP 与 SOME/IP](./26-doip-and-someip.md)。
3. **模糊测试**：随机/变异截断、超长、错 SID/子功能/ALFID、乱序 CF、重复 sequence，断言服务端不崩溃且始终返回合法正/负响应或明确传输错误，并记录触发 `0x13/0x31/0x7F` 的变异。

## 自我检核

- [ ] 能说出 `2E F1 90` 在默认会话、扩展未解锁、扩展已解锁但车速 50、扩展已解锁且车速 0 四种状态下的响应。
- [ ] 能画出 `0x27` 状态机，解释 key 错误为何必须重新 `27 01`，以及 `0x36`/`0x37` 各自何时返回。
- [ ] 能区分 ISO-TP FC WAIT（`0x31`）与 UDS `0x78` pending（`7F <SID> 78`），并说明客户端各自怎么等。
- [ ] 能解释 20 B VIN 读写为何是 3 条帧，以及 spy bus 应看到哪些 PCI 字节。
- [ ] 能说明 `0x14` 清除后 `19 02 08` 为空而 `19 02 10` 仍列出三条 `0x50` 的原因。
- [ ] 能指出 `toy_key`、固定计数器 seed、无延迟锁定在生产环境中的安全缺口，并给出替代方向。
- [ ] 能说明 virtual 与真实 `vcan0` 在进程边界、权限和跨进程抓包上的差异，并写出 `guided` 验证路径。

下一站：把同样的诊断节点接到 QEMU Cortex-M 裸机采集与校准/BIST/OTA 故障注入上，见 [练习 C — QEMU Cortex-M 裸机雷达采集](./practice-c-baremetal-radar-acquisition.md) 与 [练习 D — 校准、BIST 与 OTA 故障注入](./practice-d-calibration-bist-ota.md)。
