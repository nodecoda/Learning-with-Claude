# Ch 23 — UDS 实战

> **目标**：把 ISO 14229-1 的常用服务做成能跑的 UDS server 与 client：会话切换（0x10）、复位（0x11）、seed/key（0x27）、DID 读写（0x22/0x2E）、DTC 读取与清除（0x19/0x14）、例程控制（0x31）、TesterPresent（0x3E），并观察正/负响应、NRC、0x78 pending、超时重试与多帧长度处理。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4 + `python-can 4.7.0`）。virtual 总线只在同一进程内共享，因此 `23_uds_client.py` 在进程内启动 `23_uds_server.py` 的服务端线程；真实 SocketCAN `vcan0` 的跨进程运行与 can-utils 操作标为 `guided`（本机未实测）。

## 为什么需要这个？

读规范和服务表只能让你“认识”UDS；面试和现场要的是能拿诊断仪/脚本对上 ECU 的每一条响应。真实项目里常见的坑几乎都不在“服务号是什么”，而在状态与细节：

- 在默认会话里发 `2E` 写 DID，收到 `7F 2E 7F`，到底是 DID 不支持、没解锁，还是会话不对？
- `27` 请求种子后 key 算错一次，再发 key 还能用同一个 seed 吗？失败多次会怎样？
- 读 17 字节 VIN 的响应为什么分成 FF + CF？请求 `2E` 写 17 字节 VIN 同样要分段。
- 服务端回 `7F 31 78`，客户端该等多久？把 `0x78` 当最终响应会误判失败吗？
- 超时后重试一次，重试的是同一个请求还是重新走会话/安全流程？

这一章把常见服务压缩成一个可读的 server（`23_uds_server.py`，约 300 行）与 client（`23_uds_client.py`），两者都跑在真实的 CAN 帧 + ISO-TP 之上（复用 Ch 22 的 `IsoTpTransport`），再用 31 个请求把正常路径、权限、错误与超时全部走一遍。

## 先建立直觉

先看一次“从默认会话到写 VIN”的诊断对话，时序里每一行都对应一对 CAN 帧（或多帧）：

```text
Tester (0x7E0 →)                                    ECU/Server (→ 0x7E8)
   │  3E 00 (TesterPresent)                            │
   │ ─────────────────────────────────────────────────►│
   │ ◄───────────────────────────────────────────────── │  7E 00
   │  22 F1 90 (ReadDID VIN)                            │
   │ ─────────────────────────────────────────────────►│
   │ ◄── FF/CF 多帧: 62 F1 90 + 17B VIN                 │
   │  10 03 (进入扩展会话)                              │
   │ ─────────────────────────────────────────────────►│  50 03
   │  27 01 (RequestSeed)                               │
   │ ─────────────────────────────────────────────────►│  67 01 <4B seed>
   │  27 02 <key>                                       │
   │ ─────────────────────────────────────────────────►│  67 02 (解锁成功)
   │  2E F1 90 + 17B VIN (多帧请求)                     │
   │ ─────────────────────────────────────────────────►│  6E F1 90
   │  2E F1 90 需要在“扩展会话 + 已解锁”才接受           │
   │  14 FF FF FF (ClearDTC)                            │
   │ ─────────────────────────────────────────────────►│  54
```

这张图里的三个竖线边界就是本章的三层：

1. **CAN/ISO-TP 层**：帧怎么切、怎么流控、怎么等 FC（Ch 22）。
2. **UDS 状态层**：当前会话、是否解锁、seed 是否有效、失败次数。
3. **服务处理层**：DID 表、DTC 表、例程表、长度与权限校验。

## 底层机制：它是怎么运作的？

### 服务端的状态与数据

`UdsServer` 的成员很少，但每一个都对应状态机的一部分：

| 状态 | 初值 | 何时改变 | 影响 |
|---|---|---|---|
| `session` | `0x01` 默认 | `0x10` 切换、`0x11` 复位 | 决定服务是否允许、换会话清安全状态 |
| `unlocked` | `False` | `0x27` key 正确置 True；换会话、复位、任何失败尝试后清 False | `0x2E`、`0x14` 等需要安全访问的服务 |
| `seed` | `None` | `27 01` 生成；`27 02` 后无论成败都清空 | 防止重放同一个 seed；未请求 seed 就发 key → NRC 0x24 |
| `key_attempts` | 0 | 每次错误 key 加 1；成功或换会话清零；≥3 时拒绝新 seed（NRC 0x36） | 限制暴力尝试（演示级，不含延迟计时） |
| `dids` | VIN、序列号、软件版本、雷达配置 | `0x2E` 成功后更新可写 DID | `0x22` 读取、`0x2E` 校验长度与权限 |
| `dtcs` | 3 条演示 DTC + 状态字节 | `0x14` 清零状态 | `0x19 0x02` 按掩码过滤 |

DID 表（与脚本一致）：

| DID | 内容 | 长度 | 读权限 | 写权限 |
|---|---|---|---|---|
| `0xF190` | VIN | 17 B ASCII | 默认会话可读 | 仅扩展会话 + 解锁 |
| `0xF18C` | ECU 序列号 | 16 B ASCII | 默认会话可读 | 只读（写返回 NRC 0x31） |
| `0xF195` | 软件版本 | 8 B ASCII | 默认会话可读 | 未提供写入口 |
| `0x0100` | 雷达配置（演示） | 4 B | 默认会话可读 | 仅扩展会话 + 解锁 |

初始 DTC 表：`C1 00 01`（status 0x09：testFailed+confirmed）、`C1 00 02`（0x2F）、`C1 00 03`（0x08）。`0x19 0x02 0x08` 按 confirmedDTC 位筛出这三条；`0x14 0xFF 0xFF 0xFF` 把状态全部清成 0x00 后，同样的读取返回 `59 02 FF`（只有 availability mask，没有 DTC 记录）。

#### seed/key 演示实现

脚本里的 `toy_key(seed)`：

```python
def toy_key(seed: bytes) -> bytes:
    v = int.from_bytes(seed, "big")
    v = ((v * 0x9E3779B1) & 0xFFFFFFFF) ^ 0xA5A5A5A5
    v ^= v >> 13
    return (v & 0xFFFFFFFF).to_bytes(4, "big")
```

种子来自递增计数器而不是真随机数，算法是公开可逆的 32-bit 变换。**这只能演示“先请求种子、再按算法回密钥、成功才解锁”的流程**，不能用于量产：真实实现需要密码学安全算法、TRNG/熵源、每会话/每请求唯一 seed、失败延迟与锁定、密钥在受保护存储中，并在会后清解锁状态。面试时主动说明“这是演示状态机的玩具算法”，比把它讲成“安全访问”更加分。

### 服务端请求处理与 NRC 选择

`UdsServer.dispatch()` 按 SID 分派，返回 0/1/多个响应（`0x78` 的慢例程返回两个响应）。关键规则与脚本对应关系：

| 场景 | 脚本行为 | 响应 |
|---|---|---|
| 长度不足/多余 | `0x10` 长度≠2、`0x22` 长度≠3、`0x2E` 长度<4 等 | `7F SID 13` |
| 子功能不支持 | `0x10 0x04`、`0x31` 非 01/03 等 | `7F SID 12` |
| 服务不在当前会话 | 默认会话写 DID、清 DTC、安全访问、例程 | `7F SID 7F` |
| 未知 DID / 只读 DID 写 / 未知例程 | `0x22 0xABCD`、`2E F1 8C`、`31 01 99 99` | `7F SID 31` |
| 未解锁 | 扩展会话但未解锁时写 DID 或清 DTC | `7F SID 33` |
| seed/key 顺序错 | 未 `27 01` 直接 `27 02` | `7F 27 24` |
| key 错误 | `27 02` 校验失败 | `7F 27 35`（并把 seed 清空、次数加 1） |
| 尝试过多 | `key_attempts >= 3` 时再 `27 01` | `7F 27 36` |
| 不支持的服务 | SID 0x99 | `7F 99 11` |
| 成功 | 按服务返回 `[SID+0x40, ...]` | 正响应 |
| 抑制正响应位 | `3E 80`、`10 83` 时 `suppress=1` | 不返回任何响应（Tester 不应等待最终响应） |

> 会话/安全要求是**项目相关**的。某些 ECU 允许默认会话请求 seed，某些把 `0x14` 放在默认会话，某些要求 `0x31` 也要安全解锁。脚本的选择是为了把状态机演示清楚；量产时以诊断规范（CDD/ODX/诊断矩阵）为准，不要拿 demo 当通用规范。

#### 0x78 pending 的实现方式

`0x31 0x01 0xFF 0x00`（慢例程）在 `_svc_routine()` 里返回两个响应：

```python
return [neg(sid, 0x78), bytes([0x71, 0x01, 0xFF, 0x00, 0x00])]
```

服务循环先发 `7F 31 78`，`time.sleep(0.15)` 模拟处理耗时，再发最终正响应。客户端 `request()` 收到 `7F xx 78` 时：

- 不把它当最终响应，记录到 `pending` 列表；
- 重新把 deadline 延长一个 `timeout`（对应 P2* 的语义，脚本用 0.5 s 代替规范里通常更大的 P2*）；
- 继续等最终响应；只有正响应或非 0x78 的负响应或总超时才结束。

这套逻辑避免了真实的典型 bug：把 `0x78` 当结果直接判失败，或者重发请求导致例程被执行两次。

## 客户端/服务端怎么跑

两个文件都在 `embedded/mmwave_radar/code/`：

- `23_uds_server.py`：`UdsServer` 类 + 可单独运行的服务循环（`--interface virtual|socketcan --channel ... --seconds N`）。
- `23_uds_client.py`：`UdsClient.request(req, timeout, retries)`，启动服务端线程，然后在同一进程的 virtual 总线上跑完整场景。

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/mmwave_radar/code/23_uds_client.py
```

`python-can` 的 `virtual` 总线是基于进程内 channel 注册表实现的，**跨进程不连通**。所以 client 脚本内部用线程启动 server；单独运行 `23_uds_server.py` 只能用来检查启动/退出和 socketcan 监听，不能和另一个进程里的 virtual client 通信。

**实测输出**（2026-12-23，`python-can 4.7.0`，virtual；长行按原样保留）：

```text
== Ch 23 UDS demo: python-can 4.7.0, interface=virtual ==
server: req=0x7E0 resp=0x7E8 session=0x01
[01] TesterPresent (default session): req=3E 00 -> resp=7E 00 (2B)
[02] ReadDataByIdentifier 0xF190 (VIN): req=22 F1 90 -> resp=62 F1 90 4C 53 56 41 4D 34 31 38 37 43 32 31 38 34 33 32 31 (20B)
[03] WriteDataByIdentifier 0xF190 in default session: req=2E F1 90 58 58 58 58 58 58 58 58 58 58 58 58 58 58 58 58 58 -> resp=7F 2E 7F (3B) NRC=serviceNotSupportedInActiveSession
[04] SecurityAccess in default session: req=27 01 -> resp=7F 27 7F (3B) NRC=serviceNotSupportedInActiveSession
[05] DiagnosticSessionControl extended (0x03): req=10 03 -> resp=50 03 (2B)
[06] RequestSeed (extended): req=27 01 -> resp=67 01 13 35 AE CE (6B)
[07] SendKey wrong (03 A2 82 E0): req=27 02 03 A2 82 E0 -> resp=7F 27 35 (3B) NRC=invalidKey
[08] Retry: RequestSeed: req=27 01 -> resp=67 01 14 36 B1 CF (6B)
[09] Retry: SendKey (key=6C F2 05 31): req=27 02 6C F2 05 31 -> resp=67 02 (2B)
[10] WriteDID 0xF190 new VIN (multi-frame request): req=2E F1 90 4C 53 56 41 4D 34 31 38 37 43 39 39 39 39 39 39 39 -> resp=6E F1 90 (3B)
[11] ReadDID 0xF190 readback: req=22 F1 90 -> resp=62 F1 90 4C 53 56 41 4D 34 31 38 37 43 39 39 39 39 39 39 39 (20B)
[12] WriteDID 0x0100 radar config (4B): req=2E 01 00 03 01 00 64 -> resp=6E 01 00 (3B)
[13] ReadDID 0xF18C serial: req=22 F1 8C -> resp=62 F1 8C 52 44 52 32 34 41 30 30 30 30 31 32 33 34 35 36 (19B)
[14] WriteDID 0xF18C read-only: req=2E F1 8C 41 41 41 41 41 41 41 41 -> resp=7F 2E 31 (3B) NRC=requestOutOfRange
[15] RoutineControl 0x0201 radar self-test: req=31 01 02 01 -> resp=71 01 02 01 00 (5B)
[16] RoutineControl 0xFF00 slow (expect 0x78 pending): req=31 01 FF 00 -> pending=7F 31 78 | resp=71 01 FF 00 00 (5B)
[17] ReadDTCInformation 0x02 mask=0x08: req=19 02 08 -> resp=59 02 FF C1 00 01 09 C1 00 02 2F C1 00 03 08 (15B)
[18] SessionControl default (0x01): req=10 01 -> resp=50 01 (2B)
[19] ClearDTC in default session: req=14 FF FF FF -> resp=7F 14 7F (3B) NRC=serviceNotSupportedInActiveSession
[20] SessionControl extended (0x03): req=10 03 -> resp=50 03 (2B)
[21] ClearDTC: RequestSeed: req=27 01 -> resp=67 01 15 37 B4 D0 (6B)
[22] ClearDTC: SendKey (key=9D 0B 1E 0A): req=27 02 9D 0B 1E 0A -> resp=67 02 (2B)
[23] ClearDTC 0xFFFFFF (extended+unlocked): req=14 FF FF FF -> resp=54 (1B)
[24] ReadDTCInformation after clear: req=19 02 08 -> resp=59 02 FF (3B)
[25] ReadDID unknown 0xABCD: req=22 AB CD -> resp=7F 22 31 (3B) NRC=requestOutOfRange
[26] Unsupported service 0x99: req=99 -> resp=7F 99 11 (3B) NRC=serviceNotSupported
[27] ECUReset hardReset (0x11 0x01): req=11 01 -> resp=51 01 (2B)
[28] SecurityAccess after reset (session back to default): req=27 01 -> resp=7F 27 7F (3B) NRC=serviceNotSupportedInActiveSession
[29] TesterPresent suppressed (0x3E 0x80): req=3E 80 -> <timeout after 100 ms, attempts=1>
[30] TesterPresent after suppressed: req=3E 00 -> resp=7E 00 (2B)
[31] No-response address 0x7E1 (timeout=100ms, retries=1, elapsed=201ms): req=3E 00 -> <timeout after 100 ms, attempts=2>
```

挑几条输出解释，其余对应前文规则：

- **[02] 20 字节响应**：`62 F1 90` + 17 字节 VIN，超过 7 字节，走 FF + 2 个 CF；客户端 `IsoTpTransport.recv()` 自动回 FC 并重组，所以 print 看到的已经是 20 字节 UDS 负载。
- **[03]/[04] 会话不匹配**：默认会话里 `2E` 与 `27` 都被 `7F xx 7F` 拒绝；[05] 切到扩展会话（`50 03`）后才进入安全访问流程。
- **[06]→[09] seed/key**：先 `27 01` 拿 seed（6 字节响应 = `67 01` + 4B seed）；错误 key 返回 `7F 27 35` 且 seed 作废；[08] 重新请求 seed 后正确 key 返回 `67 02` 解锁。
- **[10]/[11] 多帧请求与多帧响应**：`2E F1 90` + 17B VIN 共 20 字节，请求侧先 FF+CF，服务端回 `6E F1 90`（3B 单帧）；随后 `22 F1 90` 返回新 VIN。
- **[14] 只读 DID**：`F18C` 存在但不在可写表，返回 `7F 2E 31`；若 DID 根本不存在同样 `0x31`，若存在且可写但未解锁则是 `0x33`。
- **[16] 0x78 pending**：客户端记录 `pending=7F 31 78` 后继续等，最终收到 `71 01 FF 00 00`（5B）。
- **[17]→[24] DTC 生命周期演示**：初始 3 条 DTC 都带 confirmedDTC 位（0x09/0x2F/0x08），mask=0x08 全部命中；清除需要扩展会话 + 解锁，清除后响应 `59 02 FF` 只剩 availability mask。
- **[27]/[28] ECUReset 清状态**：`11 01` 正响应 `51 01` 后回到默认会话并清解锁；此时再请求 seed 得到 `7F 27 7F`，验证“复位后状态回到默认”。
- **[29]/[30] 抑制正响应**：`3E 80` 的 suppressPosRsp 位让服务端不回帧，客户端等 100 ms 超时；接着普通 `3E 00` 正常返回，说明总线/服务端还活着。
- **[31] 超时重试**：把请求发到没人应答的 `0x7E1`，客户端 `timeout=100ms, retries=1`，两轮等待后总耗时约 201 ms，`attempts=2`，返回超时而不是无限阻塞。

## 与 SocketCAN / can-utils 的对照（guided）

virtual 总线适合验证协议逻辑；真实 Linux 台架上换成 SocketCAN 就能用 `candump`/`cansend`/`isotpsend` 旁路观察。以下命令需要 `vcan` 内核模块、创建 link 的权限与 can-utils，本机未实测：

```bash
# 1) 建虚拟 CAN 接口（或换成真实 can0）
sudo modprobe vcan
sudo ip link add dev vcan0 type vcan
sudo ip link set up vcan0

# 2) 开一个终端抓包
candump vcan0

# 3) 手工发一条单帧 UDS 请求：3E 00 -> 7E 00（经典帧 8 字节，剩余填 CC）
cansend vcan0 7E0#023E00CCCCCCCCCC
# 预期抓包：7E0#023E00CCCCCCCCCC 之后 7E8#027E00CCCCCCCC（若服务端监听 0x7E0/0x7E8）
#    若是 10 03 -> 50 03，则发送 7E0#021003CCCCCCCCCC

# 4) 多帧诊断用 can-utils 的 ISO-TP 工具（参数与版本相关，按 man page 核对）
#    isotpsend -s 7E0 -d 7E8 vcan0 <<< "22F190"
#    isotprecv -s 7E0 -d 7E8 vcan0
```

注意 `cansend` 一次只发一帧：`10 03` 是单帧（`02 10 03` + 5 字节填充），可以直接发；`2E F1 90` + 17B VIN 需要 ISO-TP 分段，手写 `cansend` 逐帧发 CF 很容易漏 FC/SN，实用上交给 `isotpsend` 或自写工具。`23_uds_server.py` 支持 `--interface socketcan --channel vcan0`；要在 SocketCAN 上跑客户端，需要把 `23_uds_client.py` 里的 `can.Bus(...)` 换成 `interface="socketcan"` 并用两个独立进程运行（`virtual` 的进程内线程方式不适用），这部分未在本机实测。

## 对比与取舍

| 维度 | 本章 virtual 方案 | SocketCAN + vcan0 | 真实 CAN 接口 + ECU |
|---|---|---|---|
| 跨进程/跨机 | 否（进程内 channel） | 同机跨进程 | 是 |
| 需要权限/硬件 | 否 | 创建 link 需权限；vcan 不需硬件 | 需 CAN 接口、120Ω 终端、正确位定时 |
| 协议层覆盖 | ISO-TP/UDS 状态机、错误/超时 | 同上 + 内核 SocketCAN 收发 | 同上 + ACK/仲裁/错误帧/物理层 |
| 适合阶段 | 开发、CI、教学复现 | 驱动/诊断集成初测 | 台架/HIL/实车 |
| 常见坑 | virtual 不模拟 ACK/错误帧；不能跨进程 | 忘记 `ip link set up`；MTU/DLC/过滤 | 波特率/采样点、终端电阻、ECU 休眠/唤醒 |

## 踩雷集锦

- **错误直觉：`2E` 被 `7F` 拒绝就是 DID 不支持，换 DID 再试。**
  正确认识：先看 NRC。`0x7F` 是“服务在当前会话不支持”（需要先 `10 03`），`0x33` 是“未解锁/安全等级不够”，`0x31` 才是 DID 不存在/不可写/例程不支持；`0x13` 是长度/格式不对。把 NRC 分成“会话、安全、范围、格式”四类，定位会快很多。
- **错误直觉：key 算错一次，改一下还能用同一个 seed 重试；多试几次没关系。**
  正确认识：失败后 seed 应作废，必须重新 `27 01` 请求新 seed；连续失败计数用于锁定（`0x36`/`0x37`）。demo 把 `key_attempts` 阈值设为 3，达到后连新 seed 都拒绝；换会话或复位也会清空安全状态。
- **错误直觉：收到 `7F <SID> 78` 就说明请求失败，或者直接重发请求。**
  正确认识：`0x78` 是 response pending，客户端应延长等待（P2*）继续收最终响应；重发请求可能让例程/写操作执行两次。反过来，服务端也不应在发出最终响应前允许另一个请求把会话状态改乱（真实协议栈要做请求排队/取消）。
- **错误直觉：`3E 80` 就是想省一条响应，客户端等不到再说；写 DID 的数据长度差几个字节没关系。**
  正确认识：suppressPosRsp 位让服务端**不返回**正响应，客户端不应为它等超时；多帧 DID 的数据长度由 DID 定义（VIN 17B、配置 4B），长度不符要在写之前就按 `0x13` 拒绝，不能截断或补零后写入。大于 7B 的请求/响应必须走 ISO-TP（Ch 22），不要假设一条 CAN 帧装得下。
- **错误直觉：virtual 总线上跑通，就等于真实 ECU 能通。**
  正确认识：virtual 不模拟 ACK/位定时/错误帧；真实台架还要核对 CAN ID、波特率、采样点、终端电阻、ECU 是否在默认会话响应、功能寻址 0x7DF 与物理寻址 0x7E0 的差别，以及诊断仪自身的 P2/P2* 配置。

## 进阶：再往深一层

- **更多服务**：`0x2F` InputOutputControlByIdentifier（强制/释放 IO，做产线测试）、`0x28` CommunicationControl、`0x85` ControlDTCSetting、`0x3D` WriteMemoryByAddress、`0x19` 各子功能（`0x01` 数量、`0x04` 快照、`0x06` 扩展数据）。把本章 `dispatch()` 扩展时，先画“会话 × 安全 × 长度 × 范围”的判定顺序，再写 handler，能避免 NRC 优先级混乱。
- **功能寻址与抑制响应**：功能请求通常发到 `0x7DF`，多个 ECU 可能同时响应；功能请求一般不希望多帧流控，诊断仪靠 ID 区分 ECU。`0x10`、`0x11`、`0x3E` 的 suppress 位、`0x27` 的 seed 请求在广播场景下的行为要按 ISO 14229-1 与 OEM 规范处理。
- **S3 与 TesterPresent 的真实节奏**：非默认会话通常需要 Tester 每 2–3 s 发一次 `3E 00`，S3 超时典型在 5 s 量级（可配置）；标定/刷写工具还要处理 ECU 复位、网关路由、休眠唤醒。demo 没有实现自动 S3 计时，练习里可以补一个计时线程，过期自动回默认会话。
- **AUTOSAR DCM 分层**：`CanTp` 负责 ISO-TP，`PduR` 路由，`Dcm` 负责 UDS 会话/安全/服务、`Dem` 提供 DTC、`NvM` 持久化。本章 server 相当于把 Dcm 的逻辑压缩进一个类；读 AUTOSAR DCM 规范时，可以把 `DcmDsl`（会话/安全/定时器）与 `DcmDsd`（服务分派）映射到 `_svc_*` 与 `dispatch()`。
- **安全访问的演进**：传统 `0x27` seed/key 正被基于证书的 `0x29` Authentication（ISO 14229-1:2020 引入）补充；DoIP 场景还可能叠加 TLS（Ch 26）。不管用哪种，**不要在代码里硬编码密钥/算法即安全**，要配合密钥管理、诊断防火墙和访问日志。

## 动手练习

1. 在 `_svc_security()` 里增加 `key_attempts >= 3` 后的一段时间锁定（NRC 0x37），并增加 `0x11`/`0x10` 复位时清零；再让客户端在第 4 次失败后观察 `7F 27 36/37`。
2. 实现 `0x19 0x04 <DTC 3B>` 的冻结帧读取，把 DTC 的 status、快照字段与 `0x19 0x02` 对照；再实现 `0x19 0x0A` 返回支持列表。
3. 在 `dispatch()` 中加一个 `0x2F` 演示例程，要求扩展会话 + 解锁，观察未解锁时 `0x33` 与会话不对时 `0x7F` 的优先顺序；设计一张“检查顺序”表。
4. 让客户端在 `27 02` 失败后不重新 `27 01`、直接重发 key，观察服务端返回 `0x24`；思考真实测试仪应该怎样恢复会话。
5. 把 `0x3E` 做成后台线程每 2 s 发一次，再在服务端实现 S3 计时（超时回默认会话）；对比开/关 TesterPresent 时发送 `2E` 的响应。
6. （`guided`）在 `vcan0` 上用 `23_uds_server.py --interface socketcan --channel vcan0` 与一个改成 socketcan 的客户端进程跑通 `10 03 → 27 01 → 27 02 → 22 F1 90`，并用 `candump -L vcan0` 保存日志。

## 本章重点整理

- UDS 是请求-响应协议：请求 `[SID,...]`，正响应 `[SID+0x40,...]`，负响应 `7F SID NRC`；NRC 先按会话/安全/范围/格式分类，再定位代码。
- 会话（0x10）决定服务可用性；换会话与 ECUReset（0x11）会清安全解锁状态；安全访问（0x27）是“请求 seed → 发送 key → 置解锁”的状态机，失败后 seed 作废并累计次数。
- 示例服务：0x3E 保活（支持 suppress 位）、0x22/0x2E 读写 DID（可写 DID 需要扩展会话 + 解锁、长度匹配）、0x19 按 mask 读 DTC、0x14 清 DTC、0x31 启动/查询例程、0x11 复位。
- 0x78 pending 是 UDS 层响应，客户端要延长等待到最终响应；它与 ISO-TP 的 FC WAIT 不是一回事。
- 大于 7 字节的请求与响应走 ISO-TP（Ch 22）；20 字节 VIN 读写的请求/响应都会触发 FF/CF 与流控。
- `python-can` virtual 只在进程内共享；真实 SocketCAN 用 `vcan0`/`can0` 跨进程，`candump`/`cansend`/`isotpsend` 是常用旁路工具（本章命令为 `guided`）。

## 自我检核

- [ ] 不看代码，能说出 `2E F1 90` 在默认会话、扩展未解锁、扩展已解锁三种状态下的响应分别是什么。
- [ ] 能画出 0x27 的 seed/key 状态机，并说明 key 错误后为什么必须重新 `27 01`。
- [ ] 能解释 `0x13/0x24/0x31/0x33/0x35/0x78/0x7F` 分别对应本章哪个场景，以及它们属于哪类错误。
- [ ] 能说明 `3E 80` 与 `3E 00` 的差别，以及客户端为什么不应为 `3E 80` 等响应。
- [ ] 能解释 VIN 读取响应的 20 字节怎样经过 ISO-TP 变成多条 CAN 帧，以及写 VIN 请求为什么也是多帧。
- [ ] 能说出 ECUReset 后至少三项被重置的状态，并解释 `[28]` 为什么又收到 `7F 27 7F`。
- [ ] 能指出 virtual 总线与真实 SocketCAN/实车台架在验证范围上的三个差异，并说明如何补测（`guided` 命令）。

## 延伸阅读

- **[ISO 14229-1:2020 — Road vehicles — Unified diagnostic services (UDS) — Part 1: Application layer](https://www.iso.org/standard/72439.html)**
  - **读哪里**：服务定义（0x10/0x11/0x14/0x19/0x22/0x27/0x2E/0x31/0x3E）、NRC 列表、会话与安全访问、定时参数（P2/P2*/S3）。
  - **能学到什么**：本章每个响应码与状态转移的规范依据；量产实现遇到边界时以它和 OEM 诊断规范为准。
  - **前提**：先跑完 `23_uds_client.py` 并读过 Ch 22 的 ISO-TP。
- **[CSS Electronics — UDS Explained: A Simple Intro](https://www.csselectronics.com/pages/uds-protocol-tutorial-unified-diagnostic-services)**
  - **读哪里**：UDS 帧格式、会话/安全、常用服务与 NRC 的图解。
  - **能学到什么**：用另一套可视化把 31 条实测请求串成整体，适合面试前复述。
  - **前提**：已知道正/负响应格式。
- **[AUTOSAR Classic Platform — Specification 文档集（DCM / CanTp / Dem）](https://www.autosar.org/standards/classic-platform/)**
  - **读哪里**：DCM 的 DSL/DSD 配置、会话与安全状态机、P2/P2* 与 S3 定时器；CanTp 的流控与超时。
  - **能学到什么**：把本章的类结构映射到 AUTOSAR 分层，理解量产项目里 UDS 与 ISO-TP、DEM 的接口边界。
  - **前提**：对本章服务状态机已有直观认识；规范文档较长，按章节检索。
- **[Linux Kernel Documentation — SocketCAN / ISO-TP](https://docs.kernel.org/networking/can.html)**
  - **读哪里**：SocketCAN 原始/广播 socket、ISO-TP socket 的配置与示例。
  - **能学到什么**：把 `23_uds_server.py --interface socketcan` 的路径接到内核实现，理解真实 SocketCAN 的收发与错误帧行为。
  - **前提**：有 Linux socket 经验；`vcan`/权限相关实验标 `guided`。
- **[linux-can/can-utils](https://github.com/linux-can/can-utils)**
  - **读哪里**：`candump`、`cansend`、`isotpsend`、`isotprecv` 的用法与源码。
  - **能学到什么**：台架调试与抓包的真实工具链；读 `isotpsend` 源码可对照本章的 ISO-TP 状态机。
  - **前提**：已能创建 `vcan0` 或接入真实 CAN 接口（本机未实测）。

下一章把 0x34/0x36/0x37 与 0x31 的擦除/校验串起来：镜像怎样安全写入另一个分区、签名在哪一步校验、断电与回滚如何保证不变砖。

→ [Ch 24 OTA 与 Bootloader](./24-ota-and-bootloader.md)
