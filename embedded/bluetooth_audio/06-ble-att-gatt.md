# Ch 06 — L2CAP、ATT 与 GATT：从 MTU 到通知分片

> **目标**：理解 L2CAP 复用、ATT 操作码与 MTU 协商、GATT 服务/特征/句柄/CCCD，能实现一个最小 GATT Server 并正确分片通知。

> **环境**：`.scratch/radar-env/bin/python`，脚本 [`code/06_ble_att_gatt.py`](./code/06_ble_att_gatt.py) 已实测。

## 为什么需要这个？

很多 BLE 产品问题都出在 GATT 层：

- 手机读不到值：句柄/权限/MTU/服务发现错；
- 通知收不到：CCCD 没使能或 notify 发到了错误句柄；
- 大数据只收到一半：没按 ATT MTU 分片；
- 连上后频繁断：每次 notify 打包太大/太快，Controller 缓冲耗尽。

ATT/GATT 是 BLE 应用开发的主战场，也是面试必问。

## L2CAP、ATT、GATT 的关系

```text
GATT：服务(Service) → 特征(Characteristic) → 值/描述符(Descriptor)
ATT ：客户端/服务器协议：Read/Write/Notify/Indication/MTU Exchange
L2CAP：在 LE 上复用 ATT 固定通道（CID 0x0004）和 SMP（0x0006）等
```

- **ATT** 是协议（opcode + handle + value）。
- **GATT** 是用 ATT 构建的数据模型与过程（服务发现、读写、通知）。
- **L2CAP** 负责把不同上层通道复用到链路层。

## 最小 ATT/GATT 数据模型

典型自定义服务：

| 句柄 | 类型 | 值/权限 |
|---|---|---|
| 0x0010 | Service Declaration | UUID + 0x2800 |
| 0x0011 | Characteristic Declaration | properties + value handle |
| 0x0012 | Battery Level | read/notify |
| 0x0013 | CCCD | read/write（客户端写 0x0001 开 notify） |
| 0x0014 | Characteristic Declaration | read/write |
| 0x0015 | Audio Control Point | write/notify |
| 0x0016 | CCCD | read/write |
| 0x0018 | Device Name | read |

脚本里的 `MiniGattServer` 简化了服务声明，直接维护 `handle -> value`。

## ATT 操作码与 MTU

常用 opcode：

| 值 | 名称 | 方向 |
|---|---|---|
| 0x02/0x03 | Exchange MTU Request/Response | client→server / server→client |
| 0x0A/0x0B | Read Request/Response | client→server / server→client |
| 0x12/0x13 | Write Request/Response | client→server / server→client |
| 0x1B | Handle Value Notification | server→client |
| 0x1D | Handle Value Indication | server→client（要确认） |
| 0x01 | Error Response | 任意 |

默认 ATT MTU 23（净荷 20B）；协商后可到 247（BLE 4.2+ 最大 517，但栈/产品常限 247）。通知/读响应最大净荷 = MTU - 1/3：

- 读响应：opcode 1B，值最大 MTU-1；
- 通知：opcode 1B + handle 2B，值最大 MTU-3。

运行脚本：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/06_ble_att_gatt.py
```

实测输出：

```text
mtu_req=02B900 rsp=03B900 negotiated=185
read handle=0x0012 req=0A1200 rsp=0B57
read handle=0x0015 req=0A1500 rsp=0B001000
read handle=0x0018 req=0A1800 rsp=0B4254417564696F2D3031
write req=121500012000 rsp=13
notify_value=40B mtu=185 chunks=1 lens=[40]
first_chunk=1B1500000102030405060708090A0B0C0D0E0F101112131415161718191A1B1C1D1E1F2021222324252627
```

当 MTU=23 时，40B 值会被分成 2 个 20B 通知；MTU=185 时一次发完。

## 通知分片与流量控制

```python
chunk = mtu - 3
for i in range(0, len(value), chunk):
    send(0x1B, handle, value[i:i+chunk])
```

- 通知不确认，靠连接事件/重传；连续发太快会耗尽 Controller 缓冲。
- 应用层要有**序号/长度/CRC**，否则丢一包无法拼回。
- Indication 需要客户端确认，慢但可靠；音频控制/配置适合 indication 或带 ACK 的自定义协议。
- 大数据（OTA/日志）建议用 GATT Write/Notify + 分片 + 窗口流控（类似 L2CAP CoC/自定义 credit）。

## 服务发现与 CCCD

1. Client 发现 Primary Service（0x2800）；
2. 发现 Characteristic（0x2803）与 Descriptor（0x2902 CCCD）；
3. 写 CCCD=0x0001 使能 Notification，0x0002 使能 Indication；
4. Server 只在 CCCD 使能后发通知。

常见 bug：服务端“以为”客户端会自动收 notify，实际 CCCD 未开；或句柄顺序/发现过程没处理完就写值。

## 踩雷集锦

1. **把 ATT MTU 当 L2CAP MTU**：两者不同层，BLE 常用的是 ATT MTU。
2. **忘记 MTU 协商**：默认 23，长数据总被截断。
3. **Notify 未检查 CCCD**：发了也没人收。
4. **连续 notify 打满缓冲**：Controller 没有流控，应用层要限速/分片。
5. **Read/Write 权限没设**：安全配对后仍返回 ATT Error 0x05/0x0F。

## 动手练习

1. 把脚本的 `MiniGattServer.mtu` 改成 23，重新算 40B 通知的分片数与长度。
2. 增加一个 `0x001A` 特征并测试读/写/未知句柄错误。
3. 设计一个 OTA 控制点：写开始/块/结束，通知进度；画出状态机与错误码。

## 本章重点整理

- L2CAP 复用、ATT 协议、GATT 数据模型三层要分清。
- ATT MTU 默认 23；通知净荷 = MTU-3，读响应 = MTU-1。
- GATT 句柄是扁平表；服务发现/CCCD/权限是产品 must-have。
- 通知要分片 + 序号 + 流控，不能只靠“能发”。

## 自我检核

- [ ] 能画出 GATT 服务/特征/描述符关系
- [ ] 能解释 0x1B 通知与 0x1D 指示的差异
- [ ] 能算 MTU=23/185/247 时的通知净荷
- [ ] 能说出 3 个“手机收不到通知”的原因

## 延伸阅读

- **[Bluetooth Core Specification, Vol 3 Part F](https://www.bluetooth.com/specifications/specs/core-specification/)** — SIG
  - **读哪里**：ATT 操作码、MTU、Error Code；本课脚本的权威定义。
- **[Bluetooth Core Specification, Vol 3 Part G](https://www.bluetooth.com/specifications/specs/core-specification/)** — SIG
  - **读哪里**：GATT 服务/特征/描述符、发现过程、Notification/Indication。
- **[Zephyr GATT Services](https://docs.zephyrproject.org/latest/connectivity/bluetooth/api/gatt.html)** — Zephyr
  - **读哪里**：GATT Server/Client API 与回调；对照厂商 SDK 的 GATT 设计。

→ [Ch 07 BLE 安全与 SMP](./07-ble-security-smp.md)
