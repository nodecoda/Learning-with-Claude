# Ch 04 — BLE Link Layer：广播 PDU、CRC24、白化与连接事件

> **目标**：能拆开一个 BLE 广播包，理解前导/接入地址/PDU/CRC、CRC24 与白化，知道连接事件、重传、信道映射如何保证链路可靠。

> **环境**：`.scratch/radar-env/bin/python`，脚本 [`code/04_ble_link_layer.py`](./code/04_ble_link_layer.py) 已实测。

## 为什么需要这个？

BLE Sniffer 抓到的是一串十六进制；如果只知道“这是广播包”，就无法判断：

- 为什么手机不回应？（TxAdd/RxAdd、PDU 类型、长度）
- 为什么 CRC 错？（白化信道、AA、位序）
- 为什么连接后丢包？（事件时序、信道 map、重传）

Link Layer 是 BLE 协议里最“硬”的一层，也是最能在面试中区分“调包侠”和“懂协议”的地方。

## 广播包结构

```text
| Preamble 1B | Access Address 4B | PDU 2..39B | CRC 3B |
               0x8E89BED6 (adv)      header+payload
```

- 广播 PDU header：4-bit PDU type、2-bit RFU、TxAdd、RxAdd、6-bit length。
- 旧广播 payload 最大 37B：AdvA 6B + AdvData 31B（扩展广播可更长）。
- 连接 PDU：LL header + payload，最长 251B（DLE）。
- Access Address：广播固定 `0x8E89BED6`；数据信道每条连接一个随机 AA。

## CRC24：不是普通 CRC32

BLE CRC-24 参数：

```text
width=24, poly=0x00065B, init=0x555555,
refin=true, refout=true, xorout=0
check("123456789") = 0xC25A56
```

直接按 LSB-first 写软件循环时，初值要位反转为 `0xAAAAAA`，多项式反射为 `0xDA6000`。脚本实现：

```python
def crc24_ble(data: bytes) -> int:
    crc = 0xAAAAAA
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc >> 1) ^ 0xDA6000) if (crc & 1) else (crc >> 1)
    return crc & 0xFFFFFF
```

## 数据白化

白化是为了打散长连 0/1，避免直流/时钟恢复问题：

- 7-bit LFSR，多项式 `x^7 + x^4 + 1`；
- 初值 `channel | 0x40`（广播信道 37/38/39 也有各自初值）；
- 对 PDU+CRC 逐位异或，接收端同信道再异或一次还原。

脚本实测白化是可逆的：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/04_ble_link_layer.py
```

```text
crc24_check_123456789=0xC25A56
demo_pdu=D6BE898E020106 crc=0x4ACCEC
whiten_ch37=5B6CDE2F3FA660 roundtrip=True
adv_len=16 type=0 payload_len=14
adv_raw=000EC1B2A3B4C5D6020106FF3412A1B2
channel_map_used=11 first=[0, 1, 2, 3, 4, 5, 6, 7] last=[8, 9, 10]
```

## 连接事件与重传

连接建立后，Central 与 Peripheral 按连接间隔（7.5ms 起）在连接事件里收发：

```text
t=0      Central 发 packet (SN=0)
         Peripheral 回 ACK/空包/数据
t=interval 下一个连接事件（可跳频）
```

- 每个方向有 SN（序列号）与 NESN（期望下一个）；收不到就重传。
- 每次事件可在多个信道/包间调度，直到事件结束或时间用尽。
- 信道 map 由 Central 下发，可屏蔽被 WiFi 占用的信道。
- 150 µs IFS（Inter-Frame Space）是收发切换间隔，吞吐计算必须算。

## PDU 编码与常见错误

| 错误 | 现象 | 排查 |
|---|---|---|
| CRC 位序写反 | Sniffer/对端全部 CRC fail | 用 check value `0xC25A56` 自测 |
| 白化信道用错 | 只有部分信道能过 | 检查 connection event 对应 channel index |
| TxAdd/RxAdd 反 | 手机不认地址/隐私地址 | 看地址类型与 RPA 解析 |
| payload 长度字段错 | 包被截断/丢弃 | 长度是 6-bit，最大 37(legacy) |
| 忽略 IFS | 吞吐估算偏高 | 每包间加 150 µs |
| Access Address 冲突 | 同频干扰/误收 | AA 随机生成并避开广播 AA |

## 底层机制：接收端如何判断“这包是给我的”

1. 前导完成 AGC/位同步；
2. Access Address 匹配（广播 AA 或本连接 AA）；
3. 去白化 + CRC24 校验；
4. 解析 LL header（SN/NESN/MD/长度）；
5. 地址过滤（Public/Random/RPA 解析）；
6. 交给 Host/HCI 或留在 Controller 处理。

所以“抓不到包”与“包抓到了但 CRC 错”是两类问题：前者看频点/天线/前导，后者看 AA/白化/位序/干扰。

## 踩雷集锦

1. **把 CRC24 当成 CRC32 的截断**：多项式、初值、位序都不同。
2. **忘记白化只作用于 PDU+CRC**：前导和 AA 不白化。
3. **误以为广播 payload 是 31 字节**：31B 是 AdvData，AdvA 另占 6B，PDU 最大 37B。
4. **吞吐估算忽略 IFS/事件开销**：理论值会比实际高 10–30%。
5. **信道 map 全 1 就万事大吉**：WiFi 干扰下要动态/静态避开坏信道。

## 动手练习

1. 用 `crc24_ble` 计算 `bytes.fromhex("020106")` 的 CRC，并与脚本输出核对。
2. 改 `whiten` 的 channel 从 37 到 38，观察密文变化，验证再白化一次能还原。
3. 手工构造一个 AdvA=`010203040506`、AdvData=`020106` 的广播 PDU，写出十六进制。

## 本章重点整理

- BLE 包 = 前导 + Access Address + PDU + CRC24；广播 AA 固定。
- CRC24/BLE 检查值 `0xC25A56`；LSB-first 实现用反射初值/多项式。
- 白化是信道相关的可逆异或流；去白化必须用同一信道。
- 连接事件由 interval/信道 map/SN/NESN/重传共同维持。

## 自我检核

- [ ] 能默写广播包四段结构
- [ ] 能解释 CRC24 的 poly/init/check
- [ ] 能说清白化为什么可逆、初值是什么
- [ ] 能列出 3 个 CRC fail 或丢包原因

## 延伸阅读

- **[Bluetooth Core Specification, Vol 6 Part B §2.1](https://www.bluetooth.com/specifications/specs/core-specification/)** — SIG
  - **读哪里**：Packet format、CRC、Whitening、Connection events；本章实现对应这里。
- **[Zephyr Bluetooth Controller](https://docs.zephyrproject.org/latest/connectivity/bluetooth/bluetooth.html)** — Zephyr
  - **读哪里**：LL/PHY 分层与测试；对照开源 Controller 实现。
- **[Nordic DevZone: BLE packet format](https://docs.nordicsemi.com/)** — Nordic
  - **读哪里**：Advertising packet、CRC、whitening 应用笔记；适合配合 Sniffer 看包。

→ [Ch 05 GAP 与连接参数](./05-ble-gap-connection.md)
