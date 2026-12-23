# 练习 A — BLE 链路与 GATT 仿真

## 目标

把 Ch 03–07 的广播 PDU、CRC24、白化、连接、MTU、ATT 读写、通知分片和 OOB 配对串成一个可测试的 Python 外设模型；用 pytest 锁住协议行为。

## 背景与动机

真实 BLE 开发经常在“空中包—连接—GATT—配对”之间来回跳：广播包长度不对、CRC/白化写反、MTU 协商后通知仍按 20 字节切、写控制点没返回 `0x13`、配对失败却继续通知。这个练习让你不依赖开发板，也能把协议状态机和字节布局跑通。

## 任务规格

1. 实现 `crc24_ble(data)`，要求 `crc24_ble(b"123456789") == 0xC25A56`；
2. 实现 `whiten(data, channel)`，对同一信道做两次白化应还原；
3. 编码/解码 legacy 广播 PDU：6 字节地址 + 完整/短名 AD（type `0x09`），长度字段正确；
4. 实现 `BlePeripheral`：
   - `ADVERTISING → CONNECTED`，非法状态迁移抛异常；
   - ATT MTU 协商：范围钳制到 23–247，返回 `0x03` + 2 字节 MTU；
   - ATT 读/写：已知 handle 返回 `0x0B`/`0x13`，未知 handle 返回错误 `0x01` + handle + `0x02`；
   - `notify`：按 `MTU-3` 分片，返回 ATT 通知 PDU 列表；
   - `oob_passkey`：用 HMAC-SHA256 派生 6 位数字，`pair` 用常量时间比较；
5. 写 pytest 覆盖 CRC、白化、广播 roundtrip、MTU/读写、通知分片、错误 handle、配对成功/失败和 demo 计数。

## 如果你卡住了

- 先对照 Ch 04 的广播 PDU 图：`[header 2B][AdvA 6B][AD structures...]`；header 长度字段是 payload 字节数（不含 header）。
- CRC24/BLE 初始值是 `0xAAAAAA`，多项式 `0xDA6000`，LSB-first；先用 spec check value `"123456789"` 验证再写其余。
- 白化是 LFSR 与数据逐 bit 异或，LFSR 初值低 6 位放 channel、bit6 置 1；它是对合操作，`whiten(whiten(x)) == x`。
- MTU 23 时最大通知 payload 是 `23-3=20` 字节（opcode 1 + handle 2）；MTU 185 时是 182 字节，所以 60 字节只需 1 片。
- OOB passkey 不是安全协议实现，只是用 HMAC 模拟“带外共享秘密”的可测模型；不要把它当成真实 SMP 配对。

## 完整参考解答

代码：[`code/practice_a_ble_sim.py`](./code/practice_a_ble_sim.py)，测试：[`code/practice_a_test.py`](./code/practice_a_test.py)。

运行：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/practice_a_ble_sim.py
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python -m pytest -q \
  embedded/bluetooth_audio/code/practice_a_test.py
```

实测输出：

```text
adv_len=21 addr=D6:C5:B4:A3:B2:C1 crc=0x56F810
whiten_roundtrip=True
demo={'mtu': 185, 'name': 'BT-Audio-01', 'write_ok': True, 'notify_chunks': 1, 'notify_lens': [60], 'paired': True, 'events': 5}
events=connect | mtu=185 | write:0x0015 | notify:0x0015:1 | pair_ok
```

测试结果：`8 passed`（练习 A）。

关键点：

- 广播地址在脚本里按 BLE 空中字节序存储，打印时反转成常见显示序 `D6:C5:B4:A3:B2:C1`；
- CRC 对 header+payload 计算，结果为 `0x56F810`（不同 PDU 内容数值会变，不是固定常数）；
- 通知分片大小由协商后的 MTU 决定：演示中 MTU=185，60B 只需 1 片；若 MTU=23，`test_write_control_point_and_notify_fragmentation` 验证 40B 会切成 `[20,20]`；
- `pair` 失败时不会把 `paired` 置 True，也不会静默继续。

## 验收标准

- [ ] `pytest` 8 项全过，且从仓库根目录运行也能导入同目录模块；
- [ ] CRC24 check value、白化对合、广播 PDU 长度、ATT 错误格式都有断言；
- [ ] MTU=23 时 40B 通知切成 `[20, 20]`；MTU=185 时 60B 只切 1 片；
- [ ] 配对成功/失败都覆盖，失败不改变 `paired`；
- [ ] 事件日志顺序能解释：连接 → MTU → 写控制点 → 通知 → 配对。

## 常见错误与排查

| 现象 | 可能原因 | 排查 |
|---|---|---|
| CRC 不等于 `0xC25A56` | 初值/多项式/bit 顺序错 | 先只跑 `"123456789"`，确认 LSB-first |
| 广播解码长度错 | header 长度含/不含 payload 混淆 | 打印 header、payload、AD 长度 |
| 通知只发 20B | 尚未协商 MTU 或仍用默认 23 | 检查 MTU 请求/响应字节序（little-endian） |
| 未知 handle 没报错 | 直接返回空值 | 按 opcode + handle + error code 组装 |
| 配对总失败 | nonce/secret/HMAC 输入顺序不一致 | 固定 nonce 与 passkey 做单测 |

## 数据流图

```text
adv_pdu() ──encode_adv_pdu──> raw bytes ──decode_adv_pdu──> {type,address,ad,crc}
                                      │
                                      └─ whiten(ch) ──> 空中白化字节 ── whiten(ch) ──> 原字节

ATT 请求 ──> BlePeripheral.att_request ──> 响应 PDU ──> 更新 events/values
notify(handle, value) ──> chunks of (MTU-3) ──> ATT 通知 PDU 列表
```

注意：广播 PDU 的 header 长度只算 payload（地址 + AD），不含 header 本身；ATT 的 handle 在 PDU 中是小端 2 字节。

## 扩展挑战

1. 增加 `ATT_FIND_INFO`/`ATT_READ_BY_TYPE` 的模拟，支持服务发现；
2. 把通知分片改成流式生成器，避免一次构造大列表；
3. 给配对增加“失败次数/超时”状态，模拟 SMP 超时断连。

## 自我检核

- [ ] 能解释广播 PDU 的 header 长度字段和 AD 结构长度
- [ ] 能独立算出 CRC24 check value
- [ ] 能解释 MTU 与通知分片大小关系
- [ ] 能说出 `volatile` 不相关但状态机非法迁移为什么要拒绝

→ [Ch 10 Cortex-M 与 MCU 平台](./10-cortex-m-and-mcu-families.md)
