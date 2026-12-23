# Ch 09 — BLE Profile 与产品：把服务设计成可维护的协议

> **目标**：理解标准 GATT 服务与自定义服务的边界，掌握 Battery/DIS/HID/自定义控制点的设计取舍，能把 BLE 服务映射到产品状态机。

> **环境**：`.scratch/radar-env/bin/python`，脚本 [`code/09_ble_profiles.py`](./code/09_ble_profiles.py) 与 [`code/28_ble_product_fw.py`](./code/28_ble_product_fw.py) 已实测。

## 为什么需要这个？

“会写 GATT server”和“能设计产品协议”差很远：

- 标准服务（电池/设备信息/HID）让手机系统自动识别；
- 自定义服务要考虑版本、权限、MTU、重连、通知频率；
- 控制点协议要考虑幂等、错误码、分片、超时、并发操作；
- 状态机要覆盖广播/连接/配置/音频/低电/DFU/故障。

## 常见服务与特征

脚本实测：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/09_ble_profiles.py
```

```text
uuid   service                     characteristic           access                use
0x180F Battery Service             Battery Level            read/notify           电量百分比
0x180A Device Information          Manufacturer/Model/FW    read                  产测与固件版本
0x1812 HID over GATT               Report/Input/Output      read/write/notify     键盘鼠标/遥控器
0x181A Environmental Sensing       Temperature/Humidity     read/notify           传感器节点
0x181C User Data                   Name/age                 read/write            穿戴设备
0x184E Audio Input Control         Gain/Mute                read/write/notify     LE Audio 麦克风
0x184F Volume Control              Volume/Offset            read/write/notify     耳机音量
custom service 128-bit: 尽量一个 service 聚合相关特征；控制点用 write + notify 回报状态
product rule: 广播包只放必须信息(<=31B legacy)；大信息走 GATT；连接参数按业务/功耗选择
```

- **标准服务**：优先用 SIG 定义，手机/系统有原生 UI 或识别。
- **自定义 128-bit UUID**：用于控制点、配置、OTA、调试；要有版本字段。
- **只读信息**（型号/固件版本）放 DIS；**易变状态**（电量/温度）用 read + notify。
- **控制点**（音量/ANC/DFU）用 write + notify/indication 回报结果，带命令 ID/错误码。

## 自定义服务设计模板

```text
Service: Audio Control (128-bit UUID, version=1)
├─ Control Point (write + notify)
│    cmd: SET_CODEC / SET_ANC / START_OTA / REBOOT
│    payload: [ver][cmd][seq][len][...]
│    response: [ver][cmd][seq][status][data...]
├─ Status (read + notify)
│    state: ADV/CONNECTED/STREAMING/DFU/FAULT
│    codec, battery, error
└─ Capabilities (read)
     supported codecs/ANC modes/MTU/version
```

设计要点：

- **长度/版本**：首字节 version，避免未来扩展破坏旧 App；
- **幂等**：重复写同一命令不能重复启动 OTA；
- **分片**：大 payload 按 MTU-3 分片，序号+总长+CRC；
- **权限**：敏感命令要求加密/认证；配网/恢复出厂要防误触；
- **速率**：notify 不要无节制刷（手机/连接事件承受不了）。

## 产品状态机

`28_ble_product_fw.py` 的简化状态机：

```text
INIT --boot_ok--> ADVERTISING
ADVERTISING --connect--> CONNECTED
CONNECTED --start_audio--> STREAMING
STREAMING --stop_audio/low_battery--> CONNECTED
CONNECTED/ADVERTISING --enter_dfu--> DFU --dfu_done--> INIT
ANY --fault--> FAULT --fault_clear--> INIT
```

实测输出（`28_ble_product_fw.py`）：

```text
timeline1: INIT--boot_ok-->ADVERTISING | ADVERTISING--connect-->CONNECTED | CONNECTED--start_audio-->STREAMING | STREAMING--low_battery-->CONNECTED
state=CONNECTED audio=False battery=12%
timeline2: CONNECTED--enter_dfu-->DFU | DFU--dfu_done-->INIT | INIT--boot_ok-->ADVERTISING | ADVERTISING--fault-->FAULT | FAULT--fault_clear-->INIT
design: 广播态可低功耗慢广播；连接后按需启音频；低电先停音频保连接/提示；DFU 与音频互斥；故障进入安全态并记录原因
```

状态机要写清：**谁触发、谁守卫、失败回哪、超时多久、日志/DTC 记什么**。

## 广播数据怎么放

- Legacy AdvData ≤31B；只放 Flags、服务 UUID 列表、简短厂商数据。
- 名称超过 31B 放 Scan Response；更长的配置/版本走 GATT。
- 广播间隔与发现速度/功耗折中；低电时拉长广播。
- 需要快速重连可用定向广播；但隐私/多主机场景慎用。

## 踩雷集锦

1. **所有信息塞广播**：31B 放不下，手机直接截断。
2. **自定义服务没有版本/错误码**：后期无法兼容。
3. **控制点不幂等**：重复写导致重复 OTA/重启。
4. **notify 刷太快**：连接事件/手机缓冲溢出，反而不稳定。
5. **状态机漏掉低电/DFU/故障**：产品现场出现“假死”。

## 动手练习

1. 用 `09_ble_profiles.py` 的表格，为你的 BLE 传感器选 3 个标准服务 + 1 个自定义服务。
2. 把 `28_ble_product_fw.py` 加上 `BATTERY_LOW` 状态和恢复逻辑，写测试。
3. 设计一个 `SET_CODEC` 控制点：请求/响应格式、错误码、超时、重试。

## 本章重点整理

- 标准服务优先；自定义服务要版本、权限、分片、幂等、错误码。
- 广播只放必需信息；大信息走 GATT。
- 产品状态机覆盖广播/连接/配置/音频/低电/DFU/故障。
- 协议设计要站在“未来兼容/产测/安全”角度，而不是只让 demo 跑通。

## 自我检核

- [ ] 能列出 5 个常用 GATT 服务
- [ ] 能设计一个带版本/错误码的控制点
- [ ] 能画出产品状态机并说出迁移条件
- [ ] 能说出广播 31B 限制与替代方案

## 延伸阅读

- **[Bluetooth Assigned Numbers](https://www.bluetooth.com/specifications/assigned-numbers/)** — SIG
  - **读哪里**：GATT 服务/特征 UUID；设计自定义服务时查重。
- **[Bluetooth Core Specification, Vol 3 Part G](https://www.bluetooth.com/specifications/specs/core-specification/)** — SIG
  - **读哪里**：GATT 服务/特征/描述符与过程。
- **[Zephyr GATT Services](https://docs.zephyrproject.org/latest/connectivity/bluetooth/api/gatt.html)** — Zephyr
  - **读哪里**：GATT service 定义与回调；对照厂商 SDK。

→ [Ch 10 Cortex-M 与 MCU 平台](./10-cortex-m-and-mcu-families.md)
