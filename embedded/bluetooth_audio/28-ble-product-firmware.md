# Ch 28 — BLE 产品固件架构：事件驱动、状态机与异常安全

> **目标**：把广播、连接、音频、低电、DFU、故障恢复组织成可维护的事件驱动固件；理解状态迁移合法性、互斥约束、DTC 与持久化；能在不依赖厂商 API 的情况下画出产品状态机。

> **环境**：`.scratch/radar-env/bin/python`；脚本 [`code/28_ble_product_fw.py`](./code/28_ble_product_fw.py) 已实测。真实 Nordic/TI/FRECHIP/STM32WB SDK 的事件名/API 不同，但状态机与资源约束相通。

## 为什么需要这个？

示例程序通常是“连接后直接开始发数据”，量产固件却要回答：

- 上电自检失败怎么办？还能不能广播？
- 低电时先断蓝牙还是先关音频？要不要提示用户？
- OTA/DFU 时音频能不能继续？断电后怎么回滚？
- 传感器/音频故障是整机复位，还是降级保连接？
- 手机反复连接/断开，状态机是否会卡死、重复初始化、泄漏内存？

没有清晰状态机，代码会变成一堆 `if (connected && !dfu && battery > ...)`，最后没人敢改。

## 底层机制

### 1. 事件驱动 + 显式状态机

```text
事件（ISR/协议栈回调/定时器） → 事件队列 → 状态机处理 → 动作/外设/DTC → 日志
```

- ISR/回调只做最小动作和投递事件，不在回调里阻塞、分配内存、跑音频/Flash 长操作；
- 状态迁移用表或集中函数管理，非法迁移要拒绝并记录；
- 迁移动作要幂等/可恢复：启动音频、停止音频、关射频、写 Flash 都要能在异常后重试；
- 关键事件（fault）可从任意状态进入安全态；恢复必须满足条件（故障源清除、电压正常、自检通过）。

### 2. 产品状态与资源约束

| 状态 | 允许动作 | 禁止/注意 |
|---|---|---|
| INIT | 启动、POST、加载配置 | 未通过 POST 不进广播 |
| ADVERTISING | 广播、等待连接、低功耗慢广播 | 不启动音频/Flash 大写入 |
| CONNECTED | GATT 服务、配对、配置、控制 | 低电时禁止启动高功耗功能 |
| STREAMING | 音频流、DMA、DSP、通知 | 低电/故障要可中断并清理资源 |
| DFU | 接收固件、校验、写 Flash | 与音频互斥；防掉电/看门狗复位 |
| FAULT/SAFE_STATE | 记录 DTC、关射频/功放、等待恢复 | 不能静默重启掩盖故障 |

### 3. 低电与 DFU 策略

- 低电阈值要分级：提示/降功能/停止音频/保留 BLE 连接/最终关机；
- 低电时先停音频与 ANC，保留 BLE 让手机显示电量/提示；不要直接掉线让用户困惑；
- DFU 前检查电量、连接稳定性、固件签名/CRC，进入 DFU 后关闭音频/功放，禁止新音频流；
- 升级失败/断电要能回滚（Ch 11/Ch 35）；DFU 状态与正常音频状态互斥。

### 4. 故障码与可观测性

每个故障要有稳定 DTC/原因码（RF、Codec、Flash、低电、传感器、OTA 校验等）、发生上下文、是否可恢复；日志/产测能读出，用户界面给最小提示。不要只打印一行字符串后继续跑。

## 脚本实测

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/28_ble_product_fw.py
```

```text
timeline1: INIT--boot_ok-->ADVERTISING | ADVERTISING--connect-->CONNECTED | CONNECTED--start_audio-->STREAMING | STREAMING--low_battery-->CONNECTED
state=CONNECTED audio=False battery=12%
timeline2: CONNECTED--enter_dfu-->DFU | DFU--dfu_done-->INIT | INIT--boot_ok-->ADVERTISING | ADVERTISING--fault-->FAULT | FAULT--fault_clear-->INIT
design: 广播态可低功耗慢广播；连接后按需启音频；低电先停音频保连接/提示；DFU 与音频互斥；故障进入安全态并记录原因
```

脚本中 `low_battery` 在流媒体态触发 `STREAMING -> CONNECTED`，并把 `audio_active` 置 False；随后进入 DFU、完成、重启、故障、清故障，验证了“异常路径不是特例，而是状态机的一部分”。

## 状态机设计清单

1. 每个状态列出：进入动作、退出动作、可接受事件、可产生事件；
2. 每个资源列出：谁创建/谁释放，是否允许并发访问，清理失败怎么办；
3. 每个异常列出：检测点、DTC、恢复条件、用户可见行为；
4. 每个长时间操作列出：超时、看门狗、断连/断电恢复；
5. 每个关键状态迁移写单元测试：正常、重复事件、乱序事件、故障注入。

## 踩雷集锦

1. **状态变量太多且互相矛盾**：`connected`、`streaming`、`dfu` 三个 bool 组合出非法状态，改用枚举/状态机。
2. **在协议栈回调里直接跑音频/写 Flash**：阻塞栈任务，导致断连/超时；投递到应用任务。
3. **低电直接断蓝牙**：用户看不到电量提示，体验差且难定位；优先降功能保连接。
4. **DFU 没关音频**：DSP/功放继续跑，电流大、Flash 写失败、升级中断。
5. **故障后自动重启循环**：没有 DTC/安全态，现场无法定位且可能反复损伤硬件。

## 动手练习

1. 给状态机加 `OTA_DOWNLOADING` 与 `VERIFY_FAILED` 状态，写合法迁移表。
2. 设计低电三级策略：20% 提示、10% 停音频/ANC、5% 关机，列出每级动作与恢复条件。
3. 为 `ProductFw` 增加事件队列/重复事件测试：同一事件连续发两次是否幂等。

## 本章重点整理

- 产品固件 = 事件队列 + 显式状态机 + 资源所有权 + 异常策略。
- 关键路径要定义低电、DFU、故障安全态和恢复条件；异常不是 `if` 补丁。
- 低电先降功能保连接/提示；DFU 与音频互斥；故障要记录 DTC。
- 所有回调/中断只做最小工作，长操作放应用任务并考虑超时/看门狗。

## 自我检核

- [ ] 能画出 6 个状态的产品状态机
- [ ] 能说出低电三级策略
- [ ] 能解释 DFU 与音频为什么互斥
- [ ] 能列出非法迁移和重复事件的测试方法

## 延伸阅读

- **[Bluetooth GATT / GAP Specifications](https://www.bluetooth.com/specifications/specs/)** — Bluetooth SIG
  - **读哪里**：连接/广播/服务状态与事件；对应 SDK 回调设计。
- **[Zephyr Bluetooth Documentation](https://docs.zephyrproject.org/latest/connectivity/bluetooth/)** — Zephyr
  - **读哪里**：连接管理、GATT 服务、广播、低功耗示例。
- **[Making Embedded Systems](https://www.oreilly.com/library/view/making-embedded-systems/9781449308889/)** — Elecia White
  - **读哪里**：事件驱动、状态机、故障处理与可维护性。

→ [Ch 29 吞吐、延迟与功耗优化](./29-throughput-latency-power.md)
