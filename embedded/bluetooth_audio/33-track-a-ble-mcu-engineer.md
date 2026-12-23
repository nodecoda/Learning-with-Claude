# Ch 33 — Track A：BLE/MCU 固件工程师路线

> **目标**：把前 32 章组织成 Track A 的求职与项目路线：BLE 协议栈、Cortex-M/RTOS、外设/低功耗、DFU/产测、调试与 SDK 迁移；知道每一周该产出什么证据。

> **环境**：`.scratch/radar-env/bin/python`；脚本 [`code/33_career_roadmap.py --track a`](./code/33_career_roadmap.py) 已实测。厂商 SDK 上手为 `guided`，用开发板/原厂 SDK 验证。

## 为什么需要这个？

Track A 岗位（Nordic/TI/FRECHIP/STM32WB 的 BLE 节点、穿戴、传感器、HID、工业网关）看起来需求很散，实际面试围绕一条主线：

```text
BLE 协议/连接/GATT → Cortex-M 启动/中断/RTOS → 外设/低功耗 → DFU/OTA/产测 → 调试与量产
```

如果只做“跟教程点灯/调 API”，面试官会问：广播包怎么解析？为什么断连？为什么功耗高？HardFault 怎么定位？OTA 断电怎么办？这些都需要可演示项目和测量证据。

## 底层机制

### 1. 岗位能力模型

| 能力 | 对应章节 | 面试会问 | 你的证据 |
|---|---|---|---|
| BLE 协议 | Ch 03–09 | 广播/CRC/白化、连接参数、ATT/GATT、SMP | 抓包 + 仿真器 + GATT 服务 |
| Cortex-M | Ch 10–14 | 异常/栈帧、NVIC、SysTick、DMA/cache | 裸机 QEMU 节点 + HardFault 分析 |
| RTOS | Ch 15 | 任务/队列/互斥、优先级反转、栈 | 优先级反转复现/修复 |
| 外设 | Ch 13–14 | I2C/SPI/UART/USB、时序/超时 | 传感器驱动 + 总线波形计划 |
| 低功耗 | Ch 12, 25 | 平均电流、连接间隔、sleep clock | 功耗预算 + 测量报告 |
| 产品化 | Ch 11, 27–29 | 双 Bank/DFU、产测、吞吐优化 | OTA/产测仿真 + 参数对比 |
| 调试 | Ch 26, 31 | HardFault、断连、I2C 死锁 | 3 个 debug story |

### 2. Track A 项目建议

**项目 1：BLE 传感器节点（本课 Practice B / Final 变体）**

- QEMU Cortex-M3 裸机启动、POST、SysTick、模拟 I2C 传感器、BLE 广播/连接/通知；
- 输出正常/故障两套固件，故障进入安全态并打印原因；
- 扩展：把状态机/通知序列做成可配置，给出吞吐/延迟/电流估算。

**项目 2：BLE GATT 产品固件（Practice A / D 扩展）**

- 自定义 Service/Characteristic、MTU 协商、通知分片、配对/绑定；
- 加低电、DFU、故障恢复、持久化配置；
- 写 pytest 场景测试和协议 trace 解读。

**项目 3：低功耗/OTA 报告**

- 对比不同连接间隔/MTU/PHY 的吞吐/功耗；
- 设计双 Bank OTA + trial boot + 回滚；
- 输出一页“指标/取舍/风险/验证计划”。

### 3. 12 周路线

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/33_career_roadmap.py --track a
```

实测输出：

```text
Track A — BLE/MCU firmware
  W1    BLE 协议栈：广播/扫描/连接/GATT + 抓包思维
  W2    Cortex-M 裸机：启动/中断/DMA/低功耗 + QEMU
  W3    RTOS：任务/队列/互斥/优先级反转/栈测量
  W4    外设：SPI/I2C/UART/USB + 传感器驱动 + 电源
  W5    BLE 产品固件：GATT 服务、连接参数、DFU/OTA、低功耗
  W6    调试：HardFault、逻辑分析仪、BLE sniffer、功耗
  W7-8  项目：BLE 传感器节点 + 电池续航报告
  W9-10 Nordic/TI/FRECHIP/STM32WB SDK 迁移（guided）
  W11-12 面试：协议题 + 项目复盘 + 现场 debug 演练
deliverable checklist: 1 firmware/demo, 1 measurable report (latency/power/SNR), 1 debug story, 1 protocol trace
```

W9–10 的 SDK 迁移不要只看文档：选一块开发板，把本课项目的最小闭环在厂商 SDK 上跑通（广播、连接、GATT、通知、低功耗），记录你和参考例程的差异；没有板子就明确写“已读 SDK 文档/未实测”，不要编造结果。

## SDK 迁移检查表（guided）

- 启动链：Reset → Bootloader → 协议栈初始化 → 应用 main；
- 协议栈回调：哪些在 ISR/协议栈任务，能否阻塞，事件如何投递到应用；
- 内存：协议栈 RAM 预留、连接缓冲、GATT 表、队列、栈；
- Flash：Bootloader/协议栈/应用/DFU 分区与链接脚本；
- 外设：I2C/SPI/UART 引脚、时钟、DMA、低功耗唤醒；
- 测试：如何进测试模式、如何抓包、如何测电流、如何产测。

## 踩雷集锦

1. **只做“能连”的 demo**：没有低功耗/断连/DFU/产测，面试一问就空。
2. **背 API 不理解事件上下文**：SDK 回调里阻塞/打印导致断连，换平台又不会。
3. **项目没有数字**：吞吐/延迟/电流/内存都是“感觉”，无法证明优化。
4. **忽略硬件协作**：不会看原理图/量波形，现场问题只能等硬件。
5. **把 guided 写成实测**：面试官追问工具/板子/日志细节就露馅；诚实标注边界反而可信。

## 动手练习

1. 按 12 周路线给自己排 3 个项目，每个项目写“输入/输出/指标/演示脚本”。
2. 用 Practice B 的 QEMU 节点写一页项目 README：架构图、状态机、内存布局、测试命令、已知限制。
3. 准备 3 个 debug story 模板：HardFault、BLE 断连、I2C 超时，各写证据链。

## 本章重点整理

- Track A 主线：BLE 协议栈 + Cortex-M/RTOS + 外设/低功耗 + DFU/产测 + 调试。
- 项目要有可运行代码、可量化指标、可复现测试和 debug 记录。
- 厂商 SDK 迁移先跑最小闭环，再对照启动/回调/内存/Flash/外设/测试。
- 没条件实测的 SDK/板级内容明确标 `guided`，不伪造输出。

## 自我检核

- [ ] 能列出 Track A 的 6 项核心能力和对应章节
- [ ] 能设计 3 个可演示项目
- [ ] 能说出 SDK 迁移的 6 个检查点
- [ ] 能写一份带证据的 debug story

## 延伸阅读

- **[Zephyr Bluetooth](https://docs.zephyrproject.org/latest/connectivity/bluetooth/)** — Zephyr
  - **读哪里**：BLE 栈、GATT、广播、连接与低功耗示例。
- **[Nordic nRF Connect SDK](https://docs.nordicsemi.com/)** — Nordic
  - **读哪里**：BLE 应用、DFU/OTA、功耗优化与测试。
- **[TI SimpleLink BLE](https://dev.ti.com/)** — TI
  - **读哪里**：BLE5 栈、RTOS、低功耗与外设驱动。
- **[Bluetooth Core Specification](https://www.bluetooth.com/specifications/specs/core-specification/)** — Bluetooth SIG
  - **读哪里**：Link Layer、GAP、ATT/GATT、SMP，作为协议题依据。

→ [Ch 34 Track B：蓝牙音频产品工程师路线](./34-track-b-audio-product-engineer.md)
