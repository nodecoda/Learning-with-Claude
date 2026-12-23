# Ch 32 — 厂商 SDK 对比：Nordic、TI、FRECHIP、STM32WB、BES、Airoha、CSR BlueLab

> **目标**：建立“按产品选平台”的评估框架，而不是背芯片名字；理解 BLE/MCU 平台与音频 SoC 平台的 SDK 差异；知道哪些数据必须向原厂/FAE/报价/实际 SDK 验证。

> **环境**：`.scratch/radar-env/bin/python`；脚本 [`code/32_sdk_matrix.py`](./code/32_sdk_matrix.py) 的评分是**教学用示意模板**，不是实测排名。真实选型必须拿 SDK、开发板、勘误表、报价、认证/供货与技术支持做确认（`guided`）。

## 为什么需要这个？

JD 同时列了 Nordic、TI、富芮坤 FRECHIP、STM32/STM8、BES、Airoha、CSR BlueLab。它们不是同一种东西：

- Nordic/TI/STM32WB/FRECHIP 更像通用 BLE MCU/SoC 平台，适合传感器、穿戴、HID、工业网关；
- BES/Airoha/CSR BlueLab 更偏蓝牙音频 SoC/SDK，适合 TWS、耳机、音箱、LE Audio 产品；
- STM32WB 是 M4+M0 双核 BLE，STM8 是更老的 8-bit MCU（JD 里可能是维护/外设场景）；
- CSR BlueLab 是历史生态，具体新项目要确认现役平台与支持状态。

选错平台，后期不是“写点业务代码”能补救：协议栈能力、RAM/Flash、音频外设、低功耗、工具链、认证、供货和 FAE 支持都会卡住量产。

## 底层机制

### 1. 选型维度

| 维度 | 为什么重要 | 怎么验证 |
|---|---|---|
| BLE 协议栈 | 支持哪些角色/特性/LE Audio/连接数 | SDK 文档、例程、实测抓包 |
| 音频能力 | I2S/PDM、codec、DSP、ANC、TWS | 开发板实测、SDK codec 链、音频指标 |
| 工具链 | Keil/IAR/GCC、调试、烧录、产测 | 实际装环境、编译 demo、调试 |
| 生态/文档 | 例程、社区、参考设计、FAE | 文档完整度、问题响应速度 |
| BOM/成本 | 芯片/外挂 codec/功放/天线/Flash | 报价、参考 BOM、批量价 |
| 国内支持 | 供货、代理、FAE、认证支持 | 渠道/交期/本地团队 |
| 可靠性 | 勘误、长期供货、车规/工业级 | errata、roadmap、lifecycle |

### 2. 两类平台的 SDK 形态

**BLE/MCU 平台（Track A）**：

```text
启动/时钟/外设驱动 → BLE Stack（SoftDevice/ROM/协议栈库）→ 事件回调 → 应用状态机
```

开发者主要写应用/驱动/电源/OTA；协议栈可能是二进制库，需要注意 RAM 预留、中断优先级、Flash 分区、回调上下文。

**音频 SoC 平台（Track B）**：

```text
Boot/BSP → BT Stack（Classic/BLE）→ Audio Framework → DSP/Codec/ANC → App/UI
```

通常 MCU+DSP 双核，音频 DMA、codec、主从同步、TWS 链路由 SDK 框架管理；应用要理解流状态、消息跨核、音频路由，不能只写裸机循环。

## 脚本实测

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/32_sdk_matrix.py
```

```text
teaching template: scores 1-5 are illustrative; validate with SDK/FAE/quote
platform           score  ble audio tool eco cost docs cn
Nordic nRF52/53     3.90    5     2    4   5    3    5  4
TI CC26xx           3.45    4     2    4   4    3    4  4
STM32WB             3.40    3     2    4   4    4    4  4
BES                 3.40    3     5    2   2    4    2  5
Airoha              3.40    3     5    2   2    4    2  5
FRECHIP             3.35    3     3    3   2    5    3  5
CSR BlueLab         3.20    4     4    2   3    3    3  2
选型先定产品：纯 BLE 传感器/穿戴 -> Nordic/TI/FRECHIP；TWS/耳机/音箱 -> BES/Airoha/CSR；STM32 生态教学/工业网关 -> STM32WB+Cube
```

分数只是把选型维度显式化：Nordic 在 BLE 生态/文档上强，BES/Airoha 在音频能力/国内支持上强，FRECHIP 在成本/国产替代上有吸引力，CSR BlueLab 有历史积累但新项目要确认支持；**没有“最好”，只有“适合这个产品”**。

## 平台画像（概念级）

- **Nordic nRF52/53**：BLE 协议栈成熟、文档/社区好、低功耗工具链完善；音频通常外挂 codec，nRF53 双核适合应用+协议栈分工。适合 Track A 入门与 BLE 产品。
- **TI CC26xx/CC27xx**：BLE/MCU 生态、SimpleLink SDK、低功耗；音频能力看具体型号/外挂 codec。适合传感器/工业/通用 BLE。
- **STM32WB**：STM32 生态+Cube，M4 应用+M0 协议栈；适合已有 STM32 团队/工业网关/教学。
- **FRECHIP 富芮坤**：国产蓝牙 SoC，成本/本地支持有优势；SDK 文档/生态需实际评估，适合国产替代/消费电子。
- **BES**：TWS/音频 SoC 与 SDK 生态，ANC/音频链路强；工具链/文档对外相对封闭，需原厂/FAE 支持。
- **Airoha**：蓝牙音频/TWS 方案，音频与低功耗产品经验；具体 SDK/工具链以原厂为准。
- **CSR BlueLab**：经典 CSR 音频开发环境，历史资料多；新项目需确认现役芯片、工具链和维护状态。

## 选型与迁移步骤（guided）

1. 写产品需求：BLE 角色/连接数、音频 codec/延迟/ANC、电池/体积、成本、认证、量产数量；
2. 列 3 个候选平台，向代理/原厂要：SDK 版本、开发板、参考 BOM、errata、交期、FAE；
3. 在开发板上跑最小闭环：BLE 广播/连接/GATT、音频播放/采集、低功耗、OTA；
4. 用同一套指标比较：功耗、吞吐、延迟、RAM/Flash、工具链效率、问题响应；
5. 小批量试产前确认产测/烧录/校准/认证支持，再锁定平台；
6. 迁移时先抽象应用层（状态机、协议服务、音频管线接口），不要把厂商 API 散落全工程。

## 踩雷集锦

1. **看主频/参数选型**：协议栈成熟度、RAM/Flash、音频外设、工具链和 FAE 比主频更决定项目成败。
2. **把示意评分当结论**：价格、支持、版本会变，必须用实际 SDK/报价/开发板验证。
3. **音频项目选纯 BLE MCU**：外挂 codec/DSP 增加 BOM/功耗/调试成本，要算总账。
4. **忽略 SDK 回调上下文**：不同平台的 BT 回调在中断/任务/协议栈线程，阻塞行为完全不同。
5. **迁移直接改 API 名**：没有应用层抽象，换平台等于重写；先隔离厂商依赖。

## 动手练习

1. 用 `32_sdk_matrix.py` 的维度给你的目标产品写一份 1–5 评分，并注明每个分数的证据来源。
2. 选 Track A 与 Track B 各一个平台，列出它们 SDK 的五层结构和 3 个必须向 FAE 确认的问题。
3. 写一份“平台迁移风险清单”：协议栈、音频、工具链、产测、认证、供货各一条。

## 本章重点整理

- 先定产品，再选平台；BLE MCU 平台与音频 SoC 平台的 SDK/职责不同。
- 评估维度包括协议栈、音频、工具链、生态/文档、成本、国内支持、可靠性。
- 脚本评分是示意模板，不能替代 SDK/开发板/FAE/报价验证。
- 迁移要先把应用状态机、服务和音频接口抽象出来，避免厂商 API 渗透全工程。

## 自我检核

- [ ] 能说出 BLE MCU 平台与音频 SoC 平台各 3 个差异
- [ ] 能列出 6 个选型维度和验证方法
- [ ] 能解释为什么 Nordic 与 BES/Airoha 的“强项”不同
- [ ] 能说出迁移时如何隔离厂商依赖

## 延伸阅读

- **[Nordic Developer Documentation](https://docs.nordicsemi.com/)** — Nordic
  - **读哪里**：nRF52/53 SDK、SoftDevice/Zephyr、功耗与 BLE 例程。
- **[TI SimpleLink Academy](https://dev.ti.com/)** — TI
  - **读哪里**：BLE/RTOS/低功耗与外设开发教程。
- **[ST STM32WB Documentation](https://www.st.com/)** — ST
  - **读哪里**：双核架构、Cube、BLE 协议栈与功耗。
- **[Bluetooth SIG Qualification / Member Resources](https://www.bluetooth.com/develop-with-bluetooth/)** — Bluetooth SIG
  - **读哪里**：平台认证、Profile 合规与互操作测试。

→ [Ch 33 Track A：BLE/MCU 工程师路线](./33-track-a-ble-mcu-engineer.md)
