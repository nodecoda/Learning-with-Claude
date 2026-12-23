# Ch 27 — 产测与认证：从 PCBA 到整机的质量闭环

> **目标**：理解蓝牙音频产品产测工位、测试项、PASS/FAIL 判据与可追溯记录；知道 RF/音频/地址/充电等测试怎么做；了解 Bluetooth SIG、FCC/CE/RED、SRRC 等认证的定位与软件配合点。

> **环境**：`.scratch/radar-env/bin/python`；脚本 [`code/27_factory_test.py`](./code/27_factory_test.py) 已实测测试报告状态机。真实仪器、暗室、声学耦合箱与法规认证流程为 `guided`；认证要求按目标市场/产品类别向实验室确认。

## 为什么需要这个？

研发样机“能连、能响”不等于量产可交付。产线每天要回答：

- 这块 PCBA 的 RF 发射/接收是否合格？
- 蓝牙地址、固件版本、校准数据是否写入且可回读？
- 音频通路 SNR/THD/增益是否在范围？
- 麦克风偏置、充电电流、NTC 是否正常？
- 不良品能否按 SN + 工位 + 仪器值追溯到原因？
- 认证样机是否和量产固件/配置一致？

软件工程师要提供测试模式、测试指令、日志/报告接口和失效安全，而不是把测试丢给“产线自己想办法”。

## 底层机制

### 1. 产测分层

```text
PCBA（半成品）：电源/短路/Flash/晶振/RF 传导/蓝牙地址/固件版本
整机（组装后）：OTA 暗室或耦合板 RF/连接/音频/麦克风/按键/充电
包装/出货：SN 绑定、MAC/证书、固件版本、附件、抽检
```

每一层都要能定位到 SN 与工位；测试失败记录原因码，不允许“重试到过”掩盖偶发不良。

### 2. 典型测试项与判据

| 项 | 测什么 | 判据示例 | 软件配合 |
|---|---|---|---|
| power | 3.3V/电流 | 电压范围、待机电流上限 | 进入测试模式、关/开外设 |
| flash_id | JEDEC ID/容量 | 与 BOM 一致 | 读 ID、校验、记录 |
| bt_addr | 蓝牙地址读写 | 唯一、可回读、格式正确 | 写 MAC、校验、防重复 |
| rf_tx | 频偏/功率/调制 | 2440MHz、0dBm±容差、频偏范围 | 定频发射、信道/功率控制 |
| rf_rx | 灵敏度/PER | -94dBm 下 PER 达标 | 进入接收测试、统计 PER/RSSI |
| audio_loop | 回环 SNR/THD/增益 | 1kHz、SNR≥阈值、THD≤阈值 | 开回环、禁 ANC/EQ、读结果 |
| mic_bias | 偏置电压/电流 | 2.2V/3.1mA 范围 | 上电顺序、ADC 采样 |
| charge | 充电电流/NTC | 电流/温度保护正常 | 读充电 IC、NTC、状态机 |
| ble_conn | 连接时延/MTU/notify | 连接时间、MTU、通知周期 | 测试固件广播/通知、计时 |

不同产品阈值必须由硬件/射频/声学/质量共同定义，不能照抄脚本里的示例值。

### 3. 测试模式与安全性

- 测试模式要有进入条件（特定广播名/引脚/命令）和退出机制，防止量产固件被别人误触发；
- 测试模式与正常模式共用 RF/音频驱动时，要禁用低功耗/看门狗误复位或按测试窗口喂狗；
- 测试完成后恢复出厂配置，清除测试日志/临时配对；
- 产测校准数据（RF 功率/频偏、音频增益、麦克风灵敏度）要写入非易失区并校验；
- 测试失败进入明确状态（FAIL/重试/报废），不要静默重启。

### 4. 认证与合规

Bluetooth SIG 负责蓝牙技术合规（Declaration/ICS/互操作，具体流程按 SIG 与模块/芯片方案确认）；无线电与 EMC 法规按销售地区：美国 FCC、欧盟 CE/RED、中国 SRRC、日本 MIC 等；安规/电池/环保（如 UN38.3、RoHS）也可能适用。软件配合点：法规要求的功率/信道/占空比、测试模式、标签/固件版本、可追溯性。认证不是“软件写完再补”，要在架构期确认模组/芯片是否已有认证、天线是否改动、固件是否影响 RF 参数。

## 脚本实测

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/27_factory_test.py
```

```text
SN=BT-2026-0001 PASS=True
  [PASS] power            3.30V idle=1.8mA
  [PASS] flash_id         JEDEC=0xEF4016
  [PASS] bt_addr          C1:B2:A3:B4:C5:D6 written+readback
  [PASS] rf_tx            2440MHz 0dBm ±1.2dB, freq offset +8kHz
  [PASS] rf_rx            sensitivity -94dBm @1M
  [PASS] audio_loop       1kHz SNR=71.2dB THD=-62dB
  [PASS] mic_bias         2.2V 3.1mA
  [PASS] charge           charging current 180mA, NTC 10k
  [PASS] ble_conn         connect 45ms, MTU 247, notify 20ms
SN=BT-2026-0002 PASS=False
  [PASS] power            3.30V idle=1.7mA
  [FAIL] rf_rx            sensitivity -86dBm @1M (limit -92dBm)
  [PASS] audio_loop       SNR=69dB
工位：PCBA 半成品（RF 传导）→ 整机（OTA 暗室/耦合板）→ 音频声学耦合箱；不良品记录 SN/工位/仪器值，可追溯
```

注意：脚本里的 `PASS/FAIL` 与阈值是教学示例；真实产测要把仪器读数、限值、版本、操作员/时间一起入库，并做 GR&R/重复性验证。

## 踩雷集锦

1. **只测“能连”不测 RF 接收/频偏**：没有距离问题，但弱信号/口袋场景开始断连。
2. **蓝牙地址不唯一/不校验**：多台同地址，产线配对混乱。
3. **测试模式没有退出**：用户误入测试模式耗电/不广播。
4. **校准数据不校验**：Flash 掉位/写一半，音频增益/RF 功率异常。
5. **认证样机与量产固件不一致**：射频功率/占空比/功能变了，认证失效。

## 动手练习

1. 给 `FactoryTest` 增加 `firmware_version` 与 `calibration_crc` 两项，定义失败原因码。
2. 为一个 TWS 耳机列出 PCBA/整机/包装三层各 3 个测试项与判据来源。
3. 写一份“测试失败处理”状态机：重试、隔离、报废、数据上报。

## 本章重点整理

- 产测不是单一脚本，是 PCBA→整机→包装的分层质量闭环，必须可追溯。
- 测试项覆盖 RF/音频/地址/校准/充电/连接；阈值由硬件/质量/法规共同定。
- 测试模式要安全进入/退出，校准数据要写入并校验，失败要有明确状态。
- Bluetooth SIG 与 FCC/CE/RED/SRRC 等认证必须在架构期考虑模块/天线/固件变更。

## 自我检核

- [ ] 能列出 PCBA 与整机产测各 4 个测试项
- [ ] 能说出蓝牙地址/校准数据为什么必须回读校验
- [ ] 能解释测试模式的安全边界
- [ ] 能说出 Bluetooth SIG 与地区无线电认证的区别

## 延伸阅读

- **[Bluetooth Qualification Process](https://www.bluetooth.com/develop-with-bluetooth/qualification-listing/)** — Bluetooth SIG
  - **读哪里**：Declaration、ICS、测试与列名流程。
- **[FCC Equipment Authorization](https://www.fcc.gov/engineering-technology/laboratory-division/general/equipment-authorization)** — FCC
  - **读哪里**：射频/EMC 认证与测试报告要求。
- **[European RED / CE](https://single-market-economy.ec.europa.eu/single-market/goods/radio-equipment-directive-red_en)** — European Commission
  - **读哪里**：无线电设备指令、协调标准与合规责任。
- **[UN38.3 Lithium Battery Testing](https://www.ul.com/)** — UL/检测机构
  - **读哪里**：含锂电池运输测试概念；按产品/市场确认。

→ [Ch 28 BLE 产品固件架构](./28-ble-product-firmware.md)
