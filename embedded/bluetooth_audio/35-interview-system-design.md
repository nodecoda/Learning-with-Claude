# Ch 35 — 面试与系统设计：把知识变成 45 分钟可讲清的设计

> **目标**：能用“需求/指标 → 架构 → 协议/状态机 → 延迟/吞吐/功耗预算 → 容错/DFU/产测 → 验证计划/风险”回答蓝牙音频系统设计题；准备技术追问、项目复盘和现场 debug。

> **环境**：`.scratch/radar-env/bin/python`；脚本 [`code/35_system_design_drill.py`](./code/35_system_design_drill.py) 已实测。真实芯片功耗/声学/射频指标需实测（`guided`）。

## 为什么需要这个？

面试官给“设计一款 TWS 耳机/LE Audio 音箱”时，不是要你背芯片，而是看你能不能：

- 把模糊需求变成可验证指标；
- 把系统拆成 MCU/DSP/RF/音频/电源模块并说明接口；
- 算吞吐/延迟/内存/功耗，知道瓶颈在哪；
- 处理断连、低电、OTA 断电、音频故障、产测；
- 诚实地说明假设、风险和验证计划。

这正是 JD 的“独立完成项目、系统联调、问题定位”能力。

## 底层机制

### 1. 系统设计答题骨架

```text
1. 澄清需求：产品形态、手机/协议、音频 codec、连接数、续航、体积/成本、认证、量产
2. 指标：延迟、码率、SNR/THD、续航、连接距离、OTA 时间、内存/Flash
3. 架构：MCU+DSP/SoC、RF/天线、Codec/AMP/MIC、电源/电池、Flash/传感器
4. 协议/状态机：BLE/Classic/LE Audio、配对/连接/流状态、低电/DFU/故障
5. 预算：吞吐、延迟、RAM/Flash、平均电流、热、链路预算
6. 容错：看门狗、断连、低电、OTA 回滚、故障降级、日志/DTC
7. 验证：单元/仿真/抓包/电流/音频/OTA/产测/认证；风险与未验证项
```

### 2. 算例：LC3/TWS 耳机

- 96kbps、10ms 帧 → 每帧 96kbps×10ms/8 = 120B；每秒 100 帧；双耳两条流 = 192kbps；
- 延迟预算：编码 10ms + 抖动缓冲 3 帧 30ms + 解码 10ms + DAC/功放 2ms ≈ 52ms；比 Classic A2DP 100–250ms 低，但实际还要加传输/重传/调度；
- 电流假设 DSP/codec 4mA + 功放 12mA + BLE 0.6mA ≈ 16.6mA；250mAh 电池约 15.1h（未计温度/老化/音量变化）。

### 3. 面试追问的准备

| 追问 | 回答要点 |
|---|---|
| 为什么 10ms 帧？ | 低延迟/小包/抗丢包，代价是包头开销和调度频率 |
| 丢包怎么办？ | PLC（重复/淡出/基音延拓/舒适噪声）+ 抖动缓冲 + 重传/优先级 |
| 为什么左右耳不同步？ | 独立晶振 ppm 漂移 + 转发/缓冲差异 + 主从切换；补偿/重采样 |
| OTA 断电？ | 双 Bank + CRC/签名 + trial boot + 回滚 + 低电禁止升级 |
| 功耗怎么降？ | RF 占空比、音频 codec/amp 效率、MCU 深睡、按需 ANC |
| 怎么定位爆音？ | mute/偏置顺序、DMA underrun、I2S 时钟、功放、RF 耦合，逐层用波形/日志 |
| 怎么保证产测？ | 测试模式、RF/音频/地址/校准、SN/工位/仪器值追溯 |

### 4. 项目复盘模板（STAR + 证据）

- **背景**：设备/平台/约束/指标；
- **问题**：现象、复现频率、影响；
- **定位**：假设 → 证据（日志/抓包/波形/电流）→ 根因；
- **修复**：改动、为什么不会引入回归、验证数据；
- **反思**：如果重做，架构/测试/硬件评审怎么提前避免。

## 脚本实测

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/35_system_design_drill.py
```

```text
LC3 96kbps 10ms -> frame=120B frames/s=100 双耳=192kbps
latency budget ~52ms (编码+抖动缓冲+解码+DAC/功放), 比 A2DP 100-250ms 低
battery 250mAh @~16.6mA -> 15.1h (估算，需实测)
system design answer structure: 需求/指标 → 架构与分工(MCU+DSP+RF) → 协议/状态机 → 延迟/吞吐/功耗预算 → 容错/DFU/产测 → 验证计划与风险
```

## 现场 debug 面试题示例

**题：用户反馈 TWS 左耳偶尔断音 2 秒后恢复，怎么查？**

1. 复现条件：手机型号/距离/是否走动/是否 Wi-Fi 密集/电量/固件版本；
2. 证据：双耳日志/断连原因、BLE Sniffer（连接事件/重传/信道）、RSSI/PER、主从角色、TWS 转发丢包、电流/看门狗复位；
3. 假设：RF 干扰/天线/连接参数、主从切换、TWS 链路丢包、DSP underrun、看门狗/低电；
4. 验证：固定场景对比、改一个变量、抓包+波形+日志时间对齐；
5. 修复：参数/天线/缓冲/重传/状态机；回归与产测覆盖。

## 踩雷集锦

1. **直接报芯片型号**：需求没澄清就选型，后面发现音频/功耗/认证不匹配。
2. **只报平均值**：吞吐/功耗/延迟没有最坏情况、抖动和验证条件，面试官会追问崩。
3. **把仿真当实测**：LC3/ADPCM 仿真和厂商 SDK/声学箱结果混在一起，缺少边界说明。
4. **忽略容错**：只讲正常播放，不设计低电、断连、OTA 回滚、产测和 DTC。
5. **debug story 没有证据**：说“重启好了/换板好了”，却拿不出日志、抓包、波形或电流。

## 动手练习

1. 用 35 分钟口述“设计一款 LE Audio TWS 耳机”，录音后按答题骨架检查遗漏。
2. 把 `35_system_design_drill.py` 的码率改成 48kbps、帧长 20ms，重算帧字节/双耳码率/延迟。
3. 写 3 个 STAR debug story（BLE 断连、音频 underrun、OTA 变砖），每个带至少 2 个证据。

## 本章重点整理

- 系统设计先澄清需求/指标，再谈架构/预算/容错/验证，不要直接报芯片型号。
- 用公式和实测支撑数字：帧字节、吞吐、延迟、功耗、链路预算、内存。
- 容错与产测是产品设计的一等公民：低电、断连、OTA 回滚、DTC、测试模式。
- 回答要标注假设与验证边界；仿真/计算和厂商实测分开说。

## 自我检核

- [ ] 能在 45 分钟内完成一套蓝牙音频系统设计
- [ ] 能算 LC3/双耳码率、延迟与续航
- [ ] 能回答断连/爆音/OTA 断电/左右耳漂移的追问
- [ ] 能用 STAR + 证据讲清一个 debug story

## 延伸阅读

- **[Bluetooth Core / Profiles Specifications](https://www.bluetooth.com/specifications/specs/)** — Bluetooth SIG
  - **读哪里**：GAP/GATT/L2CAP、A2DP/HFP、LE Audio/BAP/LC3。
- **[System Design Interview](https://www.systemdesigninterview.com/)** — Alex Xu
  - **读哪里**：需求澄清、容量估算、取舍与验证的表达方式（可迁移到嵌入式）。
- **[Making Embedded Systems](https://www.oreilly.com/library/view/making-embedded-systems/9781449308889/)** — Elecia White
  - **读哪里**：嵌入式架构、调试、测试与工程沟通。

→ [Final Project：端到端蓝牙音频设备仿真](./final-project-bt-audio-device.md)
