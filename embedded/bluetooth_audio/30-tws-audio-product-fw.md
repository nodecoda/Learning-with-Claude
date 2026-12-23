# Ch 30 — TWS 音频产品固件：主从、多点、ANC 与电量路由

> **目标**：理解 TWS 耳机固件的核心状态与协作关系：主从/左右耳、手机多点连接、ANC/通透、电量管理、低电降级与音频路由；能把“单设备 BLE 节点”思维升级到双耳实时音频产品。

> **环境**：`.scratch/radar-env/bin/python`；脚本 [`code/30_tws_product.py`](./code/30_tws_product.py) 已实测设备状态模型；BES/Airoha/CSR 的具体 TWS 协议、ANC 寄存器与产测接口为 `guided`。

## 为什么需要这个？

TWS 产品不是“两个独立蓝牙耳机”：

- 手机通常只连一个主耳或同时连两只，主从/转发/监听角色会变化；
- 左右耳音频要同步，时钟漂移、丢包、重连都会导致一只响一只不响/卡顿；
- 手机/平板/电脑多点连接时，来电/媒体/提示音要正确抢占与恢复；
- ANC/通透/关模式切换会影响功耗、底噪、风噪、压耳感；
- 左右耳电量不同、低电提示、充电仓出入仓状态都要协调。

只会写单连接 BLE，会低估 TWS 的状态复杂度和测试矩阵。

## 底层机制

### 1. TWS 主从与同步

```text
手机 ↔ 主耳（BT 协议栈/音频链路） ↔ 从耳（TWS 私有链路/RF relay）
主耳：连接管理、音频解码/转发、可能与手机协商 codec
从耳：接收音频/同步时钟、本地 ANC/按键/电量上报
```

- 左右耳共享音频帧序号/时间戳；主耳发帧，从耳按本地时钟播放；
- 漂移用丢/补帧、交叉淡化或异步重采样处理（Ch 22）；
- 主耳断开/入仓/低电时要做主从切换/重连，避免两只各自连手机造成音频路由混乱；
- 同步不仅是音频，还包括按键/ANC 模式/提示音/OTA 状态。

### 2. 多点连接与音频路由

多点场景要定义优先级：来电 > 通话 > 媒体 > 提示音 > 系统音；新设备连接/断开时，先保存旧路由，再切换，失败要回滚。不能出现“手机 A 暂停、手机 B 没声音、两只耳机各连一个”的悬挂状态。

### 3. ANC/通透与功耗

ANC 需要麦克风采集环境声、反相输出，涉及 DSP 延迟/相位/稳定性、风噪与佩戴泄漏；通透模式需要外麦克风混音，延迟和音质要求不同。ANC 会显著增加 DSP/麦克风功耗，低电时应先降级/关闭 ANC 并提示，而不是直接关机。

## 脚本实测

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/30_tws_product.py
```

```text
timeline: connect:Phone -> ['Phone'] | connect:Laptop -> ['Phone', 'Laptop'] | disconnect:Phone -> ['Laptop'] | anc:ANC | battery:4% | low_battery:prompt+reduce ANC
state: connected=['Laptop'] anc=ANC battery=4%
TWS sync: master 产 10/20ms 音频帧；slave 跟随时钟漂移；左右耳都维护同一首包序号与 PLC；多点切换要防音频路由抖动
```

这个模型演示了“多点连接列表 + 当前音频路由 + ANC 模式 + 电量降级”的最小状态；真实产品还要处理来电抢占、耳仓开关、主从切换、双耳电量不一致和 OTA 互斥。

## TWS 固件模块划分

| 模块 | 职责 | 关键风险 |
|---|---|---|
| BT 协议栈/连接管理 | 手机连接、配对、codec/角色协商 | 主从切换、重连风暴 |
| TWS 链路 | 左右耳同步、转发、状态广播 | 丢包/漂移/一只耳失联 |
| Audio pipeline | 解码、混音、EQ/ANC、DMA | underrun、爆音、延迟 |
| Power/Charge | 电量计、低电、充电仓、NTC | 电量跳变、误关机 |
| UI/按键 | 播放/通话/ANC/配对 | 按键抖动、状态不同步 |
| OTA/产测 | 双耳升级、回滚、校准 | 一升一不升变砖 |
| Log/DTC | 现场问题定位 | 日志开销/隐私 |

## 踩雷集锦

1. **左右耳各自连手机**：音频路由冲突，用户听到双份/无声；必须有明确主从/多点策略。
2. **只同步音频不同步状态**：一只耳 ANC 开、另一只关；按键/提示音不同步。
3. **低电只关一只耳**：主耳关机导致整体断连；应协调提示/降级/切换。
4. **多点切换不清理旧流**：旧设备音频继续播放/悬挂，CPU/功耗异常。
5. **OTA 只升一只耳**：版本不一致，连接/音质异常；需双耳事务与回滚。

## 动手练习

1. 给 `TwsEarbud` 增加 `call_incoming`/`call_end` 抢占逻辑，定义优先级与恢复规则。
2. 设计主耳低电（5%）时的主从切换流程，列出对手机连接/音频/提示的影响。
3. 为 TWS 写一份 8 场景测试矩阵：单耳、双耳、多点、来电、ANC、低电、入仓、OTA。

## 本章重点整理

- TWS = 手机连接 + 左右耳链路 + 音频同步 + 多点路由 + ANC/电量/OTA 协同。
- 主从/多点切换是状态机问题，必须有优先级、回滚和清理旧流。
- 音频同步靠帧序号/时间戳与漂移补偿；电量和 ANC 降级要双耳协调。
- 厂商 TWS 协议/ANC 调参依赖 SDK 与仪器，必须 `guided` 实测。

## 自我检核

- [ ] 能画出主耳/从耳/手机的数据与控制路径
- [ ] 能解释 TWS 时钟漂移补偿
- [ ] 能列出多点音频路由优先级
- [ ] 能说出低电/OTA 时双耳协同的 3 个风险

## 延伸阅读

- **[Bluetooth LE Audio / BAP](https://www.bluetooth.com/specifications/specs/basic-audio-profile-1-0/)** — Bluetooth SIG
  - **读哪里**：多流音频、CIS/BIS、TWS/广播场景。
- **[A2DP / AVRCP / HFP Specifications](https://www.bluetooth.com/specifications/specs/)** — Bluetooth SIG
  - **读哪里**：Classic 音频与通话路由、codec 协商。
- **[BES / Airoha / Qualcomm 官方资料](https://www.bestechnic.com/)** — 厂商
  - **读哪里**：TWS SDK 结构、ANC/产测文档；具体 API 以实际 SDK 为准。

→ [Ch 31 常见 Bug 与调试](./31-common-bugs-debugging.md)
