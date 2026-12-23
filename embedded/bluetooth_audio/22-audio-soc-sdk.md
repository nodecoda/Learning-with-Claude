# Ch 22 — 音频 SoC 与 SDK：MCU+DSP 双核、TWS 同步与 SDK 结构

> **目标**：理解 BES/Airoha/CSR BlueLab 这类音频 SoC 的典型双核/多核分工；掌握 MCU-DSP 通信、音频框架和 TWS 主从时钟漂移补偿的机制；知道哪些内容必须查厂商 SDK/开发板。

> **环境**：`.scratch/radar-env/bin/python`；脚本 [`code/22_audio_soc.py`](./code/22_audio_soc.py) 已实测 TWS 漂移模型。厂商 SDK 的寄存器、API、工具链为 `guided`，本课不伪造其返回值。

## 为什么需要这个？

BLE/MCU 与蓝牙音频产品的 SDK 形态不同：

- 通用 MCU：BLE 栈 + 外设驱动 + RTOS，应用主要写业务逻辑；
- 音频 SoC：BT 协议栈 + 音频框架 + DSP 算法 + Codec/功放控制，常是 MCU + DSP 双核，甚至多核；
- TWS 产品还要处理主从角色、左右耳同步、手机重连、多点切换、ANC/通透与低功耗。

只会写“单线程裸机”，进音频 SDK 会迷路：音频 DMA、DSP 任务、协议栈回调、Flash/OTA 分属不同核/线程，必须知道数据怎么跨核流动。

## 底层机制

### 1. 典型双核分工

```text
MCU 核：BLE/Classic 协议栈事件、UI、电源、传感器、OTA、Flash、用户状态机
DSP 核：LC3/SBC/AAC codec、EQ/ANC/ENC、mixer、resampler、音频 DMA、声学算法
```

- MCU 负责“设备与协议”，DSP 负责“实时音频管线”；
- 两核通过 mailbox/共享内存/硬件 IPC 交换控制命令与音频缓冲描述符；
- 共享内存要注意 cache 一致性、对齐、所有权（谁写谁读）和内存屏障；
- DSP 任务必须按 10/20ms 帧截止时间调度，不能被 MCU 侧长临界区拖死。

### 2. 音频 SDK 的常见分层

| 层 | 典型职责 | 你要看什么 |
|---|---|---|
| Boot/BSP | 上电、时钟、Flash、PMU、引脚复用 | 启动链、分区、功耗模式 |
| BT Stack | Classic/BLE 协议栈、Profile、连接管理 | 回调上下文、事件队列、内存池 |
| Audio Framework | 采集/播放流、路由、mixer、codec 管线 | 流状态机、DMA、同步时钟 |
| DSP/Algorithms | EQ/ANC/ENC/AEC/PLC/resampler | 帧长、MIPS、延迟、定点格式 |
| Application | 配对、按键、提示音、OTA、产测 | 状态机、异常恢复、日志 |

BES、Airoha、CSR BlueLab 的具体 API 和目录结构不同，但都可以用这五层去读；真正的移植工作是把硬件抽象、消息机制和音频链路对上，而不是背函数名。

### 3. TWS 主从同步与时钟漂移

TWS 左右耳各自有本地时钟，标称都是 48MHz/24MHz 晶振，但实际有 ppm 差异。主耳按 10/20ms 产帧，从耳要跟着播放；若从耳时钟更快，会越来越早消耗缓冲（underrun）；更慢则缓冲越积越深（overrun）。常见补偿手段：

- 丢一帧/补一帧（简单但可能听感突变）；
- 交叉淡化或 PLC 掩盖；
- 异步重采样（质量更好，DSP 成本更高）；
- 主从共享时间戳/锚点，按水位缓慢校正，避免瞬间大幅调整。

## 脚本实测

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/22_audio_soc.py
```

```text
dual-core task split (typical):
  MCU core : BLE host/controller events, UI, power, sensor, OTA, flash
  DSP core : LC3/SBC codec, EQ/ANC/ENC, mixer, resampler, audio DMA
TWS drift +20ppm compensate=False -> {'max_depth': 2, 'underruns': 3, 'overruns': 0, 'corrections': 0, 'final_depth': 0}
TWS drift +20ppm compensate=True  -> {'max_depth': 3, 'underruns': 0, 'overruns': 0, 'corrections': 3, 'final_depth': 3}
TWS drift -20ppm compensate=False -> {'max_depth': 7, 'underruns': 0, 'overruns': 3, 'corrections': 0, 'final_depth': 6}
TWS drift -20ppm compensate=True  -> {'max_depth': 5, 'underruns': 0, 'overruns': 0, 'corrections': 4, 'final_depth': 5}
同步原则：音频帧按 10ms/20ms 定时；主从用同一时间基准；漂移用丢/补一帧或异步重采样，绝不让缓冲无限增长
```

模型里 +20ppm 表示从耳消耗更快，不补偿会耗尽缓冲产生 underrun；-20ppm 表示消耗更慢，不补偿会堆积 overrun。补偿后 underrun/overrun 归零，但会产生 `corrections`，说明“用少量重复/丢弃/重采样换稳定”。

## 厂商 SDK 阅读法（guided）

1. 先找启动流程：复位向量 → Bootloader → 主 SDK 初始化 → 协议栈启动；
2. 找事件循环/消息队列：BT 回调在中断还是任务上下文执行，能否阻塞；
3. 找音频流状态机：start/stop/suspend、路由切换、codec 配置、DMA 回调；
4. 找双核通信：mailbox/共享内存/消息 ID，确认内存归属和 cache 策略；
5. 找功耗模式与看门狗：蓝牙连接保持时能否深睡，音频播放时最低电流；
6. 找产测/OTA：量产地址、校准数据、双 Bank 或回滚机制。

每个平台都要实际看 SDK 头文件、链接脚本、demo 工程和 FAE 文档后再写结论；不要把本课的“通用结构”当成某颗芯片的真实 API。

## 踩雷集锦

1. **把 DSP 当普通线程**：DSP 硬实时帧截止时间，MCU 侧长时间关中断/阻塞会直接卡音。
2. **共享内存没有所有权**：两核同时写同一 buffer，出现随机爆音/花屏式数据损坏。
3. **只做丢帧补偿不做平滑**：缓冲水位来回振荡，听感像“呼吸/卡顿”。
4. **把 SDK demo 当产品架构**：demo 没有低电、异常、OTA、产测和长期稳定性。
5. **忽略主从角色切换**：手机断开/重连后左右耳角色变化，旧状态没清理。

## 动手练习

1. 给 3000 秒、20ppm 的链路算总漂移帧数（10ms 帧），解释为什么要补偿。
2. 画出 MCU-DSP 的 3 条消息：启动音频、切换 codec、停止音频，并标出谁释放 buffer。
3. 选一个厂商 SDK（Nordic/TI/FRECHIP/BES/Airoha/CSR），写出它的五层结构阅读笔记，明确哪些结论来自官方文档。

## 本章重点整理

- 音频 SoC 的典型分工是 MCU 管设备/协议、DSP 管实时音频；跨核通信和共享内存是核心风险。
- 音频 SDK 可按 Boot/BSP、BT Stack、Audio Framework、DSP、Application 五层阅读。
- TWS 主从时钟有 ppm 差，必须做缓冲水位管理与漂移补偿。
- 厂商 API 必须 `guided` 验证，机制可以先在仿真里跑通。

## 自我检核

- [ ] 能说出 MCU 核与 DSP 核各负责什么
- [ ] 能解释 +20ppm 和 -20ppm 分别导致 underrun 还是 overrun
- [ ] 能画出 SDK 五层结构
- [ ] 能列出双核共享内存的 3 个风险

## 延伸阅读

- **[BES 官方资料入口](https://www.bestechnic.com/)** — BES
  - **读哪里**：产品线、SDK/工具链申请方式；具体 API 以实际 SDK 为准。
- **[Airoha / MediaTek 官方资料入口](https://www.airoha.com/)** — Airoha
  - **读哪里**：蓝牙音频 SoC、TWS 方案与开发文档入口。
- **[CSR BlueLab 资料入口](https://www.qualcomm.com/)** — Qualcomm
  - **读哪里**：BlueLab/CSR 音频开发历史文档；注意平台代际差异。
- **[Bluetooth LE Audio / BAP](https://www.bluetooth.com/specifications/specs/basic-audio-profile-1-0/)** — Bluetooth SIG
  - **读哪里**：ISO 音频流与多流同步，对应 TWS/LE Audio 产品。

→ [Ch 23 原理图与模拟基础](./23-schematic-analog-basics.md)
