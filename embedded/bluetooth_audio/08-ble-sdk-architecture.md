# Ch 08 — BLE SDK 架构：SoftDevice、Zephyr、SimpleLink 与事件循环

> **目标**：拿到任意 BLE SDK 能在 30 分钟内找到入口、事件循环、协议栈回调、内存图和配置宏；理解“ISR 只做短活、重活 defer”的通用模式。

> **环境**：`.scratch/radar-env/bin/python`，脚本 [`code/08_ble_sdk_sched.py`](./code/08_ble_sdk_sched.py) 已实测；厂商 SDK 部分为 `guided`。

## 为什么需要这个？

JD 写“有 Nordic/ TI/富芮坤 SDK 经验”，面试官真正想确认的是：换一个 SDK 你还能不能快速上手？SDK 的 API 名字不同，但结构高度相似：

- 启动 → 初始化协议栈 → 注册回调 → 启动广播 → 事件循环；
- 协议栈事件（连接/断连/写特征/MTU）通过回调或队列上报；
- 中断/Radio 事件必须快速返回，耗时操作 defer 到任务/主循环；
- 内存（协议栈 RAM、DMA buffer、栈）是硬约束。

## 常见 SDK 结构对照

| SDK/平台 | 协议栈形态 | 事件模型 | 工具链 |
|---|---|---|---|
| Nordic nRF5 SDK + SoftDevice | 预编译 SoftDevice（SVC 调用） | `sd_*` + `ble_evt_t` 回调 | Keil/IAR/GCC |
| Nordic nRF Connect SDK | Zephyr + 开源 Controller/Host | k_thread/k_queue/workqueue | GCC + west |
| TI SimpleLink CC26xx | ROM BLE stack + 驱动库 | 事件回调 + `Power`/`Util` | CCS/IAR |
| 富芮坤 FRECHIP | 厂商 BLE SDK + 例程 | 回调/消息循环 | Keil/GCC |
| STM32WB | STM32Cube + 协处理器 | IPCC + 回调 | CubeIDE/Keil/IAR |
| Zephyr | 开源 Controller/Host | k_thread/workqueue | GCC/west |

## 一个通用 SDK 的启动路径

```text
main()
  → 时钟/电源/引脚初始化
  → log/UART/RTT 初始化
  → BLE stack init（配置 RAM/角色/MTU/连接数）
  → 注册 BLE 事件回调（连接/断连/GATT/MTU）
  → GATT 服务注册（句柄表/特征/CCCD）
  → 启动广播
  → for(;;) { 事件分发 / 睡眠 / WFI }
```

Nordic 的 `ble_stack_init`/`gap_params_init`/`gatt_init`/`services_init`/`advertising_init`/`advertising_start` 就是这条路径的展开；Zephyr 则是 `bt_enable` + `bt_le_adv_start` + 线程/工作队列。

## 事件循环 vs 回调 vs ISR

`08_ble_sdk_sched.py` 模拟两种写法：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/08_ble_sdk_sched.py
```

```text
== deferred (ISR 只置标志，重活交给调度器) ==
t=   0 radio_irq_short    dur=1ms end=1
t=   1 audio_frame_due    dur=1ms end=2
t=   2 deferred_adv_process dur=1ms end=3
t=   3 sensor_poll        dur=1ms end=4
== blocking (ISR/回调里做长活) ==
t=   0 radio_irq_long_work dur=6ms end=6
t=   6 audio_frame_due    dur=1ms end=7
t=   7 sensor_poll        dur=1ms end=8
audio_late_ms=5 (到期 t=1, 实际执行 t=6)
rule=ISR/radio callback <= 几十 us；重活 defer；audio 20ms 周期要留 jitter 预算
```

原则：

- **ISR/radio callback**：置标志、搬少量数据、发信号量/队列，几十 µs 内返回；
- **workqueue/task**：解析协议事件、跑状态机、写 Flash、处理音频；
- **协议栈 API 调用**：多数 SDK 不允许在 ISR 里调用非 `_from_isr` 的 API；
- **共享变量**：`volatile` + 临界区/原子/队列，不能用“碰巧能跑”。

## 如何快速读一个新 SDK

1. 找 **examples 目录**：最小 broadcaster/peripheral、GATT server。
2. 找 **初始化链**：时钟、SoftDevice/stack、调度器、GATT、广播。
3. 找 **事件类型**：枚举/回调结构（`ble_evt_t`、`bt_gatt_*`）。
4. 找 **内存图**：linker script、SoftDevice RAM 起始、堆/栈、DMA buffer。
5. 找 **配置宏**：MTU、连接数、日志、PHY、低功耗、RTT。
6. 找 **错误码**：`uint32_t err_code`/`int err` 如何转字符串。
7. 跑最小例程，改一个参数，观察日志/Sniffer。

## 内存与调度约束

- SoftDevice/ROM stack 占固定 RAM；应用 RAM 起点由协议栈决定。
- 连接数 × 每连接缓冲 + GATT 表 + 音频 DMA 是主要消耗。
- 动态 `malloc` 在嵌入式产品里应避免；用静态池/环形缓冲。
- 协议栈事件队列满会丢事件或断连；应用回调不能长时间阻塞。
- 低功耗：任务阻塞在队列/WFI，不是 busy loop。

## 踩雷集锦

1. **在协议栈回调里做 Flash 写/长打印**：错过连接事件/音频 deadline。
2. **在 ISR 里调非 ISR-safe API**：随机 HardFault/协议栈崩。
3. **忽略 SDK 版本与配置**：例程能跑但 MTU/角色/PHY 没开。
4. **把协议栈 RAM 算错**：链接脚本/堆越界，表现为随机崩溃。
5. **以为 Zephyr API 和 nRF5 SDK 能直接互相替换**：抽象层要自己写。

## 动手练习

1. 在 `08_ble_sdk_sched.py` 里把 `radio_irq_long_work` 改成 20ms，观察音频延迟。
2. 画一张你目标平台（如 nRF52）的内存图：Bootloader、SoftDevice、应用 RAM、栈、DMA。
3. 找 Nordic/Zephyr 的 GATT server 例程，列出“广播→连接→写特征→通知”的 5 个入口函数。

## 本章重点整理

- SDK 共性：初始化 → 协议栈 → 回调/事件 → GATT/广播 → 主循环/任务。
- ISR/radio callback 必须短；重活 defer 到任务/工作队列。
- 换 SDK 学的是结构、内存图、事件模型，不是照搬 API 名。
- 厂商 SDK 细节需在目标板验证（guided）。

## 自我检核

- [ ] 能画出 nRF5 SDK / Zephyr 的启动链
- [ ] 能解释为什么回调里不能阻塞
- [ ] 能列出读新 SDK 的 5 个入口
- [ ] 能说出 SoftDevice RAM 与链接脚本的关系

## 延伸阅读

- **[Nordic nRF5 SDK Documentation](https://docs.nordicsemi.com/)** — Nordic Semiconductor
  - **读哪里**：BLE stack init、SoftDevice API、BLE event handling；`guided` 参考。
- **[Zephyr Bluetooth API](https://docs.zephyrproject.org/latest/connectivity/bluetooth/api/index.html)** — Zephyr
  - **读哪里**：GATT Server/Client、connection management、workqueue。
- **[TI SimpleLink Academy: Bluetooth LE](https://dev.ti.com/tirex/explore/)** — Texas Instruments
  - **读哪里**：BLE 基础实验、事件/回调模型；平台差异参考。

→ [Ch 09 BLE Profile 与产品](./09-ble-profiles-products.md)
