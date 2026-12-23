# Ch 31 — 常见 Bug 与调试：竞态、栈、DMA/cache、I2C 与断连

> **目标**：把嵌入式高频故障归纳成可复现、可验证的 bug 模式：lost update/竞态、栈溢出、DMA/cache、I2C 死锁、音频 underrun、BLE 断连；能写出“先复现再修”的调试记录。

> **环境**：`.scratch/radar-env/bin/python`；脚本 [`code/31_bug_repro.py`](./code/31_bug_repro.py) 已实测。HardFault/cache/射频波形类问题需要 QEMU/开发板/仪器进一步验证，文中给出方法。

## 为什么需要这个？

现场 bug 的特点是“偶发、复现难、日志少”：

- 两个任务/ISR 同时改计数器，偶尔少一次；
- 栈只差几十字节，平时没事，深层中断一来就 HardFault；
- M7 上 DMA 收音频，CPU 读到旧 cache，偶尔爆音；
- I2C 从设备忙/总线被拉低，驱动死等，看门狗复位；
- 音频 buffer 水位低，丢一帧就 underrun；
- BLE 连接参数/干扰/看门狗/手机行为叠加，偶发断连。

没有“最小复现 + 证据”思维，只能靠猜和重启。

## 底层机制

### 1. 竞态与 lost update

非原子读改写：

```text
Task A: v = counter;      // 读 0
Task B: v = counter;      // 也读 0
Task A: counter = v + 1;  // 写 1
Task B: counter = v + 1;  // 又写 1 -> 期望 2，实际 1
```

修复：临界区关中断（短）、原子 RMW、或让单一任务持有变量（消息队列传递）。注意 `volatile` 只保证“每次都访问内存/不被优化掉”，不保证复合操作原子性，也不保证多核顺序；多核/任务还要内存屏障/锁。

### 2. 栈溢出与 HardFault

常见原因：大数组进栈、递归、深调用链、中断嵌套、RTOS 任务栈太小、回调里跑重活。症状是随机 HardFault/变量被踩。处理：测最坏栈水位、静态分析栈用量、HardFault 看栈帧/CFSR、必要时把大缓冲移静态区/堆外内存池。

### 3. DMA 与 cache 一致性

DMA 绕过 CPU cache 直接读/写 RAM：

- CPU 写 buffer 还在 cache → DMA 发旧数据：需 clean；
- DMA 写 buffer 到 RAM → CPU 读到旧 cache：需 invalidate；
- 缓冲区按 cache line 对齐，避免 invalidate 邻近变量；
- 或用 MPU 设 non-cacheable 区域 + 内存屏障。M0/M3 无 D-cache 问题较少，M7/M33 必须考虑。

### 4. I2C 死锁与音频 pop

I2C 常见：从设备未上电/地址错/时钟拉伸、总线被拉低、重试无超时、在 ISR 里等待。处理：上电时序/复位脚、总线恢复（9 个 SCL 脉冲）、超时与错误码、互斥访问、逻辑分析仪看 SDA/SCL。音频 pop 常见于 mute 顺序、DMA 未对齐/underrun、功放使能与 DAC 偏置不同步。

### 5. BLE 断连

排查维度：连接参数（interval/latency/timeout）、RSSI/PER、2.4GHz 干扰/天线、手机兼容、看门狗/复位原因、协议栈内存/事件队列溢出、低电。不要只改 `supervision timeout` 掩盖问题。

## 脚本实测

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/31_bug_repro.py
```

```text
race: expected=2 actual=1 lost=1
fixed: expected=2 actual=2 lost=0
audio underrun: buffer=3 frames consume=5 -> 2 frames dropped/glitch
bug patterns:
  1) ISR 与主循环共享变量未 volatile/未关中断 -> 编译器缓存或撕裂；用临界区/原子/队列
  2) 栈溢出/HardFault -> 先看 CFSR/BFAR/栈帧，再量 map 栈余量
  3) DMA/cache 一致性 -> M7 上 DMA 缓冲要对齐、clean/invalidate、屏障
  4) I2C 死锁/音频 pop -> 总线互斥、超时重试、先 mute 再切路由
  5) BLE 断连 -> 查 supervision timeout、连接参数、2.4GHz 干扰/天线、看门狗复位
```

## 最小复现与修复流程

1. **固定环境**：版本、板号、SN、手机型号、连接/音频场景、日志等级；
2. **缩小触发**：只保留必要任务/外设/数据，构造确定性复现；
3. **加证据**：事件时间线、计数器、HardFault 栈帧、抓包、电流/波形；
4. **先锁行为再修**：写测试/断言/故障注入，修完回归；
5. **记录根因**：不是“重启好了”，而是哪个共享资源/时序/配置错了。

## 踩雷集锦

1. **把 `volatile` 当锁**：读改写仍可能丢更新；多核还需屏障。
2. **栈加一点“应该够了”**：没有栈水位测量，问题会以随机 HardFault 回来。
3. **DMA buffer 不对齐 cache line**：invalidate 时把相邻变量冲掉，日志都看不出。
4. **I2C 无超时/在 ISR 里等**：一个从设备异常拖死整机，看门狗背锅。
5. **断连只改 timeout**：掩盖干扰/功耗/协议栈问题，现场依旧掉线。

## 动手练习

1. 在 `31_bug_repro.py` 里写一个“中断置 flag、主循环清 flag”的复现，说明为什么要原子/临界区。
2. 为 I2C 驱动写超时与总线恢复伪代码（含 9 个 SCL 脉冲）。
3. 写一份 HardFault/RF 断连/音频 underrun 的三选一排查清单，各列 5 个证据。

## 本章重点整理

- 高频 Bug 多是资源/时序/原子性问题：竞态、栈、DMA/cache、I2C、缓冲水位、无线参数。
- `volatile` 只解决可见性，不解决原子性/顺序；锁/临界区/队列/屏障各有边界。
- 先最小复现、加证据、锁行为，再修；不要用“重启/加 timeout”掩盖。
- 无线问题要和协议抓包、功耗、天线/干扰、看门狗/复位原因一起看。

## 自我检核

- [ ] 能解释 lost update 并给出两种修复
- [ ] 能说出 volatile 不保证什么
- [ ] 能解释 DMA clean/invalidate 的方向
- [ ] 能列出 BLE 断连的 5 个排查维度

## 延伸阅读

- **[ARM Cortex-M Memory Barriers / Cache](https://developer.arm.com/documentation/)** — Arm
  - **读哪里**：DMB/DSB/ISB、D-cache、MPU 配置。
- **[FreeRTOS Concurrency / Priority Inversion](https://www.freertos.org/Documentation/02-Kernel/02-Kernel-features/00-RTOS-fundamentals)** — FreeRTOS
  - **读哪里**：互斥量、优先级继承、中断安全 API。
- **[Bluetooth Core Specification — Link Layer/LL Control](https://www.bluetooth.com/specifications/specs/core-specification/)** — Bluetooth SIG
  - **读哪里**：连接参数、断连原因、监督超时。

→ [Ch 32 厂商 SDK 对比](./32-vendor-sdk-comparison.md)
