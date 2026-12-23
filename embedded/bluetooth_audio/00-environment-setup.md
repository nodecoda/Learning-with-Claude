# Ch 00 — 环境搭建：Python、host C、Cortex-M/QEMU 与虚拟 BLE/音频

> **目标**：把整门课需要的工具链一次跑通；知道哪些实验本机实测、哪些必须厂商 SDK/硬件（guided）。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4 + NumPy 2.5.5 + pytest 9.2.0）、gcc 15.2.0、arm-none-eabi-gcc 14.2.1、qemu-system-arm 10.2.1，Linux x86_64。

## 为什么需要这个？

蓝牙岗位的坑，十有八九不是“语法不会”，而是环境/时序/数据看不到：

- 没有 BLE 抓包，就不知道广播包为什么被手机忽略；没有音频采样，就分不清爆音是编码、抖动缓冲还是功放。
- 没有 Cortex-M 实验，就把 `volatile`、ISR、SysTick、栈溢出当成玄学。
- 没有厂商 SDK/板子，照样可以先把协议、状态机、RTOS 和音频管线跑通；等拿到 SDK 时只学 API 和硬件差异，而不是从零理解概念。

本章不装大而全的 IDE，而是搭一个**可重复、可测量**的最小实验室。

## 本机工具链实测

运行：

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/00_env_probe.py
```

实测输出：

```text
python=3.14.4 numpy=2.5.5
platform=Linux x86_64
gcc=gcc (Ubuntu 15.2.0-16ubuntu1) 15.2.0
arm-none-eabi-gcc=arm-none-eabi-gcc (15:14.2.rel1-1) 14.2.1 20241119
qemu-system-arm=QEMU emulator version 10.2.1 (Debian 1:10.2.1+ds-1ubuntu3.4)
simulation_route=python+numpy, host-C, Cortex-M firmware on QEMU, virtual BLE/audio pipelines
vendor_sdk=guided (Nordic/TI/FRECHIP/BES/Airoha/CSR require SDK, probe, and board)
```

## 目录结构与每个工具的分工

```text
embedded/bluetooth_audio/
├── README.md                 课程地图
├── 00..35-*.md               36 章
├── practice-a..d-*.md        4 个练习
├── final-project-*.md        端到端 Final
└── code/
    ├── NN_*.py               Python 仿真（BLE/音频/电源/系统设计）
    ├── NN_*.c                host C（寄存器/环形缓冲）
    ├── practice_a_*.py       练习 A
    ├── practice_b_firmware/  Cortex-M 裸机固件（QEMU）
    ├── practice_c_*.py       练习 C
    ├── practice_d_*.py       练习 D
    └── final_*.py            Final
```

| 工具 | 用来验证什么 | 不能替代什么 |
|---|---|---|
| Python/NumPy | BLE 包、链路预算、音频 SNR、抖动缓冲、功耗模型 | 真实 radio 时序、SDK 行为 |
| host gcc | C 位运算、环形缓冲、定点/浮点对比 | Cortex-M 中断/链接脚本 |
| arm-none-eabi-gcc + QEMU | 启动、向量表、SysTick、UART、ISR | 真实芯片外设/低功耗电流 |
| pytest | 回归测试，保证改参数后行为可复现 | 射频/声学暗室测试 |
| 厂商 SDK + 板子 | 真实 BLE 控制器、功耗、产测 | 本机没有，标 `guided` |

## 先跑三条基线命令

```bash
# 1) 查看 BLE PHY / 链路预算
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/03_ble_phy.py

# 2) 跑全部 Python/C 测试（含 QEMU 固件；首次会编译）
.scratch/radar-env/bin/python -m pytest -q embedded/bluetooth_audio/code/*_test.py

# 3) 跑 Final 设备仿真
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/final_bt_device.py --scenario all
```

## 为什么用 QEMU `mps2-an385` 而不是买板子？

`mps2-an385` 是 ARM 官方 MPS2 平台，QEMU 自带 Cortex-M3、CMSDK UART、SysTick 和 SRAM/Flash 映射。对学习启动代码、向量表、SysTick、裸机状态机足够；它**不模拟** nRF52 的 Radio、BLE Link Layer、STOP 模式电流，所以：

- BLE 协议与音频算法用 Python 仿真（可观测、可断言）；
- MCU 启动/中断/寄存器用 QEMU 裸机（真交叉编译、真 ELF、真启动）；
- 厂商 SDK、射频、功耗、产测全部明确 `guided`。

## 读厂商 SDK 前要建立的 5 个习惯

1. **先找入口，不背 API**：`main()` → 初始化 → 事件循环/任务 → 回调。
2. **先看内存图**：Flash/RAM 布局、协议栈占用、DMA buffer、栈大小。
3. **先抓时序**：SysTick、连接事件、音频帧周期、DMA 半满/全满。
4. **先做可观测**：UART/RTT 日志、计数器、GPIO 翻转、BLE Sniffer。
5. **先写最小复现**：不要让“SDK 很大”变成不敢改的理由。

## 动手练习

1. 运行 `00_env_probe.py`，确认你机器上缺少哪个工具；至少让 Python 与 host gcc 可用。
2. 把 `03_ble_phy.py` 里的 `tx_dbm` 从 0 改到 +8，观察 30 m 处 margin 的变化，并解释为什么不是线性增加距离。
3. 打开 `embedded/bluetooth_audio/code/`，列出所有 `.py` 与 `.c` 文件，按“BLE/音频/MCU/产品”分类。

## 本章重点整理

- 本课是 **仿真优先 + 真交叉编译 Cortex-M**，不是纸上谈兵；每条输出可复现。
- 厂商 SDK/真实 RF/声学测试必须 `guided`，不能伪造“实测”。
- 测试是课程的一部分：改参数后先回归，避免把教学示例改坏。

## 自我检核

- [ ] 能说出 Python、host C、QEMU 裸机各自验证什么
- [ ] 知道为什么没有硬件也能做 BLE/音频协议与状态机训练
- [ ] 能跑通 `pytest` 与 `final_bt_device.py`，并读懂失败信息
- [ ] 能解释 `guided` 在本课中的含义

## 延伸阅读

- **[Bluetooth Core Specification](https://www.bluetooth.com/specifications/specs/core-specification/)** — Bluetooth SIG
  - **读哪里**：先看 Vol 6 Part B（Link Layer）与 Vol 3 Part F（ATT）；本课 Ch 04–06 对应这里。
  - **为什么读**：权威定义，遇到“到底谁发谁收”时以它为准。
- **[QEMU Arm System emulation](https://www.qemu.org/docs/master/system/target-arm.html)** — QEMU 文档
  - **读哪里**：MPS2 / `mps2-an385` 板级说明；本课 Ch 10–11 与 Practice B 使用。
- **[Zephyr Bluetooth documentation](https://docs.zephyrproject.org/latest/connectivity/bluetooth/bluetooth.html)** — Zephyr Project
  - **读哪里**：Bluetooth Host/Controller、GATT、LE Audio 章节；作为开源 BLE 栈的参照。

→ [Ch 01 JD 技能地图](./01-jd-skill-map.md)
