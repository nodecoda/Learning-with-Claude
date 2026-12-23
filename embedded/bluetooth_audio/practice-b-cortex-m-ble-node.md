# 练习 B — QEMU Cortex-M BLE 传感器节点

## 目标

用 `arm-none-eabi-gcc + QEMU mps2-an385` 跑一个裸机 Cortex-M3 BLE 传感器节点：启动/POST、SysTick、模拟 I2C 传感器、BLE 广播/连接/通知、看门狗服务与故障安全态；用 pytest 验证输出。

## 背景与动机

Chapter 10–14 讲了向量表、SysTick、DMA/环形缓冲、外设和故障。真实开发板不一定随时在手，但 QEMU 可以验证“启动代码写得对不对、中断有没有进、状态机时序是否合理”。这个练习用极简 mock 外设替代真实 BLE/I2C 控制器，保留裸机启动、MMIO、SysTick、POST 与故障路径。

## 任务规格

1. 裸机启动：向量表、MSP、`.data` 拷贝、`.bss` 清零、`main`；
2. UART0（MPS2-AN385 地址 `0x40004000`）输出 POST/日志；SysTick 1ms 中断递增 tick；
3. `mock_ble` 寄存器/函数模拟：
   - 初始化 `MAGIC=0x424C4531`、`PRESENT=1`；
   - `mock_sensor_read` 返回温度/电池（每次 +100m°C / -5mV）；
   - `mock_radio_adv`、`mock_radio_notify` 递增计数；
   - 编译宏 `FAULT_SENSOR_I2C` 使 I2C 读取失败；
4. 正常固件：POST 通过 → 100ms 后“连接” → 每 20ms 读传感器并通知，共 3 次 → 输出 `[DONE] ... errors=0 dtc=0`；
5. 故障固件：POST 后传感器读失败 → 输出 `[FAULT] code=0x00000001 name=SENSOR_I2C_TIMEOUT` 与 `[SAFE_STATE] radio=off led=red reason=SENSOR_I2C_TIMEOUT`，不得继续广播/通知；
6. pytest 编译并运行正常/故障 ELF，验证启动、POST、地址范围、ADV/CONNECT、3 次传感器时间线、DONE/看门狗、故障安全和确定性。

## 如果你卡住了

- MPS2-AN385 的 UART0 寄存器在 `0x40004000`，SysTick 在 `0xE000E010`；先确认 QEMU 机器名 `mps2-an385`。
- 裸机没有 libc/启动文件，需要自己的 `startup.c` 和 `linker.ld`；`Reset_Handler` 必须把 `.data` 从 Flash 拷到 RAM、清 `.bss`。
- SysTick 的 `LOAD` 是 `CPU_HZ/TICK_HZ - 1`；本练习取 25MHz/1kHz，QEMU 下实际执行速度只用于得到递增 tick，测试断言的是事件顺序与相对时间 `120/140/160`。
- 固件最后会 `wfi` 死循环，测试用超时/读到 marker 后终止 QEMU；不要把“进程退出”当固件退出。
- 故障固件是通过 `-DFAULT_SENSOR_I2C=1` 编译，不是运行时注入；这样能验证编译配置/POST 路径，不依赖调试器改寄存器。

## 完整参考解答

固件：[`code/practice_b_firmware/`](./code/practice_b_firmware/)，测试：[`code/practice_b_test.py`](./code/practice_b_test.py)。

编译与运行：

```bash
make -C embedded/bluetooth_audio/code/practice_b_firmware all
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python -m pytest -q \
  embedded/bluetooth_audio/code/practice_b_test.py
```

正常固件实测输出（程序随后停在 `wfi`，外部 timeout 终止）：

```text
[BOOT] bt-node mps2-an385 reset ok
[POST] clock=OK sram=OK sensor=OK mock=0x20000004
[BLE] ADV ch=37,38,39 addr=C1B2A3B4C5D6 interval_ms=100
[BLE] CONNECT interval_ms=30 mtu=247
[SENSOR] t=120 temp_mc=25000 batt_mv=3900
[BLE] NOTIFY seq=0 temp_mc=25000 batt_mv=3900
[SENSOR] t=140 temp_mc=25100 batt_mv=3895
[BLE] NOTIFY seq=1 temp_mc=25100 batt_mv=3895
[SENSOR] t=160 temp_mc=25200 batt_mv=3890
[BLE] NOTIFY seq=2 temp_mc=25200 batt_mv=3890
[DONE] adv=1 connect=1 notify=3 errors=0 wdg_services=159 dtc=0
```

故障固件实测输出：

```text
[BOOT] bt-node mps2-an385 reset ok
[POST] clock=OK sram=OK sensor=OK mock=0x20000004
[FAULT] code=0x00000001 name=SENSOR_I2C_TIMEOUT
[SAFE_STATE] radio=off led=red reason=SENSOR_I2C_TIMEOUT
```

说明：

- `mock=0x20000004` 是 MPS2 SRAM 中 mock 结构体地址，测试断言在 `0x20000000–0x20400000`；
- `wdg_services` 依赖 QEMU 调度速度，测试只要求 `>0`，不要把它当精确耗时；
- 测试结果：`6 passed`（练习 B）；
- 故障路径验证了“发现传感器 I2C 超时 → 关射频/LED → 进入 SAFE_STATE”，没有输出 `[DONE]`，也没有继续广播。

## 验收标准

- [ ] `make -C ... all` 生成正常/故障两个 ELF，无 `-Werror` 警告；
- [ ] 正常输出包含 `[BOOT]`、`[POST]`、ADV/CONNECT、3 组 SENSOR/NOTIFY、`[DONE]`；
- [ ] `t=120/140/160`、温度 `25000/25100/25200`、电量 `3900/3895/3890` 与代码一致；
- [ ] 故障 ELF 输出 `[FAULT]` 和 `[SAFE_STATE]`，不出现 `[DONE]`/`[BLE] ADV`；
- [ ] `pytest` 6 项全过，包含确定性重复运行。

## 常见错误与排查

| 现象 | 可能原因 | 排查 |
|---|---|---|
| QEMU 无输出 | 向量表/链接地址错、UART 未初始化 | 看 map、确认 ELF 入口、检查 UART0 基址 |
| 卡在 reset | `.data` 拷贝/栈顶/`_estack` 错 | 用 GDB 看 PC/MSP，检查 linker.ld |
| 没有 SENSOR 输出 | SysTick 未使能或 `wfi` 永不唤醒 | 检查 SYSTICK CTRL、NVIC/异常入口 |
| 故障固件仍广播 | `FAULT_I2C` 没传入或提前返回 | 检查 Makefile `-DFAULT_SENSOR_I2C=1` |
| mock 地址断言失败 | 打印/解析进制不对 | 统一十六进制格式，并检查 SRAM 区间 |

## 扩展挑战

1. 把 `mock_sensor_read` 改成真实 I2C 状态机（START/ADDR/ACK/DATA/NACK/STOP）并加超时重试；
2. 用 SysTick 实现软件看门狗窗口：服务过早/过晚都复位；
3. 把通知失败（NACK/断连）转成状态机事件，尝试重连而不是直接停机。

## 自我检核

- [ ] 能解释 `.data/.bss` 在启动时怎么初始化
- [ ] 能说出 UART0/SysTick 的基址与初始化步骤
- [ ] 能解释正常/故障固件为什么走不同输出路径
- [ ] 能用 QEMU 输出证明故障后没有继续广播

→ [Ch 16 数字音频基础](./16-digital-audio-basics.md)
