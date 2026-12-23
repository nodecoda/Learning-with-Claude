# Ch 11 — 启动、链接脚本与 DFU/OTA

> **目标**：理解向量表、Reset_Handler、`.data/.bss`、链接脚本与内存布局；能设计双 Bank OTA、CRC/签名校验、trial boot 与回滚。

> **环境**：`arm-none-eabi-gcc 14.2.1`、`qemu-system-arm 10.2.1`；脚本 [`code/11_fw_layout.py`](./code/11_fw_layout.py) 与 [`code/11_startup.c`](./code/11_startup.c) 已实测。

## 为什么需要这个？

固件“能跑”不难，难的是：

- 上电后为什么进不了 `main`？（向量表/启动文件/栈顶）
- 全局变量为什么没初始化？（`.data` 没拷、`.bss` 没清）
- OTA 断电为什么变砖？（没有双 Bank/trial/回滚）
- Bootloader 跳应用为什么 HardFault？（VTOR/向量表对齐/Thumb 地址）
- 升级后配置丢失？（Flash 布局/参数区）

## 启动流程

```text
上电/复位
  → 读向量表[0] 作为 MSP
  → 读向量表[1] 作为 Reset_Handler（Thumb 地址 bit0=1）
  → Reset_Handler:
       拷 .data (Flash LMA → RAM VMA)
       清 .bss
       SystemInit / 时钟
       跳 main()
```

最小启动文件见 [`code/11_startup.c`](./code/11_startup.c)，链接脚本见 [`code/11_cortex_m.ld`](./code/11_cortex_m.ld)。交叉编译实测：

```bash
arm-none-eabi-gcc -mcpu=cortex-m3 -mthumb -O2 -ffreestanding -nostdlib \
  -Wall -Wextra -Werror -T embedded/bluetooth_audio/code/11_cortex_m.ld \
  embedded/bluetooth_audio/code/11_startup.c -o /tmp/11_startup.elf
arm-none-eabi-size /tmp/11_startup.elf
```

实际结果：

```text
   text    data     bss     dec     hex filename
    180       4       0     184       b8 /tmp/11_startup.elf
```

`text=180` 字节包含向量表与代码；`data=4` 对应 `g_counter` 初值；`bss=0` 因为无未初始化全局。

## 链接脚本要点

| 段 | 作用 | 常见错误 |
|---|---|---|
| `.isr_vector` | 向量表，通常 128/256B 对齐 | 不对齐导致 VTOR 设置失败 |
| `.text` | 代码 + 只读数据 | 超过 Flash 分区 |
| `.data` | 有初值全局变量，LMA 在 Flash、VMA 在 RAM | 忘记 `AT > FLASH` |
| `.bss` | 未初始化全局变量，启动清零 | 放进 Flash/没清 |
| `.mock_regs`/DMA | 特殊对齐缓冲 | 被优化/未对齐 |

Bootloader 跳转应用前通常要：关闭中断/看门狗、设置 `SCB->VTOR = APP_BASE`、确认应用向量表 MSP/Reset 合法、用函数指针跳转（Thumb bit 已置位）。

## 双 Bank OTA 布局

以 1MB Flash 为例（脚本实测）：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/11_fw_layout.py
```

```text
flash=1024KiB bootloader=32KiB meta=4KiB slot=492KiB
layout: 0x000000 bootloader | 0x008000 metaA | 0x009000 metaB | 0x00A000 slotA | 0x085000 slotB
normal boot: {'result': 'normal', 'active': 'A'}
stage B crc=0xB4066F8B
trial1: {'result': 'trial', 'slot': 'B', 'attempt': 1}
trial2: {'result': 'trial', 'slot': 'B', 'attempt': 2}
trial3: {'result': 'trial', 'slot': 'B', 'attempt': 3}
trial4: {'result': 'rollback', 'active': 'A'}
new trial: {'result': 'trial', 'slot': 'B', 'attempt': 1}
confirmed active: B version: 1.2.0
bad image crc -> {'result': 'reject_bad_crc', 'active': 'B'}
```

- **Bootloader**：只做启动选择/校验/DFU 接收，尽量小；不要和音频/BLE 抢资源。
- **Metadata A/B**：存 active slot、version、CRC/签名、trial 计数；掉电安全（双副本 + 提交顺序）。
- **Slot A/B**：新固件写 inactive slot；校验通过后设 pending，重启进 trial。
- **Trial boot**：新固件启动后第一次自检通过由应用/协议栈 `confirm`；连续失败 N 次回滚旧 slot。
- **校验**：CRC 只防传输错误；防恶意需要签名（ECDSA/Ed25519/HMAC），密钥在安全区/OTP。

## OTA 状态机

```text
IDLE → DOWNLOADING → VERIFY → PENDING_TRIAL → TRIAL_RUN → CONFIRMED
                         │            │            │
                         └─ reject ───┴─ rollback ─┘
```

每个状态都要考虑：断电、BLE 断连、Flash 写失败、看门狗、低电（低电禁止 OTA）。

## 踩雷集锦

1. **向量表没对齐/VTOR 没设**：应用一开中断就 HardFault。
2. **`.data` 没 `AT > FLASH`**：初值没存 Flash，上电是随机值。
3. **OTA 直接覆盖运行区**：断电/校验失败即变砖；必须双 Bank。
4. **只校验 CRC 不验签**：攻击者可改固件+CRC。
5. **trial 计数存单份**：写一半掉电，状态不确定；元数据要双份+提交标记。

## 动手练习

1. 修改 `11_fw_layout.py` 的 Flash 为 512KB，重算 slots 并画布局。
2. 把 `trial_attempts` 上限从 3 改成 2，观察回滚点。
3. 给 Bootloader 写一份跳转前检查清单（MSP/Reset/VTOR/中断/看门狗）。

## 本章重点整理

- 启动：向量表 → Reset_Handler → `.data/.bss` → SystemInit → main。
- 链接脚本决定 Flash/RAM 布局；`.data` 的 LMA/VMA 必须分清。
- OTA 用双 Bank + 元数据 + trial/confirm + 回滚；断电安全是设计目标。
- CRC 防传输错误，签名防恶意；低电/看门狗/断连要纳入状态机。

## 自我检核

- [ ] 能默写 Cortex-M 启动 4 步
- [ ] 能解释 `.data` 的 LMA 与 VMA
- [ ] 能画双 Bank OTA 布局与 trial/rollback 流程
- [ ] 能说出 3 个 Bootloader 跳转失败原因

## 延伸阅读

- **[ARM Cortex-M3 TRM: Vector Table](https://developer.arm.com/documentation/)** — Arm
  - **读哪里**：Exception model、VTOR、Reset behavior。
- **[MCUboot Documentation](https://docs.mcuboot.com/)** — MCUboot
  - **读哪里**：双 slot、swap/overwrite、trial/confirm、抗掉电设计；与本章对照。
- **[Zephyr DFU/OTA](https://docs.zephyrproject.org/latest/services/device_mgmt/index.html)** — Zephyr
  - **读哪里**：MCUboot 集成、镜像校验；厂商 OTA 思路类似。

→ [Ch 12 时钟、低功耗与看门狗](./12-clock-power-watchdog.md)
