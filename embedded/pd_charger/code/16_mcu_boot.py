#!/usr/bin/env python3
"""Ch 16：Cortex-M 启动流程、链接脚本/内存布局、栈/堆、MPU/watchdog 与 MCU 选型。

复用 practice_c_firmware/linker.ld 与 startup.c：向量表 -> Reset_Handler ->
.data 从 Flash 拷到 RAM -> .bss 清零 -> main。内存数字是教学示例，
真实板子以编译器 map 文件与数据手册为准。
"""
from __future__ import annotations

from dataclasses import dataclass

# 与 practice_c_firmware/linker.ld 对齐的 MPS2-AN385 示例存储区
FLASH_ORIGIN, FLASH_SIZE = 0x00000000, 4 * 1024 * 1024
RAM_ORIGIN, RAM_SIZE = 0x20000000, 4 * 1024 * 1024
ISR_ALIGN = 128
VECTOR_NAMES = [
    "_estack", "Reset_Handler", "NMI_Handler", "HardFault_Handler",
    "MemManage_Handler", "BusFault_Handler", "UsageFault_Handler", "Reserved",
    "Reserved", "Reserved", "Reserved", "SVC_Handler",
    "DebugMon_Handler", "Reserved", "PendSV_Handler", "SysTick_Handler",
]


@dataclass(frozen=True)
class Section:
    name: str
    vma: int
    size: int
    lma: int | None = None      # None 表示与 VMA 相同

    @property
    def flash_bytes(self) -> int:
        return 0 if self.name == ".bss" else self.size

    @property
    def ram_bytes(self) -> int:
        return self.size if self.name in (".data", ".bss") else 0


def build_layout() -> list[Section]:
    """按 linker.ld 的 .isr_vector/.text/.data/.bss 顺序生成地址布局。"""
    isr = Section(".isr_vector", FLASH_ORIGIN, ISR_ALIGN)
    isr_end = isr.vma + isr.size
    text = Section(".text+rodata", isr_end, 0xA000 + 0x2800)
    flash_after_text = text.vma + text.size
    data = Section(".data", RAM_ORIGIN, 0x800, lma=flash_after_text)
    bss = Section(".bss", RAM_ORIGIN + data.size, 0x1800)
    return [isr, text, data, bss]


def simulate_reset(layout: list[Section]) -> None:
    print("== 1. Cortex-M 启动流程（对齐 startup.c）==")
    sp = RAM_ORIGIN + RAM_SIZE  # _estack = ORIGIN(RAM) + LENGTH(RAM)
    reset_pc = FLASH_ORIGIN + ISR_ALIGN
    print(f"vector[0] _estack      = 0x{sp:08X}  (初始 MSP)")
    print(f"vector[1] Reset_Handler= 0x{reset_pc:08X}  (初始 PC)")
    print(f"vector[15] SysTick_Handler -> 位于 .text；表大小 {len(VECTOR_NAMES) * 4}B，"
          f"按 {ISR_ALIGN}B 对齐")
    data, bss = layout[2], layout[3]
    text = layout[1]
    print(f"[Reset_Handler] _sidata=0x{data.lma:08X} (Flash) -> _sdata=0x{data.vma:08X} "
          f"拷 {data.size}B")
    print(f"[Reset_Handler] zero .bss 0x{bss.vma:08X}..0x{bss.vma + bss.size:08X} "
          f"({bss.size}B)")
    print(f"[main] 初始化时钟/GPIO/SysTick -> POST 自检 -> superloop / 启动调度器")
    print(f"[linker] .text/.rodata 末尾 0x{text.vma + text.size:08X}，"
          f".data LMA 紧随其后，.bss NOLOAD 不占 Flash")


def print_layout(layout: list[Section]) -> None:
    print("\n== 2. 链接脚本/内存布局 ==")
    for s in layout:
        lma = s.vma if s.lma is None else s.lma
        print(f"{s.name:<13} VMA=0x{s.vma:08X} LMA=0x{lma:08X} size=0x{s.size:06X} "
              f"({s.size / 1024:5.1f} KB)")
    # 栈/堆位于 .bss 之后，_estack 在 RAM 顶部
    stack_base = RAM_ORIGIN + 0x2000
    stack_size, heap_size = 0x1000, 0x800
    print(f"stack  0x{stack_base:08X}..0x{stack_base + stack_size:08X} ({stack_size // 1024}KB) "
          f"朝低地址增长，溢出踩 .bss")
    print(f"heap   0x{stack_base + stack_size:08X}..0x{stack_base + stack_size + heap_size:08X} "
          f"({heap_size // 1024}KB)；固件尽量静态分配、少用 malloc")
    print("检查：.bss 结束地址必须 < stack_base，链接后看 map 文件的 _ebss 与 _estack")


def mpu_rasr(size: int, *, ap: int = 0b011, xn: bool = False,
             tex: int = 0, s: int = 1, c: int = 1, b: int = 1) -> int:
    """ARMv7-M MPU RASR：SIZE 字段=log2(size)-1，要求 base/size 对齐。"""
    size_bits = size.bit_length() - 2
    rasr = (size_bits & 0x1F) << 1
    rasr |= (ap & 0x7) << 24
    rasr |= (tex & 0x7) << 19
    rasr |= (s & 1) << 18 | (c & 1) << 17 | (b & 1) << 16
    if xn:
        rasr |= 1 << 28
    rasr |= 1  # ENABLE
    return rasr


def show_mpu() -> None:
    print("\n== 3. MPU 区域（Cortex-M，低优先级编号先匹配）==")
    regions = [
        ("Flash 代码", FLASH_ORIGIN, 256 * 1024, False, 0b110, "RO+X，禁止写"),
        ("SRAM 数据", RAM_ORIGIN, 32 * 1024, True, 0b011, "RW+XN，禁止执行"),
        ("外设", 0x40000000, 256 * 1024 * 1024, True, 0b011, "Device 内存，XN"),
        ("栈保护", 0x20007F00, 256, True, 0b000, "guard，无访问权限 -> MemManage"),
    ]
    for name, base, size, xn, ap, note in regions:
        aligned = (base % size == 0) and (size >= 32) and (size & (size - 1) == 0)
        rasr = mpu_rasr(size, ap=ap, xn=xn)
        print(f"{name:<8} base=0x{base:08X} size=0x{size:08X} RASR=0x{rasr:08X} "
              f"align_ok={aligned}  {note}")


def show_watchdog() -> None:
    print("\n== 4. Watchdog 超时与喂狗窗口 ==")
    lsi_hz, prescaler = 32_000, 32
    for timeout_ms in (100, 200, 1000):
        reload = lsi_hz * timeout_ms // 1000 // prescaler - 1
        print(f"IWDG LSI={lsi_hz}Hz /{prescaler} timeout={timeout_ms}ms -> reload={reload}")
    # LSI 容差 ±40%：按 23kHz 最坏情况，200ms 设定会缩到 ~144ms
    print("LSI 容差提醒：32kHz±40% -> 200ms 名义超时在 23kHz 时约 "
          f"{200 * 23 / 32:.0f}ms；喂狗周期应 < 最坏超时的一半")
    timeout, window = 200, 50
    print(f"窗口看门狗：timeout={timeout}ms，window={window}ms，"
          f"合法区间 ({window}, {timeout})")
    for label, t in [("正常", 60), ("正常", 120), ("过早", 20), ("正常", 180), ("过晚", 220)]:
        ok = window < t < timeout
        why = "OK" if ok else ("RESET 窗口内过早喂狗" if t <= window else "RESET 超时未喂")
        print(f"  [{label}] t={t:3d}ms -> {why}")


def mcu_selection() -> None:
    print("\n== 5. MCU 选型：Flash/RAM 预算 ==")
    layout = build_layout()
    flash_used = sum(s.flash_bytes for s in layout)
    # 链接脚本只统计静态段；运行时还要预留栈、堆、厂商库/启动开销
    ram_used = sum(s.ram_bytes for s in layout) + 0x1000 + 0x800
    print(f"固件静态 Flash={flash_used / 1024:.1f}KB，RAM(.data+.bss+stack+heap)"
          f"={ram_used / 1024:.1f}KB")
    candidates = [
        ("STM32G071K8", 64, 36, "M0+", 64),
        ("STM32G431CB", 128, 32, "M4F", 170),
        ("STM32F103C8", 64, 20, "M3", 72),
        ("STM32L072CZ", 192, 20, "M0+", 32),
        ("GD32E230C8", 64, 8, "M23", 72),
    ]
    print(f"{'MCU':<12}{'Flash':>7}{'RAM':>6}{'Core':>6}{'MHz':>5}  "
          f"{'Flash余量':>10}{'RAM余量':>9}  结论")
    for name, flash_kb, ram_kb, core, mhz in candidates:
        f_free = flash_kb - flash_used / 1024
        r_free = ram_kb - ram_used / 1024
        fits = f_free > 0 and r_free > 0
        margin_ok = f_free >= flash_kb * 0.20 and r_free >= ram_kb * 0.20
        verdict = "不满足" if not fits else ("满足(余量>=20%)" if margin_ok else "能放但余量<20%")
        print(f"{name:<12}{flash_kb:>6}K{ram_kb:>5}K{core:>6}{mhz:>5}  "
              f"{f_free:>8.1f}K{r_free:>8.1f}K  {verdict}")
    print("结论示例：64KB 档只剩 ~12KB Flash，升级/OTA 风险高；128KB/32KB 的 M4F "
          "给双 Bank OTA、协议栈与调试留出空间。")
    print("若做 22 章双 Bank OTA，需要 2×镜像 + bootloader，建议 Flash >= 128KB 并单独核算。")


def main() -> None:
    layout = build_layout()
    simulate_reset(layout)
    print_layout(layout)
    show_mpu()
    show_watchdog()
    mcu_selection()


if __name__ == "__main__":
    main()
