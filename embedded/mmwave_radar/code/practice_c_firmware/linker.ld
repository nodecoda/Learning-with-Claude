/* linker.ld — MPS2-AN385 (Cortex-M3)
 * Code SRAM: 0x00000000, 4 MiB (vector table at 0x00000000)
 * Data SRAM: 0x20000000, 4 MiB
 */
ENTRY(Reset_Handler)

MEMORY
{
    FLASH (rx)  : ORIGIN = 0x00000000, LENGTH = 4M
    RAM   (rwx) : ORIGIN = 0x20000000, LENGTH = 4M
}

_estack = ORIGIN(RAM) + LENGTH(RAM);   /* 初始 MSP：RAM 顶端，8 字节对齐 */

SECTIONS
{
    .isr_vector :
    {
        . = ALIGN(128);                /* VTOR 低 7 位保留 */
        KEEP(*(.isr_vector))
        . = ALIGN(4);
    } > FLASH

    .ARM.exidx :
    {
        *(.ARM.exidx*)
        *(.ARM.extab*)
    } > FLASH

    .text :
    {
        . = ALIGN(4);
        *(.text)
        *(.text*)
        *(.rodata)
        *(.rodata*)
        . = ALIGN(4);
    } > FLASH

    .data :
    {
        . = ALIGN(4);
        _sdata = .;
        *(.data)
        *(.data*)
        . = ALIGN(4);
        _edata = .;
    } > RAM AT > FLASH
    _sidata = LOADADDR(.data);          /* .data 在 code SRAM 的 LMA */

    .bss (NOLOAD) :
    {
        . = ALIGN(4);
        _sbss = .;
        *(.bss)
        *(.bss*)
        *(COMMON)
        . = ALIGN(4);
        _ebss = .;
    } > RAM

    /* RAM 里的 mock 雷达寄存器块：不是真实外设地址，也不在 .bss 里自动清零 */
    .mock_regs (NOLOAD) :
    {
        . = ALIGN(32);
        _mock_regs = .;
        KEEP(*(.mock_regs))
        . = ALIGN(4);
        _emock_regs = .;
    } > RAM

    . = ALIGN(4);
    end = .;
}
