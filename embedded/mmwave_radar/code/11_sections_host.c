/* 11_sections_host.c — 在 host 上用 readelf 观察 .text/.rodata/.data/.bss 布局 */
#include <stdio.h>

const unsigned int ro_table[4] = {10, 20, 30, 40};        /* .rodata */
unsigned int initialized = 0x12345678u;                    /* .data   */
unsigned int zeroed;                                       /* .bss    */
__attribute__((section(".custom_note"), used))
const char note[] = "radar-ch11";                          /* 自定义节 */

__attribute__((noinline))
unsigned int add_one(unsigned int x) { return x + 1; }     /* .text   */

int main(void) {
    printf("initialized=0x%x zeroed=%u note=%s add_one=%u ro=%u\n",
           initialized, zeroed, note, add_one(41), ro_table[2]);
    return 0;
}
