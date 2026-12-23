/* 12_volatile_opt.c — 用 -O2 -S 看 volatile 是否保留访问 */
#include <stdint.h>

void bad_poll(uint32_t *status, uint32_t mask) {
    while (!(*status & mask)) { }   /* 去掉 volatile：编译器可提升/删除 load */
}

void good_poll(volatile uint32_t *status, uint32_t mask) {
    while (!(*status & mask)) { }   /* 每次循环都真实读一次 */
}
