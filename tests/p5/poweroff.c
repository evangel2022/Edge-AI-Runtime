// SPDX-License-Identifier: Apache-2.0
/* Minimal static x86_64 Linux poweroff helper for QEMU full-distro test. */
__attribute__((noreturn)) static void poweroff_now(void) {
    register long rax __asm__("rax") = 169; /* reboot */
    register long rdi __asm__("rdi") = 0xfee1dead;
    register long rsi __asm__("rsi") = 672274793;
    register long rdx __asm__("rdx") = 0x4321fedc; /* RB_POWER_OFF */
    register long r10 __asm__("r10") = 0;
    __asm__ volatile("syscall" : "+r"(rax) : "r"(rdi), "r"(rsi), "r"(rdx), "r"(r10) : "rcx", "r11", "memory");
    __builtin_unreachable();
}
__attribute__((noreturn)) void _start(void) {
    register long rax __asm__("rax") = 162; /* sync */
    __asm__ volatile("syscall" : "+r"(rax) : : "rcx", "r11", "memory");
    poweroff_now();
}
