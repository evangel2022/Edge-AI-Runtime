/* SPDX-License-Identifier: Apache-2.0 */
/* Minimal x86-64 SysV entry for the glibc C ABI consumer test (no libc6-dev
 * crt1.o is installed in the isolated Ubuntu sysroot). Calls glibc's
 * __libc_start_main with main(argc, argv, envp). */
    .text
    .globl _start
    .type _start,@function
_start:
    xorl %ebp, %ebp
    movq %rdx, %r9
    popq %rsi
    movq %rsp, %rdx
    andq $-16, %rsp
    pushq %rax
    pushq %rsp
    xorl %r8d, %r8d
    xorl %ecx, %ecx
    leaq main(%rip), %rdi
    call *__libc_start_main@GOTPCREL(%rip)
    hlt
    .size _start, .-_start
