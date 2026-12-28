#ifdef CVW_FULL_MODEL
.section .text.init,"ax"
#else
.section .text
#endif
.globl _start
.type _start, @function

_start:
    la sp, __stack_top
#ifndef CVW_FULL_MODEL
    la t0, tohost
    sd zero, 0(t0)
    la t0, fromhost
    sd zero, 0(t0)
#endif
    call main
1:
    j 1b
