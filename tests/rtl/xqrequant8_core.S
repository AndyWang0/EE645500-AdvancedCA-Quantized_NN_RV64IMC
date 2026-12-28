.section .text.init,"ax"
.globl _start
.balign 4
_start:
    la t0, trap_handler
    csrw mtvec, t0
    li t0, 5
    li t3, 5
#ifdef EXPECT_TRAP
probe:
    .insn r 0x0b, 0, 1, t0, t0, zero
    j fail
.balign 4
trap_handler:
    csrr t1, mcause
    li t2, 2
    bne t1, t2, fail
    csrr t1, mepc
    la t2, probe
    bne t1, t2, fail
    bne t0, t3, fail
    j pass
#else
    li t1, 0x100000001
    .insn r 0x0b, 0, 1, t0, t0, t1 // 5 -> 3, rd=rs1
    .insn r 0x0b, 0, 1, t0, t0, t1 // 3 -> 2, RAW
    li t2, 2
    bne t0, t2, fail
    .insn r 0x0b, 0, 1, t1, t0, t1 // 2 -> 1, rd=rs2
    li t2, 1
    bne t1, t2, fail
    .insn r 0x0b, 0, 1, zero, t0, t1
    .insn r 0x0b, 0, 1, t1, zero, t1
    bne t1, zero, fail
    la s0, vectors
    la s1, vectors_end
loop:
    ld t0, 0(s0)
    ld t1, 8(s0)
    .insn r 0x0b, 0, 1, t0, t0, t1 // load-use on params
    ld t2, 16(s0)
    bne t0, t2, fail
    addi s0, s0, 24
    bne s0, s1, loop
    j pass
.balign 4
trap_handler:
    j fail
#endif
pass:
    li a0, 1
    j report
fail:
    li a0, 3
report:
    la t0, tohost
    fence rw, rw
    sd a0, 0(t0)
1:  nop
    j 1b
.section .tohost,"aw"
.balign 64
.globl tohost
tohost: .dword 0
.globl fromhost
fromhost: .dword 0
#ifndef EXPECT_TRAP
.section .rodata
.balign 8
vectors:
#include "requant_vectors.inc"
vectors_end:
#endif
