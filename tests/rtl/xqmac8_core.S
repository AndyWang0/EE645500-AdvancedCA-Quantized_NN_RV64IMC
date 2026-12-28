// Stackless machine-mode test, CVW rv64gc bring-up. Only one tohost store.
// TRAP_CASE: 1 = disabled MAC, 2 = illegal funct3, 3 = illegal funct7.
.section .text.init,"ax"
.globl _start
.balign 4
_start:
    la t0, trap_handler
    csrw mtvec, t0
    li a0, 3
#ifdef TRAP_CASE
    li t0, 42
    li t1, 1
    li t2, 2
probe:
#if TRAP_CASE == 1
    .insn r 0x0b, 0, 0, t0, t1, t2
#elif TRAP_CASE == 2
    .insn r 0x0b, 1, 0, t0, t1, t2
#elif TRAP_CASE == 3
    .insn r 0x0b, 0, 0x7f, t0, t1, t2
#else
#error Invalid TRAP_CASE
#endif
    j fail                       // falling through is not an illegal trap
.balign 4
trap_handler:
    csrr t3, mcause
    li t4, 2
    bne t3, t4, fail
    csrr t3, mepc
    la t4, probe
    bne t3, t4, fail
    li t4, 42
    bne t0, t4, fail             // faulting instruction must not write rd
#else
    .macro mac d, a, b
    .insn r 0x0b, 0, 0, \d, \a, \b
    .endm
    li t1, 0x0101010101010101
    mv t2, t1
    li t3, 26
    li t0, 10
    mac t0, t1, t2               // 18: ALU -> old rd
    mac t0, t1, t2               // 26: wait for the preceding MAC's result
    bne t0, t3, fail
    la s0, scratch
    li t0, 10
    sd t0, 0(s0)
    li t0, -1
    ld t0, 0(s0)
    mac t0, t1, t2               // load -> old rd (neither explicit source)
    sd t0, 0(s0)                 // MAC -> store data
    ld t3, 0(s0)
    li t4, 18
    bne t3, t4, fail
    li t0, 2
    mac t0, t0, t2               // 2 + 2*1 = 4
    mac t0, t1, t0               // 4 + 1*4 = 8
    mac t0, t0, t0               // 8 + 8*8 = 72
    mac zero, t1, t2
    mac t0, zero, t1
    mac t0, t2, zero
    li t3, 72
    bne t0, t3, fail
    beq t0, t3, taken
    mac t0, t1, t2               // wrong path
taken:
    bne t0, t3, fail
    slti zero, zero, 192         // CVW testbench: request 3 external stall cycles
    mac t0, t1, t2
    mac t0, t1, t2
    li t3, 88
    bne t0, t3, fail

    li t0, 3
    li t0, 9
    mac t0, t1, t2               // youngest of two writers to old rd
    li t3, 17
    bne t0, t3, fail
    li t0, 30
    li t5, 32
    mul t0, t0, t5               // MDU -> old rd
    mac t0, t1, t2
    li t3, 968
    bne t0, t3, fail
    div t0, t0, t5               // busy E stage, then late MDU result
    mac t0, t1, t2
    li t3, 38
    bne t0, t3, fail
    li t4, 9
    csrw mscratch, t4
    csrr t0, mscratch            // CSR read -> old rd
    mac t0, t1, t2
    li t3, 17
    bne t0, t3, fail

    // The MAC can capture in D while the ecall is in E. The older trap
    // then kills the pending MAC before it can issue. Skip it on mret.
    la t5, expected_ecall
    la t6, after_ecall
    li s2, 1
    .balign 64                   // keep the ecall and wrong-path MAC on one I-cache line
    li t0, 19
    nop                          // make old rd available in W on capture
expected_ecall:
    ecall
    mac t0, t1, t2
after_ecall:
    bnez s2, fail
    li t3, 19
    bne t0, t3, fail
    mac t0, t1, t2               // fresh accumulator snapshot after mret
    li t3, 27
    bne t0, t3, fail
    la s0, vectors
    li s1, 1027
loop:
    ld t0, 0(s0)
    ld t1, 8(s0)
    ld t2, 16(s0)
    mac t0, t1, t2               // load -> rs2
    ld t3, 24(s0)
    bne t0, t3, fail
    addi s0, s0, 32
    addi s1, s1, -1
    bnez s1, loop
    j pass
.balign 4
trap_handler:
    li t3, 1
    bne s2, t3, fail
    csrr t3, mcause
    li t4, 11                    // ecall from machine mode
    bne t3, t4, fail
    csrr t3, mepc
    bne t3, t5, fail
    li t3, 19
    bne t0, t3, fail
    li s2, 0
    csrw mepc, t6
    mret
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
#ifndef TRAP_CASE
.section .data
.balign 8
scratch: .dword 0
vectors:
#include "vectors.inc"
#endif
