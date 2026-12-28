// Machine-mode leaf-loop checks. Fix every instruction width in a loop body.
.section .text.init,"ax"
.globl _start
.option norvc
.macro setup_loop count
    .insn i 0x0b, 2, zero, \count, 16
.endm
.macro increment_loop
    addi t0, t0, 1
    nop
    nop
    nop
    nop
.endm

_start:
    la t2, trap
    csrw mtvec, t2
    li s0, 0
    li t0, 0
    li t1, 1
#ifdef EXPECT_ILLEGAL
disabled:
    setup_loop t1
    j fail
#else
    setup_loop t1
    increment_loop
    bne t0, t1, fail
    li t0, 0
    li t1, 4
    setup_loop t1
    increment_loop
    bne t0, t1, fail

    li t0, 0
    setup_loop zero
    increment_loop             // zero disarms; the body falls through once
    li t1, 1
    bne t0, t1, fail

    li t0, 0
    li t1, 4
    li s0, 1
    setup_loop t1
    addi t0, t0, 1
fault:
    ecall
    nop
    nop
end_after_trap:
    nop                        // resumes here without a stale loop redirect
    bnez s0, fail
    li t1, 1
    bne t0, t1, fail
    j pass
#endif

.balign 4
trap:
    csrr t2, mcause
    csrr t3, mepc
#ifdef EXPECT_ILLEGAL
    li t4, 2
    bne t2, t4, fail
    la t4, disabled
    bne t3, t4, fail
#else
    li t4, 11
    bne t2, t4, fail
    la t4, fault
    bne t3, t4, fail
    beqz s0, fail
    li s0, 0
    la t4, end_after_trap
    csrw mepc, t4
    mret
#endif
pass:
    li a0, 1
    j done
fail:
    li a0, 3
done:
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
