/* Include the executor so the CVW tile harness
 * can call the real internal convolution functions without changing them. */
#include "../../src/benchmarks/resnet18_b0_executor.c"
#include "conv_tile_fixture.h"

/* Minimal graph metadata for the kernel's fused-activation and zero-point
 * lookups. Do not link the complete generated graph or its tensor storage. */
static const int32_t tile_outputs[] = {66};
const resnet18_operator_t resnet18_operators[6] = {
    [5] = {.fused_activation = 1, .outputs = tile_outputs}
};
resnet18_tensor_t resnet18_tensors[67] = {
    [66] = {.zero_point = TILE_OUTPUT_ZP}
};

extern volatile uint64_t tohost;
__asm__(".section .text.init,\"ax\"\n"
        ".globl _start\n_start:\n"
        "la sp, __stack_top\n"
        "call main\n"
        "la t0, tohost\n"
        "fence rw, rw\n"
        "sd a0, 0(t0)\n"
        "1: nop\nj 1b\n"
        ".section .tohost,\"aw\"\n.balign 64\n"
        ".globl tohost\ntohost: .dword 0\n"
        ".globl fromhost\nfromhost: .dword 0\n.text\n");

#if RESNET18_EXECUTION_MODE == 0
#define TILE_KERNEL conv2d_scalar
#define TILE_MODE "B0"
#elif RESNET18_EXECUTION_MODE == 1
#define TILE_KERNEL conv2d_b1
#define TILE_MODE "B1"
#elif RESNET18_EXECUTION_MODE == 2
#define TILE_KERNEL conv2d_custom
#define TILE_MODE "X1"
#elif RESNET18_EXECUTION_MODE == 3
#define TILE_KERNEL conv2d_custom
#define TILE_MODE "X2"
#else
#error Tile benchmark only supports B0, B1, X1 and X2
#endif

#ifndef CVW_TILE_VERIFY_ONLY
static inline void snapshot(uint64_t *cycles, uint64_t *instructions)
{
    __asm__ volatile ("csrr %0, mcycle\n\tcsrr %1, minstret"
                      : "=r" (*cycles), "=r" (*instructions) :: "memory");
}
#endif

static void report_text(const char *p)
{
    while (*p)
        tohost = UINT64_C(0x0101000000000000) | (uint8_t)*p++;
}

static void report_hex(uint64_t value)
{
    static const char digits[] = "0123456789abcdef";
    report_text("0x");
    for (int shift = 60; shift >= 0; shift -= 4)
        tohost = UINT64_C(0x0101000000000000) | (uint8_t)digits[(value >> shift) & 15];
}

int main(void)
{
    int8_t output[sizeof tile_expected];
#ifndef CVW_TILE_VERIFY_ONLY
    uint64_t c0, i0, c1, i1, empty_c0, empty_i0, empty_c1, empty_i1;

    /* First kernel invocation after reset; no explicit cache warm-up. */
    snapshot(&c0, &i0);
#endif
    TILE_KERNEL(5, tile_input, g0_p_layer1_0_conv1_weight,
                g0_native_zero_bias_op12, output, 6, 6, 64, 4, 4, 64, 3, 3, 1,
                resnet18_op_5_input_zero_point);
#ifndef CVW_TILE_VERIFY_ONLY
    snapshot(&c1, &i1);
#endif

    for (unsigned i = 0; i < sizeof output; ++i) {
        if (output[i] != tile_expected[i]) {
#ifdef CVW_TILE_VERIFY_ONLY
            report_text("CVW_TILE_FAIL index=");
#else
            report_text("CVW_BENCH_FAIL index=");
#endif
            report_hex(i);
            report_text(" expected=");
            report_hex((uint8_t)tile_expected[i]);
            report_text(" actual=");
            report_hex((uint8_t)output[i]);
            report_text("\n");
            return 3;
        }
    }
#ifdef CVW_TILE_VERIFY_ONLY
    report_text("CVW_TILE_PASS mode=" TILE_MODE " outputs=1024\n");
#else
    /* Show the back-to-back counter sampling cost separately. */
    snapshot(&empty_c0, &empty_i0);
    snapshot(&empty_c1, &empty_i1);
    report_text("CVW_BENCH mode=" TILE_MODE " cycles=");
    report_hex(c1 - c0);
    report_text(" instret=");
    report_hex(i1 - i0);
    report_text(" outputs=1024 sample_cycles=");
    report_hex(empty_c1 - empty_c0);
    report_text(" sample_instret=");
    report_hex(empty_i1 - empty_i0);
    report_text("\n");
#endif
    return 1;
}
