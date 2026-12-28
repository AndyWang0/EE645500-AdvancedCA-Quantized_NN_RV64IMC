// Exercise the real freestanding kernel without Spike's syscall proxy.
#include "../../src/kernels/qgemm.h"
#include "../../model/exported/synthetic/quant_params.h"
#include "../../model/exported/synthetic/test_vectors.h"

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

int main(void)
{
    int8_t output[MODEL_M * MODEL_N];
#ifdef TEST_X1
    qgemm_x1(model_input, model_weights, model_bias, output,
#else
    qgemm_scalar(model_input, model_weights, model_bias, output,
#endif
             MODEL_M, MODEL_N, MODEL_K, model_multiplier, model_shift, model_zero_point);
    for (unsigned i = 0; i < sizeof output; ++i)
        if (output[i] != model_reference_output[i])
            return 3;
    return 1;
}
