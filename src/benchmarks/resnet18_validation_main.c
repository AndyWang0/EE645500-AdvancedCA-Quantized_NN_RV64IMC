#include <stdint.h>

#include "resnet18_graph.h"
#include "resnet18_input.h"
#include "resnet18_reference_tensors.h"

extern volatile uint64_t tohost;
extern volatile uint64_t fromhost;

void resnet18_run(void);
void resnet18_load_input(const int8_t *input, uint32_t elements);

volatile uint32_t resnet18_validation_status;
volatile uint32_t resnet18_validation_tensor;
volatile uint32_t resnet18_validation_mismatches;
volatile uint32_t resnet18_validation_first_index;
volatile int8_t resnet18_validation_expected;
volatile int8_t resnet18_validation_actual;
#ifndef CVW_FULL_MODEL
static volatile uint64_t validation_syscall[8] __attribute__((aligned(8)));
#endif
static char validation_message[128];

static void report_message(const char *message, uint32_t length)
{
#ifdef CVW_FULL_MODEL
    for (uint32_t i = 0; i < length; ++i)
        tohost = UINT64_C(0x0101000000000000) | (uint8_t)message[i];
#else
    validation_syscall[0] = 64;
    validation_syscall[1] = 1;
    validation_syscall[2] = (uintptr_t)message;
    validation_syscall[3] = length;
    fromhost = 0;
    tohost = (uintptr_t)validation_syscall;
    while (fromhost == 0)
        __asm__ volatile ("nop" ::: "memory");
#endif
}

#ifdef CVW_FULL_MODEL
typedef struct {
    uint64_t cycles, instret, load_stalls, dcache_accesses, dcache_misses, dcache_stalls;
} core_counters_t;

static inline void snapshot(core_counters_t *result)
{
    __asm__ volatile (
        "csrr %0, mcycle\n\tcsrr %1, minstret\n\tcsrr %2, mhpmcounter11\n\t"
        "csrr %3, mhpmcounter13\n\tcsrr %4, mhpmcounter14\n\tcsrr %5, mhpmcounter15"
        : "=r" (result->cycles), "=r" (result->instret), "=r" (result->load_stalls),
          "=r" (result->dcache_accesses), "=r" (result->dcache_misses),
          "=r" (result->dcache_stalls) :: "memory");
}

static void report_counter(const char *name, uint64_t value)
{
    while (*name)
        tohost = UINT64_C(0x0101000000000000) | (uint8_t)*name++;
    for (int shift = 60; shift >= 0; shift -= 4)
        tohost = UINT64_C(0x0101000000000000) | (uint8_t)"0123456789abcdef"[(value >> shift) & 15];
}
#endif

#define REFERENCE_CASE(id) \
    case id: *bytes = sizeof(resnet18_reference_tensor_##id); \
             return resnet18_reference_tensor_##id

static const int8_t *reference_tensor(uint32_t tensor, uint32_t *bytes)
{
    switch (tensor) {
        REFERENCE_CASE(0); REFERENCE_CASE(1); REFERENCE_CASE(2);
        REFERENCE_CASE(3); REFERENCE_CASE(4); REFERENCE_CASE(5);
        REFERENCE_CASE(6); REFERENCE_CASE(7); REFERENCE_CASE(8);
        REFERENCE_CASE(9); REFERENCE_CASE(10); REFERENCE_CASE(32);
        REFERENCE_CASE(33); REFERENCE_CASE(34); REFERENCE_CASE(35);
        REFERENCE_CASE(41); REFERENCE_CASE(42); REFERENCE_CASE(65);
        REFERENCE_CASE(66); REFERENCE_CASE(67); REFERENCE_CASE(68);
        REFERENCE_CASE(69); REFERENCE_CASE(70); REFERENCE_CASE(71);
        REFERENCE_CASE(72); REFERENCE_CASE(73); REFERENCE_CASE(74);
        REFERENCE_CASE(75); REFERENCE_CASE(76); REFERENCE_CASE(77);
        REFERENCE_CASE(78); REFERENCE_CASE(79); REFERENCE_CASE(80);
        REFERENCE_CASE(81); REFERENCE_CASE(82); REFERENCE_CASE(83);
        REFERENCE_CASE(84); REFERENCE_CASE(85);
    default:
        break;
    }
    *bytes = 0;
    return 0;
}

static void report_failure(uint32_t tensor, uint32_t mismatches,
                           uint32_t first_index, int8_t expected,
                           int8_t actual)
{
    resnet18_validation_status = 0x1000U + tensor;
    resnet18_validation_tensor = tensor;
    resnet18_validation_mismatches = mismatches;
    resnet18_validation_first_index = first_index;
    resnet18_validation_expected = expected;
    resnet18_validation_actual = actual;
    validation_message[0] = 'R';
    validation_message[1] = 'E';
    validation_message[2] = 'S';
    validation_message[3] = 'N';
    validation_message[4] = 'E';
    validation_message[5] = 'T';
    validation_message[6] = '1';
    validation_message[7] = '8';
    validation_message[8] = '_';
    validation_message[9] = 'F';
    validation_message[10] = 'A';
    validation_message[11] = 'I';
    validation_message[12] = 'L';
    validation_message[13] = ' ';
    {
        uint32_t position = 14;
        uint32_t values[] = {tensor, mismatches, first_index,
                             (uint8_t)expected, (uint8_t)actual};
        const char *names[] = {"tensor", "mismatches", "first_index",
                               "expected", "actual"};
        uint32_t field;
        for (field = 0; field < 5; ++field) {
            uint32_t digit;
            const char *name = names[field];
            while (*name)
                validation_message[position++] = *name++;
            validation_message[position++] = '=';
            validation_message[position++] = '0';
            validation_message[position++] = 'x';
            for (digit = 8; digit-- > 0;)
                validation_message[position++] =
                    "0123456789abcdef"[(values[field] >> (digit * 4)) & 0xf];
            validation_message[position++] = field == 4 ? '\n' : ' ';
        }
        report_message(validation_message, position);
    }
    tohost = ((uint64_t)(2U + tensor) << 1) | 1ULL;
    for (;;)
        __asm__ volatile ("nop" ::: "memory");
}

static void compare_tensor(uint32_t tensor, const int8_t *reference)
{
    uint32_t elements = resnet18_tensors[tensor].elements;
    uint32_t index;
    uint32_t mismatches = 0;
    uint32_t first = 0xffffffffU;
    int8_t first_expected = 0;
    int8_t first_actual = 0;

    for (index = 0; index < elements; ++index) {
        int8_t actual = resnet18_tensors[tensor].data[index];
        if (actual != reference[index]) {
            if (first == 0xffffffffU) {
                first = index;
                first_expected = reference[index];
                first_actual = actual;
            }
            ++mismatches;
        }
    }
    if (mismatches)
        report_failure(tensor, mismatches, first, first_expected, first_actual);
}

static _Noreturn void fail_coverage(void)
{
    static const char bad_coverage[] = "RESNET18_FAIL runtime tensor coverage\n";
    report_message(bad_coverage, sizeof(bad_coverage) - 1);
    tohost = 3;
    for (;;)
        __asm__ volatile ("nop" ::: "memory");
}

int main(void)
{
    static const char success[] = "RESNET18_PASS tensors=38\n";
    uint32_t tensor;
    unsigned compared = 0;
    resnet18_load_input(resnet18_input, sizeof(resnet18_input));
#ifdef CVW_FULL_MODEL
    static const char start[] = "CVW_MODEL_BEGIN\n";
    core_counters_t before, after;
    report_message(start, sizeof(start) - 1);
    snapshot(&before);
#endif
    resnet18_run();
#ifdef CVW_FULL_MODEL
    snapshot(&after);
#endif
    for (tensor = 0; tensor < resnet18_tensor_count; ++tensor) {
        if (resnet18_tensors[tensor].constant_data)
            continue;
        uint32_t reference_bytes;
        const int8_t *reference = reference_tensor(tensor, &reference_bytes);
        if (!reference || !resnet18_tensors[tensor].data ||
            reference_bytes != resnet18_tensors[tensor].elements)
            fail_coverage();
        compare_tensor(tensor, reference);
        ++compared;
    }
    if (compared != 38)
        fail_coverage();

    resnet18_validation_status = 1;
    report_message(success, sizeof(success) - 1);
#ifdef CVW_FULL_MODEL
    report_counter("CVW_MODEL cycles=0x", after.cycles - before.cycles);
    report_counter(" instret=0x", after.instret - before.instret);
    report_counter(" load_stalls=0x", after.load_stalls - before.load_stalls);
    report_counter(" dcache_accesses=0x", after.dcache_accesses - before.dcache_accesses);
    report_counter(" dcache_misses=0x", after.dcache_misses - before.dcache_misses);
    report_counter(" dcache_stalls=0x", after.dcache_stalls - before.dcache_stalls);
    report_message("\n", 1);
    tohost = 1;
#else
    validation_syscall[0] = 93;
    validation_syscall[1] = 0;
    fromhost = 0;
    tohost = (uintptr_t)validation_syscall;
#endif
    for (;;)
        __asm__ volatile ("nop" ::: "memory");
}
