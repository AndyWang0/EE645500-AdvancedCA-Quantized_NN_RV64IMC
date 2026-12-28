OUTPUT_ARCH(riscv)
ENTRY(_start)
SECTIONS {
    . = 0x80000000;
    .text : { *(.text.init) *(.text*) }
    . = ALIGN(0x1000);
    .tohost : { *(.tohost) }
    .rodata : { *(.rodata*) *(.srodata*) }
    .data : { *(.data*) *(.sdata*) }
    .bss : { *(.bss*) *(.sbss*) *(COMMON) }
    __stack_top = DEFINED(test_stack_top) ? test_stack_top : 0x80100000;
    ASSERT(. < __stack_top - 0x10000, "test image overlaps reserved stack")
}
