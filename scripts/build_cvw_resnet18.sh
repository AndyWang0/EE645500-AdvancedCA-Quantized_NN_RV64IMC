#!/usr/bin/env bash
# Build a full-inference ELF with a bounded RAM layout and CV-Wally tohost I/O.
set -euo pipefail
cd "$(dirname "$0")/.."
cvw=${WALLY:-"$HOME/src/cvw"}
pin=c78e9d24a5eb6e825d63a83e1f2e94560d632db1
[[ $(git -C "$cvw" rev-parse HEAD) == "$pin" ]] || { echo "Expected CV-Wally $pin" >&2; exit 1; }
mode=${1:-x2}
case "$mode" in
    b0) selector=0; packed=0;;
    b1) selector=1; packed=0;;
    x1) selector=2; packed=1;;
    x2) selector=3; packed=1;;
    *) echo "usage: $0 [b0|b1|x1|x2]" >&2; exit 2;;
esac
mkdir -p build
out=$(mktemp -d "$PWD/build/cvw-model-$mode.XXXXXX")
elf="$out/resnet18_$mode"
python3 scripts/make_input_header.py model/test_vectors/resnet18/input_0.bin "$out/resnet18_input.h"
python3 scripts/make_tensor_reference_header.py model/test_vectors/resnet18/validation_metadata.json \
    "$out/resnet18_reference_tensors.h"

riscv64-unknown-elf-gcc -std=c11 -march=rv64imc -mabi=lp64 -mcmodel=medany -O3 \
    -ffreestanding -fno-builtin -Wall -Wextra -Werror -nostdlib -nostartfiles \
    -Wl,--defsym=resnet18_stack_top=0x87fffff0 -T src/benchmarks/linker.ld \
    -DCVW_FULL_MODEL -DRESNET18_EXECUTION_MODE="$selector" -DRESNET18_PREPACK_WEIGHTS="$packed" \
    -I "$out" -I model/exported/resnet18 \
    src/benchmarks/startup.S src/benchmarks/resnet18_validation_main.c \
    src/benchmarks/resnet18_b0_executor.c model/exported/resnet18/resnet18_graph.c \
    src/kernels/qgemm.c -o "$elf"
riscv64-unknown-elf-nm "$elf" > "$out/symbols.txt"
grep -q '^0000000080000000 .* _start$' "$out/symbols.txt"
grep -q '^0000000087fffff0 .* __stack_top$' "$out/symbols.txt"
riscv64-unknown-elf-objdump -d "$elf" > "$elf.objdump"
python3 "$cvw/bin/elf2hex" "$elf" "$elf.memfile"
bash "$cvw/bin/extractFunctionRadix.sh" "$elf"
grep -qx tohost "$elf.objdump.lab"
cp tests/rtl/cvw_model_progress.svh "$out/"
{
    printf 'CV-Wally %s; mode=%s; prepack=%s\n' "$pin" "$mode" "$packed"
    riscv64-unknown-elf-gcc --version
    sha256sum "$out/resnet18_reference_tensors.h" "$out/resnet18_input.h" \
        src/benchmarks/{resnet18_validation_main.c,resnet18_b0_executor.c,linker.ld}
    if ((packed)); then sha256sum model/exported/resnet18/resnet18_packed_weights.h; fi
} > "$out/build-info.txt"
cd "$out"
files=("resnet18_$mode" "resnet18_$mode.memfile" "resnet18_$mode.objdump" \
       "resnet18_$mode.objdump.addr" "resnet18_$mode.objdump.lab" cvw_model_progress.svh build-info.txt)
sha256sum "${files[@]}" > SHA256SUMS
tar -czf "../cvw-model-$mode.tar.gz" SHA256SUMS "${files[@]}"
printf 'Images: %s; bundle: build/cvw-model-%s.tar.gz\n' "$out" "$mode"
