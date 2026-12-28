#!/usr/bin/env bash
# Cross-build on WSL; simulation is done on ws41.
set -euo pipefail
cd "$(dirname "$0")/.."
cvw=${WALLY:-"$HOME/src/cvw"}
rev=c78e9d24a5eb6e825d63a83e1f2e94560d632db1
[[ $(git -C "$cvw" rev-parse HEAD) == "$rev" ]] || {
    echo "Expected CVW $rev" >&2
    exit 1
}
reference_dir=${1:-build/cvw-tile-reference}
case ${2:-} in
    ""|--x2) ;;
    *) echo "Usage: $0 [reference-directory] [--x2]" >&2; exit 2 ;;
esac
mkdir -p build
out=$(mktemp -d "$PWD/build/cvw-conv-tile.XXXXXX")
fixture_args=()
archive_prefix=cvw-conv-tile
packed_op=5
if [[ ${CVW_TILE_FC:-0} == 1 ]]; then
    fixture_args+=(--fc)
    archive_prefix=cvw-fc
    packed_op=36
fi
python3 scripts/gen_cvw_conv_tile.py "$reference_dir" "$out" "${fixture_args[@]}"
arch=${TILE_ARCH:-rv64imc}
compiler=riscv64-unknown-elf-gcc
flags=(-march="$arch" -mabi=lp64 -mcmodel=medany -O3 -std=c11
       -ffreestanding -fno-builtin -nostdlib -nostartfiles -ffunction-sections
       -fdata-sections -Wl,--gc-sections -Wl,--no-relax -T tests/rtl/xqmac8_core.ld -I "$out")
if [[ ${CVW_TILE_FC:-0} == 1 ]]; then
    flags+=(-DCVW_TILE_FC -Wl,--defsym=test_stack_top=0x80200000)
fi
{
    printf 'CVW revision: %s\n' "$rev"
    "$compiler" --version
    sha256sum scripts/{build_cvw_conv_tile.sh,gen_cvw_conv_tile.py,run_cvw_conv_tile.py,check_xqmac8_cvw.py} \
        tests/rtl/{xqmac8_conv_tile.c,xqmac8_core.ld} \
        src/benchmarks/resnet18_b0_executor.c src/kernels/{qgemm.c,qgemm.h,xq_ops.h} \
        model/exported/resnet18/{resnet18_graph.h,resnet18_weights.h,resnet18_biases.h,resnet18_quant_params.h}
} > "$out/build-info.txt"
names=(conv_tile_b0 conv_tile_b1 conv_tile_x1 conv_tile_x2)
modes=(0 1 2)
archive="$archive_prefix.tar.gz"
if [[ ${2:-} == --x2 ]]; then
    modes=(3)
    archive="$archive_prefix-x2.tar.gz"
fi
if [[ ${2:-} == --x2 && ${CVW_TILE_FC:-0} != 1 ]]; then
    sha256sum scripts/gen_xqrequant8_vectors.py tests/rtl/xqrequant8_core.S >> "$out/build-info.txt"
    python3 scripts/gen_xqrequant8_vectors.py "$out/requant_vectors.inc"
    for test_name in requant requant_disabled; do
        trap_flag=()
        if [[ "$test_name" == requant_disabled ]]; then trap_flag=(-DEXPECT_TRAP); fi
        "$compiler" "${flags[@]}" "${trap_flag[@]}" tests/rtl/xqrequant8_core.S -o "$out/$test_name"
        riscv64-unknown-elf-objdump -d "$out/$test_name" > "$out/$test_name.objdump"
        python3 "$cvw/bin/elf2hex" "$out/$test_name" "$out/$test_name.memfile"
        bash "$cvw/bin/extractFunctionRadix.sh" "$out/$test_name"
        grep -qx tohost "$out/$test_name.objdump.lab"
    done
fi
if [[ ${CVW_TILE_VERIFY_ONLY:-0} == 1 ]]; then
    flags+=(-DCVW_TILE_VERIFY_ONLY)
    archive="${archive%.tar.gz}-verify.tar.gz"
fi
if [[ ${RESNET18_PREPACK_WEIGHTS:-0} == 1 ]]; then
    flags+=(-DRESNET18_PREPACK_WEIGHTS=1 -DRESNET18_PACKED_WEIGHT_OP="$packed_op")
    archive="${archive%.tar.gz}-prepacked.tar.gz"
    sha256sum model/exported/resnet18/resnet18_packed_weights.h >> "$out/build-info.txt"
fi
if [[ ${CVW_TILE_POWER:-0} == 1 ]]; then
    flags+=(-DCVW_TILE_POWER)
    archive="${archive%.tar.gz}-power.tar.gz"
fi
case ${RESNET18_ARCH_EVAL:-0} in
    0) ;;
    control|loop)
        [[ ${RESNET18_PREPACK_WEIGHTS:-0} == 1 ]] || { echo "Architecture controls require offline weights" >&2; exit 2; }
        flags+=(-DRESNET18_ARCH_EVAL)
        archive="${archive%.tar.gz}-arch-${RESNET18_ARCH_EVAL}.tar.gz"
        if [[ $RESNET18_ARCH_EVAL == loop ]]; then flags+=(-DRESNET18_HWLOOP); fi
        ;;
    *) echo "RESNET18_ARCH_EVAL must be 0, control, or loop" >&2; exit 2;;
esac
if [[ ${CVW_TILE_ALIGN_LOOPS:-0} == 1 ]]; then
    flags+=(-falign-loops=64)
    archive="${archive%.tar.gz}-aligned.tar.gz"
fi
for mode in "${modes[@]}"; do
    elf="$out/${names[mode]}"
    command=("$compiler" "${flags[@]}" -DRESNET18_EXECUTION_MODE="$mode"
             tests/rtl/xqmac8_conv_tile.c src/kernels/qgemm.c -o "$elf")
    printf '%q ' "${command[@]}" >> "$out/build-info.txt"
    printf '\n' >> "$out/build-info.txt"
    "${command[@]}"
    if [[ -n $(riscv64-unknown-elf-nm -u "$elf") ]]; then
        echo "Unexpected unresolved symbols in $elf" >&2
        exit 1
    fi
    riscv64-unknown-elf-objdump -d "$elf" > "$elf.objdump"
    python3 - "$elf.objdump" "$mode" <<'PY'
import os
import re
import sys
from pathlib import Path

words = [int(word, 16) for word in re.findall(
    r"^\s*[0-9a-f]+:\s+([0-9a-f]{8})\s", Path(sys.argv[1]).read_text(), re.M)]
custom = {word & 0xfe00707f for word in words if word & 0x7f == 0x0b}
expected = {"2": {0x0000000b}, "3": {0x0000000b, 0x0200000b}}.get(sys.argv[2], set())
if sys.argv[2] in {"2", "3"} and os.environ.get("RESNET18_ARCH_EVAL") == "loop":
    expected.add(0x0000200b)
if custom != expected:
    sys.exit(f"{sys.argv[1]}: unexpected custom encodings: {custom}")
PY
    riscv64-unknown-elf-size -A "$elf" > "$elf.size.txt"
    python3 "$cvw/bin/elf2hex" "$elf" "$elf.memfile"
    bash "$cvw/bin/extractFunctionRadix.sh" "$elf"
    grep -qx tohost "$elf.objdump.lab"
    if [[ ${CVW_TILE_POWER:-0} == 1 ]]; then
        riscv64-unknown-elf-nm "$elf" |
            awk '$3 == "cvw_activity_start" {start=$1}
                 $3 == "cvw_activity_end" {end=$1}
                 END {if (!start || !end || start == end) exit 1; print start, end}' \
            > "$elf.activity-window"
    fi
done
cp scripts/{run_cvw_conv_tile.py,check_xqmac8_cvw.py} "$out/"
cd "$out"
sha256sum * > SHA256SUMS
tar -czf "../$archive" ./*
echo "Images: $out; transfer build/$archive"
