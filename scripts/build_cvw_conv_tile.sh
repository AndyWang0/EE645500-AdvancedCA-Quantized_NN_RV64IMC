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
mkdir -p build
out=$(mktemp -d "$PWD/build/cvw-conv-tile.XXXXXX")
python3 scripts/gen_cvw_conv_tile.py "$reference_dir" "$out"
arch=${TILE_ARCH:-rv64imc}
compiler=riscv64-unknown-elf-gcc
flags=(-march="$arch" -mabi=lp64 -mcmodel=medany -O3 -std=c11
       -ffreestanding -fno-builtin -nostdlib -nostartfiles -ffunction-sections
       -fdata-sections -Wl,--gc-sections -Wl,--no-relax -T tests/rtl/xqmac8_core.ld -I "$out")
{
    printf 'CVW revision: %s\n' "$rev"
    "$compiler" --version
    sha256sum scripts/{build_cvw_conv_tile.sh,gen_cvw_conv_tile.py,run_cvw_conv_tile.py,check_xqmac8_cvw.py} \
        tests/rtl/{xqmac8_conv_tile.c,xqmac8_core.ld} \
        src/benchmarks/resnet18_b0_executor.c src/kernels/{qgemm.c,qgemm.h,xq_ops.h} \
        model/exported/resnet18/{resnet18_graph.h,resnet18_weights.h,resnet18_biases.h,resnet18_quant_params.h}
} > "$out/build-info.txt"
names=(conv_tile_b0 conv_tile_b1 conv_tile_x1)
for mode in 0 1 2; do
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
import re
import sys
from pathlib import Path

words = [int(word, 16) for word in re.findall(
    r"^\s*[0-9a-f]+:\s+([0-9a-f]{8})\s", Path(sys.argv[1]).read_text(), re.M)]
custom = {word & 0xfe00707f for word in words if word & 0x7f == 0x0b}
expected = {0x0000000b} if sys.argv[2] == "2" else set()
if custom != expected:
    sys.exit(f"{sys.argv[1]}: unexpected custom encodings: {custom}")
PY
    riscv64-unknown-elf-size -A "$elf" > "$elf.size.txt"
    python3 "$cvw/bin/elf2hex" "$elf" "$elf.memfile"
    bash "$cvw/bin/extractFunctionRadix.sh" "$elf"
    grep -qx tohost "$elf.objdump.lab"
done
cp scripts/{run_cvw_conv_tile.py,check_xqmac8_cvw.py} "$out/"
cd "$out"
sha256sum * > SHA256SUMS
tar -czf ../cvw-conv-tile.tar.gz ./*
echo "Images: $out; transfer build/cvw-conv-tile.tar.gz"
