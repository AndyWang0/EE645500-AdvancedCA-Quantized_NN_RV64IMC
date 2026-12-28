#!/usr/bin/env bash
# Cross-build the verified input matrix without modifying the CV-Wally checkout.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

if [[ $# != 2 ]]; then
    echo "Usage: bash $0 REFERENCE_DIR NEW_BUNDLE_DIR" >&2
    exit 2
fi
: "${WALLY:?Set WALLY to the pinned upstream CV-Wally checkout}"
reference=$(realpath "$1")
destination=$(realpath -m "$2")
cd "$(dirname "$0")/.."
mkdir "$destination"

extract_bundle() {
    local archive=$1 output=$2
    mkdir -p "$output"
    tar -xzf "$archive" -C "$output"
    (cd "$output" && sha256sum -c SHA256SUMS)
}

build_tile() {
    local output=$1 prefix=$2 selector=$3
    local archive=$prefix
    local args=("$reference")
    if [[ "$selector" == x2 ]]; then
        args+=(--x2)
        archive+=-x2
    fi
    if [[ "${CVW_TILE_VERIFY_ONLY:-0}" == 1 ]]; then archive+=-verify; fi
    if [[ "${RESNET18_PREPACK_WEIGHTS:-0}" == 1 ]]; then archive+=-prepacked; fi
    if [[ "${CVW_TILE_POWER:-0}" == 1 ]]; then archive+=-power; fi
    if [[ "${RESNET18_ARCH_EVAL:-0}" != 0 ]]; then archive+="-arch-$RESNET18_ARCH_EVAL"; fi
    if [[ "${CVW_TILE_ALIGN_LOOPS:-0}" == 1 ]]; then archive+=-aligned; fi
    bash scripts/build_cvw_conv_tile.sh "${args[@]}"
    extract_bundle "build/$archive.tar.gz" "$output"
}

export CVW_TILE_VERIFY_ONLY=0 CVW_TILE_POWER=0 CVW_TILE_ALIGN_LOOPS=0
export CVW_TILE_FC=0 RESNET18_PREPACK_WEIGHTS=0 RESNET18_ARCH_EVAL=0
bash scripts/build_xqmac8_cvw.sh
extract_bundle build/xqmac8-cvw.tar.gz "$destination/verify/mac"
CVW_TILE_VERIFY_ONLY=1 build_tile "$destination/verify/conv" cvw-conv-tile base
CVW_TILE_VERIFY_ONLY=1 build_tile "$destination/verify/conv-x2" cvw-conv-tile x2

loops="$destination/verify/loop"
mkdir "$loops"
for test in loop-check loop-disabled; do
    trap_flag=()
    if [[ "$test" == loop-disabled ]]; then trap_flag=(-DEXPECT_ILLEGAL); fi
    elf="$loops/$test"
    riscv64-unknown-elf-gcc -march="${TRAP_ARCH:-rv64imc}" -mabi=lp64         -mcmodel=medany -nostdlib -nostartfiles -Wl,--no-relax         -T tests/rtl/xqmac8_core.ld "${trap_flag[@]}" tests/rtl/xqloop_core.S -o "$elf"
    riscv64-unknown-elf-objdump -d "$elf" > "$elf.objdump"
    python3 "$WALLY/bin/elf2hex" "$elf" "$elf.memfile"
    bash "$WALLY/bin/extractFunctionRadix.sh" "$elf"
    grep -qx tohost "$elf.objdump.lab"
done
(cd "$loops" && sha256sum loop-* > SHA256SUMS)

for workload in conv fc; do
    export CVW_TILE_FC=0
    prefix=cvw-conv-tile
    if [[ "$workload" == fc ]]; then
        export CVW_TILE_FC=1
        prefix=cvw-fc
    fi
    for layout in runtime prepacked; do
        export RESNET18_PREPACK_WEIGHTS=0
        if [[ "$layout" == prepacked ]]; then export RESNET18_PREPACK_WEIGHTS=1; fi
        for mode in base x2; do
            bundle=$layout
            if [[ "$mode" == x2 ]]; then bundle+=-x2; fi
            build_tile "$destination/cycles/$workload/$bundle" "$prefix" "$mode"
            CVW_TILE_POWER=1 build_tile "$destination/activity/$workload/$bundle" "$prefix" "$mode"
            if [[ "$workload" == conv ]]; then
                bundle="$layout-aligned"
                if [[ "$mode" == x2 ]]; then bundle+=-x2; fi
                CVW_TILE_ALIGN_LOOPS=1 build_tile "$destination/cycles/conv/$bundle" "$prefix" "$mode"
            fi
        done
    done
    for variant in control loop; do
        RESNET18_ARCH_EVAL=$variant build_tile "$destination/arch/$workload/$variant" "$prefix" x2
        RESNET18_ARCH_EVAL=$variant CVW_TILE_POWER=1 \
            build_tile "$destination/arch-activity/$workload/$variant" "$prefix" x2
    done
done
printf 'Verified bundles: %s\n' "$destination"
