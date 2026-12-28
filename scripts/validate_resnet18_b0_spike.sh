#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
SPIKE_BIN="${SPIKE_BIN:-$HOME/src/riscv-isa-sim/build/spike}"
SPIKE_INSTRUCTIONS="${SPIKE_INSTRUCTIONS:-0}"
SPIKE_TIMEOUT="${SPIKE_TIMEOUT:-1800}"
MODE="${1:-0}"
case "$MODE" in
    0|b0) MODE_NAME=b0 ;;
    1|b1) MODE_NAME=b1 ;;
    2|x1) MODE_NAME=x1 ;;
    3|x2) MODE_NAME=x2 ;;
    *) echo "usage: $0 [b0|b1|x1|x2|0|1|2|3]" >&2; exit 2 ;;
esac
case "$MODE_NAME" in
    b0) MODE=0 ;;
    b1) MODE=1 ;;
    x1) MODE=2 ;;
    x2) MODE=3 ;;
esac
build_dir=${RESNET18_BUILD_DIR:-build}
results_dir=${RESNET18_RESULTS_DIR:-results}
mkdir -p "$build_dir" "$results_dir/raw"

python3 scripts/make_input_header.py \
    model/test_vectors/resnet18/input_0.bin "$build_dir/resnet18_input.h"
python3 scripts/make_tensor_reference_header.py \
    model/test_vectors/resnet18/validation_metadata.json \
    "$build_dir/resnet18_reference_tensors.h"

riscv64-unknown-elf-gcc \
    -std=c11 -march=rv64imc -mabi=lp64 -mcmodel=medany -O3 \
    -ffreestanding -fno-builtin -Wall -Wextra -Werror \
    -nostdlib -nostartfiles -T src/benchmarks/linker.ld \
    -DRESNET18_EXECUTION_MODE="$MODE" \
    -DRESNET18_PREPACK_WEIGHTS="${RESNET18_PREPACK_WEIGHTS:-0}" \
    -I "$build_dir" -I model/exported/resnet18 \
    src/benchmarks/startup.S \
    src/benchmarks/resnet18_validation_main.c \
    src/benchmarks/resnet18_b0_executor.c \
    model/exported/resnet18/resnet18_graph.c \
    src/kernels/qgemm.c \
    -o "$build_dir/resnet18_${MODE_NAME}_validation.elf"

SPIKE_ARGS=(--isa=RV64IMC)
if [ "$SPIKE_INSTRUCTIONS" -gt 0 ]; then
    SPIKE_ARGS+=(--instructions="$SPIKE_INSTRUCTIONS")
fi

set +e
timeout "$SPIKE_TIMEOUT" "$SPIKE_BIN" "${SPIKE_ARGS[@]}" \
    "$build_dir/resnet18_${MODE_NAME}_validation.elf" \
    >"$results_dir/raw/resnet18_${MODE_NAME}_validation.stdout" \
    2>"$results_dir/raw/resnet18_${MODE_NAME}_validation.stderr"
SPIKE_STATUS=$?
set -e

validation_stdout="$results_dir/raw/resnet18_${MODE_NAME}_validation.stdout"
if [ "$SPIKE_STATUS" -eq 0 ] &&
    [ "$(grep -cFx 'RESNET18_PASS tensors=38' "$validation_stdout" || true)" -eq 1 ] &&
    ! grep -q '^RESNET18_FAIL ' "$validation_stdout"; then
    echo "Spike ${MODE_NAME^^} validation passed"
    exit 0
fi

if [ "$SPIKE_STATUS" -eq 124 ]; then
    echo "Spike validation timed out; the model did not report tohost" >&2
    exit 124
fi

if grep -q '^RESNET18_FAIL ' "$validation_stdout"; then
    cat "$validation_stdout"
    exit 1
fi

echo "Spike validation did not confirm 38 tensors (status $SPIKE_STATUS)" >&2
cat "$results_dir/raw/resnet18_${MODE_NAME}_validation.stderr" >&2
exit 2
