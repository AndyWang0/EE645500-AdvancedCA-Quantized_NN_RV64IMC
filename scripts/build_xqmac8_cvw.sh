#!/usr/bin/env bash
# Run from WSL. Stage one complete transfer bundle; never modify CVW.
set -euo pipefail
cd "$(dirname "$0")/.."
cvw=${WALLY:-"$HOME/src/cvw"}
rev=c78e9d24a5eb6e825d63a83e1f2e94560d632db1
[[ $(git -C "$cvw" rev-parse HEAD) == "$rev" ]] || {
    echo "Expected CVW $rev" >&2
    exit 1
}
mkdir -p build
out=$(mktemp -d "$PWD/build/xqmac8-cvw.XXXXXX")
cp patches/cvw-xqmac8.patch src/rtl/xqmac8.sv scripts/check_xqmac8_cvw.py "$out/"
cp tests/rtl/cvw_xqmac8_2read_check.svh "$out/"
replacement="$out/replacement"
mkdir -p "$replacement"
# Build full replacement files from the pinned commit, not from local edits.
git -C "$cvw" archive "$rev" \
    src/ieu/{controller,datapath,ieu}.sv | tar -xf - -C "$replacement"
# git apply treats paths relative to the enclosing repository when it finds
# one. Give the staging tree its own root, then archive only its source tree.
scratch=$(mktemp -d "$out/patch-stage.XXXXXX")
git init -q "$scratch"
cp -R "$replacement/src" "$scratch/"
git -C "$scratch" apply --check "$out/cvw-xqmac8.patch"
git -C "$scratch" apply "$out/cvw-xqmac8.patch"
cp "$scratch"/src/ieu/*.sv "$replacement/src/ieu/"
cp src/rtl/xqmac8.sv "$replacement/src/ieu/xqmac8.sv"
# Derive the same bare-metal, integer-only configuration for both builds.
# Retain the cache/SoC settings and machine CSRs/counters for the harness.
sed -E '/^localparam logic ((ZAAMO|ZALRSC|ZBA|ZBB|ZBS|ZBC|ZBKB|ZBKC|ZBKX|ZKND|ZKNE|ZKNH|ZCB|ZCD|F|D|ZFH|ZFA|ZICOND|ZICBOM|ZICBOZ|ZICBOP|ZICCLSM|S|U|SSTC|SV39|SV48|SV57|SVPBMT|SVNAPOT|SVINVAL|SVADU)_SUPPORTED|IDIV_ON_FPU) +/s/= 1;/= 0;/' \
    <(git -C "$cvw" show "$rev:config/rv64gc/config.vh") > "$out/rv64imc_nn_config.vh"
mkdir -p "$replacement/config/rv64imc_nn"
cp "$out/rv64imc_nn_config.vh" "$replacement/config/rv64imc_nn/config.vh"
python3 scripts/gen_xqmac8_vectors.py "$out/vectors.txt"
awk '{ print ".dword 0x" $1 ", 0x" $2 ", 0x" $3 ", 0x" $4 }' "$out/vectors.txt" > "$out/vectors.inc"
flags=(-march=rv64imc -mabi=lp64 -mcmodel=medany -nostdlib -nostartfiles
       -Wl,--no-relax -T tests/rtl/xqmac8_core.ld -I "$out")
# Newer binutils require explicit Zicsr for the trap-checking harness.
for name in mac disabled bad_funct3 bad_funct7 scalar gemm; do
    opts=()
    case "$name" in
        disabled) opts=(-DTRAP_CASE=1) ;;
        bad_funct3) opts=(-DTRAP_CASE=2) ;;
        bad_funct7) opts=(-DTRAP_CASE=3) ;;
        gemm) opts=(-DTEST_X1) ;;
    esac
    if [[ "$name" == scalar || "$name" == gemm ]]; then
        riscv64-unknown-elf-gcc "${flags[@]}" "${opts[@]}" -O3 -ffreestanding -fno-builtin \
            -ffunction-sections -Wl,--gc-sections tests/rtl/xqmac8_gemm.c src/kernels/qgemm.c -o "$out/$name"
    else
        riscv64-unknown-elf-gcc "${flags[@]}" "${opts[@]}" -march="${TRAP_ARCH:-rv64imc}" \
            tests/rtl/xqmac8_core.S -o "$out/$name"
    fi
    riscv64-unknown-elf-objdump -d "$out/$name" > "$out/$name.objdump"
    python3 "$cvw/bin/elf2hex" "$out/$name" "$out/$name.memfile"
    bash "$cvw/bin/extractFunctionRadix.sh" "$out/$name"
    grep -qx tohost "$out/$name.objdump.lab"
done
cd "$out"
files=(cvw-xqmac8.patch xqmac8.sv rv64imc_nn_config.vh check_xqmac8_cvw.py
       cvw_xqmac8_2read_check.svh vectors.txt vectors.inc)
for name in mac disabled bad_funct3 bad_funct7 scalar gemm; do
    files+=("$name" "$name.memfile" "$name.objdump" "$name.objdump.addr" "$name.objdump.lab")
done
replacement_files=(replacement/src/ieu/*.sv replacement/config/rv64imc_nn/config.vh)
sha256sum "${files[@]}" "${replacement_files[@]}" > SHA256SUMS
tar -czf ../xqmac8-cvw.tar.gz SHA256SUMS "${files[@]}" replacement
echo "Images: $out; transfer build/xqmac8-cvw.tar.gz"
