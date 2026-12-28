#!/usr/bin/env bash
# Execute one CV-Wally reproduction phase in an isolated checkout/run tree.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

if [[ $# != 3 ]]; then
    echo "Usage: bash $0 {verify|cycles|map|power|verilator|full-model} BUNDLE_DIR RUN_DIR" >&2
    exit 2
fi
phase=$1
bundles=$(realpath "$2")
run=$(realpath -m "$3")
project=$(cd "$(dirname "$0")/.." && pwd)
pin=c78e9d24a5eb6e825d63a83e1f2e94560d632db1
: "${WALLY:?Set WALLY to a checkout containing the pinned upstream revision}"
upstream=$(realpath "$WALLY")
mkdir -p "$run"
out="$run/$phase"
mkdir "$out"

prepare_core() {
    local cache config="$bundles/verify/mac/rv64imc_nn_config.vh"
    (cd "$bundles/verify/mac" && sha256sum -c SHA256SUMS)
    for cache in ICACHE DCACHE; do
        grep -qx "localparam ${cache}_NUMWAYS = 32'd4;" "$config"
        grep -qx "localparam ${cache}_WAYSIZEINBYTES = 32'd4096;" "$config"
        grep -qx "localparam ${cache}_LINELENINBITS = 32'd512;" "$config"
    done
    export WALLY="$out/core"
    git clone -q --shared "$upstream" "$WALLY"
    git -C "$WALLY" checkout -q --detach "$pin"
    git -C "$WALLY" apply "$project/patches/cvw-xqmac8.patch"
    git -C "$WALLY" apply "$project/patches/cvw-xqrequant8.patch"
    install -m 644 "$project"/src/rtl/{xqmac8,xqrequant8}.sv "$WALLY/src/ieu/"
    install -D -m 644 "$config" "$WALLY/config/rv64imc_nn/config.vh"
    git -C "$WALLY" diff --exit-code HEAD -- src/ieu/regfile.sv
}

add_architecture() {
    git -C "$WALLY" apply "$project/patches/cvw-xqarch.patch"
    install -m 644 "$project/src/rtl/xqstream.sv" "$WALLY/src/ieu/"
}

add_probe() {
    local probe=$1
    install -m 644 "$project/tests/rtl/$probe" "$WALLY/testbench/"
    sed -i '/^  watchdog #(P.XLEN/i\  `include "'"$probe"'"' "$WALLY/testbench/testbench.sv"
    test "$(grep -Fc '`include "'"$probe"'"' "$WALLY/testbench/testbench.sv")" -eq 1
}

install_fixtures() {
    local source=$1 dest=$2 manifest
    cp -a "$source" "$dest"
    # Reads run from the copied ELF directory. Workstation filesystems may
    # carry older timestamps, so verify first and refresh generated sidecars.
    while IFS= read -r -d '' manifest; do
        (cd "$(dirname "$manifest")" && sha256sum -c SHA256SUMS)
    done < <(find "$dest" -name SHA256SUMS -print0)
    find "$dest" -type f \( -name '*.memfile' -o -name '*.objdump.addr' -o -name '*.objdump.lab' \) -exec touch -c {} +
}

mac=+CVW_XQMAC8
x2=$mac+CVW_XQREQUANT8
sram_flags=
compile_vcs() {
    local target=$1 defines=$2
    local flags=()
    if [[ -n "$defines" || -n "$sram_flags" ]]; then
        flags=(--define "+define$defines$sram_flags")
    fi
    mkdir "$target"
    (cd "$target" && python3 "$WALLY/sim/vcs/run_vcs" compile rv64imc_nn none \
        --wkdir "$target" --params PrintHPMCounters=1 "${flags[@]}" > compile.log 2>&1)
    test -x "$target/sim_out"
}

check_image() {
    local simulator=$1 elf=$2 log=$3
    local marker=${4:-}
    (cd "$(dirname "$elf")" && "$simulator" +TEST=none "+ElfFile=$elf" -no_save) > "$log" 2>&1
    PYTHONPATH="$project/scripts" python3 - "$log" "$elf" "$marker" <<'PY'
from pathlib import Path
import sys
from check_xqmac8_cvw import check_log
log, elf, marker = sys.argv[1:]
text = Path(log).read_text(errors="replace")
if not check_log(text, elf, True) or (marker and marker not in text.splitlines()):
    sys.exit(f"Missing checked completion: {log}")
PY
}

architecture_defines() {
    case "$1" in
        control) printf '%s' "$x2" ;;
        loop) printf '%s' "$x2+CVW_XQLOOP" ;;
        stream) printf '%s' "$x2+CVW_XQSTREAM" ;;
        both) printf '%s' "$x2+CVW_XQLOOP+CVW_XQSTREAM" ;;
    esac
}

install_sram() {
    : "${SAED32:?Set SAED32 to the licensed SAED32 EDK directory}"
    export SAED32
    python3 "$project/scripts/configure_cvw_final.py" "$WALLY" --fixed-cache-only \
        --saed32-adapters "$project/src/rtl/saed32_cache_macros.sv"
}

case "$phase" in
    verify)
        install_fixtures "$bundles/verify" "$out/images"
        prepare_core
        add_architecture
        testbench="$WALLY/testbench/testbench.sv"
        install -m 644 "$out/images/mac/cvw_xqmac8_2read_check.svh" "$WALLY/testbench/"
        sed -i '/^  wallypipelinedsoc /i\  `include "cvw_xqmac8_2read_check.svh"' "$testbench"
        sed -i '/^  wallypipelinedsoc /s/\.ExternalStall,/\.ExternalStall(ExternalStall | MacTestStall),/' "$testbench"
        compile_vcs "$out/sim-off" ""
        compile_vcs "$out/sim-on" "$mac"
        compile_vcs "$out/sim-x2" "$x2"
        compile_vcs "$out/sim-loop" "$x2+CVW_XQLOOP"
        python3 "$out/images/mac/check_xqmac8_cvw.py" "$out/sim-off/sim_out" "$out/sim-on/sim_out" --two-read
        python3 "$out/images/conv-x2/check_xqmac8_cvw.py" "$out/sim-on/sim_out" "$out/sim-x2/sim_out" --requant
        check_image "$out/sim-on/sim_out" "$out/images/conv/conv_tile_x1" "$out/conv-x1.log" 'CVW_TILE_PASS mode=X1 outputs=1024'
        check_image "$out/sim-x2/sim_out" "$out/images/conv-x2/conv_tile_x2" "$out/conv-x2.log" 'CVW_TILE_PASS mode=X2 outputs=1024'
        check_image "$out/sim-loop/sim_out" "$out/images/loop/loop-check" "$out/loop-check.log"
        check_image "$out/sim-x2/sim_out" "$out/images/loop/loop-disabled" "$out/loop-disabled.log"
        ;;
    cycles|power)
        prepare_core
        add_probe cvw_fetch_spill_probe.svh
        source_dir=cycles
        arch_source=arch
        activity=()
        if [[ "$phase" == power ]]; then
            install_sram
            add_probe cvw_activity_probe.svh
            testbench="$WALLY/testbench/testbench.sv"
            grep -Fq "clk = 1'b1; # 5; clk = 1'b0; # 5;" "$testbench"
            sed -i "s/clk = 1'b1; # 5; clk = 1'b0; # 5;/clk = 1'b1; # 8; clk = 1'b0; # 8;/" "$testbench"
            sram_model="${SAED32_SRAM_MODEL:-$SAED32/lib/sram/verilog/saed32sram.v}"
            test -r "$sram_model"
            sram_flags="+CVW_SAED32_CACHE $sram_model -timescale=1ns/100ps -debug_access+all"
            source_dir=activity
            arch_source=arch-activity
            activity=(--activity)
        fi
        install_fixtures "$bundles/$source_dir" "$out/images"
        compile_vcs "$out/sim-off" ""
        compile_vcs "$out/sim-on" "$mac"
        compile_vcs "$out/sim-x2" "$x2"
        for workload in conv fc; do
            fc=()
            if [[ "$workload" == fc ]]; then fc=(--fc); fi
            for pair in off:off on:on both:x2; do
                ln -s "$out/sim-${pair#*:}" "$out/images/$workload/sim-${pair%:*}"
            done
            python3 "$project/scripts/run_prepacking_vcs.py" "$out/images/$workload" "$out/$workload" \
                "${activity[@]}" "${fc[@]}"
        done
        add_architecture
        add_probe cvw_arch_extension_probe.svh
        install_fixtures "$bundles/$arch_source" "$out/arch"
        for variant in control loop stream both; do
            compile_vcs "$out/arch/sim-$variant" "$(architecture_defines "$variant")"
        done
        if [[ "$phase" == cycles ]]; then
            python3 "$project/scripts/run_cvw_arch_extensions.py" "$out/arch" "$out/architecture"
        else
            for workload in conv fc; do
                fc=()
                if [[ "$workload" == fc ]]; then fc=(--fc); fi
                python3 "$project/scripts/run_prepacking_vcs.py" "$out/arch" "$out/arch-$workload" \
                    --activity --architecture "${fc[@]}"
            done
            for workload in conv fc arch-conv arch-fc; do
                for sample in "$out/$workload"/*.saif; do
                    label=$(basename "$sample" .saif)
                    case "$workload/$label" in
                        arch-*/control-*) mapped=control ;;
                        arch-*/loop-*) mapped=loop ;;
                        arch-*/stream-*) mapped=stream ;;
                        arch-*/both-*) mapped=both ;;
                        */*-b[01]-*) mapped=baseline ;;
                        */*-x1-*) mapped=x1 ;;
                        */*-x2-*) mapped=x2 ;;
                    esac
                    result="$out/reports/$workload/$label"
                    mkdir -p "$result"
                    checkpoint="$run/map/$mapped/core.ddc"
                    test -s "$checkpoint"
                    (cd "$result" && CORE_SAIF="$sample" CORE_DDC="$checkpoint" \
                        dc_shell-xg-t -64bit -f "$project/scripts/report_cvw_ppa.tcl" > dc.log 2>&1)
                    grep -qx 'CVW_POWER_DONE clock_ns=16.0' "$result/dc.log"
                    ! grep -q '^Error:' "$result/dc.log" || exit 1
                    test -s "$result/power.rpt"
                done
            done
        fi
        ;;
    map)
        prepare_core
        install_sram
        export CORE_CONFIG=rv64imc_nn SAED32_CACHE=1 CLOCK_NS=5.0 SYNTH_EFFORT=low
        export SYNTH_TOP=wallypipelinedcore
        for variant in baseline x1 x2 control loop stream both; do
            if [[ "$variant" == control ]]; then add_architecture; fi
            export CORE_HWLOOP=0 CORE_STREAM=0
            export CORE_VARIANT="$variant"
            case "$variant" in
                control) CORE_VARIANT=x2 ;;
                loop) CORE_VARIANT=x2 CORE_HWLOOP=1 ;;
                stream) CORE_VARIANT=x2 CORE_STREAM=1 ;;
                both) CORE_VARIANT=x2 CORE_HWLOOP=1 CORE_STREAM=1 ;;
            esac
            dest="$out/$variant"
            mkdir "$dest"
            (cd "$dest" && dc_shell-xg-t -64bit -f "$project/scripts/synth_cvw_final.tcl" > dc.log 2>&1)
            grep -qx "CVW_SYNTH_DONE config=rv64imc_nn variant=$CORE_VARIANT target_period_ns=5.0 top=wallypipelinedcore" "$dest/dc.log"
            ! grep -q '^Error:' "$dest/dc.log" || exit 1
            test -s "$dest/core.ddc"
            mkdir "$dest/sta"
            (cd "$dest/sta"
             unset CORE_SAIF
             case "$variant" in
                 control|loop|stream|both)
                     CORE_TIMING_PERIODS='5.0 11.0 11.25 11.5 11.75 12.0 12.25 12.5 12.75 13.0 13.25 13.5 13.75 14.0 14.25 14.5 14.75 15.0 15.25 15.5 15.75 16.0'
                     export CORE_TIMING_PERIODS ;;
                 *) unset CORE_TIMING_PERIODS ;;
             esac
             CORE_DDC="$dest/core.ddc" dc_shell-xg-t -64bit -f "$project/scripts/report_cvw_ppa.tcl" > dc.log 2>&1
             grep -qx 'CVW_TIMING_DONE' dc.log
             ! grep -q '^Error:' dc.log || exit 1)
        done
        ;;
    verilator)
        prepare_core
        add_architecture
        add_probe cvw_arch_extension_probe.svh
        install_fixtures "$bundles/arch" "$out/images"
        for variant in control loop stream both; do
            make -C "$WALLY/sim/verilator" compile WALLYCONF=rv64imc_nn TESTBENCH=testbench \
                BUILD_HASH="$variant" PARAM_ARGS=PrintHPMCounters=1 DEFINE_ARGS="+define$(architecture_defines "$variant")" \
                > "$out/$variant-compile.log" 2>&1
            ln -s "$WALLY/sim/verilator/wkdir/rv64imc_nn_testbench_$variant" "$out/images/sim-$variant"
        done
        python3 "$project/scripts/run_cvw_arch_extensions.py" "$out/images" "$out/architecture" --verilator
        ;;
    full-model)
        prepare_core
        add_probe cvw_model_progress.svh
        install_fixtures "$bundles/full-model" "$out/images"
        compile_vcs "$out/sim-x2" "$x2"
        date -Iseconds > "$out/x2.started.txt"
        status=0
        (cd "$out/images" && timeout --kill-after=10s 3h "$out/sim-x2/sim_out" \
            +TEST=none "+ElfFile=$out/images/resnet18_x2" -no_save) > "$out/x2-vcs.log" 2>&1 || status=$?
        date -Iseconds > "$out/x2.finished.txt"
        printf '%s\n' "$status" > "$out/x2.status.txt"
        python3 "$project/scripts/check_cvw_resnet18.py" "$out" > "$out/trial.csv"
        ;;
    *)
        echo "Unknown phase: $phase" >&2
        exit 2
        ;;
esac
