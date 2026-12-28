#!/bin/bash
set -u
cd "$(dirname "$0")"
export WALLY="$HOME/ee6455-final/cvw-x2"
export SAED32=/usr/cadtool/ee6455/SAED32_EDK
export CORE_CONFIG=rv64imc_nn SAED32_CACHE=1 CLOCK_NS=5.0 SYNTH_EFFORT=low
unset SYNTH_TOP
for variant in baseline x1 x2; do
    (
        cd "$variant" || exit 1
        export CORE_VARIANT="$variant"
        date -Is > started.txt
        dc_shell-xg-t -64bit -f ../synth_cvw_final.tcl > dc.log 2>&1
        rc=$?
        if [[ $rc == 0 ]] && ! grep -q "^CVW_SYNTH_DONE .*variant=$variant .*top=wallypipelinedcore$" dc.log; then
            rc=1
        fi
        date -Is > finished.txt
        printf '%s\n' "$rc" > status.txt
    ) &
done
wait
