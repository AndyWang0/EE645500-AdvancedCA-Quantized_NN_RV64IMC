# Run from a private result directory on ws41 with WALLY and SAED32 set.
# CORE_VARIANT = baseline / x1 / x2; CLOCK_NS = constraint, not achieved Fmax.
# Optional CORE_CONFIG selects a configuration under WALLY/config.
# Optional SYNTH_TOP=ieu isolates the integer execution unit from the core.
# Optional SYNTH_EFFORT=low uses standard compile with low mapping effort.
set root $::env(WALLY)
set variant $::env(CORE_VARIANT)
set period $::env(CLOCK_NS)
set top wallypipelinedcore
if {[info exists ::env(SYNTH_TOP)]} {set top $::env(SYNTH_TOP)}
if {$top ni {wallypipelinedcore ieu}} {error "Unknown SYNTH_TOP $top"}
set wrapper ${top}wrapper
if {$variant ni {baseline x1 x2}} {error "Unknown CORE_VARIANT $variant"}
if {$period <= 0} {error "CLOCK_NS must be positive"}
set lib $::env(SAED32)/lib/stdcell_rvt/db_nldm/saed32rvt_tt1p05v25c.db
if {![file readable $lib]} {error "SAED32 standard-cell DB is not readable"}
set_app_var target_library [list $lib]
set_app_var link_library [concat "*" $target_library [list dw_foundation.sldb]]
set_app_var synthetic_library [list dw_foundation.sldb]
set config rv64imc_nn
if {[info exists ::env(CORE_CONFIG)]} {set config $::env(CORE_CONFIG)}
set config_dir "$root/config/$config"
if {![file readable "$config_dir/config.vh"]} {error "Invalid CORE_CONFIG $config"}
set_app_var search_path [concat $search_path [list $config_dir "$root/config/shared"]]
set_host_options -max_cores 2
define_design_lib WORK -path ./WORK

# Core only: no SoC RAM or peripherals. The default uses flop-backed caches;
# a separate cacheless configuration can isolate the compute datapath cost.
exec python3 "$root/synthDC/scripts/wrapperGen.py" $top [pwd]
set sources [list "$root/src/cvw.sv"]
foreach file [lsort [glob "$root/src/*/*.sv" "$root/src/*/*/*.sv"]] {
    lappend sources $file
}
lappend sources [file join [pwd] "$wrapper.sv"]
set defines {}
if {[info exists ::env(SAED32_CACHE)] && $::env(SAED32_CACHE) eq "1"} {
    if {$config ne "rv64imc_nn"} {error "SAED32 cache adapters require the 16 KiB cache configuration"}
    set sram $::env(SAED32)/lib/sram/db_nldm/saed32sram_tt1p05v25c.db
    if {![file readable $sram]} {error "SAED32 SRAM DB is not readable"}
    set_app_var link_library [concat $link_library [list $sram]]
    lappend defines CVW_SAED32_CACHE
}
if {$variant ne "baseline"} {lappend defines CVW_XQMAC8}
if {$variant eq "x2"} {lappend defines CVW_XQREQUANT8}
if {[info exists ::env(CORE_HWLOOP)] && $::env(CORE_HWLOOP) eq "1"} {lappend defines CVW_XQLOOP}
if {[info exists ::env(CORE_STREAM)] && $::env(CORE_STREAM) eq "1"} {lappend defines CVW_XQSTREAM}
if {[llength $defines]} {
    if {![analyze -format sverilog -define $defines $sources]} {error "Analyze failed"}
} else {
    if {![analyze -format sverilog $sources]} {error "Analyze failed"}
}
elaborate $wrapper
current_design $wrapper
if {![link]} {error "Link failed"}
redirect precheck.rpt { check_design }
create_clock -name core_clk -period $period [get_ports clk]
set_input_delay 0.0 -clock core_clk [remove_from_collection [all_inputs] [get_ports {clk reset}]]
set_output_delay 0.0 -clock core_clk [all_outputs]
set_false_path -from [get_ports reset]
set effort ultra
if {[info exists ::env(SYNTH_EFFORT)]} {set effort $::env(SYNTH_EFFORT)}
switch -- $effort {
    low {
        if {![compile -map_effort low]} {error "Compile failed"}
    }
    ultra {
        set_max_area 0
        if {![compile_ultra -no_autoungroup]} {error "Compile failed"}
    }
    default {error "Unknown SYNTH_EFFORT $effort"}
}
redirect check_design.rpt { check_design }
redirect check_timing.rpt { check_timing }
redirect area.rpt { report_area -hierarchy -nosplit }
redirect timing.rpt { report_timing -delay_type max -max_paths 5 -nosplit }
redirect qor.rpt { report_qor }
redirect references.rpt { report_reference -hierarchy -nosplit }
write -format ddc -hierarchy -output core.ddc
write_sdc core.sdc
puts "CVW_SYNTH_DONE config=$config variant=$variant target_period_ns=$period top=$top"
exit
