# Read an existing matched SAED32 full-core DDC; do not resynthesize.
# CORE_DDC and SAED32 are mandatory. Optional CORE_SAIF adds activity-based power.
set edk $::env(SAED32)
set cells $edk/lib/stdcell_rvt/db_nldm/saed32rvt_tt1p05v25c.db
set sram $edk/lib/sram/db_nldm/saed32sram_tt1p05v25c.db
set_app_var target_library [list $cells]
set_app_var link_library [list * $cells $sram dw_foundation.sldb]
read_ddc $::env(CORE_DDC)
if {![sizeof_collection [get_designs -quiet wallypipelinedcorewrapper]]} {
    error "Could not read mapped cached core"
}
current_design wallypipelinedcorewrapper
if {![link]} {error "Could not link mapped cached core"}

proc constrain_core {period} {
    set old [get_clocks -quiet core_clk]
    if {[sizeof_collection $old]} {remove_clock $old}
    create_clock -name core_clk -period $period [get_ports clk]
    set_input_delay 0.0 -clock core_clk [remove_from_collection [all_inputs] [get_ports {clk reset}]]
    set_output_delay 0.0 -clock core_clk [all_outputs]
    set_false_path -from [get_ports reset]
}

proc report_core_paths {name} {
    foreach kind {max min} {
        redirect [format "%s_%s.rpt" $name $kind] {
            report_timing -delay_type $kind -path_type full_clock -input_pins \
                -nets -transition_time -capacitance -significant_digits 6 -max_paths 5 -nosplit
        }
    }
}

constrain_core 16.0
if {[info exists ::env(CORE_SAIF)]} {
    read_saif -input $::env(CORE_SAIF) -instance_name testbench/dut/core \
        -target_instance dut -auto_map_names
    redirect activity_before.rpt {report_saif -hierarchy}
    set sram_cells [get_cells -hierarchical -filter "ref_name =~ SRAM1RW64x*"]
    redirect sram_activity.rpt {report_saif -only $sram_cells}
    redirect power.rpt {report_power -analysis_effort high -hierarchy -levels 4}
    redirect activity.rpt {report_saif -hierarchy}
    puts "CVW_POWER_DONE clock_ns=16.0"
} else {
    redirect area.rpt {report_area -hierarchy -nosplit}
    redirect references.rpt {report_reference -hierarchy -nosplit}
    redirect check_timing.rpt {check_timing}
    set periods {5.0 11.0 11.25 11.5 11.75 12.0 12.25 13.0 16.0}
    if {[info exists ::env(CORE_TIMING_PERIODS)]} {
        set periods $::env(CORE_TIMING_PERIODS)
    }
    foreach period $periods {
        constrain_core $period
        report_core_paths timing_$period
    }
    puts "CVW_TIMING_DONE"
}
exit
