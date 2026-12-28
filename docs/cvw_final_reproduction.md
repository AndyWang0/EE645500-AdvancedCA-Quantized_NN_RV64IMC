# CV-Wally measurement protocol

The [root runbook](../README.md#reproduce-the-experiments) gives the complete
command sequence. This document defines the experimental controls,
measurement scopes, and evidence required to accept a run.

## 1. Prepare the reference and the RTL

Use CORE-V Wally at `c78e9d24a5eb6e825d63a83e1f2e94560d632db1` and
RISC-V GCC 10.2.0 for comparable firmware builds. The model SHA-256 and seed
`20261104` fix the test input and the matching LiteRT snapshot. The
[fixture builder](../scripts/gen_cvw_conv_tile.py) extracts the op-5
convolution tile (1,024 outputs) and op-36 fully connected operation
(1,000 logits). The artifacts include reference bytes, pre-generated memory
images, symbol maps, ELF disassembly, and SHA-256 manifests.

The baseline, X1, and X2 use the same `rv64imc_nn` configuration, with a
16 KiB I-cache and a 16 KiB D-cache, each four-way with 64-byte lines. The
MAC patch leaves the upstream register file unchanged. X2 adds the
requantization patch. The hardware-loop and prefetch matrix applies the
architecture patch on top of those two. The runner creates independent
source trees and does not replace the upstream checkout.

## 2. Verify instruction execution

[Core verification](xqmac8_cvw_integration_2stage.md#6-reproduce-the-implementation-and-run-correctness-checks-only)
compares independently produced reference results, checks illegal
encodings and dependent operations, and verifies accumulator capture and
forwarding under stalls and traps. The performance build does **not**
contain the stall-injection monitor. The standalone
[arithmetic test](xqmac8_RTL_impl_and_test.md) checks the combinational MAC
without a core. The root runbook also verifies untimed X1/X2 convolution,
the loop setup instruction, and the expected trap when loops are disabled.

## 3. Measure convolution and FC with VCS

VCS T-2022.06 runs the checked firmware. ISA profiling and synthesis are separate from these kernel-cycle measurements. Kernel
cycles and retired instructions are the differences between firmware
counter samples at the start and end of the kernel, including operand
preparation and excluding output checks. The HPM and split-fetch counters
cover the entire test. Therefore, event counters must not be added to or
subtracted from kernel cycles as if their scopes were identical.

The baseline experiment varies firmware mode and weight layout with fixed
hardware parameters. The earlier CONV comparison also varies loop
alignment as an explicitly paired layout control. The current CONV/FC
reference result tables use SRAM-backed simulations at the 16 ns activity
clock. See the [offline-weight format and controls](offline_prepacking_impl.md).

## 4. Measure the architecture extensions

The [architecture design](architecture_extension_plan.md) defines the
matched control. Control and prefetch-only use one identical ELF. Loop-only
and combined use a second identical ELF whose setup instruction replaces
the software loop-control instructions. All other workload parameters and
output bytes match. Count hardware setups and backedges separately from
ordinary branch activity. Report prefetch accuracy as useful divided by
issued and coverage as useful divided by demand misses. Retain extra AHB
read beats in the results; lower cache stall counts alone do not establish
a bandwidth saving. Verilator was used as a counter cross-check, not as
the source of the published VCS or SAED32 results.

## 5. Map whole cores and measure timing

Use Design Compiler X-2025.06 with SAED32 RVT TT, 1.05 V, and 25 °C.
The fixed-cache SRAM adapter links 512 instances of 64×8 data SRAM and
16 instances of 64×32 tag SRAM across both caches. The synthesis constraint
is 5 ns, with matched low-effort mapping. Validate the resolved library
references and generated reports, not just the shell exit status. B0 and B1
share a core. Use the separate matched X2 control when reporting extension
overhead, rather than normalizing against the earlier base-ISA mapping.

Read the same DDC checkpoint for the setup/hold sweep. Report the worst
paths and slack at the stated period, and quote the fastest **tested**
passing frequency. Design-rule violations are not resolved by a positive
setup slack. These are pre-layout reports, not signoff Fmax.

## 6. Measure sampled power

The activity firmware exports kernel marker PCs. In the VCS testbench,
the recorded activity covers 8,192 cycles at 16 ns after 4,096 warm-up
cycles. Convert only the marked activity interval (131,072 ns) from VCD
to SAIF. The runner checks the interval, the converted duration, and the
same complete kernel output before reporting. Use the SAIF from each
workload and variant with its matching mapped checkpoint. Power includes
the modeled core and cache SRAMs, not external memory. Retain the direct
and propagated coverage and SRAM pin annotation reports. The estimate is
not whole-kernel energy or signoff power.

## 7. Bounded full-model trial

The full-model X2 VCS trial was limited to three hours of host time and
did not complete. No later modes were started after the two-hour X2
checkpoint. The progress probe reports reset-to-now counters, not
completed inference counters. The classification script keeps those
fields separate and only accepts a successful result when all 38 tensors
match. See the [archived outcome](../results/tables/full_model_vcs/x2_trial.csv).

## Evidence

- [CONV, FC, base timing and power](../results/tables/fully_connected/)
- [Matched X2 extension results](../results/tables/architecture_extensions/)
- [Earlier fixed-cache layout and alignment results](../results/tables/prepacking/)
- [Experiment record and evidence provenance](../EXPERIMENTS.md)
