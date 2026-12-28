# ResNet-18 ISA and CV-Wally Evaluation

## Comparison rule: fixed cache capacity

Keep the **16 KiB I-cache and 16 KiB D-cache** fixed for every baseline and
optimized build. Also keep associativity, line size, cache and memory
configuration, and test inputs fixed. **Do not run cache-capacity sweeps or
credit a larger cache as an optimization.** The earlier 64 KiB run remains
in the archived evidence for provenance only and is excluded from the
comparisons and conclusions here.

## Hardware loops and weight-stream prefetch

The two implemented options are **hardware loops (+15%)** and
**hardware prefetching / stream buffer (+15%)**. Those are the option
weights in the [specification](rv64imc_quantized_nn_term_project.md#7-architecture-extensions);
the extension credit is capped at +20%. The
[implementation plan](docs/architecture_extension_plan.md) specifies the
instruction, fill-buffer protocol, supported firmware contract, and
reproduction steps. The [CV-Wally RTL patch](patches/cvw-xqarch.patch)
does not change the register file or the cache capacity.

### Matched X2 kernel results

The control is **offline-prepacked X2** with an explicit software counter
and backedge. All four builds use the same five loop-body instructions
(two loads, two pointer increments, one `xqmac8`), the same seeded LiteRT
fixtures, and the same core/cache configuration. Loop hardware replaces
the counter and branch with one setup per output; stream hardware uses
the exact same ELF as its no-stream counterpart. The checked workloads
are the 1,024-output convolution tile (589,824 logical MACs) and
the entire 1,000-output FC layer (512,000 logical MACs). Each run compares
every output bit-for-bit before accepting counters.

All eight [VCS 2022.06 runs on ws41](results/tables/architecture_extensions/vcs.csv)
passed; the local Verilator cross-check produced a byte-identical
counter table. The directed VCS checks also passed: one/four/zero loop
counts, cancel on trap, and an illegal opcode when the feature is
disabled. The stream unit test passed, including in-flight invalidation
and demand arriving before the speculative fill completes.
Raw VCS logs are archived in `build/arch-eval/vcs-final-evidence.tar.gz`.
The cycle and retirement values below are from the firmware kernel
window, not simulator wall time or complete-model inference.

| Workload | X2 feature | Kernel cycles | Retired instructions | CPI | Speedup vs. control |
|---|---|---:|---:|---:|---:|
| CONV | Neither | 830,936 | 643,599 | 1.2911 | 1.000× |
| CONV | Loops | 682,324 | 497,167 | 1.3724 | 1.218× |
| CONV | Prefetch | 778,801 | 643,599 | 1.2101 | 1.067× |
| CONV | Both | 630,187 | 497,167 | 1.2676 | 1.319× |
| FC | Neither | 697,428 | 538,352 | 1.2955 | 1.000× |
| FC | Loops | 568,369 | 411,352 | 1.3817 | 1.227× |
| FC | Prefetch | 649,968 | 538,352 | 1.2073 | 1.073× |
| FC | Both | 520,909 | 411,352 | 1.2663 | 1.339× |

**Loops.** CONV ran 1,024 setups and 72,704 hardware backedges; FC
ran 1,000 setups and 63,000 backedges. Replacing two software instructions
per packed group and adding one setup per output removes exactly
**146,432 CONV retirements (22.75%)** and **127,000 FC retirements
(23.59%)**. Whole-test cycles on which the branch predictor requested a
redirect fell **2,641 → 1,562** (CONV) and **3,139 → 2,111** (FC); these
count asserted redirect cycles, not a sum of pipeline bubbles or a
standalone attribution of all recovered cycles. CPI rises with loops
alone because fewer instructions retire while load and MAC waits remain;
total kernel cycles still fall 17.88% and 18.50%, respectively.
Logical MACs per kernel instruction rise from 0.916 to 1.186 for CONV
and from 0.951 to 1.245 for FC. The loop-enabled ELF's `.text` is
four bytes smaller in each case (5,992 → 5,988 and 5,970 → 5,966).

**Prefetch.** A completed speculative line is useful only if a demand
would otherwise miss and is served from the existing LSU fill buffer.
Accuracy is useful/launched; coverage is useful/total demand D-cache
misses. All counts below span the whole checked test; the cycle reduction
uses the firmware kernel window. This optimization does not install a
cache line until demand, so D-cache miss counts are unchanged.

| Workload | Launched / completed | Useful | Accuracy | Coverage | LSU read beats, off → on | D-cache stall cycles, off → on | Kernel cycle reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| CONV | 8,881 / 8,881 | 7,449 | 83.88% | 75.59% | 78,840 → 90,296 (+14.53%) | 100,728 → 48,585 (−51.77%) | 6.27% |
| FC | 7,679 / 7,679 | 6,780 | 88.29% | 81.66% | 66,424 → 73,616 (+10.83%) | 83,192 → 35,732 (−57.05%) | 6.81% |

The unused bursts cost 1,432 CONV and 899 FC lines (eight 64-bit AHB
beats per line); write traffic is unchanged. The combined design cuts
kernel cycles **24.16% for CONV** and **25.31% for FC**. The loop is the
larger first optimization. Enable prefetch when the workload has
contiguous weights and the memory system can absorb the extra reads;
the cycle results do not imply a comparable benefit under contention.
The results are for these kernels, not an end-to-end model speedup.

### Matched whole-core area, timing, and performance per area

Design Compiler X-2025.06 on `ws41` mapped all four feature combinations
at the same **5 ns target** and mapping effort, using SAED32 RVT TT
at 1.05 V and 25 °C. The core runs took **106–144 minutes** each.
The target is not an achieved clock. All designs use **512
`SRAM1RW64x8` data macros and 16 `SRAM1RW64x32` tag macros**: 32 KiB
of data across the two caches, 4 KiB of physical tag storage, and
**2.444217 mm²** of SRAM cell area. Prefetch reuses the existing
fill buffer: no new data SRAM and no additional register-file ports.
See the [area and SRAM summary](results/tables/architecture_extensions/whole_core_sram_timing.csv)
and [setup/hold sweep](results/tables/architecture_extensions/whole_core_timing_sweep.csv).

| X2 feature | Whole-core cell area (mm²) | Change vs. control | Worst setup arrival at 16 ns (ns) | Setup / hold slack at 16 ns (ns) | Fastest tested setup/hold pass | Tested frequency |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 3.664837 | — | 12.091937 | +3.877407 / +0.012952 | 12.25 ns | 81.633 MHz |
| Loops | 3.689708 | +0.679% | 12.764191 | +3.205153 / +0.012952 | 13.00 ns | 76.923 MHz |
| Prefetch | 3.784779 | +3.273% | 13.483165 | +2.486192 / +0.012952 | 13.75 ns | 72.727 MHz |
| Both | 3.786137 | +3.310% | 13.836112 | +2.138685 / +0.012840 | 14.00 ns | 71.429 MHz |

The control and loop critical setup paths start at the IFU PC register;
the two prefetch-enabled builds' worst paths start at a PMP address
register. All four end at an I-cache way-valid register. The sweep
includes a 0.25 ns grid from 11–16 ns, and only describes setup/hold
on the fixed mapped netlists, **not signoff Fmax**. None meets 5 ns.
The prefetch-only run also retained **687 max-capacitance and 1
max-transition violations**, and the combined run retained **715
max-capacitance violations**. The control and loop builds had neither.
The prefetch variants need physical design-rule repair before claiming
a deployable clock. Raw core reports are in
`build/arch-eval/whole-core-final-evidence.tar.gz`.

**Performance improvement versus hardware cost.** At a common clock,
normalized speedup/area is `(control cycles / variant cycles) /
(variant cell area / control cell area)`. The last two columns
also apply each netlist's fastest tested period; they are pre-layout
projections, not measured silicon throughput.

| X2 feature | CONV speedup/area, common clock | FC speedup/area, common clock | CONV speedup/area, own tested clock | FC speedup/area, own tested clock |
|---|---:|---:|---:|---:|
| Neither | 1.000× | 1.000× | 1.000× | 1.000× |
| Loops | 1.210× | 1.219× | 1.140× | 1.148× |
| Prefetch | 1.033× | 1.039× | 0.920× | 0.926× |
| Both | 1.276× | 1.296× | 1.117× | 1.134× |

The [normalized comparison](results/tables/architecture_extensions/speedup_area.csv)
also gives the projected kernel durations. Both extensions deliver the
best performance per area at the **same** 16 ns period. Hardware loops
alone give the best performance per area if each core is compared at its
own measured STA limit. Prefetch alone saves cycles but loses estimated
wall-clock throughput at its lower tested frequency; its extra bus
traffic and mapped design-rule violations are further reasons to keep it
optional.

### Whole-core sampled power

All eight separate SRAM-model VCS runs passed and produced **131,072 ns**
of activity each at a common **16 ns clock** (4,096 warm-up cycles,
8,192 sampled cycles). The marker-enabled ELFs differed from their
performance counterparts by at most two kernel cycles. Each SAIF was
annotated onto its matching mapped netlist. All **14,496 SRAM pins**
were annotated in every case. Direct net coverage was 8.04–8.34%;
about 87% of nets used propagated activity. These are pre-layout,
in-window estimates for the core and its caches, not full-kernel energy
or power of the external memory system.

| X2 feature | CONV dynamic / total (mW) | FC dynamic / total (mW) |
|---|---:|---:|
| Neither | 36.10 / 178 | 35.91 / 178 |
| Loops | 36.82 / 192 | 37.65 / 193 |
| Prefetch | 37.64 / 203 | 38.18 / 204 |
| Both | 37.06 / 203 | 38.24 / 204 |

The [power table](results/tables/architecture_extensions/whole_core_power.csv)
includes dynamic and leakage breakdowns, sample energy and annotation
coverage; the raw evidence is in
`build/arch-eval/whole-core-power-final-evidence.tar.gz`. Both extensions
raise estimated in-window total core power by **14.0–14.6%** relative
to the control. This comparison does not turn the sampled power into a
full-inference energy claim.

## Full-model CV-Wally evaluation

The only full-model RTL trial was **prepacked X2** with both convolution and FC using
`xqmac8` and eligible outputs using `xqrequant8`. It uses VCS 2022.06 on
`ws41`, with the same fixed 16 KiB caches and the standard behavioral RAM
simulation path. The trial was capped at three hours of host time, with
other variants conditional on X2 finishing within two hours. A result is
complete only after the firmware finishes the
whole inference, compares all 38 frozen LiteRT tensors bit-for-bit, and
reports the inference-window counter deltas and a successful `tohost` exit.
Progress records report reset-to-current counts and do **not** constitute
a completed inference result.

The first launch at 13:12:46 Asia/Taipei on 2026-12-28 in
`~/xqmac8-fullmodel.6UVrTc/` failed before inference: the linker placed
`main` at CV-Wally's reset vector while Spike honored the ELF entry point
at `_start`. The [full-model firmware builder](scripts/build_cvw_resnet18.sh)
now checks that `_start` is at `0x80000000` and that the stack is within
the existing 128 MiB uncore RAM. The firmware uses direct `tohost`
reporting; the CV-Wally testbench does not emulate Spike syscalls. No
cycle result was accepted from the failed launch, and no other variant
was queued. The two- and three-hour limits applied to the corrected trial.

The corrected X2 trial started at **13:20:06 Asia/Taipei** in
`~/xqmac8-fullmodel.6UVrTc/trial-x2/`, with a **15:20:06** checkpoint and a
**16:20:06** stop deadline. The corrected ELF passed the 38-tensor Spike
check before launch. [The result checker](scripts/check_cvw_resnet18.py)
keeps any reset-to-now progress separate from complete inference cycles.
VCS printed the inference-begin marker at 13:22:39. Its first sample at
13:37:09 reported **9,999,977 cycles** and **8,871,446 retired
instructions** since reset. The sample establishes that RTL is advancing,
not that the model finished or that its outputs have been validated in RTL.

X2 was still running at the **two-hour checkpoint** (observed at 15:20:08).
The latest progress sample by then was from 15:08:21: **59,999,977 cycles**
and **51,595,881 retired instructions** since reset. As planned, X1, B0,
and B1 were not started. X2 remained the only trial until its stop deadline.

The supervisor **stopped X2 at 16:20:06**, exactly **10,800 seconds** after
launch (timeout exit status **124**). The last emitted sample, at 16:12:25,
was **99,999,977 cycles** and **85,772,746 retired instructions** since
reset. That is a progress checkpoint, not a counter snapshot at termination.
Its sampled PC, `0x80002080`, lies in `conv2d_custom`. No complete inference
timing record or RTL tensor-validation result was emitted. Therefore,
**full-model RTL latency, CPI, speedup, and speedup/area remain unavailable**.
The [bounded trial record](results/tables/full_model_vcs/x2_trial.csv) leaves
completion metrics blank. The local raw evidence archive is
`build/cvw-full-model-x2-final.tar.gz` (VCS log, timestamps, and firmware
manifest). The previously completed Spike and checked RTL-kernel results
below do not fill in those missing end-to-end measurements.

### Available performance versus area and clock limits

For the already completed RTL cases, the normalized **speedup/area** is
`(B0 cycles / variant cycles) / (variant core cell area / baseline core cell area)`.
This compares throughput per unit area at a common clock. The baseline is
1.000×. Use the [matched whole-core areas](results/tables/fully_connected/whole_core_sram.csv)
and the latest fixed-cache [convolution](results/tables/fully_connected/conv_vcs.csv)
and [FC](results/tables/fully_connected/fc_vcs.csv) cycle results. Do not
combine Spike retirement with area and label it full-model performance.

| Prepacked build | Whole-core area ratio vs. B0 | Convolution speedup | Convolution speedup/area | FC speedup | FC speedup/area |
|---|---:|---:|---:|---:|---:|
| X1 | 1.001495 | 9.109× | 9.095× | 6.741× | 6.731× |
| X2 | 1.008670 | 9.575× | 9.493× | 7.135× | 7.074× |

The [setup/hold sweep](results/tables/fully_connected/whole_core_timing.csv)
provides the **fastest passing tested clocks**, not a post-route or silicon
Fmax: **85.106 MHz** (B0/B1, 11.75 ns), **86.957 MHz** (X1, 11.50 ns), and
**83.333 MHz** (X2, 12.00 ns). These are discrete pre-layout STA points
on fixed netlists, at SAED32 RVT TT, 1.05 V and 25 °C. All three meet setup
and hold at the common 16 ns reporting period. None meets the 5 ns target.

### Evidence that motivated the architecture experiments

These were proposals from the options in the
[project specification](rv64imc_quantized_nn_term_project.md#7-architecture-extensions),
based on the previous X2 build. The first two are now implemented and
evaluated above; the third remains a follow-up. Keep cache capacity,
memory system, clock methodology, and firmware inputs matched.

1. **Hardware loops.** Start here. With the weights prepacked, the nine-
   instruction convolution inner loop still executes one branch per packed
   MAC: **73,728** iterations on the checked tile. Whole-tile Spike X2 has
   **93,553** branch/jump instructions in that build; the checked FC X2
   has **81,047**, with **64,000** packed MACs. Joining the full-model
   prepacked X2 Spike histogram to its disassembly confirms one executed
   `bltu` backedge per MAC in both hot loops: **226,394,112** convolution
   backedges plus **64,000** FC backedges, or **79.6%** of full-model
   branch/jump retirements. Loop-end control and counter updates therefore
   remain a meaningful fraction of issued work. Measure
   eliminated branches and counter operations, loop setup cost, kernel
   cycles, and predictor events. Hardware loops do not eliminate address
   updates that are still needed to address data.
2. **Next-line or stride prefetching into the existing D-cache.** Prepacked
   kernels stream aligned weight words, but even after removing byte-wise
   loads the prepacked X2 convolution incurs **9,848 misses and 100,649
   D-cache stall cycles**; the FC layer incurs **8,302 misses and 83,182
   D-cache stall cycles**. These stalls are each about **10%** of their
   respective whole-test cycles. Start with a low-priority demand-safe
   next-line/stride request and keep both caches at 16 KiB. Compare useful
   and late prefetches, covered misses, extra traffic, eviction/pollution,
   and cycle savings. Do not assume every miss is avoidable.
3. **Fused load + MAC only after the simpler experiments.** Even with
   prepacking, X2 records **75,913** convolution and **67,003** FC load-stall
   events. One candidate is to feed a streamed packed weight directly to
   the MAC, but the ISA must specify effects on faults and replay and the
   implementation must preserve the existing register file. Check missed
   cycles, accumulator dependencies, and critical path before committing
   to it. The counters overlap, so they are motivation, not the predicted
   cycle saving. A conventional post-increment load also creates a second
   register result (base update); do not add a write port to implement it.

The existing data do not rank W8A16, cache banking, nonblocking cache, or
dual issue as the first experiments. We have neither an accuracy study
justifying wider activations nor measured bank conflicts or exploitable
hit-under-miss rates. More issue slots do not by themselves solve the MAC's
operand-read and load-use dependencies.

## Fully connected on the two-read `xqmac8` design

The frozen model has one fully connected layer (operator 36): **512 inputs,
1,000 INT8 logits, 512,000 logical MACs**. B0/B1 keep the original scalar
kernel. X1 packs the activation vector once into existing scratch and uses
`xqmac8` for each group of eight; X2 additionally uses `xqrequant8` wherever
representable. The optional offline exporter packs each output row of the
FC weight matrix (OI) just like each output row of convolution weights
(OHWI). It leaves the original weights available for tails and preserves
bias, zero-point correction, and the scalar requantization fallback.

Both runtime-packed and offline-packed X1/X2, plus B0/B1, matched all **38**
LiteRT tensors in full-model Spike runs. The isolated FC executable also
matched every logit. Its whole-ELF Spike counts include startup, measurement
and reference checking, so compare matched rows rather than treating them
as function-self counts.

| FC build | Spike instructions | Loads | `xqmac8` | `xqrequant8` |
|---|---:|---:|---:|---:|
| B0 or B1 | 5,250,003 | 1,036,167 | 0 | 0 |
| X1 runtime | 2,440,003 | 588,681 | 64,000 | 0 |
| X2 runtime | 2,395,003 | 588,681 | 64,000 | 1,000 |
| X1 prepacked | 715,003 | 141,685 | 64,000 | 0 |
| X2 prepacked | 670,003 | 141,685 | 64,000 | 1,000 |

Prepacked X2 uses **7.84× fewer instructions** than the scalar FC build and
**3.57× fewer** than runtime-packed X2. The added FC MACs bring the full-model
total to **226,458,112** custom MAC instructions in each X1/X2 build; X2
requantization remains at **2,384,360** (the earlier X2 path already used it
for eligible FC outputs). Full-model prepacked X1 and X2 now retire
**2,499,089,995** and **2,394,264,995** instructions, respectively. See the
[FC tile histogram](results/tables/fully_connected/fc_spike.csv),
[full-model table](results/tables/fully_connected/full_model.csv),
[operator self counts](results/tables/fully_connected/operators.csv), and
[image sizes](results/tables/fully_connected/firmware_size.csv).

### Fully connected RTL cycles

All six VCS runs matched the **1,000 reference logits**, with the same
16 KiB caches and 16 ns testbench clock. The measured window includes
input packing, reduction, and requantization, but excludes output checking.

| FC build | Kernel cycles | Retired instructions | CPI | Cycle speedup vs. B0 |
|---|---:|---:|---:|---:|
| B0 or B1 | 5,853,537 | 5,240,126 | 1.1171 | 1.000× |
| X1 runtime | 2,588,288 | 2,430,375 | 1.0650 | 2.262× |
| X2 runtime | 2,606,379 | 2,384,323 | 1.0931 | 2.246× |
| X1 prepacked | 868,296 | 706,395 | 1.2292 | 6.741× |
| X2 prepacked | 820,409 | 660,343 | 1.2424 | 7.135× |

Offline packing makes X2 **3.177× faster** than its runtime-packed control.
Adding requantization to prepacked X1 saves **47,887 cycles** and **46,052
instructions** per complete FC operation (47.887 cycles and 46.052
instructions per logit). In the runtime-packed pair, X2 instead takes
slightly more cycles despite retiring fewer instructions. These are FC
kernel results, not an end-to-end inference speedup: FC accounts for about
**0.028%** of the model's logical MACs.

### Whole-core SRAM and detailed timing

The FC change is firmware-only. These measurements reuse the same three
fixed-16-KiB cached-core DDCs and SAED32 RVT TT 1.05 V, 25 °C libraries,
not a new cache configuration or new netlist. Each has **512 data SRAMs
(64×8)** and **16 tag SRAMs (64×32)**: 32 KiB of data capacity and 4 KiB of
physical tag capacity, together **2,444,217.046875 µm²** of correctly linked
SRAM cell area. It is included in the whole-core area in the
[SRAM table](results/tables/fully_connected/whole_core_sram.csv).

| Core | Worst setup arrival (ns) | Setup required at 16 ns (ns) | Setup slack at 16 ns (ns) | Worst hold slack (ns) | Fastest passing tested period (ns) |
|---|---:|---:|---:|---:|---:|
| Baseline | 11.508417 | 15.968184 | +4.459767 | +0.012952 | 11.75 |
| X1 | 11.328398 | 15.969377 | +4.640979 | +0.012952 | 11.50 |
| X2 | 11.906035 | 15.969357 | +4.063321 | +0.012952 | 12.00 |

The longest setup path in each core goes from a fetch-PC register to an
I-cache way-valid register. The shortest reported hold path reaches a
cache data SRAM from the fetch buffer. The [timing sweep](results/tables/fully_connected/whole_core_timing.csv)
records endpoints, arrival, required time, and slack for both path types
at each tested period. These are pre-layout, ideal-clock STA results for
the **same mapped netlists**, not post-route or silicon Fmax. The fastest
passing periods are discrete sweep points, not exact closure boundaries.

### Workload-based whole-core power

Each of the six FC and four convolution runs matched every LiteRT output.
The table shows Design Compiler power estimates from the matching VCS
sample at **16 ns (62.5 MHz), 1.05 V and 25 °C**. All runs use the same
16 KiB I-cache and 16 KiB D-cache. The RTL sample includes the SAED32 SRAM
models; activity is applied to the corresponding mapped core, not the
SoC or off-core memory. Total is the vendor-reported value; separately
rounded components may not add up exactly.

| Workload/build | Internal (mW) | Net switching (mW) | Leakage (mW) | Total (mW) |
|---|---:|---:|---:|---:|
| FC B0 or B1 | 34.0 | 1.24 | 163 | 198 |
| FC X1 runtime | 33.8 | 0.942 | 162 | 197 |
| FC X2 runtime | 35.0 | 1.09 | 166 | 202 |
| FC X1 prepacked | 34.6 | 1.00 | 162 | 198 |
| FC X2 prepacked | 35.5 | 1.09 | 166 | 202 |
| Conv B0 | 35.0 | 1.04 | 163 | 199 |
| Conv B1 | 37.4 | 1.27 | 164 | 203 |
| Conv X1 prepacked | 34.7 | 0.856 | 162 | 198 |
| Conv X2 prepacked | 36.0 | 0.965 | 166 | 203 |

The [power table](results/tables/fully_connected/whole_core_power.csv)
includes the separate B0/B1 FC rows, dynamic power, sampled-window energy,
and annotation coverage for all ten runs. In every run, all **14,496 SRAM
macro pins** were directly annotated. At whole-core scope, **8.24–8.34%**
of mapped nets were directly annotated, **86.87–87.00%** received propagated
activity, and **4.76–4.79%** used default activity. Design Compiler warned
about unannotated sequential outputs. This is **sampled, activity-based
pre-layout power**, not a gate-level glitch measurement or silicon power.
The sampled energy is for the 131,072 ns activity window only; it is not
whole-kernel or end-to-end energy. FC prepacked X2 had roughly the same
sampled power as runtime X2 at the report's precision, even though its
complete FC operation used substantially fewer cycles.

Detailed checked results are in the [FC VCS table](results/tables/fully_connected/fc_vcs.csv)
and [convolution VCS table](results/tables/fully_connected/conv_vcs.csv),
including retired instructions, CPI, per-output metrics and HPM counts.
The workstation run is `~/xqmac8-fc-ppa.bJLiro/`. Local raw archives:
`build/fc-eval/timing-clean.tar.gz` (setup/hold sweep) and
`build/fc-eval/checked-power.tar.gz` (VCS logs, SAIF hashes, and power and
annotation reports).

### Reproduce the FC and activity tests

Keep the validator, benchmark results, waveform files, and power reports
in a separate run directory. Set `RESNET18_PREPACK_WEIGHTS=0` and `=1`
for the matched Spike runs as below. In the X1/X2 full-model histograms,
the expected packed-MAC count includes both convolution and FC.

For the standalone FC firmware, use `CVW_TILE_FC=1 CVW_TILE_POWER=1`
with [the tile builder](scripts/build_cvw_conv_tile.sh), set the normal
runtime/prepacked flag, and use `--x2` for the X2 ELF. Use the same
builder without `CVW_TILE_FC=1` for convolution power. The activity build
also emits the checked kernel entry/exit marker addresses. Compile the
fixed 16 KiB SRAM-backed RTL in VCS 2022.06 with HPM counters, the
[activity probe](tests/rtl/cvw_activity_probe.svh) and split-fetch probe,
the SAED32 SRAM functional models, and VCD debug access. The testbench
clock for activity runs is **16 ns** (8 ns per half-period).

Run [the harness](scripts/run_prepacking_vcs.py) with `--fc --activity`
for FC and `--activity --timeout 5400` for convolution. The timeout is host
wall time, not simulated core time; the scalar SRAM-model run is the longest.
The harness checks output agreement and
keeps the full kernel cycle count separate from the sampled activity. The
probe skips **4,096 cycles** after the kernel marker and records **8,192
cycles** (131,072 ns). The converter reads the VCD timescale and verifies
the resulting SAIF duration. Apply the sample to its matching mapped
netlist with [report_cvw_ppa.tcl](scripts/report_cvw_ppa.tcl) using
`CORE_DDC`, `SAED32`, and `CORE_SAIF`. Without `CORE_SAIF`, that script
reproduces the detailed setup/hold sweep instead.

## Earlier convolution-only prepacking study

This experiment predates the packed FC implementation above. It keeps the
RV64IMC workload, weights, input, ISA, and
quantization behavior fixed. Only X1 and X2 change: the LiteRT exporter
emits aligned `uint64_t` words for complete groups of eight convolution
weights. The kernel loads those words directly; it still packs the
activation patch at runtime and uses the original signed bytes for scalar
tails. The first convolution's reduction length is 147: 18 full groups and
three scalar elements. B0, B1, fully connected and synthetic GEMM are
unchanged. The controls pack weights at runtime. RTL measurements use the
[two-read MAC](docs/xqmac8_cvw_integration_2stage.md), not the historical
third-read-port design in the original report.

### Correctness and ISA results

Fresh Spike runs matched all **38** reference tensors in each of B0/B1,
runtime X1/X2, and prepacked X1/X2. Both layouts execute **226,394,112**
packed MACs per inference, and both X2 versions execute **2,384,360** custom
requantizations. The firmware ELF attributes are `rv64i2p0_m2p0_c2p0`;
there is no floating-point extension dependency. The independent packing
test covers signed lanes, separate channel rows, short reductions, and the
147-element tail. The directed/random ISA run passed 67 MAC and 73
requantization cases; the two-read RTL integration separately passed 1,027
MAC and 1,042 requantization vectors.

| Build | Full-model instructions | MAC / instruction | Loads + stores / MAC | Custom fraction | `.text` bytes |
|---|---:|---:|---:|---:|---:|
| B0 | 25,846,764,995 | 0.070186 | 1.991099 | 0% | 9,148 |
| B1 | 8,986,624,995 | 0.201864 | 2.022575 | 0% | 11,204 |
| X1 runtime | 8,608,859,995 | 0.210722 | 1.156745 | 2.6298% | 11,406 |
| X2 runtime | 8,504,029,995 | 0.213319 | 1.156745 | 2.6902% | 11,496 |
| X1 prepacked | 2,503,624,995 | 0.724579 | 0.281824 | 9.0427% | 11,546 |
| X2 prepacked | 2,398,799,995 | 0.756242 | 0.281824 | 9.5372% | 11,636 |

Prepacking reduces full-model retirement by **70.92% in X1** and
**71.79% in X2**, each versus its own runtime-packed build. The prepacked
X1→X2 step removes another 104,825,000 instructions (**4.19%**). The
[full-model table](results/tables/prepacking/full_model.csv) retains the
exact load/store, integer ALU/other, multiply, branch/jump, custom opcode,
and instructions/output counts. Whole-ELF retirement is not a cycle count.

The [two-operator results](results/tables/prepacking/operators.csv) report
convolution and fully connected function-self instruction counts. Convolution
falls from 8,347,508,463 to 2,242,277,098 instructions in X1/X2 (**73.14%**);
fully connected remains at 5,156,055. Function-self counts exclude called
requantization helpers, which is why X1/X2 differ in the whole-ELF totals but
not the convolution rows. The unchanged [synthetic GEMM](results/tables/prepacking/synthetic.csv)
retires 62,003 / 54,053 / 39,537 instructions in B0/X1/X2. That microbenchmark
does not reach the 2× instruction-target option and is not affected by
ResNet-18 convolution prepacking.

### Hot loop, layout, and firmware size

On the [reference-checked Spike tile](results/tables/prepacking/tile_spike.csv),
prepacked X1/X2 retain 73,728 packed MACs each and X2 still executes 1,024
custom requantizations. At the dynamically hot X2 MAC, disassembly shows two
`ld`s (one weight word and one packed activation), no byte-wise weight
assembly, and one packed MAC. The hot loop is 9 instructions instead of 36.
Whole-tile loads drop from 684,400 to 167,191, while X2 integer/other
instructions drop from 1,927,864 to 455,231. Fewer load *instructions* do not
mean fewer logical weight bytes or proportionally fewer cache fills.

Default-layout X2 retires 77,003 split-line instructions in the runtime
build versus 4,125 with prepacking. To expose this placement effect, the
secondary comparison builds **both** layouts with `-falign-loops=64`. This
aligns loop entries, not every instruction: aligned runtime X2 still has
75,927 such retirements versus 4,440 with prepacking. Report these separately
from the hardware split-fetch stall probe, which is a whole-test event count.

The [ELF size table](results/tables/prepacking/firmware_size.csv) separates
`.text`, `.rodata`, and file bytes in `PT_LOAD` segments (excluding zero-fill
BSS). X2 grows by only **140 text bytes**, but `.rodata` grows by
**11,167,608 bytes**: the first implementation retains byte weights for
fallback and tails. The loadable X2 image grows from **11,933,536 to
23,101,288 bytes** (**93.58%**). The small RTL fixture links only the packed
weights for operator 5; it does not measure whole-model residency effects.

### CV-Wally cycle results and bottlenecks

Synopsys VCS 2022.06 on `ws41` ran the convolution tile on the two-read
core. All ten matched 16 KiB runs passed all **1,024** LiteRT output bytes. The
kernel window includes patch setup, packing, the convolution, and
requantization, but not validation. HPM and split-fetch events cover the
whole test and may overlap. The [RTL table](results/tables/prepacking/cvw_tile.csv)
records exact counters, cycles/output, instructions/output, and ELF hashes.
Use only its `dcache_kib=16` rows for comparisons.

| Build, 16 KiB D-cache | Kernel cycles | Retired instructions | CPI | Cycle speedup vs. B0 |
|---|---:|---:|---:|---:|
| B0 | 9,285,493 | 8,557,180 | 1.085 | 1.000× |
| B1 | 3,182,461 | 2,920,089 | 1.090 | 2.918× |
| X1 runtime | 3,005,869 | 2,819,538 | 1.066 | 3.089× |
| X2 runtime | 3,034,264 | 2,772,504 | 1.094 | 3.060× |
| X1 prepacked | 1,018,263 | 831,694 | 1.224 | 9.119× |
| X2 prepacked | 971,626 | 784,660 | 1.238 | 9.557× |

Prepacking speeds up X1 by **2.952×** and X2 by **3.123×** relative to its
own runtime-packed build. With the same 64-byte loop-alignment switch on
both sides, the corresponding speedups are **2.977×** and **3.086×**.
The alignment control changes the size and placement of the loops, so it
does not make split-fetch behavior identical. But the speedup persists in
both comparisons, and the instruction profile independently shows that
weight packing work disappeared.

In the prepacked pair, adding requantization reduces instructions/output
from **812.20 to 766.27** and cycles/output from **994.40 to 948.85**
(**1.048×** faster in cycles). In the runtime pair, X2 still retires fewer
instructions but takes more cycles: whole-test split-fetch stalls increase
from **2,439 to 77,004**, versus **2,214 to 4,160** in the prepacked pair.
The runtime X1/X2 ELFs are byte-identical to the historical three-port
experiment. Each now takes exactly **73,728** more cycles at unchanged
kernel retirement, consistent with one decode hold for each packed MAC
on this tile. This is an observed difference for the two hardware
implementations, not a fixed latency guarantee for arbitrary dependencies.

The post-packing bottlenecks are:

1. **Remaining integer work.** In the prepacked X2 tile's Spike profile,
   **455,231** instructions (57.3%) are integer ALU/other: patch gathering,
   indexing, loop control support, and output processing still surround
   the MAC. Packing activation patches is still input-dependent.
2. **D-cache capacity.** X2's accesses fall from **688,458 to 171,141**,
   but misses barely change (**9,858 to 9,848**) and the 16 KiB build
   still reports **100,649** D-cache stall cycles. Removing byte-load
   instructions does not remove the tile's weight working set.
3. **Load-use dependencies.** The whole-test load-stall event rises from
   **2,184 to 75,913** in X2. The shorter loop feeds freshly loaded packed
   operands directly to the MAC; the two-read hold can overlap an existing
   source interlock. Do not sum these events into a cycle breakdown.

The **≥2× kernel-level cycle target is met at fixed cache capacity**.
Full-model Spike retirement is measured, but full-model hardware latency
and end-to-end speedup are not.

### Whole-core area, SRAM and timing already measured

The [matched synthesis results](results/tables/prepacking/synthesis.csv)
use Synopsys Design Compiler X-2025.06 on `ws41`, SAED32 RVT TT at
1.05 V and 25 °C, a common 5 ns target and low mapping effort. All three
16 KiB cached-core runs finished in about 80–82 minutes each. They use the
unchanged upstream register file and identical SRAM adapters. Each mapped
core has **512 `SRAM1RW64x8` data macros** (32 KiB physical data capacity,
16 KiB per cache) and **16 `SRAM1RW64x32` tag macros** (4 KiB physical tag
capacity, including unused bits). Combined SRAM cell area is
**2,444,217.046875 µm²** in each build and is already included in the total.
This is instantiated SRAM capacity, not runtime occupancy or firmware size.
B0 and B1 run on the same baseline hardware;
runtime packing and prepacking likewise run on the same X1 or X2 hardware.

| Hardware | Cell area (µm²) | Area overhead | Critical path (ns) | Setup WNS at 5 ns (ns) |
|---|---:|---:|---:|---:|
| Baseline | 3,671,771 | — | 11.51 | −6.54 |
| X1 | 3,677,261 | +0.15% | 11.33 | −6.36 |
| X2 | 3,703,605 | +0.87% | 11.91 | −6.94 |

None met the 5 ns target. All three worst setup paths went from a fetch-PC
register to an I-cache way-valid register, not through the custom MAC or
requantizer. The synthesis CSV records the exact startpoint and endpoint
for each run; the archived `timing.rpt` files preserve the tool-reported
arrival time, required time, slack, and increments along the path. These
are ideal-clock, pre-layout estimates, not measured silicon timing or a
demonstrated operating frequency. The timing check
used an assumed fanout of 1,000 for three high-fanout nets, flagged one
unconstrained input delay (reset is excluded from the I/O delay constraint),
and did not report unconstrained endpoints. At a *common clock*, dividing
prepacked tile cycle speedup by the area ratio gives **9.105×** for X1 and
**9.475×** for X2 versus B0; these are not frequency-adjusted speedups.

### Power and detailed timing were not part of this earlier study

The [current whole-core power and timing results](#fully-connected-on-the-two-read-xqmac8-design)
complete the fixed-cache follow-up. The points below describe what was
not measured in this earlier convolution-only run.

- **Power:** Capture switching activity for the same reference-checked
  convolution and measurement window on each fixed-cache build. Annotate
  the mapped core, including SRAMs, and report annotation coverage,
  voltage, clock, internal and switching power, leakage, and total power.
  Compare at a common clock that all designs meet. Report energy per tile
  from the measured window if activity and duration are both available.
  No workload-based power or energy measurement has been completed;
  the existing results are **area and timing**, not complete PPA.
- **Detailed timing:** Report the whole-core setup and hold paths with
  endpoints, arrival and required times, slack, clock assumptions, and
  PVT. To report an estimated maximum clock, sweep clock constraints under
  the same mapping and timing methodology and record the fastest passing
  constraint for each variant. Do not treat the 5 ns target or the inverse
  of the listed critical-path delay as a verified Fmax. Label all results
  as pre-layout unless a physical implementation is evaluated.

### Reproduce the prepacking comparison

Use the pinned model and patched Spike setup already described below. The
export option adds the packed header without changing the normal graph,
bias, weight, or quantization outputs:

```bash
.venv/bin/python scripts/export_litert_model.py \
    --model model/source/resnet18/resnet18_int8_channelwise.tflite \
    --out-dir model/exported/resnet18 --prepack-weights

export SPIKE_BIN=/absolute/path/to/pinned/custom/spike
for layout in runtime prepacked; do
    export RESNET18_BUILD_DIR="build/prepack-eval/$layout/firmware"
    export RESNET18_RESULTS_DIR="build/prepack-eval/$layout"
    if [[ $layout == runtime ]]; then
        export RESNET18_PREPACK_WEIGHTS=0
        modes=(b0 b1 x1 x2)
    else
        export RESNET18_PREPACK_WEIGHTS=1
        modes=(x1 x2)
    fi
    for mode in "${modes[@]}"; do
        bash scripts/validate_resnet18_b0_spike.sh "$mode" || exit
    done
    bash scripts/run_resnet18_benchmarks_selective.sh "${modes[@]}" || exit
done
```

For each tile pair, build with [the tile builder](scripts/build_cvw_conv_tile.sh)
both with and without `RESNET18_PREPACK_WEIGHTS=1`; use `--x2` for X2 and
`CVW_TILE_ALIGN_LOOPS=1` on **both** members of the alignment experiment.
The builder gives each archive a distinct name. Extract and verify each
bundle's manifest. Run Spike `-g` with the same tile ELF, save the exit code,
and pass the histogram, disassembly and status file to
[the tile histogram analyzer](scripts/analyze_cvw_tile_histogram.py).

For RTL, use the pinned [two-read hardware build](docs/xqmac8_cvw_integration_2stage.md),
enable `PrintHPMCounters=1` in all four simulators, and include
[the split-fetch probe](tests/rtl/cvw_fetch_spill_probe.svh) once in the
testbench. Build `sim-off`, `sim-on`, and `sim-both` with the **same 16 KiB
cache configuration**. Extract the firmware into
`runtime`, `prepacked`, `runtime-aligned`, and `prepacked-aligned`, with
`-x2` appended to the X2 firmware directories. The current
[RTL harness](scripts/run_prepacking_vcs.py) no longer has a larger-cache
case. Neither Spike's instruction counts nor simulator host CPU time
substitutes for measured RTL cycles. The same build options on current code
also enable packed FC in X1/X2; the earlier full-model totals are retained
as historical measurements, not expected output for the current software.

For area and timing, install the SAED32 cache adapters with
[configure_cvw_final.py](scripts/configure_cvw_final.py) in a separate
pinned synthesis checkout with the same two-read IEU. Run
[synth_cvw_final.tcl](scripts/synth_cvw_final.tcl) in separate output
directories with `CORE_VARIANT=baseline`, `x1`, or `x2`, holding
`CORE_CONFIG=rv64imc_nn`, `CLOCK_NS=5.0`, `SAED32_CACHE=1`, and
`SYNTH_EFFORT=low` fixed. Require a successful completion marker, resolved
SAED32 library references, and final area, timing, and QoR reports. The
archived runtime on `ws41` exceeded a 70-minute timeout for all variants.

The checked raw evidence is archived locally under `build/prepack-eval/`
as `spike-evidence.tar.gz`, `vcs-evidence.tar.gz`, and
`synthesis-complete.tar.gz`. The workstation run was
`~/xqmac8-prepack.KHMRr9/`.

## Original runtime-packed study (historical)

This section preserves the original record; its cache-capacity experiment
is not part of the fixed-cache methodology or a result to reproduce.

## Workload and environment

The workload is the frozen W8A8 ResNet-18 graph: 37 operators,
1,814,073,344 logical MACs, and 1,000 final output elements. All modes use
identical weights, quantization parameters, and deterministic input seed
`20261104`. Model identity and operator inventory are recorded in
[model provenance](model/source/resnet18/model_metadata.json) and
[graph report](model/source/resnet18/graph_report.json).

Measurements use Python 3.10.12, RISC-V GCC 10.2.0, and custom Spike revision
`a80897fc5b7b6c491019b58145338e1678a30366`.
[Host requirements](model/source/resnet18/host_requirements.txt) record the
resolved Python environment. The target uses RV64IMC, LP64, `-O3`,
freestanding compilation, and no floating-point/vector extensions.

B0 is scalar. B1 adds software-only convolution optimization. X1 replaces
the shared reduction with packed MACs. X2 adds custom requantization where
representable. Fully connected MACs and convolution tails remain scalar.
[DESIGN.md](DESIGN.md) defines the instruction and quantization contracts.

## Methodology

Correctness validation and profiling are separate gates. All four model modes
passed comparison of available nonconstant tensors with the preserved host
LiteRT reference. Instruction tests passed 67 MAC and 73 requant cases;
synthetic X1/X2 matched Python-generated output bytes. The parser/runner
regression suite contains 19 tests.

Complete-model measurements use Spike PC histograms (`-g`) matched to the
same ELF's disassembly. Custom encodings are decoded from raw words.
[analyze_histogram.py](scripts/analyze_histogram.py) uses explicit alias-aware
categories: loads, stores, multiply, branch/jump, custom, and residual
`integer` instructions. Categories are mutually exclusive; `integer`
also includes remaining decoded operations such as CSR access and nops.

| Scope | Included execution | Limitation |
|---|---|---|
| `elf_text` | Executed ELF PCs, including input setup, inference, checksum, and termination | Not a temporal slice between benchmark labels; reset ROM is excluded |
| `function_self` | PCs within the named function and compiler clones | Excludes called helpers; not inclusive operator latency/cost |
| `kernel_window` | Synthetic trace from `benchmark_start` to, but not including, `benchmark_end` | Excludes verification, checksum, and HTIF exit |

Memory instructions are loads plus stores, not transferred bytes or cache
misses. MAC/instruction divides logical MACs by instructions in the stated
scope. Whole-model instructions/output uses the 1,000 final logits, not the
number of intermediate activations. Static code size is the entire ELF's
`.text`, including linked functions that may not execute.

## Complete-model results

Source: [resnet18_summary.csv](results/tables/resnet18_summary.csv).

| Mode | Dynamic instructions | MAC/instruction | Reduction vs B0 | `.text` bytes |
|---|---:|---:|---:|---:|
| B0 | 25,846,764,995 | 0.070186 | 0.0000% | 9,148 |
| B1 | 8,986,624,995 | 0.201864 | 65.2311% | 11,204 |
| X1 | 8,608,859,995 | 0.210722 | 66.6927% | 11,406 |
| X2 | 8,504,029,995 | 0.213319 | 67.0983% | 11,496 |

### Instruction mix and utilization

| Mode | Loads | Stores | Integer | Multiply | Branch/jump | `xqmac8` | `xqrequant8` |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 3,591,784,764 | 20,214,736 | 18,131,427,219 | 1,828,001,559 | 2,275,336,717 | 0 | 0 |
| B1 | 3,660,116,121 | 8,983,515 | 3,189,007,102 | 1,821,459,845 | 307,058,412 | 0 | 0 |
| X1 | 2,087,534,597 | 10,884,945 | 5,964,818,272 | 10,306,949 | 308,921,120 | 226,394,112 | 0 |
| X2 | 2,087,534,597 | 10,884,945 | 5,888,677,853 | 5,538,229 | 282,615,899 | 226,394,112 | 2,384,360 |

| Mode | Load/store instructions per MAC | Custom instructions / total |
|---|---:|---:|
| B0 | 1.991099 | 0.0000% |
| B1 | 2.022575 | 0.0000% |
| X1 | 1.156745 | 2.6298% |
| X2 | 1.156745 | 2.6902% |

B0/B1 execute no custom instructions, although their ELFs contain unused
custom GEMM functions. X1/X2 execute exactly
`sum(conv_output_elements * floor(K/8)) = 226,394,112` packed MACs.
This is not the entire model's MAC count divided by eight: tails and the
fully connected reduction remain scalar.

### Major operators

Sources: [B0](results/tables/resnet18_b0.csv),
[B1](results/tables/resnet18_b1.csv), [X1](results/tables/resnet18_x1.csv),
and [X2](results/tables/resnet18_x2.csv). All rows use `function_self`.

| Mode | Convolution self instructions | Fully connected self instructions |
|---|---:|---:|
| B0 | 25,585,775,139 | 5,156,055 |
| B1 | 8,725,276,617 | 5,156,055 |
| X1 | 8,347,508,463 | 5,156,055 |
| X2 | 8,347,508,463 | 5,156,055 |

Convolution accounts for 1,813,561,344 logical MACs and 2,483,712 outputs;
the fully connected layer accounts for 512,000 MACs and 1,000 outputs.
X1/X2 self counts are identical because requantization executes in called
helpers outside the measured function ranges. Their whole-program totals
capture that difference. These rows aggregate all calls to each function;
they do not provide individual-layer inclusive profiles.

## Incremental effects and bottlenecks

B0 → B1 reduces instructions by 65.2311% through patch reuse, hoisted
corrections, and unrolled scalar reduction. B1 → X1 saves 377,770,000
instructions (4.2036%); X1 → X2 saves 104,825,000 (1.2177%).
The large software gain must be distinguished from the incremental ISA gain.

The principal measured overheads are:

1. **Runtime packing and address manipulation.** The dominant eight-product
   loop retires 38 instructions in B1 versus 36 in X1 over 226,394,112
   iterations. X1 eliminates 1,811,152,896 scalar multiplies but adds
   2,775,807,836 residual integer instructions. Constructing packed weights
   requires byte loads, shifts, ORs, and indexing. Offline aligned weight
   packing is the primary optimization candidate.
2. **Data movement.** X2 still executes 2,098,419,542 loads/stores, 24.6734%
   of its instruction count, or 1.156745 per MAC. Packed arithmetic alone
   does not eliminate these instructions. This is instruction evidence,
   not a measurement of memory bandwidth or cache stalls.
3. **Control and output processing.** X2 retains 282,615,899 branch/jump
   instructions. Its 2,384,360 custom requantizations save approximately
   43.96 instructions each relative to X1, but affect far fewer events than
   the packed-MAC loop. Eight first-convolution channels require wide scalar
   fallback; scalar tails and other graph operators also remain.

These overheads overlap and are not independent cycle/stall contributions.
Additional packed layouts and loop restructuring require new correctness and
measurement runs.

## Synthetic GEMM

The fixture uses M=8, N=16, K=32: 4,096 logical MACs and 128 checked outputs.
Source: [synthetic summary](results/tables/synthetic/summary.csv).

| Mode | Kernel instructions | Instructions/output | MAC/instruction | `xqmac8` | `xqrequant8` |
|---|---:|---:|---:|---:|---:|
| B0 | 62,003 | 484.3984 | 0.066061 | 0 | 0 |
| X1 | 54,053 | 422.2891 | 0.075777 | 512 | 0 |
| X2 | 39,537 | 308.8828 | 0.103599 | 512 | 128 |

All modes have 3,332 bytes of linked `.text`. Results use the exported JSON
input and `kernel_window` scope. [Legacy tables](results/tables/synthetic/legacy/)
use a different input and an inclusive end marker; they are not comparable
as a kernel-optimization experiment.

## Reproduction and evidence

[README.md](README.md) provides dependency, model, validation, and benchmark
commands. Profiling commands require an explicit custom Spike executable:

~~~sh
# Specify the custom Spike executable.
SPIKE_BIN="/absolute/path/to/riscv-isa-sim/build/spike" ./scripts/run_resnet18_benchmarks.sh
SPIKE_BIN="/absolute/path/to/riscv-isa-sim/build/spike" ./scripts/run_synthetic_benchmarks.sh
~~~

Model runs retain histogram/disassembly pairs and per-mode manifests;
synthetic runs retain trace/disassembly pairs and manifests. Selected results
are staged and published only after all selected runs pass. Build-only model
runs preserve measured artifacts. New raw files are ignored by Git and need
a submission archive if required as evidence. The
[Spike build guide](src/isa/spike_custom_instruction.md) records the upstream
base, the tested executable's provenance, and the registration patch.

## Performance targets and limits

ISA coverage includes a microbenchmark, convolution and fully connected
operators, and complete inference. The synthetic B0-to-X2 instruction
ratio is about 1.57, fully connected self counts are unchanged, and the
3.04× whole-program instruction reduction does not establish end-to-end
speedup. The [final CV-Wally evaluation](docs/report_final.md#5-rtl-performance-and-bottlenecks)
meets the separate ≥2× kernel-cycle target on a reference-checked
convolution tile. The final report distinguishes the software gain,
incremental ISA changes, and architectural cache-capacity experiment.

Validation establishes agreement for the recorded deterministic fixture,
not ImageNet accuracy or exhaustive input equivalence. Spike provides no
cycle, CPI, cache-miss, energy, Fmax, area, or PPA results. Those require
CV-Wally or another suitable hardware evaluation.
