# Quantized Neural-Network Acceleration on RV64IMC

Bare-metal W8A8 ResNet-18 inference with two custom RV64 instructions:
`xqmac8` performs eight signed INT8 multiply-accumulates; `xqrequant8`
performs fixed-point scaling, rounding, zero-point addition, and saturation.

Spike profiles complete-model execution. CV-Wally VCS checks and measures
a convolution tile and the complete FC layer. All current RTL performance
and PPA comparisons hold the 16 KiB instruction and data caches fixed.

## Final deliverables

| # | Deliverable | Location |
|---:|---|---|
| 1 | Bare-metal workload source | [ResNet-18 executor](src/benchmarks/resnet18_b0_executor.c), [firmware entry points](src/benchmarks/), and [integer kernels](src/kernels/) |
| 2 | Quantized model or model-conversion scripts | [Frozen model provenance and SHA-256](model/source/resnet18/model_metadata.json), [LiteRT exporter](scripts/export_litert_model.py), and [model preparation commands](#2-verify-the-model-and-generate-the-fixtures) |
| 3 | Spike and custom ISA implementation | [Instruction bodies and Spike integration guide](src/isa/), [registration patch](patches/spike-xq-registration.patch), and [ISA specification](DESIGN.md) |
| 4 | CV-Wally RTL implementation | [Packed MAC patch](patches/cvw-xqmac8.patch), [requantization patch](patches/cvw-xqrequant8.patch), [hardware-loop and prefetch patch](patches/cvw-xqarch.patch), and [RTL modules](src/rtl/) |
| 5 | Verification tests | [Host, Spike, and runner tests](tests/) and [directed RTL tests and probes](tests/rtl/) |
| 6 | Reproducible benchmark scripts | [Experiment runbook](#reproduce-the-experiments) and [benchmark and synthesis entry points](scripts/) |
| 7 | Performance measurements | [Synthetic GEMM](results/tables/synthetic/), [full-model Spike and fixed-cache CV-Wally kernel measurements](results/tables/fully_connected/), and [extension measurements](results/tables/architecture_extensions/) |
| 8 | Architecture design-space analysis | [Bottleneck analysis and measured tradeoffs](EXPERIMENTS.md) and [hardware-loop and prefetch design](docs/architecture_extension_plan.md) |
| 9 | Final presentation | Submitted separately. |
| 10 | Conference-style report | Eight-page IEEE conference paper, submitted separately. |

The presentation and paper are intentionally excluded from Git.

## Reproduction documents

| Task | Documents |
|---|---|
| Prepare and verify model data | [Porting and fixtures](docs/port_model.md), [frozen model provenance](model/source/resnet18/model_metadata.json), [model card](model/source/resnet18/README.md), [host requirements](model/source/resnet18/host_requirements.txt) |
| Build and check custom Spike | [ISA and software contract](DESIGN.md), [Spike integration](src/isa/spike_custom_instruction.md), [synthetic GEMM and instruction tests](docs/synthetic_workflow.md) |
| Verify the current CV-Wally RTL | [Standalone RTL tests](docs/xqmac8_RTL_impl_and_test.md), [operand capture, forwarding, and core tests](docs/xqmac8_cvw_integration_2stage.md) |
| Reproduce CONV, FC, power, and timing | [Fixed-cache VCS and SAED32 reproduction](docs/cvw_final_reproduction.md), [offline prepacking](docs/offline_prepacking_impl.md) |
| Reproduce hardware loops and prefetch | [Architecture extensions and test matrix](docs/architecture_extension_plan.md) |
| Verify published numbers | [Experiment scopes and results](EXPERIMENTS.md), [public evidence index](results/evidence/cvw/README.md), [machine-readable tables](results/tables/) |
| Read the implementation disclosure | [AI usage](AI_USAGE.md) |

## Results

The frozen graph contains 37 operators and 1,814,073,344 logical MACs.
B0, B1, and runtime- and offline-packed X1/X2 all matched the same 38
LiteRT reference tensors in Spike. X1 and X2 use packed MACs for convolution
and FC. X2 also uses custom requantization when parameters are representable.

| Mode and weight layout | Full-model Spike instructions | Reduction vs. B0 | MAC/instruction |
|---|---:|---:|---:|
| B0 | 25,846,764,995 | — | 0.070186 |
| B1 | 8,986,624,995 | 65.23% | 0.201864 |
| X1 runtime | 8,606,044,995 | 66.70% | 0.210791 |
| X2 runtime | 8,501,219,995 | 67.11% | 0.213390 |
| X1 offline | 2,499,089,995 | 90.33% | 0.725894 |
| X2 offline | 2,394,264,995 | 90.74% | 0.757674 |

The [full-model table](results/tables/fully_connected/full_model.csv)
includes instruction mix, custom counts, and code size. These are whole-ELF
counts, excluding the reset ROM, not cycle speedups. The
[synthetic GEMM](results/tables/synthetic/summary.csv) has a separate
kernel scope of 4,096 logical MACs.

In VCS, prepacked X2 is **9.575× faster in cycles** than B0 on the
[CONV tile](results/tables/fully_connected/conv_vcs.csv) and **7.135× faster**
on the [FC layer](results/tables/fully_connected/fc_vcs.csv). Against a
separate matched X2 control, [loops and prefetch together](results/tables/architecture_extensions/vcs.csv)
cut cycles by **24.16%** for CONV and **25.31%** for FC. Area, timing,
clock-adjusted speedup/area, and sampled power are reported in
[EXPERIMENTS.md](EXPERIMENTS.md). No full-model RTL speedup was measured.

## Reproduce the experiments

Run the commands in Bash on Linux or WSL. The cross-build and EDA machines
may be the same. Use Python 3.10, RISC-V GCC 10.2.0
(`riscv64-unknown-elf-*` on `PATH`), Git, Make, a host C/C++ compiler,
and the build dependencies of the pinned Spike revision. The RTL run uses
VCS T-2022.06. Whole-core mapping and power use Design Compiler X-2025.06,
`vcd2saif`, and a licensed SAED32 EDK. Icarus Verilog and Verilator are
used for the optional simulator cross-checks.

Start from a checkout of this project. Keep the shell variables below
throughout the run, and use a new results directory for each repetition.
Use checkout and tool paths without spaces for the upstream VCS runner.
The commands write generated results under `build/`, not over the published
measurements.

### 1. Build the pinned tools

From the project root:

```bash
export PROJECT="$(pwd -P)"
export REPRO="$PROJECT/build/reproduction"
mkdir -p "$REPRO"

python3 -m venv "$PROJECT/.venv"
source "$PROJECT/.venv/bin/activate"
python -m pip install -r "$PROJECT/model/source/resnet18/host_requirements.txt"
riscv64-unknown-elf-gcc --version

export SPIKE_SOURCE="$REPRO/spike-src"
git clone https://github.com/riscv-software-src/riscv-isa-sim.git "$SPIKE_SOURCE"
git -C "$SPIKE_SOURCE" checkout -b resnet18-experiment f2207b5a7dc83a4695b019b8e95080de047a81cc
git -C "$SPIKE_SOURCE" submodule update --init --recursive
git -C "$SPIKE_SOURCE" apply "$PROJECT/patches/spike-xq-registration.patch"
install -m 644 "$PROJECT"/src/isa/{xqmac8,xqrequant8}.h "$SPIKE_SOURCE/riscv/insns/"
mkdir "$SPIKE_SOURCE/build"
(cd "$SPIKE_SOURCE/build" && ../configure && make -j2)
export SPIKE_BIN="$SPIKE_SOURCE/build/spike"
test -x "$SPIKE_BIN"

export WALLY="$REPRO/cvw-upstream"
git clone https://github.com/openhwfoundation/cvw.git "$WALLY"
git -C "$WALLY" checkout --detach c78e9d24a5eb6e825d63a83e1f2e94560d632db1
```

Install Spike's Boost and device-tree dependencies before configuring.
A locally patched Spike checkout may have a different Git hash from the
recorded custom commit. The upstream pin, supplied registration patch and
instruction bodies are the reproducible inputs. Keep `WALLY` unpatched;
the EDA runner will prepare independent copies.

### 2. Verify the model and generate the fixtures

Download only the frozen model binary. The model card and known SHA-256
are already in Git. If a download fails the digest check, do not substitute
another model.

```bash
cd "$PROJECT"
export MODEL="$PROJECT/model/source/resnet18/resnet18_int8_channelwise.tflite"
export REF="$REPRO/litert-reference"
model_sha=8fea1acb62829e120b4953b6fbf0f842e0032909254f51c2d989703b66534683
if [[ ! -f "$MODEL" ]]; then
    curl --fail --location --retry 3 \
        https://huggingface.co/litert-community/resnet18/resolve/main/resnet18_int8_channelwise.tflite \
        -o "$MODEL.download"
    printf '%s  %s\n' "$model_sha" "$MODEL.download" | sha256sum -c - &&
        mv "$MODEL.download" "$MODEL"
fi
printf '%s  %s\n' "$model_sha" "$MODEL" | sha256sum -c -
python scripts/validate_litert_model.py --model "$MODEL" --out-dir "$REF" --seed 20261104
python scripts/export_litert_model.py --model "$MODEL" \
    --out-dir "$PROJECT/model/exported/resnet18" --prepack-weights
```

The checked-in input and reference hashes under
`model/test_vectors/resnet18/` are used by the full-model firmware.
The separately generated `$REF` includes the intermediate bytes needed for
the op-5 convolution tile and op-36 FC layer. Generate it on the cross-build
machine; the resulting firmware bundles contain their own reference data.

### 3. Run the ISA tests and Spike experiments

The unit tests, small GEMM, and model validation are independent checks.
Set the bounded simulator timeout explicitly if the default is insufficient;
do not accept an instruction-capped execution as completed inference.

```bash
cd "$PROJECT"
python -m unittest discover -s tests
mkdir -p "$REPRO/host"
gcc -std=c11 -O3 tests/test_qgemm.c src/kernels/qgemm.c -o "$REPRO/host/test_qgemm"
"$REPRO/host/test_qgemm"

python scripts/export_synthetic_model.py
bash scripts/test_custom_spike.sh --output-root "$REPRO/synthetic"
bash scripts/test_synthetic_qgemm.sh --output-root "$REPRO/synthetic"
bash scripts/run_synthetic_benchmarks.sh --output-root "$REPRO/synthetic"

(
    set -e
    export RESNET18_BUILD_DIR="$REPRO/spike-runtime/firmware"
    export RESNET18_RESULTS_DIR="$REPRO/spike-runtime"
    export RESNET18_PREPACK_WEIGHTS=0 SPIKE_INSTRUCTIONS=0
    for mode in b0 b1 x1 x2; do
        bash scripts/validate_resnet18_b0_spike.sh "$mode"
    done
    bash scripts/run_resnet18_benchmarks_selective.sh b0 b1 x1 x2
)
(
    set -e
    export RESNET18_BUILD_DIR="$REPRO/spike-offline/firmware"
    export RESNET18_RESULTS_DIR="$REPRO/spike-offline"
    export RESNET18_PREPACK_WEIGHTS=1 SPIKE_INSTRUCTIONS=0
    for mode in x1 x2; do
        bash scripts/validate_resnet18_b0_spike.sh "$mode"
    done
    bash scripts/run_resnet18_benchmarks_selective.sh x1 x2
)
```

Require all 38 tensors for each full-model check and all 128 outputs for
synthetic GEMM. Compare the generated full-model summaries under each run's
`tables/` with the [recorded Spike data](results/tables/fully_connected/full_model.csv).
Offline results do not include B0, so compare them against runtime B0 only
when reporting baseline-relative totals. Compare matched layouts to isolate
the ISA change, and record Spike instruction counts separately from RTL
cycles. For the standalone CONV and FC Spike histograms, first build the firmware in Step 4, then run:

```bash
(
    set -e
    for workload in conv fc; do
        layouts=(runtime prepacked)
        source_dir=activity
        if [[ $workload == conv ]]; then
            layouts+=(runtime-aligned prepacked-aligned)
            source_dir=cycles
        fi
        for layout in "${layouts[@]}"; do
            for mode in b0 b1 x1 x2; do
                if [[ $layout != runtime && $mode == b[01] ]]; then continue; fi
                bundle=$layout
                if [[ $mode == x2 ]]; then bundle+=-x2; fi
            elf="$REPRO/cvw-inputs/$source_dir/$workload/$bundle/conv_tile_$mode"
                stem="$REPRO/spike-kernels/$workload/$layout-$mode"
                mkdir -p "$(dirname "$stem")"
                status=0
                timeout 300 "$SPIKE_BIN" --isa=RV64IMC -g "$elf" >"$stem.stdout" 2>"$stem.histogram" || status=$?
                printf '%s\n' "$status" >"$stem.status"
                python scripts/analyze_cvw_tile_histogram.py "$stem.histogram" \
                    "$elf.objdump" "$stem.status" >"$stem.json"
            done
        done
    done
)
```

The FC histograms use the marker-enabled ELFs from the final power study;
using the unmarked FC build changes code placement and split-line counts.
The ELF returns success only after the embedded reference comparison. The
analyzer requires that exit status and matches the PCs against that ELF's
disassembly. Compare its JSON counts and split-line retirements with the
[CONV prepacking](results/tables/prepacking/tile_spike.csv) and
[FC histogram](results/tables/fully_connected/fc_spike.csv) tables.

### 4. Build the checked CV-Wally firmware matrix

On the cross-build machine, with `WALLY` and `REF` from Steps 1–2:

```bash
cd "$PROJECT"
bash scripts/prepare_cvw_reproduction.sh "$REF" "$REPRO/cvw-inputs"
```

The builder emits and verifies manifest-protected bundles for:

| Directory under `cvw-inputs/` | Contents |
|---|---|
| `verify/` | MAC/GEMM, requantization, convolution reference checks and directed loop programs |
| `cycles/{conv,fc}/` | Runtime and offline X1/X2, scalar controls, and the CONV alignment controls |
| `activity/{conv,fc}/` | Marker-enabled versions of the kernel fixtures |
| `arch/{conv,fc}/` | Matched control and loop X2 firmware for the four hardware configurations |
| `arch-activity/{conv,fc}/` | Marker-enabled architecture firmware for sampled power |

For a separate EDA machine, transfer only the bundles and use a checkout
of this project at the same revision there. For example, after setting
`EDA_HOST` to your authorized SSH destination:

```bash
tar -czf "$REPRO/cvw-inputs.tar.gz" -C "$REPRO" cvw-inputs
scp "$REPRO/cvw-inputs.tar.gz" "$EDA_HOST:~/"
```

On that machine, from the corresponding project checkout, set
`PROJECT` and `REPRO` as in Step 1, clone only the pinned CV-Wally
checkout into `$REPRO/cvw-upstream`, and extract the archive with
`tar -xzf "$HOME/cvw-inputs.tar.gz" -C "$REPRO"`. Skip the transfer on a
single machine. The EDA host does not need the TFLite binary, Python ML
packages, or the cross compiler for these prebuilt fixtures.

### 5. Verify the RTL and collect cycles

Load your site's licensed VCS environment on the EDA host and check its
version. Run each phase with the same input and run directories:

```bash
cd "$PROJECT"
command -v vcs
bash scripts/reproduce_cvw.sh verify "$REPRO/cvw-inputs" "$REPRO/cvw-run"
bash scripts/reproduce_cvw.sh cycles "$REPRO/cvw-inputs" "$REPRO/cvw-run"
```

The verification phase checks feature-disabled traps, dependencies and
accumulator stalls, the requantizer vectors, untimed CONV, and loop setup
and cancellation. The cycle phase does not install the stall-injection
monitor. It checks the 1,024-output op-5 CONV tile and the 1,000-output
op-36 FC layer before recording firmware cycle and retirement deltas.
Hardware performance-monitoring events span the whole test, not the
kernel interval. Current workload and cache boundaries are fixed at
16 KiB per cache, four ways, and 64-byte lines.

Compare `cvw-run/cycles/{conv,fc}/cvw_tile.csv` with the fixed-cache parts
of the [prepacking study](results/tables/prepacking/) and
`cvw-run/cycles/architecture/architecture.csv` with the
[recorded architecture matrix](results/tables/architecture_extensions/vcs.csv).
The final base ISA cycle comparison uses the SRAM-backed images in Step 6.

Optional cross-checks, run on a machine with the corresponding simulator
installed:

```bash
python scripts/run_xqmac8_rtl_tests.py --sim iverilog
iverilog -g2012 -s tb_xqstream -o "$REPRO/xqstream.vvp" src/rtl/xqstream.sv tests/rtl/tb_xqstream.sv
vvp "$REPRO/xqstream.vvp"

# The recorded architecture cross-check used Verilator 5.053 revision 60f166e.
bash scripts/reproduce_cvw.sh verilator "$REPRO/cvw-inputs" "$REPRO/cvw-run"
```

The Verilator matrix uses the same firmware and feature controls. It is
not a substitute for VCS activity or Design Compiler timing reports.

### 6. Map the cores, check timing, and measure sampled power

On the EDA host, set `SAED32` to the root of your licensed EDK and load
Design Compiler X-2025.06, VCS, and `vcd2saif`. The runner uses the
SAED32 RVT typical libraries at 1.05 V and 25 °C. If your SRAM
behavioral Verilog is installed at a different location, set
`SAED32_SRAM_MODEL` to its absolute filename. If needed, set
`VCD2SAIF` to the absolute converter path.

```bash
export SAED32=/path/to/your/SAED32_EDK
command -v dc_shell-xg-t
command -v "${VCD2SAIF:-vcd2saif}"

bash scripts/reproduce_cvw.sh map "$REPRO/cvw-inputs" "$REPRO/cvw-run"
bash scripts/reproduce_cvw.sh power "$REPRO/cvw-inputs" "$REPRO/cvw-run"
```

The mapping phase runs the three base ISA designs and four matched
architecture versions sequentially in separate directories. Each full
mapping can take well over an hour. It uses a 5 ns synthesis target,
low mapping effort, and matched SRAM adapters. The subsequent setup/hold
sweep is pre-layout STA, not signoff Fmax. Check the linked SRAM reports
for 512 64×8 data macros and 16 64×32 tag macros. The flow keeps the
5 ns constraint, fastest tested passing frequency, and unresolved
design-rule violations distinct.

The power phase uses SRAM functional models and a 16 ns testbench clock.
It records 8,192 cycles after a 4,096-cycle warm-up, checks the actual
fixture output, and annotates each SAIF onto the matching mapped core.
Outputs are:

| Generated location | Evidence to compare |
|---|---|
| `cvw-run/map/<variant>/` | Area, synthesis QoR, SRAM references, checkpoint, and `sta/` setup and hold reports |
| `cvw-run/power/{conv,fc}/cvw_tile.csv` | Final matched base-ISA kernel cycles, retirement, CPI, and output counts |
| `cvw-run/power/{arch-conv,arch-fc}/cvw_tile.csv` | Checked SRAM-backed activity runs for the extension matrix |
| `cvw-run/power/reports/<workload>/<case>/` | Activity and SRAM annotation coverage plus `power.rpt` |

Use the [base ISA synthesis, timing and power tables](results/tables/fully_connected/)
and the [extension synthesis, timing and power tables](results/tables/architecture_extensions/).
For speedup per area, divide the cycle speedup by the ratio of mapped
whole-core cell areas. For a clock-adjusted estimate also multiply by
the baseline period divided by the variant period. Power estimates apply
to the sampled interval and exclude off-core memory; do not infer
whole-inference energy from them.

### 7. Optional: reproduce the bounded full-model VCS trial

Only Spike completed full-model inference in the published evaluation.
The bounded VCS run is not required to reproduce the kernel results.
If you elect to repeat it, build the X2 firmware on the cross-build host:

```bash
cd "$PROJECT"
bash scripts/build_cvw_resnet18.sh x2
mkdir "$REPRO/cvw-inputs/full-model"
tar -xzf build/cvw-model-x2.tar.gz -C "$REPRO/cvw-inputs/full-model"
(cd "$REPRO/cvw-inputs/full-model" && sha256sum -c SHA256SUMS)
```

If using a separate EDA machine, transfer this extracted directory into
its existing `cvw-inputs/`. Then run on the licensed VCS host:

```bash
bash scripts/reproduce_cvw.sh full-model "$REPRO/cvw-inputs" "$REPRO/cvw-run"
cat "$REPRO/cvw-run/full-model/trial.csv"
```

The runner starts only X2 and enforces the three-hour host-time limit.
The original experiment did not start another variant after X2 failed
to complete by the two-hour checkpoint. Only an explicit completion
and all 38 tensor checks qualify as a full inference result. A timeout
records progress but no completed cycles, CPI, or inference speedup. See
the [recorded outcome](results/tables/full_model_vcs/x2_trial.csv).
