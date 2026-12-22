# Integrate and Validate `xqmac8` in CV-Wally

This guide takes the standalone MAC through **processor integration and a
checked GEMM run**. It uses CVW revision
`c78e9d24a5eb6e825d63a83e1f2e94560d632db1`, the local checkout at
`~/src/cvw` (WSL), and the existing checkout at `~/cvw` (ws41).
The commands create a separate ws41 worktree; the working smoke-test checkout
is not patched.

**Validate on ws41 with VCS 2022.06.** WSL is only for building and packaging
the test images and replacement sources. No local RTL simulation is required.

## 1. Confirm the two starting points

- **Arithmetic unit:** see the [standalone RTL and test guide](xqmac8_RTL_impl_and_test.md).
  The same [module](../src/rtl/xqmac8.sv) goes into the core. The standalone
  VCS suite in `~/xqmac8_unit` is a separate check. If you repeat it, use the
  paired updated runner and testbench, not the older archive.
- **Processor:** keep the passed ordinary smoke test and its logs in
  `~/cvw`. The new core tests exercise the firmware-to-testbench path again
  with an integer-only configuration and run a scalar regression with the
  MAC both off and on.

Behavioral VCS runs do not use SAED32. No synthesis-library setup, Docker,
target C library, or RISC-V cross compiler on ws41 is needed for these tests.
See [workstation setup](../workstation_script/Workstation_EDA_Tutorial_self.md)
for the VCS environment and file-transfer background.

## 2. Review the exact file replacements

`xqmac8 rd, rs1, rs2` takes the old 64-bit value of `rd`, adds eight signed
byte products, and writes the low 64 bits back to `rd`. Byte lane zero is the
least-significant byte. Register overlap is legal; reads of `x0` yield zero
and writes to it are discarded. The [ISA contract](../DESIGN.md) defines the
encoding: match `0x0000000b`, mask `0xfe00707f`. This guide adds only MAC
support. In particular, it does not enable `xqrequant8`.

The [exact unified diff](../patches/cvw-xqmac8.patch) shows every line changed
in the four existing CVW files. The transfer bundle provides full, ready-to-copy
files, so no manual RTL edits are needed. Copy into the **new ws41 worktree**
at `~/cvw-xqmac8`, not the working smoke-test checkout at `~/cvw`.

| Action | Source path in the extracted bundle | Path in `~/cvw-xqmac8` |
|---|---|---|
| Replace | `replacement/src/ieu/controller.sv` | `src/ieu/controller.sv` |
| Replace | `replacement/src/ieu/regfile.sv` | `src/ieu/regfile.sv` |
| Replace | `replacement/src/ieu/datapath.sv` | `src/ieu/datapath.sv` |
| Replace | `replacement/src/ieu/ieu.sv` | `src/ieu/ieu.sv` |
| Add | `replacement/src/ieu/xqmac8.sv` | `src/ieu/xqmac8.sv` |
| Add | `replacement/config/rv64imc_nn/config.vh` | `config/rv64imc_nn/config.vh` |

Keep the ELF files, memory images, symbol maps, and checker in the extracted
bundle, not the CVW source tree. The patch wires a third read port and a
combinational MAC (the xqmac8) in `E` (execution stage):

| CVW file | Change and reason |
|---|---|
| `src/ieu/controller.sv` | Recognize the exact enabled RV64 encoding in the main decode table; leave other custom encodings illegal. Use ordinary IEU register writeback. Pipeline the MAC select with E stall/flush controls. Compare the MAC's `RdD` with the preceding producer's `RdE` in `MatchDE`, so existing load/CSR/MDU interlocks see the third source. |
| `src/ieu/regfile.sv` | Add a read address and data for old `rd` with zero handling. Existing `a3` is the **write** address, not this new read address. The read uses the same storage in the flop- and latch-based implementations. |
| `src/ieu/datapath.sv` | Latch old-`rd` data D→E. Forward the latest eligible older result: M's `IFResultM`, then W's `ResultW`, then the saved register value. Feed it and `ForwardedSrcAE/BE` into the MAC. Select its result **before** `IEUResultMReg` so both forwarding and writeback see it. |
| `src/ieu/ieu.sv` | Connect the controller's MAC select and accumulator forwarding controls to the datapath. |

Copy the arithmetic module to CVW's `src/ieu/xqmac8.sv` as shown below.
The pinned VCS runner discovers it under `src/`; no simulator file-list edit
is needed. The `CVW_XQMAC8` (a flag to include the xqmac8 when compiling cvw) compile define enables decode and elaborates the
arithmetic path only for RV64. Without it, the extra read is tied off and the
normal result path is selected. There is no new multicycle busy signal;
the existing pipeline stalls and flushes govern this combinational design.
Whether the expression (execution time) fits the clock period is a separate synthesis result.

## 3. Build and transfer the bundle (WSL/Bash)

From the **workload** repository root:

```sh
git -C "$HOME/src/cvw" rev-parse HEAD
WALLY="$HOME/src/cvw" bash scripts/build_xqmac8_cvw.sh
scp -P 11922 build/xqmac8-cvw.tar.gz m112062333@bigbird.ee.nthu.edu.tw:~/
```

The [build script](../scripts/build_xqmac8_cvw.sh) checks the pinned revision
and uses its image and symbol-map helpers. It cross-compiles the
[instruction and trap harness](../tests/rtl/xqmac8_core.S) and the
[GEMM harness](../tests/rtl/xqmac8_gemm.c), using a
[small-image linker script](../tests/rtl/xqmac8_core.ld) at `0x80000000`.
Each ELF travels with its matching `.memfile`, `.objdump`,
`.objdump.addr`, and `.objdump.lab`. The instruction harness uses
machine-mode CSR instructions for trap checks; if a newer assembler requests
explicit CSR support, rerun with `TRAP_ARCH=rv64imc_zicsr` in the environment.
The GEMM workload itself uses RV64IMC/LP64 and no target standard library.

The build script creates the replacement tree from the pinned Git commit,
without incorporating WSL's uncommitted RTL edits. The bundle includes
the replacements, exact diff, log checker, vector data, and `SHA256SUMS`.
Regenerate the archive if your copy predates the replacement tree.

## 4. Create the integration checkout (ws41/tcsh)

Connect from WSL with `ssh -p 11922 m112062333@bigbird.ee.nthu.edu.tw`,
then run `ssh ws41` on the gateway. If the gateway and workstation do not share home
storage, transfer the archive to ws41 first. In the following blocks, stop
if any command reports an error. If the worktree or branch name is already
in use, choose unused names rather than overwriting an existing integration.

```tcsh
hostname
set bundle = `mktemp -d "$HOME/xqmac8-cvw.XXXXXX"`
cd "$bundle"
tar -xzf ~/xqmac8-cvw.tar.gz
sha256sum -c SHA256SUMS
ls -l "$bundle/replacement/src/ieu" "$bundle/replacement/config/rv64imc_nn"
```

```tcsh
git -C "$HOME/cvw" worktree add -b xqmac8-integration "$HOME/cvw-xqmac8" c78e9d24a5eb6e825d63a83e1f2e94560d632db1
setenv WALLY "$HOME/cvw-xqmac8"
cd "$WALLY"
git rev-parse HEAD
git status --short
git apply --check "$bundle/cvw-xqmac8.patch"
```

Expect the pinned revision, an empty status listing, and a successful patch
check. The check does not apply the patch. Install the full files:

```tcsh
cp "$bundle/replacement/src/ieu/controller.sv" "$WALLY/src/ieu/controller.sv"
cp "$bundle/replacement/src/ieu/regfile.sv" "$WALLY/src/ieu/regfile.sv"
cp "$bundle/replacement/src/ieu/datapath.sv" "$WALLY/src/ieu/datapath.sv"
cp "$bundle/replacement/src/ieu/ieu.sv" "$WALLY/src/ieu/ieu.sv"
cp "$bundle/replacement/src/ieu/xqmac8.sv" "$WALLY/src/ieu/xqmac8.sv"
mkdir -p config/rv64imc_nn
cp "$bundle/replacement/config/rv64imc_nn/config.vh" "$WALLY/config/rv64imc_nn/config.vh"
git apply --reverse --check "$bundle/cvw-xqmac8.patch"
cmp "$bundle/replacement/src/ieu/xqmac8.sv" "$WALLY/src/ieu/xqmac8.sv"
cmp "$bundle/replacement/config/rv64imc_nn/config.vh" "$WALLY/config/rv64imc_nn/config.vh"
git status --short
git diff -- src/ieu/controller.sv src/ieu/regfile.sv src/ieu/datapath.sv src/ieu/ieu.sv
```

Do **not** apply the patch after copying. The reverse check is read-only;
the subsequent diff shows the installed code changes.

Expect four modified IEU files, a new MAC module and a new configuration.
The generated configuration derives from the pinned `rv64gc` board/memory
setup, disables F/D and other non-project compute extensions, retains IMC,
and keeps machine CSRs, counters, and instruction fences. It is the same on
both sides of the comparison. Do not use an `rv64gc` timing/area number as
the integer-only baseline.

## 5. Build both simulator variants (ws41/tcsh)

```tcsh
source /usr/cadtool/user_setup/08-vcs-2022.csh 2022.06
rehash
which vcs
python3 --version
set sim_root = `mktemp -d "$WALLY/sim/vcs/xqmac8.XXXXXX"`

python3 "$WALLY/sim/vcs/run_vcs" compile rv64imc_nn none --wkdir "$sim_root/off"
echo $status
```

After the off build (vanilla) succeeds, compile the on build (+qmac8):

```tcsh
python3 "$WALLY/sim/vcs/run_vcs" compile rv64imc_nn none --wkdir "$sim_root/on" --define '+define+CVW_XQMAC8'
echo $status
ls -l "$sim_root/off/sim_out" "$sim_root/on/sim_out"
```

Check the executable path actually contains `2022.06`; the setup banner
can print the wrong default. Require status `0` for **each** build and a
linked `sim_out` in each directory. The fresh ws41 worktree uses the upstream
Python runner; Python 3.8 supports `shlex.join`. The older Python workaround
and any ws25 build artifacts are not needed. VCS 2026.03 failed on ws41's
glibc and is not used here. Retain both compile logs. Leave lockstep off
unless the external reference supports the custom instruction.
(Lockstep is a verification mode where CV-Wally and a reference simulator run the same program. Each time CV-Wally retires an instruction (commits its result), the testbench checks that the reference reached the same architectural state—for example, the same register values. They don’t have to run at the same speed or use the same number of cycles.)

## 6. Validate the instruction and kernel on ws41

Set `WALLY` again before the dry run and simulation, especially after
reconnecting or sourcing `~/.tcshrc`. VCS reads it **at runtime**, even
when `sim_out` was compiled from the integration worktree. The Makefile is
selected via `WALLY`, but its recipes resolve helper commands through
`PATH`. A log mentioning `~/cvw/bin/extractFunctionRadix.sh` can therefore
mean that the baseline's `bin` directory is still first on `PATH`, even
when `WALLY` is correct. Neither setting requires recompilation.

```tcsh
setenv WALLY "$HOME/cvw-xqmac8"
set path = ( "$WALLY/bin" $path )
rehash
printenv WALLY
which extractFunctionRadix.sh
```

Check that the generated companion files are current. Use the same
absolute paths and targets as the testbench:

```tcsh
cd "$bundle"
foreach test_name (mac disabled bad_funct3 bad_funct7 scalar gemm)
    make -n -f "$WALLY/testbench/Makefile" WALLY="$WALLY" "$bundle/${test_name}.memfile" "$bundle/${test_name}.objdump.addr"
end
```

The symbol maps depend on both the ELF and
`$WALLY/bin/extractFunctionRadix.sh`. A newly created worktree can give that
script a newer timestamp than the transferred maps, causing Make to propose
regeneration. If the dry run prints an `extractFunctionRadix.sh` or
`elf2hex` recipe, run `sha256sum -c SHA256SUMS` **first**. If any file is
missing or differs, retransfer the matching set. If all hashes match, update
only the timestamps of the verified files:

```tcsh
foreach test_name (mac disabled bad_funct3 bad_funct7 scalar gemm)
    touch -c "$bundle/${test_name}.memfile" "$bundle/${test_name}.objdump.addr" "$bundle/${test_name}.objdump.lab"
end
```

Repeat the absolute-path dry run. Once it stops proposing recipes, run the
checker on ws41. Changing `PATH` alone does not supply the missing RISC-V
tools; the goal is to use the transferred files without regenerating them.

```tcsh
python3 "$bundle/check_xqmac8_cvw.py" "$sim_root/off/sim_out" "$sim_root/on/sim_out"
echo $status
```

The [checker](../scripts/check_xqmac8_cvw.py) invokes the two compiled
simulators using `+TEST=none +ElfFile=<absolute-path>`, enforces a per-ELF
timeout, and saves each transcript in a fresh `results.*` directory next to
the images. Expect status zero and:

```text
PASS: 7 CVW checks and 2 intentional failures
```

| Build | ELF | What proves correctness |
|---|---|---|
| Off and on | `scalar` | The scalar GEMM agrees byte-for-byte with all 128 Python-generated outputs in both builds. |
| Off | `disabled` | The **valid** MAC word traps with illegal-instruction cause 2 at the intended PC, and the destination is unchanged. |
| On | `mac` | 27 directed and 1,000 seeded random vectors match the independent reference. Directed instruction sequences also exercise ALU/load → old `rd`, adjacent MACs, overlapping operands, `x0`, result → store, a taken branch over a MAC, and CVW's external-stall injection hint. |
| On | `bad_funct3`, `bad_funct7` | Each malformed word traps with the expected cause and PC without modifying the destination. |
| On | `gemm` | The real packed [GEMM kernel](../src/kernels/qgemm.c) uses `xqmac8` and scalar requantization and matches all 128 expected bytes. |
| Off / on | `mac` / `disabled` | The swapped cases intentionally fail with `tohost=3`, demonstrating that the two builds do not silently behave alike. |

A trap-test PASS means **the expected trap was observed**, not that the
instruction executed. The firmware uses a single direct `tohost` result
store, not Spike's proxy-syscall or UART paths. The checker verifies
per-program and aggregate testbench messages. A simulator can return zero
after a failed check; don't accept that as a pass.

For an unexpected result, start with the printed log path. For an illegal
instruction on the on build, inspect the compile define and ELF opcode.
For a failed adjacent MAC, check M-over-W forwarding priority. For
load → old-`rd`, inspect `MatchDE` and `LoadStallD`. A failed scalar case
points to a baseline or integration regression; fix it before measuring.
Retain the patch/source hashes, tool versions, build commands/logs, and all
run transcripts. The integration does not require a testbench change.

## 7. Next milestone: benchmark a checked ResNet-18 convolution on ws41

**Functional validation passed on ws41 (user-reported):** the checker exited
`0` with seven passing checks and two intentional failures rejected.
Transcripts: `~/xqmac8-cvw.w9kaU7/results.b0dgla7s/`. Retain that directory
and the two VCS compile logs as the baseline evidence.

This run provides **directed/randomized RTL functional validation and a
checked GEMM** for the MAC portion of the
[project specification](../rv64imc_quantized_nn_term_project.md). The
GEMM is a small synthetic (M=8, N=16, K=32) workload, not full ResNet-18.
Its scalar/X1 variants are correctness checks, **not** the complete B0/B1/X1/X2
benchmark matrix.

### 7.1 What runs where

Keep the passing correctness bundle and VCS logs from Section 6. The
[new tile harness](../tests/rtl/xqmac8_conv_tile.c) calls the existing
[ResNet convolution implementations](../src/benchmarks/resnet18_b0_executor.c)
directly and links only the required constants and small metadata tables,
not the full graph. It checks all 1,024 output bytes before sending the
benchmark record and final `tohost=1` result.

This measures operator **5** of the [frozen graph](../model/source/resnet18/graph_report.json):
a 4×4×64 output tile starting at row/column (8,8), with a real 6×6×64 input
halo from tensor 83 and expected output from tensor 66. The halo makes this
equivalent to VALID convolution on the crop, not SAME with artificial crop
padding. The tile includes **589,824 logical MACs**. This is a representative
kernel measurement, not a full-layer or full-model timing result.

| ELF | ws41 simulator | Kernel |
|---|---|---|
| `conv_tile_b0` | `off/sim_out` | Direct scalar convolution |
| `conv_tile_b1` | `off/sim_out` | Patch reuse and unrolled scalar reduction |
| `conv_tile_x1` | `on/sim_out` | Packed MAC and scalar requantization |

The validated simulator builds can be reused without recompiling RTL. The
old `scalar` and `gemm` files remain correctness tests; they do not contain
this tile, B1, or counter instrumentation.

### 7.2 Generate the reference and build the benchmark bundle (WSL/Bash)

From the workload repository root, you can transfer the existing
`build/cvw-conv-tile.tar.gz` directly if it was built from the current
sources. Otherwise use the commands below. They regenerate matching
LiteRT snapshots in an ignored directory. If the pinned model or LiteRT
environment is missing, first follow [model preparation](port_model.md).
The existing generated ResNet C headers can be reused if they match that
model; the export command below recreates them from the same model before
building.

```bash
model=model/source/resnet18/resnet18_int8_channelwise.tflite
ref=build/cvw-tile-reference
PYTHONPATH="$PWD" .venv/bin/python scripts/validate_litert_model.py \
    --model "$model" --out-dir "$ref" --seed 20261104
PYTHONPATH="$PWD" .venv/bin/python scripts/export_litert_model.py \
    --model "$model" --out-dir model/exported/resnet18
WALLY="$HOME/src/cvw" bash scripts/build_cvw_conv_tile.sh "$ref"
```

If the installed assembler requires explicit CSR support, retry only the
build with `TILE_ARCH=rv64imc_zicsr`:

```bash
WALLY="$HOME/src/cvw" TILE_ARCH=rv64imc_zicsr bash scripts/build_cvw_conv_tile.sh "$ref"
```

The [builder](../scripts/build_cvw_conv_tile.sh) invokes the
[fixture generator](../scripts/gen_cvw_conv_tile.py), builds the three ELFs,
checks the emitted custom encodings, and includes matching images, symbol
maps, disassembly, section sizes, hashes, and build metadata. It prints the
staging directory and writes a **separate** archive. Transfer it:

```bash
tar -tzf build/cvw-conv-tile.tar.gz
scp -P 11922 build/cvw-conv-tile.tar.gz m112062333@bigbird.ee.nthu.edu.tw:~/
```

### 7.3 Verify the transferred files (ws41/tcsh)

Connect from WSL, then from the gateway:

```sh
ssh -p 11922 m112062333@bigbird.ee.nthu.edu.tw
ssh m112062333@ws41
```

Run the remaining commands in one ws41 session. Stop on errors. Keep
`sim_root` from the passing run; if reconnecting, set it to the recorded
build directory (the confirmed one is shown below). Neither the original
CVW checkout nor the correctness bundle is modified.

```tcsh
setenv WALLY "$HOME/cvw-xqmac8"
set path = ( "$WALLY/bin" $path )
rehash
set sim_root = "$WALLY/sim/vcs/xqmac8.my9sqD"
ls -l "$sim_root/off/sim_out" "$sim_root/on/sim_out"
set bench_bundle = `mktemp -d "$HOME/cvw-conv-tile.XXXXXX"`
tar -xzf "$HOME/cvw-conv-tile.tar.gz" -C "$bench_bundle"
cd "$bench_bundle"
sha256sum -c SHA256SUMS
foreach elf_name (conv_tile_b0 conv_tile_b1 conv_tile_x1)
    make -n -f "$WALLY/testbench/Makefile" WALLY="$WALLY" "$bench_bundle/${elf_name}.memfile" "$bench_bundle/${elf_name}.objdump.addr"
end
```

Only if **all hashes matched** and Make would rebuild due to timestamps,
refresh the verified companions and repeat the dry run. Retransfer missing
or mismatched files instead.

```tcsh
foreach elf_name (conv_tile_b0 conv_tile_b1 conv_tile_x1)
    touch -c "$bench_bundle/${elf_name}.memfile" "$bench_bundle/${elf_name}.objdump.addr" "$bench_bundle/${elf_name}.objdump.lab"
    make -n -f "$WALLY/testbench/Makefile" WALLY="$WALLY" "$bench_bundle/${elf_name}.memfile" "$bench_bundle/${elf_name}.objdump.addr"
end
```

### 7.4 Measure and check all three runs (ws41/tcsh)

```tcsh
python3 "$bench_bundle/run_cvw_conv_tile.py" "$sim_root/off/sim_out" "$sim_root/on/sim_out" --timeout 600
echo $status
```

The [runner](../scripts/run_cvw_conv_tile.py) launches each ELF in a fresh
simulation of the designated core. Require exit status `0` and three PASS
lines. It checks both CVW pass messages, rejects simulator/preparation errors,
requires exactly one valid counter record per mode, and writes
`summary.csv` only after all three runs pass. Read the logs and CSV using
the exact result directory printed by the runner. If a run times out, check
its log first; the timeout refers to host runtime, not simulated cycles.

If B0 stops after `Running 1 test` with no counter record, probe retirement
with the pinned testbench's `INSTR_LIMIT` plusarg before raising the full
suite's timeout. It prints a progress line every 100,000 retired instructions
and ends the diagnostic at the specified limit:

```tcsh
cd "$bench_bundle"
timeout 120s "$sim_root/off/sim_out" +TEST=none "+ElfFile=$bench_bundle/conv_tile_b0" +INSTR_LIMIT=100000 -no_save >& b0-progress.log
echo $status
tail -n 40 b0-progress.log
```

A `Reached ... 100000 instructions` line shows retirement is progressing;
this is not a benchmark pass, even if the simulator exits zero. If the
probe also times out without progress, inspect the startup and counter
reads in the waveform/trace instead of repeatedly increasing the timeout.
Do not add an instruction limit to the actual benchmark run.

In the reported ws41 probe, B0 reached 100,000 retired instructions in
10.69 seconds of simulator CPU time. The full B0 ELF executes about 8.57
million instructions in Spike, so extrapolating the probe gives roughly
15 minutes of host CPU time for B0 alone. This is a timeout estimate, not
an RTL cycle measurement or a guarantee of wall time. For this host, use
a 2,400-second **per-image** timeout for the full run:

```tcsh
python3 "$bench_bundle/run_cvw_conv_tile.py" "$sim_root/off/sim_out" "$sim_root/on/sim_out" --timeout 2400
echo $status
```

Inspect the results on ws41 (replace `<printed-directory>` with the full
path printed after `Logs:` i.e. `/home/m112/m112062333/cvw-conv-tile.jesFvi/bench-results.jh9il30x`):

```tcsh
set bench_results = "/home/m112/m112062333/cvw-conv-tile.jesFvi/bench-results.jh9il30x"
cat "$bench_results/summary.csv"
grep '^CVW_BENCH ' "$bench_results/B0.log" "$bench_results/B1.log" "$bench_results/X1.log"
```

The measured interval is the first kernel call after reset, without explicit
cache warm-up. `mcycle` and `minstret` snapshots bracket the call, including
required patch gathering, runtime packing, reduction and scalar
requantization. Output checking and console reporting happen afterward.
The CSV reports raw counter deltas and separate back-to-back sampling deltas;
it does not silently subtract an estimated overhead. It also reports CPI and
per-output costs. Compare B0→B1 and B1→X1 using
`cycles_before / cycles_after`. Retain the CSV, all transcripts,
`build-info.txt`, `fixture.json`, and `SHA256SUMS`.

The X1 kernel should execute **73,728** packed MAC instructions if the grouped
path is taken (`1,024×(576/8)`); that is a derived expectation, not a dynamic
hardware count from this runner. Do not use simulator CPU time as processor
performance. Synthesis and hardware-cost comparisons still belong to Step 8.

## 8. Finish the project evaluation

For the report:

1. Keep the existing [Spike ISA results](../EXPERIMENTS.md) for the
   microbenchmark, convolution, FC, and full model. Report the checked
   tile's RTL cycle results separately. Add X2 after separately integrating
   and verifying requantization.
2. Use the tile counters and, if needed, targeted traces or cache/branch
   counters to rank at least three bottlenecks. Instruction counts may
   suggest packing or memory overhead, but do not by themselves measure
   cache misses or pipeline stalls.
3. Use the [synthesis flow](../workstation_script/Workstation_EDA_Tutorial_self.md#4-run-an-example-with-design-compiler)
   or RTL Architect for the SAED32/28 area and timing comparison. Use matching
   baseline/custom configurations, macro choices, clock constraints, and
   library corners. Ensure the synthesis source list contains the MAC and
   propagate `CVW_XQMAC8` to RTL analysis **only** for X1; the VCS `--define`
   flag does not affect synthesis. Verify the mapped custom variant actually
   contains the new path. Report critical path/Fmax and area delta; compare
   execution time using cycles divided by frequency where clocks differ.
4. Evaluate at least one specified target in its proper scope: **≥2× dynamic
   instruction reduction for a major GEMM/FC kernel**, **≥2× kernel cycle
   speedup**, or **≥1.5× end-to-end model speedup**. If below target, explain
   the limiting bottleneck quantitatively. Report instruction reduction,
   MACs/instruction, loads/stores per MAC, custom-op frequency, and code size
   alongside the hardware metrics. This guide does not establish a performance
   target, full-model RTL correctness, or timing closure.
