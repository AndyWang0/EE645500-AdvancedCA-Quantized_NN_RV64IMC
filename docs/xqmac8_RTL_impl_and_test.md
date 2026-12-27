# Implementing and Testing `xqmac8` in RTL

## 1. Scope and contract

Implement the arithmetic unit first, test it independently, then connect it
to CV-Wally. VCS behavioral simulation needs **no SAED32 library**, model,
cross compiler, or Docker. Library-based synthesis comes later.

The contract follows [DESIGN.md](../DESIGN.md) and the
[Spike body](../src/isa/xqmac8.h):

```text
xqmac8 rd, rs1, rs2
result = (old_rd + sum(signed_i8(rs1[i]) * signed_i8(rs2[i]), i=0..7)) mod 2^64
```

Lane `i` occupies bits `[8*i+7:8*i]`. All operands are sampled before
writeback; overlap is legal. There is no saturation or requantization.

| Quantity | Required representation |
|---|---|
| Each lane | Signed 8 bits |
| Each product | Signed 16 bits |
| Eight-product sum | Signed **19 bits**: range −130,048 through +131,072 |
| Accumulator/result | 64-bit bit pattern; addition wraps modulo `2^64` |

An 18-bit signed sum is insufficient: its maximum is only 131,071.
Unsigned byte multiplication or incorrect sign extension will fail negative
lane cases. A combinational unit does not imply the processor can execute it
in one cycle at the desired frequency.

## 2. Ready-to-use implementation and testbench

The arithmetic module is **complete for its combinational interface**. It
can be used in-core when its three input values and output/control pipeline
are integrated correctly. It does not need an internal register file or
instruction decoder. Those belong to the processor.

The repository now contains actual files, not just listings to copy:

| File | Purpose |
|---|---|
| [xqmac8.sv](../src/rtl/xqmac8.sv) | Signed byte multipliers, balanced 19-bit adder tree, sign extension, wrapping accumulator addition |
| [tb_xqmac8.sv](../tests/rtl/tb_xqmac8.sv) | Self-checking arithmetic testbench; unknown outputs and incomplete vectors fail |
| [gen_xqmac8_vectors.py](../scripts/gen_xqmac8_vectors.py) | Independent Python reference; 27 directed and 1,000 deterministic random cases |
| [run_xqmac8_rtl_tests.py](../scripts/run_xqmac8_rtl_tests.py) | Compile, simulate, verify the pass result, and run five negative controls |
| [test_xqmac8_vectors.py](../tests/test_xqmac8_vectors.py) | Golden-model count, determinism, extrema, and byte-reference regression tests |

The HDL reference file has four hexadecimal words per row:
`acc a w expected`. It covers signed lane extrema, isolated/mismatched lanes,
negative accumulators, and signed/unsigned wraparound. Random generation uses
the existing C instruction test's LCG and seed `0x2d5a5a1234567890`;
its first 64 random operand triples are the same.

Python arbitrary-precision arithmetic provides the expected results,
independently of RTL intermediate widths. The testbench waits for combinational
settling; this delay is **not** an instruction latency measurement. EOF handling
accepts normal simulator variations but rejects partial records. It requires
the exact vector count.

## 3. Run the complete unit test

### Local machine with Icarus Verilog installed

From the repository root:

```sh
python3 scripts/run_xqmac8_rtl_tests.py --sim iverilog
```

The runner requires `iverilog` and `vvp` on PATH. Alternatively configure
`IVERILOG`/`VVP` executable paths; `IVERILOG_LIBDIR` supports a relocated
Icarus installation. No simulator is installed automatically.

### ws41 with VCS 2022.06

Package the sources from local WSL; the workstation can generate its own
vectors with Python, so no RISC-V compiler or memory image is needed:

```sh
mkdir -p build
tar -czf build/xqmac8_unit_sources.tar.gz src/rtl/xqmac8.sv tests/rtl/tb_xqmac8.sv scripts/gen_xqmac8_vectors.py scripts/run_xqmac8_rtl_tests.py
scp -P 11922 build/xqmac8_unit_sources.tar.gz m112062333@bigbird.ee.nthu.edu.tw:~/
```

Ensure the archive is accessible from ws41, then in **tcsh**:

```tcsh
source /usr/cadtool/user_setup/08-vcs-2022.csh 2022.06
rehash
which vcs
mkdir -p ~/xqmac8_unit
tar -xzf ~/xqmac8_unit_sources.tar.gz -C ~/xqmac8_unit
python3 ~/xqmac8_unit/scripts/run_xqmac8_rtl_tests.py --sim vcs
echo $status
```

Require exit status `0` and:

```text
PASS: 1027 RTL vectors and five failure controls
```

The runner invokes VCS directly, without CVW's wrapper or testbench. It creates
a unique directory beneath `build/xqmac8_unit/`, prints its location, and retains
compile/simulation logs and a source/vector-hash manifest. Missing, wrong,
truncated, malformed, and empty vector inputs must all fail without a pass
message. The user-reported ws41 VCS run passed the reference vectors; the
complete suite with the revised failure protocol still needs confirmation.
Local verified runs used Icarus Verilog 11.0.

**VCS failure status:** the reported VCS 2022.06 run returned status zero
after `$fatal`. The testbench therefore emits `FAIL xqmac8 <reason>` before
terminating. Negative controls require their specific reason and no PASS
marker; neither zero nor nonzero process status alone proves rejection.
The normal reference run still requires status zero, the exact PASS marker,
and no failure/fatal indication. Keep the testbench and runner versions paired.

**VCS timescale compatibility:** the testbench declares `1ns/1ps`; the pure
arithmetic module has no delays and intentionally leaves its time unit
unspecified. VCS 2022.06 reported `Error-[ITSFM]` for this mixture without a
default. The runner supplies `-timescale=1ns/1ps` for unspecified modules.
Keep that option in manual standalone VCS commands; it does not add delays
or establish processor latency. Repackage and re-extract the sources when
updating the runner; an already uploaded archive does not update itself.

Reference-model tests can run without an HDL simulator:

```sh
python3 -m unittest discover -s tests -p test_xqmac8_vectors.py -v
```

Keep sources under version control, logs under `build/`, and use a clean
build after changing simulator releases. For licensing and host details,
see the [workstation tutorial](../workstation_script/Workstation_EDA_Tutorial_self.md).

## 4. Integrate into CV-Wally only after the unit passes

For the ready-to-apply patch, ws41 commands, and processor validation matrix,
follow the [step-by-step CVW integration guide](xqmac8_cvw_integration.md).
This section explains the design behind that patch; do not repeat the edits
manually if you apply it.

### 4.1 What the official and local source support

The official sources below were inspected at the smoke-test revision
`c78e9d24a5eb6e825d63a83e1f2e94560d632db1`, not an unspecified current branch.
The arithmetic module is a suitable **standalone combinational
prototype**, not an upstream-supported plug-in or a completed core integration.
Its signed products, 19-bit reduction, and 64-bit wrapping addition agree with
the project contract. In-core correctness and timing still require testing.

Place the tested unit at **`$WALLY/src/ieu/xqmac8.sv`** in a separate custom
CVW checkout/branch. Keep one canonical source or a documented synchronization
procedure with the workload repository; do not allow the two copies to diverge.
Keep the testbench outside CVW's synthesizable `src/` tree.

| Official source | Verified structure and required work |
|---|---|
| [VCS runner](https://github.com/openhwfoundation/cvw/blob/c78e9d24a5eb6e825d63a83e1f2e94560d632db1/sim/vcs/run_vcs) | Recursively discovers `.sv` under `src/`. The proposed location is discovered automatically, but an uninstantiated module has no effect on execution. Check source lists separately for synthesis/other simulators. |
| [Register file](https://github.com/openhwfoundation/cvw/blob/c78e9d24a5eb6e825d63a83e1f2e94560d632db1/src/ieu/regfile.sv) | `a1/rd1` and `a2/rd2` are reads; `a3/wd3/we3` is the write port. Add a separate accumulator read if using the approach below. Preserve both flop- and latch-based configurations and zero-register reads. |
| [Controller](https://github.com/openhwfoundation/cvw/blob/c78e9d24a5eb6e825d63a83e1f2e94560d632db1/src/ieu/controller.sv) | Main decode, legality, control pipeline, forwarding, and dependency stalls reside here. `MatchDE` currently checks only `Rs1D`/`Rs2D`; extend it for old `RdD`. |
| [Datapath](https://github.com/openhwfoundation/cvw/blob/c78e9d24a5eb6e825d63a83e1f2e94560d632db1/src/ieu/datapath.sv) | Instantiates the register file, D→E operand registers, `ForwardAE/BE` muxes, and E→M→W result path. Add accumulator data/forwarding and instantiate/select the MAC result. |
| [IEU wiring](https://github.com/openhwfoundation/cvw/blob/c78e9d24a5eb6e825d63a83e1f2e94560d632db1/src/ieu/ieu.sv) | Connects controller and datapath; carry new select/forwarding controls through their interfaces. |
| [Global hazard unit](https://github.com/openhwfoundation/cvw/blob/c78e9d24a5eb6e825d63a83e1f2e94560d632db1/src/hazard/hazard.sv) | Combines `StructuralStallD`, divider busy, and other stall/flush causes. New busy/ready handling is required for a multicycle implementation, not automatically for a combinational E-stage unit. |
| [Parameter structure](https://github.com/openhwfoundation/cvw/blob/c78e9d24a5eb6e825d63a83e1f2e94560d632db1/src/cvw.sv), [parameter initialization](https://github.com/openhwfoundation/cvw/blob/c78e9d24a5eb6e825d63a83e1f2e94560d632db1/config/shared/parameter-defs.vh) | No built-in project `XQMAC8_SUPPORTED` field exists. If adding one to `P`, update the structure, configuration defaults, and initialization consistently. A scoped project compile-time guard is another option. |

The register file's existing comment “three ported” means **two reads plus
one write**, not three reads. Its `a3` is driven by writeback `RdW`; it cannot
be reused as the decode-stage accumulator address `InstrD[11:7]`.

### 4.2 Historical integration: third read, E-stage MAC

The current integration instead uses [two decode read cycles](./xqmac8_cvw_integration_2stage.md). The instructions below describe the older implementation used for the final report, not the current patch.

This is a concrete starting design, not a claim of single-cycle timing closure:

1. **Decode exactly.** In `controller.sv`, recognize the custom operation only
   when enabled, `P.XLEN == 64`, and
   `(InstrD & 32'hfe00707f) == 32'h0000000b`. Introduce a project flag such as
   `XqmacD`, then register it as `XqmacE` with existing stall/flush conventions.
   These are proposed names, not upstream signals. Set ordinary register-write
   and IEU-result controls; disable memory, branch, CSR, MDU, and W-type effects.
   Update combined legality logic, including the bitmanip-enabled path, so
   only this enabled encoding becomes legal. Never clear all illegal flags.
2. **Read and pipeline the accumulator.** Extend the register-file interface
   with a new read address/data pair using `InstrD[11:7]`, returning zero for
   address zero. Update the positional register-file instantiation in
   `datapath.sv` (prefer named ports after changing the interface). Pipeline
   the read data to E with `StallE`/`FlushE`, alongside `R1E` and `R2E`.
3. **Forward all three operands.** Keep the existing forwarded `rs1`/`rs2`
   values. Add accumulator forwarding using current-instruction `RdE` as its
   source index: prefer an older valid writer in M, then W, then the pipelined
   register value. The existing mux convention is `10 = IFResultM`,
   `01 = ResultW`. Gate comparisons with writer enables and nonzero register
   addresses; keep accumulator zero when `RdE == 0`.
4. **Extend dependent-operation stalls.** Add
   `XqmacD && (RdD == RdE)` to the existing `MatchDE` source comparisons,
   retaining its nonzero producer check. This prevents using stale old `rd`
   after a load, CSR read, MDU operation, or other producer already covered by
   the controller's dependency stalls. Match detection alone is insufficient:
   the accumulator read, pipeline register, and forwarding must also exist.
5. **Insert the result before the existing E→M register.** Instantiate the unit
   only in the enabled RV64 generate branch. Feed the two forwarded source
   values and the forwarded accumulator. Select its result into the IEU path
   feeding `IEUResultMReg`; leave other instructions on their existing result.
   This makes the custom result available through `IFResultM` and the existing
   writeback path (`ResultSrc=000` for IEU/FPU in this revision). Selecting only
   at final writeback would leave M-stage forwarding incorrect.
6. **Preserve architectural control.** Flush/stall the custom control bit with
   its operands, preserve `x0` behavior, and suppress wrong-path writes. If
   extending packed control registers, update their widths and field lists.
   Rebuild the core in a new directory; rerun baseline and custom tests.

For example, an ordinary instruction writing the accumulator register must
be treated as a producer even when the next MAC's `rs1`/`rs2` are unrelated:

```asm
    li t0, 10
    # ... t1 and t2 contain packed operands ...
    .insn r 0x0b, 0x0, 0x00, t0, t1, t2
    .insn r 0x0b, 0x0, 0x00, t0, t1, t2
```

Both the `li → MAC` and `MAC → MAC` accumulator dependencies must work
without inserted software nops. The core must also handle
`load → MAC(old rd)` by stalling when forwarding cannot supply the value.

A multicycle MAC or time-multiplexed register read can avoid a third read
port or shorten a critical path, but requires additional sequencing, operand
capture, busy/stall, flush, and retirement design. It is not achieved by
merely wiring this combinational module to two existing ALU inputs.

### 4.3 Test actual instruction execution

The reviewed [rv64gc configuration](https://github.com/openhwfoundation/cvw/blob/c78e9d24a5eb6e825d63a83e1f2e94560d632db1/config/rv64gc/config.vh)
enables many extensions, including F/D, bit manipulation, and cryptography.
It is useful for bring-up but is not automatically a fair project RV64IMC
area baseline. Preserve it and create documented project configurations for
final baseline/custom comparisons.

For a first in-core check, adapt the existing smoke program's arithmetic
sequence, retaining its `fail`/`report` labels and `tohost` result handling:

```asm
    li t0, 10
    li t1, 0x0101010101010101
    li t2, 0x0101010101010101
    .insn r 0x0b, 0x0, 0x00, t0, t1, t2
    li t3, 18
    bne t0, t3, fail
    li a0, 1
    j report
```

Then test dependent MAC chains, `rd=rs1`, `rd=rs2`, shared source registers,
`rd=x0`, zero source registers, load/use, store/use of the result, and flushes.
Compare outputs with software/Spike and re-run the ordinary smoke/regressions.
An unmodified or feature-disabled core should reject the custom encoding;
test wrong `funct3`/`funct7` and RV32 as negative decode cases. It does not
need to produce a PASS message for such a program: a controlled illegal trap
is the expected outcome. Architectural tests must check results and completion.

Instruction-name displays may remain `unknown` until trace decoders are
extended; names do not implement execution. Do not enable lockstep against an
unmodified external ISA reference that lacks `xqmac8`; extend that reference
first or use the independent comparison procedure above.

## 5. Acceptance and next step

- [x] Local Icarus compilation and all 1,027 vectors pass; five invalid-input
  controls fail as expected.
- [ ] Repeat the unit test with VCS on ws41 and retain the evidence.
- [x] Local patched-core Verilator tests pass: instruction and dependency
  checks, expected traps, scalar and packed GEMM, and swapped-build controls.
- [ ] Repeat the integrated-core checks on ws41 and retain compile/run logs.

Only then add `xqrequant8` and a checked model kernel, followed by cycle
profiling and synthesis. A standalone unit pass does not demonstrate in-core
correctness, timing closure, area, model accuracy, or performance speedup.
The model/Spike workflow in [README.md](../README.md) remains separate.

Validation scope: the local CVW checkout was read at the pinned revision;
the arithmetic unit was compiled/simulated locally with Icarus Verilog 11.0.
Python regressions cover explicit failures with zero and nonzero exit status.
The reported standalone VCS reference pass is user-run evidence; the revised
standalone suite and the integrated-core VCS suite still need confirmation
on ws41. Local core checks used a disposable patched snapshot, not changes
to the original CVW checkout.
