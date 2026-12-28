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

### Licensed host with VCS 2022.06

Package the sources from local WSL; the workstation can generate its own
vectors with Python, so no RISC-V compiler or memory image is needed:

```sh
mkdir -p build
tar -czf build/xqmac8_unit_sources.tar.gz src/rtl/xqmac8.sv tests/rtl/tb_xqmac8.sv scripts/gen_xqmac8_vectors.py scripts/run_xqmac8_rtl_tests.py
# Transfer build/xqmac8_unit_sources.tar.gz using your site’s normal procedure.
```

On the simulator host, load VCS 2022.06 using your site's setup and verify
the version. The commands below run in **tcsh** after that setup:

```tcsh
rehash
which vcs
set unit = `mktemp -d "$HOME/xqmac8-unit.XXXXXX"`
tar -xzf ~/xqmac8_unit_sources.tar.gz -C "$unit"
python3 "$unit/scripts/run_xqmac8_rtl_tests.py" --sim vcs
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
use your site’s licensed VCS setup and the [public CV-Wally reproduction guide](cvw_final_reproduction.md).

## 4. CV-Wally integration

Use the [current integration guide](xqmac8_cvw_integration_2stage.md) to apply the
patches at pinned CV-Wally revision
`c78e9d24a5eb6e825d63a83e1f2e94560d632db1` and reproduce the processor tests.
Install the arithmetic unit under `$WALLY/src/ieu/`. Keep the standalone
testbench outside the synthesizable source tree.

| Core component | Current implementation |
|---|---|
| Register file | Unchanged. An external address multiplexer selects old `rd` on an existing read port in the first decode phase. |
| Controller | Recognizes the exact enabled RV64 encoding. Holds F and D until the accumulator is captured. Waits for matching older writers in E or M and allows final writeback forwarding to D. |
| Datapath | Saves the accumulator outside the register file. Restores normal source reads for `rs1` and `rs2` and forwards them in E. Selects the combinational MAC result before the E-to-M result register. |
| IEU and hazard control | Carries the MAC controls between controller and datapath. Uses the existing structural-stall input and stage flush rules. |

The example below exercises both an ordinary writer followed by a MAC and
a dependent MAC chain. The packed inputs yield eight products of one per
instruction, so the final accumulator is 26.

```asm
    li t0, 10
    li t1, 0x0101010101010101
    li t2, 0x0101010101010101
    .insn r 0x0b, 0x0, 0x00, t0, t1, t2
    .insn r 0x0b, 0x0, 0x00, t0, t1, t2
    li t3, 26
    bne t0, t3, fail
```

Run the processor checks with the existing `tohost` completion logic and
testbench checker. A disabled or unallocated encoding must take the
expected illegal-instruction trap. Do not use lockstep against an
unmodified ISA reference that cannot execute the custom encoding.

## 5. Verified results and scope

- **Standalone MAC:** Local Icarus Verilog passed all 1,027 vectors and the
  five expected failure controls. The reported standalone VCS reference
  pass is user-run evidence. The five revised standalone failure controls
  were verified locally.
- **Integrated CV-Wally:** The documented VCS run on ws41 passed the
  instruction and GEMM checks and expected negative controls. The pipeline
  monitor observed holds before and after capture and in execute, writeback
  forwarding, and an older trap squashing a pending accumulator.
- **Combined build:** VCS passed the requantization vector checks and matched
  all 1,024 LiteRT reference bytes for the untimed X1 and X2 convolution
  fixtures. See the [verified processor results](xqmac8_cvw_integration_2stage.md#verified-results--2026-12-28).
- **Performance and hardware cost:** Later fixed-cache kernel measurements
  and SAED32 synthesis are recorded in [EXPERIMENTS.md](../EXPERIMENTS.md).
  Standalone vector tests do not establish core timing or inference speedup.
