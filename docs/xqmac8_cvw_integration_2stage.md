# CV-Wally integration of `xqmac8`

**Status: implemented and verified in VCS on ws41.** This is the current integration. Fixed-cache benchmark and synthesis results are recorded in [EXPERIMENTS.md](../EXPERIMENTS.md).

## Goal and scope

Keep `xqmac8 rd, rs1, rs2` unchanged: add eight signed INT8 lane products to **old `rd`**, wrap modulo 2⁶⁴, and write the result to `rd`. Keep the encoding and [combinational MAC unit](../src/rtl/xqmac8.sv). Use the two existing integer register-file read ports over two cycles on the pinned CV-Wally revision `c78e9d24a5eb6e825d63a83e1f2e94560d632db1`. The register-file RTL, storage, port interface, and write behavior must remain identical to upstream. Do not add shadow architectural state, change the firmware instruction sequence, or add a second execute stage.

The [MAC patch](../patches/cvw-xqmac8.patch) adds **one decode cycle for a ready MAC**. Dependencies or stalls can delay issue further. Both reads occur within decode, and the arithmetic executes in the normal E stage.

## 1. Read old `rd` first, then issue normally

| Phase | Register-file read addresses | Pipeline action |
|---|---|---|
| D, read accumulator | Port A = `rd`; port B unused by the MAC | Hold F and D using a MAC-specific request through `StructuralStallD`. Let older instructions advance. Once old `rd` is ready, capture it outside the register file and set `MacAccValidD`. No MAC enters E on this cycle. |
| D, read packed operands | Port A = `rs1`; port B = `rs2` | Resume the normal explicit-source hazard checks. When D can issue, transfer the saved accumulator, both operand reads, original register IDs, and MAC control to E together. Clear `MacAccValidD` on the accepted transfer. |
| E, execute | Normal reads for the next instruction in D | Get the latest `rs1` and `rs2` through normal E forwarding. Use the saved old `rd` directly. Select the MAC result before the existing E→M result register and use normal M/W forwarding and writeback. |

Example without a dependency or a pipeline stall:

| Cycle | Decode | Execute |
|---|---|---|
| N | MAC reads and saves old `rd`; holds D | Older instruction advances normally |
| N+1 | Same MAC reads `rs1`/`rs2` and issues | Bubble from the D-only hold |
| N+2 | Next instruction, or next MAC in its first read phase | MAC computes and sends one result to M |

### Control rules

- Assert the read hold only for a valid, enabled RV64 MAC that has not saved its accumulator. A read hold must be **D-only**: do not assert `StallE` to wait for an older writer, or that writer may never advance. In the pinned hazard unit, `StallD && !StallE` intentionally generates `FlushE` to insert a bubble; this is **not** a flush of the MAC in D.
- Capture once when the MAC is still valid in D, the accumulator is ready, and there is no downstream hold (`StallE`), reset, or D squash. Do **not** gate capture with `!StallD` or `!FlushE`; the MAC's own read hold makes those conditions false during the intended capture cycle. Give reset and D squash priority over capture or retention. Do not feed the hazard unit's resulting `StallD`/`FlushD` signals back into the combinational read-hold request.
- Consume the snapshot only on a real D→E transfer with no E stall or flush. Otherwise retain the snapshot for the same D instruction; cancel it when that instruction is squashed. The D state needs one valid bit and one XLEN operand register, not a separate architectural accumulator. The saved accumulator and MAC select in E must obey the same enable and clear rules as the other E operands and controls.
- Change only the physical register-file read address (mux outside the file). Keep the logical `Rs1D`, `Rs2D`, and destination IDs derived from the original instruction. In particular, port A reading `rd` in the first phase must not change load-use comparisons, forwarding identities, or what is written back.

## 2. Forwarding and dependency cases

### Phase 1: resolve old `rd` in Decode

The implementation uses **W→D bypass with E/M interlocking**. This avoids a new E→D or M→D timing path and avoids treating partial M-stage data as a final result. Use the existing producer write controls and destination IDs, with squash/validity behavior consistent with the pipeline. The M-stage `IFResultM` is not the final writeback value for every instruction; for example, a load or CSR result comes through the W-stage result selection.

| State for the old-`rd` read | Required action |
|---|---|
| `rd = x0` | Capture zero; ignore producer matches to `x0`. Normal MAC execution still occurs and may retire, but the architectural destination write is discarded. The usual two-phase control still applies. |
| No older in-flight writer | Capture the ordinary port-A read. |
| An older writer is in E | Do not capture. Hold D, let the writer advance, and recheck. This applies even to a ready integer ALU result; there is no E→D bypass. |
| Youngest older writer is in M | Do not capture, even if an older W stage also matches. Wait until the younger value reaches W. This handles loads, CSR reads, multiply/divide, and other late results without a special M bypass for each class. |
| Youngest older writer is in W | Capture the actual final `ResultW`, not a stale register-file read or an intermediate result; use the existing W write eligibility. If W is held, the downstream hold prevents capture until progress is allowed. If that writer traps or is squashed, do not capture on its behalf. |
| Competing E/M/W writers to the same register | Youngest older writer wins: an E match blocks M/W, and an M match blocks W. Never use a ready but superseded value just to avoid a stall. Nonwriting instructions and bubbles must not count as producers. |
| Back-to-back MACs to the same `rd` | Treat the previous MAC as an ordinary older writer. Wait for W. A MAC following another MAC with a different destination must not be blocked by this accumulator dependency unless it actually reads that register. |

Possible future optimization, not implemented or measured: allow **M→D** only for a live, ready result whose M-stage forwarding value is already the final architectural value (for example an ordinary IEU ALU or previous `xqmac8` result, after checking the selector). An E match still blocks it. Do not bypass loads, CSR reads or other late-result classes from `IFResultM` just because their destination matches. Measure both the adjacent-MAC cycle saving and the new timing path before adopting this optimization.

### Phase 2 and downstream consumers

| Case | Required action |
|---|---|
| Producer for `rs1` or `rs2` | Preserve the ordinary decode load-use, CSR-read, MDU, and configured late-result interlocks for the explicit sources. Use normal E-stage M-over-W forwarding for ready values; otherwise use the latched register reads. The accumulator interlock is separate and is only needed until its snapshot is captured. |
| Different producers for the three inputs | Resolve each operand independently. One blocked operand must never cause an older value to be selected for that operand. The saved accumulator cannot be overwritten while waiting on `rs1` or `rs2`. |
| Register overlap | Cover `rd = rs1`, `rd = rs2`, `rs1 = rs2`, and all three equal. Equal nonzero register IDs must observe the same pre-instruction value. No younger instruction can issue while the MAC is in D, and capture waits for the youngest older accumulator writer. Zero explicit operands also read zero. |
| MAC result consumed by a later instruction | Preserve the normal result path and destination identity so that ALU, branch compare, load address, store address/data, requantization, and subsequent MAC explicit sources see the result through ordinary M/W forwarding. A subsequent MAC reading it as old `rd` uses the phase-1 rules above. |
| Normal instruction, disabled MAC, or illegal custom encoding | Do not reserve a read phase or change the normal read addresses. Disabled and unallocated encodings keep normal illegal-instruction handling. `xqrequant8` remains an ordinary two-input instruction. |

## 3. Stall, flush, and precise-state cases

| Case | Required action |
|---|---|
| MAC read hold or an accumulator RAW wait alone | Keep the MAC and its PC in D. Let E/M/W drain, with only the normal bubble entering E. Never accidentally count the first read as an issued instruction. |
| IFU/LSU miss, bus wait, external stall, older divide busy, or WFI wait before capture | Respect propagated stalls; do not capture, advance the read phase, or deadlock the older operation. Re-evaluate readiness when the hold clears. |
| Downstream hold after capture, including one coincident with a dependency clearing | Keep the saved value and valid bit stable until the MAC can issue or is squashed. A held D instruction must not recapture, and releasing a hold must not issue it twice. |
| E or later stage held after issue | Preserve the MAC select, operands, and destination with existing pipeline enables. Do not send a second E→M transfer or retire the instruction twice. |
| Older branch misprediction, trap/interrupt, trap return, CSR write, or fence redirect | Clear a partial D read when D is squashed, irrespective of simultaneous stalls. Use the existing stage-specific flush rules after issue so a killed MAC cannot write back. On replay after a trap, collect the operands again; never reuse a pre-trap snapshot. Verify exception PC and destination preservation. |
| Own D hold versus redirect | A bubble `FlushE` while D stays live must not clear the D snapshot. An actual D squash must clear it. Check the pinned branch predictor's `BPRedirectD` path as well as `BPWrongE`: a fetch-only prediction redirect for another instruction must not be mistaken for a live MAC transfer. |
| Reset in either read phase, or MAC followed by another MAC/no gap | Reset clears pending and in-flight state. After a normal issue or a squash, the next MAC starts in phase 1 and cannot inherit the previous snapshot. |

## 4. Implementation files

| Core source | Patch changes |
|---|---|
| `src/ieu/controller.sv` | Exact RV64 decode, accumulator producer checks, structural hold, capture and issue controls. |
| `src/ieu/datapath.sv` | External register read-address mux, final writeback selection, saved accumulator, and E-stage MAC result mux. |
| `src/ieu/ieu.sv` | Connects the controller and datapath. |
| `src/ieu/regfile.sv` | No changes. |

The [requantization patch](../patches/cvw-xqrequant8.patch) applies after the
MAC patch and uses the standard two-input execution path.

## 5. Verification scope

The [assembly tests](../tests/rtl/xqmac8_core.S) and the
[processor checker](../scripts/check_xqmac8_cvw.py) cover packed arithmetic,
register dependencies and overlap, wrong-path behavior, and disabled or
illegal encodings. The testbench monitor injects stalls before capture,
after capture, and in execute. It checks that the saved accumulator is not
overwritten while held and that an older trap discards a pending capture.

The results below describe the cases actually observed in VCS. The forwarding
and flush cases in Sections 2 and 3 describe the design rules, not a claim
of exhaustive coverage. The [fixed-cache measurements](../EXPERIMENTS.md)
report cycle counts and mapped area and timing separately from correctness.

## 6. Reproduce the implementation and run correctness checks only

Build the test firmware on WSL from the project root. Point `WALLY` at the pinned upstream checkout. The tile verification bundles use separate archive names, have no `mcycle`/`minstret` instrumentation and emit `CVW_TILE_PASS` only after comparing all output bytes.

```bash
bash scripts/build_xqmac8_cvw.sh
CVW_TILE_VERIFY_ONLY=1 bash scripts/build_cvw_conv_tile.sh build/cvw-tile-reference
CVW_TILE_VERIFY_ONLY=1 bash scripts/build_cvw_conv_tile.sh build/cvw-tile-reference --x2
```

On ws41, extract and verify each bundle with `sha256sum -c SHA256SUMS`. In a fresh pinned checkout, apply the MAC patch from the bundle and copy its MAC RTL and `rv64imc_nn` configuration from the bundle's `replacement/` tree to the matching paths. The configuration has 16 KiB I-cache and 16 KiB D-cache. Transfer the requantization patch and `xqrequant8.sv`. Apply the patch after MAC and install the module in `src/ieu/`. Check that `git diff --exit-code HEAD -- src/ieu/regfile.sv` succeeds.

For targeted coverage, install the bundled monitor in `testbench/`. Include it before the testbench's `wallypipelinedsoc` instance, and replace the instance's `.ExternalStall` shorthand with `.ExternalStall(ExternalStall | MacTestStall)`. This is a **testbench-only** change:

```bash
cp "$mac_dir/cvw_xqmac8_2read_check.svh" "$WALLY/testbench/"
sed -i '/^  wallypipelinedsoc /i\  `include "cvw_xqmac8_2read_check.svh"' "$WALLY/testbench/testbench.sv"
sed -i '/^  wallypipelinedsoc /s/\.ExternalStall,/.ExternalStall(ExternalStall | MacTestStall),/' "$WALLY/testbench/testbench.sv"
```

After installing the monitor, load VCS 2022.06 as in the workstation integration guide. In Bash, with `WALLY` exported and `sim_root` an absolute path to a fresh run directory, build the three variants without HPM printing or historical profiling probes:

```bash
mkdir -p "$sim_root"/{off,on,both}
python3 "$WALLY/sim/vcs/run_vcs" compile rv64imc_nn none --wkdir "$sim_root/off"
python3 "$WALLY/sim/vcs/run_vcs" compile rv64imc_nn none --wkdir "$sim_root/on" --define '+define+CVW_XQMAC8'
python3 "$WALLY/sim/vcs/run_vcs" compile rv64imc_nn none --wkdir "$sim_root/both" --define '+define+CVW_XQMAC8+CVW_XQREQUANT8'
```

Run the checker with absolute paths to the three simulator executables:

```bash
python3 "$mac_dir/check_xqmac8_cvw.py" "$off" "$mac" --two-read
python3 "$x2_dir/check_xqmac8_cvw.py" "$mac" "$both" --requant
```

Run `conv_tile_x1` from the untimed tile bundle on `$mac` and `conv_tile_x2` from the untimed X2 bundle on `$both` with `+TEST=none +ElfFile=<absolute path> -no_save`. Run from each extracted bundle directory to keep the ELF and sidecars together. Require exit status zero, both standard Wally success messages, and exactly one `CVW_TILE_PASS mode=X1 outputs=1024` or `CVW_TILE_PASS mode=X2 outputs=1024` line, respectively. The MAC checker also requires coverage of holds before capture, after capture, and in execute, plus an older trap squashing a captured accumulator and a successful W capture.

### Verified results — 2026-12-28

| Check | Result |
|---|---|
| Upstream register file | No diff from the pinned revision, locally and on ws41. |
| VCS 2022.06 builds | Feature-off, MAC-only, and combined all compiled and linked. |
| `xqmac8` instruction and GEMM checks | 1,027 vectors; seven positive checks and two intentional failure controls. |
| Accumulator-read control monitor | Forced stalls before capture, after capture, and in E; older trap squashed a pending accumulator; W→D accumulator capture observed. |
| `xqrequant8` checks | 1,042 vectors; two positive checks and two intentional failure controls. |
| Untimed X1 and X2 convolution | Both matched all 1,024 LiteRT reference bytes. Neither test ELF reads `mcycle` or `minstret`. |

The workstation run is in `~/xqmac8-2read.uusEhS/`; the local verification log archive is `build/xqmac8-two-read-vcs-evidence.tar.gz`.
