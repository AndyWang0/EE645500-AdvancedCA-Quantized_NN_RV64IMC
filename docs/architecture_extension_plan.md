# Fixed-cache architecture extensions: hardware loops and stream prefetch

## Scope and controls

The implemented hardware loop and next-line prefetcher target loop-control overhead and D-cache miss latency in the prepacked X2 reductions. Both preserve the default MAC integration, the upstream register file, and the fixed 16 KiB I-cache and D-cache. Evaluation uses checked CONV and FC kernels and directed RTL programs. The custom Spike build implements the MAC and requantizer but not the hardware-loop setup opcode.

## 1. Hardware loop

- The IFU tracks one non-nested descriptor for bare-metal machine-mode use: start PC, inclusive end
  PC and iterations remaining. An opt-in custom setup instruction reads
  an iteration count from the ordinary first register operand and encodes
  the distance to the end from the instruction after setup. This prototype
  accepts the single encoding `custom-0`, `funct3=2`, `rd=x0`, `imm=16`
  for a body of five fixed 32-bit instructions. The
  instruction writes no integer register and a zero count disarms it.
- The IFU redirects fetch at the descriptor’s end without retiring a branch.
  The redirect tag travels through decode and execute and clears with
  the normal flush controls. An accepted end in execute decrements the
  descriptor exactly once, not on a stalled or killed attempt. An older
  control-flow redirect has priority; do not train the ordinary branch
  predictor from the injected loop redirect. Deactivate on the final end,
  reset, trap, trap return, or CSR/fence redirect.
- This is a leaf-loop extension for the bare-metal workload: the body is
  branch-free and fault-free, runs with interrupts disabled, and cannot
  be nested. The opcode is not privilege-checked; M mode with interrupts
  disabled is the supported firmware contract, not an added decode restriction.
  A fault handler must abandon or restart the operation at its setup;
  resuming partway through a canceled descriptor is unsupported.
  The directed program checks one/four/zero counts, trap cancellation and ordinary execution after the loop.
- Use the same hand-scheduled `ld`, `ld`, pointer advances and `xqmac8`
  in both X2 versions. The control retires a software loop counter and
  backedge. The extension replaces those with the one-time setup. This
  separates the hardware-loop effect from changing the dot-product body.

## 2. Sequential line prefetch

- The controller detects consecutive demand fills in cacheable physical RAM
  and predicts the next line within the same 4 KiB page. It issues only when
  the shared LSU bus controller is idle and no demand is waiting. Requests
  are restricted to machine-mode RAM without active PMP regions or
  address translation. No new data array: keep the prefetched line in the
  **existing** LSU line-fill buffer and add only address/valid/control
  state. No prefetch allocation or cache replacement before demand.
- A read miss on a buffered line consumes it through the existing fill
  handshake. Demand traffic takes priority over an unlaunched prefetch;
  an already accepted burst drains before a conflicting demand proceeds.
  Ignore/discard speculative data after a store, flush or protection
  change. A normal demand may overwrite an unused buffered line. After a
  demand fill, leave the buffer alone through the cache's fill handshake.
- The standalone test covers training, demand priority, store and flush invalidation, late demand, and page/RAM boundaries. The matched kernel tests measure launch/use counts, accuracy, demand-miss coverage, read traffic, and cycles.

## 3. Evaluation and evidence

The four configurations are X2 without either feature, loops only, prefetch only, and both. All use identical 16 KiB caches and checked model fixtures. Measure firmware kernel cycle and retirement deltas separately from whole-test counters. Evaluate loop redirects and retirement, prefetch accuracy and coverage, added memory traffic, and SAED32 area and pre-layout timing. The completed measurements and power analysis are in [EXPERIMENTS.md](../EXPERIMENTS.md#hardware-loops-and-weight-stream-prefetch), and the [public CSVs](../results/tables/architecture_extensions/) contain the data.

## Implementation and reproduction

Use Steps 4–6 of the [root runbook](../README.md#reproduce-the-experiments). The
architecture harness reuses the same reference inputs for each variant and
expects the following matrix:

| Case | Firmware built with `RESNET18_ARCH_EVAL` | RTL feature switches |
|---|---|---|
| Control | `control` | Neither |
| Loops | `loop` | `CVW_XQLOOP` |
| Prefetch | `control` | `CVW_XQSTREAM` |
| Both | `loop` | `CVW_XQLOOP` and `CVW_XQSTREAM` |

Both MAC and requantization remain enabled in every case. Use the matching
DDC and workload SAIF for power. The
[measurement protocol](cvw_final_reproduction.md#4-measure-the-architecture-extensions)
defines the counter scopes, and the root runbook includes the independent
Verilator cross-check.

## Validation status

Both extensions are implemented and the evaluation is complete. VCS T-2022.06 passed the eight LiteRT-checked runs and the directed loop
programs. Local Verilator matched every reported performance counter;
the standalone stream test also passed. All four whole-core SAED32
mappings, the setup/hold sweeps, and the eight activity-based power
estimates completed. Review the
[performance, area, timing and power results](../EXPERIMENTS.md#hardware-loops-and-weight-stream-prefetch)
before selecting a feature combination: the prefetch-enabled mappings
have unresolved design-rule violations and are not signoff netlists.
