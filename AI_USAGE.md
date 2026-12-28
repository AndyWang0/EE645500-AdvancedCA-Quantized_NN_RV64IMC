# AI Assistance Disclosure

OpenAI Codex was used to assist with implementation, verification, analysis, and documentation for this project.

## Scope of assistance

- **Firmware and tooling:** Codex helped refactor the shared scalar and custom-instruction convolution paths, implement offline weight prepacking and packed fully connected computation, and improve the benchmark runners, result checkers, and reproduction scripts.
- **RTL and verification:** Codex helped implement and test CV-Wally requantization, the two-phase operand read for `xqmac8`, hardware loops, and next-line prefetching. It also assisted with directed tests, reference-vector generation, and testbench monitors for operand capture, forwarding, stalls, and traps.
- **Experiment analysis and writing:** Codex helped run and interpret Spike and RTL experiments, collect and compare synthesis, timing, and sampled power results, and draft reproduction guides.

## Verification and limits

Reported results are based on executed tests and recorded tool outputs, not on AI estimates. Verification included host tests, directed and seeded-random instruction tests, bit-for-bit comparison with the frozen LiteRT reference, Spike instruction profiling, and reference-checked CV-Wally RTL runs. The hardware-cost analysis used Synopsys Design Compiler with SAED32 libraries. The reported clock limits are pre-layout timing estimates, and the power results cover sampled activity. No end-to-end RTL inference speedup, dataset accuracy result, or silicon power result is claimed.

The project author is responsible for reviewing the submitted work and its claims. See the [reproduction runbook](README.md), [ISA and software design](DESIGN.md), and [experiment record](EXPERIMENTS.md) for commands, measurement scopes, and limitations.
