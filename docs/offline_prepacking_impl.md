# Reproduce offline weight prepacking

Offline prepacking moves repeated weight-byte assembly out of the X1/X2 inner loop. The current path supports both convolution (OHWI) and fully connected (OI) weights. B0, B1 and the independent synthetic GEMM are unchanged. Activation packing remains at runtime.

## Exported format and software path

The [LiteRT exporter](../scripts/export_litert_model.py) emits `resnet18_packed_weights.h` only when requested. Each output row or channel is independent, with `K // 8` aligned 64-bit words. Lane `i` occupies bits `8*i+7:8*i`, matching `xq_pack_i8`. The [executor](../src/benchmarks/resnet18_b0_executor.c) pairs each aligned weight word with one packed activation word. It retains original signed bytes for scalar tails and fallback. No word crosses an output row or channel. For example, the first convolution's 147-element reduction has 18 packed words and three scalar tail elements. Bias, input zero-point correction, padding, and the wide-shift requantization fallback are unchanged.

## Matched Spike comparison

Follow the host preparation and Spike commands in the
[root runbook](../README.md#3-run-the-isa-tests-and-spike-experiments).
The exporter’s `--prepack-weights` option creates the additional header.
The firmware’s `RESNET18_PREPACK_WEIGHTS` switch selects whether to use it.
Use separate build and result directories for runtime and offline modes.

Require all 38 runtime INT8 tensors to match the same host reference. Compare instruction counts within each custom mode. Since the offline run selects only X1 and X2, compute comparisons against B0 using the separate runtime B0 row rather than assuming the selective runner included it. Preserve hashes, histograms, disassembly and firmware sizes. The current FC-aware X1/X2 runs each execute 226,458,112 custom MACs independently of weight layout. X2 still executes 2,384,360 custom requantizations.

## Fixed-cache RTL comparison

Follow the [fixed-cache VCS workflow](cvw_final_reproduction.md#3-measure-convolution-and-fc-with-vcs) for firmware switches, simulator defines and output checks. Compare runtime vs. offline X1 and runtime vs. offline X2 with the same fixture and 16 KiB caches. The separate CONV alignment comparison sets `CVW_TILE_ALIGN_LOOPS=1` on both members of each pair. Review the emitted load instructions rather than assuming fewer load instructions mean fewer weight bytes or cache fills.

The [earlier CONV-only study](../results/tables/prepacking/) and [current CONV/FC study](../results/tables/fully_connected/) are separate experiments. The current study includes packed FC in both runtime and offline full-model Spike runs. Offline packing raises loadable image size because the original bytes remain. Use [the experiment record](../EXPERIMENTS.md) for the measured performance, image sizes, timing and activity-based power. The software layout does not change the hardware area for a given ISA configuration.
