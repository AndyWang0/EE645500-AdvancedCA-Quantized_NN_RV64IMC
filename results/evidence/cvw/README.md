# CV-Wally evidence

- [Simulation](simulation/) contains the checked tile runs, directed/random
  instruction tests and expected-failure controls, HPM and split-fetch logs,
  the SRAM-model checks, and firmware build information. `CVW_BENCH` values
  are hexadecimal kernel-window counters; HPM counts are whole-test totals.
- [Firmware](firmware/) contains the three archives used by the VCS
  harnesses. Each archive includes a SHA-256 manifest. The four archived
  convolution ELFs are byte-identical to the measured builds.
- [IEU](ieu/) contains Design Compiler area, QoR and timing reports for
  the integer execution unit. They are not full-core reports.
- [Cached core](cached-core/) contains the complete matched 16 KiB
  SRAM-backed baseline/X1/X2 area, QoR, timing, reference, and design
  checks from ws41, plus the actual run script and RTL provenance.

The [final tables](../../tables/) contain the extracted figures. See the
[reproduction guide](../../../docs/cvw_final_reproduction.md) for tool
versions, setup, and the distinction between measurement windows. Licensed
EDA tools, libraries, mapped design databases and simulator executables
are not included.
