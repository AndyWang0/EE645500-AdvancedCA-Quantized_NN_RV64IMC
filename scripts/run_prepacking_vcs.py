#!/usr/bin/env python3
"""Run matched, reference-checked tiles on the two-read CV-Wally builds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess

from check_xqmac8_cvw import check_log


CASES = (
    ("runtime", "b0", "off"), ("runtime", "b1", "off"),
    ("runtime", "x1", "on"), ("runtime", "x2", "both"),
    ("prepacked", "x1", "on"), ("prepacked", "x2", "both"),
    ("runtime-aligned", "x1", "on"), ("runtime-aligned", "x2", "both"),
    ("prepacked-aligned", "x1", "on"), ("prepacked-aligned", "x2", "both"),
)
POWER_CASES = CASES[:6]
BENCHMARK = re.compile(
    r"^CVW_BENCH mode=(B[01]|X[12]) cycles=(0x[0-9a-f]{16}) "
    r"instret=(0x[0-9a-f]{16}) outputs=(\d+) sample_cycles=0x[0-9a-f]{16} "
    r"sample_instret=0x[0-9a-f]{16}$", re.M,
)
HPM_FIELDS = {
    0: "whole_test_cycles", 2: "whole_test_instret", 6: "bp_wrong",
    11: "load_stall", 12: "store_stall", 13: "dcache_access", 14: "dcache_miss",
    15: "dcache_stall_cycles", 16: "icache_access", 17: "icache_miss",
    18: "icache_stall_cycles",
}


def run_case(root, output, timeout, expected_outputs, activity, reuse_logs, case, architecture=False):
    layout, mode, simulator = case
    bundle = layout + ("-x2" if mode == "x2" else "")
    if architecture:
        workload = "fc" if expected_outputs == 1000 else "conv"
        firmware = "loop" if simulator in ("loop", "both") else "control"
        bundle = f"{workload}/{firmware}"
    elf = root / bundle / f"conv_tile_{mode}"
    executable = root / f"sim-{simulator}" / "sim_out"
    label = f"{layout}-{mode}-16"
    log = output / f"{label}.log"
    command = [str(executable), "+TEST=none", f"+ElfFile={elf}", "-no_save"]
    if activity:
        start, end = elf.with_suffix(".activity-window").read_text().split()
        vcd = output / f"{label}.vcd"
        command.extend([f"+XqActivityStart={start}", f"+XqActivityEnd={end}", f"+XqActivityFile={vcd}"])
    status = 0
    if not reuse_logs:
        with log.open("w", encoding="utf-8") as stream:
            status = subprocess.run(command, cwd=elf.parent, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=timeout).returncode
    transcript = log.read_text(encoding="utf-8", errors="replace")
    records = BENCHMARK.findall(transcript)
    if (status or not check_log(transcript, elf, True)
            or (reuse_logs and not re.search(r"^\s*CPU Time:", transcript, re.M))
            or len(records) != 1 or records[0][0] != mode.upper()
            or int(records[0][3]) != expected_outputs):
        raise ValueError(f"Missing checked benchmark completion: {log}")
    cycles, instret = (int(value, 16) for value in records[0][1:3])
    counters = {int(index): int(value) for index, value in
                re.findall(r"^Cnt\[\s*(\d+)\]\s*=\s*(\d+)\b", transcript, re.M)}
    spill = set(re.findall(r"^CVW_FETCH_SPILL cycles=(\d+)$", transcript, re.M))
    if not HPM_FIELDS.keys() <= counters.keys() or len(spill) != 1 or not 0 < instret <= cycles:
        raise ValueError(f"Missing or inconsistent counter evidence: {log}")
    window = ""
    if activity:
        windows = re.findall(r"^CVW_ACTIVITY_DONE start_ns=(\d+) stop_ns=(\d+)$", transcript, re.M)
        if len(windows) != 1 or not vcd.is_file() or vcd.stat().st_size == 0:
            raise ValueError(f"Missing waveform or activity window: {log}")
        begin, end = map(int, windows[0])
        window = end - begin
        with vcd.open("rb") as stream:
            scale = re.search(rb"\$timescale\s+(\d+)\s*(fs|ps|ns)\s+\$end", stream.read(4096))
            if not scale:
                raise ValueError(f"Unexpected VCD timescale: {vcd}")
        ticks, remainder = divmod({b"fs": 1000000, b"ps": 1000, b"ns": 1}[scale[2]], int(scale[1]))
        if remainder or not ticks:
            raise ValueError(f"Cannot express nanosecond window boundaries in VCD ticks: {vcd}")
        if window != 8192 * 16:
            raise ValueError(f"Unexpected activity duration: {log}")
        # Converter bounds are in VCD ticks, which may be finer than the
        # testbench's precision when technology models set a timescale.
        saif = output / f"{label}.saif"
        with (output / f"{label}.convert.log").open("w") as stream:
            subprocess.run([os.environ.get("VCD2SAIF", "vcd2saif"), "-input", str(vcd),
                            "-output", str(saif), "-64", "-time", str(ticks * begin), str(ticks * end)],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        with saif.open() as stream:
            header = stream.read(4096)
        duration = re.search(r"\(DURATION\s+(\d+(?:\.\d+)?)\)", header)
        if not duration or float(duration[1]) != ticks * window or "(INSTANCE" not in header:
            raise ValueError(f"Unexpected SAIF coverage window: {saif}")
        vcd.unlink()  # The validated, bounded SAIF and converter log are retained.
    print(f"{label}: {expected_outputs} outputs checked, {cycles} cycles", flush=True)
    return dict(layout=layout, mode=mode.upper(), dcache_kib=16, outputs=expected_outputs,
                cycles=cycles, instret=instret, cpi=f"{cycles / instret:.6f}",
                cycles_per_output=f"{cycles / expected_outputs:.6f}",
                instructions_per_output=f"{instret / expected_outputs:.6f}",
                activity_window_ns=window,
                elf_sha256=hashlib.sha256(elf.read_bytes()).hexdigest(),
                fetch_spill_cycles=int(spill.pop()),
                **{field: counters[index] for index, field in HPM_FIELDS.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing firmware bundles and simulators")
    parser.add_argument("output", type=Path, help="new directory for logs and summary")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=5400, help="seconds per simulation")
    parser.add_argument("--fc", action="store_true", help="check the full 1000-output FC operator")
    parser.add_argument("--activity", action="store_true", help="measure a bounded kernel activity sample at 16 ns")
    parser.add_argument("--architecture", action="store_true",
                        help="sample the four X2 architecture configurations using the architecture fixture layout")
    parser.add_argument("--reuse-logs", action="store_true",
                        help="validate completed VCS logs and convert existing waveforms without rerunning")
    args = parser.parse_args()
    if args.architecture and not args.activity:
        parser.error("--architecture requires --activity; use run_cvw_arch_extensions.py for cycle results")
    root, output = args.root.resolve(), args.output.resolve()
    if not args.reuse_logs:
        output.mkdir()
    cases = POWER_CASES if args.fc else (CASES[:2] + CASES[4:6] if args.activity else CASES)
    if args.architecture:
        cases = [(variant, "x2", variant) for variant in ("control", "loop", "stream", "both")]
    outputs = 1000 if args.fc else 1024
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(lambda case: run_case(root, output, args.timeout, outputs, args.activity,
                                                   args.reuse_logs, case, args.architecture), cases))
    with (output / "cvw_tile.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
