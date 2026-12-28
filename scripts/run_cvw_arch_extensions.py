#!/usr/bin/env python3
"""Measure fixed-cache X2 control/loop/stream/combined reference fixtures."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

from check_xqmac8_cvw import check_log
from run_prepacking_vcs import BENCHMARK, HPM_FIELDS


VARIANTS = ("control", "loop", "stream", "both")
WORKLOADS = ("conv", "fc")
FIELDS = ("setup", "backedges", "issued", "filled", "useful", "read_beats", "write_beats",
          "branch_redirect_cycles")


def measure(root, out, workload, variant, verilator, timeout):
    hardware_loop = variant in ("loop", "both")
    bundle = (root / workload / ("loop" if hardware_loop else "control")).resolve()
    elf = bundle / "conv_tile_x2"
    simulator = root / f"sim-{variant}" / ("Vtestbench" if verilator else "sim_out")
    fixture = json.loads((bundle / "fixture.json").read_text())
    outputs = fixture["outputs"]
    log = out / f"{workload}-{variant}.log"
    command = [str(simulator), "+TEST=none", f"+ElfFile={elf}"]
    if not verilator:
        command.append("-no_save")
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(command, cwd=bundle, stdout=stream, stderr=subprocess.STDOUT,
                       timeout=timeout, check=True)
    text = log.read_text(encoding="utf-8", errors="replace")
    records = BENCHMARK.findall(text)
    arch = re.findall(r"^CVW_ARCH " + " ".join(f"{field}=(\\d+)" for field in FIELDS) + "$", text, re.M)
    counters = {int(index): int(value) for index, value in
                re.findall(r"^Cnt\[\s*(\d+)\]\s*=\s*(\d+)\b", text, re.M)}
    if (not check_log(text, elf, True) or len(records) != 1 or len(arch) != 1 or
            not HPM_FIELDS.keys() <= counters.keys()):
        raise ValueError(f"Missing checked RTL result or counters: {log}")
    mode, cycles, instret, count = records[0]
    cycles, instret = int(cycles, 16), int(instret, 16)
    if mode != "X2" or int(count) != outputs or not 0 < instret <= cycles:
        raise ValueError(f"Inconsistent checked RTL result: {log}")
    events = dict(zip(FIELDS, map(int, arch[0])))
    groups = fixture["logical_macs"] // (outputs * 8)
    expected = (outputs, outputs * (groups - 1)) if hardware_loop else (0, 0)
    if (events["setup"], events["backedges"]) != expected:
        raise ValueError(f"Incorrect loop setup/backedge counts: {log}")
    if not 0 <= events["useful"] <= events["filled"] <= events["issued"]:
        raise ValueError(f"Inconsistent stream events: {log}")
    if variant not in ("stream", "both") and events["issued"]:
        raise ValueError(f"Disabled stream issued a request: {log}")
    print(f"{workload}/{variant}: {outputs} outputs checked; {cycles} cycles; {events}", flush=True)
    return dict(workload=workload, variant=variant, dcache_kib=16, outputs=outputs,
                logical_macs=fixture["logical_macs"], cycles=cycles, instret=instret,
                cpi=f"{cycles / instret:.6f}",
                elf_sha256=hashlib.sha256(elf.read_bytes()).hexdigest(), **events,
                **{field: counters[index] for index, field in HPM_FIELDS.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=WORKLOADS)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--verilator", action="store_true")
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    for work in args.workloads:
        control = (root / work / "control" / "fixture.json").read_bytes()
        if (root / work / "loop" / "fixture.json").read_bytes() != control:
            raise ValueError(f"Mismatched reference fixtures for {work}")
    out.mkdir()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        tasks = [pool.submit(measure, root, out, work, variant, args.verilator, args.timeout)
                 for work in args.workloads for variant in args.variants]
        rows = [task.result() for task in tasks]
    with (out / "architecture.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
