#!/usr/bin/env python3
"""Run the checked convolution images under ws41 VCS."""

import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from check_xqmac8_cvw import check_log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("off", type=Path)
    parser.add_argument("on", type=Path)
    parser.add_argument("--x2-only", action="store_true",
                        help="run only X2 on the second simulator; preserve prior baseline measurements")
    parser.add_argument("--timeout", type=int, default=600, help="seconds per image")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    off, on = args.off.resolve(), args.on.resolve()
    if not all(path.is_file() and os.access(path, os.X_OK) for path in (off, on)):
        parser.error("both VCS executables must exist and be executable")
    if off.samefile(on):
        parser.error("use separate feature-disabled and feature-enabled builds")
    bundle = Path(__file__).resolve().parent
    results = Path(tempfile.mkdtemp(prefix="bench-results.", dir=bundle))
    print(f"Logs: {results}", flush=True)
    (results / "environment.txt").write_text(
        f"host={os.uname().nodename}\nWALLY={os.environ.get('WALLY', '')}\noff={off}\non={on}\n"
    )
    rows = []
    variants = (
        ("B0", "conv_tile_b0", off),
        ("B1", "conv_tile_b1", off),
        ("X1", "conv_tile_x1", on),
    )
    if args.x2_only:
        variants = (("X2", "conv_tile_x2", on),)
    for mode, elf_name, simulator in variants:
        elf = bundle / elf_name
        log = results / f"{mode}.log"
        with log.open("w") as stream:
            try:
                run = subprocess.run([str(simulator), "+TEST=none", f"+ElfFile={elf}", "-no_save"],
                                     cwd=bundle, stdout=stream, stderr=subprocess.STDOUT,
                                     timeout=args.timeout)
            except subprocess.TimeoutExpired:
                sys.exit(f"{mode}: timeout; see {log}")
        output = log.read_text(errors="replace")
        if run.returncode != 0 or "CVW_BENCH_FAIL" in output or not check_log(output, elf, True):
            sys.exit(f"{mode}: failed validation (process status {run.returncode}); see {log}")
        records = [line for line in output.splitlines() if line.startswith("CVW_BENCH ")]
        match = re.fullmatch(
            rf"CVW_BENCH mode={mode} cycles=(0x[0-9a-f]{{16}}) instret=(0x[0-9a-f]{{16}})"
            r" outputs=1024 sample_cycles=(0x[0-9a-f]{16}) sample_instret=(0x[0-9a-f]{16})",
            records[0] if len(records) == 1 else "",
        )
        if not match:
            sys.exit(f"{mode}: missing or malformed counter record; see {log}")
        cycles, instret, sample_cycles, sample_instret = (int(x, 16) for x in match.groups())
        if cycles <= sample_cycles or instret <= sample_instret:
            sys.exit(f"{mode}: implausible counter deltas; see {log}")
        rows.append({"mode": mode, "cycles": cycles, "instret": instret, "outputs": 1024,
                     "cycles_per_output": cycles / 1024, "instret_per_output": instret / 1024,
                     "cpi": cycles / instret, "sample_cycles": sample_cycles,
                     "sample_instret": sample_instret})
        print(f"{mode}: PASS; cycles={cycles}, instret={instret}, CPI={cycles / instret:.4f}", flush=True)
    with (results / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for old, new in zip(rows, rows[1:]):
        print(f"{old['mode']} -> {new['mode']} cycle speedup: {old['cycles'] / new['cycles']:.4f}x")
    print(f"Summary: {results / 'summary.csv'}")


if __name__ == "__main__":
    main()
