#!/usr/bin/env python3
"""Distinguish completed CV-Wally inference from a partial or timed-out trial."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import re
import sys

from check_xqmac8_cvw import check_log


COUNTERS = ("cycles", "instret", "load_stalls", "dcache_accesses", "dcache_misses", "dcache_stalls")
RESULT = re.compile(r"^CVW_MODEL " + " ".join(f"{name}=0x([0-9a-f]{{16}})" for name in COUNTERS) + "$", re.M)
PROGRESS = re.compile(r"^CVW_MODEL_PROGRESS cycles=(\d+) instret=(\d+) pc=([0-9a-f]+)$", re.M)


def summarize(log, status, mode, start, finish):
    date_format = "%Y-%m-%dT%H:%M:%S%z"
    wall_time = (datetime.strptime(finish, date_format) - datetime.strptime(start, date_format)).total_seconds()
    if wall_time < 0:
        raise ValueError("workstation finish time precedes start time")
    progress = PROGRESS.findall(log)
    if any(int(previous[0]) >= int(current[0]) or int(previous[1]) > int(current[1])
           for previous, current in zip(progress, progress[1:])):
        raise ValueError("non-monotonic reset-to-now progress counters")
    last = progress[-1] if progress else ("", "", "")
    row = dict(mode=mode.upper(), status="failed", exit_status=status, wall_seconds=int(wall_time),
               validated_tensors="", **dict.fromkeys(COUNTERS, ""), cpi="",
               last_progress_cycles=last[0], last_progress_instret=last[1],
               last_progress_pc=f"0x{last[2]}" if last[2] else "")
    if status in (124, 137):
        row["status"] = "timeout"
        return row
    if status != 0:
        return row

    elf_paths = re.findall(r"^(\S+/resnet18_" + re.escape(mode) + r") succeeded\.", log, re.M)
    counters = RESULT.findall(log)
    if (len(elf_paths) != 1 or not check_log(log, elf_paths[0], True) or len(counters) != 1
            or log.splitlines().count("CVW_MODEL_BEGIN") != 1
            or log.splitlines().count("RESNET18_PASS tensors=38") != 1):
        raise ValueError("VCS did not produce one checked full-model completion")
    values = dict(zip(COUNTERS, (int(value, 16) for value in counters[0])))
    if not 0 < values["instret"] <= values["cycles"]:
        raise ValueError("impossible inference counter deltas")
    row.update(values, status="completed", validated_tensors=38,
               cpi=f"{values['cycles'] / values['instret']:.6f}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mode", choices=("b0", "b1", "x1", "x2"), default="x2")
    args = parser.parse_args()
    path = args.directory / args.mode
    row = summarize(path.with_name(path.name + "-vcs.log").read_text(errors="replace"),
                    int(path.with_suffix(".status.txt").read_text()), args.mode,
                    path.with_suffix(".started.txt").read_text().strip(),
                    path.with_suffix(".finished.txt").read_text().strip())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
    writer.writeheader()
    writer.writerow(row)


if __name__ == "__main__":
    main()
