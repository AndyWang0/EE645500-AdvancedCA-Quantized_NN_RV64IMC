#!/usr/bin/env python3
"""Summarize a checked convolution tile's Spike mix and cache-line crossings."""

import argparse
import json
from pathlib import Path
import sys

from analyze_histogram import (INSTRUCTION_RE, check_coverage, read_disassembly,
                               read_histogram, summarize)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("histogram", type=Path)
    parser.add_argument("disassembly", type=Path)
    parser.add_argument("status", type=Path, help="Spike exit status from the checked tile ELF")
    args = parser.parse_args()
    # This ELF reaches a successful tohost exit only after its 1024-byte
    # comparison. Spike does not reliably display the VCS console record.
    if args.status.read_text().strip() != "0":
        parser.error("checked tile ELF did not exit successfully")
    counts = read_histogram(args.histogram)
    instructions, _ = read_disassembly(args.disassembly)
    check_coverage(counts, instructions)
    total, mix, custom = summarize(counts, instructions)
    crossings = 0
    for line in args.disassembly.read_text().splitlines():
        match = INSTRUCTION_RE.match(line)
        if match and len(match[2]) == 8:
            pc = int(match[1], 16)
            if pc % 64 == 62:
                crossings += counts.get(pc, 0)
    json.dump(dict(instructions=total, loads=mix["load"], stores=mix["store"],
                   integer=mix["integer"], multiply=mix["multiply"], branches=mix["branch"],
                   xqmac8=custom["xqmac8"], xqrequant8=custom["xqrequant8"],
                   retired_line_crossings=crossings), sys.stdout)
    print()


if __name__ == "__main__":
    main()
