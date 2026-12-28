#!/usr/bin/env python3
"""Check CVW's single-ELF testbench messages as well as process status."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


# The last two are deliberate control failures: both builds must differ.
CASES = (
    ("off", "scalar", True), ("off", "disabled", True),
    ("on", "scalar", True), ("on", "mac", True),
    ("on", "bad_funct3", True), ("on", "bad_funct7", True),
    ("on", "gemm", True), ("off", "mac", False), ("on", "disabled", False),
)
REQUANT_CASES = (
    ("off", "requant_disabled", True), ("on", "requant", True),
    ("off", "requant", False), ("on", "requant_disabled", False),
)


def check_log(output, elf, should_pass):
    success = "SUCCESS! All tests ran without failures."
    passed = f"{elf} succeeded."
    failed = f"{elf} failed."
    if re.search(r"^\s*(?:Error:|Fatal:|FAILURE:|%Error|\$fatal)", output, re.I | re.M):
        return False
    if should_pass:
        return (output.count(passed) == 1 and output.count(success) == 1
                and "FAIL:" not in output and "Error on test" not in output
                and failed not in output)
    return (f"Error on test {elf}: tohost = 3 (test exit code 1)" in output
            and failed in output and re.search(r"FAIL:\s+1 test programs had errors", output)
            and success not in output and passed not in output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("off", type=Path, help="feature-disabled simulator executable")
    parser.add_argument("on", type=Path, help="feature-enabled simulator executable")
    parser.add_argument("--verilator", action="store_true", help="omit VCS -no_save")
    parser.add_argument("--requant", action="store_true",
                        help="check the X2 bundle with MAC-only and MAC+requant simulators")
    parser.add_argument("--two-read", action="store_true",
                        help="require stall and trap coverage from the two-read VCS testbench monitor")
    parser.add_argument("--timeout", type=int, default=120, help="seconds per program")
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("timeout must be positive")
    images = Path(__file__).resolve().parent
    tools = {"off": args.off.resolve(), "on": args.on.resolve()}
    if not all(os.access(path, os.X_OK) and path.is_file() for path in tools.values()):
        parser.error("both simulators must be executable")
    if tools["off"].samefile(tools["on"]):
        parser.error("use separate disabled and enabled builds")
    evidence = Path(tempfile.mkdtemp(prefix="results.", dir=images))
    print(f"Logs: {evidence}", flush=True)
    cases = REQUANT_CASES if args.requant else CASES
    for mode, name, should_pass in cases:
        elf = images / name
        command = [str(tools[mode]), "+TEST=none", f"+ElfFile={elf}"]
        if not args.verilator:
            command.append("-no_save")
        two_read_check = args.two_read and mode == "on" and name == "mac"
        if two_read_check:
            command.append("+XqmacTwoReadCheck")
        log = evidence / f"{mode}-{name}.log"
        with log.open("w") as stream:
            try:
                status = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                        timeout=args.timeout, cwd=images).returncode
            except subprocess.TimeoutExpired:
                sys.exit(f"Timeout: {log}")
        output = log.read_text(errors="replace")
        if status or not check_log(output, elf, should_pass):
            sys.exit(f"Unexpected result (process status {status}): {log}")
        if two_read_check and output.count("XQMAC_2READ_CHECKS PASS:") != 1:
            sys.exit(f"Incomplete two-read coverage: {log}")
        print(mode, name, "PASS" if should_pass else "rejected as expected", flush=True)
    positive = sum(should_pass for _, _, should_pass in cases)
    print(f"PASS: {positive} CVW checks and {len(cases) - positive} intentional failures")


if __name__ == "__main__":
    main()
