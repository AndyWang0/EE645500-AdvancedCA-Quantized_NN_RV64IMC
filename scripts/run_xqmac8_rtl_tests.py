#!/usr/bin/env python3
"""Compile the arithmetic unit, check reference vectors, and test failure paths."""

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if __package__:
    from .gen_xqmac8_vectors import build_vectors, write_vectors
else:
    from gen_xqmac8_vectors import build_vectors, write_vectors

ROOT = Path(__file__).resolve().parents[1]


def execute(command, log, timeout):
    with log.open("w") as stream:
        try:
            result = subprocess.run(command, cwd=log.parent, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"Timeout: {log}") from error
    return result.returncode, log.read_text(errors="replace")


def validate_result(code, output, count, expected_failure=None):
    """Use explicit TB outcomes: $fatal is not a portable process exit code."""
    lines = output.splitlines()
    passes = [line for line in lines if line.startswith("PASS xqmac8")]
    failures = [line for line in lines if line.startswith("FAIL xqmac8")]
    if expected_failure is None:
        fatal = re.search(r"^(?:Fatal:|FATAL:|Error(?:-\[[^]]+\])?:)", output, re.M | re.I)
        if code != 0 or passes != [f"PASS xqmac8 vectors={count}"] or failures or fatal:
            raise RuntimeError(f"Reference failed ({code}): {output[-4000:]}")
    else:
        prefix = f"FAIL xqmac8 {expected_failure}"
        matched = len(failures) == 1 and (
            failures[0] == prefix or failures[0].startswith(prefix + " "))
        if code < 0 or passes or not matched:
            raise RuntimeError(f"Negative control did not report {expected_failure!r} "
                               f"(status {code}): {output[-4000:]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", choices=("auto", "vcs", "iverilog"), default="auto")
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build/xqmac8_unit")
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be finite and positive")
    simulator = args.sim
    if simulator == "auto":
        simulator = "vcs" if shutil.which("vcs") else "iverilog"
    tool = shutil.which(os.environ.get("IVERILOG", "iverilog") if simulator == "iverilog" else "vcs")
    if not tool:
        parser.error(f"{simulator} is not available; configure its executable first")
    args.build_dir.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run.", dir=args.build_dir.resolve()))
    print(f"Simulator: {simulator}; evidence: {run}", flush=True)
    source = ROOT / "src/rtl/xqmac8.sv"
    bench = ROOT / "tests/rtl/tb_xqmac8.sv"
    executable = run / "simv"
    libdir = os.environ.get("IVERILOG_LIBDIR")
    if simulator == "vcs":
        compile_cmd = [tool, "-full64", "-sverilog", "-timescale=1ns/1ps", "-top", "tb_xqmac8",
                       str(source), str(bench), "-o", str(executable)]
        run_cmd = [str(executable)]
    else:
        vvp = shutil.which(os.environ.get("VVP", "vvp"))
        if not vvp:
            parser.error("vvp is not available")
        compile_cmd = [tool, *(["-B", libdir] if libdir else []), "-g2012",
                       "-s", "tb_xqmac8", "-o", str(executable), str(source), str(bench)]
        run_cmd = [vvp, *(["-M", libdir] if libdir else []), str(executable)]
    code, output = execute(compile_cmd, run / "compile.log", args.timeout)
    if code != 0:
        raise RuntimeError(f"Compilation failed ({code}): {output[-4000:]}")
    vectors = build_vectors()
    normal = run / "xqmac8_vectors.txt"
    write_vectors(normal, vectors)
    wrong = list(vectors)
    acc, a, w, expected = wrong[0]
    wrong[0] = acc, a, w, expected ^ 1
    write_vectors(run / "wrong.txt", wrong)
    write_vectors(run / "truncated.txt", vectors[:-1])
    (run / "malformed.txt").write_text("not-a-vector\n")
    (run / "empty.txt").write_text("")
    cases = [("reference", normal, None),
             ("wrong", run / "wrong.txt", "mismatch case=0"),
             ("truncated", run / "truncated.txt", f"count expected={len(vectors)} actual={len(vectors)-1}"),
             ("malformed", run / "malformed.txt", "malformed after=0"),
             ("empty", run / "empty.txt", f"count expected={len(vectors)} actual=0"),
             ("missing", run / "absent.txt", "open")]
    results = {}
    for name, path, expected_failure in cases:
        code, output = execute([*run_cmd, f"+VECTORS={path}", f"+COUNT={len(vectors)}"],
                               run / f"{name}.log", args.timeout)
        validate_result(code, output, len(vectors), expected_failure)
        results[name] = {"exit_status": code, "expected_pass": expected_failure is None,
                         "expected_failure": expected_failure}
        print(f"{name}: {'PASS' if expected_failure is None else 'rejected as expected'}", flush=True)
    manifest = {"simulator": simulator, "compile_command": compile_cmd,
                "run_command": run_cmd, "vector_count": len(vectors),
                "seed": "0x2d5a5a1234567890", "cases": results,
                "sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in (source, bench, ROOT / "scripts/gen_xqmac8_vectors.py",
                                        Path(__file__).resolve())},
                "vectors_sha256": hashlib.sha256(normal.read_bytes()).hexdigest()}
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"PASS: {len(vectors)} RTL vectors and five failure controls")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
