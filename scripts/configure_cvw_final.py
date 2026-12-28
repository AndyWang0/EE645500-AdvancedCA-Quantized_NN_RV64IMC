#!/usr/bin/env python3
"""Derive matched synthesis and cache-experiment configurations from rv64imc_nn."""

import argparse
import re
from pathlib import Path


def replace_parameter(config, name, value):
    pattern = rf"(\b{name}\s*=\s*)[^;]+;"
    config, count = re.subn(pattern, lambda match: f"{match[1]}{value};", config)
    if count != 1:
        raise ValueError(f"Expected one definition of {name}, found {count}")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cvw", type=Path, help="patched CV-Wally checkout")
    parser.add_argument("--saed32-adapters", type=Path,
                        help="install cache-only SAED32 adapters for mapping and macro-model tests")
    parser.add_argument("--fixed-cache-only", action="store_true",
                        help="configure only the existing 16 KiB core, without generating historical variants")
    args = parser.parse_args()
    directory = args.cvw / "config"
    source = (directory / "rv64imc_nn" / "config.vh").read_text()
    variants = {} if args.fixed_cache_only else {
        "rv64imc_nn_cost": {"ICACHE_SUPPORTED": "0", "DCACHE_SUPPORTED": "0"},
        "rv64imc_nn_d64": {"DCACHE_WAYSIZEINBYTES": "32'd16384"},
    }
    for name, parameters in variants.items():
        config = source
        for parameter, value in parameters.items():
            config = replace_parameter(config, parameter, value)
        destination = directory / name / "config.vh"
        destination.parent.mkdir(exist_ok=True)
        if destination.exists():
            if destination.read_text() != config:
                raise SystemExit(f"Refusing to overwrite differing configuration: {destination}")
        else:
            destination.write_text(config)
        print(destination)
    if args.saed32_adapters:
        cacheway = args.cvw / "src" / "cache" / "cacheway.sv"
        source = cacheway.read_text()
        choice = (
            "`ifdef CVW_SAED32_CACHE\n"
            "  localparam CACHE_USE_SRAM = 1;\n"
            "`else\n"
            "  localparam CACHE_USE_SRAM = P.USE_SRAM;\n"
            "`endif\n"
        )
        if choice not in source:
            anchor = "  ram1p1rwe #(.USE_SRAM(P.USE_SRAM)"
            if anchor not in source or source.count(".USE_SRAM(P.USE_SRAM)") != 3:
                raise SystemExit("Unrecognized upstream cacheway.sv layout")
            # Place this definition before the tag RAM instantiation.
            source = source.replace(anchor, choice + anchor, 1)
            source = source.replace(".USE_SRAM(P.USE_SRAM)", ".USE_SRAM(CACHE_USE_SRAM)")
            cacheway.write_text(source)
            print(cacheway)
        memory = args.cvw / "src" / "generic" / "mem"
        (memory / "ram1p1rwbe_64x128.sv").write_text(args.saed32_adapters.read_text())
        (memory / "ram1p1rwbe_64x44.sv").write_text(
            "// SAED32 tag wrapper is defined in ram1p1rwbe_64x128.sv.\n"
        )


if __name__ == "__main__":
    main()
