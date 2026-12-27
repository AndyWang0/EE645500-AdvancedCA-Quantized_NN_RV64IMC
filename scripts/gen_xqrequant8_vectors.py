#!/usr/bin/env python3
"""Generate independent unbounded-integer results for the CVW core test."""

import argparse
from pathlib import Path
import random


def vectors():
    directed = [
        (0, 0, 0, 0), (17, 0, 63, -128),
        (1, 1, 1, 0), (-1, 1, 1, 0), (3, -1, 1, 0),
        (4, 1, 2, 0), (5, 1, 2, 0), (6, 1, 2, 0),
        (127, 1, 0, 0), (128, 1, 0, 0),
        (-128, 1, 0, 0), (-129, 1, 0, 0),
        (511, 1, 1, -128), (-511, 1, 1, 127),
        (-(1 << 63), -(1 << 31), 0, 127),
        (-(1 << 63), (1 << 31) - 1, 63, -128),
        ((1 << 63) - 1, 1, 63, 0), (-(1 << 63), 1, 63, 0),
    ]
    rng = random.Random(6455)
    for shift in range(64):
        for _ in range(16):
            if rng.randrange(2):
                a = rng.randrange(-(1 << 63), 1 << 63)
                m = rng.randrange(-(1 << 31), 1 << 31)
            else:
                # Frequently generate unsaturated results too.
                a = rng.randrange(-128, 128) << min(shift, 48)
                m = rng.randrange(-16, 17)
            directed.append((a, m, shift, rng.randrange(-128, 128)))
    for index, (a, m, shift, z) in enumerate(directed):
        product = a * m
        magnitude = (abs(product) + (1 << (shift - 1) if shift else 0)) >> shift
        result = max(-128, min(127, (-magnitude if product < 0 else magnitude) + z))
        params = (m & 0xffffffff) | (shift << 32) | ((z & 255) << 38)
        if index % 2:
            params |= 0x3ffff << 46  # reserved bits must be ignored
        yield a & ((1 << 64) - 1), params, result & ((1 << 64) - 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text("".join(
        f".dword 0x{a:016x}, 0x{params:016x}, 0x{result:016x}\n"
        for a, params, result in vectors()
    ))
