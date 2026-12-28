#!/usr/bin/env python3
from pathlib import Path
import argparse

MASK = (1 << 64) - 1

def pack(values):
    return sum((v & 255) << (8 * i) for i, v in enumerate(values))

def reference(acc, a, w):
    total = acc
    for i in range(8):
        av, wv = (a >> (8 * i)) & 255, (w >> (8 * i)) & 255
        av = av - 256 if av >= 128 else av
        wv = wv - 256 if wv >= 128 else wv
        total += av * wv
    return total & MASK

def build_vectors(random_count=1000, seed=0x2d5a5a1234567890):
    # First three cases reproduce the existing C instruction test's operands.
    cases = [
        (10, 0x0101010101010101, 0x0807060504030201),
        (-123456789, 0x8081828384858687, 0x0102030405060708),
        ((1 << 63) - 101, 0x7f0001fe10203040, 0xff807f0110203040),
        (0, 0, 0),
        (-7, 0, 0),
        (10, pack([1] * 8), pack([1] * 8)),
        (0, pack([-128] * 8), pack([-128] * 8)),
        (0, pack([-128] * 8), pack([127] * 8)),
        ((1 << 63) - 1, pack([1] * 8), pack([1] * 8)),
        (1 << 63, pack([-1] * 8), pack([1] * 8)),
        (MASK, pack([1] * 8), pack([1] * 8)),
    ]
    for lane in range(8):
        cases.append((0, 0x80 << (8 * lane), 0x7f << (8 * lane)))
        cases.append((0, 0x80 << (8 * lane), 0x7f << (8 * ((lane + 1) % 8))))

    # Same 64-bit LCG and MAC seed as tests/test_custom_spike.c.
    state = seed
    def next_random():
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & MASK
        return state

    for _ in range(random_count):
        a, w, acc = next_random(), next_random(), next_random()
        cases.append((acc, a, w))
    return [(acc & MASK, a, w, reference(acc, a, w)) for acc, a, w in cases]


def write_vectors(output, vectors):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(
        f"{acc:016x} {a:016x} {w:016x} {expected:016x}\n"
        for acc, a, w, expected in vectors
    ), encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description="Independent xqmac8 reference vectors")
    parser.add_argument("output", nargs="?", default="xqmac8_vectors.txt")
    parser.add_argument("--random-count", type=int, default=1000)
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0x2d5a5a1234567890)
    args = parser.parse_args()
    if args.random_count < 0 or not 0 <= args.seed <= MASK:
        parser.error("random count must be nonnegative and seed must fit UINT64")
    vectors = build_vectors(args.random_count, args.seed)
    write_vectors(args.output, vectors)
    print(f"Wrote {len(vectors)} vectors to {args.output}")


if __name__ == "__main__":
    main()
