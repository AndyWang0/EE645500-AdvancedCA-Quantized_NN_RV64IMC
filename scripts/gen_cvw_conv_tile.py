#!/usr/bin/env python3
"""Extract the op-5 tile from matching ResNet-18 LiteRT tensor snapshots."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def crop(path, rows, cols, size):
    data = path.read_bytes()
    if len(data) != 56 * 56 * 64:
        raise ValueError(f"{path}: expected 56×56×64 signed bytes")
    return b"".join(data[(row * 56 + cols) * 64:(row * 56 + cols + size) * 64]
                    for row in range(rows, rows + size))


def c_array(name, data):
    values = [str(b if b < 128 else b - 256) for b in data]
    rows = [", ".join(values[i:i + 16]) for i in range(0, len(values), 16)]
    return f"static const int8_t {name}[] = {{\n    " + ",\n    ".join(rows) + "\n};\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--fc", action="store_true", help="extract the complete operator-36 FC fixture")
    args = parser.parse_args()
    source = Path("model/source/resnet18")
    model_info = json.loads((source / "model_metadata.json").read_text())
    model = source / model_info["model_file"]
    model_hash = digest(model)
    if model_hash != model_info["sha256"][model.name]:
        raise ValueError(f"{model}: frozen model hash mismatch")
    graph = json.loads((source / "graph_report.json").read_text())
    op = next(o for o in graph["operators"] if o["index"] == (36 if args.fc else 5))
    if args.fc:
        if (op["operator"] != "FULLY_CONNECTED" or op["inputs"] != [82, 45, 44] or
                op["outputs"] != [41] or [t["shape"] for t in op["input_tensors"]] !=
                [[1, 1, 1, 512], [1000, 512], [1000]] or
                op["output_tensors"][0]["shape"] != [1, 1000] or
                any(op["input_tensors"][1]["quantization"]["zero_points"])):
            raise ValueError("Frozen operator-36 geometry or symmetric weights changed")
        shapes = {82: [1, 1, 1, 512], 41: [1, 1000]}
    elif (op["operator"] != "CONV_2D" or op["inputs"] != [83, 46, 14] or
            op["outputs"] != [66] or op["options"] != {
                "padding": "SAME", "stride_h": 1, "stride_w": 1,
                "dilation_h": 1, "dilation_w": 1, "fused_activation": "RELU"
            } or [t["shape"] for t in op["input_tensors"]] !=
            [[1, 56, 56, 64], [64, 3, 3, 64], [64]] or
            op["output_tensors"][0]["shape"] != [1, 56, 56, 64]):
        raise ValueError("Frozen op-5 geometry changed")
    else:
        shapes = {83: [1, 56, 56, 64], 66: [1, 56, 56, 64]}

    metadata = args.reference_dir / "validation_metadata.json"
    reference = json.loads(metadata.read_text())
    if Path(reference["model"]).resolve() != model.resolve() or reference["seed"] != 20261104:
        raise ValueError("Reference model or seed does not match the tile benchmark")
    tensors = {}
    for index, shape in shapes.items():
        entry = next(t for t in reference["intermediates"] if t["index"] == index)
        if not entry["available"] or entry["stats"]["shape"] != shape or entry["stats"]["dtype"] != "int8":
            raise ValueError(f"Tensor {index} is not the expected INT8 snapshot")
        tensors[index] = Path(entry["file"])

    if args.fc:
        tile_input, tile_expected = tensors[82].read_bytes(), tensors[41].read_bytes()
        if (len(tile_input), len(tile_expected)) != (512, 1000):
            raise ValueError("FC snapshot size mismatch")
    else:
        tile_input = crop(tensors[83], 7, 7, 6)
        tile_expected = crop(tensors[66], 8, 8, 4)
    output_zp, = op["output_tensors"][0]["quantization"]["zero_points"]
    header = args.output_dir / "conv_tile_fixture.h"
    header.write_text("#include <stdint.h>\n" +
                      f"#define TILE_OUTPUT_ZP ({output_zp})\n" +
                      f"#define TILE_OUTPUT_COUNT {len(tile_expected)}\n" +
                      c_array("tile_input", tile_input) +
                      c_array("tile_expected", tile_expected))
    manifest = {
        "model_sha256": model_hash, "seed": reference["seed"], "operator": op["index"],
        "input_tile": [512] if args.fc else [7, 7, 6, 6, 64],
        "output_tile": [1000] if args.fc else [8, 8, 4, 4, 64],
        "outputs": len(tile_expected), "logical_macs": len(tile_expected) * (512 if args.fc else 576),
        "fixture_sha256": digest(header),
        "reference_sha256": {str(path): digest(path) for path in
                             [metadata, args.reference_dir / "input_0.bin", *tensors.values()]},
    }
    (args.output_dir / "fixture.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
