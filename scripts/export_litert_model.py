#!/usr/bin/env python3
"""Export a fixed LiteRT graph and its constant tensors as C artifacts."""

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from ai_edge_litert import schema_py_generated as schema


TYPE_INFO = {
    schema.TensorType.INT8: ("int8_t", np.int8),
    schema.TensorType.INT32: ("int32_t", np.int32),
    schema.TensorType.INT64: ("int64_t", np.int64),
    schema.TensorType.UINT8: ("uint8_t", np.uint8),
    schema.TensorType.UINT32: ("uint32_t", np.uint32),
    schema.TensorType.BOOL: ("bool", np.bool_),
}


def c_name(value: str, prefix: str = "tensor") -> str:
    value = re.sub(r"[^a-zA-Z0-9_]", "_", value.decode() if isinstance(value, bytes) else value)
    value = re.sub(r"_+", "_", value).strip("_").lower()
    if not value or value[0].isdigit():
        value = f"{prefix}_{value}"
    return value


def array_literal(values: np.ndarray, per_line: int = 16) -> str:
    flat = values.reshape(-1)
    rendered = []
    for start in range(0, len(flat), per_line):
        rendered.append("    " + ", ".join(str(int(x)) for x in flat[start:start + per_line]))
    return ",\n".join(rendered)


def pack_weights(values: np.ndarray) -> np.ndarray:
    """Pack each OHWI or OI output row separately in xqmac8 lane order."""
    if values.dtype != np.int8 or values.ndim not in (2, 4) or any(size == 0 for size in values.shape):
        raise ValueError("packing requires nonempty signed INT8 OHWI or OI weights")
    channels = values.shape[0]
    groups = math.prod(values.shape[1:]) // 8
    lanes = values.reshape(channels, -1)[:, :8 * groups].view(np.uint8)
    lanes = lanes.reshape(channels, groups, 8).astype(np.uint64)
    return np.bitwise_or.reduce(lanes << (np.arange(8, dtype=np.uint64) * 8), axis=2)


def write_packed_weights(path: Path, operators: list, weights_records: list) -> None:
    weights = {record["index"]: values for record, values in weights_records}
    entries = []
    with path.open("w", encoding="utf-8") as out:
        out.write("#ifndef RESNET18_PACKED_WEIGHTS_H\n#define RESNET18_PACKED_WEIGHTS_H\n"
                  "#include <stdint.h>\n\n"
                  "typedef struct {\n    const uint64_t *words;\n"
                  "    uint32_t channels, reduction, words_per_channel;\n"
                  "} resnet18_packed_weights_t;\n\n")
        for op in operators:
            expected_rank = {"CONV_2D": 4, "FULLY_CONNECTED": 2}.get(op["operator"])
            if expected_rank is None or len(op["inputs"]) < 2:
                continue
            values = weights.get(op["inputs"][1])
            if values is None:
                continue
            if values.ndim != expected_rank:
                raise ValueError(f"operator {op['index']} weights must have rank {expected_rank}")
            packed = pack_weights(values)
            channels, groups = packed.shape
            if not groups:
                continue
            name = f"resnet18_packed_op_{op['index']}"
            guard = f"#if !defined(RESNET18_PACKED_WEIGHT_OP) || RESNET18_PACKED_WEIGHT_OP == {op['index']}\n"
            out.write(guard)
            out.write(f"static const uint64_t {name}[{packed.size}] __attribute__((aligned(8))) = {{\n")
            flat = packed.ravel()
            for start in range(0, flat.size, 4):
                out.write("    " + ", ".join(f"UINT64_C(0x{int(word):016x})" for word in flat[start:start + 4]) + ",\n")
            out.write("};\n#endif\n\n")
            entries.append(guard + f"    [{op['index']}] = {{{name}, {channels}, {math.prod(values.shape[1:])}, {groups}}},\n#endif\n")
        out.write(f"static const resnet18_packed_weights_t resnet18_packed_weights[{max(1, len(operators))}] = {{\n")
        out.writelines(entries or ["    {0},\n"])
        out.write("};\n\n#endif\n")


def enum_name(enum_type: Any, value: int) -> str:
    for name in dir(enum_type):
        if name.isupper() and getattr(enum_type, name) == value:
            return name
    return str(value)


def quantization(tensor: Any) -> dict[str, Any]:
    q = tensor.Quantization()
    if q is None:
        return {"scales": [], "zero_points": [], "quantized_dimension": 0}
    return {
        "scales": [float(q.Scale(i)) for i in range(q.ScaleLength())],
        "zero_points": [int(q.ZeroPoint(i)) for i in range(q.ZeroPointLength())],
        "quantized_dimension": int(q.QuantizedDimension()),
    }


def fixed_multiplier(real_value: float, max_shift: int = 63) -> tuple[int, int] | None:
    if real_value <= 0.0:
        return 0, 0
    significand, exponent = math.frexp(real_value)
    multiplier = int(round(significand * (1 << 31)))
    if multiplier == 1 << 31:
        multiplier //= 2
        exponent += 1
    shift = 31 - exponent
    if not -(1 << 31) <= multiplier < (1 << 31) or not 0 <= shift <= max_shift:
        return None
    return multiplier, shift


def channel_values(values: list[float], channels: int, name: str) -> list[float]:
    if len(values) == 1:
        return values * channels
    if len(values) == channels:
        return values
    raise ValueError(
        f"{name} has {len(values)} values, expected one or {channels}"
    )


def weight_channel_sums(values: np.ndarray, channels: int, name: str) -> list[int]:
    if values.ndim == 0 or values.shape[0] != channels:
        raise ValueError(
            f"{name} shape {list(values.shape)} does not expose "
            f"{channels} output channels on dimension zero"
        )
    return [int(np.asarray(values[channel], dtype=np.int64).sum())
            for channel in range(channels)]


def options_record(operator: Any) -> dict[str, Any]:
    option_type = operator.BuiltinOptionsType()
    offset = operator.BuiltinOptions()
    if option_type == schema.BuiltinOptions.Conv2DOptions:
        value = schema.Conv2DOptions()
        value.Init(offset.Bytes, offset.Pos)
        return {
            "padding": enum_name(schema.Padding, value.Padding()),
            "stride_h": value.StrideH(),
            "stride_w": value.StrideW(),
            "dilation_h": value.DilationHFactor(),
            "dilation_w": value.DilationWFactor(),
            "fused_activation": enum_name(schema.ActivationFunctionType, value.FusedActivationFunction()),
        }
    if option_type == schema.BuiltinOptions.Pool2DOptions:
        value = schema.Pool2DOptions()
        value.Init(offset.Bytes, offset.Pos)
        return {
            "padding": enum_name(schema.Padding, value.Padding()),
            "stride_h": value.StrideH(),
            "stride_w": value.StrideW(),
            "filter_h": value.FilterHeight(),
            "filter_w": value.FilterWidth(),
            "fused_activation": enum_name(schema.ActivationFunctionType, value.FusedActivationFunction()),
        }
    if option_type == schema.BuiltinOptions.AddOptions:
        value = schema.AddOptions()
        value.Init(offset.Bytes, offset.Pos)
        return {"fused_activation": enum_name(schema.ActivationFunctionType, value.FusedActivationFunction())}
    if option_type == schema.BuiltinOptions.ReshapeOptions:
        value = schema.ReshapeOptions()
        value.Init(offset.Bytes, offset.Pos)
        return {"new_shape": list(value.NewShape() or [])}
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument("--prepack-weights", action="store_true",
                        help="also export aligned convolution and fully connected weights for RV64 X1/X2")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw = args.model.read_bytes()
    model = schema.Model.GetRootAsModel(raw, 0)
    subgraph = model.Subgraphs(0)
    tensors = [subgraph.Tensors(i) for i in range(subgraph.TensorsLength())]
    tensor_names = [c_name(t.Name() or "", f"tensor_{i}") for i, t in enumerate(tensors)]

    tensor_records = []
    constant_records = []
    weights_records = []
    bias_records = []
    quant_records = []
    for index, tensor in enumerate(tensors):
        type_name, dtype = TYPE_INFO.get(tensor.Type(), ("uint8_t", np.uint8))
        shape = [int(tensor.Shape(i)) for i in range(tensor.ShapeLength())]
        buffer = model.Buffers(tensor.Buffer())
        data = buffer.DataAsNumpy()
        data = np.array([], dtype=np.uint8) if isinstance(data, int) else np.asarray(data, dtype=np.uint8)
        values = data.view(dtype) if data.size and dtype != np.bool_ else data.astype(dtype)
        if values.size and shape:
            expected_size = math.prod(shape)
            if values.size != expected_size:
                raise ValueError(
                    f"tensor {index} data has {values.size} values, "
                    f"expected {expected_size} for shape {shape}"
                )
            values = values.reshape(shape)
        q = quantization(tensor)
        record = {
            "index": index,
            "name": tensor.Name().decode() if tensor.Name() else "",
            "symbol": tensor_names[index],
            "type": type_name,
            "shape": shape,
            "buffer": int(tensor.Buffer()),
            "constant": bool(data.size),
            "bytes": int(data.nbytes),
            "quantization": q,
        }
        tensor_records.append(record)
        if data.size:
            constant_records.append((record, values))
            if tensor.Type() == schema.TensorType.INT8:
                weights_records.append((record, values))
            elif tensor.Type() == schema.TensorType.INT32:
                bias_records.append((record, values))
        if q["scales"]:
            quant_records.append(record)

    operators = []
    for index in range(subgraph.OperatorsLength()):
        operator = subgraph.Operators(index)
        opcode = model.OperatorCodes(operator.OpcodeIndex()).BuiltinCode()
        name = enum_name(schema.BuiltinOperator, opcode)
        inputs = [int(operator.Inputs(i)) for i in range(operator.InputsLength()) if operator.Inputs(i) >= 0]
        outputs = [int(operator.Outputs(i)) for i in range(operator.OutputsLength()) if operator.Outputs(i) >= 0]
        options = options_record(operator)
        fixed = {}
        if name in {"CONV_2D", "FULLY_CONNECTED"} and len(inputs) >= 3:
            input_q = quantization(tensors[inputs[0]])
            weight_q = quantization(tensors[inputs[1]])
            output_q = quantization(tensors[outputs[0]])
            if input_q["scales"] and weight_q["scales"] and output_q["scales"]:
                weight_record = next(
                    record for record, values in constant_records
                    if record["index"] == inputs[1]
                )
                weight_values = next(
                    values for record, values in constant_records
                    if record["index"] == inputs[1]
                )
                channels = int(weight_values.shape[0])
                weight_scales = channel_values(
                    weight_q["scales"], channels, f"tensor {inputs[1]} scales"
                )
                weight_zero_points = channel_values(
                    [float(value) for value in weight_q["zero_points"]],
                    channels,
                    f"tensor {inputs[1]} zero points",
                )
                if any(value != int(value) for value in weight_zero_points):
                    raise ValueError(
                        f"tensor {inputs[1]} has non-integral weight zero point"
                    )
                weight_zero_points = [int(value) for value in weight_zero_points]
                weight_sums = weight_channel_sums(
                    weight_values, channels, weight_record["name"]
                )
                real_multipliers = [
                    input_q["scales"][0] * scale / output_q["scales"][0]
                    for scale in weight_scales
                ]
                fixed_values = [fixed_multiplier(value) for value in real_multipliers]
                fallback_values = [
                    fixed_multiplier(value, max_shift=126)
                    for value in real_multipliers
                ]
                fixed = {
                    "real_multipliers": real_multipliers,
                    "multipliers": [value[0] if value else 0 for value in fixed_values],
                    "shifts": [value[1] if value else 0 for value in fixed_values],
                    "fallback_multipliers": [
                        value[0] if value else 0 for value in fallback_values
                    ],
                    "fallback_shifts": [
                        value[1] if value else 0 for value in fallback_values
                    ],
                    "use_scalar_fallback": [value is None for value in fixed_values],
                    "unrepresentable_channels": [
                        index for index, value in enumerate(real_multipliers)
                        if fixed_values[index] is None
                    ],
                    "representable": all(value is not None for value in fixed_values),
                    "input_zero_point": input_q["zero_points"][0],
                    "weight_zero_points": weight_zero_points,
                    "weight_sums": weight_sums,
                    "output_zero_point": output_q["zero_points"][0],
                }
        elif name == "ADD" and len(inputs) >= 2:
            left_q = quantization(tensors[inputs[0]])
            right_q = quantization(tensors[inputs[1]])
            output_q = quantization(tensors[outputs[0]])
            if left_q["scales"] and right_q["scales"] and output_q["scales"]:
                add_multipliers = [
                    left_q["scales"][0] / output_q["scales"][0],
                    right_q["scales"][0] / output_q["scales"][0],
                ]
                add_fixed = [fixed_multiplier(value) for value in add_multipliers]
                if any(value is None for value in add_fixed):
                    raise ValueError(f"ADD operator {index} multiplier is not representable")
                fixed = {
                    "input_zero_points": [
                        left_q["zero_points"][0], right_q["zero_points"][0]
                    ],
                    "multipliers": [value[0] for value in add_fixed],
                    "shifts": [value[1] for value in add_fixed],
                    "output_zero_point": output_q["zero_points"][0],
                }
        operators.append({
            "index": index,
            "operator": name,
            "inputs": inputs,
            "outputs": outputs,
            "options": options,
            "fixed_point": fixed,
        })

    def write_arrays(path: Path, records: list[tuple[dict[str, Any], np.ndarray]],
                     guard: str) -> None:
        with path.open("w", encoding="utf-8") as out:
            out.write(f"#ifndef {guard}\n#define {guard}\n#include <stdint.h>\n#include <stdbool.h>\n\n")
            for record, values in records:
                out.write(f"static const {record['type']} {record['symbol']}[{values.size}] __attribute__((aligned(8))) = {{\n")
                out.write(array_literal(values))
                out.write("\n};\n\n")
            out.write("#endif\n")

    write_arrays(args.out_dir / "resnet18_weights.h", weights_records,
                 "RESNET18_EXPORTED_WEIGHTS_H")
    write_arrays(args.out_dir / "resnet18_biases.h", bias_records,
                 "RESNET18_EXPORTED_BIASES_H")
    if args.prepack_weights:
        write_packed_weights(args.out_dir / "resnet18_packed_weights.h", operators, weights_records)

    with (args.out_dir / "resnet18_shapes.h").open("w", encoding="utf-8") as out:
        out.write("#ifndef RESNET18_EXPORTED_SHAPES_H\n#define RESNET18_EXPORTED_SHAPES_H\n#include <stdint.h>\n\n")
        for record in tensor_records:
            shape = ", ".join(str(x) for x in record["shape"]) or "0"
            out.write(f"static const int32_t {record['symbol']}_shape[] = {{{shape}}};\n")
            out.write(f"static const uint32_t {record['symbol']}_rank = {len(record['shape'])};\n")
        out.write("\n#endif\n")

    with (args.out_dir / "resnet18_quant_params.h").open("w", encoding="utf-8") as out:
        out.write("#ifndef RESNET18_EXPORTED_QUANT_PARAMS_H\n#define RESNET18_EXPORTED_QUANT_PARAMS_H\n#include <stdint.h>\n\n")
        for record in quant_records:
            q = record["quantization"]
            out.write(f"static const float {record['symbol']}_scales[{len(q['scales'])}] = {{{', '.join(format(x, '.17g') for x in q['scales'])}}};\n")
            out.write(f"static const int32_t {record['symbol']}_zero_points[{len(q['zero_points'])}] = {{{', '.join(str(x) for x in q['zero_points'])}}};\n")
            out.write(f"static const int32_t {record['symbol']}_quantized_dimension = {q['quantized_dimension']};\n")
        for op in operators:
            fixed = op["fixed_point"]
            if fixed and op["operator"] in {"CONV_2D", "FULLY_CONNECTED"}:
                values = ", ".join(str(x) for x in fixed["multipliers"])
                shifts = ", ".join(str(x) for x in fixed["shifts"])
                out.write(f"static const int32_t resnet18_op_{op['index']}_multipliers[{len(fixed['multipliers'])}] = {{{values}}};\n")
                out.write(f"static const uint8_t resnet18_op_{op['index']}_shifts[{len(fixed['shifts'])}] = {{{shifts}}};\n")
                fallback_multipliers = ", ".join(str(x) for x in fixed["fallback_multipliers"])
                fallback_shifts = ", ".join(str(x) for x in fixed["fallback_shifts"])
                fallback_flags = ", ".join("1" if x else "0" for x in fixed["use_scalar_fallback"])
                out.write(f"static const int32_t resnet18_op_{op['index']}_fallback_multipliers[{len(fixed['fallback_multipliers'])}] = {{{fallback_multipliers}}};\n")
                out.write(f"static const uint8_t resnet18_op_{op['index']}_fallback_shifts[{len(fixed['fallback_shifts'])}] = {{{fallback_shifts}}};\n")
                out.write(f"static const uint8_t resnet18_op_{op['index']}_use_scalar_fallback[{len(fixed['use_scalar_fallback'])}] = {{{fallback_flags}}};\n")
                weight_zero_points = ", ".join(str(x) for x in fixed["weight_zero_points"])
                weight_sums = ", ".join(str(x) for x in fixed["weight_sums"])
                out.write(f"static const int32_t resnet18_op_{op['index']}_input_zero_point = {fixed['input_zero_point']};\n")
                out.write(f"static const int32_t resnet18_op_{op['index']}_weight_zero_points[{len(fixed['weight_zero_points'])}] = {{{weight_zero_points}}};\n")
                out.write(f"static const int32_t resnet18_op_{op['index']}_weight_sums[{len(fixed['weight_sums'])}] = {{{weight_sums}}};\n")
                out.write(f"static const int8_t resnet18_op_{op['index']}_output_zero_point = {fixed['output_zero_point']};\n")
            elif fixed and op["operator"] == "ADD":
                input_zero_points = ", ".join(str(x) for x in fixed["input_zero_points"])
                multipliers = ", ".join(str(x) for x in fixed["multipliers"])
                shifts = ", ".join(str(x) for x in fixed["shifts"])
                out.write(f"static const int32_t resnet18_op_{op['index']}_input_zero_points[2] = {{{input_zero_points}}};\n")
                out.write(f"static const int32_t resnet18_op_{op['index']}_add_multipliers[2] = {{{multipliers}}};\n")
                out.write(f"static const uint8_t resnet18_op_{op['index']}_add_shifts[2] = {{{shifts}}};\n")
                out.write(f"static const int8_t resnet18_op_{op['index']}_output_zero_point = {fixed['output_zero_point']};\n")
        out.write("\n#endif\n")

    with (args.out_dir / "resnet18_graph.h").open("w", encoding="utf-8") as out:
        out.write(
            "#ifndef RESNET18_EXPORTED_GRAPH_H\n"
            "#define RESNET18_EXPORTED_GRAPH_H\n"
            "#include <stdint.h>\n"
            "#include \"resnet18_weights.h\"\n"
            "#include \"resnet18_biases.h\"\n\n"
            "typedef struct {\n"
            "    uint8_t type;\n"
            "    uint8_t rank;\n"
            "    uint32_t elements;\n"
            "    int32_t zero_point;\n"
            "    int32_t shape[4];\n"
            "    int8_t *data;\n"
            "    const void *constant_data;\n"
            "} resnet18_tensor_t;\n\n"
            "typedef struct {\n"
            "    uint8_t operator_kind;\n"
            "    uint8_t fused_activation;\n"
            "    uint8_t padding;\n"
            "    uint16_t input_count;\n"
            "    uint16_t output_count;\n"
            "    uint16_t stride_h;\n"
            "    uint16_t stride_w;\n"
            "    uint16_t filter_h;\n"
            "    uint16_t filter_w;\n"
            "    const int32_t *inputs;\n"
            "    const int32_t *outputs;\n"
            "} resnet18_operator_t;\n\n"
        )
        for record in tensor_records:
            if not record["constant"]:
                elements = math.prod(record["shape"]) if record["shape"] else 1
                out.write(
                    f"extern int8_t resnet18_tensor_storage_{record['index']}[{elements}]"
                    " __attribute__((aligned(8)));\n"
                )
        out.write(f"extern const uint32_t resnet18_tensor_count;\n")
        out.write("extern resnet18_tensor_t resnet18_tensors[];\n")
        out.write(" \n")
        out.write("extern const uint32_t resnet18_operator_count;\n")
        for op in operators:
            out.write(f"extern const int32_t resnet18_op_{op['index']}_inputs[];\n")
            out.write(f"extern const int32_t resnet18_op_{op['index']}_outputs[];\n")
        out.write("extern const resnet18_operator_t resnet18_operators[];\n")
        out.write("\n#endif\n")

    with (args.out_dir / "resnet18_graph.c").open("w", encoding="utf-8") as out:
        out.write('#include "resnet18_graph.h"\n\n')
        for record in tensor_records:
            if not record["constant"]:
                elements = math.prod(record["shape"]) if record["shape"] else 1
                out.write(
                    f"int8_t resnet18_tensor_storage_{record['index']}[{elements}]"
                    " __attribute__((aligned(8)));\n"
                )
        out.write(f"const uint32_t resnet18_tensor_count = {len(tensor_records)};\n")
        out.write("resnet18_tensor_t resnet18_tensors[] = {\n")
        type_ids = {"int8_t": 1, "int32_t": 2, "int64_t": 3, "uint8_t": 4, "uint32_t": 5, "bool": 6}
        for record in tensor_records:
            shape = record["shape"][:4] + [1] * (4 - len(record["shape"]))
            shape_text = ", ".join(str(value) for value in shape)
            elements = math.prod(record["shape"]) if record["shape"] else 1
            data = "0" if record["constant"] else f"resnet18_tensor_storage_{record['index']}"
            constant = f"(const void *){record['symbol']}" if record["constant"] else "0"
            zero_point = (
                record["quantization"]["zero_points"][0]
                if record["quantization"]["zero_points"] else 0
            )
            out.write(
                "    {" + ", ".join(str(value) for value in [
                    type_ids[record["type"]], len(record["shape"]), elements,
                    zero_point
                ]) + ", {" + shape_text + "}, " + data + ", " + constant +
                "},\n"
            )
        out.write("};\n\n")
        out.write(f"const uint32_t resnet18_operator_count = {len(operators)};\n")
        for op in operators:
            ins = ", ".join(str(x) for x in op["inputs"]) or "0"
            outs = ", ".join(str(x) for x in op["outputs"]) or "0"
            out.write(f"const int32_t resnet18_op_{op['index']}_inputs[] = {{{ins}}};\n")
            out.write(f"const int32_t resnet18_op_{op['index']}_outputs[] = {{{outs}}};\n")
        out.write("const resnet18_operator_t resnet18_operators[] = {\n")
        kind_ids = {
            "ADD": 1, "AVERAGE_POOL_2D": 2, "CONV_2D": 3, "FULLY_CONNECTED": 4,
            "MAX_POOL_2D": 5, "PAD": 6, "TRANSPOSE": 7,
        }
        activation_ids = {"NONE": 0, "RELU": 1}
        padding_ids = {"VALID": 0, "SAME": 1}
        for op in operators:
            options = op["options"]
            values = [
                kind_ids[op["operator"]],
                activation_ids.get(options.get("fused_activation", "NONE"), 0),
                padding_ids.get(options.get("padding", "VALID"), 0),
                len(op["inputs"]), len(op["outputs"]),
                options.get("stride_h", 1), options.get("stride_w", 1),
                options.get("filter_h", 0), options.get("filter_w", 0),
            ]
            out.write(
                "    {" + ", ".join(str(value) for value in values) +
                f", resnet18_op_{op['index']}_inputs, "
                f"resnet18_op_{op['index']}_outputs}},\n"
            )
        out.write("};\n")

    metadata = {
        "model": str(args.model),
        "tensor_count": len(tensor_records),
        "constant_tensor_count": len(constant_records),
        "tensors": tensor_records,
        "operators": operators,
    }
    (args.out_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if args.test_dir:
        args.test_dir.mkdir(parents=True, exist_ok=True)
        for source, target in [("input_0.bin", "input_0.bin"), ("reference_output_0.bin", "reference_output_0.bin")]:
            candidate = args.test_dir.parent / "host_validation" / source
            if candidate.exists():
                (args.test_dir / target).write_bytes(candidate.read_bytes())
    print(f"Exported {len(tensor_records)} tensors and {len(operators)} operators to {args.out_dir}")


if __name__ == "__main__":
    main()
