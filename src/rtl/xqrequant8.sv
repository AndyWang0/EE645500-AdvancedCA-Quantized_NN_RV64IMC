// Match src/isa/xqrequant8.h. Preserve every product bit before rounding.
module xqrequant8 (
    input  logic [63:0] accumulator,
    input  logic [63:0] params,
    output logic [63:0] result
);
    wire signed [31:0] multiplier = $signed(params[31:0]);
    wire [5:0] shift = params[37:32];
    wire signed [95:0] product = $signed(accumulator) * multiplier;
    wire [95:0] magnitude = product[95] ? -product : product;

    // Neither the absolute product (<= 2^94) nor the rounding addition
    // (<= 2^62) overflows this magnitude. Restore sign after the shift.
    wire [95:0] half = shift == 0 ? 96'd0 : 96'd1 << (shift - 6'd1);
    wire [95:0] rounded = (magnitude + half) >> shift;
    wire signed [95:0] scaled = product[95] ? -$signed(rounded) : $signed(rounded);
    wire signed [95:0] quantized = scaled + $signed({{88{params[45]}}, params[45:38]});
    assign result = quantized > 96'sd127 ? 64'd127 :
                    quantized < -96'sd128 ? -64'd128 :
                    {{56{quantized[7]}}, quantized[7:0]};
endmodule
