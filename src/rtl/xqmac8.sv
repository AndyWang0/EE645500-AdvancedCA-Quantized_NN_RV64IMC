// Pure combinational arithmetic; decode, registers and hazards belong to the core.
module xqmac8 (
    input  logic [63:0] acc,
    input  logic [63:0] a,
    input  logic [63:0] w,
    output logic [63:0] result
);
    wire signed [7:0]  av [0:7], wv [0:7];
    wire signed [15:0] product [0:7];
    wire signed [18:0] pair_sum [0:3];
    wire signed [18:0] quad_sum [0:1];
    wire signed [18:0] dot;

    for (genvar i = 0; i < 8; i++) begin : lanes
        assign av[i] = a[8*i +: 8];
        assign wv[i] = w[8*i +: 8];
        assign product[i] = av[i] * wv[i];
    end
    for (genvar i = 0; i < 4; i++) begin : pairs
        assign pair_sum[i] =
            $signed({{3{product[2*i][15]}}, product[2*i]}) +
            $signed({{3{product[2*i+1][15]}}, product[2*i+1]});
    end
    assign quad_sum[0] = pair_sum[0] + pair_sum[1];
    assign quad_sum[1] = pair_sum[2] + pair_sum[3];
    assign dot = quad_sum[0] + quad_sum[1];
    assign result = acc + {{45{dot[18]}}, dot};
endmodule
