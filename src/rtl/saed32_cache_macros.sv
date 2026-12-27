// SAED32 adapters for the 16 KiB/4-way/64-byte-line CV-Wally caches.
// Use these instead of the upstream TSMC cache macro wrappers.
module ram1p1rwbe_64x128 (
    input  logic CLK, CEB, WEB,
    input  logic [5:0] A,
    input  logic [127:0] D, BWEB,
    output wire [127:0] Q
);
    // Wally drives BWEB uniformly within each byte. SAED32 does not
    // provide byte enables on the 128-bit macro, so use byte-wide banks.
    for (genvar byte_index = 0; byte_index < 16; byte_index++) begin : bank
        SRAM1RW64x8 data_byte(
            .A(A), .CE(CLK), .CSB(CEB), .WEB(WEB | BWEB[8*byte_index]),
            .OEB(1'b0), .I(D[8*byte_index +: 8]), .O(Q[8*byte_index +: 8])
        );
    end
endmodule

module ram1p1rwbe_64x44 (
    input  logic CLK, CEB, WEB,
    input  logic [5:0] A,
    input  logic [43:0] D, BWEB,
    output wire [43:0] Q
);
    // Only the unmasked tag RAM uses this wrapper. Write the whole tag.
    wire [19:0] unused;
    SRAM1RW64x32 tag_low(
        .A(A), .CE(CLK), .CSB(CEB), .WEB(WEB | (|BWEB)),
        .OEB(1'b0), .I(D[31:0]), .O(Q[31:0])
    );
    SRAM1RW64x32 tag_high(
        .A(A), .CE(CLK), .CSB(CEB), .WEB(WEB | (|BWEB)),
        .OEB(1'b0), .I({20'b0, D[43:32]}), .O({unused, Q[43:32]})
    );
endmodule
