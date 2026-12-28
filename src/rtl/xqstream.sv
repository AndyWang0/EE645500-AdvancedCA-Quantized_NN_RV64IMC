// Sequential-read prefetch controller. Reuses the existing AHB FetchBuffer;
// only addresses and control state are stored here.
module xqstream #(parameter PA_BITS=56, LINE_BYTES=64,
                  parameter logic [PA_BITS-1:0] RAM_BASE=PA_BITS'(32'h80000000),
                  parameter logic [PA_BITS-1:0] RAM_MASK=PA_BITS'(32'h07ffffff)) (
    input  logic clk, reset, allowed, flush, store_seen,
    input  logic idle, hready, raw_ack, raw_reading,
    input  logic [1:0] cache_req,
    input  logic other_bus_req,
    input  logic [PA_BITS-1:0] demand_addr,
    output logic start_prefetch, busy, hit, serve,
    output logic [PA_BITS-1:0] prefetch_addr,
    output logic issued, filled, useful
);
    logic queued, ready, discard, last_valid;
    logic [1:0] cooldown;
    logic [PA_BITS-1:0] last_line;
    logic [PA_BITS-1:0] next_line;
    logic demand_fill, next_safe, invalidate;

    assign invalidate = flush || !allowed || store_seen;
    assign demand_fill = serve || (raw_ack && raw_reading && !busy);
    assign next_line = demand_addr + PA_BITS'(LINE_BYTES);
    // Only speculate in the same physical 4 KiB RAM page. The LSU also
    // requires M mode without address override or active PMP regions.
    assign next_safe = next_line[PA_BITS-1:12] == demand_addr[PA_BITS-1:12] &&
                       (next_line & ~RAM_MASK) == RAM_BASE;
    assign start_prefetch = queued && !busy && idle && cooldown == 0 &&
                            !invalidate && cache_req == 0 && !other_bus_req;
    assign issued = start_prefetch && hready;
    assign filled = busy && raw_ack;
    assign hit = ready && idle && !invalidate && !serve && cache_req == 2'b10 &&
                 demand_addr == prefetch_addr;
    assign useful = serve && !invalidate;

    always_ff @(posedge clk) begin
        if (reset) begin
            queued <= 0; ready <= 0; busy <= 0; discard <= 0; serve <= 0;
            last_valid <= 0; cooldown <= 0;
            prefetch_addr <= '0; last_line <= '0;
        end else begin
            // A cached demand FSM first enters FETCH, then sees this pulse.
            serve <= hit;
            if (cooldown != 0) cooldown <= cooldown - 1'b1;
            if (demand_fill) cooldown <= 2;

            if (invalidate) begin
                queued <= 0;
                ready <= 0;
                if (busy) discard <= 1;
                if (flush || !allowed) last_valid <= 0;
            end else begin
                if (hit || (idle && (cache_req != 0 || other_bus_req)))
                    ready <= 0;
                if (demand_fill) begin
                    last_line <= demand_addr;
                    last_valid <= 1;
                    queued <= last_valid && demand_addr == last_line + PA_BITS'(LINE_BYTES) && next_safe;
                    if (last_valid && demand_addr == last_line + PA_BITS'(LINE_BYTES) && next_safe)
                        prefetch_addr <= next_line;
                end
            end

            if (issued) begin
                busy <= 1;
                queued <= 0;
                ready <= 0;
                discard <= 0;
            end
            // A burst already granted by AHB must finish even if killed.
            if (filled) begin
                busy <= 0;
                ready <= !discard && !invalidate;
            end
        end
    end
endmodule
