`timescale 1ns/1ps
module tb_xqstream;
    logic clk = 0;
    always #5 clk = ~clk;
    logic reset, allowed, flush, store_seen, idle, hready, raw_ack, raw_reading;
    logic [1:0] cache_req;
    logic other_bus_req;
    logic [31:0] demand_addr, prefetch_addr;
    logic start_prefetch, busy, hit, serve, issued, filled, useful;

    xqstream #(.PA_BITS(32)) dut(.*);

    task automatic tick;
        @(posedge clk);
        #1;
    endtask

    task automatic fill(input logic [31:0] address);
        demand_addr = address;
        idle = 0;
        raw_ack = 1;
        raw_reading = 1;
        tick();
        raw_ack = 0;
        raw_reading = 0;
        tick();
        tick();
        idle = 1;
        #1;
    endtask

    task automatic finish_prefetch;
        tick();
        if (!busy || start_prefetch) $fatal(1, "request was not accepted exactly once");
        idle = 0;
        raw_ack = 1;
        tick();
        if (busy) $fatal(1, "burst did not drain");
        raw_ack = 0;
        idle = 1;
    endtask

    initial begin
        reset=1; allowed=1; flush=0; store_seen=0; idle=1; hready=1;
        raw_ack=0; raw_reading=0; cache_req=0; other_bus_req=0; demand_addr=0;
        tick();
        reset = 0;
        fill(32'h80000000);
        if (start_prefetch) $fatal(1, "one fill is not a stream");
        fill(32'h80000040);
        if (!start_prefetch || prefetch_addr != 32'h80000080) $fatal(1, "wrong next line");
        other_bus_req=1;
        #1;
        if (start_prefetch) $fatal(1, "demand did not have priority");
        other_bus_req=0;
        finish_prefetch();
        cache_req=2'b10;
        demand_addr=32'h80000080;
        #1;
        if (!hit) $fatal(1, "missing buffered hit");
        tick();
        if (!serve || !useful || hit) $fatal(1, "buffer use not a one-cycle response");
        cache_req=0;
        tick();
        tick();
        tick();
        if (!start_prefetch || prefetch_addr != 32'h800000c0) $fatal(1, "consumed line did not train");
        tick();
        store_seen=1;
        finish_abort();
        cache_req=2'b10;
        demand_addr=32'h800000c0;
        #1;
        if (hit || serve) $fatal(1, "store allowed stale speculative bytes");
        cache_req=0;
        fill(32'h80000f80);
        fill(32'h80000fc0);
        if (start_prefetch) $fatal(1, "prefetched across a page boundary");

        fill(32'h87ffff80);
        fill(32'h87ffffc0);
        if (start_prefetch) $fatal(1, "prefetched outside uncore RAM");

        fill(32'h80000000);
        fill(32'h80000080);
        if (start_prefetch) $fatal(1, "nonsequential fill trained a stream");
        fill(32'h800000c0);
        tick();
        idle=0;
        cache_req=2'b10;
        demand_addr=32'h80000100;
        #1;
        if (!busy || hit || serve) $fatal(1, "late demand consumed an incomplete burst");
        raw_ack=1;
        tick();
        raw_ack=0;
        idle=1;
        #1;
        if (!hit) $fatal(1, "late demand did not see the completed burst");
        flush=1;
        #1;
        if (hit || useful) $fatal(1, "flush allowed speculative data to be consumed");
        tick();
        flush=0;
        #1;
        if (hit || serve) $fatal(1, "flushed line remained valid");
        $display("XQSTREAM PASS");
        $finish;
    end

    task automatic finish_abort;
        idle=0;
        tick();
        if (!busy) $fatal(1, "store interrupted an accepted burst");
        raw_ack=1;
        tick();
        raw_ack=0;
        idle=1;
        store_seen=0;
        if (busy) $fatal(1, "invalidated burst did not drain");
    endtask
endmodule
