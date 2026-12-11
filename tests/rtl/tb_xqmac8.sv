`timescale 1ns/1ps
module tb_xqmac8;
    logic [63:0] acc, a, w, result, expected;
    integer fd, fields, count, expected_count;
    string vectors;
    xqmac8 dut (.acc(acc), .a(a), .w(w), .result(result));

    // VCS may return status zero for $fatal; report a machine-readable reason.
    task automatic fail(input string message);
        $display("FAIL xqmac8 %s", message);
        $fatal(1, "%s", message);
    endtask

    initial begin
        count = 0;
        if (!$value$plusargs("VECTORS=%s", vectors)) vectors = "xqmac8_vectors.txt";
        if (!$value$plusargs("COUNT=%d", expected_count)) expected_count = 1027;
        if (expected_count <= 0) fail("arguments COUNT must be positive");
        fd = $fopen(vectors, "r");
        if (fd == 0) fail($sformatf("open %s", vectors));
        fields = $fscanf(fd, "%h %h %h %h", acc, a, w, expected);
        while (fields == 4) begin
            #1;
            if (result !== expected)
                fail($sformatf("mismatch case=%0d acc=%h a=%h w=%h expected=%h actual=%h",
                               count, acc, a, w, expected, result));
            count = count + 1;
            fields = $fscanf(fd, "%h %h %h %h", acc, a, w, expected);
        end
        // Simulators differ: trailing whitespace at EOF can return 0 or -1.
        if (!(fields == -1 || (fields == 0 && $feof(fd))))
            fail($sformatf("malformed after=%0d", count));
        $fclose(fd);
        if (count != expected_count)
            fail($sformatf("count expected=%0d actual=%0d", expected_count, count));
        $display("PASS xqmac8 vectors=%0d", count);
        $finish;
    end
endmodule
