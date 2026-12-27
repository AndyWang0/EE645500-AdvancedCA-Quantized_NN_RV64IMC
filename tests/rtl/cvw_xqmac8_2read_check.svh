// Include once in the pinned CV-Wally testbench before its DUT instance.
// OR MacTestStall into the testbench's existing ExternalStall connection.
wire MacTestStall;
`ifdef CVW_XQMAC8
  logic [2:0] MacTestCovered;
  logic [1:0] MacTestHold;
  logic MacExpectedE, MacSawAccSquash, MacSawWCapture;
  wire MacTestEnabled = $test$plusargs("XqmacTwoReadCheck");
  assign MacTestStall = MacTestEnabled && MacTestHold != 0;

  // Inject exactly one hold in each phase without modifying the core's
  // internal stall signals. Keep each hold asserted across two rising edges.
  always @(negedge clk) begin
    if (reset || !MacTestEnabled) begin
      MacTestCovered <= '0;
      MacTestHold <= '0;
    end else if (MacTestHold != 0) begin
      MacTestHold <= MacTestHold - 1'b1;
    end else if (!dut.core.StallE && !dut.core.FlushD) begin
      if (!MacTestCovered[0] && dut.core.ieu.c.MacReadAccD &&
          !dut.core.ieu.c.MacAccPendingD) begin
        MacTestCovered[0] <= 1'b1;
        MacTestHold <= 2;
      end else if (!MacTestCovered[1] && dut.core.ieu.c.MacIssueD) begin
        MacTestCovered[1] <= 1'b1;
        MacTestHold <= 2;
      end else if (!MacTestCovered[2] && dut.core.ieu.c.XqmacE && !dut.core.FlushM) begin
        MacTestCovered[2] <= 1'b1;
        MacTestHold <= 2;
      end
    end
  end

  always @(posedge clk) begin
    if (reset) begin
      MacExpectedE <= 1'b0;
      MacSawAccSquash <= 1'b0;
      MacSawWCapture <= 1'b0;
    end else if (MacTestEnabled) begin
      if (dut.core.ieu.c.XqmacE !== MacExpectedE)
        $fatal(1, "xqmac8 E-stage control did not follow the accepted D transfer");
      if (!dut.core.StallE)
        MacExpectedE <= dut.core.ieu.c.MacValidD && dut.core.ieu.c.MacAccValidD &&
          !dut.core.FlushD && !dut.core.FlushE && !dut.core.StallD;
      if (dut.core.ieu.c.MacReadAccD && !dut.core.StallE && !dut.core.FlushD &&
          (!dut.core.StallD || !dut.core.FlushE))
        $fatal(1, "xqmac8 first read did not hold D and bubble E");
      if ((dut.core.FlushD || dut.core.StallE || dut.core.ieu.c.MacAccValidD ||
           dut.core.ieu.c.MacAccPendingD) && dut.core.ieu.c.MacCaptureAccD)
        $fatal(1, "xqmac8 captured a stalled, stale, or squashed accumulator");
      if (dut.core.TrapM && dut.core.ieu.c.MacAccValidD)
        MacSawAccSquash <= 1'b1;
      if (dut.core.ieu.c.MacCaptureAccD && dut.core.ieu.c.MacForwardAccWD)
        MacSawWCapture <= 1'b1;
    end
  end

  final begin
    if (MacTestEnabled && MacTestCovered === 3'b111 && MacSawAccSquash && MacSawWCapture)
      $display("XQMAC_2READ_CHECKS PASS: three stall phases, pending trap squash, W capture");
  end
`else
  assign MacTestStall = 1'b0;
`endif
